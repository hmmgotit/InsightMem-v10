"""Local CPU inference. Asset identities and checksums live in assets.py."""

import json

import numpy as np
from tokenizers import Tokenizer

from assets import MODEL, REV
from ranking import LENGTH, pair


class Potion:
    identity = f"{MODEL}@{REV}:fp32:256:mean-no-special:l2:v1"

    def __init__(self, assets):
        folder = assets / "encoder"
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()
        self.unknown = self.tokenizer.token_to_id("<unk>")
        weights = folder / "model.safetensors"
        with weights.open("rb") as f:
            size = int.from_bytes(f.read(8), "little")
            desc = json.loads(f.read(size))["embeddings"]
        assert desc == {"dtype": "F32", "shape": [500353, 256], "data_offsets": [0, 512361472]}
        self.table = np.memmap(
            weights, mode="r", dtype="<f4", offset=size + 8, shape=tuple(desc["shape"])
        )
        self.fallback = 0

    def encode_documents(self, texts):
        result = np.empty((len(texts), 256), dtype=np.float32)
        for i in range(0, len(texts), 64):
            batch = self.tokenizer.encode_batch_fast(texts[i : i + 64], add_special_tokens=False)
            for j, tokens in enumerate(batch, i):
                ids = tokens.ids
                if self.unknown is not None:
                    ids = [x for x in ids if x != self.unknown]
                vec = self.table[ids].mean(axis=0) if ids else None
                if vec is None or not np.any(vec):
                    self.fallback += 1
                    vec = self.table[self.tokenizer.encode("?", add_special_tokens=False).ids].mean(
                        axis=0
                    )
                result[j] = vec / np.linalg.norm(vec)
        assert np.isfinite(result).all()
        return result

    encode_queries = encode_documents


class Ranker:
    def __init__(self, assets, max_length=LENGTH, threads=4, batch_size=8):
        if not 4 <= max_length <= 512 or threads < 1 or batch_size < 1:
            raise ValueError("Bad inference parameters")
        import onnxruntime as ort

        ort.disable_telemetry_events()
        self.max_length = max_length
        self.threads = threads
        self.batch_size = batch_size
        self.tokenizer = Tokenizer.from_file(str(assets / "ranker" / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=max_length, strategy="longest_first")
        self.tokenizer.enable_padding(pad_id=1, pad_token="<pad>", direction="right")
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.log_severity_level = 3
        self.session = ort.InferenceSession(
            str(assets / "ranker" / "model_quint8_avx2.onnx"),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )

    def _predict(self, pairs: list[tuple[str, str]]) -> list[float]:

        result = []
        for start in range(0, len(pairs), self.batch_size):
            inputs = self.tokenizer.encode_batch(pairs[start : start + self.batch_size])
            feed = {
                "input_ids": np.asarray([x.ids for x in inputs], dtype=np.int64),
                "attention_mask": np.asarray([x.attention_mask for x in inputs], dtype=np.int64),
            }
            (values,) = self.session.run(["logits"], feed)
            if values.shape != (len(inputs), 1) or not np.isfinite(values).all():
                raise ValueError("Invalid model output")
            result.extend(values[:, 0].tolist())
        return result

    def score(self, query, candidates):
        return self._predict([pair(query, candidate) for candidate in candidates])
