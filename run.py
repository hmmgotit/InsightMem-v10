"""Standalone batch runner for the four recall-eval coding sets."""

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

from assets import provision

ROOT = Path(__file__).resolve().parent
NAMES = {
    "funes": "funes-memory",
    "pt": "swe-chat-pt",
    "zh": "swe-chat-zh",
    "thomas": "thomasmustier-pi-sessions",
}


def predict(path, user, queries, encoder, ranker, out, strict=False, trace=False):
    from runner import lookup

    dest = out / NAMES[user]
    dest.mkdir(exist_ok=True, parents=True)
    target = dest / "hits.jsonl"
    if target.exists() or (dest / "private.shown.jsonl").exists():
        raise FileExistsError("Use a new output directory to avoid overwriting earlier results")
    with tempfile.TemporaryDirectory(dir=dest) as staging:
        hits = Path(staging) / "hits.jsonl"
        detail = Path(staging) / "private.shown.jsonl"
        with (
            hits.open("w", encoding="utf8", newline="\n") as f,
            detail.open("w", encoding="utf8", newline="\n") as g,
        ):
            for i, (expected, (qid, blocks)) in enumerate(
                zip(
                    queries,
                    lookup(path, user, queries, encoder, ranker, strict=strict),
                    strict=True,
                ),
                1,
            ):
                if expected != qid or len(blocks) != 8:
                    raise ValueError(f"Unexpected result at row {i}")
                row = dict(
                    id=qid,
                    hits=[b["refs"] for b in blocks],
                    chars=len("\n\n".join(b["text"] for b in blocks)),
                )
                print(json.dumps(row), file=f)
                if trace:
                    print(json.dumps(dict(id=qid, blocks=blocks), ensure_ascii=False), file=g)
                if i % 10 == 0 or i == len(queries):
                    print(f"{user}: {i}/{len(queries)}", flush=True)
        if trace:
            detail.replace(dest / detail.name)
        hits.replace(target)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("fetch", "index", "search", "all"))
    p.add_argument("--group", choices=[*NAMES, "all"], default="all")
    p.add_argument("--work", type=Path, default=Path(".work"))
    p.add_argument("--dataset", type=Path, help="Default WORK/dataset")
    p.add_argument("--indexes", type=Path, help="Default WORK/index")
    p.add_argument("--output", type=Path, default=Path("runs/default"))
    p.add_argument("--strict", action="store_true", help="Alternative fixed-length experiment")
    p.add_argument(
        "--offline", action="store_true", help="Use provisioned assets and local data only"
    )
    p.add_argument(
        "--trace", action="store_true", help="Save private raw excerpts locally. Do not publish."
    )
    a = p.parse_args()
    if not __debug__:
        p.error("Run without -O so consistency checks are enabled")
    if a.output.resolve().is_relative_to(ROOT / "results"):
        p.error("Choose an output outside the reference results")
    for k, value in {
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "RAYON_NUM_THREADS": "3",
        "TOKENIZERS_PARALLELISM": "true",
        "PYTHON_DOTENV_DISABLED": "1",
    }.items():
        os.environ[k] = value
    data = (a.dataset or a.work / "dataset").resolve()
    indexes = (a.indexes or a.work / "index").resolve()
    assets = (a.work / "assets").resolve()
    sys.path.insert(0, str(ROOT / "engine"))
    provision(assets, offline=a.offline)
    # On Windows load ONNX Runtime before other libraries that import Arrow.
    from models import Potion, Ranker

    ranker = Ranker(assets) if a.action in ("search", "all") else None
    import ingest

    encoder = Potion(assets) if a.action != "fetch" else None
    for user in NAMES if a.group == "all" else [a.group]:
        if a.action in ("all", "fetch") and not a.offline:
            ingest.fetch(data, user)
        path = indexes / (user + ".sqlite")
        if a.action in ("all", "index"):
            print(f"Building {user}", flush=True)
            ingest.build(data, path, user, encoder)
        if ranker:
            print(f"Retrieving {user}", flush=True)
            predict(
                path,
                user,
                ingest.questions(data, user),
                encoder,
                ranker,
                a.output,
                strict=a.strict,
                trace=a.trace,
            )


if __name__ == "__main__":
    main()
