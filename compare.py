"""Compare the frozen InsightMem v10 and Funes 1.14.0 results on the same 476 questions."""

import argparse
from contextlib import redirect_stdout
import hashlib
from http.client import HTTPException
import io
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from urllib.request import build_opener

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify


REVISION = "e0750c5650cb09e09314188a6a5e273eaf34e667"
BASE = f"https://huggingface.co/datasets/dacorvo/funes-recall-eval/resolve/{REVISION}/"
SHA256 = {
    "funes-memory": "998fe459ca8278832f271d8d34d6329b245b2bd93faf6e9b81f6c3e0d03a6616",
    "thomasmustier-pi-sessions": "ddbc0e5c357bfd72ef8d596f839dfc7f74d1ce4a8c616c1589ddb3d6ff62db17",
    "swe-chat-zh": "57d5ad5fa9b26b042067f7828f89a941fe71b7b4fccb1e0f6412eb8445e4f68c",
    "swe-chat-pt": "c093665314e3eb460b4081197db8dfd8bfc3436710a4b87f2d5c1797dc33c432",
}


def prepare_funes(work, root):
    opener = build_opener(verify.HubRedirect()) if root is None else None
    for group in verify.GROUPS:
        path = f"results/{group}/steps/1.14.0/recall.jsonl"
        if root is None:
            try:
                with opener.open(BASE + path, timeout=45) as response:
                    raw = response.read(1_000_000)
            except (HTTPException, OSError):
                raise SystemExit(f"Could not download {path}. Try --funes.") from None
        else:
            if not (root / path).is_file():
                raise SystemExit(f"Missing Funes file {path}")
            raw = (root / path).read_bytes()
        if hashlib.sha256(raw).hexdigest() != SHA256[group]:
            raise SystemExit(f"Funes SHA-256 mismatch for {path}")
        target = work / "funes" / group / "hits.jsonl"
        target.parent.mkdir(parents=True)
        target.write_bytes(raw)
    print(f"Funes 1.14.0 {REVISION}")
    return work / "funes"


def summary(records, keys):
    rows = []
    references = distinct = 0
    for key in keys:
        rank, size, blocks = records[key]
        if len(blocks) != 8 or size is None:
            raise SystemExit("Expected eight result blocks and a character count")
        rows.append((rank, size))
        refs = [(r["session_id"], r["message"]) for block in blocks for r in block]
        references += len(refs)
        distinct += len(set(refs))
    n, one, five, eight, mrr, chars = verify.metrics(rows)
    return n, one, five, eight, f"{mrr:.6f}", chars, f"{references/n:.2f}", f"{distinct/n:.2f}"


def compare(v10, funes):
    if v10.keys() != funes.keys() or len(v10) != 476:
        raise SystemExit("Expected matching Coding question IDs")
    groups = {g: [k for k in v10 if k.startswith(g + "/")] for g in verify.GROUPS}
    groups["Coding"] = list(v10)
    print("\ngroup\tsystem\tn\thit@1\thit@5\tfound@8\tmrr\tmedian_chars\tmean_refs\tmean_unique_refs")
    for group, keys in groups.items():
        print(group, "v10", *summary(v10, keys), sep="\t")
        print(group, "Funes", *summary(funes, keys), sep="\t")
    print("\ngroup\tn\tboth_found\tv10_only\tfunes_only\tneither\tv10_minus_funes")
    for group, keys in groups.items():
        a = {k for k in keys if v10[k][0]}
        b = {k for k in keys if funes[k][0]}
        print(group, len(keys), len(a & b), len(a - b), len(b - a),
              len(keys) - len(a | b), len(a) - len(b), sep="\t")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, metavar="DIR",
                        help="Use local recall-eval files instead of downloading the scorer and questions.")
    parser.add_argument("--funes", type=Path, metavar="DIR",
                        help="Use a local funes-recall-eval root instead of downloading four result files.")
    args = parser.parse_args()
    with TemporaryDirectory(prefix="compare-") as folder:
        work = Path(folder)
        verify.prepare(work, args.dataset)
        other = prepare_funes(work, args.funes)
        # Keep the paired report compact. Both runs still check every official CLI row.
        with redirect_stdout(io.StringIO()):
            v10 = verify.score(work, verify.RELEASE, True)
            funes = verify.score(work, other, False)
        compare(v10, funes)
        print("\nBoth runs matched the official CLI for all ranks and summary rows.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        raise SystemExit("Check the input files and directory layout.") from None
