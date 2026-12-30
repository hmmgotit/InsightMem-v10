"""Rescore all 476 Coding questions with recall-eval and an independent rank calculation."""

import argparse
import hashlib
from http.client import HTTPException
import json
import math
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, build_opener


RELEASE = Path(__file__).resolve().parent / "results"
REVISION = "e885234031ff6b624b04cfb52734835d7390c1ee"
BASE = f"https://huggingface.co/datasets/huggingface/recall-eval/resolve/{REVISION}/"
GROUPS = {
    "funes-memory": "funes-memory/questions.jsonl",
    "thomasmustier-pi-sessions": "thomasmustier-pi-sessions/questions.jsonl",
    "swe-chat-zh": "swe-chat/questions-zh.jsonl",
    "swe-chat-pt": "swe-chat/questions-pt.jsonl",
}
PINS = {
    "score.py": "9077ffcbf2fab40915810cfade96a71cc334438923b411e2c69b53c954740092",
    "funes-memory/questions.jsonl": "d9e26fac2d93baafdbc4549d826dacc6b0c8d5dfcd9171f8d23fd6d66ed3901a",
    "thomasmustier-pi-sessions/questions.jsonl": "a0ec0f21dc01e9bd23d631823575898f7dfc5fa0b6f6ee0dc15b9f11a0e38029",
    "swe-chat/questions-zh.jsonl": "e8cf1992f589d5d08b90b6f8a7996fac2fc39b614ee7dd4ed7c825f7ce185c89",
    "swe-chat/questions-pt.jsonl": "6eb558e44e2b2df707a026d8d56e78cb7248c1011572d727bfd33c84d57eabd8",
    # Optional local session lists enable the official session membership check.
    "funes-memory/sessions.jsonl": "b7bd3a719929f1a75cbf1029961879f9a627cd1d338604107572f36636d57db7",
    "thomasmustier-pi-sessions/sessions.jsonl": "563f3f1a7f7992bb9b2872bc54e43b231b93759c98453663a3c9bccd81e59c8e",
    "swe-chat/sessions-zh.jsonl": "7b9677ea9eeac4ab967ce29094fb232a2687df0f08d6b9be69fd8b4a16a5286f",
    "swe-chat/sessions-pt.jsonl": "8341251befa5ab661c2972dcc47be44cab61c89a504ed3d247d29094a09ed8e7",
}
FROZEN = {
    "funes-memory": "7108188056fdfef0e79b1a7e70f986c8662034991c8953bbd8b88bf6d690acc6",
    "thomasmustier-pi-sessions": "4f577712f242966c8466ac623b1f5517e01fdf5634f803d573eb24f33fb1869c",
    "swe-chat-zh": "a6b040d113b546267ca6be749483e48fc516c864f0c51d36ff60ee0619ff5407",
    "swe-chat-pt": "393b3da141546c3869b586167a91a3614fa3c6a6c24c2b30e957842638d692c0",
}


class HubRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        url = urlsplit(newurl)
        host = url.hostname or ""
        if url.scheme != "https" or not (
            host == "huggingface.co" or host.endswith((".huggingface.co", ".hf.co"))
        ):
            raise ValueError("Unexpected download host")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def prepare(work, dataset):
    """Use a temporary snapshot so only verified bytes reach the scorer."""
    opener = build_opener(HubRedirect()) if dataset is None else None
    sessions = 0
    for name, pin in PINS.items():
        if "/sessions" in name:
            if dataset is None or not (dataset / name).is_file():
                continue
            sessions += 1
        if dataset is None:
            try:
                with opener.open(BASE + name, timeout=45) as response:
                    raw = response.read(1_000_000)
            except (HTTPException, OSError):
                raise SystemExit(f"Download failed for {name}. Try --dataset.") from None
        else:
            if not (dataset / name).is_file():
                raise SystemExit(f"Missing dataset file {name}")
            raw = (dataset / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != pin:
            raise SystemExit(f"Dataset SHA-256 mismatch for {name}")
        path = work / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    print(f"recall-eval {REVISION} | verified session lists for {sessions}/4 groups")


def objects(raw):
    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("Duplicate JSON field")
        return result

    return [json.loads(line, object_pairs_hook=unique) for line in raw.splitlines() if line.strip()]


def first_match(hits, gold):
    first = {}
    for rank, block in enumerate(hits[:8], 1):
        for ref in block:
            first.setdefault((ref["session_id"], ref["message"]), rank)
    best = min(first.get((g["session_id"], g["message"]), 9) for g in gold)
    return 0 if best == 9 else best


def metrics(rows):
    ranks = [r for r, _ in rows]
    sizes = [c for _, c in rows]
    return (
        len(rows),
        ranks.count(1),
        sum(0 < r <= 5 for r in ranks),
        sum(bool(r) for r in ranks),
        math.fsum(1 / r for r in ranks if r) / len(rows),
        median(sizes) if None not in sizes else None,
    )


def check_cli(work, questions, results, rows):
    """Compare the pinned CLI's per-question ranks, all printed rows and reply size."""
    env = {key: os.environ[key] for key in ("SystemRoot", "WINDIR") if key in os.environ}
    env.update({key: str(work) for key in ("HOME", "USERPROFILE", "TEMP", "TMP")})
    run = subprocess.run(
        [sys.executable, "-I", "-B", "-S", "-X", "utf8", "score.py", questions, results, "--ranks"],
        cwd=work, env=env, capture_output=True, encoding="utf-8",
    )
    if run.returncode:
        raise SystemExit(f"Official scorer rejected {questions}")
    table, _, ranks = run.stdout.partition("rank of each question (- when not found):\n")
    expected = [[qid, str(rank or "-")] for qid, _, rank, _ in rows]
    if [line.split() for line in ranks.splitlines()] != expected:
        raise SystemExit(f"Rank mismatch in {questions}")
    summaries = []
    for kind in ["all", *sorted({row[1] for row in rows})]:
        pairs = [(r, c) for _, k, r, c in rows if kind == "all" or k == kind]
        n, one, five, eight, mrr, size = metrics(pairs)
        summaries.append((kind, n, one, five, eight, mrr, size))
    expected = [
        f"{kind} {one} {five} {eight} {mrr:.3f} {n}".split()
        for kind, n, one, five, eight, mrr, _ in summaries
    ]
    lines = [line for line in table.splitlines() if line.strip()]
    size = summaries[0][-1]
    reply = "not given" if size is None else f"median {size:,.0f} chars"
    if [line.split() for line in lines[2:-1]] != expected or lines[-1] != "reply size: " + reply:
        raise SystemExit(f"Summary mismatch in {questions}")
    return summaries


def score(work, root, frozen):
    totals, report, records, pooled = [], [], {}, []
    # IDs are local to each file. Namespace them only for the extra pooled CLI check.
    with (work / "pooled.jsonl").open("w", encoding="utf8") as questions:
        for group, name in GROUPS.items():
            file = root / group / "hits.jsonl"
            if not file.is_file():
                raise SystemExit(f"Missing {group}/hits.jsonl")
            raw = file.read_bytes()
            if frozen and hashlib.sha256(raw).hexdigest() != FROZEN[group]:
                raise SystemExit(f"Release SHA-256 mismatch for {group}/hits.jsonl")
            target = group + "-hits.jsonl"
            (work / target).write_bytes(raw)
            lines = objects(raw)
            by_id = {item["id"]: item for item in lines}
            qs = objects((work / name).read_bytes())
            if len(lines) != len(qs) or set(by_id) != {q["id"] for q in qs}:
                raise SystemExit(f"Missing, unknown or duplicate question IDs in {group}")
            rows = []
            for q in qs:
                item = by_id[q["id"]]
                blocks, chars = item["hits"], item.get("chars")
                if frozen and (len(blocks) != 8 or not all(blocks) or chars is None):
                    raise SystemExit(f"Invalid frozen result structure in {group}")
                rank = first_match(blocks, q["gold"])
                kind = q["kind"]
                key = group + "/" + q["id"]
                rows.append((q["id"], kind, rank, chars))
                totals.append((key, kind, rank, chars))
                records[key] = (rank, chars, blocks)
                print(json.dumps(dict(id=key, kind=kind, gold=q["gold"])), file=questions)
                pooled.append(dict(item, id=key))
            report.append((group, check_cli(work, name, target, rows)))
    # The scorer allows sizes on every row of a file or on none of its rows.
    # If any entire group omits sizes, the pooled median is unavailable.
    have_sizes = all("chars" in item for item in pooled)
    with (work / "pooled-hits.jsonl").open("w", encoding="utf8") as hits:
        for item in pooled:
            if not have_sizes:
                item.pop("chars", None)
            print(json.dumps(item), file=hits)
    report.append(("Coding", check_cli(work, "pooled.jsonl", "pooled-hits.jsonl", totals)))
    table = ["group\tkind\tn\thit@1\thit@5\tfound@8\tmrr\tmedian_chars"]
    for group, summaries in report:
        for kind, n, one, five, eight, mrr, size in summaries:
            values = (group, kind, n, one, five, eight, f"{mrr:.6f}", size if size is not None else "-")
            table.append("\t".join(map(str, values)))
    if frozen and table != (root / "scores.tsv").read_text(encoding="utf8").splitlines():
        raise SystemExit("The frozen scores.tsv does not match the recomputed table")
    print("Frozen v10" if frozen else "Custom results")
    print(*table, sep="\n")
    return records


def differences(frozen, custom, report):
    header = "group\tid\tfrozen_rank\tnew_rank\tfrozen_chars\tnew_chars\tfrozen_refs\tnew_refs\thits_changed"
    rows = [header]
    for key, (rank, size, hits) in frozen.items():
        group, qid = key.split("/", 1)
        r, s, h = custom[key]
        row = (group, qid, rank, r, size, s, sum(map(len, hits)), sum(map(len, h)), int(hits != h))
        rows.append("\t".join("-" if x is None else str(x) for x in row))
    for i, field in enumerate(("rank", "chars", "hits")):
        changed = sum(custom[k][i] != frozen[k][i] for k in frozen)
        print(f"Questions with different {field} values: {changed}/{len(frozen)}")
    gained = sum(not frozen[k][0] and bool(custom[k][0]) for k in frozen)
    lost = sum(bool(frozen[k][0]) and not custom[k][0] for k in frozen)
    print(f"Newly found: {gained}, no longer found: {lost}")
    if report is not None:
        with report.open("x", encoding="utf8", newline="\n") as out:
            print(*rows, sep="\n", file=out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", type=Path, metavar="DIR",
        help="Use a local recall-eval root offline. Default downloads the pinned scorer and four question files.",
    )
    parser.add_argument(
        "--results", type=Path, metavar="DIR",
        help="Also score another results directory with the same four subfolders and compare against frozen v10.",
    )
    parser.add_argument(
        "--diff", type=Path, metavar="FILE",
        help="Write one TSV row per question (requires --results and a new filename).",
    )
    args = parser.parse_args()
    if args.diff is not None and args.results is None:
        parser.error("--diff requires --results")
    if args.diff is not None and args.diff.exists():
        parser.error("Choose a new TSV file for --diff")
    with TemporaryDirectory(prefix="recall-") as folder:
        work = Path(folder)
        prepare(work, args.dataset)
        frozen = score(work, RELEASE, True)
        if args.results is not None:
            custom = score(work, args.results, False)
            differences(frozen, custom, args.diff)
    print("Verified all per-question ranks and summary rows against the official CLI.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        raise SystemExit("Invalid input or inaccessible file. Check the dataset and results layout.") from None
