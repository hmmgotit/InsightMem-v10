"""Compare private run.py --trace output to the published visibility audit offline."""

import argparse
from hashlib import sha256
from pathlib import Path

from verify import FROZEN, GROUPS, PINS, RELEASE, first_match, objects

COLUMNS = (
    "group", "number", "rank", "whole_rank", "target_parts", "target_whole",
    "parts", "whole", "fragments", "chars", "quote_in_block", "reply_sha256",
)


def checked(path, pin):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != pin:
        raise ValueError("File digest mismatch")
    return objects(raw)


def stream(path):
    with path.open("rb") as lines:
        for line in lines:
            if line.strip():
                yield from objects(line)


def coordinate(ref):
    sid, pos = ref["session_id"], ref["message"]
    if not isinstance(sid, str) or not sid or type(pos) is not int or pos < 0:
        raise ValueError("Invalid reference")
    return sid, pos


def inspect_block(block):
    refs, whole, spans = block["refs"], block["whole"], block["spans"]
    text = block["text"]
    if not refs or not isinstance(text, str) or not text.strip():
        raise ValueError("Empty block")
    if not all(isinstance(v, list) for v in (refs, whole, spans)):
        raise ValueError("Invalid block type")
    # A coordinate can occur more than once. Match whole components in display order.
    matched = fragments = width = 0
    for ref, pieces in zip(refs, spans, strict=True):
        coordinate(ref)
        if not isinstance(pieces, list) or not pieces:
            raise ValueError("Missing spans")
        previous = 0
        for start, end in pieces:
            if type(start) is not int or type(end) is not int or not previous <= start < end:
                raise ValueError("Invalid span")
            previous = end
            width += end - start
            fragments += 1
        if len(pieces) == 1 and pieces[0][0] == 0 and matched < len(whole) and ref == whole[matched]:
            matched += 1
    if matched != len(whole) or width > len(text):
        raise ValueError("Inconsistent spans")
    return fragments


def measure(q, blocks):
    if not isinstance(blocks, list) or len(blocks) != 8:
        raise ValueError("Expected eight blocks")
    fragments = sum(inspect_block(block) for block in blocks)
    refs = [b["refs"] for b in blocks]
    whole = [b["whole"] for b in blocks]
    gold = q["gold"]
    targets = set(map(coordinate, gold))

    def count_matches(groups):
        return sum(coordinate(ref) in targets for group in groups for ref in group)

    reply = "\n\n".join(b["text"] for b in blocks)
    quoted = any(gold[0] in b["refs"] and q["quote"] and q["quote"] in b["text"] for b in blocks)
    values = (
        first_match(refs, gold), first_match(whole, gold), count_matches(refs), count_matches(whole),
        sum(map(len, refs)), sum(map(len, whole)), fragments, len(reply), int(quoted),
        sha256(reply.encode("utf-8")).hexdigest(),
    )
    return dict(id=q["id"], hits=refs, chars=len(reply)), values


def collect(dataset, files):
    rows = ["\t".join(COLUMNS)]
    changed = 0
    for group, name in GROUPS.items():
        questions = checked(dataset / name, PINS[name])
        frozen = checked(RELEASE / group / "hits.jsonl", FROZEN[group])
        hits, trace = files(group)
        records = zip(questions, frozen, stream(hits), stream(trace), strict=True)
        for number, (q, reference, result, private) in enumerate(records, 1):
            if q["id"] != reference["id"] or q["id"] != private["id"]:
                raise ValueError("Unexpected row order")
            actual, values = measure(q, private["blocks"])
            if actual != result:
                raise ValueError("Private trace does not match its hit file")
            changed += actual != reference
            rows.append("\t".join(map(str, (group, number, *values))))
    return rows, changed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path(".work/dataset"))
    parser.add_argument("--results", type=Path, required=True, help="Private run directory with traces")
    parser.add_argument("--output", type=Path, help="Optional new local TSV for a row-by-row diff")
    args = parser.parse_args()

    def files(group):
        root = args.results / group
        return root / "hits.jsonl", root / "private.shown.jsonl"

    rows, changed = collect(args.dataset, files)
    expected = (RELEASE / "visibility.tsv").read_text(encoding="utf-8").splitlines()
    if args.output:
        with args.output.open("x", encoding="utf-8", newline="\n") as out:
            out.write("\n".join(rows) + "\n")
    different = sum(a != b for a, b in zip(rows, expected, strict=True))
    print(f"{len(rows)-1} questions, {changed} changed hit records, {different} changed TSV rows.")
    if different or changed:
        raise SystemExit("Results differ from the reference. Inspect the local TSV and hit files.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError):
        raise SystemExit("Check pinned questions, traces, hit files and output destination.") from None
