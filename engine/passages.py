"""Construct verbatim excerpts with explicit half-open offsets into the original messages."""

import re
from dataclasses import dataclass, replace

from insightmem.coding.evidence import body
from locator import MAX_PAIRS, distribute, infer, select, shortlist, terms, window
from ranking import distinct_turns, fused_order

LIMITS = (360, 560, 260)
MIN_EXCERPT = 160
GAP = " … "
END = re.compile(r"\n+|(?<=[。！？])|(?<=[.!?])\s+")
RESULT = re.compile(
    r"\b(?:root cause|because|therefore|fixed|resolved|changed|implemented|removed|replaced|"
    r"failed|failure|passed|passing|verified|succeeded|result|decided|instead|regression|"
    r"corrig\w*|causa|resultado|falhou|passou|resolvid\w*|decis[aã]o)\b|"
    r"根因|原因|修复|解决|验证|改为|最终|结论|决定|失败|通过|没有|仍然",
    re.I,
)
PLAN = re.compile(r"\b(?:i.ll|i will|let me|next step|vou verificar)\b|接下来|我将|先看看", re.I)


@dataclass(frozen=True)
class Passage:
    role: str
    raw: str
    label: str
    old: str
    spans: list[list[int]]

    @property
    def complete(self):
        return self.old == self.raw

    @property
    def visible(self):
        return self.role in ("assistant", "user")


def clipped(p, limit, *, fallback=True):
    if len(p.raw) <= limit:
        return p
    room = limit - len(GAP)
    a = room * 2 // 3
    b = len(p.raw) - (room - a)
    shown = p.raw[:a] + GAP + p.raw[b:]
    if fallback and not shown.strip(" …\n\r\t"):
        start = len(p.raw) - len(p.raw.lstrip())
        end = min(start + limit, len(p.raw))
        return replace(p, old=p.raw[start:end], spans=[[start, end]])
    return replace(p, old=shown, spans=[[0, a], [b, len(p.raw)]])


def neighbors(db, sid, turn):
    """The request, its final reply, and the next request."""
    if turn >= 0:
        yield db.execute(
            "SELECT mid,pos,part FROM origin WHERE sid=? AND turn=? AND part='user'", (sid, turn)
        ).fetchone()
        yield db.execute(
            """SELECT mid,pos,part FROM origin WHERE sid=? AND turn=? AND part='assistant'
                       ORDER BY pos DESC LIMIT 1""",
            (sid, turn),
        ).fetchone()
        yield db.execute(
            """SELECT mid,pos,part FROM origin WHERE sid=? AND turn>? AND part='user'
                       ORDER BY turn LIMIT 1""",
            (sid, turn),
        ).fetchone()
    else:
        yield from (None, None, None)


def anchor(db, user, hit):
    source = db.execute(
        """SELECT o.sid,o.turn,o.pos,o.part,m.raw_content FROM origin o JOIN source_messages m
           ON o.mid=m.message_id WHERE o.mid=? AND m.user_id=?""",
        (hit["message_id"], user),
    ).fetchone()
    if source is None:
        raise ValueError("missing message in origin")
    sid, turn, pos, role, raw = source
    old = body(hit["content"])
    start, end = hit["start"], hit["end"]
    if not old.strip() or old != raw[start:end]:
        raise ValueError("invalid anchor interval")
    p = Passage(role, raw, hit["content"][: -len(old)], old, [[start, end]])
    row = [(dict(session_id=sid, message=pos), p)]
    for neighbor, limit in zip(neighbors(db, sid, turn), LIMITS, strict=True):
        if neighbor is None or neighbor["pos"] == pos:
            continue
        mid, n, role = neighbor
        label = f"\n[{role} #{n}] "
        available = limit - len(label)
        value = db.execute(
            "SELECT raw_content FROM source_messages WHERE user_id=? AND message_id=?", (user, mid)
        ).fetchone()[0]
        if available < MIN_EXCERPT and len(value) > available:
            continue
        p = clipped(Passage(role, value, label, value, [[0, len(value)]]), available, fallback=False)
        if p.old.strip():
            row.append((dict(session_id=sid, message=n), p))
    return row, (sid, turn, pos)


def order(index, query, hits, ranker):
    """Rerank anchors with their independent context, then de-duplicate shared neighbors."""
    rows, metadata, inputs = {}, {}, []
    for h in hits:
        row, meta = anchor(index.db, index.user, h)
        rows[h["id"]] = row
        metadata[h["id"]] = meta
        issue = "".join(p.label + p.old for _, p in row[1:])
        inputs.append(dict(content=h["content"], issue=issue))
    scores = ranker.score(query, inputs)
    indices = fused_order(range(1, len(hits) + 1), scores)
    best = distinct_turns(hits, indices, metadata)
    meta = [metadata[h["id"]] for h in best]
    selected, seen = [], set()
    for hit in best:
        out = []
        for i, (ref, p) in enumerate(rows[hit["id"]]):
            key = ref["session_id"], ref["message"]
            if i == 0 or key not in seen:
                out.append((ref, p))
                seen.add(key)
        selected.append(out)
    return selected, meta, seen


def augment(rows, meta, chosen, weights):
    labels = []
    for i, m in chosen:
        turn = "same" if meta[i][1] == m.turn else "other"
        labels.append(f"\n[{m.role} #{m.pos}, {turn} turn, history] ")
    caps = distribute([len(s) + len(m.text) for s, (_, m) in zip(labels, chosen, strict=True)])
    for (i, m), header, cap in zip(chosen, labels, caps, strict=True):
        excerpt, start = window(m.text, weights, cap - len(header))
        tail = excerpt[int(start > 0) :]
        end = start + len(tail) - int(tail != m.text[start:])
        p = Passage(m.role, m.text, header, excerpt, [[start, end]])
        rows[i].append((dict(session_id=m.sid, message=m.pos), p))


def budgets(parts):
    """Never truncate a complete piece or expand a tool/thinking excerpt."""
    sizes = [len(p.old) for p in parts]
    left = 0
    eligible = []
    for i, p in enumerate(parts):
        if p.complete:
            continue
        if p.visible:
            eligible.append(i)
        else:
            left += max(0, sizes[i] - 480)
            sizes[i] = min(sizes[i], 480)
    for n, i in enumerate(sorted(eligible, key=lambda i: len(parts[i].raw) - sizes[i])):
        missing = len(parts[i].raw) - sizes[i]
        if left >= missing:
            sizes[i] += missing
            left -= missing
        else:
            share = left // (len(eligible) - n)
            sizes[i] += share
            left -= share
    return sizes


def focus(text, query, width):
    """Choose a contiguous passage, preferring complete sentences with a reported result."""
    if len(text) <= width:
        return 0, len(text)
    # Use a sliding character window and snap its edges to nearby line/sentence breaks.
    cuts = [0, *(m.end() for m in END.finditer(text)), len(text)]
    from bisect import bisect_left, bisect_right

    best = None
    for pos in [*range(0, len(text) - width, max(1, width // 3)), len(text) - width]:
        a = cuts[bisect_left(cuts, pos)]
        b = cuts[bisect_right(cuts, pos + width) - 1]
        if b - a < width * 0.65:
            a, b = pos, pos + width
        sample = text[a:b]
        if not sample.strip():
            continue
        relevance = min(5, len(query.intersection(terms(sample))))
        signal = 3 * bool(RESULT.search(sample)) - bool(PLAN.search(sample))
        score = (relevance + signal, b, -a)
        if best is None or score > best[0]:
            best = score, (a, b)
    return best[1] if best else (0, width)


def ranges(p, terms_q, size):
    raw = p.raw
    if p.complete or size >= len(raw):
        return ((0, len(raw)),)
    if not p.visible:
        if size < 8:
            return p.spans
        a, b = focus(p.old, terms_q, size - 2)
        return ((p.spans[0][0] + a, p.spans[0][0] + b),)
    room = size - len(GAP) - 1
    lead = room * 2 // 3
    return ((0, lead), (len(raw) - (room - lead), len(raw)))


def balance(query, rows):
    """Spend saved log space on incomplete dialogue, preserving the beginning and end."""
    q = set(terms(query))
    caps = iter(budgets([p for row in rows for _, p in row]))
    for row in rows:
        for i, (ref, p) in enumerate(row):
            cap = next(caps)
            cuts = ranges(p, q, cap)
            shown = GAP.join(p.raw[a:b] for a, b in cuts)
            if cuts[0][0] and len(shown) < cap:
                shown = "…" + shown
            if cuts[-1][1] < len(p.raw) and len(shown) < cap:
                shown += "…"
            if not shown.strip("… \r\t\n"):
                a, b = (0, len(p.raw)) if p.visible else p.spans[0]
                offset = b - len(p.raw[a:b].lstrip())
                cuts = ((offset, min(offset + cap, b)),)
                shown = p.raw[slice(*cuts[0])]
            assert len(shown) <= cap and shown.strip()
            row[i] = (ref, replace(p, old=shown, spans=[list(pair) for pair in cuts]))


def prepare(index, query, hits, ranker):
    rows, meta, seen = order(index, query, hits, ranker)
    options, weights = shortlist(index, query, seen, meta)
    scores = []
    for i in range(0, len(options), MAX_PAIRS):
        scores.extend(infer(ranker, query, options[i : i + MAX_PAIRS], weights))
    augment(rows, meta, select(options, scores, meta), weights)
    balance(query, rows)
    return rows, options, meta
