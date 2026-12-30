"""Recover dialogue using saved log space, then add up to two semantic exchanges."""

from collections import Counter
from dataclasses import replace

from locator import Statement, attachment
from passages import GAP, Passage, clipped


def key(ref):
    return ref["session_id"], ref["message"]


def pack(rows):
    return [
        dict(
            text="".join(p.label + p.old for _, p in row),
            refs=[r for r, _ in row],
            whole=[r for r, p in row if p.complete],
            spans=[p.spans for _, p in row],
        )
        for row in rows
    ]


def statement(m, label, limit):
    header = f"{label}[{m.role} #{m.pos}, history] "
    p = Passage(m.role, m.text, header, m.text, [[0, len(m.text)]])
    return dict(session_id=m.sid, message=m.pos), clipped(p, limit - len(header))


def length(row):
    return sum(len(p.label) + len(p.old) for _, p in row)


def narrower(p):
    """Shorten only within the existing excerpt. Never reopen unseen portions of logs."""
    if p.complete or p.visible or len(p.old) <= 240 or len(p.spans) != 1:
        return p
    a, b = p.spans[0]
    start, end = a + 120, b - 120
    if start >= end:
        return p
    if not (p.raw[a:start] + p.raw[end:b]).strip(" …\n\r\t"):
        return p
    text = (
        ("…" if a else "")
        + p.raw[a:start]
        + GAP
        + p.raw[end:b]
        + ("…" if b < len(p.raw) else "")
    )
    return (
        replace(p, old=text, spans=[[a, start], [end, b]])
        if len(text) < len(p.old)
        else p
    )


def turn(index, sid, number, position=None):
    data = index.db.execute(
        """SELECT o.pos,o.part,m.raw_content FROM origin o
           JOIN source_messages m ON m.message_id=o.mid AND m.user_id=?
           WHERE o.sid=? AND o.turn=? AND o.part IN ('user','assistant') ORDER BY o.pos""",
        (index.user, sid, number),
    )
    result = {}
    for pos, role, text in data:
        msg = Statement(sid, pos, number, role, text, {}, 0)
        result[role] = msg
        if pos == position:
            result["match"] = msg
    if position is not None and "match" not in result:
        raise ValueError("mismatched dialogue candidate")
    return result


def compact(index, turns, sources, options, meta):
    """Use the best exchange, then fit up to four additional messages in the existing budget."""
    rows = [row.copy() for row in sources]
    sids = {s for s, _, _ in meta}
    if turns and turns[0][0] not in sids:
        sid, number = turns[0]
        pair = list(turn(index, sid, number).values())
        cap = min(560, length(rows[-1]) // len(pair)) if pair else 0
        if cap >= 200:
            rows[-1] = [
                statement(m, "" if i == 0 else "\n", cap) for i, m in enumerate(pair)
            ]
            meta = [*meta[:-1], (sid, number, pair[0].pos)]
            sids = {s for s, _, _ in meta}

    seen = {key(r) for row in rows for r, _ in row}
    lexical = [m for m in options[:8] if m.sid in sids and m.key not in seen]
    floor = 560
    saved = length(sources[-1]) - length(rows[-1])
    donors = sorted(
        (len(p.old), i, j)
        for i, row in enumerate(rows)
        for j, (_, p) in enumerate(row)
        if p.visible and not p.complete and len(p.old) > floor
    )
    reserve = sum(n - floor for n, _, _ in donors)
    logs = []
    for i, row in enumerate(rows):
        for j, (ref, p) in enumerate(row):
            shorter = narrower(p)
            if shorter is not p:
                logs.append((len(p.old) - len(shorter.old), i, j, ref, shorter))
    free = reserve + saved + sum(log[0] for log in logs)
    used = Counter()
    total = 0
    for m in lexical:
        if m.key in seen or used.total() >= 4:
            continue
        i = attachment(m, meta)
        if used[i] >= 2:
            continue
        ref, p = statement(m, "\n", 320)
        if total + len(p.label) + len(p.old) > free or not p.old.strip(" …\n\r\t"):
            continue
        used[i] += 1
        seen.add(m.key)
        rows[i].append((ref, p))
        total += len(p.label) + len(p.old)
    total = max(0, total - saved)
    for space, i, j, ref, p in sorted(logs, reverse=True):
        if not total:
            break
        rows[i][j] = (ref, p)
        total = max(0, total - space)
    for n, i, j in reversed(donors):
        if not total:
            break
        ref, p = rows[i][j]
        take = total * (n - floor) // reserve
        reserve -= n - floor
        if not take:
            continue
        rows[i][j] = (ref, clipped(p, n - take))
        total -= take
    assert not total
    return rows, meta


def candidates(index, rows, ranked, views):
    seen = {key(r) for row in rows for r, _ in row}
    allowed = {s for s, _ in seen}
    used = set()
    result = []
    for sid, pos, n, *detail in ranked:
        if sid not in allowed or n < 0 or (sid, pos) in seen or (sid, n) in used:
            continue
        used.add((sid, n))
        data = turn(index, sid, n, pos)
        match = data["match"]
        if detail:
            views[match.key] = detail[1:3]
        result.append(match)
        # A matching request points to a result. A matching answer can depend on a terse user choice.
        for role in ("assistant", "user"):
            other = data.get(role)
            if other and other.key != match.key and other.key not in seen:
                result.append(other)
                break
        if len(used) == 2:
            break
    return result


def excerpt(m, view):
    """When both edges miss the matching view, move the first cut and keep the ending."""
    ref, p = statement(m, "\n", 280)
    if view is None or len(p.spans) != 2:
        return ref, p
    a, b = view
    if not 0 <= a < b <= len(m.text):
        raise ValueError("invalid semantic range")
    if any(lo < b and a < hi for lo, hi in p.spans):
        return ref, p
    (_, width), (tail, end) = p.spans
    if tail - a <= width:
        start = tail - width - len(GAP) + 1
        return ref, replace(p, old="…" + m.text[start:], spans=[[start, end]])
    start, stop = a, a + width - 1
    text = "…" + m.text[start:stop] + GAP + m.text[tail:]
    return ref, replace(p, old=text, spans=[[start, stop], [tail, end]])


def extend(rows, meta, messages, views=None):
    out = [row.copy() for row in rows]
    for m in messages:
        slot = attachment(m, meta)
        out[slot].append(excerpt(m, views.get(m.key) if views else None))
    return out


def finish(index, context, turns, dense, *, strict=False):
    rows, meta = compact(index, turns, *context)
    views = {}
    messages = candidates(index, rows, dense, views)
    if strict:
        rows, _ = compact(index, [], rows, messages, meta)
    else:
        rows = extend(rows, meta, messages, views)
    return pack(rows)
