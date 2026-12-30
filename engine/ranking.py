"""One local cross-encoder plus a fixed reciprocal-rank prior."""

import math
import re

TERMS = re.compile(r"[a-zà-ÿ0-9_]{3,}|[\u4e00-\u9fff]", re.I)
LABEL = re.compile(r"^\[source role=[^\]\n]+ kind=[^\]\n]+\]\s*")
LENGTH = 192


def snippet(text, query_terms, cap):
    """Reuse the strongest literal window instead of always dropping the end of long code."""
    text = " ".join(LABEL.sub("", text, count=1).split())
    if len(text) <= cap:
        return text
    offsets = list(range(0, len(text) - cap, max(1, cap // 2))) + [len(text) - cap]

    def overlap(i):
        return len(query_terms.intersection(TERMS.findall(text[i : i + cap].lower())))

    start = max(offsets, key=overlap)
    return text[start : start + cap]


def pair(query, candidate):
    q = " ".join(query.split())
    if len(q) > 360:
        q = q[:260] + " … " + q[-95:]
    terms = set(TERMS.findall(query.lower()))
    body = snippet(candidate["content"], terms, 380)
    context = snippet(candidate.get("issue", ""), terms, 210)
    if context and context not in body:
        body = body + "\n" + context
    return q, body


def fused_order(prior, scores):
    """Only rank order matters. The retrieval vote resists one noisy classifier result."""
    if len(prior) != len(scores) or not all(math.isfinite(x) for x in scores):
        raise ValueError("invalid local scores")
    indices = sorted(range(len(prior)), key=lambda i: (-scores[i], prior[i], i))
    neural_rank = {i: r for r, i in enumerate(indices, 1)}
    return sorted(indices, key=lambda i: (-(2 / (8 + neural_rank[i]) + 1 / (8 + prior[i])), prior[i], i))


def distinct_turns(hits, order, meta):
    """First cover different exchanges. Preserve the order of repeats for backfill."""
    seen = set()
    first, rest = [], []
    for i in order:
        hit = hits[i]
        sid, turn, pos = meta[hit["id"]]
        key = (sid, turn if turn >= 0 else pos)
        bucket = rest if key in seen else first
        seen.add(key)
        bucket.append(hit)
    return (first + rest)[:8]
