"""Find a missing statement inside sessions that are already in the displayed eight."""

import math
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache

from ranking import fused_order

MAX_PAIRS = 12
MAX_EXTRA = 4
BUDGET = 560
LIMIT = MAX_EXTRA * BUDGET
WORDS = re.compile(r"[\u3400-\u9fff]+|[a-zA-Z0-9_\u00c0-\u024f]+")
STOP = set(
    "what which were have from when where that how was did had with for the and about this why not does you are who they into them then your would their could our did after before been asked que dos das para com uma foi qual como por quando pelo pela foram sobre nos onde 什么 哪个 如何 我们 为什么 最后 结果".split()
)


def terms(text):
    for t in WORDS.findall(text):
        if "\u3400" <= t[0] <= "\u9fff":
            for j in range(len(t) - 1):
                if t[j : j + 2] not in STOP:
                    yield t[j : j + 2]
        else:
            whole = t.casefold()
            if whole not in STOP and len(whole) > 1:
                yield whole
            if "_" in t or not t.islower():
                for w in re.sub("([a-z])([A-Z])", r"\1_\2", t).casefold().split("_"):
                    if w != whole and len(w) > 2 and w not in STOP:
                        yield w


@dataclass
class Statement:
    sid: str
    pos: int
    turn: int
    role: str
    text: str
    freq: Counter
    length: int

    @property
    def key(self):
        return self.sid, self.pos


def window(text, weights, capacity):
    if len(text) <= capacity:
        return text, 0
    width = capacity - 2
    starts = [*range(0, len(text) - width, width // 2), len(text) - width]

    def merit(i):
        return sum(weights.get(w, 0) for w in sorted(set(terms(text[i : i + width]))))

    start = max((i for i in starts if text[i : i + width].strip("… \n\r\t")), key=merit)
    return ("…" if start else "") + text[start : start + width] + (
        "…" if start + width < len(text) else ""
    ), start


class Locator:
    def __init__(self, db, user):
        self.db = db
        self.user = user
        self.session = lru_cache(maxsize=96)(self._session)

    def _session(self, sid):
        rows = self.db.execute(
            """SELECT o.pos,o.turn,o.part,m.raw_content FROM origin o
              JOIN source_messages m ON m.message_id=o.mid AND m.user_id=?
              WHERE o.sid=? AND o.part IN ('user','assistant') ORDER BY o.pos""",
            (self.user, sid),
        )
        out = []
        for pos, turn, role, text in rows:
            counts = Counter(terms(text))
            if counts:
                out.append(Statement(sid, pos, turn, role, text, counts, sum(counts.values())))
        return out

    def candidates(self, query, seen, meta):
        docs = [
            m for sid in dict.fromkeys(x[0] for x in meta) for m in self.session(sid) if m.key not in seen
        ]
        q = sorted(set(terms(query)))
        n = len(docs)
        avg = sum(m.length for m in docs) / max(n, 1) or 1
        weights = {w: math.log((n + 1) / (0.5 + sum(w in m.freq for m in docs))) for w in q}

        def score(m):
            norm = 1.5 * (0.25 + 0.75 * m.length / avg)
            return sum(weights[w] * (2.5 * m.freq[w]) / (m.freq[w] + norm) for w in q if w in m.freq)

        ranked = sorted(((score(m), m) for m in docs if any(w in m.freq for w in q)), key=lambda x: -x[0])
        return [m for _, m in ranked[:MAX_PAIRS]], docs, weights


def shortlist(index, query, seen, meta):
    """Preserve the two successive BM25 passes, including floating-point operation order."""
    first, docs, weights = index.candidates(query, seen, meta)
    if len(first) < MAX_PAIRS:
        return first, weights
    avg = sum(m.length for m in docs) / len(docs)

    def score(m):
        norm = 1.5 * (0.25 + 0.75 * m.length / avg)
        return sum(w * 2.5 * m.freq[t] / (m.freq[t] + norm) for t, w in weights.items() if t in m.freq)

    seen = {m.key for m in first}
    other = [m for m in docs if m.key not in seen and any(t in m.freq for t in weights)]
    return first + sorted(other, key=score, reverse=True)[:MAX_PAIRS], weights


def infer(ranker, query, options, weights):
    return ranker.score(query, [dict(content=window(m.text, weights, BUDGET)[0]) for m in options])


def attachment(m, meta):
    # Each message has one natural parent even if that block is full.
    choices = [i for i, (sid, _, _) in enumerate(meta) if sid == m.sid]
    return min(choices, key=lambda i: (meta[i][1] != m.turn, abs(meta[i][2] - m.pos), i))


def select(options, scores, meta, *, per_block=2):
    slots = [attachment(m, meta) for m in options]
    prior = [0] * len(options)

    def distance(i):
        _, turn, pos = meta[slots[i]]
        return (turn != options[i].turn, abs(pos - options[i].pos), slots[i], i)

    nearby = sorted(range(len(options)), key=distance)
    # Preserve more of the lexical prior when a close message is only weakly related.
    evidence = {i: 2 / (9 + i) + 1 / (9 + rank) for rank, i in enumerate(nearby)}
    for rank, i in enumerate(sorted(evidence, key=lambda i: (-evidence[i], i)), 1):
        prior[i] = rank
    chosen = []
    used = Counter()
    for i in fused_order(prior, scores):
        slot = slots[i]
        if used[slot] < per_block:
            chosen.append((slot, options[i]))
            used[slot] += 1
        if len(chosen) == MAX_EXTRA * per_block:
            break
    return chosen


def distribute(sizes, budget=LIMIT):
    """Satisfy short passages first, splitting the remainder among long ones."""
    caps = [0] * len(sizes)
    for left, i in zip(
        range(len(sizes), 0, -1), sorted(range(len(sizes)), key=lambda i: (sizes[i], -i)), strict=True
    ):
        caps[i] = min(BUDGET, sizes[i], budget // left)
        budget -= caps[i]
    return caps
