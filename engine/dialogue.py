"""Supplementary retrieval over dialogue exchanges and their original views."""

from collections import Counter, defaultdict
from heapq import nlargest
from itertools import groupby
from math import log

import numpy as np

from locator import terms


def exchanges(db, user):
    rows = db.execute(
        """SELECT o.sid,o.turn,o.pos,o.part,m.raw_content FROM origin AS o
        JOIN source_messages AS m ON m.message_id=o.mid AND m.user_id=?
        WHERE o.part IN ('user','assistant') AND o.turn>=0 ORDER BY o.sid,o.turn,o.pos""",
        (user,),
    )
    for key, group in groupby(rows, key=lambda r: (r[0], r[1])):
        # Keep the request and the final reply, skipping transient progress messages.
        pair = {row[3]: row for row in group}
        yield key, [r[4] for r in pair.values()]


def turn_search(db, user, queries, k=30):
    """One BM25 document per exchange. Keep postings only for the current queries."""
    questions = {key: sorted(set(terms(q))) for key, q in queries.items()}
    postings = {word: [] for words in questions.values() for word in words}
    turns, lengths = [], []
    for key, messages in exchanges(db, user):
        freq = Counter(w for text in messages for w in terms(text))
        i = len(turns)
        for w, count in freq.items():
            if w in postings:
                postings[w].append((i, count))
        turns.append(key)
        lengths.append(sum(freq.values()))
    n = len(turns)
    avg = sum(lengths) / max(n, 1) or 1
    norms = [1.5 * (0.25 + 0.75 * m / avg) for m in lengths]
    result = {}
    for key, words in questions.items():
        scores = defaultdict(float)
        for w in words:
            matches = postings[w]
            weight = log((n + 1) / (0.5 + len(matches)))
            for i, freq in matches:
                scores[i] += weight * 2.5 * freq / (freq + norms[i])
        result[key] = [
            turns[i] for i in nlargest(k, scores, key=lambda i: (scores[i], -i))
        ]
    return result


def vectors(db, user):
    by_id = {
        mid: (sid, pos, turn, role)
        for mid, sid, pos, turn, role in db.execute(
            """SELECT o.mid,o.sid,o.pos,o.turn,o.part FROM origin o JOIN source_messages m
        ON m.message_id=o.mid AND m.user_id=? WHERE o.part IN ('user','assistant')""",
            (user,),
        )
    }
    # Index ingestion is append-only and preserves view order. Verify the identifier, not only row counts.
    sources = db.execute(
        "SELECT view_id,message_id,start_char,end_char FROM view_sources NOT INDEXED WHERE user_id=? ORDER BY rowid",
        (user,),
    )
    stored = db.execute(
        "SELECT view_id,vector FROM view_embeddings NOT INDEXED WHERE user_id=? ORDER BY rowid",
        (user,),
    )
    for vid, blob in stored:
        for name, mid, a, b in sources:
            if vid == name:
                break
        else:
            raise ValueError("unmatched vector")
        if mid in by_id:
            yield (*by_id[mid], a, b), blob


def dense_search(db, user, queries, encoder, depth=128):
    """Rank each original message by its best matching view, preserving a verbatim interval."""
    if not queries:
        return {}
    metadata = dict(db.execute("SELECT key,value FROM coding_meta"))
    if metadata["embedding"] != encoder.identity:
        raise ValueError("different embedding model")
    query = np.asarray(encoder.encode_queries(list(queries.values())), dtype=np.float32)
    if query.shape != (len(queries), 256) or not np.all(np.isfinite(query)):
        raise ValueError("query vectors")
    rows = []
    raw = bytearray()
    for key, blob in vectors(db, user):
        if len(blob) != 1024:
            raise ValueError("vector width")
        raw.extend(blob)
        rows.append(key)
    matrix = np.frombuffer(raw, dtype="<f4").reshape(-1, 256)
    if not np.all(np.isfinite(matrix)):
        raise ValueError("invalid vector")
    result = {}
    for key, q in zip(queries, query, strict=True):
        sims = matrix @ q
        ranked = {}
        for i in np.argsort(-sims, kind="stable"):
            record = rows[i]
            ranked.setdefault(record[:2], (*record, float(sims[i])))
            if len(ranked) == depth:
                break
        result[key] = list(ranked.values())
    return result
