"""Batch retrieval for the InsightMem b34b7c0 CodingMemoryService index.

Input must be an append-only database built by that service's default add().
Only query terms are posted. The two posting streams spill to the runner's
temporary directory and are closed before rendering the evidence.
"""

import math
import re
from array import array
from bisect import bisect_left
from collections import Counter, defaultdict, deque
from functools import lru_cache, partial
from itertools import chain, islice
from operator import itemgetter
from tempfile import SpooledTemporaryFile

import numpy as np
from insightmem.coding.config import CodingConfig
from insightmem.coding.content import typed_factor
from insightmem.coding.evidence import candidate_order, prepare_sources
from insightmem.coding.filter import low_information
from insightmem.coding.parse import code_tokens
from insightmem.coding.selection import select
from insightmem.embeddings import EmbeddingServiceError
from insightmem.text import lexical_tokens

_BLOCK = 8192
# parse.code_tokens splits here. Between words there is no retained lexical
# token, so both lexical transforms can be cached per complete word.
_WORDS = re.compile(r"[\w]+(?:[./\\:-][\w.-]+)*", re.UNICODE)


def _code_terms(text):
    return lexical_tokens(" ".join(code_tokens(text)))


def _vectors(embedder, queries):
    vectors = np.asarray(embedder.encode_queries(queries), dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[0] != len(queries) or not vectors.shape[1]:
        raise EmbeddingServiceError("invalid query shape")
    norms = np.linalg.norm(vectors.astype(np.float64), axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms <= 0).any():
        raise EmbeddingServiceError("invalid query norms")
    return np.asarray(vectors / norms, dtype=np.float32)


def _offer(best, scores, base, limit, *, views=None, order=None, dense=False):
    """Merge the block's best rows including the correct ties at the cutoff."""
    if order is not None:
        scores = scores[order]
    if len(scores) > limit:
        cutoff = np.partition(scores, -limit)[-limit]
        if not dense and cutoff <= 0:
            take = np.flatnonzero(scores > 0)
        else:
            above = np.flatnonzero(scores > cutoff)
            tied = np.flatnonzero(scores == cutoff)[: limit - len(above)]
            take = np.concatenate((above, tied))
    else:
        take = range(len(scores)) if dense else np.flatnonzero(scores > 0)
    for i in take:
        index = base + int(order[i] if order is not None else i)
        best.append((-float(scores[i]), views[index] if views is not None else index, index))
    best.sort()
    del best[limit:]


class _BM25:
    """Block-local (row, term frequency) uint16 pairs and corpus-wide IDF."""

    def __init__(self, texts, tokenize, size, stream):
        self.terms = [tuple(set(tokenize(text))) for text in texts]
        self.wanted = set(chain.from_iterable(self.terms))
        self.lengths = np.empty(size, dtype=np.uint32)
        self.pending = defaultdict(partial(array, "H"))
        self.df = Counter()
        self.stream = stream
        self.blocks = []

    def add(self, index, length, terms):
        self.lengths[index] = length
        local = index % _BLOCK
        for term, count in Counter(terms).items():
            posting = self.pending[term]
            posting.append(local)
            posting.append(count)

    def flush(self):
        block = []
        for term, pairs in self.pending.items():
            self.df[term] += len(pairs) // 2
            block.append((term, len(pairs) * pairs.itemsize))
            self.stream.write(pairs)
        self.blocks.append(block)
        self.pending.clear()

    def rank(self, limit, *, views=None, needed=None):
        size = len(self.lengths)
        avg = int(self.lengths.sum()) / size or 1.0
        idf = {t: math.log(1.0 + (size - df + 0.5) / (df + 0.5)) for t, df in self.df.items()}
        best = [[] for _ in self.terms]
        extra = [{} for _ in self.terms]
        self.stream.seek(0)
        for batch, block in enumerate(self.blocks):
            base = batch * _BLOCK
            end = min(base + _BLOCK, size)
            order = np.argsort(views[base:end]) if views is not None else None
            norm = 1.5 * (0.25 + 0.75 * self.lengths[base:end] / avg)
            updates = {}
            for term, count in block:
                rows, tf = np.frombuffer(self.stream.read(count), np.uint16).reshape(-1, 2).T
                tf = tf.astype(np.float64)
                value = idf[term] * (tf * 2.5 / (tf + norm[rows]))
                # NumPy 2.x scalar float32 += Python float rounds the RHS
                # to float32 before adding. Keep the original set order too.
                updates[term] = rows, value.astype(np.float32)
            for q, terms in enumerate(self.terms):
                scores = np.zeros(end - base, dtype=np.float32)
                for term in terms:
                    if term in updates:
                        rows, value = updates[term]
                        scores[rows] += value
                _offer(best[q], scores, base, limit, views=views, order=order)
                if needed is not None:
                    active = needed[q]
                    for i in active[bisect_left(active, base) : bisect_left(active, end)]:
                        extra[q][i] = float(scores[i - base])
        return best, extra


class _Corpus:
    def __init__(self, size):
        self.rowids = np.empty(size, dtype=np.int64)
        self.views = np.empty(size, dtype="S67")
        self.left = np.empty(size, dtype=np.int32)
        self.right = np.empty(size, dtype=np.int32)

    def overlap(self, i):
        return range(int(self.left[i]), int(self.right[i]))


def _scan(db, user, corpus, raw, code, queries, embedder, limit):
    @lru_cache(maxsize=65536)
    def features(word):
        a, b = lexical_tokens(word), _code_terms(word)
        return (
            len(a),
            len(b),
            tuple(t for t in a if t in raw.wanted),
            tuple(t for t in b if t in code.wanted),
        )

    def rows(table, columns):
        return db.execute(
            f"SELECT {columns} FROM {table} NOT INDEXED WHERE user_id=? ORDER BY rowid", (user,)
        )

    # add() appends all three tables in ingest_seq, message_index, ordinal
    # order. Check spans and dense IDs while consuming their sequential scans.
    chunks = rows("source_chunks", "rowid,message_id,start_char,end_char,raw_content")
    sources = rows("view_sources", "view_id,message_id,start_char,end_char")
    vectors = rows("view_embeddings", "view_id,vector")
    dense = [[] for _ in queries]
    encoded = None
    previous, active = None, deque()
    size = len(corpus.rowids)
    lengths_a, lengths_b, tokens_a, tokens_b = map(itemgetter, range(4))
    for base in range(0, size, _BLOCK):
        end = min(base + _BLOCK, size)
        offsets, blobs = [], []
        for i in range(base, end):
            rowid, mid, start, stop, text = next(chunks)
            vid, source_mid, a, b = next(sources)
            if (source_mid, a, b) != (mid, start, stop) or len(vid) != 67:
                raise ValueError("unexpected coding source order")
            corpus.rowids[i], corpus.views[i] = rowid, vid
            if previous != mid:
                active.clear()
                previous = mid
            while active and active[0][1] <= start:
                active.popleft()
            active.append((i, stop))
            first = active[0][0]
            corpus.left[i] = first
            corpus.right[first : i + 1] = i + 1
            words = list(map(features, _WORDS.findall(text)))
            raw.add(i, sum(map(lengths_a, words)), chain.from_iterable(map(tokens_a, words)))
            code.add(i, sum(map(lengths_b, words)), chain.from_iterable(map(tokens_b, words)))
            if text.strip():
                vector_id, blob = next(vectors)
                if vid != vector_id:
                    raise ValueError("unexpected coding vector order")
                offsets.append(i - base)
                blobs.append(blob)
        raw.flush()
        code.flush()
        if blobs:
            if encoded is None:
                encoded = _vectors(embedder, queries)
            matrix = np.frombuffer(b"".join(blobs), np.float32).reshape(len(blobs), -1)
            if matrix.shape[1] != encoded.shape[1]:
                raise EmbeddingServiceError("query dimension mismatch")
            offsets = np.asarray(offsets)
            order = np.argsort(corpus.views[base + offsets])
            # A matrix-vector product per query preserves native float32
            # accumulation. A single matrix-matrix multiply changes close ties.
            for q, vector in enumerate(encoded):
                scores = np.empty(end - base, dtype=np.float32)
                scores[offsets] = matrix @ vector
                _offer(dense[q], scores, base, limit, views=corpus.views, order=offsets[order], dense=True)
    if next(sources, None) is not None or next(vectors, None) is not None:
        raise ValueError("unmatched coding sources or vectors")
    features.cache_clear()
    return dense


def _rank(db, user, corpus, queries, embedder, limit):
    with SpooledTemporaryFile(max_size=64 << 20) as a, SpooledTemporaryFile(max_size=64 << 20) as b:
        raw = _BM25(queries, lexical_tokens, len(corpus.rowids), a)
        code = _BM25(queries, _code_terms, len(corpus.rowids), b)
        dense = _scan(db, user, corpus, raw, code, queries, embedder, limit)
        by_code, _ = code.rank(limit, views=corpus.views)
        # Overlapping code candidates use raw scores even outside raw top-K.
        needed = [sorted({j for _, _, i in hits for j in corpus.overlap(i)}) for hits in by_code]
        by_raw, ties = raw.rank(limit, needed=needed)
        return zip(by_raw, by_code, dense, ties, strict=True)


def _chunks(db, user, corpus, indices):
    keys = {int(corpus.rowids[i]): i for i in indices}
    result = {}
    ids = sorted(keys)
    for start in range(0, len(ids), 800):
        batch = ids[start : start + 800]
        sql = f"""
            SELECT s.rowid AS rid,s.*,m.role,m.kind,m.timestamp_ms,m.message_index,r.ingest_seq
            FROM source_chunks s NOT INDEXED
            CROSS JOIN source_messages m USING(user_id,message_id)
            CROSS JOIN coding_requests r USING(user_id,request_id)
            WHERE s.user_id=? AND s.rowid IN ({",".join("?" for _ in batch)})
        """
        for row in db.execute(sql, (user, *batch)):
            result[keys[row["rid"]]] = dict(row)
    return result


def _render(db, user, corpus, ranks, message, query, config, top_k, depth):
    raw, code, dense, ties = ranks
    indices = {i for _, _, i in raw} | set(ties)
    indices.update(j for _, _, i in dense for j in corpus.overlap(i))
    chunks = _chunks(db, user, corpus, indices)
    by_id = {c["chunk_id"]: c for c in chunks.values()}
    scores, best = defaultdict(float), {}

    def fuse(groups):
        seen, unique, rank = set(), set(), 0
        for group in groups:
            fresh = [i for i in group if i not in seen]
            if not fresh:
                continue
            rank += 1
            for i in fresh:
                c = chunks[i]
                key = c["chunk_id"]
                scores[key] += 1 / (config.rrf_k + rank)
                best[key] = min(rank, best.get(key, rank))
                seen.add(i)
                unique.add((c["role"], c["kind"], c["raw_content"]))
                if len(seen) >= min(config.leg_max, depth * 4) or len(unique) >= depth:
                    return

    def code_order(i):
        return -ties[i], chunks[i]["message_index"], chunks[i]["ordinal"]

    fuse(([i] for _, _, i in raw))
    fuse(sorted(corpus.overlap(i), key=code_order) for _, _, i in code)
    fuse(sorted(corpus.overlap(i), key=lambda j: chunks[j]["chunk_id"]) for _, _, i in dense)

    def order(key):
        c = by_id[key]
        return -scores[key], best[key], c["ingest_seq"], c["message_index"], c["ordinal"], key

    ranked = candidate_order(sorted(scores, key=order), by_id)
    visible = (key for key in ranked if not message(by_id[key]["message_id"])[0])
    pool, provenance, bundles = prepare_sources(list(islice(visible, depth)), chunks.values(), scores, config)
    factors, spans = {}, {}
    for hit in pool:
        source = provenance.get(hit.id)
        if not source:
            c = by_id[hit.id]
            source = [(c["message_id"], c["start_char"], c["end_char"])]
        if len(source) != 1:
            raise ValueError("expected one contiguous evidence span")
        spans[hit.id] = source[0]
        factors[hit.id] = message(source[0][0])[1]
    result = []
    for hit in select(query, pool, top_k, provenance, bundles, factors):
        mid, start, end = spans[hit.id]
        result.append(
            dict(id=hit.id, content=hit.content, score=float(hit.score), message_id=mid, start=start, end=end)
        )
    return result


def retrieve(db, user, queries, encoder):
    """Scan three legs once. Merge two depths, preserving native Top-8 order."""
    config = CodingConfig()
    identity = str(
        getattr(encoder, "identity", getattr(encoder, "model_name", type(encoder).__qualname__))
    )
    meta = dict(db.execute("SELECT key,value FROM coding_meta"))
    if meta != {"schema": "1", "build": config.fingerprint(identity), "embedding": identity}:
        raise ValueError("coding build/embedding mismatch")
    size = db.execute("SELECT count(*) FROM source_chunks WHERE user_id=?", (user,)).fetchone()[0]
    if not size:
        return {key: [] for key in queries}
    corpus = _Corpus(size)
    ranks = _rank(db, user, corpus, list(queries.values()), encoder, config.leg_max)

    @lru_cache(maxsize=65536)
    def message(mid):
        kind, text = db.execute(
            "SELECT kind,raw_content FROM source_messages WHERE user_id=? AND message_id=?",
            (user, mid),
        ).fetchone()
        return kind in {"assistant_text", "thinking"} and low_information(text), typed_factor(text)

    result = {}
    for (key, query), ranked in zip(queries.items(), ranks, strict=True):
        args = db, user, corpus, ranked, message, query, config
        # A larger requested k changes the RRF depth and therefore may
        # change even the first hit. Render twice from the same three legs.
        native = _render(*args, top_k=8, depth=50)
        expanded = _render(*args, top_k=30, depth=60)
        pool = {}
        for hit in native + expanded:
            pool.setdefault(hit["id"], hit)
            if len(pool) == 30:
                break
        result[key] = list(pool.values())
    return result
