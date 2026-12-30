"""Pinned recall-eval Coding data and a fresh, single-user InsightMem index."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import tempfile
import time
from contextlib import closing
from http.client import HTTPException
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

import pyarrow.parquet as pq
from insightmem.coding.config import stable_id
from insightmem.coding.service import CodingMemoryService
from insightmem.store import MemoryMessage

REPO = "huggingface/recall-eval"
REVISION = "e885234031ff6b624b04cfb52734835d7390c1ee"
# Directory, filename suffix, questions, sessions, messages.
GROUPS = {
    "funes": ("funes-memory", "", 240, 139, 38703),
    "pt": ("swe-chat", "-pt", 36, 153, 39414),
    "zh": ("swe-chat", "-zh", 100, 635, 104646),
    "thomas": ("thomasmustier-pi-sessions", "", 100, 715, 161068),
}
_PINS = {
    (f["repo"], f["revision"], f["path"]): (f["size"], f["sha256"])
    for f in json.loads(Path(__file__).with_name("inputs").joinpath("files.json").read_bytes())
}


class _HubRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        url = urlsplit(newurl)
        host = url.hostname or ""
        if (
            url.scheme != "https"
            or url.username is not None
            or url.port not in (None, 443)
            or not (host == "huggingface.co" or host.endswith((".hf.co", ".huggingface.co")))
        ):
            raise ValueError("Unexpected dataset redirect")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _valid(path, size, expected):
    if not path.is_file() or path.stat().st_size != size:
        return False
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest() == expected


def _publish(source, destination):
    # Both operations fail if another process already created the target.
    if os.name == "nt":
        source.rename(destination)
    else:
        os.link(source, destination)


def _download(url, path, size, expected):
    path.parent.mkdir(parents=True, exist_ok=True)
    client = build_opener(_HubRedirect())
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        partial = Path(tmp) / "download"
        for attempt in range(4):
            start = partial.stat().st_size if partial.exists() else 0
            if start >= size:
                start = 0
            headers = {"Range": f"bytes={start}-"} if start else {}
            try:
                with client.open(Request(url, headers=headers), timeout=120) as response:
                    if response.status == 206:
                        if (
                            response.headers.get("Content-Range")
                            != f"bytes {start}-{size - 1}/{size}"
                        ):
                            raise ValueError("Invalid download range")
                    elif response.status != 200:
                        raise ValueError("Unexpected HTTP status")
                    with partial.open("ab" if response.status == 206 else "wb") as dst:
                        while chunk := response.read(1024 * 1024):
                            if dst.tell() + len(chunk) > size:
                                raise ValueError("Dataset file exceeds the pinned size")
                            dst.write(chunk)
            except (OSError, HTTPException):
                # Avoid logging temporary signed URLs.
                pass
            if _valid(partial, size, expected):
                _publish(partial, path)
                return
            if attempt < 3:
                time.sleep(2**attempt)
    raise RuntimeError(f"Download or digest check failed for {path.name}")


def _file(dataset, key, download):
    if key not in _PINS:
        raise ValueError("Unknown dataset file or revision")
    repo, revision, name = key
    dataset = Path(dataset).absolute()
    base = dataset if repo == REPO else dataset / "external" / repo / revision
    # Accept both a plain checkout and a standard Hub cache with snapshot symlinks.
    hub = (
        dataset.parents[2]
        if dataset.name == REVISION and dataset.parent.name == "snapshots"
        else dataset
    )
    snapshot = hub / ("datasets--" + repo.replace("/", "--")) / "snapshots" / revision
    for path in (
        base / name,
        snapshot / name,
        dataset / repo / revision / name,
        dataset / repo / name,
    ):
        if path.exists():
            if not _valid(path, *_PINS[key]):
                raise ValueError(f"Size or SHA-256 mismatch for {repo}/{name}")
            return path
    if not download:
        raise FileNotFoundError(f"Missing {repo}/{name}. Run fetch first.")
    url = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{name}"
    _download(url, base / name, *_PINS[key])
    return base / name


def _main(user, table):
    if user not in GROUPS:
        raise ValueError(f"Unknown group. Choose from {', '.join(GROUPS)}")
    folder, suffix, *_ = GROUPS[user]
    return REPO, REVISION, f"{folder}/{table}{suffix}.jsonl"


def _lines(path):
    with path.open(encoding="utf-8") as src:
        for line in src:
            if line.strip():
                yield json.loads(line)


def question_path(dataset: Path, user: str) -> Path:
    return _file(dataset, _main(user, "questions"), False)


def questions(dataset: Path, user: str) -> dict[str, str]:
    """Return only original ID-to-query pairs in release order."""
    queries = {row["id"]: row["question"] for row in _lines(question_path(dataset, user))}
    if len(queries) != GROUPS[user][2] or not all(queries.values()):
        raise ValueError("Unexpected question list")
    return queries


def _shards(dataset, user, download=False):
    groups = {}
    for row in _lines(_file(dataset, _main(user, "sessions"), download)):
        key = (row["repo"], row["revision"] or REVISION, row["path"])
        groups.setdefault(key, set()).add(row["session_id"])
    if sum(map(len, groups.values())) != GROUPS[user][3]:
        raise ValueError("Unexpected session list")
    return [(_file(dataset, key, download), ids) for key, ids in groups.items()]


def fetch(dataset: Path, user: str) -> None:
    """Download only missing files for this group. Never replace an existing file."""
    _file(dataset, _main(user, "questions"), True)
    _shards(dataset, user, download=True)


def _sessions(shards):
    seen = set()
    for path, ids in shards:
        with pq.ParquetFile(path) as parquet:
            for batch in parquet.iter_batches(
                batch_size=1, columns=["session_id", "messages"], use_threads=False
            ):
                sid = batch.column(0)[0].as_py()
                if sid not in ids:
                    continue
                if sid in seen:
                    raise ValueError("Duplicate session")
                seen.add(sid)
                yield sid, [json.loads(item) for item in batch.column(1)[0].as_py()]
        if not ids.issubset(seen):
            raise ValueError("Missing session")


def _text(value):
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def _components(message):
    role = message["role"]
    if message.get("reasoning_content"):
        yield "reason", "[thinking] " + _text(message["reasoning_content"])
    if message.get("content"):
        body = _text(message["content"])
        yield ("tool", "[tool_result] " + body) if role == "tool" else (role, body)
    for call in message.get("tool_calls") or ():
        fn = call.get("function") or {}
        if fn.get("name") or fn.get("arguments"):
            yield "call", f"[tool_use {fn.get('name') or '?'}] " + _text(fn.get("arguments") or "")


def _convert(user, sid, items):
    messages, origins = [], []
    turn = -1
    for pos, item in enumerate(items):
        if item["role"] == "user":
            turn = pos
        for part, body in _components(item):
            if body.strip():
                mid = stable_id("message", user, sid, len(messages))
                origins.append((mid, sid, pos, turn, part))
                messages.append(MemoryMessage(item["role"], body))
    return messages, origins


def build(dataset: Path, index_path: Path, user: str, encoder) -> CodingMemoryService:
    """Create one complete local index. No downloads or changes to an existing database."""
    path = Path(index_path)
    if any(os.path.lexists(str(path) + suffix) for suffix in ("", "-wal", "-shm", "-journal")):
        raise FileExistsError(f"Choose a new index path for {user}")
    shards = _shards(dataset, user)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staging = Path(tmp) / "index.sqlite"
        service = CodingMemoryService(staging, encoder)
        with closing(sqlite3.connect(staging, timeout=60)) as db:
            db.executescript("""
                CREATE TABLE origin(mid TEXT PRIMARY KEY,sid TEXT,pos INTEGER,turn INTEGER,part TEXT);
                CREATE INDEX by_turn ON origin(sid,turn,part,pos);
                CREATE INDEX by_dim ON view_embeddings(dimension);
                CREATE TABLE imported(sid TEXT PRIMARY KEY,n INTEGER,parts INTEGER,fallback INTEGER);
            """)
            for i, (sid, items) in enumerate(_sessions(shards), 1):
                messages, origins = _convert(user, sid, items)
                before = getattr(encoder, "fallback", 0)
                service.add(sid, user, sid, messages)
                with db:
                    db.executemany("INSERT INTO origin VALUES (?,?,?,?,?)", origins)
                    db.execute(
                        "INSERT INTO imported VALUES (?,?,?,?)",
                        (
                            sid,
                            len(items),
                            len(messages),
                            getattr(encoder, "fallback", 0) - before,
                        ),
                    )
                if i == 1 or i % 25 == 0:
                    print(f"Indexed {user} {i}/{GROUPS[user][3]}", flush=True)
            lengths = db.execute("SELECT count(*),sum(n) FROM imported").fetchone()
            if lengths != GROUPS[user][3:]:
                raise ValueError("Session or message count mismatch")
            for left, right in (
                ("count(*) FROM imported", "count(*) FROM coding_requests"),
                ("count(*) FROM origin", "count(*) FROM source_messages"),
                ("count(*) FROM view_embeddings", "sum(dense_enabled) FROM index_views"),
            ):
                if (
                    db.execute(f"SELECT {left}").fetchone()
                    != db.execute(f"SELECT {right}").fetchone()
                ):
                    raise ValueError("Incomplete index")
            if db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0]:
                raise RuntimeError("Could not finalize the index")
        _publish(staging, path)
    return CodingMemoryService(path, encoder)
