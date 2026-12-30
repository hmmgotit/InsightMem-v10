"""Provision public artifacts once. Verify all bytes before loading them."""

import hashlib
import os
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

REV = "73908c3438cf03b6a01bcb9611d62b23d0726f08"
MODEL = "minishlab/potion-multilingual-128M"
RANKER = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
RANK_REV = "1427fd652930e4ba29e8149678df786c240d8825"
UPSTREAM = "b34b7c00f1994ea042b83bee318d2a1b33f6cdec"
BASE = f"https://huggingface.co/{MODEL}/resolve/{REV}"
CROSS = f"https://huggingface.co/{RANKER}/resolve/{RANK_REV}"
FILES = {
    "encoder/tokenizer.json": (
        f"{BASE}/tokenizer.json",
        18616131,
        "19f1909063da3cfe3bd83a782381f040dccea475f4816de11116444a73e1b6a1",
    ),
    "encoder/model.safetensors": (
        f"{BASE}/model.safetensors",
        512361560,
        "14b5eb39cb4ce5666da8ad1f3dc6be4346e9b2d601c073302fa0a31bf7943397",
    ),
    "ranker/tokenizer.json": (
        f"{CROSS}/tokenizer.json",
        17082660,
        "62c24cdc13d4c9952d63718d6c9fa4c287974249e16b7ade6d5a85e7bbb75626",
    ),
    "ranker/model_quint8_avx2.onnx": (
        f"{CROSS}/onnx/model_quint8_avx2.onnx",
        118620016,
        "6c2513767fb63d008a4377bef7a7a3555433d9436342bb53e35a3a72ffc52d4b",
    ),
    "InsightMem.zip": (
        f"https://codeload.github.com/Kline-song/InsightMem/zip/{UPSTREAM}",
        None,
        "38b1f88676cb9bec2a2af43afd95003b165665cd7ad98d026a23bc2278cf80ea",
    ),
}


def checked(path, length, expected):
    if not path.is_file() or length and path.stat().st_size != length:
        return False
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == expected


def provision(folder: Path, *, offline=False):
    """Add the exact upstream zip to the current process, without extracting any files."""
    for name, (url, length, expected) in FILES.items():
        target = folder / name
        if checked(target, length, expected):
            continue
        if offline or target.exists():
            raise ValueError(f"Missing or incorrect asset {name}. Check the cache or run 'fetch'.")
        target.parent.mkdir(parents=True, exist_ok=True)
        print(f"Fetching {name}", flush=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
            dest = Path(tmp) / "download"
            with urllib.request.urlopen(url, timeout=180) as src, dest.open("wb") as f:
                if not src.geturl().startswith("https://"):
                    raise ValueError("Expected an HTTPS resource")
                shutil.copyfileobj(src, f, 1024 * 1024)
            if not checked(dest, length, expected):
                raise ValueError(f"Asset hash mismatch for {name}")
            dest.replace(target)
    archive = folder / "InsightMem.zip"
    prefix = f"InsightMem-{UPSTREAM}/src"
    with zipfile.ZipFile(archive) as bundle:
        bundle.getinfo(prefix + "/insightmem/coding/service.py")
    sys.path.insert(0, os.path.join(str(archive), *prefix.split("/")))
