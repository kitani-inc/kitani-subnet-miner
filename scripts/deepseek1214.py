"""Fetch only the indexed checkpoint and tokenizer assets, never repository code."""
import hashlib
import json
import shutil
import sys
from pathlib import Path

REPO = "OpenUncensored/DeepSeek-V4.1-Flash-1214-Uncensored"
REV = "fd9ada7b1790658c30f1b930e5bcff3ca2d0a409"
FILES = json.loads(Path(__file__).with_suffix(".json").read_text())


def verify(root):
    # HF metadata reports Git blob IDs for small files and SHA256 for LFS.
    for p in root.iterdir():
        if p.is_symlink() or p.name not in FILES:
            raise ValueError(f"Unexpected file: {p.name}")
    for name, digest in FILES.items():
        p = root / name
        h = hashlib.sha256() if len(digest) == 64 else hashlib.sha1(f"blob {p.stat().st_size}\0".encode())
        with p.open("rb") as f:
            for block in iter(lambda: f.read(8 << 20), b""):
                h.update(block)
        if h.hexdigest() != digest:
            raise ValueError(f"Checksum mismatch: {name}")
    index = json.loads((root / "model.safetensors.index.json").read_text())
    if set(index["weight_map"].values()) != {f for f in FILES if f.endswith(".safetensors")}:
        raise ValueError("Index and shard list differ")


def download(root):
    from huggingface_hub import snapshot_download
    root.mkdir(parents=True, exist_ok=True)
    if root.is_symlink() or any(p.is_symlink() or p.name not in FILES for p in root.iterdir()):
        raise ValueError("Use a dedicated model directory")
    staging = root.with_name(root.name + ".staging")
    staging.mkdir(exist_ok=True)
    remaining = [f for f in FILES if not (root / f).exists()]
    needed = max(0, 600_000_000_000 - sum(p.stat().st_size for p in root.iterdir()))
    if shutil.disk_usage(root).free < needed:
        raise ValueError("Provide at least 600 GB free before the first download")
    if remaining:
        snapshot_download(REPO, revision=REV, token=False, local_dir=staging,
                          allow_patterns=remaining, max_workers=4)
        for name in remaining:
            (staging / name).rename(root / name)
    verify(root)
    print(f"Verified {len(FILES)} files for {REPO}@{REV}")


if __name__ == "__main__":
    download(Path(sys.argv[1]).resolve())
