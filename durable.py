"""Atomic state files and checkpoint publication. Only published directories are resumable."""

import os, json, tempfile, fcntl, hashlib
from pathlib import Path
from contextlib import contextmanager


def atomic_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        sync_dir(path.parent)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def atomic_json(path, data):
    atomic_text(path, json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def sync_dir(p):
    fd = os.open(p, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def read(path, default=None):
    p = Path(path)
    return json.load(open(p)) if p.exists() else default


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@contextmanager
def file_lock(path, nonblocking=False):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX | (fcntl.LOCK_NB if nonblocking else 0))
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def publish_checkpoint(staging, final, world=4):
    staging, final = Path(staging), Path(final)
    assert staging.name.endswith(".incomplete") and not final.exists()
    report = read(staging / "COMPLETE.json")
    assert report and report["completed"]
    for i in range(world):
        for prefix in ["model", "optimizer", "rng"]:
            p = staging / f"{prefix}_rank{i}.pt"
            assert p.is_file() and p.stat().st_size > 0
        assert read(staging / f"rank{i}_audit.json")["restore_verified"]
    hf = staging / "hf"
    index = read(hf / "model.safetensors.index.json")
    shards = set(index["weight_map"].values()) if index else {"model.safetensors"}
    for n in shards:
        assert (hf / n).stat().st_size > 0
    catalog = {}
    for p in staging.rglob("*"):
        if p.is_file():
            with p.open("rb") as f:
                os.fsync(f.fileno())
            catalog[str(p.relative_to(staging))] = p.stat().st_size
    atomic_json(staging / "files.json", catalog)
    os.replace(staging, final)
    sync_dir(final.parent)


def verify_checkpoint(path, require_optimizer=True):
    p = Path(path)
    d = read(p / "COMPLETE.json")
    if not d or not d["completed"]:
        return False
    cat = read(p / "files.json", {})
    if not cat:
        return False
    for n, size in cat.items():
        if not require_optimizer and n.startswith(
            ("model_rank", "optimizer_rank", "rng_rank")
        ):
            continue
        f = p / n
        if not f.is_file() or f.stat().st_size != size:
            return False
    return True
