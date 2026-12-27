"""A resident matrix, kept on disk between processes so a restart loads it
instead of rebuilding it from the store.

It stays a cache, never a second source of truth:

  identity   the KEY names the space (model, stride) and the sidecar repeats
             it; `load` refuses a sidecar that does not say what the caller
             expects.
  freshness  the sidecar carries the WATERMARK the matrix was built at; the
             caller extends from it, so a snapshot is only a starting point.
  failure    a missing, truncated or foreign file is `None`, which means
             read the store.

Written arrays first and the sidecar LAST, by rename, so a reader never sees
a sidecar for arrays that are not all there.
"""
import json
import os
import pathlib
import time

import numpy as np

VERSION = 1


def _atomic_write(path: pathlib.Path, write) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with open(tmp, "wb") as f:
            write(f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def save(directory, key: str, ids, matrix, meta: dict) -> None:
    """Write `matrix` (n x dim) and `ids` (n) under `key`, then the sidecar.
    Raises on failure; a caller must never fail a request on it."""
    d = pathlib.Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    mat = np.ascontiguousarray(matrix)
    idv = np.ascontiguousarray(ids)
    if mat.ndim != 2 or len(idv) != len(mat):
        raise ValueError(f"snapshot {key}: {len(idv)} ids for a {mat.shape} matrix")
    _atomic_write(d / f"{key}.npy", lambda f: np.save(f, mat))
    _atomic_write(d / f"{key}.ids.npy", lambda f: np.save(f, idv))
    side = {**meta, "n": int(len(mat)), "dim": int(mat.shape[1]),
            "saved_at": time.time(), "version": VERSION}
    _atomic_write(d / f"{key}.json", lambda f: f.write(json.dumps(side).encode()))


def load(directory, key: str, expect: dict):
    """-> (ids, matrix, meta) memory-mapped, or None when there is nothing
    trustworthy under `key`. `expect` names what the sidecar must say."""
    d = pathlib.Path(directory)
    try:
        meta = json.loads((d / f"{key}.json").read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(meta, dict) or meta.get("version") != VERSION:
        return None
    for k, v in expect.items():
        if meta.get(k) != v:
            return None
    try:
        mat = np.load(d / f"{key}.npy", mmap_mode="r")
        ids = np.load(d / f"{key}.ids.npy", mmap_mode="r")
    except (OSError, ValueError):
        return None
    if mat.ndim != 2 or len(mat) != len(ids) or len(mat) != meta.get("n") \
            or mat.shape[1] != meta.get("dim"):
        return None
    return ids, mat, meta
