"""Finding a keyframe by describing what is in it.

The vectors are image embeddings written by `embed_frames`, and a query is
encoded by the SAME model's text tower: the two towers share a space. Mirrors
`semantic.py`, including the resident cache.
"""
import threading
import time

import numpy as np

from . import snapshot


class ModelMismatch(RuntimeError):
    """Stored frame vectors came from a different image model than a query here
    would use. Fatal rather than ranked: the two spaces are unrelated."""


def encode_query(engine, text: str) -> np.ndarray:
    v = engine.encode_visual_texts([text])[0]
    return np.asarray(v, dtype=np.float32)


class FrameCache:
    """The keyframe matrix, resident across `/scenes` requests; the twin of
    `semantic.VectorCache`.

    GROWN, not re-read: the probe is the highest observation id with an image
    vector and a refresh appends the rows above it. A full read happens when the
    matrix is absent and every `rebuild_after_s`, which is what notices a content
    whose frames were replaced.
    """

    def __init__(self, store, ttl_s: float = 30.0, budget=None,
                 budget_key: str = "image", refresh_after_s: float = 120.0,
                 rebuild_after_s: float = 6 * 3600.0, stride: int = 1,
                 snapshot_dir=None, snapshot_interval_s: float = 600.0,
                 snapshot_async: bool = True, log=print):
        self.store = store
        self.ttl_s = ttl_s
        # Kept on disk between processes, like the twin: the bigger matrix and the
        # worse cold start.
        self._snapshots = str(snapshot_dir) if snapshot_dir else None
        self.snapshot_interval_s = snapshot_interval_s
        self._snapshot_async = snapshot_async
        self._saving = False
        self._saved_at = 0.0
        self._log = log
        # Every `stride`th keyframe is resident: adjacent frames are near-duplicates
        # for a text query. Chosen by the frame's ordinal in its content, so an append
        # keeps the same frames a rebuild would.
        self.stride = max(1, int(stride))
        # ONE tuple (watermark, rows, matrix), replaced in a single assignment: a
        # reader between two separate assignments would get new rows against the old
        # matrix, a wrong answer. The matrix is a prefix view of `_backing`.
        self._state: tuple = (-1, [], np.zeros((0, 0), dtype=MATRIX_DTYPE))
        self._backing = None
        self._recent: set = set()
        self._at = 0.0             # when the clock last let a refresh start
        self._built_at = 0.0       # when the store was last asked what moved
        self._full_at = 0.0        # when the matrix was last read in full
        # Held for the whole build, so concurrent callers wait for THAT build rather
        # than start an identical multi-GB read. `_flag_lock` is held for a few
        # instructions only, so asking "is a refresh running" never queues behind one.
        self._build_lock = threading.Lock()
        self._flag_lock = threading.Lock()
        self._refreshing = False
        # The floor between background refreshes: serving stale moves the cost off
        # the request, it does not remove it.
        self.refresh_after_s = refresh_after_s
        self.rebuild_after_s = rebuild_after_s
        # Stacks with the text twin, so both answer to one process-wide budget.
        self._budget = budget
        self._budget_key = budget_key

    def drop(self) -> int:
        """Let the matrix go. -> the bytes released.

        Reset `_at` too: the clock gates whether a refresh is considered, so leaving
        it would return the empty array for up to `ttl_s` instead of rebuilding.
        """
        freed = int(self._backing.nbytes) if self._backing is not None else 0
        self._state = (-1, [], np.zeros((0, 0), dtype=MATRIX_DTYPE))
        self._backing = None
        self._recent = set()
        self._at = 0.0
        return freed

    def footprint(self) -> tuple[bool, int]:
        """Whether the matrix is resident, and how many bytes it ranks. Reads, never
        builds."""
        mark, _, mat = self._state
        return mark >= 0, int(mat.nbytes)

    def matrix(self):
        """The matrix to rank against, WITHOUT waiting for a probe or a rebuild:

          fresh   -> the matrix
          stale   -> the matrix NOW, and the probe plus any append behind it
          absent  -> build it, and concurrent callers wait for THAT build
        """
        mark, rows, mat = self._state
        if mark >= 0:
            if self._budget is not None:
                self._budget.touch(self._budget_key)   # a hit is recency
            if time.monotonic() - self._at >= self.ttl_s:
                self._refresh()
            return rows, mat

        with self._build_lock:
            mark, rows, mat = self._state
            if mark >= 0:                 # built while we waited on the lock
                return rows, mat
            self._build()
        _, rows, mat = self._state
        return rows, mat

    def warm(self) -> tuple[bool, int]:
        """Build, grow or leave alone. The warmer calls this so a request never pays
        for a cold matrix."""
        with self._build_lock:
            self._bring_current()
        return self.footprint()

    def _refresh(self) -> None:
        """Probe the watermark and append if it moved, off the request path, at most
        one at a time."""
        with self._flag_lock:
            if (self._refreshing
                    or time.monotonic() - self._built_at < self.refresh_after_s):
                return
            self._refreshing = True

        def run():
            try:
                with self._build_lock:
                    self._bring_current()
            except Exception:      # noqa: BLE001 -- a stale matrix beats none
                pass
            finally:
                with self._flag_lock:
                    self._refreshing = False
                release = getattr(self.store, "release", None)
                if release:
                    release()      # a per-thread handle must not outlive it

        threading.Thread(target=run, name="warm-frames", daemon=True).start()

    def _bring_current(self) -> None:
        """Absent or overdue -> a full read; otherwise append what is above our
        watermark. Caller holds `_build_lock`."""
        mark, _, _ = self._state
        if mark < 0:
            self._build()
        elif time.monotonic() - self._full_at >= self.rebuild_after_s:
            # nothing deleted, nothing to rebuild; otherwise overdue reads the store,
            # never the snapshot
            if self._nothing_deleted():
                self._full_at = time.monotonic()
            else:
                self._build(snapshot=False)
        else:
            stored = self.store.observation_vector_watermark("image")
            if stored != mark:
                self._extend(stored)
        self._at = self._built_at = time.monotonic()

    def _nothing_deleted(self) -> bool:
        """Appends taken, does the store hold exactly the frames we hold? Only at
        stride 1: a thinned matrix cannot be counted against the store, and unknown
        is a full read. Caller holds `_build_lock`."""
        if self.stride != 1:
            return False
        try:
            mark = self._state[0]
            stored = self.store.observation_vector_watermark("image")
            if stored != mark:
                self._extend(stored)
            return self.store.observation_vector_count("image") == len(self._state[1])
        except Exception:      # noqa: BLE001 -- unknown means read it all
            return False

    def _snapshot_key(self) -> str:
        return f"image-s{self.stride}"

    def _load_snapshot(self) -> bool:
        """The last process's frame matrix at this stride, extended from its
        watermark. Caller holds `_build_lock`. -> whether one was loaded."""
        got = snapshot.load(self._snapshots, self._snapshot_key(), {"stride": self.stride})
        if got is None:
            return False
        rows_arr, mat_view, meta = got
        n, dim = mat_view.shape
        if self._budget is not None:
            self._budget.release(self._budget_key)
        backing = np.empty((_capacity(n), dim), dtype=MATRIX_DTYPE)
        backing[:n] = mat_view
        rows = [(int(c), float(t)) for c, t in rows_arr.tolist()]
        mark = int(meta["mark"])
        self._backing = backing
        self._recent = set()
        self._state = (mark, rows, backing[:n])
        now = time.monotonic()
        age = max(0.0, time.time() - float(meta.get("saved_at") or 0.0))
        self._at = self._built_at = now
        self._full_at = now - min(age, self.rebuild_after_s)
        if self._budget is not None:
            self._budget.hold(self._budget_key, int(backing.nbytes), self.drop)
        stored = self.store.observation_vector_watermark("image")
        if stored != mark:
            self._extend(stored)
        self._log(f"  vectors:keyframe {n:,} rows from snapshot, {len(self._state[1]) - n:,} appended since")
        return True

    def _save_snapshot(self) -> None:
        if not self._snapshots:
            return
        with self._flag_lock:
            if self._saving:
                return
            self._saving = True
        mark, rows, view = self._state
        key = self._snapshot_key()

        def run():
            try:
                snapshot.save(self._snapshots, key, np.asarray(rows, dtype=np.float64), view,
                              {"stride": self.stride, "mark": int(mark)})
                self._saved_at = time.monotonic()
            except Exception as exc:      # noqa: BLE001 -- a snapshot is a convenience
                self._log(f"  vectors:keyframe snapshot not written: {exc}")
            finally:
                with self._flag_lock:
                    self._saving = False
        if self._snapshot_async:
            threading.Thread(target=run, name="snapshot-frames", daemon=True).start()
        else:
            run()

    def _build(self, snapshot: bool = True) -> None:
        """Read the whole matrix and swap it in. Caller holds `_build_lock`.
        `snapshot=False` is the overdue full read, from the store."""
        if snapshot and self._snapshots and self._load_snapshot():
            return
        # The COUNT sizes the array, once per full read. It is not the probe.
        count = self.store.observation_vector_count("image")
        mark = self.store.observation_vector_watermark("image")
        if self._budget is not None:
            # Release first, so the budget does not evict another matrix to make room
            # for bytes this call is about to free.
            self._budget.release(self._budget_key)
        rows, mat, n, recent = _read_matrix(
            self.store, count // self.stride + 1,
            lambda o: (o.content_id, float(o.start_pos)), mark,
            keep=self._keep)
        self._backing = mat
        self._recent = recent
        # One assignment, so no reader sees rows and matrix disagree.
        self._state = (mark, rows, mat[:n] if mat is not None
                       else np.zeros((0, 0), dtype=MATRIX_DTYPE))
        self._at = self._built_at = self._full_at = time.monotonic()
        if self._budget is not None and mat is not None:
            self._budget.hold(self._budget_key, int(mat.nbytes), self.drop)
        if n:
            self._save_snapshot()

    def _keep(self, obs) -> bool:
        """Whether this frame is one of the resident `stride`th, by its ordinal over
        the sampling interval."""
        if self.stride <= 1:
            return True
        return int(round(float(obs.start_pos) / _INTERVAL_S)) % self.stride == 0

    def _extend(self, stored: int) -> None:
        """Append the frames above our watermark. Caller holds `_build_lock`."""
        mark, rows, view = self._state
        new_rows, vecs = [], []
        for obs, vec in self.store.iter_observations(modality="image",
                                                     with_embedding=True,
                                                     after=mark):
            if vec is None or obs.id in self._recent or not self._keep(obs):
                continue
            new_rows.append((obs.content_id, float(obs.start_pos)))
            vecs.append(vec)
        self._recent = set()
        if not vecs:
            self._state = (stored, rows, view)
            return
        n, k, dim = len(rows), len(vecs), len(vecs[0])
        backing = self._backing
        if backing is None or view.size == 0 or n + k > len(backing) \
                or backing.shape[1] != dim:
            grow = max(k, n // 8, 4096)
            fresh = np.empty((n + grow, dim), dtype=MATRIX_DTYPE)
            if view.size:
                fresh[:n] = view
            backing = self._backing = fresh
        backing[n:n + k] = np.asarray(vecs, dtype=MATRIX_DTYPE)
        if self._budget is not None:
            self._budget.release(self._budget_key)
            self._budget.hold(self._budget_key, int(backing.nbytes), self.drop)
        self._state = (stored, rows + new_rows, backing[:n + k])
        if time.monotonic() - self._saved_at >= self.snapshot_interval_s:
            self._save_snapshot()


def _read_matrix(store, count, key, mark=-1, keep=None):
    """Every image vector into ONE array, filled in place.
    -> (rows, backing, n, ids read above `mark`)

    Not collect, `np.stack`, `astype`: that holds three copies of the archive at
    once. `count` sizes the allocation with headroom, but it is a bound, not a
    promise: the array grows if the iterator outruns it. Rows above `mark` landed
    during the read; the first append meets them again and must skip them.
    """
    rows, mat, n, recent = [], None, 0, set()
    for observation, vec in store.iter_observations(modality="image",
                                                    with_embedding=True):
        if vec is None or (keep is not None and not keep(observation)):
            continue
        if mat is None:
            # MATRIX_DTYPE: see its note
            mat = np.empty((_capacity(count), len(vec)), dtype=MATRIX_DTYPE)
        elif n == len(mat):
            mat = np.concatenate([mat, np.empty_like(mat[:max(n // 8, 1)])])
        mat[n] = vec
        rows.append(key(observation))
        n += 1
        if observation.id > mark:
            recent.add(observation.id)
    return rows, mat, n, recent


def _capacity(count: int) -> int:
    """Rows to allocate for `count` known rows: a tenth again, never fewer than
    a thousand."""
    return max(int(count), 1) + max(int(count) // 10, 1024)


# The sampling interval keyframes were taken at, for the resident stride's
# ordinal. The frames stage reads the same value from config.frames.interval_s.
_INTERVAL_S = 5.0

# float32, not float16: numpy has no BLAS path for half precision, and the
# per-query upcast on the production CPU costs seconds a search.
MATRIX_DTYPE = np.float32

# Rows converted to float32 per step when scoring a half-precision matrix.
SCORE_CHUNK = 131_072


def score(matrix, query: "np.ndarray") -> "np.ndarray":
    """matrix @ query, in float32. One BLAS call for a float32 matrix; a
    half-precision one is converted a chunk at a time, never as a whole."""
    q = np.asarray(query, dtype=np.float32)
    if matrix.dtype == np.float32:
        return matrix @ q
    out = np.empty(len(matrix), dtype=np.float32)
    for i in range(0, len(matrix), SCORE_CHUNK):
        block = matrix[i:i + SCORE_CHUNK]
        out[i:i + len(block)] = (block.astype(np.float32, copy=False) @ q)
    return out


def presence_mask(rows, spans) -> np.ndarray:
    """Which rows fall inside `spans` ((content_id, start, end) triples, the
    stretches one person is on screen), as a boolean over the matrix rows.

    Checked against the running maximum of the ends: overlapping tracks would
    otherwise hide a frame under the second of two overlaps.
    """
    n = len(rows)
    mask = np.zeros(n, dtype=bool)
    if not n or not spans:
        return mask
    cids = np.fromiter((r[0] for r in rows), dtype=np.int64, count=n)
    secs = np.fromiter((r[1] for r in rows), dtype=np.float64, count=n)
    by_content: dict[int, list[tuple[float, float]]] = {}
    for cid, s, e in spans:
        by_content.setdefault(int(cid), []).append((float(s), float(e)))
    order = np.argsort(cids, kind="stable")
    sorted_cids = cids[order]
    for cid, ranges in by_content.items():
        lo = int(np.searchsorted(sorted_cids, cid, "left"))
        hi = int(np.searchsorted(sorted_cids, cid, "right"))
        if lo == hi:
            continue
        idx = order[lo:hi]
        ranges.sort()
        starts = np.asarray([r[0] for r in ranges], dtype=np.float64)
        ends = np.maximum.accumulate(np.asarray([r[1] for r in ranges], dtype=np.float64))
        j = np.searchsorted(starts, secs[idx], "right") - 1
        inside = (j >= 0) & (secs[idx] <= ends[np.clip(j, 0, len(ends) - 1)])
        mask[idx[inside]] = True
    return mask


def search(store, engine, text: str, limit: int = 24,
           cache: FrameCache | None = None, within=None) -> list[dict]:
    """Keyframes whose picture best matches `text`, best first.

    `within`, a boolean over the rows, restricts the ranking. Every hit carries
    `z`, its score in standard deviations above the mean of the frames considered:
    the raw cosine is flat across queries, so `z` is what a page can call weak.

    The query is encoded FIRST: encoding is the cheap half and the half that
    fails, and it must fail before a multi-GB matrix is built.
    """
    query = encode_query(engine, text)
    return rank(store, query, limit=limit, cache=cache, within=within)


def rank(store, query, limit: int = 24, cache: FrameCache | None = None,
         within=None) -> list[dict]:
    """Keyframes nearest `query`, a vector already in the keyframe space. Both
    towers share one space, so a picture's vector ranks like a text's."""
    query = np.asarray(query, dtype=np.float32)
    rows, matrix = (cache or FrameCache(store)).matrix()
    if not len(rows):
        return []
    scores = score(matrix, query)
    if within is not None:
        within = np.asarray(within, dtype=bool)
        if len(within) != len(scores):
            raise ValueError("`within` must have one entry per frame")
        if not within.any():
            return []
        mean, sd = float(scores[within].mean()), float(scores[within].std())
        scores = np.where(within, scores, -np.inf)
        limit = min(limit, int(within.sum()))
    else:
        mean, sd = float(scores.mean()), float(scores.std())
    # argpartition, not argsort: only the best `limit` are read. The re-sort is
    # deliberate: argpartition's order is arbitrary by contract.
    top = np.argpartition(-scores, min(limit, len(scores) - 1))[:limit]
    out = []
    for i in top[np.argsort(-scores[top])]:
        content_id, seconds = rows[i]
        s = float(scores[i])
        out.append({"content_id": content_id, "seconds": seconds, "score": s,
                    "z": round((s - mean) / sd, 2) if sd > 0 else 0.0})
    return out


def vector_at(cache: FrameCache, content_id: int, seconds: float):
    """The resident vector of the frame nearest `seconds` in one content, and
    that frame's time, or None when the content has no resident frame.

    Nearest rather than exact: with a stride above 1 the frame asked about may
    not be held, and its neighbour is the same shot."""
    rows, matrix = cache.matrix()
    best, gap = -1, float("inf")
    for i, (cid, secs) in enumerate(rows):
        if cid == content_id and abs(secs - seconds) < gap:
            best, gap = i, abs(secs - seconds)
    if best < 0:
        return None
    return np.asarray(matrix[best], dtype=np.float32), rows[best][1]
