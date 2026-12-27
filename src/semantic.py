"""Semantic recall over what was said: find a moment from a paraphrase of it.

INDEX AND QUERY MUST USE THE SAME ENCODER: a query encoded by a different model
returns ranked, confident nonsense rather than an error. Editing `embed.model`
re-points the query encoder while leaving every stored vector untouched, so
`encoder_status` compares intent against what the store says was written, and
`search` refuses rather than rank nonsense.

Brute-force cosine, deliberately: one matmul over a resident matrix.
"""
import threading
import time

import numpy as np

from . import snapshot


class EncoderMismatch(RuntimeError):
    """The stored vectors were written by a different model than a query would be
    encoded with. Fatal on purpose: the alternative is a ranked list that looks
    exactly like a working one.
    """


def encoder_name(cfg) -> str:
    """The short model name `embed` records on every vector it writes. Defined once
    so the writer and the reader cannot drift apart.
    """
    return cfg.section("embed")["model"].split("/")[-1]


# The `embed` keys that define the SPACE: they cross to the engine as TextConfig
# and ride on every text unit.
ENCODER_KEYS = ("model", "query_prefix", "passage_prefix", "dims")


def encoder_spec(cfg) -> dict:
    """The encoder as this host configures it, for an engine to embed with.

    Carried in every `text_vectors` / `section_vectors` payload so the node is told
    (and `persist` refuses anything else), and so the payload, which is the unit's
    input digest, changes when the model does.
    """
    section = cfg.section("embed")
    return {k: section[k] for k in ENCODER_KEYS if section.get(k) is not None}


def serving_name(cfg) -> str:
    """The encoder a QUERY encodes with: `embed.serve` when set, else `embed.model`.

    `serve` keeps queries in the old, complete space while the archive is re-embedded
    under the new model; `search` refuses a space with no vectors, so one name would
    take `similar` down for the whole re-embed. Only the read path consults it.
    """
    section = cfg.section("embed")
    return (section.get("serve") or section["model"]).split("/")[-1]


def serving_spec(cfg) -> dict | None:
    """What to hand the engine for a query: None when serving and writing are the
    same model, else the serving model by name, at its full width.
    """
    section = cfg.section("embed")
    serve = section.get("serve")
    if not serve or serve.split("/")[-1] == section["model"].split("/")[-1]:
        return None
    return {"model": serve}


def encoder_status(store, cfg, modality: str = "text", counts=None) -> dict:
    """What wrote the stored vectors, against what a query would use now.

        want      the encoder queries encode with (`serving_name`)
        writing   the encoder new vectors are written with (`encoder_name`)
        matching  vectors this query can actually rank
        other     [(model, count)] written by something else, unrankable now
        total     every segment vector in the workspace
    """
    want = serving_name(cfg)
    # `counts` IS this query, memoized by the caller's cache
    have = counts if counts is not None else store.segment_vector_models(modality)
    return {"want": want, "writing": encoder_name(cfg),
            "matching": sum(n for m, n in have if m == want),
            "other": [(m, n) for m, n in have if m != want],
            "total": sum(n for _, n in have)}


def rankability(cache, cfg) -> dict | None:
    """How many stored segment vectors a query here can rank, and how many it
    cannot, from what the cache already counted; None until it has.

    `matching == 0` with `total > 0` means every `similar` answers 503: the number
    an alert watches.
    """
    counts = getattr(cache, "models_if_known", lambda: None)()
    if counts is None:
        return None
    status = encoder_status(None, cfg, counts=counts)
    return {"rankable": status["matching"],
            "foreign": sum(n for _, n in status["other"]),
            "want": status["want"]}


def encode_query(engine, cfg, text: str) -> np.ndarray:
    """Query string -> unit vector in the segment embedding space, through the same
    embedder the embed stage writes with (the serving model during an encoder
    change).
    """
    spec = serving_spec(cfg)
    out = engine.embed_texts([text], kind="query", encoder=spec) if spec else \
        engine.embed_texts([text], kind="query")
    return np.asarray(out.vectors[0], dtype=np.float32)


class ReadingCache:
    """Every reading vector, resident. Deliberately simpler than `VectorCache`: the
    reading space is small and rebuilds in under a second, so a TTL and a lock are
    the whole of it.
    """

    def __init__(self, store, ttl_s: float = 60.0):
        self.store = store
        self.ttl_s = ttl_s
        self._state: tuple = (None, [], np.zeros((0, 0), dtype=np.float32))
        self._at = 0.0
        self._lock = threading.Lock()

    def matrix(self, model: str):
        cached, ids, mat = self._state
        if cached == model and time.monotonic() - self._at < self.ttl_s:
            return ids, mat
        with self._lock:
            cached, ids, mat = self._state
            if cached == model and time.monotonic() - self._at < self.ttl_s:
                return ids, mat
            ids, rows = [], []
            for reading_id, vec in self.store.iter_reading_vectors(model):
                ids.append(reading_id)
                rows.append(np.asarray(vec, dtype=np.float32))
            mat = (np.vstack(rows) if rows
                   else np.zeros((0, 0), dtype=np.float32))
            self._state = (model, ids, mat)
            self._at = time.monotonic()
            return ids, mat

    def footprint(self) -> tuple[bool, int]:
        cached, _, mat = self._state
        return cached is not None, int(mat.nbytes)


def locate_in_section(store, vectors, section: dict, query: "np.ndarray",
                      model: str) -> dict | None:
    """The best MOMENT inside a section, for this query.

    A reading finds the stretch, not where to press play, and readings rarely carry
    timestamps, so the moment comes from the section's own segments ranked against
    the same query vector, sliced from the resident matrix.
    """
    ids, mat = vectors.matrix(model)
    if not len(ids) or mat.shape[1] != query.shape[0]:
        return None
    # The cache's index may run AHEAD of the view a reader holds, never behind; the
    # bounds check below makes ahead safe. Only a cache without one is rebuilt here.
    where = getattr(vectors, "_index", None)
    if where is None or len(where) < len(ids):
        where = {sid: i for i, sid in enumerate(ids)}
        vectors._index = where
    rows = store.segments_in_range(section["content_id"],
                                   float(section["start_pos"]),
                                   float(section["end_pos"]))
    # `i < len(mat)`: a reader holding the previous view may see a row it does not have
    picks = [(r, where[r["observation_id"]]) for r in rows
             if r.get("observation_id") in where and where[r["observation_id"]] < len(mat)]
    if not picks:
        return None
    scores = mat[[i for _, i in picks]] @ query
    best = int(np.argmax(scores))
    row = picks[best][0]
    return {"seconds": float(row.get("start_pos") or 0.0),
            "text": row.get("text"), "score": float(scores[best]),
            "who": row.get("speaker"), "who_verified": row.get("speaker_verified")}


def search_readings(store, engine, cfg, text: str, limit: int = 20,
                    cache: "ReadingCache | None" = None) -> list[dict]:
    """Readings closest to the query, each with the stretch it accounts for.

    A different question from `search` (a stretch, not an utterance). Deliberately
    NOT blended with the segment space: the two score scales are not calibrated
    against each other.
    """
    want = serving_name(cfg)
    ids, mat = (cache or ReadingCache(store)).matrix(want)
    if not len(ids):
        return []
    query = encode_query(engine, cfg, text)
    if mat.shape[1] != query.shape[0]:
        raise EncoderMismatch(
            f"readings are {mat.shape[1]}-dimensional and this query encodes "
            f"to {query.shape[0]}: they are different spaces, not a near miss")
    scores = mat @ query
    top = np.argsort(-scores)[:max(1, int(limit))]
    by_id = {s["id"]: s for s in store.readings_by_id([ids[i] for i in top])}
    out = []
    for i in top:
        row = by_id.get(ids[i])
        if row:
            # the query vector rides along, so locating the moment does not encode it twice
            out.append({**row, "score": float(scores[i]), "_query": query})
    return out


def search(store, engine, cfg, text: str, limit: int = 20,
           speaker: str | None = None, filters: dict | None = None,
           min_score: float = 0.0, cache: "VectorCache | None" = None,
           report: dict | None = None) -> list[dict]:
    """Segments most similar in MEANING to `text`, best first.

    Returns the keyword path's flat documents plus `score`. `filters` takes the keys
    of `SearchIndex.query`; `speaker` is merged in. Without a cache (the CLI) the
    store filters before ranking; WITH one the whole matrix is ranked and the ranked
    list walked, because the store path streams every matching vector per request.
    `report`, if given, receives `walked` and `capped`.
    """
    filters = dict(filters or {})
    if speaker:
        filters["speaker"] = speaker

    status = encoder_status(store, cfg,
                            counts=cache.models("text") if cache else None)
    if status["total"] and not status["matching"]:
        raise EncoderMismatch(
            f"every stored text vector was written by "
            f"{', '.join(m for m, _ in status['other'])}, but a query here "
            f"encodes with {status['want']}. Re-run the embed stage, or put "
            f"the old model back in config.embed.model.")

    query = encode_query(engine, cfg, text)

    if cache is not None:
        ids, matrix = cache.matrix(status["want"])
        if not len(ids):
            return []
        scores = matrix @ query
        if not any(filters.values()):
            return _rank(store, ids, scores, limit, min_score, filters)
        s = cfg.section("search") if hasattr(cfg, "section") else {}
        return _walk(store, ids, scores, limit, min_score, filters,
                     cap=int(s.get("similar_filter_cap", 20000)),
                     step=int(s.get("similar_filter_step", 1000)), report=report)

    ids, vectors = [], []
    # Pinned to the configured encoder: a partly re-embedded corpus holds two
    # incompatible spaces, and scores from the wrong one are meaningless.
    for segment_id, vec in store.iter_segment_vectors(
            "text", model=status["want"], filters=filters):
        ids.append(segment_id)
        vectors.append(vec)
    if not ids:
        return []

    scores = np.stack(vectors) @ query
    return _rank(store, ids, scores, limit, min_score, filters)


def _rank(store, ids, scores, limit, min_score, filters) -> list[dict]:
    # The best `limit`, not a full ordering; the partition is re-sorted because its
    # order is arbitrary by contract.
    top = np.argpartition(-scores, min(limit, len(scores) - 1))[:limit]
    order = top[np.argsort(-scores[top])]
    docs = {d["observation_id"]: d for d in store.segments_by_id(ids[i] for i in order)}
    out = []
    for i in order:
        doc = docs.get(ids[i])
        if doc is None or scores[i] < min_score:
            continue
        # The store's speaker predicate is a superset; confirm against the document, which
        # is what the caller is shown.
        want_speaker = filters.get("speaker")
        if want_speaker:
            wanted = {w.lower() for w in ([want_speaker] if isinstance(want_speaker, str) else want_speaker)}
            if (doc.get("speaker") or "").lower() not in wanted:
                continue
        doc = dict(doc)
        doc["score"] = float(scores[i])
        out.append(doc)
    return out


def _keep(doc: dict, filters: dict) -> bool:
    """Whether a document passes the speaker and year filters.

    Speaker: SETTLED only (`speaker_verified`). The display informs, the filter
    asserts: a guess must not claim a moment for a name.
    """
    want = filters.get("speaker")
    if want:
        names = {w.lower() for w in ([want] if isinstance(want, str) else want)}
        if not doc.get("speaker_verified") or (doc.get("speaker") or "").lower() not in names:
            return False
    when = str(doc.get("published_at") or "")[:4]
    if filters.get("year_from") or filters.get("year_to"):
        if not when.isdigit():
            return False
        y = int(when)
        if filters.get("year_from") and y < int(filters["year_from"]):
            return False
        if filters.get("year_to") and y > int(filters["year_to"]):
            return False
    return True


def _walk(store, ids, scores, limit, min_score, filters, cap: int, step: int,
          report: dict | None = None) -> list[dict]:
    """Best-first through the ranked list, keeping what passes the filter, in chunks
    of `step` ids, until `limit` are kept or `cap` candidates were looked at. When
    the cap stops it the caller is told `capped`, so a page can say "fewer than
    asked".
    """
    n = min(cap, len(scores))
    top = np.argpartition(-scores, n - 1)[:n] if n < len(scores) else np.arange(len(scores))
    order = top[np.argsort(-scores[top])]
    out: list[dict] = []
    walked = 0
    for start in range(0, len(order), step):
        chunk = order[start:start + step]
        # below the floor everything after is too, since the walk is best-first
        if scores[chunk[0]] < min_score:
            break
        docs = {d["observation_id"]: d for d in store.segments_by_id(ids[i] for i in chunk)}
        for i in chunk:
            walked += 1
            if scores[i] < min_score:
                break
            doc = docs.get(ids[i])
            if doc is None or not _keep(doc, filters):
                continue
            doc = dict(doc)
            doc["score"] = float(scores[i])
            out.append(doc)
            if len(out) >= limit:
                break
        if len(out) >= limit:
            break
    if report is not None:
        report["walked"] = walked
        # capped = the page is not full AND the cap, not the corpus, stopped the walk
        report["capped"] = len(out) < limit and walked >= n and n < len(scores)
    return out


class VectorCache:
    """The whole text-vector matrix, held in memory across queries. Opt-in, because a
    CLI process answers one query and exits.

    GROWN, not rebuilt: the probe is a watermark (the highest segment id with a
    vector) and a refresh appends the rows above it. A full read happens when the
    matrix is absent and on a slow cadence (`rebuild_after_s`), which is what picks
    up deletions; a row whose segment is gone is dropped by `_rank`, costing a slot,
    not a wrong answer.
    """

    def __init__(self, store, ttl_s: float = 3600.0, budget=None,
                 budget_key: str = "text", refresh_after_s: float = 120.0,
                 rebuild_after_s: float = 6 * 3600.0, snapshot_dir=None,
                 snapshot_interval_s: float = 600.0, snapshot_async: bool = True,
                 log=print):
        self.store = store
        # Kept on disk between processes: a restart loads the last build and appends from
        # its watermark instead of a long store read. None = off.
        self._snapshots = str(snapshot_dir) if snapshot_dir else None
        self.snapshot_interval_s = snapshot_interval_s
        self._snapshot_async = snapshot_async
        self._saving = False
        self._saved_at = 0.0
        self._log = log
        # How long `models()` (an expensive GROUP BY) is believed. It changes only when
        # the embed model does.
        self.ttl_s = ttl_s
        # ONE tuple, replaced in a single assignment: (model, watermark, ids, matrix).
        # Separate attributes let a reader get new ids against the old matrix, a WRONG
        # answer. The matrix is a prefix VIEW of `_backing`, which carries headroom so an
        # append writes past every published view instead of copying.
        self._state: tuple = (None, -1, [], np.zeros((0, 0), dtype=np.float32))
        self._backing = None
        # segment id -> row, kept current by `_build` and `_extend`. Ahead of a published
        # view for the instant between an append and its publish, never behind.
        self._index: dict = {}
        # segment ids read during a full build that were ABOVE its watermark: the first
        # append reads them again, and must not add them twice
        self._recent: set = set()
        self._counts = None
        self._counted_at = 0.0
        self._counts_lock = threading.Lock()
        self._counting = False
        self._built_at = 0.0       # when the store was last asked what moved
        self._full_at = 0.0        # when the matrix was last read in full
        # `_build_lock` is held for the whole build, so concurrent callers wait for THAT
        # build rather than start an identical one. `_flag_lock` is held for a few
        # instructions, so asking "is a refresh running" never queues behind one.
        self._build_lock = threading.Lock()
        self._flag_lock = threading.Lock()
        self._refreshing = False
        # Without this floor every request under a moving corpus would start a thread.
        self.refresh_after_s = refresh_after_s
        self.rebuild_after_s = rebuild_after_s
        # The budget bounds the SUM of this and every other resident matrix. None means
        # unbounded, right for a CLI process.
        self._budget = budget
        self._budget_key = budget_key

    def drop(self) -> int:
        """Let the matrix go. -> the bytes released.

        Clearing the MODEL makes the next `matrix` call rebuild: a dropped matrix must
        read as absent (which blocks), not as current-and-empty or stale.
        """
        freed = int(self._backing.nbytes) if self._backing is not None else 0
        self._state = (None, -1, [], np.zeros((0, 0), dtype=np.float32))
        self._backing = None
        self._index = {}
        self._recent = set()
        return freed

    def footprint(self) -> tuple[bool, int]:
        """Whether the matrix is resident, and how many bytes it ranks. Reads, never
        builds.
        """
        _, mark, _, mat = self._state
        return mark >= 0, int(mat.nbytes)

    def models(self, modality: str = "text"):
        """Memoised `segment_vector_models`, and never on the request path after the
        first call: the GROUP BY is very slow on a large archive and its answer changes
        only with the embed model. Serve what we have, refresh behind the caller, block
        only when there is nothing to serve.
        """
        now = time.monotonic()
        if self._counts is not None:
            if now - self._counted_at > self.ttl_s:
                self._refresh_counts(modality)
            return self._counts
        with self._counts_lock:
            if self._counts is None:
                self._counts = self.store.segment_vector_models(modality)
                self._counted_at = time.monotonic()
        return self._counts

    def models_if_known(self):
        """The memoised census, or None before the first count has landed. For a scrape:
        it must never force the GROUP BY.
        """
        return self._counts

    def _refresh_counts(self, modality: str) -> None:
        with self._flag_lock:
            if self._counting:
                return
            self._counting = True

        def run():
            try:
                with self._counts_lock:
                    self._counts = self.store.segment_vector_models(modality)
                    self._counted_at = time.monotonic()
            except Exception:  # noqa: BLE001 (stale counts beat none)
                pass
            finally:
                with self._flag_lock:
                    self._counting = False
                release = getattr(self.store, "release", None)
                if release:
                    release()
        threading.Thread(target=run, name="count-vectors", daemon=True).start()

    def matrix(self, model: str):
        """The matrix to rank against, WITHOUT waiting for a refresh.

            fresh   -> the matrix
            stale   -> the matrix NOW, and a refresh behind the request
            absent  -> build it; concurrent callers wait for THAT build

        Nothing here asks the store anything: the clock decides whether to look, and the
        looking happens behind the request.
        """
        cached_model, _, ids, mat = self._state
        if cached_model == model:
            if self._budget is not None:
                self._budget.touch(self._budget_key)
            if time.monotonic() - self._built_at >= self.refresh_after_s:
                self._refresh(model)
            return ids, mat
        # Absent: nothing to serve for this model, so this one waits.
        with self._build_lock:
            cached_model, _, ids, mat = self._state
            if cached_model == model:      # built while we waited on the lock
                if self._budget is not None:
                    self._budget.touch(self._budget_key)
                return ids, mat
            return self._build(model)

    def warm(self, model: str) -> tuple[bool, int]:
        """Build, grow or leave alone, in the CALLER's thread. -> `footprint()`.

        For the warmer, which is already a background thread: through `matrix` it would
        serve itself a stale array and spawn a second thread.
        """
        with self._build_lock:
            self._bring_current(model)
        return self.footprint()

    def _refresh(self, model: str) -> None:
        with self._flag_lock:
            if (self._refreshing
                    or time.monotonic() - self._built_at < self.refresh_after_s):
                return
            self._refreshing = True

        def run():
            try:
                with self._build_lock:
                    self._bring_current(model)
            except Exception:  # noqa: BLE001 (a stale matrix beats none)
                pass
            finally:
                with self._flag_lock:
                    self._refreshing = False
                # The store handle is per thread; a thread that ends without releasing it leaks a
                # connection slot.
                release = getattr(self.store, "release", None)
                if release:
                    release()

        threading.Thread(target=run, name="warm-vectors", daemon=True).start()

    def _bring_current(self, model: str) -> None:
        """Absent or overdue -> a full read. Otherwise append what is above our
        watermark. Caller holds `_build_lock`.
        """
        cached_model, mark, _, _ = self._state
        if cached_model != model:
            self._build(model)
            return
        if time.monotonic() - self._full_at >= self.rebuild_after_s:
            # A full read exists only to drop rows the store deleted. When the store holds
            # exactly our rows it would rebuild the same matrix, at the cost of a second full
            # copy in memory.
            if self._nothing_deleted(model):
                self._full_at = self._built_at = time.monotonic()
                return
            # Overdue means the STORE, never the snapshot: loading a snapshot stamps the clock
            # with its age, so an old one would be re-read from disk again and again.
            self._build(model, snapshot=False)
            return
        stored = self.store.segment_vector_watermark("text", model=model)
        if stored != mark:
            self._extend(model, stored)
        self._built_at = time.monotonic()

    def _nothing_deleted(self, model: str) -> bool:
        """Bring the matrix up to the store's watermark, then say whether the store
        holds exactly as many rows of this model as we do. Caller holds `_build_lock`.
        A failed count is a full read.
        """
        _, mark, _, _ = self._state
        try:
            stored = self.store.segment_vector_watermark("text", model=model)
            if stored != mark:
                self._extend(model, stored)
            held = len(self._state[2])
            return dict(self.store.segment_vector_models("text")).get(model) == held
        except Exception:  # noqa: BLE001 (unknown means read it all)
            return False

    def _snapshot_key(self, model: str) -> str:
        return f"text-{model.split('/')[-1]}"

    def _load_snapshot(self, model: str):
        """The last process's matrix for `model`, extended from its watermark, or None.
        Caller holds `_build_lock`.
        """
        got = snapshot.load(self._snapshots, self._snapshot_key(model), {"model": model})
        if got is None:
            return None
        ids_arr, mat_view, meta = got
        n, dim = mat_view.shape
        if self._budget is not None:
            self._budget.release(self._budget_key)
        # into our own backing, with headroom for appends
        backing = np.empty((_capacity(n), dim), dtype=np.float32)
        backing[:n] = mat_view
        ids = [int(i) for i in ids_arr.tolist()]
        mark = int(meta["mark"])
        self._backing = backing
        self._recent = set()
        self._index = {sid: i for i, sid in enumerate(ids)}
        self._state = (model, mark, ids, backing[:n])
        now = time.monotonic()
        # The full-read cadence counts from when the snapshot was TAKEN, so an old snapshot
        # still meets the store's deletions within rebuild_after_s.
        age = max(0.0, time.time() - float(meta.get("saved_at") or 0.0))
        self._built_at = now
        self._full_at = now - min(age, self.rebuild_after_s)
        if self._budget is not None:
            self._budget.hold(self._budget_key, int(backing.nbytes), self.drop)
        stored = self.store.segment_vector_watermark("text", model=model)
        if stored != mark:
            self._extend(model, stored)
        _, _, ids_now, view_now = self._state
        self._log(f"  vectors:text {n:,} rows from snapshot, {len(ids_now) - n:,} appended since")
        return ids_now, view_now

    def _save_snapshot(self) -> None:
        """Write the published matrix under its model's key; at most one write at a time.
        The view is a prefix of `_backing` that appends never touch, so a background
        thread can write it while the cache keeps growing.
        """
        if not self._snapshots:
            return
        with self._flag_lock:
            if self._saving:
                return
            self._saving = True
        model, mark, ids, view = self._state
        key = self._snapshot_key(model)

        def run():
            try:
                snapshot.save(self._snapshots, key, np.asarray(ids, dtype=np.int64), view,
                              {"model": model, "mark": int(mark)})
                self._saved_at = time.monotonic()
            except Exception as exc:  # noqa: BLE001 (a snapshot is a convenience)
                self._log(f"  vectors:text snapshot not written: {exc}")
            finally:
                with self._flag_lock:
                    self._saving = False
        if self._snapshot_async:
            threading.Thread(target=run, name="snapshot-vectors", daemon=True).start()
        else:
            run()

    def _build(self, model: str, snapshot: bool = True):
        """Read the whole matrix and swap it in. Caller holds `_build_lock`.
        `snapshot=False` is the overdue full read: from the store, whatever is on disk.
        """
        if snapshot and self._snapshots:
            loaded = self._load_snapshot(model)
            if loaded is not None:
                return loaded
        # Sized from the memoised model count (a bound, not a promise), never from a fresh
        # GROUP BY.
        count = dict(self.models("text")).get(model, 0)
        # The watermark BEFORE the read: rows landing during it are read again by the
        # first append, and `_recent` is how that append knows which it already has.
        mark = self.store.segment_vector_watermark("text", model=model)
        if self._budget is not None:
            # Release before building, or the budget would evict someone else to make room for
            # memory that is being freed anyway.
            self._budget.release(self._budget_key)
        # Filled in place into a destination allocated once with headroom: stacking a list
        # of small arrays holds the archive twice.
        ids, mat, n, recent = [], None, 0, set()
        for segment_id, vec in self.store.iter_segment_vectors("text", model=model):
            if mat is None:
                mat = np.empty((_capacity(count), len(vec)), dtype=np.float32)
            elif n == len(mat):
                mat = np.concatenate([mat, np.empty_like(mat[:max(n // 8, 1)])])
            mat[n] = vec
            ids.append(segment_id)
            n += 1
            if segment_id > mark:
                recent.add(segment_id)
        matrix = (mat[:n] if mat is not None
                  else np.zeros((0, 0), dtype=np.float32))
        self._backing = mat
        self._recent = recent
        self._index = {sid: i for i, sid in enumerate(ids)}
        # ONE assignment: a reader sees the whole old pair or the whole new one.
        self._state = (model, mark, ids, matrix)
        self._built_at = self._full_at = time.monotonic()
        if self._budget is not None and mat is not None:
            self._budget.hold(self._budget_key, int(mat.nbytes), self.drop)
        if n:
            self._save_snapshot()
        return ids, matrix

    def _extend(self, model: str, stored: int) -> None:
        """Append the rows above our watermark. Caller holds `_build_lock`.

        Writes land in `_backing` beyond every published view, then ONE assignment
        publishes a longer view with a NEW ids list, so a reader holding the previous
        tuple keeps a list and a view of the same length.
        """
        _, mark, ids, view = self._state
        new_ids, rows = [], []
        for segment_id, vec in self.store.iter_segment_vectors(
                "text", model=model, after=mark):
            if segment_id in self._recent:
                continue
            new_ids.append(segment_id)
            rows.append(vec)
        self._recent = set()
        if not rows:
            self._state = (model, stored, ids, view)
            return
        n, k, dim = len(ids), len(rows), len(rows[0])
        backing = self._backing
        if backing is None or view.size == 0 or n + k > len(backing) \
                or backing.shape[1] != dim:
            grow = max(k, n // 8, 4096)
            fresh = np.empty((n + grow, dim), dtype=np.float32)
            if view.size:
                fresh[:n] = view
            backing = self._backing = fresh
        backing[n:n + k] = np.asarray(rows, dtype=np.float32)
        for j, sid in enumerate(new_ids):
            self._index[sid] = n + j
        if self._budget is not None:
            self._budget.release(self._budget_key)
            self._budget.hold(self._budget_key, int(backing.nbytes), self.drop)
        self._state = (model, stored, ids + new_ids, backing[:n + k])
        if time.monotonic() - self._saved_at >= self.snapshot_interval_s:
            self._save_snapshot()


def _capacity(count: int) -> int:
    """Rows to allocate for `count` known rows: a tenth again, at least 1024, so the
    appends after a full build write into memory already there.
    """
    return max(int(count), 1) + max(int(count) // 10, 1024)
