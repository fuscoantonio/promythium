"""Background threads inside the service:

  acquisition: fetches bytes a request needs. I/O bound, disk-gated.
  host work:   derivations and retention, triggered by results landing.

Engine work never runs here: engines pull it through the dispatch surface.
Every execution claims through the Queue port first, because the same unit can
be seen twice and the claim makes exactly one holder run it.
"""
import datetime
import shutil
import threading
import time
import traceback
from pathlib import Path

from . import acquisition as acquisition_mod
from . import rollup as rollup_mod
from . import catalog as catalog_mod
from . import logs
from . import scheduler as scheduler_mod
from . import storage
from . import serving
from .scheduler import BY_ENGINE_STAGE, HOST_BY_NAME, Scheduler, Work
from .adapters.store_queue import StoreQueue
from .stages import StageContext, get_executor


class RedoQueue:
    """Operator-ordered re-runs, in memory: interrupting the service drops the
    remaining units, because the ledger cannot (and should not) express "ignore
    staleness once".
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._units: dict[tuple[str, str, int | None], Work] = {}

    def add(self, workspace: str, units: list[Work]) -> None:
        with self._lock:
            for u in units:
                self._units.setdefault((workspace, u.stage, u.content_id), u)

    def pop(self, workspace: str, stages: set[str]) -> Work | None:
        with self._lock:
            for key in list(self._units):
                ws, stage, _cid = key
                if ws == workspace and stage in stages:
                    return self._units.pop(key)
        return None

    def __len__(self) -> int:
        with self._lock:
            return len(self._units)


redo_queue = RedoQueue()


def execute_unit(workspace, cfg, work: Work, log, *,
                 request_id: int | None = None) -> bool:
    """Claim one host unit, run its executor, record the outcome.

    False when the unit was claimed elsewhere or the executor raised.
    """
    executor = get_executor(work.stage)
    if executor is None:
        log(f"[work] no executor for '{work.stage}', skipping")
        return False

    store = workspace.store
    queue = StoreQueue(store)
    lease_s = float(cfg.section("scheduler").get("lease_s", 900))
    run_id = queue.claim(work.stage, work.content_id, lease_s,
                         request_id=request_id)
    if run_id is None:
        return False

    content = (store.get_content(work.content_id)
               if work.content_id is not None else None)
    label = f"{work.stage} {content.title[:48]}" if content and content.title \
        else work.stage
    log(f"[run] {label}")
    ctx = StageContext(store=store, cfg=cfg, content=content, run_id=run_id,
                       stage=work.stage,
                       log=logs.child(log, stage=work.stage,
                                      content=work.content_id, run=run_id),
                       extra={"search_index": workspace.search,
                              "readings_index": workspace.readings_search,
                              "onscreen_index": workspace.onscreen_search})
    # Without the heartbeat, anything slower than lease_s has its claim expired
    # underneath it and a second holder starts the SAME unit.
    stop_beat = threading.Event()
    beater = threading.Thread(target=hold_lease, daemon=True,
                              args=(queue, store, run_id, lease_s, stop_beat, log))
    beater.start()
    try:
        executor(ctx)
        queue.finish(run_id, "done")
        return True
    except Exception as exc:
        queue.finish(run_id, "failed", traceback.format_exc(limit=8))
        getattr(log, "error", log)(f"  FAILED: {type(exc).__name__}: {exc}")
        return False
    finally:
        stop_beat.set()
        # JOIN, not just signal: the beat could still be mid-UPDATE against a run this
        # call has already finished.
        beater.join(timeout=5)


class _Loop(threading.Thread):
    """Poll, drain, sleep. Never stops on an empty queue: new work arrives from the
    API at any time.
    """

    name_prefix = "worker"

    def __init__(self, cfg, workspaces, log=None, poll_s: float | None = None):
        super().__init__(name=self.name_prefix, daemon=True)
        self.cfg = cfg
        self.workspaces = workspaces      # callable -> list[serving.Workspace]
        self.log = log or logs.logger(component=self.name_prefix)
        self.poll_s = float(poll_s if poll_s is not None
                            else cfg.section("service").get("poll_s", 30))
        self._stop = threading.Event()

    def stop(self):
        self._stop.set()

    def run(self):
        while not self._stop.is_set():
            try:
                self._sweep_leases()
                busy = any([self.pass_once(ws) for ws in self.workspaces()])
            except Exception as exc:  # noqa: BLE001 (the loop must survive)
                getattr(self.log, "error", self.log)(
                    f"[{self.name_prefix}] pass failed: {exc}")
                busy = False
            if not busy:
                self._stop.wait(self.poll_s)

    def _sweep_leases(self) -> None:
        """Reap dead leases before planning, once per pass.

        The claim path expires only the unit it is claiming, so a unit nobody races for
        would keep its lease forever. Only the content loops sweep, never a request
        handler.
        """
        lease_s = float(self.cfg.section("scheduler").get("lease_s", 900))
        for ws in self.workspaces():
            try:
                reaped = ws.store.expire_leases(lease_s)
            except Exception as exc:  # noqa: BLE001 (a sweep must not stop the loop)
                getattr(self.log, "error", self.log)(
                    f"[{self.name_prefix}] lease sweep failed: {exc}")
                continue
            if reaped:
                getattr(self.log, "warning", self.log)(
                    f"[{self.name_prefix}] reaped {reaped} expired "
                    f"lease{'' if reaped == 1 else 's'} in {ws.slug}")

    def pass_once(self, workspace) -> bool:
        raise NotImplementedError


# How old a term-frequency rollup may get before it is rebuilt though nothing
# marked it stale: a writer that forgets to set the flag must not make it fresh
# forever.
TOKEN_ROLLUP_CEILING_S = 6 * 3600.0

# ...and no oftener than this, however often it is marked stale: re-deriving the
# archive marks it stale continuously.
TOKEN_ROLLUP_MIN_INTERVAL_S = 1800.0


def _warm_frequency(workspace, ceiling_s: float = TOKEN_ROLLUP_CEILING_S,
                    min_interval_s: float = TOKEN_ROLLUP_MIN_INTERVAL_S,
                    now=None, kinds=None) -> dict:
    """Rebuild the term-frequency rollup if it is stale, missing, or old, and not
    more than once per `min_interval_s`.

    `built_at` is compared as a string because both dialects write the same
    'YYYY-MM-DD HH:MM:SS' UTC format (`schema_pg.NOW`).
    """
    # Nothing configured means nothing built: a rollup is work an operator chose.
    if kinds is None:
        kinds = rollup_mod.enabled_frequency_kinds(workspace_cfg(workspace))
    results = {k: _warm_one_frequency(workspace, k, ceiling_s, min_interval_s, now)
               for k in kinds}
    return {"kinds": results,
            "rebuilt": any(r.get("rebuilt") for r in results.values())}


def _warm_one_frequency(workspace, kind: str, ceiling_s: float,
                        min_interval_s: float, now=None) -> dict:
    store = workspace.store
    built_at, stale = store.frequency_built_at(kind)
    at = now or datetime.datetime.now(datetime.timezone.utc)

    def older_than(seconds: float) -> bool:
        cutoff = (at - datetime.timedelta(seconds=seconds)
                  ).strftime("%Y-%m-%d %H:%M:%S")
        return built_at < cutoff

    if built_at is not None:
        if not stale and not older_than(ceiling_s):
            return {"rebuilt": False, "built_at": built_at, "reason": "fresh"}
        # Stale, but rebuilt moments ago: the next pass will see everything this one would.
        if not older_than(min_interval_s):
            return {"rebuilt": False, "built_at": built_at,
                    "reason": "rebuilt within the interval"}
    rows = store.rebuild_frequency(kind)
    return {"rebuilt": True, "rows": rows,
            "was": "stale" if stale else "older than the ceiling"}


def _warm_vectors(workspace) -> dict:
    """Build this workspace's text-vector matrix if it is not resident.

    Guarded on the encoder the QUERY will use, not on what is stored: `search`
    refuses a mismatch, so a matrix for another model is memory nobody reads.
    """
    from . import semantic

    cache = getattr(workspace, "vectors", None)
    if cache is None:
        return {"resident": False, "reason": "no vector cache"}
    status = semantic.encoder_status(workspace.store, workspace_cfg(workspace),
                                     counts=cache.models("text"))
    if not status.get("matching"):
        # Nothing stored in the space a query encodes into: every `similar` will be a 503
        # until config and storage agree, so this is a WARNING naming both and the remedy.
        if status.get("total"):
            others = ", ".join(f"{m} ({n:,})" for m, n in status.get("other") or [])
            logs.emit(f"[warm] {workspace.slug}: no stored text vector was written by "
                      f"{status['want']!r}, the encoder queries use; stored: {others}. "
                      f"Every `similar` answers 503 until embed.model names a model "
                      f"the vectors were written with, or the re-embed completes (#1177)",
                      level="warning", component="warm", workspace=workspace.slug)
        return {"resident": False, "reason": "no vectors in the query's space"}
    # `warm`, not `matrix`: this IS the background thread, and `matrix` would serve a
    # stale array and spawn a second thread.
    resident, nbytes = cache.warm(status["want"])
    return {"resident": resident, "bytes": nbytes, "model": status["want"]}


def _warm_readings(workspace) -> dict:
    """Build this workspace's readings matrix so a request is never the first to ask."""
    from . import semantic

    cache = getattr(workspace, "readings", None)
    if cache is None:
        return {"resident": False, "reason": "no readings cache"}
    ids, _ = cache.matrix(semantic.serving_name(workspace_cfg(workspace)))
    resident, nbytes = cache.footprint()
    return {"resident": resident, "bytes": nbytes, "readings": len(ids)}


def _warm_encoders(workspace) -> dict:
    """Load the two query encoders by encoding one word each; the vectors are thrown
    away. The encoders are process-wide, so later workspaces find them loaded.
    """
    engine = query_engine()
    if engine is None:
        return {"resident": False, "reason": "no query engine"}
    from . import semantic
    done = []
    if hasattr(engine, "embed_texts"):
        semantic.encode_query(engine, workspace_cfg(workspace), "warm")
        done.append("embed_texts")
    if hasattr(engine, "encode_visual_texts"):
        engine.encode_visual_texts(["warm"])
        done.append("encode_visual_texts")
    return {"resident": bool(done), "encoders": done}


def query_engine():
    """The engine the READ path encodes with, or None outside a service."""
    return serving.state.get("engine")


def _warm_people(workspace) -> dict:
    """Fill the person cache for the most-heard people, through the same call and
    cache as the route.
    """
    from . import public as public_mod

    store = workspace.store
    by_name = {v: k for k, v in store.entity_names().items()}
    top = [p["name"] for p in public_mod._people(workspace)][:public_mod.PERSON_WARM]
    done = 0
    for name in top:
        eid = by_name.get(name)
        if eid is None:
            continue
        # The PUBLIC copy: the console's admin read is keyed separately and can wait.
        hide = public_mod.Hidden(workspace, operator=False)
        # NAMED (pinned), or a full warm evicts itself from the open LRU within minutes.
        profile_key = f"person:{eid}:24:public"
        sections_key = f"person-sections:{eid}:{public_mod.SECTIONS_LIMIT}:public"
        workspace.cache.pin(profile_key)
        workspace.cache.pin(sections_key)
        serving._corpus(workspace, profile_key,
                        lambda eid=eid, h=hide: public_mod._person_payload(
                            workspace, eid, 24, h),
                        ttl=3600.0)
        # ...and the STRETCHES, a separate key and the expensive half.
        serving._corpus(workspace, sections_key,
                        lambda eid=eid, h=hide: {
                            "sections": public_mod._person_sections(
                                workspace, eid, public_mod.SECTIONS_LIMIT, h)},
                        ttl=3600.0)
        # ...and the THREAD their page draws under "talked about", through the route
        # itself so the key and answer are the ones the page asks for.
        workspace.cache.pin("thread:" + ("public:" if hide.on else "") + name.lower())
        public_mod.thread(c=workspace, hide=hide, q=name)
        done += 1
    return {"warmed": done}


def _warm_frames(workspace) -> dict:
    """Build this workspace's keyframe matrix if it is not resident. `warm`, not
    `matrix`, for the same reason as the text twin.
    """
    cache = getattr(workspace, "keyframes", None)
    if cache is None:
        return {"resident": False, "reason": "no keyframe cache"}
    if not workspace.store.observation_vector_watermark("image"):
        # Nothing stored, so no matrix to hold. The watermark, not the COUNT: the count
        # is an expensive join for a yes-or-no question.
        return {"resident": False, "reason": "no keyframe vectors"}
    resident, nbytes = cache.warm()
    return {"resident": resident, "bytes": nbytes}


def workspace_cfg(workspace):
    """The config a workspace's warmers should read. Its own function so the
    matrix warmer does not reach into module state the rest of this file
    passes explicitly."""
    return serving.state["cfg"]


# How often the review queues are recomputed: what an operator sees, not what a
# fan waits on.
REVIEW_WARM_S = 3600.0


class RollupWarmer(_Loop):
    """Keeps the expensive whole-corpus rollups warm, so a human never pays for one.

    `_corpus` serves stale values and refreshes behind the request; this covers the
    first visit on a cold process. Each key is warmed at most once per its own TTL,
    tracked HERE rather than inferred from the cache: a verdict drops the review
    key, and re-warming it on every verdict would recompute all session.
    """

    name_prefix = "warm"

    # (cache key, how to compute it, seconds before it is worth redoing), cheapest
    # first so a cold start fills the screens opened first.
    def _plan(self, workspace):
        from . import management
        from . import review as review_mod
        from . import public as public_mod
        from .public import _people
        cfg = self.cfg
        return [
            # The text-vector matrix FIRST: without it every `similar` is a 503, not a slow
            # page. Returns only a footprint for the log: `VectorCache` holds the matrix.
            ("vectors:text", lambda: _warm_vectors(workspace), 600.0),
            # The PUBLIC copies: payloads are keyed by audience, and warming the operator's
            # key would leave the one every visitor asks for cold.
            ("corpus_stats:public",
             lambda: workspace.store.corpus_stats(hide_entitled=True), 300.0),
            ("corpus_stats", workspace.store.corpus_stats, 300.0),
            ("inventory", workspace.store.inventory, 300.0),
            ("people", lambda: _people(workspace), 300.0),
            # the most-heard people's pages
            ("people:top", lambda: _warm_people(workspace), 3600.0),
            ("catalogue:public",
             lambda: workspace.store.catalogue(hide_entitled=True), 300.0),
            ("catalogue", workspace.store.catalogue, 300.0),
            ("presence_all", workspace.store.presence_all, 900.0),
            # what every person page divides by
            ("word_frequencies", workspace.store.word_frequencies, 3600.0),
            ("vectors:keyframe", lambda: _warm_frames(workspace), 600.0),
            # The readings matrix and the two query encoders.
            ("vectors:readings", lambda: _warm_readings(workspace), 600.0),
            ("vectors:encoders", lambda: _warm_encoders(workspace), 3600.0),
            # The term-frequency rollup behind `share`. Returns at once when fresh, so the
            # interval here is the latency between a write and a fresh answer.
            ("frequency", lambda: _warm_frequency(workspace), 300.0),
            # warmed at the same ceiling the route slices from
            (f"faces:{public_mod.FACE_CEILING}",
             lambda: public_mod._faces(workspace, public_mod.FACE_CEILING),
             900.0),
            # The SAME key the route slices from (it carries the clustering generation), or
            # warming would fill a cache nothing reads. `management.review_queue`, not
            # `review_mod.queue`: a second call site would be a second answer under one key.
            (management.review_key(workspace.store, "voice", str(management.QUEUE_CEILING)),
             lambda: management.review_queue(workspace.store, cfg, "voice"), REVIEW_WARM_S),
            (management.review_key(workspace.store, "face", str(management.QUEUE_CEILING)),
             lambda: management.review_queue(workspace.store, cfg, "face"), REVIEW_WARM_S),
            # the by-person queue: one vote over every open cluster
            (management.review_key(workspace.store, "voice", "people"),
             lambda: review_mod.by_person(workspace.store, cfg, "voice"), REVIEW_WARM_S),
            (management.review_key(workspace.store, "face", "people"),
             lambda: review_mod.by_person(workspace.store, cfg, "face"), REVIEW_WARM_S),
        ]

    # Which keys belong to which job. An instance warms the groups it serves and
    # nothing else (the review queues are heavy enough to stall searches).
    GROUPS = ("public", "matrices", "review")

    @staticmethod
    def group_of(key: str) -> str:
        if key.startswith("vectors:"):
            return "matrices"
        if key.startswith("review:"):
            return "review"
        return "public"

    def __init__(self, *a, groups=None, **kw):
        super().__init__(*a, **kw)
        self._warmed: dict[tuple[str, str], float] = {}
        self.groups = set(self.GROUPS) if groups is None else set(groups)

    def pass_once(self, workspace) -> bool:
        """Never reports busy: warming is not work the scheduler waits on, and saying
        otherwise would spin this loop with no sleep.
        """
        for key, fn, every in self._plan(workspace):
            if self.group_of(key) not in self.groups:
                continue
            token = (workspace.slug, key)
            last = self._warmed.get(token)
            if last is not None and time.monotonic() - last < every:
                continue
            if self._stop.is_set():
                break
            began = time.monotonic()
            try:
                serving._corpus(workspace, key, fn, ttl=every)
            except Exception as exc:  # noqa: BLE001 (warming must not stop the loop)
                getattr(self.log, "warning", self.log)(
                    f"[{self.name_prefix}] {workspace.slug}/{key}: {exc}")
            self._warmed[token] = time.monotonic()
            took = time.monotonic() - began
            if took > 1.0:
                self.log(f"[{self.name_prefix}] {workspace.slug}/{key} "
                         f"warmed in {took:.1f}s")
        return False


class HostWorker(_Loop):
    """Executes derivations and retention, re-planning after every unit.

    Re-planning makes declaration order mean what it says: results landing mid-pass
    can make attribution ready, and it preempts queued enrichment.

    `service.host_workers` runs that pass in several threads. Safe because:

      * `execute_unit` claims before it runs and returns False when the claim is
        lost, so two threads reaching one unit is the ordinary race.
      * Corpus-scoped stages claim `(stage, NULL)`, one claim, so they serialise.
      * Both adapters keep a connection per thread.

    Default 1. The ceiling worth respecting is the DATABASE, not the CPU.
    """

    name_prefix = "host-work"

    def run(self):
        """One pass loop per configured worker, and the lease sweep and idle wait in this
        one only (N threads doing them would be N identical UPDATEs).
        """
        extra = max(1, int(self.cfg.section("service").get("host_workers", 1)))
        threads = [threading.Thread(target=self._pass_forever, args=(n,),
                                    name=f"host-work-{n}", daemon=True)
                   for n in range(1, extra)]
        for th in threads:
            th.start()
        if threads:
            self.log(f"[host-work] {extra} workers")
        try:
            super().run()
        finally:
            for th in threads:
                th.join(timeout=10)

    def _pass_forever(self, n: int) -> None:
        """An extra worker: plan, take a unit, repeat. Backs off only briefly when it
        finds nothing, because units become ready one at a time.
        """
        while not self._stop.is_set():
            try:
                # Content-scoped units only: a corpus pass may hold ONE slot, the primary's, so
                # per-content backfill keeps moving beside it.
                busy = any([self.pass_once(ws, corpus=False) for ws in self.workspaces()])
            except Exception as exc:  # noqa: BLE001 (the loop must survive)
                getattr(self.log, "error", self.log)(
                    f"[host-work.{n}] pass failed: {exc}")
                busy = False
            if not busy:
                self._stop.wait(min(self.poll_s, 5.0))

    def pass_once(self, workspace, corpus: bool = True) -> bool:
        """One pass: plan, take the first ready unit, repeat until none is.
        `corpus=False` is the extra lanes' rule (content-scoped units only), so at most
        one corpus job runs at a time. A corpus unit is one with no content.
        """
        did = 0
        attempted: set[tuple[str, int | None]] = set()
        stages = set(HOST_BY_NAME)
        while not self._stop.is_set():
            forced = redo_queue.pop(workspace.slug, stages)
            if forced is not None:
                if execute_unit(workspace, self.cfg, forced, self.log):
                    did += 1
                continue
            scheduler = Scheduler(workspace.store, can_sign=storage.can_sign,
                                      corpus_min_interval_s=self.cfg.section("scheduler").get("corpus_min_interval_s", 0),
                                      corpus_settle=self.cfg.section("scheduler").get("corpus_settle"),
                                      min_coverage=self.cfg.section("scheduler").get("min_coverage"),
                                      holds=set((workspace.store.workspace_metadata().get("holds") or {})))
            cooling = scheduler_mod.cooling_off(workspace.store, self.cfg)
            # a stage whose sibling input just failed must not run on it
            failing = scheduler_mod.failing_now(workspace.store)
            ready = [w for w in scheduler.host_ready(cooling, failing=failing)
                     if (w.stage, w.content_id) not in attempted
                     and (corpus or w.content_id is not None)]
            # The corpus lane takes a corpus unit FIRST: `host_ready` lists content stages
            # before corpus ones, and this is the only lane that can run a corpus unit.
            nxt = next((w for w in ready if corpus and w.content_id is None),
                       ready[0] if ready else None)
            if nxt is None:
                break
            attempted.add((nxt.stage, nxt.content_id))
            if execute_unit(workspace, self.cfg, nxt, self.log):
                did += 1
        return did > 0


def hold_lease(queue, store, run_id: int, lease_s: float,
               stop: threading.Event, log=None, retries: int = 3) -> str:
    """Heartbeat `run_id` every third of its lease until `stop` is set, on a thread of
    its own. -> why it ended: "stopped", "lost" or "gave up".

    A failed beat drops this thread's connection, logs, and retries on a fresh one;
    only three failures in a row, or "claim lost", end it, at error, because the
    work running on will be refused at the fence.
    """
    say = log or (lambda m: None)
    warn = getattr(say, "warning", say)
    err = getattr(say, "error", say)
    failures = 0
    delay = lease_s / 3
    try:
        while not stop.wait(delay):
            try:
                alive = queue.heartbeat(run_id)
            except Exception as exc:  # noqa: BLE001 (logged, retried)
                failures += 1
                store.release()
                warn(f"[lease] run {run_id}: heartbeat failed "
                     f"({failures}/{retries}): {type(exc).__name__}: {exc}")
                if failures >= retries:
                    err(f"[lease] run {run_id}: giving up after {failures} "
                        f"failed heartbeats; the lease will expire under "
                        f"work that is still running")
                    return "gave up"
                delay = min(5.0, lease_s / 3)
                continue
            if not alive:
                err(f"[lease] run {run_id}: the claim was lost: the sweep or "
                    f"another holder took it; this work's result will be refused")
                return "lost"
            failures, delay = 0, lease_s / 3
        return "stopped"
    finally:
        # this thread opened its own store connection on its first beat; without dropping
        # it the handle outlives the thread
        store.release()


def _beater(queue, run_id: int, every_s: float):
    """-> a callable that heartbeats `run_id`, at most every `every_s`.

    A closure so `drain` needs to know nothing about runs, leases or queues.
    """
    state = {"last": 0.0}

    def beat() -> None:
        now = time.monotonic()
        if now - state["last"] < every_s:
            return
        state["last"] = now
        queue.heartbeat(run_id)

    return beat


class CatalogueWorker(_Loop):
    """Walks the sources a workspace was given, so a catalogue keeps up.

    A corpus claim, not a new work kind: `catalogue` goes through `run` +
    `claim_work`, inheriting the lease, fencing, backoff and ledger rather than a
    second queue. One claim drains every due source, serially (IO-bound, few
    sources).
    """

    name_prefix = "catalogue"
    STAGE = "catalogue"

    def __init__(self, cfg, workspaces, sources, log=None,
                 poll_s: float | None = None):
        super().__init__(cfg, workspaces, log=log, poll_s=poll_s)
        self.sources = sources

    def interval_s(self) -> float:
        """How stale a catalogue may get. Hours: a channel publishes on a human schedule."""
        return float(self.cfg.section("catalogue").get("interval_s", 6 * 3600))

    def pass_once(self, workspace) -> bool:
        store = workspace.store
        catalog_mod.forget_unreadable(store, self.sources, log=self.log)
        due = store.sources_due(self.interval_s())
        if not due:
            return False

        queue = StoreQueue(store)
        lease_s = float(self.cfg.section("scheduler").get("lease_s", 900))
        run_id = queue.claim(self.STAGE, None, lease_s)
        if run_id is None:
            return False                # another pass holds it

        # Throttled to a third of the lease, so a long walk costs a handful of UPDATEs.
        beat = _beater(queue, run_id, lease_s / 3.0)

        did = 0
        try:
            for source in due:
                if self._stop.is_set():
                    break
                # Per source, so one dead address does not stop the others.
                try:
                    result = catalog_mod.drain(store, self.sources, source,
                                               log=self.log, beat=beat)
                    # Entries the walk could not READ are the source's error: "0 new" and "would not
                    # talk to us" are different answers.
                    bad = result.get("failed") or []
                    err = None
                    if bad:
                        err = (f"{len(bad)} of {result['found']} could not be "
                               f"read; first: {bad[0][0]}: {bad[0][1]}")[:500]
                        self.log(f"[catalogue] {source['uri']}: {err}")
                    # NOT `err`: an item nobody can read (a premiere, a members-only video) is not the
                    # SOURCE failing, and recording it would make every source look broken.
                    for kind, phrase in (("not_yet", "have not aired yet"),
                                         ("restricted", "are members-only")):
                        skipped = result.get(kind) or []
                        if skipped:
                            self.log(f"[catalogue] {source['uri']}: "
                                     f"{len(skipped)} of {result['found']} "
                                     f"{phrase}; first: {skipped[0][0]}")
                    store.source_drained(source["id"], err)
                    did += result["added"]
                except Exception as exc:  # noqa: BLE001 (recorded, not raised)
                    store.source_drained(source["id"], str(exc)[:500])
                    self.log(f"[catalogue] {source['uri']}: {exc}")
            queue.finish(run_id, "done")
        except BaseException:
            queue.finish(run_id, "failed", "catalogue pass aborted")
            raise
        return did > 0


# How many cached recordings one eviction pass will look at: bounded so a pass is
# one query.
EVICT_SCAN = 5000


class AcquisitionWorker(_Loop):
    """Fetches media a request needs, on its own thread so a download never blocks a
    derivation.
    """

    name_prefix = "acquisition"

    def __init__(self, cfg, workspaces, sources, log=None,
                 poll_s: float | None = None):
        super().__init__(cfg, workspaces, log=log, poll_s=poll_s)
        self.sources = sources

    def headroom_gb(self) -> float:
        # a new installation has no folder until its first download, which waits on this
        folder = Path(self.cfg.store.media_dir)
        folder.mkdir(parents=True, exist_ok=True)
        return shutil.disk_usage(folder).free / 1e9

    def floor_gb(self) -> float:
        return float(self.cfg.section("ingest").get("min_free_gb", 0) or 0)

    def has_headroom(self) -> bool:
        """Backpressure: only acquisition grows the disk, faster than retention can free
        it.
        """
        floor = self.floor_gb()
        return not floor or self.headroom_gb() >= floor

    def evict(self, workspace) -> int:
        """Drop local recordings storage already holds, until back over the floor.
        -> bytes freed.

        The floor is a trigger, not a wall: retention keeps the audio, so pausing alone
        would stall forever. `media_path` is a local working copy, `media_key` the
        durable one.

        ONE PASS over ONE query: a loop re-querying until the floor clears spins forever
        on a row it cannot resolve. Two guards, neither optional:

        * the object is CONFIRMED in storage before its local copy is removed;
        * nothing is evicted for content with a run in flight (the query excludes it),
          because a stage may have the file open.
        """
        floor = self.floor_gb()
        if not floor:
            return 0
        freed = 0
        for row in workspace.store.evictable_media(limit=EVICT_SCAN):
            if self.headroom_gb() >= floor:
                break
            path = Path(row["media_path"])
            if not path.exists():
                # A path to a missing file is a claim the row cannot support: clearing it IS the
                # evicted state, and lets the scan reach rows that do have files.
                workspace.store.set_media_path(row["id"], None)
                continue
            freed += self._drop(workspace, row, path)
        if freed:
            self.log(f"[acquisition] evicted {freed / 1e9:.1f} GB of cached "
                     f"recordings that storage already holds; "
                     f"{self.headroom_gb():.0f} GB free")
        return freed

    def _drop(self, workspace, row: dict, path: Path) -> int:
        if not storage.head(row["media_key"]):
            self.log(f"[acquisition] {row['external_id']}: key recorded but "
                     f"no object behind it; keeping the local copy")
            return 0
        size = path.stat().st_size
        try:
            path.unlink()
        except OSError as exc:                          # noqa: BLE001
            self.log(f"[acquisition] could not evict {path.name}: {exc}")
            return 0
        workspace.store.set_media_path(row["id"], None)
        return size

    def pass_once(self, workspace) -> bool:
        did = 0
        attempted: set[int | None] = set()
        while not self._stop.is_set():
            forced = redo_queue.pop(workspace.slug,
                                    {scheduler_mod.ACQUISITION_STAGE})
            if forced is None:
                scheduler = Scheduler(workspace.store, can_sign=storage.can_sign,
                                      corpus_min_interval_s=self.cfg.section("scheduler").get("corpus_min_interval_s", 0),
                                      corpus_settle=self.cfg.section("scheduler").get("corpus_settle"),
                                      min_coverage=self.cfg.section("scheduler").get("min_coverage"),
                                      holds=set((workspace.store.workspace_metadata().get("holds") or {})))
                cooling = scheduler_mod.cooling_off(workspace.store, self.cfg)
                forced = next(
                    (w for w in scheduler.acquisition_ready(
                        cooling, scheduler_mod.source_cooling(workspace.store, self.cfg))
                     if w.content_id not in attempted), None)
            if forced is None:
                break
            attempted.add(forced.content_id)
            if not self.has_headroom():
                self.evict(workspace)
            if not self.has_headroom():
                # Everything on disk is in flight or not yet in storage, so waiting is right.
                self.log(f"[acquisition] paused: {self.headroom_gb():.0f} GB "
                         f"free, need {self.floor_gb():.0f} GB, and nothing "
                         f"cached is safe to evict: every local recording is "
                         f"either in use or not yet in storage.")
                break
            if self._fetch(workspace, forced):
                did += 1
        return did > 0

    def _fetch(self, workspace, work: Work) -> bool:
        store = workspace.store
        queue = StoreQueue(store)
        lease_s = float(self.cfg.section("scheduler").get("lease_s", 900))
        run_id = queue.claim(work.stage, work.content_id, lease_s)
        if run_id is None:
            return False
        content = store.get_content(work.content_id)
        log = logs.child(self.log, stage=work.stage, content=work.content_id,
                         run=run_id)
        # fetches routinely outlast the lease, so the heartbeat is the common case
        stop_beat = threading.Event()
        beater = threading.Thread(target=hold_lease, daemon=True,
                                  args=(queue, store, run_id, lease_s, stop_beat, log))
        beater.start()
        try:
            acquisition_mod.fetch(store, self.cfg, content, self.sources,
                                  log=log)
            queue.finish(run_id, "done")
            return True
        except Exception as exc:
            queue.finish(run_id, "failed", traceback.format_exc(limit=8))
            getattr(log, "error", log)(
                f"  FAILED: {type(exc).__name__}: {exc}")
            return False
        finally:
            stop_beat.set()
            beater.join(timeout=5)


def engine_redo_unit(workspace_slug: str,
                     supported: set[str]) -> "scheduler_mod.EngineUnit | None":
    """The dispatch surface's view of the redo queue: forced engine units go to
    whichever engine asks next and can do them.
    """
    stages = {s for s, e in BY_ENGINE_STAGE.items()
              if e.capability in supported}
    work = redo_queue.pop(workspace_slug, stages)
    if work is None or work.content_id is None:
        return None
    spec = BY_ENGINE_STAGE[work.stage]
    return scheduler_mod.EngineUnit(spec.capability, spec.stage,
                                    work.content_id, spec.input,
                                    reason="redo: asked for")
