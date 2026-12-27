"""What every surface shares: the wired state, workspace resolution, guards.

Public reads, token-guarded management and engine dispatch mount on one
service and must agree about what a workspace is and who may do what.
"""
import hashlib
import secrets
import asyncio
import threading
import time
from collections import OrderedDict
from collections.abc import MutableMapping
from dataclasses import dataclass, field
from typing import Any

from fastapi import Header, HTTPException, Request, Response

from . import config as config_mod
from . import frames as frames_mod
from . import logs
from . import residency
from . import semantic
from .adapters.postgres_store import PostgresStore
from .adapters.search_meili import build as build_search
from .models import ONSCREEN, READINGS
from .adapters.sqlite_store import SqliteStore


class RollupCache(MutableMapping):
    """A dict for the closed key set, an LRU for the open one.

    A key is pinned when nothing outside the process can invent it: those are
    the expensive rollups, and letting an ad-hoc stat query evict one would
    trade a bounded leak for an unbounded recompute.
    """

    # `review:` and `faces:` carry a ceiling in the key, so they are prefixes.
    PINNED = ("corpus_stats", "inventory", "people", "presence_all",
              "word_frequencies", "admin_work", "notables", "trends",
              "review:", "faces:")

    MAX_OPEN = 64

    def __init__(self, max_open: int = MAX_OPEN):
        self._pinned: dict[str, Any] = {}
        self._open: OrderedDict[str, Any] = OrderedDict()
        self._max_open = max_open
        # Exact keys the warmer pinned. Not a `person:` prefix: person keys
        # carry a caller-supplied limit, so a prefix would pin an unbounded set.
        self._named: set[str] = set()

    def pin(self, key: str) -> None:
        """Hold this exact key against eviction. For the warmer only: a caller
        that can invent keys must never reach this."""
        self._named.add(key)
        if key in self._open:            # already computed: move it across
            self._pinned[key] = self._open.pop(key)

    def _is_pinned(self, key: str) -> bool:
        return (key in self._named
                or any(key == p or key.startswith(p) for p in self.PINNED))

    def __getitem__(self, key):
        if self._is_pinned(key):
            return self._pinned[key]
        value = self._open[key]
        self._open.move_to_end(key)
        return value

    def __setitem__(self, key, value):
        if self._is_pinned(key):
            self._pinned[key] = value
            return
        self._open[key] = value
        self._open.move_to_end(key)
        while len(self._open) > self._max_open:
            self._open.popitem(last=False)

    def __delitem__(self, key):
        (self._pinned if self._is_pinned(key) else self._open).__delitem__(key)

    def __iter__(self):
        return iter({**self._pinned, **self._open})

    def __len__(self):
        return len(self._pinned) + len(self._open)


@dataclass
class Workspace:
    slug: str
    store: Any
    search: Any                         # what was SAID, by the word
    vectors: semantic.VectorCache
    keyframes: frames_mod.FrameCache
    readings: semantic.ReadingCache     # what HAPPENED, by the vector
    readings_search: Any                # what HAPPENED, by the word
    onscreen_search: Any                # what was WRITTEN on screen
    # Whole-corpus rollups, cached because recomputing per request costs
    # seconds. Bounded because `stats_query` builds keys from the public URL;
    # the closed key set is pinned so cheap queries cannot evict costly ones.
    cache: "RollupCache" = field(default_factory=lambda: RollupCache())
    # Keys a verdict marked stale: served from the last value while a refresh
    # runs, never recomputed on the request.
    stale: set = field(default_factory=set)
    # key -> the data version its cached value was computed at. A lapsed value
    # whose version is still current is re-stamped instead of recomputed.
    versions: dict = field(default_factory=dict)
    # modality -> {cluster_id: monotonic time it was judged}, hidden from the
    # served page until a fresh value lands.
    judged: dict = field(default_factory=dict)


state: dict[str, Any] = {}
_workspaces: dict[str, Workspace] = {}
_lock = threading.Lock()

# One ceiling for every vector matrix in the process: the caches bound
# themselves, so what must be bounded is their sum across workspaces.
_matrix_budget = residency.Budget(
    log=logs.logger(component="matrix"))


def set_matrix_ceiling(megabytes: float) -> int:
    """Point the process's matrix budget at what this deployment can afford.
    -> the ceiling in bytes."""
    _matrix_budget.ceiling = int(float(megabytes) * 1024**2)
    return _matrix_budget.ceiling


def matrix_residency() -> dict:
    return _matrix_budget.state()


def open_store(cfg, slug: str | None = None):
    """-> (store, db_path); the FTS fallback indexes into the same file.

    `slug=None` opens an unscoped handle: it can list, read and create
    workspaces and refuses every scoped query."""
    scheme, path = config_mod.parse_store_url(cfg.store.url)
    if scheme in ("postgresql", "postgres"):
        # Empty schema means the server's default.
        return PostgresStore(f"{scheme}://{path}", workspace=slug,
                             schema=(cfg.store.schema or None)), path
    return SqliteStore(path, workspace=slug), path


def resolve(workspace: str) -> Workspace:
    """Resolve a slug, opening its store once and keeping it. Validated first:
    opening a store is get-or-create, so an unknown slug would create one."""
    with _lock:
        got = _workspaces.get(workspace)
        if got:
            return got
        cfg = state["cfg"]
        known = {c["slug"] for c in state["root"].list_workspaces()}
        if workspace not in known:
            # names only the public workspaces
            raise HTTPException(status_code=404,
                                detail=unknown_workspace(workspace))
        store, db_path = open_store(cfg, workspace)
        got = Workspace(slug=workspace, store=store,
                        search=build_search(cfg, workspace, db_path),
                        readings_search=build_search(cfg, workspace, db_path,
                                                     READINGS),
                        onscreen_search=build_search(cfg, workspace, db_path,
                                                     ONSCREEN),
                        vectors=semantic.VectorCache(
                            store, budget=_matrix_budget,
                            budget_key=f"{workspace}/text",
                            snapshot_dir=_snapshot_dir(cfg, workspace),
                            log=logs.logger(component="matrix")),
                        readings=semantic.ReadingCache(store),
                        keyframes=frames_mod.FrameCache(
                            store, budget=_matrix_budget,
                            budget_key=f"{workspace}/image",
                            stride=int(cfg.section("frames").get("resident_stride", 1)),
                            snapshot_dir=_snapshot_dir(cfg, workspace),
                            log=logs.logger(component="matrix")))
        _workspaces[workspace] = got
        return got


def _snapshot_dir(cfg, workspace: str):
    """`service.matrix_snapshots`/<workspace>, or None when off."""
    root = cfg.section("service").get("matrix_snapshots")
    return f"{root}/{workspace}" if root else None


def known_workspaces() -> list[Workspace]:
    """Every workspace this deployment serves, resolved."""
    return [resolve(row["slug"]) for row in state["root"].list_workspaces()]


def opened_workspaces() -> list[tuple[str, Workspace]]:
    """Only what a request has already opened: a scrape must not change
    what it observes."""
    with _lock:
        return list(_workspaces.items())


def close_workspaces() -> None:
    with _lock:
        for c in _workspaces.values():
            c.store.close()
        _workspaces.clear()


def forget_workspace(slug: str) -> None:
    """Drop one resolved handle, e.g. after a workspace is deleted."""
    with _lock:
        got = _workspaces.pop(slug, None)
        if got:
            got.store.close()


# Derived from the product name; `alias` keeps the parameter name off the wire.
ADMIN_HEADER = f"X-{config_mod.APP.title()}-Token"
DISPATCH_HEADER = "X-Dispatch-Token"


class Buckets:
    """A token bucket per caller, so one loop cannot take the archive down.

    Bounded: the key space is whatever the internet sends, so the least recently
    seen are dropped. An eviction can only grant an extra allowance, never deny.
    """

    __slots__ = ("rate", "burst", "max_keys", "_at", "_lock")

    def __init__(self, per_minute: float, burst: float, max_keys: int = 8192):
        self.rate = max(0.0, float(per_minute)) / 60.0
        self.burst = max(1.0, float(burst))
        self.max_keys = int(max_keys)
        # key -> (tokens, when they were last counted)
        self._at: "OrderedDict[str, tuple[float, float]]" = OrderedDict()
        self._lock = threading.Lock()

    def take(self, key: str, now: float, cost: float = 1.0) -> float:
        """0.0 if the caller may proceed, else the seconds to wait (for
        `Retry-After`)."""
        if self.rate <= 0:
            return 0.0
        with self._lock:
            tokens, seen = self._at.get(key, (self.burst, now))
            tokens = min(self.burst, tokens + (now - seen) * self.rate)
            if tokens >= cost:
                self._at[key] = (tokens - cost, now)
                self._at.move_to_end(key)
                while len(self._at) > self.max_keys:
                    self._at.popitem(last=False)
                return 0.0
            self._at[key] = (tokens, now)
            self._at.move_to_end(key)
            return (cost - tokens) / self.rate


def security_headers(response: "Response") -> None:
    """Browser security headers for a JSON api. `setdefault`, so a route that
    chose its own value keeps it. A router dependency, not app middleware, so
    tests that mount the routers on their own app still get it."""
    for name, value in (
            ("X-Content-Type-Options", "nosniff"),
            ("Referrer-Policy", "strict-origin-when-cross-origin"),
            ("Content-Security-Policy",
             "default-src 'none'; frame-ancestors 'none'; base-uri 'none'"),
            ("Strict-Transport-Security", "max-age=31536000; includeSubDomains")):
        response.headers.setdefault(name, value)


def no_store(response: "Response") -> None:
    """Every answer on this router is uncacheable: without it browsers reused
    stale admin answers.

    A router dependency so a later route cannot forget it. Management only:
    public reads must stay cacheable for the CDN, and on dispatch the headers
    would not reach routes that return their own Response (`claim`'s 204).
    """
    response.headers["Cache-Control"] = "no-store"
    response.headers["Pragma"] = "no-cache"   # for older proxies


def require_admin(token: str = Header(default="", alias=ADMIN_HEADER)) -> None:
    """Guard every management write. Reads stay open.

    An unset token refuses everything: a deployment that forgot it cannot label,
    which is noticed, rather than letting strangers relabel the archive.
    """
    want = str(state["cfg"].section("admin").get("token") or "")
    if not want or not secrets.compare_digest(token, want):
        raise HTTPException(status_code=401, detail="admin token required")


def is_operator(token: str = Header(default="", alias=ADMIN_HEADER)) -> bool:
    """Is this request carrying the admin token, without refusing when it is
    not. Lets a shared read (e.g. `/content`) show the operator what the
    website hides. An unset token is nobody."""
    want = str(state["cfg"].section("admin").get("token") or "")
    return bool(want) and secrets.compare_digest(token, want)


def require_metrics(token: str = Header(default="", alias=ADMIN_HEADER)) -> None:
    """Guard /metrics with its own key, separate from the admin token in both
    directions: a scraper must not be able to relabel. Unset refuses.
    """
    want = str(state["cfg"].section("metrics").get("token") or "")
    if not want or not secrets.compare_digest(token, want):
        raise HTTPException(status_code=401, detail="metrics token required")


def require_dispatch(token: str = Header(default="",
                                         alias=DISPATCH_HEADER)) -> None:
    """Guard the engine surface with its own key: an engine must not relabel,
    and an admin must not impersonate an engine. Unset refuses.
    """
    want = str(state["cfg"].section("dispatch").get("token") or "")
    if not want or not secrets.compare_digest(token, want):
        raise HTTPException(status_code=401, detail="dispatch token required")


# Private workspaces: `metadata.private` plus a read token stored only as its
# SHA-256; the admin token still reads everything.

# Cached briefly, never memoized: another process may mint or revoke a token.
PRIVACY_TTL_S = 10.0
_privacy: dict[str, Any] = {"at": None, "table": {}, "writers": {}}
# Its own lock: `resolve` holds `_lock` while wording a 404, which reads this
# table, and `_lock` is not reentrant.
_privacy_lock = threading.Lock()


def privacy() -> dict[str, tuple[bool, str]]:
    """slug -> (private, read_token_sha256) for every workspace."""
    now = time.monotonic()
    with _privacy_lock:
        if _privacy["at"] is not None and now - _privacy["at"] < PRIVACY_TTL_S:
            return _privacy["table"]
    table, writers = {}, {}
    # no registry is a read helper called outside a running service: nothing to know
    root = state.get("root")
    for row in (root.list_workspaces() if root is not None else ()):
        meta = row.get("metadata") or {}
        table[row["slug"]] = (bool(meta.get("private")),
                              str(meta.get("read_token_sha256") or ""))
        writers[row["slug"]] = str(meta.get("write_token_sha256") or "")
    with _privacy_lock:
        _privacy.update(at=now, table=table, writers=writers)
    return table


def write_digest(slug: str) -> str:
    """The SHA-256 of a workspace's write key, or '' when it has none."""
    privacy()
    with _privacy_lock:
        return _privacy["writers"].get(slug, "")


def is_writer(slug: str | None, token: str) -> bool:
    """Is this the write key of this one workspace."""
    digest = write_digest(slug) if slug else ""
    return bool(token and digest) and secrets.compare_digest(token_digest(token), digest)


def forget_privacy() -> None:
    """This process minted or revoked a token: re-read the table now."""
    with _privacy_lock:
        _privacy.update(at=None, table={}, writers={})


def is_private(slug: str) -> bool:
    return privacy().get(slug, (False, ""))[0]


def public_slugs() -> list[str]:
    return sorted(s for s, (private, _) in privacy().items() if not private)


def token_digest(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def read_gate(request: Request, response: Response,
              token: str = Header(default="", alias=ADMIN_HEADER)) -> None:
    """The public router's door for a private workspace.

    A router dependency, so no route can forget it. A refusal is the same 404
    an unknown slug gets, so existence does not leak, and the answer is
    `private, no-store` either way. Routes returning their own Response (the
    frame and crop redirects) are not reached by this header and use
    `is_private`."""
    slug = request.path_params.get("workspace")
    if slug is None:
        return
    private, digest = privacy().get(slug, (False, ""))
    if not private:
        return
    response.headers["Cache-Control"] = "private, no-store"
    if is_operator(token):
        return
    if token and digest and secrets.compare_digest(token_digest(token), digest):
        return
    if is_writer(slug, token):
        return
    raise HTTPException(status_code=404, detail=unknown_workspace(slug))


def require_writer(request: Request,
                   token: str = Header(default="", alias=ADMIN_HEADER)) -> None:
    """The admin token, or the write key of the workspace in the path: a
    client acting inside its own workspace and nowhere else."""
    if is_operator(token) or is_writer(request.path_params.get("workspace"), token):
        return
    raise HTTPException(status_code=401, detail="admin token or this workspace's write key required")


def unknown_workspace(slug: str) -> str:
    return f"no workspace '{slug}'. Known: {', '.join(public_slugs())}"


# One lock per (workspace, key), so two requests for the SAME rollup share one
# computation and two DIFFERENT rollups never wait on each other.
_rollup_locks: dict[tuple[str, str], threading.Lock] = {}
_refreshing: set[tuple[str, str]] = set()


def _rollup_lock(slug: str, key: str) -> threading.Lock:
    with _lock:
        return _rollup_locks.setdefault((slug, key), threading.Lock())


# The longest a value is re-stamped rather than recomputed, bounding the miss
# of a write that neither finishes a unit nor clears the cache.
REUSE_CEILING_S = 6 * 3600.0

# How long one reading of the data version is trusted, so many keys lapsing in
# one pass cost one probe.
VERSION_TRUST_S = 15.0
_version_seen: dict[str, tuple[float, Any]] = {}


def data_version(c: "Workspace"):
    """The workspace's data version, or None when the store cannot say. It
    moves when work lands in other processes, which cannot clear this cache."""
    now = time.monotonic()
    seen = _version_seen.get(c.slug)
    if seen and now - seen[0] < VERSION_TRUST_S:
        return seen[1]
    fn = getattr(getattr(c, "store", None), "data_version", None)
    try:
        v = fn() if fn else None
    except Exception:   # noqa: BLE001
        v = None
    _version_seen[c.slug] = (now, v)
    return v


def _log_refresh(line: str) -> None:
    try:
        from . import logs
        logs.emit(line)
    except Exception:   # noqa: BLE001
        pass


class Bulkhead:
    """At most `slots` expensive requests computing at once, whoever asks.

    Per-caller limits cannot see this traffic (it arrives via the internal site
    server, or from rotating addresses), so the bound is on the work. A request
    waits up to `wait_s` for a slot, holding no thread, then is told the archive
    is busy."""

    def __init__(self, slots: int, wait_s: float):
        self.slots, self.wait_s = int(slots), float(wait_s)
        self._sem = asyncio.Semaphore(max(1, self.slots))
        self.busy = 0          # refused since start

    async def enter(self) -> bool:
        try:
            await asyncio.wait_for(self._sem.acquire(), self.wait_s)
            return True
        except (asyncio.TimeoutError, TimeoutError):
            self.busy += 1
            return False

    def leave(self) -> None:
        self._sem.release()


def available_memory() -> int | None:
    """Bytes this process could still take, or None when the machine will not
    say: the smaller of the host's MemAvailable and the cgroup's headroom."""
    found = []
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    found.append(int(line.split()[1]) * 1024)
                    break
    except OSError:
        pass
    try:
        with open("/sys/fs/cgroup/memory.max") as f:
            limit = f.read().strip()
        if limit != "max":
            with open("/sys/fs/cgroup/memory.current") as f:
                found.append(int(limit) - int(f.read().strip()))
    except (OSError, ValueError):
        pass
    return min(found) if found else None


class ImageLane:
    """How many picture queries may decode and encode at once.

    The slots bound CPU (torch's thread count is process-wide, so concurrency is
    the only per-lane lever). A request is also admitted only while available
    memory minus its `allowance` stays above `reserve`, read at every admission.
    A refusal returns `busy` or `memory`."""

    def __init__(self, slots: int, wait_s: float, allowance: int, reserve: int,
                 memory=available_memory):
        self.slots, self.wait_s = max(1, int(slots)), float(wait_s)
        self.allowance, self.reserve = int(allowance), int(reserve)
        self._memory = memory
        self._sem = asyncio.Semaphore(self.slots)
        self.refused = {"busy": 0, "memory": 0}

    async def enter(self) -> str | None:
        """None when admitted, else why not. An admitted caller must `leave`.
        Memory is read after the slot is won, when the work would start."""
        try:
            await asyncio.wait_for(self._sem.acquire(), self.wait_s)
        except (asyncio.TimeoutError, TimeoutError):
            self.refused["busy"] += 1
            return "busy"
        free = self._memory()
        if free is not None and free - self.allowance < self.reserve:
            self._sem.release()
            self.refused["memory"] += 1
            return "memory"
        return None

    def leave(self) -> None:
        self._sem.release()


def _remember(c, key: str, version, at: float) -> None:
    versions = getattr(c, "versions", None)
    if versions is not None:
        versions[key] = (version, at)


def _refresh(c: "Workspace", key: str, fn) -> None:
    token = (c.slug, key)
    with _lock:
        if token in _refreshing:
            return
        _refreshing.add(token)

    def run():
        try:
            # read before computing: data landing meanwhile must make the
            # next check recompute
            v = data_version(c)
            began = time.monotonic()
            value = fn()
            took = time.monotonic() - began
            if took > 1.0:
                _log_refresh(f"[refresh] {c.slug}/{key} recomputed in {took:.1f}s")
            c.cache[key] = (time.monotonic(), value)
            _remember(c, key, v, time.monotonic())
            getattr(c, "stale", set()).discard(key)
        except Exception:      # noqa: BLE001 (a stale answer beats no answer)
            pass
        finally:
            with _lock:
                _refreshing.discard(token)
            release = getattr(c.store, "release", None)
            if release:
                release()      # a per-thread handle must not outlive its thread

    threading.Thread(target=run, name=f"warm-{key}", daemon=True).start()


def _corpus(c: "Workspace", key: str, fn, ttl: float = 30.0):
    """One whole-corpus rollup, never making a request wait for it twice.

      fresh   -> the value
      stale   -> the value now, and a refresh in the background
      absent  -> compute it; concurrent callers wait for that one computation

    A verdict marks a key stale (`mark_stale`) rather than removing it, so no
    request waits behind the rebuild.
    """
    return _corpus_entry(c, key, fn, ttl)[1]


def _corpus_entry(c: "Workspace", key: str, fn, ttl: float = 30.0,
                  wait: bool = True) -> tuple[float, Any] | None:
    """`_corpus` with the value's age: (computed at, value). `wait=False`
    kicks the refresh for an absent key and returns None instead of blocking."""
    now = time.monotonic()
    hit = c.cache.get(key)
    fresh = hit is not None and now - hit[0] < ttl and key not in getattr(c, "stale", ())
    if fresh:
        return hit
    if hit and key not in getattr(c, "stale", ()):
        # Lapsed, but nothing landed since: a recompute would return this
        # value, so re-stamp it.
        v = data_version(c)
        seen = getattr(c, "versions", {}).get(key)
        if v is not None and seen and seen[0] == v and now - seen[1] < REUSE_CEILING_S:
            entry = (now, hit[1])
            c.cache[key] = entry
            return entry
    if hit:
        _refresh(c, key, fn)
        return hit
    if not wait:
        _refresh(c, key, fn)
        return None
    with _rollup_lock(c.slug, key):
        # Whoever held the lock may have just filled it.
        hit = c.cache.get(key)
        if hit and time.monotonic() - hit[0] < ttl:
            return hit
        v = data_version(c)
        value = fn()
        entry = (time.monotonic(), value)
        c.cache[key] = entry
        _remember(c, key, v, entry[0])
        return entry


def mark_stale(c: "Workspace", prefix: str) -> None:
    """Every cached key under `prefix` is served-then-refreshed from now on,
    never dropped."""
    for k in list(c.cache):
        if k.startswith(prefix):
            c.stale.add(k)
