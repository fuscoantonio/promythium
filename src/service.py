"""The service: one entrypoint that configures, wires, works and serves.

It mounts public reads (public.py), token-guarded management (management.py)
and engine dispatch (dispatch.py), and runs the host's own work as background
threads (workers.py). Engines pull the heavy work through dispatch.

Run it: `python -m src.service`. A read-only replica sets
PROMYTHIUM_SERVICE_WORKERS=false and serves without touching the queue.
"""
import importlib.util
import os
import re
import time
import uuid
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response

from . import acquisition as acquisition_mod
from . import config as config_mod
from . import console as console_mod
from . import dispatch as dispatch_mod
from . import env
from . import extraction
from . import logs
from promythium_engine import client as engine_client
from . import management as management_mod
from . import metrics as metrics_mod
from . import public as public_mod
from . import semantic
from . import workers as workers_mod
from . import serving
from .adapters.sources import build as build_sources
from .serving import (_corpus, close_workspaces, known_workspaces,
                      matrix_residency, open_store, opened_workspaces,
                      require_metrics, security_headers, set_matrix_ceiling,
                      state)


# One Postgres connection per threadpool thread PER STORE, held for the life of
# the thread, and the process holds a root store plus one per workspace. So the
# threadpool size is a CONNECTION budget: anyio's default of 40 exhausts
# Postgres's 100.
DEFAULT_API_THREADS = 8


def thread_limit(env=None) -> int:
    """How many threads may serve sync endpoints at once."""
    raw = (env if env is not None else os.environ).get("PROMYTHIUM_API_THREADS")
    try:
        n = int(raw) if raw else DEFAULT_API_THREADS
    except ValueError:
        n = DEFAULT_API_THREADS
    return max(1, n)


def _require_encoder(engine_url: str) -> None:
    """Refuse to start when nothing here can encode a query.

    A build without the encoder layer (ENCODER=0) and no PROMYTHIUM_ENGINE_URL
    gets a LOCAL engine, and would otherwise fail on the first `similar` query
    rather than at boot.
    """
    if engine_url.strip():
        return
    if importlib.util.find_spec("sentence_transformers") is not None:
        return
    raise RuntimeError(
        "nothing can encode a query: sentence-transformers is not installed "
        "and PROMYTHIUM_ENGINE_URL is unset. Point it at a remote engine, or "
        "run an image built with ENCODER=1.")


@asynccontextmanager
async def lifespan(app: FastAPI):
    import anyio.to_thread

    anyio.to_thread.current_default_thread_limiter().total_tokens = thread_limit()
    # .env first: the store DSN and engine credentials resolve from the
    # process environment, not from whatever the shell sourced
    env.load()
    cfg = config_mod.load("config.yaml")
    log = logs.logger(component="service")
    from . import migrations
    migrations.upgrade(cfg.store.url, cfg.store.schema, log=log)
    # UNSCOPED: a handle that can list and create workspaces and nothing else.
    root, _ = open_store(cfg)
    engine_url = os.environ.get("PROMYTHIUM_ENGINE_URL", "")
    _require_encoder(engine_url)
    state["engine_url"] = engine_url
    # This engine handle serves the READ path (encoding queries). Batch
    # extraction never goes through it: engines pull that work via dispatch.
    acquisition_mod.remove_partials(Path(cfg.store.media_dir), log=log)
    state.update(cfg=cfg, root=root, log=log, engine=extraction.engine(
        cfg, url=engine_url,
        token=os.environ.get("PROMYTHIUM_ENGINE_TOKEN", ""),
        access_id=os.environ.get("PROMYTHIUM_ENGINE_ACCESS_ID", ""),
        access_secret=os.environ.get("PROMYTHIUM_ENGINE_ACCESS_SECRET", "")))

    started: list = []
    # Early enough: the caches it bounds are built lazily, long after this.
    ceiling = set_matrix_ceiling(
        float(cfg.section("service").get("matrix_ceiling_mb", 6144)))
    log(f"vector matrices are capped at {ceiling // 1024**2} MiB")

    wanted = roles(cfg)
    threads = []
    if "host-work" in wanted:
        threads.append(workers_mod.HostWorker(
            cfg, known_workspaces, log=logs.logger(component="host-work")))
        threads.append(workers_mod.AcquisitionWorker(
            cfg, known_workspaces, build_sources(cfg),
            log=logs.logger(component="acquisition")))
        # Its own loop: a channel walk takes minutes and must not sit inside
        # the pass that decides what to run next.
        threads.append(workers_mod.CatalogueWorker(
            cfg, known_workspaces, build_sources(cfg),
            log=logs.logger(component="catalogue"),
            poll_s=float(cfg.section("catalogue").get("poll_s", 300))))
    if "warm" in wanted:
        # Its own loop and cadence: a slow rollup must not sit inside the pass
        # that decides what to run next.
        threads.append(workers_mod.RollupWarmer(
            cfg, known_workspaces, log=logs.logger(component="warm"),
            poll_s=float(cfg.section("service").get("warm_s", 60)),
            groups=warm_groups(cfg)))
    for w in threads:
        w.start()
        started.append(w)
    if wanted:
        log(f"[service] workers up: {', '.join(sorted(wanted))}")
    else:
        log("[service] workers disabled: serving only")
    state["workers"] = started

    yield

    for w in started:
        w.stop()
    for w in started:
        w.join(timeout=10)
    close_workspaces()
    root.close()


# No published schema: it would map every admin and engine route for anyone.
app = FastAPI(title=config_mod.APP, lifespan=lifespan,
              docs_url=None, redoc_url=None, openapi_url=None)
# Wildcard origin is deliberate: reads are public, every write needs an
# explicit token header a browser never attaches ambiently, and there are no
# cookies (`allow_credentials` stays False). The operator's UI origin is not
# known statically.
# nosemgrep: python.fastapi.security.wildcard-cors.wildcard-cors
app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["GET", "POST"], allow_headers=["*"])

#: Internal callers on a private network, never limited (a site rendering
#: server-side arrives from one address). A private peer alone is NOT the test
#: when a proxy shares that network: see `counts_against_a_limit`.
_PRIVATE = ("127.", "::1", "10.", "192.168.", "172.16.", "172.17.", "172.18.",
            "172.19.", "172.2", "172.30.", "172.31.")

#: Answers that cost real work: a ranked or semantic read.
_COSTLY = ("/search", "/find", "/sections", "/scenes", "/onscreen", "/thread",
           "/stats/query", "/faces", "/moment/")

_limiter: "serving.Buckets | None" = None


def _caller_header() -> str:
    """The header a proxy in front sets to the caller's address
    (`public.client_ip_header`), lower case; "" when nothing proxies."""
    cfg = state.get("cfg")
    return str((cfg.section("public") if cfg else {}).get("client_ip_header") or "").strip().lower()


def _caller(request) -> str | None:
    """The outside caller's address, only from the configured proxy's header."""
    header = _caller_header()
    return request.headers.get(header) if header else None


def _limits():
    """Built once, from config, so an operator can retune without a deploy.
    `per_minute: 0` turns it off."""
    global _limiter
    if _limiter is None:
        section = state["cfg"].section("public")
        _limiter = serving.Buckets(
            per_minute=float(section.get("rate_limit_per_minute", 60) or 0),
            burst=float(section.get("rate_limit_burst", 20) or 1))
    return _limiter


def counts_against_a_limit(path: str, peer: str, caller: "str | None") -> bool:
    """Is this request one the limiter should count?

    `caller` is the address the proxy in front put in `public.client_ip_header`.
    Its PRESENCE, not the peer address, says a request came from outside: the
    proxy's own peer address is private too.
    """
    if not caller and peer.startswith(_PRIVATE):
        return False                      # a site, the console, a healthcheck
    if "/admin/" in path or "/dispatch/" in path:
        return False                      # token-bearing; the operator and the engines
    return any(k in path for k in _COSTLY)


@app.middleware("http")
async def rate_limit(request, call_next):
    """Refuse a caller asking for expensive answers faster than anyone reading
    them could. Middleware, not a dependency, so it answers BEFORE the route's
    dependencies run.
    """
    peer = request.client.host if request.client else ""
    caller = _caller(request)
    if not counts_against_a_limit(request.url.path, peer, caller):
        return await call_next(request)
    wait = _limits().take(caller or _client_ip(request) or peer or "?",
                          time.monotonic())
    if wait > 0:
        return JSONResponse(
            {"detail": "too many expensive requests; slow down"},
            status_code=429,
            headers={"Retry-After": str(max(1, int(wait + 0.999)))})
    return await call_next(request)


_bulkhead = None   # serving.Bulkhead, False when switched off, None until built


def _costly_bulkhead():
    """Built once, from config, like `_limits`. `costly_slots: 0` turns it off."""
    global _bulkhead
    if _bulkhead is None:
        section = state["cfg"].section("public")
        slots = int(section.get("costly_slots", 6) or 0)
        _bulkhead = serving.Bulkhead(slots, float(section.get("costly_wait_s", 8))) if slots > 0 else False
    return _bulkhead


def is_costly(path: str) -> bool:
    """A public read that costs real work, with the per-caller limit's
    exemptions."""
    if "/admin/" in path or "/dispatch/" in path:
        return False
    return any(k in path for k in _COSTLY)


@app.middleware("http")
async def costly_bulkhead(request, call_next):
    """Bound the expensive work in flight, from every caller together."""
    bh = _costly_bulkhead() if is_costly(request.url.path) else None
    if not bh:
        return await call_next(request)
    if not await bh.enter():
        logs.emit(f"[busy] {request.url.path}: no slot in {bh.wait_s:.0f}s "
                  f"({bh.slots} computing); refused, {bh.busy} since start", level="warning")
        return JSONResponse({"detail": "the archive is busy right now; try again in a moment"},
                            status_code=503, headers={"Retry-After": "5"})
    try:
        return await call_next(request)
    finally:
        bh.leave()


@app.middleware("http")
async def _security_headers_backstop(request, call_next):
    """The same headers on answers that never reach a route.

    `security_headers` is a router dependency, which only runs once a route is
    matched: a 404, a 405 or a 422 from the router never ran it. It uses
    `setdefault`, so the dependency's values stand.
    """
    response = await call_next(request)
    security_headers(response)
    return response


app.include_router(public_mod.router)
app.include_router(management_mod.router)
app.include_router(management_mod.workspace_router)
app.include_router(dispatch_mod.router)
app.include_router(console_mod.router)

_metrics = metrics_mod.Cached()


def _metric_families():
    """Only what the service itself owns, and only what is already resident:
    a scrape must not open a store to report on it.
    """
    opened = opened_workspaces()
    families = [
        ("promythium_up", "gauge", "Whether the service is serving.", [({}, 1)]),
        ("promythium_resident_bytes", "gauge",
         "Resident set of the service process. The binding constraint on a "
         "small host is this number, not the store.",
         [({}, metrics_mod.resident_bytes())]),
        ("promythium_engine_remote", "gauge",
         "1 when query encoding is forwarded to a remote engine.",
         [({}, 1 if state.get("engine_url") else 0)]),
        ("promythium_workers_up", "gauge",
         "Background workers running in this process.",
         [({}, sum(1 for w in state.get("workers", []) if w.is_alive()))]),
        ("promythium_redo_queued", "gauge",
         "Operator-forced re-runs waiting in memory.",
         [({}, len(workers_mod.redo_queue))]),
        ("promythium_workspaces_open", "gauge",
         "Workspaces with an open store in this process.", [({}, len(opened))]),
    ]
    _residency = matrix_residency()
    content, entities, resident, built, vectors = [], [], [], [], []
    rankable, foreign = [], []
    for slug, workspace in opened:
        # The memoised census only: a scrape never forces the count. Absent
        # until the warmer counts, so `== 0` does not fire at startup.
        rank = semantic.rankability(workspace.vectors, state["cfg"])
        if rank is not None:
            rankable.append(({"workspace": slug, "encoder": rank["want"]}, rank["rankable"]))
            foreign.append(({"workspace": slug}, rank["foreign"]))
        content.append(({"workspace": slug}, len(workspace.store.all_content_ids())))
        entities.append(({"workspace": slug}, len(workspace.store.get_entities())))
        # The semantic index's size. A count over a million rows: held for
        # minutes and refreshed behind the scrape, never computed by it.
        vectors.append(({"workspace": slug}, _corpus(
            workspace, "metrics:text_vectors",
            workspace.store.count_text_vectors, ttl=300.0)))
        for kind, cache in (("text", workspace.vectors), ("keyframe", workspace.keyframes)):
            is_built, nbytes = cache.footprint()
            resident.append(({"workspace": slug, "kind": kind}, nbytes))
            built.append(({"workspace": slug, "kind": kind}, 1 if is_built else 0))
    families += [
        ("promythium_content_total", "gauge", "Content rows per workspace.", content),
        ("promythium_entities_total", "gauge", "Entities per workspace.", entities),
        ("promythium_text_vectors", "gauge",
         "Segment text vectors per workspace: the semantic index. Falls when "
         "a re-cut drops segments and only an engine refills it.", vectors),
        ("promythium_vectors_rankable", "gauge",
         "Stored segment vectors written by the encoder queries use. Zero with "
         "vectors stored is a deployment whose every semantic search is a 503 "
         "(#1194).", rankable),
        ("promythium_vectors_foreign", "gauge",
         "Stored segment vectors written by some other encoder: the rollback "
         "during an encoder change, dead weight after it (#1177).", foreign),
        ("promythium_matrix_bytes", "gauge",
         "Bytes held by a resident query matrix. Reported, never built.",
         resident),
        ("promythium_matrix_built", "gauge",
         "1 when a query matrix is resident.", built),
        # A rising `evictions_total` means the working set has outgrown the
        # ceiling and matrices are being rebuilt per request.
        ("promythium_matrix_ceiling_bytes", "gauge",
         "Bytes of query matrix this process may hold in total.",
         [({}, _residency["ceiling"])]),
        ("promythium_matrix_held_bytes", "gauge",
         "Bytes of query matrix held against that ceiling.",
         [({}, _residency["held"])]),
        ("promythium_matrix_evictions_total", "counter",
         "Matrices dropped to stay under the ceiling since start.",
         [({}, _residency["evictions"])]),
    ]
    return families


@app.get("/metrics", dependencies=[Depends(require_metrics)])
def metrics():
    """Gated: every path is public through the tunnel."""
    return Response(content=_metrics.text(_metric_families),
                    media_type=metrics_mod.CONTENT_TYPE)


@app.get("/healthz")
def healthz() -> dict:
    """Deployment-wide, so it stays answerable when a workspace does not resolve."""
    # No workspace is in scope here; encoder mismatch is checked per query by
    # `semantic.search`.
    return {"ok": True, "version": engine_client.VERSION,
            "encoder": semantic.serving_name(state["cfg"]),
            "embedding_with": semantic.encoder_name(state["cfg"]),
            # a matrix not resident yet is a `similar` that answers nothing
            "matrices": matrix_residency(),
            "workers": sum(1 for w in state.get("workers", []) if w.is_alive()),
            # public ones only: /healthz answers anyone
            "workspaces": serving.public_slugs()}


# A client-supplied correlation id is bounded and character-checked before it
# reaches a log line (log injection, label cardinality).
_REQUEST_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")

# Behind a proxy the peer address is the proxy. These carry the caller, after
# the one configured as `public.client_ip_header`.
_CLIENT_IP_HEADERS = ("x-forwarded-for", "x-real-ip")

# Paths whose SUCCESSES are not logged. Their failures still are.
_QUIET_PATHS = frozenset({"/healthz", "/metrics"})


def _client_ip(request) -> str | None:
    for h in (_caller_header(), *_CLIENT_IP_HEADERS):
        if not h:
            continue
        got = request.headers.get(h)
        if got:
            # X-Forwarded-For is a chain; the client is the first entry.
            return got.split(",")[0].strip()[:64] or None
    return request.client.host if request.client else None


@app.middleware("http")
async def audit(request, call_next):
    """One structured line per request, and an id that ties it to everything
    the request went on to log.

    The id is taken from a sane `X-Request-Id` or minted, and returned on the
    response. Headers are NOT recorded (the admin token is one); the query
    string is its own field so it can be dropped.
    """
    # Filtered on the way OUT: a failing probe is still logged.
    probe = request.url.path in _QUIET_PATHS
    given = request.headers.get("x-request-id", "")
    rid = given if _REQUEST_ID.match(given) else uuid.uuid4().hex[:16]
    token = logs.request_id.set(rid)
    began = time.monotonic()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        response.headers["X-Request-Id"] = rid
        return response
    finally:
        if not (probe and status < 400):
            # an audit trail, not news: a good request is `debug`
            logs.emit(f"{request.method} {request.url.path} {status}",
                      level="warning" if status >= 500
                      else "debug" if status < 400 else "notice",
                      component="access", method=request.method,
                      path=request.url.path,
                      query=str(request.url.query) or None,
                      status=status,
                      ms=round((time.monotonic() - began) * 1000, 1),
                      ip=_client_ip(request),
                      referrer=request.headers.get("referer"),
                      agent=(request.headers.get("user-agent")
                             or "")[:200] or None)
        logs.request_id.reset(token)


@app.middleware("http")
async def revalidate_assets(request, call_next):
    """The page and its script ship as one unit: a cached app.js against a new
    index.html sends the old query shape. no-cache still lets the browser keep
    the file, it just has to revalidate."""
    response = await call_next(request)
    if not request.url.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-cache"
    return response


def roles(cfg) -> set[str]:
    """Which background roles this instance runs, from config alone.

    Two separable flags: `service.workers` is processing (host work,
    acquisition, cataloguing), `service.warm` is serving (the matrix and rollup
    warmer). `warm` defaults to `workers`.
    """
    section = cfg.section("service")
    workers = bool(section.get("workers", True))
    out: set[str] = set()
    if workers:
        out |= {"host-work", "acquisition", "catalogue"}
    if warm_groups(cfg):
        out.add("warm")
    return out


def warm_groups(cfg) -> set[str]:
    """Which groups of rollups this instance keeps warm.

    `service.warm` is a bool or a comma list of `public`, `matrices`,
    `review`. `true` (or unset with workers on) is all three; `false` is none.
    """
    from . import workers as workers_mod

    section = cfg.section("service")
    raw = section.get("warm")
    if raw is None:
        raw = bool(section.get("workers", True))
    if isinstance(raw, bool):
        return set(workers_mod.RollupWarmer.GROUPS) if raw else set()
    text = str(raw).strip().lower()
    if text in ("true", "yes", "on", "all"):
        return set(workers_mod.RollupWarmer.GROUPS)
    if text in ("false", "no", "off", "none", ""):
        return set()
    return {g.strip() for g in text.split(",") if g.strip()} \
        & set(workers_mod.RollupWarmer.GROUPS)


def main() -> None:
    import uvicorn

    from . import exitwatch

    # so an exit with no shutdown line still says what ended it
    exitwatch.install()
    try:
        # no uvicorn access log: `audit` above IS the access log
        uvicorn.run(app, host=os.environ.get("HOST", "127.0.0.1"),
                    port=int(os.environ.get("PORT", "8000")), access_log=False)
    finally:
        logs.emit("uvicorn.run returned", level="warning")


if __name__ == "__main__":
    main()
