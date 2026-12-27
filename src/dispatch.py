"""The engine surface: engines pull work, the host decides what to hand back.

The engine asks "anything for me?" with the capabilities it can do; the host orders
every candidate by request priority and hands back one job. Priority, escalation and
fairness stay in the scheduler.

One job bundles every ready media unit of one content the engine advertises, and a unit
whose only missing dependencies ride in the same job joins it; the engine orders them
in-pass. Store-derived inputs (`text_vectors`, `analysis`) travel inline instead, one
unit per job. Media stays with the host; the engine receives bytes.

The fence: a result or a finish is accepted only while the run still holds its claim, so
a late writer hears 409/410 instead of silently winning the last write.
"""
import inspect
import re
import threading
import time
from pathlib import Path

from fastapi import (APIRouter, Depends, HTTPException, Query, Request,
                     Response)
from fastapi.responses import FileResponse, RedirectResponse
from pydantic import BaseModel

from . import scheduler as scheduler_mod
from . import fleet as fleet_mod
from . import workers as workers_mod
from .adapters.store_queue import StoreQueue
from .models import media_here
from .scheduler import BY_CAPABILITY, BY_ENGINE_STAGE, Scheduler, Work
from . import storage
from .serving import (is_private, known_workspaces, require_dispatch, resolve,
                      security_headers, state)
from .stages import get_payload, get_persist
from .stages import content_summaries as summaries_mod
from .stages import section_activities as activities_mod
from .stages.base import digest as stages_digest

router = APIRouter(dependencies=[Depends(require_dispatch),
                                 Depends(security_headers)])

#: A suffix reaches the filesystem as a filename, so it is validated rather than
#: sanitised.
SUFFIX = re.compile(r"^[a-z0-9]{1,5}$")


class _Claim(BaseModel):
    capabilities: list[str]
    engine: str | None = None
    # Which sources this node can currently reach, measured by the node from its own
    # failures. Empty means "do not offer me fetching"; the node still does extraction.
    sources: list[str] = []


class _Result(BaseModel):
    capability: str
    # the capability's as_jsonable result. None when the engine shed it (audio-only
    # media has no faces), which is not a failure
    result: dict | None = None


class _Fail(BaseModel):
    capability: str | None = None
    error: str = ""


def _log(msg: str) -> None:
    state.get("log", print)(msg)


def _lease_s() -> float:
    return float(state["cfg"].section("scheduler").get("lease_s", 900))


def _media_ok(content) -> bool:
    """Whether this content's bytes can be handed to an engine at all. One definition,
    shared with the scheduler. A key counts only where this process can sign for it, or
    the job would fail at the media call instead of never being offered.
    """
    return media_here(content, can_sign=storage.can_sign())


#: When each capability was last handed out, by this process. A restart forgets it,
#: which costs one round of the rotation.
_served: dict[str, float] = {}

_DECLARED = {e.capability: i for i, e in enumerate(scheduler_mod.ENGINE)}


def fair_order(candidates: list, served: dict[str, float]) -> list:
    """Priority first; within a band, the capability served longest ago first;
    declaration order breaks ties. Stable, so a capability's own seeds keep the
    plan's order.

    Every claim hands out the first claimable seed, so sorting by declaration alone
    starves every capability behind the first busy one. Least-recently-served rather
    than shortest-job-first: the host has no lane table (which work is GPU-bound is a
    fact about someone else's machine), and rotation makes consecutive claims overlap
    on the engine's separate lanes. It also caps what a paid or quota-limited
    capability can take.

    `served` is by capability, not by unit, so large and small backlogs rotate at the
    same rate. A capability never served sorts first.
    """
    return sorted(candidates, key=lambda c: (
        -c[1].priority,
        served.get(c[1].capability, 0.0),
        _DECLARED.get(c[1].capability, len(_DECLARED))))


#: Extraction claims handed out since the last fetch was offered. Process-wide like
#: `_served`.
_since_fetch = {"n": 0}


def record_served(served: dict[str, float], job: dict, now: float) -> None:
    """Every capability in the job just handed out was served now, the bundled ones too,
    or a bundled capability would look starved and jump the next claim.
    """
    for u in job.get("units") or ():
        served[u["capability"]] = now


@router.post("/api/dispatch/claim")
def claim(body: _Claim):
    """Hand the asking engine the best job it can do, or 204 for none.

    The host claims the run rows on the engine's behalf (exactly-once under
    `idx_run_claim`), so two engines asking at once never get the same unit.
    """
    t0 = time.perf_counter()
    spent: dict[str, float] = {}
    reads: dict[str, int] = {}
    plans: dict[str, dict] = {}
    answer = None
    try:
        answer = _claim(body, spent, reads, plans)
        return answer
    finally:
        for slug, plan in plans.items():
            _absorb(spent, reads, slug, plan["scheduler"])
        _report_slow(time.perf_counter() - t0, spent, reads, answer)


def _report_slow(total: float, spent: dict, reads: dict, answer) -> None:
    """One line for a claim slower than `dispatch.slow_claim_s`, its parts
    slowest first: claims are planned in the process that serves the public
    pages, so a slow one is felt there (#44)."""
    floor = float(state["cfg"].section("dispatch").get("slow_claim_s", 2.0) or 0)
    if not floor or total < floor:
        return
    if isinstance(answer, dict):
        what = answer.get("kind") or ", ".join(u["capability"] for u in answer.get("units") or [])
    else:
        what = "nothing to hand out"
    parts = ", ".join(f"{k} {v:.2f}" for k, v in sorted(spent.items(), key=lambda kv: -kv[1]) if v >= 0.05)
    counted = ", ".join(f"{k} {n:,}" for k, n in sorted(reads.items()))
    _log(f"[dispatch] slow claim {total:.1f} s, {what}: {parts or 'no part over 0.05 s'}"
         + (f"; read one by one: {counted}" if counted else ""))


class _Timer:
    """Adds the seconds inside a `with` to `spent[part]`."""
    def __init__(self, spent: dict, part: str):
        self.spent, self.part = spent, part

    def __enter__(self):
        self.t0 = time.perf_counter()

    def __exit__(self, *_exc):
        self.spent[self.part] = self.spent.get(self.part, 0.0) + time.perf_counter() - self.t0


def _absorb(spent: dict, reads: dict, slug: str, scheduler) -> None:
    for k, v in scheduler.spent.items():
        spent[f"{slug} {k}"] = spent.get(f"{slug} {k}", 0.0) + v
    for k, n in scheduler.reads.items():
        reads[k] = reads.get(k, 0) + n


def _plan(workspace, cfg, plans: dict, spent: dict) -> dict:
    """This claim's planner for a workspace and what it reads about failures,
    made once and shared by the engine plan, every claim attempt and the fetch
    plan: nothing they read changes between them (#44)."""
    got = plans.get(workspace.slug)
    if got is None:
        slug = workspace.slug
        with _Timer(spent, f"{slug} holds"):
            scheduler = Scheduler(workspace.store, can_sign=storage.can_sign,
                                  holds=set((workspace.store.workspace_metadata().get("holds") or {})))
        with _Timer(spent, f"{slug} failures"):
            failed = scheduler.failed()
        with _Timer(spent, f"{slug} cooling"):
            cooling = scheduler_mod.cooling_off(workspace.store, cfg, failed=failed)
            source_held = scheduler_mod.source_cooling(workspace.store, cfg, failed=failed)
        got = plans[slug] = {"scheduler": scheduler, "cooling": cooling, "source_held": source_held}
    return got


def _claim(body: _Claim, spent: dict, reads: dict, plans: dict):
    # an agent built before #49 advertises the capabilities' old names
    supported = {scheduler_mod.canonical(c) for c in body.capabilities}
    unknown = sorted(supported - scheduler_mod.capability_names())
    if unknown:
        raise HTTPException(422, f"unknown capabilities: {', '.join(unknown)}")
    if not supported:
        raise HTTPException(422, "an engine must advertise at least one "
                                 "capability")

    # Remembered so the host can answer "is anyone able to do this", recorded after
    # validation so a rejected advertisement vouches for nothing. Written through to the
    # store too, because the process drawing the Processing page is not the one engines
    # claim against. Any workspace's store: `engine_seen` is a fact about the deployment
    # and carries no workspace_id. None where a deployment has no workspace yet, and
    # `advertised` then keeps the in-memory answer.
    _any = next(iter(known_workspaces()), None)
    fleet_mod.fleet.advertised(getattr(_any, "store", None),
                               body.engine or "", supported)

    cfg = state["cfg"]
    # An empty `section_activities.labels` switches labelling off, so no engine is
    # handed such a unit, a redo included. Removed after the advertisement is recorded
    # (the engine can still do it), and not offered rather than handed an empty payload,
    # which would land `done` and strike the unit off for good.
    if not activities_mod.enabled(cfg):
        supported = supported - {activities_mod.NAME}
    # ...and summaries, the same way: an empty `content_summaries.version` is the
    # switch.
    if not summaries_mod.enabled(cfg):
        supported = supported - {summaries_mod.NAME}
    # Forced work first, one at a time. Popping the in-memory redo queue is destructive,
    # so a unit taken and not dispatched would be gone: peek-claim-or-put-back, and
    # never touch the queue once something else has been handed out.
    for workspace in known_workspaces():
        with _Timer(spent, "redo"):
            mine = _offerable(workspace, supported, cfg)
            forced = workers_mod.engine_redo_unit(workspace.slug, mine)
        if forced is None:
            continue
        job = _try_claim(workspace, forced, {}, mine)
        if job is None:
            # not dispatchable right now (no media, or claimed elsewhere): it stays the
            # operator's outstanding order
            workers_mod.redo_queue.add(
                workspace.slug, [Work(forced.stage, forced.content_id,
                                      forced.reason)])
            continue
        _log(f"[dispatch] {body.engine or 'engine'} <- redo "
             f"{workspace.slug}/{job['content']['external_id']}: "
             + ", ".join(u['capability'] for u in job['units']))
        return job

    # Describing first: reading an entry's metadata the host was refused is one
    # subprocess, no bytes, seconds. It cannot starve anything, and it is what turns a
    # listing entry into a content the planner can want.
    if body.sources:
        for workspace in known_workspaces():
            with _Timer(spent, f"{workspace.slug} describe"):
                job = _try_describe(workspace, set(body.sources), cfg)
            if job is not None:
                _log(f"[dispatch] {body.engine or 'node'} <- describe "
                     f"{workspace.slug}/{job['external_id']}")
                return job

    # A fetch every so often: after `fetch_every` extraction claims a waiting fetch goes
    # first, so a new content does not wait behind the whole backfill. The disk stays
    # guarded by `min_free_gb`.
    every = int(cfg.section("dispatch").get("fetch_every", 0) or 0)
    if body.sources and every and _since_fetch["n"] >= every:
        for workspace in known_workspaces():
            job = _try_fetch(workspace, set(body.sources), cfg, _plan(workspace, cfg, plans, spent))
            if job is not None:
                _since_fetch["n"] = 0
                _log(f"[dispatch] {body.engine or 'node'} <- fetch (interleaved) "
                     f"{workspace.slug}/{job['content']['external_id']}")
                return job

    candidates: list[tuple] = []
    for workspace in known_workspaces():
        slug = workspace.slug
        plan = _plan(workspace, cfg, plans, spent)
        scheduler, cooling = plan["scheduler"], plan["cooling"]
        mine = _offerable(workspace, supported, cfg)
        with _Timer(spent, f"{slug} refused"):
            refusals = scheduler_mod.refused(workspace.store, cfg)
        seeds, wanted = scheduler.engine_plan(
            mine, cooling, source_held=plan["source_held"], refused=refusals)
        for seed in seeds:
            candidates.append((workspace, seed, wanted, cooling, mine))

    candidates = fair_order(candidates, _served)

    for workspace, seed, wanted, cooling, mine in candidates:
        with _Timer(spent, "claiming"):
            job = _try_claim(workspace, seed, wanted, mine, cooling,
                             scheduler=plans[workspace.slug]["scheduler"])
        if job is not None:
            record_served(_served, job, time.monotonic())
            _since_fetch["n"] += 1
            _log(f"[dispatch] {body.engine or 'engine'} <- "
                 f"{workspace.slug}/{job['content']['external_id']}: "
                 + ", ".join(u['capability'] for u in job['units']))
            return job

    # Fetching last: work that completes something already paid for drains before work
    # that starts something new. Fetch-first starved every extraction and filled the
    # disk with unprocessed media. A node with nothing to extract still fetches.
    if body.sources:
        for workspace in known_workspaces():
            job = _try_fetch(workspace, set(body.sources), cfg, _plan(workspace, cfg, plans, spent))
            if job is not None:
                _since_fetch["n"] = 0
                _log(f"[dispatch] {body.engine or 'node'} <- fetch "
                     f"{workspace.slug}/{job['content']['external_id']}")
                return job
    return Response(status_code=204)


def _try_describe(workspace, reachable: set[str], cfg) -> dict | None:
    """Lease one listed-but-unread entry to a node that can reach its source.

    The lease is the row's own `offered_at`, not a run: there is no content to run
    against yet. An offer nobody completes is re-offered after `lease_s`.
    """
    from .adapters.sources import build as build_sources, for_uri

    store = workspace.store
    if not callable(getattr(store, "claim_pending", None)):
        return None
    lease_s = float(cfg.section("scheduler").get("lease_s", 900))
    sources = build_sources(cfg)
    # A few rows, not one: the first waiting entry may belong to a source this node
    # cannot reach, and it must not block the ones it can.
    for _ in range(8):
        row = store.claim_pending(lease_s)
        if row is None:
            break
        src = for_uri(sources, row["uri"])
        if src is None or getattr(src, "name", "") not in reachable:
            continue
        return {"kind": "describe", "workspace": workspace.slug,
                "external_id": row["external_id"], "uri": row["uri"],
                "source": getattr(src, "name", ""), "lease_s": lease_s,
                "title": row.get("title"), "attempts": row.get("attempts")}
    return _try_redescribe(workspace, reachable, cfg, sources, lease_s)


#: workspace slug -> when a held content was last handed out for a re-read. One per
#: `realign.min_gap_s`: the source is someone else's server.
_redescribed_at: dict[str, float] = {}
#: ...checked and stamped under this, so two lanes of one node polling in the same
#: millisecond cannot both pass the gap.
_redescribe_lock = threading.Lock()


def _try_redescribe(workspace, reachable: set[str], cfg, sources, lease_s: float) -> dict | None:
    """Lease one held content whose source is due a re-read.

    The walk's flat listing never carries chapters, so chapters a publisher adds later
    are never seen otherwise. The same `describe` job a node runs for an unread entry,
    pointed at a row we hold; `realign_described` takes what moved.

    Bounded three ways: the store picks only public, chapterless, recently published (or
    operator-marked) content not checked within `recheck_s`; one offer per `min_gap_s`;
    and the lease is the row's own metadata stamp.
    """
    from .adapters.sources import for_uri

    store = workspace.store
    claim = getattr(store, "claim_redescribe", None)
    section = cfg.section("realign")
    if not callable(claim) or not section.get("enabled", True):
        return None
    with _redescribe_lock:
        if time.monotonic() - _redescribed_at.get(workspace.slug, 0.0) < float(section.get("min_gap_s", 15)):
            return None
        for _ in range(8):
            row = claim(lease_s, int(section.get("window_days", 30)), float(section.get("recheck_s", 7 * 86400)))
            if row is None:
                return None
            src = for_uri(sources, row["uri"])
            if src is None or getattr(src, "name", "") not in reachable:
                continue
            _redescribed_at[workspace.slug] = time.monotonic()
            return {"kind": "describe", "workspace": workspace.slug,
                    "external_id": row["external_id"], "uri": row["uri"],
                    "source": getattr(src, "name", ""), "lease_s": lease_s,
                    "title": row.get("title"), "attempts": None, "held": True}
    return None


class _Described(BaseModel):
    external_id: str
    uri: str
    title: str | None = None
    published_at: str | None = None
    duration_s: float | None = None
    content_type: str | None = None
    metadata: dict = {}


@router.post("/api/dispatch/{workspace}/describe/{external_id}")
def described(workspace: str, external_id: str, body: _Described) -> dict:
    """A node read the metadata the host could not. Admitted through the same door a
    walk uses, so downstream sees one kind of content whoever read it.
    """
    from . import catalog as catalog_mod
    from .adapters.sources import build as build_sources
    from .models import SourceItem

    c = resolve(workspace)
    store = c.store
    if body.external_id != external_id:
        raise HTTPException(422, "the body names a different id than the path")
    row = store.conn.execute(
        *_pending_sql(store, external_id)).fetchone()
    if row is None:
        # Not a listing entry: a held content a node re-read for us.
        content = store.find_content_by_external_id(external_id)
        if content is None:
            raise HTTPException(404, f"{external_id} is neither pending nor held in {workspace}")
        if not (content.metadata or {}).get(catalog_mod.REALIGN_OFFERED):
            raise HTTPException(409, f"{external_id} was never offered for a re-read; claim it first")
        item = SourceItem(external_id=external_id, uri=body.uri, title=body.title,
                          published_at=body.published_at, duration_s=body.duration_s,
                          content_type=body.content_type, metadata=dict(body.metadata or {}))
        changed = catalog_mod.realign_described(store, content, item, log=_log)
        _log(f"[dispatch] {workspace}/{external_id} re-described by a node -> "
             + (", ".join(changed) if changed else "nothing moved"))
        return {"content_id": content.id, "status": "realigned", "changed": changed}
    row = dict(row)
    if not row.get("offered_at"):
        raise HTTPException(409, f"{external_id} was never offered; claim it first")
    source = store.get_source(row["source_id"]) if row.get("source_id") else None
    if source is None:
        # the source was removed since the entry was listed: admit it as the
        # entry itself says, with nothing to request
        source = {"id": None, "uri": body.uri, "content_type": body.content_type or row.get("content_type") or "episode",
                  "capabilities": None, "priority": 0}
    item = SourceItem(external_id=external_id, uri=body.uri, title=body.title,
                      published_at=body.published_at, duration_s=body.duration_s,
                      content_type=body.content_type, metadata=dict(body.metadata or {}))
    cid, request_id = catalog_mod.admit_described(store, build_sources(state["cfg"]), source, item)
    _log(f"[dispatch] {workspace}/{external_id} described by a node -> content {cid}"
         + (f", request {request_id}" if request_id else ""))
    return {"content_id": cid, "request_id": request_id, "status": "admitted"}


@router.post("/api/dispatch/{workspace}/describe/{external_id}/fail")
def describe_failed(workspace: str, external_id: str, body: _Fail) -> dict:
    """The node could not read it either. Recorded on the row; the lease keeps it from
    being re-offered at once.
    """
    c = resolve(workspace)
    store = c.store
    reason = (body.error or "")[:500] or None
    if store.conn.execute(*_pending_sql(store, external_id)).fetchone() is not None:
        store.pending_failed(external_id, reason)
        return {"external_id": external_id, "status": "failed"}
    # A held content's re-read was refused. A refusal is an answer: stamp the check so
    # it is not asked again until `recheck_s`, and when the source says the content is
    # members-only, record that.
    from . import catalog as catalog_mod
    from .adapters.sources import build as build_sources, for_uri
    from datetime import datetime, timezone
    content = store.find_content_by_external_id(external_id)
    if content is None:
        raise HTTPException(404, f"{external_id} is neither pending nor held in {workspace}")
    store.set_content_metadata(content.id, {
        catalog_mod.REALIGN_CHECKED: datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        catalog_mod.REALIGN_OFFERED: None, catalog_mod.REALIGN_DUE: None,
        "realign_last_error": reason})
    src = for_uri(build_sources(state["cfg"]), content.uri or "")
    kind = catalog_mod._kind(src, reason or "") if src is not None else "error"
    if kind == "restricted" and callable(getattr(store, "set_entitlement", None)):
        store.set_entitlement(content.id, "members")
        _log(f"[dispatch] {workspace}/{external_id}: the source says members-only; recorded")
    return {"external_id": external_id, "status": "failed", "kind": kind}


def _pending_sql(store, external_id: str):
    ph = "%s" if "Postgres" in type(store).__name__ else "?"
    return (f"SELECT * FROM pending_content WHERE workspace_id={ph} AND external_id={ph}",
            (store.workspace_id, external_id))


def _try_fetch(workspace, reachable: set[str], cfg, plan: dict | None = None) -> dict | None:
    """Claim one acquisition unit for a node that can reach its source.

    The claim is the `ingest` run row, as for the service's own acquisition worker, so a
    node and the host cannot both take the same content, and a dead node's lease expires
    like any other. No second queue.
    """
    from . import catalog as catalog_mod
    from .adapters.sources import build as build_sources, for_uri

    # Off by default: the safe direction is the host keeping work it can do. A
    # deployment whose nodes carry their own entitlements sets it.
    offer_gated = bool(cfg.section("ingest").get("offer_entitled_to_nodes",
                                                 False))
    plan = plan if plan is not None else _plan(workspace, cfg, {}, {})
    scheduler = plan["scheduler"]
    sources = build_sources(cfg)
    lease_s = float(cfg.section("scheduler").get("lease_s", 900))
    queue = StoreQueue(workspace.store)

    for work in scheduler.acquisition_ready(plan["cooling"], plan["source_held"]):
        content = workspace.store.get_content(work.content_id)
        if content is None or not content.uri:
            continue
        src = for_uri(sources, content.uri)
        # `name`, not the class: what a node advertises is the adapter's own word, so
        # the two cannot drift apart.
        if src is None or getattr(src, "name", "") not in reachable:
            continue
        # Content that needs an entitlement is not offered to a remote node: the
        # membership lives in the host's cookie jar, and a node that claims it fails
        # while the host, which can fetch it, never gets the chance. Known from the
        # catalogue rather than learned by failing.
        if catalog_mod.needs_entitlement(content.metadata) and not offer_gated:
            continue
        run_id = queue.claim(scheduler_mod.ACQUISITION_STAGE,
                             work.content_id, lease_s)
        if run_id is None:
            continue                    # someone else took it between plan and claim
        return {"kind": "fetch", "workspace": workspace.slug,
                "run_id": run_id, "lease_s": lease_s,
                "source": getattr(src, "name", ""),
                "content": {"id": content.id,
                            "external_id": content.external_id,
                            "title": content.title,
                            "uri": content.uri,
                            "extent": content.extent}}


def _offerable(workspace, supported: set[str], cfg) -> set[str]:
    """What of `supported` this workspace may hand out now.

    A held stage's capability is taken out here as well as in the planner, because the
    redo queue bypasses the planner: a queued paid redo would otherwise be handed out,
    paid for, and fail with the same 402.
    """
    holds = set(workspace.store.workspace_metadata().get("holds") or {})
    return {cap for cap in supported
            if BY_CAPABILITY.get(cap) is None or BY_CAPABILITY[cap].stage not in holds}


def _held(store, status: int, workspace: str) -> None:
    scheduler_mod.hold_paid(store, status, log=state.get("log", print),
                            workspace=workspace)


def _account_stop_in(result) -> int | None:
    """402 or 429 when any item of a paid result failed on the account."""
    if not isinstance(result, dict):
        return None
    for entry in result.get("failed") or ():
        why = entry[1] if isinstance(entry, (list, tuple)) and len(entry) > 1 else entry
        status = scheduler_mod.account_stop(why)
        if status:
            return status
    return None


def _try_claim(workspace, seed, wanted, supported, cooling=None, scheduler=None) -> dict | None:
    """`scheduler`, when given, is the one that planned `seed`: bundling reads
    the ledger it already holds rather than the whole ledger again (#44)."""
    store, cfg = workspace.store, state["cfg"]
    if scheduler is None:
        scheduler = Scheduler(store, can_sign=storage.can_sign,
                              holds=set((store.workspace_metadata().get("holds") or {})))
    content = store.get_content(seed.content_id)
    if content is None:
        return None

    if seed.input == "media":
        if not _media_ok(content):
            return None                 # acquisition has not landed the bytes
        units = scheduler.bundle(seed, wanted, supported, cooling)
    else:
        units = [seed]

    queue = StoreQueue(store)
    claimed = []
    for unit in units:
        # Claim first, then read the inputs. Building the payload before claiming lets
        # it read the predecessor's half-written state, so the engine re-buys work that
        # just landed and overwrites it. The claim is exclusive per (content, stage), so
        # once held no other run can be mid-write.
        run_id = queue.claim(unit.stage, unit.content_id, _lease_s(),
                             request_id=unit.request_id)
        if run_id is None:
            continue
        payload = None
        if unit.input != "media":
            build = get_payload(unit.capability)
            payload = None
            if build:
                # a builder that takes params hears the request's for its capability
                takes = "params" in inspect.signature(build).parameters
                payload = (build(store, cfg, content, params=unit.params or {}) if takes
                           else build(store, cfg, content))
            if not payload or not any(payload.values()):
                # Done, not released: the scheduler only offers a unit whose
                # dependencies have landed, so an empty payload means nothing is left to
                # do. Releasing would re-offer it forever.
                queue.finish(run_id, "done", "nothing to hand over")
                continue
            # The payload is the unit's inputs, so its digest is the input fingerprint:
            # a dependency that re-ran with the same rows hands the same payload, and
            # the unit finishes as done without a hand-over. Recorded on the run at
            # claim, read back from done runs only.
            d = stages_digest(payload)
            if store.last_inputs(unit.stage, unit.content_id) == d:
                store.record_inputs(run_id, d)
                queue.finish(run_id, "done", "inputs unchanged")
                continue
            store.record_inputs(run_id, d)
        entry = {"run_id": run_id, "capability": unit.capability,
                 "params": unit.params or {}}
        if payload is not None:
            entry["input"] = payload
        claimed.append(entry)
    if not claimed:
        return None

    try:
        return _build_job(workspace, seed, content, claimed)
    except Exception:
        # A job that cannot be built must not leave the units claimed for the whole
        # lease (the caller only puts a unit back when this returns None, not when it
        # raises). Failed, not just released: the reason belongs in the ledger, and the
        # backoff spaces the retry out.
        for entry in claimed:
            queue.finish(entry["run_id"], "failed",
                         "the job could not be built for dispatch")
        raise


def _build_job(workspace, seed, content, claimed) -> dict:
    job = {
        "workspace": workspace.slug,
        # an agent holding its own storage credential uploads through the host then
        "private": is_private(workspace.slug),
        "content": {"id": content.id, "external_id": content.external_id,
                    "title": content.title, "extent": content.extent},
        "lease_s": _lease_s(),
        "units": claimed,
    }
    if seed.input == "media":
        # `bytes` and `filename` come from the local file, and there may not be one:
        # `_media_ok` also counts a storage key. Both are hints: the engine follows the
        # url, and the response carries the real length and name.
        local = Path(content.media_path) if content.media_path else None
        known = local if local and local.exists() else None
        # The filename matters more than the size: the agent names its scratch file from
        # it and the engine decodes by container. The storage key ends in the real
        # suffix, so it answers when no local file does.
        name = None
        if known:
            name = known.name
        elif content.media_key:
            name = Path(content.media_key).name
        elif local:
            name = local.name
        job["media"] = {
            "url": f"/api/dispatch/{workspace.slug}/jobs/"
                   f"{claimed[0]['run_id']}/media",
            # A hint, absent when unknown: a guess would be a number the engine could
            # check and find wrong.
            "bytes": known.stat().st_size if known else None,
            "filename": name,
        }
        # where derived pixels belong, as path segments the engine treats as opaque:
        # they name the directories the pull loop drains into and the storage keys those
        # images are uploaded under
        slug = content.external_id or str(content.id)
        job["artifacts"] = {"frames": f"{workspace.slug}/{slug}",
                            "crops": f"{workspace.slug}/{slug}",
                            "pages": f"{workspace.slug}/{slug}"}
    return job


def _owned_run(workspace: str, run_id: int) -> tuple:
    c = resolve(workspace)
    run = c.store.get_run(run_id)
    if run is None:
        raise HTTPException(404, f"no run {run_id} in {workspace}")
    return c, run


@router.get("/api/dispatch/{workspace}/jobs/{run_id}/media")
def media(workspace: str, run_id: int):
    """The bytes for one claimed job. An engine fetching sources itself would need
    yt-dlp, cookies and adapters, which is exactly what the boundary refuses.
    """
    c, run = _owned_run(workspace, run_id)
    if run["status"] != "running":
        raise HTTPException(410, "that claim is no longer held")
    content = c.store.get_content(run["content_id"])
    if not _media_ok(content):
        raise HTTPException(404, "no media for that run")
    # Storage first, as a redirect rather than a proxy, so the bytes do not cross the
    # wire twice. Signed, because a source recording is not public the way a keyframe
    # is.
    if content.media_key:
        where = storage.signed_url(content.media_key)
        if where:
            return RedirectResponse(where, status_code=307)
    return FileResponse(content.media_path,
                        media_type="application/octet-stream",
                        filename=Path(content.media_path).name)


@router.post("/api/dispatch/{workspace}/jobs/{run_id}/heartbeat")
def heartbeat(workspace: str, run_id: int) -> dict:
    """Keep a claim alive while the engine works. 410 tells the engine it lost the
    claim, so it can abandon the pass.
    """
    c, _run = _owned_run(workspace, run_id)
    if not StoreQueue(c.store).heartbeat(run_id):
        raise HTTPException(410, "that claim is no longer held")
    return {"alive": True}


@router.post("/api/dispatch/{workspace}/jobs/{run_id}/result")
def result(workspace: str, run_id: int, body: _Result) -> dict:
    """One capability's result lands: persist it, close the run.

    The fence, in order: the run must still be this claim (409 otherwise), the
    capability must be the one the run was claimed for, and the close itself is guarded:
    a lease lost between persist and finish answers 409 and the reclaimed run
    re-persists over idempotent writes.
    """
    c, run = _owned_run(workspace, run_id)
    spec = BY_CAPABILITY.get(scheduler_mod.canonical(body.capability))
    if spec is None or spec.stage != run["stage"]:
        raise HTTPException(422, f"run {run_id} is a {run['stage']} unit, "
                                 f"not {body.capability}")
    queue = StoreQueue(c.store)
    # extends the lease AND proves the claim is still held before any write
    if not queue.heartbeat(run_id):
        raise HTTPException(409, "that claim expired and was reclaimed; "
                                 "the result is refused")

    content = c.store.get_content(run["content_id"])
    # A banned content does not exist: a result that lands for one (handed out before
    # the ban) writes nothing. Answered as done so the engine does not retry; the run
    # says why.
    if content is not None and getattr(content, "excluded_at", None):
        queue.finish(run_id, "failed", "the content is banned; the result was not written")
        return {"run_id": run_id, "status": "discarded"}
    persist = get_persist(body.capability)
    if persist is None:
        raise HTTPException(422, f"nothing persists {body.capability}")
    # The account, not the content: an item of a paid result the analyzer answered 402
    # or 429 holds all paid work in this workspace; what did land is still persisted
    # below.
    stop = (_account_stop_in(body.result)
            if scheduler_mod.canonical(body.capability) in scheduler_mod.PAID_CAPABILITIES else None)
    if stop:
        _held(c.store, stop, workspace)
    try:
        persist(c.store, state["cfg"], content, run_id, body.result, log=_log)
    except Exception as exc:
        stop = stop or (scheduler_mod.account_stop(str(exc))
                        if scheduler_mod.canonical(body.capability) in scheduler_mod.PAID_CAPABILITIES else None)
        if stop:
            _held(c.store, stop, workspace)
            queue.finish(run_id, "failed", f"{scheduler_mod.ACCOUNT_HELD}the analyzer "
                                           f"answered {stop}: {exc}")
        else:
            queue.finish(run_id, "failed", f"persist failed: {exc}")
        raise HTTPException(422, f"the result did not persist: {exc}")
    # A result may arrive in parts: each part is persisted as it lands and the run stays
    # claimed, heartbeaten by the post itself, until the part that says it is the last.
    part, of = _part_of(body.result)
    if part < of:
        return {"run_id": run_id, "status": "partial", "part": part, "of": of}
    if not queue.finish(run_id, "done"):
        raise HTTPException(409, "the claim was lost while persisting; "
                                 "the reclaimed run will land it again")
    return {"run_id": run_id, "status": "done"}


def _part_of(result) -> tuple[int, int]:
    """(part, of) a result declares, (1, 1) when it does not; a malformed
    declaration is refused rather than guessed."""
    if not isinstance(result, dict) or "of" not in result:
        return 1, 1
    try:
        part, of = int(result.get("part") or 0), int(result.get("of") or 0)
    except (TypeError, ValueError):
        raise HTTPException(422, "part/of must be integers")
    if of < 1 or part < 1 or part > of:
        raise HTTPException(422, f"part {part} of {of} is not a position")
    return part, of


#: How long a node has to push one recording: generous for gigabytes over a volunteer's
#: uplink, short enough that a leaked url is not a standing grant. The claim's lease is
#: the other bound: the object is recorded only if the claim still holds.
_UPLOAD_WINDOW_S = 6 * 3600

@router.post("/api/dispatch/{workspace}/jobs/{run_id}/media")
async def post_media(workspace: str, run_id: int, request: Request,
                     suffix: str = Query(...),
                     extent: float | None = None) -> dict:
    """A fetching node sends the bytes it acquired. Mirrors `result`.

    The node never gets storage credentials: the bytes come here and the host puts them
    where they belong. Converges on the same artefact as every intake door: verified
    bytes in storage with the key recorded, and the `ingest` run closed. Verified here,
    not trusted: a node is not trusted, and a truncated transfer recorded as an ingest
    is a fetch nobody can tell did not happen.
    """
    import shutil
    from pathlib import Path as _Path

    from . import acquisition as acquisition_mod
    from promythium_engine.media import verify_media

    if not SUFFIX.match(suffix):
        raise HTTPException(422, "suffix must be a short lowercase extension")
    c, run = _owned_run(workspace, run_id)
    if run["stage"] != scheduler_mod.ACQUISITION_STAGE:
        raise HTTPException(422, f"run {run_id} is a {run['stage']} unit, "
                                 f"not {scheduler_mod.ACQUISITION_STAGE}")
    content = c.store.get_content(run["content_id"])
    if content is None:
        raise HTTPException(422, f"run {run_id} names no content")

    queue = StoreQueue(c.store)
    # extends the lease AND proves the claim is still held before any write
    if not queue.heartbeat(run_id):
        raise HTTPException(409, "that claim expired and was reclaimed; "
                                 "the bytes are refused")

    cfg = state["cfg"]
    media_dir = _Path(cfg.store.media_dir)
    media_dir.mkdir(parents=True, exist_ok=True)
    external_id = content.external_id or str(content.id)
    dest = media_dir / f"{external_id}.{suffix}"
    partial = dest.with_suffix(dest.suffix + ".part")
    try:
        with open(partial, "wb") as out:
            async for chunk in request.stream():
                out.write(chunk)
        mcfg = cfg.section("media")
        if not verify_media(partial, extent if extent is not None else content.extent,
                            ffmpeg=mcfg.get("ffmpeg", "ffmpeg"),
                            ffprobe=mcfg.get("ffprobe", "ffprobe")):
            queue.finish(run_id, "failed", "the fetched media failed verification")
            raise HTTPException(422, "the media failed verification: "
                                     "truncated or unreadable")
        shutil.move(partial, dest)
    finally:
        partial.unlink(missing_ok=True)

    c.store.set_media_path(content.id, str(dest))
    key = acquisition_mod.normalize(c.store, content.id, external_id, dest,
                                    log=_log)
    if not queue.finish(run_id, "done"):
        raise HTTPException(409, "the claim was lost while storing; "
                                 "the reclaimed run will fetch again")
    return {"run_id": run_id, "status": "done", "media_key": key,
            "bytes": dest.stat().st_size}


class _ArtifactUrls(BaseModel):
    kind: str                     # "frames" | "crops" | "pages"
    names: list[str]              # file names as the engine wrote them


#: names a node may ask a key for: a frame is its index, a crop is its track
FRAME_NAME = re.compile(r"^(\d{1,6})\.jpg$")


def _artifact_key(slug: str, external_id: str, kind: str, name: str):
    """The key a node may write for one of its file names, or None for a name the engine
    does not produce. Derived exactly as `/frame` and `/crop` derive them to read, so a
    node writes only where this content's images belong.
    """
    from . import media as media_mod
    if kind in ("frames", "pages"):
        m = FRAME_NAME.match(name)
        key = media_mod.frame_key if kind == "frames" else media_mod.page_key
        return key(slug, external_id, int(m.group(1))) if m else None
    m = media_mod.CROP_NAME.match(name)
    return media_mod.crop_key(slug, external_id, int(m.group(1))) if m else None


class _ArtifactRepair(BaseModel):
    external_id: str
    kind: str                     # "frames" | "crops" | "pages"
    names: list[str]              # file names as the engine wrote them


@router.post("/api/dispatch/{workspace}/artifact-repair")
def artifact_repair(workspace: str, body: _ArtifactRepair) -> dict:
    """Upload urls for the names of this content's images that are not in storage, so a
    node can put back what a failed upload left on its disk. `present` says how many
    already are.

    Open to any dispatch-authenticated agent rather than to a held claim: the keys are
    derived from the content and the kind, so a node can only overwrite a content's
    frame with the same image. `{}` where storage cannot be signed for.
    """
    from . import media as media_mod
    from . import storage

    if body.kind not in ("frames", "crops", "pages"):
        raise HTTPException(422, "kind is frames, crops or pages")
    if len(body.names) > 500:
        raise HTTPException(422, "at most 500 names per call")
    c = resolve(workspace)
    content = c.store.find_content_by_external_id(body.external_id)
    if content is None or content.excluded_at:        # banned reads as absent
        raise HTTPException(404, f"no content {body.external_id!r} in {workspace}")
    where = media_mod.image_bucket(is_private(c.slug))
    if not storage.can_sign() or not where:
        return {}
    external_id = content.external_id or str(content.id)
    prefix = {"frames": media_mod.frame_key, "crops": media_mod.crop_key,
              "pages": media_mod.page_key}[body.kind](
        c.slug, external_id, 0).rsplit("/", 1)[0] + "/"
    there = storage.existing_keys(prefix, from_bucket=where)
    urls: dict[str, str] = {}
    present = 0
    for name in body.names:
        key = _artifact_key(c.slug, external_id, body.kind, name)
        if key is None:
            continue
        if key in there:
            present += 1
            continue
        url = storage.signed_put_url(key, expires_s=_UPLOAD_WINDOW_S,
                                     content_type="image/jpeg", to_bucket=where)
        if url:
            urls[name] = url
    return {"urls": urls, "present": present}


@router.post("/api/dispatch/{workspace}/jobs/{run_id}/artifact-urls")
def artifact_urls(workspace: str, run_id: int, body: _ArtifactUrls) -> dict:
    """Permission to put this job's frames or crops, one signed PUT per file; the node
    holds no storage credential. Keys are derived here from the content the run names,
    exactly as `/frame` and `/crop` derive them, so a node writes only where this
    content's images belong. `{}` where storage cannot be signed for (a single-node
    deployment keeps its files locally).
    """
    from . import media as media_mod
    from . import storage

    if body.kind not in ("frames", "crops", "pages"):
        raise HTTPException(422, "kind is frames, crops or pages")
    if len(body.names) > 500:
        raise HTTPException(422, "at most 500 names per call")
    c, run = _owned_run(workspace, run_id)
    if run.get("content_id") is None:
        raise HTTPException(422, f"run {run_id} names no content")
    content = c.store.get_content(run["content_id"])
    if content is None:
        raise HTTPException(422, f"run {run_id} names no content")
    if not StoreQueue(c.store).heartbeat(run_id):
        raise HTTPException(409, "that claim expired and was reclaimed; no upload urls for it")
    where = media_mod.image_bucket(is_private(c.slug))
    if not storage.can_sign() or not where:
        return {}
    external_id = content.external_id or str(content.id)
    urls: dict[str, str] = {}
    for name in body.names:
        key = _artifact_key(c.slug, external_id, body.kind, name)
        if key is None:
            continue                    # not a name the engine writes: no key for it
        url = storage.signed_put_url(key, expires_s=_UPLOAD_WINDOW_S,
                                     content_type="image/jpeg", to_bucket=where)
        if url:
            urls[name] = url
    return {"urls": urls}


@router.post("/api/dispatch/{workspace}/jobs/{run_id}/media-url")
def media_url(workspace: str, run_id: int, suffix: str = Query(...)) -> dict:
    """Permission to put one object, for a node that already holds the claim, so the
    bytes are not streamed through this host.

    The key is not the node's to choose: it is derived here from the workspace and
    the content, exactly as `acquisition.normalize` derives it, and `media-stored`
    will only look there.

    Returns `{}` where storage is not configured (a single-node deployment): the
    caller falls back to posting the bytes.
    """
    from . import acquisition as acquisition_mod
    from . import media as media_mod
    from . import storage

    if not SUFFIX.match(suffix):
        raise HTTPException(422, "suffix must be a short lowercase extension")
    c, run = _owned_run(workspace, run_id)
    if run["stage"] != scheduler_mod.ACQUISITION_STAGE:
        raise HTTPException(422, f"run {run_id} is a {run['stage']} unit, "
                                 f"not {scheduler_mod.ACQUISITION_STAGE}")
    content = c.store.get_content(run["content_id"])
    if content is None:
        raise HTTPException(422, f"run {run_id} names no content")
    # Proves the claim is still held before handing out permission to write.
    if not StoreQueue(c.store).heartbeat(run_id):
        raise HTTPException(409, "that claim expired and was reclaimed; "
                                 "no upload url for it")
    if not storage.can_sign() or not storage.private_bucket():
        return {}
    external_id = content.external_id or str(content.id)
    key = acquisition_mod.key_for(c.store, external_id, suffix)
    url = storage.signed_put_url(
        key, expires_s=_UPLOAD_WINDOW_S,
        content_type=media_mod.AUDIO_TYPES.get(f".{suffix}",
                                               "application/octet-stream"))
    if not url:
        return {}
    return {"url": url, "key": key, "expires_s": _UPLOAD_WINDOW_S}


@router.post("/api/dispatch/{workspace}/jobs/{run_id}/media-stored")
def media_stored(workspace: str, run_id: int, suffix: str = Query(...),
                 extent: float | None = None) -> dict:
    """The node says the object is in the bucket. Verify it, then record it.

    The check `post_media` does on the stream, done on the object: a node is not
    trusted. ffprobe reads a signed URL and the tail decode is a ranged read, so this
    costs a probe rather than a download.

    An object that fails is deleted: it sits at the exact key a later pass treats as
    authoritative.
    """
    from . import acquisition as acquisition_mod
    from . import storage
    from promythium_engine.media import verify_media

    if not SUFFIX.match(suffix):
        raise HTTPException(422, "suffix must be a short lowercase extension")
    c, run = _owned_run(workspace, run_id)
    content = c.store.get_content(run["content_id"])
    if content is None:
        raise HTTPException(422, f"run {run_id} names no content")
    queue = StoreQueue(c.store)
    if not queue.heartbeat(run_id):
        raise HTTPException(409, "that claim expired and was reclaimed; "
                                 "the object is refused")
    external_id = content.external_id or str(content.id)
    key = acquisition_mod.key_for(c.store, external_id, suffix)
    probe = storage.signed_url(key, expires_s=_UPLOAD_WINDOW_S)
    if not probe:
        raise HTTPException(422, "storage is not configured to sign reads")

    mcfg = state["cfg"].section("media")
    ok = verify_media(probe, extent if extent is not None else content.extent,
                      ffmpeg=mcfg.get("ffmpeg", "ffmpeg"),
                      ffprobe=mcfg.get("ffprobe", "ffprobe"))
    if not ok:
        storage.delete_object(key)
        queue.finish(run_id, "failed", "the stored media failed verification")
        raise HTTPException(422, "the media failed verification: "
                                 "truncated or unreadable; it was removed")
    c.store.set_media_key(content.id, key)
    if not queue.finish(run_id, "done"):
        raise HTTPException(409, "the claim was lost while storing; "
                                 "the reclaimed run will fetch again")
    return {"run_id": run_id, "status": "done", "media_key": key}


@router.post("/api/dispatch/{workspace}/jobs/{run_id}/fail")
def fail(workspace: str, run_id: int, body: _Fail) -> dict:
    """The engine could not produce this capability. Recorded with the reason; the
    scheduler's cooling-off spaces the retry out.
    """
    c, run = _owned_run(workspace, run_id)
    error = body.error or "engine reported failure"
    # A paid capability that failed on the account: paid work is held, and the run is
    # closed as held, so the content earns no backoff for it
    spec = BY_ENGINE_STAGE.get(run["stage"])
    stop = (scheduler_mod.account_stop(error)
            if spec is not None and spec.capability in scheduler_mod.PAID_CAPABILITIES
            else None)
    if stop:
        error = f"{scheduler_mod.ACCOUNT_HELD}the analyzer answered {stop}: {error}"
    closed = StoreQueue(c.store).finish(run_id, "failed", error)
    if closed and stop:
        _held(c.store, stop, workspace)
    if not closed:
        raise HTTPException(409, "that claim was already closed")
    return {"run_id": run_id, "status": "failed"}
