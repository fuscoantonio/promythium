"""The management surface: data creation, processing requests, review.

Everything here demands the admin token. It ships in the same service as the
public reads but stays its own module, so the token-guarded half can be split
out by moving a file.

Intake has two doors and they converge: a URI (the host fetches the bytes when
a request wants them) or an upload (the client sends the bytes now). Either way
the host ends up holding verified media and an `ingest` ledger row.
"""
import secrets
import time
import re
import threading
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel, Field

from . import acquisition as acquisition_mod
from . import gallery as gallery_mod
from . import media as media_mod
from . import storage
from . import purge as purge_mod
from . import review as review_mod
from . import fleet as fleet_mod
from . import calibration as calibration_mod, rollup as rollup_mod
from . import guide as guide_mod
from . import moment as moment_mod
from . import lore as lore_mod
from . import person as person_mod
from . import public as public_mod
from . import scheduler as scheduler_mod
from . import semantic as semantic_mod
from . import workers as workers_mod
from .adapters.store_queue import StoreQueue
from .serving import (Workspace, _corpus, _corpus_entry, _refresh, mark_stale,
                      forget_privacy, forget_workspace, is_private, no_store,
                      require_admin, require_writer, resolve, security_headers,
                      state, token_digest)

router = APIRouter(dependencies=[Depends(require_admin), Depends(no_store),
                                 Depends(security_headers)])
#: What a workspace's own write key may do, inside that workspace only.
workspace_router = APIRouter(dependencies=[Depends(require_writer), Depends(no_store),
                                           Depends(security_headers)])

EXTERNAL_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
SUFFIX = re.compile(r"^[a-z0-9]{1,5}$")


SLUG = re.compile(r"^[a-z0-9][a-z0-9-]{0,62}[a-z0-9]$|^[a-z0-9]$")

# How deep the review queue is computed, regardless of how much is asked for:
# the maximum `top` the route accepts, so every page slices one cached answer.
QUEUE_CEILING = 100


class _NewWorkspace(BaseModel):
    """A client creates a workspace."""
    slug: str
    name: str
    description: str | None = None


class _EditWorkspace(BaseModel):
    name: str | None = None
    description: str | None = None


class _Label(BaseModel):
    # One cluster, or several at once. Exactly one of the two is given.
    cluster_id: int | None = None
    cluster_ids: list[int] | None = Field(default=None, min_length=1, max_length=200)
    name: str
    modality: str = "voice"
    # Whether a print may learn this person's face from these frames. False
    # records that they ARE here without teaching, for someone present but not
    # looking like themselves (makeup, a mask, an extreme angle).
    learn: bool = True
    # Scope the verdict to ONE content. A cluster spans the corpus, so an
    # unscoped label claims all of it from a single listen.
    content_id: int | None = None
    # The clustering GENERATION the reviewer judged, as every review read returns
    # it. Refused with a 409 when the archive has moved on, since the cluster id may
    # name other turns now; required whenever the workspace has a generation.
    generation: int | None = None
    # When someone has already named these observations as someone else:
    # `refuse` answers 409 with who is there, `replace` removes their names in
    # scope, `rest` names only the unnamed part.
    on_conflict: str = "refuse"
    # The KIND of person this verdict creates: `person` or `caller`. A caller
    # never enters the gallery, so their print never claims a turn. Ignored for a
    # person who already exists.
    type: str | None = None
    # (content_id, local_label) groups to leave OUT of this verdict.
    exclude_groups: list[tuple[int, str]] | None = None
    # single turns to leave out: a cluster's stray bits share their diarizer label
    # with the real clip, so leaving out the group would drop both
    exclude_observations: list[int] | None = Field(default=None, max_length=20000)


class _Dismiss(BaseModel):
    cluster_id: int
    modality: str = "voice"
    note: str | None = None
    # Scope the undo to ONE content, matching a content-scoped label.
    content_id: int | None = None


class _AddContent(BaseModel):
    uri: str
    # Overrides whatever the source would call it: one adapter can bring
    # different types.
    type: str | None = None
    # What to REQUEST for whatever this source discovers, now and on every later
    # walk. Omitted: every capability the engine does for free and this type can
    # carry. `[]`: catalogue only.
    capabilities: list[str] | None = None
    priority: int = 0
    # `work`: the caller means one media, and a link to many is refused
    # rather than catalogued whole
    kind: Literal["work", "catalogue"] | None = None


class _Gallery(BaseModel):
    name: str
    # in: always compete. out: never. auto: derived from appearances.
    state: str


class _AssertionVerdict(BaseModel):
    # closed vocabulary: each does something different to the claim
    verdict: str
    reviewer: str | None = None
    note: str | None = None


class _Entitlement(BaseModel):
    external_ids: list[str] = Field(min_length=1, max_length=2000)
    #: `None` puts the content back on the website. Any other value names what
    #: a viewer must hold; `members` is the only one in use.
    entitlement: str | None = Field(default="members", max_length=40)


@router.post("/api/{workspace}/admin/entitlement")
def admin_entitlement(body: _Entitlement, c: Workspace = Depends(resolve)) -> dict:
    """Say WHO MAY SEE these contents. Not the ban list: nothing is deleted or
    unscheduled; only the public read path stops returning them.

    The search indexes are cleared here, because the index stages may never re-run
    for a finished content. Clearing an entitlement does NOT re-index; that is
    `index`'s job, so the contents are reported as `reindex_needed`."""
    want = (body.entitlement or "").strip() or None
    done, unknown = [], []
    for ext in body.external_ids:
        content = c.store.find_content_by_external_id(ext)
        if content is None:
            unknown.append(ext)
            continue
        c.store.set_entitlement(content.id, want)
        if want:
            for index in (c.search, c.readings_search, c.onscreen_search):
                try:
                    index.delete_content(content.id)
                except Exception as exc:   # noqa: BLE001 -- the row is set either way
                    state["log"](f"[entitlement] {ext}: index "
                                 f"{type(index).__name__} not cleared: {exc}")
        done.append(ext)
    # Every public payload that names a content is cached.
    c.cache.clear()
    public_mod._HEARD.clear()
    return {"set": done, "unknown": unknown, "entitlement": want,
            "reindex_needed": sorted(done) if not want else []}


@router.get("/api/{workspace}/admin/entitlement")
def admin_entitlement_list(c: Workspace = Depends(resolve)) -> dict:
    """What the website is not showing, newest first."""
    rows = c.store.entitled_content()
    return {"count": len(rows), "content": rows}


class _Exclude(BaseModel):
    external_ids: list[str] = Field(min_length=1, max_length=500)
    reason: str = Field(min_length=3, max_length=500)


@router.post("/api/{workspace}/admin/exclude")
def admin_exclude(body: _Exclude, c: Workspace = Depends(resolve)) -> dict:
    """The ban list: these ids stay in the catalogue as rows nobody sees and
    nothing schedules, with the reason on the row, and everything derived from
    them is deleted here and in the search indexes. Always the operator's
    judgement, never a rule the product applies."""
    done, unknown, unpurged = [], [], []
    for ext in body.external_ids:
        content = c.store.find_content_by_external_id(ext)
        if content is None:
            unknown.append(ext)
            continue
        # objects first, while the row still names them; a refusal is reported and
        # the key kept on the row, so the operator can retry
        try:
            purge_mod.purge_content(c.store, content, log=state["log"])
        except Exception as exc:      # noqa: BLE001 -- the ban goes through regardless
            state["log"](f"[exclude] {ext}: objects not purged: {exc}")
            unpurged.append(ext)
        c.store.exclude_content(content.id, body.reason)
        for index in (c.search, c.readings_search, c.onscreen_search):
            try:
                index.delete_content(content.id)
            except Exception as exc:      # noqa: BLE001 -- the row is stamped either way
                state["log"](f"[exclude] {ext}: index {type(index).__name__} not cleared: {exc}")
        done.append(ext)
    c.cache.clear()
    return {"excluded": done, "unknown": unknown, "unpurged": unpurged, "reason": body.reason}


class _Purge(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    note: str | None = Field(default=None, max_length=500)


@router.get("/api/{workspace}/admin/encoder")
def admin_encoder(c: Workspace = Depends(resolve)) -> dict:
    """Which encoder the config embeds with, against what the stored segment
    vectors were written by: `matching` is what a query can rank today, `other`
    the spaces still held. From the vector cache's memoized census, never a fresh
    GROUP BY."""
    cache = getattr(c, "vectors", None)
    counts = cache.models("text") if cache is not None else None
    return semantic_mod.encoder_status(c.store, state["cfg"], counts=counts)


class _Realign(BaseModel):
    stage: str = "chapters"


@router.post("/api/{workspace}/admin/realign")
def admin_realign(body: _Realign, c: Workspace = Depends(resolve)) -> dict:
    """Mark every public, chapterless content due a re-read of its source. Nodes
    with reach drain it; nothing is read here, because this process's address is
    refused by the source."""
    if body.stage != "chapters":
        raise HTTPException(422, "only `chapters` can be re-aligned this way")
    marked = c.store.mark_redescribe_due()
    return {"stage": "chapters", "marked": marked}


class _LoreImport(BaseModel):
    # JSON lines, one proposal per line; the shapes are in src/lore.py
    proposals: str
    authored_by: str | None = None


@router.post("/api/{workspace}/admin/lore/import")
def admin_lore_import(body: _LoreImport, c: Workspace = Depends(resolve)) -> dict:
    """Land a reader's proposals: nodes, edges, refs, passes. Idempotent and
    additive: a re-import changes nothing it already holds and deletes nothing.
    The report names every line that could not land and every unrecognised
    vocabulary; a 422 is a body that is not proposals at all."""
    try:
        props = lore_mod.parse_proposals(body.proposals)
    except lore_mod.ProposalError as e:
        raise HTTPException(422, str(e))
    report = lore_mod.import_proposals(c.store, props, authored_by=body.authored_by, log=state["log"])
    # Dropped, not marked stale: the reader reads the graph next, and a
    # served-then-refreshed copy would show the old one once.
    _drop_lore_cache(c)
    return report


def _drop_lore_cache(c: Workspace) -> None:
    """Every cached lore answer, not only the graph: a kind's label or hue is in
    the episode sections and the node pages too."""
    for key in [k for k in list(c.cache.keys()) if isinstance(k, str) and k.startswith("lore:")]:
        c.cache.pop(key, None)


class _LoreKind(BaseModel):
    label: str | None = Field(None, max_length=80)
    description: str | None = Field(None, max_length=600)
    spoken: bool | None = None
    chapters: bool | None = None
    ambient: bool | None = None  # incidental to the lore: kept off the iceberg
    hue: int | None = Field(None, ge=0, le=359)
    ord: int | None = None
    status: str | None = None        # accepted | proposed


class _LoreSeed(BaseModel):
    template: str = Field(min_length=1, max_length=60)


@router.get("/api/{workspace}/admin/lore/kinds")
def admin_lore_kinds(c: Workspace = Depends(resolve)) -> dict:
    """The workspace's lore vocabulary, with how many nodes carry each kind and
    every kind in use that was never declared. `templates` are what a workspace
    can seed from."""
    kinds = c.store.lore_kinds()
    counts: dict[str, int] = {}
    for n in c.store.lore_nodes():
        counts[n["kind"]] = counts.get(n["kind"], 0) + 1
    declared = {k["kind"] for k in kinds}
    import json as _json, pathlib as _pl
    templates = sorted(_json.loads((_pl.Path(lore_mod.__file__).with_name("lore_templates.json")).read_text())["templates"])
    return {"kinds": [{**k, "nodes": counts.get(k["kind"], 0)} for k in kinds],
            "undeclared": sorted((k, n) for k, n in counts.items() if k not in declared),
            "templates": templates}


@router.put("/api/{workspace}/admin/lore/kinds/{kind}")
def admin_lore_kind_put(kind: str, body: _LoreKind, c: Workspace = Depends(resolve)) -> dict:
    """Declare a kind or change one: its label, what earns it, whether its names
    are searched in the speech, whether recurring chapter titles are written as
    it, whether it is ambient, its hue and order. `status: accepted` is how a
    reader's proposal becomes vocabulary. Absent fields keep what is there."""
    if not lore_mod.SLUG.match(kind):
        raise HTTPException(422, f"bad kind {kind!r}")
    if body.status is not None and body.status not in ("accepted", "proposed"):
        raise HTTPException(422, "status is accepted or proposed")
    fields = {k: v for k, v in body.model_dump().items() if v is not None}
    c.store.upsert_lore_kind({"kind": kind, **fields})
    _drop_lore_cache(c)
    return next(k for k in c.store.lore_kinds() if k["kind"] == kind)


@router.post("/api/{workspace}/admin/lore/kinds/seed")
def admin_lore_kinds_seed(body: _LoreSeed, c: Workspace = Depends(resolve)) -> dict:
    """Start a workspace's vocabulary from a template for its content type.
    Kinds it already declares are left exactly as they are."""
    try:
        out = lore_mod.seed_kinds(c.store, body.template)
    except KeyError as e:
        raise HTTPException(404, str(e).strip("'\""))
    _drop_lore_cache(c)
    return out


class _LoreDerive(BaseModel):
    method: str                      # chapter | phrase | seek
    min_episodes: int = 3            # chapter: a title in fewer episodes is not a format
    limit: int = 400                 # phrase: mentions kept per node, newest
    all: bool = False                # seek: place every authored ref again, not only the unplaced


@router.post("/api/{workspace}/admin/lore/derive")
def admin_lore_derive(body: _LoreDerive, c: Workspace = Depends(resolve)) -> dict:
    """The derived pointers: `chapter` turns recurring chapter titles into draft
    `format` nodes with every mark as a ref; `phrase` gives every phrase-kind node
    a ref per spoken line containing its name or an alias. Both rewrite only their
    own method's refs, under one `lore_derive` run; authored rows are never
    touched. `phrase` is long, so it heartbeats the run as it goes.

    `seek` places the authored refs' Play second inside their division (the
    unplaced ones or, with `all`, every one), under no run."""
    if body.method == "seek":
        out = lore_mod.derive_seek(c.store, recompute=body.all, log=state["log"])
        _drop_lore_cache(c)
        return out
    if body.method not in ("chapter", "phrase"):
        raise HTTPException(422, "method is chapter, phrase or seek")
    run_id = c.store.start_run("lore_derive")
    beat = lambda: c.store.heartbeat(run_id)  # noqa: E731 -- one call site, reads as what it is
    try:
        if body.method == "chapter":
            out = lore_mod.derive_chapters(c.store, run_id, min_episodes=body.min_episodes,
                                           log=state["log"], beat=beat)
        else:
            out = lore_mod.derive_phrases(c.store, run_id, limit=body.limit, log=state["log"], beat=beat)
    except Exception as exc:
        c.store.finish_run(run_id, "failed", error=str(exc)[:500])
        raise
    c.store.finish_run(run_id, "done")
    _drop_lore_cache(c)
    return out


@router.get("/api/{workspace}/admin/lore/export")
def admin_lore_export(c: Workspace = Depends(resolve)) -> dict:
    """The authored layer as proposal lines the import accepts back: nodes,
    edges, authored refs. Derived refs are left out; they are rebuilt."""
    text = lore_mod.export_proposals(c.store)
    return {"proposals": text, "lines": text.count("\n")}


@router.get("/api/{workspace}/admin/lore/bundle/{external_id}")
def admin_lore_bundle(external_id: str, max_reading_chars: int | None = Query(None, ge=200),
                      c: Workspace = Depends(resolve)) -> dict:
    """One episode laid out for a reader: what it is, who was in it, its chapters,
    every division with its reading."""
    content = c.store.find_content_by_external_id(external_id)
    if content is None or content.excluded_at:
        raise HTTPException(404, f"no content {external_id!r}")
    text = lore_mod.bundle(c.store, content, max_reading_chars=max_reading_chars)
    return {"external_id": external_id, "title": content.title, "published_at": content.published_at,
            "chars": len(text), "text": text}


@router.get("/api/{workspace}/admin/lore/passes/{pass_name}")
def admin_lore_passes(pass_name: str, c: Workspace = Depends(resolve)) -> dict:
    """Where a pass stands: the contents it has covered and, oldest first, the
    ones it has not."""
    done = c.store.lore_passes(pass_name)
    done_ext = {row["external_id"] for row in c.store.titles_for(list(done)).values()}
    todo = sorted(({"external_id": x["external_id"], "title": x["title"], "published_at": x["published_at"]}
                   for x in c.store.catalogue() if x["external_id"] not in done_ext),
                  key=lambda x: (x["published_at"] or "", x["external_id"]))
    return {"pass": pass_name, "done": len(done), "todo": len(todo), "next": todo[:50]}


class _PruneEmbeddings(BaseModel):
    # the encoder's short name, as `embedding.model` records it; must be the
    # one the config embeds with
    keep: str = Field(min_length=1, max_length=120)


@router.post("/api/{workspace}/admin/embeddings/prune")
def admin_prune_embeddings(body: _PruneEmbeddings, c: Workspace = Depends(resolve)) -> dict:
    """Retire every text and reading vector not written by `keep`.

    The end of an encoder change: the old space is the rollback until
    `encoder_status` says the new one is complete. Refuses to keep anything but
    the configured encoder, so it cannot delete the space queries are encoded in."""
    writing = semantic_mod.encoder_name(state["cfg"])
    serving = semantic_mod.serving_name(state["cfg"])
    if body.keep != writing:
        raise HTTPException(409, f"the config embeds with {writing!r}; refusing to keep "
                                 f"{body.keep!r} and delete it")
    if serving != writing:
        # queries still rank the old space: move `embed.serve` first
        raise HTTPException(409, f"queries still encode with {serving!r} (embed.serve); point "
                                 f"embed.serve at {writing!r} or unset it before pruning")
    removed = {m: c.store.prune_embeddings(m, body.keep) for m in ("text", "reading")}
    return {"kept": body.keep, "removed": removed}


@router.post("/api/{workspace}/admin/entity/purge")
def admin_purge_entity(body: _Purge, c: Workspace = Depends(resolve)) -> dict:
    """Remove a person from the archive and keep them out: prints, claims and
    rollups go with the entity; every cluster that carried a claim about them is
    marked `suppressed`; the name is refused thereafter; the stills of their face
    tracks leave storage. A person's decision, never a rule the product applies."""
    entity_id = next((i for i, n in c.store.entity_names().items()
                      if n and n.lower() == body.name.strip().lower()), None)
    if entity_id is None:
        raise HTTPException(404, f"nobody named {body.name}")
    out = c.store.purge_entity(entity_id, body.note)
    gallery_mod.forget(c.store)  # a purged name leaves the roster at once
    removed = 0
    for key in out.get("crop_keys", []):
        try:
            if storage.delete_object(key, from_bucket=storage.bucket()):
                removed += 1
        except Exception as exc:      # noqa: BLE001 -- the rows are gone either way; say what stayed
            state["log"](f"[purge] {key}: not removed from storage: {exc}")
    out["crops_removed"] = removed
    c.cache.clear()
    return out


class _Redo(BaseModel):
    stage: str
    # ge=1: the cap is applied as `units[:limit]`, and a negative value would
    # slice from the END and queue nearly the whole archive.
    limit: int | None = Field(default=None, ge=1)
    # Which contents to re-run, instead of all of them: `limit` alone takes the
    # first contents in id order, not the one meant.
    content_ids: list[int] | None = None


class _NewRequest(BaseModel):
    """What a client asks for.

    No `exclude`: exclusion is the complement of selection, and under
    dependency closure it cannot be expressed without contradictions.
    """
    capabilities: list[str]
    # Keyed BY capability, never global: per-request params for different
    # capabilities are different residency stories.
    params: dict[str, dict] | None = None
    # Scope, resolved once and frozen. Exactly one of these.
    content_ids: list[int] | None = None
    collection_id: int | None = None
    priority: int = 0
    note: str | None = None


# Workspaces: NOT under /api/{workspace}/, because these exist before a
# workspace does; they answer through the unscoped root handle.


@router.post("/api/workspaces", status_code=201)
def create_workspace(body: _NewWorkspace) -> dict:
    """Create a workspace. The slug is its stable identity.

    Validated rather than sanitised: the slug becomes a path segment in every URL
    and a directory name under frames/ and crops/.
    """
    if not SLUG.match(body.slug):
        raise HTTPException(
            422, "slug must be lowercase letters, digits and hyphens, "
                 "1-64 characters, not starting or ending with a hyphen")
    wid = state["root"].create_workspace(body.slug, body.name,
                                         body.description)
    if wid is None:
        raise HTTPException(409, f"a workspace '{body.slug}' already exists")
    return {"id": wid, "slug": body.slug, "name": body.name,
            "description": body.description or ""}


@router.get("/api/workspaces/{slug}")
def get_workspace(slug: str) -> dict:
    got = state["root"].get_workspace(slug)
    if not got:
        raise HTTPException(404, f"no workspace '{slug}'")
    return {**got, "private": is_private(slug)}


@router.post("/api/workspaces/{slug}/private")
def make_private(slug: str) -> dict:
    """Make a workspace private, or give it a new read token.

    The token is shown ONCE and stored only as its SHA-256. Calling this again
    rotates it; the old token stops working within `PRIVACY_TTL_S` on every
    process. The admin token reads a private workspace regardless."""
    if not state["root"].get_workspace(slug):
        raise HTTPException(404, f"no workspace '{slug}'")
    token = secrets.token_urlsafe(32)
    resolve(slug).store.set_workspace_metadata(
        {"private": True, "read_token_sha256": token_digest(token)})
    forget_privacy()
    return {"slug": slug, "private": True, "read_token": token}


@router.post("/api/workspaces/{slug}/write-key")
def mint_write_key(slug: str) -> dict:
    """Give a workspace a write key, or a new one: it adds content, makes and reads
    requests and edits traits in that workspace only. Shown ONCE, stored only as
    its SHA-256; the old key stops working within `PRIVACY_TTL_S`."""
    if not state["root"].get_workspace(slug):
        raise HTTPException(404, f"no workspace '{slug}'")
    token = secrets.token_urlsafe(32)
    resolve(slug).store.set_workspace_metadata({"write_token_sha256": token_digest(token)})
    forget_privacy()
    return {"slug": slug, "write_key": token}


@router.delete("/api/workspaces/{slug}/write-key")
def revoke_write_key(slug: str) -> dict:
    if not state["root"].get_workspace(slug):
        raise HTTPException(404, f"no workspace '{slug}'")
    resolve(slug).store.set_workspace_metadata({"write_token_sha256": None})
    forget_privacy()
    return {"slug": slug, "write_key": None}


@router.delete("/api/workspaces/{slug}/private")
def make_public(slug: str) -> dict:
    """Open a private workspace to everyone and drop its token: what it holds
    becomes world-readable."""
    if not state["root"].get_workspace(slug):
        raise HTTPException(404, f"no workspace '{slug}'")
    resolve(slug).store.set_workspace_metadata(
        {"private": None, "read_token_sha256": None})
    forget_privacy()
    return {"slug": slug, "private": False}


@router.post("/api/workspaces/{slug}")
def edit_workspace(slug: str, body: _EditWorkspace) -> dict:
    """Rename or re-describe. Never the slug: every artifact path on disk is built
    from it."""
    fields = {k: v for k, v in body.model_dump().items() if v is not None}
    if not fields:
        raise HTTPException(422, "give at least one of name, description")
    if not state["root"].update_workspace(slug, **fields):
        raise HTTPException(404, f"no workspace '{slug}'")
    return state["root"].get_workspace(slug)


@router.delete("/api/workspaces/{slug}", status_code=204)
def delete_workspace(slug: str) -> None:
    """Delete an EMPTY workspace: the undo for a mistaken creation.

    A workspace holding anything is refused: content, collections and requests
    cascade on workspace(id), so deleting a corpus is deliberately not built.
    `cluster_verdict` carries workspace_id WITHOUT a foreign key, so the store
    deletes its rows explicitly (sqlite reuses the freed id)."""
    got = state["root"].delete_workspace(slug)
    if got is None:
        raise HTTPException(404, f"no workspace '{slug}'")
    if got is False:
        raise HTTPException(
            409, f"'{slug}' holds content and cannot be deleted. Deleting a "
                 "corpus is deliberately not built (#340); only an empty "
                 "workspace (a mistaken creation) can be removed.")
    forget_workspace(slug)


def _checked(body: "_NewRequest", c: Workspace) -> tuple[list[str], dict]:
    """The request's capabilities and params, or a 422 saying what is wrong."""
    from . import moment_traits as traits_mod
    try:
        caps, params = scheduler_mod.validate_request(body.capabilities, body.params)
        if "trait_findings" in caps:
            traits_mod.check_params(params.get("trait_findings"))
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    return caps, params


@workspace_router.get("/api/{workspace}/capabilities")
def capabilities(c: Workspace = Depends(resolve)) -> dict:
    """What a client may ask for: each capability, what it implies and runs
    after, the content types it applies to, and whether it is paid."""
    from .models import MEDIA_BY_TYPE
    return {"capabilities": [
        {"name": w.capability, "stage": w.stage, "implies": list(w.implies),
         "after": list(w.after), "paid": w.capability in scheduler_mod.PAID_CAPABILITIES,
         "applies_to": sorted(t for t in MEDIA_BY_TYPE if scheduler_mod.viable(w.capability, t))}
        for w in scheduler_mod.ENGINE]}


class _MediaChange(BaseModel):
    title: str | None = None
    collection_id: int | None = None


class _CollectionName(BaseModel):
    title: str
    # what the caller means by this group of media, if it says; never read here
    kind: str | None = Field(default=None, max_length=40)


def _title(raw: str) -> str:
    title = raw.strip()
    if not 1 <= len(title) <= 300:
        raise HTTPException(422, "a title is 1 to 300 characters")
    return title


def _collection_or_404(c: Workspace, collection_id: int):
    found = next((x for x in c.store.list_collections() if x.id == collection_id), None)
    if found is None:
        raise HTTPException(404, f"no collection {collection_id} in this workspace")
    return found


def _media_or_404(c: Workspace, external_id: str):
    content = c.store.find_content_by_external_id(external_id) if EXTERNAL_ID.match(external_id) else None
    if content is None:
        raise HTTPException(404, f"no media {external_id} in this workspace")
    return content


@workspace_router.get("/api/{workspace}/media")
def media_list(offset: int = Query(0, ge=0), limit: int = Query(100, ge=1, le=500),
               collection: str | None = Query(None, pattern=r"^(\d+|none)$"),
               c: Workspace = Depends(resolve)) -> dict:
    """Every media with its state, and the links not read yet or unreadable;
    `collection` is an id, or `none` for the unfiled."""
    from . import library
    from .adapters.sources import build as build_sources
    return library.media(c.store, build_sources(state["cfg"]), offset, limit,
                         collection=int(collection) if collection and collection != "none" else None,
                         unfiled=collection == "none")


@workspace_router.get("/api/{workspace}/collections")
def collection_list(c: Workspace = Depends(resolve)) -> dict:
    from . import library
    return library.collections(c.store)


@workspace_router.post("/api/{workspace}/collections", status_code=201)
def collection_create(body: _CollectionName, c: Workspace = Depends(resolve)) -> dict:
    from .models import Collection
    title = _title(body.title)
    kind = (body.kind or "").strip() or None
    return {"id": c.store.upsert_collection(Collection(id=None, title=title, kind=kind)), "title": title}


@workspace_router.patch("/api/{workspace}/collections/{collection_id}")
def collection_rename(collection_id: int, body: _CollectionName, c: Workspace = Depends(resolve)) -> dict:
    _collection_or_404(c, collection_id)
    title = _title(body.title)
    c.store.rename_collection(collection_id, title)
    return {"id": collection_id, "title": title}


@workspace_router.delete("/api/{workspace}/collections/{collection_id}")
def collection_delete(collection_id: int, c: Workspace = Depends(resolve)) -> dict:
    """The collection only: its media stay, unfiled."""
    _collection_or_404(c, collection_id)
    c.store.delete_collection(collection_id)
    c.cache.clear()
    return {"deleted": collection_id}


@workspace_router.get("/api/{workspace}/media/{external_id}/processing")
def media_processing(external_id: str, c: Workspace = Depends(resolve)) -> dict:
    from . import library
    content = _media_or_404(c, external_id)
    return {"external_id": external_id, "capabilities": library.processing(c.store, content)}


@workspace_router.patch("/api/{workspace}/media/{external_id}")
def media_change(external_id: str, body: _MediaChange, c: Workspace = Depends(resolve)) -> dict:
    """A name the team chose, which the catalogue never renames back, and the
    collection it is filed in (null unfiles it)."""
    from .catalog import TITLE_SET
    sent = body.model_fields_set
    if not sent & {"title", "collection_id"}:
        raise HTTPException(422, "send a title, a collection_id, or both")
    title = _title(body.title or "") if "title" in sent else None
    if "collection_id" in sent and body.collection_id is not None:
        _collection_or_404(c, body.collection_id)
    content = _media_or_404(c, external_id)
    if title is not None:
        c.store.set_content_title(content.id, title)
        c.store.set_content_metadata(content.id, {TITLE_SET: True})
    if "collection_id" in sent:
        c.store.set_content_collection(content.id, body.collection_id)
    c.cache.clear()
    after = c.store.get_content(content.id)
    return {"external_id": external_id, "title": after.title, "collection_id": after.collection_id}


@workspace_router.delete("/api/{workspace}/media/{external_id}")
def media_delete(external_id: str, c: Workspace = Depends(resolve)) -> dict:
    """The media and everything made from it: stored objects first, while the row
    still names them (a refusal keeps the row for a retry), then the search
    documents, the rows, and the link that would read it again."""
    from .adapters.sources import build as build_sources, external_id_for
    from . import storage
    content = _media_or_404(c, external_id)
    gone = None
    # each step's time is logged: a delete took 20 s and nothing said which step (#31)
    took, mark = {}, time.monotonic()

    def lap(step: str) -> None:
        nonlocal mark
        now = time.monotonic()
        took[step] = round((now - mark) * 1000)
        mark = now

    # no storage here means nothing was stored there
    if storage.can_write():
        try:
            gone = purge_mod.purge_content(c.store, content, log=state["log"])
        except Exception as exc:      # noqa: BLE001 -- said, and nothing deleted
            raise HTTPException(502, f"the stored files could not be removed, so nothing was: {exc}")
    lap("files")
    for index in (c.search, c.readings_search, c.onscreen_search):
        try:
            index.delete_content(content.id)
        except Exception as exc:      # noqa: BLE001 -- the rows go regardless
            state["log"](f"[media] {external_id}: index {type(index).__name__} not cleared: {exc}")
    lap("search")
    if content.media_path:
        from pathlib import Path
        Path(content.media_path).unlink(missing_ok=True)
    c.store.delete_content(content.id)
    lap("rows")
    sources = build_sources(state["cfg"])
    for s in c.store.list_sources():
        if s.get("kind") == "work" and (s["uri"] == content.uri
                                        or external_id_for(sources, s["uri"]) == external_id):
            c.store.delete_source(s["id"])
    c.cache.clear()
    lap("links")
    state["log"](f"[media] {external_id}: deleted, ms " + " ".join(f"{k}={v}" for k, v in took.items()))
    return {"deleted": external_id, "objects": gone}


@workspace_router.delete("/api/{workspace}/links/{source_id}")
def link_delete(source_id: int, c: Workspace = Depends(resolve)) -> dict:
    """A link not read yet, or unreadable: nothing was stored for it."""
    if not any(s["id"] == source_id and s.get("kind") == "work" for s in c.store.list_sources()):
        raise HTTPException(404, f"no link {source_id} in this workspace")
    c.store.delete_source(source_id)
    return {"deleted": source_id}


@workspace_router.post("/api/{workspace}/requests/estimate")
def estimate_request(body: _NewRequest, c: Workspace = Depends(resolve)) -> dict:
    """What `POST /requests` with this body would run and cost. Creates nothing."""
    from . import estimate as estimate_mod
    caps, params = _checked(body, c)
    ids = list(body.content_ids or [])
    if body.collection_id is not None:
        ids = c.store.collection_content_ids(body.collection_id)
    missing = sorted(set(ids) - set(c.store.all_content_ids()))
    if missing:
        raise HTTPException(422, f"not this workspace's content: {missing[:10]}")
    return estimate_mod.estimate(c.store, state["cfg"], caps, params, ids)


@workspace_router.post("/api/{workspace}/requests", status_code=201)
def create_request(body: _NewRequest, c: Workspace = Depends(resolve)) -> dict:
    """Record a processing request. Does NOT run it: the scheduler hands the work
    out on claim."""
    caps, params = _checked(body, c)

    if body.content_ids is not None and body.collection_id is not None:
        raise HTTPException(422, "give content_ids or collection_id, not both")
    if body.collection_id is not None:
        # its own store read: list_content does not project collection_id
        ids = c.store.collection_content_ids(body.collection_id)
        if not ids:
            raise HTTPException(422, f"collection {body.collection_id} has no content")
    else:
        ids = list(body.content_ids or [])
        known_ids = set(c.store.all_content_ids())
        missing = sorted(set(ids) - known_ids)
        if missing:
            raise HTTPException(
                422, f"not this workspace's content: {missing[:10]}")
    if not ids:
        # a request over nothing would sit in a listing looking real
        raise HTTPException(422, "a request needs content: give content_ids "
                                 "or a collection_id that has some")

    # What cannot run over what was chosen, said at the door: the scheduler
    # skips an impossible unit silently. Reported rather than refused, because a
    # mixed selection is legitimate; refused only when nothing at all can run.
    types = c.store.content_types()
    skipped: dict[str, int] = {}
    for cap_name in scheduler_mod.expand(caps):
        n = sum(1 for cid in ids
                if not scheduler_mod.viable(cap_name, types.get(cid)))
        if n:
            skipped[cap_name] = n
    if skipped and all(
            sum(1 for cid in ids if scheduler_mod.viable(cap, types.get(cid))) == 0
            for cap in scheduler_mod.expand(caps)):
        raise HTTPException(
            422, "none of the capabilities asked for can run over this "
                 f"content: {', '.join(sorted(skipped))}. "
                 f"Types selected: {', '.join(sorted({types.get(i) or '?' for i in ids}))}")

    rid = c.store.create_request(caps, ids, params=params,
                                 priority=body.priority, note=body.note)
    c.cache.pop("admin_work", None)  # the queue just changed
    return {"request_id": rid, "capabilities": caps, "content": len(ids),
            "priority": body.priority,
            "expanded": scheduler_mod.expand(caps),
            "skipped": skipped}


@workspace_router.get("/api/{workspace}/requests")
def list_requests(limit: int = 50, c: Workspace = Depends(resolve)) -> list[dict]:
    return c.store.list_requests(limit=limit)


@workspace_router.get("/api/{workspace}/requests/{request_id}")
def get_request(request_id: int, c: Workspace = Depends(resolve)) -> dict:
    got = c.store.get_request(request_id)
    if not got:
        raise HTTPException(404, f"no request {request_id} in this workspace")
    sched = scheduler_mod.Scheduler(c.store)
    progress = sched.request_progress(got)
    # The frozen scope as the contents it names. CAPPED: titles are re-resolved on
    # every poll, and a very large IN() overflows Postgres's bind-parameter limit.
    # `content_ids` still carries the full scope.
    works = c.store.content_refs((got.get("content_ids") or [])[:200])
    states = {s["content_id"]: s["capabilities"] for s in sched.request_states(got, limit=200)}
    works = [{**w, "capabilities": states.get(w["id"], {})} for w in works]
    return {**got, "progress": progress, "works": works}


@router.post("/api/{workspace}/requests/{request_id}/priority")
def escalate(request_id: int, priority: int = Query(...),
             c: Workspace = Depends(resolve)) -> dict:
    """Escalation is one UPDATE and one ORDER BY: the host hands out work, engines
    do not choose it."""
    if not c.store.set_request_priority(request_id, priority):
        raise HTTPException(404, f"no request {request_id} in this workspace")
    return {"request_id": request_id, "priority": priority}


# Review: reads of the queue are guarded too, not just the writes: it exposes
# which voices are unidentified and where they speak.


def _drop_review_cache(c: "Workspace", modality: str, judged=()) -> None:
    """A verdict landed: the cached pages of this modality are STALE, and the
    clusters in `judged` are hidden from them until a fresh page exists.

    Stale, not dropped: a dropped key makes the operator's next page wait for a
    full rebuild. Serve the last page at once, refresh behind it, and hide what
    was just judged so nothing labelled reappears. `judged` is empty for an
    unlabel or undismiss: those REOPEN a cluster."""
    mark_stale(c, f"review:{modality}:")
    if judged:
        now = time.monotonic()
        c.judged.setdefault(modality, {}).update({int(cid): now for cid in judged})
    # a verdict closes or opens the human queue, which `status()` reports
    c.cache.pop("admin_work", None)


def review_queue(store, cfg, modality: str) -> list[dict]:
    """The ranked queue, exactly as the route serves it. The ONE producer: the
    warmer and the route share a cache key, so they must put the same evidence
    in it."""
    return review_mod.queue(store, cfg, top=QUEUE_CEILING, modality=modality)


def _fresh(c: "Workspace", modality: str) -> dict:
    """The review state, or a 409 when the vote snapshot describes a clustering
    that no longer exists: its cluster ids may name other turns now. Every surface
    that hands out cluster ids from the snapshot goes through this. `Retry-After`
    because it clears when the `vote_clusters` pass lands."""
    st = review_mod.state(c.store, modality)
    if not st["fresh"]:
        raise HTTPException(409, st["reason"], headers={"Retry-After": "60"})
    return st


def _gen(st: dict) -> int | None:
    return st["generation"]["run_id"] if st.get("generation") else None


def _page_gen(st: dict) -> int | None:
    """The generation a review PAGE is a function of: the snapshot's when there is
    one (the page is computed from it), else the archive's. See `review_key`."""
    snap = st.get("snapshot")
    if snap:
        return snap.get("generation_run_id")
    return _gen(st)


def review_key(store, modality: str, kind: str) -> str:
    """The cache key of a review read, carrying the generation of the SNAPSHOT it
    was computed from, NOT the archive's: keyed on the archive's, a page the
    warmer built from an old snapshot was filed under the new generation and
    served after the snapshot was replaced. The warmer builds the same key."""
    st = review_mod.state(store, modality) if hasattr(store, "clustering_state") else {}
    return _rkey(modality, kind, _page_gen(st) if isinstance(st, dict) else None)


def _rkey(modality: str, kind: str, gen: int | None) -> str:
    return f"review:{modality}:{kind}:g{gen or 0}"


def _judged_after(c: "Workspace", modality: str, at: float) -> set[int]:
    """Clusters judged since a cached value was computed: the ones it still lists
    and must not show. Falls away by itself once a fresh value exists."""
    return {cid for cid, t in c.judged.get(modality, {}).items() if t > at}


def _without_judged(people: list[dict], hide: set[int]) -> list[dict]:
    """The by-person read minus judged clusters, with each person's gain
    recounted; a person left with nothing is dropped."""
    if not hide:
        return people
    out = []
    for p in people:
        kept = [k for k in p.get("clusters", []) if k["cluster_id"] not in hide]
        if not kept:
            continue
        out.append({**p, "clusters": kept,
                    "gain_hours": round(sum(float(k.get("hours") or 0) for k in kept), 2)})
    return out


@router.get("/api/{workspace}/admin/cluster/{cluster_id}")
def admin_cluster(cluster_id: int, c: Workspace = Depends(resolve),
                  modality: str = "voice") -> dict:
    """One cluster, as the Inspector shows it. 404 when no observation of this
    modality carries the id: ids are renumbered by every pass, so a stale link
    is ordinary. 409 while the snapshot describes a dead generation."""
    st = _fresh(c, modality)
    out = review_mod.one_cluster(c.store, state["cfg"], cluster_id, modality)
    if out is None:
        raise HTTPException(404, f"no {modality} cluster {cluster_id} in this "
                                 f"workspace: ids are renumbered by every pass")
    if modality == "face":
        # a face's evidence is what it looks like, not what was said
        out["crops"] = _crops_for(c, cluster_id, limit=8)
    out["generation"] = _gen(st)
    return out


@router.get("/api/{workspace}/admin/compare")
def admin_compare(c: Workspace = Depends(resolve), modality: str = "voice",
                  a: str = Query(..., min_length=3), b: str = Query(..., min_length=3),
                  k: int = Query(6, ge=1, le=25)) -> dict:
    """Are these two the same voice?

    Each side is `cluster:422`, `group:1238/SPEAKER_19` or
    `person:(Caller) Fabiola`. Answers with the field the number sits in (what A's
    own groups score, whether linkage would merge the pair, where B ranks among
    every group), because a bare similarity decides nothing.
    """
    out = review_mod.compare(c.store, state["cfg"], a, b, modality, k)
    if out is None:
        raise HTTPException(409, f"no group centroids for {modality} yet: they are "
                                 f"written by the clustering pass")
    if "error" in out:
        raise HTTPException(404, out["error"])
    return out


@router.get("/api/{workspace}/admin/cluster/{cluster_id}/consequence")
def admin_cluster_consequence(cluster_id: int, c: Workspace = Depends(resolve),
                              modality: str = "voice", name: str = Query(..., min_length=1),
                              learn: bool = True, type: str | None = None,
                              content_id: int | None = None,
                              exclude: list[str] = Query(default=[])) -> dict:
    """What naming this cluster would do, before it is done: the label's reach,
    who already named these turns, the share of the person's print per era, and
    the reach of the print the label arms, or that it never competes."""
    if type is not None and type not in _kinds():
        raise HTTPException(422, f"type must be one of: {', '.join(_kinds())}")
    # `exclude` arrives as repeated "contentId/label" pairs, so the cost prices
    # the verdict about to be given rather than the whole cluster.
    groups = []
    for raw in exclude:
        head, _, lab = str(raw).partition("/")
        if head.isdigit() and lab:
            groups.append((int(head), lab))
    return review_mod.consequence(c.store, state["cfg"], cluster_id, modality, name,
                                  learn=learn, type=type, content_id=content_id,
                                  exclude_groups=groups or None)


def _kinds() -> tuple[str, ...]:
    """The kinds of entity this deployment uses (`review.entity_kinds`)."""
    return tuple(state["cfg"].section("review").get("entity_kinds") or ("person",))


@router.get("/api/{workspace}/admin/entity-kinds")
def admin_entity_kinds(c: Workspace = Depends(resolve)) -> dict:
    """What a reviewer may call someone, and which of those never compete."""
    out = set(state["cfg"].section("gallery").get("exclude_types") or ())
    return {"kinds": list(_kinds()), "never_compete": [k for k in _kinds() if k in out]}


class _Kind(BaseModel):
    type: str | None = None
    # the other names they gave: shown as "also called", never as people
    aliases: list[str] | None = None


class _Portrait(BaseModel):
    observation_id: int
    # false releases it and lets the automatic ranking fill the slot again
    pin: bool = True


@router.post("/api/{workspace}/admin/person/{name}/portrait")
def admin_person_portrait(name: str, body: _Portrait,
                          c: Workspace = Depends(resolve)) -> dict:
    """Choose which face stands for this person.

    A pinned row carries `produced_by_run_id NULL`, which `replace_entity_media`
    never deletes, so the choice survives every rebuild. Refuses a crop with only
    a PROPOSAL: an unreviewed guess must not head a person's page.
    """
    e = _entity_by_name(c, name)
    if not body.pin:
        gone = c.store.unpin_entity_media(e.id, rollup_mod.PORTRAIT,
                                          body.observation_id)
        _forget_person(c, e.name)
        return {"name": e.name, "pinned": False, "released": gone}
    obs = c.store.portrait_candidate(body.observation_id, e.id)
    if obs is None:
        raise HTTPException(404, f"no observation {body.observation_id}")
    if not obs["settled"]:
        raise HTTPException(
            409, f"that crop carries no SETTLED claim about {e.name}: it is a "
                 f"proposal the machine has not had confirmed, and a portrait "
                 f"chosen from one would put an unreviewed guess at the top of "
                 f"their page. Confirm it in Review first.")
    seq = c.store.pin_entity_media(
        e.id, rollup_mod.PORTRAIT, content_id=obs["content_id"],
        start_pos=obs["start_pos"], end_pos=obs["end_pos"],
        observation_id=body.observation_id)
    _forget_person(c, e.name)
    return {"name": e.name, "pinned": True, "sequence_number": seq}


def _forget_person(c: "Workspace", name: str) -> None:
    """Drop what a person's pages hold about them, so a new portrait shows at once
    rather than after the corpus TTL."""
    for key in list(c.cache):
        if key.startswith("face_shots:") or key.startswith("person:"):
            c.cache.pop(key, None)
    c.cache.pop("people", None)


@router.get("/api/{workspace}/admin/person/{name}/faces")
def admin_person_faces(name: str, c: Workspace = Depends(resolve),
                       modality: str = "face", crops: int = 6,
                       top: int = 12) -> dict:
    """EVERY cluster this person's face is claimed in, with the evidence to judge
    it: one row per cluster, widest span first, with its date range, methods and
    confidences, and crops FROM THAT CLUSTER rather than from the gallery."""
    e = _entity_by_name(c, name)
    rows = (c.store.entity_face_clusters(e.id, modality)
            if hasattr(c.store, "entity_face_clusters") else [])
    # CAPPED: a regular is claimed in hundreds of clusters. Ranked widest-span
    # then biggest, so the head is the most suspicious; how many are not shown is
    # returned.
    shown = rows[:max(1, top)]
    for row in shown:
        row["crops"] = (_crops_for(c, row["cluster_id"], limit=crops)
                        if modality == "face" else [])
    return {"name": e.name, "modality": modality, "clusters": shown,
            "cluster_count": len(rows), "not_shown": max(0, len(rows) - len(shown)),
            "observations": sum(r["observations"] for r in rows),
            "portraits": c.store.entity_media(e.name, rollup_mod.PORTRAIT)}


@router.post("/api/{workspace}/admin/person/{name}/kind")
def admin_person_kind(name: str, body: _Kind, c: Workspace = Depends(resolve)) -> dict:
    """Change what KIND of entity this is, and the names they went by. The kind
    drives the gallery rule (a caller never competes), so the roster is
    forgotten here."""
    e = _entity_by_name(c, name)
    if body.type is not None:
        if body.type not in _kinds():
            raise HTTPException(422, f"type must be one of: {', '.join(_kinds())}")
        c.store.set_entity_type(e.id, body.type)
    if body.aliases is not None:
        c.store.set_entity_metadata(e.id, {"aliases": [a.strip() for a in body.aliases if a.strip()] or None})
    gallery_mod.forget(c.store)
    c.cache.pop("people", None)
    ent = next(x for x in c.store.get_entities() if x.id == e.id)
    return {"name": ent.name, "type": ent.type, "aliases": (ent.metadata or {}).get("aliases") or [],
            "competes": ent.type not in set(state["cfg"].section("gallery").get("exclude_types") or ())
                        and ent.gallery_override is not False}


@router.get("/api/{workspace}/admin/moment/{external_id}/{seconds}")
def admin_moment(external_id: str, seconds: float,
                 c: Workspace = Depends(resolve)) -> dict:
    """The exact reference every reviewed thing shares: which episode, which
    second, what was said, who is claimed to have said it. The same resolution
    the public site uses."""
    m = moment_mod.resolve(c.store, external_id, float(seconds))
    if m is None:
        raise HTTPException(404, f"no content {external_id!r} in this workspace")
    return m


@router.get("/api/{workspace}/admin/review")
def admin_review(c: Workspace = Depends(resolve), modality: str = "voice",
                 top: int = Query(20, ge=1, le=100)) -> dict:
    """The ranked labelling queue, as data."""
    # Cached: `guesses` decodes one vector per clustered observation, far too slow
    # per request. Computed at a CEILING and sliced, so every `top` reads one key.
    # Every verdict marks it stale. Refused across a clustering generation, and the
    # key carries the generation (see `review_key`).
    st = _fresh(c, modality)
    at, cached = _corpus_entry(c, _rkey(modality, str(QUEUE_CEILING), _page_gen(st)),
                               lambda: review_queue(c.store, state["cfg"], modality),
                               ttl=900.0)
    hide = _judged_after(c, modality, at)
    rows = [r for r in cached if r["cluster_id"] not in hide][:top]
    for r in rows:
        if modality == "face":
            # Crops are dealt one per GROUP, so the limit is how many faces an operator
            # can tick out.
            r["crops"] = _crops_for(c, r["cluster_id"], limit=16)
    return {"modality": modality, "count": len(rows), "clusters": rows,
            "generation": _gen(st), "snapshot": st["snapshot"]}


def _crops_for(c: Workspace, cluster_id: int, limit: int) -> list[dict]:
    """The crops that stand for one face cluster, with the URL a client can show.
    One definition for the queue, the Inspector and the guide.

    Each carries its GROUP and how much that group agrees with the rest of the
    cluster, so "not this one" can be offered on a face. `agreement` is None until
    `cluster_faces` has written face group centroids."""
    space = review_mod.GroupSpace.get(c.store, "face")
    return review_mod.with_agreement(
        [{"url": media_mod.crop_url(state["cfg"], c.slug, x["external_id"],
                                    x["track"], x["key"], is_private(c.slug)),
          # Everything but the local path, as a deny-list, so a new field reaches the
          # client on its own; `path` is this host's disk and must never go out.
          **{k: v for k, v in x.items() if k not in ("path", "key", "url")}}
         for x in review_mod.crops(c.store, state["cfg"], cluster_id, "face",
                                   limit=limit)],
        space, cluster_id)


@router.get("/api/{workspace}/admin/review/plan")
def admin_review_plan(c: Workspace = Depends(resolve), modality: str = "voice") -> dict:
    """The sitting as ordered steps: what to do first, what it is worth, what to
    press. Composed from the reads Review already has, so the plan cannot
    disagree with the queues it points into."""
    cfg = state["cfg"]
    st = _fresh(c, modality)
    gen = _page_gen(st)
    # `wait=False`: after a restart this answers "building" and lets the screen
    # retry, rather than holding the request for a full rebuild.
    got_people = _corpus_entry(c, _rkey(modality, "people", gen),
                               lambda: review_mod.by_person(c.store, cfg, modality),
                               ttl=900.0, wait=False)
    got_rows = _corpus_entry(c, _rkey(modality, str(QUEUE_CEILING), gen),
                             lambda: review_queue(c.store, cfg, modality),
                             ttl=900.0, wait=False)
    if got_people is None or got_rows is None:
        raise HTTPException(
            503, "Building the review plan after a restart, about five minutes for "
                 "faces, two for voices. It will appear on its own.",
            headers={"Retry-After": "20"})
    hide = _judged_after(c, modality, min(got_people[0], got_rows[0]))
    people, rows = got_people[1], [r for r in got_rows[1] if r["cluster_id"] not in hide]
    runs = c.store.completed_runs()
    built = max((fin for cid, st, fin in runs
                 if cid is None and st == ("build_prints" if modality == "voice" else "build_faceprints") and fin),
                default=None)
    # Cached under the review prefix, so a verdict marks them stale with the rest.
    turns = _corpus(c, _rkey(modality, "turns", gen),
                    lambda: c.store.unnamed_turns(modality, limit=40), ttl=900.0)
    waiting = _corpus(c, f"review:{modality}:waiting",
                      lambda: c.store.clusters_labelled_since(modality, built), ttl=900.0)
    as_of = max((fin for cid, st, fin in runs
                 if cid is None and st == ("cluster" if modality == "voice" else "cluster_faces") and fin),
                default=None)
    folks = _without_judged(people.get("people", []), hide)
    if modality == "face":
        # Crops on the clusters shown as evidence. On a COPY: `people` is the cached
        # by-person read, shared with that view.
        folks = [{**p, "clusters": [
            {**k, "crops": _crops_for(c, k["cluster_id"], limit=3)} if i < guide_mod.EVIDENCE else k
            for i, k in enumerate(p.get("clusters", []))]} for p in folks]
    return {**guide_mod.plan(folks, rows, turns, waiting, as_of), "generation": _gen(st)}


@router.get("/api/{workspace}/admin/review/people")
def admin_review_people(c: Workspace = Depends(resolve),
                        modality: str = "voice") -> dict:
    """The open clusters grouped by who they already vote for, from the cache: the
    pass is slow, so host-work warms it and a verdict marks it stale."""
    st = _fresh(c, modality)
    at, people = _corpus_entry(c, _rkey(modality, "people", _page_gen(st)),
                               lambda: review_mod.by_person(c.store, state["cfg"], modality),
                               ttl=3600.0)
    hide = _judged_after(c, modality, at)
    out = {**people, "people": _without_judged(people.get("people", []), hide)} if hide else dict(people)
    out["generation"] = _gen(st)
    return out


@router.get("/api/{workspace}/admin/review/work/{external_id}")
def admin_review_work(external_id: str, c: Workspace = Depends(resolve),
                      modality: str = "voice") -> dict:
    """One content's review page: its voices, ranked by their share of IT.

    NOT cached, unlike the corpus queue: it is a few reads scoped to one content,
    and the operator's own verdict must show on the page they gave it on.
    """
    content = c.store.find_content_by_external_id(external_id)
    if content is None:
        raise HTTPException(404, f"no such work: {external_id}")
    out = review_mod.for_content(c.store, state["cfg"], content.id,
                                 modality=modality)
    return {**out, "external_id": external_id, "title": content.title,
            "generation": _gen(review_mod.state(c.store, modality))}


@router.get("/api/{workspace}/admin/review/assertions")
def admin_outstanding_assertions(c: Workspace = Depends(resolve),
                                 modality: str | None = None,
                                 limit: int = Query(50, ge=1, le=200)) -> dict:
    """Claims nobody has settled, lowest confidence first.

    A different act from the cluster queue: naming a voice decides who a whole
    cluster is; this judges one claim about one moment."""
    rows = c.store.outstanding_assertions(modality=modality, limit=limit)
    return {"modality": modality, "count": len(rows), "assertions": rows}


@router.post("/api/{workspace}/admin/review/assertions/{assertion_id}")
def admin_settle_assertion(assertion_id: int, body: _AssertionVerdict,
                           c: Workspace = Depends(resolve)) -> dict:
    """Record what a human decided about one claim.

    `rejected` DELETES the claim and keeps the verdict's snapshot: `needs_review=0`
    means settled AND believed to every read model, so clearing the flag on a
    rejection would make a refused claim more trusted than an unreviewed one."""
    if body.verdict not in ("confirmed", "rejected", "unclear"):
        raise HTTPException(
            422, "verdict must be one of: confirmed, rejected, unclear")
    if not c.store.record_assertion_verdict(assertion_id, body.verdict,
                                            reviewer=body.reviewer,
                                            note=body.note):
        raise HTTPException(
            404, f"no assertion {assertion_id} in this workspace")
    # the attributed-share rollups and the person pages filter on needs_review,
    # and a rejection removes a row they counted
    c.cache.pop("people", None)
    c.cache.pop("corpus_stats", None)
    return {"assertion_id": assertion_id, "verdict": body.verdict}


@router.get("/api/{workspace}/admin/review/verdicts")
def admin_assertion_verdicts(c: Workspace = Depends(resolve),
                             limit: int = Query(50, ge=1, le=200)) -> dict:
    """The trail: who settled what, and when, including verdicts whose claim a
    rejection deleted (which is what the snapshot columns are for)."""
    return {"verdicts": c.store.assertion_verdicts(limit=limit)}


@router.post("/api/{workspace}/admin/label")
def admin_label(body: _Label, c: Workspace = Depends(resolve)) -> dict:
    """A verdict: name what the reviewer judged, against the clustering they judged
    it in, refusing a second name on turns that carry one unless told how to
    resolve it, and recording it in the ledger so `.../ledger/{run_id}/undo` takes
    back exactly this.

    A batch is checked BEFORE any of it is written, so a conflict cannot leave it
    half applied."""
    if (body.cluster_id is None) == (body.cluster_ids is None):
        raise HTTPException(422, "give cluster_id or cluster_ids, not both or neither")
    if body.on_conflict not in ("refuse", "replace", "rest"):
        raise HTTPException(422, "on_conflict must be one of: refuse, replace, rest")
    if body.type is not None and body.type not in _kinds():
        raise HTTPException(422, f"type must be one of: {', '.join(_kinds())}")
    ids = body.cluster_ids if body.cluster_ids is not None else [body.cluster_id]
    if body.on_conflict == "refuse":
        met = [{"cluster_id": cid, "names": names} for cid in ids
               if (names := review_mod.conflicts(c.store, cid, body.name, body.modality,
                                                 body.content_id, body.exclude_groups))]
        if met:
            raise HTTPException(409, {
                "conflict": {
                    "message": "already named by a person: " + "; ".join(
                        f"cluster {m['cluster_id']}: " + ", ".join(
                            f"{n['name']} ({n['observations']:,})" for n in m["names"])
                        for m in met),
                    "name": body.name, "clusters": met,
                    "choices": ["replace", "rest"]}})
    try:
        labels = [review_mod.label(c.store, cid, body.name, body.modality,
                                   learn=body.learn, content_id=body.content_id,
                                   generation=body.generation,
                                   on_conflict=body.on_conflict, type=body.type,
                                   exclude_groups=body.exclude_groups,
                                   exclude_observations=body.exclude_observations,
                                   strays_cfg=state["cfg"].section("strays"))
                  for cid in ids]
    except review_mod.StaleGeneration as exc:
        raise HTTPException(409, str(exc))
    except ValueError as exc:  # a suppressed name or cluster
        raise HTTPException(409, str(exc))
    _drop_review_cache(c, body.modality, judged=ids)
    if body.cluster_ids is None:
        return labels[0]
    return {"name": body.name, "modality": body.modality, "labels": labels,
            "clusters": len(labels),
            "observations": sum(x["observations"] for x in labels),
            "run_ids": [x["run_id"] for x in labels],
            "generation": labels[0]["generation"] if labels else body.generation}


@router.get("/api/{workspace}/admin/review/state")
def admin_review_state(c: Workspace = Depends(resolve), modality: str = "voice") -> dict:
    """Where review stands: the clustering generation, a re-clustering in flight,
    the snapshot's age and generation, and whether it is fresh. Never 409: this is
    the read that explains the 409s."""
    return review_mod.state(c.store, modality)


@router.get("/api/{workspace}/admin/review/ledger")
def admin_review_ledger(c: Workspace = Depends(resolve),
                        modality: str | None = None,
                        limit: int = Query(30, ge=1, le=200)) -> dict:
    """The verdict ledger, newest first: what was decided, over what, against
    which generation, and whether it was undone."""
    return {"verdicts": c.store.verdicts(modality, limit)}


@router.post("/api/{workspace}/admin/review/ledger/{run_id}/undo")
def admin_review_undo(run_id: int, c: Workspace = Depends(resolve)) -> dict:
    """Take back exactly one verdict, by the run that wrote it."""
    out = review_mod.undo(c.store, run_id)
    if out is None:
        raise HTTPException(404, f"no verdict {run_id} in this workspace")
    _drop_review_cache(c, out["modality"])
    return out


@router.post("/api/{workspace}/admin/unlabel")
def admin_unlabel(body: _Dismiss, c: Workspace = Depends(resolve)) -> dict:
    out = review_mod.unlabel(c.store, body.cluster_id, body.modality,
                             content_id=body.content_id)
    _drop_review_cache(c, body.modality)
    return out


@router.post("/api/{workspace}/admin/dismiss")
def admin_dismiss(body: _Dismiss, c: Workspace = Depends(resolve)) -> dict:
    """A verdict, not a label: creates no entity and feeds no print."""
    c.store.dismiss_cluster(body.cluster_id, body.modality, body.note)
    _drop_review_cache(c, body.modality, judged=[body.cluster_id])
    return {"cluster_id": body.cluster_id, "modality": body.modality,
            "verdict": "unnameable"}


@router.post("/api/{workspace}/admin/split")
def admin_split(body: _Dismiss, c: Workspace = Depends(resolve)) -> dict:
    """Record that this cluster holds more than one person.

    Not a name and not a dismissal: a statement about the cluster's SHAPE. Leaves
    the queue like a dismissal but stays distinguishable from one: when the
    clustering changes, a split deserves a second look and an unnameable does not.
    """
    c.store.set_cluster_verdict(body.cluster_id, body.modality, "split",
                                body.note or "two people in one cluster")
    _drop_review_cache(c, body.modality, judged=[body.cluster_id])
    return {"cluster_id": body.cluster_id, "modality": body.modality,
            "verdict": "split"}


@router.post("/api/{workspace}/admin/undismiss")
def admin_undismiss(body: _Dismiss, c: Workspace = Depends(resolve)) -> dict:
    """Put a dismissed cluster back in the queue."""
    removed = c.store.undismiss_cluster(body.cluster_id, body.modality)
    _drop_review_cache(c, body.modality)
    return {"cluster_id": body.cluster_id, "modality": body.modality,
            "restored": removed}


@router.get("/api/{workspace}/admin/calibrate")
def admin_calibrate(c: Workspace = Depends(resolve),
                    modality: str = "voice") -> dict:
    """Measured precision and false-accept on held-out content: what the labelling
    workflow checks after a pass."""
    got = review_mod.calibrate(c.store, state["cfg"], modality)
    # Too little labelled to split is a refusal, not a result: 409, the state of
    # the archive, not the request.
    if "error" in got:
        raise HTTPException(409, got["error"])
    return got


@router.post("/api/{workspace}/admin/restore-labels")
async def admin_restore_labels(request: Request,
                               c: Workspace = Depends(resolve)) -> dict:
    """Seed a fresh workspace from a labels export (the one artifact a rebuild
    cannot regenerate). The export JSON is the request body."""
    data = await request.json()
    if not isinstance(data, dict) or "entities" not in data:
        raise HTTPException(422, "expected a labels export: "
                                 '{"entities": [...]}')
    return review_mod.restore_labels_data(c.store, data)


@router.get("/api/{workspace}/admin/gallery")
def admin_gallery_states(c: Workspace = Depends(resolve)) -> dict:
    """What the operator ASKED for, per name: in, out, or auto.

    Admin-side on purpose: which names a human forced in or out is an editorial
    judgement, unlike the derived `in_gallery` on the public people rollup.
    """
    # The override is a column on the entity row: no aggregate needed.
    return {"states": {e.name: ("auto" if e.gallery_override is None
                                else "in" if e.gallery_override else "out")
                       for e in c.store.get_entities()}}


class _PrintFloor(BaseModel):
    force: bool


def _entity_by_name(c: "Workspace", name: str):
    """Look up without creating. `entity_id()` is get-or-create, which is right
    for a label and wrong for a GET: a typo would mint a person."""
    want = name.strip().lower()
    for e in c.store.get_entities():
        if e.name.lower() == want:
            return e
    raise HTTPException(404, f"no person named {name!r} in this workspace")


@router.get("/api/{workspace}/admin/person/{name}")
def admin_person(name: str, c: Workspace = Depends(resolve),
                 modality: str = "voice") -> dict:
    """One person as the operator needs them: prints per era, WHY the gallery
    admits or refuses them, and what the last pass has not learned yet. The
    reasoning is in `person.py`."""
    e = _entity_by_name(c, name)
    cfg = state["cfg"]
    labelled = c.store.labelled_extent(modality)
    prints = c.store.entity_prints(modality)
    row = next((r for r in c.store.entity_gallery_stats(modality)
                if r["entity_id"] == e.id),
               {"entity_id": e.id, "gallery_override": e.gallery_override,
                "appearances": 0, "extent": 0.0})
    stage = "build_prints" if modality == "voice" else "build_faceprints"
    built_at = max((fin for cid, st, fin in c.store.completed_runs()
                    if cid is None and st == stage and fin), default=None)
    newest = c.store.latest_human_touch(modality)
    since = c.store.clusters_labelled_since(modality, built_at)
    rep = person_mod.report(e, labelled, prints, row, cfg.section("gallery"),
                            cfg.section("cluster"), built_at, newest, since)
    # How every claim about them was DECIDED (a print's guess or a human), and
    # what kind of person they are.
    return {**person_mod.as_dict(rep), "type": e.type,
            "aliases": (e.metadata or {}).get("aliases") or [],
            "claims": c.store.claims_by_method(e.id, modality)}


class _ClearClaims(BaseModel):
    # the MACHINE method to disown: `voiceprint`, `faceprint`, `cross_modal`
    method: str
    modality: str = "voice"


@router.post("/api/{workspace}/admin/person/{name}/claims/clear")
def admin_clear_claims(name: str, body: _ClearClaims,
                       c: Workspace = Depends(resolve)) -> dict:
    """Disown one method's claims about this person.

    For machine output an operator has rejected: it regenerates from a pass, so it
    is the one kind of claim safe to delete. A human verdict is refused here and
    undone by its run in the ledger.
    """
    e = _entity_by_name(c, name)
    try:
        n = c.store.clear_entity_claims(e.id, body.method, body.modality)
    except ValueError as exc:
        raise HTTPException(409, str(exc))
    gallery_mod.forget(c.store)
    c.cache.pop("people", None)
    _drop_review_cache(c, body.modality)
    return {"name": e.name, "method": body.method, "modality": body.modality, "removed": n}


@router.post("/api/{workspace}/admin/person/{name}/print-floor")
def admin_person_print_floor(name: str, body: _PrintFloor,
                             c: Workspace = Depends(resolve)) -> dict:
    """Force a print for this person under `min_print_s`, or stop forcing it.

    An EXCEPTION on the entity's own row, not a configuration change: the floor
    still governs everyone else. Takes effect on the next `build_prints` pass.
    """
    e = _entity_by_name(c, name)
    c.store.set_entity_metadata(
        e.id, {person_mod.PRINT_FLOOR_OVERRIDE: True if body.force else None})
    c.cache.pop("admin_work", None)
    return {"name": e.name, "print_floor_forced": body.force,
            "takes_effect": "on the next build_prints pass"}


@router.post("/api/{workspace}/admin/gallery")
def admin_gallery(body: _Gallery, c: Workspace = Depends(resolve)) -> dict:
    """Force an entity in or out of the gallery, or return it to the derived
    rule. Membership decides which prints compete for every turn."""
    states = {"in": True, "out": False, "auto": None}
    if body.state not in states:
        raise HTTPException(422, "state must be one of: in, out, auto")
    by_name = {e.name.lower(): e.id for e in c.store.get_entities()}
    entity_id = by_name.get(body.name.lower())
    if entity_id is None:
        raise HTTPException(404, f"nobody named {body.name}")
    c.store.set_gallery_override(entity_id, states[body.state])
    gallery_mod.forget(c.store)  # the roster attribute reads
    # membership is `in_gallery` in the people rollup
    c.cache.pop("people", None)
    return {"name": body.name, "state": body.state}


class _Borrow(BaseModel):
    source: str = Field(alias="from")
    modalities: list[str] = ["voice", "face"]


@router.post("/api/{workspace}/admin/gallery/borrow")
def admin_gallery_borrow(body: _Borrow, c: Workspace = Depends(resolve)) -> dict:
    """Copy another workspace's gallery here (#57): its qualifying people, found
    or made by name and forced in, and their prints, replacing those borrowed
    before. Re-run attribution after, to name the turns and faces with them."""
    from . import borrow as borrow_mod
    if body.source == c.slug:
        raise HTTPException(422, "a workspace cannot borrow its own gallery")
    unknown = sorted(set(body.modalities) - set(borrow_mod.MODELS))
    if unknown or not body.modalities:
        raise HTTPException(422, f"modalities must be among {', '.join(borrow_mod.MODELS)}")
    source = resolve(body.source)
    got = borrow_mod.borrow(source.store, c.store, state["cfg"].section("gallery"), body.source,
                            tuple(body.modalities))
    c.cache.pop("people", None)
    return {"from": body.source, **got, "next": "re-run attribution: attribute and identify_faces"}


@workspace_router.post("/api/{workspace}/admin/content")
def admin_add_content(body: _AddContent, c: Workspace = Depends(resolve)) -> dict:
    """Record a source. Returns immediately; the catalogue worker walks it.
    Nothing downloads: bytes are fetched when a request wants work over them."""
    from . import catalog
    from .adapters.sources import build as build_sources

    src = catalog.claim_uri(build_sources(state["cfg"]), body.uri)
    if src is None:
        raise HTTPException(422, f"no source adapter handles {body.uri}")
    kind, content_type = src
    if body.kind and body.kind != kind:
        raise HTTPException(422, "this link names one media, not many" if kind == "work"
                            else "this link names many media (a channel or a list), not one")
    if body.type:
        content_type = body.type
    if not content_type:
        raise HTTPException(
            422, "this source declares no content type, so say what these are")

    # No instruction is not "ask for nothing": a source given no capabilities
    # asks for the whole FREE set viable for its type; paid ones stay opt-in. `[]`
    # still means catalogue only.
    caps = None
    wanted = body.capabilities
    if wanted is None:
        wanted = [c for c in scheduler_mod.free_capabilities()
                  if scheduler_mod.viable(c, content_type)]
    if wanted:
        try:
            caps, _params = scheduler_mod.validate_request(wanted, None)
        except ValueError as exc:
            raise HTTPException(422, str(exc))
        # A capability nothing of this type can carry would raise a request per walk
        # that no engine can finish.
        bad = [cap for cap in scheduler_mod.expand(caps)
               if not scheduler_mod.viable(cap, content_type)]
        if bad:
            raise HTTPException(
                422, f"{', '.join(sorted(bad))} cannot run over "
                     f"{content_type} content")

    source_id = c.store.upsert_source(body.uri.strip(), kind, content_type,
                                      capabilities=caps,
                                      priority=body.priority)
    c.cache.pop("admin_work", None)
    from .adapters.sources import external_id_for
    # the id the one media a link names will have, so a client can follow it
    # without knowing the adapter's rules; none for a channel or a list
    ext = external_id_for(build_sources(state["cfg"]), body.uri.strip()) if kind == "work" else None
    return {"source_id": source_id, "external_id": ext, "uri": body.uri.strip(), "kind": kind,
            "type": content_type, "capabilities": caps,
            "priority": body.priority,
            "walking": "the catalogue worker picks this up on its next pass"}


@router.get("/api/{workspace}/admin/sources")
def admin_sources(c: Workspace = Depends(resolve)) -> dict:
    """Every address this workspace draws from, and how each is doing: when it was
    last walked and the last error."""
    rows = c.store.list_sources()
    # what each source does NOT ask for among the free set
    for r in rows:
        r["not_asked"] = scheduler_mod.not_asked(r.get("capabilities"), r.get("content_type"))
    return {"sources": rows}


@router.post("/api/{workspace}/admin/sources/{source_id}/pause")
def admin_pause_source(source_id: int, c: Workspace = Depends(resolve)) -> dict:
    if not c.store.set_source_paused(source_id, True):
        raise HTTPException(404, f"no source {source_id} in this workspace")
    return {"id": source_id, "paused": True}


@router.post("/api/{workspace}/admin/sources/{source_id}/resume")
def admin_resume_source(source_id: int, c: Workspace = Depends(resolve)) -> dict:
    """Resume, and make the source due NOW rather than at the next interval."""
    if not c.store.set_source_paused(source_id, False):
        raise HTTPException(404, f"no source {source_id} in this workspace")
    return {"id": source_id, "paused": False}


@workspace_router.post("/api/{workspace}/admin/content/upload", status_code=201)
async def admin_upload_content(request: Request,
                               c: Workspace = Depends(resolve),
                               external_id: str = Query(...),
                               suffix: str = Query(...),
                               title: str | None = None,
                               # what the bytes are, when the caller has a word for it
                               type: str | None = None,
                               published_at: str | None = None,
                               extent: float | None = None) -> dict:
    """The other intake door: the client sends the bytes, as the raw body.

    Converges with the URI path on the same state (a content row, verified bytes
    IN STORAGE with the key recorded, and an `ingest` ledger row), so everything
    downstream is identical whichever door the bytes came through.
    """
    import shutil
    from pathlib import Path

    from promythium_engine import documents
    from promythium_engine.media import probe_duration, verify_media
    from .models import Content

    if not EXTERNAL_ID.match(external_id):
        raise HTTPException(422, "external_id must be 1-64 chars of "
                                 "[A-Za-z0-9_-]")
    if not SUFFIX.match(suffix):
        raise HTTPException(422, "suffix must be a short lowercase extension, "
                                 "e.g. mp4, opus, flac")
    # A document is text with positions: its length is in characters (#42).
    document = suffix in DOCUMENT_TYPES

    cfg = state["cfg"]
    media_dir = Path(cfg.store.media_dir)
    media_dir.mkdir(parents=True, exist_ok=True)
    dest = media_dir / f"{external_id}.{suffix}"
    partial = dest.with_suffix(dest.suffix + ".part")
    try:
        with open(partial, "wb") as out:
            async for chunk in request.stream():
                out.write(chunk)
        metadata = {}
        if document:
            extent, metadata = _verify_document(partial, suffix, documents)
        else:
            media_cfg = cfg.section("media")
            bins = {"ffmpeg": media_cfg.get("ffmpeg", "ffmpeg"),
                    "ffprobe": media_cfg.get("ffprobe", "ffprobe")}
            # the same proof acquisition demands: a duration alone passes truncated
            # files, so the tail is decoded
            if not verify_media(partial, extent, **bins):
                raise HTTPException(422, "the uploaded media failed verification: "
                                         "truncated or unreadable")
            # a client that could not read the length leaves it to the probe
            if not extent:
                extent = probe_duration(str(partial), ffprobe=bins["ffprobe"])
        shutil.move(partial, dest)
    finally:
        partial.unlink(missing_ok=True)

    if not type:
        # sound alone or a picture with it: all a file says about itself
        type = (DOCUMENT_TYPES[suffix] if document
                else "audio" if scheduler_mod.audio_only(dest.name) else "video")
    content_id = c.store.upsert_content(Content(
        id=None, type=type, external_id=external_id, title=title,
        published_at=published_at, extent=extent,
        # a PDF's length is known once its text is read
        extent_unit="char_offset" if document
        else "seconds" if extent is not None else None,
        metadata=metadata))
    # The path is a CACHE on this host; the key is where the bytes are. Both
    # doors record both.
    c.store.set_media_path(content_id, str(dest))
    key = acquisition_mod.normalize(c.store, content_id, external_id, dest,
                                    log=lambda m: None)
    # Through the QUEUE: acquisition may hold a live `ingest` claim on this
    # content, and `idx_run_claim` is unique over (workspace, stage, content), so a
    # bare start_run would raise after the bytes had landed.
    run_id = StoreQueue(c.store).claim("ingest", content_id, _lease_s())
    if run_id is not None:
        StoreQueue(c.store).finish(run_id, "done")
    return {"content_id": content_id, "external_id": external_id,
            "media_path": str(dest), "media_key": key,
            "bytes": dest.stat().st_size}


#: An uploaded file's suffix -> the type it is, for a document (#42).
DOCUMENT_TYPES = {"pdf": "document", "txt": "text", "md": "text",
                  "jpg": "image", "jpeg": "image", "png": "image", "webp": "image"}


def _verify_document(path, suffix: str, documents) -> tuple[float | None, dict]:
    """(length in characters or None, metadata) for a whole document, or a 422.
    A PDF says its page count; a text file must be UTF-8, or every offset
    into it would be a guess."""
    if suffix == "pdf":
        pages = documents.verify_pdf(path)
        if not pages:
            raise HTTPException(422, "the uploaded PDF failed verification: "
                                     "truncated or unreadable")
        return None, {"pages": {"count": pages}}
    if DOCUMENT_TYPES[suffix] == "image":
        # by its bytes, not its name; decoded by the engine when it is pictured
        if not documents.whole_image(path):
            raise HTTPException(422, "the uploaded picture failed verification: "
                                     "not a picture, or truncated")
        return None, {"pages": {"count": 1}}
    try:
        text = path.read_bytes().decode("utf-8-sig")
    except UnicodeDecodeError:
        raise HTTPException(422, "the uploaded text is not UTF-8")
    if not text.strip():
        raise HTTPException(422, "the uploaded text is empty")
    # the engine's own reading: line ends made plain before anything is counted
    return float(len(text.replace("\r\n", "\n"))), {}


def _planner(store):
    """A scheduler built the way the WORKER builds it (settle windows, corpus
    interval, coverage, holds), so an operator page cannot report work the
    dispatcher is holding."""
    section = state["cfg"].section("scheduler")
    return scheduler_mod.Scheduler(
        store,
        corpus_min_interval_s=section.get("corpus_min_interval_s", 0) or 0,
        corpus_settle=section.get("corpus_settle") or {},
        min_coverage=section.get("min_coverage") or {},
        holds=set((store.workspace_metadata().get("holds") or {})))


@router.get("/api/{workspace}/admin/calibration")
def admin_calibration(c: Workspace = Depends(resolve)) -> dict:
    """How far the archive has got through learning from the operator's labels.

    Derived entirely from `completed_runs()`, the timestamps the planner reads: no
    second record of what happened, free to disagree with the first.
    """
    def compute():
        corpus: dict[str, str] = {}
        per_content: dict[str, dict[int, str]] = {}
        for content_id, stage, finished in c.store.completed_runs():
            if not finished:
                continue
            if content_id is None:
                corpus[stage] = max(finished, corpus.get(stage, ""))
            else:
                per_content.setdefault(stage, {})[content_id] = finished
        total = len(c.store.all_content_ids())

        out = {"total_content": total, "passes": []}
        for modality, steps in (("voice", calibration_mod.VOICE_STEPS),
                                ("face", calibration_mod.FACE_STEPS)):
            # contents redone since the thing that made them stale, counted from each
            # step's own inputs, not from the head of the chain
            since = {}
            for stage, _label in steps:
                if stage not in calibration_mod.PER_CONTENT:
                    continue
                base = calibration_mod.baseline_for(steps, stage, corpus)
                rows = per_content.get(stage, {})
                since[stage] = sum(1 for when in rows.values()
                                   if base is None or when >= base)
            try:
                touch = c.store.latest_human_touch(modality)
            except Exception:                    # noqa: BLE001 -- never fail a page on this
                touch = None
            try:
                waiting = c.store.clusters_labelled_since(modality, corpus.get(
                    "build_prints" if modality == "voice" else "build_faceprints"))
            except Exception:                    # noqa: BLE001
                waiting = None
            out["passes"].append(calibration_mod.as_dict(
                calibration_mod.pass_state(modality, corpus, since, total,
                                           touch, waiting)))

        section = state["cfg"].section("scheduler")
        out["cadence_s"] = float(section.get("corpus_min_interval_s", 0) or 0)
        out["holds"] = c.store.workspace_metadata().get("holds") or {}
        return out

    return _corpus(c, "admin_calibration", compute, ttl=5.0)


@router.get("/api/{workspace}/admin/work")
def admin_work(c: Workspace = Depends(resolve)) -> dict:
    """What is pending, by kind and by stage: the scheduler's own answer, so an
    operator page cannot disagree with the dispatcher. Cached briefly, because
    every console screen polls it; requests and verdicts drop it outright."""
    def compute():
        # The backoff is read HERE: a unit it holds is not claimable, so counting it
        # as pending would misreport the workspace.
        cooling = scheduler_mod.cooling_off(c.store, state["cfg"])
        # What the CONNECTED fleet offers, or None when nobody has asked yet. None
        # and empty differ (see `fleet.knows_anyone`): empty would mark every unit
        # unrunnable on a fresh boot.
        offered = (fleet_mod.fleet.capabilities(c.store)
                   if fleet_mod.fleet.knows_anyone(c.store) else None)
        out = _planner(c.store).status(cooling, offered=offered)
        out["engines"] = fleet_mod.fleet.engines(c.store)
        return out

    return _corpus(c, "admin_work", compute, ttl=15.0)


@router.post("/api/{workspace}/admin/retry")
def admin_retry(c: Workspace = Depends(resolve)) -> dict:
    """Release everything the backoff is holding, now.

    Not "un-fail": the backoff never gives up, this skips the wait. The units go
    through `redo_queue`, which every worker pops BEFORE consulting the backoff.
    Deliberately manual: only a human knows something changed that the machine
    cannot see (credentials, a cookie file, disk, a source that came back).
    """
    cooling = scheduler_mod.cooling_off(c.store, state["cfg"])
    held = scheduler_mod.Scheduler(c.store).held(cooling)
    units = [scheduler_mod.Work(h["stage"], h["content_id"], "retry: asked for")
             for h in held]
    workers_mod.redo_queue.add(c.slug, units)
    c.cache.pop("admin_work", None)
    return {"released": len(units),
            "stages": sorted({h["stage"] for h in held})}


class _Escalate(BaseModel):
    content_id: int


@router.post("/api/{workspace}/admin/escalate")
def admin_escalate(body: _Escalate, c: Workspace = Depends(resolve)) -> dict:
    """Run everything outstanding for ONE content next.

    Through `redo_queue`, not a second ordering mechanism: every worker pops it
    before consulting the backoff and dispatch peeks it before planning. Changes
    the order, never the possibility: unmet dependencies still block.
    """
    cooling = scheduler_mod.cooling_off(c.store, state["cfg"])
    plan = scheduler_mod.Scheduler(c.store).status(cooling, limit=100000)
    mine = [r for r in plan["by_content"]
            if r["content_id"] == body.content_id]
    if not mine:
        raise HTTPException(
            404, f"content {body.content_id} has no outstanding work in this "
                 f"workspace")
    units = [scheduler_mod.Work(step["stage"], body.content_id,
                                "escalated: asked for")
             for step in mine[0]["steps"]]
    workers_mod.redo_queue.add(c.slug, units)
    c.cache.pop("admin_work", None)
    return {"content_id": body.content_id,
            "external_id": mine[0].get("external_id"),
            "escalated": len(units),
            "stages": sorted({u.stage for u in units})}


class _Hold(BaseModel):
    stage: str
    hold: bool


@router.post("/api/{workspace}/admin/hold")
def admin_hold(body: _Hold, c: Workspace = Depends(resolve)) -> dict:
    """Put one stage on hold, or lift it.

    A person saying "not now" about one step, distinct from the backoff (a failed
    unit) and the settle window (an inflow still landing). Recorded on the
    workspace so it survives a restart and honoured by every planner; the stage's
    rules are untouched.
    """
    if body.stage not in scheduler_mod.LEDGER_SCOPE or body.stage == "label":
        raise HTTPException(422, f"unknown stage: {body.stage}")
    holds = dict(c.store.workspace_metadata().get("holds") or {})
    if body.hold:
        from datetime import datetime, timezone
        holds[body.stage] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    else:
        holds.pop(body.stage, None)
    c.store.set_workspace_metadata({"holds": holds or None})
    c.cache.pop("admin_work", None)
    c.cache.pop("admin_calibration", None)
    return {"stage": body.stage, "held": body.hold, "holds": sorted(holds)}


class _KeepVideo(BaseModel):
    keep: bool


@router.post("/api/{workspace}/admin/keep-video")
def admin_keep_video(body: _KeepVideo, c: Workspace = Depends(resolve)) -> dict:
    """A workspace whose desk plays its own recordings keeps their video. One
    switch for both halves: `keep_video` makes acquisition refetch any video
    compacted to audio, and a hold on `retain` stops it discarding the picture
    again. Lifting it lifts both."""
    from datetime import datetime, timezone
    holds = dict(c.store.workspace_metadata().get("holds") or {})
    if body.keep:
        holds.setdefault("retain", datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"))
    else:
        holds.pop("retain", None)
    c.store.set_workspace_metadata({"keep_video": True if body.keep else None,
                                    "holds": holds or None})
    c.cache.pop("admin_work", None)
    return {"keep_video": body.keep, "holds": sorted(holds)}


@router.post("/api/{workspace}/admin/release-paid")
def admin_release_paid(c: Workspace = Depends(resolve)) -> dict:
    """Lift the hold on every paid stage at once.

    The way back from an account stop: an analyzer answering 402 (balance empty)
    or 429 (daily cap) holds every stage in `scheduler.PAID_STAGES`, and nothing
    paid moves until a person says so here. -> the stages released and the holds
    left.
    """
    holds = dict(c.store.workspace_metadata().get("holds") or {})
    released = sorted(s for s in scheduler_mod.PAID_STAGES if s in holds)
    for stage in released:
        holds.pop(stage, None)
    c.store.set_workspace_metadata({"holds": holds or None})
    c.cache.pop("admin_work", None)
    c.cache.pop("admin_calibration", None)
    return {"released": released, "holds": sorted(holds)}


@router.post("/api/{workspace}/admin/apply-labels")
def admin_apply_labels(c: Workspace = Depends(resolve),
                       scoped: bool = False) -> dict:
    """Teach the archive what has been labelled, now.

    Starts the PRINTS and nothing else; every later step follows by staleness:

        build_prints -> attribute -> settle_by_vote, entity_stats
        build_faceprints -> identify_faces -> link_identities

    Queueing the whole chain here would be a second copy of `after`, free to
    disagree with the scheduler. Not `cluster`: a label only names, it never
    regroups.
    """
    started, queued = [], 0
    for stage in ("build_prints", "build_faceprints"):
        units = scheduler_mod.Scheduler(c.store).redo(stage)
        if not units:
            continue
        workers_mod.redo_queue.add(c.slug, units)
        started.append(stage)
        queued += len(units)
    # `scoped`: re-attribute only the contents a label touched since the prints
    # were built. Queued behind the prints, which the worker pops in order, so the
    # prints exist before attribution reads them.
    scope: list[int] = []
    if scoped:
        built = max((fin for cid, st, fin in c.store.completed_runs()
                     if cid is None and st == "build_prints" and fin), default=None)
        scope = c.store.contents_labelled_since("voice", built)
        if scope:
            units = [u for u in scheduler_mod.Scheduler(c.store).redo("attribute")
                     if u.content_id in set(scope)]
            workers_mod.redo_queue.add(c.slug, units)
            started.append("attribute")
            queued += len(units)
    c.cache.pop("admin_work", None)
    c.cache.pop("admin_calibration", None)
    return {"started": started, "queued": queued, "scoped_to": len(scope) if scoped else None,
            # What the operator will watch happen, named here rather than guessed at by
            # the page.
            "then": ["attribute", "identify_faces", "vote_clusters", "settle_by_vote",
                     "entity_stats", "link_identities"]}


@router.post("/api/{workspace}/admin/redo")
def admin_redo(body: _Redo, c: Workspace = Depends(resolve)) -> dict:
    """Re-run one stage, ignoring staleness: the deliberate way to apply changed
    rules. Queued in memory: an operator command, not durable state.

    `content_ids` narrows it, which matters most for stages that COST MONEY."""
    try:
        units = scheduler_mod.Scheduler(c.store).redo(body.stage)
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    if body.content_ids is not None:
        wanted = set(body.content_ids)
        # Validated, not merely filtered: an id this workspace does not hold would
        # otherwise queue nothing and read as "done".
        units = [u for u in units if u.content_id in wanted]
        missing = sorted(wanted - {u.content_id for u in units})
        if missing:
            raise HTTPException(
                422, f"not this workspace's content, or not a per-content "
                     f"stage: {missing[:10]}")
    if body.limit:
        units = units[:body.limit]
    workers_mod.redo_queue.add(c.slug, units)
    return {"stage": body.stage, "queued": len(units),
            "content_ids": sorted({u.content_id for u in units
                                   if u.content_id is not None})[:20]}


def _lease_s() -> float:
    return float(state["cfg"].section("scheduler").get("lease_s", 900))


def _attribute_times(store) -> dict:
    """{(content_id, 'attribute'): finished_at}: what a rebuild's snapshot was
    taken against, so the stamp afterwards can tell what moved."""
    return {(cid, stage): when for cid, stage, when in store.completed_runs()
            if stage == "attribute"}


_reindex_lock = threading.Lock()


@router.post("/api/{workspace}/admin/reindex", status_code=202)
def admin_reindex(c: Workspace = Depends(resolve)) -> dict:
    """Rebuild the whole search index from the store, in the background.

    rebuild() rather than per-content upserts, because a rebuild also drops
    documents whose content no longer exists.
    """
    if not _reindex_lock.acquire(blocking=False):
        raise HTTPException(409, "a reindex is already running")

    def work():
        queue = StoreQueue(c.store)
        try:
            # What attribution had produced when the read STARTED: a content
            # re-attributed during the rebuild is not in the snapshot, so it is left stale
            # rather than stamped `index`-current.
            before = _attribute_times(c.store)
            n = c.search.rebuild(c.store.segments_for_index())
            after = _attribute_times(c.store)
            moved = 0
            # Through the QUEUE: a content the host worker is indexing now is skipped
            # rather than collided with (`idx_run_claim` is unique).
            for cid in c.store.all_content_ids():
                if after.get((cid, "attribute")) != before.get((cid, "attribute")):
                    moved += 1
                    continue                # re-attributed mid-rebuild
                rid = queue.claim("index", cid, _lease_s())
                if rid is not None:
                    queue.finish(rid, "done")
            note = f", {moved} left stale (re-attributed mid-rebuild)" if moved else ""
            state.setdefault("log", print)(f"[reindex] {n:,} documents{note}")
        except Exception as exc:  # noqa: BLE001 -- surfaced via logs
            state.setdefault("log", print)(f"[reindex] FAILED: {exc}")
        finally:
            # this thread opened its own connections; nothing else reclaims them
            c.store.release()
            _reindex_lock.release()

    threading.Thread(target=work, name="reindex", daemon=True).start()
    return {"status": "rebuilding"}
