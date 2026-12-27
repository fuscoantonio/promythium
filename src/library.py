"""A client's view of its media: one state each, and what has run on one."""
from __future__ import annotations

from . import models
from . import scheduler as scheduler_mod
from .scheduler import BY_CAPABILITY, ENGINE, Scheduler, expand, viable

ENGINE_STAGES = {w.stage for w in ENGINE}
#: Requests read to tell what is pending: the newest, which is where pending work is.
REQUESTS_READ = 200


def _ledger(store):
    """((content, stage) -> newest finish, {(content, stage) failing lately})."""
    done: dict[tuple[int, str], str] = {}
    for cid, stage, finished in store.completed_runs():
        if cid is not None and finished and finished > done.get((cid, stage), ""):
            done[(cid, stage)] = finished
    failing = {(cid, stage) for cid, stage, _n, _at in store.failed_runs() if cid is not None}
    return done, failing


def _pending(store, done, failing) -> dict[int, set[str]]:
    """content -> the capabilities a request still waits on for it."""
    types = store.content_types()
    out: dict[int, set[str]] = {}
    for row in store.list_requests(limit=REQUESTS_READ):
        req = store.get_request(row["id"])
        if not req:
            continue
        for cap in expand(req["capabilities"]):
            stage = BY_CAPABILITY[cap].stage
            for cid in req.get("content_ids") or []:
                if not viable(cap, types.get(cid)) or (cid, stage) in failing:
                    continue
                if not Scheduler._satisfied_for(req, done.get((cid, stage), ""), cap):
                    out.setdefault(cid, set()).add(cap)
    return out


def kind(content) -> str:
    if content.type == "image":
        return "image"
    held = models.carries(content.type) or ()
    if models.VIDEO in held and not scheduler_mod.audio_only(content.media_key):
        return "video"
    if models.AUDIO in held:
        return "audio"
    if models.PAGES in held:
        return "pages"
    return "text" if models.TEXT in held else "video"


def _row(content, done, failing, pending) -> dict:
    ran = {s for (cid, s) in done if cid == content.id and s in ENGINE_STAGES}
    failed = sorted(w.capability for w in ENGINE if (content.id, w.stage) in failing
                    and w.stage not in ran)
    if pending.get(content.id):
        state = "processing"
    elif ran:
        state = "processed"
    elif failed:
        state = "failed"
    else:
        state = "unprocessed"
    return {"id": content.id, "external_id": content.external_id, "title": content.title,
            "extent": content.extent, "kind": kind(content),
            "origin": "link" if content.uri else "upload", "uri": content.uri,
            "collection_id": content.collection_id, "state": state, "failed": failed,
            "cover": cover(content)}


def cover(content) -> str | None:
    """The picture its source gave it (`metadata.thumbnail`), when that is a
    web address; None for an upload, which has only its own frames."""
    md = content.metadata if isinstance(content.metadata, dict) else {}
    url = md.get("thumbnail")
    return url if isinstance(url, str) and url.startswith("https://") else None


#: How many media a collection's cover shows.
COVER = 4


def collections(store) -> dict:
    """{collections, unfiled}: each collection with its media count and the
    newest few for a cover."""
    held = store.content_collections()
    members: dict[int, list[int]] = {}
    for cid, coll in held.items():
        if coll is not None:
            members.setdefault(coll, []).append(cid)
    out = []
    for c in store.list_collections():
        ids = sorted(members.get(c.id, []), reverse=True)
        newest = [x for x in (store.get_content(i) for i in ids[:COVER]) if x is not None]
        out.append({"id": c.id, "title": c.title, "kind": c.kind, "count": len(ids),
                    "cover": [{"external_id": x.external_id, "kind": kind(x),
                               "origin": "link" if x.uri else "upload", "cover": cover(x)}
                              for x in newest]})
    return {"collections": out, "unfiled": sum(1 for v in held.values() if v is None)}


def media(store, sources, offset: int = 0, limit: int = 100, collection: int | None = None,
          unfiled: bool = False) -> dict:
    """{count, links, media}: links not read yet or unreadable, then the media,
    newest first; `collection` or `unfiled` narrows the media, never the links."""
    ids = sorted(store.all_content_ids(), reverse=True)
    if collection is not None or unfiled:
        held = store.content_collections()
        want = None if unfiled else collection
        ids = [i for i in ids if i in held and held[i] == want]
    done, failing = _ledger(store)
    pending = _pending(store, done, failing)
    from .adapters.sources import external_id_for
    rows = [_row(c, done, failing, pending)
            for c in (store.get_content(i) for i in ids[offset:offset + limit]) if c is not None]
    links = []
    for s in store.list_sources():
        if s.get("kind") != "work":
            continue
        ext = external_id_for(sources, s["uri"])
        if ext and store.find_content_by_external_id(ext) is not None:
            continue
        if s.get("last_drained_at") and not s.get("last_error"):
            continue                    # read: it is a media now, listed below
        links.append({"source_id": s["id"], "uri": s["uri"], "external_id": ext,
                      "state": "failed" if s.get("last_error") else "reading",
                      "error": s.get("last_error")})
    return {"count": len(ids), "links": links, "media": rows}


def processing(store, content) -> dict[str, str]:
    """Every capability's state for one media: done, pending, failed, not_viable
    or never."""
    done, failing = _ledger(store)
    pending = _pending(store, done, failing).get(content.id, set())
    out = {}
    for w in ENGINE:
        if not viable(w.capability, content.type):
            out[w.capability] = "not_viable"
        elif (content.id, w.stage) in done:
            out[w.capability] = "done"
        elif (content.id, w.stage) in failing:
            out[w.capability] = "failed"
        elif w.capability in pending:
            out[w.capability] = "pending"
        else:
            out[w.capability] = "never"
    return out
