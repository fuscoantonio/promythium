"""The public read surface: read-only over a workspace, open by design.

Its own module so the read side can be split out by moving a file. It serves
no HTML: a client renders the pages and calls this.
"""
from pathlib import Path
from urllib.parse import quote
import json
from concurrent.futures import ThreadPoolExecutor
import re
import threading
import time
import math
from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Optional

import asyncio

import anyio.to_thread
from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse

from . import gallery as gallery_mod
from . import rollup as rollup_mod
from . import media as media_mod
from . import library as library_mod
from . import locator as locator_mod
from . import retrieve as retrieve_mod
from . import thread as thread_mod
from . import rollup as rollup_mod
from . import moment as moment_mod
from . import moment_traits as traits_mod
from . import storage as storage_mod
from . import frames as frames_mod
from . import logs
from . import scheduler as scheduler_mod
from . import span as span_mod
from . import semantic
from .models import AUDIO, carries
from . import serving as serving_mod
from .stages import content_summaries as summaries_mod
from .stages import section_activities as activities_mod
from .stages.readings import published
from promythium_engine import QueryImageRefused
from . import lore as lore_mod
from .serving import (Workspace, _corpus, is_operator, is_private, read_gate,
                      resolve, security_headers, state)

# `read_gate` on the router, so no read added later can forget a private workspace
router = APIRouter(dependencies=[Depends(security_headers), Depends(read_gate)])


def _media_cache(c: "Workspace") -> str:
    """The frame and crop answers are Responses the routes build themselves,
    which a router dependency's headers never reach, so they set their own:
    cacheable for a public workspace, no cache for a private one."""
    return "private, no-store" if is_private(c.slug) else "public, max-age=86400"


def _lead() -> float:
    """Time-based media only: a segment opens mid-word, and a player seeks to
    the keyframe at or after t, so landing on start_pos clips the first syllables."""
    return float(state["cfg"].section("search").get("lead_in_s", 2.0))


def _act(*, uri, external_id, locator_type, position, ref):
    return locator_mod.action(uri=uri, external_id=external_id,
                              locator_type=locator_type, position=position,
                              ref=ref, lead=_lead())


def _dedup(docs: list[dict], window_s: float) -> list[dict]:
    """One card per moment: the top raw hits are routinely the same bit a few
    seconds apart."""
    seen, out = set(), []
    for d in docs:
        key = (d.get("content_id"), int(float(d.get("start_pos") or 0) // window_s))
        if key in seen:
            continue
        seen.add(key)
        out.append(d)
    return out


class Hidden:
    """What this reader may not see: entitled (e.g. members-only) content.

    The console browses through the same listings, so the admin token sees
    everything and `ids` is empty. Two sets because database listings carry
    the content id and search hits carry the external id. The layer that
    matters most is elsewhere: entitled content is never written to the search
    indexes (`stages/index*`).
    """

    __slots__ = ("ids", "external_ids", "on")

    def __init__(self, c: "Workspace", operator: bool):
        self.on = not operator
        rows = c.store.entitled_content() if self.on else []
        self.ids = {r["id"] for r in rows}
        self.external_ids = {r["external_id"] for r in rows if r["external_id"]}

    def __bool__(self) -> bool:
        return bool(self.ids)

    def has(self, external_id: "str | None") -> bool:
        return external_id in self.external_ids

    def keep(self, rows, key: str = "external_id"):
        """`rows` without the ones this reader may not see. Rows that carry no
        id at all are kept: an aggregate is not a content."""
        if not self.external_ids:
            return list(rows)
        return [r for r in rows
                if not (isinstance(r, dict) and r.get(key) in self.external_ids)]


def hidden(c: "Workspace" = Depends(resolve),
           operator: bool = Depends(is_operator)) -> Hidden:
    """FastAPI dependency: one read of the entitled rows per request."""
    return Hidden(c, operator)


def _phase(surface: str, **timing) -> None:
    """One debug line per ranked request with where its time went."""
    logs.emit(f"[{surface}] " + " ".join(
        f"{k}={v:.0f}" if isinstance(v, float) else f"{k}={v}"
        for k, v in timing.items()), level="debug", component="public")


def _coverage(c: "Workspace", evidence: str) -> dict:
    """How much of the workspace a surface can actually see, so a gap reads
    as the pass not having reached content rather than the feature failing."""
    inv = _corpus(c, "inventory", c.store.inventory)
    # `content_count` counts what has speech: a coverage denominator, not the
    # catalogue, and unaffected by who is asking.
    return {"content": inv["covered"].get(evidence, 0),
            "of": _corpus(c, "corpus_stats",
                          c.store.corpus_stats)["content_count"]}


@router.get("/api/{workspace}/stats")
def stats(c: Workspace = Depends(resolve),
          hide: Hidden = Depends(hidden)) -> dict:
    store = c.store
    # `catalogued` and the browse page's `catalogue()` must be asked the same
    # question, audience included.
    st = _corpus(c, "corpus_stats:public" if hide.on else "corpus_stats",
                 lambda: store.corpus_stats(hide_entitled=hide.on))
    inv = _corpus(c, "inventory", store.inventory)
    lt = (max(inv["locators"], key=inv["locators"].get)
          if inv["locators"] else "seconds")
    attributed = (st["attributed"] / st["segments"]) if st["segments"] else 0.0
    # `None` rather than 0 where there are no face tracks at all: "not
    # applicable" is not "0%".
    tracks = st.get("tracks") or 0
    tracks_named = st.get("tracks_named") or 0
    named_faces = round(100 * tracks_named / tracks) if tracks else None
    # Hours as well as counted ratios: the honest headline is a share of time,
    # which a caller divides for itself.
    hours = lambda s: round((s or 0) / 3600, 1)          # noqa: E731
    return {"content_count": st["content_count"], "catalogued": st["catalogued"],
            "segments": st["segments"], "entities": inv["entities"],
            "extent": locator_mod.total_extent(st["runtime_s"], lt),
            "attributed": st["attributed"],
            "attributed_pct": round(100 * attributed),
            "tracks": tracks, "tracks_named": tracks_named,
            "faces_named_pct": named_faces,
            "spoken_hours": hours(st.get("spoken_s")),
            "spoken_named_hours": hours(st.get("spoken_named_s")),
            "seen_hours": hours(st.get("seen_s")),
            "seen_named_hours": hours(st.get("seen_named_s"))}


@router.get("/api/{workspace}/speakers")
def speakers(c: Workspace = Depends(resolve)) -> list[dict]:
    """Gallery members only, most-present first: the names the corpus can
    actually attribute, so the only honest filter chips."""
    # through `_corpus`: the gallery stats are a whole-corpus rollup
    return _corpus(c, "speaker_chips", lambda: _speaker_chips(c))


def _speaker_chips(c: Workspace) -> list[dict]:
    store = c.store
    names = store.entity_names()
    cfg = state["cfg"].section("gallery")
    out = [{"name": names.get(r["entity_id"]),
            "hours": round(r["extent"] / 3600, 1),
            "content_count": r["appearances"]}
           for r in store.entity_gallery_stats("voice")
           if gallery_mod.qualifies(r, cfg) and names.get(r["entity_id"])]
    return sorted(out, key=lambda e: -e["hours"])



def _segment_docs(store, hits) -> list[dict]:
    """Hits -> the stored segments they name, in the hits' order."""
    by_id = {d["observation_id"]: d
             for d in store.segments_by_id(h.observation_id for h in hits)}
    out = []
    for h in hits:
        doc = by_id.get(h.observation_id)
        if doc:
            out.append({**doc, "score": h.score})
    return out

# How deep a results list pages: offset + limit stays inside the 1,000 hits
# Meilisearch returns by default.
PAGE_DEPTH = 900


@router.get("/api/{workspace}/search")
def search(c: Workspace = Depends(resolve),
           q: str = Query(min_length=2),
           mode: str = Query("similar", pattern="^(similar|words|exact)$"),
           speaker: list[str] = Query(default=[]),
           year_from: Optional[int] = None,
           year_to: Optional[int] = None,
           limit: int = Query(10, ge=1, le=50),
           offset: int = Query(0, ge=0, le=PAGE_DEPTH)) -> dict:
    store, cfg = c.store, state["cfg"]
    # `speaker` repeats: `?speaker=Alex&speaker=Sam` keeps a line said by
    # either.
    filters = {"speaker": _speakers(speaker), "year_from": year_from,
               "year_to": year_to}
    t0 = time.perf_counter()

    # over-fetch, because dedup collapses near-duplicate hits; a later page
    # walks the same stream from the top, one past its end so `more` is known
    want = (offset + limit + 1) * 4
    report: dict = {}
    if mode == "similar":
        try:
            docs = semantic.search(store, state["engine"], cfg, q,
                                   limit=want, filters=filters,
                                   cache=c.vectors, report=report)
        except semantic.EncoderMismatch as exc:
            raise HTTPException(status_code=503, detail=str(exc))
    elif mode == "exact":
        # Not through the relevance engine: `exact` means a literal substring,
        # which the tokenizer does not answer correctly. The store answers it
        # off its trigram index.
        hits = store.phrase_hits(q, limit=want, filters=filters, surface="speech")
        docs = _segment_docs(store, hits)
    else:
        hits = c.search.query(q, filters, limit=want, mode=mode)
        docs = _segment_docs(store, hits)

    t_ranked = time.perf_counter()
    results = []
    contents: dict[str, object] = {}       # hits cluster on a few contents
    skipped, more = 0, False
    for doc in _dedup(docs, cfg.section("search").get("dedup_window_s", 45)):
        seconds = float(doc.get("start_pos") or 0)
        eid = doc["external_id"]
        if eid not in contents:
            contents[eid] = store.find_content_by_external_id(eid)
        if contents[eid] is None:
            continue
        if len(results) >= limit:
            more = True
            break
        # an earlier page's moment: counted, not resolved, since resolving is
        # this endpoint's cost
        if skipped < offset:
            skipped += 1
            continue
        m = moment_mod.resolve(store, eid, seconds, content=contents[eid])
        if not m:
            continue
        results.append({**_moment_card(m), "ref": m["ref"],
                        "score": round(float(doc.get("score") or 0), 4)})
    # the fetch itself was cut at `want`: past it there may be more
    more = more or len(docs) >= want
    out = {"query": q, "mode": mode, "count": len(results), "results": results,
           "offset": offset, "more": more}
    # a filtered `similar` that hit its candidate cap before filling the page:
    # the archive may hold more
    if report.get("capped"):
        out["partial"] = True
    _phase("search", mode=mode, hits=len(results), ranked_ms=(t_ranked - t0) * 1000,
           ms=(time.perf_counter() - t0) * 1000, walked=report.get("walked"))
    if mode != "similar":
        # the keyword index carries segment ids; re-attribution replaces them,
        # so a hit can resolve to nothing and look like an absent phrase
        behind = scheduler_mod.Scheduler(store).index_lag()
        if behind:
            out["indexing"] = behind
    return out


def _speakers(names: list[str]) -> list[str] | None:
    """Repeated `speaker` params -> the distinct names asked for, or None.

    None rather than [], because filter readers test `filters.get("speaker")`
    for truth and an empty list must mean "nobody asked"."""
    # None and a bare string arrive from in-process callers; the wire sends a list
    if not names:
        return None
    if isinstance(names, str):
        names = [names]
    seen: list[str] = []
    for n in names:
        n = (n or "").strip()
        if n and n not in seen:
            seen.append(n)
    return seen or None


def _moment_card(m: dict) -> dict:
    """The one card shape for search, a permalink and a person page, so the
    medium is resolved here once."""
    lt = m["locator_type"]
    act = _act(uri=m["uri"], external_id=m["external_id"], locator_type=lt,
               position=m["seconds"], ref=m["ref"])
    return {
        "ref": m["ref"], "title": m["content_title"],
        "date": m["published_at"], "chapter": m["chapter"],
        "external_id": m["external_id"], "content_type": m["content_type"],
        "locator_type": lt, "position": act["position"], "action": act,
        "said_by": locator_mod.spec(lt)["said_by"],
        "lines": [{"t": ln["start_pos"],
                   "at": locator_mod.format_position(ln["start_pos"], lt),
                   "who": ln["speaker"],
                   "who_verified": ln.get("speaker_verified"),
                   "text": ln["text"],
                   "anchor": ln["anchor"],
                   "action": _act(uri=m["uri"], external_id=m["external_id"],
                                  locator_type=lt, position=ln["start_pos"],
                                  ref=moment_mod.ref(m["external_id"],
                                                     ln["start_pos"]))}
                  for ln in m["lines"]],
    }


@router.get("/api/{workspace}/content")
def content_list(c: Workspace = Depends(resolve),
                 hide: Hidden = Depends(hidden), q: Optional[str] = None,
                 limit: int = Query(48, ge=1, le=120),
                 offset: int = Query(0, ge=0),
                 sort: str = Query("recent"),
                 looked: Optional[bool] = None,
                 shape: str = Query("cards", pattern="^(cards|ids)$")) -> dict:
    """Browsable contents. What a reader is shown comes from
    `locator.nouns(content_type)`; the URL stays medium-agnostic.

    `looked` filters on whether a vision pass has stored face observations.
    `shape=ids` answers with every matching id and no page cap, so "select all
    N matching" means N."""
    if shape == "ids":
        ids = c.store.content_ids_matching(q, looked=looked,
                                           hide_entitled=hide.on)
        return {"count": len(ids), "ids": ids}
    rows = c.store.list_content(q, limit=limit, offset=offset, sort=sort,
                                looked=looked, hide_entitled=hide.on)
    for r in rows:
        r["duration_h"] = round((r["duration"] or 0) / 3600, 1)
    # `count` is the whole result set, `shown` this page.
    return {"count": c.store.count_content(q, looked=looked,
                                           hide_entitled=hide.on),
            "shown": len(rows),
            "offset": offset, "sort": sort,
            "sorts": list(c.store.SORTS), "content": rows}


@router.get("/api/{workspace}/catalogue")
def catalogue(c: Workspace = Depends(resolve),
              hide: Hidden = Depends(hidden)) -> dict:
    """Every content, light: when, how long, and whether it is searchable yet.
    One query, held five minutes, warmed."""
    # one cache key per audience, or the website would get the operator's copy
    rows = _corpus(c, "catalogue:public" if hide.on else "catalogue",
                   lambda: c.store.catalogue(hide_entitled=hide.on), ttl=300.0)
    return {"count": len(rows), "content": rows}


def _content_or_404(c: "Workspace", external_id: str,
                    hide: "Hidden | None" = None):
    content = c.store.find_content_by_external_id(external_id)
    if content is None or content.excluded_at:      # banned reads as absent
        raise HTTPException(status_code=404,
                            detail=f"no such content: {external_id}")
    # 404, not 403, with the same sentence a missing id gets: a distinguishable
    # refusal would tell a stranger the content exists.
    if hide is not None and hide.has(content.external_id):
        raise HTTPException(status_code=404,
                            detail=f"no such content: {external_id}")
    return content


#: slug -> (expires_at, payload). Who is heard in every content is a slow
#: aggregate, so it is recomputed at most every `public.heard_ttl_s`.
_HEARD: dict[str, tuple[float, dict]] = {}
_HEARD_LOCK = threading.Lock()


@router.get("/api/{workspace}/catalogue/heard")
def catalogue_heard(c: Workspace = Depends(resolve),
                    hide: Hidden = Depends(hidden)) -> dict:
    """{heard: {external_id: [names, most heard first]}, seen, floor_s,
    settled_only}: who is heard and seen in each content under the public
    gates, memoised per workspace and audience."""
    ttl = float(state["cfg"].section("public").get("heard_ttl_s", 600))
    now = time.monotonic()
    # Keyed by audience as well as workspace, or one audience's copy would be
    # served to the other.
    slot = f"{c.slug}:public" if hide.on else c.slug
    got = _HEARD.get(slot)
    if got and got[0] > now:
        return got[1]
    with _HEARD_LOCK:
        got = _HEARD.get(slot)
        if got and got[0] > now:
            return got[1]
        settled_only, floor = _public_gates()

        def visible(by_content: dict) -> dict:
            return {e: v for e, v in by_content.items() if not hide.has(e)}

        payload = {"heard": visible(c.store.heard_by_content(settled_only, floor)),
                   "seen": visible(c.store.seen_by_content(settled_only, floor)),
                   "floor_s": floor, "settled_only": settled_only,
                   "computed_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        _HEARD[slot] = (time.monotonic() + ttl, payload)
        return payload


def _activity_labels(store, content_id: int) -> tuple[dict[int, list[str]], set[str]]:
    """reading id -> its labels, and the labels the public may see (the ones
    search offers, under the current version). One rule for every surface."""
    shown = set(activities_mod.offered(state["cfg"]))
    if not shown:
        return {}, shown
    version = activities_mod.settings(state["cfg"])["version"]
    return activities_mod.current(store, content_id, version), shown


def _labels_of(labelled: dict, shown: set, reading_id) -> list[str]:
    """One reading's labels as the public sees them: stored under the current
    version and offered, sorted."""
    return sorted(set(labelled.get(int(reading_id), ())) & shown)


def _talk(spans, names: dict, floor_s: float) -> dict[str, float]:
    """name -> seconds heard, from `entity_spans` rows, the names under the
    floor dropped. One rule for the episode page and the recap."""
    talk: dict[str, float] = {}
    # entity_spans yields (start, end, entity_id, confidence) tuples, not names
    for start, end, entity_id, _conf in spans:
        who = names.get(entity_id)
        if who:
            talk[who] = talk.get(who, 0.0) + (end - start)
    return {who: secs for who, secs in talk.items() if secs >= floor_s}


def _cast(talk: dict[str, float]) -> list[dict]:
    """{name, minutes}, most heard first: the shape `speakers` is served in."""
    return [{"name": n, "minutes": round(t / 60, 1)}
            for n, t in sorted(talk.items(), key=lambda kv: -kv[1])]


def _activity_spans(readings, divisions, labelled: dict, shown: set) -> list[dict]:
    """What happens where, for the episode bar every card draws: published
    readings that carry an offered label, as spans."""
    what = []
    for r in published(readings, divisions):
        got = _labels_of(labelled, shown, r["id"])
        if got:
            what.append({"start": float(r["start_pos"]), "end": float(r["end_pos"]),
                         "activities": got})
    return what


@router.get("/api/{workspace}/content/{external_id}")
def content_detail(external_id: str, c: Workspace = Depends(resolve),
                   hide: Hidden = Depends(hidden)) -> dict:
    store = c.store
    content = _content_or_404(c, external_id, hide)
    lt = content.extent_unit or "seconds"
    # each chapter gets a positioned action into the source
    chapters = [{**ch, "at": locator_mod.format_position(ch["start_pos"], lt),
                 "action": _act(uri=content.uri, external_id=external_id,
                                locator_type=lt, position=ch["start_pos"],
                                ref=moment_mod.ref(external_id,
                                                   ch["start_pos"]))}
                for ch in store.chapters_for(content.id)]
    names = store.entity_names()
    settled_only, floor_s = _public_gates()
    face = store.screen_presence(content.id)
    talk = _talk(store.entity_spans(content.id, settled_only=settled_only),
                 names, floor_s)
    # The same floor as the lanes. Applied here, not in `screen_presence`,
    # which also answers for the console.
    seen_people = [p for p in face["people"] if p["seconds"] >= floor_s]
    labelled, shown = _activity_labels(store, content.id)
    what = (_activity_spans(store.readings_for(content.id), store.divisions_for(content.id),
                            labelled, shown) if labelled else [])
    return {
        # the numeric id too: a processing request names content by id
        "id": content.id,
        "external_id": external_id, "title": content.title,
        "published_at": content.published_at,
        "extent": content.extent,
        "extent_shown": locator_mod.format_position(content.extent or 0, lt),
        "extent_label": locator_mod.spec(lt)["extent"],
        "action": _act(uri=content.uri, external_id=external_id,
                       locator_type=lt, position=0.0,
                       ref=moment_mod.ref(external_id, 0.0)),
        "content_type": content.type, "locator_type": lt,
        # how far apart stored keyframes are, so a client asks once per frame
        "frame_interval_s": float(state["cfg"].section("frames").get("interval_s", 5)),
        "cover": library_mod.cover(content),
        # a document's {count, sizes} once its pages are pictured, and its
        # {length, model, ocr_pages} once its text is read (#42)
        "pages": (content.metadata or {}).get("pages"),
        "document": (content.metadata or {}).get("document"),
        "link_at": locator_mod.link_pattern(content.uri, external_id) if lt == "seconds" else None,
        "nouns": locator_mod.nouns(content.type),
        "chapters": chapters,
        "activities": what,
        "speakers": _cast(talk),
        "appears": {"analysed": face["analysed"],
                    "people": [{"name": p["name"],
                                "minutes": round(p["seconds"] / 60, 1),
                                "confirmed": p["confirmed"]}
                               for p in seen_people]},
    }


@router.get("/api/{workspace}/content/{external_id}/pages/{page}")
def content_page(external_id: str, page: int, c: Workspace = Depends(resolve),
                 hide: Hidden = Depends(hidden)):
    """The picture of one page of a document, numbered from 1 (#42)."""
    content = _content_or_404(c, external_id, hide)
    count = int(((content.metadata or {}).get("pages") or {}).get("count") or 0)
    if not 1 <= page <= count:
        raise HTTPException(status_code=404, detail=f"no page {page} in this content")
    where = media_mod.image_url(state["cfg"], media_mod.page_key(c.slug, content.external_id, page),
                                is_private(c.slug))
    if where:
        return RedirectResponse(where, status_code=302, headers={"Cache-Control": _media_cache(c)})
    path = (Path(state["cfg"].section("pages").get("dir", "data/pages")) / c.slug
            / content.external_id / f"{page:06d}.jpg")
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"no picture of page {page}")
    return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": _media_cache(c)})


@router.get("/api/{workspace}/content/{external_id}/text")
def content_text(external_id: str, page: int | None = Query(None, ge=1),
                 c: Workspace = Depends(resolve), hide: Hidden = Depends(hidden)) -> dict:
    """A document's passages, each with its offsets into the whole text and,
    for a PDF, its page and one box per line as fractions of the page (#42).
    `page` narrows to one page. `pages` gives each page's range of the text,
    derived from its passages; a page with none is an empty range."""
    from .stages.documents import PASSAGE
    content = _content_or_404(c, external_id, hide)
    meta = content.metadata or {}
    if not meta.get("document"):
        raise HTTPException(status_code=404, detail="this content's text has not been read")
    rows = [o for o, _vec, _who in c.store.observations_for(content.id, modality="text",
                                                             with_embedding=False)
            if o.evidence_type == PASSAGE]
    passages = [{"id": o.id, "start": int(o.start_pos), "end": int(o.end_pos),
                 "page": (o.locator or {}).get("page"),
                 "boxes": (o.locator or {}).get("boxes") or [], "text": o.text}
                for o in sorted(rows, key=lambda o: o.start_pos)]
    count = int((meta.get("pages") or {}).get("count") or 0) or max(
        (p["page"] or 0 for p in passages), default=0)
    by_page: dict[int, list] = {}
    for p in passages:
        by_page.setdefault(p["page"], []).append(p)
    pages, at = [], 0
    for n in range(1, count + 1):
        mine = by_page.get(n, [])
        start = mine[0]["start"] if mine else at
        at = mine[-1]["end"] if mine else at
        pages.append({"n": n, "start": start, "end": at})
    if page is not None:
        passages = by_page.get(page, [])
    return {"external_id": external_id, **meta["document"], "pages": pages,
            "passages": passages}


@router.get("/api/{workspace}/content/{external_id}/lore")
def content_lore(external_id: str, c: Workspace = Depends(resolve),
                 hide: Hidden = Depends(hidden)) -> dict:
    """The published lore nodes that point into this content, authored ones
    first, each with the moments a reader wrote inside it."""
    content = _content_or_404(c, external_id, hide)
    return _corpus(c, f"lore:of:{external_id}",
                   lambda: lore_mod.of_content(c.store, content, lead=_lead()), ttl=600.0)


@router.get("/api/{workspace}/content/{external_id}/transcript")
def transcript(external_id: str, c: Workspace = Depends(resolve),
               hide: Hidden = Depends(hidden),
               start: float = Query(0.0, ge=0),
               window: float = Query(600.0, gt=0, le=3600)) -> dict:
    """A window of the content, never the whole thing: the public surface
    stays excerpt-only by construction."""
    content = _content_or_404(c, external_id, hide)
    lt = content.extent_unit or "seconds"
    lines = c.store.segments_in_range(content.id, start, start + window)
    return {"external_id": external_id, "start": start, "window": window,
            "lines": [{"t": ln["start_pos"], "who": ln["speaker"],
                       "who_verified": ln.get("speaker_verified"),
                       "at": locator_mod.format_position(ln["start_pos"], lt),
                       "text": ln["text"],
                       "action": _act(uri=content.uri, external_id=external_id,
                                      locator_type=lt, position=ln["start_pos"],
                                      ref=moment_mod.ref(external_id,
                                                         ln["start_pos"]))}
                      for ln in lines]}


@router.get("/api/{workspace}/content/{external_id}/find")
def find_in_content(external_id: str, c: Workspace = Depends(resolve),
                    hide: Hidden = Depends(hidden),
                    q: str = Query(min_length=2),
                    limit: int = Query(500, ge=1, le=2000)) -> dict:
    """Every line inside one content that says the phrase, in time order.

    Matched the same way as search (whole word, case-insensitive). Returns
    only matching lines, never the transcript, so it cannot walk the content.
    """
    content = _content_or_404(c, external_id, hide)
    lt = content.extent_unit or "seconds"
    rows = c.store.find_in_content(content.id, q, limit=limit)
    return {"external_id": external_id, "query": q, "count": len(rows),
            "hits": [{"t": r["start_pos"],
                      "at": locator_mod.format_position(r["start_pos"], lt),
                      "who": r["speaker"], "text": r["text"],
                      "ref": moment_mod.ref(external_id, r["start_pos"]),
                      "action": _act(uri=content.uri, external_id=external_id,
                                     locator_type=lt, position=r["start_pos"],
                                     ref=moment_mod.ref(external_id, r["start_pos"]))}
                     for r in rows]}


def _public_gates() -> tuple[bool, float]:
    """(settled_only, floor_s): what the public surface may assert. Read here
    rather than per route, so no route can print an unsure name as fact.
    """
    cfg = state["cfg"].section("public")
    return (bool(cfg.get("heard_needs_settling", True)),
            float(cfg.get("min_presence_s", 0.0)))


def _bookends(c: "Workspace", entity_id: int) -> dict:
    """First and last per channel, through the same gate the episode page
    uses so the two surfaces agree. Held briefly."""
    settled_only, floor_s = _public_gates()
    if not hasattr(c.store, "bookends"):
        return {}
    return _corpus(c, f"bookends:{int(entity_id)}",
                   lambda: c.store.bookends(entity_id, floor_s=floor_s,
                                            settled_only=settled_only),
                   ttl=300.0)


def _presence(c: "Workspace", content_id: int, names=None) -> "span_mod.Presence":
    """Everything anchored in one content (speaker assertions, face runs,
    on-screen lines), held for five minutes and shared by every request.
    """
    settled_only, floor_s = _public_gates()
    return _corpus(c, f"presence:{int(content_id)}",
                   lambda: span_mod.Presence(c.store, content_id, names=names,
                                             settled_only=settled_only,
                                             floor_s=floor_s),
                   ttl=300.0)


@router.get("/api/{workspace}/content/{external_id}/sections")
def content_sections(external_id: str, c: Workspace = Depends(resolve),
                     hide: Hidden = Depends(hidden)) -> dict:
    """Every stretch of one content, in order: its span, its chapter, the
    account of what happened in it, and who was heard and seen in it.
    Navigation, not search: complete by construction.
    """
    store = c.store
    content = _content_or_404(c, external_id, hide)
    lt = content.extent_unit or "seconds"
    present = _presence(c, content.id, store.entity_names())
    # A division and its reading meet by exact span: the outline is the
    # divisions, each carrying the reading of its span when one exists.
    readings = {(round(float(r["start_pos"]), 3), round(float(r["end_pos"]), 3)): r
                for r in store.readings_for(content.id)}
    # labels by the rule search uses, so the outline and a search result agree
    labelled, shown = _activity_labels(store, content.id)
    out = []
    for s in store.divisions_for(content.id):
        start, end = float(s["start_pos"]), float(s["end_pos"])
        who = present.context(start, end)
        ref = moment_mod.ref(external_id, start)
        reading = readings.get((round(start, 3), round(end, 3)))
        out.append({
            "ref": ref, "section_title": s.get("title"), "origin": s["origin"],
            "start": start, "end": end,
            "from": locator_mod.format_position(start, lt),
            "until": locator_mod.format_position(end, lt),
            "chapter": present.chapter(start),
            "reading": (reading or {}).get("reading"),
            "activities": _labels_of(labelled, shown, reading["id"]) if reading else [],
            "heard": who["heard"], "seen": who["seen"],
            "action": _act(uri=content.uri, external_id=external_id,
                           locator_type=lt, position=start, ref=ref),
        })
    return {"external_id": external_id, "count": len(out), "sections": out}


#: How long a recording link lasts: long enough to watch a long video
#: through, short enough that a copied link soon stops working.
RECORDING_TTL_S = 6 * 3600
_VIDEO_TYPES = {".mp4": "video/mp4", ".m4v": "video/mp4", ".webm": "video/webm",
                ".mov": "video/quicktime"}


def _sound_alone(content, store) -> bool:
    """Typed as sound, or stored as sound and never had a picture: retention
    keeps only the audio of a video once its frames are cut, and that is still
    a video."""
    if carries(content.type) == (AUDIO,):
        return True
    return scheduler_mod.audio_only(content.media_key or content.media_path) and not store.has_evidence(content.id, "keyframe")


def _playable(c: Workspace, external_id: str, hide) -> tuple:
    """The content and the type its stored media plays as, or 404. Private
    workspaces only: a public workspace answers as if the route did not exist,
    so public recordings are never handed out. A video kept only as its audio
    is not served: its picture is gone, and a client plays it from its source
    instead. Sound alone is served as sound (#40)."""
    if not is_private(c.slug):
        raise HTTPException(status_code=404, detail="Not Found")
    content = _content_or_404(c, external_id, hide)
    where = content.media_key or content.media_path or ""
    suffix = Path(where).suffix.lower()
    if scheduler_mod.audio_only(where):
        kind = media_mod.AUDIO_TYPES.get(suffix) if _sound_alone(content, c.store) else None
    else:
        kind = _VIDEO_TYPES.get(suffix) if where else None
    if not kind:
        raise HTTPException(status_code=404,
                            detail=f"no stored media for this content: {external_id}")
    return content, kind


@router.get("/api/{workspace}/content/{external_id}/recording")
def recording(external_id: str, c: Workspace = Depends(resolve),
              hide: Hidden = Depends(hidden)) -> dict:
    """Where a client's own player reads a content's stored media: a short-lived
    signed link or, where the file is on this disk, a path here that takes the
    same token as this route."""
    content, kind = _playable(c, external_id, hide)
    url = (storage_mod.signed_url(content.media_key, expires_s=RECORDING_TTL_S, content_type=kind)
           if content.media_key else None)
    if not url and content.media_path and Path(content.media_path).is_file():
        url = f"/api/{c.slug}/content/{quote(external_id, safe='')}/recording/file"
    if not url:
        raise HTTPException(status_code=404,
                            detail=f"no stored media for this content: {external_id}")
    return {"external_id": external_id, "url": url, "expires_in": RECORDING_TTL_S,
            "content_type": kind}


@router.get("/api/{workspace}/content/{external_id}/recording/file")
def recording_file(external_id: str, c: Workspace = Depends(resolve),
                   hide: Hidden = Depends(hidden)) -> FileResponse:
    """The stored media itself, from this disk, with ranges for a player's seeking."""
    content, kind = _playable(c, external_id, hide)
    if not (content.media_path and Path(content.media_path).is_file()):
        raise HTTPException(status_code=404,
                            detail=f"no stored media for this content: {external_id}")
    return FileResponse(content.media_path, media_type=kind,
                        headers={"Cache-Control": "private, no-store"})


@router.get("/api/{workspace}/traits")
def traits(c: Workspace = Depends(resolve)) -> dict:
    """The trait list this workspace held before traits moved to the client
    (#33): read once by a client importing it, written by nothing, and removed
    with `workspace.metadata.traits` once imported."""
    return {"traits": list(c.store.workspace_metadata().get("traits") or [])}


@router.get("/api/{workspace}/content/{external_id}/findings")
@router.get("/api/{workspace}/content/{external_id}/moment_traits")
def moment_traits(external_id: str, c: Workspace = Depends(resolve),
                  hide: Hidden = Depends(hidden)) -> dict:
    """The moments of one content judged to carry a trait: wildest first, each
    with its span, heat, why and verbatim quote. `status` is `not_asked` until
    the content has been judged at all."""
    content = _content_or_404(c, external_id, hide)
    rows = [row[0] for row in c.store.observations_for(
        content.id, modality=traits_mod.MODALITY, with_embedding=False)]
    return _moments_of(content, external_id, rows, c.store)


def _moments_of(content, external_id: str, rows, store=None) -> dict:
    """A document's findings are its quotes in their passages, in reading order
    (#47, #49); a video's are stretches, merged and capped by time."""
    if content.extent_unit == "char_offset":
        from . import document_traits as doc_traits_mod
        from .stages.document_traits import passages_of
        passages = passages_of(store, content) if store is not None else None
        return doc_traits_mod.public(external_id, rows, moment_mod.ref, passages)
    return traits_mod.public(external_id, rows, content.extent, moment_mod.ref)


#: Contents one counts call answers for: a page of a library, not the archive.
MOMENT_COUNTS_MAX = 200


@router.get("/api/{workspace}/moment_traits/counts")
def moment_trait_counts(ids: str = Query(..., max_length=MOMENT_COUNTS_MAX * 65),
                        c: Workspace = Depends(resolve),
                        hide: Hidden = Depends(hidden)) -> dict:
    """How many moments of each trait each named content has, counted from what
    `content/{id}/moment_traits` serves: one call for a page of media rather
    than one each. `ids` is comma-separated; a content that is absent, banned
    or members-only is left out, as its own read would 404."""
    wanted = list(dict.fromkeys(i for i in ids.split(",") if i))
    if len(wanted) > MOMENT_COUNTS_MAX:
        raise HTTPException(status_code=422,
                            detail=f"at most {MOMENT_COUNTS_MAX} ids at once")
    out = {}
    for external_id in wanted:
        content = c.store.find_content_by_external_id(external_id)
        if content is None or content.excluded_at or hide.has(external_id):
            continue
        rows = [row[0] for row in c.store.observations_for(
            content.id, modality=traits_mod.MODALITY, with_embedding=False)]
        got = _moments_of(content, external_id, rows)
        counts: dict[str, int] = {}
        for m in got["moments"]:
            counts[m["trait"]] = counts.get(m["trait"], 0) + 1
        out[external_id] = {"status": got["status"], "traits": got["traits"], "counts": counts}
    return {"media": out}


@router.get("/api/{workspace}/content/{external_id}/summary")
def content_summary(external_id: str, c: Workspace = Depends(resolve),
                  hide: Hidden = Depends(hidden)) -> dict:
    """The summary of one content: a line that says what it is, and the
    points a viewer would want, each at the second it happened.

    {external_id, version, line, points: [{text, t, ref}]}. 404 when the
    content has no summary, or when it is banned or members-only."""
    content = _content_or_404(c, external_id, hide)
    summary = summaries_mod.public_summary(c.store, content)
    if summary is None:
        raise HTTPException(status_code=404,
                            detail=f"no summary for this content: {external_id}")
    return {"external_id": external_id, **summary}


#: The widest range a read over dates answers, in days counted inclusively:
#: a page, not a dump of the archive.
RANGE_MAX_DAYS = 62

#: The most names a recap's episode carries in its cast, most heard first.
RECAP_CAST = 8


def _date_range(lo: str, hi: str) -> tuple[str, str, str]:
    """(from, to, the day after to) for an inclusive range of dates, or a 422
    saying what is wrong with it. The third is the exclusive bound, so a row
    stamped with a time of day on the last day is still inside."""
    days = []
    for name, raw in (("from", lo), ("to", hi)):
        try:
            if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", raw or ""):
                raise ValueError(raw)
            days.append(date.fromisoformat(raw))
        except ValueError:
            raise HTTPException(status_code=422,
                                detail=f"`{name}` must be a date written YYYY-MM-DD, not {raw!r}")
    a, b = days
    if a > b:
        raise HTTPException(status_code=422, detail=f"`from` ({a}) is after `to` ({b})")
    span = (b - a).days + 1
    if span > RANGE_MAX_DAYS:
        raise HTTPException(status_code=422,
                            detail=f"a range covers at most {RANGE_MAX_DAYS} days, "
                                   f"and {a} to {b} is {span}")
    return a.isoformat(), b.isoformat(), (b + timedelta(days=1)).isoformat()


@router.get("/api/{workspace}/summaries")
def summaries(c: Workspace = Depends(resolve), hide: Hidden = Depends(hidden),
              from_: str = Query(..., alias="from"), to: str = Query(...)) -> dict:
    """Every content published in [from, to], oldest first, each with its
    summary, for the Recap tab.

    {from, to, count, members_only, content: [{external_id, title,
    published_at, duration, extent, extent_unit, summary, cast, activities}]}.
    `summary` is null when the content has none, else {version, line, points:
    [{text, t, ref, activities, heard}]}: each point with the offered labels of
    the reading it cites and who was heard in its span, by the outline's rules.
    `cast` is the top of the episode page's `speakers`; `activities` is the
    detail's band.

    Dates are YYYY-MM-DD and both ends count; a range over `RANGE_MAX_DAYS`
    days, or backwards, is a 422. Banned content does not exist; members-only
    content is not listed but is counted in `members_only`."""
    lo, hi, end = _date_range(from_, to)
    key = f"summaries:{lo}:{hi}" + (":public" if hide.on else "")
    return _corpus(c, key, lambda: _summaries(c, lo, hi, end, hide.on), ttl=600.0)


def _summaries(c: "Workspace", lo: str, hi: str, end: str, public: bool) -> dict:
    store = c.store
    rows = store.content_published_between(lo, end)
    held = [r for r in rows if public and r.get("entitlement")]
    rows = [r for r in rows if not (public and r.get("entitlement"))]
    names = store.entity_names()
    settled_only, floor_s = _public_gates()
    # one read of every attributed turn in the range, not one per content
    spans = store.entity_spans_for([r["id"] for r in rows], settled_only=settled_only)
    out = []
    for r in rows:
        cid = int(r["id"])
        readings, divisions = store.readings_for(cid), store.divisions_for(cid)
        labelled, shown = _activity_labels(store, cid)
        mine = spans.get(cid, [])
        summary = summaries_mod.public_summary(
            store, SimpleNamespace(id=cid, external_id=r["external_id"]), reading_ids=True)
        if summary is not None:
            heard = span_mod.heard_rows(mine, names, floor_s)
            by_id = {int(x["id"]): x for x in readings}
            for point in summary["points"]:
                rid = point.pop("reading_id", None)
                reading = by_id.get(int(rid)) if isinstance(rid, int) else None
                point["activities"] = _labels_of(labelled, shown, rid) if reading else []
                point["heard"] = (span_mod.merge_names(heard, float(reading["start_pos"]),
                                                       float(reading["end_pos"]))
                                  if reading else [])
        out.append({
            "external_id": r["external_id"], "title": r["title"],
            "published_at": r["published_at"], "duration": r["duration"],
            "extent": r["extent"], "extent_unit": r["extent_unit"] or "seconds",
            "summary": summary,
            "cast": _cast(_talk(mine, names, floor_s))[:RECAP_CAST],
            "activities": (_activity_spans(readings, divisions, labelled, shown)
                           if labelled else []),
        })
    return {"from": lo, "to": hi, "count": len(out), "members_only": len(held),
            "content": out}


@router.get("/api/{workspace}/content/{external_id}/presence")
def content_presence(external_id: str, c: Workspace = Depends(resolve),
                     hide: Hidden = Depends(hidden),
                     gap: float = Query(5.0, ge=0.0, le=600.0),
                     limit: int = Query(12, ge=1, le=50)) -> dict:
    """Who was heard and who was on camera in one content, as lanes.

    Per person: total seconds, and spans with runs closer than `gap` seconds
    merged. Heard comes from attributed segments, seen from face observations
    asserted `present`. Most time first, `limit` people per lane group.
    """
    store = c.store
    content = _content_or_404(c, external_id, hide)
    present = _presence(c, content.id, store.entity_names())
    return {"external_id": external_id, "extent": content.extent,
            "heard": span_mod.lanes(present.heard, gap)[:limit],
            "seen": span_mod.lanes(present.seen, gap)[:limit]}


@router.get("/api/{workspace}/people")
def people(c: Workspace = Depends(resolve)) -> list[dict]:
    """Everyone the corpus knows, heard and seen. Cached as a whole-corpus
    rollup."""
    return _corpus(c, "people", lambda: _people(c))


def _people(c: "Workspace") -> list[dict]:
    store = c.store
    names = store.entity_names()
    cfg = state["cfg"].section("gallery")
    seen = {r["entity_id"]: r for r in store.entity_gallery_stats("face")}
    heard = {r["entity_id"]: r for r in store.entity_gallery_stats("voice")}
    # the one crop that represents each person, off the rollup, so a list of
    # people and a page about one of them draw the same face
    shots = store.entity_media_all(rollup_mod.PORTRAIT)
    out = []
    # both modalities: a person who is only ever seen still gets a row
    for eid in sorted(set(heard) | set(seen)):
        name = names.get(eid)
        if not name:
            continue
        r = heard.get(eid) or {"entity_id": eid, "appearances": 0, "extent": 0.0,
                               "gallery_override": None}
        face = seen.get(eid) or {}
        if not r["appearances"] and not face.get("appearances"):
            continue
        mine = _shot_urls(c, shots.get(eid, [])[:1])
        out.append({"name": name, "content_count": r["appearances"],
                    "face": mine[0] if mine else None,
                    "hours": round(r["extent"] / 3600, 1),
                    # stated, not inferred from a zero: "never heard" is a
                    # different claim from "0 h heard"
                    "heard": bool(r["appearances"]),
                    "seen_content_count": face.get("appearances") or 0,
                    "seen_hours": round((face.get("extent") or 0) / 3600, 1),
                    # a regular in either modality is a regular
                    "in_gallery": (gallery_mod.qualifies(r, cfg)
                                   or bool(face and gallery_mod.qualifies(face, cfg)))})
    return sorted(out, key=lambda e: (-e["hours"], -e["seen_hours"], e["name"]))


def _shot_urls(c: "Workspace", shots: list[dict]) -> list[str]:
    # a portrait row without a track has no crop to show
    private = is_private(c.slug)
    return [media_mod.crop_url(state["cfg"], c.slug, s["external_id"], s["track"], s["key"], private)
            for s in shots if s.get("track") is not None]


def _face_crops(c: "Workspace", name: str, limit: int = 4) -> list[str]:
    """Crops that represent this person, best first, or nothing."""
    # By name, off the rollup the entity_stats stage writes (entity_media of
    # kind portrait). Not through a cluster number: `cluster_faces` renumbers
    # clusters on each run.
    return _corpus(c, f"face_shots:{name.lower()}",
                   lambda: _shot_urls(c, c.store.entity_media(name, rollup_mod.PORTRAIT)),
                   ttl=900.0)[:limit]


#: How many of the most-heard people the warmer keeps ready.
PERSON_WARM = 12


@router.get("/api/{workspace}/person/{name}")
def person(name: str, c: Workspace = Depends(resolve),
           hide: Hidden = Depends(hidden),
           limit: int = Query(12, ge=1, le=50)) -> dict:
    """A person as the archive knows them. Held for an hour per (name, limit,
    audience) and warmed for the most-heard people: the profile is several
    aggregates over every assertion the person has."""
    store = c.store
    by_name = {v.lower(): k for k, v in store.entity_names().items()}
    entity_id = by_name.get(name.lower())
    if entity_id is None:
        raise HTTPException(status_code=404, detail=f"nobody named {name}")
    # held an hour, so the key carries the audience
    key = f"person:{entity_id}:{int(limit)}" + (":public" if hide.on else "")
    return _corpus(c, key,
                   lambda: _person_payload(c, entity_id, limit, hide), ttl=3600.0)


def _person_payload(c: "Workspace", entity_id: int, limit: int,
                    hide: "Hidden") -> dict:
    store = c.store
    name = store.entity_names()[entity_id]
    moments = []
    # asked for more than `limit` and trimmed after, so hiding entitled content
    # shortens nothing the reader can see
    for m in hide.keep(store.entity_moments(entity_id, limit=limit * 3))[:limit]:
        content = store.find_content_by_external_id(m["external_id"])
        lt = (content.extent_unit if content else None) or "seconds"
        ref = moment_mod.ref(m["external_id"], m["start_pos"])
        moments.append({
            "ref": ref, "text": m["text"], "title": m["content_title"],
            "date": (m["published_at"] or "")[:10],
            "external_id": m["external_id"],
            "at": locator_mod.format_position(m["start_pos"], lt),
            "action": _act(uri=content.uri if content else None,
                           external_id=m["external_id"], locator_type=lt,
                           position=m["start_pos"], ref=ref),
            "extent": round(m["end_pos"] - m["start_pos"], 1)})
    profile = store.entity_profile(entity_id)

    def _appearance(a: dict | None) -> dict | None:
        """Then-and-now with a positioned action. The action is built at read
        time, never stored in the rollup: it renders the content row as it is
        now (a re-upload changes the uri).
        """
        if not a:
            return None
        content = store.find_content_by_external_id(a["external_id"])
        lt = (content.extent_unit if content else None) or "seconds"
        ref = moment_mod.ref(a["external_id"], a["at"])
        return {**a, "ref": ref,
                "action": _act(uri=content.uri if content else None,
                               external_id=a["external_id"], locator_type=lt,
                               position=a["at"], ref=ref)}
    # `presence` is keyed by modality and its extents by the content's own
    # unit; hours and "seen"/"heard" are a renderer's choices.
    return {"name": store.entity_names()[entity_id],
            "content_count": profile["content_count"],
            # then and now: the first and last content, and where in each the
            # person is first anchored
            "first_appearance": _appearance(profile.get("first_appearance")),
            "last_appearance": _appearance(profile.get("last_appearance")),
            # ...per channel, and gated by the same floor as the episode page,
            # so "the first time X speaks" reads the speech channel, not a
            # one-second face mis-hit.
            "bookends": {m: {k: _appearance(v) for k, v in sides.items()}
                         for m, sides in _bookends(c, entity_id).items()},
            "alongside": profile["alongside"],
            "presence": store.presence(entity_id),
            "faces": _face_crops(c, name),
            "by_year": profile["by_year"],
            # what happened in their stretches is `/person/{name}/sections`
            "moments": moments}


#: How many stretches a person's `sections` answers with by default.
SECTIONS_LIMIT = 12


@router.get("/api/{workspace}/person/{name}/sections")
def person_sections(name: str, c: Workspace = Depends(resolve),
                    hide: Hidden = Depends(hidden),
                    limit: int = Query(SECTIONS_LIMIT, ge=1, le=50)) -> dict:
    """The stretches this entity is most part of, by how much of each is theirs.

    Separate from the person payload because it is the expensive half, so the
    cheap facts render first. Held for an hour per (entity, limit, audience)
    and warmed by the same job.
    """
    store = c.store
    by_name = {v.lower(): k for k, v in store.entity_names().items()}
    entity_id = by_name.get(name.lower())
    if entity_id is None:
        raise HTTPException(status_code=404, detail=f"nobody named {name}")
    key = f"person-sections:{entity_id}:{int(limit)}" + (":public" if hide.on else "")
    return _corpus(c, key,
                   lambda: {"sections": _person_sections(c, entity_id, limit, hide)},
                   ttl=3600.0)


def _person_sections(c: "Workspace", entity_id: int, limit: int,
                     hide: "Hidden") -> list[dict]:
    """The ranked stretches, decorated the way every other stretch here is.
    Asked for more than `limit` and trimmed after, so hiding entitled content
    shortens nothing the reader can see.
    """
    return [{
        "ref": moment_mod.ref(r["external_id"], r["start_pos"]),
        "title": r.get("content_title"),
        "section_title": r.get("title"),
        "external_id": r["external_id"],
        "date": (r.get("published_at") or "")[:10],
        "at": locator_mod.format_position(
            r["start_pos"], r.get("extent_unit") or "seconds"),
        "until": locator_mod.format_position(
            r["end_pos"], r.get("extent_unit") or "seconds"),
        # the span as numbers and a positioned action, as every other stretch carries
        "start": float(r["start_pos"]), "end": float(r["end_pos"]),
        "action": _act(uri=r.get("uri"), external_id=r["external_id"],
                       locator_type=r.get("extent_unit") or "seconds",
                       position=r["start_pos"],
                       ref=moment_mod.ref(r["external_id"], r["start_pos"])),
        "share": round(float(r.get("share") or 0), 3),
        "reading": r.get("reading"),
    } for r in hide.keep(
        c.store.entity_readings(entity_id, limit=limit * 3))[:limit]]


@router.get("/api/{workspace}/onscreen")
def onscreen(c: Workspace = Depends(resolve), q: str = Query(min_length=2),
             mode: str = Query("words", pattern="^(words|exact)$"),
             year_from: Optional[int] = None,
             year_to: Optional[int] = None,
             limit: int = Query(20, ge=1, le=50),
             offset: int = Query(0, ge=0, le=PAGE_DEPTH)) -> dict:
    """Text that appeared on screen, from the OCR pass: a different question
    from what was said."""
    store = c.store
    t0 = time.perf_counter()
    # the rows are (external_id, title, position, text, chapter, date)
    rows = [(h.fields.get("external_id"), h.content_title, float(h.start_pos),
             h.text, h.fields.get("chapter"), h.published_at)
            for h in c.onscreen_search.query(
                q, {"year_from": year_from, "year_to": year_to},
                limit=offset + limit + 1, mode=mode)]
    # nothing is filtered after the index answers, so a page is a slice of its
    # order, and the one row past it says whether there is more
    more = len(rows) > offset + limit
    rows = rows[offset:offset + limit]
    # no fallback scan while the index is behind: the page says "catching up"
    behind = scheduler_mod.Scheduler(store).onscreen_index_lag()
    contents: dict[str, object] = {}
    out = []
    for e, t, pos, txt, chapter, date in rows:
        if e not in contents:
            contents[e] = store.find_content_by_external_id(e)
        content = contents[e]
        lt = (content.extent_unit if content else None) or "seconds"
        ref = moment_mod.ref(e, pos)
        out.append({"external_id": e, "title": t, "ref": ref,
                    "at": locator_mod.format_position(pos, lt),
                    "text": " ".join((txt or "").split())[:220],
                    # the same two facts a moment and a stretch carry
                    "chapter": chapter,
                    "date": date or (content.published_at if content else None),
                    "action": _act(uri=content.uri if content else None,
                                   external_id=e, locator_type=lt,
                                   position=pos, ref=ref)})
    _phase("onscreen", mode=mode, hits=len(out), behind=behind,
           ms=(time.perf_counter() - t0) * 1000)
    res = {"query": q, "mode": mode, "count": len(out), "results": out,
           "offset": offset, "more": more, "coverage": _coverage(c, "ocr")}
    if behind:
        res["indexing"] = behind
    return res


@router.get("/api/{workspace}/moment/{ref}")
def moment(ref: str, c: Workspace = Depends(resolve)) -> dict:
    """Permalink target. `<external_id>@<seconds>` is the stable address."""
    try:
        external_id, seconds = moment_mod.parse(ref)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    m = moment_mod.resolve(c.store, external_id, seconds,
                           before=45.0, after=90.0)
    if not m:
        raise HTTPException(status_code=404, detail=f"no such moment: {ref}")
    return {**_moment_card(m), "clip": m["clip"]}


# Not /stats: FastAPI matches the first route registered, and that is the corpus
# summary above.
@router.get("/api/{workspace}/stats/query")
def stats_query(metric: str = "term", by: str = "year", where: str = "",
                shape: str = "", limit: int = 20, split: str = "",
                series: int = 0,
                c: Workspace = Depends(resolve)) -> dict:
    """Answer one stat spec. Query parameters rather than a body so every built
    stat is a shareable URL. Cached per workspace by the spec itself.
    """
    from . import stats as stats_mod

    # The condition tree travels as JSON in one parameter, so a built stat
    # stays a link.
    conditions = None
    if where.strip():
        # Bounded before it is parsed: validation runs after `json.loads`,
        # and this endpoint is public.
        if len(where) > stats_mod.MAX_WHERE:
            raise HTTPException(
                422, f"`where` is longer than {stats_mod.MAX_WHERE} characters")
        try:
            conditions = json.loads(where)
        except ValueError:
            raise HTTPException(422, "`where` is not valid JSON")
    spec = {"metric": metric, "by": by, "conditions": conditions,
            "shape": shape, "limit": limit, "split": split,
            "series": series or None}
    try:
        spec = stats_mod.validate(spec)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    key = "stat:" + "|".join(f"{k}={spec[k]}" for k in sorted(spec))
    # `share` divides by the corpus's total uses of each word, identical for
    # every slice, so it is cached once and handed in, lazily: a single
    # speaker's share does not need it.
    base = ((lambda: _corpus(c, "word_frequencies", c.store.word_frequencies, ttl=3600.0))
            if spec["metric"] == "share" else None)
    # a corpus rollup, slow over the whole archive, so it keeps for the hour
    return _corpus(c, key, lambda: stats_mod.run(c.store, spec, baseline=base,
                                                 cfg=state.get("cfg")),
                   ttl=3600.0)


@router.get("/api/{workspace}/stats/vocabulary")
def stats_vocabulary(c: Workspace = Depends(resolve)) -> dict:
    """What can be asked for. The UI builds its controls from this, so a
    metric added server-side appears without a UI change."""
    from . import stats as stats_mod

    return stats_mod.vocabulary()


@router.get("/api/{workspace}/manifest")
def manifest(c: Workspace = Depends(resolve),
             hide: Hidden = Depends(hidden)) -> dict:
    """What this deployment can actually show. The client builds its navigation
    from this, so a workspace of comics does not get a podcast's UI, and a
    section with no data behind it never appears. Not /capabilities: that is
    the engine's word on the wire."""
    store = c.store
    inv = _corpus(c, "inventory", store.inventory)
    # `hide` is passed explicitly: called as a plain function, nothing injects
    # its dependencies and the default is the `Depends(...)` marker itself.
    st = stats(c, hide)
    types = inv["types"]
    primary = max(types, key=types.get) if types else None
    nouns = locator_mod.nouns(primary)
    # A count rides the tab only where it names a browsable thing; matches in
    # the millions read as noise.
    sections = [{"id": "search", "label": "Speech"}]
    # The readings tab, gated on there being readings like every tab on its evidence.
    _read = inv["covered"].get("reading", 0)
    if _read:
        sections.append({"id": "happened", "label": "What happened",
                         "count": _read})
    if types:
        sections.append({"id": "browse", "label": nouns["section"],
                         "count": sum(types.values())})
    if inv["entities"]:
        sections.append({"id": "people", "label": "People",
                         "count": inv["entities"]})
    if inv["evidence"].get("ocr"):
        # "on screen" would equally describe a face; this reads text
        sections.append({"id": "onscreen", "label": "Screen text"})
    if inv["evidence"].get("keyframe"):
        sections.append({"id": "scenes", "label": "Scenes"})
    sections.append({"id": "stats", "label": "Stats"})
    app = state["cfg"].app
    # what the workspace is called comes from its row; how pages look rides
    # the environment
    row = state["root"].get_workspace(store.workspace_slug) or {}
    # Whole-corpus coverage per derivation: a page of the listing cannot say
    # whether the workspace is finished.
    total = st["content_count"] or 0
    coverage = {kind: {"content": n, "of": total}
                for kind, n in inv["covered"].items()}
    return {
        "app": {"name": app.name, "tagline": app.tagline,
                "theme": app.theme},
        "workspace": {"slug": store.workspace_slug,
                      "name": row.get("name") or store.workspace_slug,
                      "description": row.get("description") or ""},
        "nouns": nouns, "types": types, "stats": st, "sections": sections, "coverage": coverage,
        "locators": {k: v for k, v in locator_mod.LOCATORS.items()
                     if k in inv["locators"]} or locator_mod.LOCATORS,
        "primary_locator": (max(inv["locators"], key=inv["locators"].get)
                            if inv["locators"] else "seconds"),
        "modes": [
            {"id": "similar", "label": "similar"},
            {"id": "words", "label": "words"},
            {"id": "exact", "label": "exact"},
        ],
    }


@router.get("/api/{workspace}/sections")
def sections(c: Workspace = Depends(resolve), q: str = Query(min_length=2),
             mode: str = Query("words", pattern="^(similar|words|exact)$"),
             speaker: list[str] = Query(default=[]),
             via: str = Query("heard", pattern="^(heard|seen|either)$"),
             activity: list[str] = Query(default=[]),
             year_from: Optional[int] = None,
             year_to: Optional[int] = None,
             limit: int = Query(10, ge=1, le=50),
             offset: int = Query(0, ge=0, le=PAGE_DEPTH)) -> dict:
    """Stretches of a content, ranked by what happened in them.

    Returns a span and an account of it rather than a cueable moment, and is
    explicitly asked for, never a silent upgrade of `/search`. Same three modes
    as `/search`, `words` by default: a bi-encoder does not match a name
    literally, and a name is what a fan most often has; `similar` serves a
    query that describes a bit instead of naming it.
    """
    store, cfg = c.store, state["cfg"]
    want = semantic.serving_name(cfg)
    # the same keys `/search` takes
    speaker = _speakers(speaker)
    # `via` says which channel the names must hold: heard, on camera, or either.
    # `activity`: any of the labels asked for, from those search offers. Others
    # are refused rather than ignored, which would match every stretch.
    activity = list(dict.fromkeys(t.strip() for t in activity if t.strip()))
    if activity:
        allowed = activities_mod.offered(cfg)
        refused = [t for t in activity if t not in allowed]
        if refused:
            raise HTTPException(422, f"not a label search offers: {', '.join(refused)}. "
                                     f"Offered: {', '.join(allowed) or 'none'}")
    filters = {"speaker": speaker, "via": via, "year_from": year_from, "year_to": year_to,
               "activities": activity}
    t0 = time.perf_counter()
    if mode == "similar":
        try:
            # over-fetch when filtering: the vector space knows nothing about
            # people or labels, so filters apply to what it returns
            hits = semantic.search_readings(store, state["engine"], cfg, q,
                                            limit=(offset + limit + 1) * (3 if speaker or activity else 1),
                                            cache=c.readings)
        except semantic.EncoderMismatch as exc:
            raise HTTPException(status_code=503, detail=str(exc))
        # the same document a word hit carries, fetched in one round trip, so
        # no hit has to read its content to say who was there
        t_ranked = time.perf_counter()
        docs = c.readings_search.documents(h["id"] for h in hits)
        hits = [{**h, "_fields": docs.get(h["id"])} for h in hits]
    else:
        found = c.readings_search.query(q, filters, limit=offset + limit + 1, mode=mode)
        by_id = {s["id"]: s for s in
                 store.readings_by_id(h.observation_id for h in found)}
        # in the index's order (the store answers in none); the indexed
        # document already says who was heard and seen
        hits = [{**by_id[h.observation_id], "score": h.score, "_fields": h.fields}
                for h in found if h.observation_id in by_id]
    out = []
    # read once for the whole page, not per hit
    _names = store.entity_names()
        # A later page walks the same ranked list from the top. Without post
        # filtering an earlier page's hit is skipped before any per-hit work;
        # with it, only once it is known to pass.
    post_filtered = mode == "similar" and bool(speaker or activity or year_from or year_to)
    skipped, more = 0, False
    for h in hits:
        if len(out) >= limit:
            more = True
            break
        if not post_filtered and skipped < offset:
            skipped += 1
            continue
        cid = h["content_id"]
        lt = h.get("extent_unit") or "seconds"
        # Where in the section to press play, from the transcript: for a vector
        # hit the span's segments are ranked against the query, for a word hit
        # it is the first line carrying the words.
        spot = None
        if mode == "similar":
            try:
                spot = semantic.locate_in_section(store, c.vectors, h,
                                                  h["_query"], want)
            except semantic.EncoderMismatch:
                spot = None             # the section is findable either way
        else:
            spot = span_mod.first_match(
                store.segments_in_range(h["content_id"], float(h["start_pos"]),
                                        float(h["end_pos"])), q, mode)
        seconds = spot["seconds"] if spot else h["start_pos"]
        # Who was in the room, heard and seen separately: from the indexed
        # document when it carries it, else from the content. The `at` of an
        # indexed name is the span's start, since the index keeps names, not
        # moments.
        f = h.get("_fields") or {}
        start = float(h["start_pos"])
        if "heard" in f and "seen" in f:
            who = {"heard": [{"name": n, "at": start} for n in f["heard"]],
                   "seen": [{"name": n, "at": start} for n in f["seen"]],
                   "on_screen": [{"at": start, "text": t}
                                 for t in (f.get("on_screen") or [])]}
        else:
            who = _presence(c, cid, _names).context(start, float(h["end_pos"]))
        if speaker and mode == "similar":
            present = set()
            if via in ("heard", "either"):
                present |= {p["name"] for p in who["heard"]}
            if via in ("seen", "either"):
                present |= {p["name"] for p in who["seen"]}
            if not set(speaker) & present:
                continue
        # the vector space knows nothing about dates either
        if mode == "similar" and (year_from or year_to):
            when = str(h.get("published_at") or "")[:4]
            if not when.isdigit() or (year_from and int(when) < year_from) \
                    or (year_to and int(when) > year_to):
                continue
        # ...nor labels: they are read off the indexed document
        if mode == "similar" and activity and not set(activity) & set(f.get("activities") or ()):
            continue
        if post_filtered and skipped < offset:
            skipped += 1
            continue
        ref = moment_mod.ref(h["external_id"], seconds)
        out.append({
            "title": h.get("content_title"), "external_id": h["external_id"],
            # the same two facts a moment carries
            "date": h.get("published_at"),
            # from the document or unknown, never from the content, which
            # would cost a Presence build per hit
            "chapter": f.get("chapter"),
            "section_title": h.get("title"), "ref": ref,
            "at": locator_mod.format_position(seconds, lt),
            "section_from": locator_mod.format_position(h["start_pos"], lt),
            "section_until": locator_mod.format_position(h["end_pos"], lt),
            # the span as numbers too: a formatted position cannot be parsed
            # back without the locator's grammar
            "section_start": float(h["start_pos"]),
            "section_end": float(h["end_pos"]),
            "quote": (spot or {}).get("text"),
            # who said the quoted line
            "quote_who": (spot or {}).get("who"),
            "quote_who_verified": (spot or {}).get("who_verified"),
            "reading": h.get("reading"),
            # what happens in it, as the index holds it
            "activities": list(f.get("activities") or []),
            **who,
            "score": round(float(h.get("score") or 0), 4),
            "action": _act(uri=h.get("uri"), external_id=h["external_id"],
                           locator_type=lt, position=seconds, ref=ref),
        })
    res = {"query": q, "mode": mode, "count": len(out), "results": out,
           "offset": offset, "more": more, "coverage": _coverage(c, "reading")}
    _phase("sections", mode=mode, hits=len(hits),
           ranked_ms=((t_ranked if mode == "similar" else t0) - t0) * 1000,
           ms=(time.perf_counter() - t0) * 1000)
    if mode != "similar":
        # the word index names section ids; a re-division reissues them and a
        # fresh reading adds text, so say when it is behind
        behind = scheduler_mod.Scheduler(store).readings_index_lag()
        if behind:
            res["indexing"] = behind
    return res


def _named_in(q: str, names: dict[int, str]) -> tuple[int | None, str, str]:
    """(entity_id, name, the rest of the query) when a known name appears in
    `q` as a whole word (longest name first, case-insensitive), else
    (None, "", q). The vision model cannot tell who anyone is, so the name goes
    to the face index and the remaining words rank the picture."""
    for eid, name in sorted(names.items(), key=lambda kv: -len(kv[1] or "")):
        if not name or len(name) < 2:
            continue
        pat = r"(?<![\w'])" + re.escape(name) + r"(?:'s)?(?![\w'])"
        m = re.search(pat, q, flags=re.IGNORECASE)
        if m:
            rest = re.sub(r"\s+", " ", (q[:m.start()] + " " + q[m.end():])).strip()
            rest = re.sub(r"^(?:'s|of|with|and|in)\s+", "", rest, flags=re.IGNORECASE)
            return eid, name, rest
    return None, "", q


def _one_per_moment(raw: list[dict], window_s: float, limit: int) -> list[dict]:
    """The best frame per (content, window), in rank order, at most `limit`:
    `_dedup` for frames, which carry `seconds` rather than `start_pos`."""
    seen: set[tuple[int, int]] = set()
    out: list[dict] = []
    for h in raw:
        key = (h["content_id"], int(float(h["seconds"]) // window_s))
        if key in seen:
            continue
        seen.add(key)
        out.append(h)
        if len(out) >= limit:
            break
    return out


def _person_frames(c: Workspace, eid, who: str):
    """The keyframes where a named person is on screen, as a mask over the
    resident rows, or why there are none. -> (within, reason)"""
    if who and eid is None:
        return None, f"nobody here is called {who}"
    if eid is None:
        return None, None
    spans = c.store.presence_spans(eid)
    if not spans:
        return None, f"{who} is heard but never on camera in what the vision pass has reached"
    rows, _ = c.keyframes.matrix()
    within = frames_mod.presence_mask(rows, spans)
    if not within.any():
        return None, f"no keyframe with {who} on screen yet"
    return within, None


def _named(c: Workspace, person: str | None):
    """`person=` resolved against the workspace's names. -> (eid, who)"""
    if not person:
        return None, ""
    names = _corpus(c, "entity_names", c.store.entity_names, ttl=600.0)
    eid = next((i for i, n in names.items() if n and n.lower() == person.strip().lower()), None)
    return eid, names.get(eid, person) if eid is not None else person


def _scene_hits(c: Workspace, rank, limit: int, skip=None):
    """Ranked keyframes -> one frame per moment -> (payload rows, when the
    ranking finished, for the phase log).

    `rank(k)` returns the best `k` raw frames; over-fetched, because the top
    frames are routinely the same shot seconds apart. `skip` drops raw frames
    before the per-moment cut ("more like this frame" excludes the frame)."""
    every = float(state["cfg"].section("frames").get("interval_s", 5))
    window = float(state["cfg"].section("frames").get("dedup_window_s", 60))
    raw = rank(min(limit * 4, 240))
    if skip is not None:
        raw = [h for h in raw if not skip(h, window)]
    hits = _one_per_moment(raw, window, limit)
    ranked = time.perf_counter()
    out = []
    # memoised: keyframe hits cluster on a few contents
    cache: dict[int, object] = {}
    for h in hits:
        cid = h["content_id"]
        if cid not in cache:
            cache[cid] = c.store.get_content(cid)
        content = cache[cid]
        if content is None:
            continue
        lt = content.extent_unit or "seconds"
        ref = moment_mod.ref(content.external_id, h["seconds"])
        out.append({
            "title": content.title, "external_id": content.external_id,
            "published_at": content.published_at,
            "ref": ref, "score": round(h["score"], 4), "z": h["z"],
            "seconds": h["seconds"],
            "at": locator_mod.format_position(h["seconds"], lt),
            "frame": media_mod.frame_url(
                state["cfg"], c.slug, content.external_id, h["seconds"], every, is_private(c.slug)),
            "action": _act(uri=content.uri, external_id=content.external_id,
                           locator_type=lt, position=h["seconds"], ref=ref),
        })
    return out, ranked


def _margin(results: list[dict]) -> float | None:
    """How far the best moment stands above the next, in `z` units. Small when
    a picture shows something the archive shows everywhere."""
    if len(results) < 2:
        return None
    return round(results[0]["z"] - results[1]["z"], 2)


@router.get("/api/{workspace}/scenes")
def scenes(c: Workspace = Depends(resolve), q: str = Query(min_length=2),
           limit: int = Query(24, ge=1, le=60),
           person: str | None = Query(None, max_length=80),
           literal: bool = Query(False)) -> dict:
    """Keyframes matching a description of what is in them.

    A person's name in the query restricts the frames to where that person is
    on screen and the rest of the words rank them; `person=` says so outright,
    `literal=1` keeps a name as words. One frame per moment; every hit carries
    `z`, how far its score stands out from every other frame's."""
    t0 = time.perf_counter()
    eid, who, visual = None, "", q
    if person:
        eid, who = _named(c, person)
    elif not literal:
        names = _corpus(c, "entity_names", c.store.entity_names, ttl=600.0)
        eid, who, visual = _named_in(q, names)
    within, reason = _person_frames(c, eid, who)
    out, ranked = [], time.perf_counter()
    if reason is None:
        out, ranked = _scene_hits(c, lambda k: frames_mod.search(
            c.store, state["engine"], visual or q, limit=k,
            cache=c.keyframes, within=within), limit)
    _phase("scenes", hits=len(out), ranked_ms=(ranked - t0) * 1000,
           ms=(time.perf_counter() - t0) * 1000)
    res = {"query": q, "visual": visual if who else q, "person": who or None,
           "count": len(out), "results": out, "coverage": _coverage(c, "keyframe")}
    if reason:
        res["reason"] = reason
    return res


#: What a picture query may arrive as. The engine checks the bytes against its
#: own list after this; the header is only the cheap first refusal.
IMAGE_TYPES = frozenset({"image/jpeg", "image/png", "image/webp"})

_lane: "serving_mod.ImageLane | None" = None


def image_caps() -> tuple[int, int, float]:
    """(max body bytes, max pixels, seconds allowed to receive the body)."""
    sec = state["cfg"].section("public")
    return (int(sec.get("image_max_bytes", 5 * 1024 ** 2)),
            int(sec.get("image_max_pixels", 16_000_000)),
            float(sec.get("image_receive_s", 20)))


def image_lane() -> "serving_mod.ImageLane":
    """Built once, from config. The allowance is what one admitted request can
    hold: its body, decoded pixels at three bytes each, and the encode's own
    working set."""
    global _lane
    if _lane is None:
        sec = state["cfg"].section("public")
        max_bytes, max_pixels, _ = image_caps()
        _lane = serving_mod.ImageLane(
            int(sec.get("image_slots", 1)), float(sec.get("image_wait_s", 2)),
            allowance=max_bytes + 3 * max_pixels + 32 * 1024 ** 2,
            reserve=int(float(sec.get("image_reserve_mb", 1024)) * 1024 ** 2))
    return _lane


async def _receive(request: Request, max_bytes: int, within_s: float) -> bytes:
    """The request body, never more than `max_bytes` of it held, or a refusal.

    `Content-Length` is checked first, then every chunk is counted anyway: a
    chunked upload carries no length. Read from the raw stream, never
    `UploadFile`, which spools to disk; a visitor's picture must not touch
    disk. The deadline bounds a slow sender holding a slot."""
    declared = request.headers.get("content-length")
    if declared is not None:
        try:
            if int(declared) > max_bytes:
                raise HTTPException(413, f"the picture is over {max_bytes // 1024 ** 2} MB")
        except ValueError:
            raise HTTPException(400, "Content-Length is not a number")
    body = bytearray()
    try:
        async with asyncio.timeout(within_s):
            async for chunk in request.stream():
                body += chunk
                if len(body) > max_bytes:
                    raise HTTPException(413, f"the picture is over {max_bytes // 1024 ** 2} MB")
    except TimeoutError:
        raise HTTPException(408, "the picture took too long to arrive")
    if not body:
        raise HTTPException(422, "no picture in the request body")
    return bytes(body)


def _encode_picture(data: bytes, max_pixels: int):
    return state["engine"].encode_visual_images([data], max_pixels)[0]


@router.post("/api/{workspace}/scenes/image")
async def scenes_image(request: Request, c: Workspace = Depends(resolve),
                       limit: int = Query(24, ge=1, le=60),
                       person: str | None = Query(None, max_length=80)):
    """Moments that look like a picture the caller sends.

    The body is the picture itself, `image/jpeg`, `image/png` or `image/webp`,
    never stored and never logged. Bounded by the declared type and length, the
    bytes actually received, and the pixels the header declares (checked by the
    engine before decoding). Then the image lane: a slot and live memory
    headroom, or a 503 to try again. `margin` is how far the best moment stands
    above the next."""
    t0 = time.perf_counter()
    ctype = (request.headers.get("content-type") or "").split(";")[0].strip().lower()
    if ctype not in IMAGE_TYPES:
        raise HTTPException(415, "send the picture itself as the body: image/jpeg, image/png or image/webp")
    max_bytes, max_pixels, within_s = image_caps()
    body = await _receive(request, max_bytes, within_s)
    lane = image_lane()
    why = await lane.enter()
    if why is not None:
        logs.emit(f"[busy] picture query refused ({why}); "
                  f"{lane.refused['busy']} busy, {lane.refused['memory']} memory since start",
                  level="warning")
        return JSONResponse({"detail": "the archive is busy right now; try again in a moment"},
                            status_code=503, headers={"Retry-After": "5"})
    try:
        query = await anyio.to_thread.run_sync(_encode_picture, body, max_pixels)
    except QueryImageRefused as exc:
        raise HTTPException(422, str(exc))
    finally:
        lane.leave()
    encoded = time.perf_counter()
    size = len(body)
    del body

    def answer():
        eid, who = _named(c, person)
        within, reason = _person_frames(c, eid, who)
        out = []
        if reason is None:
            out, _ = _scene_hits(c, lambda k: frames_mod.rank(
                c.store, query, limit=k, cache=c.keyframes, within=within), limit)
        res = {"person": who or None, "count": len(out), "results": out,
               "margin": _margin(out), "coverage": _coverage(c, "keyframe")}
        if reason:
            res["reason"] = reason
        return res

    res = await anyio.to_thread.run_sync(answer)
    _phase("scenes_image", hits=res["count"], bytes=size,
           encode_ms=(encoded - t0) * 1000, ms=(time.perf_counter() - t0) * 1000)
    return res


@router.get("/api/{workspace}/scenes/similar")
def scenes_similar(c: Workspace = Depends(resolve),
                   ref: str = Query(min_length=3, max_length=200),
                   limit: int = Query(24, ge=1, le=60),
                   person: str | None = Query(None, max_length=80)) -> dict:
    """Moments that look like one keyframe of this archive.

    The query is the frame's own stored vector from the resident matrix. The
    frame's own moment is left out."""
    t0 = time.perf_counter()
    try:
        external_id, seconds = moment_mod.parse(ref)
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    content = c.store.find_content_by_external_id(external_id)
    if content is None:
        raise HTTPException(404, f"no content {external_id}")
    found = frames_mod.vector_at(c.keyframes, content.id, seconds)
    if found is None:
        raise HTTPException(404, f"no keyframe of {external_id} is indexed yet")
    query, at = found
    eid, who = _named(c, person)
    within, reason = _person_frames(c, eid, who)
    out, ranked = [], time.perf_counter()
    if reason is None:
        out, ranked = _scene_hits(
            c, lambda k: frames_mod.rank(c.store, query, limit=k,
                                         cache=c.keyframes, within=within),
            limit, skip=lambda h, w: h["content_id"] == content.id
            and abs(h["seconds"] - at) <= w)
    _phase("scenes_similar", hits=len(out), ranked_ms=(ranked - t0) * 1000,
           ms=(time.perf_counter() - t0) * 1000)
    every = float(state["cfg"].section("frames").get("interval_s", 5))
    res = {"like": moment_mod.ref(external_id, at), "title": content.title,
           "frame": media_mod.frame_url(state["cfg"], c.slug, external_id, at, every, is_private(c.slug)),
           "person": who or None, "count": len(out), "results": out,
           "margin": _margin(out), "coverage": _coverage(c, "keyframe")}
    if reason:
        res["reason"] = reason
    return res


@router.get("/api/{workspace}/frame/{external_id}/{seconds}")
def frame(external_id: str, seconds: int, c: Workspace = Depends(resolve),
          hide: Hidden = Depends(hidden)):
    """The stored keyframe nearest a position. The index is arithmetic, and
    both path parts are validated before anything touches the filesystem."""
    from .stages.frames import frames_dir

    content = _content_or_404(c, external_id, hide)
    every = float(state["cfg"].section("frames").get("interval_s", 5))
    index = media_mod.frame_index(seconds, every)
    # Configured for object storage: redirect to the bucket, so the image
    # never crosses this process.
    where = media_mod.image_url(state["cfg"],
                                media_mod.frame_key(c.slug, content.external_id, index),
                                is_private(c.slug))
    if where:
        return RedirectResponse(where, status_code=302,
                                headers={"Cache-Control": _media_cache(c)})
    path = frames_dir(state["cfg"], c.slug, content) / f"{index:06d}.jpg"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="no keyframe there")
    return FileResponse(path, media_type="image/jpeg",
                        headers={"Cache-Control": _media_cache(c)})


# The ceiling the faces rollup is computed at, and the route's own `le`.
FACE_CEILING = 120


@router.get("/api/{workspace}/faces")
def faces(c: Workspace = Depends(resolve),
          limit: int = Query(40, ge=1, le=FACE_CEILING)) -> dict:
    """Who the pipeline recognises on screen, and one crop each.

    Names here come from `link_identities`, not from anyone naming a face, so
    `reviewed` is false throughout and the page must say so. Cached at the
    ceiling and sliced, so "show more" does not recompute the same rows.
    """
    return {"workspace": c.slug,
            "people": _corpus(c, f"faces:{FACE_CEILING}",
                              lambda: _faces(c, FACE_CEILING))[:limit]}


def _faces(c: "Workspace", limit: int) -> list[dict]:
    from . import review as review_mod

    by_name = {v: k for k, v in c.store.entity_names().items()}
    presence = _corpus(c, "presence_all", c.store.presence_all)
    out = []
    for row in c.store.face_gallery(limit):
        # a gallery row is a cluster and its crops a sample of it; a person's
        # face comes from the rollup (`_face_crops`)
        shots = review_mod.crops(c.store, state["cfg"], row["cluster_id"],
                                 modality="face", limit=4, seed=row["cluster_id"])
        if not shots:
            continue
        entity_id = by_name.get(row["name"])
        seen = presence.get(entity_id) if entity_id else None
        out.append({
            "name": row["name"], "cluster_id": row["cluster_id"],
            "tracks": row["tracks"], "content_count": row["content_count"],
            "confidence": round(float(row["confidence"] or 0), 2),
            "reviewed": not row["unreviewed"], "presence": seen,
            "crops": [media_mod.crop_url(state["cfg"], c.slug,
                                         s["external_id"], s["track"],
                                         s["key"], is_private(c.slug))
                      for s in shots],
        })
    return out


@router.get("/api/{workspace}/crop/{external_id}/{track}")
def crop(external_id: str, track: int, redirect: bool = True,
         c: Workspace = Depends(resolve), hide: Hidden = Depends(hidden)):
    """One stored face crop. external_id is resolved through the store and
    track is an int, so nothing a caller sends reaches the filesystem as text.

    `redirect=false` answers `{"url"}` where it would redirect to storage: a
    browser's fetch would carry the token header along to that host."""
    import glob

    from .stages.detect_faces import crops_dir

    content = _content_or_404(c, external_id, hide)
    # the key recorded on the track, and only that: the row is what knows this
    # crop reached storage
    stored = c.store.crop_key_for(content.id, int(track))
    where = media_mod.image_url(state["cfg"], stored, is_private(c.slug)) if stored else None
    if where and not redirect:
        return JSONResponse({"url": where}, headers={"Cache-Control": _media_cache(c)})
    if where:
        return RedirectResponse(where, status_code=302,
                                headers={"Cache-Control": _media_cache(c)})
    # On disk the name carries a timestamp, so the first crop of the track is
    # found by globbing.
    found = sorted(glob.glob(str(crops_dir(state["cfg"], c.slug, content)
                                 / f"{int(track):05d}_*.jpg")))
    if not found:
        raise HTTPException(status_code=404,
                            detail="no crop for that track")
    return FileResponse(found[0], media_type="image/jpeg",
                        headers={"Cache-Control": _media_cache(c)})


@router.get("/api/{workspace}/find")
def find(c: Workspace = Depends(resolve), q: str = Query(min_length=2),
         mode: str = Query("auto", pattern="^(auto|similar|words|exact)$"),
         speaker: Optional[str] = None,
         limit: int = Query(12, ge=1, le=50),
         per: int = Query(30, ge=5, le=50),
         after: str = "") -> dict:
    """One question, every ranker, one answer grouped by content.

    Runs readings, speech and on-screen text, each by the word and, under
    `auto` or `similar`, by the vector too; fuses them by reciprocal rank
    (`retrieve.fuse`); groups by content; counts facets over the whole answer;
    pages over groups with an opaque cursor.

    `per` is candidates per ranker, `limit` contents per page. The ranking is
    held for a minute, so later pages are slices of it. A speech hit is the
    hit's own line, no context window. A vector ranker that cannot answer is
    skipped and named in `degraded`, not a 503.
    """
    store, cfg = c.store, state["cfg"]
    question = f"{q}|{mode}|{speaker or ''}|{per}"

    def compute():
        t0 = time.perf_counter()
        lexical = ["exact"] if mode == "exact" else (["words"] if mode in ("auto", "words") else [])
        vector = mode in ("auto", "similar")
        jobs: dict[str, callable] = {}
        for m in lexical:
            jobs[f"happened:{m}"] = lambda m=m: sections(c=c, q=q, mode=m, speaker=speaker, activity=[], limit=per, offset=0)["results"]
            jobs[f"speech:{m}"] = lambda m=m: _speech_lines(c, q, m, speaker, per)
            if not speaker:
                jobs[f"screen:{m}"] = lambda m=m: onscreen(c=c, q=q, mode=m, limit=per, offset=0)["results"]
        if vector:
            jobs["happened:similar"] = lambda: sections(c=c, q=q, mode="similar", speaker=speaker, activity=[], limit=per, offset=0)["results"]
            jobs["speech:similar"] = lambda: _speech_lines(c, q, "similar", speaker, per)
        sources: dict[str, list] = {}
        degraded: list[str] = []
        with ThreadPoolExecutor(max_workers=max(1, len(jobs))) as pool:
            futures = {name: pool.submit(fn) for name, fn in jobs.items()}
            for name, fut in futures.items():
                try:
                    sources[name] = fut.result()
                except HTTPException as exc:
                    if exc.status_code == 503 and name.endswith(":similar"):
                        degraded.append(name)
                        continue
                    raise
                except (semantic.EncoderMismatch, KeyError) as exc:
                    # EncoderMismatch: no vectors in the query's space yet.
                    # KeyError: no engine in `state` at all. The words answer.
                    if not name.endswith(":similar"):
                        raise
                    degraded.append(name)
        t_ranked = time.perf_counter()
        kind_of = lambda name: name.split(":")[0]  # noqa: E731

        def key(name, h):
            k = kind_of(name)
            if k == "happened":
                return ("happened", h["external_id"], round(float(h["section_start"]), 3))
            return (k, h["ref"])
        tagged = {name: [{**h, "_kind": kind_of(name)} for h in hits]
                  for name, hits in sources.items()}
        fused = retrieve_mod.fuse(tagged, key)
        groups = retrieve_mod.group_by_episode(
            fused, kind=lambda h: h["_kind"],
            position=lambda h: float(h.get("section_start", h.get("t", 0.0)) or 0.0))
        for g in groups:
            for bucket in ("hits", "lines", "caps"):
                for h in g[bucket]:
                    h.pop("_kind", None)
        fac = retrieve_mod.facets(groups, people_of=lambda h: (
            [p["name"] for p in (h.get("heard") or [])] + [p["name"] for p in (h.get("seen") or [])]
            + ([h["who"]] if h.get("who") else [])))
        behind = scheduler_mod.Scheduler(store).index_lag() if lexical else 0
        _phase("find", mode=mode, groups=len(groups), ranked_ms=(t_ranked - t0) * 1000,
               ms=(time.perf_counter() - t0) * 1000)
        return {"groups": groups, "facets": fac, "degraded": degraded,
                "indexing": behind,
                "sources": {name: len(hits) for name, hits in sources.items()}}

    whole = _corpus(c, "find:" + question, compute, ttl=60.0)
    start = retrieve_mod.cursor_decode(question, after)
    page = whole["groups"][start:start + limit]
    out = {"query": q, "mode": mode, "count": len(page), "episodes": len(whole["groups"]),
           "groups": page, "facets": whole["facets"], "sources": whole["sources"]}
    if start + limit < len(whole["groups"]):
        out["next"] = retrieve_mod.cursor_encode(question, start + limit)
    if whole["degraded"]:
        out["degraded"] = whole["degraded"]
    if whole["indexing"]:
        out["indexing"] = whole["indexing"]
    return out


def _speech_lines(c: "Workspace", q: str, mode: str, speaker: Optional[str], limit: int) -> list[dict]:
    """A speech hit as one line, positioned and attributed, without the context
    window `/search` resolves: a moment's `lines[]` fields plus the content."""
    store, cfg = c.store, state["cfg"]
    filters = {"speaker": speaker}
    if mode == "similar":
        docs = semantic.search(store, state["engine"], cfg, q, limit=limit,
                               filters=filters, cache=c.vectors)
    else:
        hits = c.search.query(q, filters, limit=limit, mode=mode)
        by_id = {d["observation_id"]: d
                 for d in store.segments_by_id(h.observation_id for h in hits)}
        docs = [{**by_id[h.observation_id], "score": h.score}
                for h in hits if h.observation_id in by_id]
    out = []
    contents: dict[str, object] = {}
    for d in docs:
        eid = d["external_id"]
        if eid not in contents:
            contents[eid] = store.find_content_by_external_id(eid)
        content = contents[eid]
        if content is None:
            continue
        lt = content.extent_unit or "seconds"
        t = float(d["start_pos"])
        ref = moment_mod.ref(eid, t)
        out.append({"ref": ref, "external_id": eid, "title": d.get("content_title"),
                    "date": d.get("published_at"), "chapter": d.get("chapter"),
                    "t": t, "at": locator_mod.format_position(t, lt),
                    "who": d.get("speaker"), "who_verified": d.get("speaker_verified"),
                    "text": d.get("text"), "score": round(float(d.get("score") or 0), 4),
                    "action": _act(uri=content.uri, external_id=eid, locator_type=lt,
                                   position=t, ref=ref)})
    return out


@router.get("/api/{workspace}/thread")
def thread(c: Workspace = Depends(resolve), hide: Hidden = Depends(hidden),
           q: str = Query(min_length=2, max_length=80)) -> dict:
    """One recurring thing over the life of the archive: every line that says
    it, by month, by who said it, the biggest months explained by chapter and
    reading, and every point openable into its moments. Held for an hour per
    phrase.
    """
    store = c.store
    phrase = " ".join(q.split())

    def compute():
        t0 = time.perf_counter()
        rows = _mention_rows(c, phrase, hide)
        # chapters and readings for the peak episodes only
        by_month: dict[str, dict[int, int]] = {}
        for r in rows:
            m = str(r.get("published_at") or "")[:7]
            if len(m) == 7:
                by_month.setdefault(m, {}); by_month[m][r["content_id"]] = by_month[m].get(r["content_id"], 0) + 1
        peak_months = sorted(by_month, key=lambda k: -sum(by_month[k].values()))[:5]
        peak_cids = {cid for m in peak_months for cid in by_month[m]}
        # what the publisher declared, or failing that the site's divisions,
        # so a peak always has a name
        chapters = {cid: (store.chapters_for(cid) or store.divisions_for(cid)) for cid in peak_cids}
        readings = {cid: store.readings_for(cid) for cid in peak_cids}
        out = thread_mod.build(rows, chapters, readings,
                               names=store.entity_names().values(), phrase=phrase)
        # links: a moment is a ref and an action, the way every surface says it
        contents: dict[str, object] = {}

        def act(eid, seconds, unit):
            if eid not in contents:
                contents[eid] = store.find_content_by_external_id(eid)
            content = contents[eid]
            ref = moment_mod.ref(eid, seconds)
            return {"ref": ref, "at": locator_mod.format_position(seconds, unit),
                    "action": _act(uri=getattr(content, "uri", None), external_id=eid,
                                   locator_type=unit, position=seconds, ref=ref)}
        for key in ("first", "last"):
            if out.get(key):
                out[key].update(act(out[key]["external_id"], out[key]["seconds"], out[key]["extent_unit"]))
        for bucket in list(out["episodes_by_month"].values()) + [e for pk in out["peaks"] for e in pk["episodes"]]:
            for e in (bucket if isinstance(bucket, list) else [bucket]):
                for mo in e.get("moments", []):
                    if "ref" not in mo:
                        mo.update(act(e["external_id"], mo["seconds"], e.get("extent_unit") or "seconds"))
        _phase("thread", mentions=out["mentions"], ms=(time.perf_counter() - t0) * 1000)
        return out

    out = _corpus(c, "thread:" + ("public:" if hide.on else "") + phrase.lower(),
                  compute, ttl=3600.0)
    return {"query": phrase, **out}


def _mention_rows(c: "Workspace", phrase: str, hide: "Hidden") -> list[dict]:
    """Every spoken line carrying a phrase, held an hour per phrase and
    audience: the rows a thread is built from.

    Filtered here, the one place both routes read from: this scans the speech
    directly, so the search indexes' exclusion of entitled content does not
    apply.
    """
    return _corpus(c, "mentions:" + ("public:" if hide.on else "") + phrase.lower(),
                   lambda: hide.keep(_mentions_of(c, phrase)), ttl=3600.0)


def _mentions_of(c: "Workspace", phrase: str) -> list[dict]:
    """The rows for a phrase: off the `entity_mention` rollup when the phrase
    is an entity's name and the rollup has been built, the live scan otherwise.
    Both paths return the same rows; a stale rollup still answers."""
    store = c.store
    key = " ".join(phrase.split()).lower()
    eid = next((i for i, n in store.entity_names().items() if " ".join((n or "").split()).lower() == key), None)
    if eid is not None and store.mentions_built_at()[0] is not None:
        return store.entity_mentions(eid)
    return store.phrase_mentions(phrase)


@router.get("/api/{workspace}/lore")
def lore_graph(c: Workspace = Depends(resolve), hide: Hidden = Depends(hidden)) -> dict:
    """Every published node with its degree and the shape of its evidence
    over time, and every edge between published nodes. Held for ten minutes."""
    return _corpus(c, "lore:graph" + (":public" if hide.on else ""),
                   lambda: lore_mod.graph(c.store, hide_entitled=hide.on), ttl=600.0)


@router.get("/api/{workspace}/lore/search")
def lore_search(q: str = Query(..., min_length=1, max_length=120),
                limit: int = Query(12, ge=1, le=50),
                c: Workspace = Depends(resolve)) -> dict:
    """Published nodes by name, alias or summary, to centre the graph on one."""
    return {"q": q, "hits": lore_mod.search(c.store, q, limit=limit)}


@router.get("/api/{workspace}/lore/match")
def lore_match(q: str = Query(..., min_length=1, max_length=120),
               c: Workspace = Depends(resolve), hide: Hidden = Depends(hidden)) -> dict:
    """The node a search names, if its whole query is a name or an alias, for
    the card above the results."""
    index = _corpus(c, "lore:names", lambda: lore_mod.names(c.store), ttl=600.0)
    graph = _corpus(c, "lore:graph" + (":public" if hide.on else ""),
                    lambda: lore_mod.graph(c.store, hide_entitled=hide.on), ttl=600.0)
    return {"q": q, "hit": lore_mod.match(q, index, graph["nodes"])}


#: Kinds that are never a running thread: who is in a content is its cast,
#: and where is the map.
NOT_THREADS = ("person", "place")

#: The kind that is left out unless asked for: an ad read recurs in every
#: episode by contract, not because the show keeps coming back to it.
SPONSOR_KIND = "sponsor"


@router.get("/api/{workspace}/lore/running")
def lore_running(c: Workspace = Depends(resolve), hide: Hidden = Depends(hidden),
                 from_: str = Query(..., alias="from"), to: str = Query(...),
                 limit: int = Query(6, ge=1, le=50),
                 sponsors: bool = False) -> dict:
    """The lore running through a range of dates: the published nodes that
    contents in [from, to] point at, ranked by how much of a node's life falls
    inside the range.

    score = eps_in * sqrt(eps_in / all_eps), x1.5 when the node is first seen
    inside the range (`fresh`): eps_in the distinct contents in the range with
    a ref to it, all_eps the same over its whole life. A node in fewer than two
    contents of the range is not a thread. People and places are left out;
    sponsors unless `sponsors=true`.

    {from, to, count, nodes: [{slug, name, kind, kind_label, hue, eps_in,
    all_eps, first_seen, fresh, score, days: [{date, authored}], quote: {text,
    ref} | null}]}, `count` every thread before `limit`. A day is `authored`
    when a ref a reader wrote falls on it. The quote is the first authored one
    in the range, else the first found. Dates and gates as `/summaries`: a
    members-only content's refs count nowhere."""
    lo, hi, end = _date_range(from_, to)
    key = f"lore:running:{lo}:{hi}:{int(sponsors)}" + (":public" if hide.on else "")
    ranked = _corpus(c, key, lambda: _running(c, lo, hi, end, hide.on, sponsors), ttl=600.0)
    return {"from": lo, "to": hi, "count": len(ranked), "nodes": ranked[:limit]}


def _running(c: "Workspace", lo: str, hi: str, end: str, public: bool,
             sponsors: bool) -> list[dict]:
    store = c.store
    skip = set(NOT_THREADS) | (set() if sponsors else {SPONSOR_KIND})
    nodes: dict[int, dict] = {}
    for r in store.lore_node_refs_between(lo, end):
        if r.get("status") != "published" or r.get("kind") in skip:
            continue
        if public and r.get("entitlement"):
            continue
        n = nodes.setdefault(int(r["node_id"]), {
            "slug": r["slug"], "name": r["name"], "kind": r["kind"],
            "contents": set(), "days": {}, "authored_quote": None, "quote": None})
        n["contents"].add(int(r["content_id"]))
        day = str(r["published_at"])[:10]
        authored = r.get("produced_by_run_id") is None
        n["days"][day] = n["days"].get(day, False) or authored
        if (r.get("quote") or "").strip():
            pos = lore_mod._play_from(r)
            quote = {"text": r["quote"].strip(),
                     "ref": moment_mod.ref(r["external_id"], pos) if pos is not None else None}
            n["quote"] = n["quote"] or quote
            if authored:
                n["authored_quote"] = n["authored_quote"] or quote
    threads = {nid: n for nid, n in nodes.items() if len(n["contents"]) >= 2}
    reach = store.lore_node_reach(list(threads), hide_entitled=public)
    styles = lore_mod.kind_styles(store)
    out = []
    for nid, n in threads.items():
        eps_in = len(n["contents"])
        life = reach.get(nid) or {}
        all_eps = max(int(life.get("episodes") or 0), eps_in)
        first = life.get("first")
        fresh = bool(first) and str(first)[:10] >= lo
        score = eps_in * math.sqrt(eps_in / all_eps) * (1.5 if fresh else 1.0)
        st = lore_mod.style_of(styles, n["kind"])
        out.append({"slug": n["slug"], "name": n["name"], "kind": n["kind"],
                    "kind_label": st["label"], "hue": st["hue"],
                    "eps_in": eps_in, "all_eps": all_eps, "first_seen": first,
                    "fresh": fresh, "score": round(score, 3),
                    "days": [{"date": d, "authored": a} for d, a in sorted(n["days"].items())],
                    "quote": n["authored_quote"] or n["quote"]})
    out.sort(key=lambda n: (-n["score"], -n["eps_in"], n["name"]))
    return out


@router.get("/api/{workspace}/lore/{slug}")
def lore_page(slug: str, c: Workspace = Depends(resolve), hide: Hidden = Depends(hidden)) -> dict:
    """One node for its page: body, refs resolved to playable moments grouped
    by content, edges with the other end named, and backlinks. 404 for a slug
    that is not a published node. Members-only moments are dropped for a
    reader who may not see them; the node itself still shows."""
    page = lore_mod.page(c.store, slug, lead=_lead(), hide_entitled=hide.on)
    if page is None:
        raise HTTPException(404, f"no published lore node {slug!r}")
    return page


@router.get("/api/{workspace}/notables")
def notables(c: Workspace = Depends(resolve)) -> dict:
    n = _corpus(c, "notables", c.store.notables)
    by_name = {v: k for k, v in c.store.entity_names().items()}
    # one person can hold several face clusters, and presence is per person;
    # batched, since per-row presence() re-ran whole-table scans
    presence = _corpus(c, "presence_all", c.store.presence_all)
    # Each observed entity's presence map, keyed by modality. Deriving "in one
    # channel but not another" belongs to whoever names the channels.
    mine = {name: presence[eid] for name, eid in by_name.items()
            if presence.get(eid)}
    # one crop per name this payload mentions, so a renderer need not look in
    # a ranked gallery the name may not be in
    named = {r["name"] for k in ("most_present", "most_spoken", "dominated", "newest")
             for r in n[k]}
    named |= {r[k] for r in n["pairs"] for k in ("one", "two")}
    faces = {}
    for name in sorted(named):
        crop = _face_crops(c, name, limit=1)
        if crop:
            faces[name] = crop[0]
    return {
        "presence": mine,
        "faces": faces,
        "most_present": n["most_present"],
        "most_spoken": [{"name": r["name"], "hours": round(r["seconds"] / 3600, 1)}
                        for r in n["most_spoken"]],
        "pairs": n["pairs"],
        "dominated": [{**r, "share_pct": round(100 * float(r["share"]))}
                      for r in n["dominated"]],
        "fullest": n["fullest"],
        "newest": [{**r, "first_published": (r["first_published"] or "")[:10]}
                   for r in n["newest"]],
    }


@router.get("/api/{workspace}/trends")
def trends(c: Workspace = Depends(resolve)) -> dict:
    """The workspace's shape over time. Counts what is indexed rather than
    what was published, so the series follows processing order too."""
    rows = []
    for r in _corpus(c, "corpus_trends", c.store.corpus_trends):
        segments = r["segments"] or 0
        rows.append({
            "year": r["year"],
            "content_count": r["content_count"],
            "hours": round((r["runtime_s"] or 0) / 3600),
            "voices": round(float(r["voices"] or 0), 1),
            "attributed_pct": round(100 * (r["named"] or 0) / segments) if segments else 0,
        })
    return {"workspace": c.slug, "years": rows}


@router.get("/api/workspaces")
def workspaces(operator: bool = Depends(is_operator)) -> list[dict]:
    """Every workspace this deployment serves, and the slug each is reached by.
    A private one is listed to the operator only."""
    return [{"slug": r["slug"], "name": r["name"],
             "description": r.get("description") or ""}
            for r in state["root"].list_workspaces()
            if operator or not (r.get("metadata") or {}).get("private")]
