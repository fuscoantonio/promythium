"""Cataloguing: turn a URI into content rows. Returns data, never formatted text.

WRITING INTENT IS NOT FETCHING. `add` writes content rows with a uri and no
media, and records no run: a run row named `ingest` would tell the planner the
fetch had happened and exclude those contents from download.
"""
import json
from dataclasses import replace
from datetime import datetime, timedelta, timezone

from .models import RECUT_KEY, Content

# How far the source may drift from the media we hold before those bytes are
# a DIFFERENT CUT. Absolute seconds on purpose: a ratio gives a long video
# minutes of slack.
RECUT_TOLERANCE_S = 10.0

def missing_seconds(held_s, source_s, tolerance: float = RECUT_TOLERANCE_S):
    """How much SHORTER the source has become than the media we hold, or None.

    Deliberately not symmetric. Shorter means material was cut out, and every
    locator after the cut lands late. Longer is normal: a live stream's duration
    is read while the VOD is still settling, so growth means our number was early.
    """
    if not held_s or not source_s:
        return None                 # nothing to compare is not a finding
    gap = float(held_s) - float(source_s)
    return gap if gap > tolerance else None


#: content.metadata key: the team named this content; the source never renames it.
TITLE_SET = "title_set"


def _named(store, external_id: str, title, metadata):
    """(title, metadata) to write: a content the team named keeps its title,
    and the mark, whatever the source says."""
    find = getattr(store, "find_content_by_external_id", None)
    held = find(external_id) if callable(find) else None
    if held is None or not (getattr(held, "metadata", None) or {}).get(TITLE_SET):
        return title, metadata
    return None, {**(metadata or {}), TITLE_SET: True}


#: A link the catalogue could not read is forgotten after this long failing.
UNREADABLE_FORGET_H = 24.0


def forget_unreadable(store, sources, older_than_h: float = UNREADABLE_FORGET_H, log=print) -> int:
    """Delete one-video sources that have failed to read for `older_than_h` and
    never became content: incomplete media is not kept."""
    from .adapters.sources import external_id_for
    cutoff = datetime.now(timezone.utc) - timedelta(hours=older_than_h)
    gone = 0
    for s in store.list_sources():
        if s.get("kind") != "work" or not s.get("last_error"):
            continue
        ext = external_id_for(sources, s["uri"])
        if ext and store.find_content_by_external_id(ext) is not None:
            continue                    # read once: a failed re-read is not unreadable
        added = s.get("added_at")
        when = added if isinstance(added, datetime) else datetime.fromisoformat(str(added).replace("Z", "+00:00"))
        when = when if when.tzinfo else when.replace(tzinfo=timezone.utc)
        if when <= cutoff and store.delete_source(s["id"]):
            gone += 1
            log(f"[catalogue] forgot {s['uri']}: unreadable since {added} ({s['last_error'][:120]})")
    return gone


def add(store, sources, uri: str, limit: int | None = None,
        content_type: str | None = None) -> dict:
    from .adapters.sources import for_uri

    src = for_uri(sources, uri)
    if src is None:
        raise LookupError(f"no source adapter handles {uri}")

    collection_id = None
    collection = src.collection_for(uri)
    if collection:
        collection_id = store.upsert_collection(collection)

    # Most specific wins: the caller, the item, then the source's default.
    # `Source.content_type` is required by the protocol; no type is an error, never
    # an assumed `episode`.
    default_type = getattr(src, "content_type", None)

    items = []
    for item in src.resolve(uri, limit=limit):
        item_type = content_type or item.content_type or default_type
        if not item_type:
            raise LookupError(
                f"{getattr(src, 'name', src)} declares no content_type and "
                f"neither the caller nor {item.external_id} says what this is")
        title, metadata = _named(store, item.external_id, item.title, item.metadata)
        content_id = store.upsert_content(Content(
            id=None, type=item_type, external_id=item.external_id,
            title=title, published_at=item.published_at,
            extent=item.duration_s, extent_unit="seconds", uri=item.uri,
            collection_id=collection_id, metadata=metadata))
        items.append({"content_id": content_id, "external_id": item.external_id,
                      "title": item.title, "published_at": item.published_at,
                      "duration_s": item.duration_s, "type": item_type})
    return {"source": type(src).__name__, "collection_id": collection_id,
            "items": items}


# Values of `availability` that mean "you need to be entitled to get this".
# yt-dlp's vocabulary, but any adapter can report these words.
ENTITLED_ONLY = frozenset({"subscriber_only", "premium_only", "needs_auth"})


def needs_entitlement(metadata) -> bool:
    """Does fetching this content require something not everyone holds? Read from
    the stored metadata, not asked again.

    Unknown means NOT entitled-only: rows catalogued before `availability` was
    recorded would otherwise strand most of the archive.
    """
    if isinstance(metadata, str):
        try:
            metadata = json.loads(metadata or "{}")
        except ValueError:
            return False
    if not isinstance(metadata, dict):
        return False
    return str(metadata.get("availability") or "").lower() in ENTITLED_ONLY


def drain(store, sources, source: dict, log=print, beat=None) -> dict:
    """Walk one source and upsert what is new. Returns {found, added, stopped}.

    Walks the WHOLE listing, newest first, never stopping at known ids: an
    incompletely seeded archive would leave older contents unreachable forever,
    and a known id costs nothing to pass (see `_walk`).
    """
    from .adapters.sources import for_uri

    src = for_uri(sources, source["uri"])
    if src is None:
        raise LookupError(f"no source adapter handles {source['uri']}")

    known = store.content_held()
    collection_id = None
    collection = src.collection_for(source["uri"])
    if collection:
        collection_id = store.upsert_collection(collection)

    found = added = settled = 0
    new_ids: list[int] = []
    failed: list[tuple[str, str]] = []
    not_yet: list[tuple[str, str]] = []
    restricted: list[tuple[str, str]] = []
    recut: list[dict] = []
    realigned: list[str] = []
    # kind -> where it lands. An unknown kind falls through to `failed`, the
    # safe direction.
    SKIP = {"not_yet": not_yet, "restricted": restricted}
    for item in _walk(src, source, known):
        found += 1
        # Beat from INSIDE the walk rather than widening `lease_s`: a full listing
        # outlives any fixed lease, and a dead walk still stops beating.
        if beat is not None:
            beat()
        if isinstance(item, _Failed):
            # An item nobody can read is not the SOURCE failing (premieres, members-only):
            # bucketed by what an operator would do about it.
            SKIP.get(item.kind, failed).append(
                (item.external_id, item.reason))
            # A REFUSAL is about this address, not the entry: remembered as pending, so a
            # node the source accepts can read it. Duck-typed: a store without the table
            # never asked for this.
            remember = getattr(store, "remember_pending", None)
            if item.kind == "refusal" and item.uri and callable(remember):
                remember(source.get("id"), item.external_id, item.uri, item.title,
                         item.duration_s, source.get("content_type"), item.reason)
            # Not `settled`: an unreadable entry says nothing about whether we have
            # reached content we already hold.
            continue
        if item.external_id in known:
            settled += 1
            found_recut = _recut(store, source, item, known, log)
            if found_recut is not None:
                recut.append(found_recut)
            # A known id is still realigned: the listing says its current title and
            # entitlement for free.
            realigned.extend(realign(store, item, known, log))
            # A `work` source is ONE item; there is nothing below it.
            if source["kind"] == "work":
                break
            # Never stop at known ids: see the docstring.
            continue
        settled = 0
        new_ids.append(admit(store, source, collection_id, item))
        added += 1

    # A source with capabilities is a standing instruction: whatever it discovers
    # is asked for at the source's priority.
    request_id = None
    if new_ids and source.get("capabilities"):
        request_id = store.create_request(
            source["capabilities"], new_ids,
            priority=int(source.get("priority") or 0),
            note=f"source {source['id']}: {source['uri']}")

    # said at every walk: what this source does not ask for among what the
    # engine can do for free
    from .scheduler import not_asked as _not_asked
    gap = _not_asked(source.get("capabilities"), source.get("content_type"))
    note = f" ({len(failed)} could not be read)" if failed else ""
    if recut:
        note += (f"; {len(recut)} re-cut at the source "
                 f"({sum(1 for r in recut if r['action'] == 'repairing')} refetching)")
    if realigned:
        note += ("; realigned " + ", ".join(
            f"{realigned.count(k)} {k}" for k in sorted(set(realigned))))
    if gap:
        note += f"; not asked for: {', '.join(gap)}"
    # Said, but not as a failure.
    if not_yet:
        note += f" ({len(not_yet)} not aired yet)"
    if restricted:
        note += f" ({len(restricted)} members-only)"
    log(f"  catalogue {source['uri']}: {added} new of {found} listed{note}")
    return {"found": found, "added": added, "request_id": request_id,
            "failed": failed, "not_yet": not_yet, "restricted": restricted,
            "not_asked": gap, "recut": recut, "realigned": realigned}

def admit(store, source: dict, collection_id, item) -> int:
    """One item becomes a content row: the one door, whether the host's walk read
    it or a node did. A pending entry for the same id is forgotten."""
    item_type = getattr(item, "content_type", None) or source["content_type"]
    title, metadata = _named(store, item.external_id, item.title, item.metadata)
    cid = store.upsert_content(Content(
        id=None, type=item_type, external_id=item.external_id,
        title=title, published_at=item.published_at,
        extent=item.duration_s, extent_unit="seconds", uri=item.uri,
        collection_id=collection_id, metadata=metadata))
    forget = getattr(store, "forget_pending", None)
    if callable(forget):
        forget(item.external_id)
    record_described(store, cid)
    # The re-read clock starts now, or a content a node just described would be
    # handed straight back for a second read.
    stamp = getattr(store, "set_content_metadata", None)
    if callable(stamp):
        stamp(cid, {REALIGN_CHECKED: datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
                    REALIGN_OFFERED: None, REALIGN_DUE: None})
    return cid


def record_described(store, content_id: int) -> None:
    """One `describe` run on the ledger, which `chapters` depends on. Called on
    admission and when a re-read CHANGED something, never on every re-read, or
    every downstream stage would go stale for nothing."""
    start = getattr(store, "start_run", None)
    if not callable(start):
        return
    from .scheduler import DESCRIBE_STAGE
    run_id = start(DESCRIBE_STAGE, content_id)
    store.finish_run(run_id, "done")


# Metadata keys the re-describe pass keeps on the content row. Flat, because
# `set_content_metadata` merges top-level keys and a nested dict would be
# replaced whole.
REALIGN_CHECKED = "realign_checked_at"
REALIGN_OFFERED = "realign_offered_at"
REALIGN_DUE = "realign_due"


def realign_described(store, content, item, log=print) -> list[str]:
    """A node re-read a content we already hold: take what moved.

    Chapters above all: the publisher adds them after publishing and the flat
    listing never carries them. Compared as the rows the `chapters` stage would
    cut, so a reordered key is not a change. A change records a `describe` run
    (so `chapters` and what follows go stale); no change records only the check
    stamp. Returns what changed."""
    from .stages.chapters import to_rows
    changed = list(realign(store, item, {item.external_id: (content.id,)}, log))
    # Fill an extent the row has NONE of (a content admitted while still live).
    # Only ever fills: `extent` describes the media we hold and is never replaced
    # from the source (see `_recut`). Safe here because `fetch_one` refuses a
    # stream still live, so this duration is final.
    duration = getattr(item, "duration_s", None)
    if duration and float(duration) > 0 and content.extent is None:
        store.upsert_content(replace(content, extent=float(duration)))
        log(f"  {item.external_id}: extent was never known, now {float(duration):.0f}s from the source")
        changed.append("extent")
    meta = dict(content.metadata or {})
    before = to_rows(meta.get("chapters") or [], content.extent)
    after = to_rows((getattr(item, "metadata", None) or {}).get("chapters") or [], content.extent)
    stamp = {REALIGN_CHECKED: datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
             REALIGN_OFFERED: None, REALIGN_DUE: None}
    if after != before:
        store.set_content_metadata(content.id, {"chapters": (item.metadata or {}).get("chapters") or [], **stamp})
        record_described(store, content.id)
        log(f"  {item.external_id}: chapters {len(before)} -> {len(after)} at the source; "
            f"`chapters` and what follows it re-run")
        changed.append("chapters")
    else:
        store.set_content_metadata(content.id, stamp)
        if "extent" in changed:
            # Chapters unchanged, but they were cut with no end for the last one.
            record_described(store, content.id)
    return changed


def admit_described(store, sources, source: dict, item) -> tuple[int, int | None]:
    """A node read an entry the host could not: admit it exactly as a walk would,
    and raise the source's standing request for it, if any.
    -> (content id, request id or None)"""
    from .adapters.sources import for_uri

    src = for_uri(sources, source["uri"])
    collection = src.collection_for(source["uri"]) if src is not None else None
    collection_id = store.upsert_collection(collection) if collection else None
    cid = admit(store, source, collection_id, item)
    request_id = None
    if source.get("capabilities"):
        request_id = store.create_request(
            source["capabilities"], [cid],
            priority=int(source.get("priority") or 0),
            note=f"source {source['id']}: {source['uri']} (read by a node)")
    return cid, request_id


def claim_uri(sources, uri: str) -> tuple[str, str | None] | None:
    """(kind, default content_type) for whichever adapter handles `uri`, or None.

    Asked before anything is written, so a source row is never one nothing can
    walk. The caller may override the default type.
    """
    from .adapters.sources import for_uri

    src = for_uri(sources, uri)
    if src is None:
        return None
    kind = src.kind_of(uri) if hasattr(src, "kind_of") else "catalogue"
    return kind, getattr(src, "content_type", None)

def _kind(src, reason: str) -> str:
    """What the ADAPTER makes of a failure reason; "error" when it has no opinion.
    Guarded: a classifier that raises must not fail a whole walk."""
    fn = getattr(src, "classify", None)
    if fn is None:
        return "error"
    try:
        return str(fn(reason) or "error")
    except Exception:                       # noqa: BLE001 -- a classifier is
        return "error"                      # advice, never a gate


def _walk(src, source: dict, known: set):
    """Yield the source's items, newest first, paying for metadata as late as
    possible: an adapter with `list_ids` + `fetch_one` is diffed against `known`
    first, so a catalogued id costs no fetch."""
    # `callable`, not `hasattr`: an adapter declaring `list_ids = None` to opt
    # out passes hasattr and then raises when called. Catalogues only: a single
    # work's flat listing is a different request with a different failure mode.
    if source["kind"] != "catalogue" \
            or not (callable(getattr(src, "list_ids", None))
                    and callable(getattr(src, "fetch_one", None))):
        yield from src.resolve(source["uri"])
        return
    # The listing with titles where the adapter has one, so a refused per-video
    # read still leaves the walk knowing what it saw.
    entries = getattr(src, "list_entries", None)
    listed = (entries(source["uri"]) if callable(entries)
              else [{"external_id": e} for e in src.list_ids(source["uri"])])
    for entry in listed:
        ext = entry["external_id"]
        if ext in known:
            # The listing's free duration: the only cheap way to notice a re-cut source.
            yield _Known(ext, duration_s=entry.get("duration_s"),
                         title=entry.get("title"),
                         availability=entry.get("availability"))
            continue
        try:
            item = src.fetch_one(ext)
        except Exception as exc:               # noqa: BLE001 -- reported, not raised
            # Could-not-look is not is-not-there: carried out so the drain reports it,
            # and not raised, because one deleted video must not abort the walk.
            yield _Failed(ext, str(exc), _kind(src, str(exc)),
                          title=entry.get("title"), duration_s=entry.get("duration_s"),
                          uri=_uri_for(src, ext))
            continue
        if item is None:
            yield _Failed(ext, "yt-dlp returned nothing usable",
                          title=entry.get("title"), duration_s=entry.get("duration_s"),
                          uri=_uri_for(src, ext))
            continue
        yield item


def realign(store, item, held: dict, log=print) -> list[str]:
    """Bring a content we already hold back into line with its source: the title
    and the entitlement, which the flat listing carries for free. Not thumbnails
    or chapters, which need a per-video read (see `realign_described`).
    Returns what it changed."""
    content_id = (held.get(item.external_id) or (None,))[0]
    if content_id is None:
        return []
    changed = []

    title = (getattr(item, "title", None) or "").strip()
    if title and callable(getattr(store, "get_content", None)):
        content = store.get_content(content_id)
        # Compared, not written blindly: a listing without a title must not blank the
        # row, and an unchanged title must not cost a write.
        if content is not None and (content.title or "") != title \
                and not (content.metadata or {}).get(TITLE_SET):
            store.set_content_title(content_id, title)
            log(f"  renamed {item.external_id}: "
                f"{content.title!r} -> {title!r}")
            changed.append("title")

    want = getattr(item, "availability", None)
    if want is not None and callable(getattr(store, "set_entitlement", None)):
        # An ABSENT availability says neither, and is left alone above.
        now = "members" if str(want).lower() in ENTITLED_ONLY else None
        content = store.get_content(content_id)
        if content is not None and (content.entitlement or None) != now:
            store.set_entitlement(content_id, now)
            log(f"  {item.external_id} is now "
                + ("members-only, off the website" if now else "public again"))
            changed.append("entitlement")
    return changed


def _recut(store, source: dict, item, held: dict, log) -> dict | None:
    """A known entry whose source is now SHORTER than the media we hold. Returns
    the finding, or None.

    `extent` is deliberately NOT updated here: it describes the media we HOLD,
    and moving it to the source's length would make the next walk see agreement
    and forget the re-cut. The source's length rides in the marker, where
    acquisition can verify the download against it.
    """
    content_id, extent = held.get(item.external_id, (None, None))
    if content_id is None:
        return None
    missing = missing_seconds(extent, item.duration_s)
    if missing is None:
        return None
    content = store.get_content(content_id)
    if content is None:
        return None

    source_s = float(item.duration_s)
    seen = (content.metadata or {}).get(RECUT_KEY) or {}
    if seen.get("source_s") == source_s:
        # Already recorded against this exact length; saying it again would raise a
        # fresh request per walk.
        return None

    finding = {"external_id": item.external_id, "content_id": content_id,
             "held_s": float(extent), "source_s": source_s,
             "missing_s": round(missing, 2)}
    store.set_content_metadata(content_id, {RECUT_KEY: {
        "detected_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **{k: finding[k] for k in ("held_s", "source_s", "missing_s")}}})

    # A repair is a purchase once the content has been read: readings match
    # divisions by exact span, so a re-cut makes every later reading unrecognised
    # and re-bought. A read content is flagged for a human instead (the paid cap).
    bought = sum(1 for r in store.readings_for(content_id)
                 if (r.get("reading") or "").strip())
    if bought or not source.get("capabilities"):
        finding["action"] = "flagged"
        why = (f"{bought} readings would be re-bought" if bought
               else "the source asks for no capabilities")
        log(f"  RE-CUT {item.external_id}: {missing:.0f}s missing from the "
            f"source: flagged, not repaired ({why})")
        return finding

    # `media_path` only, never `media_key`: the key is the only pointer to bytes we
    # still hold, and the refetch can fail. `normalize` overwrites the key when new
    # bytes verify.
    store.set_media_path(content_id, None)
    store.create_request(
        source["capabilities"], [content_id],
        priority=int(source.get("priority") or 0),
        note=f"re-cut: {missing:.0f}s missing from {item.external_id}")
    finding["action"] = "repairing"
    log(f"  RE-CUT {item.external_id}: {missing:.0f}s missing from the "
        f"source: refetching, and everything derived from it re-runs")
    return finding


def _uri_for(src, external_id: str) -> str | None:
    fn = getattr(src, "uri_for", None)
    try:
        return str(fn(external_id)) if callable(fn) else None
    except Exception:                          # noqa: BLE001 -- advice, never a gate
        return None


class _Known:
    """A listing entry we already hold, and how long the source says it is NOW.
    Never upserted."""

    __slots__ = ("external_id", "duration_s", "title", "availability")

    def __init__(self, external_id: str, duration_s: float | None = None,
                 title: str | None = None, availability: str | None = None):
        self.external_id = external_id
        # Carried, because `upsert_content` is never called for a known id, and it
        # COALESCEs anyway: it can fill a blank but never change a value.
        self.duration_s = duration_s
        self.title = title
        self.availability = availability


class _Failed:
    """A listing entry we could not read. NOT the same as one that is absent.

    `kind` ("refusal", "not_yet" or "error") is what the ADAPTER made of the
    reason: this module imports only `models` so it can walk any source.
    """

    __slots__ = ("external_id", "reason", "kind", "title", "duration_s", "uri")

    def __init__(self, external_id: str, reason: str, kind: str = "error",
                 title: str | None = None, duration_s: float | None = None,
                 uri: str | None = None):
        self.kind = kind
        self.external_id = external_id
        self.reason = reason
        # what the flat listing said, so a refused entry can be read from elsewhere
        self.title, self.duration_s, self.uri = title, duration_s, uri

