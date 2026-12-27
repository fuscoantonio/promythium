"""What a per-entity rollup means, with no SQL and no medium in it.

The rollup is keyed by observation modality, so the same arithmetic serves any
medium's channels:

    {"speech": {"contents": 120, "extent": {"seconds": 44100.0},
                "in_contents_with": {"face": 95}},
     "face":   {"contents": 90,  "extent": {"seconds": 3000.0}},
     "speech+face": {"contents": 85}}

  * A plain modality key: the contents the entity is asserted in through that
    channel, and their extent keyed by each content's own unit.
  * A combination key (sorted, `+`-joined) holds only `contents`, since an
    intersection of content sets has no extent. Differences and unions
    (inclusion-exclusion) are derived from it.
  * `in_contents_with`: asserted through this channel, in contents where that
    channel was observed at all. It tells "never on screen" from "in something
    with no pictures".

No modality or unit may be named in this file. `role` is, because a role is a
kind of claim, not a medium.
"""
from itertools import combinations
from typing import Any, Iterable, Mapping

#: Rollup names, as they appear in `rollup_state.rollup` (one row per rollup).
ENTITY_STATS = "entity_stats"

#: The ranked stretches an entity is part of. A separate rollup from
#: `entity_stats` because the two go stale for different reasons.
ENTITY_READINGS = "entity_readings"

#: Where each entity is named in the speech. Marked stale by the same writers
#: as the frequency rollups.
ENTITY_MENTIONS = "entity_mentions"

#: How often each word is said per content and per speaker.
WORD_COUNTS = "word_counts"

#: A frequency rollup is one row of `rollup_state` per kind, named like this,
#: so a kind can be stale, rebuilt or switched off on its own.
FREQUENCY_PREFIX = "entity_frequency:"


#: What an `entity_media` row is for; the writer refuses any other kind.
#: `portrait`: the crops that stand for a person, ranked at each entity_stats rebuild.
PORTRAIT = "portrait"
MEDIA_KINDS = (PORTRAIT,)


def frequency_rollup(kind: str) -> str:
    return FREQUENCY_PREFIX + str(kind)


#: The kinds this build knows how to count; a kind named in config that is not
#: here is an error at load time. `term` is the lowercased word from `word`.
FREQUENCY_KINDS = ("term",)


def enabled_frequency_kinds(cfg) -> tuple[str, ...]:
    """The kinds a deployment asked for, from `frequency.kinds` (kind -> bool).

    Nothing is on unless said so. An unknown kind raises, because "configured
    but never built" looks like an empty answer."""
    kinds = ((cfg.section("frequency") if cfg is not None else {}) or {}).get("kinds") or {}
    unknown = sorted(k for k in kinds if k not in FREQUENCY_KINDS)
    if unknown:
        raise ValueError(f"frequency.kinds names {unknown}; this build counts "
                         f"{list(FREQUENCY_KINDS)}")
    return tuple(k for k in FREQUENCY_KINDS if kinds.get(k))

#: The separator in a combination key. Modalities are sorted before joining, so
#: one intersection has exactly one name.
COMBINATION_SEP = "+"

#: The roles that place an entity in a content, as against saying something
#: about it. `mentioned` is excluded: a name said out loud is not an appearance.
PRESENCE_ROLES = ("speaker", "present", "depicted")


def combination_key(modalities: Iterable[str]) -> str:
    """The one name for the intersection of these modalities."""
    return COMBINATION_SEP.join(sorted(set(modalities)))


def presence_map(contents_by_modality: Mapping[str, set],
                 extents: Mapping[str, Mapping[str, float]] | None = None,
                 observable: Mapping[str, set] | None = None,
                 max_combination: int = 4) -> dict[str, Any]:
    """One entity's `presence`, from sets of content ids.

    `contents_by_modality`  modality -> the contents the entity is asserted in
                            through it.
    `extents`               modality -> unit -> extent summed over those
                            assertions. Omitted where a channel has no extent.
    `observable`            modality -> every content where that modality is
                            observed at all, by anyone. Only used for
                            `in_contents_with`.
    `max_combination`       how many channels an intersection key may name,
                            capping the 2**n subsets.

    Empty sets and intersections are left out rather than written as zero: an
    absent key says "not through that channel".
    """
    live = {m: set(cs) for m, cs in (contents_by_modality or {}).items() if cs}
    out: dict[str, Any] = {}
    for m, cs in sorted(live.items()):
        entry: dict[str, Any] = {"contents": len(cs)}
        by_unit = {u: float(x) for u, x in ((extents or {}).get(m) or {}).items() if x}
        if by_unit:
            entry["extent"] = by_unit
        with_channel = {}
        for other, obs in sorted((observable or {}).items()):
            if other == m:
                continue
            n = len(cs & set(obs))
            if n:
                with_channel[other] = n
        if with_channel:
            entry["in_contents_with"] = with_channel
        out[m] = entry
    names = sorted(live)
    for size in range(2, min(len(names), max(2, max_combination)) + 1):
        for combo in combinations(names, size):
            shared = set.intersection(*(live[m] for m in combo))
            if shared:
                out[combination_key(combo)] = {"contents": len(shared)}
    return out


def contents_through(presence: Mapping[str, Any], *modalities: str) -> int:
    """How many contents an entity is in through any of these channels, by
    inclusion-exclusion over the keys `presence_map` wrote. A missing key is an
    empty set.
    """
    live = [m for m in dict.fromkeys(modalities) if m in presence]
    total = 0
    for size in range(1, len(live) + 1):
        sign = 1 if size % 2 else -1
        for combo in combinations(live, size):
            key = combo[0] if size == 1 else combination_key(combo)
            got = presence.get(key) or {}
            total += sign * int(got.get("contents") or 0)
    return total


def extent_through(presence: Mapping[str, Any], unit: str, *modalities: str) -> float:
    """The extent, in one unit, summed over these channels.

    No inclusion-exclusion: two channels' extents over the same content are
    different measurements, so they add.

    The caller must not pass two anchors on the same channel: a diarized turn
    and the transcript segment cut from it (`speech` and `voice`) cover the same
    audio, so adding them counts every hour twice.
    """
    total = 0.0
    for m in dict.fromkeys(modalities):
        got = (presence.get(m) or {}).get("extent") or {}
        total += float(got.get(unit) or 0.0)
    return total


def fold_entity_clusters(rows) -> list:
    """(cluster, method) rows -> one entry per cluster, widest date span first
    (a cluster spanning many years is unlikely to be one person).

    Here rather than in either adapter so the two dialects cannot disagree.
    """
    out: dict = {}
    for r in rows:
        cid = int(r["cluster_id"])
        e = out.setdefault(cid, {"cluster_id": cid, "observations": 0,
                                 "works": 0, "first": None, "last": None,
                                 "methods": {}})
        n = int(r["observations"])
        e["observations"] += n
        e["works"] = max(e["works"], int(r["works"]))
        for key, val in (("first", r["first_at"]), ("last", r["last_at"])):
            got = e[key]
            if val and (got is None or (val < got if key == "first" else val > got)):
                e[key] = val
        e["methods"][str(r["method"])] = {
            "observations": n,
            # `is None`, not `or`: a confidence of 0.0 is a real measurement
            "lo": None if r["lo"] is None else round(float(r["lo"]), 3),
            "hi": None if r["hi"] is None else round(float(r["hi"]), 3)}
    for e in out.values():
        e["years"] = (int(e["last"][:4]) - int(e["first"][:4])
                      if e["first"] and e["last"] else 0)
    return sorted(out.values(),
                  key=lambda e: (-e["years"], -e["observations"]))


def bookends_from(rows: Iterable[Mapping[str, Any]],
                  floor_s: float = 0.0) -> dict[str, dict[str, Any]]:
    """{modality: {"first": row, "last": row}} from gated (content, modality)
    extents.

    Here so the two dialects cannot drift on what counts as being in a content.
    The floor applies only where the unit is seconds: a content measured in
    pages has no seconds to compare. Rows arrive ordered by `published_at`, so
    first and last are the ends of each channel's list.
    """
    out: dict[str, dict[str, Any]] = {}
    for r in rows:
        unit = str(r.get("extent_unit") or "")
        extent = r.get("extent")
        if unit == "seconds" and floor_s > 0:
            # a genuine 0.0 extent is a measurement and must be judged by the floor
            if float(extent or 0.0) < float(floor_s):
                continue
        row = {"external_id": r.get("external_id"), "title": r.get("title"),
               "published_at": r.get("published_at"),
               "at": float(r.get("at") or 0.0),
               "extent": None if extent is None else float(extent)}
        side = out.setdefault(str(r.get("modality")), {})
        side.setdefault("first", row)
        side["last"] = row
    return out


def fold(rows: Iterable[Mapping[str, Any]],
         content_meta: Mapping[int, Mapping[str, Any]],
         names: Mapping[int, str],
         observable: Mapping[str, set] | None = None,
         alongside_limit: int = 12) -> dict[int, dict[str, Any]]:
    """`(eid, modality, cid, extent, at)` rows -> one rollup per entity.

    `content_meta`  cid -> {external_id, title, published_at, extent_unit}.
    `names`         the entities that exist. An id absent from it is dropped,
                    because a row for an unknown entity fails the foreign key.
    `observable`    modality -> every content where it is observed at all.

    `content_count` is the union over channels: the contents an entity is in
    at all.
    """
    sets: dict[int, dict[str, set]] = {}
    extents: dict[int, dict[str, dict[str, float]]] = {}
    at: dict[tuple[int, int], float] = {}
    for r in rows:
        eid, mod, cid = int(r["eid"]), str(r["modality"]), int(r["cid"])
        sets.setdefault(eid, {}).setdefault(mod, set()).add(cid)
        unit = str((content_meta.get(cid) or {}).get("extent_unit") or "")
        if unit and r.get("extent") is not None:
            per = extents.setdefault(eid, {}).setdefault(mod, {})
            per[unit] = per.get(unit, 0.0) + float(r["extent"] or 0.0)
        if r.get("at") is not None:
            key = (eid, cid)
            got = at.get(key)
            if got is None or float(r["at"]) < got:
                at[key] = float(r["at"])
    contents = {eid: set().union(*by.values()) if by else set()
                for eid, by in sets.items()}
    # who shares a content with whom, from the same sets rather than a self-join
    per_content: dict[int, set] = {}
    for eid, cids in contents.items():
        for cid in cids:
            per_content.setdefault(cid, set()).add(eid)

    def _appearance(eid: int, cid: int) -> dict[str, Any]:
        meta = content_meta.get(cid) or {}
        return {"external_id": meta.get("external_id"), "title": meta.get("title"),
                "published_at": meta.get("published_at"),
                "at": float(at.get((eid, cid), 0.0))}

    out: dict[int, dict[str, Any]] = {}
    for eid in sorted(set(sets) & set(names)):
        cids = contents.get(eid) or set()
        dated = sorted((c for c in cids
                        if (content_meta.get(c) or {}).get("published_at")),
                       key=lambda c: (content_meta[c]["published_at"], c))
        years: dict[str, int] = {}
        for c in dated:
            y = str(content_meta[c]["published_at"])[:4]
            years[y] = years.get(y, 0) + 1
        shared: dict[int, int] = {}
        for c in cids:
            for other in per_content.get(c, ()):
                if other != eid and other in names:
                    shared[other] = shared.get(other, 0) + 1
        alongside = [{"name": names[o], "content_count": n}
                     for o, n in sorted(shared.items(),
                                        key=lambda kv: (-kv[1], names[kv[0]]))
                     ][:alongside_limit]
        out[eid] = {
            "content_count": len(cids),
            "presence": presence_map(sets.get(eid) or {}, extents.get(eid),
                                     observable),
            "first_appearance": _appearance(eid, dated[0]) if dated else None,
            "last_appearance": _appearance(eid, dated[-1]) if dated else None,
            "by_year": [{"year": y, "content_count": n}
                        for y, n in sorted(years.items())],
            "alongside": alongside,
        }
    return out


def empty() -> dict[str, Any]:
    """The rollup of somebody with nothing recorded, so no caller invents its own zero."""
    return {"content_count": 0, "presence": {}, "first_appearance": None,
            "last_appearance": None, "by_year": [], "alongside": []}
