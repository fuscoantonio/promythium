"""Moment traits: the moments a research team would stop a video for.

A TRAIT is a kind of moment in a client's own words, sent with the request
that asks for it (#33): promythium keeps no list of them. It may be what is
said, how it feels or what is on screen, so it is not an ACTIVITY. A MOMENT TRAIT is a stretch of one
content judged to carry a trait: heat 1 to 5, a line of why, and a verbatim
quote.

Every kept judgement is STORED, plus one marker per judged stretch naming the
version of each trait it was judged for, so no stretch is bought twice for a
trait whose definition has not changed. What is SERVED is chosen
at read time by `select`, so tuning it never buys anything again.

Stored under their own modality, NOT `analysis`: an analysis pass that
replaces its own rows must never be able to reach these. Pure: no store, no I/O.
"""
from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Iterable

from .models import Observation

MODALITY = "moment"
HIT = "trait"                 # one kept judgement
STRETCH = "stretch"           # one judged stretch, found something or not
SIGNALS = ("said", "sound", "picture")
SLUG = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,38}[a-z0-9])?$")

#: Part of every version: a new prompt wording is a new purchase.
PROMPT_VERSION = "v1"
#: Stretch length and step: overlapping, so a moment on a boundary is seen
#: whole by one of the two.
STRETCH_S, STEP_S = 60.0, 30.0
#: Seconds into a stretch at which a frame is shown.
FRAME_OFFSETS = (15.0, 45.0)
#: A moment trait runs from LEAD_S before its quote's line to SPAN_S after.
LEAD_S, SPAN_S = 3.0, 45.0
MERGE_S = 40.0
KEEP_EVERY_S = 240.0


def check_traits(traits: Iterable[dict]) -> list[dict]:
    out, seen = [], set()
    for i, raw in enumerate(traits):
        slug = str(raw.get("slug") or "")
        if not SLUG.match(slug):
            raise ValueError(f"trait {i}: slug must be lowercase letters, digits "
                             f"and hyphens, not {slug!r}")
        if slug in seen:
            raise ValueError(f"trait {i}: '{slug}' is declared twice")
        seen.add(slug)
        name = str(raw.get("name") or "").strip()
        definition = str(raw.get("definition") or "").strip()
        if not name or not definition:
            raise ValueError(f"trait '{slug}': a name and a definition are both required")
        # how a trait is drawn (a colour, a short label) is the caller's and not kept here
        out.append({"slug": slug, "name": name, "definition": definition})
    return out


def version(traits: Iterable[dict]) -> str:
    """One hash over a whole trait list: how a stretch was marked before each
    trait had its own version, kept to recognise those marks."""
    asked = sorted(([t["slug"], t["name"], t["definition"]] for t in traits))
    digest = hashlib.sha256(json.dumps(asked).encode()).hexdigest()[:12]
    return f"{PROMPT_VERSION}:{digest}"


def trait_version(trait: dict) -> str:
    """What one trait was judged under: the prompt and the trait as the judge
    reads it (never the colour). Editing one trait re-buys only that trait."""
    asked = [trait["slug"], trait["name"], trait["definition"]]
    digest = hashlib.sha256(json.dumps(asked).encode()).hexdigest()[:12]
    return f"{PROMPT_VERSION}:{digest}"


#: Above this many traits a whole-list mark is matched against the full list only.
LEGACY_SEARCH_MAX = 12


def legacy_traits(ver: str | None, declared: list[dict]) -> set[str]:
    """The declared traits a whole-list mark was made under: the subset whose
    hash is that mark, since traits may have been added since. Empty when none is."""
    if not ver:
        return set()
    n = len(declared)
    if n > LEGACY_SEARCH_MAX:
        return {t["slug"] for t in declared} if version(declared) == ver else set()
    for size in range(n, 0, -1):
        for mask in range(1 << n):
            if bin(mask).count("1") != size:
                continue
            subset = [t for i, t in enumerate(declared) if mask >> i & 1]
            if version(subset) == ver:
                return {t["slug"] for t in subset}
    return set()


def done_traits(row: Any, declared: list[dict], legacy: dict | None = None) -> set[str]:
    """The declared traits a stretch row says were judged at their current version."""
    ev = row.evidence or {}
    current = {t["slug"]: trait_version(t) for t in declared}
    if isinstance(ev.get("traits"), dict):
        return {s for s, v in ev["traits"].items() if current.get(s) == v}
    ver = ev.get("version")
    if legacy is None:
        return legacy_traits(ver, declared)
    if ver not in legacy:
        legacy[ver] = legacy_traits(ver, declared)
    return legacy[ver]


def check_params(params: dict | None) -> list[dict]:
    """A request's traits, the traits themselves: each a slug, a name and a
    definition. Promythium keeps no list to look a slug up in (#33)."""
    asked = (params or {}).get("traits")
    if not isinstance(asked, list) or not asked:
        raise ValueError("moment_traits needs the traits to look for: params.moment_traits.traits, "
                         "a non-empty list of {slug, name, definition}")
    if not all(isinstance(t, dict) for t in asked):
        raise ValueError("moment_traits.traits are the traits themselves, each {slug, name, definition}, "
                         "not their slugs: promythium keeps no list of traits")
    return check_traits(asked)


def stretches(lines: list[dict], extent: float) -> list[dict]:
    """Overlapping stretches over a content, each with its lines ({t, who,
    text}); a stretch with no words is skipped."""
    out, s = [], 0.0
    while s < extent:
        e = min(extent, s + STRETCH_S)
        inside = [ln for ln in lines if s <= ln["t"] < e]
        if inside:
            out.append({"start": s, "end": e, "lines": inside})
        s += STEP_S
    return out


def render(lines: list[dict]) -> str:
    return "\n".join(f"[t={int(ln['t'])}] {ln.get('who') or 'Speaker'}: {ln['text']}"
                     for ln in lines)


def stretch_ref(start: float, end: float) -> str:
    return f"{start:.2f}:{end:.2f}"


def parse_ref(ref: str | None) -> tuple[float, float] | None:
    try:
        a, b = str(ref).split(":")
        return float(a), float(b)
    except (TypeError, ValueError):
        return None


def place(quote: str, lines: list[dict], norm) -> dict | None:
    """The line the quote STARTS in, or None when the quote is not verbatim in
    these lines."""
    # normalised as ONE text: a line normalised alone loses the comma it ends
    # on, and a quote running across it into the next line is never found
    texts = [ln["text"] for ln in lines]
    joined = norm(" ".join(texts))
    q = norm(quote)
    at = joined.find(q) if q else -1
    if at < 0:
        return None
    starts = [len(norm(" ".join(texts[:k]))) for k in range(len(texts))]
    return lines[max(k for k, st in enumerate(starts) if st <= at)]


def keep(hits: Iterable[Any], lines: list[dict], extent: float, slugs: set[str],
         norm) -> tuple[list[dict], dict]:
    """-> (kept, counts of what was dropped and why)."""
    kept, dropped = [], {"unknown": 0, "cool": 0, "unquoted": 0}
    for h in hits:
        if h.trait not in slugs:
            dropped["unknown"] += 1
            continue
        if not 3 <= int(h.heat) <= 5 or not (h.why or "").strip():
            dropped["cool"] += 1
            continue
        line = place(h.quote or "", lines, norm)
        if line is None:
            dropped["unquoted"] += 1
            continue
        start = max(0.0, float(line["t"]) - LEAD_S)
        kept.append({"trait": h.trait, "heat": int(h.heat), "why": h.why.strip(),
                     "quote": h.quote.strip(), "who": line.get("who"),
                     "start": start, "end": min(extent, start + SPAN_S),
                     "signals": ["said"]})
    return kept, dropped


def select(hits: list[dict], extent: float) -> list[dict]:
    merged: list[dict] = []
    for m in sorted(hits, key=lambda m: (-m["heat"], m["start"])):
        if any(o["trait"] == m["trait"] and abs(o["start"] - m["start"]) < MERGE_S
               for o in merged):
            continue
        merged.append(m)
    cap = max(1, int(float(extent or 0) // KEEP_EVERY_S))
    out, per = [], {}
    for m in merged:
        if per.get(m["trait"], 0) < cap:
            out.append(m)
            per[m["trait"]] = per.get(m["trait"], 0) + 1
    return sorted(out, key=lambda m: (-m["heat"], m["start"]))


def hit_row(content_id: int, hit: dict, stretch: tuple[float, float], ver: str,
            model: str | None, run_id: int) -> Observation:
    return Observation(id=None, content_id=content_id, locator_type="seconds",
                       start_pos=hit["start"], end_pos=hit["end"], modality=MODALITY,
                       evidence_type=HIT, text=hit["why"],
                       evidence={"trait": hit["trait"], "heat": hit["heat"],
                                 "quote": hit["quote"], "who": hit.get("who"),
                                 "signals": list(hit.get("signals") or []),
                                 "stretch": list(stretch), "version": ver, "model": model},
                       produced_by_run_id=run_id)


def stretch_row(content_id: int, stretch: tuple[float, float], traits: dict[str, str],
                model: str | None, run_id: int, found: int, frames: int) -> Observation:
    """`traits`: slug -> the version each trait on this stretch was judged at."""
    return Observation(id=None, content_id=content_id, locator_type="seconds",
                       start_pos=stretch[0], end_pos=stretch[1], modality=MODALITY,
                       evidence_type=STRETCH,
                       evidence={"traits": dict(traits), "model": model, "found": found,
                                 "frames": frames},
                       produced_by_run_id=run_id)


def stretch_of(row: Any) -> tuple[float, float]:
    """The stretch a stored row belongs to: its own span for a marker, the one
    it was judged in for a hit."""
    if row.evidence_type == STRETCH:
        return float(row.start_pos), float(row.end_pos)
    a, b = (row.evidence or {}).get("stretch") or (row.start_pos, row.end_pos)
    return float(a), float(b)


def public(external_id: str, rows: Iterable[Any], extent: float | None, ref) -> dict:
    """Every moment stored, each with its trait's slug and version: which traits
    to show is the client's to decide, since the list is the client's (#33)."""
    rows = list(rows)
    judged = any(r.evidence_type == STRETCH for r in rows)
    hits = []
    for r in rows:
        ev = r.evidence or {}
        if r.evidence_type != HIT or not ev.get("trait"):
            continue
        hits.append({"trait": ev["trait"], "heat": int(ev.get("heat") or 0),
                     "why": r.text or "", "quote": ev.get("quote") or "",
                     "who": ev.get("who"), "signals": list(ev.get("signals") or []),
                     "start": float(r.start_pos), "end": float(r.end_pos),
                     "version": ev.get("version")})
    moments = [{"ref": ref(external_id, m["start"]), **m, "learned": False}
               for m in select(hits, extent or 0.0)]
    return {"external_id": external_id, "status": "ready" if judged else "not_asked",
            "traits": analysed(rows, hits), "moments": moments}


def analysed(rows: list, hits: list[dict]) -> list[str]:
    """The slugs, sorted, that a judged stretch of this content was asked for at
    any version, and those of any moment found: what a review screen draws
    (#27). A whole-list mark from before per-trait marks names no slugs, so its
    traits show through their moments only."""
    asked: set[str] = {h["trait"] for h in hits}
    for r in rows:
        ev = r.evidence or {}
        if r.evidence_type == STRETCH and isinstance(ev.get("traits"), dict):
            asked |= set(ev["traits"])
    return sorted(asked)
