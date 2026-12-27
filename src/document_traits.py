"""Findings by trait in a document (#47, #49): the video's, a page at a time.

A UNIT is what one request judges: a page of a PDF, or for a text file a run of
passages of about a page. A hit is kept only when its quote is found inside one
of the unit's passages, and the moment is that passage: its character offsets
and its page. Stored beside the video's moments (modality `moment`), so the same
route serves them; told apart by `locator_type` `char_offset`. Pure: no store,
no I/O.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Iterable

from . import moment_traits as mt
from .models import Observation

#: Part of every version: the document prompt is not the video's.
PROMPT_VERSION = "d1"
#: A text file's unit: passages up to about this many characters, a page's worth.
UNIT_CHARS = 4000


def trait_version(trait: dict) -> str:
    asked = [trait["slug"], trait["name"], trait["definition"]]
    return f"{PROMPT_VERSION}:{hashlib.sha256(json.dumps(asked).encode()).hexdigest()[:12]}"


def units(passages: list[dict]) -> list[dict]:
    """{key, page, passages}: one per page where passages have pages, else runs of
    passages up to UNIT_CHARS. `key` is the unit's character range, which is
    what a marker and a refusal are filed under."""
    groups: list[list[dict]] = []
    if any(p.get("page") for p in passages):
        by: dict[int, list[dict]] = {}
        for p in passages:
            if p.get("page"):
                by.setdefault(int(p["page"]), []).append(p)
        groups = [by[n] for n in sorted(by)]
    else:
        run, size = [], 0
        for p in passages:
            if run and size + len(p["text"]) > UNIT_CHARS:
                groups.append(run)
                run, size = [], 0
            run.append(p)
            size += len(p["text"])
        if run:
            groups.append(run)
    return [{"key": (int(g[0]["start"]), int(g[-1]["end"])), "page": g[0].get("page"),
             "passages": g} for g in groups if any(p["text"].strip() for p in g)]


def render(unit: dict) -> str:
    return "\n\n".join(f"[p={i}] {p['text']}" for i, p in enumerate(unit["passages"], 1))


def unit_ref(key: tuple[int, int]) -> str:
    return f"{key[0]}:{key[1]}"


def parse_ref(ref: str | None) -> tuple[int, int] | None:
    try:
        a, b = str(ref).split(":")
        return int(a), int(b)
    except (TypeError, ValueError):
        return None


def place(quote: str, passages: list[dict], norm) -> dict | None:
    """The passage the quote is in, or None when it is not verbatim in one."""
    q = norm(quote or "")
    if not q:
        return None
    return next((p for p in passages if q in norm(p["text"])), None)


def keep(hits: Iterable[Any], unit: dict, slugs: set[str], norm) -> tuple[list[dict], dict]:
    """-> (kept, counts of what was dropped and why), as the video's `keep`."""
    kept, dropped = [], {"unknown": 0, "cool": 0, "unquoted": 0}
    for h in hits:
        if h.trait not in slugs:
            dropped["unknown"] += 1
            continue
        if not 3 <= int(h.heat) <= 5 or not (h.why or "").strip():
            dropped["cool"] += 1
            continue
        p = place(h.quote, unit["passages"], norm)
        if p is None:
            dropped["unquoted"] += 1
            continue
        kept.append({"trait": h.trait, "heat": int(h.heat), "why": h.why.strip(),
                     "quote": h.quote.strip(), "start": int(p["start"]), "end": int(p["end"]),
                     "page": p.get("page")})
    return kept, dropped


def hit_row(content_id: int, hit: dict, key: tuple[int, int], ver: str,
            model: str | None, run_id: int) -> Observation:
    return Observation(id=None, content_id=content_id, locator_type="char_offset",
                       start_pos=float(hit["start"]), end_pos=float(hit["end"]),
                       modality=mt.MODALITY, evidence_type=mt.HIT, text=hit["why"],
                       evidence={"trait": hit["trait"], "heat": hit["heat"], "quote": hit["quote"],
                                 "page": hit.get("page"), "unit": list(key), "version": ver,
                                 "model": model},
                       produced_by_run_id=run_id)


def unit_row(content_id: int, key: tuple[int, int], traits: dict[str, str], page: int | None,
             model: str | None, run_id: int, found: int, pictures: int) -> Observation:
    """`traits`: slug -> the version each trait on this unit was judged at."""
    return Observation(id=None, content_id=content_id, locator_type="char_offset",
                       start_pos=float(key[0]), end_pos=float(key[1]), modality=mt.MODALITY,
                       evidence_type=mt.STRETCH,
                       evidence={"traits": dict(traits), "page": page, "model": model,
                                 "found": found, "pictures": pictures},
                       produced_by_run_id=run_id)


def unit_of(row: Any) -> tuple[int, int]:
    if row.evidence_type == mt.STRETCH:
        return int(row.start_pos), int(row.end_pos)
    a, b = (row.evidence or {}).get("unit") or (row.start_pos, row.end_pos)
    return int(a), int(b)


def done_by_unit(rows, traits: list[dict]) -> dict[tuple[int, int], set[str]]:
    """unit -> the asked traits it was judged for at their current version."""
    current = {t["slug"]: trait_version(t) for t in traits}
    out: dict[tuple[int, int], set[str]] = {}
    for r in rows:
        ev = r.evidence or {}
        if r.evidence_type == mt.STRETCH and isinstance(ev.get("traits"), dict):
            out.setdefault(unit_of(r), set()).update(
                s for s, v in ev["traits"].items() if current.get(s) == v)
    return out


_QUOTES = {"\u201c": '"', "\u201d": '"', "\u2018": "'", "\u2019": "'"}


def locate(quote: str, text: str) -> tuple[int, int] | None:
    """Where the quote is in `text`, as offsets into `text` itself, matched as the
    quote check matches (curly quotes, case and runs of whitespace aside, the
    quote's own closing punctuation dropped). None when it is not there."""
    norm, at = [], []
    space = False
    for i, ch in enumerate(text):
        if ch.isspace():
            if not space and norm:
                norm.append(" "); at.append(i)
            space = True
            continue
        space = False
        norm.append(_QUOTES.get(ch, ch).lower()); at.append(i)
    q = " ".join(quote.translate(str.maketrans(_QUOTES)).lower().split()).rstrip(".,;:!?")
    hit = "".join(norm).find(q) if q else -1
    if hit < 0:
        return None
    return at[hit], at[hit + len(q) - 1] + 1


def cite(page: int | None, passage_no: int | None) -> str:
    """Where a finding is, as a reader finds it: its page, or for text with no
    pages its passage as the text view numbers them."""
    return f"p. {page}" if page else (f"\u00b6 {passage_no}" if passage_no else "")


def public(external_id: str, rows: Iterable[Any], ref, passages: list[dict] | None = None) -> dict:
    """Every finding of a document in reading order, each with its page. No
    merging or cap as for a video's: a passage is already one place. With the
    passages, a finding is its quote's own characters, the passage its context,
    and says where it is (`cite`)."""
    rows = list(rows)
    passages = sorted(passages or [], key=lambda p: p["start"])
    numbered = {int(p["start"]): (i, p) for i, p in enumerate(passages, 1)}
    judged = any(r.evidence_type == mt.STRETCH for r in rows)
    hits = []
    for r in rows:
        ev = r.evidence or {}
        if r.evidence_type != mt.HIT or not ev.get("trait"):
            continue
        start, end = float(r.start_pos), float(r.end_pos)
        no, passage = numbered.get(int(start), (None, None))
        hit = {"trait": ev["trait"], "heat": int(ev.get("heat") or 0), "why": r.text or "",
               "quote": ev.get("quote") or "", "who": None, "signals": ["said"],
               "start": start, "end": end, "passage_start": start, "passage_end": end,
               "page": ev.get("page"), "cite": cite(ev.get("page"), no), "version": ev.get("version")}
        span = locate(hit["quote"], passage["text"]) if passage else None
        if span:
            hit["start"], hit["end"] = float(passage["start"] + span[0]), float(passage["start"] + span[1])
        hits.append(hit)
    hits.sort(key=lambda m: (m["start"], -m["heat"], m["trait"]))
    moments = [{"ref": ref(external_id, m["start"]), **m, "learned": False} for m in hits]
    return {"external_id": external_id, "status": "ready" if judged else "not_asked",
            "traits": mt.analysed(rows, hits), "moments": moments}
