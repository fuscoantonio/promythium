"""moment_traits: what a research team would stop a video for, by the workspace's own
traits. The engine judges; this module builds what it is handed and keeps what comes
back.

Follows `section_activities`' rules: the quote must be verbatim, a refusal is recorded
and never re-sent, a pass that judged nothing is a failure, and a pass the account
stopped fails with the analyzer's own words so the dispatch surface holds paid work. The
unit is a stretch of about a minute of transcript lines with two stored keyframes (none
for a content that cannot carry a picture, judged as a recording, #51), and
the traits are the request's own (#33): promythium keeps no list of them.

Resumable per trait: every judged stretch leaves a marker naming each trait's version
(the prompt plus that trait), and the payload hands over only the stretches still
lacking one of the asked traits. A request may ask for some traits only.
"""
from __future__ import annotations

from datetime import datetime, timezone

from .. import media as media_mod
from .. import moment_traits as mt
from promythium_engine.types import MomentTraits, decode
from ..models import VIDEO, carries
from ..scheduler import account_stop
from .base import register_payload, register_persist
from .readings import is_refusal
from .section_activities import _norm

#: The capability's name since #49; its ledger stage is still `moment_traits`.
NAME = "trait_findings"
#: content.metadata key: the stretches a model refused, never re-sent to it.
REFUSED_KEY = "refused_moment_traits"


def lines_of(store, content) -> list[dict]:
    rows = store.segments_in_range(content.id, 0.0, float(content.extent or 0) + 1.0)
    return [{"t": float(r["start_pos"]), "who": r.get("speaker"), "text": r["text"] or ""}
            for r in rows if (r.get("text") or "").strip()]


def refused(content) -> set[tuple[float, float]]:
    out = set()
    for r in ((getattr(content, "metadata", None) or {}).get(REFUSED_KEY) or []):
        try:
            out.add((float(r["stretch"][0]), float(r["stretch"][1])))
        except (KeyError, TypeError, ValueError, IndexError):
            continue
    return out


def done_by_stretch(rows, traits: list[dict]) -> dict[tuple[float, float], dict[str, str]]:
    """stretch -> {slug: version} for the traits it was judged for at their current
    version, over every marker the stretch has."""
    current = {t["slug"]: mt.trait_version(t) for t in traits}
    legacy: dict = {}
    out: dict[tuple[float, float], dict[str, str]] = {}
    for r in rows:
        if r.evidence_type != mt.STRETCH:
            continue
        key = (float(r.start_pos), float(r.end_pos))
        for slug in mt.done_traits(r, traits, legacy):
            out.setdefault(key, {})[slug] = current[slug]
    return out


def asked_traits(params: dict | None) -> list[dict]:
    """The request's traits; none when it carries none (a standing instruction, a
    redo), which judges nothing rather than guessing at a list."""
    try:
        return mt.check_params(params)
    except ValueError:
        return []


def marks_by_stretch(rows) -> dict[tuple[float, float], dict[str, str]]:
    """stretch -> {slug: version} as each stretch's markers stored them, whatever
    the versions: kept as they were when a stretch is judged for other traits."""
    out: dict[tuple[float, float], dict[str, str]] = {}
    for r in rows:
        ev = r.evidence or {}
        if r.evidence_type == mt.STRETCH and isinstance(ev.get("traits"), dict):
            out.setdefault((float(r.start_pos), float(r.end_pos)), {}).update(ev["traits"])
    return out


def stored(store, content) -> list:
    return [row[0] for row in store.observations_for(
        content.id, modality=mt.MODALITY, with_embedding=False)]


def frame_urls(cfg, slug: str, content, start: float, private: bool = False) -> list[str]:
    """Where the stored keyframes for a stretch are, for the agent to place beside the
    engine. Empty when this deployment serves no frames: the stretch is then judged on
    its words.
    """
    every = float(cfg.section("frames").get("interval_s", 5))
    out = []
    for off in mt.FRAME_OFFSETS:
        key = media_mod.frame_key(slug, content.external_id,
                                  media_mod.frame_index(start + off, every))
        # a private workspace's frames: signed, and lasting the job's lease
        url = media_mod.image_url(cfg, key, private, expires_s=6 * 3600)
        if url:
            out.append(url)
    return out


def pending(store, content, params: dict | None = None) -> tuple[list[dict], list[dict]]:
    """(the traits asked, the stretches still lacking one of them)."""
    traits = asked_traits(params)
    if not traits:
        return [], []
    slugs = {t["slug"] for t in traits}
    done = done_by_stretch(stored(store, content), traits)
    skip = refused(content)
    return traits, [st for st in mt.stretches(lines_of(store, content), float(content.extent or 0))
                    if (st["start"], st["end"]) not in skip
                    and not slugs <= set(done.get((st["start"], st["end"]), {}))]


def is_document(content) -> bool:
    """Positions in characters: a document, judged a page at a time (#47)."""
    return getattr(content, "extent_unit", None) == "char_offset"


@register_payload(NAME)
def payload(store, cfg, content, params: dict | None = None) -> dict:
    """One capability, processed per medium (#49): a document's pages, else a
    video's stretches."""
    if is_document(content):
        from . import document_traits
        return document_traits.payload(store, cfg, content, params)
    return video_payload(store, cfg, content, params)


@register_persist(NAME)
def persist(store, cfg, content, run_id, body, log=print) -> None:
    if is_document(content):
        from . import document_traits
        return document_traits.persist(store, cfg, content, run_id, body, log)
    return video_persist(store, cfg, content, run_id, body, log)


def pictured(content) -> bool:
    """Whether its type can carry a picture; an unknown type is assumed to."""
    held = carries(getattr(content, "type", None))
    return held is None or VIDEO in held


def video_payload(store, cfg, content, params: dict | None = None) -> dict:
    traits, todo = pending(store, content, params)
    if not todo:
        return {}
    private = bool(store.workspace_metadata().get("private"))
    seen = pictured(content)
    items = []
    for st in todo:
        key = (st["start"], st["end"])
        items.append({"idx": len(items), "text": mt.render(st["lines"]),
                      "frames": frame_urls(cfg, store.workspace_slug, content, st["start"], private) if seen else [],
                      "ref": mt.stretch_ref(*key)})
    if not items:
        return {}
    return {"items": items, **({} if seen else {"medium": "audio"}),
            "traits": [{"slug": t["slug"], "name": t["name"], "definition": t["definition"]}
                       for t in traits],
            "version": {t["slug"]: mt.trait_version(t) for t in traits}}


def video_persist(store, cfg, content, run_id, body, log=print) -> None:
    if body is None:
        log(f"  {NAME}: nothing came back")
        return
    body = dict(body)
    # the versions the stretches were ASKED under, echoed by the agent: the only
    # record of which traits these are, since promythium keeps no list (#33)
    asked = body.pop("version", None)
    if not isinstance(asked, dict):
        log(f"  {NAME}: an answer without per-trait versions, from a payload before #8: dropped")
        asked = {}
    refs = body.pop("refs", None) or {}
    result = decode(body, MomentTraits)
    slugs = set(asked)
    before = stored(store, content)
    marks = marks_by_stretch(before)
    extent = float(content.extent or 0)
    lines = lines_of(store, content)
    new_rows, answered, kept_n = [], set(), 0
    dropped = {"unknown": 0, "cool": 0, "unquoted": 0}
    for item in result.items:
        key = mt.parse_ref(item.ref)
        if key is None:
            continue
        inside = [ln for ln in lines if key[0] <= ln["t"] < key[1]]
        kept, why = mt.keep(item.traits, inside, extent, slugs, _norm)
        for k, n in why.items():
            dropped[k] += n
        answered.add(key)
        kept_n += len(kept)
        new_rows += [mt.hit_row(content.id, h, key, asked[h["trait"]], result.model, run_id)
                     for h in kept]
        # one marker per stretch: the traits judged now, and those it already had
        new_rows.append(mt.stretch_row(content.id, key, {**marks.get(key, {}), **asked},
                                       result.model, run_id, len(kept), result.frames))
    if answered:
        # on a stretch judged again, its marker and the asked traits' moments are
        # replaced; every other trait's moments are kept, with the run that made them
        def replaced(r):
            if mt.stretch_of(r) not in answered:
                return False
            return r.evidence_type == mt.STRETCH or (r.evidence or {}).get("trait") in slugs
        keep_rows = [r for r in before if not replaced(r)]
        store.replace_observations(content.id, keep_rows + new_rows,
                                   modality=mt.MODALITY, run_id=run_id)
    refusals, others = [], []
    for idx, why in (result.failed or ()):
        key = mt.parse_ref(refs.get(str(idx))) if is_refusal(why) else None
        (refusals if key else others).append((key, why) if key else why)
    if refusals:
        at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        have = list((getattr(content, "metadata", None) or {}).get(REFUSED_KEY) or [])
        have += [{"stretch": list(key), "model": result.model or "",
                  "reason": (why or "")[:200], "at": at} for key, why in refusals]
        store.set_content_metadata(content.id, {REFUSED_KEY: have})
    if not answered and others:
        raise RuntimeError(f"judged none of {len(result.failed)} stretch(es): {others[0]}")
    stop = next((w for w in others if account_stop(w)), None)
    if stop:
        raise RuntimeError(f"judged {len(answered)} of {len(answered) + len(result.failed)} "
                           f"stretch(es), then the account stopped: {stop}")
    notes = [f"{n} dropped as {k}" for k, n in dropped.items() if n]
    if refusals:
        notes.append(f"{len(refusals)} stretch(es) refused, recorded and not re-sent")
    if others:
        notes.append(f"{len(others)} stretch(es) unjudged ({others[0]})")
    tail = f" ({'; '.join(notes)})" if notes else ""
    log(f"  {NAME} {kept_n} kept over {len(answered)} stretch(es), {result.frames} "
        f"frame(s) seen, {', '.join(sorted(slugs))} ({result.model}){tail}")
