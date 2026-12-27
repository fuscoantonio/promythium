"""document_traits: moments by trait in a document, a page at a time (#47).

The video stage's rules (`moment_traits`): the quote must be verbatim, a refusal is
recorded and never re-sent, a pass that judged nothing is a failure, and an account
stop fails with the analyzer's own words. The engine call is the video's, with the
unit's passages as the text, its page as the frame, and `medium: "document"`, so the
engine judges them in its document frame (#49). The branch `trait_findings` takes
for a document; it registers nothing of its own.
"""
from __future__ import annotations

from datetime import datetime, timezone

from .. import document_traits as dt
from .. import media as media_mod
from .. import moment_traits as mt
from promythium_engine.types import MomentTraits, decode
from ..scheduler import account_stop
from .documents import PASSAGE
from .moment_traits import asked_traits, stored
from .readings import is_refusal
from .section_activities import _norm

NAME = "trait_findings"
REFUSED_KEY = "refused_document_traits"


def passages_of(store, content) -> list[dict]:
    rows = [o for o, _v, _w in store.observations_for(content.id, modality="text", with_embedding=False)
            if o.evidence_type == PASSAGE]
    return [{"start": int(o.start_pos), "end": int(o.end_pos), "text": o.text or "",
             "page": (o.locator or {}).get("page")} for o in sorted(rows, key=lambda o: o.start_pos)]


def refused(content) -> set[tuple[int, int]]:
    out = set()
    for r in ((getattr(content, "metadata", None) or {}).get(REFUSED_KEY) or []):
        try:
            out.add((int(r["unit"][0]), int(r["unit"][1])))
        except (KeyError, TypeError, ValueError, IndexError):
            continue
    return out


def pending(store, content, params: dict | None = None) -> tuple[list[dict], list[dict]]:
    """(the traits asked, the units still lacking one of them)."""
    traits = asked_traits(params)
    if not traits:
        return [], []
    slugs = {t["slug"] for t in traits}
    done = dt.done_by_unit(stored(store, content), traits)
    skip = refused(content)
    return traits, [u for u in dt.units(passages_of(store, content))
                    if u["key"] not in skip and not slugs <= done.get(u["key"], set())]


def page_urls(cfg, slug: str, content, page: int | None, private: bool) -> list[str]:
    """Where a unit's page picture is, for the agent to place beside the engine. None
    for a text file, or where no picture is served: the unit is judged on its words."""
    if not page:
        return []
    url = media_mod.image_url(cfg, media_mod.page_key(slug, content.external_id, page),
                              private, expires_s=6 * 3600)
    return [url] if url else []


def payload(store, cfg, content, params: dict | None = None) -> dict:
    traits, todo = pending(store, content, params)
    if not todo:
        return {}
    private = bool(store.workspace_metadata().get("private"))
    items = [{"idx": i, "text": dt.render(u),
              "frames": page_urls(cfg, store.workspace_slug, content, u["page"], private),
              "ref": dt.unit_ref(u["key"])} for i, u in enumerate(todo)]
    return {"items": items, "medium": "document",
            "traits": [{"slug": t["slug"], "name": t["name"], "definition": t["definition"]}
                       for t in traits],
            "version": {t["slug"]: dt.trait_version(t) for t in traits}}


def persist(store, cfg, content, run_id, body, log=print) -> None:
    if body is None:
        log(f"  {NAME}: nothing came back")
        return
    body = dict(body)
    asked = body.pop("version", None)
    if not isinstance(asked, dict) or not asked:
        raise RuntimeError(f"{NAME}: an answer without per-trait versions")
    refs = body.pop("refs", None) or {}
    result = decode(body, MomentTraits)
    slugs = set(asked)
    before = stored(store, content)
    marks: dict[tuple[int, int], dict] = {}
    for r in before:
        ev = r.evidence or {}
        if r.evidence_type == mt.STRETCH and r.locator_type == "char_offset" \
                and isinstance(ev.get("traits"), dict):
            marks.setdefault(dt.unit_of(r), {}).update(ev["traits"])
    by_key = {u["key"]: u for u in dt.units(passages_of(store, content))}
    new_rows, answered, kept_n = [], set(), 0
    dropped = {"unknown": 0, "cool": 0, "unquoted": 0}
    for item in result.items:
        key = dt.parse_ref(item.ref)
        unit = by_key.get(key) if key else None
        if unit is None:
            continue
        kept, why = dt.keep(item.traits, unit, slugs, _norm)
        for k, n in why.items():
            dropped[k] += n
        answered.add(key)
        kept_n += len(kept)
        new_rows += [dt.hit_row(content.id, h, key, asked[h["trait"]], result.model, run_id)
                     for h in kept]
        new_rows.append(dt.unit_row(content.id, key, {**marks.get(key, {}), **asked}, unit["page"],
                                    result.model, run_id, len(kept), result.frames))
    if answered:
        # a unit judged again loses its marker and the asked traits' moments; other
        # traits' moments stay, with the run that made them
        def replaced(r):
            if r.locator_type != "char_offset" or dt.unit_of(r) not in answered:
                return False
            return r.evidence_type == mt.STRETCH or (r.evidence or {}).get("trait") in slugs
        store.replace_observations(content.id, [r for r in before if not replaced(r)] + new_rows,
                                   modality=mt.MODALITY, run_id=run_id)
    refusals, others = [], []
    for idx, why in (result.failed or ()):
        key = dt.parse_ref(refs.get(str(idx))) if is_refusal(why) else None
        (refusals if key else others).append((key, why) if key else why)
    if refusals:
        at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        have = list((getattr(content, "metadata", None) or {}).get(REFUSED_KEY) or [])
        have += [{"unit": list(key), "model": result.model or "", "reason": (why or "")[:200], "at": at}
                 for key, why in refusals]
        store.set_content_metadata(content.id, {REFUSED_KEY: have})
    if not answered and others:
        raise RuntimeError(f"judged none of {len(result.failed)} unit(s): {others[0]}")
    stop = next((w for w in others if account_stop(w)), None)
    if stop:
        raise RuntimeError(f"judged {len(answered)} of {len(answered) + len(result.failed)} "
                           f"unit(s), then the account stopped: {stop}")
    notes = [f"{n} dropped as {k}" for k, n in dropped.items() if n]
    if refusals:
        notes.append(f"{len(refusals)} unit(s) refused, recorded and not re-sent")
    if others:
        notes.append(f"{len(others)} unit(s) unjudged ({others[0]})")
    tail = f" ({'; '.join(notes)})" if notes else ""
    log(f"  {NAME} {kept_n} kept over {len(answered)} unit(s), {result.frames} page picture(s) "
        f"seen, {', '.join(sorted(slugs))} ({result.model}){tail}")
