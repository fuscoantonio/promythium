"""A summary of each content, built from its section readings, every point citing
its moment.

Every point is checked here: the model names the reading a point rests on and
quotes it, and a point whose quote is not verbatim in that reading is dropped.
Fewer than `content_summaries.min_kept` surviving fails the run as a refusal,
since the same readings asked again answer the same way; the planner holds the
unit until a reading moves.

A point's second is found, not asked for: the first `(t=N)` stamp in its reading
at or after the quote (a reading cites a claim with the stamp that follows it).

Bought once per content and version: the payload is empty when the content holds
a summary of the current version. An empty version is the stage switched off.

A model refusal is recorded in the content's metadata and not re-sent; removing
`refused_content_summary` is the way back. A 402 or 429 fails the run with the
analyzer's own words, which the dispatch surface reads as a hold.
"""
import re
from datetime import datetime, timezone

from .. import span
from promythium_engine.types import ContentSummary, decode
from ..models import Observation
from ..scheduler import account_stop
from .base import register_payload, register_persist
from .readings import is_refusal, published, span_key
from .section_activities import _norm, verbatim

NAME = "content_summaries"

EVIDENCE_TYPE = "content_summary"

# Where a content records that the model refused its summary:
# {model, reason, at, version} in `content.metadata`.
REFUSED_KEY = "refused_content_summary"

# A two-second interjection is not who the stretch is about.
MAX_SPEAKERS = 8

# A citation stamp as the readings write them, in `verbatim`'s normalised text:
# `(t=754)`, `(t=2847–2851)`, `(t=101, t=124)`. Only the first second matters.
STAMP = re.compile(r"\(t\s*=\s*(\d+(?:\.\d+)?)")


def _int(raw, key: str, default: int) -> int:
    # an environment override arrives as a string
    try:
        return int(raw.get(key, default))
    except (TypeError, ValueError):
        return default


def settings(cfg) -> dict:
    """{version, instruction, min_points, max_points, min_kept}. An empty version or
    instruction is OFF.
    """
    raw = (cfg.section(NAME) if cfg is not None else None) or {}
    lo = max(1, _int(raw, "min_points", 3))
    hi = max(lo, _int(raw, "max_points", 6))
    return {"version": str(raw.get("version") or "").strip(),
            "instruction": str(raw.get("instruction") or "").strip(),
            "min_points": lo, "max_points": hi,
            "min_kept": min(hi, max(1, _int(raw, "min_kept", 2)))}


def enabled(cfg) -> bool:
    conf = settings(cfg)
    return bool(conf["version"] and conf["instruction"])


def refused(content) -> dict | None:
    got = (getattr(content, "metadata", None) or {}).get(REFUSED_KEY)
    return got if isinstance(got, dict) and got else None


def speakers_in(heard, start: float, end: float, limit: int = MAX_SPEAKERS) -> list[str]:
    total: dict[str, float] = {}
    for a, b, name in heard:
        if not name:
            continue
        lo, hi = max(float(a), start), min(float(b), end)
        if hi > lo:
            total[name] = total.get(name, 0.0) + (hi - lo)
    return [n for n, _s in sorted(total.items(), key=lambda kv: (-kv[1], kv[0]))][:limit]


def point_time(text: str, evidence: str, start: float) -> float:
    """The first `(t=N)` in its reading at or after the quote, else the reading's start."""
    body = _norm(text or "")
    at = body.find(_norm(evidence or "")) if (evidence or "").strip() else -1
    if at >= 0:
        m = STAMP.search(body, at)
        if m:
            return float(m.group(1))
    return float(start)


def items_for(store, cfg, content) -> list[dict]:
    """The readings a summary is built from, in order: {idx, ref, start, end,
    chapter, speakers, text}.

    Who spoke goes through the PUBLIC surface's gates: the summary is printed on the
    public site. `idx` and `ref` are opaque to the engine and echoed back on the points.
    """
    divisions = store.divisions_for(content.id)
    titles = {span_key(d): d.get("title") for d in divisions}
    chapters = store.chapters_for(content.id)
    public = cfg.section("public") if cfg is not None else {}
    settled_only = bool(public.get("heard_needs_settling", True))
    floor_s = float(public.get("min_presence_s", 0.0) or 0.0)
    names = store.entity_names()
    heard = [(a, b, names.get(eid)) for a, b, eid, _conf in
             store.entity_spans(content.id, settled_only=settled_only)]
    if floor_s > 0:
        keep = span.worth_naming(heard, floor_s)
        heard = [r for r in heard if r[2] in keep]
    rows = sorted(published(store.readings_for(content.id), divisions),
                  key=lambda r: (float(r["start_pos"]), float(r["end_pos"])))
    items = []
    for r in rows:
        text = (r.get("reading") or "").strip()
        if not text:
            continue
        start, end = float(r["start_pos"]), float(r["end_pos"])
        items.append({"idx": len(items), "ref": str(r["id"]),
                      "start": start, "end": end,
                      "chapter": span.chapter_at(chapters, start) or titles.get(span_key(r)),
                      "speakers": speakers_in(heard, start, end),
                      "text": text})
    return items


def context_of(content) -> dict:
    return {"title": content.title or "",
            "date": str(getattr(content, "published_at", None) or "")[:10]}


@register_payload(NAME)
def payload(store, cfg, content) -> dict:
    conf = settings(cfg)
    if not (conf["version"] and conf["instruction"]):
        return {}
    if refused(content):
        return {}
    have = store.content_summary_for(content.id)
    if have and have.get("version") == conf["version"]:
        return {}
    items = items_for(store, cfg, content)
    if not items:
        return {}
    return {"items": items, "context": context_of(content),
            "instruction": conf["instruction"],
            "min_points": conf["min_points"], "max_points": conf["max_points"],
            "version": conf["version"]}


def check_points(points, readings: dict, max_points: int) -> tuple[list[dict], dict]:
    """The points worth keeping, and what was dropped and why.

    `readings` is reading id -> {reading, start_pos, ...}. Pure, so
    `tools/content_summary_eval.py` scores with the rule the stage keeps by.
    """
    kept, dropped = [], {"unmatched": 0, "empty": 0, "unquoted": 0}
    for p in points:
        try:
            rid = int(p.ref) if p.ref is not None else None
        except (TypeError, ValueError):
            rid = None
        reading = readings.get(rid) if rid is not None else None
        if reading is None:
            dropped["unmatched"] += 1  # no such reading, or re-read since
            continue
        text, evidence = (p.text or "").strip(), (p.evidence or "").strip()
        if not text:
            dropped["empty"] += 1
            continue
        if not verbatim(evidence, reading.get("reading") or ""):
            dropped["unquoted"] += 1
            continue
        kept.append({"text": text, "evidence": evidence, "reading_id": rid,
                     "t": point_time(reading.get("reading") or "", evidence,
                                     float(reading["start_pos"]))})
    kept.sort(key=lambda k: k["t"])  # stable: ties keep the model's order
    return kept[:max_points], dropped


def _notes(dropped: dict) -> str:
    words = {"unquoted": "the evidence is not in the reading",
             "unmatched": "no such reading",
             "empty": "no text"}
    return "; ".join(f"{n} dropped, {words[k]}" for k, n in dropped.items() if n)


@register_persist(NAME)
def persist(store, cfg, content, run_id, body, log=print) -> None:
    if body is None:
        log(f"  {NAME}: nothing came back")
        return
    body = dict(body)
    conf = settings(cfg)
    # The version the summary was ASKED under: a version bumped between claim and
    # result must not stamp an old prompt's summary as a new one.
    version = str(body.pop("version", None) or conf["version"])
    result = decode(body, ContentSummary)
    failed = [w for w in (result.failed or ()) if w]
    if failed:
        why = failed[0]
        if is_refusal(why):
            # about THIS content's readings, and the same model refuses them again
            at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
            store.set_content_metadata(content.id, {REFUSED_KEY: {
                "model": result.model or "", "reason": why[:200], "at": at,
                "version": version}})
            log(f"  {NAME}: refused by {result.model or 'the model'}, "
                f"recorded and not re-sent")
            return
        if account_stop(why):
            # the analyzer's own words, which the dispatch surface reads as a hold
            raise RuntimeError(f"no summary, the account stopped: {why}")
        raise RuntimeError(f"no summary: {why}")
    line = (result.line or "").strip()
    if not line:
        raise RuntimeError("no summary: the answer has no line")
    readings = {int(r["id"]): r for r in store.readings_for(content.id)}
    kept, dropped = check_points(result.points, readings, conf["max_points"])
    if len(kept) < conf["min_kept"]:
        # The marker words are `scheduler.REFUSAL_MARKERS`', on purpose: the unit is held
        # until a reading moves instead of being bought every hour.
        notes = _notes(dropped)
        raise RuntimeError(
            f"no summary: {len(kept)} of {len(result.points)} point(s) quote the "
            f"reading they name, and a summary needs {conf['min_kept']}"
            f"{' (' + notes + ')' if notes else ''}; the same readings answer "
            f"the same way, so this will not pass on a retry")
    end = float(getattr(content, "extent", None) or 0.0) or max(
        (float(r["end_pos"]) for r in readings.values()), default=0.0)
    store.replace_observations(content.id, [Observation(
        id=None, content_id=content.id,
        locator_type=getattr(content, "extent_unit", None) or "seconds",
        start_pos=0.0, end_pos=end, modality="analysis",
        evidence_type=EVIDENCE_TYPE, text=line,
        evidence={"version": version, "model": result.model or "",
                  "line": line, "points": kept},
        produced_by_run_id=run_id)],
        modality="analysis", run_id=run_id, evidence_type=EVIDENCE_TYPE)
    notes = _notes(dropped)
    log(f"  {NAME} {len(kept)} point(s), {version} ({result.model})"
        f"{' (' + notes + ')' if notes else ''}")


def public_summary(store, content, reading_ids: bool = False) -> dict | None:
    """The summary as the public surface serves it, or None:
    {version, line, points: [{text, t, ref}]}, ref being `moment.ref`.

    `reading_ids` keeps each point's `reading_id`, for a caller that drops it
    before serving.
    """
    from .. import moment as moment_mod
    have = store.content_summary_for(content.id)
    if not have or not (have.get("line") or "").strip():
        return None
    points = []
    for p in have.get("points") or []:
        try:
            t = float(p.get("t"))
        except (TypeError, ValueError):
            continue
        point = {"text": p.get("text") or "", "t": t,
                 "ref": moment_mod.ref(content.external_id, t)}
        if reading_ids:
            point["reading_id"] = p.get("reading_id")
        points.append(point)
    return {"version": have.get("version"), "line": have["line"], "points": points}
