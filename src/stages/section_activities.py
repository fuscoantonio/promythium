"""Labels for what happens in each section reading, each resting on a quote.

The labels are configuration, never code: `section_activities.labels` names and
defines each and says whether search offers it; `version` is stored on every
row, so a changed definition marks exactly the readings to label again. No
labels means the stage is off.

Every label is checked here: a quote not in the reading, or a label not
configured, is dropped and counted. A reading no label fits still gets one row
with no label, so it is not bought again. A reading the model refuses is
recorded on the content and never re-sent. An account stop (402/429) fails the
run as held, keeping what was labelled, so unanswered readings are asked again.
"""
import json
import re
from datetime import datetime, timezone

from promythium_engine.types import SectionActivities, decode
from ..scheduler import account_stop
from .base import register_payload, register_persist
from .readings import is_refusal, published

NAME = "section_activities"

# In `content.metadata`: a list of {reading_id, model, reason, at}.
REFUSED_KEY = "refused_section_activities"


def settings(cfg) -> dict:
    """{version, instruction, labels: [{name, definition, offered}]} from
    `section_activities`, the malformed entries dropped. No labels is OFF."""
    raw = (cfg.section(NAME) if cfg is not None else None) or {}
    labels = raw.get("labels") or []
    if isinstance(labels, str):
        # an environment override carries the list as a JSON string
        try:
            labels = json.loads(labels)
        except ValueError:
            labels = []
    out, seen = [], set()
    for label in labels if isinstance(labels, list) else []:
        if not isinstance(label, dict):
            continue
        name = str(label.get("name") or "").strip()
        definition = " ".join(str(label.get("definition") or "").split())
        if not name or not definition or name in seen:
            continue
        seen.add(name)
        out.append({"name": name, "definition": definition,
                    "offered": bool(label.get("offered", False))})
    return {"version": str(raw.get("version") or "").strip() or "v1",
            "instruction": str(raw.get("instruction") or "").strip(),
            "labels": out}


def enabled(cfg) -> bool:
    return bool(settings(cfg)["labels"])


def offered(cfg) -> list[str]:
    return [label["name"] for label in settings(cfg)["labels"] if label["offered"]]


def refused(content) -> dict[int, dict]:
    out = {}
    for r in ((getattr(content, "metadata", None) or {}).get(REFUSED_KEY) or []):
        try:
            out[int(r["reading_id"])] = r
        except (KeyError, TypeError, ValueError):
            continue
    return out


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[’‘]", "'", re.sub(r"[“”]", '"', s))
                  ).strip().lower().rstrip(".,;:!?")


def verbatim(evidence: str, text: str) -> bool:
    """Is the quote IN the text, up to whitespace, curly quotes, case and the
    punctuation a quote ends on?"""
    return bool((evidence or "").strip()) and _norm(evidence) in _norm(text or "")


def current(store, content_id: int, version: str) -> dict[int, list[str]]:
    """reading id -> the labels it carries under `version`; a reading labelled
    with nothing maps to an empty list, one never labelled is absent."""
    out: dict[int, list[str]] = {}
    for row in store.section_activities_for(content_id):
        if row.get("version") != version or row.get("reading_id") is None:
            continue
        labels = out.setdefault(int(row["reading_id"]), [])
        if row.get("activity"):
            labels.append(row["activity"])
    return out


@register_payload(NAME)
def payload(store, cfg, content) -> dict:
    conf = settings(cfg)
    if not conf["labels"]:
        return {}
    have = current(store, content.id, conf["version"])
    no = refused(content)
    # Only published readings: labelling an unpublished one buys nothing.
    items = []
    for r in published(store.readings_for(content.id), store.divisions_for(content.id)):
        if int(r["id"]) in have or int(r["id"]) in no:
            continue
        # `idx` and `ref` are opaque to the engine and echoed back.
        items.append({"idx": len(items), "text": r["reading"].strip(),
                      "ref": str(r["id"])})
    if not items:
        return {}
    return {"items": items,
            "labels": [{"name": label["name"], "definition": label["definition"]}
                       for label in conf["labels"]],
            "instruction": conf["instruction"] or None,
            "version": conf["version"]}


@register_persist(NAME)
def persist(store, cfg, content, run_id, body, log=print) -> None:
    if body is None:
        log(f"  {NAME}: nothing came back")
        return
    body = dict(body)
    conf = settings(cfg)
    # The version the labels were asked under, so a version bumped between
    # claim and result does not stamp old definitions' labels as new.
    version = str(body.pop("version", None) or conf["version"])
    # idx -> reading id: a failed item carries only its position
    refs = body.pop("refs", None) or {}
    result = decode(body, SectionActivities)
    known = {label["name"] for label in conf["labels"]}
    readings = {int(r["id"]): r for r in store.readings_for(content.id)}
    labelled, unmatched, unknown, unquoted, kept = [], 0, 0, 0, 0
    for item in result.items:
        try:
            reading = readings.get(int(item.ref)) if item.ref is not None else None
        except (TypeError, ValueError):
            reading = None
        if reading is None:
            unmatched += 1
            continue
        labels, seen = [], set()
        for a in item.activities:
            if a.activity not in known:
                unknown += 1
            elif not verbatim(a.evidence, reading["reading"] or ""):
                unquoted += 1
            elif a.activity not in seen and len(labels) < 4:
                seen.add(a.activity)
                labels.append({"activity": a.activity, "evidence": a.evidence.strip()})
        kept += len(labels)
        labelled.append({"reading_id": int(reading["id"]),
                         "locator_type": reading.get("locator_type") or "seconds",
                         "start_pos": reading["start_pos"], "end_pos": reading["end_pos"],
                         "version": version, "activities": labels})
    if labelled:
        store.replace_section_activities(content.id, labelled, run_id)
    # The same model refuses a reading again, so a refusal is recorded and left
    # out of the next payload; a pass whose only failures are refusals is done.
    refusals, others = [], []
    for idx, why in (result.failed or ()):
        try:
            rid = int(refs.get(str(idx))) if is_refusal(why) else None
        except (TypeError, ValueError):
            rid = None
        if rid in readings:
            refusals.append((rid, why))
        else:
            others.append(why)
    if refusals:
        at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        keep = refused(content)
        for rid, why in refusals:
            keep[rid] = {"reading_id": rid, "model": result.model or "",
                         "reason": (why or "")[:200], "at": at}
        store.set_content_metadata(content.id, {REFUSED_KEY: list(keep.values())})
    # A pass that labelled nothing must fail: landed `done`, it would never be
    # retried.
    if not labelled and others:
        raise RuntimeError(f"labelled none of {len(result.failed)} reading(s): "
                           f"{others[0]}")
    # Nor may a pass the account stopped land `done`: the analyzer's words in
    # the error are what the dispatch surface reads as a hold.
    stop = next((w for w in others if account_stop(w)), None)
    if stop:
        raise RuntimeError(f"labelled {len(labelled)} of "
                           f"{len(labelled) + len(result.failed)} reading(s), "
                           f"then the account stopped: {stop}")
    notes = []
    if unquoted:
        notes.append(f"{unquoted} label(s) dropped, the evidence is not in the reading")
    if unknown:
        notes.append(f"{unknown} label(s) dropped, not in {NAME}.labels")
    if unmatched:
        notes.append(f"{unmatched} item(s) no longer match a reading")
    if refusals:
        notes.append(f"{len(refusals)} reading(s) refused by "
                     f"{result.model or 'the model'}, recorded and not re-sent")
    if others:
        notes.append(f"{len(others)} reading(s) unlabelled ({others[0]})")
    tail = f" ({'; '.join(notes)})" if notes else ""
    log(f"  {NAME} {kept} label(s) on {len(labelled)} reading(s), {version} "
        f"({result.model}){tail}")
