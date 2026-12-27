"""A reading of every division of a content, landed as an observation of its span.

Dividing is cheap and deterministic; a reading costs a paid call. So a reading
is an observation of its own span that no re-division can delete, and a
division and a reading meet by exact span.

Bought once per span. A reading whose MATERIAL (the words, names, captions and
people inside the span, digested as `material`) has since changed is counted,
and re-read only under `readings.refresh_changed`, which is off: spending is
deliberate.

One unit per CONTENT, carrying all its spans: the engine receives the material
once and slices it.

`basis` is built HERE, not on the engine: only the host knows whether OCR ever
ran for the content at all, which is not the same as a span having no text.
"""
import hashlib
import json

from promythium_engine.types import (Diarization, Readings, SpeechTurn, Transcription,
                            Word, as_jsonable, decode)
from .analyze import speaker_names
from .base import register_payload, register_persist


def merge_runs(appearances, gap_s: float = 5.0):
    """(start, end, name) rows -> the same coverage in as few runs as possible.

    Face observations arrive one per detection; merging per name, with a small
    gap tolerance so a blink or a cutaway does not split a run, keeps who was
    there and for how long.
    """
    by_name: dict[str, list[list[float]]] = {}
    for start, end, name in sorted(appearances,
                                   key=lambda r: (str(r[2]), float(r[0]))):
        if not name:
            continue
        runs = by_name.setdefault(name, [])
        start, end = float(start), float(end)
        if runs and start - runs[-1][1] <= gap_s:
            runs[-1][1] = max(runs[-1][1], end)
        else:
            runs.append([start, end])
    out = [(s, e, name) for name, runs in by_name.items() for s, e in runs]
    return sorted(out, key=lambda r: (r[0], r[2]))


def span_key(row) -> tuple:
    return (round(float(row["start_pos"]), 3), round(float(row["end_pos"]), 3))


#: An old span's reading stops being published once current, read divisions
#: cover this share of it; under that it is still the best account.
READ_OVER = 0.5


def published(readings, divisions) -> list[dict]:
    """The readings search publishes, from every reading a content holds.

    A re-division leaves the paid readings of the OLD spans in the table. An
    old-span reading is published only while less than `READ_OVER` of it lies
    under current, read divisions, or search shows the same line twice. Blank
    readings are never published. Both the word index and the reading vectors
    go through here, so the two search modes cannot disagree.
    """
    rows = [r for r in readings if (r.get("reading") or "").strip()]
    current = {span_key(d) for d in divisions}
    read = [(float(r["start_pos"]), float(r["end_pos"])) for r in rows if span_key(r) in current]
    out = []
    for r in rows:
        start, end = float(r["start_pos"]), float(r["end_pos"])
        if span_key(r) not in current and end > start:
            covered = sum(max(0.0, min(end, e) - max(start, s)) for s, e in read)
            if covered >= READ_OVER * (end - start):
                continue
        out.append(r)
    return out


#: Where a content records the spans the reading model refused: a list of
#: {start, end, model, reason, at} in `content.metadata`. The same model refuses
#: the same input again, and each refusal is a paid request, so a refused span
#: is not re-sent unless the span changes or the operator names a different
#: model in `readings.model`.
REFUSED_KEY = "refused_spans"


def refused_spans(content) -> dict:
    """span_key -> the refusal on record for it."""
    out = {}
    for r in ((getattr(content, "metadata", None) or {}).get(REFUSED_KEY) or []):
        try:
            out[(round(float(r["start"]), 3), round(float(r["end"]), 3))] = r
        except (KeyError, TypeError, ValueError):
            continue
    return out


def is_refusal(reason: str | None) -> bool:
    from ..scheduler import REFUSAL_MARKERS
    return bool(reason) and any(m in reason for m in REFUSAL_MARKERS)


def retry_refused(cfg, refusal: dict) -> bool:
    """A refused span goes back only to a DIFFERENT model, named by the operator."""
    model = (cfg.section("readings").get("model") or "").strip()
    return bool(model) and model != (refusal.get("model") or "")


def material_digest(words, turns, names: dict, ocr_lines, seen,
                    start: float, end: float) -> str:
    """What a reading of [start, end) is written FROM, as one string.

    The words inside the span, the resolved NAME of every overlapping turn (a
    label gaining a name changes what the reader is told), the captions and
    the people seen. Same digest now means the reading is current; a different
    one means a re-read MAY differ."""
    h = hashlib.sha256()
    for s, e, tok in words:
        if s < end and e > start:
            h.update(f"w|{tok}\n".encode())
    for t in turns:
        if t.start < end and t.end > start:
            h.update(f"t|{names.get(t.label, t.label) or ''}\n".encode())
    for at, text in ocr_lines or ():
        if start <= float(at) < end:
            h.update(f"o|{text}\n".encode())
    for s, e, who in seen or ():
        if float(s) < end and float(e) > start:
            h.update(f"f|{who}\n".encode())
    return h.hexdigest()[:32]


@register_payload("readings")
def payload(store, cfg, content) -> dict:
    divisions = store.divisions_for(content.id)
    if not divisions:
        return {}                       # nothing divided yet: nothing to read
    words = store.words_for(content.id)
    if not words:
        return {}                       # no transcript: nothing to read it from
    transcription = Transcription(
        words=tuple(Word(s, e, t, None) for s, e, t in words),
        model="", elapsed_s=0.0)
    voice = store.observations_for(content.id, modality="voice",
                                   with_embedding=False)
    turns = tuple(SpeechTurn(o.start_pos, o.end_pos, o.local_label, None)
                  for o, _, _ in voice if o.local_label)
    diarization = (Diarization(turns=turns, pipeline="", embedder="",
                               elapsed_s=0.0) if turns else None)
    ocr_lines = [(o.start_pos, o.text or "")
                 for o, _, _ in store.observations_for(
                     content.id, modality="text", with_embedding=False)]
    # Who is VISIBLE, merged into runs before it crosses the wire.
    seen = merge_runs(store.observed_entities(content.id, modality="face",
                                              role="present"))
    context = {"title": content.title}
    names = {}
    if turns:
        # The overlap-majority map the content-level pass uses, so a reading
        # names people rather than diarizer labels.
        names = speaker_names(turns, store.entity_spans(content.id, role="speaker"),
                              store.entity_names())
        context["speakers"] = names
    # Only divisions with no reading of the identical span: a re-run must never
    # re-buy one, so what is in the table IS the progress record.
    have = {span_key(r): r for r in store.readings_for(content.id)
            if (r.get("reading") or "").strip()}
    refresh = bool(cfg.section("readings").get("refresh_changed", False))
    refused = refused_spans(content)
    spans, stale = [], 0
    for d in divisions:
        start, end = float(d["start_pos"]), float(d["end_pos"])
        no = refused.get(span_key(d))
        if no is not None and not retry_refused(cfg, no):
            continue                    # refused by this model: never re-sent
        digest = material_digest(words, turns, names, ocr_lines, seen, start, end)
        got = have.get(span_key(d))
        if got is not None:
            if got.get("material") and got["material"] != digest:
                stale += 1
                if not refresh:
                    continue
            else:
                continue
        # `idx` and `ref` (the material digest) are opaque to the engine and
        # echoed back, so results match without relying on list order. The wire
        # word is `spans`: the engine never learns these are divisions.
        spans.append({"idx": d["idx"], "start": start, "end": end,
                      "title": d.get("title"), "ref": digest})
    if stale and not refresh:
        print(f"  readings: {stale} reading(s) of {content.external_id} were "
              f"written from material that has since changed (readings."
              f"refresh_changed is off)")
    if not spans:
        return {}                   # every division already read
    return {"transcription": as_jsonable(transcription),
            "diarization": as_jsonable(diarization) if diarization else None,
            "ocr_lines": ocr_lines or None,
            "seen": seen or None,
            "spans": spans,
            "context": context}


@register_persist("readings")
def persist(store, cfg, content, run_id, body, log=print) -> None:
    if body is None:
        log("  readings: nothing came back")
        return
    result = decode(body, Readings)
    # idx -> the division's span, from the store, not the result. A reading
    # lands on the SPAN, not the division's row, so a re-division keeps it.
    by_idx = {d["idx"]: d for d in store.divisions_for(content.id)}
    # What this CONTENT has at all, against what each reading used: in
    # `available` but not `used` means the span had none; missing from
    # `available` means nobody ever produced it for this content.
    available = ["segments"]
    for modality, word in (("voice", "voice"), ("text", "text"),
                           ("face", "face")):
        if store.observations_for(content.id, modality=modality,
                                  with_embedding=False):
            available.append(word)
    if store.entity_names():
        available.append("speakers")
    rows, unmatched = [], 0
    for item in result.items:
        division = by_idx.get(item.idx)
        if division is None:
            unmatched += 1              # spans moved under a concurrent re-run
            continue
        rows.append({"locator_type": division["locator_type"],
                     "start_pos": division["start_pos"],
                     "end_pos": division["end_pos"],
                     "reading": item.text,
                     "basis": {"used": list(item.used), "available": available},
                     "model": item.model or result.model,
                     "material": getattr(item, "ref", None)})
    written = store.add_readings(content.id, rows, run_id) if rows else 0
    # Refusals are recorded on the content, keyed by span, with the model that
    # refused, so the next payload leaves them out and a pass whose only
    # failures are refusals is complete rather than failed.
    refusals = [(idx, why) for idx, why in (result.failed or ()) if is_refusal(why) and idx in by_idx]
    if refusals:
        from datetime import datetime, timezone
        at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        keep = refused_spans(content)
        for idx, why in refusals:
            d = by_idx[idx]
            keep[span_key(d)] = {"start": float(d["start_pos"]), "end": float(d["end_pos"]),
                                 "model": result.model or "", "reason": (why or "")[:200], "at": at}
        store.set_content_metadata(content.id, {REFUSED_KEY: list(keep.values())})
        log(f"  readings: {len(refusals)} span(s) refused by {result.model or 'the model'}; "
            f"recorded, not re-sent")
    # A pass that read NOTHING is not a success: a `done` run satisfies the
    # request for that content forever (`_satisfied_for` is `bool(latest)`).
    # Failing it lets the backoff retry. A PARTIAL pass still succeeds; the
    # unread spans resume by construction.
    if not written and result.failed and len(refusals) < len(result.failed):
        why = next((w for _i, w in result.failed if not is_refusal(w)), result.failed[0][1])
        raise RuntimeError(
            f"read none of {len(result.failed)} span(s): {why}")
    # A partial pass the ACCOUNT stopped (402, 429) fails with its words, which
    # dispatch reads as a hold on paid work; the spans written are kept.
    from ..scheduler import account_stop
    stop = next((w for _i, w in (result.failed or ()) if account_stop(w)), None)
    if stop:
        raise RuntimeError(f"read {written} of {written + len(result.failed)} "
                           f"span(s), then the account stopped: {stop}")
    notes = []
    if unmatched:
        notes.append(f"{unmatched} reading(s) no longer match a division")
    if result.failed:
        # Named, not swallowed. The unread spans have no reading, so the next
        # request picks up exactly those.
        why = result.failed[0][1] if result.failed else ""
        notes.append(f"{len(result.failed)} span(s) unread ({why})")
    tail = f" -- {'; '.join(notes)}" if notes else ""
    log(f"  readings {written} span(s) read ({result.model}){tail}")
