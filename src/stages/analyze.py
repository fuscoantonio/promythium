"""What a careful reader would say about the content, landed as reviewable rows.

The engine analyzes; its input (transcript, turns, on-screen text, settled
speaker names) is built here in `payload`. Content-level results become one
'analysis' observation per directive. Claims about people become 'mentioned'
assertions needing review, anchored to the segment holding the cited evidence:
no anchor, no claim. Non-person subjects are not made entities, so a concept
"rose" cannot collide with a person "Rose". Nothing here auto-accepts.
"""

from promythium_engine.types import (Analysis, Diarization, SpeechTurn, Transcription,
                            Word, as_jsonable, decode)
from ..models import Assertion, Observation
from .base import register_payload, register_persist


def speaker_names(turns, spans, names) -> dict[str, str]:
    """local label -> entity name, by attributed-span overlap majority."""
    weight: dict[str, dict[int, float]] = {}
    for turn in turns:
        for start, end, entity_id, _conf in spans:
            overlap = min(turn.end, end) - max(turn.start, start)
            if overlap > 0:
                by = weight.setdefault(turn.label, {})
                by[entity_id] = by.get(entity_id, 0.0) + overlap
    out = {}
    for label, by in weight.items():
        best = max(by, key=by.get)
        if names.get(best):
            out[label] = names[best]
    return out


@register_payload("analysis")
def payload(store, cfg, content) -> dict:
    words = store.words_for(content.id)
    if not words:
        return {}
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

    context = {"title": content.title}
    if turns:
        context["speakers"] = speaker_names(
            turns, store.entity_spans(content.id, role="speaker"),
            store.entity_names())

    return {"transcription": as_jsonable(transcription),
            "diarization": as_jsonable(diarization) if diarization else None,
            "ocr_lines": ocr_lines or None,
            "context": context}


@register_persist("analysis")
def persist(store, cfg, content, run_id, body, log=print) -> None:
    if body is None:
        log("  analysis: nothing came back")
        return
    result = decode(body, Analysis)

    # Scoped to the directives this pass wrote, not the whole modality:
    # readings are 'analysis' observations too and must survive.
    store.replace_observations(content.id, [
        Observation(
            id=None, content_id=content.id,
            locator_type=content.extent_unit or "seconds",
            start_pos=0.0, end_pos=float(content.extent or 0.0),
            modality="analysis", evidence_type=r.name,
            evidence={"body": r.data, "model": r.model},
            produced_by_run_id=run_id)
        for r in result.results], modality="analysis", run_id=run_id,
        evidence_types={r.name for r in result.results})

    assertions = []
    subjects = next((r.data for r in result.results if r.name == "subjects"),
                    None) or {}
    for subject in subjects.get("subjects", []):
        if subject.get("kind") != "person":
            continue
        segment_id = _anchor(store, content.id,
                             subject.get("evidence") or [])
        if segment_id is None:
            continue
        assertions.append(Assertion(
            id=None,
            entity_id=store.entity_id(subject["name"]),
            role="mentioned", method="llm", observation_id=segment_id,
            needs_review=True, produced_by_run_id=run_id))
    store.clear_assertions("llm", content_id=content.id)
    store.add_assertions(assertions)

    log(f"  analysis {len(result.results)} directive(s), "
        f"{len(assertions)} mentioned-person claim(s) for review "
        f"({result.model})")


def _anchor(store, content_id, evidence):
    """The segment containing the first evidence timestamp that lands on one."""
    for item in evidence:
        t = item.get("t")
        if t is None:
            continue
        rows = store.segments_in_range(content_id, float(t), float(t))
        if rows:
            return rows[0]["observation_id"]
    return None
