"""Semantic vectors over a section's READING.

The twin of `embed`, one level up: `embed` vectorises what was SAID, sentence
by sentence; this vectorises what HAPPENED, section by section.

Readings are their own space, searched on their own, never blended with
segment scores: the two scales are not calibrated against each other, so a
strong segment score outranks a good reading.
"""
from ..models import Embedding
from ..semantic import encoder_name, encoder_spec
from .base import register_payload, register_persist
from .readings import published

MIN_CHARS = 40          # a reading shorter than this did not read anything


@register_payload("section_vectors")
def payload(store, cfg, content) -> dict:
    # what the word index publishes and no more, or `similar` shows a moment
    # twice. Persist clears the content's vectors first.
    rows = [(r["id"], r["reading"])
            for r in published(store.readings_for(content.id), store.divisions_for(content.id))
            if len(r["reading"]) >= MIN_CHARS]
    if not rows:
        return {}                       # nothing read yet: nothing to embed
    # The encoder is part of the payload so the input digest changes with the
    # model.
    return {"segments": [{"id": rid, "text": text} for rid, text in rows],
            "encoder": encoder_spec(cfg)}


@register_persist("section_vectors")
def persist(store, cfg, content, run_id, body, log=print) -> None:
    reading_ids = list(body.get("segment_ids") or [])
    vectors = list(body.get("vectors") or [])
    if not reading_ids:
        log("  section_vectors: nothing to embed")
        return
    if len(reading_ids) != len(vectors):
        raise RuntimeError(
            f"{len(vectors)} vectors for {len(reading_ids)} readings: "
            "the pairing is positional and this result cannot be trusted")
    # Checked against this content: an id from ANOTHER content would attach
    # these vectors to a reading of a different episode.
    mine = {r["id"] for r in store.readings_for(content.id)}
    stray = sorted(set(int(s) for s in reading_ids) - mine)
    if stray:
        raise RuntimeError(
            f"{len(stray)} reading id(s) are not this content's: {stray[:5]}")
    name = (body.get("model") or "").split("/")[-1] or encoder_name(cfg)
    if name != encoder_name(cfg):
        raise RuntimeError(
            f"reading vectors from {name!r} refused: this host embeds with "
            f"{encoder_name(cfg)!r} and said so in the payload (#1177)")
    fp16 = bool(cfg.section("embed").get("fp16", True))
    # Repeatable: a superseded reading's vector goes by cascade and this clears
    # the rest. Scoped to this model, so a previous encoder's space survives.
    store.clear_reading_embeddings(content.id, model=name)
    rows, dims = [], 0
    for reading_id, vec in zip(reading_ids, vectors):
        blob, dim = _encode(vec, fp16)
        dims = dim
        # A reading is an observation, so its vector anchors there.
        rows.append(Embedding(id=None, modality="reading", model=name, dim=dim,
                              vec=blob, observation_id=int(reading_id),
                              produced_by_run_id=run_id))
    store.add_embeddings(rows)
    log(f"  section_vectors {len(rows)} reading(s) at {dims}d ({name})")


def _encode(vec, fp16: bool):
    import numpy as np
    a = np.asarray(vec, dtype=np.float32)
    n = float(np.linalg.norm(a))
    if n:
        a = a / n                       # unit vectors, so a dot IS the cosine
    a = a.astype(np.float16 if fp16 else np.float32)
    return a.tobytes(), int(a.shape[0])
