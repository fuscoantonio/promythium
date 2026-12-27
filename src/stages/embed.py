"""Semantic vectors for segment text.

The input is store-derived, so the claim payload carries (segment_id, text)
pairs and the result echoes the ids: the engine preserves the pairing, the
host verifies it.
"""
import numpy as np

from ..models import Embedding
from ..semantic import encoder_name, encoder_spec
from .base import register_payload, register_persist

MIN_CHARS = 12  # below this there is no meaning to embed ("Yeah.", "Okay.")


@register_payload("text_vectors")
def payload(store, cfg, content) -> dict:
    # Only what lacks a vector from THIS model: the stored model name is what says
    # a vector is in the wrong space.
    done = store.segments_with_vectors(content.id, "text", encoder_name(cfg))
    rows = [(s.id, s.text) for s in store.iter_segments(content.id)
            if len(s.text) >= MIN_CHARS and s.id not in done]
    if not rows:
        return {}
    # The encoder rides with the text, so the node embeds into this host's space.
    return {"segments": [{"id": sid, "text": text} for sid, text in rows],
            "encoder": encoder_spec(cfg)}


@register_persist("text_vectors")
def persist(store, cfg, content, run_id, body, log=print) -> None:
    segment_ids = list(body.get("segment_ids") or [])
    vectors = list(body.get("vectors") or [])
    if not segment_ids:
        log("  text_vectors: nothing to embed")
        return
    if len(segment_ids) != len(vectors):
        raise RuntimeError(
            f"{len(vectors)} vectors for {len(segment_ids)} segments: "
            "the pairing is positional and this result cannot be trusted")

    # The ids came over the wire: a segment id from another content would attach
    # these vectors there.
    mine = {s.id for s in store.iter_segments(content.id)}
    stray = sorted(set(int(s) for s in segment_ids) - mine)
    if stray:
        raise RuntimeError(
            f"{len(stray)} segment id(s) are not this content's: {stray[:5]}")

    c = cfg.section("embed")
    # What actually ran, not what this host has configured: the stored name is the
    # only way a query can tell it is searching the wrong space.
    name = (body.get("model") or "").split("/")[-1] or encoder_name(cfg)
    if name != encoder_name(cfg):
        # Vectors in a space no query is encoded in would rank nonsense silently,
        # so the run fails loudly and is re-offered.
        raise RuntimeError(
            f"vectors from {name!r} refused: this host embeds with "
            f"{encoder_name(cfg)!r} and said so in the payload (#1177)")
    fp16 = bool(c.get("fp16", True))
    # Only the segments this result covers lose their vector, and only this model's:
    # another model's vectors stay so two spaces coexist during a switch
    # (`prune_embeddings` retires the old one).
    store.clear_segment_embeddings(content.id, "text",
                                   segment_ids=[int(s) for s in segment_ids],
                                   model=name)
    dims = 0
    rows = []
    for sid, v in zip(segment_ids, vectors):
        vec = np.asarray(v, dtype=np.float32)
        dims = int(vec.shape[0])
        rows.append(Embedding(
            id=None, observation_id=int(sid), modality="text", model=name,
            dim=dims,
            vec=vec.astype(np.float16 if fp16 else np.float32).tobytes(),
            produced_by_run_id=run_id))
    store.add_embeddings(rows)
    log(f"  text_vectors {len(rows):>6,} segment vectors "
        f"({'fp16' if fp16 else 'fp32'}, dim {dims})")
