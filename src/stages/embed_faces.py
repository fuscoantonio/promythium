"""One face vector per track -> embeddings on the track observations.

Rows pair up through `evidence.track`, so no crop is read here. A result that
pairs with nothing is an ERROR, not an empty success: the faces result never
landed.
"""
import numpy as np

from promythium_engine.types import FaceVectors, decode
from ..models import Embedding
from .base import register_persist


@register_persist("face_vectors")
def persist(store, cfg, content, run_id, body, log=print) -> None:
    if body is None:
        # shed with the video, or every crop failed the engine's quality gate
        log("  face_vectors: nothing to embed")
        return
    result = decode(body, FaceVectors)
    fp16 = bool(cfg.section("embed_faces").get("fp16", True))

    observations = store.observations_for(content.id, modality="face",
                                          with_embedding=False)
    by_obs = {(o.evidence or {}).get("track"): o for o, _, _ in observations}
    triples = [(by_obs[t], v, k) for t, v, k
               in zip(result.tracks, result.vectors, result.labels)
               if t in by_obs]
    if not triples:
        raise RuntimeError(
            "face vectors arrived but no stored track matches them: "
            "the faces result must land first")

    rows = [
        Embedding(
            id=None, observation_id=obs.id, modality="face",
            model="vit_tiny_arcface_ms1mv3", dim=len(v),
            vec=np.asarray(v).astype(
                np.float16 if fp16 else np.float32).tobytes(),
            produced_by_run_id=run_id)
        for obs, v, _ in triples]
    # Without clearing, a re-run leaves two vectors per track.
    store.clear_observation_embeddings(content.id, "face")
    store.add_embeddings(rows)

    store.set_local_labels(
        [(obs.id, f"FACE_{k:02d}") for obs, _, k in triples])

    n_crops = sum((o.evidence or {}).get("crops", 0) for o, _, _ in triples)
    log(f"  face_vectors {len(rows):>5} track vectors from {n_crops:,} crops "
        f"-> {len({k for _, _, k in triples})} people in this content "
        f"({'fp16' if fp16 else 'fp32'}, dim {rows[0].dim})")
