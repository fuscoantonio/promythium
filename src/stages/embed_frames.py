"""Keyframe vectors -> observations + embeddings, for open-vocabulary search.

Vectors, not labels: the query is encoded into the same space as the frames,
so no list of detectable things is fixed at index time.

One observation per keyframe (modality='image'), so the vectors have something
to hang off and a hit resolves back to a timestamp.

The posted body carries `files` and `interval_s`: frames are written
NNNNNN.jpg where N is the 1-based sample index, and only the engine that
sampled knows the actual interval.
"""
from pathlib import Path

import numpy as np

from .. import media
from promythium_engine.types import ImageVectors, decode
from ..models import Embedding, Observation
from .base import register_persist


@register_persist("frame_vectors")
def persist(store, cfg, content, run_id, body, log=print) -> None:
    if body is None:
        log("  frame_vectors: no keyframes to embed")
        return
    result = decode({k: body.get(k) for k in ("vectors", "model", "elapsed_s")},
                    ImageVectors)
    files = list(body.get("files") or [])
    interval = float(body.get("interval_s")
                     or cfg.section("frames").get("interval_s", 5.0))
    if len(files) != len(result.vectors):
        raise RuntimeError(
            f"{len(result.vectors)} frame vectors for {len(files)} files: "
            "the pairing is positional and this result cannot be trusted")

    fp16 = bool(cfg.section("embed_frames").get("fp16", True))

    # Replacing the observations cascades their old vectors away, so a re-run
    # cannot leave two per frame.
    external_id = content.external_id or str(content.id)
    observations, vectors = [], []
    for name, vec in zip(files, result.vectors):
        try:
            idx = int(Path(name).stem)
        except ValueError:
            continue
        t = (idx - 1) * interval
        observations.append(Observation(
            id=None, content_id=content.id, locator_type="seconds",
            start_pos=t, end_pos=t + interval, modality="image",
            evidence_type="keyframe",
            # The file as written, AND the key it is served from: recorded,
            # because only the row knows whether this frame reached storage.
            locator={"file": Path(name).name,
                     "key": media.frame_key(store.workspace_slug, external_id, idx)},
            produced_by_run_id=run_id))
        vectors.append(vec)

    observation_ids = store.replace_observations(
        content.id, observations, modality="image", run_id=run_id)

    rows = [
        Embedding(id=None, observation_id=observation_id, modality="image",
                  model=result.model, dim=len(v),
                  vec=np.asarray(v).astype(
                      np.float16 if fp16 else np.float32).tobytes(),
                  produced_by_run_id=run_id)
        for observation_id, v in zip(observation_ids, vectors)]

    store.add_embeddings(rows)
    log(f"  frame_vectors {len(rows):>6,} keyframes embedded "
        f"({'fp16' if fp16 else 'fp32'}, dim {rows[0].dim if rows else 0})")
