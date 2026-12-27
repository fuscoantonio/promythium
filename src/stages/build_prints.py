"""Per-entity, per-era voiceprints from human-labelled turns.

Per era, not one global average: mic, room and voice changes over the years degrade a
single centroid on old content. prints_per_era defaults to 1 because more sub-centroids
measured worse: each adds a chance to match the wrong person and is built from fewer,
noisier turns.
"""
from collections import defaultdict

import numpy as np

from ..models import Embedding
from .base import StageContext, register


def exemplars(X: np.ndarray, k: int) -> list[np.ndarray]:
    """Up to k sub-centroids for one speaker-era. k=1 is a plain mean."""
    k = int(min(k, max(1, len(X) // 25)))
    if k <= 1 or len(X) < 2 * k:
        v = X.mean(axis=0)
        return [v / (np.linalg.norm(v) + 1e-9)]
    from scipy.cluster.vq import kmeans2
    _, lab = kmeans2(X.astype(np.float64), k, minit="++", seed=0)
    out = []
    for i in range(k):
        members = X[lab == i]
        if len(members):
            v = members.mean(axis=0)
            out.append(v / (np.linalg.norm(v) + 1e-9))
    if out:
        return out
    v = X.mean(axis=0)
    return [v / (np.linalg.norm(v) + 1e-9)]


def era_of(published_at: str | None, bucket: int) -> str:
    if not published_at or len(published_at) < 4:
        return "unknown"
    try:
        year = int(published_at[:4])
    except ValueError:
        return "unknown"
    lo = year - (year % bucket)
    return f"{lo}-{lo + bucket - 1}"


@register("build_prints")
def run(ctx: StageContext) -> None:
    _build(ctx, "voice", "ecapa-voxceleb")


@register("build_faceprints")
def run_faces(ctx: StageContext) -> None:
    """Same construction for faces: a face ages and a show restyles, so eras matter here
    too.
    """
    _build(ctx, "face", "vit_tiny_arcface_ms1mv3")


MIN_PRINT_S = 300.0


def _build(ctx: StageContext, modality: str, model: str) -> None:
    c = ctx.cfg.section("cluster")
    bucket = c.get("era_years", 3)
    per_era = c.get("prints_per_era", 1)
    floor = float(c.get("min_print_s", MIN_PRINT_S))

    acc, dur = defaultdict(list), defaultdict(float)
    for entity_id, published_at, vec, extent, _cl in ctx.store.labelled_vectors(modality):
        key = (entity_id, era_of(published_at, bucket))
        acc[key].append(vec)
        dur[key] += extent

    # A print needs a floor of evidence: a print from a few seconds is broader, not just
    # less certain, and clears `min_assign` against many voices at once. Below the floor
    # the person keeps every human assertion but generates no machine ones. A person
    # whose row says the floor does not apply is an operator's exception, and the run
    # log names each forced print.
    forced = {e.id for e in ctx.store.get_entities()
              if (e.metadata or {}).get("print_floor_override")}
    thin = sorted(k for k, secs in dur.items() if secs < floor and k[0] not in forced)
    names = ctx.store.entity_names()
    for key in thin:
        ctx.log(f"    {names.get(key[0],'?'):<20} {key[1]:<10} "
                f"{len(acc[key]):>6} obs  {dur[key]/60:5.1f} min, under "
                f"min_print_s, no print")
        acc.pop(key)
    for key, secs in dur.items():
        if secs < floor and key[0] in forced and key in acc:
            ctx.log(f"    {names.get(key[0],'?'):<20} {key[1]:<10} "
                    f"{len(acc[key]):>6} obs  {secs/60:5.1f} min, under "
                    f"min_print_s, FORCED by the operator's override")

    if not acc:
        # Nothing to rebuild from. Clearing here would destroy a gallery seeded
        # from an export, or silently empty a real one if the labels were lost.
        ctx.log(f"  build_prints: no labelled {modality}; keeping existing prints")
        return

    ctx.store.clear_entity_embeddings(modality=modality)
    rows = []
    for (entity_id, era), embs in sorted(acc.items()):
        for v in exemplars(np.stack(embs), per_era):
            rows.append(Embedding(
                id=None, entity_id=entity_id, modality=modality,
                model=model, partition=era, dim=len(v),
                vec=v.astype(np.float32).tobytes(),
                produced_by_run_id=ctx.run_id))
        ctx.log(f"    {names.get(entity_id,'?'):<20} {era:<10} "
                f"{len(embs):>6} obs  {dur[(entity_id, era)]/3600:5.2f} h")
    ctx.store.add_embeddings(rows)
    ctx.log(f"  build_prints: {len(rows)} {modality} prints "
            f"across {len(acc)} entity-eras; {len(thin)} entity-eras under "
            f"{floor:.0f}s of evidence skipped")
