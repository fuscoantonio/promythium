"""Recompute the per-entity rollups, so a person page is one indexed read.

Keyed by modality, not by one medium's channels: the rollup is a fold over
(entity, modality, content) triples in `src/rollup.py`.
"""
from .. import rollup as rollup_mod
from .base import StageContext, register


@register("entity_stats")
def run(ctx: StageContext) -> None:
    n = ctx.store.rebuild_entity_stats()
    ctx.log(f"  entity_stats {n:,} entities")
    # Portraits are stored as entity_media rows carrying this run, so a re-clustering
    # cannot move a face and a person's pinned media is never touched.
    m = ctx.store.replace_entity_media(rollup_mod.PORTRAIT, ctx.store.rank_portraits(),
                                       ctx.run_id)
    ctx.log(f"  portraits {m:,} rows")
