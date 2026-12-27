"""Recompute the ranked stretches each entity is part of.

Its own stage rather than part of `entity_stats` because it must run AFTER
`readings` as well as `attribute`: a new reading changes which stretches an
entity is most part of without touching a single assertion.

Corpus scope: one pass over every entity. The read path computes on a miss.
"""
from .base import StageContext, register


@register("entity_readings")
def run(ctx: StageContext) -> None:
    n = ctx.store.rebuild_entity_readings()
    ctx.log(f"  entity_readings {n:,} entities")
