"""Index where each entity is named in the speech, so a person page reads one
entity's rows instead of scanning all speech. Uses the same prefilter and
whole-word rule as the live query, which the read path falls back to while this
has never run.
"""
from .base import StageContext, register


@register("entity_mentions")
def run(ctx: StageContext) -> None:
    n = ctx.store.rebuild_entity_mentions()
    ctx.log(f"  entity_mentions {n:,} mentions")
