"""Count how often each word is said per content, and by whom, so the stats
engine need not scan every word. Until it has run, the stats engine takes the
live query.
"""
from .base import StageContext, register


@register("word_counts")
def run(ctx: StageContext) -> None:
    n = ctx.store.rebuild_word_counts()
    ctx.log(f"  word_counts {n:,} rows")
