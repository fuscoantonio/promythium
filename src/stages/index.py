"""Push the read model into the search index, one content at a time.

The index is a disposable projection: everything in it must be rebuildable from
the store alone, because a full rebuild is the recovery path.
"""
from .base import StageContext, register


@register("index")
def run(ctx: StageContext) -> None:
    index = ctx.extra.get("search_index")
    if index is None:
        ctx.log("  index: no search backend configured, skipping")
        return
    cid = ctx.content.id
    # No route filter reaches behind the index, so members-only content is kept
    # out of it. Deletes rather than returns: content marked after it was
    # indexed must be removed.
    if ctx.content.entitlement:
        index.delete_content(cid)
        ctx.log(f"  index: {ctx.content.external_id} needs "
                f"'{ctx.content.entitlement}', left out of the index")
        return
    docs = list(ctx.store.segments_for_index(content_id=cid))
    if ctx.unchanged(docs):
        ctx.log(f"  index {len(docs):,} documents unchanged")
        return
    # segment ids are reissued by re-attribution, so upsert alone would leave
    # the previous generation behind as hits that resolve to nothing
    index.delete_content(cid)
    n = index.upsert(docs)
    ctx.log(f"  index {n:,} documents into {type(index).__name__}")
