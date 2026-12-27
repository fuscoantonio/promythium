"""Push what was WRITTEN on screen into the search index, as words.

Scoped to one content. Runs after `ocr_frames`, which writes the observations, and
`chapters`, so a caption can say which chapter it fell in.
"""
from .. import span
from .base import StageContext, register


def documents(store, content) -> list[dict]:
    chapters = store.chapters_for(content.id)
    out = []
    for obs, _vec, _human in store.observations_for(content.id, modality="text",
                                                    with_embedding=False):
        if obs.evidence_type != "ocr":
            continue
        text = " ".join(str(obs.text or "").split())
        if not text:
            continue
        start = float(obs.start_pos)
        out.append({
            "observation_id": obs.id, "content_id": content.id,
            "external_id": content.external_id,
            "content_title": content.title,
            "published_at": content.published_at,
            "start_pos": start, "end_pos": float(obs.end_pos),
            "chapter": span.chapter_at(chapters, start),
            "text": text,
        })
    return out


@register("index_onscreen")
def run(ctx: StageContext) -> None:
    index = ctx.extra.get("onscreen_index")
    if index is None:
        ctx.log("  index_onscreen: no search backend configured, skipping")
        return
    cid = ctx.content.id
    # The search index is a public surface no route filter can reach behind, so content
    # that needs an entitlement is kept out of it, and marking one already indexed
    # deletes what is there: that is why this deletes rather than merely returning.
    if ctx.content.entitlement:
        index.delete_content(cid)
        ctx.log(f"  index_onscreen: {ctx.content.external_id} needs "
                f"'{ctx.content.entitlement}', left out of the index")
        return
    # an OCR re-run replaces the observations and their ids, so the previous generation
    # must go or it survives as hits that resolve to nothing
    index.delete_content(cid)
    n = index.upsert(documents(ctx.store, ctx.content))
    ctx.log(f"  index_onscreen {n:,} documents into {type(index).__name__}")
