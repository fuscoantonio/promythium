"""Push the readings into the keyword search index, one content at a time, so a
name can be looked up literally (a vector index cannot match a string).
"""
from .. import span
from . import section_activities as activities_mod
from .base import StageContext, register
from .readings import published


def documents(store, content, cfg=None) -> list[dict]:
    """One flat document per published reading. The division on the same span,
    if any, lends its title; who was heard and seen ride along for the
    `speaker` filter."""
    present = span.Presence(store, content.id, names=store.entity_names())
    divisions = store.divisions_for(content.id)
    titles = {(round(float(d["start_pos"]), 3), round(float(d["end_pos"]), 3)):
              d.get("title") for d in divisions}
    # Only labels search offers, given under the current version.
    conf = activities_mod.settings(cfg)
    shown = set(activities_mod.offered(cfg))
    labelled = (activities_mod.current(store, content.id, conf["version"])
                if shown else {})
    out = []
    for r in published(store.readings_for(content.id), divisions):
        reading = r["reading"].strip()
        start, end = float(r["start_pos"]), float(r["end_pos"])
        who = present.context(start, end)
        out.append({
            "observation_id": r["id"], "content_id": content.id,
            "external_id": content.external_id,
            "content_title": content.title,
            "published_at": content.published_at,
            "start_pos": start, "end_pos": end,
            "section_title": titles.get((round(start, 3), round(end, 3))),
            "chapter": present.chapter(start),
            "reading": reading,
            "heard": [p["name"] for p in who["heard"]],
            "seen": [p["name"] for p in who["seen"]],
            "on_screen": [o["text"] for o in who["on_screen"]],
            "activities": sorted(set(labelled.get(int(r["id"]), ())) & shown),
        })
    return out


@register("index_readings")
def run(ctx: StageContext) -> None:
    index = ctx.extra.get("readings_index")
    if index is None:
        ctx.log("  index_readings: no search backend configured, skipping")
        return
    cid = ctx.content.id
    # No route filter reaches behind the index, so members-only content is kept
    # out of it. Deletes rather than returns: content marked after it was
    # indexed must be removed.
    if ctx.content.entitlement:
        index.delete_content(cid)
        ctx.log(f"  index_readings: {ctx.content.external_id} needs "
                f"'{ctx.content.entitlement}', left out of the index")
        return
    docs = documents(ctx.store, ctx.content, ctx.cfg)
    if ctx.unchanged(docs):
        ctx.log(f"  index_readings {len(docs):,} documents unchanged")
        return
    # a superseded reading's id is gone, so upsert alone would leave the
    # previous generation behind as hits that resolve to nothing
    index.delete_content(cid)
    n = index.upsert(docs)
    ctx.log(f"  index_readings {n:,} documents into {type(index).__name__}")
