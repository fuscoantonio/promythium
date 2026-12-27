"""Episode structure from the source's own chapter markers, read from the
metadata cataloguing already fetched.

Needs no media and no model, so it declares no dependencies: structure is
available for content that has only been CATALOGUED.

A chapter is a DECLARED fact about a stretch, stored as an observation of
`structure` / `chapter` beside the divisions the sections stage derives.
"""
from .base import StageContext, register


def to_rows(chapters, extent: float | None) -> list[dict]:
    """yt-dlp chapter dicts -> chapter rows, ordered and bounded.

    end_time is not always supplied and can run past the content, so it is
    derived: a chapter ends where the next one starts, the last at the
    content's extent. A NULL end_pos would silently drop every later segment
    out of any range join built on it.
    """
    clean = []
    for c in chapters or []:
        start = c.get("start_time")
        title = (c.get("title") or "").strip()
        if start is None or not title:
            continue
        clean.append((float(start), title, c.get("end_time")))
    clean.sort(key=lambda r: r[0])

    rows = []
    for i, (start, title, end) in enumerate(clean):
        if i + 1 < len(clean):
            end = clean[i + 1][0]              # the next boundary always wins
        elif end is None:
            end = extent
        if end is None or end <= start:
            end = extent if extent and extent > start else start
        if extent:
            start, end = min(start, extent), min(float(end), extent)
        rows.append({"idx": i, "start_pos": start, "end_pos": float(end),
                     "title": title})
    return rows


@register("chapters")
def run(ctx: StageContext) -> None:
    chapters = (ctx.content.metadata or {}).get("chapters") or []
    if not chapters:
        # Deliberately does NOT clear: some markers arrived by migration with
        # no `chapters` key in the metadata, and this stage cannot rebuild them.
        ctx.log("  chapters: none in metadata, leaving any existing rows alone")
        return
    rows = to_rows(chapters, ctx.content.extent)
    for r in rows:
        r["locator_type"] = ctx.content.extent_unit or "seconds"
    n = ctx.store.replace_chapters(ctx.content.id, rows, ctx.run_id)
    ctx.log(f"  chapters {n:>4} from source markers")
