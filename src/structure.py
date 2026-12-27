"""A content's own declared structure (chapters, table of contents, ...),
whatever the medium calls it.

Sources are registered per `locator_type`, as `locator.LOCATORS` is. A medium
with no registered source is not an error: the section layer derives its own
boundaries.
"""
from typing import Any, Callable, Iterable, NamedTuple


class Mark(NamedTuple):
    """One boundary a source declared. `origin` records who said so: a
    publisher's boundary and an inferred one must never be weighed the same."""
    pos: float
    title: str | None = None
    origin: str = "source"


SOURCES: dict[str, Callable[[Any, Any], Iterable[Mark]]] = {}


def register(locator_type: str, fn: Callable[[Any, Any], Iterable[Mark]]) -> None:
    SOURCES[locator_type] = fn


def marks(store, content, locator_type: str | None) -> tuple[Mark, ...]:
    """Every boundary the source declared for this content: ordered,
    de-duplicated and inside the extent, handled here so no source has to."""
    fn = SOURCES.get(locator_type or "")
    if fn is None:
        return ()
    extent = getattr(content, "extent", None)
    seen: dict[float, Mark] = {}
    for m in fn(store, content) or ():
        pos = float(m.pos)
        if pos < 0 or (extent and pos >= float(extent)):
            continue
        # first title wins: a repeated position is one division described twice
        seen.setdefault(round(pos, 3), m._replace(pos=pos))
    return tuple(sorted(seen.values(), key=lambda m: m.pos))


def _timed_chapters(store, content) -> Iterable[Mark]:
    """Marks from the `chapter` table. Registered for `seconds` only: nothing
    writes other media's structure yet."""
    for ch in store.chapters_for(content.id):
        pos = ch.get("start_pos")
        if pos is None:
            continue
        yield Mark(float(pos), (ch.get("title") or "").strip() or None, "source")


register("seconds", _timed_chapters)
