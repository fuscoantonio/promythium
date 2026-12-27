"""How a position is named, and where it points, for each kind of content.

Nothing downstream may assume a video: `content.type` is video, audio, episode,
book, comic_issue, film, document or text, and a position is `seconds`, `char_offset` or `panel`.
LOCATORS (keyed on locator_type) says what kind of position it is; PROVIDERS
(keyed on the content's uri) says where it points. Content with no recognised
provider is not an error: it resolves to its own moment page.
"""
import re

LOCATORS = {
    "seconds": {
        "verb": "Watch", "here": "Play", "unit": "timestamp",
        "said_by": "said by", "extent": "runtime",
    },
    "char_offset": {
        "verb": "Read", "here": "Read", "unit": "offset",
        "said_by": "written by", "extent": "length",
    },
    "panel": {
        "verb": "Open", "here": "Open", "unit": "panel",
        "said_by": "in balloon", "extent": "pages",
    },
}
FALLBACK = LOCATORS["seconds"]

# Ordered; first match wins. `at` is the position already offset by any
# lead-in, as an int, because no host accepts fractional seconds.
PROVIDERS = (
    {"name": "YouTube", "match": r"(?:youtube\.com|youtu\.be)",
     "href": "https://youtu.be/{external_id}?t={at}", "locator": "seconds"},
    {"name": "Vimeo", "match": r"vimeo\.com",
     "href": "https://vimeo.com/{external_id}#t={at}s", "locator": "seconds"},
    {"name": "Internet Archive", "match": r"archive\.org",
     "href": "https://archive.org/details/{external_id}#start/{at}",
     "locator": "seconds"},
)


# The words shown to a reader for a `content` row: "3 episodes", not "3 contents".
TYPES = {
    "video":       {"one": "video",   "many": "videos",   "section": "Videos"},
    "audio":       {"one": "audio",   "many": "audio",    "section": "Audio"},
    "episode":     {"one": "episode", "many": "episodes", "section": "Episodes"},
    "book":        {"one": "book",    "many": "books",    "section": "Books"},
    "comic_issue": {"one": "issue",   "many": "issues",   "section": "Issues"},
    "film":        {"one": "film",    "many": "films",    "section": "Films"},
    "document":    {"one": "document", "many": "documents", "section": "Documents"},
    "text":        {"one": "text",    "many": "texts",    "section": "Texts"},
}
TYPE_FALLBACK = {"one": "work", "many": "works", "section": "Works"}


def nouns(content_type: str | None) -> dict:
    return TYPES.get(content_type or "", TYPE_FALLBACK)


def spec(locator_type: str | None) -> dict:
    return LOCATORS.get(locator_type or "", FALLBACK)


def provider_for(uri: str | None, locator_type: str | None) -> dict | None:
    if not uri:
        return None
    for p in PROVIDERS:
        if re.search(p["match"], uri, re.I) and p["locator"] == (locator_type or "seconds"):
            return p
    return None


def format_position(value: float, locator_type: str | None) -> str:
    if (locator_type or "seconds") == "seconds":
        total = int(value)
        h, rem = divmod(total, 3600)
        m, s = divmod(rem, 60)
        return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"
    if locator_type == "panel":
        return f"panel {int(value)}"
    return f"{int(value):,}"


def total_extent(value: float, locator_type: str | None) -> dict:
    lt = locator_type or "seconds"
    if lt == "seconds":
        return {"value": round(value / 3600), "unit": "hours"}
    if lt == "panel":
        return {"value": int(value), "unit": "panels"}
    if lt == "char_offset":
        return {"value": int(value), "unit": "characters"}
    return {"value": int(value), "unit": "units"}


def link(uri: str | None, external_id: str, seconds: float) -> str | None:
    """The content's own host at that second, or None when it has no recognised host."""
    p = provider_for(uri, "seconds")
    return p["href"].format(external_id=external_id, at=max(0, round(seconds))) if p else None


def link_pattern(uri: str | None, external_id: str) -> str | None:
    """`link` with `{t}` where the second goes, for a client that fills it in."""
    p = provider_for(uri, "seconds")
    return p["href"].format(external_id=external_id, at="{t}") if p else None


def action(*, uri, external_id, locator_type, position, ref, lead: float = 0.0):
    """Always returns something: content that cannot be deep-linked into still
    opens in its own moment page."""
    sp = spec(locator_type)
    shown = format_position(position, locator_type)
    p = provider_for(uri, locator_type)
    if p:
        # Round, not truncate: int() drops the fraction on top of the lead and the
        # host then snaps to the keyframe before that, jumping seconds back.
        at = max(0, round(position - lead)) if locator_type in (None, "seconds") \
            else int(position)
        return {"label": f"{sp['verb']} at {shown}", "position": shown,
                "href": p["href"].format(external_id=external_id, at=at),
                "external": True, "provider": p["name"]}
    return {"label": f"{sp['here']} at {shown}", "position": shown,
            "href": f"/m/{ref}", "external": False, "provider": None}
