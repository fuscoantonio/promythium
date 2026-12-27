"""A stable way to point at a place in the archive, and what it resolves to.

Segment ids are not addresses: `attribute` replaces a content's segments on
every run, so anything a person keeps (a bookmark, a link, a clip) is
`(external_id, seconds)`, never a segment id.
"""
import re
from . import locator

REF = re.compile(r"^(?P<external_id>[\w-]+)@(?P<seconds>\d+(?:\.\d+)?)$")


def ref(external_id: str, seconds: float) -> str:
    return f"{external_id}@{seconds:.2f}"


def parse(text: str) -> tuple[str, float]:
    m = REF.match((text or "").strip())
    if not m:
        raise ValueError(
            f"not a moment reference: {text!r}. Expected <external_id>@<seconds>, "
            f"e.g. aB3dE6gH9jK@1557.30")
    return m["external_id"], float(m["seconds"])


def of(doc: dict) -> str:
    """The reference for a search hit."""
    return ref(doc["external_id"], float(doc.get("start_pos") or 0.0))


def resolve(store, external_id: str, seconds: float,
            before: float = 15.0, after: float = 30.0, content=None) -> dict | None:
    """A moment with enough context to judge it. None if the content is gone.

    `content` may be passed by a caller resolving many moments of the same
    content, so the row is read once."""
    if content is None:
        content = store.find_content_by_external_id(external_id)
    if content is None:
        return None
    lines = store.segments_in_range(
        content.id, max(0.0, seconds - before), seconds + after)
    # a ref is made from a segment's start_pos, so resolve to the nearest start:
    # segments overlap, and "first containing the instant" picks the wrong one.
    anchor = min(lines, key=lambda l: abs(l["start_pos"] - seconds),
                 default=None)
    # snapped to segment edges so a clip does not start mid-word
    clip_start = lines[0]["start_pos"] if lines else seconds
    clip_end = lines[-1]["end_pos"] if lines else seconds
    return {
        "ref": ref(external_id, seconds),
        "external_id": external_id,
        "content_id": content.id,
        "content_title": content.title,
        "published_at": content.published_at,
        # a content with no recognised host still resolves; it just cannot deep-link
        "uri": content.uri,
        "content_type": content.type,
        "locator_type": content.extent_unit or "seconds",
        "seconds": seconds,
        "chapter": (anchor or {}).get("chapter"),
        "speaker": (anchor or {}).get("speaker"),
        "speaker_verified": (anchor or {}).get("speaker_verified"),
        "text": (anchor or {}).get("text"),
        "clip": {"start": clip_start, "end": clip_end},
        "url": locator.link(content.uri, external_id, seconds),
        "lines": [{"start_pos": l["start_pos"], "end_pos": l["end_pos"],
                   "speaker": l["speaker"],
                   # carried so the reader can tell an unconfirmed name from a confirmed one
                   "speaker_verified": l.get("speaker_verified"),
                   "text": l["text"],
                   "anchor": anchor is not None and l["observation_id"] == anchor["observation_id"]}
                  for l in lines],
    }


def transcript(m: dict, width: int = 96) -> str:
    """The window as a person reads it, anchor marked."""
    out = []
    for line in m["lines"]:
        mm, ss = divmod(int(line["start_pos"]), 60)
        hh, mm = divmod(mm, 60)
        mark = ">" if line["anchor"] else " "
        who = (line["speaker"] or "UNKNOWN")[:14]
        out.append(f"{mark} {hh}:{mm:02d}:{ss:02d}  {who:<14} {line['text'][:width]}")
    return "\n".join(out)
