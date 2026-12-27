"""Source adapters, and which one owns a URI. Shared by `add` and the `ingest` stage."""
from .youtube_source import YouTubeSource


def build(cfg) -> list:
    sources_cfg = cfg.section("sources") or {}
    return [YouTubeSource(sources_cfg.get("youtube", {}))]


def for_uri(sources, uri: str):
    return next((s for s in sources if s.handles(uri)), None)


def external_id_for(sources, uri: str) -> str | None:
    fn = getattr(for_uri(sources, uri), "external_id_of", None)
    return fn(uri) if callable(fn) else None
