"""Keyframes, kept because `retain` discards the video afterwards.

Written at source height, not model input size, so later uses such as OCR stay
possible. Writes no rows; the run record marks the content sampled.
"""
from pathlib import Path

from promythium_engine.types import KeyframeSample, decode
from .base import register_persist


def frames_dir(cfg, boundary: str, content) -> Path:
    """Keyframes for this content, inside its boundary.

    The boundary is in the path because two workspaces may hold the same
    external_id, and without it they would overwrite each other's frames.
    """
    root = Path(cfg.section("frames").get("dir", "data/frames"))
    return root / boundary / (content.external_id or str(content.id))


@register_persist("keyframes")
def persist(store, cfg, content, run_id, body, log=print) -> None:
    if body is None:
        log("  frames: audio-only media, nothing to sample")
        return
    result = decode(body, KeyframeSample)
    if not result.files:
        # zero frames would mark the content sampled; it is a failure
        raise RuntimeError(f"no frames extracted for {content.external_id}")
    log(f"  frames {len(result.files):,} keyframes @{result.interval_s:g}s")
