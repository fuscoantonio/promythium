"""Face tracks -> observations.

One observation per TRACK, not per detection; per-frame boxes ride inside
`locator` as a trajectory. A posted result carries no pixels: crops are
written and uploaded where the tracking happened, under the key recorded here.
"""
from pathlib import Path

from .. import media
from promythium_engine.types import FaceTracking, decode
from ..models import Observation
from .base import register_persist


def crops_dir(cfg, boundary: str, content) -> Path:
    """Aligned face crops for this content, inside its boundary.

    The boundary is in the PATH because two workspaces may hold the same
    external_id; without it they silently overwrite each other's crops.
    """
    root = Path(cfg.section("detect_faces").get("crops_dir", "data/crops"))
    return root / boundary / (content.external_id or str(content.id))


@register_persist("faces")
def persist(store, cfg, content, run_id, body, log=print) -> None:
    if body is None:
        # the engine shed the capability: audio-only media has no faces
        log("  faces: no video, nothing to detect")
        return
    result = decode(body, FaceTracking)
    if not result.tracks:
        log(f"  faces: {result.frames_seen:,} frames, no tracks")
        return

    observations, n_crops = [], 0
    for track_no, track in enumerate(result.tracks):
        n_crops += len(track.crops)
        observations.append(Observation(
            id=None, content_id=content.id, locator_type="seconds",
            start_pos=track.start, end_pos=track.end,
            modality="face", evidence_type="face_track",
            locator={"bbox": list(track.face_box),
                     "body": list(track.body_box),
                     "trajectory": [list(step) for step in track.trajectory],
                     "frame_size": [result.frame_width, result.frame_height]},
            evidence={"score_median": track.score_median,
                      "frames": track.frames,
                      "track": track_no, "crops": len(track.crops),
                      # recorded so serving reads a value rather than
                      # globbing a directory it may not have
                      "crop_key": media.crop_key(
                          store.workspace_slug,
                          content.external_id or str(content.id), track_no)},
            produced_by_run_id=run_id))

    store.replace_observations(content.id, observations,
                               modality="face", run_id=run_id)
    total = sum(o.end_pos - o.start_pos for o in observations)
    log(f"  faces {len(observations):>5} tracks, {n_crops:,} aligned crops, "
        f"{result.frames_seen:,} frames @{result.sample_fps:g}fps  "
        f"({total/60:.1f} min screen time)")
