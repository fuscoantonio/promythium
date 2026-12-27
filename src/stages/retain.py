"""Reduce a processed content to its durable artifacts: keep audio and keyframes,
discard the source video.

A retention policy, opt-in, applied by the host once every video reader is done. Its
`after` tuple in the scheduler is the safety mechanism: a video capability missing
from it gets its input deleted before it runs. Anything needing continuous frames
cannot be re-run afterwards and must keep its own artifact at detection time.
"""
import tempfile
from pathlib import Path

from .. import compaction
from promythium_engine.media import audio_path_for, extract_audio, has_video, verify_media
from .base import StageContext, register


def _compact_bucket(ctx: StageContext) -> bool:
    """Evict the source video from the bucket, if that is where it still is. Returns
    True when it handled the content, so the local path below speaks only about local
    files.
    """
    content = ctx.content
    if not compaction.is_video_key(content.media_key):
        return False
    # The `after` tuple makes deleting a source safe. This check guards what it cannot
    # see: frames cut but not yet written down, so a re-derivation would need the video
    # back.
    if not ctx.store.content_ids_with_evidence("keyframe") & {content.id}:
        ctx.log(f"  retain: {content.external_id} is video whose keyframes "
                f"are not cut yet, leaving it alone")
        return True
    media_cfg = ctx.cfg.section("media")
    with tempfile.TemporaryDirectory(prefix="retain-") as tmp:
        compaction.compact_key(
            ctx.store, content.id, content.media_key, content.external_id,
            ctx.store.workspace_slug, Path(tmp),
            ffmpeg=media_cfg.get("ffmpeg", "ffmpeg"),
            ffprobe=media_cfg.get("ffprobe", "ffprobe"), log=ctx.log)
    return True


@register("retain")
def run(ctx: StageContext) -> None:
    c = ctx.cfg.section("retain")
    content = ctx.content
    media_cfg = ctx.cfg.section("media")
    ffmpeg = media_cfg.get("ffmpeg", "ffmpeg")
    ffprobe = media_cfg.get("ffprobe", "ffprobe")

    if not c.get("discard_video", False):
        ctx.log("  retain: discard_video off, keeping source media")
        return

    if _compact_bucket(ctx):
        return

    path_str = content.media_path
    if not path_str:
        ctx.log("  retain: no media to compact")
        return

    path = Path(path_str)
    if not path.exists():
        ctx.log(f"  retain: {path.name} already gone")
        return
    mode = c.get("audio_format", "copy")
    audio_path = audio_path_for(path, mode, ffprobe=ffprobe)

    if not has_video(path, ffprobe=ffprobe):
        # Already compacted. In flac16 mode an earlier pass may have left a
        # stream-copied container behind; `redo retain` upgrades it in place.
        if mode == "flac16" and path.suffix != ".flac":
            if not audio_path.exists():
                extract_audio(path, audio_path, mode, ffmpeg=ffmpeg)
            if not verify_media(audio_path, content.extent,
                                ffmpeg=ffmpeg, ffprobe=ffprobe):
                audio_path.unlink(missing_ok=True)
                raise RuntimeError(
                    f"converted audio for {content.external_id} failed "
                    f"verification; original kept")
            was = path.stat().st_size / 1e6
            now = audio_path.stat().st_size / 1e6
            ctx.store.set_media_path(content.id, str(audio_path))
            path.unlink()
            ctx.log(f"  retain  {was:.0f} MB {path.suffix} -> {now:.0f} MB flac "
                    f"16k mono (freed {was - now:.0f} MB)")
            return
        ctx.log(f"  retain: {path.name} is already audio-only")
        return

    if not audio_path.exists():
        extract_audio(path, audio_path, mode, ffmpeg=ffmpeg)

    # verify before unlinking: a bad extraction that deletes anyway turns a
    # recoverable state into a re-download
    if not verify_media(audio_path, content.extent,
                        ffmpeg=ffmpeg, ffprobe=ffprobe):
        audio_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"extracted audio for {content.external_id} failed verification; "
            f"source video kept")

    video_mb = path.stat().st_size / 1e6
    audio_mb = audio_path.stat().st_size / 1e6

    # Repoint first, then delete: if the process dies between the two, the row
    # names a file that exists rather than one that does not.
    ctx.store.set_media_path(content.id, str(audio_path))
    path.unlink()

    ctx.log(f"  retain  {video_mb:.0f} MB video -> {audio_mb:.0f} MB audio "
            f"(freed {video_mb - audio_mb:.0f} MB)")
