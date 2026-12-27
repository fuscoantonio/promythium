"""Replace a stored source video with its audio track, in the bucket.

The ordering is the design. Where `media_path` is NULL the bucket object is
the only durable copy of the audio, so:

    download, extract, verify the size, upload, confirm it landed,
    repoint media_key, only then delete the video

If the process dies before the delete, the row still names an object that
exists and the next pass redoes the work.
"""
import subprocess
from pathlib import Path

from . import media as media_mod
from . import storage

VIDEO = (".mp4", ".mkv", ".webm", ".mov", ".m4v")

# An audio track under this fraction of the video's size is not an audio track
# (ffmpeg writing a header and little else).
MIN_SHARE = 0.005

# A container that accepts the codec as is, since this is `-c:a copy`: `.m4a`
# refuses Opus. Matroska holds essentially anything.
SUFFIX = {"aac": ".m4a", "alac": ".m4a", "mp3": ".mp3", "opus": ".opus",
          "vorbis": ".ogg", "flac": ".flac", "ac3": ".ac3", "eac3": ".eac3"}
FALLBACK = ".mka"
TYPE = {".m4a": "audio/mp4", ".mp3": "audio/mpeg", ".opus": "audio/ogg",
        ".ogg": "audio/ogg", ".flac": "audio/flac", ".mka": "audio/x-matroska",
        ".ac3": "audio/ac3", ".eac3": "audio/eac3"}


def is_video_key(key: str | None) -> bool:
    return bool(key) and Path(key).suffix.lower() in VIDEO


def audio_codec(src: Path, ffprobe: str = "ffprobe") -> str:
    out = subprocess.run(
        [ffprobe, "-v", "error", "-select_streams", "a:0",
         "-show_entries", "stream=codec_name", "-of", "csv=p=0", str(src)],
        check=True, capture_output=True, text=True)
    return out.stdout.strip().splitlines()[0] if out.stdout.strip() else ""


def audio_of(src: Path, dest_stem: Path, ffmpeg: str = "ffmpeg",
             ffprobe: str = "ffprobe") -> Path:
    """Stream-copy the audio out of a video. No re-encode, which is what makes
    deleting the video defensible.
    """
    codec = audio_codec(src, ffprobe=ffprobe)
    dest = dest_stem.with_suffix(SUFFIX.get(codec, FALLBACK))
    subprocess.run([ffmpeg, "-v", "error", "-y", "-i", str(src),
                    "-vn", "-c:a", "copy", str(dest)], check=True)
    return dest


def compact_key(store, content_id: int, key: str, external_id: str,
                workspace: str, tmp: Path, ffmpeg: str = "ffmpeg",
                ffprobe: str = "ffprobe", log=print) -> str | None:
    """One content's bucket object, video to audio. Returns the new key, or None if
    anything did not add up (the video is then still there and still referenced).
    """
    src = storage.get_file(key, tmp / Path(key).name)
    got = src.stat().st_size
    if got == 0:
        log(f"  {external_id}: downloaded 0 bytes, leaving it alone")
        return None

    out = audio_of(src, tmp / external_id, ffmpeg=ffmpeg, ffprobe=ffprobe)
    kept = out.stat().st_size
    if kept < got * MIN_SHARE:
        log(f"  {external_id}: audio is {kept:,}B of {got:,}B, refusing")
        return None

    new_key = media_mod.audio_key(workspace, external_id, out.suffix)
    # Bucket named explicitly: `put_file` defaults to the PUBLIC bucket.
    storage.put_file(out, new_key,
                     content_type=TYPE.get(out.suffix, "application/octet-stream"),
                     to_bucket=storage.private_bucket(),
                     cache_control="private, no-store")
    # The upload returning is not the object existing, and this is the last
    # moment the video can still be recovered.
    if not storage.head(new_key):
        log(f"  {external_id}: the audio is not in the bucket, keeping the video")
        return None

    store.set_media_key(content_id, new_key)
    storage.delete_object(key)
    log(f"  retain  {got / 1e9:.2f} GB video -> {kept / 1e6:.0f} MB "
        f"{out.suffix[1:]} in the bucket (freed {(got - kept) / 1e9:.2f} GB)")
    src.unlink(missing_ok=True)
    out.unlink(missing_ok=True)
    return new_key
