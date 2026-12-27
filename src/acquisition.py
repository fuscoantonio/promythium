"""Fetch the media a content row points at, and prove it arrived intact.

Not a stage: fetching bytes is a PRECONDITION of any capability that needs
media. The ledger name stays `ingest` (run rows are frozen vocabulary), so an
upload and a fetch converge on the same record: the host holds bytes, verified.

A file failing verification is deleted, not kept: yt-dlp's `--no-overwrites`
would otherwise skip re-fetching a truncated download forever.

Retries are bounded and backed off: bulk fetching gets the IP blocked, and a
hard block is not solved by trying harder.
"""
import time
from dataclasses import replace
from pathlib import Path

from . import media
from . import storage
from promythium_engine.media import probe_duration, verify_media
from .models import RECUT_KEY, SourceItem


def fetch(store, cfg, content, sources, log=print) -> None:
    """Fetch one content's media. Raises when nothing verified arrives."""
    c = cfg.section("ingest")
    if not content.uri:
        raise RuntimeError(f"content {content.id} has no uri to fetch from")

    media_cfg = cfg.section("media")
    bins = {"ffmpeg": media_cfg.get("ffmpeg", "ffmpeg"),
            "ffprobe": media_cfg.get("ffprobe", "ffprobe")}

    # WHAT LENGTH THIS FETCH IS TRYING TO LAND. `content.extent` describes the
    # media we HOLD; after a re-cut the source's new length sits in the marker,
    # and `extent` follows only once bytes of that length land.
    recut = (content.metadata or {}).get(RECUT_KEY) or {}
    expected_s = recut.get("source_s") or content.extent

    # a recorded media_path proves a fetch was attempted, not that it finished
    path = None
    # `and not recut`: bytes already here are the ones being replaced, and they
    # pass verification against the old extent.
    if content.media_path and not recut:
        existing = Path(content.media_path)
        if existing.exists() and verify_media(existing, content.extent, **bins):
            # Kept, and the ingest COMPLETED from here, not returned early: a
            # download whose lease was lost is on disk with no key yet.
            log(f"  have {existing.name} already; completing the ingest")
            path = existing
        else:
            if existing.exists():
                log(f"  {existing.name} failed verification, refetching")
                existing.unlink()
            store.set_media_path(content.id, None)

    if path is None:
        path = _download(store, cfg, content, sources, bins, log, expected_s)

    normalize(store, content.id, content.external_id or str(content.id),
              path, log=log)

    # AFTER `normalize`, so a fetch that raises leaves the marker standing and
    # the next pass tries again.
    if recut:
        store.upsert_content(replace(content, extent=float(expected_s)))
        store.set_content_metadata(content.id, {RECUT_KEY: None})
        log(f"  re-cut repaired: extent {content.extent or 0:.0f}s -> "
            f"{float(expected_s):.0f}s; everything derived from it is now stale")

    pause = float(c.get("pause_s", 0))
    if pause:
        time.sleep(pause)


def _download(store, cfg, content, sources, bins, log,
              expected_s=None) -> Path:
    """Fetch the bytes from the source, verified. Raises when nothing verified
    arrives after the configured attempts.

    `expected_s` is the length to land: the content's extent, or the SOURCE's
    current length when a re-cut is being repaired."""
    if expected_s is None:
        expected_s = content.extent
    c = cfg.section("ingest")
    media_dir = Path(cfg.store.media_dir)
    source = next((s for s in sources or [] if s.handles(content.uri)), None)
    if source is None:
        raise RuntimeError(f"no source adapter handles {content.uri}")

    item = SourceItem(
        external_id=content.external_id, uri=content.uri, title=content.title,
        published_at=content.published_at, duration_s=expected_s,
        metadata=content.metadata or {})

    if not expected_s:
        log("  no expected duration on the content row, so a truncated "
            "download cannot be detected for this one")

    attempts = max(1, int(c.get("retries", 3)))
    backoff = float(c.get("backoff_s", 5))
    path = None

    for attempt in range(1, attempts + 1):
        fetched = source.fetch_media(item, media_dir)
        if fetched and Path(fetched).exists():
            candidate = Path(fetched)
            if verify_media(candidate, expected_s, **bins):
                path = candidate
                break
            decoded = probe_duration(str(candidate), ffprobe=bins["ffprobe"])
            log(f"  truncated: {decoded or 0:.0f}s decoded vs "
                f"{expected_s or 0:.0f}s expected, deleting")
            candidate.unlink(missing_ok=True)
        if attempt < attempts:
            log(f"  attempt {attempt}/{attempts} failed, "
                f"retrying in {backoff:.0f}s")
            time.sleep(backoff)
            backoff *= 2

    if path is None:
        raise RuntimeError(
            f"no verified media for {content.external_id} after "
            f"{attempts} attempt(s) via {getattr(source, 'name', source)}")

    store.set_media_path(content.id, str(path))
    log(f"  got  {path.name}  {path.stat().st_size / 1e6:.1f} MB")
    return path

def key_for(store, external_id: str, suffix: str) -> str:
    """Where this content's recording belongs. THE one derivation: the key
    must be identical whichever door the bytes arrive through. `suffix` with
    or without its dot.
    """
    if not suffix.startswith("."):
        suffix = f".{suffix}"
    return media.audio_key(store.workspace_slug, external_id, suffix.lower())


def normalize(store, content_id: int, external_id: str, path: Path,
              log=print) -> str | None:
    """Put verified bytes where ANY node can reach them, and record the key.

    Both intake doors (a fetched uri and an upload) converge here, so nothing
    downstream branches on how the bytes arrived. A key is where the bytes
    ARE; a path is only a cache on one node. Recorded rather than derived: a
    derived key may name an object never uploaded.

    Returns the key, or None when storage is not configured (a single-node
    deployment). Failure is LOGGED, not raised: the bytes are here, and
    `tools/upload_media.py --what audio` is the catch-up.
    """
    if not storage.can_write():
        return None
    if not storage.private_bucket():
        raise storage.NoPrivateBucket(
            "PROMYTHIUM_STORAGE_PRIVATE_BUCKET is unset, and a recording "
            "is not going into the public bucket (#445)")
    key = key_for(store, external_id, path.suffix)
    try:
        storage.put_file(
            path, key,
            media.AUDIO_TYPES.get(path.suffix.lower(),
                                  "application/octet-stream"),
            to_bucket=storage.private_bucket(),
            # not cached at an edge: an edge copy outlives a deletion
            cache_control="private, no-store")
        store.set_media_key(content_id, key)
        log(f"  sent {key}")
        return key
    except Exception as exc:          # noqa: BLE001
        log(f"  storage: upload failed ({exc}); the file is on this disk")
        return None


#: A partial untouched this long is no upload in flight: one being written stays fresh.
PARTIAL_STALE_S = 3600.0


def remove_partials(media_dir, log=print, now: float | None = None) -> int:
    """An upload's partial file outlives it only when a service died mid-upload.
    Two instances share the media volume, so only a stale one goes."""
    now = time.time() if now is None else now
    gone = 0
    for part in Path(media_dir).glob("*.part"):
        if now - part.stat().st_mtime < PARTIAL_STALE_S:
            continue
        part.unlink(missing_ok=True)
        gone += 1
        log(f"[service] removed a broken-off upload: {part.name}")
    return gone
