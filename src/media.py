"""Where a stored image lives, as one answer in one place.

The key is derived from the data, never from listing a directory (object
storage has no cheap glob). With `media.url` set, keys become public URLs and
the service serves no bytes.
"""
from typing import Any

import re

# `00007_000123.45.jpg` -> track 7. The on-disk name carries a timestamp; the
# key does not.
CROP_NAME = re.compile(r"^(\d{5})_[\d.]+\.jpg$")

FRAME_KEY = "frames/{workspace}/{external_id}/{index:06d}.jpg"
CROP_KEY = "crops/{workspace}/{external_id}/{track:05d}.jpg"
# By page number from 1, as the engine names them (#42).
PAGE_KEY = "pages/{workspace}/{external_id}/{page:06d}.jpg"
# Keeps its own extension: the archive holds several audio formats.
AUDIO_KEY = "audio/{workspace}/{external_id}{suffix}"
# Every crop of one content in a single object, for bulk readers; pages fetch
# the per-track crops.
CROP_ARCHIVE_KEY = "crops-bulk/{workspace}/{external_id}.tar"

AUDIO_TYPES = {".flac": "audio/flac", ".opus": "audio/ogg",
               ".m4a": "audio/mp4", ".mp3": "audio/mpeg",
               ".wav": "audio/wav", ".webm": "audio/webm"}


def frame_index(seconds: float, interval_s: float) -> int:
    """Which keyframe covers `seconds`. Numbered from one."""
    return max(1, int(round(max(0.0, seconds) / max(interval_s, 1e-9))) + 1)


def frame_key(workspace: str, external_id: str, index: int) -> str:
    return FRAME_KEY.format(workspace=workspace, external_id=external_id,
                            index=int(index))


def page_key(workspace: str, external_id: str, page: int) -> str:
    return PAGE_KEY.format(workspace=workspace, external_id=external_id,
                           page=int(page))


def crop_key(workspace: str, external_id: str, track: int) -> str:
    return CROP_KEY.format(workspace=workspace, external_id=external_id,
                           track=int(track))


def audio_key(workspace: str, external_id: str, suffix: str) -> str:
    return AUDIO_KEY.format(workspace=workspace, external_id=external_id,
                            suffix=suffix)


def crop_archive_key(workspace: str, external_id: str) -> str:
    return CROP_ARCHIVE_KEY.format(workspace=workspace,
                                   external_id=external_id)


def base_url(cfg: Any) -> str:
    """The public root the keys hang off, or "" when media is served from
    local disk."""
    from . import storage
    return (str(cfg.section("media").get("url") or "").rstrip("/")
            or storage.public_url())


def url(cfg: Any, key: str) -> str | None:
    root = base_url(cfg)
    return f"{root}/{key}" if root else None


#: How long a signed URL to a private workspace's image lasts.
IMAGE_SIGN_S = 3600


def image_bucket(private: bool) -> str:
    """Where a workspace's frames and crops are written: a private workspace's
    never go to the public bucket, which the world reads by key (#10)."""
    from . import storage
    return storage.private_bucket() if private else storage.bucket()


def image_url(cfg: Any, key: str, private: bool = False,
              expires_s: int = IMAGE_SIGN_S, content_type: str = "image/jpeg") -> str | None:
    """Where one stored frame or crop is read: the public URL, or for a private
    workspace a signed URL into the private bucket that expires."""
    if not private:
        return url(cfg, key)
    from . import storage
    return storage.signed_url(key, expires_s=expires_s, from_bucket=storage.private_bucket(),
                              content_type=content_type)


def frame_url(cfg: Any, workspace: str, external_id: str, seconds: float,
              interval_s: float, private: bool = False) -> str:
    """The bucket's URL for one keyframe, or the service's own route when media
    is not configured or the workspace is private (the route signs)."""
    return ((None if private else url(cfg, frame_key(workspace, external_id,
                                                     frame_index(seconds, interval_s))))
            or f"/api/{workspace}/frame/{external_id}/{int(seconds)}")


def crop_url(cfg: Any, workspace: str, external_id: str, track: int,
             key: str | None = None, private: bool = False) -> str:
    """The bucket's URL for one crop, or the service's own route.

    `key` must be what the row recorded, never derived here: a derived key can
    name an object that was never uploaded.
    """
    return (url(cfg, key) if key and not private else None) or \
        f"/api/{workspace}/crop/{external_id}/{int(track)}"
