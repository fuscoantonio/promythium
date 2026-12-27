"""Object storage for derived images and source recordings (S3-compatible).

The agent uploads what it produced, the key is recorded on its row, and clients
fetch from the bucket directly: the service names where something is and never
carries it.

    PROMYTHIUM_STORAGE_BUCKET          which bucket
    PROMYTHIUM_STORAGE_PUBLIC_URL      what a key is served from
    PROMYTHIUM_STORAGE_ENDPOINT        where to PUT it
    PROMYTHIUM_STORAGE_ACCESS_KEY_ID     |
    PROMYTHIUM_STORAGE_SECRET_ACCESS_KEY | the write credential
    PROMYTHIUM_STORAGE_REGION          the region the endpoint expects; us-east-1
                                       when unset

Unset means "not configured", a supported state: the pipeline keeps writing to
disk and the service keeps serving from it.
"""
import os
import threading
from pathlib import Path

_client_lock = threading.Lock()
_client = None


def bucket() -> str:
    """Where the derived pixels go. PUBLIC: cached at the edge."""
    return os.environ.get("PROMYTHIUM_STORAGE_BUCKET", "").strip()


def private_bucket() -> str:
    """Where raw source material goes, and it is NOT the public bucket.

    UNSET IS EMPTY, NOT THE PUBLIC BUCKET: a fallback would publish every recording
    when the variable is forgotten. Empty makes callers refuse to upload private
    material, the safe direction to be wrong in.
    """
    return os.environ.get("PROMYTHIUM_STORAGE_PRIVATE_BUCKET", "").strip()


def public_url() -> str:
    return os.environ.get("PROMYTHIUM_STORAGE_PUBLIC_URL", "").strip().rstrip("/")


def _credentials() -> tuple[str, str, str]:
    def pick(name: str) -> str:
        return (os.environ.get(f"PROMYTHIUM_STORAGE_{name}") or "").strip()

    return pick("ENDPOINT"), pick("ACCESS_KEY_ID"), pick("SECRET_ACCESS_KEY")


def can_write() -> bool:
    """Whether an upload is possible here. The service answers False and is supposed
    to: it names keys, it does not write them.
    """
    endpoint, key, secret = _credentials()
    return bool(bucket() and endpoint and key and secret)


def can_sign() -> bool:
    """Whether this process can mint a signed GET.

    Not `configured()`: a PUBLIC url needs no credential, signing a private one does.
    Dispatch must ask this rather than assume.
    """
    endpoint, key, secret = _credentials()
    return bool(private_bucket() and endpoint and key and secret)


def configured() -> bool:
    """True on the service, which needs the public root and no credential."""
    return bool(public_url())


def _s3():
    global _client
    with _client_lock:
        if _client is None:
            import boto3  # here, so an unconfigured install never loads it
            endpoint, key, secret = _credentials()
            _client = boto3.client("s3", endpoint_url=endpoint,
                                   aws_access_key_id=key,
                                   aws_secret_access_key=secret,
                                   region_name=os.environ.get(
                                       "PROMYTHIUM_STORAGE_REGION", "").strip() or "us-east-1")
        return _client


class NoPrivateBucket(RuntimeError):
    """Raised rather than writing private material somewhere public."""


# Key prefixes that are SOURCE material, never derived pixels.
PRIVATE_PREFIXES = ("audio", "media", "source", "recordings")


def put_file(path: Path, key: str, content_type: str = "image/jpeg",
             to_bucket: str | None = None, cache_control: str | None = None
             ) -> str:
    """Upload one file and return its key.

    Cached for a year: a key names one immutable object (re-running a stage writes
    the same bytes under the same key).
    """
    where = to_bucket or bucket()
    # This defaults to the PUBLIC bucket, and forgetting to name another is silent,
    # so source material is refused by PREFIX rather than by trusting the caller.
    if where == bucket() and key.split("/", 1)[0] in PRIVATE_PREFIXES:
        raise ValueError(
            f"{key!r} is source material and {where!r} is the public bucket; "
            "pass to_bucket=private_bucket() (#441)")
    _s3().upload_file(
        str(path), where, key,
        ExtraArgs={"ContentType": content_type,
                   "CacheControl": cache_control or "public, max-age=31536000"})
    return key


def signed_url(key: str, expires_s: int = 3600,
               from_bucket: str | None = None,
               content_type: str | None = None) -> str | None:
    """A time-limited GET for one object, or None where nothing is configured.

    Source recordings are not public, so an engine gets a URL that expires and the
    credential stays on the host.
    """
    if not _credentials()[0]:
        return None
    params = {"Bucket": from_bucket or private_bucket(), "Key": key}
    if content_type:
        # what the browser is told the bytes are: a desk's <video> plays `video/mp4`,
        # not an octet stream
        params["ResponseContentType"] = content_type
    return _s3().generate_presigned_url("get_object", Params=params,
                                        ExpiresIn=int(expires_s))


def signed_put_url(key: str, expires_s: int = 3600,
                   content_type: str = "application/octet-stream",
                   to_bucket: str | None = None) -> str | None:
    """A time-limited PUT for ONE object, or None where nothing is configured.

    This is not write access to the corpus: a credential is every key forever,
    including delete, while this is one key, one method, one short window, minted
    only for a node that holds the claim. Verification does NOT move: the host still
    probes the object before recording its key, because a node is not trusted.
    """
    if not can_sign():
        return None
    return _s3().generate_presigned_url(
        "put_object",
        Params={"Bucket": to_bucket or private_bucket(), "Key": key,
                "ContentType": content_type},
        ExpiresIn=int(expires_s))


def get_file(key: str, dest: Path, from_bucket: str | None = None) -> Path:
    """Download one object to `dest`, creating its parent. Returns the path."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    _s3().download_file(from_bucket or private_bucket(), key, str(dest))
    return dest


def delete_object(key: str, from_bucket: str | None = None) -> bool:
    """Remove one object. Used where an upload did not verify: an unverified
    recording must not be mistaken for a good one later.
    """
    if not can_write():
        return False
    _s3().delete_object(Bucket=from_bucket or private_bucket(), Key=key)
    return True


def existing_keys(prefix: str, from_bucket: str | None = None) -> set[str]:
    """Every key under `prefix`, listed once.

    Raises on a failure: an empty set would read as "nothing is there".
    """
    if not prefix or not prefix.endswith("/"):
        raise ValueError(f"a prefix ends with '/': {prefix!r}")
    where = from_bucket or bucket()
    s3, keys, token = _s3(), set(), None
    while True:
        page = s3.list_objects_v2(Bucket=where, Prefix=prefix,
                                  **({"ContinuationToken": token} if token else {}))
        keys.update(o["Key"] for o in page.get("Contents", []))
        if not page.get("IsTruncated"):
            return keys
        token = page.get("NextContinuationToken")


def sized_keys(prefix: str, from_bucket: str | None = None) -> dict[str, int]:
    """Every key under `prefix` with its size in bytes.

    Raises on a failure: an empty dict would read as "nothing is stale".
    """
    if not prefix or not prefix.endswith("/"):
        raise ValueError(f"a prefix ends with '/': {prefix!r}")
    where = from_bucket or bucket()
    s3, out, token = _s3(), {}, None
    while True:
        page = s3.list_objects_v2(Bucket=where, Prefix=prefix,
                                  **({"ContinuationToken": token} if token else {}))
        for o in page.get("Contents", []):
            out[o["Key"]] = o.get("Size", 0)
        if not page.get("IsTruncated"):
            return out
        token = page.get("NextContinuationToken")


def delete_prefix(prefix: str, from_bucket: str | None = None) -> int:
    """Remove every object under `prefix`; returns how many went.

    Lists the bucket rather than trusting the rows, which are about to be deleted.
    Raises on a failure, so the caller keeps the row's key for a later sweep.
    """
    if not can_write():
        raise RuntimeError("storage is not writable here")
    if not prefix or not prefix.endswith("/"):
        raise ValueError(f"a prefix ends with '/': {prefix!r}")
    where = from_bucket or bucket()
    s3, n, token = _s3(), 0, None
    while True:
        page = s3.list_objects_v2(Bucket=where, Prefix=prefix,
                                  **({"ContinuationToken": token} if token else {}))
        keys = [{"Key": o["Key"]} for o in page.get("Contents", [])]
        for i in range(0, len(keys), 1000):
            s3.delete_objects(Bucket=where, Delete={"Objects": keys[i:i + 1000], "Quiet": True})
        n += len(keys)
        if not page.get("IsTruncated"):
            return n
        token = page.get("NextContinuationToken")


def head(key: str, from_bucket: str | None = None) -> bool:
    """True only on a confirmed 200.

    A recorded `media_key` says a key was written, not that the bytes survived, so
    eviction asks the bucket first. Any failure is False: unreachable storage must
    read as "do not delete".
    """
    if not _credentials()[0]:
        return False
    try:
        _s3().head_object(Bucket=from_bucket or private_bucket(), Key=key)
        return True
    except Exception:  # noqa: BLE001 (absent, denied, or down)
        return False


def put_tree(root: Path, keys) -> int:
    """Upload many, given an iterable of (key, path). Returns how many landed.

    Sequential on purpose: this runs on the machine that just finished a GPU pass,
    and saturating its uplink is not a trade to make silently.
    """
    n = 0
    for key, path in keys:
        put_file(path, key)
        n += 1
    return n
