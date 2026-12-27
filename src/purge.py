"""Take a content's objects out of storage when its rows go.

The rule: **whatever removes the rows tied to an object removes the object.**
Any path that deletes a content must call `purge_content`. The row's
`media_key` is cleared only after the objects are gone, so an interrupted
purge leaves the key on the row for a retry.
"""
from . import media, storage


def content_prefixes(workspace_slug: str, external_id: str) -> list[str]:
    return [media.FRAME_KEY.split("{index")[0].format(workspace=workspace_slug,
                                                       external_id=external_id),
            media.CROP_KEY.split("{track")[0].format(workspace=workspace_slug,
                                                     external_id=external_id),
            media.page_key(workspace_slug, external_id, 0).rsplit("/", 1)[0] + "/"]


def purge_content(store, content, log=print) -> dict:
    """Returns what went; raises if storage refused, with the key intact."""
    gone = {"external_id": content.external_id, "recording": False, "derived": 0}
    # Both buckets: a private workspace keeps what it derives in the private one (#38).
    buckets = {storage.bucket(), storage.private_bucket()} - {""}
    for prefix in content_prefixes(store.workspace_slug, content.external_id):
        for where in buckets:
            gone["derived"] += storage.delete_prefix(prefix, from_bucket=where)
    if content.media_key:
        if not storage.delete_object(content.media_key):
            raise RuntimeError("storage is not writable here")
        gone["recording"] = True
        store.set_media_key(content.id, None)
    log(f"[purge] {content.external_id}: recording={gone['recording']} derived={gone['derived']}")
    return gone
