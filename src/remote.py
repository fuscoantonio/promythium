"""A remote engine, as the read path uses it.

The host never drives extraction (engines pull it). What remains is the query
side: a search phrase must become a vector in the same space the stored ones
were written in, which is the engine's model, wherever it runs.
"""
from promythium_engine import EngineClient, EngineConfig, EngineError, QueryImageRefused


class RemoteEngine:
    """The query surface of an engine that lives elsewhere. Synchronous because
    each call is milliseconds."""

    def __init__(self, client: EngineClient, config: EngineConfig, log=print):
        self._client = client
        self.config = config
        self._log = log

    def embed_texts(self, texts, kind: str = "passage", encoder=None):
        return self._client.embed_texts(texts, kind=kind, encoder=encoder)

    def encode_visual_texts(self, texts):
        """The keyframe space, which is a different space from the segment one and
        not interchangeable."""
        return [self._client.encode_query(t, space="visual") for t in texts]

    def encode_visual_images(self, blobs, max_pixels):
        """The engine decodes the picture and holds the pixel ceiling; its 422 is
        raised as the same exception the in-process engine raises."""
        out = []
        for b in blobs:
            try:
                out.append(self._client.encode_image(b, max_pixels))
            except EngineError as exc:
                if exc.status == 422:
                    raise QueryImageRefused("the picture could not be read") from exc
                raise
        return out
