"""ASR words -> word rows.

Word timing is load-bearing: `attribute` cuts segments at speaker boundaries with it.
Merging words into fixed blocks first caps attribution however good diarization is.
"""
from promythium_engine.types import Transcription, decode
from .base import register_persist


@register_persist("transcription")
def persist(store, cfg, content, run_id, body, log=print) -> None:
    result = decode(body, Transcription)
    rows = [(w.start, w.end, w.token, w.probability) for w in result.words]

    store.replace_words(content.id, rows, run_id)

    rtf = (content.extent or 0) / result.elapsed_s if result.elapsed_s else 0
    log(f"  asr  {len(rows):>7,} words  ({rtf:.0f}x realtime)")
