"""On-screen text from keyframes -> observations, so what the show displays is
searchable.

Do not skip frames by vector similarity or a text-likelihood score: a changing
counter or scrolling reply rewrites the text while barely moving the embedding.
The engine's `every_n` (OCR one keyframe in N) is the cost control. The body
carries `files`, `interval_s` and `every_n` because only the engine knows them.
"""
from pathlib import Path

from promythium_engine.types import OcrResult, decode
from ..models import Observation
from .base import register_persist


@register_persist("ocr")
def persist(store, cfg, content, run_id, body, log=print) -> None:
    if body is None:
        log("  ocr: no keyframes to read")
        return
    result = decode({k: body.get(k) for k in ("pages", "model", "elapsed_s")},
                    OcrResult)
    files = list(body.get("files") or [])
    interval = float(body.get("interval_s")
                     or cfg.section("frames").get("interval_s", 5.0))
    every_n = max(1, int(body.get("every_n") or 1))
    if len(files) != len(result.pages):
        raise RuntimeError(
            f"{len(result.pages)} OCR pages for {len(files)} files: "
            "the pairing is positional and this result cannot be trusted")

    min_words = int(cfg.section("ocr_frames").get("min_words", 2))

    observations, total_words = [], 0
    for name, page in zip(files, result.pages):
        if len(page.words) < min_words:
            continue
        try:
            idx = int(Path(name).stem)
        except ValueError:
            continue
        start = (idx - 1) * interval
        text = " ".join(page.words)
        total_words += len(page.words)
        observations.append(Observation(
            id=None, content_id=content.id, locator_type="seconds",
            start_pos=start, end_pos=start + interval * every_n,
            modality="text", evidence_type="ocr",
            locator={"file": Path(name).name},
            text=text, evidence={"words": len(page.words)},
            produced_by_run_id=run_id))

    store.replace_observations(content.id, observations,
                               modality="text", run_id=run_id)
    log(f"  ocr {len(observations):>5}/{len(files)} frames carried text, "
        f"{total_words:,} words (1 in {every_n} keyframes)")
