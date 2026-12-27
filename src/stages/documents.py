"""A document's pages and text, as the engine read them (#42).

A passage is an observation: modality `text`, evidence_type `passage`,
`locator_type` `char_offset`, its offsets into the document's whole text, and
`locator={"page": n, "boxes": [[x0, y0, x1, y1], ...]}` with boxes as fractions
of the page, y down. A text file's passages have neither. A page is the range
of its passages, so a position has one coordinate, never two.
"""
from promythium_engine.types import DocumentText, PageSample, decode
from ..models import Content, Observation
from .base import register_persist

PASSAGE = "passage"


@register_persist("pages")
def persist_pages(store, cfg, content, run_id, body, log=print) -> None:
    if body is None:
        raise RuntimeError(f"no pages for {content.external_id}")
    result = decode(body, PageSample)
    if not result.files:
        # zero pages would mark the content done; a PDF has at least one
        raise RuntimeError(f"no pages rendered for {content.external_id}")
    store.set_content_metadata(content.id, {"pages": {
        "count": len(result.files),
        # width and height in points, as each page is shown
        "sizes": [list(s) for s in result.sizes]}})
    log(f"  pages {len(result.files):,} pictures")


@register_persist("document_text")
def persist_text(store, cfg, content, run_id, body, log=print) -> None:
    if body is None:
        raise RuntimeError(f"no text read for {content.external_id}")
    result = decode(body, DocumentText)
    text = result.text
    observations = []
    for p in result.passages:
        if not (0 <= p.start <= p.end <= len(text)):
            raise RuntimeError(f"a passage at {p.start}..{p.end} lies outside "
                               f"the {len(text):,} characters of the text")
        locator = {"page": p.page, "boxes": [list(b) for b in p.boxes]} \
            if p.page is not None else None
        observations.append(Observation(
            id=None, content_id=content.id, locator_type="char_offset",
            start_pos=float(p.start), end_pos=float(p.end),
            modality="text", evidence_type=PASSAGE, text=text[p.start:p.end],
            locator=locator, produced_by_run_id=run_id))
    store.replace_observations(content.id, observations, modality="text",
                               evidence_type=PASSAGE, run_id=run_id)
    # The length is known now, not at upload, for a PDF.
    store.upsert_content(Content(id=None, type=content.type,
                                 external_id=content.external_id,
                                 extent=float(len(text)), metadata={}))
    ocr = [pg.n for pg in result.pages if pg.ocr]
    store.set_content_metadata(content.id, {"document": {
        "length": len(text), "model": result.model, "ocr_pages": ocr}})
    log(f"  document_text {len(observations):,} passages, {len(text):,} characters"
        + (f", {len(ocr)} page(s) by OCR" if ocr else ""))
