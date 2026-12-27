"""segments x turns x voiceprints -> speaker claims.

The segments are cut by `segment` and nothing here moves them. This stage says who each
segment's voice is: a turn carrying a human label is that person; any other turn is
matched against the voiceprints, assigned above `min_assign`, flagged for review below
`confident_above` (a flagged guess is reviewable, a hole is not). Below `min_assign` it
stays unknown.

A re-run rewrites this stage's own claims and only those: the segments, the human labels
and `analyze`'s mentions over the same rows stay.
"""
import bisect

import numpy as np

from ..models import HUMAN_DERIVED, Assertion
from .. import gallery, strays
from .base import StageContext, register
# re-exported so importers from here keep working
from .segment import _smooth, _smooth_named, resolvers  # noqa: F401


def speakers_for(segments, turns):
    """-> [(entity_id | None, confidence, turn_index | None)] per segment.

    `segments` are (start, end, label) in order; `turns` are (start, end, label,
    entity_id | None, confidence) in order. A segment is named only from the turns with
    its own label: the entity holding the most of its span, at its time-weighted
    confidence, anchored to that entity's longest turn. A segment with label None stays
    unnamed; naming it from whatever overlaps measured worse.
    """
    starts = [t[0] for t in turns]
    out = []
    for seg in segments:
        s, e, lab = float(seg[0]), float(seg[1]), seg[2]
        if lab is None:
            out.append((None, 0.0, None))
            continue
        i = bisect.bisect_right(starts, e) - 1
        held: dict = {}
        while i >= 0 and turns[i][1] >= s:
            ts, te, tlab, eid, conf = turns[i][0], turns[i][1], turns[i][2], turns[i][3], turns[i][4]
            ov = min(e, te) - max(s, ts)
            if ov > 0 and eid is not None and tlab == lab:
                w, c, best, best_ov = held.get(eid, (0.0, 0.0, None, 0.0))
                held[eid] = (w + ov, c + ov * float(conf),
                             i if ov > best_ov else best, max(ov, best_ov))
            i -= 1
        if not held:
            out.append((None, 0.0, None))
            continue
        eid, (w, c, best, _) = max(held.items(), key=lambda kv: kv[1][0])
        out.append((eid, c / w if w else 0.0, best))
    return out


@register("attribute")
def run(ctx: StageContext) -> None:
    cfg = ctx.cfg.section("attribute")
    gallery_ids, gallery_mat = gallery.matrix(ctx.store, ctx.cfg.section("gallery"))

    # (start, end, label, entity, confidence, observation id). The label falls back
    # exactly as `segment` does, by position, so an unlabelled turn still matches the
    # segments cut for it.
    turns = []
    for i, (obs, vec, human_entity_id) in enumerate(ctx.store.observations_for(
            ctx.content.id, modality="voice", with_embedding=True)):
        label = obs.local_label or f"turn{i}"
        if human_entity_id is not None:
            turns.append((obs.start_pos, obs.end_pos, label, human_entity_id, 1.0, obs.id))
            continue
        entity_id, score = None, 0.0
        # A sub-second turn carries too little voice to name on a weak match: it has to
        # be confident, or it stays unnamed.
        short = (obs.end_pos - obs.start_pos) < float(cfg.get("short_turn_s", 1.0))
        bar_here = cfg["confident_above"] if short else cfg["min_assign"]
        if vec is not None and gallery_mat.size:
            sims = gallery_mat @ vec
            best = int(np.argmax(sims))
            score = float(sims[best])
            if score >= bar_here:
                entity_id = int(gallery_ids[best])
        turns.append((obs.start_pos, obs.end_pos, label, entity_id, score, obs.id))

    # A rare person's stray fragments go to whoever is speaking on both sides of them:
    # the print alone would often hand them back to the wrong person.
    sc = strays.settings(ctx.cfg.section("strays"))
    turns.sort(key=lambda t: (t[0], t[1]))
    turns, moved = strays.reassign(turns, set(strays.rare_entities(ctx.store, sc)), sc)
    if moved:
        ctx.log(f"  attribute: {moved} stray turn(s) of rare people named from their neighbours")

    segments = list(ctx.store.iter_segments(ctx.content.id))
    if not segments:
        ctx.log("  attribute: no segments; run segment first")
        return

    # This stage's claims are synced at the end: the segments are the same rows as last
    # time and may carry last time's name, and the sync deletes what no longer holds. A
    # human's claims and `analyze`'s mentions are never touched.
    bar = cfg["confident_above"]
    assertions, named = [], 0
    # Two claims, each about one fact. The turn's: whose voice the print says it is, at
    # the print's score (read by review, settle-by-vote, gallery stats). The segment's:
    # who said these words, derived from the turns under it (read by words, search,
    # moments). A turn under several segments is claimed once (the unique index folds
    # the repeats).
    for _s, _e, _lab, eid, score, oid in turns:
        if eid is None or score >= 0.999:
            continue                # unresolved, or a human's turn: theirs stays
        assertions.append(Assertion(
            id=None, observation_id=oid, entity_id=eid, role="speaker",
            method="voiceprint", confidence=score, needs_review=score < bar,
            produced_by_run_id=ctx.run_id))
    for seg, (sid, conf, _ti) in zip(segments, speakers_for(
            [(sg.start_pos, sg.end_pos, (sg.locator or {}).get("voice")) for sg in segments],
            turns)):
        if sid is None:
            continue
        assertions.append(Assertion(
            id=None, observation_id=seg.id, entity_id=sid, role="speaker",
            # HUMAN_DERIVED, not HUMAN: `method` also decides what a print trains on and
            # what the review queue treats as judged.
            method=HUMAN_DERIVED if conf >= 0.999 else "voiceprint",
            confidence=conf, needs_review=conf < bar,
            produced_by_run_id=ctx.run_id))
        named += 1
    # Written as a diff against existing claims: after a label round almost none have
    # moved.
    delta = ctx.store.sync_assertions(assertions, methods=("voiceprint", HUMAN_DERIVED),
                                      content_id=ctx.content.id)
    pct = 100 * named / len(segments) if segments else 0
    ctx.log(f"  attr {len(segments):>6,} segments  {pct:5.1f}% named"
            f"  (+{delta['inserted']} ~{delta['updated']} -{delta['deleted']} ={delta['kept']})")
