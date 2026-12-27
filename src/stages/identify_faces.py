"""Put names on face tracks by matching them against the face gallery.

Assign the closest print above `min_assign`, flag anything below
`confident_above` for review, and leave the rest UNKNOWN: a low-scoring guess
is a name with nothing behind it.
"""
import numpy as np

from ..models import Assertion
from .. import gallery
from .base import StageContext, register


@register("identify_faces")
def run(ctx: StageContext) -> None:
    # Not the attribute section: faces separate differently at the same thresholds.
    cfg = ctx.cfg.section("identify_faces")
    gallery_ids, prints = gallery.matrix(
        ctx.store, ctx.cfg.section("gallery"), modality="face")

    observations = ctx.store.observations_for(ctx.content.id, modality="face",
                                              with_embedding=True)
    if not observations:
        ctx.log("  identify_faces: no face tracks")
        return
    if not prints.size:
        ctx.log("  identify_faces: no face prints yet: label some faces first "
                "(`promythium review --modality face`)")
        return

    # Observation-hung assertions do not cascade; the sync below reconciles
    # this stage's previous output for the content.
    rows, named, flagged = [], 0, 0
    for obs, vec, human_entity_id in observations:
        if human_entity_id is not None:
            continue
        if vec is None:
            continue
        sims = prints @ vec
        best = int(np.argmax(sims))
        score = float(sims[best])
        if score < cfg["min_assign"]:
            continue
        review = score < cfg["confident_above"]
        flagged += review
        rows.append(Assertion(
            id=None, observation_id=obs.id,
            entity_id=int(gallery_ids[best]), role="present", method="faceprint",
            confidence=score, needs_review=review,
            produced_by_run_id=ctx.run_id))
        named += 1

    ctx.store.sync_assertions(rows, methods=("faceprint",), content_id=ctx.content.id,
                              modality="face")
    pct = 100 * named / len(observations)
    ctx.log(f"  identify_faces {named:>5}/{len(observations)} tracks named "
            f"({pct:.1f}%, {flagged} flagged for review)")
