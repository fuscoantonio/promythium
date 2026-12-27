"""Name face clusters from named voices.

Only solo moments count: a wide shot holds every host at once, so a face visible
while someone spoke proves nothing; when exactly one face is on screen the show
has usually cut to the speaker. Reaction shots still mislead, so the signal is a
cluster whose solo time is dominated by ONE entity.

Proposals are machine assertions flagged for review, deliberately NOT
method='human', so they cannot feed `build_faceprints` and a wrong link cannot
become a faceprint that then justifies itself.
"""
from collections import defaultdict
from statistics import median

from ..models import Assertion
from .base import StageContext, register


def face_height(locator) -> float | None:
    """Pixel height of a track's representative face box, or None.

    In the frame space `detect_faces.max_height` sampled at, NOT the source
    resolution: `min_face_px` is coupled to that setting.
    """
    box = (locator or {}).get("bbox")
    if not box or len(box) != 4:
        return None
    return float(box[3] - box[1])


def solo_spans(tracks):
    """Stretches where exactly one face track is on screen: [(t0, t1, key)].

    `tracks` is (start, end, key) and KEY MUST BE UNIQUE PER TRACK, not per person:
    two concurrent tracks sharing a key would collapse in the live set and the sweep
    would report an empty screen over real footage.
    """
    events = []
    for start, end, key in tracks:
        if end > start:
            events.append((start, 1, key))
            events.append((end, -1, key))
    events.sort(key=lambda e: (e[0], -e[1]))

    out, live, prev = [], set(), None
    for t, delta, key in events:
        if prev is not None and t > prev and len(live) == 1:
            out.append((prev, t, next(iter(live))))
        live.add(key) if delta == 1 else live.discard(key)
        prev = t
    return out


def _overlap(a0, a1, b0, b1):
    return max(0.0, min(a1, b1) - max(a0, b0))


@register("link_identities")
def run(ctx: StageContext) -> None:
    c = ctx.cfg.section("link_identities")
    min_seconds = float(c.get("min_seconds", 30.0))
    min_share = float(c.get("min_share", 0.6))
    min_face_px = float(c.get("min_face_px", 110.0))

    # (face cluster, entity) -> seconds of unambiguous co-occurrence
    acc = defaultdict(float)
    members = defaultdict(list)
    heights = defaultdict(list)

    for content_id in ctx.store.all_content_ids():
        faces = ctx.store.observations_for(content_id, modality="face",
                                           with_embedding=False)
        cluster_of = {o.id: o.cluster_id for o, _v, _h in faces
                      if o.cluster_id is not None}
        tracks = [(o.start_pos, o.end_pos, o.id) for o, _v, _h in faces
                  if o.cluster_id is not None]
        if not tracks:
            continue
        for observation_id, cluster_id in cluster_of.items():
            members[cluster_id].append(observation_id)
        for o, _v, _h in faces:
            if o.cluster_id is None:
                continue
            px = face_height(o.locator)
            if px:
                heights[o.cluster_id].append(px)

        spans = ctx.store.entity_spans(content_id, role="speaker")
        if not spans:
            continue
        for t0, t1, track_id in solo_spans(tracks):
            cluster_id = cluster_of[track_id]
            for s0, s1, entity_id, _conf in spans:
                if s0 >= t1:
                    break
                seconds = _overlap(t0, t1, s0, s1)
                if seconds > 0:
                    acc[(cluster_id, entity_id)] += seconds

    if not acc:
        ctx.log("  link_identities: no solo face time overlapping named speech")
        return

    by_cluster = defaultdict(dict)
    for (cluster_id, entity_id), seconds in acc.items():
        by_cluster[cluster_id][entity_id] = seconds

    names = ctx.store.entity_names()
    rows, linked, small = [], 0, 0
    for cluster_id, tally in sorted(by_cluster.items()):
        total = sum(tally.values())
        entity_id, seconds = max(tally.items(), key=lambda kv: kv[1])
        share = seconds / total if total else 0.0
        if seconds < min_seconds or share < min_share:
            continue
        # Filtered on the proposal, not on the evidence: dropping small tracks before
        # solo_spans would turn a two-face moment into a fake solo for whoever remained.
        px = median(heights[cluster_id]) if heights.get(cluster_id) else None
        if px is not None and px < min_face_px:
            small += 1
            continue
        linked += 1
        ctx.log(f"    face cluster {cluster_id:>4} -> {names.get(entity_id,'?'):<16} "
                f"{seconds:6.0f}s solo, {100*share:4.0f}% of {total:.0f}s")
        for observation_id in members[cluster_id]:
            rows.append(Assertion(
                id=None, observation_id=observation_id,
                entity_id=entity_id, role="present", method="cross_modal",
                confidence=round(share, 4), needs_review=True,
                produced_by_run_id=ctx.run_id))

    delta = ctx.store.sync_assertions(rows, methods=("cross_modal",), modality="face")
    ctx.log(f"  link_identities {linked} face cluster(s) proposed from voice, "
            f"{len(rows)} track(s) flagged for review"
            f" (+{delta['inserted']} ~{delta['updated']} -{delta['deleted']} ={delta['kept']})"
            + (f"; {small} skipped as too small to be a participant"
               if small else ""))
