"""Words x turns -> segments, cut by VOICE. Who spoke is not asked here.

Segments are grouped by the diarizer's own label, never by the resolved entity:
naming a voice must not move a boundary, because everything keyed on segments
(vectors, keyword index, divisions, paid readings) would follow.

The geometry lives here and `attribute` imports it.
"""
import bisect

from ..models import Segment
from .base import StageContext, register

# The label a word gets when no turn holds enough of it. Unresolved runs group
# by turn index, so two unidentified voices back to back do not merge.
UNRESOLVED = None


def _smooth(rows, max_gap_s):
    """A short unresolved run flanked by the SAME label is that label: diarization
    boundaries land mid-sentence and orphan a word or two.
    """
    i, n = 0, len(rows)
    while i < n:
        if rows[i][4] is not None:
            i += 1
            continue
        j = i
        while j < n and rows[j][4] is None:
            j += 1
        prev = rows[i - 1][4] if i > 0 else None
        nxt = rows[j][4] if j < n else None
        if (prev is not None and prev == nxt
                and rows[j - 1][1] - rows[i][0] <= max_gap_s):
            conf = min(rows[i - 1][5], rows[j][5])
            for k in range(i, j):
                rows[k][4], rows[k][5] = prev, conf
        i = j
    return rows


def _smooth_named(rows, max_s, max_words):
    """Median filtering for interlopers that carry the WRONG label (a boundary two
    words early).

    The run must be BOTH shorter than `max_s` and fewer than `max_words`, with the
    same label on each side, because a genuine one-word cut-in looks identical to a
    slip. Either at 0 disables this.
    """
    if not max_s or not max_words:
        return rows
    i, n = 1, len(rows)
    while i < n - 1:
        lab = rows[i][4]
        if lab is None:
            i += 1
            continue
        j = i
        while j < n and rows[j][4] == lab:
            j += 1
        prev = rows[i - 1][4] if i > 0 else None
        nxt = rows[j][4] if j < n else None
        run_words = j - i
        run_s = rows[j - 1][1] - rows[i][0]
        if (prev is not None and prev == nxt and prev != lab
                and run_words <= max_words and run_s <= max_s
                and rows[i][0] - rows[i - 1][1] <= max_s
                and rows[j][0] - rows[j - 1][1] <= max_s):
            conf = min(rows[i - 1][5], rows[j][5])
            for k in range(i, j):
                rows[k][4], rows[k][5] = prev, conf
        i = j
    return rows


def resolvers(spans, min_overlap=0.0):
    """(resolve_at, overlap_at) over `spans` = [(start, end, key, conf, ...)].

    `overlap_at` assigns a word to the turn holding most of it. `min_overlap` is not
    optional: without a floor every marginal word gets a confident, often wrong,
    answer; below it a word is left unresolved, which smooths better than a guess.
    """
    starts = [sp[0] for sp in spans]

    def resolve_at(t):
        i = bisect.bisect_right(starts, t) - 1
        if i < 0:
            return None, None, 0.0
        st, en, key, conf = spans[i][0], spans[i][1], spans[i][2], spans[i][3]
        return (i, key, conf) if t <= en else (None, None, 0.0)

    def overlap_at(st, en):
        i = bisect.bisect_right(starts, en) - 1
        best, best_ov = None, 0.0
        while i >= 0 and spans[i][1] >= st:
            ov = min(en, spans[i][1]) - max(st, spans[i][0])
            if ov > best_ov:
                best, best_ov = i, ov
            i -= 1
        if best is None or best_ov <= min_overlap * max(en - st, 1e-9):
            return None, None, 0.0
        return best, spans[best][2], spans[best][3]
    return resolve_at, overlap_at


def build_segments(words, turns, cfg):
    """-> [(start, end, text, label)].

    `words` are (start, end, token); `turns` are (start, end, label), labels local to
    the content. `cfg` is the `attribute` section.
    """
    spans = [(float(s), float(e), lab, 1.0) for s, e, lab in turns]
    resolve_at, overlap_at = resolvers(spans, cfg.get("min_overlap", 0.0))
    if cfg.get("assign") != "overlap":
        overlap_at = None
    rows = []
    for st, en, token in words:
        if overlap_at is not None:
            idx, lab, conf = overlap_at(st, en)
        else:
            idx, lab, conf = resolve_at(0.5 * (st + en))
        rows.append([st, en, token, idx, lab, conf])
    rows = _smooth(rows, cfg["smooth_max_s"])
    rows = _smooth_named(rows, cfg.get("named_max_s", 0),
                         cfg.get("named_max_words", 0))
    out, cur = [], None
    for st, en, token, idx, lab, _conf in rows:
        # group by the turn's label when it has one, by the turn itself when it does not
        key = lab if lab is not None else ("turn", idx)
        if (cur and cur["key"] == key
                and st - cur["end"] <= cfg["max_gap_s"]
                and en - cur["start"] <= cfg["max_segment_s"]):
            cur["end"] = en
            cur["words"].append(token)
            continue
        if cur:
            out.append(cur)
        cur = {"start": st, "end": en, "key": key, "label": lab, "words": [token]}
    if cur:
        out.append(cur)
    return [(c["start"], c["end"], " ".join(c["words"]), c["label"]) for c in out]


@register("segment")
def run(ctx: StageContext) -> None:
    cfg = ctx.cfg.section("attribute")
    words = ctx.store.words_for(ctx.content.id)
    if not words:
        ctx.log("  segment: no words; run transcribe first")
        return
    turns = [(o.start_pos, o.end_pos, o.local_label or f"turn{i}")
             for i, (o, _v, _h) in enumerate(ctx.store.observations_for(
                 ctx.content.id, modality="voice", with_embedding=False))]
    built = build_segments(words, turns, cfg)
    # The label rides on the row, so `attribute` names a segment without redoing
    # the geometry.
    segments = [Segment(id=None, content_id=ctx.content.id, locator_type="seconds",
                        start_pos=s, end_pos=e, text=text,
                        locator={"voice": lab} if lab is not None else None,
                        produced_by_run_id=ctx.run_id)
                for s, e, text, lab in built]
    ctx.store.replace_segments(ctx.content.id, segments, run_id=ctx.run_id)
    ctx.store.link_words_to_segments(ctx.content.id)
    ctx.log(f"  segment {len(built):>6,} segments from {len(turns):,} turns")
