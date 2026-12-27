"""Sections: a content divided into spans you can search for "what happened",
which no single utterance describes.

A section owns nothing: it is `content_id` plus a span, and everything else
anchored to the content falls inside it by range.

The source's own structure (`structure.marks`) is used first. There is no size
target: a long span that is genuinely one topic stays whole. Splitting happens
only to bring a span under `MAX_SPAN_S`, at the least-alike seam rather than an
even division.
"""
import hashlib

import numpy as np

from .. import structure
from ..semantic import encoder_name
from .base import StageContext, register

#: Nothing longer than this survives as one section. A ceiling, not a target.
MAX_SPAN_S = 900.0

#: No derived cut may leave a piece shorter than this.
MIN_PIECE_S = 90.0

#: A local minimum shallower than this is noise on a flat curve, not a topic edge.
MIN_DEPTH = 0.02

#: Block size for the seam search, in 30s windows (~2 minutes a side).
WINDOW_S, BLOCK = 30.0, 4

ENDERS = ".?!"


def _windows(segs, win=WINDOW_S):
    """Segments -> (start, end, text) windows. Topic tiling works on ~30s
    windows; raw segments are too short to compare."""
    out, cs, ce, buf = [], None, None, []
    for s in segs:
        if cs is None:
            cs = s["start_pos"]
        if ce is not None and s["start_pos"] - cs >= win:
            out.append((cs, ce, " ".join(buf)))
            cs, buf = s["start_pos"], []
        ce = s["end_pos"]
        buf.append(s.get("text") or "")
    if buf and cs is not None:
        out.append((cs, ce, " ".join(buf)))
    return out


def sentence_edges(segs) -> np.ndarray:
    """Times where a sentence finished: the only places a cut does not split a
    thought. Segment starts are sub-sentence ASR fragments, and pauses happen
    mid-sentence."""
    out = []
    for i in range(1, len(segs)):
        prev = (segs[i - 1].get("text") or "").strip()
        if prev and prev[-1] in ENDERS:
            out.append(float(segs[i]["start_pos"]))
    return np.asarray(out, dtype=float)


def _seams(vecs, lo, hi):
    """Similarity across each gap in [lo, hi). Lower means less alike, so a
    minimum is the least-bad place to cut."""
    inside = [(a, b, v) for a, b, v in vecs if lo <= a < hi]
    if len(inside) < 2 * BLOCK + 1:
        return [], []
    V = np.stack([v for _, _, v in inside]).astype(np.float32)
    V /= np.linalg.norm(V, axis=1, keepdims=True) + 1e-9
    times, sims = [], []
    for i in range(BLOCK, len(inside) - BLOCK):
        a = V[i - BLOCK:i].mean(0)
        b = V[i:i + BLOCK].mean(0)
        times.append(inside[i][0])
        sims.append(float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)))
    return times, sims


def cut_points(lo, hi, vecs, edges) -> list[float]:
    """Where to divide [lo, hi) so no piece exceeds the ceiling.

    Splits the longest offending piece, repeatedly, at the least-alike moment
    inside it. Placing a precomputed number of cuts leaves slivers beside
    over-long pieces; an even division is the last resort.
    """
    pieces = [(lo, hi)]
    cuts: list[float] = []
    # bounded: every pass either splits a piece or gives up on it
    for _ in range(64):
        over = [(a, b) for a, b in pieces if b - a > MAX_SPAN_S]
        if not over:
            break
        a, b = max(over, key=lambda p: p[1] - p[0])
        t = _best_cut(a, b, vecs, edges)
        if t is None:
            pieces.remove((a, b))          # cannot be divided; leave it whole
            continue
        pieces.remove((a, b))
        pieces += [(a, t), (t, b)]
        cuts.append(t)
    return sorted(cuts)


def _best_cut(a: float, b: float, vecs, edges) -> float | None:
    """The clearest topic edge inside [a, b), or the midpoint if there is none.

    Scored by depth (how far a local minimum sits below the peaks either side),
    not raw similarity: on a flat curve every point is an equal minimum and the
    lowest raw value is an arbitrary point near one end.
    """
    def usable(t):
        return t - a >= MIN_PIECE_S and b - t >= MIN_PIECE_S

    times, sims = _seams(vecs, a, b)
    scored = []
    for j in range(1, len(sims) - 1):
        if sims[j] <= sims[j - 1] and sims[j] <= sims[j + 1]:
            lo = j
            while lo > 0 and sims[lo - 1] >= sims[lo]:
                lo -= 1
            hi = j
            while hi < len(sims) - 1 and sims[hi + 1] >= sims[hi]:
                hi += 1
            scored.append(((sims[lo] - sims[j]) + (sims[hi] - sims[j]), times[j]))
    for depth, t in sorted(scored, reverse=True):
        if depth <= MIN_DEPTH:
            break
        cut = _snap(float(t), edges)
        if usable(cut):
            return cut
    mid = _snap((a + b) / 2.0, edges, limit=MIN_PIECE_S)
    return mid if usable(mid) else None


def _snap(t: float, edges: np.ndarray, limit: float = 20.0) -> float:
    """Move a cut to the nearest finished sentence, if one is close enough."""
    if not len(edges):
        return t
    k = int(np.argmin(np.abs(edges - t)))
    return float(edges[k]) if abs(edges[k] - t) <= limit else t


def paid_bounds(readings) -> list[tuple[float, float]]:
    """The spans of this content that have actually been read and paid for."""
    return sorted((round(float(r["start_pos"]), 3), round(float(r["end_pos"]), 3))
                  for r in readings if (r.get("reading") or "").strip())


def kept_cuts(lo: float, hi: float, paid) -> list[float]:
    """Boundaries inside [lo, hi) that a reading has already been bought at.

    When a span is divided again, the division it already has wins over the
    one the current vectors would draw, so paid readings stay matched. Of
    overlapping paid spans (two encoders' layouts), the non-overlapping set
    leaving the fewest unread seconds is chosen, since every sliver is a new
    purchase.
    """
    spans = [(s, e) for s, e in paid if s >= lo - 1e-6 and e <= hi + 1e-6 and e > s]
    if not spans:
        return []
    # best[i] = (seconds covered, chosen spans) for spans[i:], walked from the end
    best: list[tuple[float, list]] = [(0.0, [])] * (len(spans) + 1)
    for i in range(len(spans) - 1, -1, -1):
        s, e = spans[i]
        j = i + 1
        while j < len(spans) and spans[j][0] < e - 1e-6:
            j += 1                      # the first span that does not overlap
        take = (e - s + best[j][0], [(s, e), *best[j][1]])
        best[i] = max(take, best[i + 1], key=lambda x: x[0])
    out = []
    for s, e in best[0][1]:
        out.extend(x for x in (s, e) if lo + 1e-6 < x < hi - 1e-6)
    return sorted(set(out))


def span_key(row) -> tuple:
    """What makes two sections the same span: rounded to the millisecond (two
    cuts a microsecond apart are one cut), and keyed by locator type."""
    return (row.get("locator_type") or "seconds",
            round(float(row["start_pos"]), 3), round(float(row["end_pos"]), 3))


def inputs_digest(declared, segs) -> str:
    """What a division is cut from, as one string: the declared marks and the
    segment spans. A content is re-divided only when this changes.

    The encoder is deliberately not in here. A reading is matched to its
    division by exact span, so redrawing divisions makes paid readings
    unrecognised and buys them again. A better cutter is adopted deliberately,
    priced, never as the side effect of a config line."""
    h = hashlib.sha256()
    for m in declared:
        h.update(f"m|{m.pos:.3f}|{m.title or ''}|{m.origin}\n".encode())
    for s in segs:
        h.update(f"s|{float(s['start_pos']):.3f}|{float(s['end_pos']):.3f}\n".encode())
    return h.hexdigest()[:32]


@register("sections")
def run(ctx: StageContext) -> None:
    content = ctx.content
    segs = ctx.store.segments_in_range(content.id, 0.0, float(content.extent or 0) or 1e12)
    if not segs:
        ctx.log("  sections: no segments yet")
        return
    locator_type = segs[0].get("locator_type") or "seconds"
    extent = float(content.extent or segs[-1]["end_pos"])

    declared = structure.marks(ctx.store, content, locator_type)
    edges = sentence_edges(segs)
    try:
        vecs = ctx.store.segment_vectors_for(content.id)
    except Exception:                       # noqa: BLE001 (vectors are optional)
        vecs = []

    digest = inputs_digest(declared, segs)
    prior = ctx.store.divisions_for(content.id)
    if prior and all(d.get("inputs") == digest for d in prior):
        # the cut is deterministic in these inputs, so skipping is exact
        ctx.log(f"  sections {len(prior):>4}  unchanged (inputs {digest[:12]})")
        return
    starts = [0.0, *[m.pos for m in declared]]
    titles = {0.0: None}
    titles.update({m.pos: m.title for m in declared})
    bounds = sorted(set(starts + [extent]))
    # what this content has already been read at, so the cut can keep it
    paid = paid_bounds(ctx.store.readings_for(content.id))
    rows, idx = [], 0
    for a, b in zip(bounds, bounds[1:]):
        if b - a <= 0:
            continue
        # Boundaries already paid for first; the vectors are asked only about
        # the stretches between them, and only where one is over the ceiling.
        kept = kept_cuts(a, b, paid)
        pieces = sorted({a, *kept, b})
        fresh: list[float] = []
        for x, y in zip(pieces, pieces[1:]):
            fresh += cut_points(x, y, vecs, edges)
        pieces = sorted({*pieces, *fresh})
        for i, (s, e) in enumerate(zip(pieces, pieces[1:])):
            rows.append({
                "idx": idx, "locator_type": locator_type,
                "start_pos": s, "end_pos": e,
                # only the first piece of a declared division keeps its name;
                # the rest are this stage's doing and must not borrow it
                "title": titles.get(a) if i == 0 else None,
                "origin": "source" if i == 0 and a in titles else "derived",
                "inputs": digest,
                # recorded, never a trigger (see inputs_digest)
                "encoder": encoder_name(ctx.cfg),
            })
            idx += 1
    # Divisions only: a reading whose span no longer matches a division is
    # still a true account of its span and is never re-bought for having moved.
    n = ctx.store.replace_divisions(content.id, rows, ctx.run_id)
    src = sum(1 for r in rows if r["origin"] == "source")
    read = {(round(float(r["start_pos"]), 3), round(float(r["end_pos"]), 3))
            for r in ctx.store.readings_for(content.id)}
    unread = sum(1 for r in rows
                 if (round(r["start_pos"], 3), round(r["end_pos"], 3)) not in read)
    ctx.log(f"  sections {n:>4}  ({src} from the source, {n - src} derived,"
            f" {len(declared)} marks, {unread} without a reading)")
