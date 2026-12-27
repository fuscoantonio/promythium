"""Does a change to word->speaker assignment actually help?

Ground truth is content where every diarized turn carries a human label. A
word straddling two labelled turns is excluded rather than scored against an
arbitrary answer. Three numbers, because improving one by wrecking another is
not an improvement:

  interior       accuracy on unambiguous words. Must not fall.
  interjections  short labelled turns flanked by a DIFFERENT labelled speaker
                 (real cut-ins) that survive. Must not fall.
  flips          words in segments whose speaker differs from two agreeing
                 neighbours across tight gaps. Should fall.

Usage:  python tests/bench_attribute.py [--content N] [--variant name]
"""
import argparse
import bisect
import pathlib
import os
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from src import config as config_mod            # noqa: E402
from src.adapters.sqlite_store import SqliteStore  # noqa: E402
from src.stages import attribute, segment       # noqa: E402

MIN_LABELLED_TURNS = 200
INTERJECTION_MAX_S = 1.5
NEIGHBOUR_GAP_S = 1.0


def ground_truth_content(store, limit):
    rows = store.conn.execute("""
        SELECT o.content_id AS cid, COUNT(*) AS turns,
               SUM(CASE WHEN EXISTS(SELECT 1 FROM assertion a
                     WHERE a.observation_id=o.id AND a.method='human')
                   THEN 1 ELSE 0 END) AS labelled
        FROM observation o
        WHERE o.modality='voice'
          AND EXISTS(SELECT 1 FROM word w WHERE w.content_id=o.content_id)
        GROUP BY o.content_id
        HAVING labelled = turns AND labelled >= ?
        ORDER BY labelled DESC LIMIT ?""", (MIN_LABELLED_TURNS, limit))
    return [r["cid"] for r in rows]


def turns_for(store, content_id):
    """(start, end, entity_id, local_label) for every human-labelled turn, in
    order."""
    return [(r["start_pos"], r["end_pos"], r["eid"], r["local_label"] or f"turn{i}")
            for i, r in enumerate(store.conn.execute("""
        SELECT o.start_pos, o.end_pos, o.local_label,
               (SELECT a.entity_id FROM assertion a
                 WHERE a.observation_id=o.id AND a.method='human' LIMIT 1) AS eid
        FROM observation o
        WHERE o.content_id=? AND o.modality='voice'
        ORDER BY o.start_pos""", (content_id,)))]


def interior_words(words, turns):
    starts = [t[0] for t in turns]
    out = []
    for wi, (st, en, _tok) in enumerate(words):
        i = bisect.bisect_right(starts, st) - 1
        if i < 0:
            continue
        ts, te, eid = turns[i]
        if eid is not None and st >= ts and en <= te:
            out.append((wi, eid))
    return out


def interjections(turns):
    out = []
    for i in range(1, len(turns) - 1):
        p, r, n = turns[i - 1], turns[i], turns[i + 1]
        if not (p[2] and r[2] and n[2]):
            continue
        if (p[2] == n[2] and r[2] != p[2]
                and r[1] - r[0] <= INTERJECTION_MAX_S
                and r[0] - p[1] < NEIGHBOUR_GAP_S
                and n[0] - r[1] < NEIGHBOUR_GAP_S):
            out.append((r[0], r[1], r[2]))
    return out


def flips(built):
    """Segments whose speaker differs from two neighbours that agree.

    Counted PER WORD: a per-segment rate rewards coarser segmentation for its
    own sake.
    """
    n = 0
    for i in range(1, len(built) - 1):
        p, r, nx = built[i - 1], built[i], built[i + 1]
        if (p[3] and nx[3] and p[3] == nx[3] and r[3] != p[3]
                and r[0] - p[1] < NEIGHBOUR_GAP_S
                and nx[0] - r[1] < NEIGHBOUR_GAP_S):
            n += len((r[2] or "").split())
    return n


def score(store, cid, cfg, variant):
    turns = turns_for(store, cid)
    words = store.words_for(cid)
    if not words or not turns:
        return None
    # The shipped pipeline: cut by the diarizer's labels, then name each
    # segment from the turns that hold it.
    cut = segment.build_segments(words, [(t[0], t[1], t[3]) for t in turns], cfg)
    who = attribute.speakers_for([(s, e, lab) for s, e, _t, lab in cut],
                                 [(t[0], t[1], t[3], t[2], 1.0) for t in turns])
    built = [(s, e, text, sid) for (s, e, text, _lab), (sid, _c, _i) in zip(cut, who)]

    seg_starts = [b[0] for b in built]
    def speaker_of_word(wi):
        st, en, _ = words[wi]
        i = bisect.bisect_right(seg_starts, st) - 1
        if i < 0:
            return None
        return built[i][3] if st <= built[i][1] else None

    # Coverage stops abstention from looking like accuracy.
    named = sum(1 for b in built if b[3] is not None
                for _ in (b[2] or "").split())
    inter = interior_words(words, [t[:3] for t in turns])
    right = sum(1 for wi, eid in inter if speaker_of_word(wi) == eid)

    # MOST of the word inside, not containment: most real cut-ins are shorter
    # than the words that overlap them.
    kept = testable = 0
    ints = interjections([t[:3] for t in turns])
    for s, e, eid in ints:
        idx = [wi for wi, (ws, we, _t) in enumerate(words)
               if min(we, e) - max(ws, s) > 0.5 * (we - ws)]
        if not idx:
            continue
        testable += 1
        hit = sum(1 for wi in idx if speaker_of_word(wi) == eid)
        if hit * 2 >= len(idx):
            kept += 1
    return {"segments": len(built), "words": len(words), "named": named,
            "interior": len(inter), "interior_ok": right,
            "interjections": testable, "interjections_kept": kept,
            "flips": flips(built)}


VARIANTS = {
    "baseline":      {},
    "overlap":       {"assign": "overlap"},
    "overlap>0.25":  {"assign": "overlap", "min_overlap": 0.25},
    "overlap>0.50":  {"assign": "overlap", "min_overlap": 0.50},
    "overlap>0.75":  {"assign": "overlap", "min_overlap": 0.75},
    "smooth1x2":     {"named_max_s": 1.0, "named_max_words": 2},
    "smooth0.4x1":   {"named_max_s": 0.4, "named_max_words": 1},
    "ov0.5+sm0.4x1": {"assign": "overlap", "min_overlap": 0.50,
                      "named_max_s": 0.4, "named_max_words": 1},
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--content", type=int, default=6)
    ap.add_argument("--db", default=None)
    ap.add_argument("--variant", default=None)
    args = ap.parse_args()

    cfg_all = config_mod.load()
    scheme, path = config_mod.parse_store_url(args.db or cfg_all.store.url)
    workspace = os.environ.get("PROMYTHIUM_BENCH_WORKSPACE", "").strip()
    if not workspace:
        raise SystemExit("PROMYTHIUM_BENCH_WORKSPACE is unset: name the workspace to bench")
    store = SqliteStore(path, workspace=workspace)
    base = dict(cfg_all.section("attribute"))

    cids = ground_truth_content(store, args.content)
    print(f"{len(cids)} fully-labelled content: {cids}\n")

    names = [args.variant] if args.variant else list(VARIANTS)
    print(f"  {'variant':<16} {'segments':>9} {'named':>8} {'interior':>10} "
          f"{'interjections':>16} {'flips':>13}")
    for name in names:
        cfg = {**base, **VARIANTS[name]}
        tot = {}
        for cid in cids:
            r = score(store, cid, cfg, VARIANTS[name])
            if r:
                for k, v in r.items():
                    tot[k] = tot.get(k, 0) + v
        ia = 100 * tot["interior_ok"] / tot["interior"] if tot.get("interior") else 0
        jk = (100 * tot["interjections_kept"] / tot["interjections"]
              if tot.get("interjections") else 0)
        cov = 100 * tot["named"] / tot["words"] if tot.get("words") else 0
        print(f"  {name:<16} {tot['segments']:>9,} {cov:>7.1f}% "
              f"{ia:9.1f}% "
              f"{tot['interjections_kept']:>4,}/{tot['interjections']:<4,} {jk:5.1f}% "
              f"{tot['flips']:>6,} {100*tot['flips']/tot['words']:5.2f}%")


if __name__ == "__main__":
    main()
