"""Cut benchmark: does a new encoder put a SECTION BOUNDARY in a better place?

    ./venv/bin/python tests/bench_cuts.py [--db data/promythium.db] [--limit 140]

NOT a test: it needs a populated workspace and a GPU. Retrieval recall says
nothing about where an encoder puts a seam, so this measures that separately.

Protocol, chosen so neither encoder can win by construction:

  ground truth   the publisher's own chapter marks, which no encoder saw.
  trial          two ADJACENT chapters merged into one span, hiding the
                 boundary between them. Both pieces must clear MIN_PIECE_S or
                 the trial scores the constraint rather than the encoder.
  question       exactly what the stage asks: `_best_cut` over the merged span.
  score          distance from the answer to the boundary it could not see.
  baselines      the midpoint fallback and a uniformly random legal cut. A
                 chooser that cannot beat both is not choosing.
  significance   the trials are the SAME spans for both encoders, so the
                 comparison is paired: exact McNemar over who lands within 30s
                 where they disagree, and a bootstrap interval on the
                 difference.
"""
import argparse, math, pathlib, random, statistics, sys, time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
from src.config import load
from promythium_engine.capabilities.text import prefix
from src.serving import open_store
from src.stages import sections as S

MODELS = ("intfloat/e5-large-v2", "google/embeddinggemma-300m")


def trials(marks, extent):
    """(a, hidden_boundary, c) for each adjacent chapter pair worth asking."""
    bounds = sorted({0.0, *(float(m) for m in marks), float(extent)})
    return [(a, b, c) for a, b, c in zip(bounds, bounds[1:], bounds[2:])
            if b - a >= S.MIN_PIECE_S and c - b >= S.MIN_PIECE_S]


def row(label, errs, n_hint=""):
    if not errs:
        return f"{label:<28} no trials"
    w30 = 100.0 * sum(1 for e in errs if e <= 30) / len(errs)
    w60 = 100.0 * sum(1 for e in errs if e <= 60) / len(errs)
    return (f"{label:<28} n={len(errs):<6} median={statistics.median(errs):7.1f}s "
            f"mean={statistics.fmean(errs):7.1f}s  <=30s={w30:5.1f}%  <=60s={w60:5.1f}%")


def paired(a: str, b: str, errs: dict, within: float = 30.0, draws: int = 2000) -> str:
    """Is the difference between two choosers real? Same trials, so paired:
    exact McNemar over the trials where the two disagree, plus a bootstrap
    interval on the difference in hit rate.
    """
    keys = sorted(set(errs[a]) & set(errs[b]))
    if not keys:
        return "no paired trials"
    only_a = sum(1 for k in keys if errs[a][k] <= within < errs[b][k])
    only_b = sum(1 for k in keys if errs[b][k] <= within < errs[a][k])
    n = only_a + only_b
    p = min(1.0, 2.0 * sum(math.comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2 ** n) if n else 1.0
    hit_a = [1 if errs[a][k] <= within else 0 for k in keys]
    hit_b = [1 if errs[b][k] <= within else 0 for k in keys]
    rng, spread = random.Random(1208), []
    for _ in range(draws):
        idx = [rng.randrange(len(keys)) for _ in keys]
        spread.append(100.0 * (sum(hit_b[i] for i in idx) - sum(hit_a[i] for i in idx)) / len(idx))
    spread.sort()
    lo, hi = spread[int(0.025 * draws)], spread[int(0.975 * draws) - 1]
    got = 100.0 * (sum(hit_b) - sum(hit_a)) / len(keys)
    return (f"paired over {len(keys)} trials, within {within:.0f}s: "
            f"{a.split('/')[-1]} alone {only_a}, {b.split('/')[-1]} alone {only_b}, "
            f"exact McNemar p={p:.3f}; difference {got:+.1f} pts, "
            f"95% CI [{lo:+.1f}, {hi:+.1f}]")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", default=None,
                    help="store URL; default is config.yaml's, so this runs "
                         "against Postgres wherever the archive actually is")
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--limit", type=int, default=140)
    ap.add_argument("--models", nargs="*", default=list(MODELS))
    args = ap.parse_args()

    cfg = load()
    if args.store:
        cfg.store.url = args.store
    store, _path = open_store(cfg, args.workspace)
    corpus = []
    for content_id in store.all_content_ids():
        content = store.get_content(content_id)
        marks = [c["start_pos"] for c in store.chapters_for(content_id)]
        if content is None or not content.extent or len(marks) < 6:
            continue
        segs = store.segments_in_range(content_id, 0.0, float(content.extent))
        if not segs or not trials(marks, content.extent):
            continue
        corpus.append((content, marks, segs))
        if len(corpus) >= args.limit:
            break
    total = sum(len(trials(m, c.extent)) for c, m, _s in corpus)
    print(f"{len(corpus)} contents, {total} held-out boundaries", flush=True)
    if not total:
        print("nothing to measure: this workspace has no chaptered content")
        return

    from sentence_transformers import SentenceTransformer
    scored, paired_errs = {}, {}
    for name in args.models:
        t0 = time.time()
        model = SentenceTransformer(name, device="cuda")
        pre = prefix(name, "passage")
        errs, per_trial = [], {}
        for n, (content, marks, segs) in enumerate(corpus):
            vec = model.encode([pre + (s.get("text") or "") for s in segs],
                               batch_size=256, convert_to_numpy=True,
                               normalize_embeddings=True, show_progress_bar=False)
            vecs = [(float(s["start_pos"]), float(s["end_pos"]), vec[i])
                    for i, s in enumerate(segs)]
            edges = S.sentence_edges(segs)
            for a, b, c in trials(marks, content.extent):
                t = S._best_cut(a, c, vecs, edges)
                if t is not None:
                    errs.append(abs(t - b))
                    per_trial[f"{content_id}|{a:.3f}|{b:.3f}|{c:.3f}"] = abs(t - b)
            if n % 20 == 0:
                print(f"  {name}: {n}/{len(corpus)} ({time.time()-t0:.0f}s)", flush=True)
        scored[name] = errs
        paired_errs[name] = per_trial
        del model

    rng = random.Random(1208)
    mid, rnd = [], []
    for content, marks, _segs in corpus:
        for a, b, c in trials(marks, content.extent):
            mid.append(abs((a + c) / 2.0 - b))
            rnd.append(abs(rng.uniform(a + S.MIN_PIECE_S, c - S.MIN_PIECE_S) - b))
    scored["midpoint (no vectors)"] = mid
    scored["random legal cut"] = rnd

    print()
    for label, errs in scored.items():
        print(row(label, errs))

    if len(args.models) == 2:
        print()
        print(paired(args.models[0], args.models[1], paired_errs))


if __name__ == "__main__":
    main()
