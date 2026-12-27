"""Topic-locus benchmark: does a vector find the moment a topic is discussed?

    ./venv/bin/python tests/bench_semantic.py

Not a test: it needs a populated workspace and a GPU. To evaluate a change to the
embedding space, build it as another matrix over the same rows and pass it to
`evaluate`; the protocol, ground truth and scorer stay fixed so runs are comparable.

Protocol, chosen so neither space can win by construction: ground truth is every segment
whose text literally contains the term; the query paraphrases the topic from the term
alone, never containing the term or a stem of it; a hit is a returned timestamp within
+-60s of a literal occurrence in the same content; both spaces collapse hits to one per
content per 60s.
"""
import pathlib, sys, time
# derived, not written down: an absolute path breaks on any other checkout
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
from src.adapters.sqlite_store import SqliteStore
from src.config import load
from src.extraction import engine as build_engine

CONTEXT_S = 10.0
NEAR_S = 60.0
MIN_CHARS = 12

# term -> query. Written from the left column only.
BENCH = {
    "colonoscopy":  "getting your bowels checked by a doctor for cancer",
    "demonetized":  "youtube pulled the ads off the video",
    "bitcoin":      "buying digital currency online as an investment",
    "circumcision": "the argument about cutting baby boys",
    "asbestos":     "toxic material in the walls of an old house",
    "bankruptcy":   "the company ran out of money and went under",
    "dentist":      "going to get your teeth looked at",
    "poker":        "playing cards for money in a tournament",
    "jury":         "getting called in for a trial to decide a verdict",
    "tesla":        "driving an electric car",
    "sushi":        "eating raw fish at a japanese restaurant",
    "hot dog":      "eating a sausage in a bun",
    "vape":         "smoking an electronic nicotine device",
    "divorce":      "a marriage ending and the couple splitting up",
    "tattoo":       "getting ink permanently on your skin",
    "gambling":     "betting money and losing it",
    "lawsuit":      "being taken to court and sued",
    "mayonnaise":   "eating a jar of white sandwich spread",
    "therapy":      "seeing someone about your mental health",
    "insurance":    "arguing with the company about a claim payout",
    "wedding":      "the day two people got married",
    "funeral":      "the service after somebody died",
    "pregnant":     "expecting a baby soon",
    "surgery":      "an operation done by a doctor in theatre",
    "airplane":     "flying somewhere and the seats were awful",
    "jail":         "locked up behind bars doing time",
    "diabetes":     "a condition where you have to watch your blood sugar",
    "vegan":        "refusing to eat any animal products",
    "yoga":         "stretching class for flexibility and breathing",
    "guitar":       "playing a stringed instrument in a band",
    "chess":        "a strategy board game with kings and pawns",
    "hunting":      "going out into the woods to shoot animals",
    "boxing":       "two people fighting in a ring with gloves",
    "casino":       "losing money at the slot machines in vegas",
    "coffee":       "needing caffeine in the morning to wake up",
    "taco":         "mexican food wrapped in a tortilla",
    "alien":        "extraterrestrial life visiting earth",
    "election":     "voting for the next president",
    "hospital":     "being admitted to the emergency room",
    "taxes":        "what you owe the government every year",
    "helicopter":   "a chopper flying overhead with rotor blades",
    "hurricane":    "a huge storm that wrecked the coast",
    "vitamin":      "taking supplements every morning for your health",
    "seizure":      "someone collapsing and convulsing on the floor",
    "stitches":     "a cut that needed sewing shut at the ER",
    "wheelchair":   "someone who cannot walk and uses wheels to get around",
    "grandma":      "your mother's mother visiting for the holidays",
    "babysitter":   "paying a teenager to watch the kids for the evening",
    "roommate":     "the person you share an apartment with",
    "neighbor":     "the people who live in the house next door",
    "bouncer":      "the big guy at the door of the club deciding who gets in",
    "waiter":       "the person who takes your order at a restaurant",
    "mechanic":     "the guy who fixes your car when it breaks",
    "lawyer":       "hiring legal representation to defend you",
    "nurse":        "the medical staff who look after you on the ward",
    "pilot":        "the person flying the plane in the cockpit",
    "soldier":      "someone serving in the army overseas",
    "coach":        "the person who trains the team and calls plays",
    "karaoke":      "singing badly into a microphone at a bar",
    "tinder":       "swiping on a dating app to meet people",
    "documentary":  "a serious factual film about a real subject",
    "cartoon":      "an animated show for kids on television",
    "anime":        "japanese animation with big-eyed characters",
    "museum":       "walking around looking at exhibits and paintings",
    "camping":      "sleeping outdoors in a tent in the woods",
    "hiking":       "a long walk up a mountain trail",
    "lottery":      "buying a ticket hoping to win millions",
    "auction":      "bidding against other people to buy something",
    "subscription": "paying every month for a service you forgot about",
    "laptop":       "a portable computer you carry around",
}

DB = sys.argv[1] if len(sys.argv) > 1 else "data/sim/sim.db"
WORKSPACE = sys.argv[2] if len(sys.argv) > 2 else "sim"
store = SqliteStore(DB, workspace=WORKSPACE, workspace_name="Bench")
model = build_engine(load(None)).capability("text_embedder")._load()
print(f"workspace '{WORKSPACE}' in {DB}\n")

by_content: dict[int, list] = {}
for s in store.iter_segments():
    by_content.setdefault(s.content_id, []).append(s)
for v in by_content.values():
    v.sort(key=lambda x: x.start_pos)

truth = {}
for term in BENCH:
    hits = [(cid, s.start_pos) for cid, segs in by_content.items()
            for s in segs if term in (s.text or "").lower()]
    truth[term] = hits

sids, svecs = [], []
for sid, v in store.iter_segment_vectors("text", model="all-MiniLM-L6-v2"):
    sids.append(sid); svecs.append(v)
S = np.stack(svecs)
pos_of = {s.id: (s.content_id, s.start_pos) for v in by_content.values() for s in v}
A_pos = [pos_of[i] for i in sids]

t0 = time.time()
rows = []
for cid, segs in by_content.items():
    starts = [s.start_pos for s in segs]
    for s in segs:
        if len(s.text) < MIN_CHARS:
            continue
        lo = np.searchsorted(starts, s.start_pos - CONTEXT_S, "left")
        hi = np.searchsorted(starts, s.end_pos + CONTEXT_S, "right")
        rows.append((cid, s.start_pos,
                     " ".join(x.text.strip() for x in segs[lo:hi] if x.text.strip())))
build_s = time.time() - t0
t0 = time.time()
B = model.encode([r[2] for r in rows], batch_size=256,
                 normalize_embeddings=True, show_progress_bar=False)
encode_s = time.time() - t0
B_pos = [(cid, pos) for cid, pos, _ in rows]
print(f"space A (segment text)      {S.shape[0]:>7,} vectors")
print(f"space B (segment + {CONTEXT_S:.0f}s side) {B.shape[0]:>7,} vectors  "
      f"(build {build_s:.1f}s, encode {encode_s:.0f}s)\n")
assert S.shape[0] == B.shape[0], "vector count must be identical"


def dedupe(order, positions, scores, k, gap=NEAR_S):
    kept = []
    for i in order:
        cid, pos = positions[i]
        if any(c == cid and abs(p - pos) < gap for c, p, _ in kept):
            continue
        kept.append((cid, pos, float(scores[i])))
        if len(kept) >= k:
            break
    return kept


def evaluate(M, positions, label):
    h1 = h5 = 0
    rr = []
    per_term = {}
    for term, q in BENCH.items():
        qv = np.asarray(model.encode([q], normalize_embeddings=True,
                                     show_progress_bar=False)[0], dtype=np.float32)
        sc = M @ qv
        hits = dedupe(np.argsort(-sc)[:600], positions, sc, 10)
        gt = truth[term]
        ranks = [n for n, (cid, pos, _) in enumerate(hits, 1)
                 if any(c == cid and abs(p - pos) <= NEAR_S for c, p in gt)]
        first = ranks[0] if ranks else None
        h1 += int(first == 1)
        h5 += int(first is not None and first <= 5)
        rr.append(1.0 / first if first else 0.0)
        per_term[term] = first
    n = len(BENCH)
    print(f"{label:<26} hit@1 {h1:>2}/{n}  hit@5 {h5:>2}/{n}  MRR@10 {np.mean(rr):.3f}")
    return per_term


print(f"ground truth: {sum(len(v) for v in truth.values())} literal occurrences "
      f"over {len(BENCH)} topics\n")
a = evaluate(S, A_pos, "A segment text (today)")
b = evaluate(B, B_pos, "B segment + context")

print(f"\n{'topic':<14} {'A rank':>7} {'B rank':>7}   {'':<4}")
better = worse = same = 0
for term in BENCH:
    ra, rb = a[term], b[term]
    mark = ""
    if (rb or 99) < (ra or 99): mark = "B better"; better += 1
    elif (rb or 99) > (ra or 99): mark = "A better"; worse += 1
    else: same += 1
    print(f"{term:<14} {str(ra or '-'):>7} {str(rb or '-'):>7}   {mark}")
print(f"\nB better on {better}, A better on {worse}, tied on {same}")

# Reciprocal rank per topic, paired: same query, same ground truth, same scorer.
rr_a = np.array([1.0 / a[t] if a[t] else 0.0 for t in BENCH])
rr_b = np.array([1.0 / b[t] if b[t] else 0.0 for t in BENCH])
d = rr_b - rr_a
n = len(BENCH)

# exact sign test over discordant pairs
from math import comb
k, m = better, better + worse
p_sign = sum(comb(m, i) for i in range(k, m + 1)) / 2 ** m * 2
p_sign = min(1.0, p_sign)

rng = np.random.default_rng(0)
boot = np.array([d[rng.integers(0, n, n)].mean() for _ in range(20000)])
lo, hi = np.percentile(boot, [2.5, 97.5])

print(f"\nMRR delta      {d.mean():+.3f}   95% CI [{lo:+.3f}, {hi:+.3f}] "
      f"({20000} paired bootstrap resamples)")
print(f"sign test      {k}/{m} discordant pairs favour B, two-sided p = {p_sign:.3f}")
print(f"topics         n = {n}")
print("\nverdict:", "B is better" if lo > 0 else
      "NOT separable at this sample size -- the CI includes zero")
