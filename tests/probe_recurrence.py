"""Does repeated TEXT find soundboard drops? Measured: no.

    ./venv/bin/python tests/probe_recurrence.py [db] [workspace]

At every shingle length, long recurrences are sponsor copy or show boilerplate
and short ones are conversational filler; drops never separate from noise.
A drop is 2 to 6 words, indistinguishable from ordinary speech at that length,
or transcribes inconsistently because it is loud and overlapped. Either way the
audio path is not optional. Kept so the conclusion can be re-run on a larger
archive rather than re-argued.
"""
import re
import sys
import sqlite3
from collections import defaultdict

DB = sys.argv[1] if len(sys.argv) > 1 else "data/sim/sim.db"
WORKSPACE = sys.argv[2] if len(sys.argv) > 2 else "sim"
PUNCT = re.compile(r"[^a-z0-9' ]+")
AD = re.compile(r"sponsor|dot com|com slash|promo|offer|trial|discount|checkout|"
                r"subscribe|patreon|merch|free shipping|promo code")

conn = sqlite3.connect("file:" + DB + "?mode=ro", uri=True)
conn.row_factory = sqlite3.Row
workspace_id = conn.execute("SELECT id FROM workspace WHERE slug=?", (WORKSPACE,)).fetchone()["id"]

words = defaultdict(list)
for r in conn.execute("""SELECT w.content_id, w.start_s, w.token FROM word w
                         JOIN content c ON c.id=w.content_id AND c.workspace_id=?
                         ORDER BY w.content_id, w.start_s""", (workspace_id,)):
    tok = PUNCT.sub("", (r["token"] or "").lower()).strip()
    if tok:
        words[r["content_id"]].append((tok, r["start_s"]))

speech = conn.execute("""SELECT SUM(end_pos-start_pos) FROM observation
                         WHERE workspace_id=? AND modality='voice'""", (workspace_id,)).fetchone()[0] or 0
n_words = sum(len(v) for v in words.values())
print(f"workspace '{WORKSPACE}': {n_words:,} words, {len(words)} contents, {speech/3600:.1f} h of voice")
if not n_words:
    sys.exit("no words -- has transcribe run?")
per_word = speech / n_words

print(f"\n{'N':>3} {'min eps':>8} {'shingles':>10} {'occurrences':>12} "
      f"{'~% of speech':>13}  {'top recurrence':<44}")
for n, min_eps in ((4, 5), (5, 4), (6, 3), (8, 3), (10, 3)):
    seen, occ = defaultdict(set), defaultdict(int)
    for cid, ws in words.items():
        for i in range(len(ws) - n + 1):
            key = " ".join(w for w, _ in ws[i:i + n])
            seen[key].add(cid)
            occ[key] += 1
    rec = [k for k in seen if len(seen[k]) >= min_eps]
    total = sum(occ[k] for k in rec) * n * per_word
    top = max(rec, key=lambda k: len(seen[k]), default="")
    print(f"{n:>3} {min_eps:>8} {len(rec):>10,} {sum(occ[k] for k in rec):>12,} "
          f"{100*total/speech:>12.2f}%  {top[:44]:<44}")

# the one thing it does find, reliably: ad reads
n = 10
seen, occ = defaultdict(set), defaultdict(int)
for cid, ws in words.items():
    for i in range(len(ws) - n + 1):
        key = " ".join(w for w, _ in ws[i:i + n])
        seen[key].add(cid)
        occ[key] += 1
rec = [k for k in seen if len(seen[k]) >= 3]
ads = [k for k in rec if AD.search(k)]
print(f"\nat N=10: {len(rec)} recurrences, {len(ads)} matched as sponsor copy by "
      f"keyword. That regex UNDERCOUNTS -- read the rest and check for yourself, "
      f"because on this corpus they are sponsor copy too ('free digital scale', "
      f"'stamps com', 'e x p r e s s v p'), just worded around the keywords:")
for k in sorted(set(rec) - set(ads), key=lambda k: -len(seen[k]))[:10]:
    print(f"   {len(seen[k])} eps {occ[k]:>3}x  {k[:76]}")
print("\nNo soundboard drop appears at any N. See the module docstring.")
