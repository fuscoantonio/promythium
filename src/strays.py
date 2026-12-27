"""Stray turns: fragments of a rare person far from where they actually talk.

A guest's voice cluster also collects short fragments that only resemble them,
and naming the cluster names the fragments too. The voice model cannot
separate them; WHERE they sit does: a person talks in runs, and a stray is a
run of a few seconds well outside the span of their real runs. Kept to RARE
people, because a regular's scattered "yeah" is ordinary talk, not an error.

Pure, so the rule is tested without a database; `rare_entities` is the one read.
"""
import threading
import time
from typing import Sequence

DEFAULTS = {"max_contents": 10, "gap_s": 30.0, "main_s": 10.0, "stray_s": 5.0, "far_s": 300.0}


def settings(section: dict | None) -> dict:
    s = dict(DEFAULTS)
    for k in DEFAULTS:                  # only the keys it knows, from anything with .get
        v = section.get(k) if section else None
        if v is not None:
            s[k] = v
    s["max_contents"] = int(s["max_contents"])
    for k in ("gap_s", "main_s", "stray_s", "far_s"):
        s[k] = float(s[k])
    return s


def stray_indexes(spans: Sequence[tuple[float, float]], cfg: dict) -> set[int]:
    """Indexes into `spans` (one person's turns in one content, (start, end),
    in time order) that are strays.

    Turns within `gap_s` of each other form a run. A run holding at least
    `main_s` of speech is where the person really talks, and the span from the
    first such run to the last is where they are PRESENT. A run under
    `stray_s` of speech more than `far_s` OUTSIDE that span is a stray. With no
    main run at all nothing is a stray: a caller's one line, or a clip of
    someone played once, is all there is of them.

    Outside the span, not merely far from the nearest run: a remark between
    two of a guest's own stretches is theirs. A wrong call here is not a blank
    but a NEW wrong name (the neighbour's), so `far_s` is generous."""
    if not spans:
        return set()
    order = sorted(range(len(spans)), key=lambda i: (spans[i][0], spans[i][1]))
    runs: list[list[int]] = []
    for i in order:
        if runs and spans[i][0] - max(spans[j][1] for j in runs[-1]) > cfg["gap_s"]:
            runs.append([i])
        elif runs:
            runs[-1].append(i)
        else:
            runs.append([i])
    speech = lambda run: sum(max(0.0, spans[i][1] - spans[i][0]) for i in run)
    bounds = lambda run: (min(spans[i][0] for i in run), max(spans[i][1] for i in run))
    mains = [bounds(r) for r in runs if speech(r) >= cfg["main_s"]]
    if not mains:
        return set()
    lo, hi = min(m[0] for m in mains), max(m[1] for m in mains)
    out: set[int] = set()
    for r in runs:
        if speech(r) >= cfg["stray_s"]:
            continue
        s, e = bounds(r)
        if s > hi + cfg["far_s"] or e < lo - cfg["far_s"]:
            out.update(r)
    return out


def flanking(turns: Sequence[tuple], i: int, own: int) -> tuple[int | None, float]:
    """The entity speaking on BOTH sides of turn `i` and the lower of the two
    confidences, or (None, 0) when the sides disagree or either is unnamed.
    `turns` are (start, end, label, entity_id | None, confidence, ...) in time
    order; turns of `own` (the stray's person) are skipped, since a stray run
    can be several fragments in a row."""
    def side(step):
        j = i + step
        while 0 <= j < len(turns) and turns[j][3] == own:
            j += step
        return turns[j] if 0 <= j < len(turns) else None
    a, b = side(-1), side(1)
    if a is None or b is None or a[3] is None or a[3] != b[3]:
        return None, 0.0
    return a[3], min(float(a[4]), float(b[4]))


#: The stray's new name is an inference from its neighbours, never a verdict:
#: capped below the 0.999 that `attribute` reads as a human's, so the segment
#: under it is `voiceprint`, not `human_derived`, and a print never trains on it.
CONTEXT_CAP = 0.95


def reassign(turns: list[tuple], rare: set[int], cfg: dict) -> tuple[list[tuple], int]:
    """`attribute`'s turns with machine-named strays of rare people handed to
    the person speaking on both sides of them (or left unnamed when the sides
    disagree). A human's turn (confidence >= 0.999) is never moved: taking back
    a verdict is `repair`'s, recorded as one. Returns (turns, how many moved)."""
    by_ent: dict[int, list[int]] = {}
    for i, t in enumerate(turns):
        if t[3] is not None and t[3] in rare:
            by_ent.setdefault(t[3], []).append(i)
    moved, out = 0, list(turns)
    for ent, idx in by_ent.items():
        strays = stray_indexes([(turns[i][0], turns[i][1]) for i in idx], cfg)
        for k in strays:
            i = idx[k]
            if float(turns[i][4]) >= 0.999:
                continue
            who, conf = flanking(turns, i, ent)
            t = turns[i]
            out[i] = (t[0], t[1], t[2], who, min(conf, CONTEXT_CAP) if who is not None else 0.0, *t[5:])
            moved += 1
    return out, moved


_rare: dict[tuple, tuple[float, frozenset]] = {}
_rare_lock = threading.Lock()
RARE_TTL_S = 300.0


def rare_entities(store, cfg: dict, modality: str = "voice") -> frozenset:
    """People a human has named in at most `max_contents` contents, read at
    most once per RARE_TTL_S per store (the aggregate is over every human
    claim, and `attribute` asks for every content of a pass)."""
    key = (id(store), modality, cfg["max_contents"])
    now = time.monotonic()
    hit = _rare.get(key)
    if hit is not None and now - hit[0] < RARE_TTL_S:
        return hit[1]
    with _rare_lock:
        hit = _rare.get(key)
        if hit is not None and time.monotonic() - hit[0] < RARE_TTL_S:
            return hit[1]
        got = frozenset(e for e, n in store.entity_human_contents(modality).items()
                        if n <= cfg["max_contents"])
        _rare[key] = (time.monotonic(), got)
        return got


def forget() -> None:
    _rare.clear()


#: Who takes a stray's label back, as the review trail records it: a rejection
#: deletes the claim and keeps its snapshot, so every one is on file.
REVIEWER = "strays (#1345)"


def human_strays(store, cfg: dict, entity_id: int, modality: str = "voice",
                 content_ids=None, run_id: int | None = None) -> list[dict]:
    """One person's human-labelled turns that are strays, per content.
    `run_id` keeps only the claims one label run wrote, so a fresh label takes
    back its own sweep and nothing a person decided before it."""
    rows = store.human_turns(entity_id, modality, content_ids)
    by_c: dict[int, list[dict]] = {}
    for r in rows:
        by_c.setdefault(r["content_id"], []).append(r)
    out = []
    for rs in by_c.values():
        idx = stray_indexes([(float(r["start_pos"]), float(r["end_pos"])) for r in rs], cfg)
        out.extend(rs[i] for i in sorted(idx) if run_id is None or rs[i]["run_id"] == run_id)
    return out


def take_back(store, rows: list[dict], note: str) -> int:
    """Reject each stray's human claim through the review trail. Returns how
    many were taken back."""
    n = 0
    for r in rows:
        if store.record_assertion_verdict(int(r["assertion_id"]), "rejected", reviewer=REVIEWER, note=note):
            n += 1
    forget()
    return n
