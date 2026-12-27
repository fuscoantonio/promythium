"""A thread: one recurring thing over the life of the archive, as the lines
that contain a phrase, bucketed by month, split by speaker, with the biggest
months explained by their chapter and reading.

Pure: rows in, a dict out. The store finds the lines and the endpoint adds
links; nothing here knows SQL or a URL.
"""
import re
from typing import Any, Iterable, Mapping


def _month(published_at) -> str | None:
    s = str(published_at or "")
    return s[:7] if len(s) >= 7 else None


def _months_between(first: str, last: str) -> list[str]:
    y, m = int(first[:4]), int(first[5:7])
    ly, lm = int(last[:4]), int(last[5:7])
    out = []
    while (y, m) <= (ly, lm):
        out.append(f"{y:04d}-{m:02d}")
        m += 1
        if m > 12:
            y, m = y + 1, 1
    return out


def _covering(spans: Iterable[Mapping[str, Any]], at: float) -> Mapping[str, Any] | None:
    for sp in spans or ():
        if float(sp.get("start_pos", 0)) <= at < float(sp.get("end_pos", 0)):
            return sp
    return None


def _real_title(title) -> bool:
    """YouTube writes `<Untitled Chapter 1>` for a chapter nobody named."""
    s = str(title or "").strip()
    return bool(s) and not (s.startswith("<") and s.endswith(">"))


def _densest(positions: list[float], spans: Iterable[Mapping[str, Any]]) -> float:
    """The position inside the span that holds the most of these positions;
    the first position when no span holds any."""
    best, best_n = None, 0
    for sp in spans or ():
        lo, hi = float(sp.get("start_pos", 0)), float(sp.get("end_pos", 0))
        n = sum(1 for p in positions if lo <= p < hi)
        if n > best_n:
            best, best_n = lo, n
    return best if best is not None else (positions[0] if positions else 0.0)


def _has_capitals(text: str, name: str) -> bool:
    """Does this line write anything OTHER than the name with a capital? That
    is the evidence its casing means something."""
    return any(w[0].isupper() for w in re.findall(r"[A-Za-z]+", text)
               if w.lower() != name.lower())


def build(rows: list[dict], chapters: Mapping[int, list[dict]] | None = None,
          readings: Mapping[int, list[dict]] | None = None,
          peaks: int = 5, top_speakers: int = 6, per_month: int = 12,
          names: Iterable[str] = (), phrase: str = "", quiet_months: int = 6) -> dict[str, Any]:
    """`rows` are `phrase_mentions` rows, oldest first.

    `chapters` and `readings` are per content id, for the episodes in the
    peak months only.

    Months between the first and last mention are zero-filled: a gap is part of
    the shape. Speakers beyond `top_speakers` fold into `~other`. `names` that
    occur in the phrase's lines are `related`, counted in episodes, the phrase
    itself excluded. `quiet` lists the stretches of `quiet_months` or more with
    no mention.
    """
    rows = [r for r in rows if _month(r.get("published_at"))]
    if not rows:
        return {"mentions": 0, "episodes": 0, "first": None, "last": None,
                "months": [], "speakers": [], "peaks": [], "episodes_by_month": {},
                "related": [], "quiet": [], "peak": None}
    by_month: dict[str, dict] = {}
    speaker_total: dict[str, int] = {}
    for r in rows:
        m = _month(r["published_at"])
        b = by_month.setdefault(m, {"mentions": 0, "episodes": {}, "by_speaker": {}})
        b["mentions"] += 1
        who = r.get("speaker") or "?"
        b["by_speaker"][who] = b["by_speaker"].get(who, 0) + 1
        speaker_total[who] = speaker_total.get(who, 0) + 1
        ep = b["episodes"].setdefault(r["external_id"], {
            "external_id": r["external_id"], "title": r.get("content_title"),
            "date": r.get("published_at"), "content_id": r["content_id"],
            "extent_unit": r.get("extent_unit") or "seconds", "mentions": 0, "moments": [],
            "_positions": []})
        ep["mentions"] += 1
        ep["_positions"].append(float(r["start_pos"]))
        if len(ep["moments"]) < per_month:
            ep["moments"].append({"seconds": float(r["start_pos"]), "who": r.get("speaker"),
                                  "text": r.get("text")})
    ranked = sorted(speaker_total.items(), key=lambda kv: (-kv[1], kv[0]))
    keep = [name for name, _ in ranked[:top_speakers]]
    speakers = [{"name": n, "mentions": c} for n, c in ranked[:top_speakers]]
    other = sum(c for n, c in ranked[top_speakers:])
    if other:
        speakers.append({"name": "~other", "mentions": other})

    def fold(by_speaker: dict) -> dict:
        out: dict[str, int] = {}
        for n, c in by_speaker.items():
            k = n if n in keep else "~other"
            out[k] = out.get(k, 0) + c
        return out

    first_m, last_m = _month(rows[0]["published_at"]), _month(rows[-1]["published_at"])
    months = []
    for m in _months_between(first_m, last_m):
        b = by_month.get(m)
        months.append({"month": m, "mentions": b["mentions"] if b else 0,
                       "episodes": len(b["episodes"]) if b else 0,
                       "by_speaker": fold(b["by_speaker"]) if b else {}})
    peak_list = []
    for b_month in sorted(by_month, key=lambda k: (-by_month[k]["mentions"], k))[:peaks]:
        b = by_month[b_month]
        eps = sorted(b["episodes"].values(), key=lambda e: -e["mentions"])
        for e in eps:
            # Named by the span that holds the MOST of its mentions, not the first:
            # the first mention is usually in the intro.
            chs = [c for c in (chapters or {}).get(e["content_id"], []) if _real_title(c.get("title"))]
            rds = (readings or {}).get(e["content_id"], [])
            # Each by its own densest span: chapters and readings cut the episode differently.
            ch = _covering(chs, _densest(e["_positions"], chs))
            rd = _covering(rds, _densest(e["_positions"], rds))
            e["chapter"] = (ch or {}).get("title")
            e["reading"] = (rd or {}).get("reading")
        peak_list.append({"month": b_month, "mentions": b["mentions"],
                          "episodes": [{k: v for k, v in e.items() if k not in ("content_id", "_positions")} for e in eps]})
    low_phrase = phrase.lower().strip()
    related_eps: dict[str, set] = {}
    # The regex below only runs on a line that already holds the name as a
    # substring: a cheap `in` check before the expensive search.
    texts = [(r["external_id"], str(r.get("text") or "").lower()) for r in rows]
    raw_by_eid_text = {(r["external_id"], str(r.get("text") or "").lower()): str(r.get("text") or "")
                       for r in rows}
    # Narrow to lines whose words include every word of the name. A whole-word
    # match implies that, so this only drops lines the regex would reject anyway.
    words_at: dict[str, set[int]] = {}
    for i, (_eid, text) in enumerate(texts):
        for w in set(re.findall(r"\w+", text)):
            words_at.setdefault(w, set()).add(i)
    for n in set(names or ()):
        ln = str(n).lower()
        if len(ln) < 3 or ln == low_phrase or ln in low_phrase or low_phrase in ln:
            continue
        tokens = re.findall(r"\w+", ln)
        if tokens:
            lines = set.intersection(*(words_at.get(t, set()) for t in tokens))
            holding = [texts[i] for i in sorted(lines) if ln in texts[i][1]]
        else:
            holding = [(eid, text) for eid, text in texts if ln in text]
        if not holding:
            continue
        # Whole words only: "Cam" is not in "came", "Ian" is not in "Brian".
        pat = re.compile(r"(?<!\w)" + re.escape(ln) + r"(?!\w)")
        # A name that is also a word ("Love"): casing decides where the transcript has
        # any. Among lines that write other words with capitals, a lower-case match is
        # the word and one spelt the entity's way is the name. A transcript with no
        # capitals offers no evidence and counts.
        cased = re.compile(r"(?<!\w)" + re.escape(str(n)) + r"(?!\w)")
        eps, as_word, as_name = set(), 0, 0
        for eid, text in holding:
            if not pat.search(text):
                continue
            raw = raw_by_eid_text.get((eid, text), "")
            if _has_capitals(raw, str(n)):
                if cased.search(raw):
                    as_name += 1
                else:
                    as_word += 1
                    continue
            eps.add(eid)
        if as_word > as_name:
            continue
        if eps:
            related_eps[str(n)] = eps
    related = [{"name": n, "episodes": len(s)}
               for n, s in sorted(related_eps.items(), key=lambda kv: (-len(kv[1]), kv[0]))][:8]
    quiet, run_from, run_n = [], None, 0
    for m in months:
        if m["mentions"] == 0:
            run_from = run_from or m["month"]; run_n += 1
        else:
            if run_n >= quiet_months:
                quiet.append({"from": run_from, "to": m["month"], "months": run_n})
            run_from, run_n = None, 0
    peak_month = max(by_month, key=lambda k: (by_month[k]["mentions"], k))
    f, l = rows[0], rows[-1]
    return {
        "related": related, "quiet": quiet,
        "peak": {"month": peak_month, "mentions": by_month[peak_month]["mentions"],
                 "episodes": len(by_month[peak_month]["episodes"])},
        "mentions": len(rows),
        "episodes": len({r["external_id"] for r in rows}),
        "first": {"external_id": f["external_id"], "title": f.get("content_title"), "date": f.get("published_at"),
                  "seconds": float(f["start_pos"]), "who": f.get("speaker"), "text": f.get("text"),
                  "extent_unit": f.get("extent_unit") or "seconds"},
        "last": {"external_id": l["external_id"], "title": l.get("content_title"), "date": l.get("published_at"),
                 "seconds": float(l["start_pos"]), "who": l.get("speaker"), "text": l.get("text"),
                 "extent_unit": l.get("extent_unit") or "seconds"},
        "months": months, "speakers": speakers, "peaks": peak_list,
        # Date order, not mention count: `peak_list` sorts by count to explain a
        # month, but this feeds the chronological timeline.
        "episodes_by_month": {m: [{k: v for k, v in e.items() if k not in ("content_id", "_positions")}
                                  for e in sorted(b["episodes"].values(),
                                                  key=lambda e: (str(e["date"] or ""), e["external_id"]))]
                              for m, b in by_month.items()},
    }
