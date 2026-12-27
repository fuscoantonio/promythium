"""Everything anchored inside one stretch of a content.

A section owns nothing: it is `content_id` plus a span, and everything inside it
converges by range. This module deliberately does not list today's capabilities: it asks
the store which modalities have observations in the range and groups whatever comes
back, as `(start, end, label)` plus the modality, so a new capability appears here
without this file changing.
"""
import re

from .models import search_terms

#: Modalities worth asking about, in the order a reader wants them. Not a closed list:
#: `context` also sweeps whatever else the store reports, so this only decides what
#: comes first.
PREFERRED = ("voice", "face", "text")


def overlaps(a_start: float, a_end: float, b_start: float, b_end: float,
             min_s: float = 0.0) -> bool:
    """Do two ranges share more than `min_s` seconds?

    Touching is not overlapping: a face track that ends exactly where a section begins
    was not in it.
    """
    lo, hi = max(a_start, b_start), min(a_end, b_end)
    return (hi - lo) > min_s


def worth_naming(rows, floor_s: float) -> set:
    """The names whose total presence in these rows reaches `floor_s`.

    A gate on the whole content, not on a span, so nobody is named inside a stretch and
    absent from the cast list above it. The floor is kept small because a larger one
    drops confirmed facts.
    """
    if floor_s <= 0:
        return {name for _a, _b, name in rows if name}
    total: dict = {}
    for a, b, name in rows:
        if name:
            total[name] = total.get(name, 0.0) + max(0.0, float(b) - float(a))
    return {name for name, secs in total.items() if secs >= floor_s}


def merge_names(rows, start: float, end: float, min_s: float = 0.0):
    """(start, end, name) rows -> the distinct names present in [start, end)."""
    seen: dict[str, float] = {}
    for a, b, name in rows:
        if not name:
            continue
        a, b = float(a), float(b)
        if not overlaps(a, b, start, end, min_s):
            continue
        # Kept: the earliest moment this person is in the span, so a reader can be sent
        # to where they turn up.
        at = max(a, start)
        if name not in seen or at < seen[name]:
            seen[name] = at
    return sorted(({"name": n, "at": t} for n, t in seen.items()),
                  key=lambda p: (p["at"], p["name"]))


def whole_word_regex(phrase: str, dialect: str) -> str:
    """A pattern that matches `phrase` only where it begins and ends at a word
    boundary, in the dialect's own syntax.

    "Nate" must match "Nate's" and never "vaccinated". A boundary is asserted only where
    the phrase itself starts or ends in a word character: "100%" has no word boundary
    after the sign.

    `postgres`: ARE syntax, `\\m` and `\\M`, for `~*`. `python`: lookarounds, for `re`
    and for the REGEXP function sqlite is given.
    """
    # Separators inside the phrase are loose: a transcript writes "B -Man", "B-Man" and
    # "B Man" for one name. What leads or trails stays literal.
    pieces = re.split(r"(\W+)", phrase)
    body = ""
    for i, piece in enumerate(pieces):
        if not piece:
            continue
        interior = (i % 2 == 1) and 0 < i < len(pieces) - 1 and pieces[i - 1] and pieces[i + 1]
        body += r"\W*" if interior else re.escape(piece)
    if dialect == "postgres":
        head = r"\m" if re.match(r"\w", phrase) else ""
        tail = r"\M" if re.search(r"\w$", phrase) else ""
    else:
        head = r"(?<!\w)" if re.match(r"\w", phrase) else ""
        tail = r"(?!\w)" if re.search(r"\w$", phrase) else ""
    return f"{head}{body}{tail}"


#: What a term may begin and end with. The apostrophe because "don't" is a word and
#: trimming it invents two. The hyphen is deliberately absent: it may stay inside a term
#: ("co-host") but a leading or trailing one is punctuation.
TERM_EDGE = "a-z0-9'"


def term(token: str) -> str:
    """The term a transcribed token contributes to the word index: lowered, with
    punctuation trimmed off both ends.

    `word.token` stays verbatim; a term is a derived index in which `yeah`, `Yeah,` and
    `Yeah.` are one word. Ends only: stripping interior characters would fold
    "well...you" into a word never said.

    Returns `""` for a token that is nothing but punctuation; that must not be indexed
    as a term.
    """
    return re.sub(f"^[^{TERM_EDGE}]+|[^{TERM_EDGE}]+$", "",
                  (token or "").lower())


def term_sql(col: str, dialect: str) -> str:
    """`term` as an expression the database can group by.

    The same rule must hold in both dialects: sqlite is given `term` itself as a
    function, and Postgres gets a `regexp_replace` built from the same character class.
    `test_term_parity` runs one token list through both.
    """
    if dialect == "postgres":
        # The class holds an apostrophe and goes inside a SQL string literal, so it
        # doubles.
        cls = TERM_EDGE.replace("'", "''")
        return (f"regexp_replace(lower({col}),"
                f" '^[^{cls}]+|[^{cls}]+$', '', 'g')")
    return f"TERM({col})"


def prefilter_token(phrase: str) -> str:
    """The longest word in the phrase, what the cheap substring prefilter asks for
    before the regex decides. The whole phrase would miss "B -Man" when the fan typed
    "B-Man".
    """
    words = re.findall(r"\w+", phrase)
    return max(words, key=len) if words else phrase


def first_match(rows, query: str, mode: str) -> dict | None:
    """The first segment in a span that carries the words a keyword hit was found by:
    where to press play.

    `words`: every term appears, in any order, as whole words; `exact`: the phrase as
    typed, whitespace-normalised. Whole words, not prefixes, so the cue agrees with
    the index. None when nothing in the span carries them (typo tolerance can match
    what a literal scan cannot), so the caller falls back to the span's start.
    """
    terms = [t.lower() for t in search_terms(query or "", mode)]
    if not terms:
        return None
    phrase = " ".join(terms)
    for r in rows:
        words = re.findall(r"[\w']+", (r.get("text") or "").lower())
        if mode == "exact":
            hit = phrase in " ".join(words)
        else:
            hit = all(t in words for t in terms)
        if hit:
            return {"seconds": float(r.get("start_pos") or 0.0),
                    "text": r.get("text"),
                    "who": r.get("speaker"), "who_verified": r.get("speaker_verified")}
    return None


def heard_rows(spans, names: dict, floor_s: float = 0.0) -> list[tuple]:
    """`entity_spans` rows -> (start, end, name), the names under `floor_s` of total
    speech in the content dropped. Its own function so a read over many contents
    names them by the same rule.
    """
    heard = [(a, b, names.get(eid)) for a, b, eid, _conf in spans]
    if floor_s > 0:
        keep = worth_naming(heard, floor_s)
        heard = [r for r in heard if r[2] in keep]
    return heard


class Presence:
    """Everything anchored in one content, read once, asked per span: a results page can
    hold a dozen spans of one content, and re-reading per span was the slow path.
    """

    def __init__(self, store, content_id: int, names=None,
                 settled_only: bool = False, floor_s: float = 0.0):
        """`settled_only` and `floor_s` are the public surface's gates: a flagged claim
        is not a fact to print, and a name earns its mention by being present for
        `floor_s`. Both default off, so an internal caller sees everything the
        archive believes.
        """
        names = names if names is not None else store.entity_names()
        self.heard = heard_rows(store.entity_spans(content_id, settled_only=settled_only),
                                names, floor_s)
        self.seen = store.observed_entities(content_id, modality="face",
                                            role="present")
        # Each lane gets the floor on its own total: a person heard for two seconds and
        # seen for ten minutes is a real presence on the camera lane and noise on the
        # speech lane.
        if floor_s > 0:
            keep_seen = worth_naming(self.seen, floor_s)
            self.seen = [r for r in self.seen if r[2] in keep_seen]
        self.text = [(obs.start_pos, obs.end_pos,
                      (obs.text or "").strip())
                     for obs, _vec, _human in store.observations_for(
                         content_id, modality="text", with_embedding=False)]
        self.chapters = store.chapters_for(content_id)

    def context(self, start: float, end: float) -> dict:
        """-> {"heard": [...], "seen": [...], "on_screen": [...]} for a span.

        `heard` and `seen` stay separate: a person on screen who never speaks is
        invisible to a transcript.
        """
        on_screen = [{"at": a, "text": line} for a, b, line in self.text
                     if line and overlaps(a, b, start, end)]
        return {
            "heard": merge_names(self.heard, start, end),
            "seen": merge_names(self.seen, start, end),
            # Capped at the reader's attention: OCR over keyframes can give a section
            # hundreds of near-identical lines.
            "on_screen": on_screen[:12],
        }

    def chapter(self, at: float) -> str | None:
        """The published chapter a position falls in, or None before the first."""
        return chapter_at(self.chapters, at)


def chapter_at(chapters, at: float) -> str | None:
    """The chapter whose start is the last one at or before `at`. Its own function so a
    stage that needs only chapters does not read a content's assertions and faces.
    """
    title = None
    for ch in chapters:
        if float(ch["start_pos"]) <= at:
            title = ch.get("title")
    return title


def lanes(rows, gap_s: float = 5.0) -> list[dict]:
    """(start, end, name) rows -> one lane per person, spans coalesced.

    Runs closer than `gap_s` are merged; `seconds` sums the raw spans, so merging never
    inflates anybody's time. Ranked by time, most first.
    """
    by: dict[str, list[tuple[float, float]]] = {}
    for a, b, name in rows:
        if not name:
            continue
        by.setdefault(name, []).append((float(a), float(b)))
    out = []
    for name, spans in by.items():
        spans.sort()
        merged: list[list[float]] = []
        for a, b in spans:
            if merged and a - merged[-1][1] <= gap_s:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        out.append({"name": name,
                    "seconds": round(sum(b - a for a, b in spans), 1),
                    "spans": [[round(a, 1), round(b, 1)] for a, b in merged]})
    return sorted(out, key=lambda l: (-l["seconds"], l["name"]))


def context(store, content_id: int, start: float, end: float,
            names=None) -> dict:
    """Who and what else is inside this span. A caller with several spans in one content
    should hold a `Presence` instead.
    """
    return Presence(store, content_id, names=names).context(start, end)
