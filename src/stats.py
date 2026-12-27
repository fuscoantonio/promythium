"""A stat is a spec, and the spec is data.

* A client sends a spec, never a query. Every field is a key into a table declared
  here, and the adapters check the same keys again against their own maps. Nothing a
  caller wrote is interpolated into SQL.
* Compatibility is declared, not assumed: not every metric can be grouped by every
  dimension, nor every dimension drawn every way.
* The presets are written in the same language as anything a visitor builds.
"""
from __future__ import annotations

from typing import Any, Mapping

YEAR, SPEAKER, CONTENT, WORD = "year", "speaker", "content", "word"

# What can be counted. `by` is what it can be grouped by; the omissions are deliberate
# (`recordings` grouped by recording is 1 for every row).
#
# A label names the unit, never the action, so a metric and a condition compose: the
# unit says what is counted, the condition says which ones count. `term` counts the
# matches themselves; every other metric counts the containers that hold a match.
METRICS: dict[str, dict[str, Any]] = {
    "term": {
        "label": "words said",
        "one": "word said",
        "noun": "words",
        "unit": "",
        "by": (YEAR, SPEAKER, CONTENT, WORD),
        "needs_term": True,
        # The word is the row being counted here, so `what` names one value of it rather
        # than narrowing to turns that contain it: `what is X and what is Y` is
        # unsatisfiable on this metric only.
        "word_scope": True,
        "note": "Every separate utterance of the word. Said twice in one "
                "turn, that is two.",
    },
    # A ratio, and the one metric whose value cannot come from the same aggregate as the
    # rest: its denominator is the corpus's total uses of the same word, expensive and
    # identical for every slice, so the caller computes it once and passes it in.
    "share": {
        "label": "share of a word",
        "one": "share of a word",
        "noun": "share",
        "unit": "%",
        "by": (WORD,),
        "needs_term": False,
        "word_scope": True,
        "note": "How much of the corpus's use of a word is this slice's. "
                "Counting alone ranks `the` for everyone; the share is what "
                "makes a word someone's.",
    },
    "turns": {
        "label": "turns",
        "one": "turn",
        "noun": "turns",
        "unit": "",
        "by": (YEAR, SPEAKER, CONTENT),
        "needs_term": False,
        "word_scope": False,
        "note": "One unbroken stretch of a person speaking. With a word "
                "condition, the turns that mention it; twice in one turn "
                "is still one turn.",
    },
    "speech": {
        "label": "hours spoken",
        "one": "hour spoken",
        "noun": "hours",
        "unit": "h",
        "by": (YEAR, SPEAKER, CONTENT),
        "needs_term": False,
        "word_scope": False,
        "note": "Time spent talking. With a word condition, the time in the "
                "turns that mention it.",
    },
    "recordings": {
        "label": "recordings",
        "one": "recording",
        "noun": "recordings",
        "unit": "",
        "by": (YEAR, SPEAKER),
        "needs_term": False,
        "word_scope": False,
        "note": "Separate recordings. With a word condition, the ones it "
                "turns up in.",
    },
}

# Ordered dimensions want a line; unordered ones want a ranking.
SHAPES: dict[str, tuple[str, ...]] = {
    "line": (YEAR,),
    "bar": (YEAR, SPEAKER, CONTENT, WORD),
    "leaderboard": (SPEAKER, CONTENT, WORD),
}

# A second dimension makes a chart a grid. Keyed by the first dimension, since it is the
# axis: a stack over years reads left to right, a stack over 159 people does not.
SHAPES_2: dict[str, tuple[str, ...]] = {
    "multiline": (YEAR,),                    # one line per series
    "stacked": (YEAR, SPEAKER, CONTENT, WORD),  # composition of each bucket
    "grouped": (YEAR, SPEAKER, CONTENT, WORD),  # series compared side by side
    "heatmap": (YEAR, SPEAKER, CONTENT, WORD),  # the whole grid, colour is value
}

DEFAULT_SHAPE = {YEAR: "line", SPEAKER: "leaderboard", CONTENT: "leaderboard",
                 WORD: "leaderboard"}
DEFAULT_SHAPE_2 = {YEAR: "multiline", SPEAKER: "stacked", CONTENT: "stacked",
                   WORD: "stacked"}

# A series is a legend entry. Bounded here because the adapter must know how many to
# keep before it ranks them. Eight because the categorical palette has eight
# colourblind-safe slots; past eight the adapter folds the remainder into OTHER_KEY.
MAX_SERIES = 8
DEFAULT_SERIES = 6
OTHER_KEY = "~other"

DIMENSIONS: dict[str, str] = {
    YEAR: "year", SPEAKER: "person", CONTENT: "recording", WORD: "word",
}

MAX_LIMIT = 200

# `share` ranks by a ratio, so a word said once would score 100%: the floor keeps typos
# and transcription noise out, and the scan bound keeps a large slice bounded.
SHARE_MIN_COUNT = 30
SHARE_SCAN = 20000

# Conditions, as a tree. A leaf is {field, op, value}; a branch is {"all": [...]} or
# {"any": [...]}.
#
# field -> what it narrows and which operators it takes. The adapter holds the SQL; a
# field added there is unreachable until it is named here.
FIELDS: dict[str, dict[str, Any]] = {
    "when": {"label": "when", "kind": "year",
             "ops": ("is", "is not", "between", "before", "after")},
    "who": {"label": "who", "kind": "person", "ops": ("is", "is not")},
    "what": {"label": "what is said", "kind": "word", "ops": ("is", "is not")},
    "where": {"label": "which recording", "kind": "recording", "ops": ("is",)},
    "reviewed": {"label": "attribution", "kind": "flag",
                 "ops": ("is",), "values": ("settled", "needs review")},
}

# A spec arrives from a URL. Without bounds, a deeply nested one is a denial of service
# that looks like a question.
MAX_DEPTH = 4
MAX_CONDITIONS = 24
MAX_VALUE = 120
# The serialised tree's own bound, checked before `json.loads`. Derived: the widest tree
# the rules permit serialises to 4171 characters, and `test_units` fails if this ever
# stops clearing it.
MAX_WHERE = 8000


class ConditionError(ValueError):
    """A condition that cannot be honoured, and why."""


def _leaf(node: Mapping[str, Any]) -> dict[str, Any]:
    field = str(node.get("field") or "").strip()
    if field not in FIELDS:
        raise ConditionError(
            f"unknown field {field!r}. known: {', '.join(FIELDS)}")
    rule = FIELDS[field]
    op = str(node.get("op") or "").strip() or rule["ops"][0]
    if op not in rule["ops"]:
        raise ConditionError(
            f"{field} cannot be compared with {op!r}. "
            f"known: {', '.join(rule['ops'])}")

    value = node.get("value")
    if op == "between":
        pair = list(value or [])
        if len(pair) != 2:
            raise ConditionError("between needs two values")
        try:
            lo, hi = int(pair[0]), int(pair[1])
        except (TypeError, ValueError):
            raise ConditionError("between needs two numbers")
        value = sorted((lo, hi))
    else:
        value = str(value if value is not None else "").strip()
        if not value:
            raise ConditionError(f"{field} {op} needs a value")
        # Not an injection guard (every value is a bound parameter): a bound on
        # absurdity, so nothing carries a megabyte through validation.
        if len(value) > MAX_VALUE:
            raise ConditionError(
                f"{FIELDS[field]['label']} is longer than {MAX_VALUE} "
                "characters")
        if rule["kind"] == "year":
            try:
                int(value)
            except ValueError:
                raise ConditionError(f"{value!r} is not a year")
        if rule["kind"] == "word" and len(value.split()) > 1:
            raise ConditionError(
                "one word at a time for now; phrases are not supported")
        if rule["kind"] == "word":
            value = value.lower()
        if "values" in rule and value not in rule["values"]:
            raise ConditionError(
                f"{field} is one of: {', '.join(rule['values'])}")
    return {"field": field, "op": op, "value": value}


def validate_conditions(node: Any, depth: int = 0,
                        counter: list[int] | None = None) -> dict[str, Any] | None:
    """Normalise a condition tree, or raise ConditionError naming the problem. Bounded
    because the input is a URL.
    """
    counter = [0] if counter is None else counter
    if node in (None, {}, []):
        return None
    if depth > MAX_DEPTH:
        raise ConditionError(f"conditions nested deeper than {MAX_DEPTH}")
    if not isinstance(node, Mapping):
        raise ConditionError("a condition is an object")

    for joiner in ("all", "any"):
        if joiner in node:
            kids = [validate_conditions(k, depth + 1, counter)
                    for k in (node[joiner] or [])]
            kids = [k for k in kids if k]
            if not kids:
                raise ConditionError(f"{joiner} needs at least one condition")
            # A group of one is that one: keeping the wrapper would produce SQL
            # parentheses nobody asked for and a UI row nobody can delete.
            return kids[0] if len(kids) == 1 else {joiner: kids}

    counter[0] += 1
    if counter[0] > MAX_CONDITIONS:
        raise ConditionError(f"more than {MAX_CONDITIONS} conditions")
    return _leaf(node)


def count_conditions(node: Any) -> int:
    if not isinstance(node, Mapping):
        return 0
    for joiner in ("all", "any"):
        if joiner in node:
            return sum(count_conditions(k) for k in node[joiner])
    return 1


def say_conditions(node: Any) -> str:
    if not isinstance(node, Mapping):
        return ""
    for joiner, word in (("all", " and "), ("any", " or ")):
        if joiner in node:
            inner = word.join(say_conditions(k) for k in node[joiner])
            return f"({inner})" if joiner == "any" else inner
    v = node["value"]
    if node["op"] == "between":
        return f"{FIELDS[node['field']]['label']} {v[0]}–{v[1]}"
    return f"{FIELDS[node['field']]['label']} {node['op']} {v}"



def shapes_for(dim: str, two: bool = False) -> list[str]:
    table = SHAPES_2 if two else SHAPES
    return [s for s, dims in table.items() if dim in dims]


def validate(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Normalise a spec, or raise ValueError naming the part that is wrong."""
    metric = str(spec.get("metric") or "").strip() or "term"
    if metric not in METRICS:
        raise ValueError(
            f"unknown metric {metric!r}. known: {', '.join(sorted(METRICS))}")
    rule = METRICS[metric]

    by = str(spec.get("by") or "").strip() or rule["by"][0]
    if by not in rule["by"]:
        raise ValueError(
            f"{metric} cannot be grouped by {by!r}. "
            f"known: {', '.join(rule['by'])}")

    # The optional second dimension. Absent is the one-dimensional stat every preset and
    # existing link asks for.
    split = str(spec.get("split") or "").strip()
    if split and split not in rule["by"]:
        raise ValueError(
            f"{metric} cannot be grouped by {split!r}. "
            f"known: {', '.join(rule['by'])}")
    if split and split == by:
        raise ValueError(
            f"grouping by {DIMENSIONS[by]} twice says nothing: "
            f"pick a second dimension, or drop it")

    try:
        conditions = validate_conditions(spec.get("conditions"))
    except ConditionError:
        raise
    # The term metric needs to be told which words: any `what` condition names them,
    # including a nested `any`. Grouping by word is itself the breakdown, so it
    # satisfies the rule too.
    if rule["needs_term"] and by != WORD and not _mentions(conditions, "what"):
        raise ValueError(
            f"{rule['label']} needs a condition on what is said: without "
            "one this counts every word in the corpus")
    # A tree that can never be true is refused here rather than answered with a 0 that
    # looks like an empty corpus.
    check_satisfiable(conditions, metric)

    # One dimension and two are drawn by disjoint sets of shapes: a `line` has
    # nowhere to put a second series and a `stacked` has nothing to stack.
    table = SHAPES_2 if split else SHAPES
    default = DEFAULT_SHAPE_2[by] if split else DEFAULT_SHAPE[by]
    shape = str(spec.get("shape") or "").strip() or default
    if shape not in table:
        other_table = SHAPES if split else SHAPES_2
        if shape in other_table:
            drew, asked = ("one", "two") if split else ("two", "one")
            why = (f"{shape!r} draws {drew} dimension"
                   f"{'' if drew == 'one' else 's'}, "
                   f"and this stat has {asked}")
        else:
            why = f"unknown shape {shape!r}"
        raise ValueError(f"{why}. try: {', '.join(sorted(table))}")
    if by not in table[shape]:
        raise ValueError(
            f"{shape} cannot draw a stat grouped by {by}. "
            f"try: {', '.join(shapes_for(by, bool(split)))}")

    try:
        limit = int(spec.get("limit") or 20)
    except (TypeError, ValueError):
        raise ValueError("limit must be a number")
    limit = max(1, min(limit, MAX_LIMIT))

    try:
        series = int(spec.get("series") or DEFAULT_SERIES)
    except (TypeError, ValueError):
        raise ValueError("series must be a number")
    series = max(1, min(series, MAX_SERIES))

    out: dict[str, Any] = {"metric": metric, "by": by, "shape": shape,
                           "limit": limit}
    if split:
        out["split"] = split
        out["series"] = series
    if conditions:
        out["conditions"] = conditions
    return out


# Conditions that cannot be true. Some fields name one value of the row being counted,
# so two different positive values joined by `all` describe nothing; the vocabulary
# refuses them rather than answering 0.
#
#   when  : a recording has one year
#   where : a row belongs to one recording
#   what  : only on a word-scoped metric, where the word is the row. Elsewhere
#           `what` narrows to turns containing the word, and two words in one
#           turn is a fair question.
_ALWAYS_SINGLE = ("when", "where")


def single_valued(field: str, metric: str) -> bool:
    return field in _ALWAYS_SINGLE or (
        field == "what" and METRICS[metric].get("word_scope", False))


def _allowed(node: Any, field: str) -> set[str] | None:
    """Which values of `field` this subtree still permits, or None for "any".

    `all` intersects. `any` unions, but only when every branch constrains the field: a
    branch that says nothing about it leaves the group unconstrained, so `dumb and (ass
    or who is Alex)` is not a contradiction.
    """
    if not isinstance(node, Mapping):
        return None
    for joiner in ("all", "any"):
        if joiner in node:
            kids = [_allowed(k, field) for k in node[joiner]]
            named = [k for k in kids if k is not None]
            if joiner == "all":
                if not named:
                    return None
                return set.intersection(*named)
            if len(named) != len(kids):
                return None
            return set().union(*named) if named else None
    # Only `is` pins a value. `is not`, `between`, `before`, `after` narrow without
    # naming one.
    if node.get("field") == field and node.get("op") == "is":
        return {str(node.get("value"))}
    return None


def check_satisfiable(conditions: Any, metric: str) -> None:
    if not conditions:
        return
    for field in FIELDS:
        if not single_valued(field, metric):
            continue
        if _allowed(conditions, field) == set():
            said = sorted(_pins(conditions, field))
            both = " and ".join(str(v) for v in said[:2])
            if field == "what":
                why = (f"no single word is both {both}, and on "
                       f"{METRICS[metric]['label']} the word is what you are "
                       f"counting")
            elif field == "when":
                why = f"nothing is from both {both}"
            else:
                why = "nothing is in two recordings at once"
            raise ConditionError(
                f'{why}; use "any of" to accept either')


def _pins(node: Any, field: str) -> set[str]:
    if not isinstance(node, Mapping):
        return set()
    for joiner in ("all", "any"):
        if joiner in node:
            return set().union(*(_pins(k, field) for k in node[joiner])) \
                if node[joiner] else set()
    if node.get("field") == field and node.get("op") == "is":
        return {str(node.get("value"))}
    return set()


def _mentions(node: Any, field: str) -> bool:
    if not isinstance(node, Mapping):
        return False
    for joiner in ("all", "any"):
        if joiner in node:
            return any(_mentions(k, field) for k in node[joiner])
    return node.get("field") == field


def describe(spec: Mapping[str, Any], n: float | None = None) -> str:
    """The spec as a sentence, so a built stat says what it asked for.

    `n` is the answer, when there is one, so the label agrees with it. Only the counting
    metrics singularise: hours are shown to one decimal, and "1.0 hour spoken" agrees
    with nothing.
    """
    rule = METRICS[spec["metric"]]
    label = (rule["one"] if n == 1 and not rule["unit"] else rule["label"])
    grouped = f"by {DIMENSIONS[spec['by']]}"
    if spec.get("split"):
        # "split by", not "then": the second dimension subdivides each bucket, nothing
        # happens in sequence.
        grouped += f", split by {DIMENSIONS[spec['split']]}"
    parts = [label, grouped]
    said = say_conditions(spec.get("conditions"))
    if said:
        parts.append(f"where {said}")
    return ", ".join(parts)


def run(store, spec: Mapping[str, Any],
        baseline=None, cfg=None) -> dict[str, Any]:
    """Answer a validated spec. Validates again rather than trusting a caller. `cfg`
    carries the stop-word list; None means the English default. `baseline` is the corpus
    word counts for `share`, or a callable returning them, resolved only if the slow
    path needs it.
    """
    spec = validate(spec)
    if spec["metric"] == "share":
        return _share(store, spec, baseline, cfg=cfg)
    fast = _term_counts_fast(store, spec, cfg=cfg)
    if fast is None:
        fast = _speaker_fast(store, spec)
    if fast is None:
        fast = _word_counts_fast(store, spec)
    if fast is not None:
        return fast
    rows = store.stat_series(metric=spec["metric"], by=spec["by"],
                             conditions=spec.get("conditions"),
                             limit=spec["limit"], split=spec.get("split"),
                             split_limit=spec.get("series", DEFAULT_SERIES))
    total = round(sum(r["n"] for r in rows), 2)
    out = {"spec": spec, "label": describe(spec, total),
           "unit": METRICS[spec["metric"]]["unit"],
           "dims": {"by": DIMENSIONS[spec["by"]],
                    "split": DIMENSIONS[spec["split"]] if spec.get("split") else None},
           "total": total, "rows": rows}
    if spec.get("split"):
        # The legend, ranked by total across the rows returned, not by first appearance:
        # a bucket missing a series would otherwise reorder the stack between bars.
        tot: dict[str, float] = {}
        names: dict[str, str] = {}
        for r in rows:
            tot[r["series"]] = tot.get(r["series"], 0.0) + r["n"]
            names[r["series"]] = r["series_label"]
        # Biggest first, except the folded tail, which is last however large: it is not
        # a series, and it wears the neutral colour.
        out["series"] = [{"key": k, "label": names[k], "n": round(v, 2)}
                         for k, v in sorted(
                             tot.items(),
                             key=lambda kv: (kv[0] == OTHER_KEY, -kv[1]))]
    return out


# Signature words: raw frequency is the same for everyone, so what characterises a
# person is a word they own a disproportionate share of (how much of that word in the
# whole workspace is theirs). `floor` keeps one-off flukes out: a word said twice, both
# times by them, is 100% theirs and means nothing.
SIGNATURE_FLOOR = 30      # they must have said it at least this often
SIGNATURE_MIN_LEN = 4     # "the", "and", "you" are not signatures

# The function words of English. Kept as data here rather than in the store because they
# are a fact about a language. `stats.stop_words` in config replaces the list outright;
# an empty list keeps everything.
STOP_WORDS_EN = frozenset("""
a about above after again against all also am an and any are aren't as at
be because been before being below between both but by can can't cannot
could couldn't did didn't do does doesn't doing don't down during each even
ever few for from further get gets getting got had hadn't has hasn't have
haven't having he he'd he'll he's her here here's hers herself him himself his
how how's i i'd i'll i'm i've if in into is isn't it it's its itself just
know let's like me more most mustn't my myself no nor not of off oh okay on
once only or other ought our ours ourselves out over own really right same
say said says see shan't she she'd she'll she's should shouldn't so some
something such than that that's the their theirs them themselves then there
there's these they they'd they'll they're they've thing things think this
those though through to too under until up us very want was wasn't we we'd
we'll we're we've well were weren't what what's when when's where where's
which while who who's whom why why's will with won't would wouldn't yeah yes
you you'd you'll you're you've your yours yourself yourselves gonna wanna
gotta kind kinda mean guess actually basically literally maybe probably
""".split())


def stop_words(cfg) -> frozenset:
    try:
        got = (cfg.section("stats") or {}).get("stop_words") if cfg is not None else None
    except Exception:
        got = None
    if got is None:
        return STOP_WORDS_EN
    return frozenset(str(w).lower() for w in got)


def _one_speaker(conditions: Any) -> str | None:
    """The single speaker name this condition tree selects, or None.

    The share rollup holds one partition per speaker, so it can answer only `who is X`.
    This recognises exactly that shape and refuses everything else: a refusal is only
    the correct slow scan, a wrong match would quietly answer a different question.
    """
    if not isinstance(conditions, Mapping):
        return None
    if "all" in conditions or "any" in conditions:
        return None
    if conditions.get("field") != "who" or conditions.get("op") != "is":
        return None
    value = conditions.get("value")
    if isinstance(value, str) and value.strip():
        return value
    # `is` with a list is one-of, which spans partitions unless it is a list
    # of exactly one.
    if isinstance(value, (list, tuple)) and len(value) == 1 \
            and isinstance(value[0], str) and value[0].strip():
        return value[0]
    return None


def _term_counts_fast(store, spec: Mapping[str, Any], cfg=None) -> dict[str, Any] | None:
    """`term by word` for one speaker, off the rollup, which can answer only `who is X`
    (see `_one_speaker`). `None` for every other shape, or before the rollup exists, and
    the caller takes the slow scan. A stale rollup answers; `as_of` says how old.
    """
    if spec["metric"] != "term" or spec["by"] != WORD or spec.get("split"):
        return None
    name = _one_speaker(spec.get("conditions"))
    if name is None or not hasattr(store, "frequency_counts"):
        return None
    rows = store.frequency_counts("term", name, min_count=SHARE_MIN_COUNT,
                                  min_len=SIGNATURE_MIN_LEN, limit=spec["limit"],
                                  exclude=sorted(stop_words(cfg)))
    if rows is None:
        return None
    built_at, stale = store.frequency_built_at("term")
    out = [{"key": r["key"], "label": r["key"], "n": int(r["occurrences"])}
           for r in rows]
    total = sum(x["n"] for x in out)
    return {"spec": spec, "label": describe(spec, total),
            "unit": METRICS["term"]["unit"],
            "dims": {"by": DIMENSIONS[WORD], "split": None},
            "as_of": built_at, "stale": stale, "total": total, "rows": out}


def _word_counts_shape(conditions: Any):
    """(term, who, rest) when the tree is one positive word, at most one speaker, and
    otherwise only `when`/`where` leaves: the shapes the `word_count` rollup answers
    exactly. None for anything else (negation, `any`, a second word, `reviewed`).
    """
    leaves = ([conditions] if isinstance(conditions, Mapping) and "field" in conditions else
              conditions.get("all") if isinstance(conditions, Mapping) and "all" in conditions else None)
    if not leaves or not all(isinstance(x, Mapping) and "field" in x for x in leaves):
        return None
    term = who = None
    rest = []
    for leaf in leaves:
        f, op, v = leaf.get("field"), leaf.get("op"), leaf.get("value")
        if isinstance(v, (list, tuple)):
            v = v[0] if len(v) == 1 else None
        if f == "what" and op == "is" and isinstance(v, str) and v.strip() and term is None:
            term = v
        elif f == "who" and op == "is" and isinstance(v, str) and v.strip() and who is None:
            who = v
        elif f in ("when", "where"):
            rest.append(leaf)
        else:
            return None
    if term is None:
        return None
    return term, who, rest


def _word_counts_fast(store, spec: Mapping[str, Any]) -> dict[str, Any] | None:
    """A word by year, by recording or by speaker, off the `word_count` rollup. The
    conformance suite pins the answer equal to the live query's. Not while the rollup
    has never been built, and not for `speaker` narrowed to one speaker: the live query
    then counts co-speakers of that speaker's lines too.
    """
    if spec["metric"] != "term" or spec.get("split") or spec["by"] not in (YEAR, CONTENT, SPEAKER):
        return None
    if not hasattr(store, "word_count_series"):
        return None
    shape = _word_counts_shape(spec.get("conditions"))
    if shape is None:
        return None
    term, who, rest = shape
    if who is not None and spec["by"] == SPEAKER:
        return None
    built_at, stale = store.word_counts_built_at()
    if built_at is None:
        return None
    cond = None if not rest else (rest[0] if len(rest) == 1 else {"all": rest})
    rows = store.word_count_series(term, spec["by"], who=who, conditions=cond, limit=spec["limit"])
    total = round(sum(r["n"] for r in rows), 2)
    return {"spec": spec, "label": describe(spec, total),
            "unit": METRICS["term"]["unit"],
            "dims": {"by": DIMENSIONS[spec["by"]], "split": None},
            "as_of": built_at, "stale": stale, "total": total, "rows": rows}


#: What a speaker leaderboard reads off the rollup, per metric: the modality whose
#: presence answers it and how. `speech` is the extent under the content's unit;
#: `recordings` the contents reached. `turns` is not in the rollup and stays live.
_SPEAKER_ROLLUP = {"speech": ("speech", "extent"), "recordings": ("speech", "contents")}


def _speaker_fast(store, spec: Mapping[str, Any]) -> dict[str, Any] | None:
    """`speech` or `recordings` by speaker, no condition, no split: exactly what
    `entity_stats` holds per person. Anything narrower keeps the live query; a rollup
    cannot answer an arbitrary filter. The conformance suite pins the two equal.
    """
    if spec["by"] != SPEAKER or spec.get("split") or spec.get("conditions"):
        return None
    how = _SPEAKER_ROLLUP.get(spec["metric"])
    if how is None or not hasattr(store, "entity_stats_all"):
        return None
    modality, field = how
    names = store.entity_names()
    rows = []
    for eid, presence in store.entity_stats_all().items():
        chan = (presence or {}).get(modality) or {}
        if field == "contents":
            n = float(chan.get("contents") or 0)
        else:
            n = float((chan.get("extent") or {}).get("seconds") or 0) / 3600.0
        name = names.get(eid)
        if n > 0 and name:
            rows.append({"key": name, "label": name, "n": round(n, 2)})
    rows.sort(key=lambda r: (-r["n"], r["key"]))
    rows = rows[:spec["limit"]]
    total = round(sum(r["n"] for r in rows), 2)
    return {"spec": spec, "label": describe(spec, total),
            "unit": METRICS[spec["metric"]]["unit"],
            "dims": {"by": DIMENSIONS[SPEAKER], "split": None},
            "total": total, "rows": rows}


def _share(store, spec: Mapping[str, Any],
           baseline: Mapping[str, int] | None, cfg=None) -> dict[str, Any]:
    """`share` = this slice's count of a word / the corpus's count of it.

    Two aggregates: the numerator is the ordinary `term by word` query over the
    conditions, the denominator a whole-corpus rollup the caller caches (one SQL
    statement for both is far slower). Ranked by share, so the scan has to be wide: the
    most characteristic word is rarely among the most frequent.
    """
    # The maintained rollup answers only the one shape it can honestly answer, and only
    # once built; `frequency_shares` returns None until then. A stale rollup answers,
    # since stale is the normal state; `as_of` carries how old.
    name = _one_speaker(spec.get("conditions"))
    if name is not None and hasattr(store, "frequency_shares"):
        fast = store.frequency_shares("term", name, min_count=SIGNATURE_FLOOR,
                                      min_len=SIGNATURE_MIN_LEN,
                                      limit=spec["limit"],
                                      exclude=sorted(stop_words(cfg)))
        if fast is not None:
            built_at, stale = store.frequency_built_at("term")
            out = [{"key": r["key"], "label": r["key"],
                    "n": round(r["share"], 4),
                    "said": r["said"], "of": r["of"]} for r in fast]
            return {"spec": spec, "label": describe(spec),
                    "unit": METRICS["share"]["unit"],
                    "dims": {"by": DIMENSIONS[spec["by"]], "split": None},
                    "as_of": built_at, "stale": stale,
                    "total": round(sum(x["n"] for x in out), 4), "rows": out}

    # The baseline is only the slow path's business and is expensive, so a callable is
    # resolved here and nowhere earlier.
    if callable(baseline):
        baseline = baseline()
    totals = baseline if baseline is not None else store.word_frequencies()
    rows = store.stat_series(metric="term", by=WORD,
                             conditions=spec.get("conditions"),
                             limit=SHARE_SCAN, min_count=SHARE_MIN_COUNT)
    out = []
    for r in rows:
        total = totals.get(r["key"], 0)
        # A slice count above the corpus count means the two halves disagree about the
        # corpus. Skip rather than render a share over 100%.
        if total <= 0 or r["n"] > total:
            continue
        out.append({"key": r["key"], "label": r["label"],
                    "n": round(r["n"] / total, 4),
                    "said": int(r["n"]), "of": int(total)})
    out.sort(key=lambda x: (-x["n"], -x["said"]))
    out = out[:spec["limit"]]
    return {"spec": spec, "label": describe(spec),
            "unit": METRICS["share"]["unit"],
            "dims": {"by": DIMENSIONS[spec["by"]], "split": None},
            "total": round(sum(x["n"] for x in out), 4), "rows": out}


def vocabulary() -> dict[str, Any]:
    """Everything a builder needs to draw its own controls, so a metric added here shows
    up in the form without a UI change.
    """
    return {
        # `single_fields` is per metric because `what` is single-valued only where the
        # word is the row.
        "metrics": [{"id": m, **{k: v for k, v in r.items() if k != "by"},
                     "by": list(r["by"]),
                     "single_fields": [f for f in FIELDS
                                       if single_valued(f, m)]}
                    for m, r in METRICS.items()],
        # `shapes` draws one dimension, `shapes2` draws two. Disjoint, so the builder
        # swaps the list when a second dimension is picked.
        "dimensions": [{"id": d, "label": lbl, "shapes": shapes_for(d),
                        "shapes2": shapes_for(d, True)}
                       for d, lbl in DIMENSIONS.items()],
        "fields": [{"id": f, "label": r["label"], "kind": r["kind"],
                    "ops": list(r["ops"]), "values": list(r.get("values", ()))}
                   for f, r in FIELDS.items()],
        "limits": {"depth": MAX_DEPTH, "conditions": MAX_CONDITIONS,
                   "value": MAX_VALUE, "where": MAX_WHERE,
                   "series": MAX_SERIES},
        "presets": [{"id": k, **v} for k, v in PRESETS.items()],
    }


# The original boards, in the spec language: proof the vocabulary covers them.
PRESETS: dict[str, dict[str, Any]] = {
    "talks-the-most": {"label": "Talks the most",
                       "metric": "speech", "by": SPEAKER,
                       "shape": "leaderboard"},
    "turns-up-the-most": {"label": "Turns up the most",
                          "metric": "recordings", "by": SPEAKER,
                          "shape": "leaderboard"},
    "busiest-years": {"label": "Busiest years",
                      "metric": "turns", "by": YEAR, "shape": "line"},
    "said-by-year": {"label": "A word over time",
                     "metric": "term", "by": YEAR, "shape": "line",
                     "conditions": {"field": "what", "op": "is", "value": "mayonnaise"}},
    "who-says-it": {"label": "Who says a word",
                    "metric": "term", "by": SPEAKER, "shape": "leaderboard",
                    "conditions": {"field": "what", "op": "is", "value": "mayonnaise"}},
}
