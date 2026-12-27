"""Which entities a line of speech names. Pure: no store, no SQL.

The `entity_mention` rollup must equal what `phrase_mentions(name)` returns
for each name: the same longest-word substring prefilter, then the same
whole-word regex (`span.whole_word_regex`). A rollup that answered differently
from the live query would be a second opinion, not a cache.
"""
import re
from typing import Iterable, Iterator

from . import span as span_mod


class Matcher:
    def __init__(self, entities: Iterable[tuple[int, str]]):
        by_token: dict[str, list[tuple[int, "re.Pattern[str]"]]] = {}
        for eid, name in entities:
            name = " ".join((name or "").split())
            if not re.search(r"\w", name):
                continue   # a name with no word in it has no whole-word match either
            token = span_mod.prefilter_token(name).lower()
            rx = re.compile(span_mod.whole_word_regex(name, "python"), re.IGNORECASE)
            by_token.setdefault(token, []).append((int(eid), rx))
        self._by_token = by_token
        # Longest first: the alternation takes the first that fits, so a shorter word
        # that prefixes a longer one ("dan", "danny") must not hide it.
        words = sorted(by_token, key=len, reverse=True)
        self._scan = re.compile("|".join(re.escape(w) for w in words)) if words else None

    def names(self, text: str | None) -> list[int]:
        if not text or self._scan is None:
            return []
        low = text.lower()
        hit: list[int] = []
        seen: set[str] = set()
        for m in self._scan.finditer(low):
            token = m.group(0)
            if token in seen:
                continue
            seen.add(token)
            for eid, rx in self._by_token[token]:
                if rx.search(text) and eid not in hit:
                    hit.append(eid)
        return hit


def mentions(matcher: Matcher, lines: Iterable[tuple]) -> Iterator[tuple]:
    """(observation_id, ...) lines -> (entity_id, observation_id, ...). The text
    is the line's LAST field."""
    for line in lines:
        for eid in matcher.names(line[-1]):
            yield (eid, *line)
