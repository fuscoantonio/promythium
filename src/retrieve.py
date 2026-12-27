"""Fuse several rankers into one answer, with no SQL in it.

Reciprocal rank fusion: each ranker contributes 1 / (k + rank) per item. Ranks
are compared, never scores, because the rankers' score scales are not
calibrated against each other. Results are then grouped by episode, which is how
the results page is drawn; facets count every fused candidate, not the page.
"""
import base64
import hashlib
from typing import Any, Callable, Hashable, Iterable, Mapping

RRF_K = 60


def rrf(rankings: Mapping[str, Iterable[Hashable]], k: int = RRF_K) -> dict[Hashable, float]:
    """item -> fused weight, from several ranked lists of item keys.

    Duplicates within one list count once, at the better rank.
    """
    out: dict[Hashable, float] = {}
    for _name, ranked in rankings.items():
        seen: set = set()
        for rank, key in enumerate(ranked, start=1):
            if key in seen:
                continue
            seen.add(key)
            out[key] = out.get(key, 0.0) + 1.0 / (k + rank)
    return out


def fuse(sources: Mapping[str, list[dict]], key: Callable[[str, dict], Hashable],
         k: int = RRF_K) -> list[dict]:
    """Ranked lists of hit dicts, per (source:method) name -> one fused list.

    `key(source_name, hit)` says when two hits are the same thing. The returned hits
    carry `weight` and `found_by`, best first; ties break on source order.
    """
    rankings = {name: [key(name, h) for h in hits] for name, hits in sources.items()}
    weight = rrf(rankings, k)
    first: dict[Hashable, dict] = {}
    found: dict[Hashable, list[str]] = {}
    for name, hits in sources.items():
        for h in hits:
            kk = key(name, h)
            found.setdefault(kk, [])
            if name not in found[kk]:
                found[kk].append(name)
            first.setdefault(kk, h)
    out = []
    for kk, h in first.items():
        out.append({**h, "weight": round(weight[kk], 6), "found_by": found[kk]})
    out.sort(key=lambda h: -h["weight"])
    return out


def group_by_episode(hits: list[dict], kind: Callable[[dict], str],
                     position: Callable[[dict], float]) -> list[dict]:
    """Fused hits -> episode groups, heaviest first, members in episode order.

    `kind(hit)` is `happened`, `speech` or `screen`; `position(hit)` is where in the
    episode it sits. A group's weight is a DECAYED sum (best whole, second half,
    third a third): a plain sum favours long episodes with many weak members.
    """
    groups: dict[str, dict] = {}
    for h in hits:
        eid = h.get("external_id")
        if not eid:
            continue
        g = groups.setdefault(eid, {
            "external_id": eid, "title": h.get("title"), "date": h.get("date"),
            "weight": 0.0, "hits": [], "lines": [], "caps": []})
        g[{"happened": "hits", "speech": "lines", "screen": "caps"}[kind(h)]].append(h)
        if not g["title"] and h.get("title"):
            g["title"] = h["title"]
        if not g["date"] and h.get("date"):
            g["date"] = h["date"]
    out = list(groups.values())
    for g in out:
        weights = sorted((float(h.get("weight") or 0.0)
                          for b in ("hits", "lines", "caps") for h in g[b]), reverse=True)
        g["weight"] = round(sum(w / i for i, w in enumerate(weights, start=1)), 6)
        for bucket in ("hits", "lines", "caps"):
            g[bucket].sort(key=position)
    out.sort(key=lambda g: (-g["weight"], g["date"] or "", g["external_id"]))
    return out


def facets(groups: list[dict], people_of: Callable[[dict], Iterable[str]]) -> dict[str, Any]:
    """Counted in EPISODES, not lines."""
    people: dict[str, set] = {}
    years: dict[str, set] = {}
    sources = {"happened": set(), "speech": set(), "screen": set()}
    for g in groups:
        eid = g["external_id"]
        if g.get("date"):
            years.setdefault(str(g["date"])[:4], set()).add(eid)
        for bucket, name in (("hits", "happened"), ("lines", "speech"), ("caps", "screen")):
            if g[bucket]:
                sources[name].add(eid)
            for h in g[bucket]:
                for p in people_of(h) or ():
                    if p:
                        people.setdefault(p, set()).add(eid)
    return {
        "people": [{"name": n, "episodes": len(s)}
                   for n, s in sorted(people.items(), key=lambda kv: (-len(kv[1]), kv[0]))],
        "years": [{"year": y, "episodes": len(s)} for y, s in sorted(years.items())],
        "sources": {n: {"episodes": len(s)} for n, s in sources.items()},
    }


def cursor_encode(question: str, offset: int) -> str:
    """An opaque page marker bound to its question; a cursor handed to a different
    question starts over.
    """
    tag = hashlib.sha256(question.encode()).hexdigest()[:8]
    return base64.urlsafe_b64encode(f"{tag}:{int(offset)}".encode()).decode().rstrip("=")


def cursor_decode(question: str, cursor: str | None) -> int:
    if not cursor:
        return 0
    try:
        pad = "=" * (-len(cursor) % 4)
        tag, off = base64.urlsafe_b64decode(cursor + pad).decode().split(":", 1)
    except Exception:
        return 0
    if tag != hashlib.sha256(question.encode()).hexdigest()[:8]:
        return 0
    return max(0, int(off))
