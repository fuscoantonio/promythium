"""Which capabilities any engine has offered lately, and how lately.

A fact about who is connected now, not history: a restart starts from "nobody
has said anything yet". An empty registry means unknown, never "no".
"""
from __future__ import annotations

import threading
import time

#: How long an engine's advertisement is believed after its last claim (the
#: agent polls every 10s).
TTL_S = 60.0


class Fleet:
    """Per engine name: what it last advertised, and when. Thread-safe: claims
    arrive on the request threadpool while a page reads from another.
    """

    def __init__(self, ttl_s: float = TTL_S, clock=time.monotonic):
        self._ttl_s = ttl_s
        self._clock = clock
        self._lock = threading.Lock()
        self._seen: dict[str, tuple[float, frozenset[str]]] = {}

    def advertised(self, engine: str, capabilities) -> None:
        name = (engine or "").strip() or "unnamed"
        with self._lock:
            self._seen[name] = (self._clock(), frozenset(capabilities or ()))

    def capabilities(self) -> frozenset[str]:
        """The union of what every engine seen inside the TTL can do: work is
        claimable if any engine can take it.
        """
        return frozenset().union(*(caps for _t, caps in self._live())) \
            if self._seen else frozenset()

    def engines(self) -> list[dict]:
        with self._lock:
            now = self._clock()
            return sorted(
                ({"engine": name,
                  "capabilities": sorted(caps),
                  "seconds_ago": round(now - at, 1)}
                 for name, (at, caps) in self._seen.items()
                 if now - at <= self._ttl_s),
                key=lambda e: e["engine"])

    def knows_anyone(self) -> bool:
        """Whether any engine has asked inside the TTL. An empty union means
        "nobody has said anything", not "nothing can be done", so callers must
        check this before treating `capabilities()` as a refusal.
        """
        return bool(self._live())

    def _live(self) -> list[tuple[float, frozenset[str]]]:
        with self._lock:
            now = self._clock()
            return [(at, caps) for at, caps in self._seen.values()
                    if now - at <= self._ttl_s]


#: This process's fleet. Only speaks for claims that arrived here; pages use
#: `fleet` below.
seen = Fleet()


class Shared:
    """The same questions, answered from the store so any process can ask:
    agents claim against one process and the console is served by another.

    The age is computed by the database, so drifting host clocks cannot
    disagree about what counts as recent. Degrades to the in-memory fleet where
    a store predates the table.
    """

    def __init__(self, ttl_s: float = TTL_S):
        self._ttl_s = ttl_s

    def advertised(self, store, engine: str, capabilities) -> None:
        name = (engine or "").strip() or "unnamed"
        seen.advertised(name, capabilities)
        if hasattr(store, "engine_advertised"):
            store.engine_advertised(name, capabilities)

    def engines(self, store) -> list[dict]:
        if not hasattr(store, "engines_seen"):
            return seen.engines()
        return sorted(store.engines_seen(self._ttl_s),
                      key=lambda e: e["engine"])

    def capabilities(self, store) -> frozenset[str]:
        """The union of what every engine seen inside the TTL can do: work is
        claimable if any engine can take it."""
        rows = self.engines(store)
        return frozenset().union(*(frozenset(e["capabilities"]) for e in rows)) \
            if rows else frozenset()

    def knows_anyone(self, store) -> bool:
        """Whether any engine has asked inside the TTL. The guard every caller
        needs before reading `capabilities()` as a refusal."""
        return bool(self.engines(store))


#: What a page should ask. `seen` stays for the claim path's own fast answer.
fleet = Shared()
