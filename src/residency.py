"""How many bytes of vector matrix this process may hold, and which one goes.

The text and keyframe caches each bound themselves, but they stack with each
other across every workspace the process has resolved, and nothing else can
give a byte back.

The ceiling must stay above the working set: below it, `/scenes` and `/search`
alternating would evict each other on every turn, trading a memory cliff for a
latency cliff. Every eviction is logged so thrashing is visible.
"""
from __future__ import annotations

import itertools
import threading

# Bytes of matrix this process may hold across every cache and workspace.
# Deployment-specific, so configurable (see the RUNBOOK).
DEFAULT_CEILING_BYTES = 6 * 1024**3


class Budget:
    """A byte ceiling over named matrices, evicting the least recently used.

    One instance per process; thread-safe, because the warmer builds matrices on a
    background thread while requests read them. Holds only each matrix's size and
    a `drop` callback, never the array: holding it here would keep it alive.
    """

    def __init__(self, ceiling_bytes: int = DEFAULT_CEILING_BYTES, log=None):
        self.ceiling = int(ceiling_bytes)
        self._log = log
        self._lock = threading.Lock()
        # key -> (nbytes, drop, tick). An explicit tick, because `touch` has to
        # reorder and re-inserting into an ordered dict to reorder loses the entry
        # for a moment.
        self._held: dict[str, tuple[int, object, int]] = {}
        self._clock = itertools.count()
        # Monotonic and exported: only a count tells one eviction from a deployment
        # rebuilding a multi-GB matrix per request.
        self.evictions = 0

    def hold(self, key: str, nbytes: int, drop) -> list[str]:
        """Register or refresh `key` at `nbytes`. -> the keys evicted for it.

        The entry just held is never evicted for itself, even alone over the ceiling:
        dropping it would answer the request that asked for it with nothing. That
        case is logged and kept.
        """
        with self._lock:
            self._held[key] = (int(nbytes), drop, next(self._clock))
            return self._evict_to_fit(protect=key)

    def touch(self, key: str) -> None:
        """Mark `key` as used now, so a cache HIT counts as recency; otherwise the
        matrix answering every request would be the oldest and first to go."""
        with self._lock:
            entry = self._held.get(key)
            if entry is not None:
                self._held[key] = (entry[0], entry[1], next(self._clock))

    def release(self, key: str) -> None:
        with self._lock:
            self._held.pop(key, None)

    def total(self) -> int:
        with self._lock:
            return sum(n for n, _, _ in self._held.values())

    def state(self) -> dict:
        with self._lock:
            return {
                "ceiling": self.ceiling,
                "held": sum(n for n, _, _ in self._held.values()),
                "evictions": self.evictions,
                "matrices": {k: n for k, (n, _, _) in sorted(
                    self._held.items(), key=lambda kv: -kv[1][0])},
            }

    def _evict_to_fit(self, protect: str) -> list[str]:
        """Caller holds the lock."""
        evicted: list[str] = []
        while True:
            total = sum(n for n, _, _ in self._held.values())
            if total <= self.ceiling:
                break
            victims = [(tick, k) for k, (_, _, tick) in self._held.items()
                       if k != protect]
            if not victims:
                self._say(f"matrix {protect} is {total} bytes on its own, over "
                          f"the {self.ceiling} ceiling, kept because "
                          f"dropping it answers the request with nothing")
                break
            _tick, key = min(victims)
            nbytes, drop, _ = self._held.pop(key)
            evicted.append(key)
            self.evictions += 1
            self._say(f"evicting matrix {key} ({nbytes} bytes) to hold "
                      f"{protect}: {total} held against a {self.ceiling} "
                      f"ceiling")
            try:
                drop()
            except Exception as exc:  # a cache that cannot let go is a bug,
                self._say(f"matrix {key} refused to drop: {exc!r}")
                # but not a reason to fail the request that triggered it.
        return evicted

    def _say(self, msg: str) -> None:
        if self._log is not None:
            self._log(msg)
