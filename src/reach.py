"""Whether THIS node can currently fetch, measured from the work it does.

Reach depends on the node's address, not just credentials, and a fixed startup
probe cannot represent a corpus (a short public video can be served while every
real item is refused). So a node advertises optimistically, demotes itself on
repeated refusals, and advertises again after a cooldown. Held in memory on
purpose: a restart on a different address must not inherit a verdict.
"""
import threading
import time

# Not 1: one refusal can be a burst rate limit, and demoting on it would flap.
DEMOTE_AFTER = 3

COOLDOWN_S = 900.0


class Reach:
    """Per-source: are we being refused, and since when. One per process;
    thread-safe because polling and fetching may be different threads."""

    def __init__(self, demote_after: int = DEMOTE_AFTER,
                 cooldown_s: float = COOLDOWN_S, clock=time.monotonic):
        self._demote_after = demote_after
        self._cooldown_s = cooldown_s
        self._clock = clock
        self._lock = threading.Lock()
        self._strikes: dict[str, int] = {}
        self._until: dict[str, float] = {}
        self._why: dict[str, str] = {}

    def refused(self, source: str, reason: str) -> bool:
        """Record a failure that means the HOST is being refused. Returns
        whether that demoted the source just now."""
        with self._lock:
            n = self._strikes.get(source, 0) + 1
            self._strikes[source] = n
            # Head, not tail: the error's meaning is at the front, and the
            # marker `is_refusal` looks for must survive the cut.
            self._why[source] = " ".join((reason or "").split())[:300]
            if n >= self._demote_after and source not in self._until:
                self._until[source] = self._clock() + self._cooldown_s
                return True
            return False

    def worked(self, source: str) -> None:
        """A fetch succeeded: clears the strikes and any live demotion."""
        with self._lock:
            self._strikes.pop(source, None)
            self._until.pop(source, None)
            self._why.pop(source, None)

    def usable(self, source: str) -> bool:
        """Whether to advertise this source right now. The cooldown is cleared
        here rather than on a timer, since nothing runs while a node is idle."""
        with self._lock:
            until = self._until.get(source)
            if until is None:
                return True
            if self._clock() >= until:
                self._until.pop(source, None)
                self._strikes.pop(source, None)
                return True
            return False

    def state(self) -> dict[str, dict]:
        with self._lock:
            now = self._clock()
            return {
                src: {"strikes": self._strikes.get(src, 0),
                      "usable": src not in self._until or now >= self._until[src],
                      "retry_in_s": max(0, int(self._until[src] - now))
                      if src in self._until else 0,
                      "reason": self._why.get(src, "")}
                for src in set(self._strikes) | set(self._until)
            }
