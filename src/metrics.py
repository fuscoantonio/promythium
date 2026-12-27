"""Prometheus exposition, rendered by hand.

No client library: the text format is a handful of rules, and the api's slim
image keeps its dependencies few.

A scrape never forces a lazy build (`VectorCache.footprint()`, never
`matrix()`, which would load gigabytes to answer a question about memory), and
nothing is computed per scrape without a TTL in front of it.
"""
import time

CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"


def _escape(value) -> str:
    """A label value, per the exposition format: backslash, quote, newline."""
    return (str(value).replace("\\", "\\\\")
            .replace('"', '\\"')
            .replace("\n", "\\n"))


def render(families) -> str:
    """`[(name, kind, help, [(labels, value)])]` -> exposition text. Labels
    are sorted so two scrapes differ only in numbers.
    """
    lines = []
    for name, kind, help_text, samples in families:
        lines.append(f"# HELP {name} {help_text}")
        lines.append(f"# TYPE {name} {kind}")
        for labels, value in samples:
            if labels:
                inner = ",".join(f'{k}="{_escape(v)}"'
                                 for k, v in sorted(labels.items()))
                lines.append(f"{name}{{{inner}}} {value}")
            else:
                lines.append(f"{name} {value}")
    return "\n".join(lines) + "\n"


def resident_bytes() -> int:
    """This process's resident set, from /proc, or 0 where that cannot be
    read."""
    try:
        with open("/proc/self/statm", "r", encoding="ascii") as fh:
            pages = int(fh.read().split()[1])
    except (OSError, IndexError, ValueError):
        return 0
    import os
    return pages * os.sysconf("SC_PAGE_SIZE")


class Cached:
    """Rendered text, held for `ttl_s`."""

    def __init__(self, ttl_s: float = 15.0):
        self.ttl_s = ttl_s
        self._at = 0.0
        self._text = ""
        self.builds = 0

    def text(self, build) -> str:
        now = time.monotonic()
        if self._text and now - self._at < self.ttl_s:
            return self._text
        self._text = render(build())
        self._at = now
        self.builds += 1
        return self._text
