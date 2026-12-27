"""One line per event, prose or JSON (`PROMYTHIUM_LOG_FORMAT=json`).

The application labels its own lines so the log shipper needs no Docker socket
mounted: the socket exposes every container's environment, secrets included.
"""
import contextvars
import json
import os
import sys
from datetime import datetime, timezone

FORMAT_ENV = "PROMYTHIUM_LOG_FORMAT"

# The id of the request being served on this task, if any. A ContextVar so code
# between the edge and the query carries it without knowing about it.
request_id: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "request_id", default=None)


def wants_json(environ=None) -> bool:
    env = os.environ if environ is None else environ
    return env.get(FORMAT_ENV, "").strip().lower() == "json"


def line(msg: str, level: str = "info", when=None, **fields) -> str:
    """One JSON object, no trailing newline; time, level and message first."""
    stamp = (datetime.now(timezone.utc) if when is None else when)
    out = {"ts": stamp.isoformat(timespec="milliseconds"),
           "level": level, "msg": msg}
    rid = fields.pop("request_id", None) or request_id.get()
    if rid:
        out["request_id"] = rid
    out.update({k: v for k, v in fields.items() if v is not None})
    return json.dumps(out, default=str)


LEVEL_ENV = "PROMYTHIUM_LOG_LEVEL"
_ORDER = {"debug": 10, "info": 20, "notice": 25, "warning": 30, "warn": 30,
          "error": 40, "fatal": 50, "critical": 50}


def threshold(environ=None) -> int:
    """The least level `emit` writes; `info` unless set."""
    env = os.environ if environ is None else environ
    return _ORDER.get(env.get(LEVEL_ENV, "").strip().lower(), _ORDER["info"])


def emit(msg: str, level: str = "info", stream=None, **fields) -> None:
    """A single write, because two writes from two threads interleave."""
    if _ORDER.get(level, _ORDER["info"]) < threshold():
        return
    out = stream or sys.stdout
    if wants_json():
        out.write(line(msg, level=level, **fields) + "\n")
    else:
        out.write(f"{msg}\n")
    out.flush()


def logger(**bound):
    """A `print`-shaped callable carrying `bound` fields.

    Single argument on purpose: stages call `ctx.log("...")` and the default is
    the builtin `print`. Severity goes through `log.error` / `log.warning`.
    """
    def log(msg: str) -> None:
        emit(str(msg), **bound)

    def error(msg: str) -> None:
        emit(str(msg), level="error", **bound)

    def warning(msg: str) -> None:
        emit(str(msg), level="warning", **bound)

    log.bound = dict(bound)
    # Attributes rather than extra arguments: a caller holding a plain `print`
    # falls back with getattr.
    log.error = error
    log.warning = warning
    return log


def child(parent, **extra):
    """`parent` with more fields bound. A plain callable is returned unchanged."""
    bound = getattr(parent, "bound", None)
    if bound is None:
        return parent
    return logger(**{**bound, **extra})
