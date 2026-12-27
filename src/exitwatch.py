"""Log why the process ended.

A clean exit that skips uvicorn's shutdown path is one of three things, each
logged here: an `os._exit` call (wrapped to name the caller and every thread),
normal interpreter finalisation (an `atexit` handler writes every thread's
stack), or a fatal signal (`faulthandler` dumps to stderr). An exit that writes
none of these came from a native library calling C `exit()`, which no Python
hook can see.
"""
import atexit
import faulthandler
import os
import sys
import threading
import traceback

from . import logs


def stacks() -> str:
    names = {t.ident: t.name for t in threading.enumerate()}
    out = []
    for ident, frame in sys._current_frames().items():
        out.append(f"--- thread {names.get(ident, ident)}")
        out.extend(line.rstrip() for line in traceback.format_stack(frame))
    return "\n".join(out)


def install(emit=logs.emit, osmod=os, register=atexit.register,
            fault_stream=sys.stderr) -> None:
    """The parameters let a test watch the hooks without wrapping the real
    `os._exit` of the process running the tests."""
    if fault_stream is not None:
        faulthandler.enable(file=fault_stream, all_threads=True)

    real_exit = osmod._exit

    def _exit(code=0):
        caller = "".join(traceback.format_stack(sys._getframe(1), limit=12))
        emit("process ending through os._exit", level="error", code=code,
             caller=caller, threads=stacks())
        real_exit(code)

    osmod._exit = _exit
    register(lambda: emit("process ending: the interpreter is finalising",
                          level="warning", threads=stacks()))
