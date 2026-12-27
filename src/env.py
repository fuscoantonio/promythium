"""Load .env into os.environ without requiring the shell to source it, so a
fresh terminal cannot silently lose a token. Existing variables win.
"""
import os
from pathlib import Path

_PATH = Path(__file__).resolve().parent.parent / ".env"


def load(path: str | Path | None = None) -> None:
    p = Path(path) if path else _PATH
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("export "):
            line = line[7:]
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        os.environ.setdefault(key.strip(), val.strip().strip('"').strip("'"))


def access_headers() -> tuple[str, str]:
    """The two headers an access gate in front of a service reads its token
    from, as `PROMYTHIUM_ACCESS_HEADERS=<id header>,<secret header>`; empty
    where nothing gates. Whichever gate a deployment has, it names it."""
    names = [n.strip() for n in os.environ.get("PROMYTHIUM_ACCESS_HEADERS", "").split(",")]
    return (names[0], names[1]) if len(names) == 2 and all(names) else ("", "")
