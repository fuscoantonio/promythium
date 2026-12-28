"""The operator console, served by the service at /console, like an admin
console built into its server. Absent when the console was never built (a
source checkout), or turned off with `service.console_dir: null` on an
instance the public reaches: then /console is a 404 and nothing else changes."""
from __future__ import annotations

import mimetypes
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, RedirectResponse

router = APIRouter()

#: The page reads only its own origin (the api, its own assets), images from
#: wherever the deployment serves them, and its fonts. `blob:` is a picture it
#: fetched with the token.
HEADERS = {
    "Content-Security-Policy": (
        "default-src 'self'; img-src 'self' data: blob: https:; media-src 'self' https:; "
        "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
        "font-src https://fonts.gstatic.com; frame-ancestors 'none'; base-uri 'none'; "
        "object-src 'none'; form-action 'self'"),
    "X-Frame-Options": "DENY",
    "X-Robots-Tag": "noindex, nofollow",
    "Referrer-Policy": "no-referrer",
}


def root(cfg) -> Path | None:
    where = cfg.section("service").get("console_dir", "console/dist")
    return Path(str(where)) if where else None


def _file(base: Path | None, rel: str) -> Path:
    if base is None:
        raise HTTPException(404, "Not Found")
    want = (base / rel).resolve()
    if not want.is_relative_to(base.resolve()) or not want.is_file():
        raise HTTPException(404, "Not Found")
    return want


def _serve(rel: str) -> FileResponse:
    from .serving import state
    path = _file(root(state["cfg"]), rel)
    kind = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    return FileResponse(path, media_type=kind, headers=HEADERS)


@router.get("/console", include_in_schema=False)
def console_bare() -> RedirectResponse:
    return RedirectResponse("/console/", status_code=308)


@router.get("/console/", include_in_schema=False)
def console_page() -> FileResponse:
    return _serve("index.html")


@router.get("/console/{rel:path}", include_in_schema=False)
def console_asset(rel: str) -> FileResponse:
    return _serve(rel)
