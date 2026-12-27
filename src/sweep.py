"""Find data that stopped being needed and was never evicted.

Eviction happens at the moment a stage finishes; this sweep catches whatever
that moment missed (a crash, a recreated container). The rules are PURE: they
take listings and rows and return findings. The command line at the end
(`python -m src.sweep`) does the I/O and deletes only when told to. Anything the sweep cannot explain
is reported and kept: an object with no row is also what a half-finished
migration looks like.
"""
from dataclasses import dataclass
from pathlib import Path

from .compaction import VIDEO


@dataclass(frozen=True)
class Finding:
    where: str        # bucket | disk | docker
    name: str         # key, path or image ref
    bytes: int
    why: str
    safe: bool        # can this be deleted without a human looking first?


def human(n: int) -> str:
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(n) < 1024 or unit == "TiB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024.0
    return f"{n} B"


def bucket_findings(objects: dict[str, int], media_keys: set[str],
                    referenced: set[str]) -> list[Finding]:
    """Objects under the media prefix that no longer earn their storage.

    `media_keys` is what rows point at now; `referenced` is every key any row
    has ever named. A superseded video is safe to delete; an object no row
    names may be an interrupted upload, so it is never marked safe.
    """
    out = []
    for key, size in sorted(objects.items()):
        if key in media_keys:
            continue
        is_video = Path(key).suffix.lower() in VIDEO
        if key in referenced and is_video:
            out.append(Finding("bucket", key, size,
                               "video the row no longer points at", True))
        elif key not in referenced:
            out.append(Finding("bucket", key, size,
                               "no row names this object", False))
    return out


def disk_findings(entries: list[tuple[str, int, float]], live_paths: set[str],
                  now: float, max_age_s: float) -> list[Finding]:
    """Local files that no row names and that nothing has touched recently.

    `entries` is (path, bytes, mtime). The age matters: a running job's
    scratch directory has no row pointing at it either.
    """
    out = []
    for path, size, mtime in sorted(entries):
        if path in live_paths:
            continue
        age = now - mtime
        if age < max_age_s:
            continue
        out.append(Finding("disk", path, size,
                           f"no row names it and untouched for {age / 3600:.0f}h",
                           True))
    return out


def docker_findings(images: list[dict], in_use: set[str]) -> list[Finding]:
    """Superseded `sha-` image tags.

    `in_use` must come from the deployment, never guessed: a container's tag
    is not always what `latest` points at. Untagged images are NOT swept: they
    are index children or layer parents, and deleting them breaks pulls.
    """
    out = []
    for img in images:
        ref = img.get("ref") or ""
        if not ref or ref in in_use:
            continue
        if ":" not in ref or ref.endswith(":latest") or "<none>" in ref:
            continue
        if "sha-" not in ref.rsplit(":", 1)[1]:
            continue
        out.append(Finding("docker", ref, int(img.get("bytes") or 0),
                           "a superseded sha- tag no container names", True))
    return out


def report(findings: list[Finding]) -> str:
    if not findings:
        return "sweep: nothing stale"
    lines, total = [], 0
    for where in ("bucket", "disk", "docker"):
        here = [f for f in findings if f.where == where]
        if not here:
            continue
        n = sum(f.bytes for f in here)
        total += n
        lines.append(f"{where}: {len(here)} item(s), {human(n)}")
        for f in here[:10]:
            mark = "" if f.safe else "  [needs a human]"
            lines.append(f"  {f.name}  {human(f.bytes)}  -- {f.why}{mark}")
        if len(here) > 10:
            lines.append(f"  ... and {len(here) - 10} more")
    held = [f for f in findings if not f.safe]
    lines.append(f"total {human(total)}; {len(findings) - len(held)} reclaimable, "
                 f"{len(held)} held back for review")
    return "\n".join(lines)


# The command line, run inside the service's container:
#     python -m src.sweep --workspace NAME            report, touch nothing
#     python -m src.sweep --workspace NAME --reclaim  delete what is marked safe
# Imports are local so the rules above stay importable without the store.

#: A local file younger than this is in use, not abandoned: an engine job's
#: scratch has no row naming it either.
DEFAULT_MAX_AGE_H = 24.0


def docker_images() -> list[dict]:
    """Every local image as {ref, bytes}; empty without docker."""
    import subprocess
    try:
        out = subprocess.run(
            ["docker", "image", "ls", "--format",
             "{{.Repository}}:{{.Tag}}\t{{.Size}}"],
            check=True, capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    mult = {"B": 1, "kB": 10**3, "KB": 10**3, "MB": 10**6, "GB": 10**9, "TB": 10**12}
    images = []
    for line in out.splitlines():
        ref, _, size = line.partition("\t")
        size = size.strip()
        unit = size.lstrip("0123456789.") or "B"
        try:
            n = int(float(size[:len(size) - len(unit)] or 0) * mult.get(unit, 1))
        except ValueError:
            n = 0
        images.append({"ref": ref.strip(), "bytes": n})
    return images


def docker_in_use() -> set[str]:
    """The images containers name, read from docker: a container's tag is not
    always what `latest` points at now."""
    import subprocess
    try:
        out = subprocess.run(["docker", "ps", "-a", "--format", "{{.Image}}"],
                             check=True, capture_output=True, text=True,
                             timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return set()
    return {line.strip() for line in out.splitlines() if line.strip()}


def bucket_scan(store, workspace: str) -> list[Finding]:
    from . import storage
    keys = storage.sized_keys(f"audio/{workspace}/",
                              from_bucket=storage.private_bucket())
    current = set()
    for content_id in store.all_content_ids():
        c = store.get_content(content_id)
        if c is not None and c.media_key:
            current.add(c.media_key)
    return bucket_findings(keys, current, current)


def disk_scan(roots, live: set[str], max_age_s: float) -> list[Finding]:
    import time
    entries = []
    for root in roots:
        if not root.exists():
            continue
        for p in root.rglob("*"):
            if not p.is_file():
                continue
            try:
                st = p.stat()
            except OSError:
                continue
            entries.append((str(p), st.st_size, st.st_mtime))
    return disk_findings(entries, live, time.time(), max_age_s)


def main() -> int:
    import argparse
    import json
    import subprocess
    from pathlib import Path
    from . import config as config_mod, storage
    from .serving import open_store

    ap = argparse.ArgumentParser(description="Report data no longer needed; delete what is safe with --reclaim.")
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--reclaim", action="store_true",
                    help="delete the findings marked safe (default: report only)")
    ap.add_argument("--only", choices=["bucket", "disk", "docker"], action="append")
    ap.add_argument("--max-age-h", type=float, default=DEFAULT_MAX_AGE_H)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    want = set(args.only or ["bucket", "disk", "docker"])
    cfg = config_mod.load(args.config)
    opened = open_store(cfg, args.workspace)
    store = opened[0] if isinstance(opened, tuple) else opened

    findings: list[Finding] = []
    if "bucket" in want:
        findings += bucket_scan(store, args.workspace)
    if "disk" in want:
        scratch = cfg.section("engine").get("scratch", "scratch")
        live = set()
        for content_id in store.all_content_ids():
            c = store.get_content(content_id)
            if c is not None and c.media_path:
                live.add(c.media_path)
        findings += disk_scan([Path(scratch)], live, args.max_age_h * 3600)
    if "docker" in want:
        findings += docker_findings(docker_images(), docker_in_use())

    if args.json:
        print(json.dumps([f.__dict__ for f in findings], indent=1))
    else:
        print(report(findings))

    if not args.reclaim:
        return 0

    freed, kept = 0, 0
    for f in findings:
        if not f.safe:
            kept += 1
            continue
        try:
            if f.where == "bucket":
                storage.delete_object(f.name, from_bucket=storage.private_bucket())
            elif f.where == "disk":
                Path(f.name).unlink(missing_ok=True)
            elif f.where == "docker":
                subprocess.run(["docker", "rmi", f.name], check=False,
                               capture_output=True, timeout=60)
        except Exception as exc:                      # noqa: BLE001
            print(f"  could not remove {f.name}: {exc}")
            continue
        freed += f.bytes
    print(f"reclaimed {human(freed)}; {kept} held back for review")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
