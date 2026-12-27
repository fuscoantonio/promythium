"""The work agent: host-side code deployed beside an engine.

It claims work from the host's dispatch surface, drives the LOCAL engine
through `POST /api/extract` like any other caller, and posts the plain-data
results back. Everything the host's world means (run ids, workspaces,
capability-to-section mappings, artifact directories) lives here, on the host's
side of the engine boundary.

    python -m src.agent

The agent and the engine share a filesystem: pulled media reaches the engine
by path, and the keyframes and crops a job leaves in its scratch are moved into
the directories the artifact service serves.

One puller per slot the engine admits to (`slots`): a second job in flight
fills the engine lanes the first leaves idle. How many is the engine's answer,
never this module's guess.
"""
import http.client
import json
import os
import shutil
import socket
import concurrent.futures
import contextlib
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from . import config as config_mod
from . import env
from . import media
from . import storage
from .adapters.sources import build as build_sources
from .adapters.youtube_source import is_refusal
from .models import SourceItem
from .reach import Reach
from promythium_engine import client as engine_client
from promythium_engine.client import EngineClient, EngineError

# wire word -> the engine config section its request params override
SECTION_OF = {
    "transcription": "transcription", "diarization": "diarization",
    "keyframes": "keyframes", "faces": "face_tracking",
    "face_vectors": "face_embedding", "frame_vectors": "visual",
    "ocr": "ocr", "text_vectors": "text", "analysis": "analysis",
    "readings": "analysis", "section_vectors": "text",
    "section_activities": "analysis", "content_summaries": "analysis",
    "trait_findings": "analysis",
    "document_text": "documents", "pages": "documents",
}

# wire word -> the bundle field the engine writes for it
FIELD_OF = {
    "transcription": "transcription", "diarization": "diarization",
    "keyframes": "keyframes", "faces": "face_tracking",
    "face_vectors": "face_vectors", "frame_vectors": "frame_vectors",
    "ocr": "ocr", "document_text": "document_text", "pages": "pages",
}

# results post in dependency order, so the host persists faces before the
# face vectors that pair onto them, and a document's pages before its text, which
# makes its traits ready (#47)
POST_ORDER = ("transcription", "diarization", "keyframes", "faces",
              "face_vectors", "frame_vectors", "ocr", "analysis",
              "pages", "document_text", "readings", "section_activities", "content_summaries",
              "text_vectors", "section_vectors")


class Agent:
    def __init__(self, *, host_url: str, engine: EngineClient, cfg,
                 token: str = "", name: str = "", poll_s: float = 10.0,
                 media_dir: str = "scratch/pull",
                 access_id: str = "", access_secret: str = "",
                 only: tuple[str, ...] | str = (), log=print,
                 fetch: bool = False, sweep_after_s: float = 3600.0,
                 artifact_keep_s: float = 86_400.0):
        self.host = host_url.rstrip("/")
        self.engine = engine
        self.cfg = cfg
        self.token = token
        self.name = name or socket.gethostname()
        self.poll_s = float(poll_s)
        self.media_dir = Path(media_dir)
        if bool(access_id) != bool(access_secret):
            raise ValueError("both of access_id/access_secret, or neither")
        self.access_headers = env.access_headers()
        if access_id and not all(self.access_headers):
            raise ValueError("an access id needs PROMYTHIUM_ACCESS_HEADERS: the two "
                             "headers the gate in front of the host reads it from")
        self.access = (access_id, access_secret)
        # What this node is WILLING to run, not what its engine CAN run. Empty means
        # everything the engine offers. Turning a model on must not, by itself, aim an
        # unbounded batch at a paid endpoint.
        if isinstance(only, str):
            only = tuple(p.strip() for p in only.split(",") if p.strip())
        # an allow-list written before #49 names the capabilities' old names
        from .scheduler import canonical
        self.only = tuple(dict.fromkeys(canonical(c) for c in only))
        self.log = log
        self._stop = threading.Event()
        # Built here rather than asked of the host: only this node knows what its
        # address can reach.
        self._sources = build_sources(cfg)
        self.reach = Reach()
        # Whether this node OFFERS to fetch at all. Off by default: fetching is a
        # decision about this address and its bandwidth.
        self.fetch_enabled = bool(fetch)
        # the engine's slot count as a bound on compute; set by `run`
        self._compute: threading.BoundedSemaphore | None = None
        # How much network work may run beside the compute, and how uploads and
        # hand-backs are shaped. `extra_pullers` is sized from the phases of recent
        # jobs unless a number is given.
        tuning = dict(cfg.section("agent") or {}) if cfg is not None and hasattr(cfg, "section") else {}
        self.tuning = {
            "extra_pullers": tuning.get("extra_pullers", "auto"),
            "max_extra_pullers": int(tuning.get("max_extra_pullers", 3)),
            "phases_window": int(tuning.get("phases_window", 10)),
            "upload_workers": int(tuning.get("upload_workers", UPLOAD_WORKERS)),
            "artifacts_per_call": int(tuning.get("artifacts_per_call", ARTIFACTS_PER_CALL)),
            "vectors_per_part": int(tuning.get("vectors_per_part", VECTORS_PER_PART)),
        }
        self._phases: list[tuple[float, float]] = []     # (network_s, compute_s) per media job
        self._slots = 1
        self._in_flight = 0
        self._flight_lock = threading.Lock()
        self._extra_said: int | None = None
        # Media paths of jobs in flight, so the sweep never removes what a running
        # job is reading. In memory on purpose: after a restart nothing is in flight.
        self._active: set[Path] = set()
        self._active_lock = threading.Lock()
        self.sweep_after_s = float(sweep_after_s)
        # A DAY for uploaded images, against an hour for recordings: a failed upload
        # leaves them behind too, and the repair tool reads exactly those.
        self.artifact_keep_s = float(artifact_keep_s)
        self._last_sweep = 0.0

    def stop(self):
        self._stop.set()

    def _headers(self) -> dict:
        headers = {"User-Agent": f"promythium-agent/{engine_client.VERSION}"}
        if self.token:
            headers["X-Dispatch-Token"] = self.token
        if self.access[0]:
            headers[self.access_headers[0]] = self.access[0]
            headers[self.access_headers[1]] = self.access[1]
        return headers

    def _call(self, method: str, path: str, payload=None, retries: int = 3):
        headers = self._headers()
        body = None
        if payload is not None:
            body = json.dumps(payload).encode()
            headers["Content-Type"] = "application/json"
        last: Exception | None = None
        for attempt in range(retries):
            req = urllib.request.Request(f"{self.host}{path}", data=body,
                                         headers=headers, method=method)
            try:
                # the URL is the operator's PROMYTHIUM_DISPATCH_URL plus a path built from
                # tokens the host itself issued
                # nosemgrep: python.lang.security.audit.dynamic-urllib-use-detected.dynamic-urllib-use-detected
                with urllib.request.urlopen(req, timeout=600) as resp:
                    if resp.status == 204:
                        return None
                    return json.loads(resp.read() or b"null")
            except urllib.error.HTTPError:
                raise                      # 4xx/5xx is an answer, not an outage
            except (urllib.error.URLError, OSError,
                    http.client.HTTPException) as exc:
                # a connection closed after the request went out arrives as a bare
                # RemoteDisconnected, not a URLError, and must retry too
                last = exc
                time.sleep(min(30, 2 ** attempt))
        raise last

    def _download(self, path: str, dest: Path) -> None:
        req = urllib.request.Request(f"{self.host}{path}",
                                     headers=self._headers())
        dest.parent.mkdir(parents=True, exist_ok=True)
        # nosemgrep: python.lang.security.audit.dynamic-urllib-use-detected.dynamic-urllib-use-detected
        with urllib.request.urlopen(req, timeout=600) as resp, \
                open(dest, "wb") as out:
            shutil.copyfileobj(resp, out, length=1 << 20)
            expected = resp.headers.get("Content-Length")
        # Checked against the server's Content-Length: a cut connection would hand
        # the engine a truncated recording.
        got = dest.stat().st_size
        if expected is not None and got != int(expected):
            dest.unlink(missing_ok=True)
            raise ShortDownload(f"{path}: {got:,} of {expected} bytes arrived")

    def sources(self) -> list[str]:
        """Which sources this node can reach RIGHT NOW.

        Recomputed every claim, unlike engine capabilities: reach is a property of the
        address, changes without the process changing, and costs a dict lookup. Empty
        is the honest answer from a refused address, which still does extraction.
        """
        if not self.fetch_enabled:
            return []
        return [getattr(s, "name", "") for s in self._sources
                if self.reach.usable(getattr(s, "name", ""))]

    def _hold(self, path: Path) -> None:
        with self._active_lock:
            self._active.add(path.resolve())

    def _release(self, path: Path) -> None:
        with self._active_lock:
            self._active.discard(path.resolve())

    def _is_active(self, path: Path) -> bool:
        p = path.resolve()
        with self._active_lock:
            return any(p == a or a.is_relative_to(p) or p.is_relative_to(a) for a in self._active)

    def _sweep_artifacts(self, now: float) -> int:
        """Uploaded frames and crops a crash left behind. `root/<workspace>/<content>`
        is the unit, matching what `_place_artifacts` creates: never the root itself,
        and never a stray file beside it."""
        removed = 0
        for root in self.artifact_roots():
            if not root.is_dir():
                continue
            for ws_dir in list(root.iterdir()):
                if not ws_dir.is_dir():
                    continue
                for entry in list(ws_dir.iterdir()):
                    if not entry.is_dir():
                        continue
                    try:
                        age = now - entry.stat().st_mtime
                    except OSError:
                        continue
                    if age < self.artifact_keep_s or self._is_active(entry):
                        continue
                    try:
                        shutil.rmtree(entry)
                        removed += 1
                    except OSError as exc:   # noqa: PERF203 -- one bad entry must not stop the sweep
                        self.log(f"[agent] could not evict {entry.name}: {exc}")
        if removed:
            self.log(f"[agent] swept {removed:,} artifact director"
                     f"{'y' if removed == 1 else 'ies'} a crash left behind")
        return removed

    def artifact_roots(self) -> list[Path]:
        """Where staged frames and crops land, read the same way `_place_artifacts`
        reads them, so the sweeper cannot point somewhere the writer does not."""
        out = []
        for section, key, default in (("frames", "dir", "data/frames"),
                                      ("detect_faces", "crops_dir", "data/crops"),
                                      ("pages", "dir", "data/pages")):
            try:
                got = (self.cfg.section(section) or {}).get(key, default)
            except Exception:      # noqa: BLE001 -- an absent section is the default
                got = default
            if got:
                out.append(Path(got))
        return out

    def sweep(self, now: float | None = None) -> int:
        """Remove what no job in flight holds and that is older than its threshold.
        -> entries removed.

        Every job deletes its own files in a `finally`; this catches the process dying
        before it. TWO trees: `media_dir` holds recordings, swept after an hour; the
        artifact roots hold uploaded frames and crops, kept a DAY because a failed
        upload also leaves them and `tools/repair_artifacts.py` reads those.
        """
        now = time.time() if now is None else now
        removed = self._sweep_artifacts(now)
        if not self.media_dir.exists():
            return removed
        for entry in list(self.media_dir.iterdir()) + list((self.media_dir / "fetch").iterdir()
                                                            if (self.media_dir / "fetch").is_dir() else []):
            if entry.name == "fetch" and entry.is_dir():
                continue          # the fetch directory itself stays; its children are swept
            try:
                age = now - entry.stat().st_mtime
            except OSError:
                continue
            if age < self.sweep_after_s or self._is_active(entry):
                continue
            try:
                if entry.is_dir():
                    shutil.rmtree(entry)
                else:
                    entry.unlink()
                removed += 1
            except OSError as exc:     # noqa: PERF203 -- one bad entry must not stop the sweep
                self.log(f"[agent] could not evict {entry.name}: {exc}")
        if removed:
            self.log(f"[agent] evicted {removed} leftover media entr{'y' if removed == 1 else 'ies'}")
        self._last_sweep = time.monotonic()
        return removed

    def slots(self) -> int:
        """How many jobs this engine says it can hold at once.

        ASKED, like the capability list: the engine knows its own hardware and arbitrates
        its own lanes; the agent only keeps it fed. That is why the host has no lane
        table. Floored at one, so a malformed answer still leaves a working agent.
        """
        try:
            return max(1, int(self.engine.capabilities().get("concurrency") or 1))
        except (TypeError, ValueError):
            return 1

    def capabilities(self) -> list[str]:
        """Asked of the engine, not assumed: advertising work the engine will only
        fail is how a unit cools off forever."""
        described = self.engine.capabilities()
        caps = list(described.get("extractable") or [])
        has_analyzer = bool((described.get("config") or {}).get(
            "analysis", {}).get("model"))
        if not has_analyzer:
            caps = [c for c in caps if c != "analysis"]
        elif "readings" not in caps:
            # `readings` is NOT in EXTRACTABLE and never will be: it reads spans the host
            # derives later, so it has its own route and must be added here, like
            # `text_vectors`.
            caps.append("readings")
        if has_analyzer and "section_activities" not in caps:
            # Same reason as `readings`: it labels readings, so it has its own route.
            caps.append("section_activities")
        if has_analyzer and "content_summaries" not in caps:
            # ...and so does a summary, built from those readings.
            caps.append("content_summaries")
        if has_analyzer and "trait_findings" not in caps:
            # ...and so does judging a video's stretches or a document's pages by the
            # traits a request carries (#49), through the engine's moment_traits route.
            caps.append("trait_findings")
        try:
            self.engine.embed_texts(["probe"])
            caps.append("text_vectors")
            # Same route, model and probe: a section vector is the text embedder over a
            # reading.
            caps.append("section_vectors")
        except EngineError:
            pass
        if self.only:
            # Intersect, never extend: an allow-list may not make this node advertise
            # work its engine cannot do.
            caps = [c for c in caps if c in self.only]
        return caps

    def fetch(self, job: dict) -> None:
        """Acquire one content's bytes and hand them to the host.

        The bytes go to the HOST, not to storage: the storage credential stays on the
        host rather than with every volunteer. A refusal about this ADDRESS demotes
        the source; a refusal about the CONTENT does not.
        """
        name = job.get("source") or ""
        src = next((s for s in self._sources
                    if getattr(s, "name", "") == name), None)
        if src is None:
            self._fail_fetch(job, f"this node has no {name!r} adapter")
            return

        content = job["content"]
        item = SourceItem(external_id=content["external_id"],
                          uri=content["uri"], title=content.get("title"),
                          published_at=None,
                          duration_s=content.get("extent"), metadata={})
        dest_dir = self.media_dir / "fetch"
        dest_dir.mkdir(parents=True, exist_ok=True)
        # A download outlives the claim's lease as a matter of course, so heartbeat
        # it, as `work()` does an extraction's; otherwise the host reaps the run
        # mid-transfer and refuses the hand-back.
        beats = _Heartbeats(self, job["workspace"], [job["run_id"]],
                            float(job.get("lease_s") or 900))
        beats.start()
        self._hold(dest_dir)
        try:
            try:
                path = src.fetch_media(item, dest_dir)
            except Exception as exc:          # noqa: BLE001 -- classified below
                self._after_failure(name, str(exc))
                self._fail_fetch(job, f"fetch failed: {exc}")
                return
            if path is None or not path.exists():
                self._after_failure(name, "the adapter produced no file")
                self._fail_fetch(job, "the adapter produced no file")
                return
            try:
                self._send_media(job, path)
                self.reach.worked(name)
            finally:
                path.unlink(missing_ok=True)
        finally:
            beats.stop()
            self._release(dest_dir)

    def describe(self, job: dict) -> None:
        """Read one listing entry's metadata on the host's behalf, when the host's
        address was refused it. The answer goes back as the item; a refusal here
        counts against this node's reach like a refused fetch."""
        name = job.get("source", "")
        src = next((s for s in self._sources
                    if getattr(s, "name", "") == name), None)
        ws, ext = job["workspace"], job["external_id"]
        if src is None or not callable(getattr(src, "fetch_one", None)):
            self._fail_describe(ws, ext, f"this node has no {name!r} adapter that reads one item")
            return
        try:
            item = src.fetch_one(ext)
        except Exception as exc:          # noqa: BLE001 -- classified below
            self._after_failure(name, str(exc))
            self._fail_describe(ws, ext, f"read failed: {exc}")
            return
        if item is None:
            self._fail_describe(ws, ext, "the adapter returned nothing usable")
            return
        self._call("POST", f"/api/dispatch/{ws}/describe/{ext}", {
            "external_id": item.external_id, "uri": item.uri, "title": item.title,
            "published_at": item.published_at, "duration_s": item.duration_s,
            "content_type": item.content_type, "metadata": dict(item.metadata or {})})
        self.reach.worked(name)

    def _fail_describe(self, workspace: str, external_id: str, reason: str) -> None:
        try:
            self._call("POST", f"/api/dispatch/{workspace}/describe/{external_id}/fail",
                       {"error": reason[:500]})
        except Exception as exc:          # noqa: BLE001 -- the log is the last resort
            self.log(f"[agent] could not report the failed read of {external_id}: {exc}")

    def _after_failure(self, source: str, reason: str) -> None:
        if not is_refusal(reason):
            return
        if self.reach.refused(source, reason):
            self.log(f"[agent] {source} is refusing this host; not asking for "
                     f"fetch work for now. reason: "
                     f"{' '.join(reason.split())[:200]}")

    def _send_media(self, job: dict, path: Path) -> None:
        """Get the bytes to storage, and let the host verify and record them.

        Presigned PUT preferred: the host mints permission to write ONE key, the bytes
        cross the network once and never touch the tunnel's proxied body limit.
        POSTing the body is the fallback, for a deployment with no object storage.
        Verification is the host's either way: nothing here is trusted.
        """
        suffix = path.suffix.lstrip(".").lower()
        if self._put_direct(job, path, suffix):
            return
        self._post_body(job, path, suffix)

    def _put_direct(self, job: dict, path: Path, suffix: str) -> bool:
        """-> True if the object is stored AND the host accepted it."""
        try:
            grant = self._call("POST", f"/api/dispatch/{job['workspace']}/jobs/"
                                       f"{job['run_id']}/media-url"
                                       f"?suffix={suffix}", {}) or {}
        except Exception as exc:          # noqa: BLE001 -- fall back and say so
            self.log(f"[agent] no upload url ({exc}); posting the body instead")
            return False
        url = grant.get("url")
        if not url:
            return False                  # storage not configured: not an error
        with open(path, "rb") as body:
            req = urllib.request.Request(
                url, data=body, method="PUT",
                headers={"Content-Type": "application/octet-stream",
                         "Content-Length": str(path.stat().st_size)})
            # a url the HOST minted and handed back, not one built here
            # nosemgrep: python.lang.security.audit.dynamic-urllib-use-detected.dynamic-urllib-use-detected
            urllib.request.urlopen(req, timeout=6 * 3600).read()
        extent = job["content"].get("extent")
        done = self._call("POST", f"/api/dispatch/{job['workspace']}/jobs/"
                                  f"{job['run_id']}/media-stored"
                                  f"?suffix={suffix}"
                                  + (f"&extent={extent}" if extent else ""), {})
        self.log(f"[agent] stored {job['content']['external_id']} -> "
                 f"{(done or {}).get('media_key')}")
        return True

    def _post_body(self, job: dict, path: Path, suffix: str) -> None:
        url = (f"{self.host}/api/dispatch/{job['workspace']}/jobs/"
               f"{job['run_id']}/media?suffix={suffix}")
        extent = job["content"].get("extent")
        if extent:
            url += f"&extent={extent}"
        with open(path, "rb") as body:
            req = urllib.request.Request(
                url, data=body, method="POST",
                headers={**self._headers(),
                         "Content-Type": "application/octet-stream",
                         "Content-Length": str(path.stat().st_size)})
            # the url is this agent's own PROMYTHIUM_DISPATCH_URL plus a path built from
            # a run id the host itself issued, same as `_call`
            # nosemgrep: python.lang.security.audit.dynamic-urllib-use-detected.dynamic-urllib-use-detected
            with urllib.request.urlopen(req, timeout=3600) as resp:
                got = json.loads(resp.read() or b"{}")
        self.log(f"[agent] fetched {job['content']['external_id']} -> "
                 f"{got.get('media_key') or 'this host only'}")

    def _fail_fetch(self, job: dict, reason: str) -> None:
        """Report a failed ACQUISITION. Distinct from `_fail`, which reports a failed
        engine unit and posts a different body: never give the two one name (Python
        silently keeps the last definition)."""
        try:
            self._call("POST", f"/api/dispatch/{job['workspace']}/jobs/"
                               f"{job['run_id']}/fail", {"error": reason[:500]})
        except Exception as exc:          # noqa: BLE001 -- the lease expires anyway
            self.log(f"[agent] could not report the failure: {exc}")

    def run_forever(self):
        # the engine may still be coming up (compose guarantees start order, not
        # readiness): an agent that died on the first refused probe would turn boot
        # order into an outage
        caps = None
        while caps is None and not self._stop.is_set():
            try:
                caps = self.capabilities()
            except Exception as exc:
                self.log(f"[agent] engine not answering yet: {exc}")
                self._stop.wait(self.poll_s)
        if caps is None:
            return
        slots = self.slots()
        pullers = self._prepare_slots(slots)
        self.log(f"[agent] {self.name}: asking {self.host} for "
                 f"{', '.join(caps)}"
                 + (f", {slots} jobs at a time" if slots > 1 else "")
                 + (f", {pullers} pullers" if pullers > slots else ""))
        # More pullers than engine slots: a media job is download, compute, upload,
        # and only the compute needs the engine, so the extra pullers move bytes while
        # `slots` jobs compute; `_compute` keeps the engine at its own number. Safe for
        # dispatch: N pullers is the case of N engines asking at once.
        #
        # This thread runs slot 0 itself, so the single-slot case adds no thread.
        extra = [threading.Thread(target=self._pull, args=(caps, n),
                                  name=f"agent-slot{n}", daemon=True)
                 for n in range(1, pullers)]
        for thread in extra:
            thread.start()
        self._pull(caps, 0)
        for thread in extra:
            thread.join()

    def pullers(self, slots: int) -> int:
        """How many claim loops run for `slots` engine slots: the slots plus the most
        extra pullers this node may ever want. Idle threads wait; how many may hold a
        job at once is `admitted()`."""
        return max(1, int(slots)) + self.tuning["max_extra_pullers"]

    def extra_pullers(self) -> int:
        """How many jobs may be in their network phase beside the compute: configured,
        or sized from recent jobs' phases (one before anything is measured)."""
        configured = self.tuning["extra_pullers"]
        if str(configured).strip().lower() != "auto":
            return max(0, int(configured))
        return extra_pullers_for(self._phases, self.tuning["max_extra_pullers"])

    def admitted(self) -> int:
        """The engine's slots plus the extra pullers the measurement calls for."""
        return self._slots + self.extra_pullers()

    def _prepare_slots(self, slots: int) -> int:
        """Bound the engine to its own slot count; return how many pullers to run."""
        self._slots = max(1, int(slots))
        self._compute = threading.BoundedSemaphore(self._slots)
        return self.pullers(slots)

    def _take_flight(self) -> bool:
        with self._flight_lock:
            if self._in_flight >= self.admitted():
                return False
            self._in_flight += 1
            return True

    def _land(self, network_s: float, compute_s: float) -> None:
        with self._flight_lock:
            self._in_flight = max(0, self._in_flight - 1)
            # a job that never computed says nothing about the ratio; counting it as
            # "all network" would send the sizing to the cap on the first failure
            if compute_s > 0:
                self._phases.append((float(network_s), float(compute_s)))
                del self._phases[:-self.tuning["phases_window"]]
            extra = self.extra_pullers()
        if extra != self._extra_said:
            self._extra_said = extra
            self.log(f"[agent] {extra} extra puller{'s' if extra != 1 else ''}: "
                     f"network {network_s:.0f}s against compute {compute_s:.0f}s on the last job")

    def _pull(self, caps: list[str], slot: int = 0) -> None:
        """Claim, do, repeat, until stopped. One of these per slot; `slot` only names
        the puller in the log, since jobs' lines interleave."""
        me = "[agent]" if slot == 0 else f"[agent.{slot}]"
        while not self._stop.is_set():
            if slot == 0 and time.monotonic() - self._last_sweep > 600:
                try:
                    self.sweep()
                except Exception as exc:  # noqa: BLE001 -- housekeeping never stops the work
                    self.log(f"{me} sweep failed: {exc}")
            # Admission BEFORE the claim: a claimed job holds a lease, so a puller must
            # not take one it will only sit on.
            if not self._take_flight():
                self._stop.wait(self.poll_s)
                continue
            try:
                job = self._call("POST", "/api/dispatch/claim",
                                 {"capabilities": caps, "engine": self.name,
                                  "sources": self.sources()})
            except Exception as exc:
                self.log(f"{me} claim failed: {exc}")
                job = None
            if not job or job.get("kind") in ("fetch", "describe"):
                # nothing, or work that needs no engine: give the seat back
                with self._flight_lock:
                    self._in_flight = max(0, self._in_flight - 1)
            if not job:
                self._stop.wait(self.poll_s)
                continue
            if job.get("kind") == "fetch":
                try:
                    self.fetch(job)
                except Exception as exc:  # noqa: BLE001 -- reported to the host
                    self.log(f"{me} fetch failed: {exc}")
                continue
            if job.get("kind") == "describe":
                try:
                    self.describe(job)
                except Exception as exc:  # noqa: BLE001 -- reported to the host
                    self.log(f"{me} describe failed: {exc}")
                continue
            t0 = time.monotonic()
            self._phase = {"compute": 0.0}
            try:
                self.work(job)
            except Exception as exc:
                self.log(f"{me} job failed outright: {exc}")
                for unit in job.get("units", []):
                    self._fail(job, unit, f"agent: {exc}")
            finally:
                total = time.monotonic() - t0
                phase = getattr(self, "_phase", {}) or {}
                compute = float(phase.get("compute", 0.0))
                waited = float(phase.get("waited", 0.0))
                self._land(max(0.0, total - compute - waited), compute)

    def work(self, job: dict) -> None:
        beats = _Heartbeats(self, job["workspace"],
                            [u["run_id"] for u in job["units"]],
                            float(job.get("lease_s") or 900))
        beats.start()
        try:
            if job.get("media"):
                self._extract_job(job)
            else:
                for unit in job["units"]:
                    self._payload_unit(job, unit)
        finally:
            beats.stop()

    def _extract_job(self, job: dict) -> None:
        units = {u["capability"]: u for u in job["units"]}
        first = job["units"][0]
        suffix = Path(job["media"].get("filename") or "media.bin").suffix
        media = self.media_dir / f"{first['run_id']}{suffix}"
        self._hold(media)
        self._download(job["media"]["url"], media)
        try:
            config = {SECTION_OF[cap]: u["params"]
                      for cap, u in units.items() if u.get("params")}
            # Only this stretch needs the engine: the download above and the upload below
            # run outside the bound, overlapping another job's compute.
            t_wait = time.monotonic()
            with (self._compute or contextlib.nullcontext()):
                t_compute = time.monotonic()
                # waiting for a slot is neither network nor compute: counted as network, the
                # sizing would feed on its own queue
                self._phase = {"compute": 0.0, "waited": t_compute - t_wait}
                try:
                    job_id = self.engine.submit(str(media),
                                                capabilities=list(units),
                                                config=config or None)
                except EngineError as exc:
                    for unit in job["units"]:
                        self._fail(job, unit, f"engine refused the job: {exc}")
                    return
                state = self._await(job_id)
                if state["status"] != "done" and not state.get("result_path"):
                    for unit in job["units"]:
                        self._fail(job, unit,
                                   state.get("error") or "extraction failed")
                    return
                scratch = Path(state["result_path"]).parent \
                    if state.get("result_path") else None
                staged = self._place_artifacts(job, scratch) if scratch is not None else []
                envelope = self.engine.collect(job_id)
                self._phase["compute"] = time.monotonic() - t_compute
            try:
                self._upload_staged(job, staged)
            except ArtifactsNotStored as exc:
                # The rows would name crops that resolve to nothing. Failed, so the unit is
                # claimed again; the images stay on this disk for tools/repair_artifacts.py.
                self.log(f"[agent] {job.get('content', {}).get('external_id', '?')}: {exc}; "
                         f"the job is failed, not posted")
                for unit in job["units"]:
                    self._fail(job, unit, str(exc))
                return
            self._post_results(job, units, envelope["result"] or {})
        finally:
            media.unlink(missing_ok=True)
            self._release(media)

    def _await(self, job_id: str) -> dict:
        while not self._stop.is_set():
            state = self.engine.status(job_id)
            if state["status"] not in ("queued", "running"):
                return state
            self._stop.wait(2.0)
        return self.engine.status(job_id)

    def _post_results(self, job: dict, units: dict, result: dict) -> None:
        errors = result.get("errors") or {}
        keyframes = result.get("keyframes") or {}
        spent = []
        for cap in POST_ORDER:
            body = result.get(FIELD_OF.get(cap, "")) if units.get(cap) else None
            if isinstance(body, dict) and body.get("elapsed_s") is not None:
                spent.append(f"{cap} {float(body['elapsed_s']):.0f}s")
        if spent:
            ext = (job.get("content") or {}).get("external_id") or (job.get("units") or [{}])[0].get("run_id")
            self.log(f"[agent] {ext}: " + " · ".join(spent))
        for cap in POST_ORDER:
            unit = units.get(cap)
            if unit is None:
                continue
            body = result.get(FIELD_OF[cap])
            if body is None and cap in errors:
                self._fail(job, unit, errors[cap])
                continue
            if body is not None and cap == "frame_vectors":
                body = {**body, "files": keyframes.get("files") or [],
                        "interval_s": keyframes.get("interval_s")}
            if body is not None and cap == "ocr":
                # The stride that RAN rides the result: an engine built from request params
                # may stride differently than the resident config, and pairing pages with the
                # wrong keyframes would silently mistime every OCR row. An older engine that
                # does not say falls back to the resident config.
                every_n = max(1, int(body.get("every_n")
                                     or (self._engine_config()
                                         .get("ocr") or {}).get("every_n", 1)))
                body = {**body,
                        "files": list(keyframes.get("files") or [])[::every_n],
                        "interval_s": keyframes.get("interval_s"),
                        "every_n": every_n}
            self._post(job, unit, {"capability": cap, "result": body})

    def _engine_config(self) -> dict:
        """The engine's own config, read rather than assumed: `ocr.every_n` decided
        which keyframes its pages describe."""
        if not hasattr(self, "_remote_config"):
            self._remote_config = (self.engine.capabilities()
                                   .get("config") or {})
        return self._remote_config

    def _place_artifacts(self, job: dict, scratch: Path) -> list:
        """Keyframes and crops out of the job scratch, to the local serving roots.

        The local move stays even with storage, because embed_frames and ocr re-open
        the frames and an unconfigured deployment must keep working. Uploaded later
        by `_upload_staged`, once the engine slot is free.
        """
        wants = job.get("artifacts") or {}
        roots = {
            "frames": self.cfg.section("frames").get("dir", "data/frames"),
            "crops": self.cfg.section("detect_faces").get("crops_dir",
                                                          "data/crops"),
            "pages": self.cfg.section("pages").get("dir", "data/pages"),
        }
        staged = []
        for kind, root in roots.items():
            sub = wants.get(kind)
            src = scratch / kind if str(scratch) else None
            if not sub or src is None or not src.is_dir():
                continue
            dest = Path(root) / sub
            if dest.exists():
                shutil.rmtree(dest)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dest))
            staged.append((kind, sub, dest))
        return staged

    def _upload_staged(self, job: dict, staged) -> None:
        """Images out of scratch and into storage, after the engine slot is released
        and before the result is posted, so a key the host records resolves.

        Then OFF THIS DISK: storage is the archive and a processing node is scratch.
        Deleted only on a CONFIRMED upload; a failed upload keeps them for
        `tools/repair_artifacts.py`. Nothing local reads them again by now."""
        for kind, sub, dest in (staged or []):
            if self._upload_artifacts(kind, sub, dest, job):
                shutil.rmtree(dest, ignore_errors=True)

    def _upload_artifacts(self, kind: str, sub: str, dest: Path, job: dict | None = None) -> bool:
        """Put this job's images where a browser can reach them.

        -> True only when every image is IN THE BUCKET, the caller's licence to
        delete them from this disk. False means they are still only here (storage
        unconfigured, or a logged failed upload, which does not fail the unit).
        `ArtifactsNotStored` is the third outcome and is raised. A node without a
        storage credential asks the host for a signed PUT per file.
        """
        # a private workspace's images go where the host signs for, never straight
        # to the public bucket this credential writes to
        if not storage.can_write() or (job or {}).get("private"):
            return self._upload_via_host(kind, dest, job) if job is not None else False
        workspace, _, external_id = sub.partition("/")
        if not (workspace and external_id):
            return False
        try:
            if kind in ("frames", "pages"):
                key = media.frame_key if kind == "frames" else media.page_key
                pairs = [(key(workspace, external_id, int(p.stem)), p)
                         for p in sorted(dest.iterdir())
                         if p.suffix == ".jpg" and p.stem.isdigit()]
            else:
                # One per track, which is what the api serves and what the key names.
                first: dict[int, Path] = {}
                for p in sorted(dest.iterdir()):
                    got = media.CROP_NAME.match(p.name)
                    if got:
                        first.setdefault(int(got.group(1)), p)
                pairs = [(media.crop_key(workspace, external_id, t), p)
                         for t, p in sorted(first.items())]
            n = storage.put_tree(dest, pairs)
            self.log(f"  {kind}: uploaded {n:,} to storage")
            return True
        except Exception as exc:  # noqa: BLE001 -- the unit's rows still stand
            getattr(self.log, "warning", self.log)(
                f"  {kind}: upload failed ({exc}); files remain on this disk")
            return False

    def _upload_via_host(self, kind: str, dest: Path, job: dict) -> bool:
        """PUT each image through a url the host minted for this job's content.
        Crops: one per track, the first, as the api serves them."""
        run_id = (job.get("units") or [{}])[0].get("run_id")
        if run_id is None or not dest.is_dir():
            return False
        if kind in ("frames", "pages"):
            files = sorted(p for p in dest.iterdir() if p.suffix == ".jpg" and p.stem.isdigit())
        else:
            first: dict[int, Path] = {}
            for p in sorted(dest.iterdir()):
                got = media.CROP_NAME.match(p.name)
                if got:
                    first.setdefault(int(got.group(1)), p)
            files = [first[t] for t in sorted(first)]
        who = dest.name                        # the content, for the log
        sent, missing = 0, 0
        per_call = self.tuning["artifacts_per_call"]
        for i in range(0, len(files), per_call):
            batch = files[i:i + per_call]
            # Retried across a rolling restart of the host: a 502 for a minute is an
            # outage to wait out, not a reason to leave the images here.
            grant = self._retry(lambda: self._call("POST", f"/api/dispatch/{job['workspace']}/jobs/{run_id}/artifact-urls",
                                                   {"kind": kind, "names": [p.name for p in batch]}) or {},
                                GRANT_BACKOFF_S, f"{who} {kind}: upload urls")
            urls = grant.get("urls") or {}
            if not urls:
                # Storage not configured on the host: not an error, and NOT a licence to
                # delete: these images exist nowhere else.
                return False
            # in parallel: one PUT at a time through the tunnel leaves the GPU idle
            def put(p: Path) -> bool:
                url = urls.get(p.name)
                if not url:
                    return False
                try:
                    self._retry(lambda: _put_file(url, p), PUT_BACKOFF_S, f"{who} {kind}: {p.name}")
                    return True
                except Exception as exc:      # noqa: BLE001 -- counted, and the job fails below
                    self.log(f"  {who} {kind}: {p.name} not uploaded ({exc})")
                    return False
            with concurrent.futures.ThreadPoolExecutor(max_workers=self.tuning["upload_workers"]) as pool:
                outcomes = list(pool.map(put, batch))
            sent += sum(1 for ok in outcomes if ok)
            missing += sum(1 for ok in outcomes if not ok)
        self.log(f"  {who} {kind}: uploaded {sent:,} of {len(files):,} through the host")
        if missing:
            raise ArtifactsNotStored(f"{missing:,} of {len(files):,} {kind} not stored")
        return True

    def _retry(self, fn, backoff_s, what: str):
        """Run `fn` until it returns, sleeping `backoff_s` between attempts and
        raising the last error after them. A 4xx is an answer and is not retried;
        anything else is a moment to wait out."""
        last: Exception | None = None
        for n, pause in enumerate([*backoff_s, None]):
            try:
                return fn()
            except urllib.error.HTTPError as exc:
                if 400 <= exc.code < 500:
                    raise
                last = exc
            except Exception as exc:          # noqa: BLE001 -- retried, then raised
                last = exc
            if pause is None:
                break
            self.log(f"  {what}: attempt {n + 1} failed ({last}); retrying in {pause}s")
            self._stop.wait(pause)
        assert last is not None
        raise last

    def _payload_unit(self, job: dict, unit: dict) -> None:
        cap = unit["capability"]
        payload = unit.get("input") or {}
        try:
            if cap in ("text_vectors", "section_vectors"):
                segments = payload.get("segments") or []
                # The host names the space; an older host that does not gets this node's
                # configured encoder.
                out = self.engine.embed_texts([s["text"] for s in segments],
                                              encoder=payload.get("encoder") or None)
                ids = [s["id"] for s in segments]
                vectors = out.vectors.tolist()
                # IN PARTS: the tunnel in front of the host refuses large bodies with a 413
                # the api never sees. The host lands each part as it arrives and closes the
                # run on the last one.
                per = self.tuning["vectors_per_part"]
                n = max(1, -(-len(ids) // per))
                for i in range(n):
                    lo, hi = i * per, (i + 1) * per
                    part = {"vectors": vectors[lo:hi], "model": out.model,
                            "elapsed_s": out.elapsed_s if i == n - 1 else 0.0,
                            "segment_ids": ids[lo:hi], "part": i + 1, "of": n}
                    if not self._post(job, unit, {"capability": cap, "result": part}):
                        return                  # refused: said, and the lease decides
                return
            elif cap == "analysis":
                from promythium_engine.types import (Diarization, Transcription,
                                           as_jsonable, decode)
                out = self.engine.analyze(
                    decode(payload["transcription"], Transcription),
                    (decode(payload["diarization"], Diarization)
                     if payload.get("diarization") else None),
                    payload.get("ocr_lines"),
                    payload.get("context"))
                body = as_jsonable(out)
            elif cap == "readings":
                from promythium_engine.types import (Diarization, Transcription,
                                           as_jsonable, decode)
                out = self.engine.read_spans(
                    decode(payload["transcription"], Transcription),
                    payload.get("spans") or [],
                    (decode(payload["diarization"], Diarization)
                     if payload.get("diarization") else None),
                    payload.get("ocr_lines"),
                    payload.get("context"),
                    payload.get("seen"))
                body = as_jsonable(out)
            elif cap == "section_activities":
                from promythium_engine.types import as_jsonable
                out = self.engine.section_activities(payload.get("items") or [],
                                                     payload.get("labels") or [],
                                                     payload.get("instruction"))
                body = as_jsonable(out)
                # the version the labels were asked under goes back with them; the engine
                # never sees it, and the host stamps it on each row
                body["version"] = payload.get("version")
                # ...and which reading each position was, so a refused item is recorded by
                # reading and never bought again
                body["refs"] = {str(i.get("idx")): i.get("ref")
                                for i in (payload.get("items") or [])}
            elif cap == "content_summaries":
                from promythium_engine.types import as_jsonable
                out = self.engine.content_summary(payload.get("items") or [],
                                                payload.get("instruction") or "",
                                                payload.get("context"),
                                                payload.get("min_points", 3),
                                                payload.get("max_points", 6))
                body = as_jsonable(out)
                # the version, as for the labels
                body["version"] = payload.get("version")
            elif cap == "trait_findings":
                body = self._moment_traits(unit, payload)
            else:
                raise RuntimeError(f"no payload path for {cap}")
        except Exception as exc:
            self._fail(job, unit, f"{type(exc).__name__}: {exc}")
            return
        self._post(job, unit, {"capability": cap, "result": body})

    def _fetch_frame(self, url: str, dest: Path) -> None:
        """One stored keyframe. A host path goes through `_download` with this
        agent's credentials; an absolute URL (the public asset host) is fetched with
        NONE, because a dispatch token sent to a CDN is given away. Only https."""
        if url.startswith("/"):
            self._download(url, dest)
            return
        if not url.startswith("https://"):
            raise ValueError(f"not a frame address this agent fetches: {url[:80]}")
        req = urllib.request.Request(url, headers={"User-Agent": "promythium-agent"})
        # the host's own asset URL, named in a claim this agent holds
        # nosemgrep: python.lang.security.audit.dynamic-urllib-use-detected.dynamic-urllib-use-detected
        with urllib.request.urlopen(req, timeout=60) as resp, open(dest, "wb") as out:
            shutil.copyfileobj(resp, out, length=1 << 20)

    def _moment_traits(self, unit: dict, payload: dict) -> dict:
        """Judge each stretch by the traits the request carries. The stored keyframes are
        placed in this agent's media directory and handed over BY PATH: the engine
        never fetches its own input. A frame that will not download is left out."""
        from promythium_engine.types import as_jsonable
        where = self.media_dir / f"traits-{unit['run_id']}"
        where.mkdir(parents=True, exist_ok=True)
        try:
            local: dict[str, str] = {}
            items = []
            for item in payload.get("items") or []:
                paths = []
                for url in item.get("frames") or []:
                    if url not in local:
                        dest = where / f"{len(local):05d}.jpg"
                        try:
                            self._fetch_frame(url, dest)
                            local[url] = str(dest)
                        except Exception:     # noqa: BLE001 (one frame, not the unit)
                            local[url] = ""
                    if local[url]:
                        paths.append(local[url])
                items.append({**item, "frames": paths})
            out = self.engine.moment_traits(items, payload.get("traits") or [],
                                            payload.get("instruction"), payload.get("medium"))
        finally:
            shutil.rmtree(where, ignore_errors=True)
        body = as_jsonable(out)
        # the version and each position's stretch go back with the answer, as for
        # section_activities
        body["version"] = payload.get("version")
        body["refs"] = {str(i.get("idx")): i.get("ref") for i in (payload.get("items") or [])}
        return body

    def _post(self, job: dict, unit: dict, body: dict) -> bool:
        path = (f"/api/dispatch/{job['workspace']}/jobs/"
                f"{unit['run_id']}/result")
        try:
            self._call("POST", path, body)
            return True
        except urllib.error.HTTPError as exc:
            # 409: the lease expired and the unit was reclaimed, so the new holder redoes
            # it. Logged with the size, since a 413 is about the body.
            size = len(json.dumps(body).encode())
            self.log(f"[agent] result for {unit['capability']} on run "
                     f"{unit['run_id']} refused: {exc.code} ({size / 1e6:.1f} MB)")
            return False

    def _fail(self, job: dict, unit: dict, error: str) -> None:
        path = (f"/api/dispatch/{job['workspace']}/jobs/"
                f"{unit['run_id']}/fail")
        try:
            self._call("POST", path, {"capability": unit["capability"],
                                      "error": error[:2000]})
        except urllib.error.HTTPError as exc:
            self.log(f"[agent] fail for {unit['capability']} refused: "
                     f"{exc.code}")
        except Exception as exc:          # noqa: BLE001 -- the lease expires anyway
            # an undeliverable report must not take the pull loop with it: the unit is
            # reclaimed when its lease runs out
            self.log(f"[agent] could not report the failure for "
                     f"{unit['capability']}: {exc}")


class ArtifactsNotStored(RuntimeError):
    """A job's frames or crops did not all reach storage: the job is failed
    rather than posted, so no row ever names a key that is not there."""


class ShortDownload(RuntimeError):
    """Fewer bytes arrived than the server announced."""


def _put_file(url: str, p: Path) -> None:
    with open(p, "rb") as body:
        req = urllib.request.Request(url, data=body, method="PUT",
                                     headers={"Content-Type": "image/jpeg",
                                              "Content-Length": str(p.stat().st_size)})
        # a url the HOST minted and handed back, not one built here
        # nosemgrep: python.lang.security.audit.dynamic-urllib-use-detected.dynamic-urllib-use-detected
        urllib.request.urlopen(req, timeout=300).read()


# Pauses between attempts to PUT one image.
PUT_BACKOFF_S = (1, 2, 4, 8)
# Pauses between attempts to obtain upload urls: a rolling restart of the api
# answers 502 or refuses for tens of seconds.
GRANT_BACKOFF_S = (2, 4, 8, 16, 32)

# Segments per hand-back part for vector results, kept well under the body
# limit of the tunnel in front of the host.
VECTORS_PER_PART = 2000
# Frames or crops per artifact-urls call: the host caps a call at 500.
ARTIFACTS_PER_CALL = 200
UPLOAD_WORKERS = 16


def extra_pullers_for(phases, max_extra: int) -> int:
    """ceil(mean network / mean compute) over recent jobs, clamped to
    [1, max_extra]; one before anything is known."""
    max_extra = max(1, int(max_extra))
    if not phases:
        return 1
    net = sum(n for n, _c in phases) / len(phases)
    comp = sum(c for _n, c in phases) / len(phases)
    if comp <= 0:
        return max_extra
    return max(1, min(max_extra, -(-int(net) // max(1, int(comp)))))


class _Heartbeats(threading.Thread):
    """Keep every claimed run alive while its job works. A 410 means the lease
    was lost (reclaimed elsewhere), so stop beating that run."""

    def __init__(self, agent: Agent, workspace: str, run_ids: list[int],
                 lease_s: float):
        super().__init__(name="agent-beat", daemon=True)
        self.agent = agent
        self.workspace = workspace
        self.run_ids = list(run_ids)
        self.every = max(5.0, lease_s / 3)
        self._stop = threading.Event()

    def stop(self):
        self._stop.set()
        self.join(timeout=5)

    def run(self):
        while not self._stop.wait(self.every):
            for run_id in list(self.run_ids):
                try:
                    self.agent._call(
                        "POST", f"/api/dispatch/{self.workspace}/jobs/"
                                f"{run_id}/heartbeat")
                except urllib.error.HTTPError as exc:
                    if exc.code == 410:
                        self.run_ids.remove(run_id)
                        self.agent.log(f"[agent] run {run_id}: the lease was lost; "
                                       f"whatever this job hands back will be refused")
                except Exception as exc:    # noqa: BLE001 -- the host sees the next beat
                    self.agent.log(f"[agent] run {run_id}: heartbeat failed: "
                                   f"{type(exc).__name__}: {exc}")


def main() -> None:
    env.load()
    cfg = config_mod.load("config.yaml")
    host_url = os.environ.get("PROMYTHIUM_DISPATCH_URL", "")
    if not host_url:
        raise SystemExit("PROMYTHIUM_DISPATCH_URL is unset: the agent needs "
                         "the host to ask for work")
    engine = EngineClient(
        os.environ.get("PROMYTHIUM_ENGINE_URL", "http://127.0.0.1:8600"),
        token=os.environ.get("PROMYTHIUM_ENGINE_TOKEN", ""),
        access_id=os.environ.get("PROMYTHIUM_ENGINE_ACCESS_ID", ""),
        access_secret=os.environ.get("PROMYTHIUM_ENGINE_ACCESS_SECRET", ""),
        access_headers=env.access_headers())
    agent = Agent(
        host_url=host_url, engine=engine, cfg=cfg,
        token=os.environ.get("PROMYTHIUM_DISPATCH_TOKEN", ""),
        name=os.environ.get("PROMYTHIUM_AGENT_NAME", ""),
        poll_s=float(os.environ.get("PROMYTHIUM_AGENT_POLL_S", "10")),
        media_dir=os.environ.get("PROMYTHIUM_AGENT_MEDIA_DIR", "scratch/pull"),
        only=os.environ.get("PROMYTHIUM_AGENT_CAPABILITIES", ""),
        fetch=os.environ.get("PROMYTHIUM_AGENT_FETCH", "").strip().lower() in ("1", "true", "yes", "on"),
        sweep_after_s=float(os.environ.get("PROMYTHIUM_AGENT_SWEEP_AFTER_S", "3600")),
        access_id=os.environ.get("PROMYTHIUM_DISPATCH_ACCESS_ID", ""),
        access_secret=os.environ.get("PROMYTHIUM_DISPATCH_ACCESS_SECRET", ""))
    agent.run_forever()


if __name__ == "__main__":
    main()
