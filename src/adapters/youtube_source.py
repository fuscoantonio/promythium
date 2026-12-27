"""YouTube Source adapter, over yt-dlp."""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from ..models import Collection, SourceItem

VIDEO_RE = re.compile(r"(?:v=|youtu\.be/|/shorts/)([A-Za-z0-9_-]{11})")
CHANNEL_RE = re.compile(r"youtube\.com/(@[\w.-]+|channel/[\w-]+|c/[\w-]+)")


def _iso(yyyymmdd) -> str | None:
    s = str(yyyymmdd or "")
    return f"{s[:4]}-{s[4:6]}-{s[6:8]}" if len(s) == 8 else None


#: A failure where the HOST is being refused, rather than the content being
#: gone: a bot check is about this address and every fetch from it will fail
#: the same way, while "this video is unavailable" must not demote anything.
REFUSAL_MARKERS = (
    "sign in to confirm you",
    "confirm you're not a bot",
    "confirm you are not a bot",
    "http error 429",
    "too many requests",
    "this content isn't available",
)


_URL_RE = re.compile(r"https?://\S+")

#: What is left dangling once the links are gone: "See", "Also see".
_TRAILING_POINTER_RE = re.compile(r"(?:\s*(?:Also\s+)?See\s*)+$", re.I)

_YTDLP_PREFIX_RE = re.compile(r"^ERROR:\s*(?:\[[^\]]+\]\s*)?(?:\S+:\s*)?")


def reason_of(stderr: str, limit: int = 300) -> str:
    """The part of yt-dlp's stderr that says WHY, short enough to store.

    yt-dlp puts the meaning first and long FAQ URLs last, so taking the tail
    truncates away the very phrase `is_refusal()` looks for. Keep the last
    ERROR line, cut at the first URL, and only then truncate.
    """
    flat = " ".join((stderr or "").split())
    if not flat:
        return ""
    # The LAST ERROR line stopped the run. Split on the marker: `flat` has no
    # newlines left.
    if "ERROR:" in flat:
        flat = "ERROR:" + flat.rsplit("ERROR:", 1)[1]
    # CUT at the first URL rather than deleting URLs in place: the links are
    # trailing documentation pointers, and excising them leaves noise.
    cut = _URL_RE.search(flat)
    if cut:
        flat = flat[:cut.start()]
    flat = _TRAILING_POINTER_RE.sub("", flat.strip())
    # yt-dlp's `ERROR: [youtube] <id>:` prefix: every caller already names the id.
    flat = _YTDLP_PREFIX_RE.sub("", flat, count=1)
    return " ".join(flat.split())[:limit]


#: NOT YET: the item exists and will be readable later (a `/streams` tab is
#: mostly scheduled premieres).
NOT_YET_MARKERS = (
    "this live event will begin",
    "live event will begin in",
    "premieres in",
    # A stream that is RUNNING. Raised by `fetch_one`, not read off stderr:
    # yt-dlp does not fail on a live video.
    "is still live",
)

#: RESTRICTED: the item needs an entitlement this deployment does not have.
#: Not NOT_YET, because waiting does not help: only a membership on the
#: account whose cookies are mounted does.
RESTRICTED_MARKERS = (
    "join this channel to get access",
    "members-only content",
    "this video is available to this channel's members",
)


def is_not_yet(reason: str) -> bool:
    """Whether this failure is about TIME rather than about anything wrong."""
    low = (reason or "").lower()
    return any(m in low for m in NOT_YET_MARKERS)


def is_restricted(reason: str) -> bool:
    low = (reason or "").lower()
    return any(m in low for m in RESTRICTED_MARKERS)


def classify(reason: str) -> str:
    """-> "refusal" | "not_yet" | "restricted" | "error", one per operator action:

      refusal    about THIS NODE's address or credentials: demote it and try
                 from elsewhere.
      not_yet    about time: ask again after the airdate.
      restricted about an entitlement: waiting will not help.
      error      about the content: a real failure, worth `last_error`.

    Lives in the adapter because reading yt-dlp's stderr is knowledge about
    yt-dlp; `catalog` reaches it by duck-typing.

    Order matters: `not_yet` and `restricted` are checked BEFORE `refusal`, so
    a premiere whose message happens to contain a refusal marker does not take
    a node out of service.
    """
    if is_not_yet(reason):
        return "not_yet"
    if is_restricted(reason):
        return "restricted"
    if is_refusal(reason):
        return "refusal"
    return "error"


def is_refusal(reason: str) -> bool:
    """Whether this failure is about the HOST rather than about the content.

    Deliberately no synthetic preflight: a fixed short probe video reads fine
    from a host that is refused on every long stream of the real archive, so
    the content itself is the probe.
    """
    low = (reason or "").lower()
    return any(m in low for m in REFUSAL_MARKERS)


class YouTubeSource:
    name = "youtube"

    def __init__(self, cfg: dict | None = None):
        self.cfg = cfg or {}
        # what a deployment calls what it takes from YouTube; a caller can
        # still say otherwise for one source
        self.content_type = str(self.cfg.get("content_type") or "video")
        # Warned once, not per call: cataloguing makes one call per video.
        self._warned_cookies = False
        self._warned_jar = False
        self._jar_snapshot: str | None = None

    def handles(self, uri: str) -> bool:
        return "youtube.com" in uri or "youtu.be" in uri

    #: What makes a jar a SESSION. yt-dlp SAVES THE JAR BACK after every call,
    #: and on "these cookies are no longer valid" it writes back the jar
    #: stripped of exactly these names, leaving a file nobody can sign in with.
    SESSION_COOKIES = frozenset({
        "SID", "HSID", "SSID", "APISID", "SAPISID", "LOGIN_INFO",
        "__Secure-1PSID", "__Secure-3PSID"})

    @classmethod
    def session_cookies(cls, text: str) -> set:
        """Which session cookies a Netscape jar carries (tab-separated, NAME in
        field 6; comment and blank lines skipped)."""
        found = set()
        for line in text.splitlines():
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) >= 6 and parts[5] in cls.SESSION_COOKIES:
                found.add(parts[5])
        return found

    def _guard_jar(self, path: str):
        """Keep the last jar that was still signed in, beside the live one.

        The mount is read-write on purpose: yt-dlp refreshes the session. But a
        rotated session comes back with the session cookies GONE, and every
        later call goes out unauthenticated and reads as a bot check. So:
        snapshot while the jar is good, restore when a call empties it. Returns
        what the jar held before the call.
        """
        try:
            text = Path(path).read_text(errors="replace")
        except OSError:
            return set()
        before = self.session_cookies(text)
        if before:
            # IN MEMORY first: the jar is mounted as a single writable FILE in a
            # root-owned directory, so writing a sibling usually fails.
            self._jar_snapshot = text
            try:
                Path(f"{path}.signed-in").write_text(text)
            except OSError:
                pass                    # durable copy is a bonus, not the guard
        return before

    def _restore_jar(self, path: str, before: set) -> None:
        """Put the signed-in jar back if the call just emptied it."""
        if not before:
            return
        try:
            if self.session_cookies(Path(path).read_text(errors="replace")):
                return                  # still signed in: whatever it wrote is fine
        except OSError:
            return
        good = self._jar_snapshot
        if good is None:
            keep = Path(f"{path}.signed-in")
            try:
                good = keep.read_text(errors="replace") if keep.is_file() else None
            except OSError:
                good = None
        if good is None:
            return
        try:
            Path(path).write_text(good)
        except OSError:
            return
        if not self._warned_jar:
            self._warned_jar = True
            print("yt-dlp wrote back a jar with no session cookies and it was "
                  "restored; the YouTube session is rotated or expired and "
                  "needs exporting again", file=sys.stderr)

    def _cookie_args(self) -> list[str]:
        """`--cookies` when there is a usable file, and nothing otherwise.

        Needed on EVERY call, metadata included: cataloguing talks to YouTube
        once per video. The file is CHECKED, not trusted: yt-dlp refuses the
        whole call over a bad path, which looks like a bot check.
        """
        path = str(self.cfg.get("cookies_file") or "").strip()
        if path:
            f = Path(path)
            # READABLE and WRITABLE, not merely present: the container runs as
            # its own uid, and yt-dlp saves the jar back after a request, so a
            # read-only file fails every call.
            if (f.is_file() and f.stat().st_size > 0
                    and os.access(path, os.R_OK | os.W_OK)):
                return ["--cookies", path]
            if not self._warned_cookies:
                self._warned_cookies = True
                print(f"cookies_file is set to {path!r} but there is no usable "
                      f"file there; continuing without a session, which "
                      f"YouTube may refuse from this host", file=sys.stderr)
            return []
        browser = str(self.cfg.get("cookies_from_browser") or "").strip()
        return ["--cookies-from-browser", browser] if browser else []

    def _challenge_args(self) -> list[str]:
        """What YouTube's player challenge needs, on EVERY call, metadata
        included.

        Both a JS runtime (deno, found on PATH) and the remote challenge solver
        are needed; neither alone is enough. `js_runtime` is read with `or`,
        not `.get(key, default)`: the key exists in config.yaml with an empty
        value.
        """
        args = ["--remote-components", "ejs:github"]
        runtime = str(self.cfg.get("js_runtime") or "").strip()
        if runtime:
            args += ["--js-runtimes", runtime]
        return args

    def _ytdlp(self, args: list[str]) -> subprocess.CompletedProcess:
        """Run yt-dlp. ALWAYS captures stdout; echoes progress when asked.

        Progress is a VIEW of the output, not a consumer of it. stderr stays
        SEPARATE, or `ERROR:` lines would corrupt the JSON and id listings
        parsed from stdout.
        """
        cookie_args = self._cookie_args()
        # Every call goes through here, so this is where the jar is protected.
        jar = cookie_args[1] if cookie_args[:1] == ["--cookies"] else ""
        had_session = self._guard_jar(jar) if jar else set()
        cmd = [sys.executable, "-m", "yt_dlp", *args, *cookie_args,
               *self._challenge_args(), "--newline"]
        echo = bool(self.cfg.get("verbose_download", False))
        out: list[str] = []
        last_was_progress = False

        with subprocess.Popen(cmd, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, text=True) as proc:
            for line in proc.stdout:
                out.append(line)
                if not echo:
                    continue
                is_progress = "[download]" in line and "%" in line
                if is_progress:
                    sys.stdout.write("\r\033[K" + line.strip())
                    sys.stdout.flush()
                    last_was_progress = True
                elif "ERROR:" in line or "WARNING:" in line:
                    if last_was_progress:
                        sys.stdout.write("\n")
                        last_was_progress = False
                    print(line.strip())
            err = proc.stderr.read()
            code = proc.wait()
        if jar:
            self._restore_jar(jar, had_session)

        if echo and last_was_progress:
            sys.stdout.write("\n")

        if code != 0:
            tail = reason_of(err, 400)
            print(f"yt-dlp exited {code}: {tail or 'no stderr'}", file=sys.stderr)
        return subprocess.CompletedProcess(cmd, code, stdout="".join(out),
                                           stderr=err or "")

    def resolve(self, uri: str, limit: int | None = None):
        """Yield one item for a video URI, many for a channel or playlist.

        Metadata only. A channel is walked with --flat-playlist first (cheap)
        and each entry then fetched, so a caller can stop early.
        """
        single = VIDEO_RE.search(uri)
        if single and "list=" not in uri:
            item = self._fetch_metadata(uri)
            if item:
                yield item
            return

        min_dur = self.cfg.get("min_duration_s", 0)
        for vid in self.list_ids(uri, limit=limit):
            item = self._fetch_metadata(f"https://www.youtube.com/watch?v={vid}")
            if item and (not min_dur or (item.duration_s or 0) >= min_dur):
                yield item

    @staticmethod
    def uri_for(external_id: str) -> str:
        return f"https://www.youtube.com/watch?v={external_id}"

    def list_entries(self, uri: str, limit: int | None = None) -> list[dict]:
        """The flat listing with what it carries for free: id, title, duration
        and AVAILABILITY, in one call. `upload_date` is not in a flat listing,
        so `published_at` stays unknown until a full read. A failed listing
        raises, as in `list_ids`.

        `availability` is the only reliable way to know an episode is
        members-only (titles miss most of them), and the listing gives it
        without a call per video."""
        args = ["--flat-playlist",
                "--print", "%(id)s\t%(title)s\t%(duration)s\t%(availability)s",
                "--no-warnings"]
        if limit:
            args += ["--playlist-end", str(limit)]
        result = self._ytdlp([*args, uri])
        if result.returncode != 0:
            raise RuntimeError(
                f"yt-dlp could not list {uri}: "
                + (reason_of(result.stderr) or f"exited {result.returncode}"))
        out = []
        for line in (result.stdout or "").splitlines():
            parts = line.rstrip("\n").split("\t")
            if not parts or not parts[0].strip():
                continue
            title = parts[1].strip() if len(parts) > 1 and parts[1].strip() not in ("", "NA") else None
            dur = None
            if len(parts) > 2 and parts[2].strip() not in ("", "NA"):
                try:
                    dur = float(parts[2])
                except ValueError:
                    dur = None
            avail = (parts[3].strip() if len(parts) > 3 else "") or ""
            out.append({"external_id": parts[0].strip(), "title": title,
                        "duration_s": dur,
                        # "NA" means the field was absent, not "public": None,
                        # so nothing reads an absence as a permission.
                        "availability": (avail if avail not in ("", "NA") else None)})
        return out

    def list_ids(self, uri: str, limit: int | None = None) -> list[str]:
        """Just the ids, newest first, in ONE call, so a catalogue drain can
        diff against what it holds before paying for per-entry metadata.
        """
        args = ["--flat-playlist", "--print", "%(id)s", "--no-warnings"]
        if limit:
            args += ["--playlist-end", str(limit)]
        result = self._ytdlp([*args, uri])
        if result.returncode != 0:
            # A failed listing is not an empty channel: returning [] would
            # record a successful walk that found nothing.
            raise RuntimeError(
                f"yt-dlp could not list {uri}: "
                + (reason_of(result.stderr)
                   or f"exited {result.returncode}"))
        return [line.strip() for line in (result.stdout or "").splitlines()
                if line.strip()]

    def fetch_one(self, external_id: str) -> SourceItem | None:
        """Full metadata for one id.

        RAISES when yt-dlp could not answer, and returns None only when it
        answered with something unusable: "could not look" is not "not there".
        """
        uri = f"https://www.youtube.com/watch?v={external_id}"
        result = self._ytdlp(["--dump-single-json", "--no-warnings",
                              "--skip-download", uri])
        if result.returncode != 0:
            raise RuntimeError(
                f"yt-dlp could not read {external_id}: "
                + (reason_of(result.stderr)
                   or f"exited {result.returncode}"))
        item = self._item_from(result.stdout, uri)
        # A RUNNING stream is answered as a success, with the wall clock
        # appended to the title and no duration. `upsert_content` coalesces, so
        # those would stick. Refused as `not_yet`: the next walk gets final
        # metadata.
        if item is not None and (item.metadata or {}).get("is_live"):
            raise RuntimeError(
                f"yt-dlp could not read {external_id}: it is still live, so its"
                " title and duration are not final yet")
        return item

    def _fetch_metadata(self, uri: str) -> SourceItem | None:
        """None on any failure. Kept for `resolve`, which yields what it can."""
        result = self._ytdlp(["--dump-single-json", "--no-warnings",
                              "--skip-download", uri])
        if result.returncode != 0:
            return None
        return self._item_from(result.stdout, uri)

    @staticmethod
    def _item_from(payload: str | None, uri: str) -> SourceItem | None:
        if not (payload or "").strip():
            return None
        try:
            d = json.loads(payload)
        except json.JSONDecodeError:
            return None
        return SourceItem(
            external_id=d.get("id"),
            uri=d.get("webpage_url") or uri,
            title=d.get("title"),
            published_at=_iso(d.get("upload_date")),
            duration_s=d.get("duration"),
            metadata={
                "description": d.get("description"),
                "channel": d.get("channel"),
                "channel_id": d.get("channel_id"),
                "thumbnail": d.get("thumbnail"),
                "view_count": d.get("view_count"),
                "like_count": d.get("like_count"),
                "tags": d.get("tags") or [],
                "was_live": bool(d.get("was_live")),
                # Live RIGHT NOW; `was_live` means the finished video used to
                # be a stream.
                "is_live": bool(d.get("is_live")),
                "chapters": d.get("chapters") or [],
                # What it takes to WATCH this, relative to the asking session:
                # what the HOST can reach, which decides whether to hand the
                # fetch to somebody else.
                "availability": d.get("availability"),
            })

    def media_ext(self) -> str:
        return "mp4" if self.cfg.get("media_kind") == "video" else "m4a"

    def _format_args(self) -> list[str]:
        """yt-dlp selection for the configured media kind.

        Video: avc1 is preferred because it is the one codec present on every
        episode, so quality does not vary by codec. Falls back to any codec at
        the height cap, then to anything at all.
        """
        if self.cfg.get("media_kind") != "video":
            return ["-f", "bestaudio/best", "-x", "--audio-format", "m4a"]
        h = int(self.cfg.get("max_height", 1080))
        codec = self.cfg.get("prefer_codec", "avc1")
        return [
            "-f", (f"bv*[height<={h}][vcodec^={codec}]+ba/"
                   f"bv*[height<={h}]+ba/b[height<={h}]/b"),
            "--merge-output-format", "mp4",
        ]

    def fetch_media(self, item: SourceItem, dest_dir: Path) -> Path | None:
        dest_dir = Path(dest_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)
        out = dest_dir / f"{item.external_id}.{self.media_ext()}"
        if out.exists():
            return out
        args = [
            item.uri, *self._format_args(),
            "--no-overwrites", "--no-warnings",
            "--retries", "infinite", "--fragment-retries", "infinite",
            "--concurrent-fragments", str(self.cfg.get("concurrent_fragments", 4)),
            "-o", str(dest_dir / "%(id)s.%(ext)s"),
        ]
        # cookies and challenge args are added by `_ytdlp`
        self._ytdlp(args)
        return out if out.exists() else None

    def classify(self, reason: str) -> str:
        """The hook `catalog._walk` reaches by duck-typing; see `classify`."""
        return classify(reason)

    @staticmethod
    def external_id_of(uri: str) -> str | None:
        m = VIDEO_RE.search(uri or "")
        return m.group(1) if m else None

    def kind_of(self, uri: str) -> str:
        """'work' for one video, 'catalogue' for anything that lists many. A
        watch url carrying `list=` is a playlist.
        """
        single = VIDEO_RE.search(uri)
        return "work" if (single and "list=" not in uri) else "catalogue"

    def collection_for(self, uri: str) -> Collection | None:
        m = CHANNEL_RE.search(uri)
        if not m:
            return None
        handle = m.group(1)
        return Collection(id=None, title=handle, kind="channel", external_id=handle)
