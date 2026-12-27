"""What work exists, who owns it, and what is ready: derived, never stored.

    engine work   requested by clients as capabilities, executed by engines
                  that pull. The host decides what to hand back, so priority
                  stays one ORDER BY in this module.
    host work     attribution, clustering, identity linking, indexing.
                  Never requested: it triggers itself when its inputs land.
    acquisition   bytes must exist before extraction; a precondition of any
                  media capability, not a position in a sequence.
    retention     a policy applied once every video reader is done, opt-in.

The queue is `run` + `claim_work` + `idx_run_claim`. Units here are computed,
never materialised. `run.stage` values are frozen vocabulary: renaming one
makes every past run invisible and re-runs the archive, so the wire word
(`transcription`) maps onto the ledger word (`transcribe`).

A unit is stale when any dependency finished after it did. A request gates
only first-time work; after that, staleness governs it and re-runs carry
request_id NULL.
"""
import contextlib
import math
import re
import threading
import time

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Any, Iterable

# What a content type carries lives with the content model; what a capability
# reads is declared below. The scheduler joins the two and owns neither.
from .models import ACCOUNT_HELD as _ACCOUNT_HELD
from .models import AUDIO, PAGES, RECUT_KEY, TEXT, VIDEO, carries, media_here


class Scope(str, Enum):
    CONTENT = "content"   # runs once per content, parallel-safe
    CORPUS = "corpus"     # runs over everything at once


@dataclass(frozen=True)
class Variant:
    """How a capability runs over one medium: what it reads, waits for and
    implies there (#49). A content takes the first variant its type carries."""
    needs: str
    after: tuple[str, ...]
    implies: tuple[str, ...] = ()


@dataclass(frozen=True)
class EngineWork:
    """One capability an engine can be handed, in the wire vocabulary."""
    capability: str            # what an engine advertises and a client names
    stage: str                 # the run-ledger value; frozen, see module doc
    after: tuple[str, ...] = ()   # ledger names whose results must have landed
    implies: tuple[str, ...] = () # capabilities a request for this one implies
    # media: the host streams the bytes. segments/transcript: the input is
    # derived from the store and rides the claim response inline.
    input: str = "media"
    # Which medium the capability reads, or None when its input comes from the
    # store. A content type that lacks it makes the unit impossible rather
    # than pending.
    needs: str | None = None
    #: Per medium, in place of `needs`; `after` and `implies` are then the
    #: union of the variants', for the graph, and a content waits on its own.
    variants: tuple[Variant, ...] = ()


@dataclass(frozen=True)
class HostWork:
    """Work the host does on its own results. Never requested."""
    stage: str
    scope: Scope
    after: tuple[str, ...] = ()
    description: str = ""
    #: The least time between two runs of this corpus stage, on top of
    #: `scheduler.corpus_min_interval_s`, for rollups that take minutes and
    #: would otherwise rebuild back to back.
    min_interval_s: float = 0.0
    #: Ledger names whose landing makes this unit stale without being required
    #: to have run. `after` also means "wait for it", which would hold this
    #: stage back forever behind an optional input that is off.
    refreshed_by: tuple[str, ...] = ()


# AUDIO BEFORE VIDEO: declaration order is dispatch order at equal priority,
# and transcription is what makes an episode searchable at all.
ENGINE: tuple[EngineWork, ...] = (
    EngineWork("transcription", "transcribe", after=("ingest",), needs=AUDIO),
    EngineWork("diarization", "diarize", after=("ingest",), needs=AUDIO),
    EngineWork("keyframes", "frames", after=("ingest",), needs=VIDEO),
    EngineWork("faces", "detect_faces", after=("ingest",), needs=VIDEO),
    EngineWork("face_vectors", "embed_faces", after=("detect_faces",),
               implies=("faces",), needs=VIDEO),
    # text_vectors and analysis read attribution's output, which is host work,
    # so they imply the speech capabilities rather than depending on them.
    # `text_vectors` follows `segment`, not `attribute`: a name changing on a
    # segment changes no vector.
    EngineWork("text_vectors", "embed", after=("segment",),
               implies=("transcription", "diarization"), input="segments"),
    EngineWork("frame_vectors", "embed_frames", after=("frames",),
               implies=("keyframes",), needs=VIDEO),
    # VIDEO because this is OCR over keyframes; reading a page image would be a
    # different capability.
    EngineWork("ocr", "ocr_frames", after=("frames",),
               implies=("keyframes",), needs=VIDEO),
    # A document's text with where each passage sits, OCR for a scanned page,
    # then pictures of its pages (#42). Text first: it is what a review reads.
    EngineWork("document_text", "read_document", after=("ingest",), needs=TEXT),
    EngineWork("pages", "pages", after=("ingest",), needs=PAGES),
    EngineWork("analysis", "analyze", after=("attribute",),
               implies=("transcription", "diarization"), input="transcript"),
    # One unit per content carrying all of its spans, not one per section,
    # or each transcript would be sent once per span.
    #
    # Not after `ocr`: audio-only contents never run it and would never be
    # read. `section.basis` records whether on-screen text was used.
    #
    # `section_vectors` before `readings`, and the order matters: `_CAP_ORDER`
    # comes from this tuple and decides which ready seed drains first, and
    # embedding completes work already paid for. After `readings` only: a
    # re-division touches neither a reading nor its vector.
    EngineWork("section_vectors", "embed_sections", after=("readings",),
               implies=("readings",), input="transcript"),
    EngineWork("readings", "readings", after=("sections",),
               implies=("transcription", "diarization"), input="transcript"),
    # What happens in each stretch, as labels from a configured set with a
    # verbatim quote for each. After `readings`, because a reading is what it
    # labels, and late in the tuple: it is paid and shares the daily request
    # cap. Off when `section_activities.labels` is empty. A changed definition
    # is a new `section_activities.version`; the payload hands over only
    # readings not yet labelled under it, so a redo buys only the difference.
    EngineWork("section_activities", "section_activities", after=("readings",),
               implies=("readings",), input="transcript"),
    # A summary of each content built from its readings, paid, one request per
    # content. Off while `content_summaries.version` is empty; a new version
    # and `redo content_summaries` buy it again.
    EngineWork("content_summaries", "content_summaries", after=("readings",),
               implies=("readings",), input="transcript"),
    # Findings by the workspace's own traits (#49): one capability, processed per
    # medium. A video's stretches of about a minute, from the transcript lines
    # and stored keyframes (never the reading, which cannot carry what is on
    # screen); a recording's with no picture, from its lines alone (#51); a
    # document's pages, from their passages and pictures (#47; its
    # pictures land first in the job that reads its text). Paid, so last. Off for
    # a workspace with no traits; the payload hands over only units not yet
    # judged under the current traits. The ledger name stays `moment_traits`.
    EngineWork("trait_findings", "moment_traits",
               after=("segment", "frames", "read_document"),
               implies=("transcription", "diarization", "keyframes", "document_text"),
               input="transcript",
               # AUDIO after VIDEO: a type carrying both is judged with its frames (#51)
               variants=(Variant(VIDEO, ("segment", "frames"), ("transcription", "diarization", "keyframes")),
                         Variant(AUDIO, ("segment",), ("transcription", "diarization")),
                         Variant(TEXT, ("read_document",), ("document_text",)))),
)

BY_CAPABILITY = {e.capability: e for e in ENGINE}

#: Capabilities that spend money on every unit; everything else is local GPU
#: time. A source that names no capabilities is given the free set, never these.
PAID_CAPABILITIES = frozenset({"analysis", "readings", "section_activities",
                               "content_summaries", "trait_findings"})

#: Names a capability had before #49, read as the one it is now, wherever a name
#: comes in: a request (stored or new), an engine's advertisement, a result.
LEGACY_NAMES = {"moment_traits": "trait_findings", "document_traits": "trait_findings"}


def canonical(name: str) -> str:
    return LEGACY_NAMES.get(name, name)


def canonical_params(params: dict | None) -> dict:
    """A request's params under today's capability names, `rerun` included."""
    out: dict = {}
    for k, v in (params or {}).items():
        if k == RERUN and isinstance(v, list):
            out[k] = list(dict.fromkeys(canonical(c) for c in v))
        else:
            out.setdefault(canonical(k), v)
    return out

#: The stages those capabilities run as: what an account stop puts on hold.
PAID_STAGES = tuple(sorted({BY_CAPABILITY[c].stage for c in PAID_CAPABILITIES}))

#: An analyzer answer about the account, not the input: 402 is a prepaid
#: balance that ran out, 429 a daily cap. A search, not a prefix: the engine's
#: words (`analyzer endpoint {url} answered {code}:`) reach the host inside
#: whatever wraps them, and the status inside the endpoint's JSON body counts
#: too. Without this, every content fails in turn, since backoff is per content.
_ACCOUNT_STOP = re.compile(r"analyzer endpoint \S+ answered (402|429)\b"
                           r"|\bcode\\?\"\s*:\s*(402|429)\b")

#: How a run closed by an account stop begins its error. The content did
#: nothing wrong, so it earns no backoff, no source hold and no "failing" mark.
ACCOUNT_HELD = _ACCOUNT_HELD


def account_stop(text) -> int | None:
    """402 or 429 when `text` carries an analyzer's account answer, else None."""
    m = _ACCOUNT_STOP.search(str(text or ""))
    return int(m.group(1) or m.group(2)) if m else None


_HOLD_LOCK = threading.Lock()


def hold_paid(store, status: int, log=print, now: datetime | None = None,
              workspace: str = "") -> list[str]:
    """Put every paid stage of this workspace on hold, because the analyzer
    answered `status`. -> the stages newly held; empty when they all were, so
    the error is logged once.

    The same hold an operator places: it survives a restart, the page shows it,
    and lifting it is a person's decision, because only a person can top up a
    balance."""
    now = now or datetime.now(timezone.utc)
    stamp = now.strftime("%Y-%m-%d %H:%M:%S")
    # read and write as one step: results land on several threads at once,
    # and two that both saw the stages unheld would both log
    with _HOLD_LOCK:
        holds = dict(store.workspace_metadata().get("holds") or {})
        new = [stage for stage in PAID_STAGES if stage not in holds]
        if not new:
            return []
        for stage in new:
            holds[stage] = f"{stamp}, the analyzer answered {status}"
        store.set_workspace_metadata({"holds": holds})
    where = f"/api/{workspace}/admin/release-paid" if workspace else "admin/release-paid"
    getattr(log, "error", log)(
        f"[dispatch] PAID WORK HELD{' in ' + workspace if workspace else ''}: "
        f"the analyzer answered {status} at {stamp} UTC. Nothing paid ("
        f"{', '.join(PAID_STAGES)}) is offered until POST {where} releases it.")
    return new


def free_capabilities() -> tuple[str, ...]:
    """Every capability that costs nothing but electricity and does not wait
    on one that costs money: the standing instruction a source gets when it
    is given none."""
    def paid_or_waits(w) -> bool:
        return w.capability in PAID_CAPABILITIES or any(i in PAID_CAPABILITIES for i in w.implies)
    return tuple(w.capability for w in ENGINE if not paid_or_waits(w))


def not_asked(capabilities, content_type: str | None = None) -> list[str]:
    """The free capabilities a source does not ask for, viable for its type."""
    have = set(expand(capabilities or []))
    return sorted(c for c in free_capabilities()
                  if c not in have and (content_type is None or viable(c, content_type)))
#: What a capability must leave behind for "it ran" to mean "it worked".
#: Only the ones whose absence is unambiguous: a keyframe pass over a video
#: always writes keyframes.
ARTEFACT_OF = {"keyframes": "keyframe"}

#: Media whose container cannot hold a video stream, judged by the key's
#: suffix (what `compact_media` writes) in place of probing the file.
AUDIO_ONLY_SUFFIXES = (".m4a", ".opus", ".flac", ".mp3", ".ogg", ".wav", ".aac")


def audio_only(media_key: str | None) -> bool:
    return bool(media_key) and media_key.lower().endswith(AUDIO_ONLY_SUFFIXES)


def viable(capability: str, content_type: str | None) -> bool:
    """Can this capability ever run over this kind of content?

    Joins `EngineWork.needs` (what the capability reads) with `models.carries`
    (what the type holds). Declared, not probed: whether one particular content
    carries a video stream is not known here.

    An unknown type is viable: a queue that silently drops work for a newly
    added type is worse.
    """
    work = BY_CAPABILITY.get(canonical(capability))
    if work is None or (work.needs is None and not work.variants):
        return True                     # input derived from the store, not a file
    held = carries(content_type)
    if held is None:
        return True                     # unlearned kind, not an unusable one
    if work.variants:
        return any(v.needs in held for v in work.variants)
    return work.needs in held


def after_for(stage: str, content_type: str | None) -> tuple[str, ...]:
    """What a stage waits for over one content: its medium's variant's, or the
    stage's own when it has none."""
    work = BY_ENGINE_STAGE.get(stage)
    held = carries(content_type)
    if work is not None and work.variants and held is not None:
        for v in work.variants:
            if v.needs in held:
                return v.after
    return AFTER[stage]


BY_ENGINE_STAGE = {e.stage: e for e in ENGINE}
_CAP_ORDER = {e.capability: i for i, e in enumerate(ENGINE)}

# Ordered: earlier entries drain first. The product path (attribute -> index)
# outranks enrichment, and retention runs early so the disk frees as soon as
# every video reader is done with an episode.
DERIVATIONS: tuple[HostWork, ...] = (
    # After `describe`: the chapter markers come from the source metadata, so a
    # publisher adding chapters later re-runs this stage.
    HostWork("chapters", Scope.CONTENT, after=("describe",),
             description="episode structure from the source's chapter markers"),
    HostWork("cluster", Scope.CORPUS, after=("diarize",),
             description="link per-content voices into global clusters"),
    HostWork("build_prints", Scope.CORPUS, after=("label",),
             description="per-entity, per-era voiceprints from labelled turns"),
    # Cutting and naming are two stages: `segment` reads words and turns only,
    # so a label (which re-runs `attribute`) rewrites claims and never a boundary.
    HostWork("segment", Scope.CONTENT, after=("transcribe", "diarize"),
             description="words x turns -> segments, cut by voice"),
    # Refreshed by the prints, not after them: there are none until a person
    # names a voice, and until this has run nothing can be searched.
    HostWork("attribute", Scope.CONTENT,
             after=("segment",), refreshed_by=("build_prints",),
             description="segments x turns x prints -> speaker claims"),
    HostWork("vote_clusters", Scope.CORPUS,
             after=("cluster", "cluster_faces", "build_prints", "build_faceprints",
                    "attribute", "identify_faces", "label"),
             description="vote every cluster once, for review and settle_by_vote"),
    HostWork("settle_by_vote", Scope.CORPUS, after=("vote_clusters",),
             description="settle flagged names where a whole cluster votes one person"),
    HostWork("entity_stats", Scope.CORPUS, after=("attribute",),
             description="recompute what a person page reads: hours, years, presence, company"),
    # Not folded into entity_stats: the ranked stretches also move when a
    # reading lands, which touches no assertion.
    HostWork("entity_readings", Scope.CORPUS, after=("attribute", "readings"),
             description="recompute the stretches each entity is most part of"),
    # After `transcribe` (the lines) and `attribute` (who said each one).
    HostWork("entity_mentions", Scope.CORPUS, after=("transcribe", "attribute"),
             description="find where each entity is named in the speech"),
    # How often each word is said per content and by whom. A full build takes
    # minutes over the whole archive, so at most every six hours.
    HostWork("word_counts", Scope.CORPUS, after=("transcribe", "attribute"),
             description="count each word per episode and per speaker",
             min_interval_s=6 * 3600.0),
    HostWork("cluster_faces", Scope.CORPUS, after=("embed_faces",),
             description="link per-content faces into global clusters"),
    HostWork("link_identities", Scope.CORPUS,
             after=("cluster_faces", "attribute"),
             description="propose names for face clusters from attributed speech"),
    HostWork("build_faceprints", Scope.CORPUS, after=("label",),
             description="per-entity, per-era faceprints from labelled tracks"),
    HostWork("identify_faces", Scope.CONTENT,
             after=("detect_faces", "embed_faces", "build_faceprints"),
             description="name face tracks from the face gallery"),
    # Before `index`: declaration order is dispatch order, and this unit takes
    # seconds where an `index` unit takes minutes. After `sections` directly as
    # well as `readings`, because a re-division carries readings across without
    # buying any and the free re-index must not queue behind a paid stage.
    # After `attribute`: the document says who was heard in the span.
    # Not after `identify_faces`: audio-only contents never run it, and their
    # readings would never be indexed. Refreshed by `section_activities`, not
    # after it: labels re-index the content, but a content never labelled must
    # still be searchable.
    HostWork("index_readings", Scope.CONTENT,
             after=("sections", "readings", "attribute"),
             description="push the readings into the search index, as words",
             refreshed_by=("section_activities",)),
    # Before `index`, like index_readings. After `chapters` so a caption can
    # name the chapter it fell in.
    HostWork("index_onscreen", Scope.CONTENT, after=("ocr_frames", "chapters"),
             description="push what was written on screen into the search index"),
    HostWork("index", Scope.CONTENT, after=("attribute",),
             description="push the read model into the search index"),
    # After `embed`: the seam search reads stored text vectors. Without them an
    # over-long span divides at a sentence end instead of the least-alike one.
    HostWork("sections", Scope.CONTENT, after=("segment", "embed", "chapters"),
             description="divide a content into spans you can search for what happened"),
)

# Depends on every stage that reads video: adding a video capability WITHOUT
# adding it here means retention can delete the source before it has run.
RETENTION = HostWork(
    "retain", Scope.CONTENT,
    after=("frames", "transcribe", "diarize", "detect_faces"),
    description="keep audio + keyframes, discard source video (opt-in)")

# Acquisition's ledger name: every extraction waits on `ingest` rows. Fetching
# bytes is a precondition resolved by the service, not a stage.
ACQUISITION_STAGE = "ingest"

#: A ledger name, not a unit: the walk or the dispatch surface records it when
#: the source was read for one content's metadata, so `chapters` can depend on
#: it and the ordinary staleness rule re-runs it when chapters change.
DESCRIBE_STAGE = "describe"

HOST_BY_NAME = {w.stage: w for w in (*DERIVATIONS, RETENTION)}

# Every ledger name's scope, for dependency lookups. `label` is written by the
# review surface; a ledger name, not a unit.
LEDGER_SCOPE: dict[str, Scope] = {
    ACQUISITION_STAGE: Scope.CONTENT,
    DESCRIBE_STAGE: Scope.CONTENT,
    "label": Scope.CORPUS,
    **{e.stage: Scope.CONTENT for e in ENGINE},
    **{w.stage: w.scope for w in (*DERIVATIONS, RETENTION)},
}

AFTER: dict[str, tuple[str, ...]] = {
    ACQUISITION_STAGE: (),
    DESCRIBE_STAGE: (),
    "label": ("cluster",),
    **{e.stage: e.after for e in ENGINE},
    **{w.stage: w.after for w in (*DERIVATIONS, RETENTION)},
}


#: What else makes a stage stale, beyond `AFTER`, without being waited for.
REFRESHED: dict[str, tuple[str, ...]] = {
    w.stage: w.refreshed_by for w in (*DERIVATIONS, RETENTION) if w.refreshed_by}


def dependents(stage_name: str) -> list[str]:
    """Ledger names that go stale when `stage_name` re-runs. Transitive."""
    out, frontier = [], [stage_name]
    while frontier:
        current = frontier.pop()
        for name, after in AFTER.items():
            if (current in after or current in REFRESHED.get(name, ())) and name not in out:
                out.append(name)
                frontier.append(name)
    return out


def capability_names() -> set[str]:
    """Every capability a request may name."""
    return set(BY_CAPABILITY)


#: params key: the capabilities a request runs again even where they have run.
RERUN = "rerun"


def _after(finished: str, created) -> bool:
    """finished at or after created, both store timestamps (sqlite text, or a
    Postgres time with its offset), read as UTC; stored to the second, so the
    same second counts. No creation time: satisfied."""
    if not created:
        return True

    def utc(v) -> datetime:
        d = v if isinstance(v, datetime) else datetime.fromisoformat(str(v).replace("Z", "+00:00"))
        return d.astimezone(timezone.utc).replace(tzinfo=None) if d.tzinfo else d
    return utc(finished) >= utc(created)


def validate_request(capabilities, params=None) -> tuple[list[str], dict]:
    """Normalise what a client asked for, or raise ValueError saying why.
    Returns (capabilities, params), duplicates removed, order preserved.
    """
    known = capability_names()
    caps = list(dict.fromkeys(canonical(c) for c in (capabilities or [])))
    if not caps:
        raise ValueError("a request must name at least one capability")
    unknown = sorted(set(caps) - known)
    if unknown:
        raise ValueError(
            f"unknown capabilities: {', '.join(unknown)}. "
            f"known: {', '.join(sorted(known))}")
    params = canonical_params(params)
    rerun = params.get(RERUN)
    if rerun is not None:
        if not isinstance(rerun, list) or not all(isinstance(r, str) for r in rerun):
            raise ValueError(f"params.{RERUN} is a list of capability names")
        outside = sorted(set(rerun) - set(expand(caps)))
        if outside:
            raise ValueError(f"{RERUN} names capabilities this request does not ask for: "
                             f"{', '.join(outside)}")
    # A param for an unrequested capability would silently do nothing.
    stray = sorted(set(params) - set(caps) - {RERUN})
    if stray:
        raise ValueError(
            "params for capabilities that were not requested: "
            f"{', '.join(stray)}")
    return caps, params


def expand(capabilities: Iterable[str]) -> list[str]:
    """Dependency closure over the capability graph, order preserved. Crosses
    host work: text_vectors implies the speech capabilities that feed
    attribution.
    """
    out: list[str] = []
    frontier = [canonical(c) for c in capabilities]
    while frontier:
        cap = frontier.pop(0)
        if cap in out:
            continue
        out.append(cap)
        frontier.extend(BY_CAPABILITY[canonical(cap)].implies)
    return sorted(out, key=_CAP_ORDER.__getitem__)


@dataclass(frozen=True)
class EngineUnit:
    """One claimable piece of engine work."""
    capability: str
    stage: str
    content_id: int
    input: str
    priority: int = 0
    request_id: int | None = None
    params: dict = field(default_factory=dict)
    reason: str = ""


@dataclass(frozen=True)
class Work:
    """One unit the host itself can execute now."""
    stage: str
    content_id: int | None = None      # None for corpus-wide stages
    reason: str = ""                   # why it is pending, for an operator


def failing_now(store, failed: "list | None" = None) -> set:
    """{(content_id, stage)} that have failed since they last succeeded.

    Read by the worker and handed to the planner, like `cooling_off`. A stage
    whose input just failed must not run: the ledger still holds that input's
    last success, which looks current, so without this a stage would combine a
    new input with a stale one.
    """
    rows = failed if failed is not None else store.failed_runs()
    return {(cid, stage) for cid, stage, n, _last in rows if n}


def cooling_off(store, cfg, now: datetime | None = None, failed: "list | None" = None) -> dict:
    """{(content_id, stage): (retry_not_before, n, delay)} for failed work
    whose hold is still in force.

    Spaces retries out exponentially; never gives up. Shared by dispatch and
    both workers. Only live holds are returned, because every consumer checks
    membership: an expired entry would turn the backoff into a permanent ban.
    """
    section = cfg.section("scheduler")
    base = float(section.get("retry_base_s", 60))
    cap = float(section.get("retry_max_s", 3600))
        # naive UTC, to compare against the stores' datetime('now')
    now = now or datetime.now(timezone.utc).replace(tzinfo=None)
    out = {}
    for content_id, stage, n, last_failed in (failed if failed is not None else store.failed_runs()):
        if not last_failed:
            continue
        delay = min(base * (2 ** max(0, n - 1)), cap)
        try:
            last = datetime.strptime(last_failed, "%Y-%m-%d %H:%M:%S")
        except (TypeError, ValueError):
            continue
        not_before = last + timedelta(seconds=delay)
        if now < not_before:
            out[(content_id, stage)] = (not_before, n, delay)
    return out


#: What an engine says when a failure is about this input and will recur until
#: the input changes. The text is the engine's own, and a check asserts it
#: still says so: a reworded message would silently turn this rule off.
REFUSAL_MARKERS = ("gemini refused the prompt (", "will not pass on a retry")


def refused(store, cfg, now: datetime | None = None) -> dict:
    """{(content_id, stage): refused_at} for units whose latest run was a
    refusal of their input, inside the hold window.

    A paid capability refused on its input is refused (and possibly billed)
    again on the same input, and the unit backoff caps at an hour. These are
    not offered until something they are made from has run again since, or
    the window (`scheduler.refused_hold_s`) lapses: the real lever is the
    engine's safety setting, which the host cannot see."""
    hold = float(cfg.section("scheduler").get("refused_hold_s", 7 * 86400) or 0)
    if hold <= 0:
        return {}
    now = now or datetime.now(timezone.utc).replace(tzinfo=None)
    since = (now - timedelta(seconds=hold)).strftime("%Y-%m-%d %H:%M:%S")
    return {(cid, stage): at for cid, stage, at, error in store.latest_failures(since)
            if error and any(m in error for m in REFUSAL_MARKERS)}


def source_cooling(store, cfg, now: datetime | None = None, failed: "list | None" = None) -> dict:
    """{stage: (probe_content_id, n_held, not_before)}: a hold on the source.

    `cooling_off` holds a unit, which is wrong when the source refuses this
    address for everyone: every content would rediscover it independently.
    Once enough contents fail a stage, one probe is let through per interval,
    so the first success releases everyone. Content that has never failed is
    not held at all.
    """
    section = cfg.section("scheduler")
    floor = int(section.get("source_fail_contents", 10) or 0)
    if floor <= 0:
        return {}
    wait = float(section.get("source_retry_s", 1800) or 0)
    now = now or datetime.now(timezone.utc).replace(tzinfo=None)

    by_stage: dict[str, list[tuple]] = {}
    for content_id, stage, n, last_failed in (failed if failed is not None else store.failed_runs()):
        if content_id is None or not last_failed:
            continue
        by_stage.setdefault(stage, []).append((last_failed, content_id, n))

    out = {}
    for stage, rows in by_stage.items():
        if len(rows) < floor:
            continue                      # not a source problem, just units
        rows.sort()                       # oldest failure first: it probes
        _oldest, probe, _n = rows[0]
        newest = max(r[0] for r in rows)
        try:
            last = datetime.strptime(newest, "%Y-%m-%d %H:%M:%S")
        except (TypeError, ValueError):
            continue
        not_before = last + timedelta(seconds=wait)
        # Live holds only, as in `cooling_off`: every consumer checks
        # membership, so an expired entry left here would be a permanent ban.
        if now < not_before:
            out[stage] = (probe, len(rows) - 1, not_before)
    return out


#: How long a coverage read is believed. The aggregate takes seconds, a planner
#: is built on every pass, and the number moves only when a label lands.
COVERAGE_TTL_S = 120.0
_COVERAGE: "dict[object, tuple[float, dict]]" = {}
_COVERAGE_LOCK = threading.Lock()


def _coverage_cached(store) -> dict:
    """{content_id: share of its speech that carries a name}, briefly held.

    Keyed on the store's workspace, since the planner is rebuilt per pass. A
    store with no workspace id is not cached: `id(store)` is no key, because
    CPython reuses the address of a collected object.
    """
    if not hasattr(store, "coverage_by_content"):
        return {}
    key = getattr(store, "workspace_id", None)
    if key is None:
        return store.coverage_by_content()
    now = time.monotonic()
    with _COVERAGE_LOCK:
        hit = _COVERAGE.get(key)
        if hit is not None and now - hit[0] < COVERAGE_TTL_S:
            return hit[1]
    got = store.coverage_by_content()
    with _COVERAGE_LOCK:
        _COVERAGE[key] = (now, got)
    return got


def _by_capability(rows) -> dict:
    """{capability: its rows} from `(capability, content, coverage, bar)` rows."""
    out: dict = {}
    for row in rows:
        out.setdefault(row[0], []).append(row)
    return out


class Scheduler:
    """Decides what is runnable and in what order. No side effects and no
    model imports, so an API request handler and the background workers can
    both call it and get the same answer. Claiming is the queue port's job."""

    def __init__(self, store, can_sign=None, corpus_min_interval_s: float = 0.0,
                 now=None, corpus_settle: dict | None = None,
                 holds: "set[str] | None" = None,
                 min_coverage: dict | None = None):
        self.store = store
        # {capability: the share of a content's speech that must carry a name
        # before that capability is offered for it}. For `readings` this is a
        # spending gate: a reading of an episode with unnamed speakers is a
        # worse artefact for the same price. Held, never dropped: coverage
        # rises as the operator labels.
        self.min_coverage: dict[str, float] = {
            str(k): float(v) for k, v in (min_coverage or {}).items()
            if float(v) > 0}
        self._coverage: dict | None = None
        # Stages the operator has put on hold: never offered, to the host, an
        # engine or a fetch, until lifted. Distinct from backoff (a failed unit)
        # and the settle window (an inflow still landing).
        self.holds: set[str] = set(holds or ())
        # A corpus stage that ran within this interval is not offered again
        # until it lapses, so a review session's labels coalesce into one
        # re-derivation instead of one per label. Zero disables it.
        self.corpus_min_interval_s = float(corpus_min_interval_s or 0.0)
        # A stage that re-derives the whole archive waits for its inputs to
        # stop arriving. {stage: {settle_s, max_stale_s}}.
        self.corpus_settle = dict(corpus_settle or {})
        #: `latest_human_touch` per modality, read at most once per planner
        self._touched: dict[str, str | None] = {}
        self._keys: dict[int, str | None] = {}
        self._artefacts: dict[str, set] = {}
        self._recut: set | None = None
        self._now = now or (lambda: datetime.now(timezone.utc))
        # Whether this process can sign for the media bucket. Injected, not
        # imported: `storage` pulls boto3, and this module stays cheap enough
        # for a request handler. Defaults to "cannot sign", the safe direction:
        # wrong that way a content is re-fetched; wrong the other way it is
        # never fetched at all.
        self._can_sign = can_sign or (lambda: False)
        # filled by _run_times; declared here so _dep_state never reads a stale one
        self._newest_content_stage: dict[str, str] = {}
        #: seconds spent per part of a plan, and rows read one query at a time,
        #: so a slow claim can say where its time went (#44)
        self.spent: dict[str, float] = {}
        self.reads: dict[str, int] = {}
        # Read once per planner: a claim plans engine work and then fetching
        # over the same ledger, and nothing it reads changes in between (#44).
        self._runs: "tuple[dict, dict] | None" = None
        self._failed_rows: "list | None" = None
        self._request_rows: "list[dict] | None" = None
        self._type_map: "dict[int, str] | None" = None
        self._contents: "dict | None" = None
        self._acquisition: "list | None" = None

    def failed(self) -> list:
        """`store.failed_runs()`, read once per planner."""
        if self._failed_rows is None:
            self._failed_rows = list(self.store.failed_runs())
        return self._failed_rows

    def _types(self) -> dict:
        if self._type_map is None:
            self._type_map = self.store.content_types()
        return self._type_map

    @contextlib.contextmanager
    def _timed(self, part: str):
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.spent[part] = self.spent.get(part, 0.0) + time.perf_counter() - t0

    def _run_times(self) -> tuple[dict, dict]:
        """(per-content latest finished run, corpus-wide latest finished run).

        Also memoises, per stage, the newest finish across all content: what a
        corpus-scoped unit needs to know about a content-scoped dependency.
        Read once per planner.
        """
        if self._runs is not None:
            return self._runs
        per_content: dict[tuple[int, str], str] = {}
        corpus: dict[str, str] = {}
        newest: dict[str, str] = {}
        for cid, stage, finished in self.store.completed_runs():
            if not finished:
                continue
            if cid is None:
                if finished > corpus.get(stage, ""):
                    corpus[stage] = finished
            else:
                key = (cid, stage)
                if finished > per_content.get(key, ""):
                    per_content[key] = finished
                if finished > newest.get(stage, ""):
                    newest[stage] = finished
        self._newest_content_stage = newest
        self._runs = (per_content, corpus)
        return self._runs

    def _dep_failing(self, stage: str, cid: int | None, failing: set) -> bool:
        """Is one of this stage's inputs broken right now?

        Staleness reads a dependency's last success, which cannot tell a
        success from before the input changed from a current one. The stage's
        own failure is `cooling_off`'s concern, not this.
        """
        if not failing:
            return False
        for d in self._after(stage, cid):
            key = (cid, d) if LEDGER_SCOPE[d] is Scope.CONTENT else (None, d)
            if key in failing:
                return True
        return False

    def _dep_state(self, stage: str, cid: int | None,
                   per_content: dict, corpus: dict) -> tuple[bool, str, list[str]]:
        """(every dependency has landed, newest dependency time, missing).

        Every dependency must have run at least once: a dependency that never
        ran contributes "", which would silently lose the max().
        """
        def landed(d: str) -> str:
            if LEDGER_SCOPE[d] is not Scope.CONTENT:
                return corpus.get(d, "")
            if cid is not None:
                return per_content.get((cid, d), "")
            # "has this content-scoped stage run anywhere", from the map
            # _run_times already built
            return self._newest_content_stage.get(d, "")

        deps_done, newest, missing = True, "", []
        for d in self._after(stage, cid):
            dep_time = landed(d)
            if not dep_time:
                deps_done = False
                missing.append(d)
            newest = max(newest, dep_time)
        # moves the newest time only: one that never ran is nothing to be stale against
        for d in REFRESHED.get(stage, ()):
            newest = max(newest, landed(d))
        return deps_done, newest, missing


    def _after(self, stage: str, cid: int | None) -> tuple[str, ...]:
        """What `stage` waits for over this content, by its medium (#49)."""
        if cid is None:
            return AFTER[stage]
        return after_for(stage, self._types().get(cid))

    def _requests(self) -> list[dict]:
        """Every stored request, scope decoded, minus excluded content (a
        content is banned, never deleted, so its id stays in a request's
        frozen scope). Read once per planner."""
        if self._request_rows is not None:
            return self._request_rows
        allowed = set(self.store.all_content_ids())
        out = []
        for row in self.store.list_requests(limit=500):
            got = self.store.get_request(row["id"])
            self.reads["request"] = self.reads.get("request", 0) + 1
            if got:
                if got.get("content_ids"):
                    got["content_ids"] = [c for c in got["content_ids"] if c in allowed]
                # a request stored before #49 named the capabilities as they were then
                got["capabilities"] = list(dict.fromkeys(canonical(c) for c in got.get("capabilities") or []))
                got["params"] = canonical_params(got.get("params"))
                out.append(got)
        self._request_rows = out
        return out

    @staticmethod
    def _satisfied_for(request: dict, latest: str, capability: str | None = None) -> bool:
        """Has this unit run, as far as this request is concerned?

        A request gates first-time work only; afterwards staleness governs, and
        `redo` re-runs a current unit. Except a request with params for the
        capability, or naming it in `rerun`: it asks for something a past run may
        not have done, so only a run finished after it was made satisfies it.
        Monotone either way, so a complete request stays complete.
        """
        if not latest:
            return False
        params = request.get("params") or {}
        if capability and (params.get(capability) or capability in (params.get(RERUN) or ())):
            return _after(latest, request.get("created_at"))
        return True

    def request_states(self, request: dict, limit: int | None = None) -> list[dict]:
        """Per content of a request, each expanded capability's state: done,
        pending, failed (lately, with no success since) or not_viable."""
        per_content, _corpus = self._run_times()
        types = self._types()
        failing = {(cid, stage) for cid, stage, _n, _at in self.failed()}
        caps = expand(request["capabilities"])
        out = []
        for cid in (request.get("content_ids") or [])[:limit]:
            states = {}
            for cap_name in caps:
                stage = BY_CAPABILITY[cap_name].stage
                if not viable(cap_name, types.get(cid)):
                    states[cap_name] = "not_viable"
                elif self._satisfied_for(request, per_content.get((cid, stage), ""), cap_name):
                    states[cap_name] = "done"
                else:
                    states[cap_name] = "failed" if (cid, stage) in failing else "pending"
            out.append({"content_id": cid, "capabilities": states})
        return out

    def request_progress(self, request: dict) -> dict:
        """{units, satisfied, complete} for one decoded request."""
        per_content, corpus = self._run_times()
        types = self._types()
        total = satisfied = 0
        for cap_name in expand(request["capabilities"]):
            work = BY_CAPABILITY[cap_name]
            for cid in request.get("content_ids") or []:
                # impossible units are not counted, or the request never completes
                if not viable(cap_name, types.get(cid)):
                    continue
                total += 1
                latest = per_content.get((cid, work.stage), "")
                _done, newest, _m = self._dep_state(work.stage, cid,
                                                    per_content, corpus)
                if self._satisfied_for(request, latest, cap_name):
                    satisfied += 1
        return {"units": total, "satisfied": satisfied,
                "complete": satisfied == total}


    def engine_plan(self, supported: set[str] | None = None,
                    cooling: dict | None = None,
                    source_held: dict | None = None,
                    refused: dict | None = None,
                    ) -> tuple[list[EngineUnit], dict[tuple[int, str], EngineUnit]]:
        """(dispatchable seeds in order, every wanted unit by (content, capability)).

        Seeds are claimable now: dependencies landed, not satisfied, not
        cooling off. The full wanted map lets dispatch bundle a unit whose only
        missing dependencies ride in the same job.

        Two sources: requests introduce work that has never run; anything that
        has run re-offers itself when a dependency re-ran, with request_id None.
        """
        with self._timed("runs"):
            per_content, corpus = self._run_times()
        cooling = cooling or {}
        types = self._types()
        seeds: list[EngineUnit] = []
        wanted: dict[tuple[int, str], EngineUnit] = {}
        #: what this pass held back for coverage, so a page can say why
        self.held_for_coverage: list[tuple[str, int, float, float]] = []

        # A hold on the source, for engine work as well as fetching: when a
        # stage fails across many contents, one content that has failed is
        # offered per interval and the rest wait for its answer.
        source_held = source_held or {}
        refused = refused or {}
        with self._timed("failures"):
            ever_failed = ({(cid, stage) for cid, stage, n, _w in self.failed() if n}
                           if source_held else set())

        def offer(unit: EngineUnit, ready: bool, newest: str = ""):
            key = (unit.content_id, unit.capability)
            if key in wanted:
                return                      # first offer wins; they are sorted
            wanted[key] = unit
            if not ready or (unit.content_id, unit.stage) in cooling:
                return
            held = source_held.get(unit.stage)
            if held and (unit.content_id, unit.stage) in ever_failed and unit.content_id != held[0]:
                return
            # refused on this input, and nothing it is made from has run since
            at = refused.get((unit.content_id, unit.stage))
            if at and not (newest and newest > at):
                return
            seeds.append(unit)

        with self._timed("requests"):
            requests = sorted(self._requests(),
                              key=lambda r: (-int(r.get("priority") or 0),
                                             r.get("created_at") or "",
                                             r.get("id") or 0))
        t_loop = time.perf_counter()
        for req in requests:
            for cap_name in expand(req["capabilities"]):
                work = BY_CAPABILITY[cap_name]
                if supported is not None and cap_name not in supported:
                    continue
                for cid in req.get("content_ids") or []:
                    # impossible, not pending: no engine could ever finish it
                    if not viable(cap_name, types.get(cid)):
                        continue
                    # Not yet, rather than never: waits for labelling to bring
                    # the content over the coverage bar.
                    if self._under_coverage(cap_name, cid) is not None:
                        continue
                    latest = per_content.get((cid, work.stage), "")
                    done, newest, _m = self._dep_state(work.stage, cid,
                                                       per_content, corpus)
                    if self._satisfied_for(req, latest, cap_name):
                        continue
                    offer(EngineUnit(cap_name, work.stage, cid, work.input,
                                     priority=int(req.get("priority") or 0),
                                     request_id=req["id"],
                                     params=dict((req.get("params") or {})
                                                 .get(cap_name) or {}),
                                     reason=f"request {req['id']}"),
                          ready=done, newest=newest)

        content_ids = self.store.all_content_ids()
        #: What the workspace's sources stand for, expanded through `implies`.
        standing: set[str] = set()
        for src in (self.store.list_sources(include_paused=False) or ()):
            standing |= set(expand(src.get("capabilities") or []))
        for work in ENGINE:
            if supported is not None and work.capability not in supported:
                continue
            if work.stage in self.holds:
                continue
            for cid in content_ids:
                if not viable(work.capability, types.get(cid)):
                    continue
                if self._under_coverage(work.capability, cid) is not None:
                    continue
                latest = per_content.get((cid, work.stage), "")
                done, newest, _m = self._dep_state(work.stage, cid,
                                                   per_content, corpus)
                if not latest:
                    # Never run: a source carrying capabilities is a standing
                    # instruction, including for content admitted before the
                    # capability was added. The union across sources, since
                    # nothing records which source a content came from.
                    if work.capability in standing:
                        offer(EngineUnit(work.capability, work.stage, cid,
                                         work.input,
                                         reason="its source asks for it"),
                              ready=done, newest=newest)
                    continue
                if done and newest > latest:
                    offer(EngineUnit(work.capability, work.stage, cid,
                                     work.input,
                                     reason="stale: a dependency re-ran"),
                          ready=True, newest=newest)
        self.spent["planning"] = self.spent.get("planning", 0.0) + time.perf_counter() - t_loop

        seeds.sort(key=lambda u: (-u.priority, _CAP_ORDER[u.capability]))
        return seeds, wanted

    def _under_coverage(self, capability: str, content_id: int) -> "float | None":
        """This content's coverage when it is under the capability's bar, else
        None; the hold is recorded so it can be reported."""
        bar = self.min_coverage.get(capability)
        if not bar:
            return None
        if self._coverage is None:
            self._coverage = _coverage_cached(self.store)
        got = self._coverage.get(int(content_id))
        # Absent means no speech to name: a silent content is not "0% named".
        if got is None or got >= bar:
            return None
        # Once per (capability, content): both offer sites in `engine_plan` call this.
        row = (capability, int(content_id), got, bar)
        if row not in self.held_for_coverage:
            self.held_for_coverage.append(row)
        return got

    def bundle(self, seed: EngineUnit,
               wanted: dict[tuple[int, str], EngineUnit],
               supported: set[str] | None = None,
               cooling: dict | None = None) -> list[EngineUnit]:
        """Every wanted media unit of the seed's content that can ride the
        seed's job: already dispatchable, or waiting only on stages that are
        themselves in the job. One media transfer, one extract pass, N run rows.

        `cooling` is honoured here too: `wanted` includes cooling units, and
        without this a unit failing every attempt would ride along on a
        sibling's job forever.
        """
        if seed.input != "media":
            return [seed]                  # payload inputs travel alone
        per_content, corpus = self._run_times()
        cooling = cooling or {}
        cid = seed.content_id
        job = {seed.stage: seed}
        grew = True
        while grew:
            grew = False
            for (ucid, cap), unit in wanted.items():
                if ucid != cid or unit.stage in job or unit.input != "media":
                    continue
                if supported is not None and cap not in supported:
                    continue
                if (cid, unit.stage) in cooling:
                    continue
                done, _newest, missing = self._dep_state(
                    unit.stage, cid, per_content, corpus)
                if done or all(m in job for m in missing):
                    job[unit.stage] = unit
                    grew = True
        return sorted(job.values(), key=lambda u: _CAP_ORDER[u.capability])


    def acquisition_ready(self, cooling: dict | None = None,
                          source_held: dict | None = None) -> list[Work]:
        """Content an incomplete request needs bytes for and has none.

        Gated on being wanted: only a request naming a media capability makes
        the fetch happen. Planned once per planner: a claim may look for a
        fetch twice.
        """
        if ACQUISITION_STAGE in self.holds:
            return []
        if self._acquisition is not None:
            return list(self._acquisition)
        with self._timed("fetch runs"):
            per_content, corpus = self._run_times()
        cooling = cooling or {}
        # A hold on the source: only the longest-waiting content that has
        # failed before is offered; content that never failed is untouched.
        held = (source_held or {}).get(ACQUISITION_STAGE)
        probe, _n_held, _until = held if held else (None, 0, None)
        ever_failed = {cid for cid, stage, _n, when in self.failed()
                       if stage == ACQUISITION_STAGE and when} if held else set()
        types = self._types()
        # A workspace whose desk plays its own recordings keeps their video:
        # `retain` is held there, and media already compacted to audio is
        # fetched again, below, once.
        keep_video = bool(self.store.workspace_metadata().get("keep_video"))
        out, seen = [], set()
        with self._timed("fetch requests"):
            requests = self._requests()
        t_loop = time.perf_counter()
        for req in requests:
            caps = expand(req["capabilities"])
            if not any(BY_CAPABILITY[c].input == "media" for c in caps):
                continue
            for cid in req.get("content_ids") or []:
                if cid in seen or (cid, ACQUISITION_STAGE) in cooling:
                    continue
                if held and cid in ever_failed and cid != probe:
                    continue
                # only fetch when something unsatisfied still wants the bytes
                needs = False
                # ...and whether the bytes it has are the wrong kind, which the
                # `media_here` gate below must not override
                wrong_media = False
                for cap_name in caps:
                    work = BY_CAPABILITY[cap_name]
                    if work.input != "media":
                        continue
                    # do not download for work that cannot run over this content
                    if not viable(cap_name, types.get(cid)):
                        continue
                    latest = per_content.get((cid, work.stage), "")
                    _d, newest, _m = self._dep_state(work.stage, cid,
                                                     per_content, corpus)
                    # The bytes it has cannot produce what is wanted: checked
                    # before staleness, since it holds whether the stage ran or not.
                    kind = ARTEFACT_OF.get(cap_name)
                    if (kind and audio_only(self._media_key(cid))
                            and cid not in self._have_artefact(kind)):
                        needs = wrong_media = True
                        break
                    if not self._satisfied_for(req, latest, cap_name):
                        needs = True
                        break
                    # A run row says the code ran, not that the artefact
                    # exists: `frames` on audio-only media lands `done` with
                    # nothing. Telling those apart by the artefact (above)
                    # avoids re-downloading contents compacted to audio after
                    # their frames were cut.
                # The right kind and still the wrong bytes: a source re-cut
                # after the fetch leaves a valid file describing an old timeline.
                # A fact about the content, so outside the capability loop.
                if cid in self.recut_marked():
                    needs = wrong_media = True
                # Audio where the workspace plays the video, for a type that
                # carries video.
                if (keep_video and audio_only(self._media_key(cid))
                        and viable("keyframes", types.get(cid))):
                    needs = wrong_media = True
                if not needs:
                    continue
                content = self._content_of(cid)
                if content is None or not content.uri:
                    continue
                # Skipped only with the bytes reachable (the shared `media_here`
                # definition), acquired (a key, or a finished ingest: a bare path
                # is an unfinished fetch whose lease was lost) and of the right
                # kind (`wrong_media` overrides a present, signable file).
                if (media_here(content, can_sign=self._can_sign())
                        and (content.media_key
                             or per_content.get((cid, ACQUISITION_STAGE)))
                        and not wrong_media):
                    continue
                seen.add(cid)
                out.append(Work(ACQUISITION_STAGE, cid,
                                f"request {req['id']} needs bytes"))
        self.spent["fetch planning"] = self.spent.get("fetch planning", 0.0) + time.perf_counter() - t_loop
        self._acquisition = list(out)
        return out


    def host_ready(self, cooling: dict | None = None,
                   limit_per_stage: int | None = None,
                   failing: "set | None" = None) -> list[Work]:
        """Derivations and retention whose inputs have landed and which are
        not already current. Results landing is the trigger."""
        per_content, corpus = self._run_times()
        cooling = cooling or {}
        failing = failing or set()
        content_ids = self.store.all_content_ids()
        out: list[Work] = []

        for work in (*DERIVATIONS, RETENTION):
            if work.stage in self.holds:
                continue
            found = 0
            if work.scope is Scope.CORPUS:
                mine = corpus.get(work.stage, "")
                done, newest, _m = self._dep_state(work.stage, None,
                                                   per_content, corpus)
                if self._dep_failing(work.stage, None, failing):
                    continue
                if (done and newest and newest > mine
                        and (None, work.stage) not in cooling
                        and not self._within_interval(mine, work.min_interval_s)
                        and not self._still_arriving(work.stage, newest, mine)):
                    out.append(Work(work.stage, None,
                                    f"{work.stage} trails {work.after}"))
                continue
            for cid in content_ids:
                if limit_per_stage and found >= limit_per_stage:
                    break
                if (cid, work.stage) in cooling:
                    continue
                mine = per_content.get((cid, work.stage), "")
                done, newest, _m = self._dep_state(work.stage, cid,
                                                   per_content, corpus)
                if not done:
                    continue
                if self._dep_failing(work.stage, cid, failing):
                    continue
                if not mine:
                    out.append(Work(work.stage, cid, "never run"))
                    found += 1
                elif newest > mine:
                    out.append(Work(work.stage, cid,
                                    "stale: a dependency re-ran"))
                    found += 1
        return out

    def _media_key(self, content_id: int) -> str | None:
        """This content's stored key, read once per plan."""
        if content_id not in self._keys:
            c = self._content_of(content_id)
            self._keys[content_id] = c.media_key if c else None
        return self._keys[content_id]

    def _content_of(self, content_id: int):
        """A content the plan asks about, from one read of every content the
        requests name rather than a read each (#44)."""
        if self._contents is None:
            ids = {cid for req in self._requests() for cid in (req.get("content_ids") or [])}
            bulk = getattr(self.store, "get_contents", None)
            self._contents = bulk(ids) if (ids and bulk) else {}
            if bulk:
                self.reads["content lists"] = self.reads.get("content lists", 0) + 1
        got = self._contents.get(int(content_id))
        if got is None and int(content_id) not in self._contents:
            # outside every request's scope: the one case read on its own
            got = self.store.get_content(content_id)
            self._contents[int(content_id)] = got
            self.reads["content"] = self.reads.get("content", 0) + 1
        return got

    def recut_marked(self) -> "set[int]":
        """Contents whose source was re-cut after we fetched it; one read for
        the archive, memoised for the plan."""
        if self._recut is None:
            try:
                self._recut = self.store.content_ids_marked(RECUT_KEY)
            except Exception:            # noqa: BLE001 (a planner never fails on this)
                self._recut = set()
        return self._recut

    def _have_artefact(self, evidence_type: str) -> "set[int]":
        """Contents holding at least one observation of this kind; one read
        for the archive, memoised for the plan."""
        if evidence_type not in self._artefacts:
            try:
                self._artefacts[evidence_type] = \
                    self.store.content_ids_with_evidence(evidence_type)
            except Exception:            # noqa: BLE001 (a planner never fails on this)
                self._artefacts[evidence_type] = set()
        return self._artefacts[evidence_type]

    def _still_arriving(self, stage: str, newest: str, mine: str) -> bool:
        """Is this corpus stage's input still landing, and has it not waited
        too long?

        A corpus re-derivation during a backfill is undone by the next content
        to land, so it waits for `settle_s` of quiet inflow (a review session
        satisfies that at once), with `max_stale_s` as the ceiling.
        """
        rule = self.corpus_settle.get(stage) or {}
        settle_s = float(rule.get("settle_s", 0) or 0)
        if settle_s <= 0 or not mine:
            return False                      # no rule, or never run: go
        if self._age_s(newest) >= settle_s:
            return False                      # the inflow has stopped: go
        if self._human_touched_since(rule.get("modality"), mine):
            return False                      # a person is waiting: go
        max_stale_s = float(rule.get("max_stale_s", 0) or 0)
        # a ceiling only if one is configured; 0 means "wait for quiet"
        return max_stale_s <= 0 or self._age_s(mine) < max_stale_s

    def _human_touched_since(self, modality, mine: str) -> bool:
        """Has a person labelled or judged since the stage last ran? A review
        session is not an inflow to wait out.

        `modality` may name several: a touch in any modality the stage acts on
        releases it.
        """
        if not modality or not hasattr(self.store, "latest_human_touch"):
            return False
        wanted = (modality,) if isinstance(modality, str) else tuple(modality)
        for one in wanted:
            if one not in self._touched:
                try:
                    self._touched[one] = self.store.latest_human_touch(one)
                except Exception:        # noqa: BLE001 (a planner never fails on this)
                    self._touched[one] = None
            touched = self._touched[one]
            if touched and touched > mine:
                return True
        return False

    def _age_s(self, finished: str) -> float:
        """Seconds since a ledger timestamp; infinite for one that is missing
        or unreadable, the direction that lets work through."""
        if not finished:
            return float("inf")
        try:
            when = datetime.fromisoformat(finished[:19].replace(" ", "T"))
        except ValueError:
            return float("inf")
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        return (self._now() - when).total_seconds()

    def _within_interval(self, finished: str, own_s: float = 0.0) -> bool:
        """Did this corpus stage finish less than the interval ago? The
        longer of the global interval and the stage's own."""
        interval = max(self.corpus_min_interval_s, float(own_s or 0.0))
        if not finished or interval <= 0:
            return False
        try:
            when = datetime.fromisoformat(finished[:19].replace(" ", "T"))
        except ValueError:
            return False
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        return (self._now() - when).total_seconds() < interval

    def redo(self, stage_name: str) -> list[Work]:
        """Every unit of one ledger stage, whether or not it is stale.

        Staleness cannot see configuration changes. This is the deliberate
        operator action to apply new rules, rather than inferring it from config.
        """
        if stage_name not in LEDGER_SCOPE or stage_name == "label":
            known = ", ".join(sorted(n for n in LEDGER_SCOPE if n != "label"))
            raise ValueError(f"unknown stage: {stage_name}. Known: {known}")
        if LEDGER_SCOPE[stage_name] is Scope.CORPUS:
            return [Work(stage_name, None, "redo: asked for")]
        return [Work(stage_name, cid, "redo: asked for")
                for cid in self.store.all_content_ids()]


    def index_lag(self) -> int:
        """Content whose segments were rebuilt after the search index last ran.

        Its documents carry segment ids that no longer exist, so a keyword hit
        resolves to nothing; callers say the index is catching up instead of
        reporting no results.
        """
        per_content, _ = self._run_times()
        # an excluded content is never indexed again, so it is not counted
        live = set(self.store.all_content_ids())
        return sum(1 for (cid, stage), when in per_content.items()
                   if stage == "attribute" and cid in live
                   and when > per_content.get((cid, "index"), ""))

    def readings_index_lag(self) -> int:
        """Content whose readings, their sections or their labels landed after
        the readings index last ran for it. A content never read is not behind.
        """
        per_content, _ = self._run_times()
        live = set(self.store.all_content_ids())
        behind = 0
        for (cid, stage), when in per_content.items():
            if stage != "readings" or cid not in live:
                continue
            newest = max(when, per_content.get((cid, "sections"), ""),
                         per_content.get((cid, "section_activities"), ""))
            if newest > per_content.get((cid, "index_readings"), ""):
                behind += 1
        return behind

    def onscreen_index_lag(self) -> int:
        """Content whose OCR pass landed after the on-screen index last ran
        for it, so an empty answer can be told from a queue."""
        per_content, _ = self._run_times()
        live = set(self.store.all_content_ids())
        return sum(1 for (cid, stage), when in per_content.items()
                   if stage == "ocr_frames" and cid in live
                   and when > per_content.get((cid, "index_onscreen"), ""))

    def human_queue_open(self) -> bool:
        """True when clustering has produced something newer than the last
        labelling pass, i.e. there is plausibly new work for a person."""
        _, corpus = self._run_times()
        return corpus.get("cluster", "") > corpus.get("label", "")

    def held(self, cooling: dict) -> list[dict[str, Any]]:
        """Units the backoff is holding, most attempts first. The backoff
        never gives up, so this is how a unit that fails forever is visible.
        """
        out = [{"content_id": cid, "stage": stage, "attempts": n,
                "retry_at": not_before.strftime("%Y-%m-%d %H:%M:%S"),
                "delay_s": int(delay)}
               for (cid, stage), (not_before, n, delay) in cooling.items()]
        out.sort(key=lambda r: (-r["attempts"], r["retry_at"]))
        return out

    def status(self, cooling: dict | None = None,
               offered: "frozenset[str] | None" = None,
               limit: int = 40,
               source_held: dict | None = None) -> dict:
        """What an operator needs: pending counts by kind and by stage.

        `cooling` is passed in so the route decides one policy for the page:
        a held unit is reported as held, not also as pending.
        """
        cooling = cooling or {}
        seeds, _wanted = self.engine_plan(cooling=cooling)
        host = self.host_ready(cooling)
        acquisition = self.acquisition_ready(cooling, source_held)
        by_stage: dict[str, int] = {}
        for unit in seeds:
            by_stage[unit.stage] = by_stage.get(unit.stage, 0) + 1
        for w in (*host, *acquisition):
            by_stage[w.stage] = by_stage.get(w.stage, 0) + 1
        held = self.held(cooling)
        # Paid units counted apart, so work deliberately not running does not
        # read as a backlog. `engine_ready` still counts every engine unit.
        paid = sum(1 for unit in seeds if unit.capability in PAID_CAPABILITIES)
        return {
            "holds": sorted(self.holds),
            "engine_ready": len(seeds),
            "paid_ready": paid,
            "free_ready": len(seeds) - paid,
            "host_ready": len(host),
            "acquisition_ready": len(acquisition),
            "human_queue_open": self.human_queue_open(),
            # held units are excluded from the ready counts and reported here
            "held": held,
            "held_count": len(held),
            # Paid work the coverage gate is holding. `closest` says how far
            # the nearest content is from the bar: keep labelling, or lower it.
            "coverage_holds": [
                {"capability": cap,
                 "contents": len(rows),
                 "bar": rows[0][3],
                 # floored, not rounded: a held value rounded up to the bar it
                 # failed would read as a broken gate
                 "closest": math.floor(max(r[2] for r in rows) * 1000) / 1000}
                for cap, rows in sorted(_by_capability(
                    getattr(self, "held_for_coverage", [])).items())],
            "stages": [
                {"name": name, "kind": kind, "capability": cap,
                 "pending": by_stage.get(name, 0),
                 # decided here, not in the client, so there is one list
                 "paid": cap in PAID_CAPABILITIES}
                for name, kind, cap in (
                    [(ACQUISITION_STAGE, "acquisition", None)]
                    + [(e.stage, "engine", e.capability) for e in ENGINE]
                    + [(w.stage, "host", None)
                       for w in (*DERIVATIONS, RETENTION)])],
            "by_content": self._by_content(seeds, host, offered, limit),
            # work no connected engine advertises: a wall, not a queue
            "blocked": self._blocked(seeds, offered),
        }

    def _blocked(self, seeds, offered) -> list[dict]:
        """Engine units whose capability nobody connected has offered.

        `offered=None` means nobody has asked yet, which is not "nobody can":
        unknown stays unknown.
        """
        if offered is None:
            return []
        by_cap: dict[str, int] = {}
        for unit in seeds:
            if unit.capability not in offered:
                by_cap[unit.capability] = by_cap.get(unit.capability, 0) + 1
        return [{"capability": cap, "pending": n}
                for cap, n in sorted(by_cap.items(), key=lambda kv: -kv[1])]

    def _by_content(self, seeds, host, offered, limit: int) -> list[dict]:
        """The same units grouped by content, the way `bundle()` hands work
        to an engine. Ordered as dispatch orders (priority, then content id)
        and bounded.
        """
        titles = {}
        rows: dict[int, dict] = {}

        def row(cid: int) -> dict:
            if cid not in rows:
                rows[cid] = {"content_id": cid, "external_id": None,
                             "title": None, "priority": 0, "steps": []}
            return rows[cid]

        for unit in seeds:
            r = row(unit.content_id)
            r["priority"] = max(r["priority"], int(unit.priority or 0))
            r["steps"].append({
                "stage": unit.stage, "kind": "engine",
                "capability": unit.capability,
                "reason": unit.reason,
                # None when nobody has asked yet; see `_blocked`
                "runnable": (None if offered is None
                             else unit.capability in offered)})
        for w in host:
            if w.content_id is None:
                continue
            row(w.content_id)["steps"].append(
                {"stage": w.stage, "kind": "host", "capability": None,
                 "reason": w.reason, "runnable": True})

        out = sorted(rows.values(),
                     key=lambda r: (-r["priority"], r["content_id"]))[:limit]
        if out:
            titles = self.store.titles_for([r["content_id"] for r in out])
            for r in out:
                got = titles.get(r["content_id"]) or {}
                r["external_id"] = got.get("external_id")
                r["title"] = got.get("title")
        return out
