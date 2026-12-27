"""Plain data carried across interface boundaries.

Business logic never sees a database row or an HTTP JSON dict: these dataclasses
are the only shape that crosses a port. Not an ORM: a store returns
fully-populated values or None, and takes fully-populated values back.
"""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


# A human label is both an archive CLAIM and TRAINING DATA for `build_prints`.
# Sometimes the claim is true and the training is harmful (a face in costume makeup
# drags the person's print away from their real face). `HUMAN_ATYPICAL` is a human
# claim that does not teach; it is named for the geometry, not the cause.
HUMAN, HUMAN_ATYPICAL = "human", "human_atypical"

# Every method that means a person decided this: what the review queue, the
# label ledger and `unlabel` recognise, and what `build_prints` must NOT (it wants
# only `HUMAN`).
HUMAN_METHODS: tuple[str, ...] = (HUMAN, HUMAN_ATYPICAL)

# A claim DERIVED from a human label (a segment resolved from a human-labelled
# turn), not made by one. Not `HUMAN`, which would make it training data and hide
# its cluster from review; not in `HUMAN_METHODS`, because it is machine output and
# must be clearable like any other.
HUMAN_DERIVED = "human_derived"


# The media a content can hold: a property of the content, not of scheduling.
AUDIO, VIDEO, PAGES, TEXT = "audio", "video", "pages", "text"

# content.type -> the media that kind of content can physically carry.
MEDIA_BY_TYPE: dict[str, tuple[str, ...]] = {
    "video": (AUDIO, VIDEO),
    "audio": (AUDIO,),
    "episode": (AUDIO, VIDEO),
    "film": (AUDIO, VIDEO),
    "book": (PAGES,),
    "comic_issue": (PAGES,),
    # A PDF: pictures of its pages and the text on them. A text file has only
    # the text (#42).
    "document": (PAGES, TEXT),
    "text": (TEXT,),
    # A picture, read as a document of one page: its display copy and the
    # text in it (#55).
    "image": (PAGES, TEXT),
}


def carries(content_type: str | None) -> tuple[str, ...] | None:
    """What this kind of content can hold, or None when the kind is unknown.

    None means unlearned, not nothing: the caller decides, so a new type does not
    silently stop being processed.
    """
    return MEDIA_BY_TYPE.get(content_type or "")

# Where a detected source re-cut is recorded in `content.metadata`: the catalogue
# walk writes it, the planner reads it, acquisition clears it.
RECUT_KEY = "recut"


def media_here(content, can_sign: bool = False) -> bool:
    """Whether this content's bytes can be reached at all, from here.

    The one definition, which dispatch and scheduler both use. A KEY is where the
    bytes ARE; a PATH is only a cache on one node, meaningless anywhere else.

    `can_sign` is passed in because `models` is plain data that imports nothing.
    """
    if content is None:
        return False
    if getattr(content, "media_key", None) and can_sign:
        return True
    path = getattr(content, "media_path", None)
    return bool(path) and Path(path).exists()


class LabelledContent(RuntimeError):
    """A stage tried to delete observations a person has labelled.

    Human labels cascade with their observations, so a re-diarize would silently
    discard them. Refused rather than migrated, because carrying a label across a
    re-segmentation needs rules that do not exist yet. `force=True` is for a caller
    that has already dealt with the labels (`unlabel`).
    """


# How a run closed because the paid account stopped answering (402/429) begins its
# error. Both stores' `failed_runs` leave such runs out, so a content earns no
# backoff or failing mark for the account running dry.
ACCOUNT_HELD = "paid work held: "


class LeaseLost(RuntimeError):
    """A write arrived from a run that no longer holds its claim.

    The holder of an expired lease is still running, and letting it write would
    DELETE the new holder's rows. `finish_run` refuses the late status; this refuses
    the late data.
    """


@dataclass(frozen=True)
class Collection:
    id: int | None
    title: str
    kind: str | None = None            # franchise | series | season | run
    parent_id: int | None = None
    external_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Content:
    """One content: an episode, a book, a comic issue, a film."""
    id: int | None
    type: str                          # episode | book | comic_issue | film
    external_id: str | None = None
    title: str | None = None
    published_at: str | None = None    # ISO8601 date
    extent: float | None = None        # length in extent_unit
    extent_unit: str | None = None     # seconds | characters | panels
    uri: str | None = None
    media_path: str | None = None  # a local working copy, if there is one
    media_key: str | None = None  # where the durable copy lives
    collection_id: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    # The ban list: a stamped row stays so the next walk cannot re-add the id, and is
    # invisible to every read and the planner.
    excluded_at: str | None = None
    excluded_reason: str | None = None
    # Who may see it: NULL is anyone, any other value names what a viewer must hold.
    # Not written by `upsert_content`: a re-walk must not overturn an operator's decision.
    entitlement: str | None = None


@dataclass(frozen=True)
class Segment:
    """A speech observation, read through the `segment` view; written as modality
    `speech`, evidence_type `segment`, `locator={"voice": <turn label>}`. Always has
    text.
    """
    id: int | None
    content_id: int
    locator_type: str                  # seconds | char_offset | panel
    start_pos: float
    end_pos: float
    text: str
    locator: dict[str, Any] | None = None
    produced_by_run_id: int | None = None


@dataclass(frozen=True)
class Observation:
    """A fact about a stretch of one content, with its producer recorded.

    Inferred by a model or DECLARED by the source (a chapter marker): (modality,
    evidence_type) says which. Every speech read filters `modality='speech'`, which
    is what keeps a caption nobody said out of "who said it".
    """
    id: int | None
    content_id: int
    locator_type: str
    start_pos: float
    end_pos: float
    modality: str                      # voice | face | text | image | speech | structure | analysis
    evidence_type: str                 # diarized_turn | face_track | ocr | keyframe | segment | chapter | division | reading | <directive>
    local_label: str | None = None
    # The words, where the observation has them.
    text: str | None = None
    cluster_id: int | None = None
    locator: dict[str, Any] | None = None
    evidence: dict[str, Any] | None = None
    produced_by_run_id: int | None = None


@dataclass(frozen=True)
class Entity:
    id: int | None
    name: str
    type: str = "person"               # person | character
    gallery_override: bool | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Assertion:
    """The resolved claim about ONE observation: a segment (who said these words), a
    turn (whose voice), a track (whose face).
    """
    id: int | None
    entity_id: int
    role: str                          # speaker | mentioned | present | playback | author
    method: str                        # human | voiceprint | faceprint | coreference
    observation_id: int
    confidence: float | None = None
    needs_review: bool = False
    produced_by_run_id: int | None = None


@dataclass(frozen=True)
class Embedding:
    id: int | None
    modality: str                      # voice | face | text
    model: str
    dim: int
    vec: bytes
    observation_id: int | None = None
    entity_id: int | None = None
    model_version: str | None = None
    partition: str | None = None       # e.g. an era, for entity voiceprints
    produced_by_run_id: int | None = None


@dataclass(frozen=True)
class SourceItem:
    """What a Source yields before anything is stored: what the source knows, which
    may be less than a Content, and no id.
    """
    external_id: str
    uri: str
    title: str | None = None
    published_at: str | None = None
    duration_s: float | None = None
    # None means the source has nothing more specific than its own default. Per item,
    # because one URI can resolve to a mixture.
    content_type: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SearchHit:
    content_id: int
    # a segment, a reading or a caption: which kind is the projection's business
    observation_id: int | None
    text: str
    start_pos: float
    score: float
    entity_name: str | None = None
    content_title: str | None = None
    published_at: str | None = None
    # The indexed document, when the backend returns it, so the endpoint answers
    # from the index instead of re-reading the content per hit.
    fields: dict | None = None


@dataclass(frozen=True)
class Projection:
    """One kind of search document, named once so both backends, the stage that
    writes it and the endpoint that reads it agree.
    """
    name: str                  # Meilisearch index prefix: `<name>-<workspace>`
    table: str                 # the FTS5 table: one per kind, every workspace
    key: str                   # the document's primary key field
    text: str  # the ONE searched field
    person: str | None         # the field the `speaker` filter reads; None when
                               # the document has nobody in it (on-screen text)
    person_is_list: bool       # `person` holds everyone heard in the span
    carried: tuple[str, ...]   # stored and returned, never searched
    lists: tuple[str, ...] = ()  # carried fields that hold a LIST of strings


# Words a keyword search neither requires nor highlights, dropped on the QUERY side
# by every backend. Never an index setting: that strips them from a phrase query
# too, so `exact` would stop demanding its phrase. A query made only of these keeps
# them.
SEARCH_STOPWORDS = frozenset("""
a an the and or but if so of to in on at by for from with about as into
like through after over between out against during without before under
around among is am are was were be been being do does did doing have has
had having i me my we our you your he him his she her it its they them
their what which who whom this that these those there here then than too
very can will just not no nor s t don
""".split())


def search_terms(text: str, mode: str) -> list[str]:
    """Stopwords dropped in `words` mode unless nothing else is left; kept whole in
    `exact`.
    """
    import re
    terms = [t for t in re.findall(r"[\w']+", text or "") if t]
    if mode == "exact":
        return terms
    kept = [t for t in terms if t.lower() not in SEARCH_STOPWORDS]
    return kept or terms


SEGMENTS = Projection(
    name="segments", table="segment_fts", key="observation_id", text="text",
    person="speaker", person_is_list=False,
    carried=("content_id", "speaker", "content_title", "published_at",
             "start_pos", "external_id"))

# `activities`: the labels search offers under the current
# `section_activities.version`, so `/sections?activity=` is an index filter.
READINGS = Projection(
    name="readings", table="reading_fts", key="observation_id", text="reading",
    person="heard", person_is_list=True,
    carried=("content_id", "content_title", "published_at", "start_pos",
             "end_pos", "external_id", "section_title", "chapter", "heard",
             "seen", "on_screen", "activities"),
    lists=("heard", "seen", "on_screen", "activities"))

# What was WRITTEN on screen, one document per OCR'd keyframe. No person: a chyron
# has nobody in it.
ONSCREEN = Projection(
    name="onscreen", table="onscreen_fts", key="observation_id", text="text",
    person=None, person_is_list=False,
    carried=("content_id", "content_title", "published_at", "start_pos",
             "end_pos", "external_id", "chapter"))
