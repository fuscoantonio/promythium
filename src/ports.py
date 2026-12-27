"""The interfaces business logic is allowed to depend on.

Store: the data may live on another machine, and SQLite over a network
filesystem is unsafe. Source: one URI may resolve to a single work or a whole
collection, and callers must not branch on which. SearchIndex: FTS5 has no typo
tolerance. Model choices and thresholds are config values, not interfaces.

Protocols, not ABCs: adapters match the shape without importing this module.

THE PROTOCOL MUST LIST EVERYTHING BUSINESS LOGIC CALLS. Structural typing only
checks the shape it is given, so a second Store implementing a partial protocol
type-checks and then crashes on the first unlisted method.
"""
from pathlib import Path
from typing import (TYPE_CHECKING, Any, Iterable, Iterator, Mapping,
                    Protocol,
                    runtime_checkable)

if TYPE_CHECKING:                      # keeps this module cheap to import
    import numpy as np

from .models import (Assertion, Collection, Content, Embedding, Entity,
                     LeaseLost, Observation, SearchHit, Segment, SourceItem)


@runtime_checkable
class Store(Protocol):
    """Persistence for the workspace. One implementation per backend."""

    def close(self) -> None: ...

    def release(self) -> None:
        """Drop the CALLING thread's handle, if the implementation keeps one
        per thread. Every short-lived thread must call this, or its connection
        is never reclaimed until shutdown."""

    def stat_series(self, metric: str = "term", by: str = "year",
                    conditions: Mapping[str, Any] | None = None,
                    limit: int = 20, split: str | None = None,
                    split_limit: int = 8,
                    min_count: int = 0) -> list[dict[str, Any]]:
        """One composed stat. Returns [{key, label, n}].

        `metric`, `by` and the filters reach SQL, so the adapter checks them
        against its own tables as well as `stats.validate` does."""

    def phrase_mentions(self, phrase: str, limit: int = 5000) -> list[dict[str, Any]]:
        """Every spoken line containing the phrase, oldest first: `{observation_id,
        content_id, external_id, content_title, published_at, extent_unit,
        start_pos, end_pos, text, speaker}`. Case-insensitive; `%` and `_` are
        literal."""

    def term_series(self, term: str, by: str = "year",
                    limit: int = 200) -> list[dict[str, Any]]:
        """How often one token is spoken, grouped by year, speaker or content.
        Returns [{key, label, n}]. `by` reaches SQL, so the adapter allowlists
        it too."""

    def titles_for(self, content_ids) -> dict[int, dict[str, Any]]:
        """{content_id: {external_id, title}} for the ids given. Silently omits
        an id this workspace does not own: a gap means the content went away
        between planning and rendering, not an error."""

    def word_frequencies(self) -> dict[str, int]:
        """Every token's total count in the workspace, {token: n}. A
        whole-corpus rollup: the caller caches it."""

    def speaker_words(self, name: str, min_count: int = 30,
                      min_len: int = 4) -> list[dict[str, Any]]:
        """The words one person says, counted: [{key, occurrences}], the live
        twin of `frequency_counts`."""

    # The frequency rollup: one table of counts, `kind` saying what is counted.
    # `exclude` is keys the CALLER does not want back (function words): what
    # counts as furniture depends on a language the store does not know.

    def latest_failures(self, since: str) -> list[tuple]:
        """(content_id, stage, finished_at, error) for each unit whose most
        recent run failed at or after `since`."""

    def data_version(self) -> int:
        """The id of the newest `done` run: moves whenever finished work lands,
        so a lapsed whole-corpus cache entry can be kept when it has not."""

    def rebuild_word_counts(self) -> int:
        """Each word's count per content, in total and per settled speaker, into
        `word_count` wholesale and stamped. -> rows written."""

    def word_count_series(self, term: str, by: str, who: str | None = None,
                          conditions=None, limit: int = 20) -> list[dict]:
        """`stat_series(metric="term")` for one word off the rollup: same keys,
        labels and order. `conditions` holds only `when`/`where` leaves."""

    def word_counts_built_at(self) -> tuple[str | None, bool]:
        """-> (built_at, stale) for the word-count rollup; None if never built."""

    def rebuild_entity_mentions(self) -> int:
        """`phrase_mentions(entity.name)` for every entity at once, into
        `entity_mention` wholesale and stamped, in one transaction. -> rows
        written."""

    def entity_mentions(self, entity_id: int, limit: int = 100_000) -> list[dict[str, Any]]:
        """`phrase_mentions(name)`'s rows for one entity, off the rollup: the same
        keys, the same order, excluded contents left out at read time."""

    def mentions_built_at(self) -> tuple[str | None, bool]:
        """-> (built_at, stale) for the mention rollup; built_at None if never."""

    def rebuild_frequency(self, kind: str = "term") -> int:
        """Recompute the whole rollup for this workspace in one transaction.
        -> rows written.

        Clears `stale` and stamps `built_at` in the same transaction: a rebuild
        that committed its rows and then failed to clear the flag would rebuild
        forever."""

    def mark_frequency_stale(self) -> None:
        """Something moved a count: new words, or a re-attribution of the
        segments words sit in.

        Called by the writers rather than inferred from the data:
        `record_assertion_verdict` UPDATEs `needs_review` without a new row, so
        MAX(id) and COUNT(*) both miss it."""

    def frequency_built_at(self, kind: str = "term") -> tuple[str | None, bool]:
        """-> (built_at, stale). `built_at` is None if never built. A stale
        rollup is still served, so the two facts are separate."""

    def frequency_counts(self, kind: str, name: str, min_count: int = 30,
                         min_len: int = 4, limit: int = 20,
                         exclude=()) -> list[dict[str, Any]] | None:
        """One entity's terms ranked by plain count: [{key, occurrences}], or
        `None` when the rollup has never been built, same contract as
        `frequency_shares`."""

    def frequency_shares(self, kind: str, name: str, min_count: int = 30,
                         min_len: int = 4, limit: int = 20,
                         exclude=()) -> list[dict[str, Any]] | None:
        """One person's words ranked by the SHARE of that word they own:
        [{key, said, of, share}], share-descending.

        `None` means the rollup was never built ("no answer here", and the
        caller falls back to the live scan), NOT "no signature words". A stale
        rollup still answers: stale is the normal state of an archive processed
        continuously."""

    # Sources: an address kept, so a catalogue can be re-walked.

    def upsert_source(self, uri: str, kind: str, content_type: str,
                      capabilities: Iterable[str] | None = None,
                      priority: int = 0) -> int:
        """Record an address to draw content from. Returns its id.

        Idempotent on (workspace, uri). `kind` is 'catalogue' (walked
        repeatedly) or 'work' (walked once); `capabilities` is what to request
        for content it discovers, None for catalogue-only."""

    def list_sources(self, include_paused: bool = True) -> list[dict[str, Any]]:
        """Every source in this workspace, newest first."""

    def sources_due(self, interval_s: float) -> list[dict[str, Any]]:
        """Sources never drained, or drained longer ago than `interval_s`. A
        'work' source stops being due once it succeeds."""

    def source_drained(self, source_id: int, error: str | None = None) -> None:
        """Stamp the attempt; `error` records why a drain failed."""

    def get_source(self, source_id: int) -> dict[str, Any] | None:
        """One source row, in the shape `list_sources` gives, or None."""

    # Listed but unreadable: entries this host could not fetch.
    def remember_pending(self, source_id: int | None, external_id: str, uri: str,
                         title: str | None, extent: float | None,
                         content_type: str | None, error: str | None) -> None:
        """A listing entry this host could not read because the source refused
        its address. Upsert: refreshes `last_seen_at`, fills a blank title or
        extent, keeps the latest reason."""

    def claim_pending(self, lease_s: float) -> dict[str, Any] | None:
        """Lease one pending entry, oldest first, skipping anything offered
        within `lease_s`; stamps `offered_at` and counts the attempt. None when
        nothing is waiting."""

    def claim_redescribe(self, lease_s: float, window_days: int,
                         recheck_s: float) -> dict[str, Any] | None:
        """Lease one HELD content due a re-read of its source: public, with a
        uri, no chapter marks, and either published within `window_days` or
        marked by `mark_redescribe_due`; skipping any checked within
        `recheck_s` or offered within `lease_s`. -> {content_id, external_id,
        uri, title} or None."""

    def mark_redescribe_due(self) -> int:
        """Mark every public, chapterless, held content due a re-read. -> how
        many."""

    def pending_failed(self, external_id: str, error: str | None) -> None:
        """The node could not read it either. The lease keeps it from being
        re-offered at once."""

    def forget_pending(self, external_id: str) -> None:
        """It is a content now (or gone for good)."""

    def pending_count(self) -> int:
        """How many listed entries are still unread."""

    def set_source_paused(self, source_id: int, paused: bool) -> bool:
        """False when the source is not this workspace's."""

    def create_request(self, capabilities: Iterable[str],
                       content_ids: Iterable[int] = (),
                       params: Mapping[str, Any] | None = None,
                       priority: int = 0, note: str | None = None) -> int:
        """Record a request and FREEZE its scope. Returns the request id.

        The content set is stored, not re-evaluated later: a request is a queue
        entry, not a subscription."""

    def get_request(self, request_id: int) -> dict[str, Any] | None:
        """The request, its capabilities and params decoded, and the content
        ids it was frozen against. None if it is not this workspace's."""

    def list_requests(self, limit: int = 50) -> list[dict[str, Any]]:
        """Newest first, highest priority first. Scope is a count, not a list."""

    def set_request_priority(self, request_id: int, priority: int) -> bool:
        """False when the request is not this workspace's."""

    def start_run(self, stage: str, content_id: int | None = None,
                  model_version: str | None = None) -> int: ...

    def finish_run(self, run_id: int, status: str = "done",
                   error: str | None = None) -> bool:
        """Close a run, ONLY while it still holds its claim.

        Returns False when the row is no longer 'running' (the lease expired
        and another holder may own the unit). That refusal is the fence: a late
        writer must be told it lost, not silently win the last write."""

    def get_run(self, run_id: int) -> dict[str, Any] | None:
        """{id, stage, content_id, status, request_id} for one run, or None if
        it is not this workspace's."""

    def claim_work(self, stage: str, content_id: int | None = None,
                   lease_s: float = 900.0,
                   request_id: int | None = None) -> int | None:
        """Take exclusive ownership of one unit, or None if another holder has
        it. Returns a run id: a claim and a run are the same thing.

        The scheduler deliberately has no lease, so it stays pure enough for an
        API handler to call; exclusion happens here."""

    def outstanding_assertions(self, modality: str | None = None,
                               limit: int = 50) -> list[dict[str, Any]]:
        """Claims a human has not settled, lowest confidence first."""

    def record_assertion_verdict(self, assertion_id: int, verdict: str,
                                 reviewer: str | None = None,
                                 note: str | None = None) -> bool:
        """Settle one claim: confirmed clears the flag, unclear clears it and
        keeps the claim, rejected DELETES the claim and keeps the verdict's
        snapshot. False when the assertion is not this workspace's.

        Rejection deletes because `needs_review=0` means settled AND believed:
        clearing the flag on a rejection would make a refused claim trusted."""

    def assertion_verdicts(self, limit: int = 50) -> list[dict[str, Any]]:
        """The review trail, newest first, including verdicts whose claim was
        deleted by a rejection."""

    def crop_key_for(self, content_id: int, track: int) -> str | None:
        """The storage key recorded for one face track, or None when it was
        never uploaded."""

    def expire_leases(self, lease_s: float = 900.0) -> int:
        """Fail every run whose lease has run out, workspace-wide. Returns how
        many were reaped. `claim_work` only expires the unit it claims, which
        never reaches a unit nobody claims."""

    def heartbeat(self, run_id: int) -> bool:
        """Extend a claim's lease. False when the run no longer holds the claim.

        Must touch the LEASE only: moving `started_at` would silently make
        every recorded duration the time since the last beat."""

    def upsert_collection(self, collection: Collection) -> int: ...

    def upsert_content(self, content: Content) -> int:
        """Idempotent on external_id. Returns the content id."""

    def get_content(self, content_id: int) -> Content | None: ...

    def get_contents(self, ids: "Iterable[int]") -> "dict[int, Content]":
        """{id: content} for the ids given that are this workspace's: one read
        where a planner would otherwise make one per content (#44)."""

    def find_content_by_external_id(self, external_id: str) -> Content | None: ...

    def content_pending(self, stage: str, limit: int | None = None,
                        require_media: bool = True) -> list[Content]:
        # `require_media` means a local path OR a storage key exists. Whether
        # a key is REACHABLE from here needs `models.media_here`.
        """Content with no successful `run` for `stage` yet, NEWEST-first by
        publication. Every adapter must keep that order: a half-processed
        workspace should hold the recent material."""

    def content_ids_with_evidence(self, evidence_type: str) -> "set[int]":
        """Which contents hold at least one observation of this kind. A unit
        that RAN may have produced nothing, so the scheduler needs artefacts,
        not run rows."""
        ...

    def has_evidence(self, content_id: int, evidence_type: str) -> bool:
        """Whether one content holds any observation of this kind: the per-content
        question, without reading every content's."""
        ...

    def all_content_ids(self) -> list[int]:
        """Every content the planner may schedule: excluded rows are not."""

    def exclude_content(self, content_id: int, reason: str) -> None:
        """Ban a content: stamp the row with when and why and delete everything
        derived from it. The row itself stays, so the next catalogue walk does
        not re-add it. Idempotent."""

    def delete_content(self, content_id: int) -> bool:
        """Delete one content and, by cascade, every row that references it.
        Its stored objects are the caller's (`purge.purge_content`), first."""

    def delete_source(self, source_id: int) -> bool: ...

    def list_collections(self) -> list[Collection]: ...

    def content_collections(self) -> dict[int, int | None]:
        """{content_id: collection_id} for every content not excluded."""

    def set_content_collection(self, content_id: int, collection_id: int | None) -> bool: ...

    def rename_collection(self, collection_id: int, title: str) -> bool: ...

    def delete_collection(self, collection_id: int) -> bool:
        """Delete one collection; its content and child collections stay, unfiled."""

    def set_content_title(self, content_id: int, title: str) -> None:
        """Rename a content to what the source calls it now, touching no other
        field."""

    def set_entitlement(self, content_id: int, entitlement: "str | None") -> None:
        """Record WHO MAY SEE this content. `None` means anyone; any other value
        names what a viewer must hold (`members`).

        Unlike `exclude_content`, the content is processed like the rest; only
        the PUBLIC read path refuses it. Deliberately not part of
        `upsert_content`: a catalogue walk's availability field is often stale
        or absent and must not overturn an operator's decision."""

    def entitled_content_ids(self) -> "set[int]":
        """The ids `set_entitlement` has marked, as a set."""

    def entitled_content(self) -> list[dict]:
        """{id, external_id, title, published_at, entitlement} for those rows,
        newest first."""

    def content_held(self) -> dict[str, tuple[int, float | None]]:
        """{external_id: (content_id, extent)} for the whole workspace.

        The whole map, so a catalogue drain compares a listing in one read. The
        extent is there so the drain can notice a source re-cut under us."""

    def content_ids_marked(self, key: str) -> set[int]:
        """Contents carrying `key` in their metadata, in ONE read. An exact key
        test after decoding, never a LIKE over the JSON, which would match a
        title that merely mentions it."""

    def content_types(self) -> dict[int, str]:
        """{content_id: type} for the whole workspace: the scheduler refuses
        work a content cannot carry (a book has no audio)."""

    def completed_runs(self) -> Iterable[tuple[int | None, str, str | None]]:
        """(content_id, stage, latest finished_at), ONE row per pair; content_id
        is None for corpus-wide stages. Staleness is derived from these
        timestamps, never from a dirty flag."""

    def failed_runs(self) -> Iterable[tuple[int | None, str, int, str | None]]:
        """(content_id, stage, failures_since_last_success, last_failed_at)."""

    def set_media_path(self, content_id: int, path: str | None) -> None: ...

    def set_content_metadata(self, content_id: int, patch: dict) -> None:
        """Merge `patch` into the content's metadata; a None value removes the
        key."""


    def set_media_key(self, content_id: int, key: str | None) -> None:
        """Where the source recording lives in storage, or None. Separate from
        `media_path`, the local working copy: a host can have the key and not
        the file."""

    def record_inputs(self, run_id: int, digest: str) -> None:
        """Stamp the digest of what a run read on its row, at claim time; only
        DONE runs are ever read back."""

    def last_inputs(self, stage: str, content_id: int | None = None) -> str | None:
        """The digest the last DONE run of (stage, content) recorded, or None.
        Corpus units pass content_id=None."""

    def replace_segments(self, content_id: int, segments: Iterable[Segment],
                         run_id: int) -> list[int]:
        """Make these this content's segments. Returns ids in the order given.

        A segment identical to an existing one (same span, same text) keeps its
        row and id, and everything hung off it. The caller's own per-segment
        claims on kept rows are the caller's to clear.

        `run_id` is checked, not recorded: `LeaseLost` if that run no longer
        holds the unit. Required rather than read off the rows, because an empty
        list still DELETEs and has no rows to read it from."""

    def replace_chapters(self, content_id: int, chapters: Iterable[dict],
                         run_id: int) -> int:
        """The source's own markers, as DECLARED: observations of `structure` /
        `chapter`, evidence {title, idx}. rows: {idx, start_pos, end_pos, title,
        locator_type?}. Replaces chapters only."""

    def chapters_for(self, content_id: int) -> list[dict]:
        """{id, idx, start_pos, end_pos, title} in position order."""

    def replace_divisions(self, content_id: int, divisions: Iterable[dict],
                          run_id: int) -> int:
        """The working division: observations of `structure` / `division`,
        evidence {origin, title, idx, inputs}. rows: {idx, locator_type,
        start_pos, end_pos, title, origin, inputs}. Replaces divisions only,
        never a reading over the same span."""

    def divisions_for(self, content_id: int) -> list[dict]:
        """{id, idx, locator_type, start_pos, end_pos, title, origin, inputs}
        in position order."""

    def readings_for(self, content_id: int) -> list[dict]:
        """{id, locator_type, start_pos, end_pos, reading, basis, model,
        material} in position order, whether or not a division currently sits
        on that span."""

    def add_readings(self, content_id: int, readings: Iterable[dict],
                     run_id: int) -> int:
        """Land readings: observations of `analysis` / `reading`, evidence
        {body, basis, model, material}. rows: {locator_type, start_pos,
        end_pos, reading, basis, model, material}. A reading of the IDENTICAL
        span is superseded (its vectors cascade with it); no other row is
        touched. Empty readings are skipped. -> rows written."""

    def section_activities_for(self, content_id: int) -> list[dict]:
        """{id, reading_id, activity, evidence, version, start_pos, end_pos}
        for every label row of this content, in position order. `activity` None
        is a reading labelled with nothing under its version."""

    def content_summary_for(self, content_id: int) -> "dict | None":
        """{id, line, version, model, points: [{text, evidence, reading_id, t}],
        run_id}, or None. At most one per content (`uq_observation_analysis`)."""

    def replace_section_activities(self, content_id: int, labelled: Iterable[dict],
                                   run_id: int) -> int:
        """Land labels: observations of `analysis` / `section_activity` on the
        reading's span, text the label, evidence {evidence, version,
        reading_id}. rows: {reading_id, locator_type, start_pos, end_pos,
        version, activities: [{activity, evidence}]}; an empty `activities`
        writes one row with no label. Label rows already on each reading's span
        are deleted first; nothing else is touched. -> rows written."""

    def readings_by_id(self, reading_ids: "Iterable[int]") -> list[dict]:
        """`readings_for`'s shape plus content_id, external_id, content_title,
        uri, extent_unit, published_at, and the title/origin of the division on
        the same span when one exists."""

    def entity_readings(self, entity_id: int, limit: int = 12,
                        sample: int = 1500) -> list[dict]:
        """Readings of the stretches a person spoke OR was seen in, best
        `share` first (a fraction of the span, capped at 1.0), ranked over the
        person's longest `sample` spans."""

    def iter_reading_vectors(self, model: str | None = None):
        """(reading_id, decoded vector), streamed."""

    def clear_reading_embeddings(self, content_id: int, model: str | None = None) -> None:
        """Drop this content's reading vectors, of one encoder's space when
        `model` is given."""

    def prune_embeddings(self, modality: str, keep_model: str) -> int:
        """Delete every vector of `modality` whose model is not `keep_model`;
        returns how many."""

    def replace_observations(self, content_id: int,
                             observations: Iterable[Observation],
                             modality: str | None = None,
                             run_id: int | None = None,
                             evidence_type: str | None = None,
                             evidence_types: "set[str] | None" = None,
                             force: bool = False) -> list[int]:
        """Scope by modality when the caller owns only one, or a face pass wipes
        the voice turns and a re-diarize wipes the faces.

        `evidence_types` scopes further, to the kinds the caller writes:
        several stages share `modality='analysis'`, and scoping by modality
        alone deletes every paid reading of the content.

        `run_id` as in `replace_segments`; keyword-optional only for
        positional callers, and an implementation must refuse None.

        RAISES `LabelledContent` when the rows it would delete carry a human
        label, unless `force`: `assertion.observation_id` cascades, so this
        would destroy a person's labelling."""

    def add_assertions(self, assertions: Iterable[Assertion]) -> None: ...

    def add_embeddings(self, embeddings: Iterable[Embedding]) -> None:
        """Insert only, not an upsert: clearing is explicit."""

    def clear_entity_embeddings(self, modality: str, borrowed: bool = False) -> None:
        """Drop every entity-owned print of this modality built here, so a removed
        label leaves none still competing for turns; or, with `borrowed`, every
        print copied from another workspace's gallery (#57)."""

    def iter_observations(self, modality: str | None = None,
                          with_embedding: bool = False,
                          cluster_ids: "set[int] | None" = None,
                          per_cluster: int | None = None,
                          after: int | None = None
                          ) -> Iterator[tuple[Observation, "np.ndarray | None"]]:
        """Streamed, not listed.

        `after` narrows to ids above it (what a resident matrix appends).
        `per_cluster` caps members of EACH cluster, for a caller computing a
        statistic. `cluster_ids` narrows in SQL rather than after decoding.
        Vectors come back decoded: only the store knows the stored float
        width."""

    def iter_segments(self, content_id: int | None = None) -> Iterator[Segment]: ...

    def observation_vector_count(self, modality: str) -> int:
        """How many observation vectors of one modality exist. A COUNT over the
        join: NOT the staleness probe, that is `observation_vector_watermark`."""

    def observation_vector_watermark(self, modality: str) -> int:
        """The highest observation id with a vector of this modality, 0 when
        none, answered from an index. Unscoped by workspace on purpose: scoping
        loses the index-only plan."""

    def segment_vector_models(self, modality: str = "text") -> list[tuple[str, int]]:
        """(model, count) for this workspace's segment vectors: what actually
        wrote them, which config cannot answer. Slow; callers memoise it."""

    def segment_vector_watermark(self, modality: str = "text",
                                 model: str | None = None) -> int:
        """The highest segment id with a vector of this modality (and model),
        0 when none. Same caveats as `observation_vector_watermark`."""

    def iter_segment_vectors(self, modality: str = "text", model: str | None = None,
                             filters: dict | None = None, after: int | None = None
                             ) -> Iterator[tuple[int, "np.ndarray"]]:
        """(segment_id, decoded vector), streamed, one per segment so a duplicate
        cannot double its ranking weight. `filters` takes SearchIndex.query's
        keys and is applied in the store, so a rare speaker cannot silently
        truncate a ranked list. `after` narrows to ids above it."""

    def segment_vectors_for(self, content_id: int, model: str | None = None
                            ) -> list[tuple[float, float, "np.ndarray"]]:
        """(start_pos, end_pos, vector) for ONE content, in position order."""

    def segments_in_range(self, content_id: int, start_pos: float,
                          end_pos: float) -> list[dict[str, Any]]:
        """Segments overlapping a time window, ordered. A stable moment
        reference resolves through this, since segment ids do not survive
        re-attribution."""

    def segments_by_id(self, segment_ids: Iterable[int]) -> list[dict[str, Any]]:
        """Shaped like segments_for_index, so semantic and keyword hits render
        identically."""

    # Words: audio adapter only; a non-audio store may raise.
    def replace_words(self, content_id: int, rows: Iterable[tuple], run_id: int) -> None:
        """rows: (start_s, end_s, token, prob). Replaces, never appends."""

    def words_for(self, content_id: int) -> list[tuple[float, float, str]]:
        """(start_s, end_s, token) ordered by start_s."""

    def link_words_to_segments(self, content_id: int) -> int:
        """Materialise the word -> segment range join once; too many rows to
        recompute per read."""

    def set_clusters(self, triples: Iterable[tuple[int, str, int]],
                     modality: str = "voice") -> None:
        """(content_id, local_label, cluster_id). Clears this modality's ids
        first. Both statements must be scoped: an unscoped clear wipes another
        modality, and local_label alone cross-assigns between modalities."""

    def claims_by_method(self, entity_id: int, modality: str = "voice") -> list[dict]:
        """How this person's claims were decided: per method, turns, works,
        seconds and the confidence range."""

    def clear_entity_claims(self, entity_id: int, method: str,
                            modality: str = "voice") -> int:
        """Remove one MACHINE method's claims about one person. Refuses a human
        method: those are verdicts, undone by run in the ledger. -> rows
        removed."""

    def contents_by_id(self, ids: "Iterable[int]") -> dict[int, dict]:
        """{content_id: {external_id, title, published_at}} for the ids given."""

    def replace_group_centroids(self, modality: str, rows: list[dict],
                                generation_run_id: int | None = None) -> int:
        """Replace this modality's `group_centroid` rows, one per (content,
        local_label): `content_id`, `local_label`, `cluster_id`, `vec`
        (unit-normalised, float32), `n_vectors`, `secs`. -> rows written."""

    def group_centroids(self, modality: str = "voice") -> list[dict]:
        """Every group centroid of the modality, `vec` decoded to float32."""

    def cluster_turns(self, cluster_id: int, modality: str = "voice") -> list[dict[str, Any]]:
        """Every observation of one cluster: `observation_id`, `content_id`,
        `external_id`, `title`, `local_label`, `start_pos`, `end_pos`, in
        content then time order."""

    def cluster_vectors(self, cluster_id: int, modality: str = "voice"
                        ) -> list[tuple[int, str, "np.ndarray"]]:
        """(content_id, local_label, vec) for every vector-bearing observation
        in one cluster, in time order."""

    def group_names(self, modality: str = "voice") -> dict[tuple[int, str], str]:
        """{(content_id, local_label): name} for every group a PERSON has named,
        the name carrying the most seconds."""

    def labelled_seconds_by_year(self, entity_id: int, modality: str = "voice"
                                 ) -> dict[str, float]:
        """{published year: seconds} of this person's HUMAN-labelled,
        vector-bearing observations. Human only: `human_atypical` teaches
        nothing."""

    def set_entity_type(self, entity_id: int, type: str) -> None:
        """Change what KIND of entity this is: `person`, `caller`, `character`."""

    def contents_labelled_since(self, modality: str,
                                when: str | None) -> list[int]:
        """Contents carrying a human label made after `when` (None means
        "ever"): the scope of "apply my labels"."""

    def cluster_sides(self, cluster_id: int, modality: str = "voice",
                      sides: int = 2, per_side: int = 3) -> list[dict[str, Any]]:
        """The competing names inside one cluster, each with its own evidence:
        `[{name, turns, seconds, samples: [...]}]`, biggest first, samples
        shaped as `cluster_samples` returns.

        Sampled per side, because random clips from a mixed cluster can come
        from the same side and make the mixture look clean. Drawn from what is
        ALREADY NAMED, since that is what a reviewer confirms or rejects.
        """
        ...

    def unnamed_turns(self, modality: str = "voice", limit: int = 40
                      ) -> list[dict[str, Any]]:
        """The longest turns nobody has named, with their words, longest first.
        Each row carries `cluster_id`, so a verdict can be scoped to the turn's
        episode or widened to its cluster."""

    def cluster_reach_in(self, cluster_id: int, content_id: int,
                         modality: str = "voice") -> dict[str, float]:
        """How much of ONE work this cluster holds: `{secs, turns}`."""

    def cluster_members(self, cluster_id: int, modality: str = "face",
                        limit: int = 200) -> list[dict[str, Any]]:
        """A cluster's observations as {external_id, track, start_pos,
        crop_key}, so a reviewer is shown the stored crops without asking a
        filesystem. `crop_key` is None for anything processed before uploads
        existed.
        """

    def cluster_proposals(self, modality: str, method: str
                          ) -> dict[int, tuple[str, float]]:
        """{cluster_id: (entity_name, confidence)} from machine assertions."""

    def sync_assertions(self, rows: Iterable[Assertion], methods: tuple[str, ...],
                        content_id: int | None = None,
                        modality: str | None = None) -> dict[str, int]:
        """Make this stage's claims over its scope EQUAL to `rows`, writing only
        what changed. -> {"inserted", "updated", "deleted", "kept"}.

        The scope is the observations of `content_id` and/or `modality`,
        restricted to claims whose method is in `methods`; nothing outside it is
        touched, and a human method in `methods` is refused. Not
        clear-then-add: rows that stand keep their ids.

        A row is `updated` when its confidence or needs_review differ;
        `produced_by_run_id` alone does not make it new. `needs_review` IS
        rewritten to what the stage computed.
        """

    def clear_assertions(self, method: str, content_id: int | None = None,
                         modality: str | None = None) -> int:
        """Remove machine assertions of one method so a re-run replaces rather
        than accumulates. Clears BOTH anchors: segment-hung claims only cascade
        when the stage owning those segments re-runs. Naming a `modality`
        leaves segment-hung claims alone (segments have no modality).
        Must refuse method='human': that is the labelling ledger."""

    def entity_spans(self, content_id: int, role: str = "speaker",
                     settled_only: bool = False
                     ) -> list[tuple[float, float, int, float | None]]:
        """(start_pos, end_pos, entity_id, confidence) for attributed segments.

        `settled_only` drops claims the machine flagged as unsure; the PUBLIC
        surface must pass it. Default False because `link_identities` asks a
        different question of these spans."""

    def entity_spans_for(self, content_ids: Iterable[int], role: str = "speaker",
                         settled_only: bool = False
                         ) -> dict[int, list[tuple[float, float, int, float | None]]]:
        """`entity_spans` for many contents in one read, content id -> rows in
        time order. A content with none is absent."""

    def observed_entities(self, content_id: int, modality: str = "face",
                          role: str = "present"
                          ) -> list[tuple[float, float, str]]:
        """(start_pos, end_pos, name) for entities OBSERVED in a modality.

        Separate from `entity_spans`, which reaches entities through SEGMENTS
        and so never sees a claim made against an observation (a face). Named
        entities only.
        """

    def presence_spans(self, entity_id: int, modality: str = "face",
                       role: str = "present") -> list[tuple[int, float, float]]:
        """(content_id, start_pos, end_pos) for every observation this entity
        was asserted on, across the workspace, in one query."""

    def clear_segment_embeddings(self, content_id: int, modality: str,
                                 segment_ids: Iterable[int] | None = None,
                                 model: str | None = None) -> None:
        """Drop this content's segment-owned vectors for one modality: all, or
        only those of `segment_ids`, and only one encoder's when `model` is
        given."""

    def segments_with_vectors(self, content_id: int, modality: str,
                              model: str) -> set[int]:
        """Ids of this content's segments already carrying a vector of this
        modality from this model."""

    def count_text_vectors(self) -> int:
        """Segment text vectors in this workspace."""

    def clear_observation_embeddings(self, content_id: int, modality: str) -> None:
        """Drop this content's observation-owned vectors for one modality. Any
        stage adding embeddings without first replacing the observations must
        call this, or a re-run stacks duplicate vectors on every row."""

    def set_local_labels(self, pairs: Iterable[tuple[int, str]]) -> None:
        """(observation_id, local_label)."""

    def observations_for(self, content_id: int, modality: str = "voice",
                         with_embedding: bool = True
                         ) -> list[tuple[Observation, "np.ndarray | None", int | None]]:
        """(observation, decoded vec, human_entity_id) by start_pos. Machine
        guesses are not read back, so a bad guess never becomes input to the
        next pass."""

    def cluster_stats(self, min_extent_s: float = 60.0, modality: str = "voice"
                      ) -> list[tuple[int, float, int, int]]:
        """Unlabelled clusters as (cluster_id, extent_s, n_content, n_obs),
        ranked by extent x content spread."""

    def cluster_settled(self, modality: str = "voice",
                        only=None) -> dict[int, dict]:
        """{cluster_id: {total_s, settled_s, people, top_name, top_share,
        spread_share, spread_people}}: how much of each cluster carries a
        settled name, and who that name mostly is.

        `top_share` is the impurity signal; a count of names measures
        attribution noise, not mixture. `total_s` is the WHOLE extent, unlike
        `cluster_stats.extent`. Any settled method counts. `only` restricts to
        a set of cluster ids."""

    def content_clusters(self, content_id: int,
                         modality: str = "voice") -> list[dict[str, Any]]:
        """Every cluster present in ONE work, ranked by its share of that work.

        Rows carry `secs_here` / `share_here`, `named_here`, `named_mostly`,
        and `corpus_secs` / `corpus_works` as the blast radius of a verdict
        scoped to the whole cluster."""

    def cluster_samples(self, cluster_id: int, n: int = 3,
                        modality: str = "voice",
                        content_id: int | None = None) -> list[dict[str, Any]]:
        """{external_id, title, start_pos, duration, words} from different
        content. `words` is that turn's transcript, empty where none covers it.
        `content_id` narrows to one content and drops the one-per-work dedup."""

    def dismiss_cluster(self, cluster_id: int, modality: str = "voice",
                        note: str | None = None) -> None:
        """Record that a human looked and could not name this cluster.

        A VERDICT, not a label: it creates no entity and feeds no print, unlike
        naming it "(noise)". Idempotent."""

    def undismiss_cluster(self, cluster_id: int,
                          modality: str = "voice") -> int:
        """Put a dismissed cluster back in the queue. Returns rows removed."""

    def dismissed_clusters(self, modality: str = "voice") -> set:
        """Cluster ids the queue must not ask about: `unnameable`, `suppressed`
        and `split`. Separate values on purpose: after re-clustering a `split`
        deserves a second look and an `unnameable` does not."""

    def settle_cluster_claims(self, cluster_id: int, entity_id: int,
                              modality: str = "voice",
                              methods: tuple[str, ...] = ("voiceprint", "faceprint")
                              ) -> int:
        """Mark the flagged MACHINE claims on this cluster's observations that
        name `entity_id` as settled. -> rows changed. Teaches no print:
        `build_prints` reads human methods only."""

    def replace_cluster_votes(self, modality: str, rows: list[dict],
                              computed_at: str,
                              generation_run_id: int | None = None) -> int:
        """Replace this modality's `cluster_vote` rows, one per cluster. -> rows
        written. `generation_run_id` is the clustering run whose ids the rows
        describe, so a snapshot of ids that no longer exist is refused."""

    def cluster_votes(self, modality: str = "voice") -> list[dict]:
        """Every `cluster_vote` row of the modality, `rivals` decoded. Empty
        until `vote_clusters` has run once, which callers treat as "compute
        live"."""

    def cluster_votes_at(self, modality: str = "voice") -> str | None:
        """When this modality's votes were computed, or None."""

    def cluster_votes_generation(self, modality: str = "voice") -> int | None:
        """The `generation_run_id` the vote snapshot carries, or None."""

    def clustering_state(self, modality: str = "voice") -> dict:
        """-> {"generation": {"run_id", "finished_at"} | None,
            "running_since": str | None}

        The generation is the latest DONE `cluster` (voice) or `cluster_faces`
        (face) run: every cluster_id belongs to it, and the next done run
        renumbers them all, invalidating every snapshot and verdict judged
        against them."""

    def clusters_with_flagged_claims(self, modality: str = "voice",
                                     methods: tuple[str, ...] = ("voiceprint", "faceprint")
                                     ) -> set[int]:
        """The cluster ids whose observations carry at least one flagged
        MACHINE claim."""

    def set_cluster_verdict(self, cluster_id: int, modality: str, verdict: str,
                            note: str | None = None) -> None:
        """Record a verdict on a cluster, one row per (modality, cluster), the
        latest winning. Idempotent. `note` is the only thing that tells a later
        pass which dismissals to re-open."""

    def cluster_verdicts(self, modality: str, verdict: str) -> dict[int, str | None]:
        """{cluster_id: note} for every cluster carrying `verdict`."""

    def label_cluster(self, cluster_id: int, entity_id: int, run_id: int,
                      modality: str = "voice", method: str = "human",
                      content_id: int | None = None,
                      only_unnamed: bool = False,
                      exclude_groups: "list[tuple[int, str]] | None" = None,
                      exclude_observations: "Iterable[int] | None" = None) -> int:
        """Attach a human assertion to every observation in the cluster.

        `exclude_observations` leaves out single turns (a stray turn shares its
        group's diarizer label with the real clip). `exclude_groups` leaves out
        (content_id, local_label) groups. `only_unnamed` skips observations
        already carrying a human name for the role: the unique key includes the
        entity, so a different name would be a second row. `method`
        `human_atypical` records presence without teaching the print.
        `content_id` scopes the verdict to ONE work."""

    def unlabel_cluster(self, cluster_id: int, modality: str = "voice",
                        content_id: int | None = None,
                        entity_ids: "Iterable[int] | None" = None) -> int:
        """Remove the human labels from a cluster. -> rows deleted.

        `content_id` undoes only one work's verdict; `entity_ids` only those
        people's names. Not the review screen's undo (`undo_verdict`): this
        removes every human name in scope, whoever gave it."""

    def entity_face_clusters(self, entity_id: int, modality: str = "face") -> list:
        """Every cluster this entity is claimed in: observations, works, the
        DATE SPAN and methods. The span is what exposes a wrong name.
        """

    def clusters_with_rival_human_names(self, modality: str = "voice") -> set:
        """Clusters where TWO DIFFERENT PEOPLE have been named BY A HUMAN: a
        mixture signal that no share threshold replaces. One grouped read.
        """

    def human_names_on_cluster(self, cluster_id: int, modality: str = "voice",
                               content_id: int | None = None,
                               exclude_groups: "list | None" = None) -> list[dict]:
        """Who a person has ALREADY named on this cluster's observations, under
        the scope a label would take: [{entity_id, name, observations,
        seconds}], most seconds first. `exclude_groups` must be the SAME scope
        the verdict will take, or the double-label guard refuses verdicts that
        would not collide."""

    def record_verdict(self, run_id: int, modality: str, cluster_id: int,
                       entity_id: int, generation_run_id: int | None = None,
                       learn: bool = True, content_id: int | None = None,
                       observations: int = 0, resolution: str | None = None,
                       met: list[dict] | None = None) -> dict:
        """The ledger row for the verdict the `label` run `run_id` just wrote.
        `written` is counted from the assertions carrying the run id. `met` is
        who was already named on those observations and `resolution` what was
        done about them (None, 'replace', 'rest'). -> the row, as `verdict`
        returns it."""

    def verdicts(self, modality: str | None = None, limit: int = 50) -> list[dict]:
        """The ledger, newest first, with the person's name and the scoped
        work's external_id and title. Undone rows included, `undone_at` set."""

    def verdict(self, run_id: int) -> dict | None:
        """One ledger row, or None."""

    def undo_verdict(self, run_id: int) -> int | None:
        """Remove exactly the human assertions the verdict's run wrote and
        stamp `undone_at`. -> rows removed, or None when there is no such
        verdict in this workspace. Idempotent."""

    def labelled_vectors(self, modality: str = "voice"
                         ) -> list[tuple[int, str, "np.ndarray", float, int | None]]:
        """(entity_id, published_at, decoded vec, extent, cluster_id) for
        human-labelled observations only: folding machine guesses back into
        prints compounds attribution errors.

        Narrower than `method='human'`: an observation-anchored assertion on a
        TURN, so rows carrying `HUMAN_DERIVED` never train a print."""

    def entity_id(self, name: str, type: str = "person") -> int:
        """Get-or-create, case-insensitive on name. Raises ValueError for a
        name the workspace has suppressed."""

    def suppressed_names(self) -> set[str]:
        """Names this workspace refuses to enrol, lower-cased."""

    def purge_entity(self, entity_id: int, note: str | None = None) -> dict:
        """Remove a person from the archive and keep them out.

        Records a `suppressed` verdict on every cluster that carried a claim
        about them and the name in `entity_suppression`, then deletes the
        entity (the rest cascades). Returns the name, clusters per modality,
        counts, and the crop keys so the caller can remove the stills.
        Observations stay: they are facts about the video."""

    def get_entities(self) -> list[Entity]: ...

    def entity_names(self) -> dict[int, str]: ...

    def set_gallery_override(self, entity_id: int, value: bool | None) -> None: ...

    def set_entity_metadata(self, entity_id: int, patch: dict) -> None:
        """Merge `patch` into the entity's metadata; a None value removes the
        key. Where a per-entity exception lives, rather than in config."""

    def labelled_extent(self, modality: str = "voice"
                        ) -> list[tuple[int, str | None, float]]:
        """(entity_id, published_at, extent_seconds) per human-labelled
        observation: `labelled_vectors` without decoding the vectors."""

    def entity_prints(self, modality: str = "voice") -> list[tuple[int, str | None]]:
        """(entity_id, partition) per stored print; `partition` is the era
        `build_prints` stamped it with."""

    def modality_extent(self, modality: str) -> float:
        """Total observed seconds in one modality: the ceiling any per-entity
        sum must fit under. A conformance guard, not a product read."""

    def human_turns(self, entity_id: int, modality: str = "voice",
                    content_ids: "Iterable[int] | None" = None) -> list[dict[str, Any]]:
        """One person's HUMAN claims on turns of this modality: `assertion_id`,
        `observation_id`, `content_id`, `start_pos`, `end_pos`, `run_id`, in
        content then time order; `content_ids` narrows it."""

    def entity_human_contents(self, modality: str = "voice") -> dict[int, int]:
        """{entity_id: contents it carries a HUMAN claim in}. Human only, so a
        machine guess spread widely cannot make a guest look like a regular."""

    def entity_gallery_stats(self, modality: str = "voice") -> list[dict[str, Any]]:
        """Per entity: `entity_id`, `type`, `gallery_override`, `appearances`,
        `extent`, the numbers `gallery.qualifies` decides from."""
        """Per entity: appearances, extent, gallery_override for this modality.
        The membership RULE lives in `gallery.qualifies`, never in an adapter."""

    def entity_vectors(self, modality: str = "voice") -> list[tuple[int, "np.ndarray"]]:
        """(entity_id, print) per stored print, deterministically ordered."""

    def segments_for_index(self, since_run_id: int | None = None,
                           content_id: int | None = None
                           ) -> Iterator[dict[str, Any]]:
        """Flat documents joining segment + content + resolved entity, the only
        read shape the search layer needs. `content_id` scopes it to one
        content."""

    def evictable_media(self, limit: int = 200) -> list[dict[str, Any]]:
        """Local recordings that storage already holds, oldest first by id.

        Only rows with BOTH a key (the durable copy) and a path (the cache).
        Never content with a run in flight, which may be reading the file.
        """

    def seen_by_content(self, settled_only: bool = True, floor_s: float = 0.0
                        ) -> dict[str, list[str]]:
        """{external_id: [names]}: who is ON CAMERA in each content, longest
        first, the `heard_by_content` twin under the same gates."""

    def heard_by_content(self, settled_only: bool = True, floor_s: float = 0.0
                         ) -> dict[str, list[str]]:
        """{external_id: [names]}: who is heard in each content, most heard
        first, in one grouped read. `settled_only` and `floor_s` are the public
        gates. Heavy: served memoised, not folded into `catalogue()`."""

    def content_published_between(self, start: str, end: str) -> list[dict[str, Any]]:
        """Every content published in [start, end), oldest first: `{id,
        external_id, title, published_at, duration, extent, extent_unit, uri,
        type, entitlement}`. Bounds compare as text against `published_at`.
        Banned contents are absent; members-only ones are returned WITH their
        entitlement, because a public caller counts them without showing them."""

    def catalogue(self) -> list[dict[str, Any]]:
        """Every content, light: `{external_id, title, published_at, duration,
        searchable}`, newest first, without `list_content`'s per-row rollups.
        `duration` is the catalogued extent, or the last segment's end when
        the source gave none."""

    def list_content(self, query: str | None = None, limit: int = 60,
                     offset: int = 0, sort: str = "recent",
                     looked: bool | None = None) -> list[dict[str, Any]]:
        """Browsable works, newest first, with the counts a card needs, in one
        query. `looked` filters on whether a vision pass stored face
        observations."""

    def count_content(self, query: str | None = None,
                      looked: bool | None = None) -> int:
        """How many works `list_content` would return WITHOUT limit/offset.
        Honours the same filters, or the header count lies about the listing."""

    def content_refs(self, ids: list[int]) -> list[dict[str, Any]]:
        """id, external_id and title for the given ids, workspace-scoped,
        without `list_content`'s rollups."""

    def list_workspaces(self) -> list[dict[str, Any]]:
        """Every workspace in this store, not only the one this handle is scoped to.

        Deliberately UNSCOPED, which is why a store can be opened with
        `workspace=None`. Each row carries `metadata` parsed (empty dict when
        none): whether a workspace is private lives there."""

    def get_workspace(self, slug: str) -> dict[str, Any] | None:
        """One workspace's row (name, description) or None. Unscoped. Theming
        is application configuration, not a column here."""

    def create_workspace(self, slug: str, name: str,
                         description: str | None = None) -> int | None:
        """Create one, or None when the slug is taken. Unscoped. Always an
        explicit act, never a side effect of opening a store."""

    def workspace_metadata(self) -> dict[str, Any]:
        """This workspace's recorded exceptions: `holds` (stages the operator
        has paused, keyed by stage with the time) and other per-workspace
        facts. Empty dict when nothing has been recorded."""

    def set_workspace_metadata(self, patch: dict) -> None:
        """Merge `patch` into this workspace's metadata; a None value removes
        the key. Read-merge-write in one transaction."""

    def update_workspace(self, slug: str, **fields) -> bool:
        """Change `name` or `description`. Unscoped. Never the slug: every URL
        and artifact path is built from it."""

    def delete_workspace(self, slug: str) -> bool | None:
        """Delete an EMPTY workspace. Unscoped. None = no such slug,
        False = holds content (refused), True = deleted.

        The emptiness gate is load-bearing: content, collections and requests
        cascade on workspace(id). The check belongs INSIDE the delete
        statement, or it races anything committing between count and delete."""

    def collection_content_ids(self, collection_id: int) -> list[int]:
        """The content ids one collection holds, workspace-scoped."""

    def content_ids_matching(self, query: str | None = None,
                             looked: bool | None = None) -> list[int]:
        """Every content id the listing's filters match, no page cap: what
        "select all N matching" resolves through."""

    def rebuild_entity_stats(self, entity_id: int | None = None) -> int:
        """Recompute the per-entity rollups (every entity, or one) into
        `entity_stats`, folded by `src/rollup.py`. Returns rows written.

        A FULL rebuild stamps `rollup_state('entity_stats')`; a one-entity fill
        does not, because it is a row filled on read, not the rollup rebuilt."""

    def phrase_hits(self, phrase: str, limit: int = 40,
                    filters: dict | None = None, surface: str = "speech"):
        """Observations whose text CONTAINS this phrase, literally: what `exact`
        means, answered where the text is rather than by a relevance engine
        whose tokenizer may disagree about what a phrase is.

        `surface` picks speech, reading or onscreen. `%` and `_` are the
        characters typed. Ordered by position."""

    def rebuild_entity_readings(self, entity_id: int | None = None) -> int:
        """Recompute the ranked stretches an entity is part of (every entity, or
        one) into `entity_reading`. Returns entities written. A MISS computes
        rather than answering empty, so a lagging rollup is slow, never wrong."""

    def entity_stats_built_at(self) -> str | None:
        """When the whole entity_stats rollup was last rebuilt, or None. Same
        text format as the frequency stamps, so both dialects compare alike."""

    def entity_profile(self, entity_id: int) -> dict[str, Any]:
        """An entity's arc from `entity_stats`, computing and writing the row
        if it is missing: `{content_count, presence, first_appearance,
        last_appearance, by_year, alongside}`. `content_count` is the union over
        channels; `presence` is the map `src/rollup.py` describes."""

    def entity_moments(self, entity_id: int, limit: int = 20
                       ) -> list[dict[str, Any]]:
        """This entity's longest settled turns, across every content."""

    def inventory(self) -> dict[str, Any]:
        """What this workspace contains: content types, position kinds,
        evidence kinds, entity count. A client renders its sections from this
        rather than from a hardcoded list."""

    def screen_presence(self, content_id: int) -> dict[str, Any]:
        """`{analysed, people:[{name, seconds}]}` for one content's named faces.
        `analysed` separates "nobody recognised" from "no frame looked at"."""

    def entity_stats_all(self) -> dict[int, dict[str, Any]]:
        """The STORED rollup for every entity, {entity_id: presence map}, no
        fold (unlike `presence_all`, which is live). Entities never rolled up
        are absent, not zero."""

    def engine_advertised(self, engine: str, capabilities) -> None:
        """Record that `engine` said, NOW, that it can do `capabilities`.
        Stored rather than held in process, because the process serving pages
        is not the one engines claim against. `seen_at` is the DATABASE's
        clock, so hosts with drifting clocks agree.
        """

    def engines_seen(self, within_s: float) -> list:
        """[{engine, capabilities, seconds_ago}] for engines that advertised
        inside `within_s`. Empty means NOBODY HAS ASKED recently: read it as
        "unknown", never as "nothing can be done"."""

    def coverage_by_content(self, settled_only: bool = True) -> dict:
        """{content_id: named_seconds / spoken_seconds} for every content with
        speech, settled claims only.

        SECONDS, not segments: a segment is a transcription boundary. A content
        with no speech is ABSENT rather than 0.0: "nothing to name" is not
        "nothing named".
        """

    def bookends(self, entity_id: int, floor_s: float = 0.0,
                 settled_only: bool = True) -> dict[str, dict[str, Any]]:
        """{modality: {"first": row, "last": row}}: the first and last content
        this entity reaches through EACH channel, gated.

        Separate from the rollup's `first_appearance`, which has no floor, so
        one mis-hit second dates a person. The gate is on the read, the same
        one the episode page uses. `floor_s` applies to the extent summed per
        (content, modality) and only where the content measures in SECONDS.
        """

    def presence_all(self) -> dict[int, dict[str, Any]]:
        """presence() for every entity in one pass: {entity_id: map}."""

    def presence(self, entity_id: int) -> dict[str, Any]:
        """Which channels an entity reaches a content THROUGH, as the
        modality-keyed map `src/rollup.py` defines.

        A plain key counts contents and how much of them, in the content's OWN
        unit; a `+`-joined key counts the intersection. `in_contents_with`
        counts contents reached through one channel where ANOTHER was observed
        at all, which tells a real absence from a processing gap."""

    def face_gallery(self, limit: int = 60) -> list[dict[str, Any]]:
        """Face clusters that carry a name, with how much they cover. Every one
        is a PROPOSAL (`link_identities` reads them off voice labels) and
        carries `reviewed` false until a person confirms it."""

    def rank_portraits(self, limit: int = 4) -> dict[int, list[dict[str, Any]]]:
        """For every entity, the face observations that best stand for them,
        best first: observation_id, content_id, start_pos, end_pos.

        Chosen per PERSON, never from a cluster id, which is renumbered on
        every run. Rows carry a `crop_key` and rank settled before flagged,
        human before machine, then median detection score, track length, id.
        Too slow for a request: the entity_stats stage stores it as
        `entity_media` rows of kind `portrait`."""

    def replace_entity_media(self, kind: str, rows: dict[int, list[dict[str, Any]]],
                             run_id: int) -> int:
        """Rewrite the DERIVED rows of one kind: delete every row of that kind
        that carries a run, then write `rows` ({entity_id: [span dicts with
        content_id, start_pos, end_pos, optional observation_id]}) with this
        run, numbered after any pinned rows. A kind outside
        `rollup.MEDIA_KINDS` is refused before anything is written. Returns the
        rows written."""

    def pin_entity_media(self, entity_id: int, kind: str, *, content_id: int | None = None,
                         start_pos: float | None = None, end_pos: float | None = None,
                         observation_id: int | None = None, uri: str | None = None) -> int:
        """A person links one piece of media to an entity: a span of a content,
        or a URI outside the archive, never both. Written with no run, which is
        what makes it survive every rebuild. Returns its sequence number."""

    def portrait_candidate(self, observation_id: int, entity_id: int) -> dict:
        """{content_id, start_pos, end_pos, settled} for one observation, or
        None. `settled` is whether a SETTLED claim about this entity hangs off
        it; a portrait from a flagged claim would show an unreviewed guess. One
        read, so the two answers cannot disagree."""

    def unpin_entity_media(self, entity_id: int, kind: str,
                           observation_id: int) -> int:
        """Release a portrait an operator pinned, never a derived one. Returns
        how many went. `produced_by_run_id IS NULL` is what marks a person's
        choice, the same predicate `replace_entity_media` relies on."""

    def entity_media(self, name: str, kind: str) -> list[dict[str, Any]]:
        """One entity's media of one kind, by name (case per the column's
        collation), in sequence order: external_id, start_pos, end_pos, uri,
        and `track` and `key` when the row points at an observation. [] for a
        name never linked."""

    def entity_media_all(self, kind: str) -> dict[int, list[dict[str, Any]]]:
        """`entity_media` for every entity that has rows of that kind."""

    # The brain: an authored lore graph. Nodes and edges point at their
    # evidence through refs. `method` on a ref keeps derived pointers apart
    # from authored ones, which no rebuild may touch. The `kind` and
    # `relation` vocabulary lives in `src/lore.py`, not in a CHECK.

    def upsert_lore_node(self, node: dict) -> int:
        """Write or update one node by `slug`. Keys: slug, kind, name, and
        optionally aliases (list of str), summary, body, entity_id, status
        (draft | published), authored_by. An existing node keeps every field
        the incoming dict leaves None; aliases are UNIONED, never replaced.
        Returns the node id."""

    def lore_node(self, slug: str) -> dict | None:
        """One node by slug with aliases decoded, or None."""

    def lore_nodes(self, status: str | None = None) -> list[dict]:
        """Every node, oldest first; `status` narrows to draft or published."""

    def upsert_lore_edge(self, a: int, b: int, relation: str, weight: float = 1.0,
                         note: str | None = None, authored_by: str | None = None) -> int:
        """Write or update the edge (a, b, relation); a second write moves
        `weight` and `note` when given. `a == b` is refused by the schema.
        Returns the edge id."""

    def lore_edges(self, node_id: int | None = None) -> list[dict]:
        """Edges, each with both endpoints' slugs; `node_id` narrows to the
        edges touching one node, in either direction."""

    def add_lore_ref(self, ref: dict) -> int:
        """One pointer for a node or an edge (exactly one of node_id, edge_id):
        content_id with optional start_pos/end_pos, and/or observation_id,
        and/or entity_id; role, quote, method (authored by default),
        produced_by_run_id (NULL for authored). The same owner, targets, method
        AND QUOTE is one row (a re-import returns the existing id); a different
        quote at the same place is a second row. Returns the ref id."""

    def lore_refs(self, node_id: int | None = None, edge_id: int | None = None) -> list[dict]:
        """Refs of one owner with the content's external_id, title,
        published_at, extent_unit and uri, and the entity's name, beside the
        raw columns. Oldest episode first, then by position."""

    def lore_kinds(self) -> list[dict]:
        """The workspace's declared lore vocabulary, in display order:
        `{kind, label, description, spoken, chapters, hue, ord, status,
        proposed_by}`. No kind is known by name anywhere else."""

    def upsert_lore_kind(self, k: dict) -> None:
        """Declare or update one kind. Absent fields keep what is there.
        Setting `chapters` on one kind clears it on the others: recurring
        chapter titles are written as exactly one kind."""

    def lore_refs_for_content(self, content_id: int) -> list[dict]:
        """Every ref pointing INTO one content, with its node's slug, kind and
        name beside the raw columns, ordered by position."""

    def lore_node_refs_between(self, start: str, end: str) -> list[dict]:
        """Every ref of a NODE into a content published in [start, end), bounds
        compared as text against `published_at`. Beside the raw columns: the
        content's external_id, published_at and entitlement, and the node's
        slug, kind, name and status. Banned contents are absent. Oldest content
        first, then by position."""

    def lore_node_reach(self, node_ids: Iterable[int],
                        hide_entitled: bool = False) -> dict[int, dict]:
        """node id -> {episodes, first}: the distinct contents a node has a ref
        into, and the earliest `published_at` among them. Banned contents never
        count; `hide_entitled` drops members-only ones too. A node with no ref
        into a content is absent."""

    def lore_refs_to_seek(self, ref_ids: list[int] | None = None,
                          missing_only: bool = True) -> list[dict]:
        """The refs `lore.derive_seek` places: authored ones (no run, method
        neither phrase nor chapter) with a content, a start and an end, as
        `{id, content_id, start_pos, end_pos, quote, seek_pos}` ordered by
        content then id. `missing_only` keeps those with no `seek_pos` yet;
        `ref_ids` narrows to those ids."""

    def set_lore_seek(self, pairs: Iterable[tuple[int, float | None]]) -> int:
        """(ref_id, seek_pos) for many refs in one transaction; None clears
        it back to "not placed". Refs of another workspace are not touched.
        Returns the pairs written."""

    def lore_ref_stats(self) -> dict[str, dict[int, dict]]:
        """{"node": {node_id: {refs, episodes, authored, authored_episodes,
        first, last, by_year}}, "edge": {edge_id: {...}}} over every ref.
        `refs`, `episodes` and `by_year` count derived refs too; `authored` and
        `authored_episodes` count only refs with no run. One query."""

    def chapter_marks(self) -> list[dict]:
        """Every publisher chapter mark in the workspace: `{id, content_id,
        start_pos, end_pos, title}`, banned contents left out, oldest content
        first then by position."""

    def replace_derived_lore_refs(self, method: str, run_id: int, rows: list[dict]) -> int:
        """Rewrite the DERIVED refs of one method: delete every ref of that
        method that carries a run, write `rows` (add_lore_ref dicts) with this
        run. Authored refs (no run) are never touched. Returns rows written."""

    def record_lore_pass(self, content_id: int, pass_name: str, notes: str | None = None) -> None:
        """A reader has been through this content for this pass; idempotent."""

    def lore_passes(self, pass_name: str) -> set[int]:
        """The content ids a pass has covered."""

    def lore_pass_coverage(self, pass_name: str) -> dict:
        """`{read, of, first, last}`: contents covered, contents there are, and
        the published dates of the oldest and newest covered. Banned contents
        are not counted on either side."""

    def latest_human_touch(self, modality: str) -> str | None:
        """When a person last labelled or judged something in this modality,
        or None. The newer of the last human assertion and the last
        `cluster_verdict`, in the ledger's text format so it compares against
        a run's `finished_at`."""

    def clusters_touched_since(self, modality: str,
                               when: str | None) -> "set[int]":
        """Which clusters carry a human label newer than `when` (None means
        "ever"): the set to leave out of a vote snapshot older than the label."""

    def clusters_labelled_since(self, modality: str,
                                when: str | None) -> int:
        """How many clusters a person has named since `when` (None means
        "ever"). Counted by CLUSTER, not assertion: one verdict writes an
        assertion on every observation in the cluster.
        """
        ...

    def notables(self, limit: int = 5) -> dict[str, Any]:
        """Superlatives a reader finds interesting: who turns up most, who
        talks most, who is never far from whom, who took over a whole work,
        who arrived last. Not "longest turn": segments are capped at 30s."""

    def find_in_content(self, content_id: int, phrase: str,
                        limit: int = 500) -> list[dict[str, Any]]:
        """Every spoken line inside ONE content that contains the phrase, in
        order, with who said it and where.

        The match is a SUBSTRING, like a browser's find, deliberately not the
        archive's whole-word match. `%` and `_` are the characters typed.
        Complete rather than ranked; `limit` is a ceiling against a runaway,
        and a limit that binds cuts the END of the episode off.
        """

    def corpus_trends(self) -> list[dict[str, Any]]:
        """Per publication year: works held, runtime, mean cast size, share of
        speech attributed. Counts what is INDEXED, not what was published."""

    def corpus_stats(self, hide_entitled: bool = False) -> dict[str, Any]:
        """Headline counts for this workspace: content held, runtime, attributed share.

        As (named / total): `attributed` over `segments` for speech,
        `tracks_named` over `tracks` for faces, and in SECONDS
        `spoken_named_s` over `spoken_s`, `seen_named_s` over `seen_s`. Only
        SETTLED claims (`needs_review=0`) count."""


@runtime_checkable
class Queue(Protocol):
    """Exclusive ownership of work units: claim, keep alive, close.

    Scheduling reaches the queue through this and never through a backend
    directly, so a message broker can replace the database queue. Do not add
    a second queue.
    """

    def claim(self, stage: str, content_id: int | None = None,
              lease_s: float = 900.0,
              request_id: int | None = None) -> int | None:
        """Own one unit exclusively, or None when another holder has it."""

    def heartbeat(self, run_id: int) -> bool:
        """Keep a claim alive. False when the claim was already lost."""

    def finish(self, run_id: int, status: str = "done",
               error: str | None = None) -> bool:
        """Close a claimed unit. False when the claim was already lost: the
        caller's work must not be recorded as if it still owned it."""


@runtime_checkable
class Source(Protocol):
    """Turns a URI into zero or more works, then fetches their media."""

    name: str

    content_type: str
    """What this source produces by default -- one of `content.type`'s
    vocabulary. Declared by the adapter because the adapter is the only thing
    that knows: `catalog.add` used to hardcode `episode`, which made three of
    the four declared values unreachable from anywhere in the tree (#259)."""

    def handles(self, uri: str) -> bool:
        """True if this adapter recognises the URI."""

    def resolve(self, uri: str, limit: int | None = None) -> Iterator[SourceItem]:
        """Yield one item for a single work, many for a collection. Metadata only,
        no media transferred."""

    def fetch_media(self, item: SourceItem, dest_dir: Path) -> Path | None:
        """Retrieve the media for one item. Returns the local path, or None if
        the source is text-only and has no separate media file."""

    def kind_of(self, uri: str) -> str:
        """'work' for one item (walked once), 'catalogue' for anything that
        lists many (re-walked)."""

    def collection_for(self, uri: str) -> Collection | None:
        """The grouping this URI belongs to, if the source knows one. None means
        the caller should treat the results as standalone."""


@runtime_checkable
class SearchIndex(Protocol):
    """A derived, disposable projection of segment text: anything here must be
    reconstructable from the Store alone.
    """

    def rebuild(self, documents: Iterable[dict[str, Any]]) -> int:
        """Replace the whole index. Returns documents written."""

    def upsert(self, documents: Iterable[dict[str, Any]]) -> int: ...

    def delete_content(self, content_id: int) -> None:
        """Drop one content's documents before a reindex: `upsert` is keyed on
        segment_id and re-attribution issues new ones, so stale rows would
        survive as hits that resolve to nothing."""

    def query(self, text: str, filters: dict[str, Any] | None = None,
              limit: int = 20, mode: str = "words") -> list[SearchHit]:
        """`words`: every word must appear, typos forgiven. `exact`: the
        literal string, in order, no typos."""

    def documents(self, ids: Iterable[int]) -> dict[int, dict[str, Any]]:
        """The indexed documents with these primary keys, keyed by it; a key
        the index has not seen is absent. Lists come back as lists on both
        backends."""

    def drop(self) -> None: ...
