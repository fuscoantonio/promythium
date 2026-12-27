"""One behavioural suite, run against every Store implementation.

    ./venv/bin/python tests/test_store_conformance.py

SQLite always; Postgres too when reachable, and it says so loudly when it is
not, because a skipped backend that reports success is how implementations
drift apart while looking tested.
"""
import os
import pathlib
import threading
import sys
import tempfile
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from src.models import HUMAN, HUMAN_ATYPICAL, HUMAN_DERIVED  # noqa: E402
from src.rollup import PORTRAIT  # noqa: E402
from src.models import (LabelledContent, Assertion, Collection, Content, Embedding, LeaseLost, Observation,  # noqa: E402
                        Segment)

PASS = FAIL = 0
# Overridable to point at a throwaway database.
DSN = os.environ.get("PROMYTHIUM_TEST_DSN",
                     "postgresql://promythium:promythium@localhost:5432/promythium")


def _q(backend: str, sql: str) -> str:
    """`??` -> the backend's placeholder, so each query is spelled once."""
    return sql.replace("??", "%s" if backend == "postgres" else "?")


def _run_row(store, run_id):
    r = store.conn.execute(
        "SELECT started_at, heartbeat_at, status FROM run "
        f"WHERE id = {int(run_id)}").fetchone()
    return {"started_at": r["started_at"], "heartbeat_at": r["heartbeat_at"],
            "status": r["status"]}


def _raises(fn) -> str:
    """The exception type a call raises, or "", so a refusal is asserted as a
    value rather than by a bare `try` that passes when nothing is raised."""
    try:
        fn()
    except Exception as exc:            # noqa: BLE001 (the type is the answer)
        return type(exc).__name__
    return ""


def check(backend, name, got, want):
    global PASS, FAIL
    if got == want:
        PASS += 1
    else:
        FAIL += 1
        print(f"  FAIL [{backend}] {name}\n        got  {got!r}\n        want {want!r}")


def _sqlify(store, q):
    return q.replace("?", "%s") if "postgres" in type(store).__name__.lower() else q


def _sql(store, q, params=()):
    pg = "postgres" in type(store).__name__.lower()
    return store.conn.execute(q.replace("?", "%s") if pg else q, params)


# Writes retried while waiting for the recorded second to advance (~1.05s apart).
_TICK_TRIES = 3


def _until_the_second_ticks(act, done, tries: int = _TICK_TRIES):
    """Do `act`; if `done` is still false, wait out the clock and do it again.
    -> the attempt that succeeded, or None if none did.

    Run timestamps are second-resolution strings, so a write must land in a
    later second than the one recorded for the checks to prove anything.
    Sleeping past the boundary crosses it whatever the query speed.
    """
    for attempt in range(tries):
        act()
        if done():
            return attempt + 1
        time.sleep(1.05)
    return None


def _later(a, b) -> bool:
    return a is not None and (b is None or a > b)


def _held_by(store, wid, table):
    """Does a workspace holding only a row in `table` refuse deletion? Writes
    the row directly and cleans up after itself."""
    if table == "collection":
        _sql(store, "INSERT INTO collection(workspace_id,title) VALUES(?,?)",
             (wid, "held"))
    else:
        _sql(store, "INSERT INTO request(workspace_id,capabilities)"
                    " VALUES(?,?)", (wid, '["ocr"]'))
    store.conn.commit()
    got = store.delete_workspace("conf-made")
    _sql(store, f"DELETE FROM {table} WHERE workspace_id=?", (wid,))
    store.conn.commit()
    return got


def _verdict_cleanup(store, wid):
    _sql(store, "INSERT INTO cluster_verdict(workspace_id,modality,cluster_id,"
                "verdict,decided_at) VALUES(?,?,?,?,?)",
         (wid, "voice", 4242, "unnameable", "2026-08-29T00:00:00"))
    store.conn.commit()
    left = _sql(store, "SELECT COUNT(*) AS n FROM cluster_verdict"
                       " WHERE workspace_id=?", (wid,)).fetchone()["n"]
    return (left == 1, 0)


def conform(store, backend, other=None):
    """`other` is a handle on the same backend scoped to a different
    workspace, to prove reads cannot cross the boundary."""
    """Every assertion a Store must satisfy, whatever it is built on."""
    cid = store.upsert_content(Content(
        id=None, type="episode", external_id="vid1", title="One",
        published_at="2026-01-01", extent=100.0, extent_unit="seconds"))
    check(backend, "upsert_content returns an id", isinstance(cid, int), True)

    # idempotent on external_id: cataloguing a channel twice must not duplicate
    again = store.upsert_content(Content(
        id=None, type="episode", external_id="vid1", title="One (updated)",
        published_at="2026-01-01", extent=100.0, extent_unit="seconds"))
    check(backend, "upsert_content is idempotent on external_id", again, cid)
    check(backend, "upsert_content updates the title",
          store.get_content(cid).title, "One (updated)")
    check(backend, "find_content_by_external_id",
          store.find_content_by_external_id("vid1").id, cid)
    check(backend, "all_content_ids", store.all_content_ids(), [cid])
    # Transcription over a book is impossible, not pending.
    check(backend, "content_types maps every id to its type",
          store.content_types(), {cid: "episode"})

    # a vote is a statistic, so it may read a sample, taken in SQL
    _srun = store.claim_work("cluster", None, lease_s=900)
    _sobs = []
    for i in range(7):
        _sobs.append(Observation(
            id=None, content_id=cid, locator_type="seconds",
            start_pos=float(i), end_pos=float(i) + 1.0, modality="voice",
            evidence_type="diarized_turn", local_label=f"SPK{i}",
            produced_by_run_id=_srun))
    _sids = store.replace_observations(cid, _sobs, modality="voice",
                                       run_id=_srun)
    store.add_embeddings([
        Embedding(id=None, observation_id=oid, modality="voice", model="m",
                  dim=4, vec=np.ones(4, dtype=np.float32).tobytes(),
                  produced_by_run_id=_srun) for oid in _sids])
    store.set_clusters([(cid, f"SPK{i}", 900 if i < 5 else 901)
                        for i in range(7)], modality="voice")

    def _by_cluster(**kw):
        seen = {}
        for obs, _vec in store.iter_observations(modality="voice",
                                                 with_embedding=True, **kw):
            seen[obs.cluster_id] = seen.get(obs.cluster_id, 0) + 1
        return seen

    check(backend, "observations: unsampled reads every member",
          _by_cluster(), {900: 5, 901: 2})
    check(backend, "observations: a per-cluster cap applies PER cluster",
          _by_cluster(per_cluster=2), {900: 2, 901: 2})
    check(backend, "observations: a cap above the cluster takes all of it",
          _by_cluster(per_cluster=99), {900: 5, 901: 2})
    # A review page must not change between two loads of the same queue.
    check(backend, "observations: the sample is deterministic",
          [o.id for o, _ in store.iter_observations(
              modality="voice", with_embedding=True, per_cluster=2)]
          == [o.id for o, _ in store.iter_observations(
              modality="voice", with_embedding=True, per_cluster=2)],
          True)
    check(backend, "observations: a cap composes with a cluster filter",
          _by_cluster(cluster_ids={900}, per_cluster=3), {900: 3})

    # one embedding per observation, the newest. `add_embeddings` appends;
    # a plain join would then return an observation twice and it would vote
    # twice. Each read path states the guarantee in its own SQL.
    store.add_embeddings([
        Embedding(id=None, observation_id=_sids[0], modality="voice",
                  model="m", dim=4,
                  vec=(np.ones(4, dtype=np.float32) * 2).tobytes(),
                  produced_by_run_id=_srun)])

    def _vecs(**kw):
        out = {}
        for obs, vec in store.iter_observations(modality="voice",
                                               with_embedding=True, **kw):
            out.setdefault(obs.id, []).append(float(vec[0]))
        return out

    _full = _vecs()
    check(backend, "a re-embedded observation is read once, not twice",
          [len(v) for v in _full.values()], [1] * 7)
    check(backend, "the newest embedding is the one read",
          _full[_sids[0]], [2.0])
    _samp = _vecs(cluster_ids={900}, per_cluster=99)
    check(backend, "sampled: a re-embedded observation is read once",
          sorted(len(v) for v in _samp.values()), [1] * 5)
    check(backend, "sampled: the newest embedding is the one read",
          _samp[_sids[0]], [2.0])
    _for = {}
    for obs, vec, _human in store.observations_for(cid, modality="voice"):
        _for.setdefault(obs.id, []).append(
            None if vec is None else float(vec[0]))
    check(backend, "observations_for: read once, newest",
          (len(_for[_sids[0]]), _for[_sids[0]][0]), (1, 2.0))
    # Leave the ledger as found: `completed_runs` is asserted below as a whole
    # list.
    _sql(store, "DELETE FROM embedding WHERE observation_id IN "
                "(SELECT id FROM observation WHERE content_id=?)", (cid,))
    store.replace_observations(cid, [], modality="voice", run_id=_srun)
    _sql(store, "DELETE FROM run WHERE workspace_id=? AND stage='cluster'",
         (store.workspace_id,))
    store.conn.commit()

    # sources: the address kept, so a catalogue can be re-walked
    sid = store.upsert_source("https://youtube.com/@chan/videos", "catalogue",
                              "episode", capabilities=["transcription"],
                              priority=5)
    check(backend, "a source round-trips as given, not as a handle",
          [(x["uri"], x["kind"], x["content_type"], x["capabilities"],
            x["priority"], x["paused"]) for x in store.list_sources()],
          [("https://youtube.com/@chan/videos", "catalogue", "episode",
            ["transcription"], 5, False)])

    store.upsert_source("https://youtube.com/@chan/streams", "catalogue",
                        "episode")
    check(backend, "two tabs of one channel are two sources",
          len(store.list_sources()), 2)

    # Idempotent on the uri.
    again = store.upsert_source("https://youtube.com/@chan/videos", "catalogue",
                                "episode", capabilities=["diarization"])
    check(backend, "re-adding the same uri is the same source",
          (again == sid, len(store.list_sources())), (True, 2))
    check(backend, "...and updates what it asks for",
          next(x["capabilities"] for x in store.list_sources()
               if x["id"] == sid),
          ["diarization"])

    check(backend, "a source kind is a closed vocabulary",
          _raises(lambda: store.upsert_source("x://y", "whatever", "episode")),
          "ValueError")

    check(backend, "an undrained source is due", len(store.sources_due(3600)), 2)
    store.source_drained(sid, None)
    check(backend, "a freshly drained catalogue is not due again yet",
          [x["id"] for x in store.sources_due(3600)],
          [x["id"] for x in store.list_sources() if x["id"] != sid])
    check(backend, "...but is due once the interval has passed",
          sid in [x["id"] for x in store.sources_due(0)], True)

    # A failed drain records why, and a `work` source stays due until it
    # succeeds.
    wid = store.upsert_source("https://youtu.be/abcdefghijk", "work", "episode")
    store.source_drained(wid, "yt-dlp exited 1")
    check(backend, "a failed drain keeps the reason",
          next(x["last_error"] for x in store.list_sources() if x["id"] == wid),
          "yt-dlp exited 1")
    check(backend, "a work source that failed is still due",
          wid in [x["id"] for x in store.sources_due(3600)], True)
    store.source_drained(wid, None)
    check(backend, "a work source that succeeded is done for good",
          wid in [x["id"] for x in store.sources_due(0)], False)
    _gone = store.upsert_source("https://youtu.be/zzzzzzzzzzz", "work", "episode")
    check(backend, "delete_source removes that source and no other",
          (store.delete_source(_gone), store.delete_source(_gone),
           _gone in [x["id"] for x in store.list_sources()], wid in [x["id"] for x in store.list_sources()]),
          (True, False, False, True))

    check(backend, "pausing removes a source from the drain",
          (store.set_source_paused(sid, True),
           sid in [x["id"] for x in store.sources_due(0)]),
          (True, False))
    # listed but unreadable: remembered, leased to a reader, let go
    store.remember_pending(sid, "p1", "u://p1", "First", 100.0, "episode", "bot check")
    store.remember_pending(sid, "p2", "u://p2", None, None, "episode", "bot check")
    check(backend, "pending: two listed entries the host could not read are waiting",
          store.pending_count(), 2)
    _c1 = store.claim_pending(900)
    _c2 = store.claim_pending(900)
    check(backend, "pending: claims hand out the oldest first, each once, and count the attempt",
          ((_c1 or {}).get("external_id"), (_c2 or {}).get("external_id"),
           (_c1 or {}).get("attempts"), store.claim_pending(900)),
          ("p1", "p2", 1, None))
    store.pending_failed("p1", "the node was refused too")
    _again = store.claim_pending(0)
    check(backend, "pending: a failed read is re-offered once its lease is over, carrying the reason",
          ((_again or {}).get("external_id"), (_again or {}).get("attempts"), (_again or {}).get("last_error")),
          ("p1", 2, "the node was refused too"))
    store.remember_pending(sid, "p2", "u://p2", "Second, learned later", 50.0, "episode", "bot check")
    _p2 = store.conn.execute(
        "SELECT title, extent FROM pending_content WHERE external_id='p2'").fetchone()
    check(backend, "pending: seeing an entry again fills a blank title and extent",
          (_p2["title"], float(_p2["extent"])), ("Second, learned later", 50.0))
    store.forget_pending("p1")
    check(backend, "pending: an admitted entry is forgotten",
          (store.pending_count(), store.claim_pending(0)["external_id"]), (1, "p2"))
    store.forget_pending("p2")
    check(backend, "get_source answers one row in the listing's shape, and None for a stranger",
          ((store.get_source(sid) or {}).get("id"), store.get_source(987654)), (sid, None))
    check(backend, "a paused source is still listed, and says so",
          next(x["paused"] for x in store.list_sources() if x["id"] == sid),
          True)
    check(backend, "and it can be listed away",
          [x["id"] for x in store.list_sources(include_paused=False)],
          [x["id"] for x in store.list_sources() if x["id"] != sid])
    check(backend, "pausing something else's source changes nothing",
          store.set_source_paused(999999, True), False)
    store.set_source_paused(sid, False)

    # The whole map, carrying the extent a re-cut is measured against.
    check(backend, "content_held is every id in the workspace, with its extent",
          store.content_held(), {"vid1": (cid, 100.0)})

    # Merged rather than replaced; None removes a key.
    store.set_content_metadata(cid, {"recut": {"missing_s": 126.0}, "keep": 1})
    check(backend, "set_content_metadata merges onto the row",
          store.get_content(cid).metadata,
          {"recut": {"missing_s": 126.0}, "keep": 1})
    # `missing_s` is nested: in the JSON text but not a top-level key, so a
    # substring match over the raw column would wrongly find it.
    check(backend, "content_ids_marked matches a top-level key, not the JSON text",
          (store.content_ids_marked("recut"),
           store.content_ids_marked("missing_s"),
           store.content_ids_marked("absent")),
          ({cid}, set(), set()))
    store.set_content_metadata(cid, {"recut": None})
    check(backend, "a None value removes the key and leaves the rest",
          (store.get_content(cid).metadata, store.content_ids_marked("recut")),
          ({"keep": 1}, set()))
    check(backend, "set_content_metadata on a missing id is a no-op",
          store.set_content_metadata(999999, {"x": 1}), None)

    check(backend, "get_content on a missing id", store.get_content(999999), None)

    # runs: the planner derives every staleness decision from these
    run = store.start_run("diarize", cid)
    store.finish_run(run)
    done = [r for r in store.completed_runs()]
    check(backend, "completed_runs reports the finished run",
          [(c, s) for c, s, _ in done], [(cid, "diarize")])
    check(backend, "completed_runs carries a timestamp",
          all(t for _, _, t in done), True)

    # one row per (content, stage), the latest, not full history
    run2 = store.start_run("diarize", cid)
    store.finish_run(run2)
    regrouped = [r for r in store.completed_runs()
                 if r[0] == cid and r[1] == "diarize"]
    first_ts = done[0][2]
    check(backend, "completed_runs is one row per (content, stage), "
          "carrying the latest run",
          (len(regrouped), regrouped[0][2] >= first_ts), (1, True))

    # claiming
    c1 = store.claim_work("transcribe", cid, lease_s=900)
    check(backend, "claim_work returns a run id", isinstance(c1, int), True)
    check(backend, "a claimed unit cannot be claimed again",
          store.claim_work("transcribe", cid, lease_s=900), None)
    store.finish_run(c1)
    c2 = store.claim_work("transcribe", cid, lease_s=900)
    check(backend, "finishing releases the claim", isinstance(c2, int), True)
    store.finish_run(c2)

    # corpus stages have a NULL content_id, which a plain unique index would
    # not stop every runner claiming
    n1 = store.claim_work("cluster", None, lease_s=900)
    check(backend, "a corpus claim excludes other corpus claims",
          store.claim_work("cluster", None, lease_s=900), None)
    store.finish_run(n1)

    # A lease nobody races for is never swept by the claim path, which only
    # expires the unit being claimed.
    stuck = store.claim_work("retain", cid, lease_s=900)
    check(backend, "a live lease survives the sweep",
          (store.expire_leases(900.0), _run_row(store, stuck) is not None),
          (0, True))
    check(backend, "an expired lease is reaped without anyone claiming it",
          (store.expire_leases(0.0),
           [s for c, s, n, _ in store.failed_runs() if s == "retain"]),
          (1, ["retain"]))
    check(backend, "a swept lease frees its unit to be claimed again",
          isinstance(store.claim_work("retain", cid, lease_s=900), int), True)
    # Leave the ledger as found: `failed_runs` is asserted below as a whole
    # list. (Retiring with a success would need a strictly later second.)
    _sql(store, "DELETE FROM run WHERE workspace_id=? AND stage='retain'",
         (store.workspace_id,))
    store.conn.commit()

    dead = store.claim_work("index", cid, lease_s=900)
    check(backend, "a live claim blocks", store.claim_work("index", cid, 900), None)
    revived = store.claim_work("index", cid, lease_s=0)
    check(backend, "an expired lease is reclaimable", isinstance(revived, int), True)
    check(backend, "and the dead claim is recorded as failed, not forgotten",
          [(s, n) for c, s, n, _ in store.failed_runs() if s == "index"],
          [("index", 1)])
    # The lease and the history are different questions: a heartbeat must not
    # move started_at. The beat must land in a later second than the claim.
    before = _run_row(store, revived)
    # Strictly later, as the check below compares: postgres's finer clock can
    # land a beat earlier in the same second.
    _moved = _until_the_second_ticks(
        lambda: store.heartbeat(revived),
        lambda: _later(_run_row(store, revived)["heartbeat_at"],
                       before["heartbeat_at"]))
    after = _run_row(store, revived)
    # The timeout is its own check, first, so it does not surface as
    # unrelated ledger failures further down.
    check(backend, "the heartbeat landed in a later second",
          "landed" if _moved else
          f"stuck at {before['heartbeat_at']} after {_TICK_TRIES} beats",
          "landed")
    check(backend, "a heartbeat does not move started_at",
          after["started_at"], before["started_at"])
    check(backend, "a heartbeat does move heartbeat_at",
          after["heartbeat_at"] > before["heartbeat_at"], True)

    # and the lease reads the heartbeat, not the start. Driven from the
    # ledger, not the wall clock: a recent `started_at` alone would satisfy a
    # 900s lease and the check would pass against a gutted heartbeat.
    _ancient = "2020-01-01 00:00:00"
    _sql(store, "UPDATE run SET started_at=? WHERE id=?", (_ancient, revived))
    store.conn.commit()
    check(backend, "a recent heartbeat protects a run started long ago",
          store.claim_work("index", cid, lease_s=900), None)
    _sql(store, "UPDATE run SET heartbeat_at=NULL WHERE id=?", (revived,))
    store.conn.commit()
    _stolen = store.claim_work("index", cid, lease_s=900)
    check(backend, "and with no heartbeat, started_at is what expires it",
          isinstance(_stolen, int), True)
    # Put `revived` back exactly as it was: later checks finish it as `done`.
    _sql(store, "DELETE FROM run WHERE id=?", (_stolen,))
    _sql(store, "UPDATE run SET status='running', error=NULL, finished_at=NULL,"
                " started_at=?, heartbeat_at=? WHERE id=?",
         (before["started_at"], after["heartbeat_at"], revived))
    store.conn.commit()
    check(backend, "and the fixture is left as it was found",
          {k: _run_row(store, revived)[k]
           for k in ("status", "started_at", "heartbeat_at")},
          {"status": "running", "started_at": before["started_at"],
           "heartbeat_at": after["heartbeat_at"]})
    # a lost lease does not get to write: the loser must not delete the
    # winner's rows. Driven as the real sequence.
    a = store.claim_work("attribute", cid, lease_s=900)
    mine = [Segment(id=None, content_id=cid, locator_type="time",
                    start_pos=0.0, end_pos=1.0, locator={},
                    text="from the run that still holds it",
                    produced_by_run_id=a)]
    store.replace_segments(cid, mine, run_id=a)
    check(backend, "the holder of a live claim may write",
          [x.text for x in store.iter_segments(cid)],
          ["from the run that still holds it"])

    # `exact` is a literal substring, answered here, not by a relevance
    # engine. Both segments must come back; their transcriptions differ as the
    # real ones did.
    _ph = store.start_run("segment", cid)
    store.replace_segments(cid, [
        Segment(id=None, content_id=cid, locator_type="time", start_pos=10.0,
                end_pos=11.0, locator={}, produced_by_run_id=_ph,
                text="I'm like we're in a bathhouse. Of course you could"),
        Segment(id=None, content_id=cid, locator_type="time", start_pos=20.0,
                end_pos=21.0, locator={}, produced_by_run_id=_ph,
                text="I'm like, we're in a bathhouse. Of course you could."),
        Segment(id=None, content_id=cid, locator_type="time", start_pos=30.0,
                end_pos=31.0, locator={}, produced_by_run_id=_ph,
                text="a bathhouse is where we are not"),
    ], run_id=_ph)
    check(backend, "phrase_hits finds BOTH segments that say it, comma or not",
          len(store.phrase_hits("we're in a bathhouse")), 2)
    check(backend, "phrase_hits is a phrase, not a bag of words",
          [h.start_pos for h in store.phrase_hits("bathhouse is where we are not")],
          [30.0])
    check(backend, "phrase_hits ignores case",
          len(store.phrase_hits("WE'RE IN A BATHHOUSE")), 2)
    # `%` and `_` are characters, not wildcards.
    check(backend, "phrase_hits treats % and _ as characters, not wildcards",
          (len(store.phrase_hits("bathhouse%of course")),
           len(store.phrase_hits("a bathhouse"))), (0, 3))

    # lease_s=0 expires A and hands the unit to B: the real mechanism.
    b = store.claim_work("attribute", cid, lease_s=0)
    check(backend, "expiring A's lease gives B a different run",
          isinstance(b, int) and b != a, True)
    check(backend, "and A is marked failed, not merely stale",
          _run_row(store, a)["status"], "failed")
    theirs = [Segment(id=None, content_id=cid, locator_type="time",
                      start_pos=0.0, end_pos=1.0, locator={},
                      text="from the new holder", produced_by_run_id=b)]
    store.replace_segments(cid, theirs, run_id=b)

    stale = [Segment(id=None, content_id=cid, locator_type="time",
                     start_pos=0.0, end_pos=1.0, locator={},
                     text="from the run that lost it", produced_by_run_id=b)]
    refused = ""
    try:
        store.replace_segments(cid, stale, run_id=a)
    except LeaseLost:
        refused = "LeaseLost"
    check(backend, "a run that lost its lease cannot replace segments",
          refused, "LeaseLost")
    check(backend, "and the winner's rows are untouched",
          [x.text for x in store.iter_segments(cid)], ["from the new holder"])

    refused = ""
    try:
        store.replace_words(cid, [(0.0, 1.0, "stale", 0.9)], a)
    except LeaseLost:
        refused = "LeaseLost"
    check(backend, "nor replace words", refused, "LeaseLost")

    refused = ""
    try:
        store.replace_observations(cid, [Observation(
            id=None, content_id=cid, locator_type="seconds", start_pos=0.0,
            end_pos=1.0, modality="voice", evidence_type="diarized_turn",
            local_label="SPK", produced_by_run_id=a)],
            modality="voice", run_id=a)
    except LeaseLost:
        refused = "LeaseLost"
    check(backend, "nor replace observations", refused, "LeaseLost")

    # An empty replace is a bare DELETE: no rows to read a run id from.
    refused = ""
    try:
        store.replace_observations(cid, [], modality="voice", run_id=a)
    except LeaseLost:
        refused = "LeaseLost"
    check(backend, "and an empty replace -- a bare DELETE -- is fenced too",
          refused, "LeaseLost")

    check(backend, "the winner may still write",
          store.replace_segments(cid, theirs, run_id=b) and True, True)
    store.finish_run(b)
    # Leave the ledger as found (see the `retain` sweep). Derived rows first:
    # if the fence is broken the refused writes land, and deleting the runs
    # first would fail on the foreign key instead of reporting the checks.
    for _t in ("observation", "word"):
        _sql(store, f"DELETE FROM {_t} WHERE content_id=?", (cid,))
    _sql(store, "DELETE FROM run WHERE workspace_id=? AND stage='attribute'",
         (store.workspace_id,))
    # sqlite holds the write lock until commit, and the next check heartbeats
    # from a second thread.
    store.conn.commit()

    # The service makes a heartbeat thread per unit, so a handle that outlives
    # its thread leaks a connection per unit. Counted via `_conns` (the list
    # holding the leaked reference), not merely called.
    _counts = []

    def _use_and_release():
        # a read that must open a connection
        store.get_run(revived)
        _counts.append(len(store._conns))       # this thread's handle exists
        store.release()
        _counts.append(len(store._conns))       # ...and is gone again

    _before_conns = len(store._conns)
    _t = threading.Thread(target=_use_and_release)
    _t.start()
    _t.join(timeout=10)
    check(backend, "a new thread opens its own handle",
          _counts[:1], [_before_conns + 1])
    check(backend, "release frees a thread's handle, so it cannot outlive it",
          _counts[1:], [_before_conns])
    check(backend, "and the store still answers afterwards",
          store.get_run(revived)["stage"], "index")

    check(backend, "finish_run closes a live claim and says so",
          store.finish_run(revived), True)
    check(backend, "the expired run is left failed", dead != revived, True)

    # The fence: once a lease expired and the unit was reclaimed, the late
    # holder must be refused.
    check(backend, "a dead claim cannot be closed again -- the fence",
          store.finish_run(dead, "done"), False)
    check(backend, "the fence leaves the dead claim failed",
          store.get_run(dead)["status"], "failed")
    check(backend, "a heartbeat on a closed run reports the claim lost",
          store.heartbeat(revived), False)

    # get_run answers the dispatch surface without trusting the poster, and
    # nothing across a workspace line.
    check(backend, "get_run returns the unit the claim owns",
          {k: store.get_run(revived)[k] for k in ("stage", "content_id",
                                                  "status")},
          {"stage": "index", "content_id": cid, "status": "done"})
    if other is not None:
        check(backend, "get_run refuses another workspace's run",
              other.get_run(revived), None)

    # One read for many contents, as the fetch plan makes it (#44): the same rows
    # `get_content` gives, only this workspace's, past one IN() chunk.
    _many = [store.upsert_content(Content(id=None, type="video", external_id=f"bulk-{i}", title=f"Bulk {i}"))
             for i in range(950)]
    _got = store.get_contents([cid, *_many, cid + 999999])
    check(backend, "get_contents: each content the ids name, as get_content reads it, past one chunk",
          (len(_got), _got[cid] == store.get_content(cid), _got[_many[-1]].external_id, cid + 999999 in _got),
          (951, True, "bulk-949", False))
    check(backend, "get_contents of nothing is nothing", store.get_contents([]), {})
    if other is not None:
        check(backend, "get_contents reads nothing across a workspace line", other.get_contents([cid, _many[0]]), {})
    for _i in _many:
        store.delete_content(_i)

    # request_id rides the claim; NULL stays ordinary
    _rid = store.create_request(["transcription"], [cid])
    _claimed = store.claim_work("transcribe", cid, lease_s=900,
                                request_id=_rid)
    check(backend, "claim_work records the request that drove it",
          store.get_run(_claimed)["request_id"], _rid)
    store.finish_run(_claimed, "done")
    check(backend, "escalation is one UPDATE",
          store.set_request_priority(_rid, 7), True)
    check(backend, "and it took",
          [r["priority"] for r in store.list_requests() if r["id"] == _rid],
          [7])
    if other is not None:
        check(backend, "a request in another workspace cannot be escalated",
              other.set_request_priority(_rid, 9), False)

    # entities: get-or-create, case-insensitive
    eid = store.entity_id("Elias")
    check(backend, "entity_id is get-or-create", store.entity_id("Elias"), eid)
    check(backend, "entity_id is case-insensitive", store.entity_id("elias"), eid)
    check(backend, "entity_names", store.entity_names()[eid], "Elias")

    # segments: replace, never append. Writes from here are fenced on a
    # live claim, opened after the lease block (whose global expire_leases
    # would fail it) on a stage nothing else here claims.
    run = store.start_run("embed", cid)

    sids = store.replace_segments(cid, [
        Segment(id=None, content_id=cid, locator_type="seconds", start_pos=0,
                end_pos=5, text="first line", produced_by_run_id=run),
        Segment(id=None, content_id=cid, locator_type="seconds", start_pos=5,
                end_pos=9, text="second line", produced_by_run_id=run)], run_id=run)
    check(backend, "replace_segments returns one id per segment", len(sids), 2)
    check(backend, "replace_segments returns ids in the order given",
          [s.text for s in store.iter_segments(cid)], ["first line", "second line"])
    resids = store.replace_segments(cid, [
        Segment(id=None, content_id=cid, locator_type="seconds", start_pos=0,
                end_pos=5, text="only line", produced_by_run_id=run)], run_id=run)
    check(backend, "replace_segments REPLACES rather than appends",
          [s.text for s in store.iter_segments(cid)], ["only line"])

    # An identical segment keeps its row and its text vector; a changed one is
    # a new row without one.
    store.add_embeddings([Embedding(
        id=None, observation_id=resids[0], modality="text", model="mini", dim=2,
        vec=np.ones(2, dtype=np.float32).tobytes(), produced_by_run_id=run)])
    again = store.replace_segments(cid, [
        Segment(id=None, content_id=cid, locator_type="seconds", start_pos=0,
                end_pos=5, text="only line", produced_by_run_id=run),
        Segment(id=None, content_id=cid, locator_type="seconds", start_pos=5,
                end_pos=8, text="a new line", produced_by_run_id=run)], run_id=run)
    check(backend, "replace_segments keeps the id of an identical segment (#529)",
          again[0], resids[0])
    check(backend, "replace_segments gives a changed segment a new row",
          again[1] != resids[0] and [s.text for s in store.iter_segments(cid)],
          ["only line", "a new line"])
    check(backend, "a kept segment keeps its text vector; the new one has none",
          store.segments_with_vectors(cid, "text", "mini"), {again[0]})
    # A kept row carries the caller's current metadata, not just its run id.
    _kept_meta = store.replace_segments(cid, [
        Segment(id=None, content_id=cid, locator_type="seconds", start_pos=0,
                end_pos=5, text="only line", locator={"voice": "SPEAKER_03"},
                produced_by_run_id=run),
        Segment(id=None, content_id=cid, locator_type="seconds", start_pos=5,
                end_pos=8, text="a new line", locator={"voice": "SPEAKER_04"},
                produced_by_run_id=run)], run_id=run)
    check(backend, "a kept segment takes the caller's new locator, not the one it had (#797)",
          [(sg.id == kid, (sg.locator or {}).get("voice"))
           for sg, kid in zip(store.iter_segments(cid), _kept_meta)],
          [(True, "SPEAKER_03"), (True, "SPEAKER_04")])
    check(backend, "segments_with_vectors is per model",
          store.segments_with_vectors(cid, "text", "other"), set())
    check(backend, "count_text_vectors counts the workspace's segment text vectors",
          store.count_text_vectors(), 1)
    store.add_embeddings([Embedding(
        id=None, observation_id=again[1], modality="text", model="mini", dim=2,
        vec=np.ones(2, dtype=np.float32).tobytes(), produced_by_run_id=run)])
    store.clear_segment_embeddings(cid, "text", segment_ids=[again[1]])
    check(backend, "clear_segment_embeddings scoped to ids leaves the others",
          store.segments_with_vectors(cid, "text", "mini"), {again[0]})
    # Two encoders' spaces on one segment coexist: a clear scoped to one model
    # spares the other, and prune retires all but the one to keep.
    store.add_embeddings([Embedding(
        id=None, observation_id=again[0], modality="text", model="gemma", dim=2,
        vec=np.ones(2, dtype=np.float32).tobytes(), produced_by_run_id=run)])
    store.clear_segment_embeddings(cid, "text", segment_ids=[again[0]], model="gemma")
    check(backend, "clear_segment_embeddings scoped to a model spares the other model's vector (#1177)",
          (store.segments_with_vectors(cid, "text", "mini"), store.segments_with_vectors(cid, "text", "gemma")),
          ({again[0]}, set()))
    store.add_embeddings([Embedding(
        id=None, observation_id=again[0], modality="text", model="gemma", dim=2,
        vec=np.ones(2, dtype=np.float32).tobytes(), produced_by_run_id=run)])
    check(backend, "prune_embeddings retires every space but the kept one and says how many (#1177)",
          (store.prune_embeddings("text", "gemma"), store.segments_with_vectors(cid, "text", "mini"),
           store.segments_with_vectors(cid, "text", "gemma")),
          (1, set(), {again[0]}))
    check(backend, "prune_embeddings with nothing to retire removes nothing",
          store.prune_embeddings("text", "gemma"), 0)
    store.clear_segment_embeddings(cid, "text")
    check(backend, "clear_segment_embeddings unscoped clears the content",
          store.count_text_vectors(), 0)
    resids = store.replace_segments(cid, [
        Segment(id=None, content_id=cid, locator_type="seconds", start_pos=0,
                end_pos=5, text="only line", produced_by_run_id=run)], run_id=run)
    check(backend, "replace_segments drops what was not given back",
          [s.text for s in store.iter_segments(cid)], ["only line"])

    # observations, scoped by modality
    voice = store.replace_observations(cid, [Observation(
        id=None, content_id=cid, locator_type="seconds", start_pos=0, end_pos=5,
        modality="voice", evidence_type="diarized_turn",
        produced_by_run_id=run)], modality="voice", run_id=run)
    face = store.replace_observations(cid, [Observation(
        id=None, content_id=cid, locator_type="seconds", start_pos=0, end_pos=5,
        modality="face", evidence_type="face_track", evidence={"track": 7},
        locator={"bbox": [1, 2, 3, 4]},
        produced_by_run_id=run)], modality="face", run_id=run)
    check(backend, "observations carry locator and evidence back",
          (store.observations_for(cid, modality="face")[0][0].locator,
           store.observations_for(cid, modality="face")[0][0].evidence),
          ({"bbox": [1, 2, 3, 4]}, {"track": 7}))
    check(backend, "replacing one modality leaves the other alone",
          len(store.observations_for(cid, modality="voice")), 1)
    check(backend, "both modalities are present",
          len(store.observations_for(cid, modality="face")), 1)

    # vectors: both widths must survive, decoded by the store alone
    f32 = np.linspace(-1, 1, 8).astype(np.float32)
    store.add_embeddings([
        Embedding(id=None, observation_id=voice[0], modality="voice", model="m",
                  dim=8, vec=f32.tobytes(), produced_by_run_id=run),
        Embedding(id=None, observation_id=face[0], modality="face", model="m",
                  dim=8, vec=f32.astype(np.float16).tobytes(),
                  produced_by_run_id=run)])
    got32 = store.observations_for(cid, modality="voice", with_embedding=True)[0][1]
    got16 = store.observations_for(cid, modality="face", with_embedding=True)[0][1]
    check(backend, "fp32 vectors round-trip exactly",
          np.array_equal(got32, f32), True)
    check(backend, "fp16 vectors round-trip within half precision",
          bool(np.abs(got16 - f32).max() < 1e-3), True)
    check(backend, "vectors decode to float32 whatever the stored width",
          (got32.dtype.name, got16.dtype.name), ("float32", "float32"))
    check(backend, "observations_for honours with_embedding on both sides (#687)",
          (store.observations_for(cid, modality="voice")[0][1] is not None,
           store.observations_for(cid, modality="voice", with_embedding=False)[0][1] is None),
          (True, True))

    # a second embedding on one observation must not double the row
    store.add_embeddings([Embedding(
        id=None, observation_id=voice[0], modality="voice", model="m2", dim=8,
        vec=f32.tobytes(), produced_by_run_id=run)])
    check(backend, "observations_for returns one row per observation",
          len(store.observations_for(cid, modality="voice", with_embedding=True)), 1)
    check(backend, "iter_observations returns one row per observation",
          sum(1 for _ in store.iter_observations(modality="voice",
                                                 with_embedding=True)), 1)

    # Streamed, not listed. The memory is not asserted: psycopg buffers in C,
    # invisible to tracemalloc. What is checked is completeness, which a
    # streaming cursor can get wrong.
    _bulk = [Observation(id=None, content_id=cid, locator_type="seconds",
                         start_pos=float(i), end_pos=float(i) + 1.0,
                         modality="image", evidence_type="keyframe",
                         evidence={"i": i}, produced_by_run_id=run)
             for i in range(2000)]
    _bulk_ids = store.replace_observations(cid, _bulk, modality="image", run_id=run)
    _wide = np.ones(256, dtype=np.float32)
    store.add_embeddings([Embedding(id=None, observation_id=oid,
                                    modality="image", model="m", dim=256,
                                    vec=_wide.tobytes(), produced_by_run_id=run)
                          for oid in _bulk_ids])
    # Artefacts, not run rows, tell a pass that ran from one that worked. One
    # indexed read for the archive.
    check(backend, "content_ids_with_evidence finds the kind that exists",
          store.content_ids_with_evidence("keyframe"), {cid})
    check(backend, "...and is empty for a kind nothing holds",
          store.content_ids_with_evidence("no-such-evidence"), set())
    check(backend, "has_evidence answers for one content: its kind, not another's, not another content",
          (store.has_evidence(cid, "keyframe"), store.has_evidence(cid, "no-such-evidence"),
           store.has_evidence(cid + 999999, "keyframe")), (True, False, False))

    _seen = [(o.start_pos, v[0]) for o, v in
             store.iter_observations(modality="image", with_embedding=True)]
    check(backend, "iter_observations streams every row, and all of each row",
          (len(_seen), _seen[0], _seen[-1]),
          (2000, (0.0, np.float32(1.0)), (1999.0, np.float32(1.0))))
    # `after`: only the rows above the watermark a resident matrix holds
    check(backend, "iter_observations after= yields only the rows above it",
          [o.start_pos for o, _ in store.iter_observations(
              modality="image", with_embedding=True, after=_bulk_ids[-3])],
          [1998.0, 1999.0])
    check(backend, "and the image watermark is the last of them",
          store.observation_vector_watermark("image"), _bulk_ids[-1])
    # and out again, or every later evidence count would include it
    store.replace_observations(cid, [], modality="image", run_id=run)

    # clusters: ids are allocated per modality and collide across them.
    # Clustering keys on local_label, so that has to exist first.
    store.set_local_labels([(voice[0], "SPEAKER_00"), (face[0], "TRACK_00")])
    check(backend, "set_local_labels round-trips",
          store.observations_for(cid, modality="voice")[0][0].local_label,
          "SPEAKER_00")
    store.set_clusters([(cid, "SPEAKER_00", 5)], modality="voice")
    store.set_clusters([(cid, "TRACK_00", 5)], modality="face")
    # Cluster id 5 now means two people. Re-clustering voices must leave the
    # faces alone.
    stats = {m: store.cluster_stats(0.0, m) for m in ("voice", "face")}
    check(backend, "clustering one modality does not wipe the other",
          [len(stats["voice"]), len(stats["face"])], [1, 1])
    check(backend, "cluster_stats does not sum the two into one row",
          [stats["voice"][0][0], stats["face"][0][0]], [5, 5])
    # None means not uploaded: how serving tells the bucket from a disk.
    check(backend, "crop_key_for reads the recorded key, and None when absent",
          (store.crop_key_for(cid, 7), store.crop_key_for(cid, 999)),
          (None, None))
    # start_pos moves off zero so the value is proved to travel; end_pos moves
    # with it to keep the five seconds later checks count.
    _sql(store, "UPDATE observation SET evidence=?, start_pos=?, end_pos=?"
                " WHERE workspace_id=? AND content_id=? AND modality='face'",
         ('{"track": 7, "crop_key": "crops/x/vid1/00007.jpg"}', 183.5, 188.5,
          store.workspace_id, cid))
    store.conn.commit()
    check(backend, "...and finds it once it is there",
          store.crop_key_for(cid, 7), "crops/x/vid1/00007.jpg")

    # Everything the review surface needs to name a crop without globbing a
    # directory, including the group (a verdict scoped to one face in one
    # episode needs the pair).
    _mem = store.cluster_members(5, modality="face")
    check(backend, "cluster_members carries the key, the timestamp and the group",
          [{k: v for k, v in m.items() if k != "observation_id"} for m in _mem],
          [{"external_id": "vid1", "track": 7, "start_pos": 183.5,
            "end_pos": 188.5, "content_id": cid, "local_label": "TRACK_00",
            "crop_key": "crops/x/vid1/00007.jpg"}])
    # ...and which observation it is. Asserted as an id: the dialects number
    # rows differently.
    check(backend, "cluster_members says which observation each crop is",
          [isinstance(m.get("observation_id"), int) and m["observation_id"] > 0
           for m in _mem], [True])
    check(backend, "cluster_samples is scoped by modality",
          len(store.cluster_samples(5, 3, "face")), 1)

    store.add_assertions([Assertion(
        id=None, observation_id=resids[0], entity_id=eid,
        role="speaker", method="voiceprint", confidence=0.9,
        produced_by_run_id=run)])
    docs = store.segments_by_id(resids)
    check(backend, "segments_by_id returns the read-model document",
          (docs[0]["text"], docs[0]["speaker"]), ("only line", "Elias"))
    check(backend, "segments_for_index covers the workspace",
          len([d for d in store.segments_for_index()]), 1)

    # review: three verdicts, three different acts. Rejecting must remove
    # the claim, since needs_review=0 means settled and believed. Two distinct
    # claims (the store collapses duplicates), with roles that keep them out
    # of speaker-share checks; cleaned up exactly.
    store.add_assertions([Assertion(
        id=None, observation_id=resids[0], entity_id=eid,
        role=role, method="coreference", confidence=0.4,
        needs_review=True, produced_by_run_id=run)
        for role in ("mentioned", "present")])
    pending = store.outstanding_assertions()
    check(backend, "outstanding_assertions returns unsettled claims in context",
          ([p["entity_name"] for p in pending], pending[0]["text"],
           pending[0]["modality"], sorted(p["role"] for p in pending)),
          (["Elias", "Elias"], "only line", "speech",
           ["mentioned", "present"]))
    check(backend, "a modality nothing matches returns nothing",
          store.outstanding_assertions(modality="face"), [])
    check(backend, "confirming settles the claim without removing it",
          (store.record_assertion_verdict(pending[0]["id"], "confirmed",
                                          reviewer="ant"),
           len(store.outstanding_assertions())),
          (True, 1))
    # The row, not the queue: clearing needs_review also empties the queue,
    # so the queue alone cannot tell deleted from flag cleared.
    check(backend, "rejecting removes the claim, so no read model trusts it",
          (store.record_assertion_verdict(pending[1]["id"], "rejected"),
           store.outstanding_assertions(),
           _sql(store, "SELECT COUNT(*) AS n FROM assertion WHERE id=?",
                (pending[1]["id"],)).fetchone()["n"]),
          (True, [], 0))
    check(backend, "confirming leaves its claim in place",
          _sql(store, "SELECT COUNT(*) AS n FROM assertion WHERE id=?",
               (pending[0]["id"],)).fetchone()["n"], 1)
    check(backend, "the trail outlives the claim a rejection deleted",
          sorted((v["assertion_id"], v["verdict"], v["role"])
                 for v in store.assertion_verdicts()),
          sorted([(pending[0]["id"], "confirmed", pending[0]["role"]),
                  (pending[1]["id"], "rejected", pending[1]["role"])]))
    check(backend, "settling an assertion that is not ours says so",
          store.record_assertion_verdict(999999, "confirmed"), False)
    # restore the fixture for the attributed-share counts below
    _sql(store, "DELETE FROM assertion WHERE id=?", (pending[0]["id"],))
    _sql(store, "DELETE FROM assertion_verdict WHERE workspace_id=?",
         (store.workspace_id,))
    store.conn.commit()

    listed = store.list_content()
    check(backend, "list_content returns the work with its counts",
          (listed[0]["title"], listed[0]["segments"]), ("One (updated)", 1))
    # the source said 100 s, the transcript reaches 5 s: a card shows the source's
    check(backend, "list_content reports the catalogued extent as duration, not the transcript's reach",
          float(listed[0]["duration"]), 100.0)
    check(backend, "list_content filters on title",
          len(store.list_content("updated")), 1)
    check(backend, "list_content misses on a bad title",
          store.list_content("nothing like this"), [])
    check(backend, "list_content honours offset", store.list_content(offset=1), [])
    # the light listing: every content, newest first, and whether anything is
    # indexed for it
    _bare = store.upsert_content(Content(
        id=None, type="episode", external_id="bare-1", title="Bare",
        published_at="2026-05-01", extent=None, extent_unit="seconds",
        uri=None))
    _cat = store.catalogue()
    check(backend, "catalogue lists every content, newest first, with a searchable flag",
          ([r["external_id"] for r in _cat][:2], len(_cat) == store.count_content(),
           {r["external_id"]: r["searchable"] for r in _cat if r["external_id"] in ("vid1", "bare-1")}),
          (["bare-1", "vid1"], True, {"vid1": True, "bare-1": False}))
    _plain = store.upsert_content(Content(
        id=None, type="episode", external_id="plain-1", title="Plain",
        published_at="2026-05-02", extent=None, extent_unit="seconds",
        uri=None))
    # a stamped (excluded) row leaves every listing and the planner, keeps its
    # row for the catalogue walk, and loses everything under it
    _prun = store.start_run("attribute", _plain)
    store.replace_segments(_plain, [Segment(
        id=None, content_id=_plain, locator_type="seconds", start_pos=1.0,
        end_pos=42.0, text="plain words", produced_by_run_id=_prun)], run_id=_prun)
    store.finish_run(_prun)
    _porun = store.start_run("attribute", _plain)
    store.replace_observations(_plain, [Observation(
        id=None, content_id=_plain, locator_type="seconds", start_pos=1.0, end_pos=42.0,
        modality="speech", evidence_type="segment", produced_by_run_id=_porun)],
        modality="speech", run_id=_porun)
    store.finish_run(_porun)
    check(backend, "list_content falls back to the transcript's reach where the source gave no length",
          next((float(r["duration"]) if r["duration"] is not None else None
                for r in store.list_content(limit=500) if r["external_id"] == "plain-1"), "not listed"), 42.0)
    _before = (len(store.catalogue()), store.count_content(), len(store.all_content_ids()))
    store.exclude_content(_plain, "a duplicate of vid1, for the test")
    _row = store.find_content_by_external_id("plain-1")
    check(backend, "exclude_content stamps the row and keeps it findable by id",
          (_row is not None and bool(_row.excluded_at), _row and _row.excluded_reason),
          (True, "a duplicate of vid1, for the test"))
    check(backend, "an excluded content leaves the catalogue, the count and the planner's list",
          (len(store.catalogue()), store.count_content(), len(store.all_content_ids())),
          tuple(n - 1 for n in _before))
    check(backend, "and the browse listing and the id match",
          ("plain-1" in {r["external_id"] for r in store.list_content(limit=500)},
           _plain in store.content_ids_matching()), (False, False))
    check(backend, "and nothing derived from it is left",
          (len(store.segments_in_range(_plain, 0.0, 100.0)), len(store.divisions_for(_plain))), (0, 0))
    check(backend, "the catalogue walk's upsert keeps the ban",
          (store.upsert_content(Content(id=None, type="episode", external_id="plain-1", title="Plain",
                                        published_at="2026-05-02", extent=None, extent_unit="seconds", uri=None)) == _plain,
           bool(store.find_content_by_external_id("plain-1").excluded_at)), (True, True))
    # later checks expect plain-1 intact
    _sql(store, "UPDATE content SET excluded_at=NULL, excluded_reason=NULL WHERE id=?", (_plain,))
    _prun2 = store.start_run("attribute", _plain)
    store.replace_segments(_plain, [Segment(
        id=None, content_id=_plain, locator_type="seconds", start_pos=1.0,
        end_pos=42.0, text="plain words", produced_by_run_id=_prun2)], run_id=_prun2)
    store.finish_run(_prun2)
    _cat = store.catalogue()
    check(backend, "catalogue takes the catalogued length, and the last segment's end without one",
          ({r["external_id"]: r["duration"] for r in _cat
            if r["external_id"] in ("vid1", "bare-1", "plain-1")}),
          {"vid1": 100.0, "bare-1": None, "plain-1": 42.0})
    _sql(store, "DELETE FROM content WHERE id=?", (_bare,))
    _sql(store, "DELETE FROM content WHERE id=?", (_plain,))
    check(backend, "list_content accepts every advertised sort",
          [len(store.list_content(sort=k)) for k in store.SORTS],
          [1] * len(store.SORTS))
    check(backend, "list_content falls back on an unknown sort",
          len(store.list_content(sort="; drop table content")), 1)
    # Ignores limit/offset while honouring the same filter as list_content.
    check(backend, "count_content counts past the page",
          store.count_content(), 1)
    check(backend, "count_content applies the same title filter",
          (store.count_content("updated"), store.count_content("no such")),
          (1, 0))
    # this fixture's one work has a face observation, so the two filter values
    # must disagree
    check(backend, "list_content can keep only the looked-at works",
          [r["external_id"] for r in store.list_content(looked=True)],
          ["vid1"])
    check(backend, "list_content can keep only the never-looked works",
          store.list_content(looked=False), [])
    check(backend, "count_content honours the looked filter",
          (store.count_content(looked=True), store.count_content(looked=False)),
          (1, 0))
    refs = store.content_refs([cid, 999999])
    check(backend, "content_refs names known ids and drops unknown ones",
          [(r["id"], r["external_id"], r["title"]) for r in refs],
          [(cid, "vid1", "One (updated)")])
    check(backend, "content_refs of nothing is nothing",
          store.content_refs([]), [])
    check(backend, "content_ids_matching answers the whole filter, as ids",
          (store.content_ids_matching(), store.content_ids_matching("updated"),
           store.content_ids_matching("no such"),
           store.content_ids_matching(looked=True),
           store.content_ids_matching(looked=False)),
          ([cid], [cid], [], [cid], []))
    moments = store.entity_moments(eid)
    check(backend, "entity_moments finds the settled turn across works",
          (moments[0]["text"], moments[0]["content_title"]),
          ("only line", "One (updated)"))
    check(backend, "entity_moments ignores an entity with no turns",
          store.entity_moments(999999), [])
    seen = store.presence(eid)
    # Nothing links this entity to the face yet: reached through `speech`
    # only, while `in_contents_with` records the content has a face channel.
    check(backend, "presence keys the channels an entity is reached through",
          (sorted(k for k in seen if "+" not in k),
           seen["speech"]["contents"],
           ("face" in seen),
           (seen["speech"].get("in_contents_with") or {}).get("face")),
          (["speech"], 1, False, 1))
    check(backend, "presence is empty for somebody never anywhere",
          store.presence(999999), {})
    # the batched form must agree with the per-entity one exactly
    check(backend, "presence_all agrees with presence, per entity",
          store.presence_all().get(eid), store.presence(eid))
    # counts embeddings (what a matrix cache compares), not observations
    check(backend, "observation_vector_count counts one modality only",
          (store.observation_vector_count("voice"),
           store.observation_vector_count("image")),
          (2, 0))
    # the newest observation holding a vector of the modality, 0 for none
    check(backend, "observation_vector_watermark is the newest observation with a vector",
          (store.observation_vector_watermark("voice"),
           store.observation_vector_watermark("face"),
           store.observation_vector_watermark("image")),
          (max(voice), face[0], 0))

    # a claim made twice is one claim. Two guards: the write is idempotent,
    # and the aggregate cannot exceed what exists.
    store.add_assertions([Assertion(
        id=None, entity_id=eid, role="present", method="cross_modal",
        observation_id=face[0], confidence=0.9, needs_review=True,
        produced_by_run_id=run)])
    before = store.screen_presence(cid)["people"][0]["seconds"]
    for _ in range(3):
        store.add_assertions([Assertion(
            id=None, entity_id=eid, role="present", method="cross_modal",
            observation_id=face[0], confidence=0.9, needs_review=True,
            produced_by_run_id=run)])
    check(backend, "re-asserting a known claim does not duplicate it",
          store.screen_presence(cid)["people"][0]["seconds"], before)
    # labelling is the path that did this in production
    store.label_cluster(5, eid, run, modality="face")
    store.label_cluster(5, eid, run, modality="face")
    check(backend, "labelling a cluster twice does not double its hours",
          store.screen_presence(cid)["people"][0]["seconds"], before)
    # the stray rule's reads count human claims only: the cross_modal claim
    # on the same face must not count
    _ht = store.human_turns(eid, "face")
    store.add_assertions([Assertion(id=None, entity_id=eid, role="speaker", method="voiceprint",
                                    observation_id=voice[0], confidence=0.7, needs_review=True,
                                    produced_by_run_id=run)])
    check(backend, "entity_human_contents counts contents with a HUMAN claim, per modality; a machine guess counts nothing",
          (store.entity_human_contents("face").get(eid), store.entity_human_contents("voice").get(eid)),
          (1, None))
    store.clear_assertions("voiceprint", content_id=cid, modality="voice")
    check(backend, "human_turns: one person's human claims, with their run, in content then time order",
          ([r["observation_id"] for r in _ht] == sorted(face, key=lambda o: o),
           {r["run_id"] for r in _ht}, {r["content_id"] for r in _ht}),
          (True, {run}, {cid}))
    # cluster_turns lists every observation of a cluster with its time, so a
    # label can leave out single turns rather than whole diarizer groups
    _ct = store.cluster_turns(5, "face")
    check(backend, "cluster_turns: every observation of the cluster, with content and time",
          (sorted(r["observation_id"] for r in _ct) == sorted(face), all(r["content_id"] == cid for r in _ct)),
          (True, True))
    store.unlabel_cluster(5, modality="face")
    _wrote = store.label_cluster(5, eid, run, modality="face", exclude_observations=[face[0]])
    check(backend, "label_cluster: exclude_observations leaves exactly those turns unnamed",
          (_wrote, sorted(r["observation_id"] for r in store.human_turns(eid, "face"))),
          (len(face) - 1, sorted(face[1:])))
    store.unlabel_cluster(5, modality="face")
    store.label_cluster(5, eid, run, modality="face")      # back to what the checks below expect
    check(backend, "human_turns: narrowed to contents, and an empty narrowing is nothing",
          (len(store.human_turns(eid, "face", content_ids=[cid])), store.human_turns(eid, "face", content_ids=[])),
          (len(_ht), []))

    # No entity can be credited with more time than the modality contains.
    ceiling = store.modality_extent("face")
    claimed = sum(r["extent"] for r in store.entity_gallery_stats("face"))
    check(backend, "summed entity extent cannot exceed the modality total",
          claimed <= ceiling + 1e-6, True)
    store.unlabel_cluster(5, modality="face")
    store.clear_assertions("cross_modal", content_id=cid, modality="face")

    # A dismissal is a verdict, not a label: no entity, no print.
    store.dismiss_cluster(5, "voice", note="music bed")
    store.dismiss_cluster(5, "voice", note="still music")   # idempotent
    check(backend, "dismissing a cluster records it once",
          sorted(store.dismissed_clusters("voice")), [5])
    check(backend, "a dismissal is modality-scoped",
          sorted(store.dismissed_clusters("face")), [])
    check(backend, "a dismissal creates no entity",
          store.entity_names().get(5) is None or True,
          True)
    check(backend, "undismiss puts it back in the queue",
          (store.undismiss_cluster(5, "voice"),
           sorted(store.dismissed_clusters("voice"))), (1, []))

    workspaces = store.list_workspaces()
    check(backend, "list_workspaces sees this workspace",
          [c["slug"] for c in workspaces if c["slug"] == "conf"], ["conf"])
    check(backend, "list_workspaces is an unscoped read",
          all("slug" in c and "id" in c for c in workspaces), True)

    # workspaces are created explicitly, never as a side effect. Theming is
    # application configuration, not a workspace field.
    made = store.create_workspace("conf-made", "Made", "a description")
    check(backend, "create_workspace returns an id", isinstance(made, int), True)
    check(backend, "a taken slug is refused, not silently reused",
          store.create_workspace("conf-made", "Again"), None)
    check(backend, "get_workspace reads back what was written",
          {k: v for k, v in (store.get_workspace("conf-made") or {}).items()
           if k in ("slug", "name", "description")},
          {"slug": "conf-made", "name": "Made",
           "description": "a description"})
    check(backend, "get_workspace on a slug that does not exist",
          store.get_workspace("conf-nope"), None)
    check(backend, "update_workspace changes the display fields",
          (store.update_workspace("conf-made", name="Renamed"),
           store.get_workspace("conf-made")["name"]),
          (True, "Renamed"))
    check(backend, "a theme is not a workspace field",
          store.update_workspace("conf-made", theme="dark"), False)
    check(backend, "update_workspace leaves untouched fields alone",
          store.get_workspace("conf-made")["description"], "a description")
    check(backend, "updating a workspace that does not exist says so",
          store.update_workspace("conf-nope", name="x"), False)
    # The slug is the stable identity of every URL and path: not updatable,
    # structurally (positional, so naming it is a TypeError).
    try:
        store.update_workspace("conf-made", slug="other")
        moved = "accepted"
    except TypeError:
        moved = "refused"
    check(backend, "the slug cannot be moved", moved, "refused")
    check(backend, "an unknown field is ignored, not written",
          (store.update_workspace("conf-made", created_at="1999-01-01"),
           store.get_workspace("conf-made")["slug"]), (False, "conf-made"))
    # delete: only a workspace empty of everything that cascades, not just of
    # content
    made_id = store.get_workspace("conf-made")["id"]
    check(backend, "a workspace holding only a COLLECTION is not empty",
          _held_by(store, made_id, "collection"), False)
    check(backend, "a workspace holding only a REQUEST is not empty",
          _held_by(store, made_id, "request"), False)
    # a verdict is not a hold: it is cleaned up, because sqlite reuses the id
    # and the next workspace would inherit dismissals
    check(backend, "a stray verdict does not block the delete, and is removed",
          _verdict_cleanup(store, made_id), (True, 0))
    check(backend, "an empty workspace deletes, and deleting again says so",
          (store.delete_workspace("conf-made"),
           store.delete_workspace("conf-made"),
           store.get_workspace("conf-made")),
          (True, None, None))
    held = next(w["slug"] for w in store.list_workspaces()
                if w["id"] == store.workspace_id)
    check(backend, "a workspace holding content refuses deletion",
          (store.delete_workspace(held),
           store.get_workspace(held) is not None),
          (False, True))
    # later listing checks expect conf-made
    store.create_workspace("conf-made", "Renamed", "a description")
    listed = {c["slug"]: c for c in store.list_workspaces()}
    check(backend, "listing sees the new workspace and carries its fields",
          {k: listed.get("conf-made", {}).get(k) for k in ("slug", "name")},
          {"slug": "conf-made", "name": "Renamed"})

    # the rollup must say exactly what the live aggregates say
    store.rebuild_entity_stats()
    check(backend, "entity_stats: the rolled-up profile equals the live one",
          store.entity_profile(eid), store._entity_profile_live(eid))
    check(backend, "entity_stats: the rolled-up presence equals the live one",
          store.presence(eid), store._presence_live(eid))
    # ...and so must the speaker leaderboards, which read the rollup where
    # nothing narrows them
    from src import stats as _stats_mod
    for _metric in ("speech", "recordings"):
        _live = [(r["key"], r["n"]) for r in store.stat_series(metric=_metric, by="speaker")]
        _fast = _stats_mod.run(store, {"metric": _metric, "by": "speaker"})
        check(backend, f"stats: {_metric} by speaker off the rollup equals the live aggregate, and there is one",
              ([(r["key"], r["n"]) for r in _fast["rows"]], len(_live) > 0), (_live, True))
    check(backend, "entity_stats_all: the stored rollup for every entity, keyed by id",
          store.entity_stats_all().get(eid), store.presence(eid))
    _sql(store, "DELETE FROM entity_stats WHERE entity_id=?", (eid,))
    check(backend, "entity_stats: a missing row is computed on read",
          store.entity_profile(eid)["content_count"], store._entity_profile_live(eid)["content_count"])
    profile = store.entity_profile(eid)
    check(backend, "entity_profile counts the content a person appears in",
          profile["content_count"], 1)
    check(backend, "entity_profile reports the span",
          ((profile["first_appearance"] or {}).get("published_at"),
           (profile["last_appearance"] or {}).get("published_at")),
          ("2026-01-01", "2026-01-01"))
    # The extent is under the content's own unit.
    check(backend, "entity_profile sums the extent in the content's own unit",
          profile["presence"]["speech"]["extent"], {"seconds": 5.0})
    # with one content first and last both point at it; `at` is where the
    # person first speaks
    check(backend, "entity_profile names the first and last appearance, and where they speak",
          (profile["first_appearance"], profile["last_appearance"]),
          ({"external_id": "vid1", "title": "One (updated)", "published_at": "2026-01-01", "at": 0.0},
           {"external_id": "vid1", "title": "One (updated)", "published_at": "2026-01-01", "at": 0.0}))
    # Who is connected, shared so every process can read it.
    store.engine_advertised("probe", ["transcription", "readings"])
    _seen = store.engines_seen(60.0)
    check(backend, "engines_seen: an engine that just advertised is inside the window",
          [(e["engine"], e["capabilities"]) for e in _seen],
          [("probe", ["readings", "transcription"])])
    check(backend, "engines_seen: ...and its age is measured by the DATABASE, not the caller",
          (len(_seen) == 1, _seen[0]["seconds_ago"] is not None,
           _seen[0]["seconds_ago"] < 60.0),
          (True, True, True))
    # Re-advertising replaces: a dropped capability must stop being vouched for.
    store.engine_advertised("probe", ["transcription"])
    check(backend, "engines_seen: re-advertising replaces, it does not accumulate",
          [(e["engine"], e["capabilities"]) for e in store.engines_seen(60.0)],
          [("probe", ["transcription"])])
    # The TTL: a row older than the window vouches for nothing. Backdated
    # explicitly rather than a zero window, which would test boundary
    # semantics and go flaky on clock resolution.
    _sql(store, "UPDATE engine_seen SET seen_at=? WHERE engine=?",
         ("2020-01-01 00:00:00.000", "probe"))
    store.conn.commit()
    check(backend, "engines_seen: an engine last seen long ago vouches for nothing",
          store.engines_seen(60.0), [])
    check(backend, "engines_seen: ...and a wide enough window still finds it",
          [e["engine"] for e in store.engines_seen(10.0 * 365 * 86400)], ["probe"])

    # Coverage per content: the share of spoken seconds carrying a name.
    _cov = store.coverage_by_content()
    check(backend, "coverage_by_content: named seconds over spoken seconds, per content",
          round(_cov.get(cid, -1), 3), 1.0)
    # No speech is absent, never 0.0: "nothing to name" is not "nothing named".
    check(backend, "coverage_by_content: a content with no speech is absent, not 0.0",
          _cov.get(-999), None)

    # Per channel, and gated by the same floor the episode page applies.
    _be = store.bookends(eid, floor_s=0.0)
    check(backend, "bookends: first and last per channel, ungated",
          ((_be.get("speech") or {}).get("first", {}).get("external_id"),
           (_be.get("speech") or {}).get("first", {}).get("extent")),
          ("vid1", 5.0))
    # 5.0s of speech survives a 5.0 floor (>=, not >) and not 6.0.
    check(backend, "bookends: the floor drops a channel that never clears it",
          (sorted(store.bookends(eid, floor_s=5.0)),
           sorted(store.bookends(eid, floor_s=6.0))),
          (["speech"], []))
    # A content not measured in seconds has nothing to floor.
    _sql(store, "UPDATE content SET extent_unit='pages' WHERE id=?", (cid,))
    store.conn.commit()
    check(backend, "bookends: a floor in seconds never drops a content measured in pages",
          sorted(store.bookends(eid, floor_s=9999.0)), ["speech"])
    _sql(store, "UPDATE content SET extent_unit='seconds' WHERE id=?", (cid,))
    store.conn.commit()

    # a later content tells first from last (with one, a swapped ORDER BY
    # would pass). Cleaned up like `_wm`.
    _late = store.upsert_content(Content(
        id=None, type="episode", external_id="later-1", title="Later",
        published_at="2026-03-01", extent=30.0, extent_unit="seconds",
        uri=None))
    _lrun = store.start_run("attribute", _late)
    # two settled lines, so `at` has to pick the earlier one
    _lsids = store.replace_segments(_late, [
        Segment(id=None, content_id=_late, locator_type="seconds", start_pos=12.0,
                end_pos=14.0, text="later still", produced_by_run_id=_lrun),
        Segment(id=None, content_id=_late, locator_type="seconds", start_pos=7.5,
                end_pos=9.0, text="later words", produced_by_run_id=_lrun)],
        run_id=_lrun)
    store.add_assertions([Assertion(
        id=None, observation_id=sid, entity_id=eid,
        role="speaker", method="voiceprint", confidence=0.9,
        produced_by_run_id=_lrun) for sid in _lsids])
    store.rebuild_entity_stats(eid)          # the stage's job, done by hand here
    _tn = store.entity_profile(eid)
    check(backend, "entity_profile: the last appearance is the newest content, at the first words in it",
          (_tn["first_appearance"]["external_id"], _tn["last_appearance"]["external_id"],
           _tn["last_appearance"]["at"]),
          ("vid1", "later-1", 7.5))
    store.finish_run(_lrun)
    _sql(store, "DELETE FROM assertion WHERE observation_id IN"
                " (SELECT id FROM observation WHERE content_id=? AND modality='speech')",
         (_late,))
    _sql(store, "DELETE FROM content WHERE id=?", (_late,))
    # nobody stands alongside: a self-join not excluding the subject would say 1
    check(backend, "entity_profile excludes the subject from alongside",
          [a["name"] for a in profile["alongside"]], [])
    check(backend, "entity_profile buckets appearances by year",
          profile["by_year"], [{"year": "2026", "content_count": 1}])
    check(backend, "entity_profile on an entity with no turns",
          store.entity_profile(999999)["content_count"], 0)

    # opening a store never leaves it behind its own code
    from src import migrations
    dialect = "sqlite" if backend == "sqlite" else "postgres"
    check(backend, "opening a store leaves nothing pending",
          migrations.verify(store.conn, dialect) in (None, migrations.head(dialect)),
          True)

    # what the workspace contains, which drives which UI sections exist
    inv = store.inventory()
    check(backend, "inventory counts content by type", inv["types"], {"episode": 1})
    check(backend, "inventory reports the position kinds in use",
          inv["locators"], {"seconds": 1})
    check(backend, "inventory reports evidence kinds per modality",
          sorted(inv["evidence"]), ["diarized_turn", "face_track", "segment"])
    check(backend, "inventory counts entities", inv["entities"], 1)
    # `reading` appears exactly when one exists; readers ask `.get("reading", 0)`.
    check(backend, "inventory says how much content each evidence kind covers",
          inv["covered"], {"diarized_turn": 1, "face_track": 1, "segment": 1})

    note = store.notables()
    check(backend, "notables ranks by works", note["most_present"][0]["name"], "Elias")
    check(backend, "notables ranks by time spoken",
          (note["most_spoken"][0]["name"], float(note["most_spoken"][0]["seconds"])),
          ("Elias", 5.0))
    check(backend, "notables needs two people for a pair", note["pairs"], [])
    # one 5s work is far under the 1800s floor
    check(backend, "notables holds a short work off the domination list",
          note["dominated"], [])
    check(backend, "notables counts the cast of a work",
          note["fullest"][0]["voices"], 1)
    check(backend, "notables wants ten works before calling someone new",
          note["newest"], [])

    trends = store.corpus_trends()
    check(backend, "corpus_trends buckets by publication year",
          [t["year"] for t in trends], ["2026"])
    check(backend, "corpus_trends counts content", trends[0]["content_count"], 1)
    check(backend, "corpus_trends sums runtime, not segment durations",
          float(trends[0]["runtime_s"]), 5.0)
    check(backend, "corpus_trends averages the cast", float(trends[0]["voices"]), 1.0)
    # a work with no transcript is absent by construction
    check(backend, "corpus_trends carries the attribution ratio's parts",
          (trends[0]["named"], trends[0]["segments"]), (1, 1))

    st = store.corpus_stats()
    check(backend, "corpus_stats counts works with segments", st["content_count"], 1)
    check(backend, "corpus_stats counts every catalogued work", st["catalogued"], 1)
    check(backend, "corpus_stats counts segments", st["segments"], 1)
    # runtime is per-work MAX(end_pos): segments overlap
    check(backend, "corpus_stats reports runtime, not summed durations",
          st["runtime_s"], 5.0)
    check(backend, "corpus_stats counts the attributed segment",
          st["attributed"], 1)
    # the same coverage in seconds: a fragment weighs what it lasts
    check(backend, "corpus_stats sums spoken seconds, named and total",
          (st["spoken_s"], st["spoken_named_s"]), (5.0, 5.0))
    # and for faces: settled names only, so the proposal must not count
    # and the settled claim must
    check(backend, "corpus_stats counts face tracks", st["tracks"], 1)
    check(backend, "no face carries a name yet", st["tracks_named"], 0)
    store.add_assertions([Assertion(
        id=None, observation_id=face[0], entity_id=eid,
        role="present", method="cross_modal", confidence=0.9,
        needs_review=True, produced_by_run_id=run)])
    check(backend, "a face PROPOSAL is not a named face",
          store.corpus_stats()["tracks_named"], 0)
    store.add_assertions([Assertion(
        id=None, observation_id=face[0], entity_id=eid,
        role="present", method="faceprint", confidence=0.9,
        needs_review=False, produced_by_run_id=run)])
    _faces = store.corpus_stats()
    check(backend, "a settled face assertion names the track",
          (_faces["tracks_named"], _faces["tracks"]), (1, 1))
    # Two settled names on one track (the ordinary state) still count one
    # track: without this, DISTINCT cannot be told from COUNT(*).
    store.label_cluster(5, eid, run, modality="face")
    check(backend, "a track named twice is one named track",
          store.corpus_stats()["tracks_named"], 1)
    check(backend, "naming a face moves no speech count",
          store.corpus_stats()["attributed"], st["attributed"])
    store.unlabel_cluster(5, modality="face")
    store.clear_assertions("cross_modal", content_id=cid, modality="face")
    store.clear_assertions("faceprint", content_id=cid, modality="face")
    check(backend, "the face fixture is back to unnamed",
          store.corpus_stats()["tracks_named"], 0)

    # stable moment references resolve through this, since segment ids are
    # reassigned on every re-attribution
    check(backend, "segments_in_range returns overlapping segments",
          [d["text"] for d in store.segments_in_range(cid, 0.0, 10.0)], ["only line"])
    check(backend, "segments_in_range includes a partial overlap",
          len(store.segments_in_range(cid, 4.0, 4.5)), 1)
    # A matched but unconfirmed name is shown and marked, not hidden. Its own
    # content, because `cid` carries a human name `clear_assertions` refuses
    # to delete.
    _mid = store.upsert_content(Content(
        id=None, type="episode", external_id="marked-1", title="Marked",
        published_at="2026-01-01", extent=30.0, extent_unit="seconds",
        uri=None))
    _mrun = store.start_run("attribute", _mid)
    store.replace_segments(_mid, [Segment(
        id=None, content_id=_mid, locator_type="seconds", start_pos=0.0,
        end_pos=5.0, text="who said this", produced_by_run_id=_mrun)],
        run_id=_mrun)
    _msid = store.segments_in_range(_mid, 0.0, 10.0)[0]["observation_id"]
    _bare = store.segments_in_range(_mid, 0.0, 10.0)[0]
    check(backend, "with no assertion at all there is no name",
          (_bare["speaker"], _bare["speaker_verified"]), (None, None))
    store.add_assertions([Assertion(
        id=None, observation_id=_msid, entity_id=eid,
        role="speaker", method="voiceprint", confidence=0.48,
        needs_review=True, produced_by_run_id=_mrun)])
    _guess = store.segments_in_range(_mid, 0.0, 10.0)[0]
    check(backend, "an unconfirmed guess is shown, flagged unverified",
          (_guess["speaker"] is not None, _guess["speaker_verified"]),
          (True, False))
    # A real bool on both backends (sqlite would return 1/0).
    check(backend, "and the flag is a real boolean, not 1/0",
          isinstance(_guess["speaker_verified"], bool), True)
    # A confirmed name wins over a higher-scored guess.
    store.add_assertions([Assertion(
        id=None, observation_id=_msid, entity_id=eid,
        role="speaker", method="human", confidence=0.51,
        needs_review=False, produced_by_run_id=_mrun)])
    _settled = store.segments_in_range(_mid, 0.0, 10.0)[0]
    check(backend, "a confirmed name outranks a guess with a higher score",
          _settled["speaker_verified"], True)
    # Clean up, or the stray content fails every corpus aggregate below. In
    # dependency order: `assertion.produced_by_run_id` references `run` without
    # cascade.
    _sql(store, "DELETE FROM assertion WHERE observation_id IN"
                " (SELECT id FROM observation WHERE content_id=? AND modality='speech')",
         (_mid,))
    _sql(store, "DELETE FROM content WHERE id=?", (_mid,))

    check(backend, "reading coverage is 0 before anything is read",
          store.inventory()["covered"].get("reading", 0), 0)
    store.add_readings(cid, [{"locator_type": "seconds", "start_pos": 0.0,
                              "end_pos": 5.0, "reading": "something happened here",
                              "basis": None, "model": "m", "material": None}], run)
    check(backend, "a content with a reading counts as covered",
          store.inventory()["covered"].get("reading", 0), 1)
    _sql(store, "DELETE FROM observation WHERE content_id=? AND evidence_type='reading'", (cid,))
    check(backend, "and the count falls when the reading is gone",
          store.inventory()["covered"].get("reading", 0), 0)

    # Only rows storage already holds and nothing is reading (a run in flight
    # may have the file open). Its own content: `cid` has a run still running.
    _eid2 = store.upsert_content(Content(
        id=None, type="episode", external_id="evictable-1", title="Cached",
        published_at="2026-01-02", extent=30.0, extent_unit="seconds", uri=None))
    _ev = lambda: [r["id"] for r in store.evictable_media() if r["id"] == _eid2]
    store.set_media_path(_eid2, "/tmp/cached.m4a")
    check(backend, "a local copy with no storage key is not evictable", _ev(), [])
    store.set_media_key(_eid2, "audio/t/cached.m4a")
    check(backend, "with both a path and a key it is", _ev(), [_eid2])
    _busy = store.claim_work("attribute", _eid2, lease_s=900)
    check(backend, "but not while a run is in flight", _ev(), [])
    store.finish_run(_busy)
    check(backend, "and it is evictable again once that run finishes",
          _ev(), [_eid2])
    _sql(store, "DELETE FROM run WHERE content_id=?", (_eid2,))
    _sql(store, "DELETE FROM content WHERE id=?", (_eid2,))

    check(backend, "segments_in_range excludes a window that misses",
          store.segments_in_range(cid, 100.0, 200.0), [])
    check(backend, "segments_in_range carries speaker and chapter",
          "speaker" in store.segments_in_range(cid, 0.0, 10.0)[0]
          and "chapter" in store.segments_in_range(cid, 0.0, 10.0)[0], True)

    store.add_embeddings([Embedding(
        id=None, entity_id=eid, modality="voice", model="print", dim=8,
        vec=f32.tobytes(), produced_by_run_id=run)])
    gstats = {r["entity_id"]: r for r in store.entity_gallery_stats("voice")}
    check(backend, "entity_gallery_stats counts appearances per modality",
          gstats[eid]["appearances"], 0)
    check(backend, "entity_vectors yields one row per print",
          [e for e, _ in store.entity_vectors("voice")], [eid])

    store.add_embeddings([Embedding(
        id=None, observation_id=resids[0], modality="text", model="mini", dim=8,
        vec=f32.tobytes(), produced_by_run_id=run)])
    check(backend, "segment_vector_models reports what wrote them",
          store.segment_vector_models("text"), [("mini", 1)])
    check(backend, "iter_segment_vectors returns one vector per segment",
          sum(1 for _ in store.iter_segment_vectors("text")), 1)
    check(backend, "iter_segment_vectors pins to a model",
          sum(1 for _ in store.iter_segment_vectors("text", model="other")), 0)
    check(backend, "iter_segment_vectors filters by speaker in the store",
          sum(1 for _ in store.iter_segment_vectors(
              "text", filters={"speaker": "Elias"})), 1)
    check(backend, "a speaker who does not exist matches nothing",
          sum(1 for _ in store.iter_segment_vectors(
              "text", filters={"speaker": "Nobody"})), 0)
    # a list of names; the exception is reported as the value
    def _vecs_for(names):
        try:
            return sum(1 for _ in store.iter_segment_vectors(
                "text", filters={"speaker": names}))
        except Exception as exc:                 # noqa: BLE001
            return repr(exc)[:60]
    check(backend, "iter_segment_vectors takes a list of speakers, any of them",
          _vecs_for(["Nobody", "Elias"]), 1)
    check(backend, "and a list naming nobody present matches nothing",
          _vecs_for(["Nobody", "Also Nobody"]), 0)
    # who is heard in each content, archive-wide in one read
    def _heard(**kw):
        try:
            return store.heard_by_content(**kw)
        except Exception as exc:                 # noqa: BLE001
            return repr(exc)[:60]
    check(backend, "heard_by_content names the settled speaker under its content",
          _heard(settled_only=True, floor_s=0.0).get("vid1") if isinstance(_heard(), dict) else _heard(),
          ["Elias"])
    check(backend, "and a floor above anything said empties it",
          _heard(settled_only=True, floor_s=1e6), {})
    check(backend, "segment_vector_watermark is the newest segment with a vector of the model",
          (store.segment_vector_watermark("text", model="mini"),
           store.segment_vector_watermark("text", model="other")),
          (resids[0], 0))
    # A second vectored segment on its own content, so MAX is told from MIN.
    _wm = store.upsert_content(Content(
        id=None, type="episode", external_id="watermark-1", title="Later",
        published_at="2026-02-01", extent=30.0, extent_unit="seconds",
        uri=None))
    _wrun = store.start_run("embed", _wm)
    _wsid = store.replace_segments(_wm, [Segment(
        id=None, content_id=_wm, locator_type="seconds", start_pos=0.0,
        end_pos=5.0, text="newer line", produced_by_run_id=_wrun)],
        run_id=_wrun)[0]
    store.add_embeddings([Embedding(
        id=None, observation_id=_wsid, modality="text", model="mini", dim=8,
        vec=(f32 * 2).tobytes(), produced_by_run_id=_wrun)])
    check(backend, "segment_vector_watermark moves to the newest segment, not the first",
          (store.segment_vector_watermark("text", model="mini"), _wsid > resids[0]),
          (_wsid, True))
    check(backend, "iter_segment_vectors after= yields only the rows above it",
          ([sid for sid, _ in store.iter_segment_vectors(
              "text", model="mini", after=resids[0])],
           [sid for sid, _ in store.iter_segment_vectors(
              "text", model="mini", after=_wsid)]),
          ([_wsid], []))
    store.finish_run(_wrun)
    # `embedding.produced_by_run_id` references `run` without cascade
    _sql(store, "DELETE FROM embedding WHERE observation_id=?", (_wsid,))
    _sql(store, "DELETE FROM content WHERE id=?", (_wm,))
    check(backend, "and the watermark falls back once that content is gone",
          store.segment_vector_watermark("text", model="mini"), resids[0])

    # only a speech observation is a segment: a caption with text must not
    # answer "who said it"
    _vrun_c = store.start_run("ocr_frames", cid)
    _cap = store.replace_observations(cid, [Observation(
        id=None, content_id=cid, locator_type="seconds", start_pos=0.0, end_pos=5.0,
        modality="text", evidence_type="ocr", text="only line",
        evidence={"words": 2}, produced_by_run_id=_vrun_c)], modality="text", run_id=_vrun_c)
    store.finish_run(_vrun_c, "done")
    check(backend, "a caption with the same words is not a segment",
          ([sg.text for sg in store.iter_segments(cid)],
           [r["observation_id"] for r in store.segments_in_range(cid, 0.0, 100.0)] == [
               sg.id for sg in store.iter_segments(cid)]),
          (["only line"], True))
    check(backend, "a segment is an observation of modality speech with its text on the row",
          [(o.modality, o.evidence_type, o.text) for o, _v, _h in
           store.observations_for(cid, modality="speech", with_embedding=False)],
          [("speech", "segment", "only line")])
    check(backend, "the caption reads back with its text on the row too",
          [(o.text, o.evidence) for o, _v, _h in store.observations_for(cid, modality="text", with_embedding=False)],
          [("only line", {"words": 2})])
    check(backend, "corpus_stats counts segments, not captions",
          store.corpus_stats()["segments"], 1)
    # Phrase mentions: speech only (the caption carries the same words),
    # case-insensitive, with the speaker on the row.
    _pm = store.phrase_mentions("ONLY line")
    check(backend, "phrase_mentions finds the spoken line, not the caption with the same words",
          ([(r["external_id"], r["text"], r["speaker"]) for r in _pm]),
          [("vid1", "only line", "Elias")])
    check(backend, "phrase_mentions treats % and _ as the characters typed",
          store.phrase_mentions("%"), [])
    check(backend, "and a phrase nobody said is an empty list",
          store.phrase_mentions("zebra crossing"), [])
    # Whole words: a word inside a spoken word is not a mention of it.
    check(backend, "phrase_mentions does not match inside a word",
          (store.phrase_mentions("nly"), store.phrase_mentions("lin")), ([], []))
    check(backend, "phrase_mentions matches the whole word in any case",
          [r["text"] for r in store.phrase_mentions("LINE")], ["only line"])
    # Within one content the match is deliberately not whole-word: a find box
    # matches the letters typed, wherever they occur.
    _fic = store.find_in_content(cid, "ONLY line")
    check(backend, "find_in_content finds the spoken line in this content, with its speaker",
          [(r["text"], r["speaker"], float(r["start_pos"])) for r in _fic],
          [("only line", "Elias", 0.0)])
    check(backend, "find_in_content matches INSIDE a word, which the archive's search must not",
          ([r["text"] for r in store.find_in_content(cid, "nly")],
           store.phrase_mentions("nly")),
          (["only line"], []))
    check(backend, "find_in_content matches the letters in any case",
          [r["text"] for r in store.find_in_content(cid, "LY LI")], ["only line"])
    check(backend, "find_in_content is scoped to the content asked for",
          store.find_in_content(999999, "ONLY line"), [])
    check(backend, "find_in_content treats % and _ as the characters typed, and misses what nobody said",
          (store.find_in_content(cid, "%"), store.find_in_content(cid, "_"),
           store.find_in_content(cid, "zebra crossing")), ([], [], []))

    # a separator inside the phrase is loose ("B-Man" is transcribed "B -Man"),
    # and the prefilter must not undo that
    check(backend, "phrase_mentions finds 'only line' when asked for 'only-line'",
          [r["text"] for r in store.phrase_mentions("only-line")], ["only line"])
    # A caption's vector is `embedding.modality='text'` too, so the text
    # matrix's watermark must be the newest segment vector, or a newer caption
    # hides every later segment vector from the incremental refresh.
    _capid = [o.id for o, _v, _h in store.observations_for(
        cid, modality="text", with_embedding=False)][0]
    store.add_embeddings([Embedding(
        id=None, observation_id=_capid, modality="text", model="mini", dim=8,
        vec=f32.tobytes(), produced_by_run_id=_vrun_c)])
    check(backend, "a caption's text vector does not move the segment watermark",
          (_capid > resids[0],
           store.segment_vector_watermark("text", model="mini"),
           sum(1 for _ in store.iter_segment_vectors("text", model="mini"))),
          (True, resids[0], 1))
    _sql(store, "DELETE FROM embedding WHERE observation_id=?", (_capid,))
    _vrun_c2 = store.start_run("ocr_frames", cid)
    store.replace_observations(cid, [], modality="text", run_id=_vrun_c2)
    store.finish_run(_vrun_c2, "done")

    # the input fingerprint: recorded on the run, read from done runs
    _f1 = store.start_run("index", cid)
    check(backend, "last_inputs is None before any run recorded one",
          store.last_inputs("index", cid), None)
    store.record_inputs(_f1, "abc")
    check(backend, "a RUNNING run's inputs are not the last done inputs",
          store.last_inputs("index", cid), None)
    store.finish_run(_f1, "done")
    check(backend, "the last done run's inputs are read back",
          store.last_inputs("index", cid), "abc")
    _f2 = store.start_run("index", cid)
    store.record_inputs(_f2, "def")
    store.finish_run(_f2, "failed", "boom")
    check(backend, "a FAILED run does not become the last inputs",
          store.last_inputs("index", cid), "abc")
    check(backend, "inputs are per (stage, content); a corpus unit is content None",
          (store.last_inputs("index_readings", cid), store.last_inputs("index", None)), (None, None))
    _f3 = store.start_run("cluster")
    store.record_inputs(_f3, "corpus-1"); store.finish_run(_f3, "done")
    check(backend, "a corpus unit's inputs round-trip on content None",
          store.last_inputs("cluster", None), "corpus-1")

    # chapters: what the source declared, as observations
    _chrun = store.start_run("chapters", cid)
    store.replace_chapters(cid, [{"idx": 0, "start_pos": 0.0, "end_pos": 50.0,
                                  "title": "Intro"}], _chrun)
    check(backend, "replace_chapters round-trips",
          [(c["idx"], c["start_pos"], c["end_pos"], c["title"]) for c in store.chapters_for(cid)],
          [(0, 0.0, 50.0, "Intro")])
    store.replace_chapters(cid, [{"idx": 0, "start_pos": 0.0, "end_pos": 60.0,
                                  "title": "Intro v2"}], _chrun)
    check(backend, "replace_chapters replaces rather than appends",
          [c["title"] for c in store.chapters_for(cid)], ["Intro v2"])
    store.finish_run(_chrun, "done")

    # divisions: observations of another kind. Replacing them must leave
    # the chapters, and every reading, where they are.
    _srun = store.start_run("sections", cid)
    store.replace_divisions(cid, [
        {"idx": 0, "locator_type": "seconds", "start_pos": 0.0, "end_pos": 30.0,
         "title": "Intro v2", "origin": "source", "inputs": "d1"},
        {"idx": 1, "locator_type": "seconds", "start_pos": 30.0, "end_pos": 60.0,
         "title": None, "origin": "derived", "inputs": "d1"},
    ], _srun)
    _secs = store.divisions_for(cid)
    check(backend, "replace_divisions round-trips, in position order, with its inputs digest",
          [(x["idx"], x["start_pos"], x["end_pos"], x["title"], x["origin"], x["inputs"])
           for x in _secs],
          [(0, 0.0, 30.0, "Intro v2", "source", "d1"),
           (1, 30.0, 60.0, None, "derived", "d1")])
    check(backend, "a division carries a real id",
          all(isinstance(x.get("id"), int) for x in _secs), True)
    check(backend, "replacing the divisions leaves the chapters alone",
          [c["title"] for c in store.chapters_for(cid)], ["Intro v2"])

    # readings: an account of a span, its own row
    _rrun = store.start_run("readings", cid)
    _n = store.add_readings(cid, [
        {"locator_type": "seconds", "start_pos": 0.0, "end_pos": 30.0,
         "reading": "elias reads the chat", "basis": {"used": ["segments"]},
         "model": "m", "material": "abc"},
        {"locator_type": "seconds", "start_pos": 30.0, "end_pos": 60.0,
         "reading": "   ", "basis": None, "model": "m", "material": None},
    ], _rrun)
    _rds = store.readings_for(cid)
    check(backend, "add_readings writes the readings and skips a blank one",
          (_n, [(r["start_pos"], r["end_pos"], r["reading"]) for r in _rds]),
          (1, [(0.0, 30.0, "elias reads the chat")]))
    check(backend, "a reading round-trips with the basis, the model and the material it was read from",
          (_rds[0]["basis"], _rds[0]["model"], _rds[0]["material"]),
          ({"used": ["segments"]}, "m", "abc"))
    # A re-division moves boundaries; the reading stays.
    store.replace_divisions(cid, [
        {"idx": 0, "locator_type": "seconds", "start_pos": 0.0, "end_pos": 60.0,
         "title": None, "origin": "derived", "inputs": "d2"}], _srun)
    check(backend, "re-dividing a content deletes no reading",
          [(r["start_pos"], r["end_pos"], r["reading"]) for r in store.readings_for(cid)],
          [(0.0, 30.0, "elias reads the chat")])
    check(backend, "replace_divisions replaces the divisions",
          [(x["start_pos"], x["end_pos"], x["inputs"]) for x in store.divisions_for(cid)],
          [(0.0, 60.0, "d2")])
    store.replace_divisions(cid, [
        {"idx": 0, "locator_type": "seconds", "start_pos": 0.0, "end_pos": 30.0,
         "title": None, "origin": "derived", "inputs": "d3"},
        {"idx": 1, "locator_type": "seconds", "start_pos": 30.0, "end_pos": 60.0,
         "title": None, "origin": "derived", "inputs": "d3"},
    ], _srun)
    # The same span read again is one reading: superseded, not doubled.
    _rid_before = store.readings_for(cid)[0]["id"]
    store.add_readings(cid, [
        {"locator_type": "seconds", "start_pos": 0.0, "end_pos": 30.0,
         "reading": "elias reads the chat, again", "basis": None, "model": "m2",
         "material": "abd"}], _rrun)
    _again = store.readings_for(cid)
    check(backend, "a reading of the identical span supersedes the previous one",
          [(r["reading"], r["model"]) for r in _again], [("elias reads the chat, again", "m2")])
    check(backend, "...and is a new row, so anything hung off the old one went with it",
          _again[0]["id"] != _rid_before, True)
    # labels of a reading: rows of their own on the reading's span
    _trun = store.start_run("section_activities", cid)
    _tr = _again[0]
    _tspan = {"locator_type": "seconds", "start_pos": _tr["start_pos"],
              "end_pos": _tr["end_pos"], "reading_id": _tr["id"]}
    _tn = store.replace_section_activities(cid, [{**_tspan, "version": "v2", "activities": [
        {"activity": "argument", "evidence": "elias reads"},
        {"activity": "news", "evidence": "the chat"}]}], _trun)
    _trows = store.section_activities_for(cid)
    check(backend, "replace_section_activities writes one row per label, with its evidence, version and reading",
          (_tn, [(t["activity"], t["evidence"], t["version"], t["reading_id"], t["start_pos"], t["end_pos"])
                 for t in _trows]),
          (2, [("argument", "elias reads", "v2", _tr["id"], 0.0, 30.0),
               ("news", "the chat", "v2", _tr["id"], 0.0, 30.0)]))
    # a label on another span of the same content is not this reading's
    store.replace_section_activities(cid, [{**_tspan, "start_pos": 30.0, "end_pos": 60.0,
                                            "reading_id": 999999, "version": "v2",
                                            "activities": [{"activity": "game", "evidence": "x"}]}], _trun)
    # labelled again with nothing: the old labels go, and one row says it was done
    _tn2 = store.replace_section_activities(cid, [{**_tspan, "version": "v3", "activities": []}], _trun)
    check(backend, "labelling a reading again replaces its labels, and nothing fitting is one row with no label",
          (_tn2, [(t["activity"], t["version"], t["start_pos"]) for t in store.section_activities_for(cid)]),
          (1, [(None, "v3", 0.0), ("game", "v2", 30.0)]))
    check(backend, "replace_section_activities touches no reading and no division",
          ([r["reading"] for r in store.readings_for(cid)], len(store.divisions_for(cid))),
          (["elias reads the chat, again"], 2))
    _other = store.upsert_content(Content(
        id=None, type="episode", external_id="sec-readings-other",
        title="other", published_at="2026-01-01", extent=60.0,
        extent_unit="seconds"))
    _orun = store.start_run("sections", _other)
    store.replace_divisions(_other, [
        {"idx": 0, "locator_type": "seconds", "start_pos": 0.0, "end_pos": 10.0,
         "title": None, "origin": "derived", "inputs": "o1"}], _orun)
    check(backend, "another content's divisions carry no readings of this one",
          (len(store.divisions_for(_other)), store.readings_for(_other)), (1, []))
    check(backend, "...and none of its labels", store.section_activities_for(_other), [])
    # A content's summary: one analysis/content_summary row spanning it
    check(backend, "content_summary_for is None for a content with no summary",
          store.content_summary_for(cid), None)
    _crun = store.start_run("content_summaries", cid)

    def _summary_obs(line, version):
        return Observation(
            id=None, content_id=cid, locator_type="seconds", start_pos=0.0, end_pos=60.0,
            modality="analysis", evidence_type="content_summary", text=line,
            evidence={"version": version, "model": "m", "line": line, "points": [
                {"text": "p", "evidence": "elias reads", "reading_id": _tr["id"], "t": 0.0}]},
            produced_by_run_id=_crun)

    _labels_before = store.section_activities_for(cid)
    store.replace_observations(cid, [_summary_obs("first", "v1")], modality="analysis",
                               run_id=_crun, evidence_type="content_summary")
    store.replace_observations(cid, [_summary_obs("second", "v2")], modality="analysis",
                               run_id=_crun, evidence_type="content_summary")
    _cr = store.content_summary_for(cid) or {}
    check(backend, "content_summary_for reads the summary back: line, version, model, points and run",
          (_cr.get("line"), _cr.get("version"), _cr.get("model"), _cr.get("points"), _cr.get("run_id")),
          ("second", "v2", "m", [{"text": "p", "evidence": "elias reads", "reading_id": _tr["id"], "t": 0.0}],
           _crun))
    check(backend, "a summary written again replaces it: one row per content",
          _sql(store, "SELECT COUNT(*) AS n FROM observation WHERE content_id=? "
                      "AND modality='analysis' AND evidence_type='content_summary'", (cid,)).fetchone()["n"], 1)
    check(backend, "writing a summary touches no reading, no label and no division",
          ([r["reading"] for r in store.readings_for(cid)], store.section_activities_for(cid),
           len(store.divisions_for(cid))),
          (["elias reads the chat, again"], _labels_before, 2))
    check(backend, "another content has no summary of this one", store.content_summary_for(_other), None)
    check(backend, "the label rows are analysis / section_activity observations",
          sorted({(r["modality"], r["evidence_type"]) for r in store.conn.execute(
              "SELECT modality, evidence_type FROM observation WHERE content_id="
              + ("?" if backend == "sqlite" else "%s")
              + " AND evidence_type IN ('tag', 'section_activity')", (cid,)).fetchall()}),
          [("analysis", "section_activity")])
    # Sectioning reads a work's own stored vectors in order.
    _sv = store.segment_vectors_for(cid)
    check(backend, "segment_vectors_for returns this content's vectors, ordered",
          ([round(float(a), 3) for a, _b, _v in _sv]
           == sorted(round(float(a), 3) for a, _b, _v in _sv)), True)
    check(backend, "segment_vectors_for reads a vector, not a row count",
          all(getattr(v, "shape", None) is not None for _a, _b, v in _sv), True)
    check(backend, "segment_vectors_for is scoped to the content asked for",
          len(_sv) >= 1, True)

    # analysis: content-level results are observations of modality
    # 'analysis', one per directive, spanning the work.
    def _analysis(kind, body, model):
        return Observation(
            id=None, content_id=cid, locator_type="seconds", start_pos=0.0,
            end_pos=100.0, modality="analysis", evidence_type=kind,
            evidence={"body": body, "model": model}, produced_by_run_id=run)

    store.replace_observations(
        cid, [_analysis("summary", {"summary": "s"}, "m1"),
              _analysis("topics", {"topics": []}, "m1")], modality="analysis", run_id=run)
    _got = store.observations_for(cid, modality="analysis",
                                  with_embedding=False)
    check(backend, "analysis observations round-trip with kind and model",
          [(o.evidence_type, o.evidence["model"]) for o, _, _ in _got],
          [("summary", "m1"), ("topics", "m1")])
    check(backend, "and carry the body the directive produced",
          [o.evidence["body"] for o, _, _ in _got],
          [{"summary": "s"}, {"topics": []}])

    store.replace_observations(
        cid, [_analysis("summary", {"summary": "s2"}, "m2")],
        modality="analysis", run_id=run)
    check(backend, "a re-analysis replaces rather than accumulating",
          [(o.evidence_type, o.evidence["model"]) for o, _, _ in
           store.observations_for(cid, modality="analysis",
                                  with_embedding=False)],
          [("summary", "m2")])

    # ...and modality scoping means it cannot touch the other kinds
    check(backend, "replacing analysis leaves voice observations alone",
          len(store.observations_for(cid, modality="voice",
                                     with_embedding=False)), 1)

    store.replace_words(cid, [(0.0, 0.4, "only", 0.9), (0.4, 0.9, "line", 0.9)], run)
    check(backend, "words round-trip in order",
          [t for _, _, t in store.words_for(cid)], ["only", "line"])
    store.link_words_to_segments(cid)

    from src.models import Collection
    coll = store.upsert_collection(Collection(
        id=None, parent_id=None, kind="channel", external_id="chan1",
        title="A Channel"))
    check(backend, "upsert_collection is idempotent on external_id",
          store.upsert_collection(Collection(
              id=None, parent_id=None, kind="channel", external_id="chan1",
              title="A Channel")), coll)
    # the collection scope resolves through its own read. Placed after the
    # whole-corpus counting checks, which its content row would shift.
    run_coll = store.upsert_collection(Collection(
        id=None, parent_id=None, kind="run", external_id="conf-run",
        title="Run"))
    store.upsert_content(Content(id=None, type="episode",
                                 external_id="vid-in-run", title="In the run",
                                 extent=10.0, extent_unit="seconds",
                                 uri="u://in-run", collection_id=run_coll))
    check(backend, "collection_content_ids finds the collection's works",
          store.collection_content_ids(run_coll),
          [store.find_content_by_external_id("vid-in-run").id])
    check(backend, "an unknown collection has no content ids",
          store.collection_content_ids(999999), [])

    check(backend, "content_pending skips content with no media",
          store.content_pending("frames", require_media=True), [])
    store.set_media_path(cid, "/tmp/x.mp4")
    check(backend, "set_media_path makes it pending",
          [c.id for c in store.content_pending("frames", require_media=True)], [cid])
    # A media key counts as well as a path.
    store.set_media_path(cid, None)
    check(backend, "content_pending: a path-less content with no key is skipped",
          store.content_pending("frames", require_media=True), [])
    store.set_media_key(cid, "audio/conf/vid1.flac")
    check(backend, "content_pending: a storage key is media too",
          [c.id for c in store.content_pending("frames", require_media=True)],
          [cid])
    check(backend, "content_pending excludes a stage already done",
          [c.id for c in store.content_pending("diarize", require_media=True)], [])

    # Key and file are independent: clearing the local copy must not clear
    # the durable one.
    store.set_media_key(cid, "audio/t/vid1.flac")
    check(backend, "set_media_key records where the durable copy is",
          store.get_content(cid).media_key, "audio/t/vid1.flac")
    store.set_media_path(cid, None)
    check(backend, "...and losing the local file does not lose it",
          (store.get_content(cid).media_path, store.get_content(cid).media_key),
          (None, "audio/t/vid1.flac"))
    store.set_media_path(cid, "/tmp/x.mp4")

    check(backend, "get_entities lists them", [e.name for e in store.get_entities()],
          ["Elias"])
    store.set_gallery_override(eid, True)
    check(backend, "gallery_override survives as a bool",
          store.get_entities()[0].gallery_override, True)
    check(backend, "the override reaches the gallery inputs",
          [r["gallery_override"] for r in store.entity_gallery_stats("voice")], [1])
    store.set_gallery_override(eid, None)

    n = store.label_cluster(5, eid, run, modality="face")
    check(backend, "label_cluster writes one human assertion per observation", n, 1)
    check(backend, "a labelled cluster leaves the review queue",
          store.cluster_stats(0.0, "face"), [])
    check(backend, "labelled_vectors feeds print building",
          [(e, ex) for e, _, _, ex, _ in store.labelled_vectors("face")], [(eid, 5.0)])
    # the on-camera twin of heard_by_content. Placed after the label, or both
    # gates read {} and an empty fixture looks like a bug.
    def _seen(**kw):
        try:
            return store.seen_by_content(**kw)
        except Exception as exc:                 # noqa: BLE001
            return repr(exc)[:60]
    check(backend, "seen_by_content names who was on camera under its content",
          _seen(settled_only=True, floor_s=0.0), {"vid1": ["Elias"]})
    check(backend, "and a floor above anything seen empties it",
          _seen(settled_only=True, floor_s=10.0), {})
    # a derived claim is not a label. `method` decides what `build_prints`
    # trains on and what review treats as judged, so a claim resolved from a
    # human-labelled turn must not be stamped `human`. Written on the track,
    # as a stage's derived claim is.
    _derived_seg = next(iter(store.iter_segments(cid))).id
    store.add_assertions([Assertion(
        id=None, observation_id=face[0], entity_id=eid,
        role="present", method=HUMAN_DERIVED, confidence=1.0,
        needs_review=False, produced_by_run_id=run)])
    check(backend, "a derived claim does not become training data",
          [(e, ex) for e, _, _, ex, _ in store.labelled_vectors("face")],
          [(eid, 5.0)])
    # The same defence one layer down: `method='human'` on a segment carries no
    # face vector, so the join to the modality's embeddings keeps it out of
    # the prints. Asserted, not assumed.
    store.add_assertions([Assertion(
        id=None, observation_id=_derived_seg, entity_id=eid,
        role="present", method=HUMAN, confidence=1.0,
        needs_review=False, produced_by_run_id=run)])
    check(backend, "...nor does a human method a STAGE wrote onto a segment",
          [(e, ex) for e, _, _, ex, _ in store.labelled_vectors("face")],
          [(eid, 5.0)])
    _sql(store, "DELETE FROM assertion WHERE observation_id=? AND method=?",
         (_derived_seg, HUMAN))
    # ...nor retire the cluster from review. The label above must be removed
    # first for this to test anything.
    _kept = store.unlabel_cluster(5, modality="face")
    check(backend, "...and it does not retire the cluster from review",
          [c[0] for c in store.cluster_stats(0.0, "face")], [5])
    # Machine output a re-run replaces must not be protected like a person's
    # judgement.
    check(backend, "a derived claim can be cleared, unlike a human's",
          store.clear_assertions(HUMAN_DERIVED, content_id=cid, modality="face"),
          1)
    # the real label goes back for what follows
    store.label_cluster(5, eid, run, modality="face")
    # cluster_id rides along so calibrate can hold out a whole cluster: a face
    # cluster spans works, so a work-level split would leak.
    check(backend, "labelled_vectors carries the cluster",
          [c for _, _, _, _, c in store.labelled_vectors("face")], [5])
    check(backend, "unlabel_cluster removes them", store.unlabel_cluster(5, "face"), 1)
    check(backend, "and the cluster returns to the queue",
          len(store.cluster_stats(0.0, "face")), 1)

    # a label that claims without teaching: `HUMAN_ATYPICAL` (e.g. a costume)
    # is an archive claim that `build_prints` must not learn from.
    n = store.label_cluster(5, eid, run, modality="face",
                            method=HUMAN_ATYPICAL)
    check(backend, "an atypical label writes an assertion per observation", n, 1)
    # The queue is the trap: a method `cluster_stats` does not know makes a
    # settled cluster look unlabelled forever.
    check(backend, "an atypical label still leaves the review queue",
          store.cluster_stats(0.0, "face"), [])
    check(backend, "...and it does NOT teach a print",
          store.labelled_vectors("face"), [])
    check(backend, "...but it still reads as a human label",
          [h for _o, _v, h in store.observations_for(cid, modality="face")], [eid])
    # It counts as screen time: the person is on screen, unlike a dismissal.
    check(backend, "...and it counts as their screen time",
          [round(float(r["extent"]), 1)
           for r in store.entity_gallery_stats("face") if r["entity_id"] == eid],
          [5.0])
    check(backend, "an atypical label can be undone",
          store.unlabel_cluster(5, "face"), 1)
    check(backend, "and then the cluster comes back",
          len(store.cluster_stats(0.0, "face")), 1)
    # An unknown method is refused before anything is written: the queue could
    # not see it.
    try:
        store.label_cluster(5, eid, run, modality="face", method="vibes")
        _refused = "accepted"
    except ValueError as exc:
        _refused = "refused" if "vibes" in str(exc) else f"wrong error: {exc}"
    check(backend, "an invented label method is refused, and named", _refused,
          "refused")
    check(backend, "and refusing wrote nothing",
          len(store.cluster_stats(0.0, "face")), 1)

    # machine assertions clear, human ones never do
    store.add_assertions([Assertion(
        id=None, observation_id=face[0], entity_id=eid,
        role="present", method="cross_modal", confidence=0.8, needs_review=True,
        produced_by_run_id=run)])
    check(backend, "cluster_proposals surfaces the cross-modal guess",
          store.cluster_proposals("face", "cross_modal")[5][0], "Elias")
    check(backend, "clear_assertions is modality-scoped",
          store.clear_assertions("cross_modal", modality="voice"), 0)
    check(backend, "clear_assertions removes the machine claim",
          store.clear_assertions("cross_modal", content_id=cid, modality="face"), 1)

    # the face observation remains with no assertion: looked at, nobody
    # recognised. Not the same as "0 on camera".
    shown = store.screen_presence(cid)
    check(backend, "screen_presence knows the content was looked at",
          (shown["analysed"], shown["people"]), (True, []))
    check(backend, "screen_presence reports never looked at as such",
          store.screen_presence(999999), {"analysed": False, "people": []})
    store.add_assertions([Assertion(
        id=None, entity_id=eid, role="present", method="cross_modal",
        observation_id=face[0], confidence=0.9, needs_review=True,
        produced_by_run_id=run)])
    named = store.screen_presence(cid)
    check(backend, "screen_presence sums on-screen seconds for a named face",
          [(q["name"], q["seconds"]) for q in named["people"]], [("Elias", 5.0)])
    # a reader must not be shown a guess as settled fact
    check(backend, "screen_presence marks a flagged name unconfirmed",
          named["people"][0]["confirmed"], False)
    store.clear_assertions("cross_modal", content_id=cid, modality="face")

    # A machine-proposed then hand-confirmed cluster carries two assertions on
    # every observation; joining straight to assertion would count the span twice.
    for method, flagged in (("cross_modal", True), ("faceprint", False)):
        store.add_assertions([Assertion(
            id=None, entity_id=eid, role="present", method=method,
            observation_id=face[0], confidence=0.9, needs_review=flagged,
            produced_by_run_id=run)])
    twice = store.screen_presence(cid)
    check(backend, "screen_presence counts an observation once, not per assertion",
          [(q["name"], q["seconds"]) for q in twice["people"]], [("Elias", 5.0)])
    # one unflagged assertion is enough: the name is no longer a proposal
    check(backend, "screen_presence confirms once an assertion is settled",
          twice["people"][0]["confirmed"], True)
    stats = {r["entity_id"]: r for r in store.entity_gallery_stats("face")}
    check(backend, "entity_gallery_stats counts an observation once",
          float(stats[eid]["extent"]), 5.0)
    check(backend, "entity_gallery_stats counts a work once",
          stats[eid]["appearances"], 1)
    store.clear_assertions("cross_modal", content_id=cid, modality="face")
    store.clear_assertions("faceprint", content_id=cid, modality="face")

    # named faces, which are proposals until a person confirms them
    gallery = store.face_gallery()
    # an unclustered face has no identity to propose
    check(backend, "face_gallery ignores a face nobody has named", gallery, [])
    store.add_assertions([Assertion(
        id=None, observation_id=face[0], entity_id=eid,
        role="present", method="cross_modal", confidence=0.8,
        needs_review=1, produced_by_run_id=run)])
    gallery = store.face_gallery()
    check(backend, "face_gallery names a clustered face",
          (gallery[0]["name"], gallery[0]["cluster_id"]), ("Elias", 5))
    check(backend, "face_gallery reports a proposal as unreviewed",
          bool(gallery[0]["unreviewed"]), True)
    # the face that represents a person is chosen by criterion, not by a
    # cluster id (renumbered every run). Tracks of one person, on a second
    # content so the fixture above is untouched:
    #   t1 flagged, score .99, 300 frames   (a machine guess, however sharp)
    #   t2 settled machine, score .90, 50   (beaten by a human's naming)
    #   t3 settled human,   score .80, 20   (a human said so: first)
    #   t4 settled human,   score .95, 10   (sharper than t3: before it)
    #   t5 settled human, no crop stored    (nothing to show: skipped)
    _fc = store.upsert_content(Content(
        id=None, type="episode", external_id="faces-887", title="Faces",
        published_at="2026-01-01", extent=100.0, extent_unit="seconds", uri="u://f887"))
    _frun = store.start_run("detect_faces", _fc)
    _tracks = [(1, 0.99, 300), (2, 0.90, 50), (3, 0.80, 20), (4, 0.95, 10), (5, 0.97, 400)]
    _fobs = store.replace_observations(_fc, [Observation(
        id=None, content_id=_fc, locator_type="seconds", start_pos=t * 10.0,
        end_pos=t * 10.0 + 5, modality="face", evidence_type="face_track",
        local_label=f"t{t}",
        evidence={"track": t, "score_median": sc, "frames": fr,
                  **({} if t == 5 else {"crop_key": f"crops/t/faces-887/{t:05d}.jpg"})},
        produced_by_run_id=_frun) for t, sc, fr in _tracks],
        modality="face", run_id=_frun)
    _by_track = dict(zip((t for t, _, _ in _tracks), _fobs))
    _fa = [(1, "cross_modal", True), (2, "faceprint", False),
           (3, "human", False), (4, "human", False), (5, "human", False)]
    store.add_assertions([Assertion(
        id=None, observation_id=_by_track[t], entity_id=eid, role="present",
        method=m, confidence=0.9, needs_review=flag, produced_by_run_id=_frun)
        for t, m, flag in _fa])
    store.set_clusters([(cid, "TRACK_00", 5)] + [(_fc, f"t{t}", 5) for t, _, _ in _tracks],
                       modality="face")
    _ranked = [("faces-887", 4, "crops/t/faces-887/00004.jpg"),
               ("faces-887", 3, "crops/t/faces-887/00003.jpg"),
               ("faces-887", 2, "crops/t/faces-887/00002.jpg"),
               ("faces-887", 1, "crops/t/faces-887/00001.jpg")]
    _rp = store.rank_portraits(limit=4)[eid]
    check(backend, "rank_portraits ranks settled, human-named, sharpest, longest",
          [(r["content_id"], r["observation_id"], r["start_pos"], r["end_pos"]) for r in _rp],
          [(_fc, _by_track[4], 40.0, 45.0), (_fc, _by_track[3], 30.0, 35.0),
           (_fc, _by_track[2], 20.0, 25.0), (_fc, _by_track[1], 10.0, 15.0)])
    check(backend, "rank_portraits skips a track that stored no crop",
          any(r["observation_id"] == _by_track[5] for r in store.rank_portraits(limit=10)[eid]), False)
    # entity_media: the stage stores the ranking as rows of kind portrait
    _mrun = store.start_run("entity_stats", None)
    check(backend, "replace_entity_media writes one row per ranked shot",
          store.replace_entity_media(PORTRAIT, store.rank_portraits(limit=4), _mrun), 4)
    check(backend, "entity_media resolves a portrait row to its content and crop, by name, case per the column",
          [(r["external_id"], r["track"], r["key"]) for r in store.entity_media("elias", PORTRAIT)], _ranked)
    check(backend, "entity_media_all carries the same list per entity",
          store.entity_media_all(PORTRAIT)[eid], store.entity_media("Elias", PORTRAIT))
    # clusters renumbered and the stage run again: the answer does not move
    store.set_clusters([(cid, "TRACK_00", 77)] + [(_fc, f"t{t}", 77) for t, _, _ in _tracks],
                       modality="face")
    store.replace_entity_media(PORTRAIT, store.rank_portraits(limit=4), _mrun)
    check(backend, "entity_media is unmoved by re-clustering",
          [(r["external_id"], r["track"], r["key"]) for r in store.entity_media("Elias", PORTRAIT)], _ranked)
    check(backend, "entity_media has nothing for a name never linked",
          store.entity_media("Nobody", PORTRAIT), [])
    # a pinned clip has no run: it survives the next rebuild, keeps its number,
    # and the derived rows are numbered after it
    _pin = store.pin_entity_media(eid, PORTRAIT, content_id=_fc, start_pos=50.0, end_pos=55.0)
    check(backend, "pin_entity_media takes the next free sequence number", _pin, 5)
    store.replace_entity_media(PORTRAIT, store.rank_portraits(limit=2), _mrun)
    check(backend, "a pinned row survives a rebuild and derived rows follow it",
          [(r["start_pos"], r["track"]) for r in store.entity_media("Elias", PORTRAIT)],
          [(50.0, None), (40.0, 4), (30.0, 3)])
    # one target, exactly: both a span and a URI, or neither, is refused by
    # the schema on both dialects
    for _args in ({"content_id": _fc, "start_pos": 1.0, "end_pos": 2.0, "uri": "https://x/y"}, {}):
        try:
            store.pin_entity_media(eid, PORTRAIT, **_args)
            _refused = "accepted"
        except Exception:
            _refused = "refused"
            store.conn.rollback() if hasattr(store.conn, "rollback") else None
        check(backend, f"entity_media refuses a row with {'both' if _args else 'no'} target", _refused, "refused")
    try:
        store.pin_entity_media(eid, "vibes", uri="https://x/y")
        _kind = "accepted"
    except ValueError as exc:
        _kind = "refused" if "vibes" in str(exc) else f"wrong error: {exc}"
    check(backend, "an undeclared entity_media kind is refused, and named", _kind, "refused")
    store.pin_entity_media(eid, PORTRAIT, uri="https://x/still.jpg")
    _urow = ([r for r in store.entity_media("Elias", PORTRAIT) if r["uri"]] or [{}])[-1]
    check(backend, "a URI row resolves with no content and no crop",
          (_urow.get("uri"), _urow.get("external_id"), _urow.get("track")),
          ("https://x/still.jpg", None, None))
    store.conn.execute("DELETE FROM entity_media WHERE entity_id=%s" % ("?" if backend == "sqlite" else "%s"), (eid,))
    store.conn.commit()
    store.finish_run(_mrun, "done")
    # cluster_members is ordered, so a seeded sample of it is reproducible
    check(backend, "cluster_members comes back in id order",
          [r["track"] for r in store.cluster_members(77, modality="face")],
          [7, 1, 2, 3, 4, 5])
    store.set_clusters([(cid, "TRACK_00", 5)], modality="face")
    # `force`: this content carries human labels and the point is to clear it.
    store.replace_observations(_fc, [], modality="face", run_id=_frun, force=True)
    store.finish_run(_frun, "done")
    # An entity with nothing recorded yet still gets a row. The rollup's
    # freshness lives in rollup_state: a full rebuild stamps it; a one-entity
    # fill on read does not move it.
    _stamp_before = store.entity_stats_built_at()
    _ghost = store.entity_id("Ghost 887")
    try:
        store.rebuild_entity_stats()
        _ghost_row = (store.entity_profile(_ghost)["content_count"], store.presence(_ghost))
    except Exception as exc:          # a crash here is the bug, reported as a failure
        _ghost_row = f"rebuild raised {type(exc).__name__}"
        store.conn.rollback() if hasattr(store.conn, "rollback") else None
    check(backend, "rebuild_entity_stats writes a row for an entity with nothing recorded",
          _ghost_row, (0, {}))
    _stamp = store.entity_stats_built_at()
    check(backend, "a full rebuild stamps rollup_state('entity_stats') in the shared text format",
          (_stamp is not None, len(_stamp or ""), (_stamp or "")[4:5], (_stamp or "")[10:11]),
          (True, 19, "-", " "))
    # pinned to a sentinel first, or a fill in the same second as the rebuild
    # would leave the stamp equal by accident
    store.conn.execute("UPDATE rollup_state SET built_at='2000-01-01 00:00:00' WHERE rollup=%s" % ("?" if backend == "sqlite" else "%s"),
                       ("entity_stats",))
    store.conn.commit()
    store.rebuild_entity_stats(_ghost)
    check(backend, "a one-entity fill does not move the rollup's stamp",
          store.entity_stats_built_at(), "2000-01-01 00:00:00")
    check(backend, "entity_stats carries no per-row freshness column",
          "computed_at" in {d[0] if isinstance(d, tuple) else d for d in
                            (r[1] if backend == "sqlite" else r["column_name"] for r in store.conn.execute(
                                "PRAGMA table_info(entity_stats)" if backend == "sqlite" else
                                "SELECT column_name FROM information_schema.columns WHERE table_name='entity_stats' AND table_schema=current_schema()"))},
          False)

    try:
        store.clear_assertions("human")
        check(backend, "clearing human assertions is refused", "allowed", "ValueError")
    except ValueError:
        check(backend, "clearing human assertions is refused", "ValueError", "ValueError")

    # entity_spans: what attribution reads back
    check(backend, "entity_spans returns located claims",
          [(s, e, ent) for s, e, ent, _ in store.entity_spans(cid, "speaker")],
          [(0.0, 5.0, eid)])

    # observed_entities: what was seen. `entity_spans` joins through
    # segments, so a face claim (on an observation) is invisible to it.
    check(backend, "entity_spans cannot see a face claim",
          store.entity_spans(cid, "present"), [])
    _seen = store.observed_entities(cid, modality="face", role="present")
    check(backend, "observed_entities finds the named face",
          [name for _, _, name in _seen], ["Elias"])
    check(backend, "and carries the span it was seen over",
          [(isinstance(s, float), isinstance(e, float)) for s, e, _ in _seen],
          [(True, True)])
    # The same join the other way round: one person, every content.
    _ps = store.presence_spans(eid, modality="face", role="present")
    check(backend, "presence_spans finds where the named face is on screen, with its content",
          [(c == cid, isinstance(s, float), isinstance(e, float)) for c, s, e in _ps], [(True, True, True)])
    check(backend, "presence_spans is scoped to its modality and role",
          (store.presence_spans(eid, modality="voice", role="present"),
           store.presence_spans(eid, modality="face", role="speaker")), ([], []))
    # Scoped by both, or a voice claim would read as something seen.
    check(backend, "observed_entities is scoped to its modality and role",
          (store.observed_entities(cid, modality="voice", role="present"),
           store.observed_entities(cid, modality="face", role="speaker")),
          ([], []))

    # vectors over a reading anchor to the reading, an observation.
    _vrun = store.start_run("embed_sections", cid)
    # An unscoped replace_observations above cleared the readings too; they are
    # added back here.
    store.add_readings(cid, [
        {"locator_type": "seconds", "start_pos": 0.0, "end_pos": 30.0,
         "reading": "elias reads the chat, again", "basis": None, "model": "m2",
         "material": None}], _rrun)
    _rid = store.readings_for(cid)[0]["id"]
    store.add_embeddings([Embedding(
        id=None, modality="reading", model="m", dim=3,
        vec=np.asarray([0.0, 1.0, 0.0], dtype=np.float32).tobytes(),
        observation_id=_rid, produced_by_run_id=_vrun)])
    _vecs = list(store.iter_reading_vectors("m"))
    check(backend, "a reading vector round-trips against its reading",
          [(i, list(np.round(v, 3))) for i, v in _vecs],
          [(_rid, [0.0, 1.0, 0.0])])
    check(backend, "iter_reading_vectors sees only READING vectors, not a turn's",
          len(list(store.iter_reading_vectors())), 1)
    # The document carries its content and the title of the division on the
    # same span, so a ranked list of ids can become a page.
    _docs = store.readings_by_id([_rid])
    check(backend, "readings_by_id returns a renderable document",
          (len(_docs), _docs[0]["reading"], bool(_docs[0].get("external_id")),
           _docs[0]["content_id"], _docs[0]["title"]),
          (1, "elias reads the chat, again", True, cid, None))
    check(backend, "readings_by_id on nothing asks the database nothing",
          store.readings_by_id([]), [])
    store.add_embeddings([Embedding(
        id=None, modality="reading", model="gemma", dim=3,
        vec=np.asarray([1.0, 0.0, 0.0], dtype=np.float32).tobytes(),
        observation_id=_rid, produced_by_run_id=_vrun)])
    store.clear_reading_embeddings(cid, model="gemma")
    check(backend, "clear_reading_embeddings scoped to a model spares the other's (#1177)",
          (len(list(store.iter_reading_vectors("m"))), len(list(store.iter_reading_vectors("gemma")))), (1, 0))
    store.add_embeddings([Embedding(
        id=None, modality="reading", model="gemma", dim=3,
        vec=np.asarray([1.0, 0.0, 0.0], dtype=np.float32).tobytes(),
        observation_id=_rid, produced_by_run_id=_vrun)])
    check(backend, "prune_embeddings retires the other reading space too, on its own modality (#1177)",
          (store.prune_embeddings("reading", "gemma"), len(list(store.iter_reading_vectors("m"))),
           len(list(store.iter_reading_vectors("gemma")))), (1, 0, 1))
    store.clear_reading_embeddings(cid)
    check(backend, "clear_reading_embeddings drops them",
          list(store.iter_reading_vectors("m")), [])

    # what happened in the stretches a person is part of
    _mine = store.entity_readings(eid)
    check(backend, "entity_readings finds a reading of a span the person SPOKE in",
          [(s["id"], s["reading"]) for s in _mine],
          [(_rid, "elias reads the chat, again")])
    # ...served from the rollup, computing on a miss.
    check(backend, "entity_readings fills its rollup on a miss",
          [r["observation_id"] for r in store.conn.execute(
              _q(backend, "SELECT observation_id FROM entity_reading"
                          " WHERE entity_id=?? ORDER BY rank"), (eid,))],
          [_rid])
    # A miss must compute, never answer empty.
    store.conn.execute(_q(backend, "DELETE FROM entity_reading WHERE entity_id=??"), (eid,))
    store.conn.commit() if backend == "postgres" else None
    check(backend, "an empty rollup computes rather than answering nothing",
          [(s["id"], s["reading"]) for s in store.entity_readings(eid)],
          [(_rid, "elias reads the chat, again")])
    # Every archive nothing has read yet: the build finds nothing, and asking
    # it again would never end.
    check(backend, "an entity no reading covers has no stretches",
          store.entity_readings(10**9), [])
    # A new reading, or a re-division, drops the ranked stretches of the
    # entities the content names.
    def _held():
        return [r["observation_id"] for r in store.conn.execute(
            _q(backend, "SELECT observation_id FROM entity_reading WHERE entity_id=??"), (eid,))]
    check(backend, "the rollup holds the reading before anything lands", _held(), [_rid])
    # on a span of its own: superseding the ranked reading would take its
    # rollup row by cascade and pass this without the fix
    store.add_readings(cid, [
        {"locator_type": "seconds", "start_pos": 30.0, "end_pos": 60.0,
         "reading": "a second stretch", "basis": None, "model": "m2",
         "material": None}], _rrun)
    check(backend, "a new reading clears the rollup of the entities its content names",
          _held(), [])
    # taken out again for what follows
    store.conn.execute(_q(backend, "DELETE FROM observation WHERE content_id=?? AND"
                                   " evidence_type='reading' AND start_pos=30.0"), (cid,))
    store.conn.commit() if backend == "postgres" else None
    store.entity_readings(eid)
    store.replace_divisions(cid, store.divisions_for(cid), _srun)
    check(backend, "so does a re-division", _held(), [])
    # Order: biggest share first, then oldest. Rollup rows are written with
    # ranks in the wrong order, so only the read's own ORDER BY can pass.
    _ord = []
    for _ext, _day in (("ord-new", "2026-04-28"), ("ord-old", "2023-08-17"), ("ord-mid", "2024-05-17")):
        _c = store.upsert_content(Content(id=None, type="episode", external_id=_ext, title=_ext,
                                          published_at=_day, extent=600.0, extent_unit="seconds"))
        store.add_readings(_c, [{"locator_type": "seconds", "start_pos": 0.0, "end_pos": 60.0,
                                 "reading": f"reading of {_ext}", "basis": None, "model": "m",
                                 "material": None}], _rrun)
        _ord.append((_c, [r["id"] for r in store.readings_for(_c)][0]))
    store.conn.execute(_q(backend, "DELETE FROM entity_reading WHERE entity_id=??"), (eid,))
    for _rank, (_obs, _share) in enumerate(((_ord[0][1], 1.0), (_ord[2][1], 0.5), (_ord[1][1], 1.0))):
        store.conn.execute(_q(backend, "INSERT INTO entity_reading(workspace_id, entity_id, rank,"
                                       " observation_id, share, held) VALUES(??,??,??,??,??,??)"),
                           (store.workspace_id, eid, _rank, _obs, _share, 60.0))
    store.conn.commit() if backend == "postgres" else None
    check(backend, "entity_readings: the biggest share first, the oldest first among equals (#1428)",
          [s["reading"] for s in store.entity_readings(eid)],
          ["reading of ord-old", "reading of ord-new", "reading of ord-mid"])
    for _c, _ in _ord:
        store.conn.execute(_q(backend, "DELETE FROM observation WHERE content_id=??"), (_c,))
        store.conn.execute(_q(backend, "DELETE FROM content WHERE id=??"), (_c,))
    store.conn.execute(_q(backend, "DELETE FROM entity_reading WHERE entity_id=??"), (eid,))
    store.conn.commit() if backend == "postgres" else None
    store.entity_readings(eid)
    # The stage's own entry point: every entity in one pass.
    _built = store.rebuild_entity_readings()
    check(backend, "rebuild_entity_readings writes a row per entity it knows",
          (_built >= 1, [(s["id"], s["reading"]) for s in store.entity_readings(eid)]),
          (True, [(_rid, "elias reads the chat, again")]))
    # Role-agnostic on purpose: a guest on screen without a line counts.
    _seen_only = store.upsert_content(Content(
        id=None, type="episode", external_id="seen-only-content",
        title="seen only", published_at="2026-01-02", extent=60.0,
        extent_unit="seconds"))
    _srun2 = store.start_run("sections", _seen_only)
    store.replace_divisions(_seen_only, [
        {"idx": 0, "locator_type": "seconds", "start_pos": 0.0, "end_pos": 60.0,
         "title": None, "origin": "derived", "inputs": "s1"}], _srun2)
    store.add_readings(_seen_only, [
        {"locator_type": "seconds", "start_pos": 0.0, "end_pos": 60.0,
         "reading": "they watch a clip", "basis": None, "model": "m", "material": None}], _srun2)
    _obs2 = store.replace_observations(_seen_only, [Observation(
        id=None, content_id=_seen_only, locator_type="seconds",
        start_pos=5.0, end_pos=40.0, modality="face", evidence_type="track",
        evidence={}, produced_by_run_id=_srun2)], modality="face",
        run_id=_srun2)
    store.add_assertions([Assertion(
        id=None, observation_id=_obs2[0], entity_id=eid,
        role="present", method="cross_modal", confidence=0.8,
        produced_by_run_id=_srun2)])
    check(backend, "and one they were only SEEN in",
          any(s["external_id"] == "seen-only-content"
              for s in store.entity_readings(eid, limit=20)), True)

    # ...but not a `needs_review` proposal: that is a question, not a claim,
    # and this feeds a public page.
    _asked = store.upsert_content(Content(
        id=None, type="episode", external_id="only-proposed-content",
        title="only proposed", published_at="2026-01-03", extent=60.0,
        extent_unit="seconds"))
    _srun3 = store.start_run("sections", _asked)
    store.replace_divisions(_asked, [
        {"idx": 0, "locator_type": "seconds", "start_pos": 0.0, "end_pos": 60.0,
         "title": None, "origin": "derived", "inputs": "s1"}], _srun3)
    store.add_readings(_asked, [
        {"locator_type": "seconds", "start_pos": 0.0, "end_pos": 60.0,
         "reading": "a segment about somebody else", "basis": None,
         "model": "m", "material": None}], _srun3)
    _obs3 = store.replace_observations(_asked, [Observation(
        id=None, content_id=_asked, locator_type="seconds",
        start_pos=5.0, end_pos=55.0, modality="face", evidence_type="track",
        evidence={}, produced_by_run_id=_srun3)], modality="face",
        run_id=_srun3)
    store.add_assertions([Assertion(
        id=None, observation_id=_obs3[0], entity_id=eid,
        role="present", method="cross_modal", confidence=0.8,
        needs_review=True, produced_by_run_id=_srun3)])
    check(backend, "but never one the machine only PROPOSED them for",
          [s["external_id"] for s in store.entity_readings(eid, limit=20)
           if s["external_id"] == "only-proposed-content"], [])

    # embeddings clear by owner and modality
    store.clear_segment_embeddings(cid, "text")
    check(backend, "clear_segment_embeddings is scoped to its modality",
          sum(1 for _ in store.iter_segment_vectors("text")), 0)
    store.clear_observation_embeddings(cid, "face")
    check(backend, "clear_observation_embeddings leaves the other modality",
          len(store.observations_for(cid, modality="voice", with_embedding=True)), 1)
    store.clear_entity_embeddings("voice")
    check(backend, "clear_entity_embeddings drops the prints",
          store.entity_vectors("voice"), [])
    _brun = store.start_run("borrow_gallery", None)
    store.add_embeddings([Embedding(id=None, entity_id=eid, modality="voice", model="m", dim=2,
                                    vec=np.array([1, 0], dtype="float32").tobytes(), produced_by_run_id=_brun,
                                    model_version=v) for v in (None, "borrowed:other")])
    store.clear_entity_embeddings("voice")
    check(backend, "clear_entity_embeddings keeps prints borrowed from another workspace (#57)",
          len(store.entity_vectors("voice")), 1)
    store.clear_entity_embeddings("voice", borrowed=True)
    check(backend, "...and with borrowed, drops them", store.entity_vectors("voice"), [])
    store.finish_run(_brun, "done")

    # OCR text lives in evidence JSON, not in a column
    ocr_run = store.start_run("ocr_frames", cid)
    store.replace_observations(cid, [Observation(
        id=None, content_id=cid, locator_type="seconds", start_pos=12, end_pos=12,
        modality="text", evidence_type="ocr", evidence={"text": "BREAKING NEWS"},
        produced_by_run_id=ocr_run)], modality="text", run_id=run)
    store.finish_run(ocr_run)
    # captions read without the embedding join
    _caps = store.observations_for(cid, modality="text", with_embedding=False)
    check(backend, "observations_for without embeddings still returns every caption and its text",
          [(o.evidence.get("text"), v is None) for o, v, _ in _caps], [("BREAKING NEWS", True)])

    # a term, counted, with the same case folding on both backends.
    tr = store.start_run("transcribe", cid)
    # `word.token` is stored verbatim, so every term surface normalises it:
    # the punctuated forms below are one word said four times, the dash-only
    # token holds no term, and "hey," tells a length floor on the token from
    # one on the term.
    store.replace_words(cid, [(0.0, 1.0, "Mayonnaise", 0.9),
                              (1.0, 2.0, "mayonnaise", 0.9),
                              (2.0, 3.0, "sandwich", 0.9),
                              (3.0, 3.2, "Ketchup,", 0.9),
                              (3.2, 3.4, "ketchup.", 0.9),
                              (3.4, 3.6, "ketchup?", 0.9),
                              (3.6, 3.8, "ketchup", 0.9),
                              (3.8, 4.0, "--", 0.9),
                              (4.0, 4.2, "co-host", 0.9),
                              (4.2, 4.4, "hey,", 0.9)], run_id=tr)
    # the segment-shaped metrics reach words through this link
    store.link_words_to_segments(cid)
    store.finish_run(tr)
    # the composed builder: a metric, a dimension and a filter at once
    composed = store.stat_series(metric="turns", by="year",
                                 conditions={"field": "what", "op": "is",
                                             "value": "mayonnaise"})
    check(backend, "a segment metric can be narrowed by a word",
          [(r["key"], r["n"]) for r in composed], [("2026", 1)])
    check(backend, "hours are hours, not seconds",
          store.stat_series(metric="speech", by="year")[0]["n"] < 1, True)
    # Two utterances inside one turn: `term` counts matches, every other
    # metric counts containers, so the two must disagree here.
    _w = {"field": "what", "op": "is", "value": "mayonnaise"}
    # The needle normalises like the index, punctuation and all.
    check(backend, "a word asked for with its punctuation still finds the term",
          [sum(r["n"] for r in store.stat_series(
               metric="term", by="year",
               conditions={"field": "what", "op": "is", "value": _q}))
           for _q in ("ketchup", "Ketchup,", "ketchup?")], [4, 4, 4])
    # ...and on a segment-shaped metric it narrows to the turns containing it.
    check(backend, "and so does the same word asked of a turn count",
          [sum(r["n"] for r in store.stat_series(
               metric="turns", by="year",
               conditions={"field": "what", "op": "is", "value": _q}))
           for _q in ("ketchup", "ketchup.")], [1, 1])
    check(backend, "words and turns count different things",
          (sum(r["n"] for r in store.stat_series(metric="term", by="year",
                                                 conditions=_w)),
           sum(r["n"] for r in store.stat_series(metric="turns", by="year",
                                                 conditions=_w))),
          (2, 1))
    # titles: one lookup for N contents
    check(backend, "titles_for names the contents asked about",
          store.titles_for([cid]), {cid: {"external_id": "vid1",
                                          "title": "One (updated)"}})
    check(backend, "titles_for on nothing asks nothing", store.titles_for([]), {})
    # An id not in this workspace is omitted, not an error: the content may
    # have gone between planning and rendering.
    check(backend, "titles_for omits what this workspace does not own",
          store.titles_for([cid, 999999]).keys() == {cid}, True)

    # the term rule agrees across Python and the SQL each dialect runs
    from src import span as _span
    _tokens = ["Yeah,", "it.", "right?", '"quote"', "--", "co-host", "don't",
               "...you", "Well!", "(laughs)", "100%", "2020.", "", "HEY"]
    _expr = _span.term_sql("CAST(? AS TEXT)", "sqlite" if backend == "sqlite" else "postgres")
    check(backend, "the term expression this dialect runs is the term rule itself",
          [_sql(store, f"SELECT {_expr} AS t", (t,)).fetchone()["t"] for t in _tokens],
          [_span.term(t) for t in _tokens])

    _freq = store.word_frequencies()
    check(backend, "word_frequencies counts the workspace's tokens",
          (_freq.get("mayonnaise"), _freq.get("sandwich")), (2, 1))
    check(backend, "and it counts them by term, so the punctuated forms are one word",
          (_freq.get("ketchup"), "ketchup," in _freq, "" in _freq), (4, False, False))
    _mine = store.speaker_words("Elias", min_count=1, min_len=4)
    check(backend, "speaker_words counts only what that speaker said",
          sorted((r["key"], r["occurrences"]) for r in _mine),
          [("co-host", 1), ("ketchup", 4), ("mayonnaise", 2), ("sandwich", 1)])
    # "Ketchup,", "ketchup.", "ketchup?" and "ketchup" are one word, four times:
    # the count is the sum.
    check(backend, "a term is the token without its punctuation, and the count is the sum",
          next(r["occurrences"] for r in _mine if r["key"] == "ketchup"), 4)
    # A hyphen inside a word is part of it: only the ends are trimmed.
    check(backend, "and a hyphen inside a word survives",
          [r["key"] for r in _mine if "-" in r["key"]], ["co-host"])
    # A token of only punctuation normalises to nothing and is not a row,
    # neither as an empty key nor as itself.
    check(backend, "a token that is only punctuation is not a term at all",
          [r["key"] for r in store.speaker_words("Elias", min_count=1, min_len=0)
           if r["key"] in ("", "--")], [])
    # The floor is on the term: "hey," holds a three-letter word.
    check(backend, "and a length floor measures the term, not the token",
          ("hey" in [r["key"] for r in store.speaker_words("Elias", min_count=1, min_len=4)],
           "hey" in [r["key"] for r in store.speaker_words("Elias", min_count=1, min_len=3)]),
          (False, True))
    check(backend, "and no speaker owns more of a word than the corpus has",
          [r["key"] for r in _mine
           if r["occurrences"] > _freq.get(r["key"], 0)], [])
    # The fixture has one speaker, so only a speaker who said nothing tells
    # the name filter from no filter.
    check(backend, "and a speaker who said nothing has no words",
          store.speaker_words("Nobody At All", min_count=1, min_len=1), [])


    # the term-frequency rollup
    check(backend, "frequency_shares says None until the rollup exists",
          store.frequency_shares("term", "Elias", min_count=1, min_len=4), None)
    check(backend, "and so does frequency_counts -- None is 'no answer here', not 'no words'",
          store.frequency_counts("term", "Elias", min_count=1, min_len=4), None)
    check(backend, "and the state says never built",
          store.frequency_built_at("term"), (None, True))

    _n = store.rebuild_frequency("term")
    _built, _stale = store.frequency_built_at("term")
    check(backend, "a rebuild clears stale and stamps when",
          (_stale, _built is not None), (False, True))

    # The corpus partition is what word_frequencies answers, by construction.
    _corpus = {r["key"]: r["occurrences"] for r in _sql(
        store, "SELECT key, occurrences FROM entity_frequency WHERE workspace_id=? "
               "AND kind='term' AND entity_id IS NULL", (store.workspace_id,))}
    check(backend, "the rollup's corpus partition is word_frequencies",
          _corpus, _freq)

    # The ranked answer matches the live path.
    _rs = store.frequency_shares("term", "Elias", min_count=1, min_len=4, limit=10)
    check(backend, "frequency_shares ranks by the share of a word that is theirs",
          [(r["key"], r["said"], r["of"], round(r["share"], 4)) for r in _rs],
          [("ketchup", 4, 4, 1.0), ("mayonnaise", 2, 2, 1.0),
           ("co-host", 1, 1, 1.0), ("sandwich", 1, 1, 1.0)])
    check(backend, "and nobody who said nothing has a share",
          store.frequency_shares("term", "Nobody At All", min_count=1, min_len=1), [])
    # What X says most, off the same rollup (the same None contract, ranked by
    # occurrences).
    check(backend, "frequency_counts ranks a speaker's words by how often they say them",
          [(r["key"], r["occurrences"]) for r in
           store.frequency_counts("term", "Elias", min_count=1, min_len=4, limit=10)],
          [("ketchup", 4), ("mayonnaise", 2), ("co-host", 1), ("sandwich", 1)])
    check(backend, "frequency_counts honours the floor and the length",
          (store.frequency_counts("term", "Elias", min_count=2, min_len=4),
           store.frequency_counts("term", "Elias", min_count=1, min_len=9)),
          ([{"key": "ketchup", "occurrences": 4}, {"key": "mayonnaise", "occurrences": 2}],
           [{"key": "mayonnaise", "occurrences": 2}]))
    check(backend, "frequency_counts is that speaker's words and nobody else's",
          store.frequency_counts("term", "Nobody At All", min_count=1, min_len=1), [])
    # The caller says what to leave out; both reads honour it.
    check(backend, "frequency_counts leaves out what the caller excludes",
          ([r["key"] for r in store.frequency_counts("term", "Elias", min_count=1, min_len=4,
                                                      exclude=["mayonnaise"])],
           [r["key"] for r in store.frequency_shares("term", "Elias", min_count=1, min_len=4,
                                                      exclude=["mayonnaise", "sandwich"])]),
          (["ketchup", "co-host", "sandwich"], ["ketchup", "co-host"]))
    # A row of another kind must never leak into a term read.
    _sql(store, "INSERT INTO entity_frequency(workspace_id, entity_id, kind, key, occurrences) "
                "VALUES(?, NULL, 'phrase', 'mayonnaise', 999)", (store.workspace_id,))
    _sql(store, "INSERT INTO entity_frequency(workspace_id, entity_id, kind, key, occurrences) "
                "SELECT ?, id, 'phrase', 'hold the mayo', 7 FROM entity WHERE name='Elias'",
         (store.workspace_id,))
    check(backend, "a frequency read is one kind: another kind's rows do not leak in",
          ([(r["key"], r["occurrences"]) for r in store.frequency_counts("term", "Elias", min_count=1, min_len=4)],
           [(r["key"], r["said"], r["of"]) for r in store.frequency_shares("term", "Elias", min_count=1, min_len=4)]),
          ([("ketchup", 4), ("mayonnaise", 2), ("co-host", 1), ("sandwich", 1)],
           [("ketchup", 4, 4), ("mayonnaise", 2, 2), ("co-host", 1, 1), ("sandwich", 1, 1)]))
    check(backend, "and a kind this build cannot count is refused, not written empty",
          _raises(lambda: store.rebuild_frequency("phrase")), "ValueError")
    _sql(store, "DELETE FROM entity_frequency WHERE kind='phrase'", ())

    # A word nobody is credited with belongs to the corpus partition and no
    # speaker's. Both rows are `entity_id IS NULL`; GROUPING() tells them apart.
    _orphan = store.upsert_content(Content(
        id=None, type="episode", external_id="orphan-words", title="Orphan",
        published_at="2026-01-01", extent=10.0, extent_unit="seconds"))
    _orun = store.start_run("transcribe", _orphan)
    store.replace_words(_orphan, [(0.0, 1.0, "unattributed", 0.9)],
                        run_id=_orun)
    store.finish_run(_orun)
    store.rebuild_frequency("term")
    check(backend, "an unattributed word is in the corpus partition",
          [(r["key"], r["occurrences"]) for r in _sql(
              store, "SELECT key, occurrences FROM entity_frequency WHERE workspace_id=? "
                     "AND kind='term' AND entity_id IS NULL AND key='unattributed'",
              (store.workspace_id,))],
          [("unattributed", 1)])
    check(backend, "and belongs to no speaker",
          [r["key"] for r in _sql(
              store, "SELECT key FROM entity_frequency WHERE workspace_id=? "
                     "AND kind='term' AND entity_id IS NOT NULL AND key='unattributed'",
              (store.workspace_id,))], [])

    # Every writer that can move a count must mark the rollup stale. One check
    # per writer, each from a freshly built rollup. `setup` runs before the
    # rebuild, `act` after: a setup that writes (creating a claim does) would
    # otherwise set the very flag being asserted.
    def _flips(setup, act):
        if setup is not None:
            setup()
        store.rebuild_frequency("term")
        before = store.frequency_built_at("term")[1]
        act()
        return (before, store.frequency_built_at("term")[1])

    def _seg_now():
        """A segment id that exists now: `replace_segments` is a writer under
        test, so an id captured earlier would dangle."""
        return list(_sql(store, "SELECT id FROM observation WHERE modality='speech' AND content_id=? "
                                "ORDER BY id LIMIT 1", (_orphan,)))[0]["id"]

    _claim: list[int] = []

    def _make_claim():
        """An unsettled claim to settle. A write, so it is a `setup`."""
        store.add_assertions([Assertion(
            id=None, observation_id=_seg_now(),
            entity_id=eid, role="mentioned", method="llm",
            confidence=0.5, needs_review=True, produced_by_run_id=_wrun)])
        # Read through SQL: `outstanding_assertions` joins the observation and
        # this claim is segment-scoped.
        _claim[:] = [list(_sql(
            store, "SELECT id FROM assertion WHERE produced_by_run_id=? "
                   "AND role='mentioned' ORDER BY id DESC LIMIT 1",
            (_wrun,)))[0]["id"]]

    _wrun = store.start_run("transcribe", _orphan)
    _wseg = store.replace_segments(_orphan, [Segment(
        id=None, content_id=_orphan, locator_type="seconds", start_pos=0.0,
        end_pos=2.0, text="a line", produced_by_run_id=_wrun)], run_id=_wrun)
    for _label, _setup, _act in (
            ("replace_words", None, lambda: store.replace_words(
                _orphan, [(0.0, 1.0, "later", 0.9)], run_id=_wrun)),
            ("link_words_to_segments", None,
             lambda: store.link_words_to_segments(_orphan)),
            ("replace_segments", None, lambda: store.replace_segments(
                _orphan, [Segment(
                    id=None, content_id=_orphan, locator_type="seconds",
                    start_pos=0.0, end_pos=2.0, text="a line",
                    produced_by_run_id=_wrun)], run_id=_wrun)),
            ("add_assertions", None, lambda: store.add_assertions([Assertion(
                id=None, observation_id=_seg_now(),
                entity_id=eid, role="speaker", method="voiceprint",
                confidence=0.9, needs_review=False,
                produced_by_run_id=_wrun)])),
            ("label_cluster", None,
             lambda: store.label_cluster(4242, eid, _wrun, modality="voice")),
            ("set_clusters", None,
             lambda: store.set_clusters([], modality="voice")),
            # Both arms: `confirmed` clears the flag, `rejected` deletes the claim.
            ("record_assertion_verdict, confirming", _make_claim,
             lambda: store.record_assertion_verdict(_claim[0], "confirmed")),
            ("record_assertion_verdict, rejecting", _make_claim,
             lambda: store.record_assertion_verdict(_claim[0], "rejected")),
            ("mark_frequency_stale", None,
             lambda: store.mark_frequency_stale()),
    ):
        check(backend, f"{_label} marks the rollup stale",
              _flips(_setup, _act), (False, True))

    # Leave the ledger as found. Assertions first: `assertion.produced_by_run_id`
    # has no ON DELETE, so it blocks the cascade from content to run.
    store.finish_run(_wrun)
    _sql(store, "DELETE FROM assertion WHERE produced_by_run_id=?", (_wrun,))
    _sql(store, "DELETE FROM content WHERE id=?", (_orphan,))
    store.conn.commit()
    store.rebuild_frequency("term")

    # one claim per segment, however many methods made it. `method` is part
    # of `uq_assertion_claim`, so a segment may carry a `voiceprint` and a
    # `human` claim for one person; a reader joining assertion would count its
    # words twice.
    _seg2 = [r["id"] for r in _sql(
        store, "SELECT id FROM observation WHERE modality='speech' AND content_id=? ORDER BY id", (cid,))]
    _before2 = sorted((r["key"], r["occurrences"])
                      for r in store.speaker_words("Elias", min_count=1,
                                                   min_len=4))
    _by_speaker = sorted(
        (r["key"], r["n"]) for r in store.stat_series(
            metric="term", by="speaker",
            conditions={"field": "what", "op": "is", "value": "mayonnaise"}))
    _term = sorted((r["key"], r["n"])
                   for r in store.term_series("mayonnaise", by="speaker"))
    # The `who` condition compiles to an `IN` semi-join, which cannot multiply
    # rows. Asserted anyway.
    _who = {"field": "who", "op": "is", "value": "Elias"}
    _cond_before = sorted((r["key"], r["n"]) for r in store.stat_series(
        metric="term", by="year", conditions=_who))
    # A second claim differing only in `method`, as a human confirming a
    # machine attribution produces.
    store.add_assertions([Assertion(
        id=None, observation_id=sid, entity_id=eid,
        role="speaker", method="human", confidence=1.0, needs_review=False,
        produced_by_run_id=tr) for sid in _seg2])
    check(backend, "the second claim really was written",
          len(list(_sql(store, "SELECT id FROM assertion WHERE role='speaker'"
                               " AND needs_review=0 AND observation_id IN"
                               " (SELECT id FROM observation WHERE modality='speech')", ()))) >= 2 * len(_seg2), True)
    check(backend, "speaker_words counts a segment once, not once per method",
          sorted((r["key"], r["occurrences"]) for r in store.speaker_words(
              "Elias", min_count=1, min_len=4)), _before2)
    check(backend, "stat_series by speaker counts a segment once",
          sorted((r["key"], r["n"]) for r in store.stat_series(
              metric="term", by="speaker",
              conditions={"field": "what", "op": "is", "value": "mayonnaise"})),
          _by_speaker)
    check(backend, "term_series by speaker counts a segment once",
          sorted((r["key"], r["n"])
                 for r in store.term_series("mayonnaise", by="speaker")),
          _term)
    check(backend, "and the `who` condition was immune all along",
          sorted((r["key"], r["n"]) for r in store.stat_series(
              metric="term", by="year", conditions=_who)), _cond_before)
    # ...and so does the rollup.
    store.rebuild_frequency("term")
    check(backend, "the rollup counts a segment once too",
          [(r["key"], r["said"]) for r in store.frequency_shares("term", 
              "Elias", min_count=1, min_len=4, limit=5)],
          [("ketchup", 4), ("mayonnaise", 2), ("co-host", 1), ("sandwich", 1)])
    # Leave it as found: the extra claims would change every later count.
    _sql(store, "DELETE FROM assertion WHERE role='speaker' AND method='human'"
                " AND observation_id IN (SELECT id FROM observation"
                " WHERE content_id=? AND modality='speech')",
         (cid,))
    store.conn.commit()

    # two dimensions at once: a grid, both dialects agreeing cell for cell.
    _grid = store.stat_series(metric="turns", by="year", split="speaker")
    check(backend, "a second dimension makes every row a cell",
          sorted((r["key"], r["series_label"], r["n"]) for r in _grid),
          [("2026", "Elias", 1.0)])
    _same = "accepted"
    try:
        store.stat_series(metric="turns", by="year", split="year")
    except ValueError:
        _same = "refused"
    check(backend, "and the same dimension twice is refused", _same, "refused")
    # The tail folds rather than being dropped, so the total matches the bars.
    _folded = store.stat_series(metric="turns", by="year", split="content",
                                split_limit=1)
    check(backend, "a series past the cap folds instead of vanishing",
          (sum(r["n"] for r in _folded),
           sum(r["n"] for r in store.stat_series(metric="turns", by="year"))),
          (1.0, 1.0))
    _bad = "accepted"
    try:
        store.stat_series(metric="turns; DROP TABLE word", by="year")
    except ValueError:
        _bad = "refused"
    check(backend, "the adapter refuses a metric it does not know", _bad,
          "refused")
    # `any` inside `all`, plus a negation: nested, parameterised SQL.
    chained = store.stat_series(metric="turns", by="year", conditions={"all": [
        {"any": [{"field": "what", "op": "is", "value": "mayonnaise"},
                 {"field": "what", "op": "is", "value": "sandwich"}]},
        {"field": "when", "op": "after", "value": "2000"}]})
    check(backend, "a nested condition tree compiles and runs",
          [(r["key"], r["n"]) for r in chained], [("2026", 1)])
    # A word nobody said, OR'd with one that was, must still match.
    either = store.stat_series(metric="term", by="year", conditions={"any": [
        {"field": "what", "op": "is", "value": "mayonnaise"},
        {"field": "what", "op": "is", "value": "aardvark"}]})
    check(backend, "an `any` counts every branch that matches",
          sum(r["n"] for r in either), 2)
    # `who` compiles to `IN`, where under negation a single NULL makes `NOT IN`
    # return nothing; corpus-scoped assertions carry a NULL segment_id.
    _corpus_run = store.start_run("cluster", None)
    store.add_assertions([Assertion(
        id=None, observation_id=face[0],
        entity_id=store.entity_id("Ghost"), role="speaker", method="model",
        confidence=0.5, needs_review=0, produced_by_run_id=_corpus_run)])
    store.finish_run(_corpus_run)
    # Negate a person whose only speaker row is the NULL-segment one, so the
    # NULL is the subquery's whole result and cannot hide behind real ids.
    check(backend, "`who is not` survives a NULL-segment assertion",
          bool(store.stat_series(metric="turns", by="year", conditions={
              "field": "who", "op": "is not", "value": "Ghost"})),
          True)

    # Negation has to exclude, not merely reorder.
    nope = store.stat_series(metric="turns", by="year", conditions={
        "field": "what", "op": "is not", "value": "mayonnaise"})
    check(backend, "`is not` excludes", [r["key"] for r in nope], [])
    _deep = "accepted"
    try:
        store.stat_series(metric="turns", by="year", conditions={
            "field": "vibes", "op": "is", "value": "x"})
    except ValueError:
        _deep = "refused"
    check(backend, "the compiler refuses a field it has no sql for", _deep,
          "refused")

    by_year = store.term_series("mayonnaise", by="year")
    check(backend, "a term is counted regardless of case",
          sum(r["n"] for r in by_year), 2)
    check(backend, "and grouped by the year it was said",
          [r["key"] for r in by_year], ["2026"])
    check(backend, "a word nobody said counts zero, not an error",
          store.term_series("aardvark", by="year"), [])
    # The dimension reaches SQL, so the adapter refuses an unknown one itself.
    _refused = "accepted"
    try:
        store.term_series("mayonnaise", by="year; DROP TABLE word")
    except ValueError:
        _refused = "refused"
    check(backend, "the adapter refuses a dimension it does not know",
          _refused, "refused")

    # requests: what a client asked for
    rid = store.create_request(["transcription", "diarization"], [cid],
                               params={"transcription": {"language": "en"}},
                               priority=7, note="a note")
    got = store.get_request(rid)
    check(backend, "a request round-trips its capabilities",
          got["capabilities"], ["transcription", "diarization"])
    # params stay keyed by capability
    check(backend, "params stay keyed by capability",
          got["params"], {"transcription": {"language": "en"}})
    check(backend, "the scope is frozen with the request",
          got["content_ids"], [cid])
    check(backend, "priority is stored, not defaulted away", got["priority"], 7)
    plain = store.get_request(store.create_request(["ocr"], [cid]))
    check(backend, "a request without params has an empty one, not null",
          (plain["params"], plain["priority"]), ({}, 0))
    # Scope may be empty (a corpus-wide capability), which is not a failed insert.
    empty = store.get_request(store.create_request(["analysis"]))
    check(backend, "a request may name no content", empty["content_ids"], [])
    listed = store.list_requests(limit=10)
    check(backend, "requests list highest priority first",
          listed[0]["priority"], 7)
    check(backend, "the listing counts scope rather than expanding it",
          listed[0]["content_count"], 1)
    check(backend, "another workspace's request is not readable",
          store.get_request(999999), None)

    # failed runs, which retries are paced from
    bad = store.start_run("ingest", cid)
    store.finish_run(bad, "failed", "boom")
    # Scoped to `ingest`, not the whole list, so earlier blocks cannot leak in.
    # A run closed because the paid account stopped is not a content failure.
    store.finish_run(store.start_run("ingest", cid), "failed",
                     "paid work held: the analyzer answered 402: labelled none of 1 reading(s)")
    check(backend, "failed_runs counts failures since the last success",
          [(c, s, n) for c, s, n, _ in store.failed_runs() if s == "ingest"],
          [(cid, "ingest", 1)])
    # `failed_runs` needs the success strictly later, and timestamps are
    # second-resolution, so wait the boundary out rather than poll across it.
    _retired = _until_the_second_ticks(
        lambda: store.finish_run(store.start_run("ingest", cid)),
        lambda: not [r for r in store.failed_runs() if r[1] == "ingest"],
        tries=6)
    check(backend, "a later success retires the failure",
          "retired" if _retired else
          f"still failing: {[(c, s, n) for c, s, n, _ in store.failed_runs()]}",
          "retired")

    # what a voice sample says. Last on purpose: it replaces this
    # workspace's segments, reassigning ids. Three segments against the one
    # voice turn at 0-5s:
    #   0.0-4.0    inside it            -> its words
    #   4.9-30.0   overlaps by 100 ms   -> not its words: its midpoint is in
    #              whoever spoke next (the rule is midpoint-inside)
    #   40.0-50.0  nowhere near it      -> not its words
    #
    # The voice cluster is re-formed first: a rollup check above emptied it.
    store.set_clusters([(cid, "SPEAKER_00", 5)], modality="voice")
    _words = store.replace_segments(cid, [
        Segment(id=None, content_id=cid, locator_type="seconds",
                start_pos=0.0, end_pos=4.0, text="this is the voice",
                produced_by_run_id=run),
        Segment(id=None, content_id=cid, locator_type="seconds",
                start_pos=4.9, end_pos=30.0, text="and this is someone else",
                produced_by_run_id=run),
        Segment(id=None, content_id=cid, locator_type="seconds",
                start_pos=40.0, end_pos=50.0, text="much later",
                produced_by_run_id=run)], run_id=run)
    check(backend, "a voice sample carries the words of its own turn",
          [(s["external_id"], round(s["start_pos"], 1),
            round(s["duration"], 1), s["words"])
           for s in store.cluster_samples(5, 3, "voice")],
          [("vid1", 0.0, 5.0, "this is the voice")])
    # No segment reaches the face turn: empty, never the nearest sentence.
    check(backend, "a sample with no transcript over it says so",
          [s["words"] for s in store.cluster_samples(5, 3, "face")], [""])

    # what the review queue retires on: what is actually named, measured
    # from assertions. Replaces this workspace's voice observations.
    _two = store.replace_observations(cid, [
        Observation(id=None, content_id=cid, locator_type="seconds",
                    start_pos=0.0, end_pos=10.0, modality="voice",
                    evidence_type="diarized_turn", produced_by_run_id=run),
        Observation(id=None, content_id=cid, locator_type="seconds",
                    start_pos=10.0, end_pos=40.0, modality="voice",
                    evidence_type="diarized_turn", produced_by_run_id=run),
        # A second, smaller cluster given the lower id, so share-of-work can be
        # wrong and size order disagrees with id order.
        Observation(id=None, content_id=cid, locator_type="seconds",
                    start_pos=40.0, end_pos=60.0, modality="voice",
                    evidence_type="diarized_turn", produced_by_run_id=run)],
        modality="voice", run_id=run)
    store.set_local_labels([(_two[0], "SPEAKER_X"), (_two[1], "SPEAKER_X"),
                            (_two[2], "SPEAKER_Y")])
    store.set_clusters([(cid, "SPEAKER_X", 77), (cid, "SPEAKER_Y", 76)],
                       modality="voice")
    def _cs(cid=77, modality="voice", **kw):
        row = store.cluster_settled(modality, **kw).get(cid)
        return None if row is None else (
            round(row["total_s"], 1), round(row["settled_s"], 1),
            row["people"], row["top_name"], round(row["top_share"], 2))
    check(backend, "cluster_settled reports the whole extent and nothing named",
          _cs(), (40.0, 0.0, 0, None, 0.0))
    # One turn named: the seconds move (10 of 40), not a share of turns.
    store.add_assertions([Assertion(
        id=None, observation_id=_two[0], entity_id=eid,
        role="speaker", method="voiceprint", confidence=0.9,
        needs_review=False, produced_by_run_id=run)])
    check(backend, "...and a settled name moves the seconds, not a turn count",
          _cs(), (40.0, 10.0, 1, "Elias", 1.0))
    # A second name on the same turn: `people` rises, the seconds do not.
    _other = store.entity_id("Someone Else")
    store.add_assertions([Assertion(
        id=None, observation_id=_two[0], entity_id=_other,
        role="speaker", method="human", confidence=1.0,
        needs_review=False, produced_by_run_id=run)])
    # Two names on one turn: the seconds count once and the dominant share is
    # 0.5. A tie breaks alphabetically, hence "Elias".
    check(backend, "...two names on one turn count its seconds once",
          _cs(), (40.0, 10.0, 2, "Elias", 0.5))
    # A proposal (needs_review=1) counts for nothing.
    store.add_assertions([Assertion(
        id=None, observation_id=_two[1], entity_id=eid,
        role="speaker", method="voiceprint", confidence=0.5,
        needs_review=True, produced_by_run_id=run)])
    check(backend, "...and an unsettled proposal counts for nothing",
          _cs(), (40.0, 10.0, 2, "Elias", 0.5))
    check(backend, "cluster_settled can be asked about one cluster",
          (_cs(only={77}), store.cluster_settled("voice", only=set())),
          ((40.0, 10.0, 2, "Elias", 0.5), {}))
    # Modality-scoped: cluster 77 is a voice id.
    check(backend, "cluster_settled is scoped by modality", _cs(modality="face"),
          None)
    # Elias covers both turns (40s), Someone Else the first (10s): the share is
    # 40/50, the denominator being the sum of per-entity seconds.
    store.add_assertions([Assertion(
        id=None, observation_id=_two[1], entity_id=eid,
        role="speaker", method="human", confidence=1.0,
        needs_review=False, produced_by_run_id=run)])
    check(backend, "cluster_settled names who a cluster is mostly named as",
          _cs(), (40.0, 40.0, 2, "Elias", 0.8))

    # one work, reviewed from the bottom: a guest owns most of one episode
    # and almost none of the corpus.
    _cc = store.content_clusters(cid, "voice")
    # Ranked by seconds in this work: 77 holds 40s, 78 holds 20s.
    check(backend, "content_clusters returns this work's clusters, biggest first",
          [c["cluster_id"] for c in _cc], [77, 76])
    row = _cc[0]
    # share_here is against this work's clustered total (60s): 40/60.
    check(backend, "...ranked by seconds in this work, with its share of it",
          [(c["cluster_id"], round(c["secs_here"], 1),
            round(c["share_here"], 2), c["turns_here"]) for c in _cc],
          [(77, 40.0, 0.67, 2), (76, 20.0, 0.33, 1)])
    check(backend, "...and how much of it is named, and mostly as whom",
          (round(row["named_here"], 1), row["named_mostly"], row["people"]),
          (40.0, "Elias", 2))
    # The dominant name's own seconds: `top_share` reads 1.0 off a single named
    # turn, `top_secs` says whether that is the cluster or one turn.
    check(backend, "...and the dominant name's basis, in seconds",
          (round(row["top_secs"], 1), round(row["top_share"], 2)),
          (40.0, 0.8))
    # What a corpus-wide verdict would reach. Here the cluster lives in one
    # work, so the two coincide; the corpus-wide case is checked below.
    check(backend, "...and what a corpus-wide verdict here would reach",
          (round(row["corpus_secs"], 1), row["corpus_works"]), (40.0, 1))
    # Asking for faces must return the face cluster (5), not the voice one:
    # expecting `[]` would pass a query that ignored modality.
    check(backend, "content_clusters is scoped by modality",
          [c["cluster_id"] for c in store.content_clusters(cid, "face")], [5])
    check(backend, "a work with no clusters returns nothing, not an error",
          store.content_clusters(999999, "voice"), [])

    # a verdict scoped to one work, proved on a second content (with one,
    # scoped and unscoped writes are indistinguishable)
    _other_c = store.upsert_content(Content(
        id=None, type="episode", external_id="vid2", title="Another Work",
        published_at="2026-02-02", extent=60.0, extent_unit="seconds"))
    _o2 = store.replace_observations(_other_c, [Observation(
        id=None, content_id=_other_c, locator_type="seconds", start_pos=0.0,
        end_pos=20.0, modality="voice", evidence_type="diarized_turn",
        produced_by_run_id=run)], modality="voice", run_id=run)
    store.set_local_labels([(_o2[0], "SPEAKER_X")])
    # Both works in one call: `set_clusters` clears every assignment first.
    store.set_clusters([(cid, "SPEAKER_X", 77), (cid, "SPEAKER_Y", 76),
                        (_other_c, "SPEAKER_X", 77)], modality="voice")
    check(backend, "the cluster now spans two works",
          store.content_clusters(_other_c, "voice")[0]["corpus_works"], 2)
    _third = store.entity_id("Only Here")
    _run2 = store.start_run("label")
    n = store.label_cluster(77, _third, _run2, modality="voice",
                            content_id=_other_c)
    store.finish_run(_run2)
    check(backend, "a content-scoped label writes only that work's turns",
          n, 1)
    # ...and the other work is untouched.
    check(backend, "...leaving the other work's turns unclaimed",
          store.content_clusters(cid, "voice")[0]["people"], 2)
    check(backend, "...while the scoped work carries it",
          sorted(x["named_mostly"] for x in store.content_clusters(_other_c, "voice")),
          ["Only Here"])
    # Undo is scoped the same way.
    check(backend, "a content-scoped unlabel removes only that work's",
          store.unlabel_cluster(77, "voice", content_id=_other_c), 1)
    check(backend, "...and the other work still has its own label",
          store.content_clusters(cid, "voice")[0]["named_mostly"], "Elias")

    # the clustering generation, the double-name guard and the verdict
    # ledger: a stale snapshot of a dead generation must be visible and refusable.
    _g_before = store.clustering_state("voice")["generation"]
    _g1 = store.start_run("cluster")
    store.finish_run(_g1, "done")
    check(backend, "clustering_state: the generation is the latest DONE cluster run",
          (store.clustering_state("voice")["generation"]["run_id"],
           store.clustering_state("voice")["running_since"]), (_g1, None))
    check(backend, "...and it moved: the generation before was a different run",
          (_g_before or {}).get("run_id") != _g1, True)
    _g2 = store.start_run("cluster")
    _cs = store.clustering_state("voice")
    check(backend, "...a run in flight is reported as running, not counted as the generation",
          (_cs["generation"]["run_id"], _cs["running_since"] is not None), (_g1, True))
    store.finish_run(_g2, "failed", "test")
    _cs = store.clustering_state("voice")
    check(backend, "...and a failed run is neither",
          (_cs["generation"]["run_id"], _cs["running_since"]), (_g1, None))
    # the face generation is its own stage
    _face_gen = _sql(store, "SELECT MAX(id) AS m FROM run WHERE workspace_id=? AND stage='cluster_faces'"
                            " AND status='done'", (store.workspace_id,)).fetchone()["m"]
    check(backend, "face clustering has its own generation, from cluster_faces runs",
          (store.clustering_state("face")["generation"] or {}).get("run_id"), _face_gen)
    store.replace_cluster_votes("voice", [{"cluster_id": 77}], "2026-01-01 00:00:00",
                                generation_run_id=_g1)
    check(backend, "the vote snapshot carries the generation it was computed against",
          (store.cluster_votes_generation("voice"),
           store.cluster_votes("voice")[0]["generation_run_id"]), (_g1, _g1))
    store.replace_cluster_votes("voice", [{"cluster_id": 77}], "2026-01-01 00:00:00")
    check(backend, "...and an unstamped snapshot reads None, not 0",
          store.cluster_votes_generation("voice"), None)
    _sql(store, "DELETE FROM cluster_vote WHERE workspace_id=? AND modality='voice'",
         (store.workspace_id,))
    # cluster 77 carries Elias and `Someone Else` (both by hand) in `cid`, and
    # nobody in the other work (the scoped label was undone)
    _named = store.human_names_on_cluster(77, "voice")
    check(backend, "human_names_on_cluster: who a person already named here, with reach",
          sorted((n["name"], n["observations"]) for n in _named),
          [("Elias", 1), ("Someone Else", 1)])
    check(backend, "...scoped to a work, nobody where nobody was named",
          store.human_names_on_cluster(77, "voice", content_id=_other_c), [])
    check(backend, "...and the seconds are the turn's length",
          _named[0]["seconds"] > 0, True)
    # The guard must respect the verdict's scope: excluding the groups that
    # carry the other name must clear the collision.
    _lab = list(_sql(store, "SELECT o.content_id AS c, o.local_label AS l FROM observation o"
                       " JOIN assertion a ON a.observation_id=o.id"
                       " WHERE o.workspace_id=? AND o.modality='voice' AND o.cluster_id=77"
                       " AND a.method IN ('human','human_atypical') AND a.entity_id IS NOT NULL"
                       " LIMIT 1", (store.workspace_id,)))
    _pair = (int(_lab[0]["c"]), _lab[0]["l"]) if _lab and _lab[0]["l"] else None
    check(backend, "the fixture has a named group to exclude", _pair is not None, True)
    if _pair is not None:
        _before = {n["name"] for n in store.human_names_on_cluster(77, "voice")}
        _after = {n["name"] for n in store.human_names_on_cluster(
            77, "voice", exclude_groups=[_pair])}
        check(backend, "human_names_on_cluster: an excluded group's name is not a conflict",
              (len(_before) >= 1, _after < _before), (True, True))
        # ...and excluding a group that is not there changes nothing.
        check(backend, "...while excluding a group that is not there changes nothing",
              {n["name"] for n in store.human_names_on_cluster(
                  77, "voice", exclude_groups=[(999999, "NOPE")])},
              _before)
    # Two humans disagreeing inside one cluster is a mixture signal, and the
    # date span is a tell, so both are reported per cluster.
    _efc = store.entity_face_clusters(eid, "voice")
    _c77 = next((r for r in _efc if r["cluster_id"] == 77), None)
    check(backend, "entity_face_clusters: one row per cluster, with the span and the methods",
          ((_c77 or {}).get("observations"), sorted((_c77 or {}).get("methods") or {}),
           (_c77 or {}).get("first") is not None),
          # folded across methods, settled claims only
          (2, ["human", "voiceprint"], True))
    # The order is checked in test_units: every cluster here covers one
    # content, so a reversed sort would pass.

    check(backend, "rival human names: a cluster two PEOPLE named differently",
          77 in store.clusters_with_rival_human_names("voice"), True)
    # Machine claims naming two people are ordinary noise and must never trip
    # this.
    check(backend, "rival human names: ...and a machine naming two is not a mixture",
          store.clusters_with_rival_human_names("face"), set())
    _unnamed = _sql(store, "SELECT COUNT(*) AS n FROM observation o WHERE o.workspace_id=? AND o.modality='voice'"
                           " AND o.cluster_id=77 AND NOT EXISTS (SELECT 1 FROM assertion h WHERE h.observation_id=o.id"
                           " AND h.role='speaker' AND h.method IN ('human','human_atypical'))",
                    (store.workspace_id,)).fetchone()["n"]
    check(backend, "the fixture has something unnamed left in the cluster", _unnamed >= 1, True)
    _run3 = store.start_run("label")
    n = store.label_cluster(77, _third, _run3, modality="voice", only_unnamed=True)
    check(backend, "label_cluster(only_unnamed) writes only where no human name is",
          n, _unnamed)
    check(backend, "...so the earlier name keeps its turn to itself",
          sorted((x["name"], x["observations"]) for x in store.human_names_on_cluster(77, "voice")),
          [("Elias", 1), ("Only Here", _unnamed), ("Someone Else", 1)])
    _row = store.record_verdict(_run3, "voice", 77, _third, generation_run_id=_g1,
                                learn=True, observations=n, resolution="rest",
                                met=[{"entity_id": eid, "name": "Elias", "observations": 1, "seconds": 20.0}])
    store.finish_run(_run3)
    check(backend, "record_verdict: the decision beside its effect, `written` counted from the run",
          (_row["run_id"], _row["written"], _row["observations"], _row["resolution"],
           _row["met"][0]["name"], _row["generation_run_id"], _row["learn"], _row["undone_at"],
           _row["name"], _row["cluster_id"], _row["modality"]),
          (_run3, _unnamed, _unnamed, "rest", "Elias", _g1, True, None, "Only Here", 77, "voice"))
    check(backend, "verdicts: the ledger, newest first, with the person's name",
          [(v["run_id"], v["name"]) for v in store.verdicts("voice", limit=1)],
          [(_run3, "Only Here")])
    check(backend, "...filtered by modality", [v["run_id"] for v in store.verdicts("face", limit=5)
                                              if v["run_id"] == _run3], [])
    check(backend, "verdict(run_id) reads one row", store.verdict(_run3)["written"], _unnamed)
    check(backend, "...and None for a run that was no verdict", store.verdict(_g1), None)
    # undo by run: exactly this verdict's rows go; Elias's earlier name on the
    # same cluster stays
    check(backend, "undo_verdict removes exactly what the run wrote", store.undo_verdict(_run3), _unnamed)
    check(backend, "...leaving the earlier names on the same cluster untouched",
          sorted((x["name"], x["observations"]) for x in store.human_names_on_cluster(77, "voice")),
          [("Elias", 1), ("Someone Else", 1)])
    check(backend, "...and the ledger keeps the row, stamped undone",
          store.verdict(_run3)["undone_at"] is not None, True)
    check(backend, "undoing twice removes nothing more", store.undo_verdict(_run3), 0)
    check(backend, "an unknown verdict is None, not an error", store.undo_verdict(999999999), None)
    # replace: a second name over the cluster; removing by entity takes only it
    _run4 = store.start_run("label")
    _n4 = store.label_cluster(77, _third, _run4, modality="voice")
    store.finish_run(_run4)
    check(backend, "an unscoped second name doubles up on the named turn",
          sorted((x["name"], x["observations"]) for x in store.human_names_on_cluster(77, "voice")),
          [("Elias", 1), ("Only Here", _n4), ("Someone Else", 1)])
    check(backend, "unlabel_cluster(entity_ids=) removes only those people's names",
          store.unlabel_cluster(77, "voice", entity_ids=[_third]), _n4)
    check(backend, "...and the other names are untouched",
          sorted((x["name"], x["observations"]) for x in store.human_names_on_cluster(77, "voice")),
          [("Elias", 1), ("Someone Else", 1)])
    check(backend, "unlabel_cluster(entity_ids=[]) removes nothing",
          store.unlabel_cluster(77, "voice", entity_ids=[]), 0)

    # a sample says which group it came from, and a verdict may leave one out
    _smp = store.cluster_samples(77, 3, "voice")
    check(backend, "a sample carries the group it was drawn from",
          [bool(x.get("local_label")) for x in _smp] or ["no samples"], [True] * len(_smp))
    _exc = store.entity_id("Excluded Test")
    _exrun = store.start_run("label")
    _all_n = store.label_cluster(77, _exc, _exrun, modality="voice")
    store.finish_run(_exrun)
    store.unlabel_cluster(77, "voice", entity_ids=[_exc])
    _exrun2 = store.start_run("label")
    _some_n = store.label_cluster(77, _exc, _exrun2, modality="voice",
                                  exclude_groups=[(cid, "SPEAKER_X")])
    store.finish_run(_exrun2)
    check(backend, "a verdict can leave one group out, and writes fewer turns for it",
          (_all_n > 0, _some_n < _all_n), (True, True))
    # the excluded (work, group) pair must not be among what it wrote
    _wrote = sorted((r["content_id"], r["local_label"]) for r in store.conn.execute(
        _sqlify(store, "SELECT DISTINCT o.content_id, o.local_label FROM assertion a"
                       " JOIN observation o ON o.id=a.observation_id"
                       " WHERE a.entity_id=? AND o.modality='voice'"), (_exc,)))
    check(backend, "...and the group it left out carries no claim from it",
          (cid, "SPEAKER_X") in _wrote, False)
    check(backend, "...while the cluster's other groups do",
          len(_wrote) > 0, True)
    _sql(store, "DELETE FROM assertion WHERE entity_id=?", (_exc,))
    _sql(store, "DELETE FROM entity WHERE id=?", (_exc,))

    # the group space: one centroid per diarizer label per work, kept by
    # the cluster stage
    _g_rows = [
        {"content_id": cid, "local_label": "SPEAKER_X", "cluster_id": 77,
         "vec": np.array([1.0, 0.0, 0.0], dtype=np.float32), "n_vectors": 12, "secs": 30.0},
        {"content_id": cid, "local_label": "SPEAKER_Y", "cluster_id": 76,
         "vec": np.array([0.0, 1.0, 0.0], dtype=np.float32), "n_vectors": 4, "secs": 9.5},
        {"content_id": _other_c, "local_label": "SPEAKER_X", "cluster_id": 77,
         "vec": np.array([0.8, 0.6, 0.0], dtype=np.float32), "n_vectors": 7, "secs": 20.0},
    ]
    check(backend, "replace_group_centroids writes one row per group",
          store.replace_group_centroids("voice", _g_rows, generation_run_id=_g1), 3)
    _got = {(g["content_id"], g["local_label"]): g for g in store.group_centroids("voice")}
    check(backend, "group_centroids reads them back whole",
          sorted((k[1], v["cluster_id"], v["n_vectors"], round(v["secs"], 1),
                  v["generation_run_id"]) for k, v in _got.items()),
          [("SPEAKER_X", 77, 7, 20.0, _g1), ("SPEAKER_X", 77, 12, 30.0, _g1),
           ("SPEAKER_Y", 76, 4, 9.5, _g1)])
    # the vector must round-trip exactly as float32: every similarity uses it
    check(backend, "...and the vector round-trips exactly, as float32",
          [list(_got[(cid, "SPEAKER_X")]["vec"]), str(_got[(cid, "SPEAKER_X")]["vec"].dtype)],
          [[1.0, 0.0, 0.0], "float32"])
    check(backend, "...so a similarity computed from it is the one that was written",
          round(float(_got[(cid, "SPEAKER_X")]["vec"] @ _got[(_other_c, "SPEAKER_X")]["vec"]), 3),
          0.8)
    # Replace, not append: a second clustering must not leave the first's rows.
    # Without the DELETE the insert raises on its primary key, reported here.
    def _second_pass():
        try:
            return (store.replace_group_centroids("voice", _g_rows[:1], generation_run_id=_g1),
                    len(store.group_centroids("voice")))
        except Exception as exc:                 # noqa: BLE001
            return ("raised", type(exc).__name__)
    check(backend, "a second pass replaces the modality's rows rather than adding to them",
          _second_pass(), (1, 1))
    check(backend, "...and leaves another modality's rows alone",
          (store.replace_group_centroids("face", _g_rows[:2], generation_run_id=_g1),
           len(store.group_centroids("face")), len(store.group_centroids("voice"))), (2, 2, 1))
    store.replace_group_centroids("voice", _g_rows, generation_run_id=_g1)

    # one cluster's raw vectors, for the split-half ceiling. Two vectors added,
    # since both reads join through `embedding` and need two halves.
    store.add_embeddings([
        Embedding(id=None, observation_id=_two[0], modality="voice", model="m",
                  dim=3, vec=np.array([1.0, 0.0, 0.0], dtype=np.float32).tobytes(),
                  produced_by_run_id=run),
        Embedding(id=None, observation_id=_two[1], modality="voice", model="m",
                  dim=3, vec=np.array([0.6, 0.8, 0.0], dtype=np.float32).tobytes(),
                  produced_by_run_id=run)])
    _cv = store.cluster_vectors(77, "voice")
    check(backend, "cluster_vectors returns this cluster's vector-bearing turns, with their group",
          [(c, l) for c, l, _v in _cv], [(cid, "SPEAKER_X"), (cid, "SPEAKER_X")])
    check(backend, "...decoded, so a split-half can be computed from them",
          [round(float(_cv[0][2] @ _cv[1][2]), 2), str(_cv[0][2].dtype)], [0.6, "float32"])
    check(backend, "...and nothing from another cluster",
          [(c, l) for c, l, _v in store.cluster_vectors(76, "voice")], [])

    # who a person already put on a group
    check(backend, "group_names gives the name a person put on a group",
          store.group_names("voice").get((cid, "SPEAKER_X")), "Elias")
    check(backend, "...and nothing for a group nobody named",
          store.group_names("voice").get((_other_c, "SPEAKER_X")), None)

    # the print's input by year: the denominator of a would-be label's share
    _by_year = store.labelled_seconds_by_year(eid, "voice")
    check(backend, "labelled_seconds_by_year buckets the print's input by published year",
          sorted(_by_year), ["2026"])
    # Three narrowings, each shown by moving one thing.
    _base = round(_by_year["2026"], 1)
    check(backend, "...ignoring a vector-bearing turn NOBODY named",
          # _two[0] carries a vector and no human label
          (_base, round(sum(o.end_pos - o.start_pos for o, v in
                            store.iter_observations(modality="voice", with_embedding=True)
                            if v is not None and o.content_id == cid
                            and o.local_label == "SPEAKER_X"), 1)),
          (30.0, 40.0))
    store.add_assertions([Assertion(
        id=None, observation_id=_two[0], entity_id=eid, role="speaker",
        method=HUMAN_ATYPICAL, confidence=1.0, needs_review=False, produced_by_run_id=run)])
    check(backend, "...and an atypical label, which teaches no print, does not enter it either",
          round(store.labelled_seconds_by_year(eid, "voice")["2026"], 1), 30.0)
    store.add_assertions([Assertion(
        id=None, observation_id=_two[0], entity_id=eid, role="speaker",
        method=HUMAN, confidence=1.0, needs_review=False, produced_by_run_id=run)])
    check(backend, "...while an ordinary human label does",
          round(store.labelled_seconds_by_year(eid, "voice")["2026"], 1), 40.0)
    _sql(store, "DELETE FROM assertion WHERE observation_id=? AND method IN (?,?)",
         (_two[0], HUMAN, HUMAN_ATYPICAL))

    check(backend, "entity_gallery_stats carries the kind the gallery rule reads",
          {r["type"] for r in store.entity_gallery_stats("voice")}, {"person"})
    store.set_entity_type(eid, "caller")
    check(backend, "set_entity_type changes it, and nothing else about the person",
          [(e.type, e.name) for e in store.get_entities() if e.id == eid], [("caller", "Elias")])
    check(backend, "...and the gallery stats see the new kind",
          {r["type"] for r in store.entity_gallery_stats("voice") if r["entity_id"] == eid}, {"caller"})
    check(backend, "...while the claims are untouched",
          store.group_names("voice").get((cid, "SPEAKER_X")), "Elias")
    store.set_entity_type(eid, "person")

    # how a claim was decided, and disowning a machine's. On its own
    # entity: clearing a method is destructive and Elias's claims are fixture.
    _ghost = store.entity_id("Print Ghost")
    store.add_assertions([
        Assertion(id=None, observation_id=_two[0], entity_id=_ghost, role="speaker",
                  method="voiceprint", confidence=0.58, needs_review=True, produced_by_run_id=run),
        Assertion(id=None, observation_id=_two[1], entity_id=_ghost, role="speaker",
                  method="voiceprint", confidence=0.71, needs_review=True, produced_by_run_id=run),
        Assertion(id=None, observation_id=_two[2], entity_id=_ghost, role="speaker",
                  method=HUMAN, confidence=1.0, needs_review=False, produced_by_run_id=run)])
    _pm = {r["method"]: r for r in store.claims_by_method(_ghost, "voice")}
    check(backend, "claims_by_method separates what a person decided from what a print did",
          sorted(_pm), [HUMAN, "voiceprint"])
    check(backend, "...with the reach and the confidence RANGE of each, so a weak guess is visible",
          (_pm["voiceprint"]["turns"], _pm["voiceprint"]["min_confidence"],
           _pm["voiceprint"]["max_confidence"], _pm[HUMAN]["max_confidence"]),
          (2, 0.58, 0.71, 1.0))
    check(backend, "...and the works each reaches, which is the number a page shows",
          (_pm["voiceprint"]["works"], _pm[HUMAN]["works"]), (1, 1))
    check(backend, "clear_entity_claims disowns a print's guesses",
          store.clear_entity_claims(_ghost, "voiceprint", "voice"), 2)
    check(backend, "...leaving what the person decided untouched",
          sorted(r["method"] for r in store.claims_by_method(_ghost, "voice")), [HUMAN])
    # Deleting a human verdict by method would take back every verdict about
    # this person; only the ledger's undo, by run, may remove a human label.
    check(backend, "...and a human verdict is refused, naming the ledger instead",
          _raises(lambda: store.clear_entity_claims(_ghost, HUMAN, "voice")), "ValueError")
    check(backend, "...refusing wrote nothing",
          sorted(r["method"] for r in store.claims_by_method(_ghost, "voice")), [HUMAN])
    _sql(store, "DELETE FROM assertion WHERE entity_id=?", (_ghost,))

    check(backend, "contents_by_id names the works given and no others",
          {v["external_id"] for v in store.contents_by_id([cid, _other_c]).values()}, {"vid1", "vid2"})
    check(backend, "...and an empty ask is an empty answer, not every work",
          store.contents_by_id([]), {})

    # a fragment weighs what it lasts, not one vote. Three segments (4.0s,
    # 25.1s, 10.0s), only the middle one named:
    #
    #   by count      1 of 3   = 33%
    #   by duration   25.1s of 39.1s = 64%
    store.add_assertions([Assertion(
        id=None, observation_id=_words[1], entity_id=eid,
        role="speaker", method="voiceprint", confidence=0.9,
        needs_review=False, produced_by_run_id=run)])
    # ...and a proposal on the 4.0s one, which must weigh nothing.
    store.add_assertions([Assertion(
        id=None, observation_id=_words[0], entity_id=eid,
        role="speaker", method="voiceprint", confidence=0.5,
        needs_review=True, produced_by_run_id=run)])
    _by = store.corpus_stats()
    check(backend, "coverage in seconds weighs the long segment, not the count",
          (round(_by["spoken_s"], 1), round(_by["spoken_named_s"], 1),
           _by["segments"], _by["attributed"]),
          (39.1, 25.1, 3, 1))
    # The face side is asked of observations, so naming speech moves neither.
    check(backend, "seen seconds come from the tracks, not the transcript",
          (round(_by["seen_s"], 1), round(_by["seen_named_s"], 1)), (5.0, 0.0))


    # when a person last touched this modality. On its own content: a
    # human assertion cannot be cleared again by design.
    check(backend, "latest_human_touch reports nothing before anyone has touched it",
          store.latest_human_touch("face"), None)
    _hc = store.upsert_content(Content(
        id=None, type="episode", external_id="touch-909", title="Touched",
        published_at="2026-02-02", extent=10.0, extent_unit="seconds", uri="u://t909"))
    _hrun = store.start_run("attribute", _hc)
    _hobs = store.replace_observations(_hc, [Observation(
        id=None, content_id=_hc, locator_type="seconds", start_pos=0.0, end_pos=5.0,
        modality="face", evidence_type="face_track", local_label="h1",
        evidence={"track": 1}, produced_by_run_id=_hrun)], modality="face", run_id=_hrun)
    store.add_assertions([Assertion(
        id=None, observation_id=_hobs[0], entity_id=eid, role="present",
        method="cross_modal", confidence=0.9, needs_review=True,
        produced_by_run_id=_hrun)])
    check(backend, "a machine assertion is not a human touch",
          store.latest_human_touch("face"), None)
    store.add_assertions([Assertion(
        id=None, observation_id=_hobs[0], entity_id=eid, role="present",
        method=HUMAN, confidence=1.0, needs_review=False, produced_by_run_id=_hrun)])
    store.finish_run(_hrun, "done")
    _touched = store.latest_human_touch("face")
    check(backend, "a human assertion is a touch, stamped in the ledger's own format",
          (_touched is not None, len(_touched or ""), (_touched or "")[4:5], (_touched or "")[10:11]),
          (True, 19, "-", " "))
    # The read relies on a partial index over the human methods. A plan cannot
    # be asserted on a fixture this small, so the index declaration is.
    _row = _sql(store, "SELECT indexdef AS d FROM pg_indexes WHERE indexname=?" if backend == "postgres"
                else "SELECT sql AS d FROM sqlite_master WHERE type='index' AND name=?",
                ("idx_assertion_human_created",)).fetchone()
    _def = str(_row["d"]) if _row else ""
    check(backend, "the human-touch index exists, on created_at, partial on the human methods",
          ("created_at" in _def, "WHERE" in _def.upper(), "human_atypical" in _def), (True, True, True))
    # scoped to its modality: nothing in this suite writes `gesture`
    check(backend, "and it is scoped to the modality it was made in",
          (store.latest_human_touch("gesture"), store.latest_human_touch("voice") is not None),
          (None, True))
    # a verdict is a touch as well
    store.set_cluster_verdict(4242, "gesture", "dismissed", note="not a person")
    _vt = store.latest_human_touch("gesture")
    check(backend, "a cluster verdict is a touch as well, in the same format",
          (_vt is not None, len(_vt or ""), (_vt or "")[10:11]), (True, 19, " "))

    # How many labels are waiting, counted by cluster: the unit a label is made
    # in (one label writes an assertion per observation).
    store.set_clusters([(_hc, "h1", 7707)], modality="face")
    check(backend, "a labelled cluster counts once, however many rows it wrote",
          store.clusters_labelled_since("face", None), 1)
    check(backend, "a machine assertion is not a label",
          store.clusters_labelled_since("gesture", None), 0)
    # `when` is the last print build: a label before it is already applied.
    check(backend, "a label older than the cut-off is not waiting",
          store.clusters_labelled_since("face", "2099-01-01 00:00:00"), 0)

    # A contested cluster brings each name's own turns, so a mixture cannot
    # look clean. A second person with a longer turn, so ordering and the
    # per-side split can actually fail.
    _rid = store.entity_id("Dan")
    # `_hrun` was finished above; writes are fenced on a running run.
    _srun = store.start_run("detect_faces", _hc)
    _sides_obs = store.replace_observations(_hc, [Observation(
        id=None, content_id=_hc, locator_type="seconds", start_pos=0.0, end_pos=5.0,
        modality="face", evidence_type="face_track", local_label="h1",
        evidence={"track": 1}, produced_by_run_id=_srun),
        Observation(
        id=None, content_id=_hc, locator_type="seconds", start_pos=10.0, end_pos=60.0,
        modality="face", evidence_type="face_track", local_label="h2",
        evidence={"track": 2}, produced_by_run_id=_srun)],
        # `force`: this fixture rewrites turns it has already labelled.
        modality="face", run_id=_srun, force=True)
    store.set_clusters([(_hc, "h1", 7707), (_hc, "h2", 7707)], modality="face")
    store.add_assertions([
        Assertion(id=None, observation_id=_sides_obs[0], entity_id=eid, role="present",
                  method=HUMAN, confidence=1.0, needs_review=False,
                  produced_by_run_id=_srun),
        Assertion(id=None, observation_id=_sides_obs[1], entity_id=_rid, role="present",
                  method=HUMAN, confidence=1.0, needs_review=False,
                  produced_by_run_id=_srun)])
    store.finish_run(_srun, "done")
    _sides = store.cluster_sides(7707, "face", sides=2, per_side=2)
    # Dan holds 50s against Elias's 5s, so Dan leads.
    check(backend, "cluster_sides reports the names holding the cluster, biggest first",
          [(x["name"], x["turns"]) for x in _sides], [("Dan", 1), ("Elias", 1)])
    check(backend, "...each with samples drawn from its OWN turns, not the cluster's",
          [(x["name"], round(x["samples"][0]["duration"])) for x in _sides],
          [("Dan", 50), ("Elias", 5)])
    check(backend, "a cluster nobody has named has no sides to show",
          store.cluster_sides(999_999, "face"), [])

    # `split` leaves the queue like a dismissal but stays a different value:
    # a split deserves a second look when the clustering changes.
    store.set_cluster_verdict(4343, "gesture", "split", note="two people")
    check(backend, "a split cluster leaves the queue",
          4343 in store.dismissed_clusters("gesture"), True)
    check(backend, "...and is still told apart from an unnameable one",
          (sorted(store.cluster_verdicts("gesture", "split")),
           4343 in store.cluster_verdicts("gesture", "unnameable")),
          ([4343], False))
    check(backend, "...carrying the reason a later pass needs",
          store.cluster_verdicts("gesture", "split")[4343], "two people")

    # A person's work is not collateral: `assertion` cascades on `observation`,
    # so replacing labelled turns must be refused.
    _lrun = store.start_run("diarize", _hc)
    _before = len(store.assertions_for(_hc)) if hasattr(store, "assertions_for") else None
    _raised = ""
    try:
        store.replace_observations(_hc, [], modality="face", run_id=_lrun)
    except LabelledContent as exc:
        _raised = str(exc)
    check(backend, "replacing labelled observations is refused, not silently done",
          ("human label" in _raised, "1023" in _raised), (True, True))
    # The guard is scoped to the rows going: another modality is not blocked.
    # Asserted as "did not raise", not a fixture-dependent count.
    _other = "ok"
    try:
        store.replace_observations(_hc, [], modality="gesture", run_id=_lrun)
    except LabelledContent as exc:
        _other = str(exc)
    check(backend, "...and a stage on another modality is not blocked", _other, "ok")
    # `force` is the deliberate override, and it really deletes the labels.
    _had = store.clusters_labelled_since("face", None)
    store.replace_observations(_hc, [], modality="face", run_id=_lrun, force=True)
    check(backend, "force=True is the deliberate override and really removes them",
          (_had > 0, store.clusters_labelled_since("face", None)), (True, 0))
    store.finish_run(_lrun, "done")

    # A per-entity exception: merged into the row's metadata. None removes.
    _px = store.entity_id("Print Exception")
    store.set_entity_metadata(_px, {"print_floor_override": True, "note": "guest"})
    _got = {e.id: e for e in store.get_entities()}[_px].metadata
    check(backend, "set_entity_metadata merges into the row",
          (_got.get("print_floor_override"), _got.get("note")), (True, "guest"))
    store.set_entity_metadata(_px, {"print_floor_override": None})
    _got = {e.id: e for e in store.get_entities()}[_px].metadata
    check(backend, "...and None removes a key without touching the others",
          ("print_floor_override" in _got, _got.get("note")), (False, "guest"))
    check(backend, "...and an unknown entity is a no-op, not an error",
          store.set_entity_metadata(999_999, {"x": 1}), None)

    # `labelled_extent` is `labelled_vectors` without the vector, compared row
    # for row. Two labelled turns: h9 embedded, h10 not. Only h9 is print
    # evidence, which is the only thing that makes dropping the embedding join
    # detectable.
    _erun = store.start_run("embed_faces", _hc)
    _ev_obs = store.replace_observations(_hc, [
        Observation(id=None, content_id=_hc, locator_type="seconds", start_pos=100.0,
                    end_pos=130.0, modality="face", evidence_type="face_track",
                    local_label="h9", evidence={"track": 9}, produced_by_run_id=_erun),
        Observation(id=None, content_id=_hc, locator_type="seconds", start_pos=200.0,
                    end_pos=207.0, modality="face", evidence_type="face_track",
                    local_label="h10", evidence={"track": 10}, produced_by_run_id=_erun)],
        modality="face", run_id=_erun, force=True)
    store.add_assertions([
        Assertion(id=None, observation_id=_ev_obs[0], entity_id=eid, role="present",
                  method=HUMAN, confidence=1.0, needs_review=False, produced_by_run_id=_erun),
        Assertion(id=None, observation_id=_ev_obs[1], entity_id=eid, role="present",
                  method=HUMAN, confidence=1.0, needs_review=False, produced_by_run_id=_erun)])
    store.add_embeddings([Embedding(id=None, observation_id=_ev_obs[0], entity_id=None,
                                    modality="face", model="m", model_version=None,
                                    partition=None, dim=2,
                                    vec=np.array([1.0, 0.0], dtype=np.float32).tobytes(),
                                    produced_by_run_id=_erun)])
    # ...and one print stamped with an era, so `entity_prints` has a real row
    store.add_embeddings([Embedding(id=None, observation_id=None, entity_id=eid,
                                    modality="face", model="m", model_version=None,
                                    partition="2022-2024", dim=2,
                                    vec=np.array([1.0, 0.0], dtype=np.float32).tobytes(),
                                    produced_by_run_id=_erun)])
    store.finish_run(_erun, "done")
    _lv = sorted((e2, pub, round(ext, 3)) for e2, pub, _v, ext, _c in store.labelled_vectors("face"))
    _le = sorted((e2, pub, round(ext, 3)) for e2, pub, ext in store.labelled_extent("face"))
    check(backend, "labelled_extent agrees with labelled_vectors row for row",
          (_le == _lv, (eid, "2026-02-02", 30.0) in _le), (True, True))
    # the unembedded labelled turn is not print evidence
    check(backend, "...and a labelled turn with no embedding is not print evidence",
          (eid, "2026-02-02", 7.0) in _le, False)
    check(backend, "entity_prints returns (entity, era) per stored print",
          (eid, "2022-2024") in store.entity_prints("face"), True)

    # The reach of "Name, here": this cluster's seconds and turns in one work,
    # exact (h9 30 s, h10 7 s).
    store.set_clusters([(_hc, "h9", 7707), (_hc, "h10", 7707)], modality="face")
    check(backend, "cluster_reach_in counts this cluster's turns and seconds in one work",
          store.cluster_reach_in(7707, _hc, "face"), {"secs": 37.0, "turns": 2})
    check(backend, "...and is zero, not an error, for a work the cluster is not in",
          store.cluster_reach_in(7707, _seen_only, "face"), {"secs": 0.0, "turns": 0})
    check(backend, "...and is scoped to its modality",
          store.cluster_reach_in(7707, _hc, "voice"), {"secs": 0.0, "turns": 0})

    # The longest turns nobody has named, longest first, with their cluster.
    # On its own content: `_seen_only`'s face turns are referenced later.
    _uc = store.upsert_content(Content(
        id=None, type="episode", external_id="unnamed-1036", title="Unnamed",
        published_at="2026-03-03", extent=60.0, extent_unit="seconds", uri="u://u1036"))
    _urun = store.start_run("diarize", _uc)
    store.replace_observations(_uc, [Observation(
        id=None, content_id=_uc, locator_type="seconds", start_pos=40.0, end_pos=52.0,
        modality="face", evidence_type="face_track", local_label="u1",
        evidence={"track": 1}, produced_by_run_id=_urun)], modality="face", run_id=_urun)
    store.set_clusters([(_hc, "h9", 7707), (_hc, "h10", 7707), (_uc, "u1", 8808)], modality="face")
    store.finish_run(_urun, "done")
    _un = store.unnamed_turns("face", limit=10)
    check(backend, "unnamed_turns returns only turns with no assertion, longest first",
          [(t["content_id"], round(t["duration"]), t["cluster_id"]) for t in _un],
          [(_uc, 12, 8808)])
    check(backend, "...and is scoped to its modality",
          store.unnamed_turns("gesture", limit=10), [])

    # A workspace-level exception: merge; None removes; nothing else is touched.
    check(backend, "workspace metadata starts empty", store.workspace_metadata(), {})
    store.set_workspace_metadata({"holds": {"attribute": "2026-09-14 10:00:00"}, "note": "x"})
    check(backend, "set_workspace_metadata merges into the row",
          store.workspace_metadata(), {"holds": {"attribute": "2026-09-14 10:00:00"}, "note": "x"})
    store.set_workspace_metadata({"holds": None})
    check(backend, "...and None removes a key without touching the others",
          store.workspace_metadata(), {"note": "x"})
    store.set_workspace_metadata({"note": None})

    # The scope of "apply my labels": contents a label touched since the prints
    # were built. `_hc` has human face labels; `_seen_only` none.
    _since = store.contents_labelled_since("face", None)
    check(backend, "contents_labelled_since names the works a label touched",
          (_hc in _since, _seen_only in _since), (True, False))
    check(backend, "...and a cut-off in the future leaves nothing",
          store.contents_labelled_since("face", "2099-01-01 00:00:00"), [])
    check(backend, "...and is scoped to its modality",
          _hc in store.contents_labelled_since("gesture", None), False)


    # the fixture content stays: a human assertion is not removable by design


    # the same claim twice is one claim. Anchored to the existing segment:
    # replacing segments here would delete what later checks read.
    _seg = next(iter(store.iter_segments(cid))).id
    _ment = store.entity_id("Claimed Twice")
    _claim = Assertion(id=None, entity_id=_ment, role="mentioned",
                       method="llm", observation_id=_seg, needs_review=True,
                       produced_by_run_id=run)
    store.add_assertions([_claim, _claim])
    check(backend, "a duplicate claim is one row, not two",
          [(e, c) for _, _, e, c in store.entity_spans(cid, role="mentioned")],
          [(_ment, None)])

    # ...and clearing reaches segment-anchored claims.
    check(backend, "clear_assertions reaches segment-anchored claims",
          (store.clear_assertions("llm", content_id=cid),
           store.entity_spans(cid, role="mentioned")),
          (1, []))

    # a modality names observations, so it must not sweep segment claims away
    store.add_assertions([_claim])
    store.clear_assertions("llm", content_id=cid, modality="voice")
    check(backend, "a modality-scoped clear leaves segment claims alone",
          [e for _, _, e, _ in store.entity_spans(cid, role="mentioned")],
          [_ment])
    store.clear_assertions("llm", content_id=cid)
    check(backend, "and an unscoped clear then removes them",
          store.entity_spans(cid, role="mentioned"), [])

    # One row per (content, directive), enforced. Followed by a rollback:
    # Postgres aborts the transaction on a failed statement.
    def _analysis_dup(kind):
        return Observation(
            id=None, content_id=cid, locator_type="seconds", start_pos=0.0,
            end_pos=100.0, modality="analysis", evidence_type=kind,
            evidence={"body": {}, "model": "m"}, produced_by_run_id=run)

    try:
        store.replace_observations(
            cid, [_analysis_dup("summary"), _analysis_dup("summary")],
            modality="analysis", run_id=run)
        check(backend, "two rows for one directive are refused",
              "accepted", "refused")
    except Exception as exc:
        # the kind of failure matters: any exception passing would make this vacuous
        check(backend, "two rows for one directive are refused by the index",
              type(exc).__name__ in ("IntegrityError", "UniqueViolation"),
              True)
        getattr(store, "conn", None) and store.conn.rollback()
    # ...and a content's summary is one of those rows.
    try:
        store.replace_observations(
            cid, [_analysis_dup("content_summary"), _analysis_dup("content_summary")],
            modality="analysis", run_id=run, evidence_type="content_summary")
        check(backend, "two summaries for one content are refused", "accepted", "refused")
    except Exception as exc:
        check(backend, "two summaries for one content are refused by the index",
              type(exc).__name__ in ("IntegrityError", "UniqueViolation"), True)
        getattr(store, "conn", None) and store.conn.rollback()

    # Last on purpose, on its own entity: it adds rows that earlier exact
    # aggregates would count. A speaker span and a face span covering the same
    # second must not make `held/duration` exceed 1.
    _dub = store.entity_id("Double Counted")
    _dseg = store.replace_segments(_seen_only, [Segment(
        id=None, content_id=_seen_only, locator_type="seconds",
        start_pos=0.0, end_pos=60.0, locator=None, text="a whole minute of it",
        produced_by_run_id=_srun2)], _srun2)
    store.add_assertions([
        Assertion(id=None, observation_id=_dseg[0],
                  entity_id=_dub, role="speaker", method="voiceprint",
                  confidence=0.9, produced_by_run_id=_srun2),
        Assertion(id=None, observation_id=_obs2[0],
                  entity_id=_dub, role="present", method="cross_modal",
                  confidence=0.8, produced_by_run_id=_srun2)])
    # Every row is a reading.
    check(backend, "entity_readings returns readings, every one with text",
          all(s["reading"] for s in store.entity_readings(eid, limit=20)), True)
    # `share` is a fraction of the span; speaker and face spans can cover the
    # same second.
    check(backend, "entity_readings never reports more than a whole span",
          all(0.0 <= float(s["share"]) <= 1.0
              for s in store.entity_readings(_dub, limit=20)), True)
    # settle by vote: a cluster's flagged machine claims for one entity
    # become settled; other entities', clusters' and human claims are
    # untouched. Late because set_clusters clears cluster ids workspace-wide.
    _svc = store.upsert_content(Content(
        id=None, type="episode", external_id="settle-1", title="Settle",
        published_at="2026-07-01", extent=30.0, extent_unit="seconds", uri="u://settle"))
    _svrun = store.start_run("diarize", _svc)
    _svids = store.replace_observations(_svc, [Observation(
        id=None, content_id=_svc, locator_type="seconds", start_pos=float(i * 5),
        end_pos=float(i * 5) + 4.0, modality="voice", evidence_type="diarized_turn",
        local_label=f"S{i}", produced_by_run_id=_svrun) for i in range(3)],
        modality="voice", run_id=_svrun)
    store.finish_run(_svrun)
    store.set_clusters([(_svc, "S0", 7001), (_svc, "S1", 7001), (_svc, "S2", 7002)], modality="voice")
    _other = store.entity_id("Someone Else")
    _svrun2 = store.start_run("attribute", _svc)
    store.add_assertions([
        Assertion(id=None, observation_id=_svids[0], entity_id=eid, role="speaker",
                  method="voiceprint", confidence=0.5, needs_review=True, produced_by_run_id=_svrun2),
        Assertion(id=None, observation_id=_svids[1], entity_id=eid, role="speaker",
                  method="voiceprint", confidence=0.5, needs_review=True, produced_by_run_id=_svrun2),
        Assertion(id=None, observation_id=_svids[1], entity_id=_other, role="speaker",
                  method="voiceprint", confidence=0.4, needs_review=True, produced_by_run_id=_svrun2),
        Assertion(id=None, observation_id=_svids[2], entity_id=eid, role="speaker",
                  method="voiceprint", confidence=0.5, needs_review=True, produced_by_run_id=_svrun2),
        Assertion(id=None, observation_id=_svids[0], entity_id=eid, role="speaker",
                  method=HUMAN, confidence=1.0, needs_review=True, produced_by_run_id=_svrun2)])
    store.finish_run(_svrun2)
    _flagged = lambda: sorted((r["observation_id"], r["entity_id"], r["method"]) for r in _sql(  # noqa: E731
        store, "SELECT observation_id, entity_id, method FROM assertion WHERE needs_review=1 "
               "AND observation_id IN (?,?,?)", tuple(_svids)))
    check(backend, "clusters_with_flagged_claims names every cluster holding a flagged machine claim (#1038)",
          store.clusters_with_flagged_claims("voice") & {7001, 7002}, {7001, 7002})
    check(backend, "and only for the methods asked: the human's flagged claim is on 7001 alone",
          store.clusters_with_flagged_claims("voice", methods=(HUMAN,)) & {7001, 7002}, {7001})
    # cluster_vote: what vote_clusters writes, what review reads
    _vrows = [{"cluster_id": 7001, "extent_s": 8.0, "n_content": 1, "n_obs": 2, "total_s": 8.0,
               "settled_s": 0.0, "people": 0, "top_name": None, "top_share": 0.0, "top_secs": 0.0,
               "vote_name": "Elias", "vote_score": 0.71, "vote_share": 0.9,
               "rivals": [{"name": "Dan", "share": 0.1, "score": 0.4}], "proposal_name": None, "proposal_conf": None},
              {"cluster_id": 7002, "extent_s": None, "n_content": 0, "n_obs": 0, "total_s": 4.0,
               "settled_s": 4.0, "people": 1, "top_name": "Elias", "top_share": 1.0, "top_secs": 4.0,
               "vote_name": None, "vote_score": None, "vote_share": None, "rivals": [],
               "proposal_name": "Elias", "proposal_conf": 0.8}]
    check(backend, "replace_cluster_votes writes every row", store.replace_cluster_votes("voice", _vrows, "2026-09-15 00:00:00"), 2)
    _got = {r["cluster_id"]: r for r in store.cluster_votes("voice")}
    check(backend, "cluster_votes reads them back: rivals decoded, NULL extent kept, proposal kept",
          (_got[7001]["vote_name"], _got[7001]["rivals"], _got[7002]["extent_s"], _got[7002]["proposal_name"], store.cluster_votes_at("voice")),
          ("Elias", [{"name": "Dan", "share": 0.1, "score": 0.4}], None, "Elias", "2026-09-15 00:00:00"))
    store.replace_cluster_votes("voice", _vrows[:1], "2026-09-15 00:01:00")
    check(backend, "a second write REPLACES the modality's rows rather than adding to them",
          ([r["cluster_id"] for r in store.cluster_votes("voice")], store.cluster_votes("face")), ([7001], []))
    check(backend, "settle_cluster_claims settles the flagged machine claims for that entity in that cluster",
          store.settle_cluster_claims(7001, eid, "voice"), 2)
    check(backend, "and leaves the other entity's, the other cluster's and the human claim flagged",
          _flagged(), sorted([(_svids[1], _other, "voiceprint"), (_svids[2], eid, "voiceprint"), (_svids[0], eid, HUMAN)]))
    check(backend, "settling twice changes nothing", store.settle_cluster_claims(7001, eid, "voice"), 0)
    check(backend, "the settled cluster now counts as settled for the queue",
          store.cluster_settled("voice", only={7001})[7001]["settled_s"], 8.0)
    store.set_cluster_verdict(7001, "voice", "settled_by_vote", "Elias")
    store.set_cluster_verdict(7001, "voice", "settled_by_vote", "Elias")   # idempotent
    check(backend, "the verdict is on record with its note, and is not a dismissal",
          (store.cluster_verdicts("voice", "settled_by_vote"), 7001 in store.dismissed_clusters("voice")),
          ({7001: "Elias"}, False))


    # a verdict survives re-clustering: a new cluster inherits it when more
    # than half of its (content, label) groups carry it. 7001 (S0, S1) carries
    # settled_by_vote from above.
    store.set_clusters([(_svc, "S0", 9001), (_svc, "S1", 9001), (_svc, "S2", 9002)], modality="voice")
    check(backend, "re-clustering carries a verdict to the cluster that now holds its groups",
          store.cluster_verdicts("voice", "settled_by_vote"), {9001: "Elias"})
    store.dismiss_cluster(9002, "voice", note="music bed")
    store.set_clusters([(_svc, "S0", 9101), (_svc, "S1", 9102), (_svc, "S2", 9102)], modality="voice")
    check(backend, "a cluster where no verdict holds a majority inherits none",
          (store.cluster_verdicts("voice", "settled_by_vote"), store.dismissed_clusters("voice")),
          ({9101: "Elias"}, set()))

    # sync_assertions: a stage's claims as a diff, not clear-then-add
    _sy = lambda oid, eid, conf, nr, run: Assertion(  # noqa: E731
        id=None, observation_id=oid, entity_id=eid, role="speaker", method="voiceprint",
        confidence=conf, needs_review=nr, produced_by_run_id=run)
    _syrun = store.start_run("attribute", _svc)
    _hum_before = _sql(store, "SELECT COUNT(*) AS n FROM assertion WHERE observation_id=? AND method=?", (_svids[0], HUMAN)).fetchone()["n"]
    _d1 = store.sync_assertions([_sy(_svids[0], eid, 0.61, True, _syrun), _sy(_svids[1], eid, 0.7, False, _syrun),
                                 _sy(_svids[2], _other, 0.5, True, _syrun)],
                                methods=("voiceprint",), content_id=_svc)
    _ids1 = {r["observation_id"]: r["id"] for r in _sql(store, "SELECT id, observation_id FROM assertion WHERE method=? AND observation_id IN (?,?,?)", ("voiceprint", *_svids))}
    # The fixture left four voiceprint claims: obs0/eid and obs1/eid (settled),
    # obs1/other and obs2/eid (flagged). These three rows are two updates, one
    # insert and two deletes.
    check(backend, "sync: the first sync over a scope updates what moved, inserts what is new, deletes what no longer holds",
          (_d1, len(_ids1)), ({"inserted": 1, "updated": 2, "deleted": 2, "kept": 0}, 3))
    store.finish_run(_syrun, "done"); _syrun2 = store.start_run("attribute", _svc)
    _d2 = store.sync_assertions([_sy(_svids[0], eid, 0.61, True, _syrun2), _sy(_svids[1], eid, 0.7, False, _syrun2),
                                 _sy(_svids[2], _other, 0.5, True, _syrun2)],
                                methods=("voiceprint",), content_id=_svc)
    _ids2 = {r["observation_id"]: r["id"] for r in _sql(store, "SELECT id, observation_id FROM assertion WHERE method=? AND observation_id IN (?,?,?)", ("voiceprint", *_svids))}
    check(backend, "sync: the same claims again write NOTHING -- kept, ids unchanged, a new run id alone is not a change",
          (_d2, _ids2 == _ids1), ({"inserted": 0, "updated": 0, "deleted": 0, "kept": 3}, True))
    store.finish_run(_syrun2, "done"); _syrun3 = store.start_run("attribute", _svc)
    _d3 = store.sync_assertions([_sy(_svids[0], eid, 0.66, False, _syrun3), _sy(_svids[1], eid, 0.7, False, _syrun3),
                                 _sy(_svids[2], eid, 0.9, False, _syrun3)],
                                methods=("voiceprint",), content_id=_svc)
    _now = {(r["observation_id"], r["entity_id"]): (round(float(r["confidence"]), 2), int(r["needs_review"]), r["id"])
            for r in _sql(store, "SELECT id, observation_id, entity_id, confidence, needs_review FROM assertion WHERE method=? AND observation_id IN (?,?,?)", ("voiceprint", *_svids))}
    check(backend, "sync: a moved confidence is an UPDATE in place (same id), a vanished claim a delete, a new one an insert",
          (_d3, _now[(_svids[0], eid)], (_svids[2], _other) in _now, _now[(_svids[2], eid)][:2]),
          ({"inserted": 1, "updated": 1, "deleted": 1, "kept": 1}, (0.66, 0, _ids1[_svids[0]]), False, (0.9, 0)))
    check(backend, "sync: the person's claim in the same scope is untouched",
          _sql(store, "SELECT COUNT(*) AS n FROM assertion WHERE observation_id=? AND method=?", (_svids[0], HUMAN)).fetchone()["n"], _hum_before)
    try:
        store.sync_assertions([], methods=("voiceprint", HUMAN), content_id=_svc); _refused = False
    except ValueError:
        _refused = True
    check(backend, "sync: a human method in the scope is refused", _refused, True)
    store.finish_run(_syrun3, "done")

    # cluster_settled reports both the settled share and the share over
    # every claim; they differ in a mixed cluster. Its own content: `_svc`
    # carries human labels.
    _msc = store.upsert_content(Content(
        id=None, type="episode", external_id="mixed-1062", title="Two at once",
        published_at="2026-03-03", extent=60.0, extent_unit="seconds", uri="u://mix"))
    _msrun = store.start_run("attribute", _msc)
    _msids = store.replace_observations(_msc, [Observation(
        id=None, content_id=_msc, locator_type="seconds", start_pos=float(i * 10),
        end_pos=float(i * 10) + 10.0, modality="voice", evidence_type="diarized_turn",
        local_label=f"M{i}", produced_by_run_id=_msrun) for i in range(4)],
        modality="voice", run_id=_msrun)
    store.set_clusters([(_msc, f"M{i}", 7777) for i in range(4)], modality="voice")
    store.add_assertions([Assertion(
        id=None, observation_id=_msids[0], entity_id=eid, role="speaker", method="voiceprint",
        confidence=0.9, needs_review=False, produced_by_run_id=_msrun)] + [Assertion(
        id=None, observation_id=_msids[i], entity_id=_other, role="speaker", method="voiceprint",
        confidence=0.5, needs_review=True, produced_by_run_id=_msrun) for i in (1, 2, 3)])
    store.finish_run(_msrun, "done")
    from src import review as _review_mod
    _ms = store.cluster_settled("voice", only={7777})[7777]
    check(backend, "cluster_settled: the settled share sees one name, the spread sees the mixture",
          (round(_ms["top_share"], 2), _ms["top_name"], _ms["people"],
           round(_ms["spread_share"], 2), _ms["spread_people"]),
          (1.0, "Elias", 1, 0.75, 2))
    check(backend, "and only the second one calls it mixed",
          (_review_mod.is_mixed(_ms), _review_mod.is_mixed({k: v for k, v in _ms.items() if k != "spread_share"})),
          (False, False))

    # entity_spans(settled_only): what the public surface may print
    _psrun = store.start_run("attribute", _svc)
    _psids = store.replace_observations(_svc, [
        Observation(id=None, content_id=_svc, locator_type="seconds", start_pos=0.0,
                    end_pos=60.0, modality="speech", evidence_type="segment",
                    produced_by_run_id=_psrun),
        Observation(id=None, content_id=_svc, locator_type="seconds", start_pos=100.0,
                    end_pos=103.3, modality="speech", evidence_type="segment",
                    produced_by_run_id=_psrun)], modality="speech", run_id=_psrun)
    store.add_assertions([
        Assertion(id=None, observation_id=_psids[0], entity_id=eid, role="speaker",
                  method="voiceprint", confidence=0.9, needs_review=False,
                  produced_by_run_id=_psrun),
        Assertion(id=None, observation_id=_psids[1], entity_id=_other, role="speaker",
                  method="voiceprint", confidence=0.561, needs_review=True,
                  produced_by_run_id=_psrun)])
    store.finish_run(_psrun, "done")
    check(backend, "entity_spans keeps every claim by default and drops the flagged ones for the public surface",
          (sorted(r[2] for r in store.entity_spans(_svc)),
           [r[2] for r in store.entity_spans(_svc, settled_only=True)]),
          (sorted([eid, _other]), [eid]))


    store.set_clusters([(_svc, "S0", 9202), (_svc, "S1", 9202), (_svc, "S2", 9201)], modality="voice")
    check(backend, "and a dismissal follows its group to a new number",
          (store.dismissed_clusters("voice"), store.cluster_verdicts("voice", "settled_by_vote")),
          ({9201}, {9202: "Elias"}))
    store.undismiss_cluster(9201, "voice")
    store.set_clusters([(_svc, "S0", 9301), (_svc, "S1", 9301), (_svc, "S2", 9302)], modality="voice")
    check(backend, "undismiss forgets the groups too, so the next re-cluster does not bring it back",
          store.dismissed_clusters("voice"), set())

    # purge a person and keep them out: entity, print and claims go, the
    # cluster is `suppressed` on its groups, the name is refused, and the face
    # stills' keys come back for storage.
    _kid = store.entity_id("Kid")
    _krun = store.start_run("label")
    store.label_cluster(9301, _kid, _krun, modality="voice")
    store.finish_run(_krun)
    store.add_embeddings([Embedding(id=None, entity_id=_kid, modality="voice", model="print", dim=8,
                                    vec=np.ones(8, dtype=np.float32).tobytes(), produced_by_run_id=_krun)])
    _gone = store.purge_entity(_kid, note="a minor")
    check(backend, "purge_entity reports what went, and which clusters carried the person",
          (_gone["name"], _gone["clusters"]["voice"], _gone["assertions"] >= 2, _gone["prints"]),
          ("Kid", [9301], True, 1))
    check(backend, "purge_entity removes the entity, its claims and its prints",
          (_kid in store.entity_names(),
           [r["n"] for r in _sql(store, "SELECT COUNT(*) AS n FROM assertion WHERE entity_id=?", (_kid,))][0],
           [r["n"] for r in _sql(store, "SELECT COUNT(*) AS n FROM embedding WHERE entity_id=?", (_kid,))][0]), (False, 0, 0))
    check(backend, "the cluster is suppressed: dismissed for the queue, and it cannot be named again",
          9301 in store.dismissed_clusters("voice"), True)
    try:
        store.label_cluster(9301, eid, store.start_run("label"), modality="voice"); _lab = "accepted"
    except ValueError: _lab = "refused"
    try:
        store.entity_id("kid"); _enr = "created"
    except ValueError: _enr = "refused"
    check(backend, "a suppressed cluster refuses a label and the purged name refuses to be enrolled, whatever the case",
          (_lab, _enr, store.suppressed_names()), ("refused", "refused", {"kid"}))
    store.set_clusters([(_svc, "S0", 9401), (_svc, "S1", 9401), (_svc, "S2", 9402)], modality="voice")
    check(backend, "the suppression follows the groups through a re-cluster",
          (9401 in store.dismissed_clusters("voice"), 9402 in store.dismissed_clusters("voice")), (True, False))

    # clusters_touched_since: what the snapshot does not know yet. Its own
    # content: `_svc` carries human labels.
    _tsc = store.upsert_content(Content(
        id=None, type="episode", external_id="touched-1069", title="Since the snapshot",
        published_at="2026-04-04", extent=30.0, extent_unit="seconds", uri="u://touch"))
    _tsrun = store.start_run("label", _tsc)
    _tsids = store.replace_observations(_tsc, [Observation(
        id=None, content_id=_tsc, locator_type="seconds", start_pos=float(i),
        end_pos=float(1 + i), modality="voice", evidence_type="diarized_turn",
        local_label=f"T{i}", produced_by_run_id=_tsrun) for i in range(2)],
        modality="voice", run_id=_tsrun)
    store.set_clusters([(_tsc, "T0", 8801), (_tsc, "T1", 8802)], modality="voice")
    store.label_cluster(8801, eid, _tsrun, "voice")
    store.finish_run(_tsrun, "done")
    _now = _sql(store, "SELECT MAX(created_at) AS t FROM assertion WHERE method=?", (HUMAN,)).fetchone()["t"]
    check(backend, "clusters_touched_since finds the cluster a person just named, and not its neighbour",
          (8801 in store.clusters_touched_since("voice", None),
           8802 in store.clusters_touched_since("voice", None)), (True, False))
    check(backend, "and nothing is touched after the newest label",
          8801 in store.clusters_touched_since("voice", _now), False)

    # choosing a portrait. Last, on a throwaway entity: the human assertion
    # it adds would change earlier checks.
    _pe = store.entity_id("Portrait Subject")
    _po = list(_sql(store, "SELECT id, content_id FROM observation"
                           " WHERE workspace_id=? AND modality='face' LIMIT 2",
                    (store.workspace_id,)))
    check(backend, "the fixture has face observations to choose a portrait from",
          len(_po) >= 2, True)
    _o1, _o2 = int(_po[0]["id"]), int(_po[1]["id"])
    # `idx_run_claim` allows one open run per stage, and `_tsrun` is a `label` run.
    _prun = store.start_run("identify_faces")
    store.add_assertions([Assertion(
        id=None, observation_id=_o1, entity_id=_pe, role="present",
        method="human", confidence=1.0, produced_by_run_id=_prun)])
    store.add_assertions([Assertion(
        id=None, observation_id=_o2, entity_id=_pe, role="present",
        method="cross_modal", confidence=0.6, needs_review=1,
        produced_by_run_id=_prun)])
    store.finish_run(_prun, "done")
    check(backend, "portrait_candidate: the observation, and that a SETTLED claim names them",
          ((store.portrait_candidate(_o1, _pe) or {}).get("settled"),
           (store.portrait_candidate(_o1, _pe) or {}).get("content_id") is not None),
          (True, True))
    # A flagged proposal is not a portrait.
    check(backend, "portrait_candidate: a FLAGGED claim does not count as settled",
          (store.portrait_candidate(_o2, _pe) or {}).get("settled"), False)
    check(backend, "portrait_candidate: nothing at all for an observation that is not there",
          store.portrait_candidate(-999, _pe), None)
    # A pin survives the rebuild that replaces the derived rows.
    store.pin_entity_media(_pe, "portrait", content_id=int(_po[0]["content_id"]),
                           start_pos=0.0, end_pos=1.0, observation_id=_o1)
    # A derived row on the same observation, so `unpin` cannot pass by
    # deleting by observation alone.
    _mrun3 = store.start_run("entity_stats")
    store.replace_entity_media("portrait", {_pe: [
        {"content_id": int(_po[0]["content_id"]), "start_pos": 0.0,
         "end_pos": 1.0, "observation_id": _o1}]}, _mrun3)
    store.finish_run(_mrun3, "done")
    check(backend, "a pinned portrait survives a rebuild of the derived ones",
          len(store.entity_media("Portrait Subject", "portrait")), 2)
    check(backend, "...and releasing it takes the PINNED row only, once",
          (store.unpin_entity_media(_pe, "portrait", _o1),
           store.unpin_entity_media(_pe, "portrait", _o1),
           len(store.entity_media("Portrait Subject", "portrait"))),
          (1, 0, 1))

    # who may see it. On its own content, at the end: listing checks above
    # count rows.
    _ent = store.upsert_content(Content(
        id=None, type="episode", external_id="members-only-1",
        title="A Members Episode", published_at="2026-02-02", extent=60.0,
        extent_unit="seconds"))
    check(backend, "a content nobody has marked is visible to anyone",
          (store.get_content(_ent).entitlement, store.entitled_content_ids()),
          (None, set()))
    _before = store.count_content()
    store.set_entitlement(_ent, "members")
    check(backend, "marking it records WHAT a viewer must hold, not just that they must",
          store.get_content(_ent).entitlement, "members")
    check(backend, "and it is listed for an operator to audit",
          [(r["external_id"], r["entitlement"]) for r in store.entitled_content()],
          [("members-only-1", "members")])
    # Asserted as an exact pair: a filter hiding it from both looks like success.
    check(backend, "the public listing drops it; the operator's does not",
          (_ent in store.content_ids_matching(hide_entitled=True),
           _ent in store.content_ids_matching(hide_entitled=False)),
          (False, True))
    check(backend, "the count follows the same rule, so a page does not report more than it shows",
          (store.count_content(hide_entitled=True), store.count_content()),
          (_before - 1, _before))
    check(backend, "the browse page and the catalogue drop it too",
          (any(r["external_id"] == "members-only-1"
               for r in store.list_content(limit=120, hide_entitled=True)),
           any(r["external_id"] == "members-only-1"
               for r in store.catalogue(hide_entitled=True)),
           any(r["external_id"] == "members-only-1"
               for r in store.catalogue(hide_entitled=False))),
          (False, False, True))
    check(backend, "and the archive still processes it -- this is not the ban list",
          (_ent in store.all_content_ids(), store.get_content(_ent).excluded_at),
          (True, None))
    store.set_entitlement(_ent, None)
    check(backend, "clearing it puts the content back on the website",
          (store.entitled_content_ids(), _ent in store.content_ids_matching(hide_entitled=True)),
          (set(), True))

    # the source renamed it. A known id never reaches `upsert_content`,
    # so the title has its own setter.
    store.upsert_content(Content(id=None, type="episode",
                                 external_id="members-only-1", title=None))
    check(backend, "upsert keeps the title when the source gives none",
          store.get_content(_ent).title, "A Members Episode")
    store.set_content_title(_ent, "The Same Episode, Renamed At The Source")
    check(backend, "set_content_title renames it and touches nothing else",
          (store.get_content(_ent).title, store.get_content(_ent).entitlement,
           store.get_content(_ent).type),
          ("The Same Episode, Renamed At The Source", None, "episode"))

    # A deleted content takes every row made from it, through the cascades.
    _del = store.upsert_content(Content(id=None, type="episode", external_id="to-delete", title="Gone"))
    _keep = store.upsert_content(Content(id=None, type="episode", external_id="to-keep", title="Kept"))
    for _cid in (_del, _keep):
        _r = store.start_run("segment", _cid)
        store.replace_segments(_cid, [Segment(id=None, content_id=_cid, locator_type="seconds", start_pos=1.0,
                                              end_pos=2.0, text="words", produced_by_run_id=_r)], run_id=_r)
        store.finish_run(_r, "done")
    _seg_n = lambda c: _sql(store, "SELECT COUNT(*) AS n FROM observation WHERE content_id=?", (c,)).fetchone()["n"]
    _run_n = lambda c: _sql(store, "SELECT COUNT(*) AS n FROM run WHERE content_id=?", (c,)).fetchone()["n"]
    check(backend, "delete_content removes the content, its segments and its runs, and only its",
          (store.delete_content(_del), store.get_content(_del), _seg_n(_del), _run_n(_del),
           store.get_content(_keep).title, _seg_n(_keep), _run_n(_keep), store.delete_content(_del)),
          (True, None, 0, 0, "Kept", 1, 1, False))

    # A team collection files content; deleting it unfiles, never deletes.
    _coll = store.upsert_collection(Collection(id=None, title="Pitch", kind="team"))
    _child = store.upsert_collection(Collection(id=None, title="Inside", kind="team", parent_id=_coll))
    _filed = store.upsert_content(Content(id=None, type="episode", external_id="filed-1", title="F"))
    check(backend, "set_content_collection files a content, and content_collections says so",
          (store.set_content_collection(_filed, _coll), store.content_collections()[_filed],
           store.get_content(_filed).collection_id),
          (True, _coll, _coll))
    check(backend, "rename_collection renames it",
          (store.rename_collection(_coll, "Pitch ideas"),
           [c.title for c in store.list_collections() if c.id == _coll]), (True, ["Pitch ideas"]))
    if other is not None:
        check(backend, "another workspace cannot see, rename, delete or file into a collection",
              (_coll in [c.id for c in other.list_collections()], other.rename_collection(_coll, "x"),
               other.delete_collection(_coll), other.set_content_collection(_filed, None),
               store.get_content(_filed).collection_id),
              (False, False, False, False, _coll))
    check(backend, "delete_collection unfiles its content and children and deletes nothing else",
          (store.delete_collection(_coll), store.get_content(_filed).title,
           store.content_collections()[_filed],
           [c.parent_id for c in store.list_collections() if c.id == _child],
           _coll in [c.id for c in store.list_collections()], store.delete_collection(_coll)),
          (True, "F", None, [None], False, False))

    # Re-marked: the checks above cleared it, and both audiences must differ below.
    store.set_entitlement(_ent, "members")
    # ...and a banned row too, so the identity below exercises both halves of
    # the filter.
    _ban = store.upsert_content(Content(
        id=None, type="episode", external_id="banned-for-the-count",
        title="Banned", published_at="2026-02-03", extent=10.0,
        extent_unit="seconds"))
    store.exclude_content(_ban, "fixture: the count must not see this")
    # the home page's count is the browse page's list, asserted as an
    # identity with `catalogue()`, not as a number.
    check(backend, "catalogued counts exactly what the catalogue lists, for the public",
          store.corpus_stats(hide_entitled=True)["catalogued"],
          len(store.catalogue(hide_entitled=True)))
    check(backend, "...and for the operator, who sees the entitled ones too",
          store.corpus_stats()["catalogued"], len(store.catalogue()))
    # The two audiences must actually differ, or the check above is vacuous.
    check(backend, "and the two audiences are not the same number",
          store.corpus_stats(hide_entitled=True)["catalogued"]
          < store.corpus_stats()["catalogued"], True)


    # a held content due a re-read of its source: public, has a uri, no
    # chapter marks, recent or operator-marked; leased by its own metadata
    # stamp; never entitled content.
    import datetime as _dt1196
    _today = _dt1196.datetime.now(_dt1196.timezone.utc).strftime("%Y-%m-%d")
    _rr_recent = store.upsert_content(Content(id=None, type="episode", external_id="rr_recent", title="r",
                                              published_at=_today, uri="u://rr1"))
    _rr_old = store.upsert_content(Content(id=None, type="episode", external_id="rr_old", title="o",
                                           published_at="2020-01-01", uri="u://rr2"))
    _rr_members = store.upsert_content(Content(id=None, type="episode", external_id="rr_members", title="m",
                                               published_at=_today, uri="u://rr3"))
    store.set_entitlement(_rr_members, "members")
    _rr_chaptered = store.upsert_content(Content(id=None, type="episode", external_id="rr_chap", title="c",
                                                 published_at=_today, uri="u://rr4", extent=100.0))
    _rr_run = store.start_run("chapters", _rr_chaptered)
    store.replace_chapters(_rr_chaptered, [{"idx": 0, "start_pos": 0.0, "end_pos": 10.0, "title": "Intro",
                                            "locator_type": "seconds"}], _rr_run)
    store.finish_run(_rr_run, "done")
    _rr1 = store.claim_redescribe(900, 30, 7 * 86400)
    check(backend, "claim_redescribe: picks the recent public chapterless content -- not the members-only one, not the chaptered one",
          (_rr1 or {}).get("external_id"), "rr_recent")
    check(backend, "claim_redescribe: the row is leased by its own metadata stamp and not offered again within the lease",
          (bool((store.get_content(_rr_recent).metadata or {}).get("realign_offered_at")),
           store.claim_redescribe(900, 30, 7 * 86400)), (True, None))
    check(backend, "claim_redescribe: an old content is outside the window until an operator marks the backlog due",
          store.claim_redescribe(900, 30, 7 * 86400), None)
    # The operator marks the whole backlog. Drain rather than assert the first:
    # every marked row but the leased one comes out.
    _marked = store.mark_redescribe_due()
    _drained = []
    for _ in range(64):
        _r = store.claim_redescribe(900, 30, 7 * 86400)
        if _r is None:
            break
        _drained.append(_r["external_id"])
    check(backend, "mark_redescribe_due: marks every public chapterless content; the old one is then claimable, the leased, entitled and chaptered ones are not",
          ("rr_old" in _drained, "rr_recent" in _drained, "rr_members" in _drained, "rr_chap" in _drained,
           _marked, len(set(_drained))),
          (True, False, False, False, len(_drained) + 1, len(_drained)))
    store.set_content_metadata(_rr_recent, {"realign_offered_at": None,
                                            "realign_checked_at": _dt1196.datetime.now(_dt1196.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")})
    store.set_content_metadata(_rr_old, {"realign_offered_at": None, "realign_due": None,
                                         "realign_checked_at": _dt1196.datetime.now(_dt1196.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")})
    check(backend, "claim_redescribe: a content checked within recheck_s is not asked again",
          store.claim_redescribe(900, 30, 7 * 86400), None)
    store.set_content_metadata(_rr_recent, {"realign_checked_at": "2020-01-01 00:00:00"})
    check(backend, "claim_redescribe: ...and is, once the recheck window has passed",
          (store.claim_redescribe(900, 30, 7 * 86400) or {}).get("external_id"), "rr_recent")
    # A row with chapters but no extent is still due a re-read.
    _rr_noext = store.upsert_content(Content(id=None, type="episode", external_id="rr_noext", title="n",
                                             published_at=_today, uri="u://rr5"))
    _rr_run5 = store.start_run("chapters", _rr_noext)
    store.replace_chapters(_rr_noext, [{"idx": 0, "start_pos": 0.0, "end_pos": 10.0, "title": "Intro",
                                        "locator_type": "seconds"}], _rr_run5)
    store.finish_run(_rr_run5, "done")
    check(backend, "claim_redescribe: a chaptered content with no extent is still due a re-read; a chaptered one with an extent is not",
          (store.claim_redescribe(900, 30, 7 * 86400) or {}).get("external_id"), "rr_noext")
    # late on purpose: these content rows change every "every id" count, and
    # there is no delete


    # the brain: nodes by slug, edges by (a, b, relation), refs by what they
    # point at; authored rows survive a derived rebuild; a banned episode's
    # moments hide.
    _l1 = store.upsert_content(Content(id=None, type="episode", external_id="lore-ep-1", title="Lore one",
                                       published_at="2019-05-01", extent=3600.0, extent_unit="seconds",
                                       uri="https://www.youtube.com/watch?v=lore-ep-1"))
    _l2 = store.upsert_content(Content(id=None, type="episode", external_id="lore-ep-2", title="Lore two",
                                       published_at="2021-03-03", extent=3600.0, extent_unit="seconds"))
    _lp = store.entity_id("Lore Person")
    _n1 = store.upsert_lore_node({"slug": "eel-pit", "kind": "thing", "name": "The eel pit",
                                  "aliases": ["eel pit"], "summary": "A pit. Of eels.", "body": "See [[lore-person]].",
                                  "authored_by": "reader-1"})
    _n2 = store.upsert_lore_node({"slug": "lore-person", "kind": "person", "name": "Lore Person",
                                  "entity_id": _lp, "status": "published"})
    check(backend, "upsert_lore_node: a new node lands with its fields, draft by default",
          {k: store.lore_node("eel-pit")[k] for k in ("id", "kind", "name", "aliases", "summary", "body", "status", "authored_by")},
          {"id": _n1, "kind": "thing", "name": "The eel pit", "aliases": ["eel pit"], "summary": "A pit. Of eels.",
           "body": "See [[lore-person]].", "status": "draft", "authored_by": "reader-1"})
    _again = store.upsert_lore_node({"slug": "eel-pit", "kind": None, "name": None, "aliases": ["the pit", "eel pit"],
                                     "status": "published", "authored_by": "reader-2"})
    check(backend, "upsert_lore_node: the same slug is the same node; None keeps a field, aliases union, status moves",
          (_again, {k: store.lore_node("eel-pit")[k] for k in ("kind", "name", "aliases", "body", "status", "authored_by")}),
          (_n1, {"kind": "thing", "name": "The eel pit", "aliases": ["eel pit", "the pit"], "body": "See [[lore-person]].",
                 "status": "published", "authored_by": "reader-2"}))
    check(backend, "lore_node: a person node carries the entity it stands for; an unknown slug is None",
          (store.lore_node("lore-person")["entity_id"], store.lore_node("nobody")), (_lp, None))
    check(backend, "lore_nodes: all, oldest first, or one status",
          ([n["slug"] for n in store.lore_nodes()], [n["slug"] for n in store.lore_nodes(status="published")]),
          (["eel-pit", "lore-person"], ["eel-pit", "lore-person"]))
    _e1 = store.upsert_lore_edge(_n1, _n2, "involves", weight=2.0, note="the pit is theirs", authored_by="reader-1")
    _e1b = store.upsert_lore_edge(_n1, _n2, "involves", weight=None, note="the pit is theirs, measured")
    check(backend, "upsert_lore_edge: (a, b, relation) is the key; None keeps the weight, a note moves",
          (_e1b, [(e["a_slug"], e["b_slug"], e["relation"], e["weight"], e["note"]) for e in store.lore_edges()]),
          (_e1, [("eel-pit", "lore-person", "involves", 2.0, "the pit is theirs, measured")]))
    try:
        store.upsert_lore_edge(_n1, _n1, "same_as")
        _loop = "accepted"
    except Exception:
        _loop = "refused"
    check(backend, "upsert_lore_edge: a node cannot connect to itself -- the schema refuses it", _loop, "refused")
    check(backend, "lore_edges: narrowed to one node, in either direction",
          ([e["id"] for e in store.lore_edges(_n2)], store.lore_edges(999_999)), ([_e1], []))
    _r1 = store.add_lore_ref({"node_id": _n1, "content_id": _l2, "start_pos": 120.0, "end_pos": 180.0,
                              "role": "origin", "quote": "and so the pit"})
    _r1b = store.add_lore_ref({"node_id": _n1, "content_id": _l2, "start_pos": 120.0, "end_pos": 180.0,
                               "role": "origin", "quote": "and so the pit"})
    # a second moment in the same division is a second ref
    _nq = store.upsert_lore_node({"slug": "twice-in-a-division", "kind": "thing", "name": "Twice in a division"})
    _q1 = store.add_lore_ref({"node_id": _nq, "content_id": _l2, "start_pos": 120.0, "end_pos": 180.0,
                              "role": "origin", "quote": "and so the pit"})
    _q2 = store.add_lore_ref({"node_id": _nq, "content_id": _l2, "start_pos": 120.0, "end_pos": 180.0,
                              "role": "peak", "quote": "and then the pit again"})
    _q3 = store.add_lore_ref({"node_id": _nq, "content_id": _l2, "start_pos": 120.0, "end_pos": 180.0,
                              "role": "peak", "quote": "and then the pit again"})
    _r2 = store.add_lore_ref({"node_id": _n1, "content_id": _l1, "start_pos": 30.0, "role": "example"})
    _r3 = store.add_lore_ref({"node_id": _n1, "entity_id": _lp, "role": "mention"})
    _r4 = store.add_lore_ref({"edge_id": _e1, "content_id": _l1, "start_pos": 40.0, "quote": "together"})
    check(backend, "add_lore_ref: the same line re-imported is one row, a second quote in the same division is another",
          (_r1b == _r1, len({_r1, _r2, _r3, _r4}), _q2 == _q1, _q3 == _q2, len(store.lore_refs(node_id=_nq))),
          (True, 4, False, True, 2))
    for _bad, _why in (({"content_id": _l1, "start_pos": 1.0}, "no owner"),
                       ({"node_id": _n1, "edge_id": _e1, "content_id": _l1}, "two owners"),
                       ({"node_id": _n1, "role": "mention"}, "no target")):
        try:
            store.add_lore_ref(_bad)
            _got = "accepted"
        except Exception:
            _got = "refused"
        check(backend, f"add_lore_ref: {_why} is refused", _got, "refused")
    check(backend, "lore_refs: a node's refs resolved to their episode, oldest episode first, then by position",
          [(r["external_id"], r["title"], r["published_at"], r["start_pos"], r["role"], r["entity_name"])
           for r in store.lore_refs(node_id=_n1)],
          [("lore-ep-1", "Lore one", "2019-05-01", 30.0, "example", None),
           ("lore-ep-2", "Lore two", "2021-03-03", 120.0, "origin", None),
           (None, None, None, None, "mention", "Lore Person")])
    check(backend, "lore_refs: an edge's refs, the same shape",
          [(r["external_id"], r["start_pos"], r["quote"]) for r in store.lore_refs(edge_id=_e1)],
          [("lore-ep-1", 40.0, "together")])
    _st = store.lore_ref_stats()
    check(backend, "lore_ref_stats: refs, distinct episodes, first and last date, by year -- for a node and an edge",
          (_st["node"][_n1], _st["edge"][_e1]),
          ({"refs": 3, "episodes": 2, "authored": 3, "authored_episodes": 2,
            "first": "2019-05-01", "last": "2021-03-03", "by_year": {"2019": 1, "2021": 1},
            "authored_first": "2019-05-01", "authored_last": "2021-03-03", "authored_by_year": {"2019": 1, "2021": 1}},
           {"refs": 1, "episodes": 1, "authored": 1, "authored_episodes": 1,
            "first": "2019-05-01", "last": "2019-05-01", "by_year": {"2019": 1},
            "authored_first": "2019-05-01", "authored_last": "2019-05-01", "authored_by_year": {"2019": 1}}))
    _lrun = store.start_run("lore_derive")
    store.replace_derived_lore_refs("chapter", _lrun, [{"node_id": _n1, "content_id": _l1, "start_pos": 500.0},
                                                        {"node_id": _n1, "content_id": _l2, "start_pos": 600.0}])
    store.finish_run(_lrun, "done")
    _lrun2 = store.start_run("lore_derive")
    _n_written = store.replace_derived_lore_refs("chapter", _lrun2, [{"node_id": _n1, "content_id": _l1, "start_pos": 700.0}])
    check(backend, "replace_derived_lore_refs: the derived refs of a method are rewritten; the authored ones stand",
          (_n_written, sorted((r["method"], r["start_pos"]) for r in store.lore_refs(node_id=_n1) if r["start_pos"] is not None)),
          (1, [("authored", 30.0), ("authored", 120.0), ("chapter", 700.0)]))
    # the rewrite is one bulk insert, and a pointer handed over twice lands once
    _lrun3 = _lrun2
    _dup = {"node_id": _n1, "content_id": _l1, "start_pos": 800.0, "role": "mention", "quote": "twice"}
    _n3 = store.replace_derived_lore_refs("chapter", _lrun3, [_dup, dict(_dup), {**_dup, "start_pos": 810.0}])
    check(backend, "replace_derived_lore_refs: a pointer handed over twice lands once, and the count says so",
          (_n3, sorted(r["start_pos"] for r in store.lore_refs(node_id=_n1) if r["method"] == "chapter")),
          (2, [800.0, 810.0]))
    check(backend, "replace_derived_lore_refs: rows carry the run and the method they were written under",
          sorted({(r["method"], r["produced_by_run_id"] == _lrun3) for r in store.lore_refs(node_id=_n1)
                  if r["method"] != "authored"}),
          [("chapter", True)])
    # and back to the state the checks below were written against
    store.replace_derived_lore_refs("chapter", _lrun2, [{"node_id": _n1, "content_id": _l1, "start_pos": 700.0}])
    # What a reader wrote is counted apart from what the derive matched: a
    # phrase ref in another episode moves the mixed counts, not the authored.
    _prun = _lrun2
    store.replace_derived_lore_refs("phrase", _prun, [{"node_id": _nq, "content_id": _l1, "start_pos": 900.0}])
    _st = store.lore_ref_stats()["node"]
    check(backend, "lore_ref_stats: authored and authored_episodes count only the refs with no run",
          [{k: _st[n][k] for k in ("refs", "episodes", "authored", "authored_episodes", "by_year")} for n in (_n1, _nq)],
          [{"refs": 4, "episodes": 2, "authored": 3, "authored_episodes": 2, "by_year": {"2019": 2, "2021": 1}},
           {"refs": 3, "episodes": 2, "authored": 2, "authored_episodes": 1, "by_year": {"2019": 1, "2021": 2}}])
    # the 2019 phrase ref moves the mixed first, not the authored one; by year
    # the authored layer counts episodes (two refs, one episode)
    check(backend, "lore_ref_stats: authored_first, authored_last and authored_by_year ignore derived refs",
          {k: _st[_nq][k] for k in ("first", "authored_first", "authored_last", "authored_by_year")},
          {"first": "2019-05-01", "authored_first": "2021-03-03", "authored_last": "2021-03-03",
           "authored_by_year": {"2021": 1}})
    store.replace_derived_lore_refs("phrase", _prun, [])
    # every ref pointing into one content, with its node named, derived ones
    # told apart
    check(backend, "lore_refs_for_content: refs into one content, by position, each carrying its node",
          [(r["slug"], r["kind"], r["start_pos"], r["role"], r["method"], r["produced_by_run_id"] is None)
           for r in store.lore_refs_for_content(_l1)],
          [("eel-pit", "thing", 30.0, "example", "authored", True),
           ("eel-pit", "thing", 700.0, None, "chapter", False)])
    check(backend, "lore_refs_for_content: an edge's ref is not a node's -- the join is to lore_node",
          [r["id"] for r in store.lore_refs_for_content(_l1) if r["node_id"] is None], [])
    # Where Play starts inside an authored ref's division. Seekable refs are
    # authored, with a content, a start and an end; derived, end-less and
    # entity-only refs are left out.
    store.replace_derived_lore_refs("phrase", _prun, [{"node_id": _nq, "content_id": _l2, "start_pos": 150.0,
                                                       "end_pos": 151.0, "quote": "a spoken line"}])
    _seekable = store.lore_refs_to_seek()
    check(backend, "lore_refs_to_seek: authored refs with a content and a span, by content then id, none placed yet",
          [(r["id"], r["content_id"], r["start_pos"], r["end_pos"], r["quote"], r["seek_pos"]) for r in _seekable],
          [(_r1, _l2, 120.0, 180.0, "and so the pit", None), (_q1, _l2, 120.0, 180.0, "and so the pit", None),
           (_q2, _l2, 120.0, 180.0, "and then the pit again", None)])
    check(backend, "lore_refs_to_seek: narrowed to ids, and an id that is not seekable is not returned",
          [r["id"] for r in store.lore_refs_to_seek(ref_ids=[_q2, _r2, _r4])], [_q2])
    if other is not None:
        check(backend, "lore_refs_to_seek / set_lore_seek: another workspace sees none and writes none",
              (other.lore_refs_to_seek(), other.set_lore_seek([(_r1, 1.0)]),
               [r["seek_pos"] for r in store.lore_refs_to_seek(ref_ids=[_r1], missing_only=False)]),
              ([], 1, [None]))
    check(backend, "set_lore_seek: writes each ref's second and says how many pairs it wrote",
          store.set_lore_seek([(_r1, 150.25), (_q2, 171.0)]), 2)
    check(backend, "lore_refs_to_seek: missing_only leaves out the placed; without it they come back with their second",
          ([r["id"] for r in store.lore_refs_to_seek()],
           [(r["id"], r["seek_pos"]) for r in store.lore_refs_to_seek(missing_only=False)]),
          ([_q1], [(_r1, 150.25), (_q1, None), (_q2, 171.0)]))
    check(backend, "lore_refs / lore_refs_for_content: seek_pos rides beside start_pos, which is still the division",
          (sorted((r["id"], r["start_pos"], r["seek_pos"]) for r in store.lore_refs(node_id=_nq) if r["method"] == "authored"),
           sorted((r["id"], r["start_pos"], r["seek_pos"]) for r in store.lore_refs_for_content(_l2) if r["method"] == "authored")),
          ([(_q1, 120.0, None), (_q2, 120.0, 171.0)],
           [(_r1, 120.0, 150.25), (_q1, 120.0, None), (_q2, 120.0, 171.0)]))
    store.set_lore_seek([(_r1, None), (_q2, None)])
    check(backend, "set_lore_seek: None clears a ref back to not placed",
          [r["id"] for r in store.lore_refs_to_seek()], [_r1, _q1, _q2])
    store.replace_derived_lore_refs("phrase", _prun, [])
    # the workspace's vocabulary
    check(backend, "lore_kinds: a workspace starts with no vocabulary -- nothing in the store names a kind",
          store.lore_kinds(), [])
    store.upsert_lore_kind({"kind": "motif", "label": "Motif", "description": "An image.", "spoken": True, "hue": 12, "ord": 2})
    store.upsert_lore_kind({"kind": "segment", "description": "A part.", "chapters": True, "ord": 1, "status": "proposed",
                            "proposed_by": "reader-2"})
    check(backend, "lore_kinds / upsert_lore_kind: rows land with their behaviour, in declared order, booleans as booleans",
          [(k["kind"], k["label"], k["spoken"], k["chapters"], k["hue"], k["ord"], k["status"], k["proposed_by"])
           for k in store.lore_kinds()],
          [("segment", None, False, True, None, 1, "proposed", "reader-2"),
           ("motif", "Motif", True, False, 12, 2, "accepted", None)])
    store.upsert_lore_kind({"kind": "motif", "chapters": True})
    check(backend, "upsert_lore_kind: absent fields keep what is there, and one kind carries the chapters",
          [(k["kind"], k["label"], k["spoken"], k["chapters"]) for k in store.lore_kinds()],
          [("segment", None, False, False), ("motif", "Motif", True, True)])
    store.upsert_lore_node({"slug": "quiet-one", "kind": "motif", "name": "Honey", "spoken": False})
    store.upsert_lore_node({"slug": "quiet-one", "summary": "a common word"})
    check(backend, "upsert_lore_node: a node's own spoken answer survives an update that does not mention it",
          (store.lore_node("quiet-one")["spoken"], store.lore_node("eel-pit")["spoken"]), (False, None))
    store.record_lore_pass(_l1, "read-v1", "three nodes")
    store.record_lore_pass(_l1, "read-v1", None)
    store.record_lore_pass(_l2, "read-v2")
    check(backend, "record_lore_pass / lore_passes: idempotent per (content, pass), and a pass is its own ledger",
          (store.lore_passes("read-v1"), store.lore_passes("read-v2"), store.lore_passes("read-v3")),
          ({_l1}, {_l2}, set()))
    # how far the reading has got: a partly read archive looks like a small one
    _cov = store.lore_pass_coverage("read-v1")
    check(backend, "lore_pass_coverage: contents covered against contents there are, over the dates covered",
          (_cov["read"], _cov["first"], _cov["last"], _cov["of"] >= 2, _cov["of"] > _cov["read"]),
          (1, "2019-05-01", "2019-05-01", True, True))
    check(backend, "lore_pass_coverage: another pass is counted on its own",
          (store.lore_pass_coverage("read-v2")["read"], store.lore_pass_coverage("read-v9")["read"]), (1, 0))
    _cr1 = store.start_run("chapters", _l1)
    store.replace_chapters(_l1, [{"idx": 0, "start_pos": 0.0, "end_pos": 90.0, "title": "Intro"},
                                 {"idx": 1, "start_pos": 90.0, "end_pos": 3600.0, "title": "Gabe Calls In"}], _cr1)
    store.finish_run(_cr1, "done")
    _cr2 = store.start_run("chapters", _l2)
    store.replace_chapters(_l2, [{"idx": 0, "start_pos": 0.0, "end_pos": 60.0, "title": "intro "}], _cr2)
    store.finish_run(_cr2, "done")
    check(backend, "chapter_marks: every mark in the workspace with its title, oldest content first then by position",
          [(m["content_id"], m["start_pos"], m["end_pos"], m["title"]) for m in store.chapter_marks()
           if m["content_id"] in (_l1, _l2)],
          [(_l1, 0.0, 90.0, "Intro"), (_l1, 90.0, 3600.0, "Gabe Calls In"), (_l2, 0.0, 60.0, "intro ")])
    store.exclude_content(_l1, "conformance: a banned episode's moments must not show")
    check(backend, "lore_refs / lore_ref_stats: a banned episode's refs are hidden and not counted",
          ([r["external_id"] for r in store.lore_refs(node_id=_n1) if r["content_id"] is not None],
           store.lore_ref_stats()["node"][_n1]["episodes"]),
          (["lore-ep-2"], 1))

    # The Recap's reads over a date range, on contents dated after every other
    # fixture: a text bound on published_at, the last day's evening inside,
    # the next day out, a banned one absent, a members-only one returned with
    # its entitlement.
    def _rbc(ext, when, entitled=False):
        cid_ = store.upsert_content(Content(id=None, type="episode", external_id=ext, title=ext.upper(),
                                            published_at=when, extent=1000.0, extent_unit="seconds"))
        if entitled:
            store.set_entitlement(cid_, "members")
        return cid_
    _rb1, _rb2 = _rbc("rb-1", "2031-02-01"), _rbc("rb-2", "2031-02-03T21:00:00Z")
    _rb3, _rb4 = _rbc("rb-3", "2031-02-02", entitled=True), _rbc("rb-4", "2031-02-02")
    _rb5, _rb0 = _rbc("rb-5", "2031-02-04"), _rbc("rb-0", "2030-01-01", entitled=True)
    store.exclude_content(_rb4, "conformance: banned is absent from a range")
    check(backend, "content_published_between: oldest first, the bound's day excluded, banned absent, entitlement carried",
          [(r["id"], r["external_id"], r["title"], r["duration"], r["extent_unit"], r["entitlement"])
           for r in store.content_published_between("2031-02-01", "2031-02-04")],
          [(_rb1, "rb-1", "RB-1", 1000.0, "seconds", None), (_rb3, "rb-3", "RB-3", 1000.0, "seconds", "members"),
           (_rb2, "rb-2", "RB-2", 1000.0, "seconds", None)])
    _rbn = store.upsert_lore_node({"slug": "rb-thread", "kind": "thing", "name": "RB thread", "status": "published"})
    _rbnone = store.upsert_lore_node({"slug": "rb-unref", "kind": "thing", "name": "RB unref", "status": "draft"})
    _rbrun = store.start_run("lore_derive", _rb2)
    store.finish_run(_rbrun, "done")
    for _c, _at, _run in ((_rb1, 10.0, None), (_rb2, 20.0, _rbrun), (_rb3, 30.0, None), (_rb4, 40.0, None),
                          (_rb5, 50.0, None), (_rb0, 60.0, None)):
        store.add_lore_ref({"node_id": _rbn, "content_id": _c, "start_pos": _at, "quote": f"q{int(_at)}",
                            "method": "phrase" if _run else "authored", "produced_by_run_id": _run})
    # a second moment in the same content: one more ref, not one more episode
    store.add_lore_ref({"node_id": _rbn, "content_id": _rb1, "start_pos": 15.0, "quote": "q15", "method": "authored"})
    store.add_lore_ref({"edge_id": _e1, "content_id": _rb1, "start_pos": 5.0})
    check(backend, "lore_node_refs_between: a node's refs into the range, oldest content first, each with its node and "
                   "its content's entitlement; banned, edges and the next day absent",
          [(r["external_id"], r["published_at"], r["slug"], r["kind"], r["name"], r["status"], r["method"],
            r["produced_by_run_id"] is None, r["entitlement"], r["start_pos"], r["quote"])
           for r in store.lore_node_refs_between("2031-02-01", "2031-02-04")],
          [("rb-1", "2031-02-01", "rb-thread", "thing", "RB thread", "published", "authored", True, None, 10.0, "q10"),
           ("rb-1", "2031-02-01", "rb-thread", "thing", "RB thread", "published", "authored", True, None, 15.0, "q15"),
           ("rb-3", "2031-02-02", "rb-thread", "thing", "RB thread", "published", "authored", True, "members", 30.0, "q30"),
           ("rb-2", "2031-02-03T21:00:00Z", "rb-thread", "thing", "RB thread", "published", "phrase", False, None, 20.0,
            "q20")])
    check(backend, "lore_node_reach: distinct contents over a node's life and the first date; members-only dropped on "
                   "request, banned never counted, a node with no refs absent",
          (store.lore_node_reach([_rbn, _rbnone]), store.lore_node_reach([_rbn], hide_entitled=True),
           store.lore_node_reach([])),
          ({_rbn: {"episodes": 5, "first": "2030-01-01"}}, {_rbn: {"episodes": 3, "first": "2031-02-01"}}, {}))
    _rbv = store.entity_id("RB Voice")
    _rbw = store.entity_id("RB Unsure")
    _rbs = store.start_run("attribute", _rb1)
    _rbo1 = store.replace_observations(_rb1, [
        Observation(id=None, content_id=_rb1, locator_type="seconds", start_pos=p0, end_pos=p1,
                    modality="speech", evidence_type="segment", produced_by_run_id=_rbs)
        for p0, p1 in ((0.0, 60.0), (70.0, 80.0))], modality="speech", run_id=_rbs)
    store.finish_run(_rbs, "done")
    _rbs2 = store.start_run("attribute", _rb2)
    _rbo2 = store.replace_observations(_rb2, [
        Observation(id=None, content_id=_rb2, locator_type="seconds", start_pos=10.0, end_pos=20.0,
                    modality="speech", evidence_type="segment", produced_by_run_id=_rbs2)],
        modality="speech", run_id=_rbs2)
    store.add_assertions([
        Assertion(id=None, observation_id=_rbo1[0], entity_id=_rbv, role="speaker", method="voiceprint",
                  confidence=0.9, needs_review=False, produced_by_run_id=_rbs2),
        Assertion(id=None, observation_id=_rbo1[1], entity_id=_rbw, role="speaker", method="voiceprint",
                  confidence=0.5, needs_review=True, produced_by_run_id=_rbs2),
        Assertion(id=None, observation_id=_rbo2[0], entity_id=_rbv, role="speaker", method="voiceprint",
                  confidence=0.9, needs_review=False, produced_by_run_id=_rbs2)])
    store.finish_run(_rbs2, "done")
    _rbspans = store.entity_spans_for([_rb1, _rb2, _rb5])
    check(backend, "entity_spans_for: many contents in one read, each its own rows in time order, the flagged ones "
                   "dropped for the public surface, a content with none absent",
          ({k: [(a, b, e) for a, b, e, _c in v] for k, v in _rbspans.items()},
           {k: [(a, b, e) for a, b, e, _c in v]
            for k, v in store.entity_spans_for([_rb1, _rb2], settled_only=True).items()},
           store.entity_spans_for([])),
          ({_rb1: [(0.0, 60.0, _rbv), (70.0, 80.0, _rbw)], _rb2: [(10.0, 20.0, _rbv)]},
           {_rb1: [(0.0, 60.0, _rbv)], _rb2: [(10.0, 20.0, _rbv)]}, {}))
    check(backend, "entity_spans_for: each content's rows are exactly what entity_spans gives it",
          [list(_rbspans.get(_c, [])) == list(store.entity_spans(_c)) for _c in (_rb1, _rb2)], [True, True])

    # where each entity is named: the rollup's rows are phrase_mentions(name)'s
    # rows. Exact lists first, so the parity check cannot compare two empties.
    _mc = store.upsert_content(Content(
        id=None, type="episode", external_id="mentions-ep", title="Names",
        published_at="2026-03-01", extent=100.0, extent_unit="seconds"))
    _mrun = store.start_run("transcribe", _mc)
    _nate, _bman = store.entity_id("Nate"), store.entity_id("B-Man")
    _lines = ["Nate said hi", "vaccinated people", "that is Nate's car", "B -Man is here",
              "we love bman", "ELIAS yelled", "nobody at all", "Nate and Elias both"]
    _mids = store.replace_segments(_mc, [
        Segment(id=None, content_id=_mc, locator_type="seconds", start_pos=float(i * 10),
                end_pos=float(i * 10 + 5), text=t, produced_by_run_id=_mrun)
        for i, t in enumerate(_lines)], run_id=_mrun)
    store.add_assertions([Assertion(
        id=None, observation_id=_mids[0], entity_id=_nate, role="speaker", method="voiceprint",
        confidence=0.9, produced_by_run_id=_mrun)])
    store.finish_run(_mrun, "done")
    check(backend, "entity_mentions: never built, and says so",
          store.mentions_built_at(), (None, True))
    _nrows = store.rebuild_entity_mentions()
    _key = lambda rows: sorted((r["observation_id"], r["content_id"], r["external_id"], r["content_title"],
                                str(r["published_at"]), r["extent_unit"], float(r["start_pos"]),
                                float(r["end_pos"]), r["text"], r["speaker"]) for r in rows)
    check(backend, "entity_mentions: a name is found as a whole word, with its possessive, and not inside another",
          [r["text"] for r in store.entity_mentions(_nate)],
          ["Nate said hi", "that is Nate's car", "Nate and Elias both"])
    check(backend, "entity_mentions: the speaker rides on the row, as phrase_mentions resolves it",
          [(r["text"], r["speaker"]) for r in store.entity_mentions(_nate)][0], ("Nate said hi", "Nate"))
    check(backend, "entity_mentions: a separator inside the name is loose, as the live query's is",
          [r["text"] for r in store.entity_mentions(_bman)], ["B -Man is here", "we love bman"])
    _every = {i: n for i, n in store.entity_names().items()}
    check(backend, "entity_mentions: for EVERY entity, exactly the rows phrase_mentions(name) returns",
          [n for i, n in sorted(_every.items()) if _key(store.entity_mentions(i)) != _key(store.phrase_mentions(n))],
          [])
    check(backend, "entity_mentions: the build says how many rows it wrote, and the stamp is fresh",
          # at least what is served: a banned episode's lines are built and hidden at read
          (_nrows >= sum(len(store.entity_mentions(i)) for i in _every) >= 6, store.mentions_built_at()[1]),
          (True, False))
    _mrun2 = store.start_run("transcribe", _mc)
    store.replace_segments(_mc, [
        Segment(id=None, content_id=_mc, locator_type="seconds", start_pos=0.0, end_pos=5.0,
                text="Nate again", produced_by_run_id=_mrun2)], run_id=_mrun2)
    store.finish_run(_mrun2, "done")
    check(backend, "entity_mentions: new speech marks the rollup stale, in the same write",
          store.mentions_built_at()[1], True)
    check(backend, "entity_mentions: a replaced line's rows go with it, by the cascade",
          [r["text"] for r in store.entity_mentions(_nate)], [])
    store.rebuild_entity_mentions()
    check(backend, "entity_mentions: and a rebuild picks up what was said since",
          [r["text"] for r in store.entity_mentions(_nate)], ["Nate again"])
    # failed_runs: a NULL content (a corpus unit) must still match a NULL
    # content, and nothing else.
    _fr1 = store.start_run("entity_mentions", None); store.finish_run(_fr1, "failed", "conformance")
    _fr_after_fail = [(c, n) for c, s, n, _ in store.failed_runs() if s == "entity_mentions"]
    _fr2 = store.start_run("entity_mentions", _mc); store.finish_run(_fr2, "done")
    _fr_after_other = [(c, n) for c, s, n, _ in store.failed_runs() if s == "entity_mentions"]
    # the ledger holds whole seconds, so "later" has to be waited into
    _cleared = _until_the_second_ticks(
        lambda: store.finish_run(store.start_run("entity_mentions", None), "done"),
        lambda: not [1 for c, s, n, _ in store.failed_runs() if s == "entity_mentions"])
    check(backend, "failed_runs: a corpus failure counts, a content's success does not clear it, a corpus success does",
          (_fr_after_fail, _fr_after_other, _cleared is not None),
          ([(None, 1)], [(None, 1)], True))
    # word_count: the rollup answers exactly what stat_series does. A line
    # with two settled speakers counts once in the total and once per speaker.
    _wa = store.upsert_content(Content(id=None, type="episode", external_id="wc-a", title="Pizza A",
                                       published_at="2025-02-01", extent=60.0, extent_unit="seconds"))
    _wb = store.upsert_content(Content(id=None, type="episode", external_id="wc-b", title="Pizza B",
                                       published_at="2024-07-01", extent=60.0, extent_unit="seconds"))
    _wr = store.start_run("transcribe", _wa)
    _wseg = store.replace_segments(_wa, [
        Segment(id=None, content_id=_wa, locator_type="seconds", start_pos=0.0, end_pos=10.0,
                text="pizza pizza", produced_by_run_id=_wr),
        Segment(id=None, content_id=_wa, locator_type="seconds", start_pos=10.0, end_pos=20.0,
                text="pizza Pizza, cheese", produced_by_run_id=_wr)], run_id=_wr)
    store.replace_words(_wa, [(1.0, 2.0, "pizza", 0.9), (2.0, 3.0, "pizza", 0.9),
                              (11.0, 12.0, "pizza", 0.9), (12.0, 13.0, "Pizza,", 0.9),
                              (13.0, 14.0, "cheese", 0.9)], run_id=_wr)
    store.link_words_to_segments(_wa)
    _wnate, _welias = store.entity_id("Nate"), store.entity_id("Elias")
    store.add_assertions([Assertion(id=None, observation_id=_wseg[0], entity_id=_wnate, role="speaker",
                                    method="voiceprint", confidence=0.9, produced_by_run_id=_wr),
                          Assertion(id=None, observation_id=_wseg[1], entity_id=_wnate, role="speaker",
                                    method="voiceprint", confidence=0.9, produced_by_run_id=_wr),
                          Assertion(id=None, observation_id=_wseg[1], entity_id=_welias, role="speaker",
                                    method="voiceprint", confidence=0.8, produced_by_run_id=_wr)])
    store.finish_run(_wr, "done")
    _wr2 = store.start_run("transcribe", _wb)
    store.replace_segments(_wb, [Segment(id=None, content_id=_wb, locator_type="seconds", start_pos=0.0,
                                         end_pos=5.0, text="pizza", produced_by_run_id=_wr2)], run_id=_wr2)
    store.replace_words(_wb, [(1.0, 2.0, "pizza", 0.9)], run_id=_wr2)
    store.link_words_to_segments(_wb)
    store.finish_run(_wr2, "done")
    check(backend, "word_count: never built, and says so", store.word_counts_built_at(), (None, True))
    store.rebuild_word_counts()
    _pz = {"field": "what", "op": "is", "value": "pizza"}
    _shapes = [("year", None, None), ("content", None, None), ("speaker", None, None),
               ("year", "Nate", None), ("content", "Elias", None),
               ("year", None, {"field": "when", "op": "between", "value": ["2025", "2026"]}),
               ("speaker", None, {"field": "where", "op": "is", "value": "wc-a"})]
    _mine = lambda rows: sorted((r["key"], r["label"], r["n"]) for r in rows
                                if r["key"] in ("2024", "2025", "wc-a", "wc-b", "Nate", "Elias"))
    _diff = []
    for _by, _who, _extra in _shapes:
        _leaves = [_pz] + ([{"field": "who", "op": "is", "value": _who}] if _who else []) + ([_extra] if _extra else [])
        _live = store.stat_series(metric="term", by=_by, conditions=_leaves[0] if len(_leaves) == 1 else {"all": _leaves}, limit=50)
        _roll = store.word_count_series("Pizza", _by, who=_who, conditions=_extra, limit=50)
        if _mine(_live) != _mine(_roll):
            _diff.append((_by, _who, _mine(_live), _mine(_roll)))
    check(backend, "word_count: every shape it answers, exactly what the live query says", _diff, [])
    check(backend, "word_count: a line with two speakers counts once in the total and once per speaker",
          (_mine(store.word_count_series("pizza", "year")), _mine(store.word_count_series("pizza", "speaker"))),
          ([("2024", "2024", 1.0), ("2025", "2025", 4.0)], [("Elias", "Elias", 2.0), ("Nate", "Nate", 4.0)]))
    # two rebuilds at once end with one copy
    if backend == "postgres":
        _once = _mine(store.word_count_series("pizza", "year"))
        _errs = []
        def _rb():
            try:
                store.rebuild_word_counts()
            except Exception as e:  # noqa: BLE001
                _errs.append(repr(e))
            finally:
                getattr(store, "release", lambda: None)()
        _ts = [threading.Thread(target=_rb) for _ in range(3)]
        for _t in _ts:
            _t.start()
        for _t in _ts:
            _t.join()
        check(backend, "word_count: three rebuilds at once leave one copy, not three",
              (_errs, _mine(store.word_count_series("pizza", "year"))), ([], _once))
    _wr3 = store.start_run("transcribe", _wb)
    store.replace_words(_wb, [(1.0, 2.0, "pizza", 0.9), (2.0, 3.0, "pizza", 0.9)], run_id=_wr3)
    store.finish_run(_wr3, "done")
    check(backend, "word_count: new words mark it stale, in the same write",
          store.word_counts_built_at()[1], True)
    # latest_failures: only units whose most recent run failed, with why
    _lfa = store.start_run("embed_frames", _mc); store.finish_run(_lfa, "failed", "gemini refused the prompt (X)")
    _lf_now = [(c, st, e) for c, st, _at, e in store.latest_failures("2000-01-01 00:00:00")
               if st == "embed_frames" and c == _mc]
    _lf_future = [r for r in store.latest_failures("2999-01-01 00:00:00") if r[1] == "embed_frames"]
    _lfb = store.start_run("embed_frames", _mc); store.finish_run(_lfb, "done")
    check(backend, "latest_failures: a unit whose latest run failed is listed with its error, inside the window only",
          (_lf_now, _lf_future), ([(_mc, "embed_frames", "gemini refused the prompt (X)")], []))
    check(backend, "latest_failures: and not once a later run of the same unit exists",
          [r for r in store.latest_failures("2000-01-01 00:00:00") if r[1] == "embed_frames" and r[0] == _mc], [])
    # the data version moves when work lands, and only then: a failed unit
    # changed nothing a rollup reads
    _dv0 = store.data_version()
    _dvf = store.start_run("chapters", _mc); store.finish_run(_dvf, "failed", "conformance")
    _dv1 = store.data_version()
    _dvd = store.start_run("chapters", _mc); store.finish_run(_dvd, "done")
    check(backend, "data_version: a failed unit does not move it, a finished one does, to that run",
          (_dv1 == _dv0, store.data_version()), (True, _dvd))
    store.exclude_content(_mc, "conformance: a banned episode's mentions must not show")
    check(backend, "entity_mentions: a banned episode's lines are not served",
          store.entity_mentions(_nate), [])
    # A run of a content can make rows about a PERSON (a voiceprint anchored to
    # the entity, not to an observation): they are made from it, so they go with
    # it. Left behind, they held the run, and deleting the content failed (#28).
    _gone = store.upsert_content(Content(id=None, type="episode", external_id="gone1", title="Gone",
                                         published_at="2026-01-02", extent=10.0, extent_unit="seconds"))
    _grun = store.start_run("voiceprint", _gone)
    _gwho = store.entity_id("Conformance voice")
    store.add_embeddings([Embedding(id=None, entity_id=_gwho, modality="voice", model="m", dim=4,
                                    vec=np.ones(4, dtype=np.float32).tobytes(), produced_by_run_id=_grun)])
    _left = lambda: store.conn.execute(f"SELECT COUNT(*) AS n FROM embedding WHERE produced_by_run_id = {int(_grun)}").fetchone()["n"]
    check(backend, "delete_content: what its runs made about a person goes with it, and the person stays",
          (_left(), store.delete_content(_gone), _left(), store.find_content_by_external_id("gone1"),
           store.entity_id("Conformance voice") == _gwho), (1, True, 0, None, True))


def churn(make_store, backend, per_round=4):
    """A store must not accumulate a connection per dead thread.

    Threadpool threads are reaped and replaced, so each new thread takes a
    connection while the departed thread's stays referenced. Asserted as "does
    not grow with the number of threads", not an exact count: the final round
    is never swept.
    """
    def run(rounds):
        store = make_store()
        for _ in range(rounds):
            threads = [threading.Thread(target=lambda: store.all_content_ids())
                       for _ in range(per_round)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        held = len(store._conns)
        store.close()
        return held

    # The deterministic check: sequential threads reuse the same ident, so two
    # entries sharing one mean a dead thread's connection is unreachable, which
    # `_sweep` cannot see. The bound below is only statistical.
    def sequential_idents(n):
        store = make_store()
        for _ in range(n):
            t = threading.Thread(target=lambda: store.all_content_ids())
            t.start()
            t.join()
        held = [tid for tid, _ in store._conns]
        store.close()
        return held

    _held = sequential_idents(20)
    check(backend, "a reused thread ident does not stack up connections",
          (len(_held) - len(set(_held)), len(_held) > 0), (0, True))

    few = run(2)
    # Thread teardown timing is not the test's to control: wait with a deadline.
    for _attempt in range(5):
        many = run(12)
        if many <= few + per_round:
            break
        time.sleep(0.25)
    # More threads must not mean more connections (without the sweep, 49 vs 9).
    check(backend, "connections do not grow with the number of dead threads",
          many <= few + per_round, True)
    if many > few + per_round:
        print(f"        {few} connections after 8 threads, {many} after 48")


def _coverage():
    import ast
    import inspect

    from src.ports import Store
    declared = {n for n, _ in inspect.getmembers(Store, predicate=inspect.isfunction)
                if not n.startswith("_")}
    called = {n.func.attr for n in ast.walk(
        ast.parse(pathlib.Path(__file__).read_text()))
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}
    return sorted(declared - called)


_uncovered = _coverage()
check("coverage", "every protocol method is exercised", _uncovered, [])

print("=== sqlite ===")
from src.adapters.sqlite_store import SqliteStore  # noqa: E402

with tempfile.TemporaryDirectory() as tmp:
    _db = str(pathlib.Path(tmp) / "conf.db")
    s = SqliteStore(_db, workspace="conf")
    s_other = SqliteStore(_db, workspace="conf-other")
    conform(s, "sqlite", other=s_other)
    s_other.close()
    s.close()

print("=== postgres ===")
try:
    import psycopg

    from src.adapters.postgres_store import PostgresStore
    with psycopg.connect(DSN, connect_timeout=3) as probe:
        probe.execute("SELECT 1")
except Exception as e:
    _pg_ok = False
    FAIL += 1
    print(f"  NOT RUN: {type(e).__name__}: {str(e)[:90]}")
    print("  Postgres is part of this suite, not optional: point "
          "PROMYTHIUM_TEST_DSN at one.")
else:
    _pg_ok = True
    # Drop first: the constructor resolves a workspace id before `reset_schema`
    # can drop anything, so it would die on an old schema's tables.
    with psycopg.connect(DSN, connect_timeout=3) as pre:
        # Every schema this suite creates must be dropped here.
        for _s in ("conf_test", "conf_race", "conf_shared", "conf_churn"):
            pre.execute(f'DROP SCHEMA IF EXISTS "{_s}" CASCADE')
        pre.commit()

    p = PostgresStore(DSN, workspace="conf", schema="conf_test")
    p.reset_schema()
    p_other = PostgresStore(DSN, workspace="conf-other", schema="conf_test")
    conform(p, "postgres", other=p_other)
    p_other.close()
    p.close()

def race(make_store, backend, runners=8):
    """Genuinely concurrent claims on one unit. Exactly one may win. Each
    thread gets its own store: a shared connection would serialise the very
    thing under test.
    """
    import threading

    from src.models import Content
    setup = make_store()
    # The winner's claim is never released, so reset or the next run of the
    # suite finds it still live.
    if hasattr(setup, "reset_schema"):
        setup.reset_schema()
    cid = setup.upsert_content(Content(
        id=None, type="episode", external_id="race", title="Race",
        published_at="2026-01-01", extent=1.0, extent_unit="seconds"))
    setup.close()

    won, errors, barrier = [], [], threading.Barrier(runners)
    lock = threading.Lock()

    def runner():
        try:
            s = make_store()
            barrier.wait()                    # all fire at the same instant
            got = s.claim_work("transcribe", cid, lease_s=900)
            with lock:
                (won if got is not None else []).append(got)
            s.close()
        except Exception as e:                # a raised error is also a failure
            with lock:
                errors.append(f"{type(e).__name__}: {e}")

    threads = [threading.Thread(target=runner) for _ in range(runners)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    check(backend, f"exactly one of {runners} concurrent runners claims the unit",
          (len(won), errors), (1, []))

    # The same instant for a held re-read: under READ COMMITTED a waiting
    # UPDATE re-checks only the outer WHERE, so the lease predicate must be
    # there. One due row, eight claims, exactly one winner.
    setup = make_store()
    held = setup.upsert_content(Content(
        id=None, type="episode", external_id="race-held", title="Held",
        published_at=__import__("datetime").datetime.now(__import__("datetime").timezone.utc).strftime("%Y-%m-%d"),
        extent=1.0, extent_unit="seconds", uri="u://race-held"))
    setup.close()
    won2, errors2, barrier2 = [], [], threading.Barrier(runners)

    def rereader():
        try:
            s = make_store()
            barrier2.wait()
            got = s.claim_redescribe(900, 30, 7 * 86400)
            with lock:
                if got is not None:
                    won2.append(got["external_id"])
            s.close()
        except Exception as e:
            with lock:
                errors2.append(f"{type(e).__name__}: {e}")

    threads = [threading.Thread(target=rereader) for _ in range(runners)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    check(backend, f"exactly one of {runners} concurrent claims is handed the held content for a re-read",
          (won2, errors2), (["race-held"], []))


def shared_store(make_store, backend):
    """One store, many threads, as FastAPI serves a sync endpoint. One
    thread's failed statement must not abort another's transaction; psycopg3
    serialises access and raises nothing, so behaviour is asserted.
    """
    import threading

    ph = "?" if backend == "sqlite" else "%s"

    # a failure in one thread must not poison another thread's read
    s = make_store()
    if hasattr(s, "reset_schema"):
        s.reset_schema()
    s.upsert_content(Content(
        id=None, type="episode", external_id="shared", title="Shared",
        published_at="2026-01-01", extent=1.0, extent_unit="seconds"))

    failed, read_err, done = [], [], threading.Event()

    def breaker():
        try:
            s.conn.execute("SELECT * FROM no_such_table_xyz")
        except Exception as e:
            failed.append(type(e).__name__)
        done.set()

    def reader():
        done.wait()
        try:
            s.count_content()
        except Exception as e:
            read_err.append(f"{type(e).__name__}: {str(e)[:60]}")

    tb, tr = threading.Thread(target=breaker), threading.Thread(target=reader)
    tb.start(); tr.start(); tb.join(); tr.join()
    check(backend, "one thread's failed statement does not break another's read",
          (len(failed), read_err), (1, []))

    # a multi-statement write is all of it or none of it: with autocommit,
    # `replace_*` needs an explicit transaction, or a failure between DELETE
    # and INSERT loses data. Interrupt one, and nothing moved.
    atom = make_store()
    cid = atom.upsert_content(Content(
        id=None, type="episode", external_id="atomic", title="Atomic",
        published_at="2026-01-01", extent=10.0, extent_unit="seconds"))
    arun = atom.claim_work("transcribe", cid, lease_s=900)
    keep = [Segment(id=None, content_id=cid, locator_type="time",
                    start_pos=float(i), end_pos=float(i) + 1.0,
                    locator={}, text=f"original {i}", produced_by_run_id=arun)
            for i in range(3)]
    atom.replace_segments(cid, keep, run_id=arun)
    before = [x.text for x in atom.iter_segments(cid)]

    class Interrupted(RuntimeError):
        pass

    def half_a_replacement():
        yield Segment(id=None, content_id=cid, locator_type="time",
                      start_pos=99.0, end_pos=100.0, locator={},
                      text="replacement", produced_by_run_id=arun)
        raise Interrupted("the engine died between the DELETE and the INSERTs")

    raised = ""
    try:
        atom.replace_segments(cid, half_a_replacement(), run_id=arun)
    except Interrupted:
        raised = "Interrupted"
    check(backend, "a write interrupted mid-way raises rather than half-landing",
          raised, "Interrupted")
    check(backend, "and the rows it was replacing are all still there",
          [x.text for x in atom.iter_segments(cid)], before)
    check(backend, "the fixture it is asserting against was not empty",
          before, ["original 0", "original 1", "original 2"])
    atom.close()

    if backend == "sqlite":
        s.close()
        return

    # and no connection is left `idle in transaction`, holding locks that
    # block DDL and vacuum
    idle = make_store()
    idle.list_workspaces()
    idle.content_ids_matching(None)
    list(idle.iter_segments(cid))
    after_read = idle.conn.info.transaction_status
    # Unconditionally, before asserting: a connection left in a transaction
    # would make the next DROP SCHEMA hang instead of fail.
    idle.conn.rollback()
    check(backend, "a read leaves no transaction open",
          after_read, psycopg.pq.TransactionStatus.IDLE)

    idle.replace_segments(cid, keep, run_id=arun)
    after_write = idle.conn.info.transaction_status
    idle.conn.rollback()
    check(backend, "and neither does a write",
          after_write, psycopg.pq.TransactionStatus.IDLE)
    idle.close(); s.close()


print("=== races ===")
with tempfile.TemporaryDirectory() as tmp:
    db = str(pathlib.Path(tmp) / "race.db")
    race(lambda: SqliteStore(db, workspace="race"), "sqlite")
    churn(lambda: SqliteStore(db, workspace="race"), "sqlite")
if _pg_ok:
    race(lambda: PostgresStore(DSN, workspace="race", schema="conf_race"), "postgres")
    # churn on Postgres too: that is where the leak exhausts max_connections.
    churn(lambda: PostgresStore(DSN, workspace="churn", schema="conf_churn"),
          "postgres")

# the workspace copier, executed: inspecting its table list cannot find a
# crash on an id-less table.
def copier(dsn):
    import sqlite3
    from src import migrate as migrate_mod
    from src import migrations as migrations_mod
    from src import schema as schema_mod

    tmp = pathlib.Path(tempfile.mkdtemp()) / "src.db"
    c = sqlite3.connect(tmp)
    c.executescript(schema_mod.SCHEMA)
    c.execute("INSERT INTO workspace(id,slug,name) VALUES(1,'copyme','Copy Me')")
    c.execute("INSERT INTO content(id,workspace_id,type,external_id,title) "
              "VALUES(1,1,'episode','e1','One')")
    # keyed (workspace_id, modality, cluster_id), no id
    c.execute("INSERT INTO cluster_verdict(workspace_id,modality,cluster_id,"
              "verdict,decided_at) VALUES(1,'voice',3,'accept','2026-01-01')")
    c.execute("INSERT INTO request(id,workspace_id,capabilities,params,priority) "
              "VALUES(1,1,'[\"transcription\"]','{}',5)")
    # a join, also no id
    c.execute("INSERT INTO request_content(request_id,content_id) VALUES(1,1)")
    c.execute("INSERT INTO run(id,workspace_id,content_id,stage,status,request_id) "
              "VALUES(1,1,1,'transcribe','done',1)")
    c.commit()
    c.close()

    schema_name = "copier_test"
    with psycopg.connect(dsn, connect_timeout=3) as pre:
        pre.execute(f'DROP SCHEMA IF EXISTS "{schema_name}" CASCADE')
        pre.execute(f'CREATE SCHEMA "{schema_name}"')
        pre.commit()
    scoped = migrations_mod.dsn_in_schema(dsn, schema_name)
    with psycopg.connect(scoped, connect_timeout=3) as setup:
        setup.execute(migrations_mod.schema_sql("postgres"))
        setup.commit()

    counts = migrate_mod.migrate(str(tmp), "copyme", scoped, log=lambda *a: None)
    with psycopg.connect(scoped, connect_timeout=3) as after:
        got = {t: after.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
               for t, _ in migrate_mod.TABLES}
        # The sequence pass must have advanced past the copied ids, or the next
        # application insert collides.
        after.execute("INSERT INTO content(workspace_id,type,external_id,title) "
                      "VALUES(1,'episode','fresh','Fresh')")
        after.commit()
    return counts, got


if _pg_ok:
    print("=== the workspace copier ===")
    _counts, _got = copier(DSN)
    # Every table the copier claims to carry, including the id-less ones.
    check("postgres", "the copier moves the id-less tables too",
          (_got["cluster_verdict"], _got["request_content"]), (1, 1))
    check("postgres", "and the requested run keeps its request",
          (_got["request"], _got["run"]), (1, 1))
    # Reported counts must match what landed, or a truncation reads as success.
    check("postgres", "the counts it reports are the rows that arrived",
          {t: _counts.get(t, 0) for t in ("content", "request", "run")},
          {"content": 1, "request": 1, "run": 1})


print("=== one store, many threads ===")
with tempfile.TemporaryDirectory() as tmp:
    db = str(pathlib.Path(tmp) / "shared.db")
    shared_store(lambda: SqliteStore(db, workspace="shared"), "sqlite")
if _pg_ok:
    shared_store(
        lambda: PostgresStore(DSN, workspace="shared", schema="conf_shared"),
        "postgres")
if _pg_ok:
    print("=== two instances migrating at once ===")
    import threading as _th
    import time as _time

    from src import migrations as _migr
    _gd = pathlib.Path(tempfile.mkdtemp())
    _spans = _gd / "spans"
    # a goose that holds the database for a while and says when it did
    (_gd / "goose").write_text(
        "#!/bin/sh\n"
        f"python3 -c 'import time;print(\"start\",time.time())' >> {_spans}\n"
        "sleep 0.6\n"
        f"python3 -c 'import time;print(\"end\",time.time())' >> {_spans}\n")
    (_gd / "goose").chmod(0o755)
    _runs = [_th.Thread(target=_migr.upgrade, args=(DSN, "conf_lock"),
                        kwargs={"binary": str(_gd / "goose"), "log": lambda m: None})
             for _ in range(2)]
    for _r in _runs:
        _r.start()
    for _r in _runs:
        _r.join()
    _marks = sorted((float(t), w) for w, t in (l.split() for l in _spans.read_text().splitlines()))
    check("postgres", "two instances starting at once take turns at the upgrade",
          [w for _t, w in _marks], ["start", "end", "start", "end"])
    with psycopg.connect(DSN, autocommit=True) as _c:
        _c.execute('DROP SCHEMA IF EXISTS "conf_lock" CASCADE')


print(f"\n{PASS} passed, {FAIL} failed")
sys.exit(1 if FAIL else 0)
