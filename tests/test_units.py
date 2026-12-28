"""Unit tests for the pure logic, runnable without a test framework:

    ./venv/bin/python tests/test_units.py

Covers only functions that need no database, no model and no network: the
arithmetic where a mistake is silent.
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pathlib  # noqa: E402
import numpy as np  # noqa: E402

from src.adapters.sqlite_store import _decode_vec  # noqa: E402
from src.scheduler import (AFTER, BY_CAPABILITY, DERIVATIONS, ENGINE,  # noqa: E402
                           HOST_BY_NAME, LEDGER_SCOPE, RETENTION, Scheduler,
                           Scope, dependents, expand)
from promythium_engine.faces import CROP_SIZE, TEMPLATE, quality  # noqa: E402
from src.stages.build_prints import era_of  # noqa: E402
from src.stages.base import StageContext  # noqa: E402
from promythium_engine.faces import _iou, body_from_face  # noqa: E402
from src.stages.link_identities import solo_spans  # noqa: E402

PASS = FAIL = 0


def check(name, got, want):
    global PASS, FAIL
    if got == want:
        PASS += 1
    else:
        FAIL += 1
        print(f"  FAIL {name}\n       got  {got}\n       want {want}")


def close(name, got, want, tol=1e-6):
    global PASS, FAIL
    if abs(got - want) <= tol:
        PASS += 1
    else:
        FAIL += 1
        print(f"  FAIL {name}: got {got}, want {want} (+-{tol})")


check("solo: single track", solo_spans([(0, 10, "a")]), [(0, 10, "a")])
check("solo: disjoint", solo_spans([(0, 5, "a"), (6, 10, "b")]),
      [(0, 5, "a"), (6, 10, "b")])
check("solo: total overlap yields nothing",
      solo_spans([(0, 10, "a"), (0, 10, "b")]), [])
check("solo: partial overlap", solo_spans([(0, 10, "a"), (4, 20, "b")]),
      [(0, 4, "a"), (10, 20, "b")])
check("solo: nested", solo_spans([(0, 20, "a"), (5, 10, "b")]),
      [(0, 5, "a"), (10, 20, "a")])
# keys must be per-track: keyed by cluster, the second track vanished
check("solo: two tracks of one person",
      solo_spans([(0, 10, "a"), (5, 15, "b")]), [(0, 5, "a"), (10, 15, "b")])
check("solo: three overlapping",
      solo_spans([(0, 10, "a"), (2, 4, "b"), (6, 8, "c")]),
      [(0, 2, "a"), (4, 6, "a"), (8, 10, "a")])
check("solo: zero-length ignored", solo_spans([(5, 5, "a"), (0, 3, "b")]),
      [(0, 3, "b")])

v = np.linspace(-1, 1, 64).astype(np.float32)
check("decode: fp32 dim", _decode_vec(v.tobytes(), 64).shape, (64,))
check("decode: fp32 exact", np.array_equal(_decode_vec(v.tobytes(), 64), v), True)
half = _decode_vec(v.astype(np.float16).tobytes(), 64)
check("decode: fp16 dim", half.shape, (64,))
check("decode: fp16 promoted to float32", half.dtype, np.dtype("float32"))
close("decode: fp16 within half precision", float(np.abs(half - v).max()), 0.0, 1e-3)

check("era: mid bucket", era_of("2017-05-01", 3), "2016-2018")
check("era: boundary", era_of("2018-12-31", 3), "2016-2018")
check("era: next bucket", era_of("2019-01-01", 3), "2019-2021")
check("era: missing date", era_of(None, 3), "unknown")
check("era: unparseable", era_of("not-a-date", 3), "unknown")

check("iou: identical", _iou((0, 0, 10, 10), (0, 0, 10, 10)), 1.0)
check("iou: disjoint", _iou((0, 0, 10, 10), (20, 20, 30, 30)), 0.0)
close("iou: half overlap", _iou((0, 0, 10, 10), (5, 0, 15, 10)), 1 / 3)

body = body_from_face(40, 10, 60, 30, 200, 200)
check("body: wider than the face", body[2] - body[0] > 60 - 40, True)
check("body: extends below the face", body[3] > 30, True)
check("body: clamped to the frame", body[2] <= 200 and body[3] <= 200, True)

frontal = quality([[40, 50], [60, 50], [50, 60], [42, 70], [58, 70]], (0, 0, 100, 100))
turned = quality([[40, 50], [60, 50], [58, 60], [42, 70], [58, 70]], (0, 0, 100, 100))
check("quality: frontal beats turned", frontal > turned, True)
check("quality: scales with face height",
      quality([[40, 50], [60, 50], [50, 60], [42, 70], [58, 70]], (0, 0, 100, 200))
      > frontal, True)

check("template: five points at crop size", TEMPLATE.shape, (5, 2))
check("template: fits the crop",
      bool(TEMPLATE.max() < CROP_SIZE and TEMPLATE.min() > 0), True)

# Getting this rule wrong renames people rather than erroring.
from src.gallery import qualifies  # noqa: E402

ANY = {"min_appearances": 3, "min_total_extent": 300, "rule": "any"}
ALL = {"min_appearances": 3, "min_total_extent": 300, "rule": "all"}


def _e(appearances=0, extent=0.0, override=None):
    return {"entity_id": 1, "appearances": appearances, "extent": extent,
            "gallery_override": override}


check("gallery: any -> appearances alone qualifies", qualifies(_e(3, 0), ANY), True)
check("gallery: any -> extent alone qualifies", qualifies(_e(0, 300), ANY), True)
check("gallery: any -> neither is out", qualifies(_e(2, 299), ANY), False)
check("gallery: all -> needs both", qualifies(_e(3, 0), ALL), False)
check("gallery: all -> both present", qualifies(_e(3, 300), ALL), True)
check("gallery: thresholds are inclusive", qualifies(_e(3, 0), ALL) is False
      and qualifies(_e(3, 300), ALL) is True, True)
# override wins in BOTH directions; forcing OUT is the half that gets forgotten
check("gallery: override forces in", qualifies(_e(0, 0, 1), ANY), True)
check("gallery: override forces OUT", qualifies(_e(99, 9999, 0), ANY), False)
check("gallery: no override falls through to the rule",
      qualifies(_e(99, 9999, None), ANY), True)


# Every meilisearch write returns a task id and is processed later; unwaited, a
# FAILED write was reported as a count and left the index empty.
from src.adapters.search_meili import MeiliSearchIndex  # noqa: E402


class _FakeMeili(MeiliSearchIndex):
    def __init__(self, task_states):
        self.url, self.api_key, self.index = "http://fake", "", "segments-t"
        self._states, self.calls = list(task_states), []

    def _call(self, method, path, payload=None):
        self.calls.append((method, path))
        if path.startswith("/tasks/"):
            return {"status": self._states.pop(0), "type": "documentAddition",
                    "error": {"code": "index_primary_key_multiple_candidates_found",
                              "message": "could not infer"}}
        return {"taskUid": 1}


_m = _FakeMeili(["enqueued", "processing", "succeeded"])
_m._wait({"taskUid": 1})
check("meili: _wait polls until the task leaves the queue",
      sum(1 for c in _m.calls if c[1] == "/tasks/1"), 3)

_m = _FakeMeili(["failed"])
try:
    _m._wait({"taskUid": 1})
    check("meili: a failed task raises", "returned", "RuntimeError")
except RuntimeError as e:
    check("meili: a failed task raises",
          "index_primary_key_multiple_candidates_found" in str(e), True)

check("meili: a response with no task is passed through",
      _FakeMeili([])._wait({"hits": []}), {"hits": []})
check("meili: upsert counts only what a task confirmed",
      _FakeMeili(["succeeded"]).upsert([{"observation_id": 1}]), 1)


# `add` must write content rows and NO run: a run row named `ingest` tells the
# planner the fetch already happened, so the content is never downloaded.
from src import catalog  # noqa: E402


class _Item:
    def __init__(self, i):
        self.external_id, self.uri = f"vid{i}", f"https://y/{i}"
        self.title, self.published_at, self.duration_s = f"Ep {i}", "2026-01-01", 60.0
        self.metadata = {"chapters": []}
        self.content_type = None


class _FakeSource:
    # REQUIRED by ports.Source; without it the fallback check below tests a
    # hardcoded default instead
    content_type = "episode"

    def handles(self, uri): return True
    def collection_for(self, uri): return "COLL"
    def resolve(self, uri, limit=None): return [_Item(i) for i in range(limit or 3)]


class _CatalogStore:
    def __init__(self): self.contents, self.runs, self.collections = [], [], []
    def upsert_collection(self, c): self.collections.append(c); return 7
    def upsert_content(self, c): self.contents.append(c); return len(self.contents)
    def start_run(self, *a, **k): self.runs.append(a); return 1
    def finish_run(self, *a, **k): pass


_cs = _CatalogStore()
_r = catalog.add(_cs, [_FakeSource()], "https://y/chan", limit=2)
check("catalog: writes one content row per resolved item", len(_cs.contents), 2)
check("catalog: RECORDS NO RUN", _cs.runs, [])
check("catalog: attaches the collection", _cs.contents[0].collection_id, 7)
check("catalog: returns data, not text", [i["external_id"] for i in _r["items"]],
      ["vid0", "vid1"])
check("catalog: content carries the source metadata",
      _cs.contents[0].metadata, {"chapters": []})

# Most specific wins: caller, then item, then the source's own default.
check("catalog: falls back to the source's declared type",
      _cs.contents[0].type, "episode")


class _FilmSource(_FakeSource):
    content_type = "film"


_cs2 = _CatalogStore()
catalog.add(_cs2, [_FilmSource()], "https://y/x", limit=1)
check("catalog: a source that makes films is not writing episodes",
      _cs2.contents[0].type, "film")

_cs3 = _CatalogStore()
catalog.add(_cs3, [_FilmSource()], "https://y/x", limit=1, content_type="comic_issue")
check("catalog: the caller overrides the source", _cs3.contents[0].type,
      "comic_issue")


class _MixedItem(_Item):
    def __init__(self, i):
        super().__init__(i)
        self.content_type = "book" if i == 0 else None


class _MixedSource(_FakeSource):
    content_type = "film"

    def resolve(self, uri, limit=None):
        return [_MixedItem(i) for i in range(limit or 3)]


_cs4 = _CatalogStore()
catalog.add(_cs4, [_MixedSource()], "https://y/x", limit=2)
# One URI can resolve to a mixture.
check("catalog: an item overrides the source, per item",
      [c.type for c in _cs4.contents], ["book", "film"])
# A source with no content_type at all must still work.
_cs5 = _CatalogStore()
catalog.add(_cs5, [_FakeSource()], "https://y/x", limit=1)
check("catalog: a source declaring nothing still catalogues",
      _cs5.contents[0].type, "episode")
try:
    catalog.add(_cs, [], "gopher://nope")
    check("catalog: unhandled uri raises", "returned", "LookupError")
except LookupError:
    check("catalog: unhandled uri raises", "LookupError", "LookupError")


# `-skip_frame` after `-i` is an OUTPUT option: ffmpeg ignores it, exits 0, and
# decodes every frame at full cost.
from promythium_engine.media import decode_cmd  # noqa: E402

_cmd = decode_cmd("v.mp4", 1.0, 1280, 720, "bidir")
check("decode_cmd: skip_frame precedes -i",
      _cmd.index("-skip_frame") < _cmd.index("-i"), True)
check("decode_cmd: skip_frame carries its value",
      _cmd[_cmd.index("-skip_frame") + 1], "bidir")
check("decode_cmd: absent when not asked",
      "-skip_frame" in decode_cmd("v.mp4", 1.0, 1280, 720), False)
check("decode_cmd: absent when empty, so config can disable it",
      "-skip_frame" in decode_cmd("v.mp4", 1.0, 1280, 720, ""), False)
check("decode_cmd: samples at the requested rate and size",
      "fps=1.0,scale=1280:720" in _cmd, True)


# A face alone on screen during a played-back clip saturates solo-share; size,
# not confidence, separates a participant from footage.
from src.stages.link_identities import face_height  # noqa: E402

check("face_height: from a bbox", face_height({"bbox": [10, 20, 110, 220]}), 200.0)
check("face_height: no locator", face_height(None), None)
check("face_height: no bbox", face_height({"body": [0, 0, 10, 10]}), None)
check("face_height: malformed bbox", face_height({"bbox": [1, 2, 3]}), None)


# run.stage values are frozen vocabulary: the edges are ledger names.
check("graph: every dependency is a ledger name something can write",
      [(n, d) for n, after in AFTER.items() for d in after
       if d not in LEDGER_SCOPE], [])
check("graph: engine stages, derivations, acquisition, describe and label never collide",
      len(LEDGER_SCOPE),
      len(ENGINE) + len(DERIVATIONS) + 4)  # + retain + ingest + describe + label
# retention destroys the source video, so every capability that reads video
# must be declared in its `after`: ordering alone must never protect them
check("graph: retention waits for the video readers",
      [s for s in ("frames", "transcribe", "diarize", "detect_faces")
       if s not in RETENTION.after], [])
check("graph: dependents() is transitive",
      "attribute" in dependents("ingest"), True)
# Declaration order is the tie-break at equal priority: audio before video,
# expensive enrichment last.
_cap_pos = {e.capability: i for i, e in enumerate(ENGINE)}
check("graph: the speech path outranks the video path",
      max(_cap_pos["transcription"], _cap_pos["diarization"])
      < min(_cap_pos["keyframes"], _cap_pos["faces"]), True)
# An OCR re-run costs a re-index and nothing more.
check("graph: the expensive leaves are leaves, or feed only their own cheap index",
      (dependents("embed_frames"), dependents("ocr_frames")), ([], ["index_onscreen"]))
# A re-division touches neither a reading nor its vector, so only a reading
# landing changes what `embed_sections` embeds.
check("graph: section vectors follow readings, and readings alone",
      ("sections" in AFTER["embed_sections"], "readings" in AFTER["embed_sections"]), (False, True))
# A label re-runs attribute through build_prints; it must not reach the cut.
check("graph: segment is cut from transcribe and diarize alone",
      ("segment" in HOST_BY_NAME, AFTER["segment"]), (True, ("transcribe", "diarize")))
check("graph: attribute names segments; it does not cut them",
      (AFTER["attribute"], "attribute" in dependents("build_prints")), (("segment",), True))
check("graph: text vectors and divisions follow the cut, not the names",
      ("attribute" in AFTER["embed"], "segment" in AFTER["embed"],
       "attribute" in AFTER["sections"], "segment" in AFTER["sections"]), (False, True, False, True))
check("graph: the keyword index and the analysis still follow the names, which they carry",
      ("attribute" in AFTER["index"], "attribute" in AFTER["analyze"]), (True, True))
check("graph: every derivation is content or corpus scoped",
      [w.stage for w in DERIVATIONS if w.scope not in (Scope.CONTENT,
                                                       Scope.CORPUS)], [])
check("graph: label is a ledger name, never a unit",
      "label" in HOST_BY_NAME or "label" in {e.stage for e in ENGINE}, False)


# A corpus derivation must wait for EVERY dependency, not just the newest one
# that has run.
class _FakeStore:
    def __init__(self, runs, content_ids=(1, 2), requests=(), contents=None,
                 failed=(), types=None, human=None, artefacts=(), marked=(),
                 coverage=None, sources=(), metadata=None):
        self._runs, self._ids = runs, list(content_ids)
        #: `keep_video` is read by acquisition. Empty by default.
        self._metadata = dict(metadata or {})
        self._human = human or {}
        self._requests = list(requests)
        self._contents = contents or {}
        self._failed = list(failed)
        #: a source's capabilities start never-run work, like a request. Empty
        #: by default, so the other checks measure the request path.
        self._sources = list(sources)
        # Default `episode`, which carries every medium: a fake that refused
        # video work would change what the graph checks measure.
        self._types = types or {cid: "episode" for cid in self._ids}
        self._artefacts = set(artefacts or ())
        self._marked = set(marked or ())
        #: {content: share of its speech already named}. None means a store
        #: without the read, which the scheduler must survive.
        self._coverage = coverage


    def workspace_metadata(self):
        return dict(self._metadata)

    def coverage_by_content(self, settled_only=True):
        if self._coverage is None:
            raise AssertionError("asked for coverage with no bar configured")
        return dict(self._coverage)

    def titles_for(self, content_ids):
        #: `_by_content` reads through `.get`
        return {int(c): {"external_id": f"vid{int(c)}", "title": f"Work {int(c)}"}
                for c in content_ids}

    def content_ids_with_evidence(self, evidence_type):
        return set(self._artefacts) if evidence_type == "keyframe" else set()

    def content_ids_marked(self, key):
        from src.models import RECUT_KEY as _RK
        return set(self._marked) if key == _RK else set()


    def content_types(self):
        return dict(self._types)

    def completed_runs(self):
        return self._runs

    def all_content_ids(self):
        self.content_id_reads = getattr(self, "content_id_reads", 0) + 1
        return self._ids

    def failed_runs(self):
        return self._failed

    def list_sources(self, include_paused=True):
        return list(self._sources)

    def list_requests(self, limit=50):
        return [dict(r) for r in self._requests[:limit]]

    def get_request(self, request_id):
        return next((dict(r) for r in self._requests
                     if r["id"] == request_id), None)

    def get_content(self, content_id):
        got = self._contents.get(content_id)
        if got is not None:
            return got
        if content_id in self._ids:
            return type("C", (), {"id": content_id, "media_path": "/m.mp4",
                                  "uri": "u://x", "external_id": f"x{content_id}",
                                  "title": None, "extent": None})()
        return None


    def latest_human_touch(self, modality):
        return self._human.get(modality)


def _host_ready(runs):
    return {w.stage for w in Scheduler(_FakeStore(runs)).host_ready()}


# pinned: `_FakeStore` is redefined further down for other checks
_PlanFakeStore, _PlanScheduler = _FakeStore, Scheduler


# cluster_faces NEVER run -> link_identities must not be offered: it reads
# clusters that do not exist yet
_runs = [(1, "ingest", "2026-01-01T00:00:00"), (2, "ingest", "2026-01-01T00:00:00"),
         (1, "transcribe", "2026-01-01T00:01:00"), (2, "transcribe", "2026-01-01T00:01:00"),
         (1, "diarize", "2026-01-01T00:02:00"), (2, "diarize", "2026-01-01T00:02:00"),
         (1, "embed_faces", "2026-01-01T00:03:00"), (2, "embed_faces", "2026-01-01T00:03:00"),
         (1, "attribute", "2026-01-01T00:04:00"), (2, "attribute", "2026-01-01T00:04:00")]
check("scheduler: corpus derivation waits for a never-run dependency",
      "link_identities" in _host_ready(_runs), False)
check("scheduler: corpus derivation runs once all dependencies exist",
      "link_identities" in _host_ready(
          _runs + [(None, "cluster_faces", "2026-01-01T00:05:00")]),
      True)
from datetime import datetime as _dt, timezone as _tz  # noqa: E402
_dbr = _runs + [(None, "cluster", "2026-01-01T00:03:30")]
_dbr = [r for r in _dbr if r[1] != "cluster"] + [(None, "cluster", "2026-01-01T00:01:30")]  # cluster older than diarize
def _due(interval, at):
    s = Scheduler(_FakeStore(_dbr), corpus_min_interval_s=interval,
                  now=lambda: _dt(2026, 1, 1, *at, tzinfo=_tz.utc))
    return "cluster" in {w.stage for w in s.host_ready()}
check("scheduler: with no interval a stale corpus stage is offered at once", _due(0, (0, 5)), True)
check("scheduler: inside the interval the same stale stage is held back", _due(1800, (0, 20)), False)
check("scheduler: once the interval has lapsed it is offered", _due(1800, (0, 40)), True)
# A stage's own interval, when longer than the global one.
from src import scheduler as _sched_iv                       # noqa: E402
_wc_stage = next(w for w in _sched_iv.DERIVATIONS if w.stage == "word_counts")
_wcr = [(1, "attribute", "2026-01-01T03:00:00"), (1, "transcribe", "2026-01-01T00:00:00"),
        (None, "word_counts", "2026-01-01T01:00:00")]
def _wc_due(at):
    s = Scheduler(_FakeStore(_wcr), corpus_min_interval_s=1800,
                  now=lambda: _dt(2026, 1, 1, *at, tzinfo=_tz.utc))
    return "word_counts" in {w.stage for w in s.host_ready()}
check("scheduler: a stage's own interval holds past the global one, then lets it run",
      (_wc_stage.min_interval_s, _wc_due((3, 30)), _wc_due((7, 30))), (21600.0, False, True))
# A whole-archive stage waits for its inputs to stop landing; a review session,
# where nothing lands, IS quiet.
_SETTLE = {"cluster_faces": {"settle_s": 900, "max_stale_s": 21600}}
#: what ships: wait for quiet, no ceiling
_SHIPPED = {"cluster_faces": {"settle_s": 900, "modality": "face", "max_stale_s": 0}}
_arr = [(1, "embed_faces", "2026-01-01T00:30:00"),
        (None, "cluster_faces", "2026-01-01T00:00:00")]
def _clusters_due(at, settle=_SETTLE, runs=_arr, human=None):
    s = Scheduler(_FakeStore(runs, human=human), corpus_settle=settle,
                  now=lambda: _dt(2026, 1, 1, *at, tzinfo=_tz.utc))
    return "cluster_faces" in {w.stage for w in s.host_ready()}
check("scheduler: while its input is still landing, a whole-archive stage waits",
      _clusters_due((0, 35)), False)
check("scheduler: once the input has been quiet for settle_s it goes",
      _clusters_due((0, 46)), True)
# the ceiling: a backfill that never quite drains must not starve it forever;
# the input is landing right now, so only the ceiling can let it through.
_still = [(1, "embed_faces", "2026-01-01T06:30:00"),
          (None, "cluster_faces", "2026-01-01T00:00:00")]
check("scheduler: past max_stale_s it goes even while the input is still landing",
      _clusters_due((6, 31), runs=_still), True)
check("scheduler: and one minute before the ceiling, it still waits",
      _clusters_due((5, 59), runs=_still), False)
check("scheduler: with no ceiling it waits for the inflow to stop, however long",
      (_clusters_due((0, 35), settle=_SHIPPED, runs=_still),
       _clusters_due((6, 31), settle=_SHIPPED, runs=_still),
       _clusters_due((6, 46), settle=_SHIPPED, runs=_still)),
      (False, False, True))
# ...but a person is not an inflow to wait out: a human label since the last
# run releases it at once.
check("scheduler: a human label since the last run releases it, mid-backfill",
      (_clusters_due((6, 31), settle=_SHIPPED, runs=_still,
                     human={"face": "2026-01-01T03:00:00"}),
       _clusters_due((6, 31), settle=_SHIPPED, runs=_still,
                     human={"face": "2025-12-31T23:00:00"}),
       _clusters_due((6, 31), settle=_SHIPPED, runs=_still,
                     human={"voice": "2026-01-01T03:00:00"})),
      (True, False, False))
check("scheduler: a stage with no settle rule keeps chasing its input",
      _clusters_due((0, 35), settle={}), True)
# with no `max_stale_s` a stage that never ran would otherwise be held back for good
check("scheduler: a whole-archive stage that never ran is not held back either",
      (_clusters_due((0, 35), runs=[(1, "embed_faces", "2026-01-01T00:30:00")]),
       _clusters_due((0, 35), settle={"cluster_faces": {"settle_s": 900}},
                     runs=[(1, "embed_faces", "2026-01-01T00:30:00")])),
      (True, True))

check("scheduler: a corpus stage that never ran is not held back by the interval",
      "link_identities" in {w.stage for w in Scheduler(_FakeStore(_runs + [(None, "cluster_faces", "2026-01-01T00:05:00")]),
                                                        corpus_min_interval_s=1800, now=lambda: _dt(2026, 1, 1, 0, 6, tzinfo=_tz.utc)).host_ready()}, True)

# The corpus is asked for its content ids ONCE per plan. `describe` too: with
# only an ingest run nothing is plannable and this check would pass vacuously.
_counting = _FakeStore([(1, "ingest", "2026-01-01T00:00:00"), (1, "describe", "2026-01-01T00:00:00"),
                        (2, "ingest", "2026-01-01T00:00:00"), (2, "describe", "2026-01-01T00:00:00")])
_planned = Scheduler(_counting).host_ready()
check("scheduler: the content list is read once per plan, not per dependency",
      (getattr(_counting, "content_id_reads", 0), len(_planned) > 0),
      (1, True))

# A stored image is found by a KEY, never by globbing a directory: neither
# survives object storage.
from src import media as _media  # noqa: E402

check("media: a frame key is arithmetic over the sample interval",
      [_media.frame_key("demo", "abc", _media.frame_index(s, 5.0))
       for s in (0, 4, 60)],
      ["frames/demo/abc/000001.jpg", "frames/demo/abc/000002.jpg",
       "frames/demo/abc/000013.jpg"])
check("media: a crop key names the track and nothing else",
      _media.crop_key("demo", "abc", 7), "crops/demo/abc/00007.jpg")

#: The scheduler's fake, under a name the rest of the file cannot shadow.
_SchedStore = _FakeStore


class _MediaCfg:
    def __init__(self, url):
        self._url = url

    def section(self, name):
        return {"url": self._url} if name == "media" else {}


_KEY = "crops/demo/abc/00007.jpg"
check("media: unset means the api serves it, and no client learns which",
      (_media.url(_MediaCfg(""), "frames/demo/a/1.jpg"),
       _media.crop_url(_MediaCfg(""), "demo", "abc", 7, _KEY)),
      (None, "/api/demo/crop/abc/7"))
check("media: configured means the bucket serves it, api out of the path",
      (_media.url(_MediaCfg("https://cdn.x.com/"), "frames/demo/a/1.jpg"),
       _media.crop_url(_MediaCfg("https://cdn.x.com"), "demo", "abc", 7, _KEY)),
      ("https://cdn.x.com/frames/demo/a/1.jpg",
       "https://cdn.x.com/crops/demo/abc/00007.jpg"))
# A row with NO recorded key is not a bucket URL to guess: the api answers and
# 404s rather than redirecting to an object nobody uploaded.
check("media: no recorded key means the api answers, configured or not",
      _media.crop_url(_MediaCfg("https://cdn.x.com"), "demo", "abc", 7),
      "/api/demo/crop/abc/7")
check("media: a frame is addressed from the interval, not from a lookup",
      (_media.frame_url(_MediaCfg("https://cdn.x.com"), "demo", "abc", 37.0, 5.0),
       _media.frame_url(_MediaCfg(""), "demo", "abc", 37.0, 5.0)),
      ("https://cdn.x.com/frames/demo/abc/000008.jpg", "/api/demo/frame/abc/37"))

# The product's own variable names come first; the rclone names stay readable
# second.
import os as _os  # noqa: E402

from src import storage as _storage  # noqa: E402

_saved = {k: _os.environ.pop(k, None) for k in (
    "PROMYTHIUM_STORAGE_ENDPOINT", "PROMYTHIUM_STORAGE_ACCESS_KEY_ID",
    "PROMYTHIUM_STORAGE_SECRET_ACCESS_KEY", "RCLONE_CONFIG_R2_ENDPOINT",
    "RCLONE_CONFIG_R2_ACCESS_KEY_ID", "RCLONE_CONFIG_R2_SECRET_ACCESS_KEY")}
try:
    check("storage: unset is unset, and that is a supported state",
          _storage._credentials(), ("", "", ""))
    _os.environ["RCLONE_CONFIG_R2_ENDPOINT"] = "https://vendor"
    check("storage: a storage vendor's own variable names are not read",
          _storage._credentials()[0], "")
    _os.environ["PROMYTHIUM_STORAGE_ENDPOINT"] = "https://new"
    check("storage: only the product's own are",
          _storage._credentials()[0], "https://new")
finally:
    for k, v in _saved.items():
        _os.environ.pop(k, None)
        if v is not None:
            _os.environ[k] = v


# A recording is not a keyframe: recordings belong in the PRIVATE bucket.
_saved_b = {k: _os.environ.pop(k, None) for k in
            ("PROMYTHIUM_STORAGE_BUCKET", "PROMYTHIUM_STORAGE_PRIVATE_BUCKET")}
try:
    _os.environ["PROMYTHIUM_STORAGE_BUCKET"] = "pub"
    # Unset must NOT mean the public bucket: that is how a forgotten variable
    # publishes the archive.
    check("storage: unset is empty, not the public bucket",
          (_storage.bucket(), _storage.private_bucket()), ("pub", ""))
    _os.environ["PROMYTHIUM_STORAGE_PRIVATE_BUCKET"] = "priv"
    check("storage: the recordings' bucket is not the public one",
          (_storage.bucket(), _storage.private_bucket()), ("pub", "priv"))
finally:
    for k, v in _saved_b.items():
        _os.environ.pop(k, None)
        if v is not None:
            _os.environ[k] = v


import importlib.util as _ilu  # noqa: E402
import tempfile as _tf  # noqa: E402

# engine work is NOT the host's to execute: nothing engine-shaped may come out
# of host_ready
check("scheduler: host_ready never offers engine work",
      sorted({w.stage for w in Scheduler(_FakeStore(
          [(1, "ingest", "2026-01-01T00:00:00")])).host_ready()}
          & {e.stage for e in ENGINE}), [])

# Re-attribution replaces segment ids, so an index trailing `attribute` drops
# hits it found and reports zero.
def _lag(runs):
    return Scheduler(_FakeStore(runs)).index_lag()


_indexed = [(1, "attribute", "2026-01-01T00:04:00"),
            (2, "attribute", "2026-01-01T00:04:00"),
            (1, "index", "2026-01-01T00:05:00"),
            (2, "index", "2026-01-01T00:05:00")]
check("scheduler: a current index has no lag", _lag(_indexed), 0)
check("scheduler: re-attribution puts the index behind",
      _lag(_indexed + [(1, "attribute", "2026-01-01T00:06:00")]), 1)
check("scheduler: a corpus-wide re-attribution counts every content",
      _lag(_indexed + [(1, "attribute", "2026-01-01T00:06:00"),
                       (2, "attribute", "2026-01-01T00:06:00")]), 2)
check("scheduler: a never-built index is behind",
      _lag([(1, "attribute", "2026-01-01T00:04:00")]), 1)
check("scheduler: lag is counted per content, not corpus-wide",
      _lag(_indexed + [(1, "attribute", "2026-01-01T00:06:00"),
                       (1, "index", "2026-01-01T00:07:00")]), 0)

# Reindexing must REPLACE a content's documents: re-attribution issues new
# segment ids, so without a delete the old ones survive as dead hits.
import tempfile as _tf  # noqa: E402
from src.adapters.search_fts import FtsSearchIndex  # noqa: E402

_ix = FtsSearchIndex(str(Path(_tf.mkdtemp()) / "fts.db"))
_docs = lambda ids, cid: [  # noqa: E731
    {"observation_id": i, "content_id": cid, "text": f"line {i}", "speaker": "E",
     "content_title": "T", "published_at": "2026-01-01", "start_pos": float(i),
     "external_id": "x"} for i in ids]
_ix.upsert(_docs(range(5), 1) + _docs(range(5, 10), 2))
_count = lambda: _ix.conn.execute(  # noqa: E731
    "SELECT COUNT(*) FROM segment_fts").fetchone()[0]
check("fts: delete_content drops only that content", (_ix.delete_content(1),
      _count())[1], 5)
_ix.upsert(_docs(range(100, 104), 1))
check("fts: a content reindexed under new ids does not duplicate",
      (_ix.delete_content(1), _ix.upsert(_docs(range(200, 204), 1)),
       _count())[2], 9)

# One SQLite `segment_fts` holds every workspace, so each row must carry its
# workspace.
_shared = str(Path(_tf.mkdtemp()) / "shared.db")
_alpha = FtsSearchIndex(_shared, "alpha")
_beta = FtsSearchIndex(_shared, "beta")
_alpha.upsert(_docs(range(3), 1))
_beta.upsert(_docs(range(3), 2))
check("fts: a search answers from its own workspace only",
      sorted({h.content_id for h in _alpha.query("line", limit=50)}), [1])
check("fts: the other workspace is still there to be found",
      sorted({h.content_id for h in _beta.query("line", limit=50)}), [2])
_beta.rebuild(_docs(range(10, 13), 2))
check("fts: one workspace's rebuild leaves the other's documents alone",
      len(_alpha.query("line", limit=50)), 3)
check("fts: a rebuild still replaces its own workspace's documents",
      sorted(h.observation_id for h in _beta.query("line", limit=50)), [10, 11, 12])
_beta.delete_content(1)
check("fts: delete_content cannot delete another workspace's content",
      len(_alpha.query("line", limit=50)), 3)
check("fts: documents() answers from its own workspace only",
      sorted(_beta.documents([0, 1, 10])), [10])

# A readings index deleted under a running service answers EMPTY and is
# recreated, not a 500.
from src.adapters.search_meili import MeiliSearchIndex as _MSI  # noqa: E402
from src.models import READINGS as _RD_PROJ  # noqa: E402
_gone = _MSI.__new__(_MSI)
_gone.url, _gone.api_key, _gone.projection, _gone.index = "http://x", "", _RD_PROJ, "readings-t"
_gone.ensured = 0
_gone._ensure_index = lambda: setattr(_gone, "ensured", _gone.ensured + 1)
_gone._call = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("meilisearch POST /indexes/readings-t/search: 404 index_not_found"))
try:
    _gone_out = (_gone.query("kiwi", {}, limit=5), _gone.documents([1, 2]), _gone.ensured)
except RuntimeError as _e:
    _gone_out = f"raised {_e}"
check("meili: a query against a missing index answers empty and recreates the index",
      _gone_out, ([], {}, 2))
_gone._call = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("meilisearch POST /indexes/readings-t/search: 500 boom"))
try:
    _gone.query("kiwi", {}, limit=5); check("meili: any other failure still raises", "swallowed", "RuntimeError")
except RuntimeError:
    check("meili: any other failure still raises", True, True)

# Both keyword backends take a PROJECTION; the readings one carries who was
# heard and who was seen in the span.
import sqlite3 as _sq3  # noqa: E402
from src.models import READINGS as _READINGS, SEGMENTS as _SEGMENTS  # noqa: E402

_rdb = str(Path(_tf.mkdtemp()) / "both.db")
_seg = FtsSearchIndex(_rdb, "demo")
_rd = FtsSearchIndex(_rdb, "demo", projection=_READINGS)
_rdoc = lambda sid, cid, reading, heard, seen=(): {  # noqa: E731
    "observation_id": sid, "content_id": cid, "reading": reading,
    "heard": list(heard), "seen": list(seen), "content_title": "T",
    "published_at": "2026-04-17", "start_pos": 10.0 * sid,
    "end_pos": 10.0 * sid + 9, "external_id": "x", "section_title": None}
_rd.upsert([
    _rdoc(1, 10, "AB opens the Quarterly PowerPoint and its feud with Kiwi Cabana.",
          ["AB", "Elias"], ["Kate"]),
    _rdoc(2, 10, "Elias and Hana play poker in a Vegas cabana.", ["Elias", "Hana"]),
    _rdoc(3, 11, "Dan reads donations; Kiwi Cabana responds to threats on screen.",
          ["Dan"]),
])
_seg.upsert(_docs(range(3), 10))
_rows = lambda ix, table: ix.conn.execute(  # noqa: E731
    f"SELECT COUNT(*) FROM {table}").fetchone()[0]
check("readings index: both projections live in one file, each in its own table",
      (_rows(_seg, "segment_fts"), _rows(_rd, "reading_fts")), (3, 3))
check("readings index: every word, any order, finds the stretches that name it",
      sorted(h.observation_id for h in _rd.query("cabana kiwi")), [1, 3])
# Two names keep a stretch where EITHER is heard.
check("readings index: a list of speakers keeps a stretch heard by either",
      sorted(h.observation_id for h in _rd.query("cabana", {"speaker": ["Dan", "Hana"]})), [2, 3])
# `["Hana"]`, not `["Dan"]`: doc 3's heard column IS the JSON text `["Dan"]`,
# so a substring match on the dumped list would pass by coincidence.
check("readings index: and one name in a list still narrows",
      sorted(h.observation_id for h in _rd.query("cabana", {"speaker": ["Hana"]})), [2])
# Kate is SEEN in doc 1 and heard nowhere
check("readings index: via=heard cannot find someone only on camera",
      sorted(h.observation_id for h in _rd.query("cabana", {"speaker": ["Kate"], "via": "heard"})), [])
check("readings index: via=seen finds who was on camera",
      sorted(h.observation_id for h in _rd.query("cabana", {"speaker": ["Kate"], "via": "seen"})), [1])
check("readings index: via=either is the union",
      sorted(h.observation_id for h in _rd.query("cabana", {"speaker": ["Kate", "Dan"], "via": "either"})), [1, 3])
check("readings index: a projection without seen answers nothing under via=seen",
      _seg.query("line", {"speaker": ["E"], "via": "seen"}), [])
# stopwords are not required of the document
check("readings index: a stopword in the query is not required of the document",
      sorted(h.observation_id for h in _rd.query("the quarterly to")), [1])
check("readings index: a query of only stopwords still asks for them",
      sorted(h.observation_id for h in _rd.query("the")), [1])
check("readings index: exact keeps its stopwords, so the phrase stays the phrase",
      sorted(h.observation_id for h in _rd.query("with kiwi cabana", mode="exact")), [1])
check("readings index: exact demands the phrase",
      sorted(h.observation_id for h in _rd.query("kiwi cabana", mode="exact")), [1, 3])
_h1 = _rd.query("quarterly")[0]
check("readings index: a hit names the reading observation",
      (_h1.observation_id, _h1.content_id), (1, 10))
check("readings index: the hit carries its document, lists decoded (#674)",
      (_h1.fields["heard"], _h1.fields["seen"], _h1.fields["content_title"]),
      (["AB", "Elias"], ["Kate"], "T"))
_rd.upsert([{**_rdoc(4, 12, "A caption-heavy stretch about Kiwi Cabana.", ["Dan"]),
             "on_screen": ['THE CLAW | Kiwi "Cabana" responds', "second line"]}])
check("readings index: on-screen lines survive pipes and quotes",
      _rd.query("caption-heavy")[0].fields["on_screen"],
      ['THE CLAW | Kiwi "Cabana" responds', "second line"])
_byid = _rd.documents([1, 4, 99])
check("readings index: documents() answers by reading id, and only for what it holds",
      sorted(_byid), [1, 4])
check("readings index: a fetched document is the indexed one, lists decoded",
      (_byid[4]["on_screen"], _byid[1]["heard"], _byid[1]["reading"].startswith("AB opens"),
       "workspace" in _byid[1]),
      (['THE CLAW | Kiwi "Cabana" responds', "second line"], ["AB", "Elias"], True, False))
check("readings index: documents() of nothing is nothing, and asks nothing",
      _rd.documents([]), {})
_rd.delete_content(12)
check("readings index: the hit's text is the reading",
      _h1.text.startswith("AB opens"), True)
check("readings index: the speaker filter reads who was HEARD in the span",
      sorted(h.observation_id for h in _rd.query("cabana", {"speaker": "Elias"})), [1, 2])
check("readings index: someone only SEEN does not pass the speaker filter",
      [h.observation_id for h in _rd.query("cabana", {"speaker": "Kate"})], [])
check("readings index: a name inside another name does not match",
      [h.observation_id for h in _rd.query("cabana", {"speaker": "Elia"})], [])
_rd.delete_content(10)
check("readings index: delete_content drops one content's readings only",
      [h.observation_id for h in _rd.query("cabana")], [3])
check("readings index: ...and leaves the segment projection alone",
      _rows(_seg, "segment_fts"), 3)
# A table of an older shape is rebuilt, not read.
_old = str(Path(_tf.mkdtemp()) / "old.db")
_oc = _sq3.connect(_old)
_oc.executescript("CREATE VIRTUAL TABLE reading_fts USING fts5(reading, "
                  "workspace UNINDEXED, reading_id UNINDEXED); "
                  "INSERT INTO reading_fts VALUES('x','demo',1);")
_oc.commit()
_oc.close()
_new = FtsSearchIndex(_old, "demo", projection=_READINGS)
check("readings index: a table of an older shape is rebuilt, not trusted",
      ("seen" in {r["name"] for r in
                  _new.conn.execute("PRAGMA table_info(reading_fts)")},
       _rows(_new, "reading_fts")), (True, 0))


class _RecMeili(MeiliSearchIndex):
    def __init__(self, projection):
        self.url, self.api_key = "http://fake", ""
        self.index, self.projection = f"{projection.name}-t", projection
        self.payloads = []

    def _call(self, method, path, payload=None):
        self.payloads.append((method, path, payload))
        if path.startswith("/tasks/"):
            return {"status": "succeeded"}
        if path.endswith("/search"):
            return {"hits": [{"observation_id": 7, "content_id": 1, "reading": "r",
                              "start_pos": 3.0, "heard": ["AB"],
                              "_rankingScore": 0.9}]}
        if path.endswith("/documents/fetch"):
            return {"results": [{"observation_id": i, "heard": ["AB"]}
                                for i in (payload.get("ids") or []) if i != 99]}
        if method == "GET":
            raise RuntimeError("404 index_not_found")
        return {"taskUid": 1}


_rm = _RecMeili(_READINGS)
_rm._ensure_index()
_p = lambda rec, pth, m=None: next(  # noqa: E731
    p for mm, pp, p in rec.payloads if pp.endswith(pth) and (m is None or mm == m))
check("meili readings: the index is keyed on the reading observation",
      _p(_rm, "/indexes", "POST")["primaryKey"], "observation_id")
check("meili readings: only the reading is searched",
      _p(_rm, "/settings")["searchableAttributes"], ["reading"])
check("meili: the index does not prefix-match the last term -- 'Dan' is not 'dangerous' (#849)",
      _p(_rm, "/settings").get("prefixSearch"), "disabled")

check("meili readings: who was heard is filterable",
      "heard" in _p(_rm, "/settings")["filterableAttributes"], True)
_mh = _rm.query("kiwi", {"speaker": "AB"})
check("meili readings: the speaker filter reads heard",
      _p(_rm, "/search")["filter"], 'heard = "AB"')
check("meili readings: a hit carries the reading's observation id",
      (_mh[0].observation_id, _mh[0].text), (7, "r"))
_rm.query("kiwi", {"speaker": 'A" OR heard = "B'})
check("meili: a quote in a speaker name stays inside the literal",
      _rm.payloads[-1][2]["filter"], 'heard = "A\\" OR heard = \\"B"')
_rm.query("kiwi", {"speaker": "Elias"})
check("meili: an ordinary name filters exactly as before", _rm.payloads[-1][2]["filter"], 'heard = "Elias"')
_rm.query("kiwi", {"speaker": ["AB", 'C" OR heard = "D']})
check("meili: a list of speakers is an IN of safe literals",
      _rm.payloads[-1][2]["filter"], 'heard IN ["AB", "C\\" OR heard = \\"D"]')
# the segments projection carries no `seen`, so it answers nothing under `seen`
# rather than everything
_rm.query("kiwi", {"speaker": ["Kate"], "via": "seen"})
check("meili: via=seen filters on who was on camera",
      _rm.payloads[-1][2]["filter"], 'seen IN ["Kate"]')
_rm.query("kiwi", {"speaker": ["Kate", "Dan"], "via": "either"})
check("meili: via=either is heard OR seen",
      _rm.payloads[-1][2]["filter"], '(heard IN ["Kate", "Dan"] OR seen IN ["Kate", "Dan"])')
check("meili: the readings index declares seen filterable",
      "seen" in _p(_rm, "/settings")["filterableAttributes"], True)
_segm = _RecMeili(_SEGMENTS)
_segm.query("kiwi", {"speaker": ["Kate"]})
check("meili: a projection with nobody on camera answers nothing under via=seen, not everything",
      (_segm.query("kiwi", {"speaker": ["Kate"], "via": "seen"}), _segm.payloads[-1][2]["filter"]),
      ([], 'speaker IN ["Kate"]'))
check("meili readings: the hit carries its document (#674)",
      _mh[0].fields["heard"], ["AB"])
# a projection without labels answers nothing
check("meili: the readings index declares its labels filterable",
      "activities" in _p(_rm, "/settings")["filterableAttributes"], True)
_rm.query("kiwi", {"activities": ["serious", 'news" OR activities = "x']})
check("meili: an activity filter is an IN of safe literals",
      _rm.payloads[-1][2].get("filter"), 'activities IN ["serious", "news\\" OR activities = \\"x"]')
check("meili: the segments projection has no labels, so an activity filter over it finds nothing",
      _segm.query("kiwi", {"activities": ["serious"]}), [])
from src.models import SEARCH_STOPWORDS  # noqa: E402
# stopwords: dropped from a words query CLIENT-SIDE, kept in exact, and NEVER
# set on the index.
_last = lambda rec, pth: [p for _, pp, p in rec.payloads if pp.endswith(pth)][-1]  # noqa: E731
# The index must carry NO stop words: Meilisearch applies them to phrase
# queries too, which silently undoes `exact`. Asserted as the exact empty list
# so a missing or None value cannot pass by being falsy.
check("meili: the index carries no stopwords, because they would break a phrase",
      _p(_rm, "/settings")["stopWords"], [])
check("meili: the words a phrase like \"we're in a bathhouse\" needs are exactly "
      "the ones the index must not strip",
      sorted(w for w in ("we", "in", "a") if w in SEARCH_STOPWORDS), ["a", "in", "we"])
_rm.query("in order to comprehend")
check("meili readings: the words query carries the words that count",
      _last(_rm, "/search")["q"], "order comprehend")
_rm.query("in order to comprehend", mode="exact")
check("meili readings: exact keeps the phrase whole",
      _last(_rm, "/search")["q"], '"in order to comprehend"')
_byid_m = _rm.documents([7, 99])
check("meili readings: documents() fetches by id in one request, not by filter",
      (_p(_rm, "/documents/fetch", "POST").get("ids"),
       "filter" in _p(_rm, "/documents/fetch", "POST")), ([7, 99], False))
check("meili readings: and keys what came back by the section id",
      (sorted(_byid_m), _byid_m.get(7, {}).get("heard")), ([7], ["AB"]))
# A projection with nobody in it: a speaker filter is an honest empty answer
# rather than an unfiltered one.
from src.models import ONSCREEN as _ONSCREEN  # noqa: E402
_om = _RecMeili(_ONSCREEN)
_om._ensure_index()
check("meili onscreen: keyed on the observation, searching the caption, no person attribute",
      (_p(_om, "/indexes", "POST")["primaryKey"], _p(_om, "/settings")["searchableAttributes"],
       _p(_om, "/settings")["filterableAttributes"]),
      ("observation_id", ["text"], ["published_at", "content_id"]))
check("meili onscreen: a speaker filter over captions answers nothing, and asks nothing",
      (_om.query("kiwi", {"speaker": "AB"}),
       any(pth.endswith("/search") for _, pth, _ in _om.payloads)), ([], False))
_of = FtsSearchIndex(_rdb, "demo", projection=_ONSCREEN)
_of.upsert([{"observation_id": 9, "content_id": 10, "external_id": "x", "content_title": "T",
             "published_at": "2026-04-17", "start_pos": 20.0, "end_pos": 25.0,
             "chapter": "Intro", "text": "KIWI CABANA responds"}])
check("fts onscreen: the caption is found, with its chapter",
      [(h.fields["observation_id"], h.fields["chapter"]) for h in _of.query("cabana")], [(9, "Intro")])
try:
    _of_sp = _of.query("cabana", {"speaker": "AB"})
except Exception as exc:                 # noqa: BLE001
    _of_sp = f"raised {type(exc).__name__}"
check("fts onscreen: a speaker filter over captions answers nothing",
      _of_sp, [])
_sm = _RecMeili(_SEGMENTS)
_sm._ensure_index()
check("meili segments: keyed on the speech observation and searching text only (#795)",
      (_p(_sm, "/indexes", "POST")["primaryKey"],
       _p(_sm, "/settings")["searchableAttributes"]), ("observation_id", ["text"]))

# Who was heard and who was only seen is merged by range with the same rule
# `span.context` uses per hit.
from src.stages.index_readings import documents as _rdocs  # noqa: E402


class _Obs:
    def __init__(self, a, b, text):
        self.start_pos, self.end_pos, self.text, self.evidence = a, b, text, {"words": len(text.split())}



class _ReadStore:
    def entity_names(self):
        return {1: "Elias", 2: "AB", 3: "Kate"}

    def entity_spans(self, cid, role="speaker", settled_only=False):
        return [(0.0, 50.0, 1, 0.9), (60.0, 80.0, 2, 0.8), (300.0, 310.0, 1, 0.9)]

    def observed_entities(self, cid, modality="face", role="present"):
        # touching is not overlapping, so Elias is not "seen" in the first section
        return [(10.0, 90.0, "Kate"), (100.0, 150.0, "Elias")]

    def observations_for(self, cid, modality="text", with_embedding=False):
        return [(_Obs(20.0, 21.0, "Kiwi Cabana responds | to \"threats\""), None, None),
                (_Obs(250.0, 251.0, "later"), None, None)]

    def chapters_for(self, cid):
        return []

    def divisions_for(self, cid):
        return [{"id": 1, "start_pos": 0.0, "end_pos": 100.0, "title": "Intro"},
                {"id": 2, "start_pos": 100.0, "end_pos": 200.0, "title": None},
                {"id": 3, "start_pos": 200.0, "end_pos": 320.0, "title": None}]

    def readings_for(self, cid):
        return [{"id": 5, "start_pos": 0.0, "end_pos": 100.0, "reading": "Elias opens."},
                {"id": 7, "start_pos": 200.0, "end_pos": 320.0, "reading": "   "}]


class _ReadContent:
    id, external_id, title, published_at = 42, "vid", "Ep", "2026-04-17"


_out = _rdocs(_ReadStore(), _ReadContent())
check("index_readings: a blank reading is not a document, and the key is the reading",
      [d["observation_id"] for d in _out], [5])
check("index_readings: the document says who was heard and who was only seen",
      (_out[0]["heard"], _out[0]["seen"]), (["Elias", "AB"], ["Kate"]))
check("index_readings: what was on screen in the span rides in the document (#674)",
      _out[0]["on_screen"], ['Kiwi Cabana responds | to "threats"'])
check("index_readings: the content and the span ride along",
      (_out[0]["content_id"], _out[0]["external_id"], _out[0]["content_title"],
       _out[0]["published_at"], _out[0]["section_title"], _out[0]["start_pos"],
       _out[0]["end_pos"], _out[0]["reading"]),
      (42, "vid", "Ep", "2026-04-17", "Intro", 0.0, 100.0, "Elias opens."))
check("index_readings: the chapter is in the document too, and a row written the old way still reads",
      (_out[0]["chapter"], __import__("src.adapters.search_fts", fromlist=["_list"])._list("|AB|Elias|"),
       __import__("src.adapters.search_fts", fromlist=["_list"])._list('["a|b"]')),
      (None, ["AB", "Elias"], ["a|b"]))


class _RedividedStore(_ReadStore):
    def readings_for(self, cid):
        # 50-150 is half under the current 0-100, so it is not published again;
        # 250-400 is the only account of 320-400, so it stays.
        return [{"id": 5, "start_pos": 0.0, "end_pos": 100.0, "reading": "Elias opens."},
                {"id": 8, "start_pos": 50.0, "end_pos": 150.0, "reading": "Old span, read over."},
                {"id": 9, "start_pos": 200.0, "end_pos": 320.0, "reading": "Current third."},
                {"id": 10, "start_pos": 250.0, "end_pos": 400.0, "reading": "Old tail."}]


check("index_readings: an old span's reading is not indexed where current divisions were read over it (#1359)",
      [d["observation_id"] for d in _rdocs(_RedividedStore(), _ReadContent())], [5, 9, 10])


class _EmbedCfg:
    def section(self, name):
        return {}


# the vectors publish what the index publishes, or `similar` shows a moment
# twice; every reading is over MIN_CHARS so only the rule can leave one out
class _LongRedivided(_RedividedStore):
    def readings_for(self, cid):
        return [{**r, "reading": r["reading"] + " " + "x" * 60} for r in super().readings_for(cid)]


from src.stages.embed_sections import payload as _spay  # noqa: E402
check("embed_sections: an old span's reading read over by current divisions gets no vector (#1359)",
      [x["id"] for x in _spay(_LongRedivided(), _EmbedCfg(), _ReadContent())["segments"]], [5, 9, 10])

# One document per OCR observation that carries text; other text observations
# and empty captions are not documents.
from src.stages.index_onscreen import documents as _odocs  # noqa: E402


class _OcrObs:
    def __init__(self, oid, a, b, kind, text):
        self.id, self.start_pos, self.end_pos = oid, a, b
        self.evidence_type, self.text, self.evidence = kind, text, {"words": len(text.split())}


class _OcrStore:
    def chapters_for(self, cid):
        return [{"start_pos": 0.0, "title": "Intro"}, {"start_pos": 100.0, "title": "The bit"}]

    def observations_for(self, cid, modality="text", with_embedding=False):
        return [(_OcrObs(1, 20.0, 25.0, "ocr", "  KIWI   CABANA responds "), None, None),
                (_OcrObs(2, 120.0, 125.0, "ocr", ""), None, None),
                (_OcrObs(3, 130.0, 135.0, "dialogue_tag", "not a caption"), None, None),
                (_OcrObs(4, 140.0, 145.0, "ocr", "BREAKING"), None, None)]


_od = _odocs(_OcrStore(), _ReadContent())
check("index_onscreen: one document per OCR observation with text",
      [d["observation_id"] for d in _od], [1, 4])
check("index_onscreen: the caption is whitespace-normalised and the chapter is the frame's",
      (_od[0]["text"], _od[0]["chapter"], _od[1]["chapter"]),
      ("KIWI CABANA responds", "Intro", "The bit"))
check("index_onscreen: the content and the span ride along",
      (_od[0]["content_id"], _od[0]["external_id"], _od[0]["content_title"],
       _od[0]["published_at"], _od[0]["start_pos"], _od[0]["end_pos"]),
      (42, "vid", "Ep", "2026-04-17", 20.0, 25.0))

# A word hit has no vector, so it cues the first line in the span carrying the
# words.
from src import span as _span  # noqa: E402

_segs = [{"start_pos": 10.0, "text": "we talked about cabanas in Vegas"},
         {"start_pos": 20.0, "text": "then Kiwi Cabana responded"},
         {"start_pos": 30.0, "text": "kiwi cabana again"}]
# `or {}` so a None return FAILS the check instead of crashing the file and
# hiding every check after it
_fm = lambda q, m: (_span.first_match(_segs, q, m) or {})  # noqa: E731
check("first_match: words cue the first line carrying every word",
      _fm("cabana kiwi", "words").get("seconds"), 20.0)
check("first_match: exact cues the phrase as typed",
      _fm("kiwi cabana", "exact").get("seconds"), 20.0)
check("first_match: exact does not accept the words out of order",
      _fm("cabana kiwi", "exact").get("seconds"), None)
# Whole words, not prefixes: "nate" must never cue "vaccinated".
check("first_match: a word matches whole, not by prefix",
      _fm("cabana", "words").get("seconds"), 20.0)
check("first_match: the cue carries who said it and whether that is confirmed (#1371)",
      {k: _span.first_match([{"start_pos": 5.0, "text": "kiwi cabana", "speaker": "AB", "speaker_verified": False}],
                            "kiwi", "words").get(k) for k in ("who", "who_verified")},
      {"who": "AB", "who_verified": False})
check("first_match: a word inside another word is not a match",
      _span.first_match([{"start_pos": 5.0, "text": "you need to be vaccinated"}], "nate", "words"), None)
_ww = _span.whole_word_regex
check("whole_word_regex: python -- the word, its possessive, and not the word inside another",
      [bool(__import__("re").search(_ww("Nate", "python"), t, __import__("re").I))
       for t in ("Nate, what", "nate's", "vaccinated", "unfortunately Nate")],
      [True, True, False, True])
check("whole_word_regex: a phrase ending in a sign asks for no boundary there",
      (_ww("100%", "python"), _ww("100%", "postgres")),
      (r"(?<!\w)100%", r"\m100%"))
check("whole_word_regex: postgres syntax carries the same boundaries, and a loose interior separator",
      _ww("kiwi cabana", "postgres"), r"\mkiwi\W*cabana\M")
check("whole_word_regex: a separator inside the phrase is loose -- 'B-Man' is 'B -Man' and 'B Man', not 'bowman'",
      [bool(__import__("re").search(_ww("B-Man", "python"), t, __import__("re").I))
       for t in ("B -Man, listen", "the B-Man", "hey B Man", "bowman street", "BMan")],
      [True, True, True, False, True])
check("prefilter_token: the longest word stands in for the phrase",
      (_span.prefilter_token("B-Man"), _span.prefilter_token("corby doll"), _span.prefilter_token("100%")),
      ("Man", "corby", "100"))
check("first_match: nothing carrying the words means no cue, not a wrong one",
      _span.first_match(_segs, "quarterly", "words"), None)
check("cue: a stopword in the query does not decide the line (#710)",
      (_fm("the kiwi to", "words") or {}).get("seconds"), (_fm("kiwi", "words") or {}).get("seconds"))
check("first_match: the cue carries the line",
      _fm("kiwi", "words").get("text"), "then Kiwi Cabana responded")

# Everything anchored in one content is read ONCE and asked per span.


class _Obs:
    def __init__(self, a, b, text):
        self.start_pos, self.end_pos, self.text, self.evidence = a, b, text, {"words": len(text.split())}


class _PresenceStore:
    def __init__(self):
        self.calls = []

    def entity_names(self):
        self.calls.append("names")
        return {1: "Elias", 2: "AB"}

    def entity_spans(self, cid, role="speaker", settled_only=False):
        self.calls.append("spans")
        return [(0.0, 50.0, 1, 0.9), (60.0, 80.0, 2, 0.8)]

    def observed_entities(self, cid, modality="face", role="present"):
        self.calls.append("faces")
        return [(10.0, 90.0, "Kate")]

    def observations_for(self, cid, modality="text", with_embedding=False):
        self.calls.append("text")
        return [(_Obs(5.0, 6.0, "THE CLAW"), None, None), (_Obs(70.0, 71.0, "  "), None, None)]

    def chapters_for(self, cid):
        self.calls.append("chapters")
        return [{"start_pos": 0.0, "end_pos": 60.0, "title": "Intro"},
                {"start_pos": 60.0, "end_pos": 120.0, "title": "The bit"}]


_ps = _PresenceStore()
_pr = _span.Presence(_ps, 7)
_c1, _c2 = _pr.context(0.0, 55.0), _pr.context(55.0, 120.0)
check("presence: the content is read once, however many spans ask",
      sorted(_ps.calls), ["chapters", "faces", "names", "spans", "text"])
check("presence: each span still gets its own answer",
      ([p["name"] for p in _c1["heard"]], [p["name"] for p in _c2["heard"]],
       [p["name"] for p in _c1["seen"]], [o["text"] for o in _c1["on_screen"]],
       _c2["on_screen"]),
      (["Elias"], ["AB"], ["Kate"], ["THE CLAW"], []))
check("presence: the same answer `context` gives for one span",
      _span.context(_PresenceStore(), 7, 0.0, 55.0), _c1)
check("presence: the chapter a position falls in, none before the first",
      (_pr.chapter(0.0), _pr.chapter(59.9), _pr.chapter(61.0), _pr.chapter(-1.0)),
      ("Intro", "Intro", "The bit", None))

# The readings index follows a re-division DIRECTLY: it must not queue behind a
# paid stage with nothing left to do.
check("graph: readings are indexed as words as well as vectors",
      "index_readings" in HOST_BY_NAME, True)
check("graph: the readings index follows a re-division directly (#624)",
      ("sections" in AFTER["index_readings"], "readings" in AFTER["index_readings"]),
      (True, True))
check("graph: the readings index is per content",
      HOST_BY_NAME["index_readings"].scope, Scope.CONTENT)
check("graph: a re-attribution re-indexes the readings, whose documents say who was heard (#674)",
      "attribute" in AFTER["index_readings"], True)
check("graph: person rollups are corpus work after attribution (#726)",
      ("entity_stats" in HOST_BY_NAME, HOST_BY_NAME["entity_stats"].scope, AFTER["entity_stats"]),
      (True, Scope.CORPUS, ("attribute",)))
check("graph: on-screen text is indexed as words, per content",
      (("index_onscreen" in HOST_BY_NAME), HOST_BY_NAME["index_onscreen"].scope),
      (True, Scope.CONTENT))
check("graph: the on-screen index follows the OCR pass and the chapters",
      sorted(AFTER["index_onscreen"]), ["chapters", "ocr_frames"])
_dorder = [w.stage for w in DERIVATIONS]
check("graph: the on-screen index is dispatched before the segment index",
      _dorder.index("index_onscreen") < _dorder.index("index"), True)
# Seconds of user-visible work must not queue behind minutes of re-indexing.
_host_order = [w.stage for w in DERIVATIONS]
check("graph: the readings index is dispatched before the segment index",
      _host_order.index("index_readings") < _host_order.index("index"), True)

# Merging lanes draws fewer rectangles; it must never inflate anybody's time.
_lane_rows = [(0.0, 2.0, "Elias"), (10.0, 13.0, "Elias"), (12.0, 20.0, "AB"),
              (30.0, 31.0, "Elias"), (0.0, 90.0, "Kate"), (5.0, 6.0, None)]
_L = _span.lanes(_lane_rows, gap_s=5.0)
check("lanes: one lane per named person, most time first",
      [l["name"] for l in _L], ["Kate", "AB", "Elias"])
check("lanes: runs farther apart than the gap stay apart",
      next(l for l in _L if l["name"] == "Elias")["spans"], [[0.0, 2.0], [10.0, 13.0], [30.0, 31.0]])
check("lanes: seconds sum the raw spans, not the merged ones",
      next(l for l in _L if l["name"] == "Elias")["seconds"], 6.0)
_L10 = _span.lanes(_lane_rows, gap_s=10.0)
check("lanes: a wider gap merges neighbours and keeps the time honest",
      (next(l for l in _L10 if l["name"] == "Elias")["spans"],
       next(l for l in _L10 if l["name"] == "Elias")["seconds"]),
      ([[0.0, 13.0], [30.0, 31.0]], 6.0))
check("lanes: a gap of exactly the threshold merges",
      _span.lanes([(0.0, 2.0, "A"), (7.0, 8.0, "A")], gap_s=5.0)[0]["spans"], [[0.0, 8.0]])
check("lanes: nobody unnamed gets a lane", [l["name"] for l in _L if not l["name"]], [])

from src.scheduler import Scheduler as _Sched  # noqa: E402


class _LagStore:
    def __init__(self, rows, excluded=()):
        self.rows, self.excluded = rows, set(excluded)

    def completed_runs(self):
        return self.rows

    def all_content_ids(self):
        return sorted({r[0] for r in self.rows if r[0] is not None} - self.excluded)


_lag = lambda rows: _Sched(_LagStore(rows)).readings_index_lag()  # noqa: E731
check("readings lag: read after its last indexing is behind",
      _lag([(1, "readings", "t2"), (1, "index_readings", "t1")]), 1)
check("readings lag: a re-division after indexing is behind with old readings",
      _lag([(1, "readings", "t1"), (1, "sections", "t3"), (1, "index_readings", "t2")]), 1)
check("readings lag: indexed after both is not behind",
      _lag([(1, "readings", "t1"), (1, "sections", "t1"), (1, "index_readings", "t2")]), 0)
check("readings lag: a content never read has nothing to index and is not behind",
      _lag([(2, "sections", "t9")]), 0)
_olag = lambda rows: _Sched(_LagStore(rows)).onscreen_index_lag()  # noqa: E731
check("onscreen lag: OCR'd after its last indexing is behind",
      _olag([(1, "ocr_frames", "t2"), (1, "index_onscreen", "t1")]), 1)
check("onscreen lag: never indexed is behind",
      _olag([(1, "ocr_frames", "t2"), (2, "ocr_frames", "t2"), (2, "index_onscreen", "t3")]), 1)
check("onscreen lag: indexed after the OCR pass is not behind, and no OCR is nothing to index",
      _olag([(1, "ocr_frames", "t1"), (1, "index_onscreen", "t2"), (3, "chapters", "t9")]), 0)
# an excluded content is never indexed, so counting it keeps the index "behind"
# for good
_ex = lambda f, rows: f(_LagStore(rows, excluded={2}))  # noqa: E731
check("lags: an excluded content is behind on nothing, in all three indexes",
      [_ex(lambda s: _Sched(s).index_lag(), [(1, "attribute", "t2"), (2, "attribute", "t2")]),
       _ex(lambda s: _Sched(s).readings_index_lag(), [(1, "readings", "t2"), (2, "readings", "t2")]),
       _ex(lambda s: _Sched(s).onscreen_index_lag(), [(1, "ocr_frames", "t2"), (2, "ocr_frames", "t2")])],
      [1, 1, 1])

# The shown time is the position; the link is a beat before it, and the
# fraction is kept.
from src import locator as _loc  # noqa: E402

_a = lambda pos, lead: int(_loc.action(  # noqa: E731
    uri="https://youtu.be/x", external_id="x", locator_type="seconds",
    position=pos, ref="r", lead=lead)["href"].split("t=")[1])
check("locator: the lead is the lead, not the lead plus a fraction",
      round(16133.97 - _a(16133.97, 1.0), 2), 0.97)
check("locator: a whole-second position leads by exactly the lead",
      16133.0 - _a(16133.0, 1.0), 1.0)
check("locator: the shown time still comes from the raw position",
      _loc.action(uri="https://youtu.be/x", external_id="x",
                  locator_type="seconds", position=16133.97, ref="r",
                  lead=1.0)["position"], "4:28:53")
check("locator: the lead never seeks before the start", _a(0.4, 1.0), 0)
check("locator: a non-time medium is untouched by the lead",
      _loc.action(uri="https://example.org/c", external_id="c",
                  locator_type="panel", position=12, ref="r",
                  lead=1.0)["position"], "panel 12")

# A word straddling a turn boundary belongs to whoever says most of it; the
# floor stops marginal words getting a confident wrong answer.
from src.stages.segment import resolvers, _smooth_named, build_segments  # noqa: E402
from src.stages.attribute import speakers_for  # noqa: E402

_spans = [(0.0, 10.0, "A", 1.0), (10.0, 20.0, "B", 1.0)]
_mid, _ov = resolvers(_spans, min_overlap=0.5)
check("assign: an interior word is unambiguous", _ov(9.0, 9.9)[1], "A")
check("assign: a word split evenly resolves to nobody", _ov(9.6, 10.4)[1], None)
check("assign: the word goes to whoever holds most of it", _ov(9.9, 10.7)[1], "B")
# the case that separates the rules: a word whose centre falls one side and
# whose mass the other
check("assign: overlap and midpoint disagree across a boundary",
      (_ov(9.4, 10.6)[1], _mid(0.5 * (9.4 + 10.6))[1]), (None, "B"))
check("assign: below the floor is unresolved, not guessed",
      resolvers(_spans, min_overlap=0.9)[1](9.5, 10.5)[1], None)

# _smooth_named is OFF by default and must stay a no-op when unconfigured.
_rows = [[0.0, 0.4, "a", 0, "A", 1.0], [0.5, 0.7, "b", 1, "B", 1.0],
         [0.8, 1.2, "c", 2, "A", 1.0]]
check("smooth_named: disabled by default",
      [r[4] for r in _smooth_named([r[:] for r in _rows], 0, 0)], ["A", "B", "A"])
check("smooth_named: absorbs a lone interloper when enabled",
      [r[4] for r in _smooth_named([r[:] for r in _rows], 1.0, 2)], ["A", "A", "A"])
_long = [[0.0, 0.4, "a", 0, "A", 1.0], [0.5, 3.0, "b", 1, "B", 1.0],
         [3.1, 3.5, "c", 2, "A", 1.0]]
check("smooth_named: leaves a run that is too long",
      [r[4] for r in _smooth_named([r[:] for r in _long], 1.0, 2)], ["A", "B", "A"])

# attribute writes two claims per named voice: the TURN's, at the print's own
# score, and the SEGMENT's. A human's turn keeps its human row.
from src.stages import attribute as _attr_mod  # noqa: E402
import types as _types  # noqa: E402


class _AttrStore:
    def __init__(self):
        self.written, self.cleared = [], []
    def observations_for(self, cid, modality="voice", with_embedding=True):
        o = lambda i, s, e, lab: _types.SimpleNamespace(id=i, start_pos=s, end_pos=e, local_label=lab)  # noqa: E731
        return [(o(1, 0.0, 1.0, "S0"), None, 7), (o(2, 1.0, 2.0, "S1"), np.array([0.0, 1.0], dtype=np.float32), None)]
    def iter_segments(self, cid):
        seg = lambda i, s, e, lab: _types.SimpleNamespace(id=i, start_pos=s, end_pos=e, locator={"voice": lab})  # noqa: E731
        return [seg(101, 0.0, 1.0, "S0"), seg(102, 1.0, 2.0, "S1")]
    def entity_human_contents(self, modality="voice"):
        return {7: 400}         # a regular: the stray rule leaves them alone
    def sync_assertions(self, rows, methods, content_id=None, modality=None):
        self.cleared.extend(methods); self.written.extend(rows); self.scope = (content_id, modality)
        return {"inserted": len(self.written), "updated": 0, "deleted": 0, "kept": 0}
    def entity_gallery_stats(self, modality): return [{"entity_id": 8, "appearances": 9, "extent": 9999.0, "gallery_override": None}]
    def entity_vectors(self, modality): return [(8, np.array([0.6, 0.8], dtype=np.float32))]   # cosine 0.8 to the turn


class _AttrCfg:
    def section(self, name):
        return {"attribute": {"min_assign": 0.45, "confident_above": 0.55},
                "gallery": {"min_appearances": 1, "min_seconds": 0}}.get(name, {})


_ast = _AttrStore()
_attr_mod.run(StageContext(store=_ast, cfg=_AttrCfg(), content=_types.SimpleNamespace(id=1), run_id=5, log=lambda *_: None))
_claims = sorted((a.observation_id, a.entity_id, a.method, round(a.confidence, 2)) for a in _ast.written)
check("attribute: the machine-named turn gets its own voiceprint claim at the print's score",
      [c for c in _claims if c[0] == 2], [(2, 8, "voiceprint", 0.8)])
class _ShortStore(_AttrStore):
    """Two machine turns with the same weak score, 0.6 (between min_assign and
    confident_above in _ShortCfg): one half a second long, one two."""
    def observations_for(self, cid, modality="voice", with_embedding=True):
        o = lambda i, s, e, lab: _types.SimpleNamespace(id=i, start_pos=s, end_pos=e, local_label=lab)  # noqa: E731
        v = np.array([0.0, 0.6], dtype=np.float32)
        return [(o(1, 0.0, 0.5, "S0"), v, None), (o(2, 1.0, 3.0, "S1"), v, None)]
    def iter_segments(self, cid):
        seg = lambda i, s, e, lab: _types.SimpleNamespace(id=i, start_pos=s, end_pos=e, locator={"voice": lab})  # noqa: E731
        return [seg(101, 0.0, 0.5, "S0"), seg(102, 1.0, 3.0, "S1")]


class _ShortCfg(_AttrCfg):
    def section(self, name):
        return {"attribute": {"min_assign": 0.45, "confident_above": 0.65, "short_turn_s": 1.0},
                "gallery": {"min_appearances": 1, "min_seconds": 0}}.get(name, {})


_sst = _ShortStore()
_attr_mod.run(StageContext(store=_sst, cfg=_ShortCfg(), content=_types.SimpleNamespace(id=1), run_id=5, log=lambda *_: None))
check("attribute: a sub-second turn is not named on a weak match (#1352), a longer one with the same score is",
      sorted((a.observation_id, a.entity_id) for a in _sst.written if a.observation_id in (1, 2)), [(2, 8)])
check("attribute: the human's turn gets no derived claim -- the human row is theirs",
      [c for c in _claims if c[0] == 1], [])
check("attribute: each segment is named from its own voice, human-derived or voiceprint",
      [c for c in _claims if c[0] > 100], [(101, 7, "human_derived", 1.0), (102, 8, "voiceprint", 0.8)])
check("attribute: its claims are SYNCED over exactly its two methods and this content (#1052)",
      (sorted(_ast.cleared), _ast.scope), (["human_derived", "voiceprint"], (1, None)))

# The cut is by the diarizer's LABEL, never by the name: a name changing
# changes no boundary at all.
_geo = {"assign": "overlap", "min_overlap": 0.5, "smooth_max_s": 2.0, "max_gap_s": 1.0,
        "max_segment_s": 30.0}
_w = [(0.0, 0.5, "hello"), (0.6, 1.0, "there"), (1.1, 1.5, "friend"), (1.6, 2.0, "yes"),
      (2.1, 2.5, "right"), (5.0, 5.5, "later")]
_t = [(0.0, 1.05, "S0"), (1.05, 2.05, "S1"), (2.05, 2.6, "S0"), (5.0, 5.6, "S0")]
_cut = build_segments(_w, _t, _geo)
check("segment: consecutive turns with different labels are different segments",
      [(round(s, 1), round(e, 1), text, lab) for s, e, text, lab in _cut],
      [(0.0, 1.0, "hello there", "S0"), (1.1, 2.0, "friend yes", "S1"), (2.1, 2.5, "right", "S0"),
       (5.0, 5.5, "later", "S0")])
check("segment: the cut does not know or care who S0 is",
      build_segments(_w, _t, _geo), _cut)
_named = speakers_for([(0.0, 1.0, "S0"), (1.1, 2.0, "S1"), (2.1, 2.5, "S0"), (5.0, 5.5, "S0")],
                      [(0.0, 1.05, "S0", 7, 0.9), (1.05, 2.05, "S1", 8, 0.5), (2.05, 2.6, "S0", 7, 0.7), (5.0, 5.6, "S0", None, 0.0)])
check("attribute: a segment is named by its own voice's turn, with that turn's confidence",
      [(e, round(c, 2), i) for e, c, i in _named], [(7, 0.9, 0), (8, 0.5, 1), (7, 0.7, 2), (None, 0.0, None)])
check("attribute: when one voice's turns under a segment disagree, time decides and the confidence is weighted",
      [(e, round(c, 3)) for e, c, _i in speakers_for([(0.0, 10.0, "S0")], [(0.0, 3.0, "S0", 1, 0.9), (3.0, 10.0, "S0", 2, 0.6)])],
      [(2, 0.6)])
check("attribute: a segment cut for words no turn held stays unnamed, whatever overlaps it",
      speakers_for([(0.0, 1.0, None)], [(0.0, 1.0, "S0", 7, 0.9)]), [(None, 0.0, None)])
check("attribute: another voice's turn over the same seconds does not name this voice's segment",
      speakers_for([(0.0, 1.0, "S1")], [(0.0, 1.0, "S0", 7, 0.9)]), [(None, 0.0, None)])
check("attribute: naming the same segments twice with different prints moves no boundary",
      [seg[:2] for seg in _cut] == [seg[:2] for seg in build_segments(_w, _t, _geo)], True)

# `redo` exists because staleness cannot see configuration.
def _redo(stage, runs=(), ids=(1, 2)):
    return Scheduler(_FakeStore(list(runs), ids)).redo(stage)


check("redo: offers a content stage for every content",
      [w.content_id for w in _redo("attribute")], [1, 2])
check("redo: offers a corpus stage once",
      [w.content_id for w in _redo("cluster")], [None])
check("redo: ignores an up-to-date run",
      len(_redo("attribute", [(1, "attribute", "2030-01-01T00:00:00"),
                              (2, "attribute", "2030-01-01T00:00:00")])), 2)
# A misspelled stage would queue nothing and look like an empty archive, so it
# has to raise.
try:
    _redo("ingset")
    check("redo: a misspelled stage raises", "accepted", "ValueError")
except ValueError as e:
    check("redo: a misspelled stage raises", "ingset" in str(e), True)
try:
    _redo("label")
    check("redo: label cannot be scheduled", "accepted", "ValueError")
except ValueError:
    check("redo: label cannot be scheduled", True, True)

# A NULL or overlapping end_pos silently drops every segment after the last
# boundary out of the range join that labels a hit.
from src.stages.chapters import to_rows  # noqa: E402

_ch = [{"start_time": 0, "title": "Intro"},
       {"start_time": 300, "title": "The Bit"},
       {"start_time": 900, "title": "Outro"}]
_rows = to_rows(_ch, extent=1200.0)
check("chapters: one row per marker", len(_rows), 3)
check("chapters: idx is 0-based and ordered", [r["idx"] for r in _rows], [0, 1, 2])
check("chapters: a chapter ends where the next starts",
      [(r["start_pos"], r["end_pos"]) for r in _rows],
      [(0, 300.0), (300, 900.0), (900, 1200.0)])
check("chapters: the last ends at the content extent", _rows[-1]["end_pos"], 1200.0)
# yt-dlp's own end_time must lose to the next marker: they disagree in real data
check("chapters: next boundary beats a stale end_time",
      to_rows([{"start_time": 0, "end_time": 99, "title": "a"},
               {"start_time": 300, "title": "b"}], 600.0)[0]["end_pos"], 300.0)
check("chapters: out-of-order markers are sorted",
      [r["title"] for r in to_rows(
          [{"start_time": 300, "title": "b"}, {"start_time": 0, "title": "a"}], 600.0)],
      ["a", "b"])
check("chapters: untitled markers are dropped",
      len(to_rows([{"start_time": 0, "title": ""}, {"start_time": 10, "title": "a"}], 60.0)), 1)
check("chapters: no markers is no rows", to_rows([], 100.0), [])
check("chapters: unknown extent still bounds the last chapter",
      to_rows([{"start_time": 0, "title": "only"}], None)[0]["end_pos"], 0)
check("chapters: a marker past the extent is clamped",
      to_rows([{"start_time": 0, "title": "a"},
               {"start_time": 5000, "title": "b"}], 600.0)[1]["end_pos"], 600.0)


# crops(): the pictures that stand for a cluster.
import tempfile as _tf  # noqa: E402

from src import review  # noqa: E402


class _CropStore:
    workspace_slug = "demo"

    def __init__(self, members): self._m = members
    def cluster_members(self, cluster_id, modality="face", limit=200):
        return self._m
    # vidA came from YouTube; vidB was uploaded and has no host to link to
    def find_content_by_external_id(self, ext):
        return _types.SimpleNamespace(uri={"vidA": "https://www.youtube.com/watch?v=vidA"}.get(ext))


class _CropCfg:
    def __init__(self, root): self._root = root
    def section(self, name): return {"crops_dir": self._root}


def _member(ext, track, start, key=None):
    return {"external_id": ext, "track": track, "start_pos": start,
            "crop_key": key}


with _tf.TemporaryDirectory() as _tmp:
    _root = Path(_tmp)
    for _ext, _track, _t in (("vidA", 3, "000012.00"), ("vidA", 9, "000480.50"),
                             ("vidB", 1, "000007.00")):
        d = _root / _CropStore.workspace_slug / _ext
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{_track:05d}_{_t}.jpg").write_bytes(b"x")
    _store = _CropStore([_member("vidA", 3, 12.0, "crops/demo/vidA/00003.jpg"),
                         _member("vidA", 9, 480.5, "crops/demo/vidA/00009.jpg"),
                         _member("vidB", 1, 7.0)])
    _got = review.crops(_store, _CropCfg(str(_root)), 5, "face", limit=10, seed=0)
    check("crops: one entry per member track", len(_got), 3)
    check("crops: the timestamp comes off the row, not out of the filename",
          sorted(c["start_pos"] for c in _got), [7.0, 12.0, 480.5])
    check("crops: the recorded key travels, and absence stays absent",
          sorted((c["key"] or "") for c in _got),
          ["", "crops/demo/vidA/00003.jpg", "crops/demo/vidA/00009.jpg"])
    check("crops: deep-links to the moment on its content's own host, and nowhere for an upload",
          sorted((c["track"], c["url"]) for c in _got if c["external_id"] in ("vidA", "vidB")),
          [(1, None), (3, "https://youtu.be/vidA?t=12"), (9, "https://youtu.be/vidA?t=480")])
    check("crops: limit is honoured",
          len(review.crops(_store, _CropCfg(str(_root)), 5, "face", limit=2, seed=0)), 2)
    # Naming a member is the job; having its file on THIS disk is not.
    check("crops: a member with no file here is still listed",
          [(c["external_id"], c["track"], c["key"]) for c in review.crops(
              _CropStore([_member("gone", 99, 3.0, "crops/demo/gone/00099.jpg")]),
              _CropCfg(str(_root)), 5, "face", seed=0)],
          [("gone", 99, "crops/demo/gone/00099.jpg")])
    check("crops: ...and says there is no local file, rather than inventing one",
          [c["path"] for c in review.crops(
              _CropStore([_member("gone", 99, 3.0)]),
              _CropCfg(str(_root)), 5, "face", seed=0)], [None])
    check("crops: the local path is still found where there IS one",
          [Path(c["path"]).name for c in review.crops(
              _CropStore([_member("vidA", 9, 480.5)]),
              _CropCfg(str(_root)), 5, "face", seed=0)],
          ["00009_000480.50.jpg"])
    check("crops: seeded sampling is reproducible",
          [c["track"] for c in review.crops(_store, _CropCfg(str(_root)), 5, seed=7)],
          [c["track"] for c in review.crops(_store, _CropCfg(str(_root)), 5, seed=7)])


# `attribute` reassigns segment ids every run, so anything a person keeps is
# keyed on (external_id, seconds).
from src import moment  # noqa: E402

check("ref: formats to two decimals", moment.ref("abc123", 1853.19), "abc123@1853.19")
check("ref: round-trips", moment.parse(moment.ref("abc123", 1853.19)),
      ("abc123", 1853.19))
check("ref: whole seconds still parse", moment.parse("abc123@60"), ("abc123", 60.0))
check("ref: ids with dashes and underscores survive",
      moment.parse("aB3-dE6g_9jK@0.00")[0], "aB3-dE6g_9jK")
check("ref: built from a search hit",
      moment.of({"external_id": "vid", "start_pos": 12.5}), "vid@12.50")
for bad in ("", "novalue@", "@12.0", "vid@abc", "vid-12.0", "vid@1@2"):
    try:
        moment.parse(bad)
        check(f"ref: {bad!r} is rejected", "accepted", "ValueError")
    except ValueError:
        check(f"ref: {bad!r} is rejected", "ValueError", "ValueError")


class _RangeStore:
    """Two segments overlapping the same instant."""

    def __init__(self):
        self.lines = [
            {"observation_id": 1, "start_pos": 1852.0, "end_pos": 1853.4,
             "speaker": "Elias", "text": "He's", "chapter": "The Bit"},
            {"observation_id": 2, "start_pos": 1853.19, "end_pos": 1855.0,
             "speaker": None, "text": "eating mayo", "chapter": "The Bit"},
        ]

    def find_content_by_external_id(self, external_id):
        return type("C", (), {
            "id": 7, "title": "Ep", "published_at": "2023-04-18",
            # resolve derives a card's action from these, so the stub carries them
            "uri": "https://www.youtube.com/watch?v=vid",
            "type": "episode", "extent_unit": "seconds"})()

    def segments_in_range(self, content_id, start_pos, end_pos):
        return [ln for ln in self.lines
                if ln["end_pos"] >= start_pos and ln["start_pos"] <= end_pos]


_m = moment.resolve(_RangeStore(), "vid", 1853.19)
check("resolve: anchors on the segment the ref was made from",
      _m["text"], "eating mayo")
check("resolve: keeps the surrounding talk", len(_m["lines"]), 2)
check("resolve: carries what the action is derived from",
      (_m["content_type"], _m["locator_type"], bool(_m["uri"])),
      ("episode", "seconds", True))
check("resolve: clip snaps to segment edges",
      (_m["clip"]["start"], _m["clip"]["end"]), (1852.0, 1855.0))
check("resolve: carries the chapter", _m["chapter"], "The Bit")
check("resolve: marks exactly one anchor",
      sum(1 for ln in _m["lines"] if ln["anchor"]), 1)


class _Uploaded(_RangeStore):
    def find_content_by_external_id(self, external_id):
        c = super().find_content_by_external_id(external_id)
        c.uri = None
        return c


check("resolve: links to the content's own host, and to none for an upload",
      (_m["url"], moment.resolve(_Uploaded(), "vid", 1853.19)["url"]),
      ("https://youtu.be/vid?t=1853", None))


class _Missing(_RangeStore):
    def find_content_by_external_id(self, external_id):
        return None


check("resolve: unknown content is None, not a crash",
      moment.resolve(_Missing(), "gone", 1.0), None)


# A request names capabilities; expansion closes over what they imply.

check("expand: asking for face_vectors IS asking for faces",
      expand(["face_vectors"]), ["faces", "face_vectors"])
check("expand: text_vectors implies the speech capabilities",
      expand(["text_vectors"]), ["transcription", "diarization", "text_vectors"])
check("expand: closure is idempotent and ordered",
      expand(["diarization", "transcription", "diarization"]),
      ["transcription", "diarization"])


def _req(rid, caps, ids, priority=0, created="2026-01-02 00:00:00",
         params=None):
    return {"id": rid, "capabilities": list(caps), "content_ids": list(ids),
            "priority": priority, "created_at": created,
            "params": params or {}}


_ing = [(1, "ingest", "2026-01-01 00:00:00"), (2, "ingest", "2026-01-01 00:00:00")]


def _plan(runs, requests, ids=(1, 2), supported=None, failed=(), sources=()):
    s = Scheduler(_FakeStore(list(runs), ids, requests=requests,
                             failed=failed, sources=sources))
    from src import scheduler as _sched
    cooling = _sched.cooling_off(
        s.store, type("Cfg", (), {"section": staticmethod(lambda n: {})})())
    return s.engine_plan(supported, cooling)


# A cooling-off hold that outlives its window is a permanent ban, since every
# consumer tests membership.
import datetime as _dt  # noqa: E402

from src import scheduler as _sched_mod  # noqa: E402

_cool_cfg = type("Cfg", (), {"section": staticmethod(
    lambda n: {"retry_base_s": 60, "retry_max_s": 3600})})()
_failed_store = _FakeStore([], (1,),
                           failed=[(1, "transcribe", 1,
                                    "2026-01-01 00:00:00")])
check("cooling: a fresh failure holds the unit",
      list(_sched_mod.cooling_off(
          _failed_store, _cool_cfg,
          now=_dt.datetime(2026, 1, 1, 0, 0, 30))), [(1, "transcribe")])
check("cooling: the hold expires when its window elapses",
      list(_sched_mod.cooling_off(
          _failed_store, _cool_cfg,
          now=_dt.datetime(2026, 1, 1, 0, 5, 0))), [])
check("cooling: an elapsed hold lets the unit be dispatched again",
      [u.capability for u in Scheduler(_FakeStore(
          list(_ing), (1,), requests=[_req(9, ["transcription"], [1])],
          failed=[(1, "transcribe", 1, "2026-01-01 00:00:00")])).engine_plan(
              None, _sched_mod.cooling_off(
                  _failed_store, _cool_cfg,
                  now=_dt.datetime(2026, 1, 1, 0, 5, 0)))[0]],
      ["transcription"])

# A unit refused on its input is not offered again until one of its inputs has
# run since, and a stage failing across many contents offers one probe.
def _seeds(runs, reqs, ids, **kw):
    s = Scheduler(_FakeStore(list(runs), ids, requests=reqs, failed=kw.pop("failed", ())))
    return sorted(u.content_id for u in s.engine_plan(None, {}, **kw)[0])


_treq = [_req(9, ["transcription"], [1, 2])]
check("refused: a unit refused on this input is not offered while nothing it reads has run since",
      _seeds(_ing, _treq, (1, 2), refused={(1, "transcribe"): "2026-01-02 00:00:00"}), [2])
check("refused: once a dependency has run again after the refusal, it is offered",
      _seeds([(1, "ingest", "2026-01-03 00:00:00"), (2, "ingest", "2026-01-01 00:00:00")], _treq, (1, 2),
             refused={(1, "transcribe"): "2026-01-02 00:00:00"}), [1, 2])
_fail2 = [(1, "transcribe", 3, "2026-01-02 00:00:00"), (2, "transcribe", 1, "2026-01-02 00:00:00")]
check("source hold (engine): of the contents that failed, only the probe is offered",
      _seeds(_ing, _treq, (1, 2), failed=_fail2,
             source_held={"transcribe": (2, 1, _dt.datetime(2099, 1, 1))}), [2])
check("source hold (engine): content that never failed is untouched by it",
      _seeds(_ing, _treq, (1, 2), failed=[(1, "transcribe", 3, "2026-01-02 00:00:00")],
             source_held={"transcribe": (5, 1, _dt.datetime(2099, 1, 1))}), [2])


class _LF:
    def __init__(self, rows): self.rows, self.asked = rows, []
    def latest_failures(self, since):
        self.asked.append(since)
        return self.rows


_lf = _LF([(1, "readings", "2026-09-22 10:00:00",
            "persist failed: read none of 2 span(s): RuntimeError: gemini refused the prompt (PROHIBITED_CONTENT)"),
           (2, "readings", "2026-09-22 10:00:00", "answered 402: Your prepayment credits are depleted"),
           (3, "readings", "2026-09-22 10:00:00", "gemini returned no text (finishReason SAFETY) -- this will not pass on a retry")])
_rcfg = type("Cfg", (), {"section": staticmethod(lambda n: {})})()
check("refused: a refusal of the input is recognised by the engine's own words; an empty balance is not one",
      (sorted(_sched_mod.refused(_lf, _rcfg, now=_dt.datetime(2026, 9, 23, 12, 0, 0))), _lf.asked),
      ([(1, "readings"), (3, "readings")], ["2026-09-16 12:00:00"]))
check("refused: a hold window of 0 turns it off",
      _sched_mod.refused(_lf, type("Cfg", (), {"section": staticmethod(lambda n: {"refused_hold_s": 0})})()), {})
_eng_src = pathlib.Path(_ilu.find_spec("promythium_engine.capabilities.analysis").origin).read_text()
check("refused: every marker is still what the engine says -- a reworded message would switch this off",
      [m for m in _sched_mod.REFUSAL_MARKERS if m not in _eng_src.replace('f"', "").replace('"\n', "")], [])

# Nothing runs unrequested: an empty request table offers no engine work.
check("dispatch: no request, no first-time work",
      [u.capability for u in _plan(_ing, [])[0]], [])
# ...unless a SOURCE asks for it, including for content already in the archive.
_src = [{"capabilities": ["transcription"], "content_type": "episode"}]
check("dispatch: a source's capabilities start first-time work, with no request",
      [(u.capability, u.content_id, u.request_id, u.reason)
       for u in _plan(_ing, [], sources=_src)[0]],
      [("transcription", 1, None, "its source asks for it"),
       ("transcription", 2, None, "its source asks for it")])
# ...and ONLY what it asks for: this keeps unrequested paid capabilities out.
check("dispatch: a capability no source asks for is still not started",
      [u.capability for u in _plan(
          _ing, [], sources=[{"capabilities": ["diarization"],
                              "content_type": "episode"}])[0]],
      ["diarization", "diarization"])
# A standing capability must not re-offer finished work: staleness governs it.
check("dispatch: a source does not re-offer work that has already run",
      [u.capability for u in _plan(
          _ing + [(1, "transcribe", "2026-01-01 01:00:00"),
                  (2, "transcribe", "2026-01-01 01:00:00")],
          [], sources=_src)[0]], [])
_seeds, _wanted = _plan(_ing, [_req(7, ["transcription"], [1])])
check("dispatch: a request introduces its units",
      [(u.capability, u.content_id, u.request_id) for u in _seeds],
      [("transcription", 1, 7)])
# params are not staleness
check("dispatch: a satisfied unit is not re-run for a new request",
      [u.capability for u in _plan(
          _ing + [(1, "transcribe", "2026-01-01 01:00:00")],
          [_req(7, ["transcription"], [1])])[0]], [])
# ...but once a unit HAS run, staleness governs it with no request at all
_stale = _ing + [(1, "transcribe", "2026-01-01 01:00:00"),
                 (1, "ingest", "2026-01-02 00:00:00")]
check("dispatch: a stale unit re-offers itself unrequested",
      [(u.capability, u.request_id) for u in _plan(_stale, [])[0]],
      [("transcription", None)])
_two = [_req(1, ["transcription"], [1], priority=0),
        _req(2, ["diarization"], [2], priority=5)]
check("dispatch: higher priority dispatches first",
      [(u.capability, u.request_id) for u in _plan(_ing, _two)[0]][:1],
      [("diarization", 2)])
check("dispatch: params reach the unit that asked",
      _plan(_ing, [_req(3, ["transcription"], [1],
                        params={"transcription": {"language": "de"}})]
            )[0][0].params, {"language": "de"})
check("dispatch: unsupported capabilities are never offered",
      [u.capability for u in _plan(
          _ing, [_req(4, ["transcription", "diarization"], [1])],
          supported={"diarization"})[0]], ["diarization"])
# keyframes never ran, so ocr is wanted but not a seed; the BUNDLE picks it up
# when keyframes rides the same job.
_seeds5, _wanted5 = _plan(_ing, [_req(5, ["ocr"], [1])])
check("dispatch: a unit missing its dependency is not a seed",
      [u.capability for u in _seeds5], ["keyframes"])
_sched5 = Scheduler(_FakeStore(list(_ing), (1, 2),
                               requests=[_req(5, ["ocr"], [1])]))
_seeds5b, _wanted5b = _sched5.engine_plan()
check("dispatch: the bundle carries a unit whose dependency rides the same job",
      [u.capability for u in _sched5.bundle(_seeds5b[0], _wanted5b)],
      ["keyframes", "ocr"])
# Paid work waits for the speakers to be named: the bar HOLDS, it does not
# refuse, so a content comes back on its own as labelling raises its coverage.
# The fixture lands transcription, diarization and sections, or the bar would
# hold nothing and pass for the wrong reason.
_cov_runs = _ing + [(c, st, "2026-01-01 01:00:00")
                    for c in (1, 2)
                    for st in ("transcribe", "diarize", "segment", "embed",
                               "chapters", "sections")]


def _cov_plan(coverage, bar, caps=("readings",), ids=(1, 2)):
    sch = Scheduler(_FakeStore(list(_cov_runs), ids,
                               requests=[_req(9, list(caps), list(ids))],
                               coverage=coverage),
                    min_coverage=bar)
    seeds, _w = sch.engine_plan()
    return sch, sorted((u.capability, u.content_id) for u in seeds)


_sch_cov, _offered = _cov_plan({1: 0.95, 2: 0.50}, {"readings": 0.90})
check("spend gate: a reading is offered for the named episode and held for the bare one",
      _offered, [("readings", 1)])
check("spend gate: ...and the hold says which, how much, and against what",
      _sch_cov.held_for_coverage, [("readings", 2, 0.50, 0.90)])
# Exactly at the bar is over it: a bar is a floor.
check("spend gate: a content exactly at the bar is offered",
      _cov_plan({1: 0.90, 2: 0.0}, {"readings": 0.90})[1], [("readings", 1)])
# NO SPEECH is not "nothing named": holding it would wait forever.
check("spend gate: a content with no speech at all is never held",
      _cov_plan({1: 0.95}, {"readings": 0.90})[1],
      [("readings", 1), ("readings", 2)])
# The gate is per CAPABILITY.
check("spend gate: a capability with no bar is untouched by one on another",
      _cov_plan({1: 0.95, 2: 0.10}, {"readings": 0.90},
                caps=("readings", "keyframes"))[1],
      [("keyframes", 1), ("keyframes", 2), ("readings", 1)])
# With no bar configured the read is never made: the fake raises if asked.
# A hold must be visible: `closest` says how far the nearest held content is
# from the bar. Two held at DIFFERENT coverages, or `closest` cannot be told
# from "the worst one".
_cov_runs3 = _cov_runs + [(3, st, "2026-01-01 01:00:00")
                          for st in ("transcribe", "diarize", "segment",
                                     "embed", "chapters", "sections")]
_hsch = Scheduler(_FakeStore(list(_cov_runs3), (1, 2, 3),
                             requests=[_req(9, ["readings"], [1, 2, 3])],
                             coverage={1: 0.95, 2: 0.50, 3: 0.88}),
                  min_coverage={"readings": 0.90})
_hstat = _hsch.status()
check("spend gate: the status says what is held, how many, and how CLOSE the nearest is",
      _hstat.get("coverage_holds"),
      [{"capability": "readings", "contents": 2, "bar": 0.90, "closest": 0.88}])
_nsch = Scheduler(_FakeStore(list(_cov_runs), (1, 2),
                             requests=[_req(9, ["readings"], [1, 2])],
                             coverage={1: 0.95, 2: 0.95}),
                  min_coverage={"readings": 0.90})
_nsch.status()
check("spend gate: ...and nothing at all when nothing is held",
      _nsch.status().get("coverage_holds"), [])
# A held value must never display as clearing the bar: floored, so 0.89996
# does not read as 0.900.
_fsch = Scheduler(_FakeStore(list(_cov_runs3), (1, 2, 3),
                             requests=[_req(9, ["readings"], [1, 2, 3])],
                             coverage={1: 0.95, 2: 0.10, 3: 0.89996}),
                  min_coverage={"readings": 0.90})
check("spend gate: a held episode never reads as having cleared the bar",
      [(h["closest"], h["closest"] < h["bar"])
       for h in (_fsch.status().get("coverage_holds") or [])],
      [(0.899, True)])
check("spend gate: no bar means the coverage read is never taken",
      sorted((u.capability, u.content_id)
             for u in _plan(_cov_runs, [_req(9, ["readings"], [1, 2])])[0]),
      [("readings", 1), ("readings", 2)])


# Payload inputs travel alone: a text_vectors unit never bundles with media.
_attributed = _ing + [(1, "transcribe", "2026-01-01 01:00:00"),
                      (1, "diarize", "2026-01-01 01:00:00"),
                      (None, "cluster", "2026-01-01 02:00:00"),
                      (None, "label", "2026-01-01 03:00:00"),
                      (1, "segment", "2026-01-01 01:30:00"),
                      (None, "build_prints", "2026-01-01 04:00:00"),
                      (1, "attribute", "2026-01-01 05:00:00")]
_sched6 = Scheduler(_FakeStore(list(_attributed), (1,),
                               requests=[_req(6, ["text_vectors"], [1])]))
_seeds6, _wanted6 = _sched6.engine_plan()
check("dispatch: a ready payload unit is a seed",
      [u.capability for u in _seeds6], ["text_vectors"])
check("dispatch: payload units travel alone",
      [u.capability for u in _sched6.bundle(_seeds6[0], _wanted6)],
      ["text_vectors"])

# Acquisition is gated on being WANTED: only a request naming a media
# capability makes the fetch happen.
class _NoMedia:
    def __init__(self, cid):
        self.id, self.media_path, self.uri = cid, None, "u://x"
        self.external_id, self.title, self.extent = f"x{cid}", None, None


def _acq(runs, requests, contents):
    return [w.content_id for w in Scheduler(
        _FakeStore(list(runs), sorted(contents), requests=requests,
                   contents={c: _NoMedia(c) for c in contents})
    ).acquisition_ready()]


# A unit that RAN is not a unit that WORKED: frames over audio-only media lands
# `done`. BOTH clauses are load-bearing: audio media plus a wanted vision
# capability alone would re-fetch episodes deliberately compacted to audio
# after their keyframes were cut. The ARTEFACT tells the two apart.
class _Stored:
    def __init__(self, cid, key):
        self.id, self.media_path, self.uri = cid, None, "u://x"
        self.external_id, self.title, self.extent = f"x{cid}", None, None
        self.media_key = key


def _acq_media(key, ran_at, artefacts=(), can_sign=True):
    """can_sign=True by default, because that is how the worker builds it: a
    fixture configured differently from the caller measures nothing.
    """
    runs = [(1, "ingest", "2026-01-01 00:00:00")]
    if ran_at:
        runs.append((1, "frames", ran_at))
    return [w.content_id for w in Scheduler(
        _FakeStore(runs, [1], requests=[_req(9, ["keyframes"], [1])],
                   contents={1: _Stored(1, key)}, artefacts=artefacts),
        can_sign=(lambda: can_sign),
    ).acquisition_ready()]


# A workspace that keeps video re-fetches audio-compacted media once; only
# there, and only for a type that carries video.
def _acq_keep(key, metadata, ctype="video"):
    runs = [(1, "ingest", "2026-01-01 00:00:00"), (1, "transcribe", "2026-01-02 00:00:00")]
    return [w.content_id for w in Scheduler(
        _FakeStore(runs, [1], requests=[_req(9, ["transcription"], [1])],
                   contents={1: _Stored(1, key)}, types={1: ctype}, metadata=metadata),
        can_sign=(lambda: True),
    ).acquisition_ready()]


check("keep video: compacted audio of a video is fetched again",
      _acq_keep("audio/research/x1.opus", {"keep_video": True}), [1])
check("keep video: ...and not in a workspace that does not keep video",
      _acq_keep("audio/research/x1.opus", {}), [])
check("keep video: ...nor when the stored media is already the video",
      _acq_keep("audio/research/x1.mp4", {"keep_video": True}), [])
check("keep video: ...nor for a type that carries no video",
      _acq_keep("audio/research/x1.opus", {"keep_video": True}, ctype="book"), [])

check("a frames pass that ran over AUDIO and left no keyframes needs bytes",
      _acq_media("audio/demo/x1.m4a", "2026-08-16 14:55:13"), [1])
check("...and the same content with keyframes does NOT -- the compacted archive",
      _acq_media("audio/demo/x1.m4a", "2026-08-16 14:55:13", artefacts={1}), [])
check("video media that has run is satisfied, keyframes or not",
      [_acq_media("audio/demo/x1.mp4", "2026-08-16 14:55:13"),
       _acq_media("audio/demo/x1.mp4", "2026-08-16 14:55:13", artefacts={1})], [[], []])
check("a frames pass that never ran needs bytes whatever the media is",
      _acq_media("audio/demo/x1.m4a", None), [1])
# The audio IS present and signable, but it cannot carry the artefact.
check("bytes that cannot carry the artefact do not count as having bytes",
      _acq_media("audio/demo/x1.m4a", "2026-08-16 14:55:13", can_sign=True), [1])
check("...and real video bytes still count, so nothing is re-fetched",
      _acq_media("audio/demo/x1.mp4", "2026-08-16 14:55:13", can_sign=True), [])

# A source RE-CUT after we fetched it: the bytes are fine, but the SOURCE no
# longer matches them.
def _acq_recut(marked):
    return [w.content_id for w in Scheduler(
        _FakeStore([(1, "ingest", "2026-01-01 00:00:00"),
                    (1, "transcribe", "2026-01-03 00:00:00")],
                   [1], requests=[_req(8, ["transcription"], [1])],
                   contents={1: _Stored(1, "audio/demo/x1.m4a")},
                   artefacts={1}, marked=marked),
        can_sign=(lambda: True),
    ).acquisition_ready()]


# The baseline has to hold, or "offered when marked" proves nothing.
check("re-cut: a satisfied content whose bytes are reachable is not fetched",
      _acq_recut(set()), [])
check("re-cut: ...and the same content IS, once the walk marks the source re-cut",
      _acq_recut({1}), [1])

check("acquisition: only requested content is fetched",
      _acq([], [_req(8, ["transcription"], [1])], {1, 2}), [1])
check("acquisition: nothing requested, nothing fetched",
      _acq([], [], {1, 2}), [])
check("acquisition: a satisfied request fetches nothing",
      _acq([(1, "ingest", "2026-01-01 00:00:00"),
            (1, "transcribe", "2026-01-03 00:00:00")],
           [_req(8, ["transcription"], [1])], {1}), [])


import tracemalloc  # noqa: E402
# The review vote keeps two numbers per observation, never the vectors behind
# them.
from src import review as _review  # noqa: E402


# The vote snapshot is stamped when it was READ: stamped after, a label made
# during the read falls between the rows and `touched` and is offered again.
import time as _t_vote                                              # noqa: E402
from datetime import datetime as _dt_vote, timezone as _tz_vote     # noqa: E402
from src.stages import vote_clusters as _vc                         # noqa: E402


class _VoteStore:
    def __init__(self): self.stamp = None
    def replace_cluster_votes(self, modality, rows, computed_at, generation_run_id=None):
        self.stamp = computed_at; return len(rows)


_read_began = []
_real_rollup = _vc.review.compute_rollup
# longer than a second, because the stamp has second resolution: without it a
# late stamp lands in the same second as the read and the check cannot tell
_vc.review.compute_rollup = lambda store, cfg, modality, sample=None: (
    _read_began.append(_dt_vote.now(_tz_vote.utc).strftime("%Y-%m-%d %H:%M:%S")),
    _t_vote.sleep(1.05), [])[2]
try:
    _vs = _VoteStore()
    _vc.vote(_vs, None, "voice", log=lambda m: None)
finally:
    _vc.review.compute_rollup = _real_rollup
check("vote_clusters: the snapshot is stamped no later than the read that filled it",
      (_vs.stamp is not None, _vs.stamp <= _read_began[0] if _vs.stamp else None),
      (True, True))


# The snapshot carries its clustering GENERATION, and a re-clustering that
# commits mid-read is refused.
class _GenStore(_VoteStore):
    def __init__(self, gens):
        super().__init__(); self.gens, self.written = list(gens), None
    def clustering_state(self, modality):
        g = self.gens.pop(0) if len(self.gens) > 1 else self.gens[0]
        return {"generation": ({"run_id": g, "finished_at": "2026-09-16 18:16:32"} if g else None),
                "running_since": None}
    def replace_cluster_votes(self, modality, rows, computed_at, generation_run_id=None):
        self.written = generation_run_id; return len(rows)


_vc.review.compute_rollup = lambda store, cfg, modality, sample=None: []
try:
    _gs = _GenStore([14, 14])
    _vc.vote(_gs, None, "voice", log=lambda m: None)
    check("vote_clusters: the snapshot is stamped with the generation it was read under",
          _gs.written, 14)
    _gs2 = _GenStore([14, 15])
    try:
        _vc.vote(_gs2, None, "voice", log=lambda m: None)
        _refused = "written"
    except RuntimeError as exc:
        _refused = "refused" if "14 -> 15" in str(exc) else f"wrong error: {exc}"
    check("vote_clusters: a re-clustering that commits mid-read is refused, and nothing is written",
          (_refused, _gs2.written), ("refused", None))
    _gs3 = _GenStore([None, None])
    _vc.vote(_gs3, None, "voice", log=lambda m: None)
    check("vote_clusters: a workspace never clustered stamps None, and is not refused",
          _gs3.written, None)
finally:
    _vc.review.compute_rollup = _real_rollup


class _StateStore:
    def __init__(self, gen, snap_at, snap_gen, running=None):
        self._gen, self._at, self._sg, self._run = gen, snap_at, snap_gen, running
    def clustering_state(self, modality):
        return {"generation": ({"run_id": self._gen, "finished_at": "2026-09-16 18:16:32"}
                               if self._gen else None), "running_since": self._run}
    def cluster_votes_at(self, modality): return self._at
    def cluster_votes_generation(self, modality): return self._sg


_st = _review.state(_StateStore(431513, "2026-09-16 17:03:00", 431000), "voice")
check("review.state: a snapshot from the generation before is STALE, and the reason names both",
      (_st["fresh"], "17:03:00" in _st["reason"], "431513" in _st["reason"], "431000" in _st["reason"]),
      (False, True, True, True))
check("review.state: an unstamped snapshot against a clustering that has run is stale -- unknown is not fresh",
      _review.state(_StateStore(431513, "2026-09-16 17:03:00", None), "voice")["fresh"], False)
check("review.state: the same generation is fresh",
      _review.state(_StateStore(431513, "2026-09-16 18:30:00", 431513), "voice")["fresh"], True)
check("review.state: no snapshot means live reads, which cannot be stale",
      (_review.state(_StateStore(431513, None, None), "voice")["fresh"],
       _review.state(_StateStore(431513, None, None), "voice")["snapshot"]), (True, None))
check("review.state: a re-clustering in flight is reported and does not by itself close the queue",
      (lambda st: (st["clustering"], st["fresh"]))(
          _review.state(_StateStore(431513, "2026-09-16 18:30:00", 431513, running="2026-09-16 18:40:00"), "voice")),
      ({"running_since": "2026-09-16 18:40:00"}, True))
check("review.state: a store without a ledger is fresh and says so plainly",
      _review.state(_VoteStore(), "voice"), {"modality": "voice", "generation": None, "clustering": None,
                                             "snapshot": None, "fresh": True, "reason": None})


# Calibrate carries the keys the console reads, run END TO END on a small
# labelled fixture; `gallery.matrix` is replaced because it reads entity stats
# this fixture does not have.
import numpy as _np_cal                                             # noqa: E402
from src import gallery as _gallery_cal                             # noqa: E402

_rng_cal = _np_cal.random.default_rng(0)
_AXES = _np_cal.eye(8)


def _near(axis, n):
    out = []
    for _ in range(n):
        v = _AXES[axis] + 0.05 * _rng_cal.standard_normal(8)
        out.append((v / _np_cal.linalg.norm(v)).astype(_np_cal.float32))
    return out


class _CalStore:
    """Entities 1 and 2 have three groups each; entity 3 has one, so it can only
    be an impostor."""

    def labelled_vectors(self, modality="voice"):
        rows = []
        for eid, axis in ((1, 0), (2, 1)):
            for g, when in enumerate(("2024-01-01", "2024-02-01", "2024-03-01")):
                for v in _near(axis, 4):
                    rows.append((eid, when, v, 1.0, eid * 10 + g))
        for v in _near(5, 4):
            rows.append((3, "2024-01-01", v, 1.0, 30))
        return rows


class _CalCfg:
    def section(self, name):
        return {"cluster": {}, "gallery": {},
                "attribute": {"min_assign": 0.55, "confident_above": 0.65},
                "identify_faces": {"min_assign": 0.5, "confident_above": 0.5},
                }.get(name, {})


_real_matrix = _gallery_cal.matrix
_gallery_cal.matrix = lambda store, cfg, modality="voice": (
    _np_cal.array([1, 2]), _np_cal.zeros((2, 8), dtype=_np_cal.float32))
try:
    _cal_v = _review.calibrate(_CalStore(), _CalCfg(), "voice")
    _cal_f = _review.calibrate(_CalStore(), _CalCfg(), "face")
finally:
    _gallery_cal.matrix = _real_matrix

# 3 groups, 70% cut -> 2 train, 1 test -> 4 held-out per entity. Exact values,
# or a shape with the right keys and wrong arithmetic passes.
check("calibrate: the operating point is at the top level, at the configured threshold",
      {k: _cal_v.get(k) for k in ("modality", "threshold", "precision",
                                 "false_accept", "coverage", "tested")},
      {"modality": "voice", "threshold": 0.55, "precision": 1.0,
       "false_accept": 0.0, "coverage": 1.0, "tested": 8})
check("calibrate: faces read their own threshold, not voice's",
      (_cal_f.get("modality"), _cal_f.get("threshold"), _cal_f.get("tested")),
      ("face", 0.5, 8))
# The point is computed at the configured value, not read off the grid.
_row55 = next(r for r in _cal_v["table"] if r["threshold"] == 0.55)
check("calibrate: and agrees with the grid row at the same threshold",
      (_row55["precision"], _row55["false_accept"], _row55["coverage"]),
      (_cal_v["precision"], _cal_v["false_accept"], _cal_v["coverage"]))
check("calibrate: the grid is kept",
      [r["threshold"] for r in _cal_v["table"]],
      [0.35, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70])


class _VoteObs:
    def __init__(self, cluster_id): self.cluster_id = cluster_id


class _VoteStore:
    """Two prints on opposite axes, so which one an observation votes for is
    decided by construction."""

    def __init__(self, plan, dim=8):
        self._plan, self._dim = plan, dim   # {cluster_id: [(print_axis, w)]}

    def entity_gallery_stats(self, modality="voice"):
        return [{"entity_id": 10, "appearances": 99, "extent": 9e9},
                {"entity_id": 20, "appearances": 99, "extent": 9e9}]

    def entity_names(self):
        return {10: "Elias", 20: "Dan"}

    def entity_vectors(self, modality="voice"):
        for eid, axis in ((10, 0), (20, 1)):
            v = np.zeros(self._dim, dtype=np.float32)
            v[axis] = 1.0
            yield eid, v

    def iter_observations(self, modality=None, with_embedding=False,
                          cluster_ids=None, per_cluster=None):
        # honoured as the store does, so the check is on behaviour, not the fake
        self.asked_per_cluster = per_cluster
        for cluster_id, votes in self._plan.items():
            if cluster_ids is not None and cluster_id not in cluster_ids:
                continue
            for axis, weight in (votes[:per_cluster] if per_cluster else votes):
                v = np.zeros(self._dim, dtype=np.float32)
                v[axis] = weight
                yield _VoteObs(cluster_id), v


class _AllCfg:
    def get(self, k, default=None): return 0 if "min" in k else default

    def __contains__(self, k): return True


_plan = {1: [(0, 0.9)] * 7 + [(1, 0.4)] * 3, 2: [(0, 0.5), (1, 0.5)]}
_g = _review.guesses(_VoteStore(_plan), _AllCfg(), "voice")
check("guesses: the winner is the print most observations chose",
      (_g[1]["name"], round(_g[1]["share"], 2), round(_g[1]["score"], 3)),
      ("Elias", 0.7, 0.9))
check("guesses: and the runner-up survives the vote",
      [(r["name"], round(r["share"], 2), round(r["score"], 3))
       for r in _g[1]["rivals"]], [("Dan", 0.3, 0.4)])
check("guesses: a split cluster reports the split, not a coin flip",
      (round(_g[2]["share"], 2), len(_g[2]["rivals"])), (0.5, 1))

# Scored a batch at a time, so the resident cost is the batch, not the archive.
_BN, _BDIMS = 32768, 384
_BIG = {c: [(c % 2, 0.5 + (c % 3) / 10)] * (_BN // 8) for c in range(1, 9)}
tracemalloc.start()
_gb = _review.guesses(_VoteStore(_BIG, dim=_BDIMS), _AllCfg(), "voice")
_gpeak = tracemalloc.get_traced_memory()[1]
tracemalloc.stop()
check("guesses: every cluster still gets an answer", len(_gb), 8)
check("guesses: and holds a batch, not every vector it scored",
      _gpeak < _BN * _BDIMS * 4 // 3, True)


# One gallery per page, not one per block. The fixture MUST reach a second
# block or this passes without testing anything: clusters 1..48 are already
# fully named (retired), so only 49..60 fill the page. `blocks_seen` is
# asserted first, because it is what makes the gallery count mean anything.
class _QueueStore(_VoteStore):
    # every content here came from YouTube, so its clips link there
    def find_content_by_external_id(self, ext):
        return _types.SimpleNamespace(uri=f"https://www.youtube.com/watch?v={ext}")

    def __init__(self, plan):
        super().__init__(plan)
        self.gallery_calls = 0
        self.blocks_seen = 0

    def entity_gallery_stats(self, modality="voice"):
        self.gallery_calls += 1
        return super().entity_gallery_stats(modality)

    def iter_observations(self, modality=None, with_embedding=False,
                          cluster_ids=None, per_cluster=None):
        if cluster_ids is not None:
            self.blocks_seen += 1
        yield from super().iter_observations(
            modality=modality, with_embedding=with_embedding,
            cluster_ids=cluster_ids, per_cluster=per_cluster)

    def dismissed_clusters(self, modality):
        return set()

    def cluster_stats(self, floor, modality):
        # (cluster_id, extent, n_content, n_obs), already ranked
        return [(c, 3600.0, 4, 100) for c in sorted(self._plan)]

    def cluster_proposals(self, modality, method):
        return {}

    def cluster_samples(self, cluster_id, clips, modality):
        return [{"external_id": "ext", "title": "title", "start_pos": 1.0,
                 "duration": 2.0, "words": "what this voice says",
                 "content_id": 42}]

    def cluster_reach_in(self, cluster_id, content_id, modality="voice"):
        return {"secs": 2.0, "turns": 1}

    def cluster_sides(self, cluster_id, modality="voice", sides=2, per_side=3):
        return [{"name": "Dan", "turns": 9, "seconds": 90.0,
                 "samples": [{"external_id": "d", "title": "t",
                              "start_pos": 1.0, "duration": 9.0,
                              "words": "the longer thing Dan said"}]},
                {"name": "Elias", "turns": 7, "seconds": 70.0,
                 "samples": [{"external_id": "e", "title": "t",
                              "start_pos": 2.0, "duration": 7.0,
                              "words": "the thing Elias said"}]}]

    def cluster_settled(self, modality="voice", only=None):
        return {c: {"total_s": 3600.0,
                    "settled_s": 3600.0 if c <= 48 else 0.0,
                    "people": 1 if c <= 48 else 0,
                    "top_name": "Elias" if c <= 48 else None,
                    "top_share": 1.0 if c <= 48 else 0.0}
                for c in self._plan}


class _QueueCfg:
    def section(self, name):
        if name == "attribute":
            return {"confident_above": 0.9}
        if name == "cluster":
            return {"min_cluster_s": 0}
        if name == "review":
            return {"settled_above": 0.9}
        return _AllCfg()


_qplan = {c: [(0, 1.0)] for c in range(1, 49)}
_qplan.update({c: [(1, 0.1)] for c in range(49, 61)})
_qs = _QueueStore(_qplan)
_qrows = _review.queue(_qs, _QueueCfg(), top=12, clips=1, modality="voice")

check("queue: the fixture really reaches a second block", _qs.blocks_seen, 2)
check("queue: and the page is filled by the clusters the bar did not retire",
      [r["cluster_id"] for r in _qrows], list(range(49, 61)))
check("queue: the print gallery is built ONCE for the page", _qs.gallery_calls, 1)

# The roster cache dies with its store: keyed by id(), a freed store's entry
# outlived it, and a new store at the same address was served that roster (#11).
import gc as _gc_g  # noqa: E402
from src import gallery as _gal  # noqa: E402


class _GalStore:
    def __init__(self):
        self.calls = 0

    def entity_gallery_stats(self, modality="voice"):
        self.calls += 1
        return []


_gc_g.collect()
_g_before = len(_gal._roster)
_g1 = _GalStore()
_gal.allowed(_g1, {}, "voice")
_gal.allowed(_g1, {}, "voice")
check("gallery: a living store's roster is read once and then cached",
      (_g1.calls, len(_gal._roster) - _g_before), (1, 1))
del _g1
_gc_g.collect()
check("gallery: a freed store leaves no roster behind for a new store at its address",
      len(_gal._roster) - _g_before, 0)
# Asserted as the whole record: "words" present with an empty value is exactly
# what an `in sample` check would pass against.
check("queue: a voice sample carries the deep link, the words, and its reach here",
      _qrows[0]["samples"],
      [{"external_id": "ext", "title": "title", "start_pos": 1.0,
        "duration": 2.0, "words": "what this voice says", "content_id": 42,
        "url": "https://youtu.be/ext?t=1",
        "here": {"secs": 2.0, "turns": 1},
        # PRESENT and None, not absent: the console keys "not this one" on the
        # key's presence with a number, so the two states must differ
        "agreement": None}])


# The queue's own samples carry the group's agreement, or "not this one" only
# appears after a second request lands.
class _QueueSpaceStore(_QueueStore):
    def clustering_state(self, modality):
        return {"generation": {"run_id": 7, "finished_at": "2026-09-17 08:32:09"},
                "running_since": None}

    def group_centroids(self, modality="voice"):
        return [{"content_id": 42, "local_label": "S1", "cluster_id": 49,
                 "vec": [1.0, 0.0, 0.0], "n_vectors": 9, "secs": 90.0,
                 "generation_run_id": 7},
                {"content_id": 43, "local_label": "S2", "cluster_id": 49,
                 "vec": [0.8, 0.6, 0.0], "n_vectors": 9, "secs": 90.0,
                 "generation_run_id": 7},
                {"content_id": 44, "local_label": "S3", "cluster_id": 50,
                 "vec": [0.0, 1.0, 0.0], "n_vectors": 9, "secs": 90.0,
                 "generation_run_id": 7}]

    def group_names(self, modality="voice"): return {}

    def cluster_samples(self, cluster_id, clips, modality):
        if cluster_id == 49:
            return [{"external_id": "a", "title": "t", "start_pos": 1.0,
                     "duration": 2.0, "words": "w", "content_id": 42,
                     "local_label": "S1"},
                    {"external_id": "b", "title": "t", "start_pos": 2.0,
                     "duration": 2.0, "words": "w", "content_id": 43,
                     "local_label": "S2"}]
        if cluster_id == 50:
            return [{"external_id": "c", "title": "t", "start_pos": 1.0,
                     "duration": 2.0, "words": "w", "content_id": 44,
                     "local_label": "S3"}]
        return super().cluster_samples(cluster_id, clips, modality)


_review.GroupSpace._cache.clear()
_qsp = _review.queue(_QueueSpaceStore(_qplan), _QueueCfg(), top=12, clips=2,
                     modality="voice")
_qby = {r["cluster_id"]: r for r in _qsp}
# read through .get() with defaults: a row that stopped carrying samples would
# otherwise end this file on an IndexError and hide every check after it
_q49 = [(x.get("external_id"), x.get("local_label"), x.get("agreement"))
        for x in (_qby.get(49) or {}).get("samples", [])]
check("queue: a sample says which group it came from and how much that group "
      "agrees with the rest -- on the QUEUE row, with no second request",
      _q49, [("a", "S1", 0.8), ("b", "S2", 0.8)])
_q50 = [(x.get("external_id"), x.get("agreement"))
        for x in (_qby.get(50) or {}).get("samples", [])]
check("queue: ...and a cluster of ONE group has no agreement, which is not 0.0",
      _q50, [("c", None)])
_review.GroupSpace._cache.clear()


# A guess goes in the question only if it could claim anything: the winner by
# votes and its median score can disagree.
class _StandCfg:
    #: the real voice bar, so the check is about the code and not about a stub
    def section(self, k): return {"min_assign": 0.55, "confident_above": 0.65}


_st2829 = _review.standing(
    {"name": "Queen Of Marbles", "score": 0.237, "share": 0.141,
     "rivals": [{"name": "George Jessop", "share": 0.125, "score": 0.249},
                {"name": "Colleen Barrow", "share": 0.094, "score": 0.197}]},
    _StandCfg(), "voice")
check("standing: cluster 2829's guess is not asked -- under the bar, and beaten "
      "by its own runner-up",
      (_st2829.get("asks"), _st2829.get("score"), _st2829.get("bar"),
       (_st2829.get("outranked_by") or {}).get("name"),
       (_st2829.get("outranked_by") or {}).get("score")),
      (False, 0.237, 0.55, "George Jessop", 0.249))
_stok = _review.standing({"name": "Elias", "score": 0.81, "share": 0.93,
                          "rivals": [{"name": "Dan", "share": 0.04, "score": 0.52}]},
                         _StandCfg(), "voice")
check("standing: ...and a guess over the bar its rivals do not beat IS asked",
      (_stok.get("asks"), _stok.get("outranked_by"), _stok.get("name")),
      (True, None, "Elias"))
# The bar is the one attribution NAMES at (min_assign), not `confident_above`.
_stmid = _review.standing({"name": "Elias", "score": 0.58, "share": 0.9, "rivals": []},
                          _StandCfg(), "voice")
check("standing: ...at min_assign, not at confident_above -- 0.58 asks",
      (_stmid.get("asks"), _stmid.get("bar")), (True, 0.55))
_stbeat = _review.standing({"name": "A", "score": 0.70, "share": 0.60,
                            "rivals": [{"name": "B", "share": 0.40, "score": 0.74}]},
                           _StandCfg(), "voice")
check("standing: ...and a name its runner-up outscores is never asked, however high",
      (_stbeat.get("asks"), (_stbeat.get("outranked_by") or {}).get("name")),
      (False, "B"))
check("standing: no vote at all is no guess, and asks nothing",
      (_review.standing(None, _StandCfg(), "voice").get("asks"),
       _review.standing({"name": "?", "score": 0.9}, _StandCfg(), "voice").get("name")),
      (False, None))


# The queue retires on what is actually NAMED, not on a print's guess:
# attribution decides per segment and routinely lands lower. Every cluster here
# scores 1.0, so only the named share separates them.
class _SettledStore(_QueueStore):
    def __init__(self, settled):
        super().__init__({c: [(0, 1.0)] for c in settled})
        self._settled = settled

    def cluster_stats(self, floor, modality):
        return [(c, 3600.0, 4, 100) for c in sorted(self._settled)]

    def cluster_settled(self, modality="voice", only=None):
        out = {}
        for c, share in self._settled.items():
            # a pure cluster with a noisy tail against a real mixture, which a
            # COUNT of names cannot tell apart; cluster 4 is dominance 1.0 off
            # almost nothing named
            top_share = {2: 0.98, 3: 0.4, 4: 1.0}.get(c, 0.0) if share else 0.0
            out[c] = {"total_s": 3600.0, "settled_s": 3600.0 * share,
                      "people": 3 if share else 0,
                      "top_name": "Elias" if share else None,
                      "top_share": top_share,
                      "top_secs": 3600.0 * share * top_share}
        return out


_ss = _SettledStore({1: 0.0, 2: 0.5, 3: 0.95})
_srows = _review.queue(_ss, _QueueCfg(), top=10, clips=1, modality="voice")
check("queue: a cluster a print resembles but nobody named is still asked",
      sorted(r["cluster_id"] for r in _srows), [1, 2])
check("queue: ...and the one whose speech is named is retired",
      [r["cluster_id"] for r in _srows if r["cluster_id"] == 3], [])
# The score still rides as a hint, or the question becomes "who is this?".
check("queue: the print's guess is still carried as a hint",
      sorted((r["cluster_id"], r["similarity"]) for r in _srows),
      [(1, 1.0), (2, 1.0)])
# A cluster mostly named across many people is a merged blob, not an unknown
# voice.
check("queue: a row reports how much of it is already named",
      sorted((r["cluster_id"], r["named_share"], r["people"]) for r in _srows),
      [(1, 0.0, 0), (2, 0.5, 3)])
# By person: one question per person, not one per cluster. Print 0 is Elias,
# print 1 is Dan. 71-73 vote Elias firmly (confident), 74 votes Dan at a low
# score (likely), 75 is split 60/40 (held back), 76 votes Dan at a score
# nothing accepts (weak, held back). 1-48 are settled.
class _PeopleCfg(_QueueCfg):
    def section(self, name):
        if name == "review":
            return {"settled_above": 0.9, "batch_confident_share": 0.9,
                    "batch_confident_score": 0.55, "batch_likely_share": 0.7,
                    "batch_likely_score": 0.45}
        return super().section(name)


_pplan = {c: [(0, 1.0)] for c in range(1, 49)}
_pplan.update({71: [(0, 0.9)] * 10, 72: [(0, 0.8)] * 10, 73: [(0, 0.7)] * 9 + [(1, 0.6)],
               74: [(1, 0.5)] * 8 + [(0, 0.5)] * 2, 75: [(0, 0.9)] * 6 + [(1, 0.9)] * 4,
               76: [(1, 0.2)] * 10})
_pp = _review.by_person(_QueueStore(_pplan), _PeopleCfg(), modality="voice")
check("by person: the offered clusters are grouped by the name they vote for, biggest gain first",
      [(p["name"], [c["cluster_id"] for c in p["clusters"]]) for p in _pp["people"]],
      [("Elias", [71, 72, 73]), ("Dan", [74])])
check("by person: each cluster says which bucket, its vote and one sample with the words",
      [(c["cluster_id"], c["bucket"], c["share"], c["score"], c["sample"]["words"])
       for c in _pp["people"][0]["clusters"]],
      [(71, "confident", 1.0, 0.9, "what this voice says"), (72, "confident", 1.0, 0.8, "what this voice says"),
       (73, "confident", 0.9, 0.7, "what this voice says")])
check("by person: a clear vote at a low score is likely, not confident",
      _pp["people"][1]["clusters"][0]["bucket"], "likely")
check("by person: the gain is the hours the confirm would name",
      (_pp["people"][0]["gain_hours"], _pp["people"][1]["gain_hours"]), (3.0, 1.0))
check("by person: split and weak clusters are held back and counted against their winner",
      (_pp["people"][0]["held"]["split_clusters"], _pp["people"][1]["held"]["weak_clusters"]), (1, 1))
check("by person: the totals say what is open and how much of it is being asked",
      (_pp["totals"]["open_clusters"], _pp["totals"]["confident_hours"], _pp["totals"]["likely_hours"],
       _pp["totals"]["split_hours"], _pp["totals"]["weak_hours"]), (6, 3.0, 1.0, 1.0, 1.0))
check("by person: a settled cluster is not offered", any(c["cluster_id"] <= 48 for p in _pp["people"] for c in p["clusters"]), False)

# `_Facts` answers from `cluster_vote` when it has rows and from the live reads
# otherwise; both must produce the same rows.
_live_q = _review.queue(_QueueStore(_qplan), _QueueCfg(), top=5, modality="voice")
_live_pp = _review.by_person(_QueueStore(_pplan), _PeopleCfg(), modality="voice")


class _TableStore(_QueueStore):
    def __init__(self, plan, cfg):
        super().__init__(plan)
        self.votes = _review.compute_rollup(_QueueStore(plan), cfg, "voice", sample=None)
        for r in self.votes:
            r["computed_at"] = "2026-09-15 00:00:00"
        self.live_reads = 0
    def cluster_votes(self, modality="voice"):
        return self.votes
    def cluster_stats(self, floor, modality):
        self.live_reads += 1; return super().cluster_stats(floor, modality)
    def cluster_settled(self, modality="voice", only=None):
        self.live_reads += 1; return super().cluster_settled(modality, only)
    def iter_observations(self, *a, **k):
        self.live_reads += 1; yield from super().iter_observations(*a, **k)


_ts = _TableStore(_qplan, _QueueCfg())
_tab_q = _review.queue(_ts, _QueueCfg(), top=5, modality="voice")
_strip = lambda rows: [{k: v for k, v in r.items() if k not in ("samples", "sides")} for r in rows]  # noqa: E731
check("facts: the queue from the vote table is the queue from the live reads, row for row",
      _strip(_tab_q), _strip(_live_q))
check("facts: and it made NO live read -- no stats, no settled scan, no vector sampling",
      (_ts.live_reads, _review._Facts(_ts, _QueueCfg(), "voice").source), (0, "table"))
_tp = _TableStore(_pplan, _PeopleCfg())
_tab_pp = _review.by_person(_tp, _PeopleCfg(), modality="voice")
check("facts: the by-person view from the table is the live one",
      ([(p["name"], [c["cluster_id"] for c in p["clusters"]], p["gain_hours"]) for p in _tab_pp["people"]], _tab_pp["totals"]),
      ([(p["name"], [c["cluster_id"] for c in p["clusters"]], p["gain_hours"]) for p in _live_pp["people"]], _live_pp["totals"]))
# Reach differs per cluster, the floor cuts, and one cluster is half named, so
# the table path must rank, cut and carry `top_secs` exactly as the live reads.
class _RankStore(_QueueStore):
    def cluster_stats(self, floor, modality):
        rows = [(c, 100.0 * c, 2, 10) for c in sorted(self._plan, reverse=True)]
        return [r for r in rows if r[1] >= floor]
    def cluster_settled(self, modality="voice", only=None):
        rows = super().cluster_settled(modality, only)
        for c, r in rows.items():
            r["total_s"] = 100.0 * c
            r["settled_s"] = 100.0 * c if c <= 48 else (50.0 * c if c == 60 else 0.0)
            r["top_name"] = "Elias" if c <= 48 or c == 60 else None
            r["top_share"] = 1.0 if c <= 48 or c == 60 else 0.0
            r["top_secs"] = r["settled_s"]
        return rows


class _RankCfg(_QueueCfg):
    def section(self, name):
        return {"min_cluster_s": 5200} if name == "cluster" else super().section(name)


_rk_live = _review.queue(_RankStore(_qplan), _RankCfg(), top=12, modality="voice")
_rk_tab_store = _TableStore(_qplan, _RankCfg()); _rk_tab_store.__class__ = type("_RankTable", (_TableStore, _RankStore), {})
_rk_tab_store.votes = _review.compute_rollup(_RankStore(_qplan), _RankCfg(), "voice", sample=None)
for _r in _rk_tab_store.votes: _r["computed_at"] = "2026-09-15 00:00:00"
_rk_tab = _review.queue(_rk_tab_store, _RankCfg(), top=12, modality="voice")
check("facts: table and live agree on ranking, the extent floor and a half-named cluster",
      ([(r["cluster_id"], r["named_mostly"], r["top_of_cluster"]) for r in _rk_tab],
       [r["cluster_id"] for r in _rk_live][:3]),
      ([(r["cluster_id"], r["named_mostly"], r["top_of_cluster"]) for r in _rk_live], [60, 59, 58]))
check("facts: ...and that fixture really exercises all three (floor cut 49-51, 60 half-named)",
      (len(_rk_live), [r["cluster_id"] for r in _rk_live][-1], next(r["named_mostly"] for r in _rk_live if r["cluster_id"] == 60)),
      (9, 52, "Elias"))
# A cluster the operator finished AFTER the snapshot was written must not be
# offered again, though the snapshot still calls it open.
class _TouchedStore(_TableStore):
    def __init__(self, plan, cfg, touched):
        super().__init__(plan, cfg)
        self._touched = touched
        self.asked = None

    def clusters_touched_since(self, modality, when):
        self.asked = when
        return set(self._touched)


_ts_touch = _TouchedStore(_qplan, _QueueCfg(), {49, 50})
_after = _review.queue(_ts_touch, _QueueCfg(), top=100, modality="voice")
check("facts: a cluster labelled since the snapshot is not offered again",
      ({49, 50} & {r["cluster_id"] for r in _after}, _ts_touch.asked),
      (set(), "2026-09-15 00:00:00"))
check("facts: and everything else is still offered",
      len(_after) > 0 and all(r["cluster_id"] not in (49, 50) for r in _after), True)
# ...and the SAME clusters are offered when nothing has been touched, which is
# what makes the check above about `touched`.
_ts_none = _TouchedStore(_qplan, _QueueCfg(), set())
_before = _review.queue(_ts_none, _QueueCfg(), top=100, modality="voice")
check("facts: with nothing touched since, those very clusters are offered",
      ({49, 50} <= {r["cluster_id"] for r in _before},
       len(_before) - len(_after)), (True, 2))

check("facts: a fixture without the table answers live, so nothing depends on the stage having run",
      _review._Facts(_QueueStore(_qplan), _QueueCfg(), "voice").source, "live")
_roll = {r["cluster_id"]: r for r in _tp.votes}
check("rollup: one row per cluster with reach, named share and the vote",
      (len(_roll), _roll[71]["vote_name"], _roll[71]["vote_share"], _roll[1]["top_name"], _roll[1]["settled_s"], _roll[71]["extent_s"]),
      (len(_pplan), "Elias", 1.0, "Elias", 3600.0, 3600.0))


from src.stages import vote_clusters as _vc                          # noqa: E402


class _VoteWriteStore(_QueueStore):
    def __init__(self, plan):
        super().__init__(plan); self.written = None
    def replace_cluster_votes(self, modality, rows, computed_at, generation_run_id=None):
        self.written = (modality, rows, computed_at); return len(rows)


_vw = _VoteWriteStore(_pplan)
_n = _vc.vote(_vw, _PeopleCfg(), "voice", log=lambda *_: None)
check("vote_clusters: writes one row per cluster, stamped, and reports the count",
      (_n, _vw.written[0], len(_vw.written[1]), len(_vw.written[2])), (len(_pplan), "voice", len(_pplan), 19))
# The group space. Numbers are chosen so each property is exact and readable by
# hand.
import numpy as _np1115                                              # noqa: E402


def _unit(v):
    a = _np1115.asarray(v, dtype=_np1115.float32)
    return a / (_np1115.linalg.norm(a) + 1e-9)


class _SpaceStore:
    def __init__(self, groups, gen=7, names=None, vectors=None, votes=None,
                 entities=(), years=None, dates=None):
        # groups: [(content_id, label, cluster_id, vec, n, secs)]
        self._g = groups
        self._gen, self._names, self._vectors = gen, names or {}, vectors or {}
        self._votes, self._entities, self._years = votes or [], list(entities), years or {}
        # content -> publish date: the era is the point of the share check, so
        # the fixture states it
        self._dates = dates or {}

    def clustering_state(self, modality):
        return {"generation": {"run_id": self._gen, "finished_at": "2026-09-17 08:32:09"},
                "running_since": None}

    def group_centroids(self, modality="voice"):
        return [{"content_id": c, "local_label": l, "cluster_id": k, "vec": _unit(v),
                 "n_vectors": n, "secs": s, "generation_run_id": self._gen}
                for c, l, k, v, n, s in self._g]

    def group_names(self, modality="voice"): return dict(self._names)

    def contents_by_id(self, ids):
        return {int(i): {"external_id": f"vid{i}", "title": f"Work {i}",
                         "published_at": self._dates.get(int(i), "2022-05-01")}
                for i in set(ids)}

    def cluster_vectors(self, cluster_id, modality="voice"):
        return self._vectors.get(cluster_id, [])

    def cluster_votes(self, modality="voice"): return list(self._votes)
    def clusters_touched_since(self, modality, when): return set()
    def human_names_on_cluster(self, cluster_id, modality="voice", content_id=None,
                               exclude_groups=None):
        return [{"entity_id": 1, "name": n, "observations": 4, "seconds": 40.0}
                for n in {v for k, v in self._names.items()
                          if any(g[0] == k[0] and g[1] == k[1] and g[2] == cluster_id for g in self._g)}]
    def entity_names(self): return {e.id: e.name for e in self._entities}
    def get_entities(self): return list(self._entities)
    def labelled_seconds_by_year(self, entity_id, modality="voice"):
        return dict(self._years.get(entity_id, {}))


class _Ent:
    def __init__(self, id, name, type="person", gallery_override=None):
        self.id, self.name, self.type, self.gallery_override = id, name, type, gallery_override


class _SpaceCfg:
    #: the real bars, so the checks are about the code and not about a stub
    _S = {"attribute": {"min_assign": 0.55, "confident_above": 0.65},
          "gallery": {"min_appearances": 3, "min_total_extent": 300, "rule": "all",
                      "exclude_types": ["caller"]},
          "cluster": {"era_years": 3, "min_cluster_s": 0},
          "review": {"settled_above": 0.9}}
    def section(self, k): return dict(self._S.get(k, {}))


# g1 and g2 are one cluster and 0.800 apart; g3 is a DIFFERENT cluster and
# 0.982 from g2: a stranger closer than the cluster is to itself.
_G = [(1, "A", 10, [1.0, 0.0, 0.0], 100, 300.0),
      (2, "A", 10, [0.8, 0.6, 0.0], 100, 300.0),
      (3, "A", 20, [0.9, 0.43589, 0.0], 50, 100.0),
      (4, "A", 40, [0.6, 0.8, 0.0], 40, 80.0),
      (5, "A", 50, [0.3, 0.954, 0.0], 30, 60.0),
      (6, "A", 60, [0.0, 0.0, 1.0], 30, 60.0)]
_sst = _SpaceStore(_G, names={(3, "A"): "Dan"},
                   vectors={10: [(1, "A", _unit([1, 0, 0])), (1, "A", _unit([0.99, 0.141, 0])),
                                 (1, "A", _unit([1, 0.02, 0])), (1, "A", _unit([0.995, 0.1, 0])),
                                 (1, "A", _unit([1, 0.01, 0])), (1, "A", _unit([0.999, 0.045, 0])),
                                 (1, "A", _unit([1, 0.03, 0])), (1, "A", _unit([0.998, 0.063, 0]))]})
_review.GroupSpace._cache.clear()
_space = _review.GroupSpace.get(_sst, "voice")
check("GroupSpace: one matrix per modality, unit rows, stamped with the generation",
      (_space.M.shape, _space.generation, _space.stale,
       round(float(_np1115.linalg.norm(_space.M[0])), 3)), ((6, 3), 7, False, 1.0))

_coh = _review.coherence(_sst, _SpaceCfg(), 10, "voice")
check("coherence: the cluster's own minimum, against the floor linkage guarantees",
      (_coh["groups"], _coh["internal_min"], _coh["floor"]), (2, 0.8, 0.600))
check("coherence: a stranger closer than the cluster is to itself is CROWDED",
      (_coh["nearest_stranger"], _coh["crowded"]), (0.982, True))
# the control that gives the number meaning: the same voice in one sitting
check("coherence: the same-call ceiling comes from an interleaved split of one group",
      _coh["per_group"][0]["split_half"] > 0.99, True)
# The second group is outranked by THREE strangers.
check("coherence: each group's own cluster is ranked, so 'my own calls are #N' is on the row",
      [g["own_rank"] for g in _coh["per_group"]], [2, 4])

# A cluster whose own groups are nearest is not crowded: the same code path, so
# the flag above is a measurement and not a constant.
_G2 = list(_G) + [(7, "A", 60, [0.0, 0.05, 0.9987], 30, 60.0)]
_sst2 = _SpaceStore(_G2)
_review.GroupSpace._cache.clear()
_coh2 = _review.coherence(_sst2, _SpaceCfg(), 60, "voice")
check("coherence: when its own groups are nearest, the cluster is not crowded",
      (_coh2["crowded"], _coh2["internal_min"] > _coh2["nearest_stranger"]), (False, True))

_review.GroupSpace._cache.clear()
_nb = _review.neighbourhood(_sst, _SpaceCfg(), 10, "voice", k=3)
check("neighbourhood: nearest groups anywhere, own excluded, named marked",
      [(n["cluster_id"], n["sim"], n["named"]) for n in _nb["nearest"]],
      [(20, 0.992, "Dan"), (40, 0.822, None), (50, 0.586, None)])
check("neighbourhood: and how many sit above each bar the archive actually uses",
      (_nb["groups_above_min_assign"], _nb["groups_above_confident"], _nb["bars"]),
      (3, 2, {"min_assign": 0.55, "confident_above": 0.65}))

# REACH: both bars are reported and they differ; reading the confident column
# as the blast radius is the bug.
_review.GroupSpace._cache.clear()
_rc = _review.reach(_sst, _SpaceCfg(), 10, "voice")
check("reach: clusters a print from this would CLAIM, at the bar attribution assigns at",
      (_rc["at_min_assign"]["bar"], _rc["at_min_assign"]["clusters"]), (0.55, 3))
check("reach: ...and at the confident bar, which is a smaller and different number",
      (_rc["at_confident"]["bar"], _rc["at_confident"]["clusters"]), (0.65, 2))
check("reach: the hours differ too, so neither column can stand in for the other",
      _rc["at_min_assign"]["hours"] > _rc["at_confident"]["hours"], True)
check("reach: the list names who is already known in the claimed clusters",
      [(t["cluster_id"], t["named"]) for t in _rc["top"]][:1], [(20, "Dan")])

_votes = [{"cluster_id": 10, "extent_s": 600.0, "n_content": 2, "n_obs": 40,
           "total_s": 600.0, "settled_s": 0.0, "people": 0, "top_name": None,
           "top_share": 0.0, "top_secs": 0.0, "spread_share": 0.0, "vote_name": None,
           "vote_score": None, "vote_share": None, "rivals": [], "proposal_name": None,
           "proposal_conf": None, "computed_at": "2026-09-17 09:00:00"}]
_ents = [_Ent(1, "Dan"), _Ent(2, "The Notorious", type="caller"), _Ent(3, "Elias")]
_cst = _SpaceStore(_G, names={(3, "A"): "Dan"}, votes=_votes, entities=_ents,
                   years={3: {"2021": 90000.0, "2022": 30000.0}},
                   dates={1: "2021-05-01", 2: "2023-05-01"})
_review.GroupSpace._cache.clear()
_c_new = _review.consequence(_cst, _SpaceCfg(), 10, "voice", "Somebody New", learn=True)
check("consequence: a NEW person in a crowded neighbourhood is told what the print would claim",
      (_c_new["person"]["exists"], _c_new["print"]["teaches"], _c_new["print"]["competes"],
       _c_new["print"]["crowded"], _c_new["print"]["reach"]["at_min_assign"]["clusters"]),
      (False, True, True, True, 3))
_review.GroupSpace._cache.clear()
_c_caller = _review.consequence(_cst, _SpaceCfg(), 10, "voice", "Somebody New", learn=True, type="caller")
check("consequence: named as a CALLER, the print never competes -- and says why",
      (_c_caller["print"]["competes"], "caller" in (_c_caller["print"]["why"] or "")), (False, True))
_review.GroupSpace._cache.clear()
_c_nolearn = _review.consequence(_cst, _SpaceCfg(), 10, "voice", "Elias", learn=False)
check("consequence: don't-learn teaches nothing, so there is no reach to report",
      (_c_nolearn["print"]["teaches"], _c_nolearn["print"]["competes"], "reach" in _c_nolearn["print"]),
      (False, False, False))
_review.GroupSpace._cache.clear()
_c_eth = _review.consequence(_cst, _SpaceCfg(), 10, "voice", "Elias", learn=True)
# groups 1 and 2 publish in 2022 and 2020 by the stub's date rule; the share is
# what this cluster would ADD over what that era's print already has
check("consequence: the share of the person's print, per era, is what decides don't-learn (#1101)",
      [(e["era"], e["adds_s"], e["has_s"]) for e in _c_eth["print"]["share"]],
      [("2019-2021", 300.0, 90000.0), ("2022-2024", 300.0, 30000.0)])
check("consequence: ...so a big archive makes the share small, which is the whole point",
      [e["share"] < 0.01 for e in _c_eth["print"]["share"]], [True, True])
_review.GroupSpace._cache.clear()
_c_clash = _review.consequence(_cst, _SpaceCfg(), 20, "voice", "Somebody New", learn=True)
check("consequence: and it says who already named these turns, before anything is written",
      [n["name"] for n in _c_clash["conflicts"]], ["Dan"])
_review.GroupSpace._cache.clear()


# One group in a cluster can be someone else. Other tight clusters are in the
# fixture on purpose: the "unusually low" bar is the ARCHIVE's own
# same-cluster distribution, so a fixture holding only the cluster under test
# makes that cluster define its own bar.
_TIGHT = [(10 + i, "A", 90 + i, v, 40, 100.0) for i, v in enumerate(
    [[0.0, 0.0, 1.0], [0.0, 0.0995, 0.995],
     [0.0, 1.0, 0.0], [0.0995, 0.995, 0.0],
     [0.7071, 0.0, 0.7071], [0.7643, 0.0, 0.6448]])]
_TIGHT = [(c, l, 90 + (i // 2), v, n, secs) for i, (c, l, _k, v, n, secs) in enumerate(_TIGHT)]
_ODD = [(1, "A", 10, [1.0, 0.0, 0.0], 80, 300.0),
        (2, "A", 10, [0.995, 0.0999, 0.0], 80, 300.0),     # with g1: 0.995
        (3, "A", 10, [0.7, 0.7141, 0.0], 20, 80.0),        # the odd one
        (4, "A", 99, [0.0, 0.0, 1.0], 40, 100.0)] + _TIGHT
_review.GroupSpace._cache.clear()
_oc = _review.coherence(_SpaceStore(_ODD), _SpaceCfg(), 10, "voice")
_ag = {(g["group"]["content_id"], g["group"]["local_label"]): g["agreement"]
       for g in _oc["per_group"]}
# agreement is the MEAN against the rest, so the odd member drags its
# neighbours down too: the flag compares them with each other
check("coherence: every group says how much it agrees with the rest of its own cluster",
      [round(_ag[(1, "A")], 3), round(_ag[(2, "A")], 3), round(_ag[(3, "A")], 3)],
      [0.848, 0.881, 0.734])
check("coherence: ...and the odd member is the lowest of them",
      min(_ag, key=lambda k: _ag[k]), (3, "A"))
_odd1115 = _oc["odd_one_out"] or {}
check("coherence: and the one that agrees least is named, so a sample from it can be marked",
      (_odd1115.get("content_id"), _odd1115.get("local_label")), (3, "A"))
# the flag is a measurement, not "the minimum, always"
_review.GroupSpace._cache.clear()
_even = _review.coherence(_SpaceStore(
    [(1, "A", 10, [1.0, 0.0, 0.0], 80, 300.0),
     (2, "A", 10, [0.995, 0.0999, 0.0], 80, 300.0),
     (3, "A", 10, [0.99, 0.1411, 0.0], 80, 300.0),
     (4, "A", 99, [0.0, 0.0, 1.0], 40, 100.0)] + _TIGHT), _SpaceCfg(), 10, "voice")
check("coherence: a cluster whose groups all agree has no odd one out",
      _even["odd_one_out"], None)
_review.GroupSpace._cache.clear()


# Compare: the answer is never the raw similarity, but the similarity against
# each side's own calls, whether linkage would merge them, and archive rank.
_cmp_store = _SpaceStore(_G, names={(3, "A"): "Dan"})
_review.GroupSpace._cache.clear()
_cm = _review.compare(_cmp_store, _SpaceCfg(), "cluster:10", "cluster:20", "voice")
check("compare: the pair's similarity, and EVERY pair between the two sides",
      (_cm["sim"], _cm["pairs"]["min"], _cm["pairs"]["max"]), (0.992, 0.9, 0.982))
check("compare: ...against the floor complete linkage would need to merge them",
      (_cm["pairs"]["floor"], _cm["pairs"]["would_merge"]), (0.6, True))
check("compare: what A's own groups score against each other -- the control",
      (_cm["a_own"]["groups"], _cm["a_own"]["best"], _cm["a_own"]["worst"]), (2, 0.8, 0.8))
# BOTH facts: this scores like a real cluster's own pairs AND beats what A's own
# groups score against each other. That is a missed merge; the same flag with a
# LOW similarity is a confusion.
check("compare: a score above what real clusters hold reads as the same voice",
      _cm["verdict"], "same")
# read so that a dropped control FAILS rather than raising on `0.99 > None`
_own_best = _cm["a_own"]["best"]
check("compare: ...and that it outranks A's own groups is reported alongside, not instead",
      (_cm["outranks_own"], _own_best,
       _own_best is not None and _cm["sim"] > _own_best),
      (True, 0.8, True))
check("compare: and where B ranks for A among every group there is",
      (_cm["rank_of_b"], _cm["groups"]), (1, 6))

_review.GroupSpace._cache.clear()
_cg = _review.compare(_cmp_store, _SpaceCfg(), "group:1/A", "group:6/A", "voice")
check("compare: a single group is addressable, and an orthogonal one is apart",
      (_cg["a"]["kind"], _cg["a"]["groups"], _cg["sim"], _cg["verdict"]),
      ("group", 1, 0.0, "apart"))
check("compare: ...and linkage would not merge them",
      _cg["pairs"]["would_merge"], False)

_review.GroupSpace._cache.clear()
_cp = _review.compare(_cmp_store, _SpaceCfg(), "person:Dan", "cluster:10", "voice")
check("compare: a person is their named groups, so the same question serves both",
      (_cp["a"]["kind"], _cp["a"]["label"], _cp["a"]["groups"]), ("person", "Dan", 1))
_review.GroupSpace._cache.clear()
check("compare: a side nobody knows is named, not guessed at",
      "error" in (_review.compare(_cmp_store, _SpaceCfg(), "person:Nobody", "cluster:10", "voice") or {}),
      True)
_review.GroupSpace._cache.clear()


# The space is bimodal, so a similarity is read against the field it sits in:
# clearing the floor and being below every real cluster's 5th percentile can
# be the same number.
_F = [(1, "A", 10, [1.0, 0.0, 0.0], 50, 100.0),
      (2, "A", 10, [0.99, 0.141, 0.0], 50, 100.0),      # same cluster: 0.990
      (3, "B", 20, [0.0, 1.0, 0.0], 50, 100.0),
      (4, "B", 20, [0.141, 0.99, 0.0], 50, 100.0),      # same cluster: 0.990
      (5, "C", 30, [0.0, 0.0, 1.0], 50, 100.0),
      (6, "C", 30, [0.0, 0.141, 0.99], 50, 100.0)]
_fst = _SpaceStore(_F)
_review.GroupSpace._cache.clear()
_fs = _review.GroupSpace.get(_fst, "voice")
_fld = _fs.field()
_same, _diff = _fld.get("same") or {}, _fld.get("different") or {}
check("field: same-cluster pairs are described by percentile, not by one number",
      (_same.get("p5"), _same.get("p50"), _same.get("pairs")), (0.99, 0.99, 3))
# `or` would swallow a legitimate 0.0: unrelated voices score about zero
check("field: and pairs from different clusters are the control they are read against",
      (_diff.get("p50", 9.0) < 0.3, _diff.get("above_min_assign", 9.0) < 0.2),
      (True, True))
# placed against the field's own percentiles: strangers are orthogonal here, so
# 0.05 is ABOVE their median and the honest answer is 50, not None
check("field: a similarity can then be placed -- how unusual is it for strangers to score this",
      (_fs.percentile_of_field(0.99), _fs.percentile_of_field(_diff.get("p50", 9.0)),
       _fs.percentile_of_field(_diff.get("p50", 9.0) - 0.01)),
      (99.0, 50.0, None))

# a cluster whose own worst pair is below what real clusters hold is weak, a
# different claim from "it cleared the floor"
_W = [(1, "A", 10, [1.0, 0.0, 0.0], 50, 100.0),
      (2, "A", 10, [0.62, 0.7846, 0.0], 50, 100.0),     # its own worst pair: 0.620
      (3, "B", 20, [0.0, 1.0, 0.0], 50, 100.0),
      (4, "B", 20, [0.02, 0.9998, 0.0], 50, 100.0),
      (5, "C", 30, [0.0, 0.0, 1.0], 50, 100.0),
      (6, "C", 30, [0.0, 0.02, 0.9998], 50, 100.0)]
_review.GroupSpace._cache.clear()
_wc = _review.coherence(_SpaceStore(_W), _SpaceCfg(), 10, "voice")
check("field: a cluster looser than almost every real one is flagged weak, floor or no floor",
      (_wc["internal_min"], _wc["internal_min"] > 0.600, _wc["weak"]), (0.62, True, True))
_review.GroupSpace._cache.clear()
_sc = _review.coherence(_SpaceStore(_F), _SpaceCfg(), 10, "voice")
check("field: ...and an ordinary cluster is not",
      (_sc["internal_min"], _sc["weak"]), (0.99, False))
_review.GroupSpace._cache.clear()
_nbf = _review.neighbourhood(_SpaceStore(_F), _SpaceCfg(), 10, "voice")
check("field: the neighbourhood says what share clears the bar HERE against the archive's own share",
      (_nbf.get("groups"), _nbf.get("share_above_min_assign"),
       (_nbf.get("field_share_above_min_assign") if _nbf.get("field_share_above_min_assign") is not None else 1) < 0.2),
      (4, 0.0, True))
_review.GroupSpace._cache.clear()


# Every panel quotes ITS OWN modality's bar: quoting the voice bar on a face
# cluster understates the blast radius.
class _TwoBarCfg:
    #: the real deployment's two sections, which differ on purpose
    _S = {"attribute": {"min_assign": 0.55, "confident_above": 0.65},
          "identify_faces": {"min_assign": 0.50, "confident_above": 0.50},
          "gallery": {"min_appearances": 3, "min_total_extent": 300, "rule": "all"},
          "cluster": {"era_years": 3, "min_cluster_s": 0},
          "review": {"settled_above": 0.9}}
    def section(self, k): return dict(self._S.get(k, {}))


_review.GroupSpace._cache.clear()
_bar_v = _review.neighbourhood(_SpaceStore(_G), _TwoBarCfg(), 10, "voice")
_review.GroupSpace._cache.clear()
_bar_f = _review.neighbourhood(_SpaceStore(_G), _TwoBarCfg(), 10, "face")
check("bars: a voice panel quotes the voice bars, a face panel the face ones",
      ((_bar_v.get("bars") or {}).get("min_assign"),
       (_bar_v.get("bars") or {}).get("confident_above"),
       (_bar_f.get("bars") or {}).get("min_assign"),
       (_bar_f.get("bars") or {}).get("confident_above")),
      (0.55, 0.65, 0.50, 0.50))
_review.GroupSpace._cache.clear()
_rch_f = _review.reach(_SpaceStore(_G), _TwoBarCfg(), 10, "face")
check("bars: ...and reach prices the blast radius at the bar that CLAIMS",
      ((_rch_f.get("at_min_assign") or {}).get("bar"),
       (_rch_f.get("at_confident") or {}).get("bar")),
      (0.50, 0.50))
# The field's own share is measured at that same bar.
_review.GroupSpace._cache.clear()
_sp_f = _review.GroupSpace.get(_SpaceStore(_G), "face")
check("bars: ...and the field measures its share at the modality's bar, not 0.55",
      (_sp_f.field().get("bar"), _sp_f.field(0.5).get("bar")), (0.5, 0.5))
_review.GroupSpace._cache.clear()
_sp_v = _review.GroupSpace.get(_SpaceStore(_G), "voice")
check("bars: ...which for voice is still 0.55", _sp_v.field().get("bar"), 0.55)
_review.GroupSpace._cache.clear()


# Auditing a name: the DATE SPAN is the tell. Widest span FIRST, because that
# row is the one most likely to be two people.
from src import rollup as _ru1115                                    # noqa: E402

_efc_rows = [
    {"cluster_id": 4124, "method": "human", "observations": 188, "works": 2,
     "first_at": "2017-10-21", "last_at": "2017-10-21", "lo": 1.0, "hi": 1.0},
    {"cluster_id": 4124, "method": "faceprint", "observations": 40, "works": 5,
     "first_at": "2024-08-08", "last_at": "2026-06-10", "lo": 0.5, "hi": 0.6},
    {"cluster_id": 869, "method": "human", "observations": 274, "works": 1,
     "first_at": "2020-08-20", "last_at": "2020-08-20", "lo": 1.0, "hi": 1.0},
]
_efc = _ru1115.fold_entity_clusters(_efc_rows)
check("audit: the two methods on one cluster fold into ONE row",
      [(r["cluster_id"], r["observations"], sorted(r["methods"])) for r in _efc],
      [(4124, 228, ["faceprint", "human"]), (869, 274, ["human"])])
check("audit: ...whose span runs from the earliest to the latest, across methods",
      [(r["first"], r["last"], r["years"]) for r in _efc],
      [("2017-10-21", "2026-06-10", 9), ("2020-08-20", "2020-08-20", 0)])
# THE ORDER IS THE WARNING: ranked by size, the widest cluster would be read
# second.
check("audit: the widest span is first, even though the other cluster is bigger",
      [r["cluster_id"] for r in _efc], [4124, 869])
# A confidence of 0.0 is a real measurement, not a missing one.
check("audit: a zero confidence survives as zero, not as absent",
      _ru1115.fold_entity_clusters(
          [{"cluster_id": 1, "method": "m", "observations": 1, "works": 1,
            "first_at": "2020-01-01", "last_at": "2020-01-01",
            "lo": 0.0, "hi": 0.0}])[0]["methods"]["m"]["lo"],
      0.0)


# Nothing else writes `group_centroid`, and every view degrades to None when it
# is empty, so a stage that stopped writing would fail silently.
from src.stages import cluster as _clu1115                           # noqa: E402


class _ClusterStore:
    def __init__(self, obs):
        self._obs, self.clusters, self.centroids = obs, None, None

    def iter_observations(self, modality=None, with_embedding=False):
        return iter(self._obs)

    def set_clusters(self, triples, modality="voice"): self.clusters = list(triples)

    def replace_group_centroids(self, modality, rows, generation_run_id=None):
        self.centroids = (modality, rows, generation_run_id); return len(rows)


class _Obs:
    def __init__(self, content_id, label, a, b):
        self.content_id, self.local_label, self.start_pos, self.end_pos = content_id, label, a, b


class _ClusterCtx:
    def __init__(self, store):
        self.store, self.run_id, self.log = store, 99, (lambda *_: None)
        self.cfg = type("C", (), {"section": staticmethod(
            lambda k: {"method": "complete", "distance": 0.40, "distance_voice": 0.40})})()


_cobs = [(_Obs(1, "S0", 0.0, 30.0), _unit([1.0, 0.0, 0.0])),
         (_Obs(1, "S0", 30.0, 50.0), _unit([0.99, 0.141, 0.0])),
         (_Obs(2, "S0", 0.0, 10.0), _unit([0.98, 0.199, 0.0])),
         (_Obs(1, "S1", 50.0, 70.0), _unit([0.0, 0.0, 1.0]))]
_cstore = _ClusterStore(_cobs)
_clu1115._cluster_modality(_ClusterCtx(_cstore), "voice")
# bound defensively: a stage that stopped writing leaves this None, and an
# unpack would end the file on a traceback and hide every check below it
_modality, _rows, _genrun = _cstore.centroids or (None, [], None)
check("cluster: the stage keeps one centroid row per group it clustered",
      (_modality, len(_rows), _genrun), ("voice", 3, 99))
check("cluster: ...each carrying the cluster linkage put it in",
      sorted((r["content_id"], r["local_label"], r["cluster_id"] == _rows[0]["cluster_id"])
             for r in _rows),
      [(1, "S0", True), (1, "S1", False), (2, "S0", True)])
check("cluster: ...the vectors behind it and its seconds, so a centroid over 2 turns "
      "and one over 300 are distinguishable",
      sorted((r["n_vectors"], round(r["secs"], 1)) for r in _rows),
      [(1, 10.0), (1, 20.0), (2, 50.0)])
check("cluster: ...and the centroid is the unit row that was clustered, not a raw sum",
      round(float(_np1115.linalg.norm(_rows[0]["vec"])), 3), 1.0)
check("cluster: the ids written to observations and to the centroids are the same ones",
      sorted({int(c) for _a, _b, c in _cstore.clusters}),
      sorted({int(r["cluster_id"]) for r in _rows}))


# The stage's own heartbeat is loud and retried, and a lost claim is reported.
class _BeatStore:
    """release() counts: the next beat must get a fresh connection."""

    def __init__(self, script):
        self.script, self.beats, self.released = list(script), 0, 0

    def heartbeat(self, run_id):
        self.beats += 1
        step = self.script.pop(0) if self.script else True
        if step == "raise":
            raise RuntimeError("connection closed")
        return step

    def release(self):
        self.released += 1


class _BeatCtx:
    def __init__(self, store, run_id=7):
        self.store, self.run_id, self.log = store, run_id, None


def _beat_log():
    said = []
    say = lambda m: said.append(("say", m))                          # noqa: E731
    say.warning = lambda m: said.append(("warn", m))
    say.error = lambda m: said.append(("err", m))
    return said, say


_bsaid, _bsay = _beat_log()
_bstore = _BeatStore(["raise", True, True])
_bctx = _BeatCtx(_bstore); _bctx.log = _bsay
_bfn = _clu1115._beater(_bctx)
_bfn(); _bfn(); _bfn()
# read through .get(): a beater that returned None here would otherwise end
# the file on an AttributeError and take every check below it with it
_bstate = getattr(_bfn, "state", {}) or {}
check("cluster: a raising heartbeat is named, the connection dropped, and beating goes on",
      (_bstore.beats, _bstore.released, _bstate.get("beats"), _bstate.get("gave_up"),
       [lvl for lvl, m in _bsaid if "heartbeat failed" in str(m)]),
      (3, 1, 2, False, ["warn"]))

_bsaid, _bsay = _beat_log()
_bstore = _BeatStore(["raise", "raise", "raise", True])
_bctx = _BeatCtx(_bstore); _bctx.log = _bsay
_bfn = _clu1115._beater(_bctx)
for _ in range(5):
    _bfn()
_bstate = getattr(_bfn, "state", {}) or {}
check("cluster: ...three in a row give up, at error, and stop touching the store",
      (_bstore.beats, _bstate.get("gave_up"),
       [lvl for lvl, m in _bsaid if "giving up" in str(m)]),
      (3, True, ["err"]))

_bsaid, _bsay = _beat_log()
_bstore = _BeatStore([True, False, True])
_bctx = _BeatCtx(_bstore); _bctx.log = _bsay
_bfn = _clu1115._beater(_bctx)
_bfn(); _bfn(); _bfn()
_bstate = getattr(_bfn, "state", {}) or {}
check("cluster: ...and a lost claim is said WHILE the stage is still running, once",
      (_bstate.get("lost"), _bstate.get("gave_up"),
       [lvl for lvl, m in _bsaid if "claim was lost" in str(m)]),
      (True, False, ["err"]))

# only False is the ledger saying the claim went; None asserts nothing
_bsaid, _bsay = _beat_log()
_bstore = _BeatStore([None, None])
_bctx = _BeatCtx(_bstore); _bctx.log = _bsay
_bfn = _clu1115._beater(_bctx)
_bfn(); _bfn()
check("cluster: ...a store that answers nothing at all is not a lost claim",
      ((getattr(_bfn, "state", {}) or {}).get("lost"), len(_bsaid)), (False, 0))

check("cluster: a stage called directly, with no run to tell, still has no beater",
      _clu1115._beater(_BeatCtx(_BeatStore([]), run_id=None)), None)


# The gallery excludes a type absolutely: not even an override may let it
# compete.
from src import gallery as _gal1115                                  # noqa: E402

_gcfg = {"min_appearances": 3, "min_total_extent": 300, "rule": "all", "exclude_types": ["caller"]}
_row = lambda t, ov=None: {"type": t, "gallery_override": ov, "appearances": 9, "extent": 9000.0}
check("gallery: a caller never qualifies, however much they speak",
      _gal1115.qualifies(_row("caller"), _gcfg), False)
check("gallery: ...not even forced in by an override -- change the kind instead",
      _gal1115.qualifies(_row("caller", True), _gcfg), False)
check("gallery: a person with the same numbers does qualify",
      _gal1115.qualifies(_row("person"), _gcfg), True)
check("gallery: an override still forces an ordinary person OUT",
      _gal1115.qualifies(_row("person", False), _gcfg), False)
check("gallery: and with no exclusions configured the kind decides nothing",
      _gal1115.qualifies(_row("caller"), {k: v for k, v in _gcfg.items() if k != "exclude_types"}), True)
check("gallery: the roster key carries the exclusions, so changing them is a new roster",
      "exclude_types" in _gal1115.ROSTER_KEYS, True)


check("graph: settle_by_vote follows vote_clusters, which follows every pass that moves a vote -- and a label",
      (AFTER["settle_by_vote"], sorted(AFTER["vote_clusters"])),
      (("vote_clusters",), ["attribute", "build_faceprints", "build_prints", "cluster", "cluster_faces", "identify_faces", "label"]))

# settle by vote: only a CONFIDENT vote settles, and it is recorded
from src.stages import settle_by_vote as _sbv  # noqa: E402


class _SettleStore(_QueueStore):
    def __init__(self, plan):
        super().__init__(plan)
        self.settled, self.verdicts = [], []

    def settle_cluster_claims(self, cluster_id, entity_id, modality="voice", methods=("voiceprint", "faceprint")):
        self.settled.append((cluster_id, entity_id, modality))
        return 0 if cluster_id == 72 else 5

    def set_cluster_verdict(self, cluster_id, modality, verdict, note=None):
        self.verdicts.append((cluster_id, modality, verdict, note))

    def clusters_with_flagged_claims(self, modality="voice", methods=("voiceprint", "faceprint")):
        return {71, 72, 73, 74, 75, 76}


_sst = _SettleStore(_pplan)
_sres = _sbv.settle(_sst, _PeopleCfg(), "voice", log=lambda *_: None)
check("settle by vote: only the confident clusters are settled, for the entity they vote",
      _sst.settled, [(71, 10, "voice"), (72, 10, "voice"), (73, 10, "voice")])
check("settle by vote: a verdict is recorded only where a claim actually changed",
      _sst.verdicts, [(71, "voice", "settled_by_vote", "Elias"), (73, "voice", "settled_by_vote", "Elias")])
check("settle by vote: the stage reports what it did", (_sres["clusters"], _sres["claims"]), (2, 10))


# Settle by vote over retired clusters. 1 votes Elias and was named Elias ->
# settled. 2 votes Elias but was named Dan -> left alone. 3 votes and was named
# Elias, but Elias holds only half the named part (mixed) -> left alone. 4 has
# nothing flagged -> never put to the vote.
class _ConcurStore(_SettleStore):
    def cluster_settled(self, modality="voice", only=None):
        rows = super().cluster_settled(modality, only)
        rows[2]["top_name"] = "Dan"
        rows[3]["top_share"] = 0.5
        return rows

    def clusters_with_flagged_claims(self, modality="voice", methods=("voiceprint", "faceprint")):
        return {1, 2, 3, 71, 72, 73, 74, 75, 76}

    def settle_cluster_claims(self, cluster_id, entity_id, modality="voice", methods=("voiceprint", "faceprint")):
        if cluster_id <= 48:
            self.settled.append((cluster_id, entity_id, modality))
            return 7
        return super().settle_cluster_claims(cluster_id, entity_id, modality, methods)


_cst = _ConcurStore(_pplan)
_cres = _sbv.settle(_cst, _PeopleCfg(), "voice", log=lambda *_: None)
check("settle by vote: a retired cluster is settled only when the vote names the person who named it, and that person holds it",
      [s for s in _cst.settled if s[0] <= 48], [(1, 10, "voice")])
check("settle by vote: the open pass is unchanged beside it",
      [s for s in _cst.settled if s[0] > 48], [(71, 10, "voice"), (72, 10, "voice"), (73, 10, "voice")])
check("settle by vote: no settled_by_vote verdict on a cluster a person named",
      [v[0] for v in _cst.verdicts], [71, 73])
check("settle by vote: the two passes are reported apart",
      (_cres["clusters"], _cres["claims"], _cres["agreed_clusters"], _cres["agreed_claims"]), (2, 10, 1, 7))
# "Two people in one cluster" is measured over EVERY claim: the settled share
# only measures how much the machine agreed with itself.
check("mixed: the settled sliver says one person, every claim says two -- that is mixed",
      _review.is_mixed({"top_name": "Elias", "top_share": 0.62, "spread_share": 0.518}), True)
check("mixed: a cluster one person really dominates is not mixed, whatever the sliver said",
      _review.is_mixed({"top_name": "Elias", "top_share": 0.55, "spread_share": 0.91}), False)
# A stranger's claims all name the closest print: one name over everything is
# NOT a mixture.
check("mixed: a stranger whose claims all name one print is not two people",
      _review.is_mixed({"top_name": None, "top_share": 0.0, "spread_share": 0.97}), False)
check("mixed: with no spread computed it falls back to the settled share, as before",
      (_review.is_mixed({"top_name": "Elias", "top_share": 0.4}),
       _review.is_mixed({"top_name": "Elias", "top_share": 0.8}),
       _review.is_mixed({"top_name": None, "top_share": 0.1})),
      (True, False, False))

# A person only ever seen, never heard, still gets a row.


class _PeopleStore:
    def entity_names(self):
        return {1: "Elias", 2: "Ryan Kettering", 3: "A Passerby", 4: "Nobody"}

    def entity_gallery_stats(self, modality="voice"):
        if modality == "voice":                      # Elias alone is ever heard
            return [{"entity_id": 1, "appearances": 674, "extent": 295200.0,
                     "gallery_override": None}]
        return [{"entity_id": 1, "appearances": 600, "extent": 417600.0, "gallery_override": None},
                {"entity_id": 2, "appearances": 116, "extent": 7560.0, "gallery_override": None},
                {"entity_id": 3, "appearances": 1, "extent": 4.0, "gallery_override": None},
                # an entity the stats know and nothing was ever observed for
                {"entity_id": 4, "appearances": 0, "extent": 0.0, "gallery_override": None}]

    def entity_media_all(self, kind):
        return {}


class _PeopleWs:
    slug = "t"
    store = _PeopleStore()


from src import public as _people_mod                                # noqa: E402


class _PeopleCfgOnly:
    @staticmethod
    def section(name):
        return ({"min_appearances": 3, "min_total_extent": 300, "rule": "all"}
                if name == "gallery" else {})


_pub_state_cfg = _people_mod.state.get("cfg")
_people_mod.state["cfg"] = _PeopleCfgOnly()
try:
    _ppl = {r["name"]: r for r in _people_mod._people(_PeopleWs())}
finally:
    if _pub_state_cfg is None:
        _people_mod.state.pop("cfg", None)
    else:
        _people_mod.state["cfg"] = _pub_state_cfg

check("people: someone the camera saw and nobody heard is listed at all",
      "Ryan Kettering" in _ppl, True)
check("people: and is marked never heard rather than shown as zero hours",
      (_ppl["Ryan Kettering"]["heard"], _ppl["Ryan Kettering"]["hours"],
       _ppl["Ryan Kettering"]["seen_content_count"]), (False, 0.0, 116))
check("people: a person who IS heard still says so",
      (_ppl["Elias"]["heard"], _ppl["Elias"]["content_count"]), (True, 674))
check("people: a regular on camera is a regular, and a one-second passer-by is not",
      (_ppl["Ryan Kettering"]["in_gallery"], _ppl["A Passerby"]["in_gallery"]), (True, False))
check("people: somebody never heard AND never seen is not a person the page lists",
      "Nobody" in _ppl, False)

# What the PUBLIC surface may assert about who was here: a floor on time, and
# no claim resting only on flagged evidence.
from src import span as _span                                       # noqa: E402

_rows = [(0.0, 3.0, "Bobby Low"),          # 3s: under the floor
         (10.0, 70.0, "Elias"),            # 60s
         (80.0, 82.0, "Elias"),            # +2s, same person -> 62s in total
         (90.0, 93.0, "Dan"), (95.0, 98.0, "Dan"),   # 3+3 = 6s, over the floor
         (99.0, 100.0, None)]              # an unnamed span is nobody
check("public: a name earns its mention on its TOTAL, so short runs add up and a lone short one does not",
      sorted(_span.worth_naming(_rows, 5.0)), ["Dan", "Elias"])
check("public: at floor 0 every named row counts and nothing is dropped",
      sorted(_span.worth_naming(_rows, 0.0)), ["Bobby Low", "Dan", "Elias"])


class _PresStore:
    """Two speech claims (one settled, one flagged) and a face seen twice."""
    def __init__(self):
        self.asked_settled = None
    def entity_names(self):
        return {1: "Elias", 2: "Bobby Low", 3: "Jay Sutton"}
    def entity_spans(self, content_id, role="speaker", settled_only=False):
        self.asked_settled = settled_only
        rows = [(0.0, 60.0, 1, 0.9)]                       # Elias, settled
        if not settled_only:
            rows.append((100.0, 103.3, 2, 0.561))          # Bobby Low, flagged
        return rows
    def observed_entities(self, content_id, modality="face", role="present"):
        return [(0.0, 40.0, "Jay Sutton"), (50.0, 51.0, "Elias")]
    def observations_for(self, content_id, modality=None, with_embedding=False):
        return []
    def chapters_for(self, content_id):
        return []


_ps = _PresStore()
_open = _span.Presence(_ps, 1)
check("presence: with the gates off an internal caller still sees everything the archive believes",
      (_ps.asked_settled, sorted({n for _a, _b, n in _open.heard}),
       sorted({n for _a, _b, n in _open.seen})),
      (False, ["Bobby Low", "Elias"], ["Elias", "Jay Sutton"]))
_ps2 = _PresStore()
_pub = _span.Presence(_ps2, 1, settled_only=True, floor_s=5.0)
check("presence: the public gates drop the flagged name, and the one-second face, and keep the rest",
      (_ps2.asked_settled, sorted({n for _a, _b, n in _pub.heard}),
       sorted({n for _a, _b, n in _pub.seen})),
      (True, ["Elias"], ["Jay Sutton"]))
# The two lanes are floored SEPARATELY.
check("presence: each lane is floored on its own total, never on the two combined",
      ("Elias" in {n for _a, _b, n in _pub.heard}, "Elias" in {n for _a, _b, n in _pub.seen}),
      (True, False))

# The gallery roster is memoised per store and modality for ROSTER_TTL_S; a
# person's own action forgets it, the machine's writes do not.
from src import gallery as _gal                                     # noqa: E402


class _RosterStore:
    def __init__(self):
        self.reads = 0
    def entity_gallery_stats(self, modality):
        self.reads += 1
        return [{"entity_id": 1, "appearances": 9, "extent": 9e9, "gallery_override": None},
                {"entity_id": 2, "appearances": 0, "extent": 0.0, "gallery_override": None}]
    def entity_vectors(self, modality):
        return [(1, np.array([1.0, 0.0], dtype=np.float32)), (2, np.array([0.0, 1.0], dtype=np.float32))]


_gal.forget()
_rs = _RosterStore(); _gcfg = {"min_appearances": 3, "min_total_extent": 300, "rule": "any"}
_ids1, _ = _gal.matrix(_rs, _gcfg, "voice")
_ids2, _ = _gal.matrix(_rs, _gcfg, "voice")
_gal.matrix(_rs, _gcfg, "voice")
check("gallery: three matrix calls on one store read the roster ONCE, and the roster is what qualifies",
      (_rs.reads, list(_ids1), list(_ids2)), (1, [1], [1]))
_gal.matrix(_rs, _gcfg, "face")
check("gallery: another modality is another roster", _rs.reads, 2)
_rs2 = _RosterStore(); _gal.matrix(_rs2, _gcfg, "voice")
check("gallery: another store is another roster, and does not disturb the first",
      (_rs2.reads, _rs.reads), (1, 2))
_gal.forget(_rs2); _gal.matrix(_rs2, _gcfg, "voice"); _gal.matrix(_rs, _gcfg, "voice")
check("gallery: forget(store) re-reads that store only", (_rs2.reads, _rs.reads), (2, 2))
_ttl = _gal.ROSTER_TTL_S
_gal.ROSTER_TTL_S = 0.0
_gal.matrix(_rs, _gcfg, "voice")
_gal.ROSTER_TTL_S = _ttl
check("gallery: past the TTL the roster is read again", _rs.reads, 3)
_gal.matrix(_rs, {**_gcfg, "min_appearances": 1}, "voice")
check("gallery: a different gallery config is a different roster, never the cached one", _rs.reads, 4)


# Two lanes, one cold roster: the second waits for the first instead of
# paying the read too.
import threading as _thr                                             # noqa: E402
import time as _rt                                                   # noqa: E402


class _SlowRosterStore(_RosterStore):
    def entity_gallery_stats(self, modality):
        _rt.sleep(0.15); return super().entity_gallery_stats(modality)


_gal.forget(); _slow = _SlowRosterStore()
_ths = [_thr.Thread(target=lambda: _gal.matrix(_slow, _gcfg, "voice")) for _ in range(2)]
[t.start() for t in _ths]; [t.join() for t in _ths]
check("gallery: two lanes hitting a cold roster at once read it ONCE", _slow.reads, 1)
_gal.forget()

# A person's own action forgets the roster.
class _LabelStore(_RosterStore):
    def entity_id(self, name, type="person"): self.kind = type; return 7
    def start_run(self, stage, content_id=None): return 1
    def label_cluster(self, *a, **k): return 3
    def unlabel_cluster(self, *a, **k): return 3
    def finish_run(self, run_id, *a): pass


_ls = _LabelStore(); _gal.matrix(_ls, _gcfg, "voice")
_review.label(_ls, 5, "Elias", "voice")
_gal.matrix(_ls, _gcfg, "voice")
check("gallery: a label forgets the roster, so the next pass sees the person it may have qualified",
      _ls.reads, 2)
_review.unlabel(_ls, 5, "voice")
_gal.matrix(_ls, _gcfg, "voice")
check("gallery: an unlabel forgets it too", _ls.reads, 3)
_gal.forget()

# A verdict marks the review cache STALE, never absent: absent means the next
# page load waits for a full rebuild. The judged clusters are hidden until the
# fresh value lands.
import src.serving as _srv                                          # noqa: E402
import src.management as _mgmt                                      # noqa: E402


class _Ws1050:
    def __init__(self):
        self.slug, self.cache, self.stale, self.judged = "t", {}, set(), {}


_kicked = []
_real_refresh = _srv._refresh
_srv._refresh = lambda c, key, fn: _kicked.append(key)
_mgmt._refresh = _srv._refresh
try:
    _w = _Ws1050(); _n = {"compute": 0}
    def _slow():
        _n["compute"] += 1
        return [{"cluster_id": 1}, {"cluster_id": 2}]
    _at0, _v0 = _srv._corpus_entry(_w, "review:voice:20", _slow, ttl=900.0)
    check("stale cache: an absent key is computed on the request, once",
          (_n["compute"], _v0, _kicked), (1, [{"cluster_id": 1}, {"cluster_id": 2}], []))
    _mgmt._drop_review_cache(_w, "voice", judged=[2])
    check("stale cache: a verdict marks the key stale and records what it judged -- it does NOT pop it",
          ("review:voice:20" in _w.cache, "review:voice:20" in _w.stale, sorted(_w.judged["voice"])),
          (True, True, [2]))
    _at1, _v1 = _srv._corpus_entry(_w, "review:voice:20", _slow, ttl=900.0)
    check("stale cache: the next request is served the last value at once and a refresh is kicked, nothing computed inline",
          (_n["compute"], _v1 is _v0, _kicked), (1, True, ["review:voice:20"]))
    check("stale cache: the clusters judged after the served value are the ones to hide",
          (_mgmt._judged_after(_w, "voice", _at1), _mgmt._judged_after(_w, "voice", _at1 + 10)), ({2}, set()))
    _w.cache["review:voice:20"] = (_srv.time.monotonic(), ["fresh"]); _w.stale.discard("review:voice:20")
    check("stale cache: once a fresh value lands (later than the verdict) nothing is hidden",
          _mgmt._judged_after(_w, "voice", _w.cache["review:voice:20"][0]), set())
    _mgmt._drop_review_cache(_w, "voice")          # an unlabel: reopen, hide nothing
    check("stale cache: an unlabel/undismiss marks stale but hides nothing",
          ("review:voice:20" in _w.stale, sorted(_w.judged["voice"])), (True, [2]))
    _kicked.clear()
    check("stale cache: wait=False on an absent key kicks the refresh and returns None instead of holding the request",
          (_srv._corpus_entry(_w, "review:face:people", _slow, ttl=900.0, wait=False), _kicked),
          (None, ["review:face:people"]))
finally:
    _srv._refresh = _real_refresh; _mgmt._refresh = _real_refresh

# A lapsed whole-corpus value is RE-STAMPED, not recomputed, while the data
# version says nothing has landed since.
class _Store1270:
    def __init__(self): self.v = 7
    def data_version(self): return self.v


class _Ws1270:
    def __init__(self, store):
        self.slug, self.cache, self.stale, self.judged, self.versions = "v1270", {}, set(), {}, {}
        self.store = store


_kicked.clear()
_srv._refresh = lambda c, key, fn: _kicked.append(key)
_real_trust = _srv.VERSION_TRUST_S
_srv.VERSION_TRUST_S = 0.0
try:
    _st = _Store1270(); _w7 = _Ws1270(_st); _m = {"n": 0}
    def _agg():
        _m["n"] += 1
        return f"answer {_m['n']}"
    _srv._corpus(_w7, "corpus_stats", _agg, ttl=300.0)
    _w7.cache["corpus_stats"] = (_srv.time.monotonic() - 999, _w7.cache["corpus_stats"][1])
    check("version: a lapsed value with nothing landed since is kept and re-stamped, nothing recomputed",
          (_srv._corpus(_w7, "corpus_stats", _agg, ttl=300.0), _m["n"], _kicked,
           _srv.time.monotonic() - _w7.cache["corpus_stats"][0] < 5), ("answer 1", 1, [], True))
    _st.v = 8
    _w7.cache["corpus_stats"] = (_srv.time.monotonic() - 999, "answer 1")
    check("version: once work has landed, the lapsed value is served and a refresh is kicked, as before",
          (_srv._corpus(_w7, "corpus_stats", _agg, ttl=300.0), _kicked), ("answer 1", ["corpus_stats"]))
    _kicked.clear()
    _w7.versions["corpus_stats"] = (8, _srv.time.monotonic())
    _w7.stale.add("corpus_stats")
    _w7.cache["corpus_stats"] = (_srv.time.monotonic() - 999, "answer 1")
    check("version: a key marked stale is refreshed whatever the version says",
          (_srv._corpus(_w7, "corpus_stats", _agg, ttl=300.0), _kicked), ("answer 1", ["corpus_stats"]))
    _kicked.clear(); _w7.stale.clear()
    _w7.versions["corpus_stats"] = (8, _srv.time.monotonic() - _srv.REUSE_CEILING_S - 1)
    _w7.cache["corpus_stats"] = (_srv.time.monotonic() - 999, "answer 1")
    check("version: past the reuse ceiling a quiet value is recomputed anyway",
          (_srv._corpus(_w7, "corpus_stats", _agg, ttl=300.0), _kicked), ("answer 1", ["corpus_stats"]))
    _kicked.clear()
    _w0 = _Ws1270(None); _w0.cache["k"] = (_srv.time.monotonic() - 999, "old")
    check("version: a store that cannot say its version keeps the old behaviour, refresh on lapse",
          (_srv._corpus(_w0, "k", _agg, ttl=300.0), _kicked), ("old", ["k"]))
finally:
    _srv._refresh = _real_refresh; _srv.VERSION_TRUST_S = _real_trust

_folk = [{"name": "Elias", "gain_hours": 5.0, "clusters": [{"cluster_id": 1, "hours": 3.0}, {"cluster_id": 2, "hours": 2.0}]},
         {"name": "Dan", "gain_hours": 1.0, "clusters": [{"cluster_id": 3, "hours": 1.0}]}]
check("stale cache: the by-person page drops judged clusters, recounts the gain, and drops a person left with nothing",
      _mgmt._without_judged(_folk, {2, 3}),
      [{"name": "Elias", "gain_hours": 3.0, "clusters": [{"cluster_id": 1, "hours": 3.0}]}])
check("stale cache: with nothing judged the page is the cached object itself",
      _mgmt._without_judged(_folk, set()) is _folk, True)
_guide_src = pathlib.Path("console/src/screens/Guide.tsx").read_text()
check("guide screen: a 503 'building' answer is shown as such and retried on its own, not left on skeletons",
      ("e.status === 503" in _guide_src, "setTimeout(load, 20_000)" in _guide_src, "Building the plan" in _guide_src),
      (True, True, True))

# build_prints: a print rests on evidence, and there is a floor
from src.stages import build_prints as _bp  # noqa: E402


class _PrintStore:
    def get_entities(self):
        # no exceptions recorded; the floor governs everyone
        return []

    def __init__(self):
        self.rows, self.cleared = None, []

    def labelled_vectors(self, modality):
        one = np.array([1.0, 0.0], dtype=np.float32)
        # entity 1: 40 min in one era. entity 2: one 20 s turn in that era,
        # and 6 min in another. entity 3: three 30 s turns, 90 s in all.
        return ([(1, "2020-01-01", one, 600.0, 1)] * 4
                + [(2, "2020-06-01", one, 20.0, 2), (2, "2023-06-01", one, 360.0, 3)]
                + [(3, "2020-02-01", one, 30.0, 4)] * 3)

    def entity_names(self):
        return {1: "Elias", 2: "Guest", 3: "Caller"}

    def clear_entity_embeddings(self, modality):
        self.cleared.append(modality)

    def add_embeddings(self, rows):
        self.rows = rows


class _PrintCfg:
    def __init__(self, **cluster):
        self._c = {"era_years": 3, **cluster}

    def section(self, name):
        return self._c if name == "cluster" else {}


_pst = _PrintStore()
_bp._build(StageContext(store=_pst, cfg=_PrintCfg(), run_id=1, log=lambda *_: None), "voice", "m")
check("build_prints: an entity-era under min_print_s (default 300 s) gets no print (#617)",
      sorted((r.entity_id, r.partition) for r in _pst.rows),
      [(1, "2019-2021"), (2, "2022-2024")])
_pst = _PrintStore()
_bp._build(StageContext(store=_pst, cfg=_PrintCfg(min_print_s=0), run_id=1, log=lambda *_: None), "voice", "m")
check("build_prints: the floor is config; at 0 every labelled entity-era is a print",
      sorted((r.entity_id, r.partition) for r in _pst.rows),
      [(1, "2019-2021"), (2, "2019-2021"), (2, "2022-2024"), (3, "2019-2021")])
_pst = _PrintStore()
_bp._build(StageContext(store=_pst, cfg=_PrintCfg(min_print_s=3600), run_id=1, log=lambda *_: None), "voice", "m")
check("build_prints: when nothing clears the floor the existing prints are KEPT, not cleared",
      (_pst.rows, _pst.cleared), (None, []))
_plog = []
_bp._build(StageContext(store=_PrintStore(), cfg=_PrintCfg(), run_id=1, log=_plog.append), "voice", "m")
check("build_prints: what fell under the floor is named in the log",
      sorted(l.split()[0] for l in _plog if "under min_print_s" in l), ["Caller", "Guest"])

check("graph: settling by vote is corpus work after the vote every review page reads (#757, #1052)",
      ("settle_by_vote" in HOST_BY_NAME, HOST_BY_NAME["settle_by_vote"].scope, sorted(AFTER["settle_by_vote"])),
      (True, Scope.CORPUS, ["vote_clusters"]))

check("queue: a row reports the dominant name and its share, not just a count",
      sorted((r["cluster_id"], r["named_mostly"], r["top_share"]) for r in _srows),
      [(1, None, 0.0), (2, "Elias", 0.98)])


# A mixture flag must fire on the tail, not the shoulder: high dominance is the
# norm. Cluster 2 is 98% dominant (good), 3 is 40% (a real mixture), 4 is 100%
# off 1% named: no basis, so no guess and nothing to call mixed.
_mx = _SettledStore({1: 0.0, 2: 0.5, 3: 0.5, 4: 0.01})
_mxrows = {r["cluster_id"]: r
           for r in _review.queue(_mx, _QueueCfg(), top=10, clips=1,
                                  modality="voice")}
check("queue: 98% dominance is not flagged as a mixture",
      _mxrows[2]["mixed"], False)
check("queue: ...40% is",
      _mxrows[3]["mixed"], True)
check("queue: ...and a cluster with no basis for a name is neither",
      (_mxrows[4]["named_mostly"], _mxrows[4]["mixed"]), (None, False))
check("queue: a cluster nothing has named is not a mixture either",
      (_mxrows[1]["named_mostly"], _mxrows[1]["mixed"]), (None, False))
# One number in one place, so the two review surfaces cannot disagree.
check("the mixture bar is the measured tail, not the shoulder",
      (_review.MIXED_BELOW, _review.MIN_GUESS_BASIS), (0.6, 0.05))


# A guess needs a basis, not just a majority of almost nothing named.
class _WorkStore:
    # every content here came from YouTube, so its clips link there
    def find_content_by_external_id(self, ext):
        return _types.SimpleNamespace(uri=f"https://www.youtube.com/watch?v={ext}")

    ROWS = [
        {"cluster_id": 4548, "secs_here": 3504.9, "share_here": 0.813,
         "turns_here": 396, "named_here": 1.4, "named_mostly": "Elias",
         "top_share": 1.0, "top_secs": 1.4, "people": 1,
         "corpus_secs": 3504.9, "corpus_works": 1},
        {"cluster_id": 6041, "secs_here": 780.0, "share_here": 0.182,
         "turns_here": 246, "named_here": 578.0, "named_mostly": "Elias",
         "top_share": 0.99, "top_secs": 572.0, "people": 45,
         "corpus_secs": 697320.0, "corpus_works": 230},
    ]

    def content_clusters(self, content_id, modality="voice"):
        return [dict(r) for r in self.ROWS]

    def cluster_samples(self, cluster_id, n=3, modality="voice",
                        content_id=None):
        return []

    def cluster_sides(self, cluster_id, modality="voice", sides=2, per_side=3):
        return []


_wr = _review.for_content(_WorkStore(), _QueueCfg(), 1, modality="voice")
_by_id = {c["cluster_id"]: c for c in _wr["clusters"]}
# 1.4s of 3,504.9 is 0.04% of the cluster: no guess, however lopsided the
# named part is. 572s of 780 is 73%: a guess with something behind it.
check("work review: a name covering 0.04% of a cluster is not offered as a guess",
      (_by_id[4548]["named_mostly"], _by_id[4548]["top_of_cluster"]),
      (None, 0.0004))
check("work review: ...while a name covering 73% of one is",
      (_by_id[6041]["named_mostly"], _by_id[6041]["top_of_cluster"]),
      ("Elias", 0.7333))
# Withholding the guess must not hide how much is named.
check("work review: how much is named is reported even with no guess",
      [(c["cluster_id"], c["named_share"]) for c in _wr["clusters"]],
      [(4548, 0.0), (6041, 0.741)])
# Coverage over the content is seconds, not clusters: 579.4 of 4,284.9.
check("work review: coverage is named seconds over spoken seconds",
      (round(_wr["spoken_s"], 1), round(_wr["named_s"], 1), _wr["coverage"]),
      (4284.9, 579.4, 0.135))


# The keyframe matrix is allocated once, not three times. tracemalloc is the
# check because the returned matrix looks identical either way.
from src import frames as frames_mod  # noqa: E402


class _FakeObs:
    def __init__(self, cid, pos):
        self.content_id, self.start_pos = cid, pos
        self.id = int(pos)          # the fakes key frames by position


class _FakeFrameStore:
    """All FrameCache reads: iter_observations, the sizing count and the
    watermark probe."""

    def __init__(self, n, dim=64, count=None):
        self._n, self._dim = n, dim
        self._count = n if count is None else count
        self._mark = n - 1

    def observation_vector_count(self, modality):
        return self._count

    def observation_vector_watermark(self, modality):
        return self._mark

    def iter_observations(self, modality=None, with_embedding=False,
                          cluster_ids=None, per_cluster=None, after=None):
        for i in range(self._n):
            if after is not None and i <= after:
                continue
            v = np.zeros(self._dim, dtype=np.float32)
            v[i % self._dim] = 1.0
            yield _FakeObs(i, float(i)), v


_N, _DIM = 4000, 64
_final = _N * _DIM * 4
tracemalloc.start()
_rows, _mat = frames_mod.FrameCache(_FakeFrameStore(_N, _DIM)).matrix()
_peak = tracemalloc.get_traced_memory()[1]
tracemalloc.stop()
# the stored image vectors are float16, so nothing is lost at half precision
check("frames: the matrix is what was asked for",
      (_mat.shape, len(_rows), _mat.dtype), ((_N, _DIM), _N, frames_mod.MATRIX_DTYPE))
# One destination plus the row being written; 2x leaves room for the iterator
# without admitting a second full copy.
check("frames: building it costs one matrix, not three",
      _peak < _final * 2, True)

# The count is a BOUND, not a promise: rows written since the probe must still
# arrive.
_rows2, _mat2 = frames_mod.FrameCache(
    _FakeFrameStore(_N, _DIM, count=_N // 2)).matrix()
check("frames: a stale count grows the array instead of truncating it",
      (_mat2.shape[0], len(_rows2)), (_N, _N))
check("frames: and the rows still line up with the vectors",
      (_rows2[-1], float(_mat2[-1][(_N - 1) % _DIM])), ((_N - 1, float(_N - 1)), 1.0))


class _GradedStore(_FakeFrameStore):
    """Every row a DIFFERENT score, so an ordering is observable: ties rank
    correctly however shuffled, and the check would prove nothing.
    """

    def iter_observations(self, modality=None, with_embedding=False,
                          cluster_ids=None, after=None):
        # Scrambled against the row index: scores climbing WITH position leave
        # an unsorted partition ordered by accident.
        for i in range(self._n):
            v = np.zeros(self._dim, dtype=np.float32)
            v[0] = (((i * 7919) % self._n) + 1) / self._n
            yield _FakeObs(i, float(i)), v


class _FirstAxisEngine:
    def __init__(self, dim): self._d = dim

    def encode_visual_texts(self, texts):
        v = np.zeros(self._d, dtype=np.float32)
        v[0] = 1.0
        return [v]


# argpartition returns the top k in ARBITRARY order.
_hits = frames_mod.search(_GradedStore(200, 8), _FirstAxisEngine(8), "q", limit=5)
check("frames: the top k are the k best, best first",
      [h["content_id"] for h in _hits], [121, 42, 163, 84, 5])
check("frames: and their scores descend",
      [round(h["score"], 3) for h in _hits], [1.0, 0.995, 0.99, 0.985, 0.98])
# The engine may be off: find out before building the matrix.
class _DeadEngine:
    def encode_visual_texts(self, texts):
        raise TimeoutError("the read operation timed out")


class _CountingFrameStore(_GradedStore):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.built = 0

    def iter_observations(self, *a, **k):
        self.built += 1
        return super().iter_observations(*a, **k)


_dead = _CountingFrameStore(200, 8)
try:
    frames_mod.search(_dead, _DeadEngine(), "q", limit=5)
    _raised = "nothing"
except TimeoutError:
    _raised = "TimeoutError"
check("frames: an unreachable engine fails before the matrix is read",
      (_raised, _dead.built), ("TimeoutError", 0))
check("frames: a limit past the end does not fall off it",
      [h["content_id"] for h in frames_mod.search(
          _GradedStore(3, 8), _FirstAxisEngine(8), "q", limit=50)], [1, 2, 0])


# The fakes key every frame as (content_id=i, seconds=i).
_pm_rows = [(i, float(i)) for i in range(12)] + [(3, 100.0), (3, 130.0), (3, 131.0)]
_pm = frames_mod.presence_mask(_pm_rows, [(3, 99.0, 140.0), (3, 110.0, 120.0), (7, 7.0, 7.0)])
check("frames: the mask is the frames inside a person's spans, per content",
      [i for i, on in enumerate(_pm) if on], [7, 12, 13, 14])
check("frames: an overlapping second span does not hide a frame under the first",
      bool(_pm[14]), True)      # 131.0 sits under the first span, past the shorter second one's end
check("frames: no spans, no frames",
      frames_mod.presence_mask(_pm_rows, []).any(), False)
_gs = _GradedStore(200, 8)
_all = frames_mod.search(_gs, _FirstAxisEngine(8), "q", limit=3)
_only = np.zeros(200, dtype=bool); _only[[5, 84, 150]] = True
_within = frames_mod.search(_gs, _FirstAxisEngine(8), "q", limit=3, within=_only)
check("frames: `within` ranks the masked frames only, best first",
      [h["content_id"] for h in _within], [84, 5, 150])
check("frames: `within` asks for at most as many frames as the mask holds",
      len(frames_mod.search(_gs, _FirstAxisEngine(8), "q", limit=10, within=_only)), 3)
check("frames: an all-false mask is an empty answer, not an error",
      frames_mod.search(_gs, _FirstAxisEngine(8), "q", limit=3, within=np.zeros(200, dtype=bool)), [])
check("frames: every hit carries z, and the best frame stands furthest out",
      (all("z" in h for h in _all), _all[0]["z"] > _all[-1]["z"], round(_all[0]["z"], 1)),
      (True, True, 1.7))
try:
    frames_mod.search(_gs, _FirstAxisEngine(8), "q", limit=3, within=np.zeros(5, dtype=bool))
    _bad_mask = "accepted"
except ValueError:
    _bad_mask = "ValueError"
check("frames: a mask of the wrong length is refused", _bad_mask, "ValueError")

from src import public as _public_mod  # noqa: E402
_names = {1: "Elias", 2: "Dan", 3: "Love", 4: "Papa Joss", 5: "AB"}
check("scenes: a known name in the query is taken out and the rest ranks the picture",
      _public_mod._named_in("elias crying", _names), (1, "Elias", "crying"))
check("scenes: the longest name wins, and its possessive is dropped from the rest",
      _public_mod._named_in("Papa Joss's pizza", _names), (4, "Papa Joss", "pizza"))
check("scenes: a name inside a word is not a name",
      _public_mod._named_in("abandoned dance", _names), (None, "", "abandoned dance"))
check("scenes: no name, the query is the picture",
      _public_mod._named_in("dog on the couch", _names), (None, "", "dog on the couch"))
_raw = [{"content_id": 1, "seconds": 1860.0, "score": .9}, {"content_id": 1, "seconds": 1900.0, "score": .8},
        {"content_id": 2, "seconds": 10.0, "score": .7}, {"content_id": 1, "seconds": 1990.0, "score": .6},
        {"content_id": 2, "seconds": 20.0, "score": .5}]
check("scenes: one frame per episode per minute, best first, capped",
      [(h["content_id"], h["seconds"]) for h in _public_mod._one_per_moment(_raw, 60.0, 10)],
      [(1, 1860.0), (2, 10.0), (1, 1990.0)])
check("scenes: the cap counts moments, not raw frames",
      len(_public_mod._one_per_moment(_raw, 60.0, 2)), 2)


# FrameCache serves what it HAS: a stale request returns the PREVIOUS matrix
# while the refresh runs behind it. The delay stands in for the re-read.
import threading as _thr  # noqa: E402
import time as _t  # noqa: E402


class _SlowFrameStore(_FakeFrameStore):
    def __init__(self, n, dim=64, count=None, delay=0.0, probe_delay=0.0):
        super().__init__(n, dim, count)
        self.builds = 0
        self.probes = 0
        self.delay = delay
        self.probe_delay = probe_delay
        self._guard = _thr.Lock()

    def observation_vector_watermark(self, modality):
        with self._guard:
            self.probes += 1
        if self.probe_delay:
            _t.sleep(self.probe_delay)
        return self._mark

    def iter_observations(self, *a, **k):
        with self._guard:
            self.builds += 1
        if self.delay:
            _t.sleep(self.delay)
        yield from super().iter_observations(*a, **k)


_slow = _SlowFrameStore(800, 16)
_fc = frames_mod.FrameCache(_slow, ttl_s=0.0, refresh_after_s=0.0)
_first_rows, _first = _fc.matrix()          # cold: this one legitimately waits
_slow.delay = 0.6
_slow.probe_delay = 0.4
_slow._mark = 999_999                        # the corpus has moved, so a rebuild is due
_t0 = _t.perf_counter()
_stale_rows, _stale = _fc.matrix()
_served_in = _t.perf_counter() - _t0

# 0.2s is under BOTH the 0.6s read and the 0.4s probe, so passing this means
# the request waited for neither.
check("frames: a stale cache answers from the matrix it has, not a rebuild",
      (_served_in < 0.2, _stale is _first), (True, True))

for _ in range(40):
    if _slow.builds > 1:
        break
    _t.sleep(0.05)
check("frames: the read it skipped happens behind the caller",
      _slow.builds, 2)

# Single-flight: without a build lock, concurrent callers on a cold cache each
# start their own identical read.
_cold = _SlowFrameStore(400, 16, delay=0.3)
_fc2 = frames_mod.FrameCache(_cold, ttl_s=0.0, refresh_after_s=0.0)
_out: list = []
_threads = [_thr.Thread(target=lambda: _out.append(_fc2.matrix()[1]))
            for _ in range(6)]
for _th in _threads:
    _th.start()
for _th in _threads:
    _th.join(timeout=20)
check("frames: concurrent cold callers share ONE build",
      _cold.builds, 1)
check("frames: and every one of them gets the same matrix",
      (len(_out), all(m is _out[0] for m in _out)), (6, True))


# Nothing marks `embed` stale when the model changes, and a query in the wrong
# space does not error: it returns a confident ranking of unrelated lines.
from src import semantic  # noqa: E402


class _FakeVectorStore:
    def __init__(self, vectors, models=(("mini", 2),), speakers=None):
        self._vectors, self._models = vectors, list(models)
        self._speakers = speakers or {}
        self.asked = {}

    def segment_vector_models(self, modality="text"):
        return self._models

    def iter_segment_vectors(self, modality="text", model=None, filters=None):
        self.asked = {"modality": modality, "model": model, "filters": filters}
        return iter(self._vectors)

    def segments_by_id(self, segment_ids):
        return [{"observation_id": i, "text": f"line {i}", "start_pos": 0.0,
                 "content_title": "t", "published_at": "2026-01-01",
                 "external_id": "v", "speaker": self._speakers.get(i)}
                for i in segment_ids]


class _FakeEngine:
    def embed_texts(self, texts, kind="passage", encoder=None):
        class _R:
            vectors = np.array([[1.0, 0.0]], dtype=np.float32)
        return _R()


class _FakeCfg:
    def __init__(self, model="mini"):
        self._model = model

    def section(self, name):
        return {"model": self._model}


_V = [(1, np.array([1.0, 0.0], dtype=np.float32)),      # exact match
      (2, np.array([0.0, 1.0], dtype=np.float32))]      # orthogonal

_hits = semantic.search(_FakeVectorStore(_V), _FakeEngine(), _FakeCfg(), "q", limit=5)
check("semantic: ranks by similarity", [h["observation_id"] for h in _hits], [1, 2])
check("semantic: carries the score", round(_hits[0]["score"], 3), 1.0)

_store = _FakeVectorStore(_V, models=[("other-encoder", 2)])
try:
    semantic.search(_store, _FakeEngine(), _FakeCfg("mini"), "q")
    check("semantic: refuses a foreign encoder", "ranked anyway", "EncoderMismatch")
except semantic.EncoderMismatch:
    check("semantic: refuses a foreign encoder", "EncoderMismatch", "EncoderMismatch")

_store = _FakeVectorStore(_V, models=[("mini", 2), ("other-encoder", 9)])
semantic.search(_store, _FakeEngine(), _FakeCfg("mini"), "q")
check("semantic: pins the read to the configured encoder",
      _store.asked["model"], "mini")
check("semantic: reports the unrankable remainder",
      semantic.encoder_status(_store, _FakeCfg("mini"))["other"], [("other-encoder", 9)])

# filters go to the store, never applied after ranking: a post-hoc filter over
# a fixed top-K returns fewer hits than asked for and cannot say so
_store = _FakeVectorStore(_V)
semantic.search(_store, _FakeEngine(), _FakeCfg(), "q", speaker="Dan",
                filters={"year_from": "2020"})
check("semantic: filters are pushed into the store",
      _store.asked["filters"], {"year_from": "2020", "speaker": "Dan"})

# the store's speaker predicate is a superset; the document decides
_store = _FakeVectorStore(_V, speakers={1: "Elias", 2: "Dan"})
_hits = semantic.search(_store, _FakeEngine(), _FakeCfg(), "q", speaker="Dan")
check("semantic: a document with another speaker is dropped",
      [h["observation_id"] for h in _hits], [2])
# the exception is caught and reported as the value, not as a crashed suite
def _sem_multi(names):
    try:
        return [h["observation_id"] for h in semantic.search(
            _store, _FakeEngine(), _FakeCfg(), "q", filters={"speaker": names})]
    except Exception as exc:                     # noqa: BLE001
        return repr(exc)
check("semantic: two names keep a document by either", _sem_multi(["Dan", "Elias"]), [1, 2])
check("semantic: and drop one by neither", _sem_multi(["Dan", "Nobody"]), [2])

# With a CACHE, a filter walks the ranked matrix in chunks; it never re-reads
# the store. The fake store records whether its vector iterator was asked.
class _FakeCache:
    def __init__(self, rows): self._rows = rows
    def models(self, modality="text"): return [("mini", len(self._rows))]
    def matrix(self, model):
        return ([i for i, _ in self._rows],
                np.stack([v for _, v in self._rows]) if self._rows else np.zeros((0, 2), dtype=np.float32))


class _FakeCfgCap(_FakeCfg):
    def __init__(self, model="mini", cap=20000, step=1000):
        super().__init__(model); self._cap, self._step = cap, step
    def section(self, name):
        if name == "search": return {"similar_filter_cap": self._cap, "similar_filter_step": self._step}
        return super().section(name)


_V3 = [(1, np.array([1.0, 0.0], dtype=np.float32)),      # best,  Elias (settled)
       (2, np.array([0.9, 0.1], dtype=np.float32)),      # next,  Dan   (settled)
       (3, np.array([0.8, 0.2], dtype=np.float32)),      # then,  Dan   (a GUESS)
       (4, np.array([0.0, 1.0], dtype=np.float32))]      # last,  Dan   (settled)
_store3 = _FakeVectorStore(_V3, speakers={1: "Elias", 2: "Dan", 3: "Dan", 4: "Dan"})
_verified3 = {1: True, 2: True, 3: False, 4: True}
_orig_by_id = _store3.segments_by_id
_store3.segments_by_id = lambda ids: [{**d, "speaker_verified": _verified3[d["observation_id"]],
                                      "published_at": {1: "2019-01-01", 2: "2024-05-05", 3: "2024-06-06", 4: "2017-01-01"}[d["observation_id"]]}
                                     for d in _orig_by_id(ids)]
_store3.asked = None


def _sim(cfg, filters, rep):
    """The call under test, with an exception reported as the value so a crash
    cannot hide every verdict below it."""
    try:
        return [h["observation_id"] for h in semantic.search(
            _store3, _FakeEngine(), cfg, "q", filters=filters, cache=_FakeCache(_V3), limit=5, report=rep)]
    except Exception as exc:                     # noqa: BLE001
        return repr(exc)[:60]


_rep = {}
_hits3 = _sim(_FakeCfgCap(), {"speaker": ["Dan"]}, _rep)
check("similar+filter: the store's vector iterator is not asked when a cache is present",
      _store3.asked, None)
check("similar+filter: the walk keeps settled Dan, best first, and never the guess",
      _hits3, [2, 4])
check("similar+filter: and reports what it walked, uncapped",
      (_rep.get("walked"), _rep.get("capped")), (4, False))
check("similar+filter: a year range keeps by published_at",
      _sim(_FakeCfgCap(), {"year_from": 2024, "year_to": 2024}, {}), [2, 3])
# the cap: two candidates looked at, one of them Dan -> fewer than asked, and said so
_rep2 = {}
_hits3c = _sim(_FakeCfgCap(cap=2, step=1), {"speaker": ["Dan"]}, _rep2)
check("similar+filter: a cap that fills before the page does is reported",
      (_hits3c, _rep2.get("walked"), _rep2.get("capped")), ([2], 2, True))

check("semantic: no vectors is empty, not an error",
      semantic.search(_FakeVectorStore([], models=[]), _FakeEngine(), _FakeCfg(), "q"), [])
check("semantic: encoder name is the short form",
      semantic.encoder_name(_FakeCfg("sentence-transformers/all-MiniLM-L6-v2")),
      "all-MiniLM-L6-v2")



# One slash comes off a sqlite path, never all of them: `sqlite:////abs/path`
# is absolute.
from src.config import parse_store_url  # noqa: E402

# The application's schema is config, overridable from the environment. Empty
# means the server's default.
import os as _os_cfg  # noqa: E402
import tempfile as _tf_cfg  # noqa: E402
from src import config as _cfg_mod  # noqa: E402
from src import serving as _srv_mod  # noqa: E402
_cfgp = Path(_tf_cfg.mkdtemp()) / "c.yaml"
_cfgp.write_text("store:\n  url: postgresql://u:p@h/db\n  schema:\n")
check("config: store.schema is None until someone sets it", _cfg_mod.load(_cfgp).store.schema, None)
_os_cfg.environ["PROMYTHIUM_STORE_SCHEMA"] = "promythium"
try:
    _sch_cfg = _cfg_mod.load(_cfgp)
finally:
    del _os_cfg.environ["PROMYTHIUM_STORE_SCHEMA"]
check("config: PROMYTHIUM_STORE_SCHEMA sets store.schema", _sch_cfg.store.schema, "promythium")
_opened = []
_real_pg = _srv_mod.PostgresStore
_srv_mod.PostgresStore = lambda dsn, workspace=None, schema=None, **k: _opened.append((dsn, workspace, schema)) or object()
try:
    _srv_mod.open_store(_sch_cfg, "demo")
    _srv_mod.open_store(_cfg_mod.load(_cfgp), "demo")
finally:
    _srv_mod.PostgresStore = _real_pg
check("open_store hands the schema to the adapter, and None when unset",
      [(w, sc) for _d, w, sc in _opened], [("demo", "promythium"), ("demo", None)])
check("open_store keeps the DSN itself untouched",
      _opened[0][0], "postgresql://u:p@h/db")

check("store url: a relative sqlite path stays relative",
      parse_store_url("sqlite:///data/x.db"), ("sqlite", "data/x.db"))
check("store url: an absolute sqlite path stays absolute",
      parse_store_url("sqlite:////tmp/x.db"), ("sqlite", "/tmp/x.db"))
check("store url: a bare path is sqlite",
      parse_store_url("data/x.db"), ("sqlite", "data/x.db"))
check("store url: postgres keeps its authority untouched",
      parse_store_url("postgresql://u:p@host/db"),
      ("postgresql", "u:p@host/db"))


# A deployment's overlay: the values it sets, over the schema config.yaml declares.
_ov_dir = Path(_tf_cfg.mkdtemp())
_ov_base = _ov_dir / "config.yaml"
_ov_base.write_text("content_summaries:\n  version: \"\"\n  min_points: 3\n"
                    "section_activities:\n  labels: [{name: stock}]\n")
_ov_file = _ov_dir / "overlay.yaml"
_ov_file.write_text("content_summaries:\n  version: v1\n"
                    "section_activities:\n  labels: [{name: argument}, {name: bit}]\n")
_ov_env = {_cfg_mod.OVERLAY_ENV: str(_ov_file)}
_ov = _cfg_mod.load(_ov_base, env=_ov_env).raw
check("config overlay: a section merges key by key, and a list replaces the list",
      (_ov["content_summaries"], _ov["section_activities"]["labels"]),
      ({"version": "v1", "min_points": 3}, [{"name": "argument"}, {"name": "bit"}]))
check("config overlay: without one, config.yaml stands as written",
      _cfg_mod.load(_ov_base, env={}).raw["content_summaries"]["version"], "")
check("config overlay: the environment still wins over it",
      _cfg_mod.load(_ov_base, env={**_ov_env, "PROMYTHIUM_CONTENT_SUMMARIES_VERSION": "v2"})
      .raw["content_summaries"]["version"], "v2")


def _ov_refused(text):
    _ov_file.write_text(text)
    try:
        _cfg_mod.load(_ov_base, env=_ov_env)
        return "loaded"
    except ValueError as e:
        return str(e)
    except Exception as e:
        return f"{type(e).__name__}: {e}"


check("config overlay: a key config.yaml does not declare stops the load, named",
      _ov_refused("content_summary:\n  version: v1\n"),
      "config overlay sets content_summary, which config.yaml does not declare")
check("config overlay: a nested unknown key is named by its whole path",
      _ov_refused("content_summaries:\n  verison: v1\n"),
      "config overlay sets content_summaries.verison, which config.yaml does not declare")
check("config overlay: a value where config.yaml has a section stops the load",
      _ov_refused("content_summaries: v1\n"),
      "config overlay sets content_summaries to a value, where config.yaml has a section")
try:
    _cfg_mod.load(_ov_base, env={_cfg_mod.OVERLAY_ENV: str(_ov_dir / "absent.yaml")})
    _ov_missing = "loaded"
except FileNotFoundError:
    _ov_missing = "refused"
check("config overlay: a named file that is not there stops the load", _ov_missing, "refused")


# Pure on purpose: everything that accepts a request must agree about what one
# MEANS.
from src.scheduler import _CAP_ORDER  # noqa: E402
from src.scheduler import capability_names, validate_request  # noqa: E402


def _bad(caps, params=None):
    try:
        validate_request(caps, params)
        return "accepted"
    except ValueError as e:
        return str(e)


# Both lists are written out, so ADDING a capability is a deliberate edit. The
# second matters more: `stage` values are frozen `run.stage` ledger words, so a
# typo would make the archive look never-run and re-run it.
check("request: capabilities are exactly the declared engine work",
      sorted(capability_names()),
      ["analysis", "content_summaries", "diarization", "document_text", "face_vectors", "faces",
       "frame_vectors", "keyframes", "ocr", "pages", "readings",
       "section_activities", "section_vectors", "text_vectors", "trait_findings", "transcription"])
# Order decides which READY seed drains first: embedding costs seconds and
# completes work already bought, reading costs money and starts new work.
check("request: what is already paid for is embedded before more is read",
      _CAP_ORDER["section_vectors"] < _CAP_ORDER["readings"], True)
check("request: every capability maps onto a frozen ledger stage",
      sorted(BY_CAPABILITY[c].stage for c in capability_names()),
      ["analyze", "content_summaries", "detect_faces", "diarize", "embed", "embed_faces",
       "embed_frames", "embed_sections", "frames", "moment_traits", "ocr_frames", "pages",
       "read_document", "readings", "section_activities", "transcribe"])
check("request: the decided shape is accepted",
      validate_request(["transcription", "diarization"],
                       {"transcription": {"language": "en"}}),
      (["transcription", "diarization"], {"transcription": {"language": "en"}}))
check("request: capabilities alone, no params, is a whole request",
      validate_request(["transcription", "diarization"]),
      (["transcription", "diarization"], {}))
check("request: naming nothing is refused", _bad([]),
      "a request must name at least one capability")
check("request: a capability no stage provides is refused",
      _bad(["telepathy"]).split(".")[0], "unknown capabilities: telepathy")
# Otherwise silent: params keyed by something not asked for do nothing.
check("request: params for an unrequested capability are refused",
      _bad(["transcription"], {"ocr": {"lang": "en"}}),
      "params for capabilities that were not requested: ocr")
check("request: duplicates collapse, order survives",
      validate_request(["ocr", "transcription", "ocr"])[0],
      ["ocr", "transcription"])


# No two routes may claim the same path: FastAPI matches the FIRST registered,
# silently.
from src import service as _api_routes  # noqa: E402
from src import dispatch as _disp_routes  # noqa: E402
from src import management as _mgmt_routes  # noqa: E402
from src import public as _pub_routes  # noqa: E402

# From the ROUTERS: `app.routes` keeps included routers wrapped (it would pass
# over an empty list), and openapi() is keyed by path, so a duplicate collapses
# into one entry.
_ROUTES = [(m, r.path)
           for router in (_pub_routes.router, _mgmt_routes.router, _mgmt_routes.workspace_router,
                          _disp_routes.router)
           for r in router.routes
           for m in sorted(getattr(r, "methods", []) or [])
           if m not in ("HEAD", "OPTIONS")]
# The anti-vacuity guard: an empty table cannot tell "nothing collides" from
# "I read nothing".
check("api: the route check actually sees the API", len(_ROUTES) > 30, True)
_dupes = sorted({r for r in _ROUTES if _ROUTES.count(r) > 1})
check("api: no route is shadowed by an earlier one", _dupes, [])

# The console is a separate process that trusts the api: a renamed route reads
# as a broken page and nothing else fails.
import re as _re_ui  # noqa: E402

_ROOT = Path(__file__).resolve().parents[1]
_UI_DIRS = [d for d in (_ROOT / "console",) if d.is_dir()]
_ui_calls = {}
for _dir in _UI_DIRS:
    for _f in _dir.rglob("*.ts*"):
        if any(x in str(_f) for x in ("node_modules", "/.next/", "/dist/")):
            continue
        for _m in _re_ui.finditer(r'[`"\'](/api/[^`"\'?\s]+)', _f.read_text()):
            _ui_calls.setdefault(_m.group(1), set()).add(_f.name)


def _ui_norm(u):
    # `${workspace}` in a template literal is whatever {param} the route names
    u = _re_ui.sub(r"\$\{[^}]+\}", "{p}", u)
    # mapped, not exempted, so renaming the api route still fails here
    u = _re_ui.sub(r"^/api/picture/([^/]+)$", r"/api/\1/scenes/image", u)
    return u.replace("/api/proxy/", "/api/").rstrip("/") or "/api"


def _ui_served(u):
    """A substituted UI segment may only line up with a route PARAMETER, and a
    literal only with the same literal: matching both ways round makes almost
    everything match.

    A `*` is a robots.txt pattern: it stands for one parameter and the pattern is
    a PREFIX."""
    parts = _ui_norm(u).strip("/").split("/")
    prefix = "*" in parts
    for _m, rp in _ROUTES:
        rparts = rp.strip("/").split("/")
        if len(rparts) < len(parts) if prefix else len(rparts) != len(parts):
            continue
        if all((r.startswith("{") and p in ("{p}", "*")) or r == p
               for r, p in zip(rparts, parts)):
            return True
    return False


# got/want here, not ok/detail: test_invariants.py uses the other signature
# and mixing them makes a check always fail or always pass.
check("ui: the drift check actually found the call sites",
      len(_ui_calls) > 15, True)
check("ui: every endpoint the UI calls is served by the service",
      sorted(_ui_norm(u) for u in _ui_calls
             if _ui_norm(u) != "/api" and not _ui_served(u)), [])


# The vocabulary is the one part of a stat that reaches SQL, so it is an
# allowlist. Conditions are a TREE.
from src import stats as stats_mod  # noqa: E402


def _spec(**kw):
    try:
        return stats_mod.validate(kw)
    except ValueError as e:
        return str(e)


def _refused(**kw):
    """The refusal's first sentence, or "accepted", so a rule that stops refusing
    reads as a failed comparison rather than an AttributeError."""
    out = _spec(**kw)
    return "accepted" if isinstance(out, dict) else out.split(".")[0]


def _cond(node):
    try:
        return stats_mod.validate_conditions(node)
    except stats_mod.ConditionError as e:
        return str(e)


_WHAT = {"field": "what", "op": "is", "value": "mayonnaise"}


# The rollup holds one partition per SPEAKER, so it can answer `who is X` and
# nothing else. Everything below the first two lines must be REFUSED: a fast
# path answering a narrower question is worse than a slow one.
_ONE = stats_mod._one_speaker
for _label, _node, _want in (
        ("who is a name", {"field": "who", "op": "is", "value": "Elias"}, "Elias"),
        ("a one-item list is one name",
         {"field": "who", "op": "is", "value": ["Elias"]}, "Elias"),
        ("who is NOT is a different question",
         {"field": "who", "op": "is not", "value": "Elias"}, None),
        ("two names span two partitions",
         {"field": "who", "op": "is", "value": ["Elias", "Hana"]}, None),
        ("a narrowed slice is not a partition",
         {"all": [{"field": "who", "op": "is", "value": "Elias"},
                  {"field": "year", "op": "is", "value": 2020}]}, None),
        ("nor is a union",
         {"any": [{"field": "who", "op": "is", "value": "Elias"},
                  {"field": "who", "op": "is", "value": "Hana"}]}, None),
        ("another field entirely", _WHAT, None),
        ("no conditions at all", None, None),
        ("an empty name is not a name",
         {"field": "who", "op": "is", "value": "   "}, None),
        ("nor is a non-string", {"field": "who", "op": "is", "value": 7}, None),
):
    check(f"share fast path: {_label}", _ONE(_node), _want)

# A ceiling on top of the stale flag, so a forgotten writer cannot mean "stale
# forever"; "fresh" must actually skip.
import datetime  # noqa: E402

from src import workers as workers_mod  # noqa: E402


class _RollupStore:
    def __init__(self, built_at, stale):
        self._state = (built_at, stale)
        self.rebuilds = 0

    def frequency_built_at(self, kind="term"):
        return self._state

    def rebuild_frequency(self, kind="term"):
        self.rebuilds += 1
        return 861518


class _WS:
    def __init__(self, store): self.store = store


_NOW = datetime.datetime(2026, 8, 31, 18, 0, 0, tzinfo=datetime.timezone.utc)
for _label, _built, _stale, _want in (
        # an hour old and stale: past the interval, so it rebuilds
        ("stale rebuilds", "2026-08-31 17:00:00", True, True),
        ("never built rebuilds", None, True, True),
        ("fresh and recent SKIPS", "2026-08-31 17:59:00", False, False),
        # 6h ceiling: 11:59 is 6h01m old, 12:01 is 5h59m old.
        ("fresh but past the ceiling rebuilds anyway",
         "2026-08-31 11:59:00", False, True),
        ("fresh and just inside it does not",
         "2026-08-31 12:01:00", False, False),
        # ...and STALE is not enough on its own: a rebuild inside the 30-minute
        # interval holds the next one off. 17:59 is one minute old, 17:29 is
        # thirty-one.
        ("stale but rebuilt a minute ago SKIPS",
         "2026-08-31 17:59:00", True, False),
        ("stale and rebuilt past the interval rebuilds",
         "2026-08-31 17:29:00", True, True),
):
    _rs = _RollupStore(_built, _stale)
    workers_mod._warm_frequency(_WS(_rs), now=_NOW, kinds=("term",))
    # The COUNT, not a boolean: how often the ceiling fires is the point.
    check(f"token rollup: {_label}", _rs.rebuilds, 1 if _want else 0)

# The rollup must be BOUNDED, not merely infrequent: an unbounded hash
# aggregate can grow until the kernel kills the backend.
_roll_src = pathlib.Path("src/adapters/postgres_store.py").read_text()
_roll_body = _roll_src[_roll_src.index("def rebuild_frequency("):]
_roll_body = _roll_body[:_roll_body.index("INSERT INTO entity_frequency")]
check("token rollup: the statement bounds its own memory and takes no parallel workers",
      ("SET LOCAL work_mem" in _roll_body,
       "SET LOCAL max_parallel_workers_per_gather = 0" in _roll_body), (True, True))

check("stats: a plain spec is accepted",
      _spec(metric="term", by="year", conditions=_WHAT),
      {"metric": "term", "by": "year", "shape": "line", "limit": 20,
       "conditions": _WHAT})
check("stats: more than one thing can be counted",
      len(stats_mod.METRICS) > 1, True)
# Not every metric can be grouped every way: `recordings` by recording is 1.
check("stats: a metric refuses a dimension that makes no sense for it",
      _refused(metric="recordings", by="content"),
      "recordings cannot be grouped by 'content'")
check("stats: a shape that cannot draw the dimension is refused",
      _refused(metric="turns", by="speaker", shape="line"),
      "line cannot draw a stat grouped by speaker")
check("stats: the limit is clamped, not trusted",
      _spec(metric="turns", limit=99999)["limit"], stats_mod.MAX_LIMIT)
# Counting words means naming them, including via a nested `any`.
check("stats: counting words needs a condition saying which",
      _spec(metric="term", by="year"),
      "words said needs a condition on what is said: without one this "
      "counts every word in the corpus")

# A label names the unit, not the action: a unit label composes with a
# condition; an action label competes with it.
check("stats: every metric names its unit",
      sorted((m, r.get("label"), r.get("one"), r.get("noun"))
             for m, r in stats_mod.METRICS.items()),
      [("recordings", "recordings", "recording", "recordings"),
       ("share", "share of a word", "share of a word", "share"),
       ("speech", "hours spoken", "hour spoken", "hours"),
       ("term", "words said", "word said", "words"),
       ("turns", "turns", "turn", "turns")])
# The label has to agree with the number ("1 turns" is the tell). Hours are
# the exception on purpose: they print as "1.0".
check("stats: the label agrees with the number it is read off",
      [stats_mod.describe(_spec(metric=m, by="year", conditions=_WHAT), n)
       for m, n in (("turns", 1), ("turns", 2), ("term", 1),
                    ("recordings", 1), ("speech", 1))],
      ["turn, by year, where what is said is mayonnaise",
       "turns, by year, where what is said is mayonnaise",
       "word said, by year, where what is said is mayonnaise",
       "recording, by year, where what is said is mayonnaise",
       "hours spoken, by year, where what is said is mayonnaise"])
check("stats: and the sentence reads as one, whichever unit is counted",
      [stats_mod.describe(_spec(metric=m, by="year", conditions=_WHAT))
       for m in ("term", "turns", "speech")],
      ["words said, by year, where what is said is mayonnaise",
       "turns, by year, where what is said is mayonnaise",
       "hours spoken, by year, where what is said is mayonnaise"])

_CHAIN = {"all": [
    {"field": "who", "op": "is", "value": "Elias"},
    {"any": [{"field": "what", "op": "is", "value": "Lawsuit"},
             {"field": "what", "op": "is", "value": "sue"}]},
    {"field": "when", "op": "between", "value": ["2026", 2024]}]}
check("stats: a chain of conditions survives, normalised",
      _cond(_CHAIN),
      {"all": [{"field": "who", "op": "is", "value": "Elias"},
               {"any": [{"field": "what", "op": "is", "value": "lawsuit"},
                        {"field": "what", "op": "is", "value": "sue"}]},
               {"field": "when", "op": "between", "value": [2024, 2026]}]})
check("stats: and says what it asked for",
      stats_mod.say_conditions(_cond(_CHAIN)),
      "who is Elias and (what is said is lawsuit or what is said is sue) "
      "and when 2024–2026")
check("stats: a group of one is that one",
      _cond({"all": [_WHAT]}), _WHAT)

# A tree that can never be true is refused, not answered with 0 (which would
# blame the word for a question no word could answer).
def _sat(tree, metric="term"):
    try:
        stats_mod.validate({"metric": metric, "by": "year",
                            "conditions": tree})
        return "ok"
    except ValueError as e:
        return str(e)


_DUMB = {"field": "what", "op": "is", "value": "dumb"}
_ASS = {"field": "what", "op": "is", "value": "ass"}
check("stats: one word cannot be two words",
      _sat({"all": [_DUMB, _ASS]}),
      'no single word is both ass and dumb, and on words said the word is '
      'what you are counting; use "any of" to accept either')
# A nested group of one normalises to the flat pair above.
check("stats: and nesting one of them changes nothing",
      _sat({"all": [_DUMB, {"any": [_ASS]}]}), _sat({"all": [_DUMB, _ASS]}))
# On a metric that counts CONTAINERS it is a fair question: a turn can hold
# both words.
check("stats: but a turn can hold both",
      _sat({"all": [_DUMB, _ASS]}, metric="turns"), "ok")
# `dumb and (ass or Elias)` is satisfiable by Elias saying `dumb`.
check("stats: an unconstrained branch keeps it satisfiable",
      _sat({"all": [_DUMB, {"any": [_ASS, {"field": "who", "op": "is",
                                           "value": "Elias"}]}]}),
      "ok")
check("stats: but every branch pinning the word is still impossible",
      _sat({"all": [_DUMB, {"any": [_ASS, {"field": "what", "op": "is",
                                           "value": "stupid"}]}]}),
      _sat({"all": [_DUMB, _ASS]}))
# Single-valued is not only about words: a recording has one year.
check("stats: nothing is from two years at once",
      _sat({"all": [{"field": "when", "op": "is", "value": "2024"},
                    {"field": "when", "op": "is", "value": "2025"}]},
           metric="turns"),
      'nothing is from both 2024 and 2025; use "any of" to accept either')
# `is not` and the range operators narrow without pinning a value, so they must
# not be read as contradictions.
check("stats: `is not` is not a contradiction",
      _sat({"all": [_DUMB, {"field": "what", "op": "is not", "value": "ass"}]}),
      "ok")
check("stats: nor is a range that contains the year",
      _sat({"all": [{"field": "when", "op": "after", "value": "2018"},
                    {"field": "when", "op": "is", "value": "2025"}]},
           metric="turns"),
      "ok")
check("stats: the vocabulary says which fields are single-valued",
      [(m["id"], m.get("single_fields")) for m in
       sorted(stats_mod.vocabulary()["metrics"], key=lambda x: x["id"])],
      [("recordings", ["when", "where"]), ("share", ["when", "what", "where"]),
       ("speech", ["when", "where"]), ("term", ["when", "what", "where"]),
       ("turns", ["when", "where"])])
check("stats: an unknown field is refused",
      _cond({"field": "vibes", "op": "is", "value": "x"}).split(".")[0],
      "unknown field 'vibes'")
check("stats: an operator the field does not take is refused",
      _cond({"field": "who", "op": "contains", "value": "x"}).split(".")[0],
      "who cannot be compared with 'contains'")
check("stats: a year that is not one is refused",
      _cond({"field": "when", "op": "is", "value": "soon"}),
      "'soon' is not a year")
check("stats: phrases say so rather than counting the first word",
      _cond({"field": "what", "op": "is", "value": "hot dog"}),
      "one word at a time for now; phrases are not supported")
check("stats: between needs two bounds",
      _cond({"field": "when", "op": "between", "value": [2024]}),
      "between needs two values")
check("stats: an empty group is refused",
      _cond({"all": []}), "all needs at least one condition")
# A spec arrives from a URL, so depth and count are attack surface.
_DEEP = {"field": "who", "op": "is", "value": "x"}
for _ in range(stats_mod.MAX_DEPTH + 1):
    _DEEP = {"all": [_DEEP, {"field": "who", "op": "is", "value": "y"}]}
check("stats: nesting is bounded",
      _cond(_DEEP), f"conditions nested deeper than {stats_mod.MAX_DEPTH}")
check("stats: the number of conditions is bounded",
      _cond({"all": [{"field": "what", "op": "is", "value": f"w{i}"}
                     for i in range(stats_mod.MAX_CONDITIONS + 5)]}),
      f"more than {stats_mod.MAX_CONDITIONS} conditions")

_vocab = stats_mod.vocabulary()
check("stats: the vocabulary carries every metric, dimension and field",
      (len(_vocab["metrics"]), len(_vocab["dimensions"]), len(_vocab["fields"])),
      (len(stats_mod.METRICS), len(stats_mod.DIMENSIONS),
       len(stats_mod.FIELDS)))
check("stats: and the bounds, so a builder can enforce them too",
      _vocab["limits"],
      {"depth": stats_mod.MAX_DEPTH, "conditions": stats_mod.MAX_CONDITIONS,
       "value": stats_mod.MAX_VALUE, "where": stats_mod.MAX_WHERE,
       "series": stats_mod.MAX_SERIES})

# share's denominator (the corpus total for the same word) is identical for
# every slice and expensive, so the caller computes it once and hands it in.
check("stats: share is a metric, grouped by word alone",
      (stats_mod.METRICS["share"]["by"], stats_mod.METRICS["share"]["unit"]),
      (("word",), "%"))
check("stats: and the same question about a YEAR is the same call",
      isinstance(_spec(metric="share", by="word",
                       conditions={"field": "when", "op": "is", "value": "2020"}),
                 dict), True)
check("stats: share cannot be grouped by anything else",
      _spec(metric="share", by="speaker"),
      "share cannot be grouped by 'speaker'. known: word")


class _FakeStore:
    def __init__(self, rows): self._rows = rows
    def stat_series(self, **kw):
        self.kw = kw
        return [{"key": t, "label": t, "n": n} for t, n in self._rows]


_fake = _FakeStore([("the", 5000), ("capterra", 54), ("mayonnaise", 200)])
_shared = stats_mod.run(_fake, {"metric": "share", "by": "word", "limit": 3},
                        baseline={"the": 900000, "capterra": 54, "mayonnaise": 400})
check("stats: share ranks by proportion, not by count",
      [r["label"] for r in _shared["rows"]], ["capterra", "mayonnaise", "the"])
check("stats: and it carries both halves, so the share can be checked",
      [(r["said"], r["of"]) for r in _shared["rows"]][0], (54, 54))
# The two halves come from different queries; a share above 100% would be a
# visible lie, so the row is dropped.
_bad = stats_mod.run(_FakeStore([("x", 10)]), {"metric": "share", "by": "word", "limit": 3},
                     baseline={"x": 4})
check("stats: a slice larger than the corpus is dropped, not rendered",
      _bad["rows"], [])
check("stats: the floor is applied by the STORE, not after the fact",
      _fake.kw.get("min_count"), stats_mod.SHARE_MIN_COUNT)

# Grouping BY word is `term`-only: the word table is in scope for no other
# metric. `_spec` returns the ERROR STRING when validation refuses, so
# subscripting it would crash the file: read defensively.
_byword = _spec(metric="term", by="word")
check("stats: words can be grouped by word",
      _byword.get("by") if isinstance(_byword, dict) else _byword, "word")
check("stats: and grouping by word IS the breakdown, so it needs no `what`",
      isinstance(_byword, dict), True)
check("stats: but a metric with no word table cannot group by one",
      _spec(metric="turns", by="word"),
      "turns cannot be grouped by 'word'. known: year, speaker, content")
check("stats: a line over words has no ordered axis",
      _spec(metric="term", by="word", shape="line"),
      "line cannot draw a stat grouped by word. try: bar, leaderboard")
check("stats: and the vocabulary offers it",
      "word" in {d["id"] for d in stats_mod.vocabulary()["dimensions"]}, True)

# The second dimension: forms that draw a grid are a DISJOINT set from those
# that draw a list.
check("stats: a second dimension is optional and carried",
      {k: v for k, v in _spec(metric="speech", by="year",
                              split="speaker").items()
       if k in ("by", "split", "shape", "series")},
      {"by": "year", "split": "speaker", "shape": "multiline",
       "series": stats_mod.DEFAULT_SERIES})
check("stats: and it reads in the order the grid is built",
      stats_mod.describe(_spec(metric="speech", by="year", split="speaker")),
      "hours spoken, by year, split by person")
check("stats: grouping by the same thing twice says nothing",
      _spec(metric="speech", by="year", split="year"),
      "grouping by year twice says nothing: "
      "pick a second dimension, or drop it")
check("stats: a one-dimension shape cannot draw two",
      _spec(metric="speech", by="year", split="speaker", shape="line"),
      "'line' draws one dimension, and this stat has two. "
      "try: grouped, heatmap, multiline, stacked")
check("stats: and a two-dimension shape cannot draw one",
      _spec(metric="speech", by="year", shape="stacked"),
      "'stacked' draws two dimensions, and this stat has one. "
      "try: bar, leaderboard, line")
check("stats: a shape that is neither says so",
      _spec(metric="speech", by="year", shape="sunburst"),
      "unknown shape 'sunburst'. try: bar, leaderboard, line")
check("stats: the default shape differs for one dimension and two",
      (_spec(metric="speech", by="speaker")["shape"],
       _spec(metric="speech", by="speaker", split="year")["shape"]),
      ("leaderboard", "stacked"))
check("stats: the series count is clamped, not trusted",
      _spec(metric="speech", by="year", split="speaker", series=999)["series"],
      stats_mod.MAX_SERIES)
check("stats: a one-dimensional spec carries no series at all",
      "series" in _spec(metric="speech", by="year"), False)
check("stats: the vocabulary carries both shape sets, and they are disjoint",
      [(d["id"], d["shapes"], d["shapes2"]) for d in _vocab["dimensions"]
       if d["id"] == "year"] +
      [bool(set(stats_mod.SHAPES) & set(stats_mod.SHAPES_2))],
      [("year", ["line", "bar"], ["multiline", "stacked", "grouped",
                                  "heatmap"]), False])
# Eight validated palette slots: a ninth hue stops the palette being
# colourblind-safe, so the tail folds.
check("stats: the series cap is the palette's slot count",
      stats_mod.MAX_SERIES, 8)
check("stats: and the unit, so a number can be printed with it",
      # .get, not []: a missing key must fail this check, not crash the file
      # and take every check after it down with the traceback
      sorted(str(m.get("noun")) for m in _vocab["metrics"]),
      ["hours", "recordings", "share", "turns", "words"])

# The serialised tree is bounded before it is parsed.
check("stats: a value longer than the bound is refused",
      _cond({"field": "who", "op": "is", "value": "x" * (stats_mod.MAX_VALUE + 1)}),
      f"who is longer than {stats_mod.MAX_VALUE} characters")
check("stats: and one at the bound is not",
      _cond({"field": "who", "op": "is", "value": "x" * stats_mod.MAX_VALUE}),
      {"field": "who", "op": "is", "value": "x" * stats_mod.MAX_VALUE})


def _widest_tree():
    """The largest tree the rules permit, serialised. `MAX_WHERE` is checked
    before `json.loads` runs, so it has to clear this.
    """
    leaf = {"field": "who", "op": "is not", "value": "w" * stats_mod.MAX_VALUE}

    def build(n, depth):
        if depth >= stats_mod.MAX_DEPTH or n == 1:
            return [dict(leaf) for _ in range(n)]
        return [{"all": build(n // 2, depth + 1)},
                {"any": build(n - n // 2, depth + 1)}]

    return json.dumps({"all": build(stats_mod.MAX_CONDITIONS, 1)})


check("stats: the widest legal tree is still a legal tree",
      stats_mod.count_conditions(json.loads(_widest_tree())),
      stats_mod.MAX_CONDITIONS)
check("stats: and the `where` bound clears it",
      len(_widest_tree()) < stats_mod.MAX_WHERE, True)
# Two conditions serialise to 94 characters, which a 60-character cap cut.
check("stats: two conditions serialise well inside the bound",
      len(json.dumps({"all": [
          {"field": "what", "op": "is", "value": "demon"},
          {"field": "when", "op": "is", "value": "2025"}]})) < stats_mod.MAX_WHERE,
      True)
# The presets ARE the proof the vocabulary covers the old page.
check("stats: every preset is a legal spec",
      sorted(k for k, v in stats_mod.PRESETS.items()
             if isinstance(_spec(**{k2: v2 for k2, v2 in v.items()
                                    if k2 != "label"}), dict)),
      sorted(stats_mod.PRESETS))


# The threadpool is a connection budget: PostgresStore opens one connection per
# thread and never releases it, so threads x (1 + workspaces) must fit
# max_connections.
from src.service import DEFAULT_API_THREADS, thread_limit  # noqa: E402

check("api: the thread limit defaults", thread_limit({}), DEFAULT_API_THREADS)
check("api: an operator can raise it",
      thread_limit({"PROMYTHIUM_API_THREADS": "16"}), 16)
# A malformed value must not become zero threads or a crash at startup.
check("api: garbage falls back rather than failing",
      thread_limit({"PROMYTHIUM_API_THREADS": "lots"}), DEFAULT_API_THREADS)
check("api: never zero, whatever is asked for",
      thread_limit({"PROMYTHIUM_API_THREADS": "0"}), 1)
# Postgres ships max_connections=100; the default must leave room for the
# agents and for a second workspace appearing.
check("api: the default budget fits a stock postgres",
      DEFAULT_API_THREADS * (1 + 3) < 100, True)


# Disk backpressure: acquisition fills the volume at network speed, retention
# frees it at GPU speed, so without a floor the disk fills.
from src.workers import AcquisitionWorker  # noqa: E402


class _Cfg:
    def __init__(self, floor, media_dir="."):
        self.store = type("S", (), {"media_dir": media_dir})()
        self._floor = floor

    def section(self, name):
        return {"min_free_gb": self._floor}


class _Gate(AcquisitionWorker):
    def __init__(self, floor, free):
        super().__init__(_Cfg(floor), workspaces=lambda: [], sources=[],
                         log=lambda m: None)
        self._free = free

    def headroom_gb(self):
        return self._free


check("backpressure: acquisition stops below the floor",
      _Gate(120, 116).has_headroom(), False)
check("backpressure: acquisition runs at the floor",
      _Gate(120, 120).has_headroom(), True)
check("backpressure: a floor of 0 disables it",
      _Gate(0, 1).has_headroom(), True)
with _tf.TemporaryDirectory() as _fresh:
    _first = AcquisitionWorker(_Cfg(1e-9, f"{_fresh}/data/audio"), workspaces=lambda: [],
                               sources=[], log=lambda m: None)
    check("backpressure: a new installation, with no media folder yet, may download",
          _first.has_headroom(), True)

# The audio container must match the codec, or retain frees nothing.
from promythium_engine.media import _AUDIO_CONTAINER  # noqa: E402

check("retain: opus cannot go in an m4a", _AUDIO_CONTAINER["opus"], ".opus")
check("retain: aac still uses m4a", _AUDIO_CONTAINER["aac"], ".m4a")

# The service refuses to boot when nothing can encode a query: otherwise the
# first `similar` query raises ImportError in front of a user. Both directions
# are faked because the encoder is installed in a dev venv and absent in ci.
import importlib.util as _ilu  # noqa: E402
from src import service as _api  # noqa: E402


def _boots(engine_url, encoder):
    real = _ilu.find_spec

    def fake(name, *a, **k):
        if name == "sentence_transformers":
            return object() if encoder else None
        return real(name, *a, **k)

    _ilu.find_spec = fake
    try:
        _api._require_encoder(engine_url)
        return "starts"
    except RuntimeError:
        return "refuses"
    finally:
        _ilu.find_spec = real


check("api: no encoder and no engine url refuses to start",
      _boots("", encoder=False), "refuses")
check("api: a blank engine url is not an engine url",
      _boots("   ", encoder=False), "refuses")
check("api: a remote engine needs no local encoder",
      _boots("http://engine:8600", encoder=False), "starts")
check("api: a local encoder needs no remote engine",
      _boots("", encoder=True), "starts")

import subprocess as _sp  # noqa: E402
import tempfile as _tf  # noqa: E402
import os as _os  # noqa: E402
import yaml as _yaml  # noqa: E402
# The console is the service's own page at /console, with its own headers, and
# never serves a file outside its folder.
from fastapi import FastAPI as _CFA  # noqa: E402
from fastapi.testclient import TestClient as _CTC  # noqa: E402
from src import console as _console  # noqa: E402
from src import serving as _cserving  # noqa: E402
_cbase = Path(_tf.mkdtemp())
_cdir = _cbase / "dist"
(_cdir / "assets").mkdir(parents=True)
(_cdir / "index.html").write_text("<p>console</p>")
(_cdir / "assets" / "app.js").write_text("run()")
(_cbase / "secret.txt").write_text("not for the console")


class _ConsoleCfg:
    def section(self, name):
        return {"console_dir": str(_cdir)} if name == "service" else {}


_cprev = _cserving.state.get("cfg")
_cserving.state["cfg"] = _ConsoleCfg()
_capp = _CFA()
_capp.include_router(_console.router)
_cc = _CTC(_capp)
_bare = _cc.get("/console", follow_redirects=False)
_page = _cc.get("/console/")
check("console: /console goes to the page, which carries its own security headers",
      (_bare.status_code, _bare.headers.get("location"), _page.status_code, _page.text,
       _page.headers.get("content-security-policy", "").startswith("default-src 'self'"),
       _page.headers.get("x-frame-options")),
      (308, "/console/", 200, "<p>console</p>", True, "DENY"))
check("console: its policy lets a picture show from a blob: address, which is how Picture shows one",
      [d.split() for d in _page.headers.get("content-security-policy", "").split(";") if d.split()[:1] == ["img-src"]],
      [["img-src", "'self'", "data:", "blob:", "https:"]])
check("console: its scripts are served with their type",
      (_cc.get("/console/assets/app.js").text, _cc.get("/console/assets/app.js").headers["content-type"].split(";")[0]),
      ("run()", "text/javascript"))
check("console: nothing outside its folder, and nothing it does not have",
      [_cc.get(u).status_code for u in ("/console/%2e%2e/secret.txt", "/console/..%2fsecret.txt", "/console/nope.js")],
      [404, 404, 404])


class _NoConsoleCfg:
    def section(self, name):
        return {"console_dir": None} if name == "service" else {}


_cserving.state["cfg"] = _NoConsoleCfg()
check("console: an instance with it turned off has none",
      [_cc.get(u).status_code for u in ("/console/", "/console/assets/app.js")], [404, 404])
_cserving.state["cfg"] = _cprev

# The service upgrades its own database when it starts: goose and the SQL are in
# its image, and `upgrade` runs goose `up` against the configured store.
_DF = (Path(__file__).resolve().parents[1] / "Dockerfile").read_text()
check("the image carries goose and the SQL it applies",
      ("/usr/local/bin/goose" in _DF, "COPY db/ ./db/" in _DF), (True, True))
from src import migrations as _migr  # noqa: E402
_gdir = Path(_tf.mkdtemp())
_glog = _gdir / "calls"
_fake_goose = _gdir / "goose"
_fake_goose.write_text(f"#!/bin/sh\necho \"$@\" >> {_glog}\necho 'goose: no migrations to run. current version: 1'\n")
_fake_goose.chmod(0o755)
_mlines = []
_migr.upgrade(f"sqlite:///{_gdir}/sub/x.db", binary=str(_fake_goose), log=_mlines.append)
check("on start, goose brings a SQLite store up, in a directory made for it",
      (_glog.read_text().split()[-3:], (_gdir / "sub").is_dir(), _mlines),
      (["sqlite3", f"{_gdir}/sub/x.db", "up"], True,
       ["[migrate] goose: no migrations to run. current version: 1"]))
_mlines = []
check("without goose installed nothing is upgraded, and it says so",
      (_migr.upgrade("sqlite:///x.db", binary=str(_gdir / "absent"), log=_mlines.append), _mlines),
      (None, [f"[migrate] {_gdir / 'absent'} is not installed: the database is not upgraded"]))


# metrics exposition, rendered without a client library
from src import metrics as _metrics  # noqa: E402

check("an unlabelled sample has no braces",
      _metrics.render([("up", "gauge", "H.", [({}, 1)])]),
      "# HELP up H.\n# TYPE up gauge\nup 1\n")
check("labels are rendered and sorted, so two scrapes diff cleanly",
      _metrics.render([("m", "gauge", "H.",
                        [({"kind": "text", "workspace": "demo"}, 7)])]).splitlines()[-1],
      # the ORDER is the renderer's, not the dict's
      'm{kind="text",workspace="demo"} 7')
# a label value carrying a quote or a newline would otherwise produce a payload
# no scraper can parse
check("a quote in a label is escaped",
      _metrics.render([("m", "gauge", "H.", [({"a": 'x"y'}, 1)])]).splitlines()[-1],
      'm{a="x\\"y"} 1')
check("a backslash in a label is escaped",
      _metrics.render([("m", "gauge", "H.", [({"a": "x\\y"}, 1)])]).splitlines()[-1],
      'm{a="x\\\\y"} 1')
check("a newline in a label is escaped",
      _metrics.render([("m", "gauge", "H.", [({"a": "x\ny"}, 1)])]).splitlines()[-1],
      'm{a="x\\ny"} 1')
check("the payload ends with a newline",
      _metrics.render([("up", "gauge", "H.", [({}, 1)])]).endswith("\n"), True)

# A scraper asks every 15s forever, and the underlying queries are not free.
_c = _metrics.Cached(ttl_s=3600)
_fam = [("up", "gauge", "H.", [({}, 1)])]
_c.text(lambda: _fam)
_c.text(lambda: _fam)
_c.text(lambda: _fam)
check("three scrapes inside the ttl build once", _c.builds, 1)
_c0 = _metrics.Cached(ttl_s=0)
_c0.text(lambda: _fam)
_c0.text(lambda: _fam)
check("a zero ttl builds every time", _c0.builds, 2)

check("resident bytes is a real number here",
      _metrics.resident_bytes() > 0, True)

import io as _io  # noqa: E402

from src import logs as _logs  # noqa: E402


def _emitted(fmt, msg="hello", **fields):
    was = _os.environ.get(_logs.FORMAT_ENV)
    _os.environ[_logs.FORMAT_ENV] = fmt
    try:
        buf = _io.StringIO()
        _logs.emit(msg, stream=buf, **fields)
        return buf.getvalue()
    finally:
        if was is None:
            _os.environ.pop(_logs.FORMAT_ENV, None)
        else:
            _os.environ[_logs.FORMAT_ENV] = was


# Prose is the default and has to stay byte-identical to what print produced.
check("text mode is exactly the message and a newline",
      _emitted("text", "  faces  1234 tracks", stage="x"),
      "  faces  1234 tracks\n")
check("an unset format means text", _emitted("", "hi"), "hi\n")
check("only the word json switches it", _emitted("JSON", "hi").startswith("{"),
      True)

_line = json.loads(_emitted("json", "  faces", component="runner", stage="s",
                            content=42))
check("json mode carries the message", _line["msg"], "  faces")
check("and every bound field", (_line["component"], _line["stage"],
                                _line["content"]), ("runner", "s", 42))
check("and defaults to info", _line["level"], "info")
check("a None field is dropped rather than logged as null",
      "run" in json.loads(_emitted("json", "x", run=None)), False)
# a newline inside a message would otherwise split one event into two lines
check("a multi-line message stays one line",
      len(_emitted("json", "a\nb").rstrip("\n").splitlines()), 1)

check("severity is available without widening the signature",
      json.loads(_logs.line("boom", level="error"))["level"], "error")

# a level threshold: debug is written only when asked for
import os as _os_logs  # noqa: E402
_saved_level = _os_logs.environ.pop(_logs.LEVEL_ENV, None)
_saved_fmt = _os_logs.environ.pop(_logs.FORMAT_ENV, None)
try:
    check("logs: the default threshold is info", _logs.threshold({}), 20)
    _lb = _io.StringIO()
    _logs.emit("phase timing", level="debug", stream=_lb)
    _logs.emit("something happened", level="info", stream=_lb)
    check("logs: below the threshold nothing is written; at it, everything is",
          _lb.getvalue(), "something happened\n")
    _os_logs.environ[_logs.LEVEL_ENV] = "debug"
    _lb2 = _io.StringIO()
    _logs.emit("phase timing", level="debug", stream=_lb2)
    check("logs: PROMYTHIUM_LOG_LEVEL=debug lets the audit through", _lb2.getvalue(), "phase timing\n")
    _os_logs.environ[_logs.LEVEL_ENV] = "warning"
    _lb3 = _io.StringIO()
    _logs.emit("fine", level="info", stream=_lb3); _logs.emit("broke", level="error", stream=_lb3)
    check("logs: an unknown level counts as info; error clears a warning threshold", _lb3.getvalue(), "broke\n")
finally:
    _os_logs.environ.pop(_logs.LEVEL_ENV, None)
    if _saved_level is not None: _os_logs.environ[_logs.LEVEL_ENV] = _saved_level
    if _saved_fmt is not None: _os_logs.environ[_logs.FORMAT_ENV] = _saved_fmt


_parent = _logs.logger(component="runner")
_kid = _logs.child(_parent, stage="detect_faces")
# .get, so losing a field fails this check rather than aborting the run with a
# KeyError and hiding everything after it
check("child merges the parent's fields",
      (_kid.bound.get("component"), _kid.bound.get("stage")),
      ("runner", "detect_faces"))
# print has no fields to bind, and every caller holding one must not have to
# check which kind it has
check("child of a plain callable is that callable",
      _logs.child(print, stage="x") is print, True)

# /metrics has its own key: a scraper must not need the credential that can
# relabel the archive, and separation in one direction only is not separation.
class _StubCfg:
    def __init__(self, **sections):
        self._s = sections

    def section(self, name):
        return self._s.get(name, {})


def _metrics_gate(configured, presented):
    was = _api.state.get("cfg")
    _api.state["cfg"] = _StubCfg(metrics={"token": configured},
                                 admin={"token": "admin-secret"})
    try:
        _api.require_metrics(presented)
        return "allowed"
    except Exception as exc:                                  # HTTPException
        return getattr(exc, "status_code", type(exc).__name__)
    finally:
        if was is None:
            _api.state.pop("cfg", None)
        else:
            _api.state["cfg"] = was


check("metrics: the right key is allowed",
      _metrics_gate("m-secret", "m-secret"), "allowed")
check("metrics: a wrong key is refused", _metrics_gate("m-secret", "nope"), 401)
check("metrics: no key presented is refused", _metrics_gate("m-secret", ""), 401)
# unset must refuse rather than open
check("metrics: an unconfigured token refuses everything",
      _metrics_gate("", ""), 401)
check("metrics: and cannot be bypassed by guessing empty",
      _metrics_gate("", "anything"), 401)
# the admin token is not a metrics token, above all when no metrics token
# exists: falling back to admin.token hands the scraper write credentials
check("metrics: the admin token does not satisfy it",
      _metrics_gate("m-secret", "admin-secret"), 401)
check("metrics: nor does it when no metrics token is set",
      _metrics_gate("", "admin-secret"), 401)

# Every attribute __init__ promises is set: one landed after a `return` and
# nothing called the only method that read it.
class _CountingStore:
    def __init__(self):
        self.calls = 0

    def segment_vector_models(self, modality="text"):
        self.calls += 1
        return [("all-MiniLM-L6-v2", 3)]


_vc_store = _CountingStore()
_vc = semantic.VectorCache(_vc_store, ttl_s=3600)

check("VectorCache: models() works on a fresh instance",
      _vc.models("text"), [("all-MiniLM-L6-v2", 3)])
# the memoisation is the reason _counts exists at all
_vc.models("text")
_vc.models("text")
check("VectorCache: and memoises rather than re-querying", _vc_store.calls, 1)
check("VectorCache: footprint reads without building", _vc.footprint(), (False, 0))
check("VectorCache: __init__ sets everything its methods read",
      sorted(k for k in vars(_vc) if k.startswith("_")),
      ["_backing", "_budget", "_budget_key", "_build_lock", "_built_at",
       "_counted_at", "_counting", "_counts", "_counts_lock", "_flag_lock",
       "_full_at", "_index", "_log", "_recent", "_refreshing", "_saved_at",
       "_saving", "_snapshot_async", "_snapshots", "_state"])
# ...and a cache with no budget is unbounded, which is what a CLI wants.
check("VectorCache: no budget is the default", _vc._budget, None)


# A ceiling over every matrix in the process: each cache is correct alone,
# but they stack with each other and across workspaces, so the SUM is bounded.
from src import residency  # noqa: E402

_MB = 1024**2


class _Held:
    def __init__(self, budget, key, mb):
        self.key, self.mb, self.dropped = key, mb, False
        budget.hold(key, mb * _MB, self.drop)

    def drop(self):
        self.dropped = True


_said = []
_b = residency.Budget(ceiling_bytes=10 * _MB, log=_said.append)
_a1 = _Held(_b, "a", 4)
_a2 = _Held(_b, "b", 4)
check("matrix budget: under the ceiling nothing is dropped",
      (_a1.dropped, _a2.dropped, _b.total() // _MB), (False, False, 8))

# A third that does not fit evicts the LEAST RECENTLY USED, which is "a";
# 4+4+4=12 over a 10 ceiling only needs ONE eviction, not two.
_a3 = _Held(_b, "c", 4)
check("matrix budget: the least recently used goes, and only it",
      (_a1.dropped, _a2.dropped, _a3.dropped), (True, False, False))
check("matrix budget: and the books balance afterwards",
      _b.total() // _MB, 8)
check("matrix budget: an eviction is said out loud", len(_said), 1)

# A HIT counts as recency: otherwise the matrix answering every request is the
# oldest one and the first evicted.
_b2 = residency.Budget(ceiling_bytes=10 * _MB)
_h1 = _Held(_b2, "a", 4)
_h2 = _Held(_b2, "b", 4)
_b2.touch("a")                      # "a" is now the most recently used
_h3 = _Held(_b2, "c", 4)
check("matrix budget: a hit is recency, so the idle one goes",
      (_h1.dropped, _h2.dropped), (False, True))

# One matrix bigger than the whole ceiling is kept, and said out loud: dropping
# it would answer the request that asked for it with nothing.
_said3 = []
_b3 = residency.Budget(ceiling_bytes=2 * _MB, log=_said3.append)
_huge = _Held(_b3, "huge", 9)
check("matrix budget: a matrix over the whole ceiling is kept",
      _huge.dropped, False)
check("matrix budget: and that is not silent",
      any("on its own" in m for m in _said3), True)

# `release` must not leave bytes on the books, or the budget evicts another
# matrix to make room for memory that is already free.
_b4 = residency.Budget(ceiling_bytes=10 * _MB)
_r1 = _Held(_b4, "a", 6)
_b4.release("a")
_r2 = _Held(_b4, "b", 6)
check("matrix budget: a released matrix stops being counted",
      (_r1.dropped, _r2.dropped, _b4.total() // _MB), (False, False, 6))

# A cache that raises on drop is a bug, and not a reason to fail the request
# that triggered the eviction.
_said5 = []
_b5 = residency.Budget(ceiling_bytes=10 * _MB, log=_said5.append)


def _explode():
    raise RuntimeError("cannot let go")


_b5.hold("stuck", 6 * _MB, _explode)
_ok = _Held(_b5, "fine", 6)
check("matrix budget: a cache that refuses to drop does not fail the request",
      (_ok.dropped, _b5.total() // _MB), (False, 6))
check("matrix budget: and the refusal is logged",
      any("refused to drop" in m for m in _said5), True)

# The drop must make the next call REBUILD, not return an empty matrix: both
# caches use their count as the staleness probe.
class _TinyVectorStore:
    def segment_vector_models(self, modality="text"):
        return [("mini", 4)]

    def segment_vector_watermark(self, modality="text", model=None):
        return 3

    def iter_segment_vectors(self, modality="text", model=None, filters=None,
                             after=None):
        for i in range(4):
            if after is None or i > after:
                yield i, np.full(8, float(i), dtype=np.float32)


_dvc = semantic.VectorCache(_TinyVectorStore())
_dvc.matrix("mini")
_before = _dvc.footprint()
_freed = _dvc.drop()
check("VectorCache: drop frees the bytes and reads as absent",
      (_before[0], _freed > 0, _dvc.footprint()), (True, True, (False, 0)))
check("VectorCache: and the next call rebuilds it",
      _dvc.matrix("mini")[1].shape, (4, 8))

# The text matrix is built like the keyframe one, so the archive is never held
# twice at the instant of a stack.
class _BulkVectorStore:
    def __init__(self, n, dim=64, count=None):
        self._n, self._dim = n, dim
        self._count = n if count is None else count

    def segment_vector_models(self, modality="text"):
        return [("mini", self._count)]

    def segment_vector_watermark(self, modality="text", model=None):
        return self._n - 1

    def iter_segment_vectors(self, modality="text", model=None, filters=None,
                             after=None):
        for i in range(self._n):
            if after is not None and i <= after:
                continue
            v = np.zeros(self._dim, dtype=np.float32)
            v[i % self._dim] = 1.0
            yield i, v


_BN, _BDIM = 4000, 64
tracemalloc.start()
_bids, _bmat = semantic.VectorCache(_BulkVectorStore(_BN, _BDIM)).matrix("mini")
_bpeak = tracemalloc.get_traced_memory()[1]
tracemalloc.stop()
check("VectorCache: the matrix is what was asked for",
      (_bmat.shape, len(_bids)), ((_BN, _BDIM), _BN))
check("VectorCache: building it costs one matrix, not two plus a list",
      _bpeak < _BN * _BDIM * 4 * 2, True)
check("VectorCache: a stale count grows the array instead of truncating it",
      semantic.VectorCache(
          _BulkVectorStore(_BN, _BDIM, count=_BN // 4)).matrix("mini")[1].shape,
      (_BN, _BDIM))


# A stale matrix is served, not rebuilt inside the request: under a steady
# inflow the count moves every few seconds, and the rebuild is a full read.
import threading as _vth  # noqa: E402
import time as _vtime  # noqa: E402


class _MovingVectorStore:
    def __init__(self, n=6, dim=4):
        self._n, self._dim = n, dim
        self.count = n
        self.reads = 0
        self.released = 0
        # Which THREADS touched the store, and which of them let go: every
        # background thread that touched the store must release it.
        self.touched_by: set = set()
        self.released_by: set = set()

    def _touch(self):
        import threading as _th
        self.touched_by.add(_th.get_ident())

    def segment_vector_models(self, modality="text"):
        self._touch()
        return [("mini", self.count)]

    def segment_vector_watermark(self, modality="text", model=None):
        self._touch()
        return self._n - 1

    def iter_segment_vectors(self, modality="text", model=None, filters=None,
                             after=None):
        self._touch()
        self.reads += 1
        for i in range(self._n):
            if after is not None and i <= after:
                continue
            v = np.zeros(self._dim, dtype=np.float32)
            v[i % self._dim] = 1.0
            yield i, v

    def release(self):
        import threading as _th
        self.released += 1
        self.released_by.add(_th.get_ident())


# ttl_s=0 so the count is re-read every call: the memoised count would
# otherwise hide the staleness and pass for the wrong reason. refresh_after_s
# is huge so no background thread runs here.
_mv = _MovingVectorStore()
_svc = semantic.VectorCache(_mv, ttl_s=0, refresh_after_s=1e9)
_svc.matrix("mini")
check("VectorCache: the first call builds", _mv.reads, 1)

_mv._n += 7                          # embed lands; the stored watermark moves
_sids, _smat = _svc.matrix("mini")
check("VectorCache: a moved watermark does NOT read inside the call",
      _mv.reads, 1)
check("VectorCache: and the caller still gets a usable matrix",
      (len(_sids), _smat.shape), (6, (6, 4)))

# Absent is not stale, and must still block: there is nothing to serve. A drop
# is absent, which is why `drop` clears the model rather than the count.
_svc.drop()
check("VectorCache: an absent matrix is rebuilt in the caller (drop -> absent)",
      (_svc.matrix("mini")[1].shape, _mv.reads), ((13, 4), 2))


# Three concurrent requests finding the matrix stale must produce ONE rebuild.
# The rebuild must still be IN FLIGHT when the 2nd and 3rd callers arrive, or
# they find the matrix fresh and the check passes without exercising
# single-flight.
class _SlowMovingStore(_MovingVectorStore):
    def iter_segment_vectors(self, modality="text", model=None, filters=None,
                             after=None):
        self.reads += 1
        for i in range(self._n):
            if after is not None and i <= after:
                continue
            _vtime.sleep(0.01)       # ~60ms a read, against a tight caller loop
            v = np.zeros(self._dim, dtype=np.float32)
            v[i % self._dim] = 1.0
            yield i, v


_mv2 = _SlowMovingStore()
_rvc = semantic.VectorCache(_mv2, ttl_s=0, refresh_after_s=0.0)
_rvc.matrix("mini")                  # build
_mv2._n += 6                         # now stale: six rows landed
for _ in range(3):
    _rvc.matrix("mini")              # all three land mid-rebuild
_deadline = _vtime.monotonic() + 10.0
while _vtime.monotonic() < _deadline and _rvc._refreshing:
    _vtime.sleep(0.01)
for _t in _vth.enumerate():
    if _t.name == "warm-vectors":
        _t.join(timeout=10.0)
_vtime.sleep(0.05)                   # let any extra threads finish their read
check("VectorCache: three stale reads cause exactly one background read",
      _mv2.reads, 2)
# The refresh thread holds a per-thread store handle; leaking one costs a slot
# out of max_connections.
_main_ident = _vth.get_ident()
_bg_touched = _mv2.touched_by - {_main_ident}
check("VectorCache: every background thread releases its store handle",
      (bool(_bg_touched), sorted(_bg_touched - _mv2.released_by)),
      (True, []))


# Ids and rows are swapped together, never separately: a reader between two
# assignments gets NEW ids against the OLD matrix, and every hit names the
# wrong segment.
class _SlowVectorStore:
    """Yields slowly enough that a reader lands mid-build, and changes SHAPE
    between builds so a torn read is detectable."""

    def __init__(self):
        self.n = 4
        self.count = 4

    def segment_vector_models(self, modality="text"):
        return [("mini", self.count)]

    def segment_vector_watermark(self, modality="text", model=None):
        return self.n - 1

    def iter_segment_vectors(self, modality="text", model=None, filters=None,
                             after=None):
        for i in range(self.n):
            if after is not None and i <= after:
                continue
            _vtime.sleep(0.001)
            yield i, np.full(3, float(i), dtype=np.float32)


_tv = _SlowVectorStore()
# rebuild_after_s=0 so every warm is a FULL swap of a differently shaped
# matrix: the torn read this guards against is between two builds
_tvc = semantic.VectorCache(_tv, ttl_s=0, refresh_after_s=1e9, rebuild_after_s=0.0)
_tvc.matrix("mini")
_torn = []
_stop = _vth.Event()


def _torn_reader():
    while not _stop.is_set():
        _rids, _rmat = _tvc.matrix("mini")
        if len(_rids) != _rmat.shape[0]:
            _torn.append((len(_rids), _rmat.shape[0]))


_rt = _vth.Thread(target=_torn_reader, daemon=True)
_rt.start()
for _n in (40, 7, 33, 5):
    _tv.n = _tv.count = _n
    _tvc.warm("mini")
_stop.set()
_rt.join(timeout=5.0)
check("VectorCache: a reader never sees ids and rows disagree", _torn, [])
check("VectorCache: and the reader was actually running against real builds",
      _tvc.matrix("mini")[1].shape, (5, 3))


# warm() does the work itself: through `matrix()` it would get a stale array
# and spawn a SECOND thread. 6 rows x 4 float32 = 96 bytes, asserted exactly.
_wv = _MovingVectorStore()
_wvc = semantic.VectorCache(_wv, ttl_s=0, refresh_after_s=1e9)
check("VectorCache: warm builds when absent",
      (_wvc.warm("mini"), _wv.reads), ((True, 96), 1))
check("VectorCache: warm is a no-op while fresh",
      (_wvc.warm("mini"), _wv.reads), ((True, 96), 1))
_wv._n += 3                          # three rows landed: 9 x 4 x 4 bytes
check("VectorCache: warm appends when the corpus grew, in the calling thread",
      (_wvc.warm("mini"), _wv.reads), ((True, 144), 2))


# The matrix grows by append: the store is asked for its highest segment id
# with a vector, and only the rows above ours are read.
class _GrowingStore:
    """Rows keyed by segment id; the watermark is what a real store answers."""

    def __init__(self, ids, dim=4):
        self.rows = {i: np.full(dim, float(i), dtype=np.float32) for i in ids}
        self.reads = self.full = self.counts = 0

    def segment_vector_models(self, modality="text"):
        self.counts += 1
        return [("mini", len(self.rows))]

    def segment_vector_watermark(self, modality="text", model=None):
        return max(self.rows) if self.rows else 0

    def iter_segment_vectors(self, modality="text", model=None, filters=None,
                             after=None):
        self.reads += 1
        if after is None:
            self.full += 1
        for i in sorted(self.rows):
            if after is None or i > after:
                yield i, self.rows[i]


_gs = _GrowingStore([1, 2, 3])
_gvc = semantic.VectorCache(_gs, refresh_after_s=1e9)
_gids, _gmat = _gvc.matrix("mini")
check("VectorCache: the first read is a full one",
      (_gids, _gs.full, _gmat.shape), ([1, 2, 3], 1, (3, 4)))
_gvc.warm("mini")
check("VectorCache: an unmoved watermark reads nothing", _gs.reads, 1)
_gs.rows[7] = np.full(4, 7.0, dtype=np.float32)
_gs.rows[9] = np.full(4, 9.0, dtype=np.float32)
_gvc.warm("mini")
_gids2, _gmat2 = _gvc.matrix("mini")
check("VectorCache: a moved watermark appends exactly the new rows, aligned",
      (_gids2, [float(r[0]) for r in _gmat2], _gs.full, _gs.reads),
      ([1, 2, 3, 7, 9], [1.0, 2.0, 3.0, 7.0, 9.0], 1, 2))
check("VectorCache: a reader holding the old view still has a consistent one",
      (len(_gids), _gmat.shape[0], [float(r[0]) for r in _gmat]),
      (3, 3, [1.0, 2.0, 3.0]))
check("VectorCache: the GROUP BY and the full read each ran once, for the first build",
      (_gs.counts, _gs.full), (1, 1))
# more rows than the headroom: the backing array grows and nothing is lost
for _i in range(10, 5000):
    _gs.rows[_i] = np.full(4, float(_i), dtype=np.float32)
_gvc.warm("mini")
_gids3, _gmat3 = _gvc.matrix("mini")
check("VectorCache: the id index is kept current by the append (#683)",
      (_gvc._index.get(7), _gvc._index.get(9), _gvc._index.get(4999), len(_gvc._index)),
      (3, 4, 4994, 4995))
check("VectorCache: an append past the headroom grows the backing array",
      (len(_gids3), _gmat3.shape[0], float(_gmat3[-1][0]), _gs.full),
      (4995, 4995, 4999.0, 1))


# A row that lands DURING the full read has an id above the watermark taken
# before it, so the first append reads it again. Once in the matrix.
class _LandingStore(_GrowingStore):
    def iter_segment_vectors(self, *a, after=None, **k):
        if after is None:            # a row lands mid-read, and the read sees it
            self.rows[50] = np.full(4, 50.0, dtype=np.float32)
        yield from super().iter_segment_vectors(*a, after=after, **k)


_ls = _LandingStore([1, 2])
_lvc = semantic.VectorCache(_ls, refresh_after_s=1e9)
_lvc.matrix("mini")                  # watermark 2 before the read; rows 1, 2, 50 read
_lvc.warm("mini")                    # watermark now 50: the append reads above 2
check("VectorCache: a row that landed during the full read is held once",
      _lvc.matrix("mini")[0], [1, 2, 50])

# Deletions are what the slow-cadence full read is for.
_dl = _GrowingStore([1, 2, 3])
_dvc2 = semantic.VectorCache(_dl, refresh_after_s=1e9, rebuild_after_s=0.0)
_dvc2.matrix("mini")
del _dl.rows[2]
_dvc2.warm("mini")
check("VectorCache: the periodic full read drops what was deleted",
      (_dvc2.matrix("mini")[0], _dl.full), ([1, 3], 2))
check("VectorCache: the model memo is believed for an hour, not ten seconds",
      semantic.VectorCache(_dl).ttl_s, 3600.0)


class _GrowingFrameStore:
    def __init__(self, ids, dim=8):
        self.rows = {}
        for i in ids:
            v = np.zeros(dim, dtype=np.float32)
            v[i % dim] = 1.0
            self.rows[i] = v
        self.reads = self.full = self.counts = 0

    def observation_vector_count(self, modality):
        self.counts += 1
        return len(self.rows)

    def observation_vector_watermark(self, modality):
        return max(self.rows) if self.rows else 0

    def iter_observations(self, modality=None, with_embedding=False,
                          cluster_ids=None, per_cluster=None, after=None):
        self.reads += 1
        if after is None:
            self.full += 1
        for i in sorted(self.rows):
            if after is None or i > after:
                yield _FakeObs(1, float(i)), self.rows[i]


# every other frame resident: the build and the append agree on which
_sf = _GrowingFrameStore([0, 1, 2, 3, 4, 5])
for _i, _v in _sf.rows.items(): pass
class _Strided(_GrowingFrameStore):
    def iter_observations(self, *a, after=None, **k):
        for obs, v in super().iter_observations(*a, after=after, **k):
            obs.start_pos = obs.id * 5.0          # one frame every five seconds
            yield obs, v
_sf = _Strided([0, 1, 2, 3, 4, 5])
_sfc = frames_mod.FrameCache(_sf, ttl_s=0.0, refresh_after_s=1e9, stride=2)
_srows, _smat = _sfc.matrix()
check("frames: a stride of two holds every other frame",
      ([r[1] for r in _srows], _smat.shape[0]), ([0.0, 10.0, 20.0], 3))
_sf.rows[6] = np.zeros(8, dtype=np.float32); _sf.rows[7] = np.zeros(8, dtype=np.float32)
_sfc.warm()
check("frames: and an append keeps the same rule",
      [r[1] for r in _sfc.matrix()[0]], [0.0, 10.0, 20.0, 30.0])

_gf = _GrowingFrameStore([1, 2, 3])
_gfc = frames_mod.FrameCache(_gf, ttl_s=0.0, refresh_after_s=1e9)
_grows, _gfm = _gfc.matrix()
check("frames: the first read is a full one",
      (_grows, _gf.full, _gfm.shape, _gfm.dtype),
      ([(1, 1.0), (1, 2.0), (1, 3.0)], 1, (3, 8), frames_mod.MATRIX_DTYPE))
_gfc.warm()
check("frames: an unmoved watermark reads nothing", _gf.reads, 1)
_gf.rows[7] = np.zeros(8, dtype=np.float32); _gf.rows[7][7] = 1.0
_gfc.warm()
_grows2, _gfm2 = _gfc.matrix()
check("frames: a moved watermark appends the new frame, aligned and half precision",
      (_grows2[-1], int(np.argmax(_gfm2[-1])), _gfm2.shape, _gfm2.dtype,
       _gf.full, _gf.counts),
      ((1, 7.0), 7, (4, 8), frames_mod.MATRIX_DTYPE, 1, 1))
check("frames: a reader holding the old view still has a consistent one",
      (len(_grows), _gfm.shape[0]), (3, 3))


class _LandingFrameStore(_GrowingFrameStore):
    def iter_observations(self, *a, after=None, **k):
        if after is None:
            self.rows[50] = np.ones(8, dtype=np.float32)
        yield from super().iter_observations(*a, after=after, **k)


_lf = _LandingFrameStore([1, 2])
_lfc = frames_mod.FrameCache(_lf, ttl_s=0.0, refresh_after_s=1e9)
_lfc.matrix()
_lfc.warm()
check("frames: a frame that landed during the full read is held once",
      _lfc.matrix()[0], [(1, 1.0), (1, 2.0), (1, 50.0)])
_df = _GrowingFrameStore([1, 2, 3])
_dfc = frames_mod.FrameCache(_df, ttl_s=0.0, refresh_after_s=1e9, rebuild_after_s=0.0)
_dfc.matrix()
del _df.rows[2]
_dfc.warm()
check("frames: the periodic full read drops what was deleted",
      (_dfc.matrix()[0], _df.full), ([(1, 1.0), (1, 3.0)], 2))


# The rollup cache is bounded: `stats_query` builds keys from a public URL, so
# its key space is supplied by whoever can reach the archive.
from src.serving import RollupCache  # noqa: E402

_rc = RollupCache(max_open=4)
for i in range(50):
    _rc[f"stat:metric=share|limit={i}"] = f"answer {i}"
check("cache: ad-hoc stat keys cannot grow without limit", len(_rc), 4)
check("cache: and it keeps the most recent",
      sorted(_rc), sorted(f"stat:metric=share|limit={i}" for i in range(46, 50)))

# The eviction order has to be USE, not insertion.
_rc2 = RollupCache(max_open=2)
_rc2["stat:a"], _rc2["stat:b"] = 1, 2
_ = _rc2["stat:a"]                       # touch a, so b is now the oldest
_rc2["stat:c"] = 3
check("cache: eviction follows use, not arrival", sorted(_rc2),
      ["stat:a", "stat:c"])

# Pinned: a burst of cheap stat queries must not evict the expensive keys, or a
# bounded leak becomes an unbounded recompute.
_rc3 = RollupCache(max_open=2)
_rc3["word_frequencies"] = "expensive"
_rc3["inventory"] = "also expensive"
_rc3["review:voice:200"] = "warmed"
for i in range(100):
    _rc3[f"stat:x={i}"] = i
check("cache: a burst of public queries cannot evict a pinned rollup",
      (_rc3.get("word_frequencies"), _rc3.get("inventory"),
       _rc3.get("review:voice:200")),
      ("expensive", "also expensive", "warmed"))
check("cache: pinned keys do not count against the open bound", len(_rc3), 5)

# Call sites use it as a dict, including `.pop(k, None)` on invalidation.
_rc4 = RollupCache()
_rc4["people"] = "p"; _rc4["stat:q=1"] = "s"
_rc4.pop("people", None); _rc4.pop("stat:q=1", None)
_rc4.pop("never-there", None)
check("cache: invalidation drops both kinds and tolerates a miss", len(_rc4), 0)

# Work a content cannot carry is impossible, not pending: otherwise it is
# offered, never completes, and its bytes are downloaded.
from src import scheduler as _sched  # noqa: E402

check("viable: a book cannot be transcribed",
      _sched.viable("transcription", "book"), False)
check("viable: nor diarized", _sched.viable("diarization", "book"), False)
check("viable: an episode can be", _sched.viable("transcription", "episode"), True)
check("viable: and can carry video work", _sched.viable("keyframes", "episode"), True)
check("viable: audio is transcribed but never looked at",
      (_sched.viable("transcription", "audio"), _sched.viable("keyframes", "audio"),
       _sched.viable("keyframes", "video")), (True, False, True))
# `ocr` here is OCR over keyframes; reading a page image is a capability that
# does not exist.
check("viable: ocr over a book is video work, so no",
      _sched.viable("ocr", "book"), False)
# Derived inputs read the store, not the file.
check("viable: derived capabilities are not gated on a medium",
      (_sched.viable("text_vectors", "book"), _sched.viable("analysis", "book")),
      (True, True))
# An unknown type must not silently stop being processed.
check("viable: a type the table has not learned about is not refused",
      _sched.viable("keyframes", "graphic_novel_volume_2"), True)
check("viable: nor is an absent type", _sched.viable("keyframes", None), True)
# Every capability either names a medium or is derived: one with neither would
# be ungated by omission.
check("every engine capability declares a medium or a derived input",
      sorted(w.capability for w in _sched.ENGINE
             if w.needs is None and w.input == "media"),
      [])

# yt-dlp output must survive the progress display. Driven with a stub module:
# the WRAPPER's contract is under test, not YouTube.
import subprocess as _sp3  # noqa: E402
import tempfile as _tf3  # noqa: E402
from src.adapters.youtube_source import YouTubeSource  # noqa: E402


def _ytdlp_with(script: str, cfg=None):
    with _tf3.TemporaryDirectory() as tmp:
        pkg = Path(tmp) / "yt_dlp"
        pkg.mkdir()
        (pkg / "__init__.py").write_text("")
        (pkg / "__main__.py").write_text(script)
        src = YouTubeSource(cfg or {"verbose_download": False})
        real = _sp3.Popen

        def popen(cmd, *a, **kw):
            env = dict(_os.environ, PYTHONPATH=tmp)
            return real(cmd, *a, **{**kw, "env": env})

        _sp3.Popen = popen
        try:
            return src._ytdlp(["--print", "%(id)s", "https://x"])
        finally:
            _sp3.Popen = real


_ok = _ytdlp_with("print('aaa')\nprint('bbb')\n")
check("ytdlp: stdout survives the progress display",
      (_ok.returncode, _ok.stdout), (0, "aaa\nbbb\n"))
check("ytdlp: and it is a string, never None",
      isinstance(_ok.stdout, str), True)

# Progress lines are a VIEW of the output, not a consumer.
_prog = _ytdlp_with("print('[download]  50.0% of 1MiB')\nprint('theid')\n")
check("ytdlp: progress lines do not consume the output",
      "theid" in (_prog.stdout or ""), True)

# stderr stays SEPARATE: folded in, ERROR: lines would interleave the JSON
# `--dump-single-json` is parsed from.
_split = _ytdlp_with(
    "import sys\nprint('payload')\nprint('ERROR: something', file=sys.stderr)\n")
check("ytdlp: stderr does not corrupt the captured stdout",
      (_split.stdout, "ERROR: something" in (_split.stderr or "")),
      ("payload\n", True))

# A non-zero exit keeps the reason.
_bad = _ytdlp_with(
    "import sys\nprint('ERROR: bot check', file=sys.stderr)\nsys.exit(1)\n")
check("ytdlp: a failure carries its stderr, not just a code",
      (_bad.returncode, "bot check" in (_bad.stderr or "")), (1, True))
# The catalogue drain, against a fake adapter: what is under test is the WALK,
# how many items it asks for and where it stops.
from src import catalog as _catalog  # noqa: E402


class _FakeItem:
    def __init__(self, ext):
        self.external_id = ext
        self.title = f"T {ext}"
        self.published_at = "2026-01-01"
        self.duration_s = 60.0
        self.uri = f"https://x/{ext}"
        self.metadata = {}
        self.content_type = None


class _FakeAdapter:
    """Newest first, like a channel listing. `listed` is the flat id call (cheap),
    `asked` is a metadata fetch (one subprocess per video).
    """
    content_type = "episode"

    def __init__(self, ids):
        self.ids = list(ids)
        self.asked = 0          # metadata fetches
        self.listed = 0         # flat id listings

    def handles(self, uri): return True
    def kind_of(self, uri): return "catalogue"
    def collection_for(self, uri): return None

    def list_ids(self, uri, limit=None):
        self.listed += 1
        return list(self.ids)

    #: ids whose metadata cannot be read, and why. Set by the checks that need it.
    fails: dict = {}

    def classify(self, reason):
        """Delegated to the real classifier: a fake with its own rules would let
        the two drift and prove nothing."""
        from src.adapters.youtube_source import classify as real
        return real(reason)

    def fetch_one(self, external_id):
        self.asked += 1
        if external_id in self.fails:
            raise RuntimeError(self.fails[external_id])
        return _FakeItem(external_id)

    def uri_for(self, external_id):
        return f"u://watch/{external_id}"

    def resolve(self, uri, limit=None):
        for i in self.ids:
            self.asked += 1
            yield _FakeItem(i)


class _ResolveOnlyAdapter:
    """An adapter without the id/metadata split: the drain still works, it just
    pays for what it is handed. `list_ids = None` rather than absent: that is how
    an adapter opts out.
    """
    content_type = "episode"
    list_ids = None
    fetch_one = None

    def __init__(self, ids):
        self.ids = list(ids)
        self.asked = 0
        self.listed = 0

    def handles(self, uri): return True
    def kind_of(self, uri): return "catalogue"
    def collection_for(self, uri): return None

    def resolve(self, uri, limit=None):
        for i in self.ids:
            self.asked += 1
            yield _FakeItem(i)



class _DrainStore:
    def __init__(self, known=(), extents=None, readings=(), metadata=None,
                 titles=None, entitlements=None):
        self.known = set(known)
        self.titles = dict(titles or {})
        self.entitlements = dict(entitlements or {})
        self.renamed = []
        self.entitled = []
        # {external_id: extent} for what is held: a re-cut is measured against it
        self.extents = dict(extents or {})
        self.added = []
        self.requests = []
        self.meta_patches = []
        self.cleared_paths = []
        self.cleared_keys = []
        self._readings = list(readings)
        self._metadata = dict(metadata or {})
        self._next = 100
        self._ids = {e: 500 + i for i, e in enumerate(sorted(self.known))}

    def content_held(self):
        return {e: (self._ids.get(e, 0), self.extents.get(e))
                for e in self.known}

    def get_content(self, content_id):
        ext = next((e for e, i in self._ids.items() if i == content_id), None)
        if ext is None:
            return None
        from src.models import Content as _C
        return _C(id=content_id, type="episode", external_id=ext,
                  title=self.titles.get(ext),
                  entitlement=self.entitlements.get(ext),
                  extent=self.extents.get(ext),
                  metadata=dict(self._metadata))

    # Recorded so a check can say WHAT moved, not merely that something did.
    def set_content_title(self, content_id, title):
        ext = next((e for e, i in self._ids.items() if i == content_id), None)
        self.titles[ext] = title
        self.renamed.append((ext, title))

    def set_entitlement(self, content_id, entitlement):
        ext = next((e for e, i in self._ids.items() if i == content_id), None)
        self.entitlements[ext] = entitlement
        self.entitled.append((ext, entitlement))

    def set_content_metadata(self, content_id, patch):
        self.meta_patches.append((content_id, patch))
        for k, v in patch.items():
            if v is None:
                self._metadata.pop(k, None)
            else:
                self._metadata[k] = v

    def set_media_path(self, content_id, path):
        self.cleared_paths.append((content_id, path))

    def set_media_key(self, content_id, key):
        self.cleared_keys.append((content_id, key))

    def readings_for(self, content_id):
        return list(self._readings)

    def upsert_collection(self, c): return 1

    def upsert_content(self, content):
        self.added.append(content.external_id)
        self.known.add(content.external_id)
        self._next += 1
        return self._next

    def create_request(self, caps, ids, priority=0, note=None):
        self.requests.append((sorted(caps), list(ids), priority))
        return 7

    # listed but unreadable
    pending: list = []
    forgotten: list = []

    def remember_pending(self, source_id, external_id, uri, title, extent, content_type, error):
        self.pending.append((external_id, uri, title, error))

    def forget_pending(self, external_id):
        self.forgotten.append(external_id)


def _drain(known, listing, caps=None, kind="catalogue", fails=None):
    st = _DrainStore(known)
    ad = _FakeAdapter(listing)
    ad.fails = dict(fails or {})
    src = {"id": 1, "uri": "https://x/@c", "kind": kind,
           "content_type": "episode", "capabilities": caps, "priority": 3}
    res = _catalog.drain(st, [ad], src, log=lambda m: None)
    return st, ad, res


# A REFUSED entry is remembered as pending; a deleted video is not (nothing can
# read it); an entry that is read becomes a content and stops being pending.
_st, _ad, _res = _drain(known=(), listing=["bot", "gone", "fine"],
                        fails={"bot": "Sign in to confirm you\u2019re not a bot. Use --cookies for the authentication.",
                               "gone": "HTTP Error 404: Not Found"})
_st.pending, _st.forgotten = list(_st.pending), list(_st.forgotten)
check("drain: an entry the source refused this address is remembered as pending, with its address",
      [(e, u) for e, u, _t, _r in _st.pending], [("bot", "u://watch/bot")])
check("drain: an entry that is simply gone is not pending anywhere",
      any(e == "gone" for e, *_ in _st.pending), False)
check("drain: an entry that was read is admitted and forgotten as pending",
      ("fine" in _st.added, "fine" in _st.forgotten), (True, True))
_DrainStore.pending, _DrainStore.forgotten = [], []

_st, _ad, _res = _drain(known=(), listing=[f"v{i}" for i in range(5)])
check("drain: a cold walk catalogues the whole listing",
      (_st.added, _res["added"]), ([f"v{i}" for i in range(5)], 5))

# 3 new at the top, a long known run, and MORE NEW BELOW IT: the tail must be
# reached, since the archive may not have been seeded completely.
_listing = (["n1", "n2", "n3"] + [f"old{i}" for i in range(40)]
            + ["buried1", "buried2"])
_st, _ad, _res = _drain(known={f"old{i}" for i in range(40)}, listing=_listing)
check("drain: what is new is catalogued, however deep it is buried",
      _st.added, ["n1", "n2", "n3", "buried1", "buried2"])
check("drain: the whole listing is walked, tail included",
      _res["found"], len(_listing))
# A known id is diffed against the flat listing and never fetched, which is why
# walking the tail is free: one listing plus a metadata call per new item.
check("drain: a known id costs no metadata fetch at all",
      (_ad.listed, _ad.asked), (1, 5))

# A run of known ids must NOT end the walk: a listing can interleave a skipped
# re-upload or members-only item.
_gapped = ["n1", "old0", "old1", "old2", "n2"]
_st, _ad, _res = _drain(known={"old0", "old1", "old2"}, listing=_gapped)
check("drain: a run of 3 known ids does not end the walk",
      _st.added, ["n1", "n2"])

# Nothing new: one listing, no metadata, no request.
_st, _ad, _res = _drain(known={f"old{i}" for i in range(40)},
                        listing=[f"old{i}" for i in range(40)], caps=["transcription"])
check("drain: a walk that finds nothing raises no request",
      (_st.added, _st.requests, _res["added"]), ([], [], 0))
check("drain: ...and costs one listing and zero metadata fetches",
      (_ad.listed, _ad.asked), (1, 0))

# A source carrying capabilities is a standing instruction.
_st, _ad, _res = _drain(known=(), listing=["a", "b"], caps=["transcription"])
check("drain: what a source discovers is requested at the source's priority",
      _st.requests, [(["transcription"], [101, 102], 3)])
check("drain: and the request id comes back", _res["request_id"], 7)

# Catalogue-only: no capabilities, no request.
_st, _ad, _res = _drain(known=(), listing=["a"], caps=None)
check("drain: a source with no capabilities only catalogues",
      (_st.added, _st.requests), (["a"], []))

# Who is connected, and what they offer.
from src.fleet import Fleet as _Fleet  # noqa: E402

_t = [1000.0]
_fl = _Fleet(ttl_s=60.0, clock=lambda: _t[0])

check("fleet: nobody has asked yet", (_fl.knows_anyone(), _fl.engines()),
      (False, []))
# UNKNOWN is not NO: an empty union on a fresh boot must not mark every unit
# unrunnable, which is why callers guard on `knows_anyone` first.
check("fleet: and an empty union is not a refusal", _fl.capabilities(), frozenset())

_fl.advertised("workstation", ["transcription", "diarization"])
_t[0] += 10
_fl.advertised("laptop", ["ocr"])
# The UNION, not the intersection: work is claimable if ANY engine can take it.
check("fleet: capabilities are the union across engines",
      sorted(_fl.capabilities()), ["diarization", "ocr", "transcription"])
check("fleet: and it says who, and how long ago",
      [(e["engine"], e["seconds_ago"]) for e in _fl.engines()],
      [("laptop", 0.0), ("workstation", 10.0)])

# An engine someone switched off stops vouching for work nobody can do.
_t[0] += 55          # workstation is now 65s stale, laptop 55s
check("fleet: a silent engine stops counting",
      (sorted(_fl.capabilities()), [e["engine"] for e in _fl.engines()]),
      (["ocr"], ["laptop"]))
_t[0] += 10          # both stale now
check("fleet: and when all go quiet, it is unknown again",
      (_fl.knows_anyone(), sorted(_fl.capabilities())), (False, []))

# Re-advertising refreshes rather than accumulating.
_fl.advertised("workstation", ["transcription", "diarization"])
_fl.advertised("workstation", ["transcription"])
check("fleet: an engine's latest word replaces its last",
      sorted(_fl.capabilities()), ["transcription"])
check("fleet: and it is still one engine, not two", len(_fl.engines()), 1)
# The agent's name is optional on the wire.
_fl.advertised("", ["keyframes"])
check("fleet: an unnamed engine is still an engine",
      sorted(e["engine"] for e in _fl.engines()), ["unnamed", "workstation"])


# The reason is at the FRONT of a fetcher's error: yt-dlp puts the meaning
# first and long URLs last, and may print warnings before the error, so
# `reason_of` picks the ERROR line.
from src.adapters.youtube_source import classify as _cls  # noqa: E402
from src.adapters.youtube_source import reason_of as _reason_of  # noqa: E402

_RAW = ("WARNING: [youtube] Falling back on generic information extractor. "
        "ERROR: [youtube] HnGka3e78oY: Sign in to confirm you are not a bot. "
        "Use --cookies-from-browser or --cookies for the authentication. See "
        "https://github.com/yt-dlp/yt-dlp/wiki/FAQ#how-do-i-pass-cookies "
        "for how to manually pass cookies. Also see "
        "https://github.com/yt-dlp/yt-dlp/wiki/Extractors#exporting "
        "for tips on effectively exporting YouTube cookies")
_REASON = _reason_of(_RAW)

check("reason_of: keeps the words that say why",
      "Sign in to confirm you are not a bot" in _REASON, True)
check("reason_of: drops the documentation URLs",
      "http" in _REASON, False)
# The WARNING before it is dropped, and so is yt-dlp's `ERROR: [youtube] <id>:`
# prefix: every caller already names the id.
check("reason_of: the cause is the first thing said",
      _REASON.startswith("Sign in to confirm you are not a bot"), True)
check("reason_of: a preceding warning is not what is reported",
      "falling back" in _REASON.lower() or "generic information" in _REASON.lower(),
      False)
# The links are CUT, not excised: deleted in place they leave a dangling
# sentence longer than the cause.
check("reason_of: no dangling pointer is left behind",
      _REASON.rstrip().endswith("for the authentication."), True)
# The cap keeps the FRONT: asserting only its LENGTH cannot tell `[:40]` from
# `[-40:]`.
check("reason_of: the cap keeps the front, not the tail",
      _reason_of(_RAW, 40), "Sign in to confirm you are not a bot. Us")
check("reason_of: nothing in, nothing out", _reason_of(""), "")
check("reason_of: no ERROR line keeps what there is",
      _reason_of("something went sideways"), "something went sideways")

# The reason must classify as a refusal, or nothing demotes.
check("the stored reason is recognised as a refusal",
      _cls(_REASON), "refusal")
check("...where the old tail-slice was not",
      _cls(" ".join(_RAW.split())[-300:]), "error")

# ...and end to end through `Reach`: the defect was in the string handed
# between the pieces, not in either piece alone.
from src.reach import Reach as _Reach  # noqa: E402

_rch = _Reach()
_strikes = [_rch.refused("youtube", _REASON) for _ in range(3)]
check("three refusals demote the node", (_strikes, _rch.usable("youtube")),
      ([False, False, True], False))
# NOT a check that `Reach` demotes on the truncated string too: `refused()`
# counts rather than classifies, so the defect lives in whether a CALLER calls
# it, which the two `_cls` checks above cover.


# An item nobody can read is not the SOURCE failing: scheduled premieres and
# members-only videos must not land in the source's `last_error`.
_PREMIERE = ("yt-dlp could not read xY7ab-cdeFg: ERROR: [youtube] xY7ab-cdeFg:"
             " This live event will begin in 3 hours.")
_MEMBERS = ("yt-dlp could not read zZ7wTlJa2tM: ERROR: [youtube] zZ7wTlJa2tM:"
            " Join this channel to get access to members-only content like"
            " this video, and other exclusive perks.")
_BOTCHECK = ("ERROR: [youtube] abc: Sign in to confirm you're not a bot."
             " Use --cookies-from-browser or --cookies.")
_GONE = "ERROR: [youtube] xyz: Video unavailable. This video has been removed."

from src.adapters.youtube_source import classify as _classify  # noqa: E402

for _label, _reason, _want in (
        ("a premiere is not yet", _PREMIERE, "not_yet"),
        ("members-only is restricted", _MEMBERS, "restricted"),
        ("a bot check is a refusal", _BOTCHECK, "refusal"),
        ("a removed video is an error", _GONE, "error"),
        ("and an empty reason is an error", "", "error"),
):
    check(f"classify: {_label}", _classify(_reason), _want)

# A stream that is RUNNING is the one failure yt-dlp reports as success: it
# appends the wall clock to a live video's title, and `upsert_content`
# coalesces, so the stamped title would stick. The payloads below are the real
# shape, cut to the keys this path reads.
import json as _json_live                                          # noqa: E402
from src.adapters.youtube_source import YouTubeSource as _YTLive   # noqa: E402


class _LiveYT(_YTLive):
    """The adapter with only the subprocess replaced, so `fetch_one` itself runs."""

    def __init__(self, payload):
        super().__init__({})
        self._payload = payload

    def _ytdlp(self, args):
        import subprocess as _sp
        return _sp.CompletedProcess(args, 0, stdout=self._payload, stderr="")


_LIVE_JSON = _json_live.dumps({
    "id": "liveXXXXXX1", "webpage_url": "https://www.youtube.com/watch?v=liveXXXXXX1",
    "title": "The Awards! The Winners, Losers & Fashion - Late Hour #101"
             " 2026-09-15 19:52",
    "upload_date": "20260915", "duration": None,
    "is_live": True, "was_live": False})
_ENDED_JSON = _json_live.dumps({
    "id": "liveXXXXXX1", "webpage_url": "https://www.youtube.com/watch?v=liveXXXXXX1",
    "title": "The Awards! The Winners, Losers & Fashion - Late Hour #101",
    "upload_date": "20260915", "duration": 10702.0,
    "is_live": False, "was_live": True})

try:
    _LiveYT(_LIVE_JSON).fetch_one("liveXXXXXX1")
    _live_raised = ""
except RuntimeError as _exc:
    _live_raised = str(_exc)
check("live: a running stream is refused rather than catalogued",
      bool(_live_raised), True)
# The exact string matters: it is what `classify` reads, and `error` would put
# a healthy source's `last_error` back.
check("live: and the refusal is `not_yet`, so the next walk retries it",
      _classify(_live_raised), "not_yet")

# The other half, or the check above passes for a source that refuses
# EVERYTHING.
_ended = _LiveYT(_ENDED_JSON).fetch_one("liveXXXXXX1")
check("live: the finished stream is catalogued, with the unstamped title",
      (_ended.title, _ended.duration_s),
      ("The Awards! The Winners, Losers & Fashion - Late Hour #101", 10702.0))
# Both payloads, or a hardcoded `False` passes: on the finished video the two
# flags are OPPOSITE, which is why `was_live` cannot be the guard.
_live_item = _YTLive._item_from(_LIVE_JSON, "u")
check("live: and `is_live` is recorded, which `was_live` does not answer",
      (_live_item.metadata["is_live"], _live_item.metadata["was_live"],
       _ended.metadata["is_live"], _ended.metadata["was_live"]),
      (True, False, False, True))


# A premiere whose message ALSO carries a refusal marker is still a premiere:
# order in `classify` decides, and backwards it demotes a whole node.
check("classify: not-yet wins over a refusal marker in the same message",
      _classify(_PREMIERE + " Sign in to confirm you are not a bot."),
      "not_yet")

_st, _ad, _res = _drain(
    known=(), listing=["n1", "prem", "mem", "bot", "gone"],
    fails={"prem": _PREMIERE, "mem": _MEMBERS,
           "bot": _BOTCHECK, "gone": _GONE})
check("drain: only real failures reach `failed`",
      [i for i, _ in _res["failed"]], ["bot", "gone"])
check("drain: a premiere is counted apart",
      [i for i, _ in _res["not_yet"]], ["prem"])
check("drain: so is members-only",
      [i for i, _ in _res["restricted"]], ["mem"])
# ...and the readable one still lands, so a wholly broken walk cannot pass.
check("drain: and the readable item is still catalogued", _st.added, ["n1"])

# A source with no `classify` falls through to errors, so an unclassified
# category is loud rather than silently swallowed.
class _NoOpinionAdapter(_FakeAdapter):
    classify = None


_st4 = _DrainStore(())
_ad4 = _NoOpinionAdapter(["prem"])
_ad4.fails = {"prem": _PREMIERE}
_res4 = _catalog.drain(
    _st4, [_ad4], {"id": 1, "uri": "https://x/@c", "kind": "catalogue",
                   "content_type": "episode", "capabilities": None,
                   "priority": 0}, log=lambda m: None)
check("drain: an adapter with no opinion reports errors, as before",
      ([i for i, _ in _res4["failed"]], _res4["not_yet"]), (["prem"], []))

# A classifier that RAISES must not abort the source.
class _AngryAdapter(_FakeAdapter):
    def classify(self, reason):
        raise RuntimeError("classifier exploded")


_st5 = _DrainStore(())
_ad5 = _AngryAdapter(["prem", "n1"])
_ad5.fails = {"prem": _PREMIERE}
_res5 = _catalog.drain(
    _st5, [_ad5], {"id": 1, "uri": "https://x/@c", "kind": "catalogue",
                   "content_type": "episode", "capabilities": None,
                   "priority": 0}, log=lambda m: None)
check("drain: a classifier that raises does not abort the walk",
      ([i for i, _ in _res5["failed"]], _st5.added), (["prem"], ["n1"]))


# The walk outlives its claim's lease, so the beat must be called BY THE WALK,
# per item. Asserted on the walk, not on the beater.
_stb = _DrainStore({"old0"})
_adb = _FakeAdapter(["n1", "old0", "n2"])
_beats = []
_catalog.drain(_stb, [_adb],
               {"id": 3, "uri": "https://x/@c", "kind": "catalogue",
                "content_type": "episode", "capabilities": None, "priority": 0},
               log=lambda m: None, beat=lambda: _beats.append(1))
check("drain: the walk beats for every entry it looks at, known ones included",
      len(_beats), 3)
# `drain` has no run id and must not need one.
_stc = _DrainStore({"old0"})
_catalog.drain(_stc, [_FakeAdapter(["n1", "old0"])],
               {"id": 4, "uri": "https://x/@c", "kind": "catalogue",
                "content_type": "episode", "capabilities": None, "priority": 0},
               log=lambda m: None)
check("drain: and works with no beat at all", _stc.added, ["n1"])


# An adapter with only `resolve` still works: it pays for what it hands over.
_st2 = _DrainStore({"old0"})
_ad2 = _ResolveOnlyAdapter(["n1", "old0"])
_catalog.drain(_st2, [_ad2],
               {"id": 2, "uri": "https://x/@c", "kind": "catalogue",
                "content_type": "episode", "capabilities": None, "priority": 0},
               log=lambda m: None)
check("drain: an adapter without the id/metadata split still works",
      (_st2.added, _ad2.asked), (["n1"], 2))

# A single video goes through `resolve`: there is no tail to save by diffing
# one id, so it costs its one fetch and adds nothing.
_st, _ad, _res = _drain(known={"only"}, listing=["only"], kind="work")
check("drain: a work source already here costs one fetch and adds nothing",
      (_ad.asked, _ad.listed, _st.added), (1, 0, []))

# Could-not-look is not is-not-there: a failed metadata fetch must not vanish
# and leave the source stamped as a clean walk.
_all_fail = {i: "Sign in to confirm you are not a bot" for i in ("n1", "n2", "n3")}
_st, _ad, _res = _drain(known={"old0"}, listing=["n1", "n2", "n3", "old0"],
                        fails=_all_fail)
check("drain: unreadable entries are not counted as added",
      (_st.added, _res["added"]), ([], 0))
check("drain: ...and are reported, so the walk is not called clean",
      [e for e, _r in _res["failed"]], ["n1", "n2", "n3"])
check("drain: the reason survives",
      "not a bot" in _res["failed"][0][1], True)

# The failure must NOT count toward the settled run: an unread entry says
# nothing about whether we have reached content we already hold.
_st, _ad, _res = _drain(
    known=set(),
    listing=[f"f{i}" for i in range(10)] + ["n1"],
    fails={f"f{i}": "bot check" for i in range(10)})
check("drain: unreadable entries do not end the walk",
      (_st.added, len(_res["failed"])), (["n1"], 10))

# One deleted video must not abort a walk of a thousand.
_st, _ad, _res = _drain(known=set(), listing=["n1", "gone", "n2"],
                        fails={"gone": "This video is unavailable"})
check("drain: one unreadable entry does not stop the others landing",
      (_st.added, [e for e, _r in _res["failed"]]), (["n1", "n2"], ["gone"]))

# A source re-cut after we fetched it: every locator after the cut points late,
# and a known id used to be skipped before anything was read about it.
_ms = _catalog.missing_seconds

check("re-cut: a source shorter than the media we hold reports the gap",
      _ms(13645.0, 13519.0), 126.0)
check("re-cut: a few seconds either way is not a re-cut",
      (_ms(13645.0, 13640.0), _ms(100.0, 95.0)), (None, None))
# THE ASYMMETRY, and why this is not `abs()`: a source reading LONGER is a
# duration read while the VOD was settling, and aligns fine.
check("re-cut: a source that got LONGER is not a re-cut",
      (_ms(9988.0, 10016.0), _ms(13046.0, 13071.0)), (None, None))
check("re-cut: nothing to compare is not a finding",
      (_ms(None, 13519.0), _ms(13645.0, None), _ms(0, 10)), (None, None, None))


class _DurationAdapter(_FakeAdapter):
    """A listing that carries the durations the real flat listing carries for
    free. Separate from `_FakeAdapter` so the walk-cost checks keep counting
    `list_ids` calls.
    """

    def __init__(self, ids, durations=None):
        super().__init__(ids)
        self.durations = dict(durations or {})

    def list_entries(self, uri, limit=None):
        self.listed += 1
        return [{"external_id": e, "title": f"T {e}",
                 "duration_s": self.durations.get(e)} for e in self.ids]


class _ListingAdapter(_FakeAdapter):
    """A listing that says what the source says NOW (title and availability)."""

    def __init__(self, entries):
        super().__init__([e["external_id"] for e in entries])
        self.entries = entries

    def list_entries(self, uri, limit=None):
        self.listed += 1
        return [dict(e) for e in self.entries]


def _drain_realign(entries, titles=None, entitlements=None):
    held = {e["external_id"] for e in entries}
    st = _DrainStore(known=held, titles=titles, entitlements=entitlements)
    ad = _ListingAdapter(entries)
    src = {"id": 1, "uri": "https://x/@c", "kind": "catalogue",
           "content_type": "episode", "capabilities": None, "priority": 0}
    res = _catalog.drain(st, [ad], src, log=lambda m: None)
    return st, res


# A re-walk over held ids realigns a renamed or newly members-only episode.
_rt, _rr = _drain_realign(
    [{"external_id": "a", "title": "The New Name", "duration_s": None, "availability": None},
     {"external_id": "b", "title": "Unchanged", "duration_s": None, "availability": "subscriber_only"},
     {"external_id": "c", "title": "Also Unchanged", "duration_s": None, "availability": "public"}],
    titles={"a": "The Old Name", "b": "Unchanged", "c": "Also Unchanged"},
    entitlements={"c": "members"})
check("drain: a title that changed at the source is taken, and only that one",
      _rt.renamed, [("a", "The New Name")])
check("drain: an episode that became members-only comes off the website",
      [x for x in _rt.entitled if x[1] == "members"], [("b", "members")])
check("drain: and one that was unlocked goes back on it",
      [x for x in _rt.entitled if x[1] is None], [("c", None)])
check("drain: the walk reports what it realigned",
      sorted(_rr["realigned"]), ["entitlement", "entitlement", "title"])
# Nothing moved: the common case, and it must cost no writes: this runs over
# every id on every walk.
_qt, _qr = _drain_realign(
    [{"external_id": "a", "title": "Same", "duration_s": None, "availability": None}],
    titles={"a": "Same"})
check("drain: a walk that changes nothing writes nothing",
      (_qt.renamed, _qt.entitled, _qr["realigned"]), ([], [], []))
# An ABSENT availability is not a claim that it is public: yt-dlp prints NA for
# a field it did not get.
_at, _ar = _drain_realign(
    [{"external_id": "a", "title": "Same", "duration_s": None, "availability": None}],
    titles={"a": "Same"}, entitlements={"a": "members"})
check("drain: an availability the source did not state leaves the gate alone",
      (_at.entitled, _at.entitlements["a"]), ([], "members"))


def _drain_recut(extents, durations, caps=("transcription",), readings=()):
    st = _DrainStore(known=set(extents), extents=extents, readings=readings)
    ad = _DurationAdapter(list(extents), durations)
    src = {"id": 1, "uri": "https://x/@c", "kind": "catalogue",
           "content_type": "episode", "capabilities": list(caps), "priority": 3}
    res = _catalog.drain(st, [ad], src, log=lambda m: None)
    return st, res


_st, _res = _drain_recut({"cueXXXXXXX1": 13645.0}, {"cueXXXXXXX1": 13519.0})
check("re-cut: the walk reports it against the id and the seconds missing",
      [(r["external_id"], r["missing_s"], r["action"]) for r in _res["recut"]],
      [("cueXXXXXXX1", 126.0, "repairing")])
check("re-cut: it is recorded on the content row, carrying the source's length",
      [(p[_catalog.RECUT_KEY]["source_s"], p[_catalog.RECUT_KEY]["missing_s"])
       for _c, p in _st.meta_patches], [(13519.0, 126.0)])
# `media_path` only: the KEY is the only pointer to bytes we still hold, and
# the replacing fetch can fail.
check("re-cut: the local copy is dropped, and the durable KEY is left alone",
      (_st.cleared_paths, _st.cleared_keys), ([(500, None)], []))
check("re-cut: a request is raised, at the source's priority, so the fetch is wanted",
      [(c, i, pr) for c, i, pr in _st.requests], [(["transcription"], [500], 3)])

# A walk every six hours must not raise a request every six hours.
_st2 = _DrainStore(known={"cueXXXXXXX1"}, extents={"cueXXXXXXX1": 13645.0},
                   metadata={_catalog.RECUT_KEY: {"source_s": 13519.0}})
_ad2 = _DurationAdapter(["cueXXXXXXX1"], {"cueXXXXXXX1": 13519.0})
_res2 = _catalog.drain(_st2, [_ad2],
                       {"id": 1, "uri": "https://x/@c", "kind": "catalogue",
                        "content_type": "episode",
                        "capabilities": ["transcription"], "priority": 3},
                       log=lambda m: None)
check("re-cut: already recorded against this length, so nothing is raised again",
      (_res2["recut"], _st2.requests), ([], []))

# An episode that has been READ is a purchase, not a refetch: a re-cut moves
# every span past the cut, and those readings would be bought again.
_st3, _res3 = _drain_recut({"read-ep": 13645.0}, {"read-ep": 13519.0},
                           readings=[{"reading": "an account of the span"}])
check("re-cut: a content that carries readings is flagged, never refetched",
      ([r["action"] for r in _res3["recut"]], _st3.requests, _st3.cleared_paths),
      (["flagged"], [], []))
check("re-cut: and it is still recorded, so an operator can see it",
      [p[_catalog.RECUT_KEY]["missing_s"] for _c, p in _st3.meta_patches], [126.0])

_st4, _res4 = _drain_recut({"settling": 9988.0}, {"settling": 10016.0})
check("re-cut: a source that got longer raises nothing at all",
      (_res4["recut"], _st4.requests, _st4.meta_patches), ([], [], []))

# A listing with no duration must not read as a source of length zero.
_st5, _res5 = _drain_recut({"nodur": 13645.0}, {"nodur": None})
check("re-cut: a listing that says nothing about length is not a finding",
      (_res5["recut"], _st5.requests), ([], []))



# Repairing a re-cut: `content.extent` describes the media we HOLD, and the
# walk leaves it alone (or the next walk would forget the problem), so the
# source's length rides on the row and only bytes of that length move `extent`.
from src import acquisition as _acq_mod  # noqa: E402
from src.models import RECUT_KEY as _RECUT  # noqa: E402


class _FetchCfg:
    def __init__(self, media_dir):
        self.store = type("S", (), {"media_dir": media_dir})()

    def section(self, name):
        return {"retries": 1, "backoff_s": 0, "pause_s": 0}


class _RecutFetchStore:
    def __init__(self):
        self.paths, self.extents, self.patches = [], [], []

    def set_media_path(self, cid, p): self.paths.append((cid, p))
    def upsert_content(self, c): self.extents.append(c.extent); return 1
    def set_content_metadata(self, cid, patch): self.patches.append(patch)


class _RecutSource:
    name = "fake"

    def __init__(self, out): self.out, self.verified_against, self.calls = out, None, 0

    def handles(self, uri): return True

    def fetch_media(self, item, media_dir):
        self.calls += 1
        self.verified_against = item.duration_s
        return str(self.out)


def _run_fetch(marked, *, fail=False):
    """One fetch, with the ffmpeg decode and the upload stubbed. Under test: which
    NUMBER the fetch carries, and what it writes back."""
    import tempfile
    from src.models import Content as _C
    tmp = tempfile.mkdtemp()
    out = pathlib.Path(tmp) / "new.opus"
    out.write_bytes(b"bytes")
    held = pathlib.Path(tmp) / "held.opus"
    held.write_bytes(b"old bytes")
    st, src = _RecutFetchStore(), _RecutSource(out)
    meta = {_RECUT: {"source_s": 13519.0, "missing_s": 126.0}} if marked else {}
    content = _C(id=7, type="episode", external_id="cueXXXXXXX1", uri="u://7",
                 extent=13645.0, extent_unit="seconds",
                 media_path=str(held), metadata=meta)
    seen = {}
    _real_v, _real_n = _acq_mod.verify_media, _acq_mod.normalize

    def _verify(path, expected_s, **kw):
        seen["expected"] = expected_s
        return True

    def _normalize(*a, **k):
        if fail:
            raise RuntimeError("storage refused the upload")
        return "key/7.opus"
    _acq_mod.verify_media, _acq_mod.normalize = _verify, _normalize
    try:
        err = None
        try:
            _acq_mod.fetch(st, _FetchCfg(tmp), content, [src], log=lambda m: None)
        except Exception as exc:                      # noqa: BLE001
            err = str(exc)
        return st, src, seen, err
    finally:
        _acq_mod.verify_media, _acq_mod.normalize = _real_v, _real_n


# Unmarked: the bytes already here verify, so they are kept.
_st, _src, _seen, _err = _run_fetch(marked=False)
check("re-cut: an ordinary fetch keeps media that is already here",
      (_src.calls, _seen["expected"], _err), (0, 13645.0, None))
check("re-cut: ...and writes back no extent and no marker",
      (_st.extents, _st.patches), ([], []))

# Marked: the bytes here are being REPLACED, and they verify: that is the
# problem, so verifying is not a reason to keep them.
_st, _src, _seen, _err = _run_fetch(marked=True)
check("re-cut: a marked content downloads again rather than keeping what verifies",
      _src.calls, 1)
check("re-cut: and the download is verified against the SOURCE's length, not the stale extent",
      (_seen["expected"], _src.verified_against), (13519.0, 13519.0))
check("re-cut: once new bytes land, extent follows them and the marker is dropped",
      (_st.extents, _st.patches), ([13519.0], [{_RECUT: None}]))

# A fetch that does not finish must not declare the archive healthy.
_st, _src, _seen, _err = _run_fetch(marked=True, fail=True)
check("re-cut: a fetch that fails leaves the marker standing for the next pass",
      (_st.extents, _st.patches, bool(_err)), ([], [], True))

# Cookies reach every call, not just the download: cataloguing talks to YouTube
# once per video.
from src.adapters.youtube_source import YouTubeSource as _YT  # noqa: E402

with _tf3.TemporaryDirectory() as _ctmp:
    _cook = Path(_ctmp) / "c.txt"
    _cook.write_text("# Netscape HTTP Cookie File\n.youtube.com\tTRUE\t/\t"
                     "TRUE\t9999999999\tSID\tvalue\n")
    check("cookies: a usable file is passed",
          _YT({"cookies_file": str(_cook)})._cookie_args(),
          ["--cookies", str(_cook)])

    # yt-dlp refuses the WHOLE call over a path that is not a Netscape cookie
    # file, which looks like a bot check.
    _empty = Path(_ctmp) / "empty.txt"
    _empty.touch()
    check("cookies: an empty file is not passed",
          _YT({"cookies_file": str(_empty)})._cookie_args(), [])
    check("cookies: nor is a path that does not exist",
          _YT({"cookies_file": str(Path(_ctmp) / "nope.txt")})._cookie_args(), [])

    # Readable, not merely present: a host-mounted file can be owned by another
    # uid, and the failure reads exactly like a bot check.
    _unreadable = Path(_ctmp) / "locked.txt"
    _unreadable.write_text("# Netscape HTTP Cookie File\n.youtube.com\tTRUE\t/"
                           "\tTRUE\t9999999999\tSID\tv\n")
    _unreadable.chmod(0o000)
    _got = _YT({"cookies_file": str(_unreadable)})._cookie_args()
    _unreadable.chmod(0o600)          # so the tempdir can be removed
    check("cookies: a file the process cannot read is not passed", _got, [])

    # And writable: yt-dlp saves the jar back after a request, and a read-only
    # file fails the whole call.
    _ronly = Path(_ctmp) / "readonly.txt"
    _ronly.write_text("# Netscape HTTP Cookie File\n.youtube.com\tTRUE\t/"
                      "\tTRUE\t9999999999\tSID\tv\n")
    _ronly.chmod(0o400)
    _got_ro = _YT({"cookies_file": str(_ronly)})._cookie_args()
    _ronly.chmod(0o600)
    check("cookies: a file the process cannot write is not passed either",
          _got_ro, [])

# yt-dlp SAVES THE JAR BACK after every call; after a "cookies no longer valid"
# answer it writes the jar with the session cookies stripped, so one refused
# call destroys the credential.
_JAR_IN = ("# Netscape HTTP Cookie File\n"
           ".youtube.com\tTRUE\t/\tTRUE\t9999999999\tSID\tv\n"
           ".youtube.com\tTRUE\t/\tTRUE\t9999999999\tHSID\tv\n"
           ".youtube.com\tTRUE\t/\tTRUE\t9999999999\tPREF\tv\n")
_JAR_OUT = ("# Netscape HTTP Cookie File\n"
            ".youtube.com\tTRUE\t/\tTRUE\t9999999999\tPREF\tv\n")
check("jar: a signed-in jar is recognised by its session cookies",
      sorted(_YT.session_cookies(_JAR_IN)), ["HSID", "SID"])
check("jar: preferences alone are not a session",
      _YT.session_cookies(_JAR_OUT), set())
# A commented-out row is a whole cookie line behind a `#`, so it has all six
# fields. `"# SID"` alone proves nothing: any parser would skip it.
check("jar: a commented-out cookie row is not a cookie",
      _YT.session_cookies(
          "# .youtube.com\tTRUE\t/\tTRUE\t9999999999\tSID\tv\n"), set())

with _tf3.TemporaryDirectory() as _jtmp:
    _jar = Path(_jtmp) / "jar.txt"
    _jar.write_text(_JAR_IN)
    _yt = _YT({"cookies_file": str(_jar)})
    _before = _yt._guard_jar(str(_jar))
    _jar.write_text(_JAR_OUT)                 # what yt-dlp writes back
    _yt._restore_jar(str(_jar), _before)
    check("jar: a call that strips the session is undone",
          sorted(_YT.session_cookies(_jar.read_text())), ["HSID", "SID"])

    # A REFRESHED jar must survive: it still carries the names.
    _refreshed = _JAR_IN.replace("\tv\n", "\tREFRESHED\n")
    _before2 = _yt._guard_jar(str(_jar))
    _jar.write_text(_refreshed)
    _yt._restore_jar(str(_jar), _before2)
    check("jar: a refreshed session is kept, not rolled back",
          "REFRESHED" in _jar.read_text(), True)

    # THE PRODUCTION SHAPE: the jar is a single bind-mounted FILE, writable,
    # in a root-owned DIRECTORY that refuses a sibling. A snapshot written only
    # beside the jar would fail silently in the only place it matters.
    _rodir = Path(_jtmp) / "ro"
    _rodir.mkdir()
    _rojar = _rodir / "jar.txt"
    _rojar.write_text(_JAR_IN)
    _rodir.chmod(0o500)                       # readable, executable, NOT writable
    try:
        _yt3 = _YT({"cookies_file": str(_rojar)})
        _b4 = _yt3._guard_jar(str(_rojar))
        _rojar.write_text(_JAR_OUT)           # what a refused call writes back
        _yt3._restore_jar(str(_rojar), _b4)
        _restored = sorted(_YT.session_cookies(_rojar.read_text()))
    finally:
        _rodir.chmod(0o700)                   # so the tempdir can be removed
    check("jar: the guard holds when the jar's directory refuses a sibling",
          _restored, ["HSID", "SID"])

    # Nothing to protect means nothing to do: restoring a stale signed-in
    # snapshot over a new anonymous jar would put a dead session back forever.
    _anon = Path(_jtmp) / "anon.txt"
    _anon.write_text(_JAR_IN)
    _yt2 = _YT({"cookies_file": str(_anon)})
    _yt2._guard_jar(str(_anon))               # snapshot taken while signed in
    _anon.write_text(_JAR_OUT)                # operator replaces it, anonymous
    _b3 = _yt2._guard_jar(str(_anon))         # nothing to protect now
    _anon.write_text(_JAR_OUT.replace("\tv\n", "\tNEW\n"))
    _yt2._restore_jar(str(_anon), _b3)
    check("jar: a stale snapshot does not overwrite an anonymous jar",
          "NEW" in _anon.read_text(), True)

check("cookies: none configured means none passed", _YT({})._cookie_args(), [])
check("cookies: the browser fallback still works",
      _YT({"cookies_from_browser": "chrome"})._cookie_args(),
      ["--cookies-from-browser", "chrome"])

# Added centrally, so no caller can forget: asserted on the command `_ytdlp`
# builds.
_seen = {}


def _capture_popen(cmd, *a, **kw):
    _seen["cmd"] = cmd
    raise RuntimeError("not run")


with _tf3.TemporaryDirectory() as _ctmp2:
    _c2 = Path(_ctmp2) / "c.txt"
    _c2.write_text("# Netscape HTTP Cookie File\n.youtube.com\tTRUE\t/\t"
                   "TRUE\t9999999999\tSID\tv\n")
    _yt2 = _YT({"cookies_file": str(_c2)})
    _real_popen = _sp3.Popen
    _sp3.Popen = _capture_popen
    try:
        _yt2._ytdlp(["--dump-single-json", "https://x"])
    except Exception:
        pass
    finally:
        _sp3.Popen = _real_popen
    check("cookies: every _ytdlp call carries them, so no caller can forget",
          "--cookies" in (_seen.get("cmd") or []), True)
    # YouTube's player challenge is JavaScript, and METADATA calls need the
    # solver component as much as downloads do.
    check("challenge: every _ytdlp call carries the solver component too",
          ["--remote-components", "ejs:github"] == [
              x for x in (_seen.get("cmd") or [])
              if x in ("--remote-components", "ejs:github")], True)
    # yt-dlp finds deno on PATH itself. Both shapes, because they differ: an
    # EMPTY value and a MISSING key. Neither should name a runtime.
    check("challenge: an empty runtime names none",
          "--js-runtimes" in _YT({"js_runtime": ""})._challenge_args(), False)
    check("challenge: and an absent one does not fall back to a guess",
          "--js-runtimes" in _YT({})._challenge_args(), False)
    check("challenge: a configured runtime is named",
          _YT({"js_runtime": "node:/usr/bin/node"})._challenge_args()[-2:],
          ["--js-runtimes", "node:/usr/bin/node"])

# A node measures whether it can fetch from real work: a fixed probe id can be
# readable where the corpus is refused.
from src.adapters.youtube_source import is_refusal as _is_refusal  # noqa: E402
from src.reach import Reach as _Reach  # noqa: E402

# One video being gone says nothing about this address; a bot check does.
check("reach: a bot check is about the host",
      _is_refusal("ERROR: [youtube] X: Sign in to confirm you're not a bot."),
      True)
check("reach: 429 is too",
      _is_refusal("HTTP Error 429: Too Many Requests"), True)
check("reach: an unavailable video is NOT",
      _is_refusal("ERROR: [youtube] X: This video is unavailable"), False)
check("reach: nor is a private one",
      _is_refusal("ERROR: [youtube] X: Video unavailable. This video is private"),
      False)
check("reach: nor an empty reason", _is_refusal(""), False)

# The DEFAULTS, pinned: every check below passes its own values, so none of
# them can catch a change to the module default. Demoting on one refusal
# makes a node flap.
import src.reach as _reach_mod  # noqa: E402

check("reach: the default does not demote on one refusal",
      _reach_mod.DEMOTE_AFTER > 1, True)
check("reach: and the cooldown is minutes, not seconds or hours",
      60.0 <= _reach_mod.COOLDOWN_S <= 3600.0, True)

_t = [0.0]
_r = _Reach(demote_after=3, cooldown_s=100.0, clock=lambda: _t[0])
check("reach: a source is usable before anything has failed",
      _r.usable("youtube"), True)
# A single refusal can be a rate limit on a burst.
check("reach: one refusal does not demote",
      (_r.refused("youtube", "bot check"), _r.usable("youtube")), (False, True))
check("reach: nor two", (_r.refused("youtube", "bot check"),
                         _r.usable("youtube")), (False, True))
check("reach: the third demotes, and says so once",
      (_r.refused("youtube", "bot check"), _r.usable("youtube")), (True, False))
check("reach: and it does not say so again",
      _r.refused("youtube", "bot check"), False)
check("reach: the state names the reason and the wait",
      (_r.state()["youtube"]["usable"],
       _r.state()["youtube"]["retry_in_s"],
       "bot check" in _r.state()["youtube"]["reason"]),
      (False, 100, True))

# Recovery without a restart: mounting a cookie file must be enough.
_t[0] = 99.0
check("reach: still demoted inside the cooldown", _r.usable("youtube"), False)
_t[0] = 100.0
check("reach: the cooldown lapsing lifts it", _r.usable("youtube"), True)
check("reach: and lifting it forgets the strikes, so one refusal is not three",
      (_r.refused("youtube", "again"), _r.usable("youtube")), (False, True))

# Success is as informative as failure.
_r2 = _Reach(demote_after=2, cooldown_s=100.0, clock=lambda: 0.0)
_r2.refused("youtube", "bot check")
_r2.refused("youtube", "bot check")
check("reach: demoted", _r2.usable("youtube"), False)
_r2.worked("youtube")
check("reach: a success clears the demotion outright",
      (_r2.usable("youtube"), _r2.state()), (True, {}))

# Sources are independent: being refused by one says nothing about another.
_r3 = _Reach(demote_after=1, cooldown_s=100.0, clock=lambda: 0.0)
_r3.refused("youtube", "bot check")
check("reach: one source's refusal does not demote another",
      (_r3.usable("youtube"), _r3.usable("archive")), (False, True))

# The agent's fetch path: a bot check must stop it asking for fetch work; a
# dead video must not.
from src.agent import Agent as _Agent  # noqa: E402
from promythium_engine.client import EngineError as _EngineError  # noqa: E402


class _StubEngine:
    def capabilities(self): return {"extractable": ["transcription"], "config": {}}
    def embed_texts(self, texts, kind="passage"): raise Exception("no")


class _StubSource:
    name = "youtube"

    def __init__(self, fail=None, path=None):
        self.fail, self.path, self.calls = fail, path, 0

    def handles(self, uri): return True

    def fetch_media(self, item, dest_dir):
        self.calls += 1
        if self.fail:
            raise RuntimeError(self.fail)
        return self.path


class _StubCfg:
    """Only what the Agent constructor reaches for. `sections` lets a check point
    the artifact roots somewhere temporary."""

    def __init__(self, **sections): self._s = sections

    def section(self, name): return self._s.get(name, {})


_was_names = _os.environ.pop("PROMYTHIUM_ACCESS_HEADERS", None)
try:
    try:
        _Agent(host_url="http://host", engine=_StubEngine(), cfg=_StubCfg(), log=lambda m: None,
               access_id="cid", access_secret="csec")
        _gate = None
    except ValueError as _e:
        _gate = str(_e)
    check("agent: an access token with no header names for it is refused",
          "PROMYTHIUM_ACCESS_HEADERS" in (_gate or ""), True)
    _os.environ["PROMYTHIUM_ACCESS_HEADERS"] = "X-Gate-Id, X-Gate-Secret"
    _gh = _Agent(host_url="http://host", engine=_StubEngine(), cfg=_StubCfg(), log=lambda m: None,
                 access_id="cid", access_secret="csec")._headers()
    check("agent: the token goes in the headers the deployment names, and no vendor's",
          (_gh.get("X-Gate-Id"), _gh.get("X-Gate-Secret"), [k for k in _gh if k.lower().startswith("cf-")]),
          ("cid", "csec", []))
finally:
    _os.environ.pop("PROMYTHIUM_ACCESS_HEADERS", None)
    if _was_names is not None:
        _os.environ["PROMYTHIUM_ACCESS_HEADERS"] = _was_names


def _agent_with(source, tmp):
    a = _Agent(host_url="http://host", engine=_StubEngine(), cfg=_StubCfg(),
               media_dir=str(tmp), log=lambda m: None, fetch=True)
    # Replaced AFTER construction: under test is how the agent reads a failure,
    # not which adapters `build_sources` returns.
    a._sources = [source]
    a.sent, a.failed = [], []
    a._send_media = lambda job, path: a.sent.append(path.name)
    # `_fail_fetch` exactly: a stub that overrides the method under test cannot
    # see it fail.
    a._fail_fetch = lambda job, reason: a.failed.append(reason)
    return a


# a fetch holds its lease for as long as the download runs
import src.agent as _agent_mod  # noqa: E402


class _RecBeats:
    made: list = []

    def __init__(self, agent, workspace, run_ids, lease_s):
        self.run_ids, self.lease_s, self.started, self.stopped = list(run_ids), lease_s, False, False
        _RecBeats.made.append(self)

    def start(self): self.started = True
    def stop(self): self.stopped = True


with _tf3.TemporaryDirectory() as _btmp:
    _bf = pathlib.Path(_btmp) / "got.opus"; _bf.write_bytes(b"x")
    _real_beats = _agent_mod._Heartbeats
    _agent_mod._Heartbeats = _RecBeats
    try:
        _ba = _agent_with(_StubSource(path=_bf), _btmp)
        _ba.fetch({"kind": "fetch", "workspace": "t", "run_id": 4242, "lease_s": 900,
                   "source": "youtube", "content": {"external_id": "e", "uri": "u://e", "extent": 10.0}})
    finally:
        _agent_mod._Heartbeats = _real_beats
    check("agent: a fetch holds the ingest run's lease from before the download to after the hand-back",
          [(b.run_ids, b.started, b.stopped) for b in _RecBeats.made], [([4242], True, True)])
    check("agent: ...and the bytes still went to the host", _ba.sent, ["got.opus"])


# vectors go back in parts, each naming its place
class _Vecs:
    def __init__(self, n): self._n = n
    def tolist(self): return [[0.1, 0.2] for _ in range(self._n)]


class _Embedded:
    def __init__(self, n): self.vectors, self.model, self.elapsed_s = _Vecs(n), "m", 1.5


class _EmbedEngine(_StubEngine):
    asked = []

    def embed_texts(self, texts, kind="passage", encoder=None):
        self.asked.append(encoder)
        return _Embedded(len(texts))


with _tf3.TemporaryDirectory() as _vtmp:
    _va = _Agent(host_url="http://host", engine=_EmbedEngine(), cfg=_StubCfg(),
                 media_dir=_vtmp, log=lambda m: None)
    _va.posted = []
    _va._post = lambda job, unit, body: (_va.posted.append(body), True)[1]
    _va.tuning["vectors_per_part"] = 2       # the knob is configuration
    _va._payload_unit({"workspace": "t"}, {"run_id": 9, "capability": "text_vectors",
                      "input": {"segments": [{"id": i, "text": f"s{i}"} for i in range(5)]}})
    check("agent: a vectors result is posted in parts that each say their place and carry their ids",
          [(b["result"].get("part"), b["result"].get("of"), b["result"]["segment_ids"]) for b in _va.posted],
          [(1, 3, [0, 1]), (2, 3, [2, 3]), (3, 3, [4])])
    check("agent: every vector goes out exactly once across the parts",
          sum(len(b["result"]["vectors"]) for b in _va.posted), 5)
    # The host names the space on the unit; a host that names none gets the
    # node's default.
    check("agent: a payload without an encoder asks the engine's default", _EmbedEngine.asked[-1], None)
    _va._payload_unit({"workspace": "t"}, {"run_id": 9, "capability": "section_vectors",
                      "input": {"segments": [{"id": 1, "text": "r"}],
                                "encoder": {"model": "google/embeddinggemma-300m", "dims": 512}}})
    check("agent: the payload's encoder is handed to the engine, so the node embeds into the HOST's space",
          _EmbedEngine.asked[-1], {"model": "google/embeddinggemma-300m", "dims": 512})


# a section_activities unit: items and labels to the engine, the version back
class _ActEngine(_StubEngine):
    asked = []

    def section_activities(self, items, labels, instruction=None):
        from promythium_engine.types import ItemActivities, ItemActivity, SectionActivities
        self.asked.append((list(items), list(labels), instruction))
        return SectionActivities(
            items=(ItemActivities(idx=0, ref="50", activities=(ItemActivity("news", "a clip"),)),),
            model="m", elapsed_s=0.2)


with _tf3.TemporaryDirectory() as _tgtmp:
    _tga = _Agent(host_url="http://host", engine=_ActEngine(), cfg=_StubCfg(),
                  media_dir=_tgtmp, log=lambda m: None)
    _tga.posted = []
    _tga._post = lambda job, unit, body: (_tga.posted.append(body), True)[1]
    _tga._payload_unit({"workspace": "t"}, {"run_id": 9, "capability": "section_activities", "input": {
        "items": [{"idx": 0, "text": "They watch a clip.", "ref": "50"}],
        "labels": [{"name": "news", "definition": "A current event."}],
        "instruction": None, "version": "v2"}})
    check("agent: a section_activities unit hands the engine the items and labels, and never the version",
          _ActEngine.asked[-1], ([{"idx": 0, "text": "They watch a clip.", "ref": "50"}],
                                 [{"name": "news", "definition": "A current event."}], None))
    check("agent: ...and posts the labels back with the version they were asked under",
          [(b["capability"], b["result"].get("version"), b["result"]["items"][0]["activities"]) for b in _tga.posted],
          [("section_activities", "v2", [{"activity": "news", "evidence": "a clip"}])])
    check("agent: ...and which reading each position was, so a refusal is recorded by reading",
          [b["result"].get("refs") for b in _tga.posted], [{"0": "50"}])


# Staged images leave this disk once a CONFIRMED upload has them: storage is
# the archive, every disk is scratch.
with _tf3.TemporaryDirectory() as _ktmp:
    def _staged(name):
        d = pathlib.Path(_ktmp) / name / "t" / "vid01"
        d.mkdir(parents=True, exist_ok=True)
        (d / "000001.jpg").write_bytes(b"jpg")
        return d
    _ka = _Agent(host_url="http://host", engine=_StubEngine(), cfg=_StubCfg(), media_dir=_ktmp, log=lambda m: None)
    _kept = _staged("kept"); _gone = _staged("gone")
    _ka._upload_artifacts = lambda kind, sub, dest, job=None: dest == _gone
    _ka._upload_staged({"workspace": "t"}, [("frames", "t/vid01", _gone),
                                            ("crops", "t/vid01", _kept)])
    check("agent: a confirmed upload takes the images off this disk",
          (_gone.exists(), _kept.exists()), (False, True))

# Storage unconfigured on the host is NOT a licence to delete: those images
# exist nowhere else.
with _tf3.TemporaryDirectory() as _ntmp:
    _nd = pathlib.Path(_ntmp) / "t" / "vid01"; _nd.mkdir(parents=True)
    (_nd / "000001.jpg").write_bytes(b"jpg")
    _na = _Agent(host_url="http://host", engine=_StubEngine(), cfg=_StubCfg(), media_dir=_ntmp, log=lambda m: None)
    _na._call = lambda method, path, body=None: {"urls": {}}
    _real_cw3 = _agent_mod.storage.can_write
    _agent_mod.storage.can_write = lambda: False
    try:
        _no_door = _na._upload_artifacts("frames", "t/vid01", _nd, {"workspace": "t", "units": [{"run_id": 9}]})
        _na._upload_staged({"workspace": "t"}, [("frames", "t/vid01", _nd)])
    finally:
        _agent_mod.storage.can_write = _real_cw3
    check("agent: images the host cannot store stay on this disk",
          (_no_door, _nd.exists()), (False, True))

# The crash net: swept after a DAY, not the hour recordings get, because a
# FAILED upload also leaves them and tools/repair_artifacts.py reads them.
with _tf3.TemporaryDirectory() as _stmp:
    _sroot = pathlib.Path(_stmp) / "frames"
    _old = _sroot / "t" / "old"; _old.mkdir(parents=True); (_old / "a.jpg").write_bytes(b"x")
    _new = _sroot / "t" / "new"; _new.mkdir(parents=True); (_new / "a.jpg").write_bytes(b"x")
    _held = _sroot / "t" / "held"; _held.mkdir(parents=True); (_held / "a.jpg").write_bytes(b"x")
    _day = 86_400.0
    import os as _os3
    for _d in (_old, _held):
        _os3.utime(_d, (_t3 := __import__("time").time() - 2 * _day, _t3))
    _sa = _Agent(host_url="http://host", engine=_StubEngine(),
                 cfg=_StubCfg(frames={"dir": str(_sroot)}, detect_faces={"crops_dir": str(_sroot / "nope")}),
                 media_dir=str(pathlib.Path(_stmp) / "pull"), log=lambda m: None)
    _sa._hold(_held)
    _swept = _sa.sweep()
    check("agent: the sweep reaches staged images a crash left, but not fresh or in-flight ones",
          (_swept, _old.exists(), _new.exists(), _held.exists()), (1, False, True, True))
    check("agent: staged images are kept a day, not an hour",
          (_sa.artifact_keep_s, _sa.sweep_after_s), (86_400.0, 3600.0))

# a node's images go to storage through the host's door
with _tf3.TemporaryDirectory() as _atmp:
    _ad_dir = pathlib.Path(_atmp) / "t" / "vid01"; _ad_dir.mkdir(parents=True)
    for nm in ("000001.jpg", "000002.jpg", "000003.jpg", "notes.txt"):
        (_ad_dir / nm).write_bytes(b"jpg")
    _ua = _Agent(host_url="http://host", engine=_StubEngine(), cfg=_StubCfg(), media_dir=_atmp, log=lambda m: None)
    _ua.asked, _ua.put = [], []
    _ua._call = lambda method, path, body=None: (_ua.asked.append((path, body)), {"urls": {n: f"https://put/{n}" for n in body["names"]}})[1]
    _real_uo2 = _agent_mod.urllib.request.urlopen
    class _Put:
        def read(self, *a): return b""
    _agent_mod.urllib.request.urlopen = lambda req, timeout=None: (_ua.put.append((req.full_url, req.get_method(), req.get_header("Content-type"))), _Put())[1]
    _real_cw = _agent_mod.storage.can_write
    _agent_mod.storage.can_write = lambda: False
    try:
        _ua._upload_artifacts("frames", "t/vid01", _ad_dir, {"workspace": "t", "units": [{"run_id": 77}]})
    finally:
        _agent_mod.urllib.request.urlopen = _real_uo2
        _agent_mod.storage.can_write = _real_cw
    check("agent: without a credential, frames go up through urls the host minted for the job's run, jpgs only",
          ((_ua.asked or [("(never asked)", {"names": []})])[0][0], sorted((_ua.asked or [("", {"names": []})])[0][1]["names"]),
           sorted(u for u, _m, _c in _ua.put), {m for _u, m, _c in _ua.put}, {c for _u, _m, c in _ua.put}),
          ("/api/dispatch/t/jobs/77/artifact-urls", ["000001.jpg", "000002.jpg", "000003.jpg"],
           ["https://put/000001.jpg", "https://put/000002.jpg", "https://put/000003.jpg"], {"PUT"}, {"image/jpeg"}))


# Complete linkage over the neighbour pairs only: a merge height IS the merged
# cluster's diameter, so pairs beyond the cut cannot affect it and the answer
# must be IDENTICAL to the full computation.
from src import linkage as _lk  # noqa: E402
from scipy.cluster.hierarchy import fcluster as _fcl, linkage as _sclink  # noqa: E402
from scipy.spatial.distance import pdist as _pdist  # noqa: E402


def _lk_blobs(rng, per, dim, spread):
    c = rng.normal(size=(len(per), dim))
    c /= np.linalg.norm(c, axis=1, keepdims=True)
    who = np.concatenate([np.full(m, i) for i, m in enumerate(per)])
    X = c[who] + rng.normal(scale=spread, size=(len(who), dim))
    return (X / np.linalg.norm(X, axis=1, keepdims=True)).astype(np.float32)


def _lk_part(labels):
    out = {}
    for i, x in enumerate(labels):
        out.setdefault(int(x), set()).add(i)
    return frozenset(frozenset(v) for v in out.values())


def _lk_scipy(X, t):
    return _fcl(_sclink(_pdist(X, metric="cosine"), method="complete"),
                t=t, criterion="distance")


def _lk_sparse(X, t, block=1024):
    u, v, d = _lk.neighbour_pairs(X, t, block=block)
    return _lk.complete_labels(len(X), u, v, d)


# Random configurations: a stale back-reference to an absorbed cluster loses
# counts only when a cluster is merged into twice, which hand-picked cases miss.
_lk_rng = np.random.default_rng(17)
_lk_bad = []
for _seed in range(24):
    _r = np.random.default_rng(_seed)
    _dim = int(_r.choice([8, 32, 192]))
    _per = list(_r.integers(1, 20, int(_r.integers(2, 25))))
    _sp = float(_r.uniform(0.02, 0.35)) * (192 / _dim) ** 0.5
    _t = float(_r.uniform(0.05, 0.95))
    _X = _lk_blobs(_r, _per, _dim, _sp)
    if len(_X) < 3:
        continue
    if _lk_part(_lk_scipy(_X, _t)) != _lk_part(_lk_sparse(_X, _t)):
        _lk_bad.append((_seed, len(_X), _dim, round(_t, 3)))
check("linkage: the neighbour pairs alone give scipy's complete-linkage partition",
      _lk_bad, [])

# the shapes that matter to this archive, named so a failure says which broke
_lk_cases = {
    "a few identities with many groups each": ([90, 60, 40, 30] + [1] * 60, 0.055, 0.30),
    "a loose cut, where the graph chains":    ([90, 60, 40, 30] + [1] * 60, 0.075, 0.55),
    "a long tail of near-singletons":         (list(np.ones(200, int)) + [4] * 20, 0.06, 0.35),
}
_lk_got = {}
for _name, (_per, _sp, _t) in _lk_cases.items():
    _X = _lk_blobs(np.random.default_rng(4), _per, 192, _sp)
    _lk_got[_name] = _lk_part(_lk_scipy(_X, _t)) == _lk_part(_lk_sparse(_X, _t))
check("linkage: identical on every archive-shaped case",
      _lk_got, {k: True for k in _lk_cases})

# the two ends, which no random draw reliably produces
_lk_far = np.eye(40, dtype=np.float32)                       # every pair at distance 1
_lk_same = np.repeat(np.eye(1, 16, dtype=np.float32), 40, axis=0)   # every pair at 0
check("linkage: nothing within the cut leaves every group on its own",
      len(set(_lk_sparse(_lk_far, 0.5))), 40)
check("linkage: everything within the cut collapses to one cluster",
      len(set(_lk_sparse(_lk_same, 0.5))), 1)

# the block is an allocation bound, not a parameter of the answer: the peak is
# `block * n` floats, so it must not be visible in the result
_lk_X = _lk_blobs(np.random.default_rng(9), [40, 30, 20] + [1] * 40, 64, 0.12)
check("linkage: the block size bounds the memory and does not touch the answer",
      {b: _lk_part(_lk_sparse(_lk_X, 0.4, block=b)) == _lk_part(_lk_scipy(_lk_X, 0.4))
       for b in (7, 64, 4096)}, {7: True, 64: True, 4096: True})

# a pair at EXACTLY the threshold is in: complete linkage merges at a height
# equal to the diameter, and a cut at t keeps a cluster of diameter t
_lk_edge = np.array([[1.0, 0.0], [0.5, 0.8660254]], dtype=np.float32)
check("linkage: a pair exactly at the cut is inside it",
      (len(_lk.neighbour_pairs(_lk_edge, 0.5)[0]),
       len(_lk.neighbour_pairs(_lk_edge, 0.49)[0])), (1, 0))

# the pairs themselves: within the cut, upper triangle, real distances
_lk_u, _lk_v, _lk_d = _lk.neighbour_pairs(_lk_X, 0.4, block=16)
_lk_full = 1.0 - _lk_X @ _lk_X.T
_lk_want = {(int(i), int(j)) for i in range(len(_lk_X)) for j in range(i + 1, len(_lk_X))
            if _lk_full[i, j] <= 0.4}
check("linkage: exactly the pairs within the cut, once each, with their distance",
      (set(zip(_lk_u.tolist(), _lk_v.tolist())) == _lk_want,
       bool(np.all(_lk_u < _lk_v)),
       float(np.max(np.abs(_lk_d - _lk_full[_lk_u, _lk_v]))) < 1e-6 if len(_lk_u) else True),
      (True, True, True))

# the compute holds the GIL, so the beat has to come from inside it
_lk_beats = []
_lk_u2, _lk_v2, _lk_d2 = _lk.neighbour_pairs(_lk_X, 0.4, block=16, beat=lambda: _lk_beats.append("pairs"))
_lk.complete_labels(len(_lk_X), _lk_u2, _lk_v2, _lk_d2,
                    beat=lambda: _lk_beats.append("sweep"), beat_every=32)
check("linkage: the work reports it is still going, from both halves",
      (_lk_beats.count("pairs") >= len(_lk_X) // 16, _lk_beats.count("sweep") >= 1),
      (True, True))


# an upload that fails is retried, and a job that still lacks images is failed
with _tf3.TemporaryDirectory() as _rtmp:
    _rd_dir = pathlib.Path(_rtmp) / "frames" / "t" / "vid01"
    _rd_dir.mkdir(parents=True)
    for nm in ("000001.jpg", "000002.jpg", "000003.jpg"):
        (_rd_dir / nm).write_bytes(b"jpg")
    _job896 = {"workspace": "t", "content": {"external_id": "vid01"}, "units": [{"run_id": 77, "capability": "keyframes"}]}

    def _agent896(log):
        a = _Agent(host_url="http://host", engine=_StubEngine(), cfg=_StubCfg(), media_dir=_rtmp, log=log)
        a._stop.wait = lambda s: None            # no real pauses in a test
        a._call = lambda method, path, body=None: {"urls": {n: f"https://put/{n}" for n in body["names"]}}
        return a

    _real_uo3 = _agent_mod.urllib.request.urlopen
    _real_cw3 = _agent_mod.storage.can_write
    _agent_mod.storage.can_write = lambda: False
    try:
        # one image refuses twice, then lands: the job is whole
        _tries = {}
        def _flaky(req, timeout=None):
            n = _tries[req.full_url] = _tries.get(req.full_url, 0) + 1
            if req.full_url.endswith("000002.jpg") and n <= 2:
                raise _agent_mod.urllib.error.URLError("[Errno 111] Connection refused")
            return _Put()
        _agent_mod.urllib.request.urlopen = _flaky
        _said = []
        try:
            _agent896(_said.append)._upload_via_host("frames", _rd_dir, _job896)
        except Exception as exc:              # noqa: BLE001
            _said.append(f"raised {exc}")
        check("agent: a refused PUT is retried until it lands, and the job stays whole",
              (_tries["https://put/000002.jpg"], [m for m in _said if m.startswith("  vid01 frames: uploaded")]),
              (3, ["  vid01 frames: uploaded 3 of 3 through the host"]))
        # one image never lands: the upload raises, naming the count
        def _never(req, timeout=None):
            if req.full_url.endswith("000003.jpg"):
                raise _agent_mod.urllib.error.URLError("[Errno 111] Connection refused")
            return _Put()
        _agent_mod.urllib.request.urlopen = _never
        _err = "nothing raised"
        try:
            _agent896(lambda m: None)._upload_via_host("frames", _rd_dir, _job896)
        except _agent_mod.ArtifactsNotStored as exc:
            _err = str(exc)
        check("agent: an image that never lands makes the upload raise, with the count",
              _err, "1 of 3 frames not stored")
        # the grant is retried across an outage of the host
        _agent_mod.urllib.request.urlopen = lambda req, timeout=None: _Put()
        _ga = _agent896(lambda m: None)
        _grants = []
        def _grant(method, path, body=None):
            _grants.append(path)
            if len(_grants) < 3:
                raise _agent_mod.urllib.error.HTTPError(path, 502, "Bad Gateway", {}, None)
            return {"urls": {n: f"https://put/{n}" for n in body["names"]}}
        _ga._call = _grant
        _ga._upload_via_host("frames", _rd_dir, _job896)
        check("agent: upload urls are asked again across a 502 from the host", len(_grants), 3)
        # ...but a 4xx is an answer
        _ga4 = _agent896(lambda m: None)
        _ga4._call = lambda method, path, body=None: (_ for _ in ()).throw(
            _agent_mod.urllib.error.HTTPError(path, 422, "kind", {}, None))
        _code = None
        try:
            _ga4._upload_via_host("frames", _rd_dir, _job896)
        except _agent_mod.urllib.error.HTTPError as exc:
            _code = exc.code
        check("agent: a 4xx on the grant is not retried", _code, 422)
    finally:
        _agent_mod.urllib.request.urlopen = _real_uo3
        _agent_mod.storage.can_write = _real_cw3

    # the job: images not stored -> every unit failed, nothing posted
    class _DoneEngine(_StubEngine):
        def submit(self, media, config=None, **kw): return "j1"
        def status(self, job_id): return {"status": "done", "result_path": str(pathlib.Path(_rtmp) / "j1" / "result.json")}
        def collect(self, job_id): return {"result": {}}
    _ea = _Agent(host_url="http://host", engine=_DoneEngine(), cfg=_StubCfg(), media_dir=_rtmp, log=lambda m: None)
    _ea._prepare_slots(1)
    _ea._download = lambda path, dest: dest.write_bytes(b"media")
    _ea._place_artifacts = lambda job, scratch: [("frames", "t/vid01", _rd_dir)]
    _ea._upload_staged = lambda job, staged: (_ for _ in ()).throw(_agent_mod.ArtifactsNotStored("2 of 3 frames not stored"))
    _ea.failed, _ea.posted = [], []
    _ea._fail = lambda job, unit, error: _ea.failed.append((unit["run_id"], error))
    _ea._post_results = lambda job, units, result: _ea.posted.append(result)
    _ea._extract_job({"workspace": "t", "content": {"external_id": "vid01"}, "media": {"url": "/m", "filename": "a.mp4"},
                      "units": [{"run_id": 77, "capability": "keyframes"}, {"run_id": 78, "capability": "faces"}]})
    check("agent: a job whose images did not all land is failed for every unit and posts nothing",
          (_ea.failed, _ea.posted), ([(77, "2 of 3 frames not stored"), (78, "2 of 3 frames not stored")], []))

    # a download shorter than announced is refused before the engine sees it
    class _Short:
        headers = {"Content-Length": "10"}
        def read(self, n=-1): return b""
        def __enter__(self): return self
        def __exit__(self, *a): return False
    class _ShortBody(_Short):
        def __init__(self): self.left = b"abc"
        def read(self, n=-1):
            out, self.left = self.left, b""
            return out
    _agent_mod.urllib.request.urlopen = lambda req, timeout=None: _ShortBody()
    _da = _Agent(host_url="http://host", engine=_StubEngine(), cfg=_StubCfg(), media_dir=_rtmp, log=lambda m: None)
    _dest = pathlib.Path(_rtmp) / "dl" / "x.mp4"
    _short = "nothing raised"
    try:
        _da._download("/api/dispatch/t/jobs/1/media", _dest)
    except _agent_mod.ShortDownload as exc:
        _short = str(exc)
    finally:
        _agent_mod.urllib.request.urlopen = _real_uo3
    check("agent: a download shorter than Content-Length is refused and removed",
          (_short, _dest.exists()), ("/api/dispatch/t/jobs/1/media: 3 of 10 bytes arrived", False))


# one puller more than the engine's slots, compute bounded to them
check("extra_pullers_for: one before anything is measured; network over compute, rounded up; clamped",
      (_agent_mod.extra_pullers_for([], 3), _agent_mod.extra_pullers_for([(100, 200)], 3),
       _agent_mod.extra_pullers_for([(500, 200), (700, 200)], 3), _agent_mod.extra_pullers_for([(9000, 100)], 3),
       _agent_mod.extra_pullers_for([(300, 0)], 2)),
      (1, 1, 3, 3, 2))


class _TunedCfg:
    def __init__(self, **agent): self.agent = agent
    def section(self, name): return dict(self.agent) if name == "agent" else {}


with _tf3.TemporaryDirectory() as _ptmp:
    _pa = _Agent(host_url="http://host", engine=_StubEngine(), cfg=_StubCfg(), media_dir=_ptmp, log=lambda m: None)
    _np = _pa._prepare_slots(2)
    _got = [_pa._compute.acquire(blocking=False) for _ in range(3)]
    check("agent: the compute bound admits exactly the engine's slots, however many pullers run",
          (_np, _got), (5, [True, True, False]))
    check("agent: admission is the slots plus the measured extra, and starts at one extra",
          (_pa.admitted(), [_pa._take_flight() for _ in range(4)]), (3, [True, True, True, False]))
    _pa._land(600.0, 100.0); _pa._land(600.0, 100.0)
    check("agent: a node whose network dwarfs its compute admits more, up to the cap",
          (_pa.extra_pullers(), _pa.admitted()), (3, 5))
    _pz = _Agent(host_url="http://host", engine=_StubEngine(), cfg=_StubCfg(), media_dir=_ptmp, log=lambda m: None)
    _pz._prepare_slots(2)
    _pz._land(12.0, 0.0)                     # refused before compute: says nothing
    check("agent: a job that never computed does not move the sizing (#883)",
          (_pz._phases, _pz.extra_pullers()), ([], 1))
    _fx = _Agent(host_url="http://host", engine=_StubEngine(), cfg=_TunedCfg(extra_pullers=0, upload_workers=4, vectors_per_part=7), media_dir=_ptmp, log=lambda m: None)
    _fx._prepare_slots(2)
    check("agent: a configured number wins over the measurement, and the other knobs are read too",
          (_fx.extra_pullers(), _fx.admitted(), _fx.tuning["upload_workers"], _fx.tuning["vectors_per_part"]), (0, 2, 4, 7))


# the engine's per-stage time is said, not guessed
with _tf3.TemporaryDirectory() as _ttmp:
    _said_t = []
    _ta = _Agent(host_url="http://host", engine=_StubEngine(), cfg=_StubCfg(), media_dir=_ttmp, log=_said_t.append)
    _ta._post = lambda job, unit, body: True
    _ta._post_results({"workspace": "t", "content": {"external_id": "vidX"}, "units": [{"run_id": 1, "capability": "keyframes"}]},
                      {"keyframes": {"run_id": 1, "capability": "keyframes"}, "faces": {"run_id": 2, "capability": "faces"}},
                      {_agent_mod.FIELD_OF["keyframes"]: {"files": [], "interval_s": 5, "elapsed_s": 61.2},
                       _agent_mod.FIELD_OF["faces"]: {"tracks": [], "elapsed_s": 598.7}})
    check("agent: a finished job says where the engine's time went, per capability",
          [m for m in _said_t if m.startswith("[agent] vidX:")], ["[agent] vidX: keyframes 61s · faces 599s"])


# describing: a node reads what the host's address was refused
class _ReadingSource(_StubSource):
    def __init__(self, fail=None, item=None):
        super().__init__(fail=fail)
        self.item = item

    def fetch_one(self, external_id):
        self.calls += 1
        if self.fail:
            raise RuntimeError(self.fail)
        return self.item


with _tf3.TemporaryDirectory() as _dtmp:
    from src.models import SourceItem as _SI
    _rd = _agent_with(_ReadingSource(item=_SI(external_id="x1", uri="u://x1", title="Read it",
                                              published_at="2026-09-09", duration_s=42.0)), _dtmp)
    _rd.posts = []
    _rd._call = lambda method, path, body=None: _rd.posts.append((path, body))
    _rd.describe({"kind": "describe", "workspace": "t", "external_id": "x1", "source": "youtube"})
    check("agent: a describe job posts the item it read back to the host",
          (_rd.posts[-1][0], _rd.posts[-1][1]["title"], _rd.posts[-1][1]["published_at"]),
          ("/api/dispatch/t/describe/x1", "Read it", "2026-09-09"))
    _no = _agent_with(_ReadingSource(fail="Sign in to confirm you\u2019re not a bot"), _dtmp)
    _no.posts = []
    _no._call = lambda method, path, body=None: _no.posts.append((path, body))
    _no.describe({"kind": "describe", "workspace": "t", "external_id": "x2", "source": "youtube"})
    check("agent: a refused read is reported as a failure, and counts against this node's reach",
          (_no.posts[-1][0], "read failed" in _no.posts[-1][1]["error"], _no.reach._strikes.get("youtube", 0) >= 1),
          ("/api/dispatch/t/describe/x2/fail", True, True))


# fetching is a switch, off by default
class _NamedSource(_StubSource):
    name = "youtube"


with _tf3.TemporaryDirectory() as _swtmp:
    _off = _Agent(host_url="http://host", engine=_StubEngine(), cfg=_StubCfg(),
                  media_dir=_swtmp, log=lambda m: None)
    _off._sources = [_NamedSource()]
    _on = _agent_with(_NamedSource(), _swtmp)
    check("agent: a node advertises no source unless fetching is switched on",
          (_off.fetch_enabled, _off.sources(), _on.sources()), (False, [], ["youtube"]))

    # the sweep: what a crash left behind does not stay
    _root = Path(_swtmp) / "media"; (_root / "fetch").mkdir(parents=True)
    _sw = _agent_with(_NamedSource(), str(_root)); _sw.sweep_after_s = 3600
    _now = 1_800_000_000.0
    def _mk(rel, age_s, is_dir=False):
        p = _root / rel
        if is_dir: p.mkdir(); (p / "part").write_bytes(b"x")
        else: p.write_bytes(b"x")
        _os_logs.utime(p, (_now - age_s, _now - age_s)); return p
    _old = _mk("111.mp4", 7200); _fresh = _mk("222.mp4", 60); _olddir = _mk("job-9", 7200, is_dir=True)
    _held = _mk("333.mp4", 7200); _sw._hold(_held)
    _oldfetch = _mk("fetch/abc.mp4", 7200)
    _removed = _sw.sweep(now=_now)
    check("agent: the sweep removes old leftovers, files and directories, in the media dir and under fetch/",
          (_removed, _old.exists(), _olddir.exists(), _oldfetch.exists()), (3, False, False, False))
    check("agent: the sweep spares what is fresh, what a job holds, and the fetch directory itself",
          (_fresh.exists(), _held.exists(), (_root / "fetch").is_dir()), (True, True, True))
    _sw._release(_held)
    check("agent: once released, a held file is ordinary again", (_sw.sweep(now=_now), _held.exists()), (1, False))


_JOB = {"kind": "fetch", "workspace": "w", "run_id": 1, "source": "youtube",
        "content": {"id": 1, "external_id": "v1", "title": "T",
                    "uri": "https://y/v1", "extent": 10.0}}


# What an agent ADVERTISES decides what the host may dispatch to it. `readings`
# is not EXTRACTABLE (it reads spans the host derives), so, like
# `text_vectors`, something has to add it or its units sit unclaimed.
class _AnalyzerEngine:
    def __init__(self, model): self.model = model

    def capabilities(self):
        return {"extractable": ["transcription", "analysis"],
                "config": {"analysis": {"model": self.model}}}

    def embed_texts(self, texts, kind="passage"):
        # the type the agent actually catches; a bare Exception would escape
        raise _EngineError("no embedder here")


with _tf3.TemporaryDirectory() as _ctmp:
    def _caps(model):
        a = _Agent(host_url="http://host", engine=_AnalyzerEngine(model),
                   cfg=_StubCfg(), media_dir=str(_ctmp), log=lambda m: None)
        return sorted(a.capabilities())

    # ...and `section_activities` and `content_summaries`: the same endpoint.
    check("agent: a configured analyzer advertises readings, section_activities, content_summaries AND analysis",
          _caps("gemini-3.5-flash"),
          ["analysis", "content_summaries", "readings", "section_activities", "trait_findings", "transcription"])
    # Empty model means off, and both go: they are one endpoint and one model.
    check("agent: no analyzer model advertises neither",
          _caps(""), ["transcription"])

    # An allow-list is what a node is WILLING to run, not what it CAN: turning
    # a model on must not aim an unbounded batch at a paid endpoint by itself.
    def _caps_only(model, only):
        a = _Agent(host_url="http://host", engine=_AnalyzerEngine(model),
                   cfg=_StubCfg(), media_dir=str(_ctmp), only=only,
                   log=lambda m: None)
        return sorted(a.capabilities())

    check("agent: an allow-list narrows what the node advertises",
          _caps_only("m", "readings,transcription"),
          ["readings", "transcription"])
    check("agent: a comma string and a tuple mean the same thing",
          _caps_only("m", ("readings",)), ["readings"])
    # Intersect, never extend: it may not advertise work the engine cannot do.
    check("agent: an allow-list cannot add what the engine lacks",
          _caps_only("", "readings,analysis,transcription"), ["transcription"])
    check("agent: an empty allow-list means everything the engine offers",
          _caps_only("m", ""),
          ["analysis", "content_summaries", "readings", "section_activities", "trait_findings", "transcription"])


# Readings are resumable because a reading costs money: the `reading` column
# IS the progress record, so the payload asks only for spans that have none.
from src.stages import get_payload as _get_payload  # noqa: E402


class _SectionStore:
    """Only what the readings payload reaches for: every span has a division, and
    a reading row only where `readings` names one."""

    def __init__(self, readings, material=None):
        self.divisions = [
            {"id": 100 + i, "idx": i, "locator_type": "seconds", "start_pos": i * 10.0,
             "end_pos": i * 10.0 + 10.0, "title": None, "origin": "derived", "inputs": "x"}
            for i, r in enumerate(readings)]
        self.readings = [
            {"id": 200 + i, "locator_type": "seconds", "start_pos": i * 10.0,
             "end_pos": i * 10.0 + 10.0, "reading": r, "basis": None, "model": "m",
             "material": (material or {}).get(i)}
            for i, r in enumerate(readings) if r is not None]

    def divisions_for(self, content_id): return list(self.divisions)
    def readings_for(self, content_id): return list(self.readings)
    def words_for(self, content_id): return [(1.0, 1.5, "hello")]
    def observations_for(self, content_id, modality=None, with_embedding=False):
        return []
    def entity_spans(self, content_id, role=None, settled_only=False): return []
    def entity_names(self): return {}
    def observed_entities(self, content_id, modality="face", role="present"):
        return []


class _Content:
    id, title, extent, extent_unit, external_id = 1, "T", 100.0, "seconds", "vid"


class _RCfg:
    def __init__(self, **readings): self._r = readings
    def section(self, name): return self._r if name == "readings" else {}


_pay = _get_payload("readings")
_p_all = _pay(_SectionStore([None, None, None]), _RCfg(), _Content())
check("readings: a first pass asks for every span",
      [s["idx"] for s in _p_all["spans"]], [0, 1, 2])
check("readings: every span carries the digest of its material as `ref`, opaque to the engine",
      all(isinstance(s["ref"], str) and len(s["ref"]) == 32 for s in _p_all["spans"]), True)
_p_some = _pay(_SectionStore(["already read", None, "  "]), _RCfg(), _Content())
check("readings: a re-run asks only for spans with no reading of the identical span",
      [s["idx"] for s in _p_some["spans"]], [1, 2])
# Nothing left to read is not work: an empty payload is what dispatch skips on.
check("readings: a fully read content hands over nothing",
      _pay(_SectionStore(["a", "b"]), _RCfg(), _Content()), {})
# A reading written from material that has since CHANGED is known exactly and
# bought again only when the operator says so.
_cur = _p_all["spans"][0]["ref"]
_stale_store = _SectionStore(["a", "b"], material={0: _cur, 1: "0" * 32})
check("readings: a reading whose material digest still matches is current; one that differs is stale but NOT re-bought by default",
      _pay(_stale_store, _RCfg(), _Content()), {})
check("readings: refresh_changed asks again for exactly the stale span",
      [s["idx"] for s in _pay(_stale_store, _RCfg(refresh_changed=True), _Content())["spans"]], [1])
check("readings: a reading with no recorded material (migrated) is treated as current",
      _pay(_SectionStore(["a", "b"]), _RCfg(refresh_changed=True), _Content()), {})


# A pass that read NOTHING is not `done`: `_satisfied_for` is `bool(latest)`,
# so a run with zero readings would satisfy the request forever.
from src.stages import get_persist as _get_persist  # noqa: E402
from promythium_engine.types import Readings as _Readings, SpanReading as _SpanReading  # noqa: E402
from promythium_engine.types import as_jsonable as _as_json  # noqa: E402


class _WriteStore(_SectionStore):
    def __init__(self, readings):
        super().__init__(readings)
        self.written = []

    def observations_for(self, content_id, modality=None, with_embedding=False):
        return []
    def entity_names(self): return {}
    def add_readings(self, content_id, rows, run_id):
        self.written.extend(rows); return len(rows)


_persist = _get_persist("readings")


def _run(items, failed):
    st = _WriteStore([None, None])
    body = _as_json(_Readings(items=tuple(items), model="m", elapsed_s=0.0,
                              failed=tuple(failed)))
    try:
        _persist(st, None, _Content(), 1, body, log=lambda m: None)
        return "done", st
    except RuntimeError as e:
        return str(e), st


_ok = _SpanReading(idx=0, start=0.0, end=10.0, text="something happened",
                   model="m", used=("segments",), ref="d" * 32)
_state, _st = _run([], [(0, "403 PERMISSION_DENIED"), (1, "403")])
check("readings: a pass that read NOTHING fails the run",
      ("read none of 2" in _state, len(_st.written)), (True, 0))
# A PARTIAL pass still succeeds: what was read is kept, and the rest resumes by
# construction.
_state2, _st2 = _run([_ok], [(1, "503")])
check("readings: a partial pass still succeeds and keeps what it read",
      (_state2, len(_st2.written)), ("done", 1))
check("readings: what lands is the SPAN, the text, a basis and the echoed material digest (#789)",
      (_st2.written[0]["start_pos"], _st2.written[0]["end_pos"], _st2.written[0]["reading"],
       _st2.written[0]["basis"]["used"], _st2.written[0]["material"]),
      (0.0, 10.0, "something happened", ["segments"], "d" * 32))


# The staleness probe is not on the request path: make the probe slow and
# require that a search does not wait for it.
import numpy as _np2  # noqa: E402
import threading as _thr3  # noqa: E402
import time as _t3  # noqa: E402
from src import semantic as _sem3  # noqa: E402


class _SlowProbeStore:
    def __init__(self, n=6, dim=4, probe_delay=0.6):
        self.n, self.dim, self.probe_delay = n, dim, probe_delay
        self.probes = 0
        self._guard = _thr3.Lock()

    def segment_vector_models(self, modality="text"):
        return [("m", self.n)]

    def segment_vector_watermark(self, modality="text", model=None):
        with self._guard:
            self.probes += 1
        _t3.sleep(self.probe_delay)
        return self.n - 1

    def iter_segment_vectors(self, modality="text", model=None, filters=None,
                             after=None):
        for i in range(self.n):
            if after is not None and i <= after:
                continue
            v = _np2.zeros(self.dim, dtype=_np2.float32); v[i % self.dim] = 1.0
            yield i, v


_ps = _SlowProbeStore()
_vc = _sem3.VectorCache(_ps, ttl_s=0.0, refresh_after_s=0.0)
_vc.warm("m")                       # the warmer pays for the first build
_probes_after_warm = _ps.probes
_t0 = _t3.perf_counter()
_ids, _mat = _vc.matrix("m")
_served = _t3.perf_counter() - _t0
check("a search does not wait for the staleness probe",
      (_served < 0.25, len(_ids)), (True, 6))
# It still HAPPENS, behind the request.
for _ in range(40):
    if _ps.probes > _probes_after_warm:
        break
    _t3.sleep(0.05)
check("but the probe still runs, behind the request",
      _ps.probes > _probes_after_warm, True)


# The inputs are read AFTER the claim is held: built first, a payload can list
# as unread what the predecessor is still writing. Ordering is what is checked.
import unittest.mock as _mock  # noqa: E402
from src import dispatch as _dispatch  # noqa: E402


class _OrderStore:
    def workspace_metadata(self):
        # no holds recorded: every stage is offered
        return {}

    def __init__(self, log):
        self.log = log

    def get_content(self, cid):
        class _C:
            id, title, extent, extent_unit = cid, "T", 10.0, "seconds"
        return _C()

    def last_inputs(self, stage, cid): return None
    def record_inputs(self, run_id, d): pass


def _order_probe():
    seen = []

    def fake_payload(cap):
        def build(store, cfg, content):
            seen.append("read-inputs")
            return {"segments": [{"id": 1, "text": "x"}]}
        return build

    class _Q:
        def __init__(self, store): pass
        def claim(self, stage, cid, lease, request_id=None):
            seen.append("claim")
            return 7
        def finish(self, run_id, status="done", error=None):
            seen.append(f"finish:{status}")
            return True
    return seen, fake_payload, _Q


_seen, _fp, _Q = _order_probe()
_dispatch.state.setdefault("cfg", None)
with _mock.patch.object(_dispatch, "get_payload", _fp), \
     _mock.patch.object(_dispatch, "StoreQueue", _Q), \
     _mock.patch.object(_dispatch, "_build_job", lambda *a, **k: {"ok": True}), \
     _mock.patch.object(_dispatch, "Scheduler", lambda *a, **k: None), \
     _mock.patch.object(_dispatch, "_lease_s", lambda: 900.0):
    class _Seed:
        input, capability, stage, content_id = "transcript", "readings", "readings", 1
        request_id, params = None, {}
    class _WS:
        store, cache = _OrderStore(_seen), {}
    _dispatch._try_claim(_WS(), _Seed(), {}, {"readings"})

check("dispatch: the claim is taken BEFORE the inputs are read",
      _seen[:2], ["claim", "read-inputs"])


# A hit cues a MOMENT, not a chapter: the moment comes from the transcript,
# ranked against the same query.
import numpy as _np2  # noqa: E402
from src import semantic as _sem  # noqa: E402


class _Vectors:
    def __init__(self, ids, mat): self._ids, self._mat = ids, mat
    def matrix(self, model): return self._ids, self._mat


class _RangeStore:
    def __init__(self, rows): self.rows = rows
    def segments_in_range(self, cid, s, e):
        return [r for r in self.rows if r["start_pos"] >= s and r["start_pos"] < e]


# three segments in the section; the query points at the second
_mat = _np2.array([[1.0, 0.0], [0.0, 1.0], [0.7, 0.7]], dtype=_np2.float32)
_vec = _Vectors([11, 22, 33], _mat)
_rows = [{"observation_id": 11, "start_pos": 100.0, "text": "first"},
         {"observation_id": 22, "start_pos": 260.0, "text": "the raccoon bit"},
         {"observation_id": 33, "start_pos": 400.0, "text": "third"}]
_sec = {"content_id": 1, "start_pos": 90.0, "end_pos": 600.0}
_spot = _sem.locate_in_section(_RangeStore(_rows), _vec, _sec,
                               _np2.array([0.0, 1.0], dtype=_np2.float32), "m")
check("a section hit locates the moment inside it, not its start",
      (_spot["seconds"], _spot["text"]), (260.0, "the raccoon bit"))
# Segments outside the section must not be candidates.
_far = _RangeStore(_rows + [{"observation_id": 44, "start_pos": 9000.0, "text": "elsewhere"}])
_spot2 = _sem.locate_in_section(_far, _Vectors([11, 22, 33, 44],
                                _np2.vstack([_mat, [[0.0, 1.0]]]).astype(_np2.float32)),
                                _sec, _np2.array([0.0, 1.0], dtype=_np2.float32), "m")
check("and never outside it", _spot2["seconds"], 260.0)
# A section whose segments carry no vectors is still findable by its reading.
check("a section with no vectors to rank still returns the section",
      _sem.locate_in_section(_RangeStore([]), _vec, _sec,
                             _np2.array([0.0, 1.0], dtype=_np2.float32), "m"),
      None)
# The cache grows by append and shares this id index, so a reader can hold
# three rows and an index that knows a fourth: not scored, and no raise.
_racy = _Vectors([11, 22, 33], _mat)              # three ids and rows; the index knows a fourth
_racy._index = _ahead_index = {11: 0, 22: 1, 33: 2, 44: 3}
_ahead = _RangeStore(_rows + [{"observation_id": 44, "start_pos": 500.0, "text": "just landed"}])
try:
    _spot3 = _sem.locate_in_section(_ahead, _racy, _sec,
                                    _np2.array([0.0, 1.0], dtype=_np2.float32), "m")["seconds"]
except IndexError as exc:
    _spot3 = f"raised {exc}"
check("a row the index knows but the view does not have is skipped, not an IndexError",
      _spot3, 260.0)
check("and an index that is AHEAD of the view is used as it is, not rebuilt",
      _racy._index is _ahead_index, True)


# Face observations arrive one per detection; merged per name before they
# cross the wire.
from src.stages.readings import merge_runs as _merge  # noqa: E402

check("readings: consecutive sightings of one person become one run",
      _merge([(0, 2, "Elias"), (2, 4, "Elias"), (4, 6, "Elias")]),
      [(0.0, 6.0, "Elias")])
# A real gap is a real gap: two appearances are not one long one.
check("readings: a gap past the tolerance stays two runs",
      _merge([(0, 2, "Elias"), (50, 52, "Elias")]),
      [(0.0, 2.0, "Elias"), (50.0, 52.0, "Elias")])
check("readings: two people overlapping stay two runs",
      _merge([(0, 6, "Elias"), (1, 3, "Hana")]),
      [(0.0, 6.0, "Elias"), (1.0, 3.0, "Hana")])
# An unnamed cluster is not a fact about the world.
check("readings: an unnamed sighting is dropped",
      _merge([(0, 2, ""), (0, 2, None), (3, 4, "Dan")]), [(3.0, 4.0, "Dan")])

with _tf3.TemporaryDirectory() as _atmp:
    # A bot check: about this address, so the node stops advertising the source.
    _bot = _StubSource(fail="ERROR: [youtube] v1: Sign in to confirm you're not a bot")
    _a = _agent_with(_bot, _atmp)
    check("agent: a source is advertised before anything fails",
          _a.sources(), ["youtube"])
    for _ in range(_reach_mod.DEMOTE_AFTER):
        _a.fetch(dict(_JOB))
    check("agent: repeated refusals stop it asking for fetch work",
          _a.sources(), [])
    check("agent: and every attempt was reported to the host",
          len(_a.failed), _reach_mod.DEMOTE_AFTER)

    # A dead video: about the content, so the node keeps fetching.
    _gone = _StubSource(fail="ERROR: [youtube] v1: This video is unavailable")
    _b = _agent_with(_gone, _atmp)
    for _ in range(_reach_mod.DEMOTE_AFTER + 2):
        _b.fetch(dict(_JOB))
    check("agent: a dead video does not stop it fetching", _b.sources(),
          ["youtube"])

    # The happy path, and success clearing an earlier strike.
    _f = Path(_atmp) / "v1.opus"
    _f.write_bytes(b"bytes")
    _ok = _StubSource(path=_f)
    _c = _agent_with(_ok, _atmp)
    _c.reach.refused("youtube", "Sign in to confirm you're not a bot")
    _c.fetch(dict(_JOB))
    check("agent: a fetch that works sends the bytes to the HOST",
          _c.sent, ["v1.opus"])
    check("agent: ...and clears what was counted against the source",
          _c.reach.state(), {})
    check("agent: the file does not stay on the node",
          _f.exists(), False)

    # An adapter this node does not have is a failure, not a crash.
    _d = _agent_with(_StubSource(), _atmp)
    _d.fetch({**_JOB, "source": "archive"})
    check("agent: a job for a source this node lacks is reported, not raised",
          len(_d.failed) == 1 and "archive" in _d.failed[0], True)

# The agent keeps the engine as busy as its declared `concurrency` allows.
import threading as _th3  # noqa: E402
from promythium_engine.client import EngineError as _EngErr  # noqa: E402


class _SlotEngine:
    def __init__(self, says):
        self.says = says

    def capabilities(self):
        out = {"extractable": ["transcription"], "config": {}}
        if self.says is not _MISSING:
            out["concurrency"] = self.says
        return out

    def embed_texts(self, texts, kind="passage"):
        raise _EngErr("this engine embeds nothing")


_MISSING = object()


def _slot_agent(says, tmp, poll_s=10.0):
    a = _Agent(host_url="http://host", engine=_SlotEngine(says), cfg=_StubCfg(),
               media_dir=str(tmp), poll_s=poll_s, log=lambda m: None)
    a._sources = []
    return a


with _tf3.TemporaryDirectory() as _stmp:
    check("agent: the slot count comes from the engine",
          _slot_agent(3, _stmp).slots(), 3)
    # Every wrong answer floors at one: an engine that says nothing, nonsense
    # or zero must leave an agent that works.
    check("agent: a missing, absurd or zero concurrency is one slot",
          [_slot_agent(s, _stmp).slots()
           for s in (_MISSING, None, "two", 0, -4)],
          [1, 1, 1, 1, 1])

    # THE BEHAVIOUR, not the number: a barrier cannot fill unless two threads
    # are inside `work` together, so it tells concurrency from a fast loop.
    _held, _handed, _lock3 = [], [], _th3.Lock()
    _gate = _th3.Barrier(2, timeout=4)
    _busy = _slot_agent(2, _stmp, poll_s=0.01)

    def _claim(method, path, payload=None, retries=3):
        if path != "/api/dispatch/claim":
            return None
        with _lock3:
            if len(_handed) >= 2:
                return None                     # 204: nothing left to hand out
            _handed.append(len(_handed) + 1)
            return {"workspace": "w", "run_id": _handed[-1], "units": [],
                    "lease_s": 900}

    def _hold(job):
        try:
            _gate.wait()
            with _lock3:
                _held.append(job["run_id"])
        except _th3.BrokenBarrierError:
            pass                                # one slot only: nothing joined
        _busy.stop()

    _busy._call = _claim
    _busy.work = _hold
    _busy.run_forever()
    check("agent: two slots hold two jobs at the same time",
          sorted(_held), [1, 2])

# One definition of whether the bytes are here, shared by dispatch and the
# scheduler: a key it can sign for, or a path that EXISTS.
from src.models import media_here as _media_here  # noqa: E402


class _C:
    def __init__(self, path=None, key=None):
        self.media_path, self.media_key = path, key


with _tf3.TemporaryDirectory() as _mtmp:
    _real = Path(_mtmp) / "here.flac"
    _real.write_bytes(b"bytes")
    _gone = str(Path(_mtmp) / "gone.flac")

    check("media_here: a path that exists counts",
          _media_here(_C(path=str(_real))), True)
    # A path is where one node happened to hold the bytes; a moved database
    # carries it as if it were a fact.
    check("media_here: a path that does NOT exist does not count",
          _media_here(_C(path=_gone)), False)
    check("media_here: a key counts, but only where this process can sign",
          (_media_here(_C(key="audio/w/x.flac"), can_sign=True),
           _media_here(_C(key="audio/w/x.flac"), can_sign=False)),
          (True, False))
    # a stale path from another machine, plus a key
    check("media_here: a stale path is rescued by a key it can sign for",
          _media_here(_C(path=_gone, key="audio/w/x.flac"), can_sign=True), True)
    # ...and without one, it is honestly absent rather than assumed present.
    check("media_here: a stale path with no key is absent, not present",
          _media_here(_C(path=_gone, key=None), can_sign=True), False)
    check("media_here: nothing at all is absent",
          (_media_here(_C()), _media_here(None)), (False, False))

# The scheduler cannot import storage (it must stay cheap enough for a request
# handler), so signing is INJECTED, defaulting to the safe "cannot sign".
check("scheduler: signing is injected, and defaults to cannot",
      Scheduler(_FakeStore([]))._can_sign(), False)
check("scheduler: and a caller that can sign says so",
      Scheduler(_FakeStore([]), can_sign=lambda: True)._can_sign(), True)

# The vector matrix is warmed off the request path, and only in the space the
# QUERY encoder uses: `semantic.search` refuses a mismatch anyway.
from src import workers as _W  # noqa: E402


class _VecCache:
    def __init__(self, models, nbytes=1234):
        self._models, self._built, self._nbytes = models, [], nbytes

    def models(self, modality="text"): return self._models

    # `warm`, not `matrix`: the warmer IS the background thread, so it must do
    # the build itself rather than spawn a second thread
    def warm(self, model):
        self._built.append(model)
        return self.footprint()

    def matrix(self, model): self._built.append(model); return [], None
    def footprint(self): return bool(self._built), self._nbytes


class _WS:
    def __init__(self, cache, store=None):
        self.vectors, self.store, self.slug = cache, store, "w"


_wanted = "all-MiniLM-L6-v2"
_orig_status = _W.__dict__.get("_status_probe")


def _warm_with(models, want=_wanted, matching=True):
    from src import semantic
    real = semantic.encoder_status
    semantic.encoder_status = lambda *a, **k: {"want": want,
                                               "matching": matching,
                                               "total": 1, "other": []}
    real_cfg = _W.workspace_cfg
    _W.workspace_cfg = lambda ws: None
    cache = _VecCache(models)
    try:
        return cache, _W._warm_vectors(_WS(cache))
    finally:
        semantic.encoder_status = real
        _W.workspace_cfg = real_cfg


_c, _r = _warm_with([(_wanted, 1000)])
check("warm: the matrix a query would load is built",
      (_c._built, _r["resident"]), ([_wanted], True))
check("warm: and the log gets a footprint, not the array",
      (_r["bytes"], "model" in _r), (1234, True))

# Nothing stored in the query's space: building it is memory spent on an
# answer `search` refuses anyway.
_c2, _r2 = _warm_with([("some-other-encoder", 1000)], matching=False)
check("warm: a space no query encodes into is NOT built",
      (_c2._built, _r2["resident"]), ([], False))
check("warm: ...and it says why", "space" in _r2["reason"], True)

# A workspace with no vector cache must not crash the warmer's pass.
check("warm: a workspace with no vector cache is skipped, not raised",
      _W._warm_vectors(_WS(None))["resident"], False)


# The review queues are expensive to recompute: hourly.
class _AnyStore:
    def __getattr__(self, name):
        return lambda *a, **k: None


class _PlanSelf:
    cfg = None


_plan_rows = _W.RollupWarmer._plan(_PlanSelf(), _WS(None, _AnyStore()))
# The text matrix is warmed FIRST: `similar` answers 503 without it. Asserted on
# the plan the warmer actually iterates.
check("warm: the text-vector matrix is the first entry of the plan, ahead of every rollup",
      _plan_rows[0][0], "vectors:text")

# The warmer fills the cache the ROUTE reads with the page the route would
# compute. Asserted by CALLING the warmer's own lambdas, so a second call site
# added later is caught.
from src import management as _mgmt  # noqa: E402

_produced = []
_real_rq = _mgmt.review_queue
# patched on the MODULE: `workers._plan` imports management inside the
# function, so the attribute is resolved at call time
_mgmt.review_queue = lambda store, cfg, modality: _produced.append(modality) or []
try:
    _rows2 = _W.RollupWarmer._plan(_PlanSelf(), _WS(None, _AnyStore()))
    for _key, _fn, _every in _rows2:
        if _key.startswith("review:") and ":people" not in _key:
            # caught, not propagated: a lambda that bypasses the producer dies
            # on the stub store, and the check below says so instead of the
            # file ending on a traceback
            try:
                _fn()
            except Exception:            # noqa: BLE001
                pass
finally:
    _mgmt.review_queue = _real_rq
check("warm: the review queues come from the route's own producer, for both modalities",
      sorted(_produced), ["face", "voice"])
check("warm: the review queues are recomputed hourly, not every fifteen minutes",
      (sorted({every for key, _, every in _plan_rows if key.startswith("review:")}),
       _W.REVIEW_WARM_S),
      ([3600.0], 3600.0))
check("warm: ...and the fan-facing rollups kept their cadence",
      sorted({every for key, _, every in _plan_rows
              if key in ("corpus_stats", "inventory", "people")}), [300.0])

# The first `similar` search after a restart must not pay the readings matrix
# and the encoder loads inside the request.
class _ReadCache:
    def __init__(self):
        self.built = []

    def matrix(self, model):
        self.built.append(model)
        return [1, 2, 3], None

    def footprint(self):
        return True, 4608


class _RWS:
    def __init__(self, cache):
        self.readings, self.slug = cache, "w"


class _Encoders:
    def __init__(self):
        self.calls = []

    def embed_texts(self, texts, kind="passage", encoder=None):
        self.calls.append(("text", encoder))
        return type("V", (), {"vectors": [[0.0]]})()

    def encode_visual_texts(self, texts):
        self.calls.append(("visual", None))
        return [[0.0]]


_real_cfg_fn = _W.workspace_cfg
_W.workspace_cfg = lambda ws: type("C", (), {"section": lambda self, n: {"model": "mini"}})()
try:
    _rcache = _ReadCache()
    _rw = _W._warm_readings(_RWS(_rcache))
finally:
    _W.workspace_cfg = _real_cfg_fn
check("warm: the readings matrix is built in the encoder's space",
      (_rcache.built, _rw), (["mini"], {"resident": True, "bytes": 4608, "readings": 3}))
_enc = _Encoders()
_real_qe = _W.query_engine
_W.query_engine = lambda: _enc
_W.workspace_cfg = lambda ws: _FakeCfg("mini")
try:
    _ew = _W._warm_encoders(_RWS(None))
finally:
    _W.query_engine = _real_qe
    _W.workspace_cfg = _real_cfg_fn
check("warm: both query encoders are loaded by encoding one word, the text one by its name",
      (_enc.calls, _ew["encoders"]),
      ([("text", {"model": "mini"}), ("visual", None)], ["embed_texts", "encode_visual_texts"]))
check("warm: no query engine outside a service is not an error",
      _W._warm_encoders(_RWS(None))["resident"] if _W.query_engine() is None else False, False)
check("warm: the readings and encoder warms belong to the matrices group",
      (_W.RollupWarmer.group_of("vectors:readings"), _W.RollupWarmer.group_of("vectors:encoders")),
      ("matrices", "matrices"))

# The keyframe warmer's probe is the watermark, not a COUNT; a store that only
# has the watermark is how the check knows which one ran.
class _MarkOnlyStore:
    def observation_vector_watermark(self, modality):
        return 0


class _KWS:
    def __init__(self):
        self.keyframes, self.store, self.slug = object(), _MarkOnlyStore(), "w"


try:
    _kr = _W._warm_frames(_KWS())["reason"]
except AttributeError as exc:
    _kr = f"raised {exc}"
check("warm: an empty keyframe space is detected by the watermark, not the COUNT",
      _kr, "no keyframe vectors")

# The section layer must never say "chapter": a medium is a registration, not
# an `if`.
from src import structure as _structure  # noqa: E402


class _MarkStore:
    def __init__(self, rows): self._rows = rows
    def chapters_for(self, content_id): return self._rows


class _Work:
    def __init__(self, extent): self.id, self.extent = 1, extent


_ms = _MarkStore([{"start_pos": 30.0, "title": "Two"},
                  {"start_pos": 0.0, "title": "One"},
                  {"start_pos": 30.0, "title": "Two again"},
                  {"start_pos": 9999.0, "title": "Past the end"},
                  {"start_pos": None, "title": "No position"}])
_got = _structure.marks(_ms, _Work(100.0), "seconds")
check("structure: marks are ordered and de-duplicated",
      [(m.pos, m.title) for m in _got], [(0.0, "One"), (30.0, "Two")])
# A mark past the extent or a duplicate is dropped by the interface, not by
# each source.
check("structure: a mark outside the work is dropped",
      all(m.pos < 100.0 for m in _got), True)
check("structure: the first title wins on a repeated position",
      _got[1].title, "Two again" if False else "Two")
# An unregistered medium is NOT an error: the publisher declared no structure.
try:
    _unreg = _structure.marks(_ms, _Work(100.0), "panel")
except Exception as _e:                      # noqa: BLE001
    _unreg = f"raised {type(_e).__name__}"
check("structure: an unregistered medium yields no marks, and does not raise",
      _unreg, ())
check("structure: seconds is registered, and it is the only one so far",
      sorted(_structure.SOURCES), ["seconds"])
# Registration is the extension point: adding a medium needs no edit inside
# `marks`.
_structure.register("char_offset", lambda st, c: [_structure.Mark(5.0, "Ch 1")])
check("structure: registering a medium is enough to reach it",
      [(m.pos, m.title) for m in _structure.marks(_ms, _Work(100.0), "char_offset")],
      [(5.0, "Ch 1")])
del _structure.SOURCES["char_offset"]
check("structure: origin defaults to the source, not the pipeline",
      _structure.Mark(1.0).origin, "source")


# sections: where a cut may land, and when one happens at all
from src.stages import sections as _sec  # noqa: E402


def _seg(a, b, t): return {"start_pos": a, "end_pos": b, "text": t}


# Cutting at an ASR segment start splits a sentence; only a FINISHED sentence
# is a safe cut. A 0.6s pause is ordinary breathing.
_segs = [_seg(0, 3, "Hello there."), _seg(3, 6, "I was saying"),
         _seg(6, 9, "that it works."), _seg(9, 12, "And then")]
check("sections: a sentence end is a boundary, a fragment start is not",
      list(_sec.sentence_edges(_segs)), [3.0, 9.0])
check("sections: no sentence ends means no boundaries, not a crash",
      list(_sec.sentence_edges([_seg(0, 3, "and then"), _seg(3, 6, "also")])), [])

_edges = np.array([10.0, 100.0])
check("sections: a cut snaps to a nearby sentence end", _sec._snap(12.0, _edges), 10.0)
check("sections: and is left alone when none is close enough",
      _sec._snap(60.0, _edges, limit=5.0), 60.0)
check("sections: snapping an empty edge list returns the cut unchanged",
      _sec._snap(42.0, np.array([])), 42.0)

# No size target: a span under the ceiling is ONE section however long it runs.
check("sections: a span under the ceiling is never divided",
      _sec.cut_points(0.0, _sec.MAX_SPAN_S - 1, [], np.array([])), [])
# Over the ceiling with no vectors it still divides, on a sentence end when one
# is in reach.
_over = _sec.cut_points(0.0, 1200.0, [], np.array([620.0]))
check("sections: over the ceiling it divides even with no vectors", _over, [620.0])
check("sections: no piece is left over the ceiling",
      all(b - a <= _sec.MAX_SPAN_S
          for a, b in zip([0.0, *_over], [*_over, 1200.0])), True)
# No piece under MIN_PIECE_S: the seam here sits 40s in, closer to the edge
# than the minimum, so a version ignoring it leaves a 40-second sliver.
_near = [(float(t), float(t) + 10.0,
          np.array([1.0, 0.0] if t < 70 else [0.0, 1.0], dtype=np.float32))
         for t in range(0, 1400, 10)]
_slivers = _sec.cut_points(0.0, 1400.0, _near, np.array([]))
check("sections: a seam too close to the edge is refused, not cut at",
      all(b - a >= _sec.MIN_PIECE_S
          for a, b in zip([0.0, *_slivers], [*_slivers, 1400.0])), True)
check("sections: and the span is still brought under the ceiling",
      all(b - a <= _sec.MAX_SPAN_S
          for a, b in zip([0.0, *_slivers], [*_slivers, 1400.0])), True)
# A seam is chosen over an even division: uniform cuts are the last resort.
_v = [(float(t), float(t) + 30.0,
       np.array([1.0, 0.0] if t < 1000 else [0.0, 1.0], dtype=np.float32))
      for t in range(0, 1800, 30)]
_seam = _sec.cut_points(0.0, 1800.0, _v, np.array([]))
check("sections: a real topic edge is cut at, not near the midpoint",
      any(abs(c - 1020.0) < 60.0 for c in _seam), True)
# Scored by DEPTH, not raw similarity: a flat stretch has no seam, so the
# midpoint is used.
_flat = [(float(t), float(t) + 30.0, np.array([1.0, 0.0], dtype=np.float32))
         for t in range(0, 1800, 30)]
_fcuts = _sec.cut_points(0.0, 1800.0, _flat, np.array([]))
check("sections: a flat stretch yields no seam, so it divides evenly",
      [round(c) for c in _fcuts], [900])


# The stage: same inputs, no rewrite; different inputs, a rewrite; the
# readings are never in its hands.
class _DivStore:
    def __init__(self, prior_inputs=None):
        self.replaced, self.prior_inputs = [], prior_inputs
        self.readings_touched = False
    def segments_in_range(self, cid, a, b):
        return [{"locator_type": "seconds", "start_pos": 0.0, "end_pos": 30.0, "text": "hello there."},
                {"locator_type": "seconds", "start_pos": 30.0, "end_pos": 100.0, "text": "and then."}]
    def segment_vectors_for(self, cid): return []
    def chapters_for(self, cid): return []
    def divisions_for(self, cid):
        if self.prior_inputs is None: return []
        return [{"id": 1, "idx": 0, "locator_type": "seconds", "start_pos": 0.0,
                 "end_pos": 100.0, "title": None, "origin": "derived", "inputs": self.prior_inputs}]
    def readings_for(self, cid): return []
    def replace_divisions(self, cid, rows, run_id): self.replaced.append(list(rows)); return len(rows)
    def add_readings(self, *a, **k): self.readings_touched = True


class _DivCfg:
    def section(self, name): return {"model": "intfloat/e5-large-v2"} if name == "embed" else {}


class _DivContent:
    id, extent, extent_unit, external_id = 7, 100.0, "seconds", "vid"


_ds = _DivStore()
_sec.run(StageContext(store=_ds, cfg=_DivCfg(), content=_DivContent(), run_id=1, log=lambda *_: None))
_first = _ds.replaced[0]
check("sections stage: a first pass divides the content and stamps the inputs digest on every row",
      (len(_ds.replaced), len(_first) >= 1, len({r["inputs"] for r in _first})), (1, True, 1))
_same = _DivStore(prior_inputs=_first[0]["inputs"])
_sec.run(StageContext(store=_same, cfg=_DivCfg(), content=_DivContent(), run_id=2, log=lambda *_: None))
check("sections stage: identical inputs -> no rewrite", _same.replaced, [])
_diff = _DivStore(prior_inputs="not-these-inputs")
_sec.run(StageContext(store=_diff, cfg=_DivCfg(), content=_DivContent(), run_id=3, log=lambda *_: None))
check("sections stage: different inputs -> the division is rewritten", len(_diff.replaced), 1)
check("sections stage: the readings are never written or cleared by the sections stage",
      (_ds.readings_touched, _diff.readings_touched), (False, False))

# A READ content whose digest changed must be re-divided where its readings
# already are, or every span is bought again. With no marks and a 2,000s
# extent the vectors alone would give 500s pieces sharing no boundary with the
# paid 700/700/600.
class _PaidStore(_DivStore):
    def __init__(self):
        super().__init__(prior_inputs="inputs-from-the-old-encoder")
        self.paid = [(0.0, 700.0), (700.0, 1400.0), (1400.0, 2000.0)]
    def segments_in_range(self, cid, a, b):
        return [{"locator_type": "seconds", "start_pos": float(t),
                 "end_pos": float(t) + 10.0, "text": "and then."}
                for t in range(0, 2000, 10)]
    def divisions_for(self, cid):
        return [{"id": 1, "idx": 0, "locator_type": "seconds", "start_pos": 0.0,
                 "end_pos": 2000.0, "title": None, "origin": "derived",
                 "inputs": self.prior_inputs}]
    def readings_for(self, cid):
        return [{"start_pos": a, "end_pos": b, "reading": "what happened"}
                for a, b in self.paid]


class _PaidContent:
    id, extent, extent_unit, external_id = 8, 2000.0, "seconds", "vid8"


_ps = _PaidStore()
_sec.run(StageContext(store=_ps, cfg=_DivCfg(), content=_PaidContent(), run_id=4, log=lambda *_: None))
_spans = [(r["start_pos"], r["end_pos"]) for r in _ps.replaced[0]]
check("sections stage: a re-cut of a read content lands back on its paid spans",
      _spans, _ps.paid)
check("sections stage: so the re-cut buys nothing",
      [s for s in _spans if s not in _ps.paid], [])
check("sections stage: and the encoder that drew it is recorded, not a trigger",
      {r.get("encoder") for r in _ps.replaced[0]}, {"e5-large-v2"})


class _GemmaCfg:
    def section(self, name):
        return {"model": "google/embeddinggemma-300m"} if name == "embed" else {}


# The encoder is NOT in the digest: the same marks and segments under a
# DIFFERENT encoder must stamp the same digest, or a model swap makes every
# content stale and re-buys its readings. Asserted at the STAGE, where the
# encoder enters.
_e5 = _PaidStore()
_sec.run(StageContext(store=_e5, cfg=_DivCfg(), content=_PaidContent(), run_id=5, log=lambda *_: None))
_gem = _PaidStore()
_sec.run(StageContext(store=_gem, cfg=_GemmaCfg(), content=_PaidContent(), run_id=6, log=lambda *_: None))
check("sections stage: a different encoder stamps the SAME inputs digest (#1208)",
      {r["inputs"] for r in _e5.replaced[0]}, {r["inputs"] for r in _gem.replaced[0]})
check("sections stage: ...while recording which encoder was configured",
      ({r["encoder"] for r in _e5.replaced[0]}, {r["encoder"] for r in _gem.replaced[0]}),
      ({"e5-large-v2"}, {"embeddinggemma-300m"}))

# The input fingerprint is canonical (key order and whitespace do not matter,
# a value does); unchanged inputs write nothing, and the run records what it
# read either way.
from src.stages.base import digest as _digest, StageContext as _FpCtx  # noqa: E402
check("digest: canonical over key order", _digest({"a": 1, "b": [1, 2]}), _digest({"b": [1, 2], "a": 1}))
check("digest: a value matters", _digest({"a": 1}) != _digest({"a": 2}), True)
check("digest: short and stable", (len(_digest({"a": 1})), _digest({"a": 1}) == _digest({"a": 1})), (32, True))


class _FpStore:
    def __init__(self, last): self.last, self.recorded = last, []
    def last_inputs(self, stage, cid): return self.last
    def record_inputs(self, run_id, d): self.recorded.append((run_id, d))


class _FpContent:
    id = 3
    # a content anyone may see: the index stages refuse an entitled one
    entitlement = None
    external_id = "fp"


_same = _FpStore(_digest([{"x": 1}]))
_c1 = _FpCtx(store=_same, cfg=None, content=_FpContent(), run_id=9, stage="index")
check("unchanged: the same inputs as the last done run -> True, and recorded on this run",
      (_c1.unchanged([{"x": 1}]), _same.recorded), (True, [(9, _digest([{"x": 1}]))]))
_diff = _FpStore("something-else")
_c2 = _FpCtx(store=_diff, cfg=None, content=_FpContent(), run_id=10, stage="index")
check("unchanged: different inputs -> False, still recorded", (_c2.unchanged([{"x": 1}]), len(_diff.recorded)), (False, 1))
check("unchanged: without a run there is nothing to compare, so it never skips",
      _FpCtx(store=_diff, cfg=None, content=_FpContent(), run_id=None, stage="index").unchanged([1]), False)


class _IxStore(_FpStore):
    def segments_for_index(self, content_id): return [{"observation_id": 1, "text": "hi"}]


class _IxIndex:
    def __init__(self): self.calls = []
    def delete_content(self, cid): self.calls.append("delete")
    def upsert(self, docs): self.calls.append("upsert"); return len(list(docs))


from src.stages import index as _ix_stage  # noqa: E402
_ix_same = _IxStore(_digest([{"observation_id": 1, "text": "hi"}])); _ix_i1 = _IxIndex()
_ix_stage.run(_FpCtx(store=_ix_same, cfg=None, content=_FpContent(), run_id=1, stage="index", log=lambda *_: None, extra={"search_index": _ix_i1}))
_ix_new = _IxStore(None); _ix_i2 = _IxIndex()
_ix_stage.run(_FpCtx(store=_ix_new, cfg=None, content=_FpContent(), run_id=2, stage="index", log=lambda *_: None, extra={"search_index": _ix_i2}))
check("index: unchanged documents are not re-upserted; changed ones are, after the delete",
      (_ix_i1.calls, _ix_i2.calls), ([], ["delete", "upsert"]))

# A division is rewritten only when what it is cut FROM changed: the declared
# marks and the segment spans.
from src.structure import Mark as _Mark  # noqa: E402
_marks = (_Mark(0.0, "Intro"), _Mark(600.0, "The bit"))
_segs_a = [{"start_pos": 0.0, "end_pos": 3.0}, {"start_pos": 3.0, "end_pos": 9.5}]
_d0 = _sec.inputs_digest(_marks, _segs_a)
check("sections: identical inputs digest identically",
      _sec.inputs_digest(_marks, [dict(x) for x in _segs_a]), _d0)
check("sections: a moved segment boundary is a different division",
      _sec.inputs_digest(_marks, [_segs_a[0], {"start_pos": 3.0, "end_pos": 9.6}]) != _d0, True)
check("sections: a renamed mark is a different division",
      _sec.inputs_digest((_marks[0], _Mark(600.0, "The other bit")), _segs_a) != _d0, True)
check("sections: sub-millisecond float drift is the same division",
      _sec.inputs_digest(_marks, [{"start_pos": 0.0000001, "end_pos": 3.0}, _segs_a[1]]), _d0)


# What a re-cut keeps: the boundaries a reading was already bought at.
_paid = [(0.0, 700.0), (700.0, 1400.0), (1400.0, 2000.0)]
check("sections: a re-cut keeps the boundaries readings were bought at",
      _sec.kept_cuts(0.0, 2000.0, _paid), [700.0, 1400.0])
check("sections: a paid span outside the stretch being cut is not a boundary in it",
      _sec.kept_cuts(0.0, 700.0, _paid), [])
# Not a union: two layouts' boundaries together slice finer than either, and
# each sliver is a new purchase. One layout is chosen, leaving the fewest
# unread seconds.
_rivals = sorted([*_paid, (0.0, 640.0), (640.0, 1300.0), (1300.0, 2000.0)])
check("sections: two rival layouts do not become one finer layout",
      _sec.kept_cuts(0.0, 2000.0, _rivals) in ([700.0, 1400.0], [640.0, 1300.0]), True)
check("sections: ...and the layout kept is a tiling, not a mixture",
      len(_sec.kept_cuts(0.0, 2000.0, _rivals)), 2)
check("sections: a span with nothing bought for it keeps nothing",
      _sec.kept_cuts(0.0, 2000.0, []), [])
check("sections: only a reading with text counts as bought",
      _sec.paid_bounds([{"start_pos": 0.0, "end_pos": 9.0, "reading": "what happened"},
                        {"start_pos": 9.0, "end_pos": 18.0, "reading": "   "},
                        {"start_pos": 18.0, "end_pos": 27.0, "reading": None}]),
      [(0.0, 9.0)])

# What a reading is written FROM: words, turn names, captions and faces inside
# its span. A boundary moving elsewhere does not change it.
from src.stages.readings import material_digest as _mdig  # noqa: E402
from promythium_engine.types import SpeechTurn as _Turn  # noqa: E402
_w = [(0.0, 0.5, "hello"), (0.6, 1.0, "there"), (50.0, 50.5, "later")]
_t = (_Turn(0.0, 1.0, "SPEAKER_00", None), _Turn(50.0, 51.0, "SPEAKER_01", None))
_m0 = _mdig(_w, _t, {"SPEAKER_00": "Elias"}, [(0.2, "CAPTION")], [(0.0, 2.0, "Kate")], 0.0, 10.0)
check("readings: the material digest is stable",
      _mdig(list(_w), _t, {"SPEAKER_00": "Elias"}, [(0.2, "CAPTION")], [(0.0, 2.0, "Kate")], 0.0, 10.0), _m0)
check("readings: a turn gaining a name changes the material",
      _mdig(_w, _t, {}, [(0.2, "CAPTION")], [(0.0, 2.0, "Kate")], 0.0, 10.0) != _m0, True)
check("readings: a word changing changes the material",
      _mdig([(0.0, 0.5, "hullo"), *_w[1:]], _t, {"SPEAKER_00": "Elias"}, [(0.2, "CAPTION")], [(0.0, 2.0, "Kate")], 0.0, 10.0) != _m0, True)
check("readings: what happens OUTSIDE the span is not its material",
      _mdig([*_w, (60.0, 61.0, "elsewhere")], (*_t, _Turn(60.0, 61.0, "SPEAKER_02", None)),
            {"SPEAKER_00": "Elias", "SPEAKER_02": "Dan"}, [(0.2, "CAPTION"), (70.0, "OTHER")],
            [(0.0, 2.0, "Kate"), (65.0, 70.0, "AB")], 0.0, 10.0), _m0)

# The walk outlives its lease, so it beats from inside rather than guessing a
# bigger lease.
import time as _time_mod  # noqa: E402
from src.workers import _beater as _mk_beat  # noqa: E402


class _FakeQueue:
    def __init__(self):
        self.beats = 0

    def heartbeat(self, run_id):
        self.beats += 1
        return True


_q = _FakeQueue()
_clock = {"t": 1000.0}
_real_mono = _time_mod.monotonic
_time_mod.monotonic = lambda: _clock["t"]
try:
    _beat = _mk_beat(_q, 7, 10.0)
    _beat()                                   # first call always beats
    _beat(); _beat()                          # same instant: throttled away
    _first = _q.beats
    _clock["t"] += 11.0
    _beat()                                   # past the interval: beats again
    _second = _q.beats
finally:
    _time_mod.monotonic = _real_mono

check("catalogue: a walk beats once when it starts", _first, 1)
check("catalogue: and again once the interval has passed", _second, 2)
check("catalogue: a 1,462-entry walk does not beat 1,462 times",
      _first < 3, True)

# `/speakers` must go through the rollup cache.
from src.serving import _corpus as _roll  # noqa: E402


class _Rolled:
    def __init__(self):
        self.slug = "t"
        self.cache = {}


_calls = {"n": 0}


def _expensive():
    _calls["n"] += 1
    return ["Elias", "Hana"]


_ws = _Rolled()
# Asserted on the ENDPOINT, not on the cache: a cache nothing routes through
# was the bug.
from src import public as _pub  # noqa: E402


class _ChipStore:
    def __init__(self):
        self.rollups = 0

    def entity_names(self):
        return {1: "Elias", 2: "Hana"}

    def entity_gallery_stats(self, modality):
        self.rollups += 1
        return [{"entity_id": 1, "appearances": 90, "extent": 36000.0,
                 "gallery_override": None},
                {"entity_id": 2, "appearances": 40, "extent": 7200.0,
                 "gallery_override": None}]


_cs = _ChipStore()
_ws.store = _cs
_gallery_cfg = type("Cfg", (), {"section": staticmethod(
    lambda name: {"min_appearances": 3, "min_total_extent": 300, "rule": "all"})})()
_pub.state["cfg"] = _gallery_cfg
_r1 = _pub.speakers(_ws)
_r2 = _pub.speakers(_ws)
check("chips: two requests compute the gallery rollup once", _cs.rollups, 1)
check("chips: and both get the same answer, most-present first",
      ([e["name"] for e in _r1], _r1 == _r2), (["Elias", "Hana"], True))
# A DIFFERENT rollup must not be served from this one's entry.
_other = _roll(_ws, "something_else", lambda: ["x"])
check("chips: the cache is keyed, not global", _other, ["x"])

# A presigned PUT sends an episode's bytes once, to the bucket, instead of
# through the host.
import urllib as _url_mod  # noqa: E402
import urllib.request  # noqa: E402,F401

with _tf3.TemporaryDirectory() as _mtmp:
    _mf = Path(_mtmp) / "v1.m4a"
    _mf.write_bytes(b"x" * 2048)

    class _PutAgent(_Agent):
        def __init__(self, grant):
            self.host = "http://host"
            self.log = lambda m: None
            self.calls, self.put = [], []
            self._grant = grant

        def _headers(self):
            return {}

        def _call(self, method, path, body=None):
            self.calls.append(path.split("?")[0].rsplit("/", 1)[-1])
            return self._grant if path.split("?")[0].endswith("media-url") \
                else {"media_key": "audio/w/v1.m4a"}

    _job = {"workspace": "w", "run_id": 7, "content": {"external_id": "v1",
                                                       "extent": 10.0}}
    # With a url, the body goes to the bucket and the host is told to check it.
    _pa = _PutAgent({"url": "https://bucket/put", "key": "audio/w/v1.m4a"})
    _put_seen = {}

    def _fake_urlopen(req, timeout=None):
        _put_seen["method"] = req.get_method()
        _put_seen["url"] = req.full_url

        class _R:
            def read(self, *a):
                return b"{}"

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False
        return _R()

    _real_uo = _url_mod.request.urlopen
    _url_mod.request.urlopen = _fake_urlopen
    try:
        _pa._send_media(_job, _mf)
    finally:
        _url_mod.request.urlopen = _real_uo
    check("media: the bytes are PUT straight to the bucket",
          (_put_seen.get("method"), _put_seen.get("url")),
          ("PUT", "https://bucket/put"))
    check("media: and the host is asked to verify what landed",
          _pa.calls, ["media-url", "media-stored"])

    # No storage configured -> the direct path, unchanged.
    _pb = _PutAgent({})
    _posted = {}

    def _fake_post(req, timeout=None):
        _posted["method"] = req.get_method()
        _posted["url"] = req.full_url

        class _R:
            def read(self, *a):
                return b"{}"

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False
        return _R()

    _url_mod.request.urlopen = _fake_post
    try:
        _pb._send_media(_job, _mf)
    finally:
        _url_mod.request.urlopen = _real_uo
    check("media: with no storage it still posts the body to the host",
          (_posted.get("method"), "/jobs/7/media?suffix=m4a" in _posted.get("url", "")),
          ("POST", True))
    check("media: and does not claim an object was stored",
          _pb.calls, ["media-url"])

# The listing's `availability` says what it takes to WATCH something, so a
# fetch that cannot succeed is knowable before dispatch; titles miss most.
from src.catalog import needs_entitlement as _gated  # noqa: E402

check("entitlement: subscriber_only needs one",
      _gated({"availability": "subscriber_only"}), True)
check("entitlement: so do the other gated words",
      [_gated({"availability": a}) for a in ("premium_only", "needs_auth")],
      [True, True])
check("entitlement: a public video does not",
      _gated({"availability": "public"}), False)
# Unknown is NOT gated: rows catalogued before this have no `availability`,
# and the failure path stays the backstop.
check("entitlement: unknown is not gated", _gated({}), False)
check("entitlement: nor is a row with no metadata at all", _gated(None), False)
# The column is TEXT, so it arrives as a json string from the store.
check("entitlement: it reads the stored json, not just a dict",
      _gated('{"availability": "subscriber_only"}'), True)
check("entitlement: and malformed json is not a reason to refuse a fetch",
      _gated("{not json"), False)

# Meilisearch counts a term found in ANY searchable attribute, so a title must
# not be searchable on a surface that promises "every word must appear".
class _SettingsMeili(_FakeMeili):
    def __init__(self):
        super().__init__(["succeeded"] * 8)
        self.settings = None

    def _call(self, method, path, payload=None):
        if method == "PATCH" and path.endswith("/settings"):
            self.settings = payload
            return {"taskUid": 1}
        return super()._call(method, path, payload)


_sm = _SettingsMeili()
_sm._ensure_index()
check("meili: the speech index searches speech, not episode titles",
      _sm.settings.get("searchableAttributes"), ["text"])
# The filters the speaker chips and the year range depend on must survive.
check("meili: and the filterable/sortable attributes are untouched",
      (_sm.settings.get("filterableAttributes"),
       _sm.settings.get("sortableAttributes")),
      (["speaker", "published_at", "content_id"],
       ["published_at", "start_pos"]))

# A section is content_id plus a span; everything else converges on it by RANGE.
from src import span as _span  # noqa: E402

check("span: a range inside the section overlaps it",
      _span.overlaps(5.0, 8.0, 0.0, 10.0), True)
check("span: one that straddles the start still overlaps",
      _span.overlaps(-2.0, 3.0, 0.0, 10.0), True)
# Touching is NOT overlapping: counting it puts people in scenes they left.
check("span: touching at the boundary is not being in it",
      _span.overlaps(0.0, 5.0, 5.0, 10.0), False)
check("span: and neither is finishing exactly at the start",
      _span.overlaps(10.0, 20.0, 0.0, 10.0), False)

_rows = [(1.0, 4.0, "Elias"), (6.0, 9.0, "Elias"),
         (2.0, 3.0, "Hana"), (50.0, 60.0, "Dan"), (1.0, 2.0, None)]
check("span: a person in the range appears once, at their earliest moment",
      _span.merge_names(_rows, 0.0, 10.0),
      [{"name": "Elias", "at": 1.0}, {"name": "Hana", "at": 2.0}])
check("span: someone outside the range is not in it",
      [p["name"] for p in _span.merge_names(_rows, 0.0, 10.0)], ["Elias", "Hana"])
# The earliest moment is clamped to the SECTION.
check("span: a run that began earlier is reported from the section's start",
      _span.merge_names([(0.0, 30.0, "Elias")], 10.0, 20.0),
      [{"name": "Elias", "at": 10.0}])
check("span: an unnamed observation is not a person",
      _span.merge_names([(1.0, 2.0, ""), (1.0, 2.0, None)], 0.0, 10.0), [])
# `media_path` is a local WORKING COPY, evicted under the disk floor once the
# objects are in storage.
from src.workers import AcquisitionWorker as _Acq  # noqa: E402


class _EvictStore:
    def __init__(self, rows):
        self.rows = rows
        self.cleared = []

    def evictable_media(self, limit=200):
        return list(self.rows)

    def set_media_path(self, content_id, path):
        self.cleared.append((content_id, path))


class _EvictWs:
    def __init__(self, store):
        self.store = store
        self.slug = "t"


def _acq_for(tmp, rows, free_gb, floor_gb=120, in_storage=True):
    w = _Acq.__new__(_Acq)
    w.cfg = type("C", (), {"section": staticmethod(
        lambda n: {"min_free_gb": floor_gb} if n == "ingest" else {})})()
    w.log = lambda m: None
    w.headroom_gb = lambda: free_gb[0]
    import src.workers as _wm
    _wm.storage.head = lambda key, from_bucket=None: in_storage
    return w


with _tf3.TemporaryDirectory() as _etmp:
    import src.workers as _wmod
    _real_head = _wmod.storage.head

    def _mk(n):
        f = Path(_etmp) / f"{n}.m4a"
        f.write_bytes(b"x" * 1000)
        return {"id": n, "external_id": f"v{n}", "media_path": str(f),
                "media_key": f"audio/t/v{n}.m4a"}

    # Under the floor: it evicts and stops as soon as it is back over.
    _rows = [_mk(1), _mk(2), _mk(3)]
    _free = [100.0]
    _w = _acq_for(_etmp, _rows, _free)
    _st = _EvictStore(_rows)

    def _headroom():
        # each eviction "frees" 15 GB
        return 100.0 + 15.0 * len(_st.cleared)
    _w.headroom_gb = _headroom
    _freed = _w.evict(_EvictWs(_st))
    check("evict: it stops as soon as the floor is cleared",
          len(_st.cleared), 2)
    check("evict: and the local files are actually gone",
          [Path(r["media_path"]).exists() for r in _rows], [False, False, True])
    check("evict: the path is cleared so nothing reads a file that is not there",
          [p for _cid, p in _st.cleared], [None, None])

    # THE GUARD: a key recorded with no object behind it must not lose the only
    # copy. A column says a key was written, not that the bytes survived.
    _rows2 = [_mk(11), _mk(12)]
    _st2 = _EvictStore(_rows2)
    _w2 = _acq_for(_etmp, _rows2, [100.0], in_storage=False)
    _w2.headroom_gb = lambda: 100.0
    _w2.evict(_EvictWs(_st2))
    check("evict: a key with no object behind it keeps its local copy",
          ([Path(r["media_path"]).exists() for r in _rows2], _st2.cleared),
          ([True, True], []))

    # STALE ROWS MUST NOT BLOCK THE SCAN: a batch of rows with nothing on disk
    # would otherwise keep eviction from reaching the files that are.
    _stale = [{"id": 90 + i, "external_id": f"s{i}",
               "media_path": f"data/gone/{i}.m4a",
               "media_key": f"audio/t/s{i}.m4a"} for i in range(3)]
    _realf = _mk(31)
    _pool = _stale + [_realf]
    _cleared = []

    class _PagingStore:
        """Returns only rows whose path is unresolved, as the real query does
        once `media_path` is cleared."""

        def evictable_media(self, limit=200):
            done = {c for c, _ in _cleared}
            return [r for r in _pool if r["id"] not in done]

        def set_media_path(self, content_id, path):
            _cleared.append((content_id, path))

    _free2 = [100.0]
    _w4 = _acq_for(_etmp, _pool, _free2)
    _w4.headroom_gb = lambda: 100.0 + (
        15.0 if not Path(_realf["media_path"]).exists() else 0.0)
    _freed4 = _w4.evict(_EvictWs(_PagingStore()))
    check("evict: stale rows are disowned rather than blocking the scan",
          sorted(c for c, _ in _cleared), [31, 90, 91, 92])
    check("evict: and the real file behind them is actually freed",
          (Path(_realf["media_path"]).exists(), _freed4 > 0), (False, True))

    # Above the floor there is nothing to do.
    _rows3 = [_mk(21)]
    _st3 = _EvictStore(_rows3)
    _w3 = _acq_for(_etmp, _rows3, [500.0])
    _w3.headroom_gb = lambda: 500.0
    check("evict: nothing is dropped while there is room",
          (_w3.evict(_EvictWs(_st3)), Path(_rows3[0]["media_path"]).exists()),
          (0, True))
    _wmod.storage.head = _real_head


# serving apart from processing: one instance may only serve, another only
# process.
from src import service as _svc  # noqa: E402
from src import config as _cfgm  # noqa: E402


def _roles(section):
    return _svc.roles(_cfgm.Config(store=_cfgm.StoreConfig(url="sqlite:///x"),
                                   search=_cfgm.SearchConfig(), raw={"service": section}))


check("roles: the default runs everything, as before",
      _roles({}), {"host-work", "acquisition", "catalogue", "warm"})
check("roles: warm follows workers when unset -- the old single flag",
      _roles({"workers": False}), set())
check("roles: a serving instance warms and does no processing",
      _roles({"workers": False, "warm": True}), {"warm"})
check("roles: a processing instance does host work and never warms",
      _roles({"workers": True, "warm": False}), {"host-work", "acquisition", "catalogue"})
check("roles: a list of groups is a warm role too",
      _roles({"workers": True, "warm": "review"}), {"host-work", "acquisition", "catalogue", "warm"})


def _groups(section):
    return _svc.warm_groups(_cfgm.Config(store=_cfgm.StoreConfig(url="sqlite:///x"),
                                         search=_cfgm.SearchConfig(), raw={"service": section}))


check("warm groups: true is every group", _groups({"warm": True}), {"public", "matrices", "review"})
check("warm groups: an env string 'true' too", _groups({"warm": "true"}), {"public", "matrices", "review"})
check("warm groups: false is none", _groups({"warm": False}), set())
check("warm groups: a list picks", _groups({"warm": "public, matrices"}), {"public", "matrices"})
check("warm groups: an unknown name is dropped, not warmed", _groups({"warm": "review,everything"}), {"review"})
check("warm groups: unset follows workers", (_groups({}), _groups({"workers": False})),
      ({"public", "matrices", "review"}, set()))

# the warmer skips keys outside its groups
from src import workers as _wk  # noqa: E402

_warm_ran = []


class _GroupWarmer(_wk.RollupWarmer):
    def _plan(self, workspace):
        return [("inventory", lambda: _warm_ran.append("inventory"), 300.0),
                ("vectors:text", lambda: _warm_ran.append("vectors:text"), 300.0),
                ("review:voice:100", lambda: _warm_ran.append("review"), 300.0)]


class _WarmWs:
    slug = "t"
    cache = None
_cfg_t = _cfgm.Config(store=_cfgm.StoreConfig(url="sqlite:///x"), search=_cfgm.SearchConfig(), raw={"service": {}})
import src.serving as _srv_mod  # noqa: E402
_real_corpus = _srv_mod._corpus
_srv_mod._corpus = lambda ws, key, fn, ttl=30.0: fn()
try:
    _GroupWarmer(_cfg_t, lambda: [], log=lambda m: None, poll_s=0.01, groups={"public", "matrices"}).pass_once(_WarmWs())
    _only_public = list(_warm_ran); _warm_ran.clear()
    _GroupWarmer(_cfg_t, lambda: [], log=lambda m: None, poll_s=0.01, groups={"review"}).pass_once(_WarmWs())
    _only_review = list(_warm_ran); _warm_ran.clear()
    _GroupWarmer(_cfg_t, lambda: [], log=lambda m: None, poll_s=0.01).pass_once(_WarmWs())
    _all = list(_warm_ran); _warm_ran.clear()
finally:
    _srv_mod._corpus = _real_corpus
check("warmer: an instance warms its groups and skips the rest",
      (_only_public, _only_review), (["inventory", "vectors:text"], ["review"]))
check("warmer: no groups given means every group, as before", _all, ["inventory", "vectors:text", "review"])
check("warmer: a key's group is read off its prefix",
      (_wk.RollupWarmer.group_of("vectors:keyframe"), _wk.RollupWarmer.group_of("review:face:100"), _wk.RollupWarmer.group_of("faces:120")),
      ("matrices", "review", "public"))


from src import frames as _frames_mod  # noqa: E402


class _Obs:
    def __init__(self, i):
        self.content_id, self.start_pos, self.id = 1, float(i), i


class _ImageStore:
    def __init__(self, n, dim):
        self.n, self.dim = n, dim

    def observation_vector_count(self, modality):
        return self.n

    def observation_vector_watermark(self, modality):
        return self.n - 1

    def iter_observations(self, modality="image", with_embedding=False, **_):
        rng = np.random.default_rng(7)
        for i in range(self.n):
            v = rng.standard_normal(self.dim).astype(np.float16).astype(np.float32)
            yield _Obs(i), v / np.linalg.norm(v)


_N, _D = 3000, 64
_rows, _back, _n, _ = _frames_mod._read_matrix(_ImageStore(_N, _D), _N, lambda o: (o.content_id, o.start_pos))
_mat = _back[:_n]
# the resident keyframe matrix is float32: a half-precision one pays the
# upcast on every request
check("keyframes: the resident matrix is float32",
      (_mat.dtype, _mat.shape, len(_rows)), (np.float32, (_N, _D), _N))
_q = np.random.default_rng(3).standard_normal(_D).astype(np.float32)
_full = _mat @ _q
check("keyframes: a float32 matrix is scored exactly",
      np.array_equal(_frames_mod.score(_mat, _q), _full), True)


class _Watch(np.ndarray):
    """An array that records every astype: the float32 path must not convert."""
    casts: list = []

    def astype(self, *a, **k):
        _Watch.casts.append(a)
        return super().astype(*a, **k)


_old_chunk = _frames_mod.SCORE_CHUNK
_frames_mod.SCORE_CHUNK = 1000
_Watch.casts.clear()
_frames_mod.score(_mat.view(_Watch), _q)
_f32_casts = len(_Watch.casts)
_Watch.casts.clear()
_frames_mod.score(_mat.astype(np.float16).view(_Watch), _q)
_f16_casts = len(_Watch.casts)
_frames_mod.SCORE_CHUNK = _old_chunk
check("keyframes: a float32 matrix is never converted; a half-precision one is, per chunk",
      (_f32_casts, _f16_casts), (0, 3))
# a half-precision matrix is still accepted, a chunk at a time
_old_chunk = _frames_mod.SCORE_CHUNK
_frames_mod.SCORE_CHUNK = 1000            # force several chunks over 3000 rows
_half = _mat.astype(np.float16)
_chunked = _frames_mod.score(_half, _q)
_frames_mod.SCORE_CHUNK = _old_chunk
_full = _half.astype(np.float32) @ _q          # what the chunks must add up to
check("keyframes: chunked scoring equals one float32 multiply",
      (np.allclose(_chunked, _full, atol=1e-5), _chunked.dtype, len(_chunked)),
      (True, np.float32, _N))
check("keyframes: the best match survives the chunk boundary",
      int(np.argmax(_chunked)), int(np.argmax(_full)))


class _VisEngine:
    def encode_visual_texts(self, texts):
        return [_q]


_hits = _frames_mod.search(_ImageStore(_N, _D), _VisEngine(), "a mug", limit=5,
                           cache=_frames_mod.FrameCache(_ImageStore(_N, _D)))
check("keyframes: search over the half-precision matrix ranks the float32 best first",
      [int(h["seconds"]) for h in _hits][:1], [int(np.argmax(_full))])

# `urlopen` wraps a failed request() in URLError but leaves getresponse()'s
# RemoteDisconnected bare, so the retry must catch both.
import http.client as _hc  # noqa: E402


class _Dropping(_Agent):
    def __init__(self, drops):
        self.host, self.token, self.access, self.drops, self.calls = "http://h", "", None, drops, 0
        self.logged = []
        self.log = self.logged.append

    def _headers(self):
        return {}


def _drop_open(agent):
    def _open(req, timeout=None):
        agent.calls += 1
        if agent.calls <= agent.drops:
            raise _hc.RemoteDisconnected("closed without response")

        class _R:
            status = 200

            def read(self): return b'{"ok": true}'

            def __enter__(self): return self

            def __exit__(self, *a): return False
        return _R()
    return _open


_dr = _Dropping(drops=1)
with _mock.patch("urllib.request.urlopen", _drop_open(_dr)), _mock.patch("time.sleep", lambda s: None):
    try:
        _dr_got = _dr._call("POST", "/x", {})
    except Exception as exc:  # noqa: BLE001
        _dr_got = type(exc).__name__
check("agent: a connection closed after the request is retried like any other blip",
      (_dr.calls, _dr_got), (2, {"ok": True}))
_dr2 = _Dropping(drops=99)
with _mock.patch("urllib.request.urlopen", _drop_open(_dr2)), _mock.patch("time.sleep", lambda s: None):
    try:
        _dr2._fail({"workspace": "w"}, {"run_id": 1, "capability": "transcription"}, "boom")
        _dr2_out = "survived"
    except Exception as exc:  # noqa: BLE001
        _dr2_out = type(exc).__name__
check("agent: a failure report that cannot be delivered is logged, and the pull loop outlives it",
      (_dr2_out, _dr2.calls, any("could not report" in m for m in _dr2.logged)), ("survived", 3, True))

# The per-entity rollup, folded without a medium in it.
from src import rollup as _rollup

_RM_META = {
    1: {"external_id": "a", "title": "A", "published_at": "2025-01-01",
        "extent_unit": "seconds"},
    2: {"external_id": "b", "title": "B", "published_at": "2026-01-01",
        "extent_unit": "seconds"},
    3: {"external_id": "c", "title": "C", "published_at": "2026-06-01",
        "extent_unit": "pages"},
}
_RM_ROWS = [
    {"eid": 1, "modality": "speech", "cid": 1, "extent": 120.0, "at": 5.0},
    {"eid": 1, "modality": "face", "cid": 1, "extent": 30.0, "at": 1.0},
    {"eid": 1, "modality": "speech", "cid": 2, "extent": 60.0, "at": 2.0},
    {"eid": 1, "modality": "speech", "cid": 3, "extent": 4.0, "at": 7.0},
    {"eid": 2, "modality": "face", "cid": 1, "extent": 10.0, "at": 0.5},
]
_RM_OBSERVABLE = {"speech": {1, 2, 3}, "face": {1, 2}}
_RM = _rollup.fold(_RM_ROWS, _RM_META, {1: "Elias", 2: "Hana"}, _RM_OBSERVABLE)

check("rollup: a channel counts the contents reached through it",
      (_RM[1]["presence"]["speech"]["contents"],
       _RM[1]["presence"]["face"]["contents"]), (3, 1))
# A mixed-medium workspace gets a BREAKDOWN keyed by each content's own unit.
check("rollup: an extent is keyed by the content's own unit, not by seconds",
      _RM[1]["presence"]["speech"]["extent"], {"seconds": 180.0, "pages": 4.0})
check("rollup: an intersection is one sorted key, holding only a count",
      _RM[1]["presence"]["face+speech"], {"contents": 1})
# Content 3 has no face channel at all, so it must not count.
check("rollup: in_contents_with counts only contents that HAVE the other channel",
      _RM[1]["presence"]["speech"]["in_contents_with"], {"face": 2})
check("rollup: content_count is the union over channels, not one of them",
      (_RM[1]["content_count"], _RM[2]["content_count"]), (3, 1))
check("rollup: an absent channel is an absent key, not a zero",
      ("face" in _RM[2]["presence"], "speech" in _RM[2]["presence"]),
      (True, False))
check("rollup: first and last appearance carry the content and where in it",
      (_RM[1]["first_appearance"]["external_id"], _RM[1]["first_appearance"]["at"],
       _RM[1]["last_appearance"]["external_id"]), ("a", 1.0, "c"))
check("rollup: by_year counts contents per year",
      _RM[1]["by_year"], [{"year": "2025", "content_count": 1},
                          {"year": "2026", "content_count": 2}])
check("rollup: alongside counts shared contents and excludes the subject",
      _RM[1]["alongside"], [{"name": "Hana", "content_count": 1}])
check("rollup: an entity with no name is not written, because the key would dangle",
      sorted(_rollup.fold(_RM_ROWS, _RM_META, {1: "Elias"}, None)), [1])

# A consumer that treats two modalities as ONE channel gets its number by
# inclusion-exclusion over the keys above.
_RM_UNION = _rollup.presence_map(
    {"speech": {1, 2}, "voice": {2, 3}, "face": {9}})
check("rollup: contents_through unions channels by inclusion-exclusion",
      (_rollup.contents_through(_RM_UNION, "speech", "voice"),
       _rollup.contents_through(_RM_UNION, "speech"),
       _rollup.contents_through(_RM_UNION, "nothing_here")), (3, 2, 0))
check("rollup: extent_through adds channels rather than deduping them",
      _rollup.extent_through(_RM[1]["presence"], "seconds", "speech", "face"),
      210.0)
check("rollup: an empty rollup is an answer, not a None",
      _rollup.empty()["presence"], {})


# `term by word` for one speaker comes off the rollup: exactly `who is X`, and a
# refusal for every other shape.
from src import stats as _stats_mod

class _RollupStore:
    def __init__(self, built=True):
        self.built = built
        self.asked = []
    def frequency_counts(self, kind, name, min_count, min_len, limit, exclude=()):
        self.asked.append(("counts", name, min_count, min_len, limit, kind, "the" in set(exclude)))
        return None if not self.built else [
            {"key": "mayonnaise", "occurrences": 40},
            {"key": "sandwich", "occurrences": 31}]
    def frequency_built_at(self, kind="term"):
        return ("2026-09-07 21:22:51", True) if self.built else (None, True)
    def stat_series(self, **kw):
        self.asked.append(("scan", kw.get("metric"), kw.get("by")))
        return [{"key": "slow", "label": "slow", "n": 1.0}]

_who = {"field": "who", "op": "is", "value": "Elias"}
_rs = _RollupStore()
_fast = _stats_mod.run(_rs, {"metric": "term", "by": "word", "conditions": _who, "limit": 5})
check("stats: term by word for one speaker is answered from the rollup, not the scan",
      ([r["label"] for r in _fast["rows"]], _fast["as_of"], _fast["stale"],
       [a[0] for a in _rs.asked]),
      (["mayonnaise", "sandwich"], "2026-09-07 21:22:51", True, ["counts"]))
check("stats: the fast path applies the floor, the length, the limit, the kind, and the stop words",
      _rs.asked[0][2:], (_stats_mod.SHARE_MIN_COUNT, _stats_mod.SIGNATURE_MIN_LEN, 5, "term", True))
_rs2 = _RollupStore()
# `term` by anything but word needs a `what`; that is validate's rule, not this one
_stats_mod.run(_rs2, {"metric": "term", "by": "year", "limit": 5,
                      "conditions": {"all": [_who, {"field": "what", "op": "is", "value": "mayonnaise"}]}})
_stats_mod.run(_rs2, {"metric": "term", "by": "word", "limit": 5,
                      "conditions": {"all": [_who, {"field": "when", "op": "is", "value": "2020"}]}})
_stats_mod.run(_rs2, {"metric": "turns", "by": "speaker", "conditions": _who, "limit": 5})
check("stats: any other shape -- another dimension, a compound condition, another metric -- takes the scan",
      [a[0] for a in _rs2.asked], ["scan", "scan", "scan"])
_rs3 = _RollupStore(built=False)
_stats_mod.run(_rs3, {"metric": "term", "by": "word", "conditions": _who, "limit": 5})
check("stats: before the rollup exists the fast path refuses and the scan answers",
      [a[0] for a in _rs3.asked], ["counts", "scan"])


# which frequency kinds a deployment keeps is config, not a default
class _Cfg:
    def __init__(self, kinds): self._k = kinds
    def section(self, name): return {"kinds": self._k} if name == "frequency" else {}
check("frequency kinds: nothing configured means nothing built",
      (_rollup.enabled_frequency_kinds(None), _rollup.enabled_frequency_kinds(_Cfg({})),
       _rollup.enabled_frequency_kinds(_Cfg({"term": False}))), ((), (), ()))
check("frequency kinds: a kind switched on is built",
      _rollup.enabled_frequency_kinds(_Cfg({"term": True})), ("term",))
_bad = None
try:
    _rollup.enabled_frequency_kinds(_Cfg({"term": True, "phrase": True}))
except ValueError as e:
    _bad = str(e)
check("frequency kinds: a kind this build cannot count is a load-time error, not an empty table",
      _bad is not None and "phrase" in _bad, True)


# the share baseline is the slow path's, resolved only there
class _ShareStore(_RollupStore):
    def frequency_shares(self, kind, name, min_count, min_len, limit, exclude=()):
        self.asked.append(("shares", kind, name))
        return None if not self.built else [{"key": "warhammer", "said": 40, "of": 40, "share": 1.0}]
    def word_frequencies(self):
        self.asked.append(("corpus",)); return {"warhammer": 40, "slow": 9}
_calls = []
def _baseline():
    _calls.append(1); return {"warhammer": 40, "slow": 9}
_ss = _ShareStore()
_stats_mod.run(_ss, {"metric": "share", "by": "word", "conditions": _who, "limit": 5}, baseline=_baseline)
check("stats: a share the rollup answers never resolves the corpus baseline",
      (len(_calls), [a[0] for a in _ss.asked]), (0, ["shares"]))
_ss2 = _ShareStore(built=False)
_stats_mod.run(_ss2, {"metric": "share", "by": "word", "conditions": _who, "limit": 5}, baseline=_baseline)
check("stats: and the slow path resolves it exactly once",
      (len(_calls), "scan" in [a[0] for a in _ss2.asked]), (1, True))


# Dispatch fairness: rotation by capability (served longest ago first), then
# declaration order, then the plan's own order within a capability.
from src import dispatch as _dispatch
from src.scheduler import EngineUnit as _EU
def _cand(cap, cid, prio=0): return (None, _EU(cap, "x", cid, "media", priority=prio), {}, {})
_seeds = [_cand("transcription", 1), _cand("transcription", 2), _cand("diarization", 3),
          _cand("text_vectors", 4), _cand("readings", 5)]
check("fair_order: nothing served yet -> declaration order, plan order kept within a capability",
      [(c[1].capability, c[1].content_id) for c in _dispatch.fair_order(_seeds, {})],
      [("transcription", 1), ("transcription", 2), ("diarization", 3), ("text_vectors", 4), ("readings", 5)])
check("fair_order: the capability just served rotates to the back, however many seeds it has",
      [c[1].capability for c in _dispatch.fair_order(_seeds, {"transcription": 100.0})][:3],
      ["diarization", "text_vectors", "readings"])
check("fair_order: least recently served first, not most",
      [c[1].capability for c in _dispatch.fair_order(
          _seeds, {"transcription": 300.0, "diarization": 200.0, "text_vectors": 100.0, "readings": 250.0})][:4],
      ["text_vectors", "diarization", "readings", "transcription"])
check("fair_order: priority still outranks the rotation",
      [c[1].capability for c in _dispatch.fair_order(
          _seeds + [_cand("transcription", 9, prio=5)], {"transcription": 100.0})][0], "transcription")
_srv = {"transcription": 1.0}
_dispatch.record_served(_srv, {"units": [{"capability": "transcription"}, {"capability": "diarization"}]}, 7.0)
check("fair_order: a handed-out job marks every capability it bundled as served now",
      _srv, {"transcription": 7.0, "diarization": 7.0})
check("fair_order: ...so the bundled one does not jump the queue on the next claim",
      [c[1].capability for c in _dispatch.fair_order(_seeds, _srv)][:2], ["text_vectors", "readings"])


# what a source asks for when it says nothing, and the gap when it says little
_free = _sched.free_capabilities()
check("free_capabilities: everything local, nothing paid and nothing waiting on a paid pass",
      ("keyframes" in _free, "faces" in _free, "text_vectors" in _free,
       "analysis" in _free, "readings" in _free, "section_vectors" in _free),
      (True, True, True, False, False, False))
check("not_asked: a words-only instruction leaves the rest of the free set unasked, of what an episode can carry",
      _sched.not_asked(["diarization", "transcription"], "episode"),
      ["face_vectors", "faces", "frame_vectors", "keyframes", "ocr", "text_vectors"])
check("not_asked: the whole free set leaves nothing",
      _sched.not_asked(list(_free), "episode"), [])
_st, _ad, _res = _drain(known=(), listing=["v1"], caps=["diarization", "transcription"])
check("drain: the walk says what its source does not ask for",
      ("keyframes" in _res["not_asked"], "transcription" in _res["not_asked"]), (True, False))


# one question, several rankers, one answer
from src import retrieve as _rt
_w = _rt.rrf({"a": ["x", "y", "z"], "b": ["y", "q"]})
check("rrf: an item two rankers return outranks the item one ranker puts first",
      max(_w, key=_w.get), "y")
check("rrf: the weight is the sum of 1/(k+rank) over the lists that return it",
      round(_w["y"], 6), round(1/(60+2) + 1/(60+1), 6))
check("rrf: a duplicate inside one list counts once, at its better rank",
      round(_rt.rrf({"a": ["x", "x"]})["x"], 6), round(1/61, 6))
_fused = _rt.fuse({"happened:words": [{"external_id": "e1", "section_start": 10.0}],
                   "happened:similar": [{"external_id": "e2", "section_start": 5.0},
                                        {"external_id": "e1", "section_start": 10.0}]},
                  key=lambda n, h: (h["external_id"], h["section_start"]))
check("fuse: the same stretch found two ways is one hit, weighted twice, and says who found it",
      [(h["external_id"], sorted(h["found_by"])) for h in _fused],
      [("e1", ["happened:similar", "happened:words"]), ("e2", ["happened:similar"])])
_groups = _rt.group_by_episode(
    [{"external_id": "e1", "title": "One", "date": "2025-01-01", "weight": 0.01, "k": "happened", "pos": 30.0},
     {"external_id": "e2", "title": "Two", "date": "2024-01-01", "weight": 0.03, "k": "speech", "pos": 5.0},
     {"external_id": "e1", "title": "One", "date": "2025-01-01", "weight": 0.02, "k": "speech", "pos": 10.0},
     {"external_id": "e1", "title": "One", "date": "2025-01-01", "weight": 0.005, "k": "screen", "pos": 1.0}],
    kind=lambda h: h["k"], position=lambda h: h["pos"])
# e1 has three members (.02, .01, .005) and e2 one at .03. A plain sum puts e1
# first (.035); the decayed sum (.02 + .01/2 + .005/3 = .026667) puts the single
# strong answer first.
check("group: an episode's weight is a decayed sum -- one strong answer beats a pile of weak ones",
      [(g["external_id"], g["weight"]) for g in _groups], [("e2", 0.03), ("e1", 0.026667)])
check("group: ...and two good answers still beat one",
      [g["external_id"] for g in _rt.group_by_episode(
          [{"external_id": "a", "weight": 0.03, "k": "speech", "pos": 1.0},
           {"external_id": "b", "weight": 0.028, "k": "speech", "pos": 1.0},
           {"external_id": "b", "weight": 0.028, "k": "happened", "pos": 2.0}],
          kind=lambda h: h["k"], position=lambda h: h["pos"])], ["b", "a"])
check("group: members are sorted into their buckets in episode order",
      ([h["pos"] for h in _groups[1]["lines"]], [h["pos"] for h in _groups[1]["hits"]],
       [h["pos"] for h in _groups[1]["caps"]]), ([10.0], [30.0], [1.0]))
_fac = _rt.facets(_groups, people_of=lambda h: h.get("who", []))
check("facets: counted in episodes, by source and by year",
      (_fac["sources"], [y["year"] for y in _fac["years"]]),
      ({"happened": {"episodes": 1}, "speech": {"episodes": 2}, "screen": {"episodes": 1}}, ["2024", "2025"]))
_cur = _rt.cursor_encode("kiwi|auto||30", 12)
check("cursor: round-trips its offset for the same question, and starts over for another",
      (_rt.cursor_decode("kiwi|auto||30", _cur), _rt.cursor_decode("poker|auto||30", _cur),
       _rt.cursor_decode("kiwi|auto||30", "garbage")), (12, 0, 0))


from src import thread as _thread
_TR = [
    {"observation_id": 1, "content_id": 10, "external_id": "a", "content_title": "A", "published_at": "2021-05-07",
     "extent_unit": "seconds", "start_pos": 100.0, "end_pos": 103.0, "text": "the corby doll", "speaker": "Elias"},
    {"observation_id": 2, "content_id": 10, "external_id": "a", "content_title": "A", "published_at": "2021-05-07",
     "extent_unit": "seconds", "start_pos": 900.0, "end_pos": 903.0, "text": "corby doll again", "speaker": "Dan"},
    {"observation_id": 3, "content_id": 11, "external_id": "b", "content_title": "B", "published_at": "2021-08-01",
     "extent_unit": "seconds", "start_pos": 5.0, "end_pos": 8.0, "text": "that corby doll", "speaker": "Elias"},
]
# the first chapter and reading do NOT cover the mention at 100 s; the second
# does, so "the covering span" and "the first span" give different answers
_TH = _thread.build(_TR, chapters={10: [{"start_pos": 0.0, "end_pos": 50.0, "title": "Intro"},
                                        {"start_pos": 50.0, "end_pos": 500.0, "title": "Doll talk"}]},
                    readings={10: [{"start_pos": 0.0, "end_pos": 50.0, "reading": "Hellos."},
                                   {"start_pos": 50.0, "end_pos": 500.0, "reading": "Elias brings out the doll."}]})
check("thread: counts lines and episodes, and names the first and last mention",
      (_TH["mentions"], _TH["episodes"], _TH["first"]["date"], _TH["first"]["who"], _TH["last"]["external_id"]),
      (3, 2, "2021-05-07", "Elias", "b"))
check("thread: the quiet months between first and last are filled with zeros",
      [(m["month"], m["mentions"]) for m in _TH["months"]],
      [("2021-05", 2), ("2021-06", 0), ("2021-07", 0), ("2021-08", 1)])
check("thread: a month is split by who said it",
      _TH["months"][0]["by_speaker"], {"Elias": 1, "Dan": 1})
check("thread: the biggest month is explained by the chapter and the reading its mentions fell in",
      (_TH["peaks"][0]["month"], _TH["peaks"][0]["episodes"][0]["chapter"], _TH["peaks"][0]["episodes"][0]["reading"]),
      ("2021-05", "Doll talk", "Elias brings out the doll."))
check("thread: who brings it up, most first",
      [(s["name"], s["mentions"]) for s in _TH["speakers"]], [("Elias", 2), ("Dan", 1)])
_many = [dict(_TR[0], observation_id=i, speaker=f"P{i}") for i in range(9)]
check("thread: speakers past the sixth fold into ~other, like the stats legend",
      ([s["name"] for s in _thread.build(_many)["speakers"]][-1],
       sum(s["mentions"] for s in _thread.build(_many)["speakers"])), ("~other", 9))
# Mentions at 100 and 200 fall in "Doll talk", one at 10 in "Intro", and the one
# at 900 in neither; the intro is where it was said FIRST, but the episode is
# named by the stretch holding the most.
_TR2 = _TR + [{"observation_id": 4, "content_id": 10, "external_id": "a", "content_title": "A",
               "published_at": "2021-05-07", "extent_unit": "seconds", "start_pos": 10.0, "end_pos": 12.0,
               "text": "corby doll in the intro", "speaker": "Elias"},
              {"observation_id": 5, "content_id": 10, "external_id": "a", "content_title": "A",
               "published_at": "2021-05-07", "extent_unit": "seconds", "start_pos": 200.0, "end_pos": 202.0,
               "text": "the doll again", "speaker": "Elias"}]
_TR2.sort(key=lambda r: (r["published_at"], r["start_pos"]))   # the store's order
_TH2 = _thread.build(_TR2, chapters={10: [{"start_pos": 0.0, "end_pos": 50.0, "title": "Intro"},
                                          {"start_pos": 50.0, "end_pos": 500.0, "title": "Doll talk"}]})
check("thread: a peak episode is named by the stretch holding MOST of its mentions, not the first",
      _TH2["peaks"][0]["episodes"][0]["chapter"], "Doll talk")
# Chapters and readings cut the episode differently, so each is picked by its
# OWN densest span; and a publisher's `<Untitled Chapter 1>` is not a title.
_TH3 = _thread.build(_TR2,
    # mentions at 10, 100, 200 (and 900, outside everything). The only real
    # chapter starts at 190 and holds one mention; the readings' own densest
    # span is [0,180), holding two.
    chapters={10: [{"start_pos": 0.0, "end_pos": 190.0, "title": "<Untitled Chapter 1>"},
                   {"start_pos": 190.0, "end_pos": 500.0, "title": "Doll talk"}]},
    readings={10: [{"start_pos": 0.0, "end_pos": 180.0, "reading": "Both dolls come out."},
                   {"start_pos": 180.0, "end_pos": 500.0, "reading": "Nothing about dolls."}]})
check("thread: a placeholder chapter title is not a title, and the reading follows its own spans",
      (_TH3["peaks"][0]["episodes"][0]["chapter"], _TH3["peaks"][0]["episodes"][0]["reading"]),
      ("Doll talk", "Both dolls come out."))
# Who else is in these lines (the phrase itself excluded), the quiet stretches,
# and the peak.
_TH4 = _thread.build(_TR2 + [{"observation_id": 9, "content_id": 12, "external_id": "c", "content_title": "C",
                              "published_at": "2023-02-01", "extent_unit": "seconds", "start_pos": 1.0, "end_pos": 2.0,
                              "text": "Ian brought the corby doll back", "speaker": "Elias"}],
                     names=["Ian", "Elias", "Corby", "AB"], phrase="corby doll", quiet_months=6)
check("thread: related names are the entities inside the lines, counted in episodes, the phrase excluded",
      [(r["name"], r["episodes"]) for r in _TH4["related"]], [("Ian", 1)])
check("thread: a related name must be a whole word -- Sam is not in same, Cam is not in came",
      [r["name"] for r in _thread.build(
          [dict(_TR[0], text="the same corby doll came out"), dict(_TR[2], text="Sam brought the corby doll")],
          names=["Sam", "Cam", "Ian"], phrase="corby doll")["related"]], ["Sam"])
check("thread: a quiet stretch of six months or more is named, with its length",
      _TH4["quiet"], [{"from": "2021-09", "to": "2023-02", "months": 17}])
check("thread: the peak is the month with the most lines",
      _TH4["peak"], {"month": "2021-05", "mentions": 4, "episodes": 1})
# A name that is also a word: casing decides where the transcript has any.
_TRL = [{"observation_id": i, "content_id": 10 + i, "external_id": f"e{i}", "content_title": "E",
         "published_at": "2022-01-0" + str(i + 1), "extent_unit": "seconds", "start_pos": 1.0, "end_pos": 2.0,
         "text": t, "speaker": "Elias"} for i, t in enumerate([
             "I love the Corby doll, Dan",            # love the word, in a cased line
             "We love it. Hana laughed",              # again
             "Love brought the Corby doll in",       # Love the person
             "and love, ian, the corby doll again",  # an uncased transcript: no evidence, counts
         ])]
_rel = {r["name"]: r["episodes"] for r in _thread.build(_TRL, names=["Love", "Dan", "Hana", "Ian"], phrase="corby doll")["related"]}
# The word index must find everything a substring scan would: a name of several
# words, a name with punctuation, a short name inside a longer one's line.
_TRW = [{"observation_id": i, "content_id": 20 + i, "external_id": f"w{i}", "content_title": "W",
         "published_at": "2020-01-01", "extent_unit": "seconds", "start_pos": 1.0, "end_pos": 2.0,
         "text": t, "speaker": None}
        for i, t in enumerate(["the corby doll and Dan Averin", "corby doll, said B-Man",
                               "corby doll for Hana Kells", "corby doll madness"])]
check("related: several words, punctuation and a name inside another's line are all found",
      sorted((r["name"], r["episodes"]) for r in _thread.build(
          _TRW, names=["Dan", "Dan Averin", "B-Man", "Hana Kells", "Kells", "Mad"], phrase="corby doll")["related"]),
      [("B-Man", 1), ("Dan", 1), ("Dan Averin", 1), ("Hana Kells", 1), ("Kells", 1)])
check("related: a name spelt as a word in cased lines is not credited with those lines",
      _rel.get("Love"), None)
check("related: names that are only ever names still count, and an uncased line counts by word alone",
      (_rel.get("Dan"), _rel.get("Hana"), _rel.get("Ian")), (1, 1, 1))
check("thread: nothing said is an empty thread, not an error",
      _thread.build([])["mentions"], 0)
# Episodes inside a month run forwards: the later episode here is the QUIETER
# one, so a count sort would put it first.
_TRO = [{"observation_id": i, "content_id": 20 + c, "external_id": eid, "content_title": eid.upper(),
         "published_at": day, "extent_unit": "seconds", "start_pos": float(i), "end_pos": float(i) + 1,
         "text": "the corby doll", "speaker": "Elias"}
        for i, (c, eid, day) in enumerate([(0, "early", "2021-10-14"), (0, "early", "2021-10-14"),
                                           (1, "late", "2021-10-22"),
                                           (2, "loudest", "2021-10-15"), (2, "loudest", "2021-10-15"),
                                           (2, "loudest", "2021-10-15")])]
_TRO.sort(key=lambda r: (r["published_at"], r["start_pos"]))   # the store's order
_TH_ORDER = _thread.build(_TRO)
check("thread: a month's episodes are in date order, not busiest first",
      [(e["external_id"], e["mentions"]) for e in _TH_ORDER["episodes_by_month"]["2021-10"]],
      [("early", 2), ("loudest", 3), ("late", 1)])
# ...and the peak list stays busiest first: it answers which episode carries
# this month.
check("thread: the peak list is still busiest first, which is what explains a month",
      [e["external_id"] for e in _TH_ORDER["peaks"][0]["episodes"]],
      ["loudest", "early", "late"])

# The lease holder survives a failed heartbeat and stops on a lost claim.
import threading  # noqa: E402
import time  # noqa: E402

from src import workers as _wk  # noqa: E402


class _FlakyQueue:
    def __init__(self, script):
        self.script, self.beats = list(script), 0

    def heartbeat(self, run_id):
        self.beats += 1
        step = self.script.pop(0) if self.script else True
        if step == "raise":
            raise RuntimeError("connection closed")
        return step


class _Store:
    released = 0

    def release(self):
        self.released += 1


_said = []
_stop = threading.Event()
_q = _FlakyQueue(["raise", True, True, True])
_t = threading.Thread(target=lambda: _said.append(
    _wk.hold_lease(_q, _Store(), 7, 0.3, _stop, log=_said.append)))
_t.start(); time.sleep(1.2); _stop.set(); _t.join(2)
check("hold_lease: a raising heartbeat is logged, the connection dropped, and beating goes on",
      (_q.beats >= 3, any("heartbeat failed" in str(m) for m in _said), (_said or [None])[-1]),
      (True, True, "stopped"))
_said.clear(); _stop = threading.Event()
_q = _FlakyQueue(["raise", "raise", "raise"])
_t = threading.Thread(target=lambda: _said.append(_wk.hold_lease(_q, _Store(), 7, 0.3, _stop, log=_said.append)))
_t.start(); _t.join(5); _stop.set()
check("hold_lease: three failures in a row give up, at error, saying so",
      (_q.beats, any("giving up" in str(m) for m in _said), (_said or [None])[-1]), (3, True, "gave up"))
_said.clear(); _stop = threading.Event()
_q = _FlakyQueue([False])
_t = threading.Thread(target=lambda: _said.append(_wk.hold_lease(_q, _Store(), 7, 0.3, _stop, log=_said.append)))
_t.start(); _t.join(5); _stop.set()
check("hold_lease: a lost claim ends the beat and says the result will be refused",
      (_q.beats, any("claim was lost" in str(m) for m in _said), (_said or [None])[-1]), (1, True, "lost"))


from src import sweep as _sw                                       # noqa: E402
import src.stages.retain as _retain                                # noqa: E402

# A video the row moved away from is reclaimable; an object NO row names may be
# a half-finished migration, so it is reported and kept.
_objs = {"audio/demo/a.mp4": 3_000_000_000,        # the row moved to .opus
         "audio/demo/a.opus": 120_000_000,         # current
         "audio/demo/orphan.mp4": 500_000_000}     # nothing names it
_found = {f.name: f for f in _sw.bucket_findings(
    _objs, media_keys={"audio/demo/a.opus"},
    referenced={"audio/demo/a.opus", "audio/demo/a.mp4"})}
check("sweep: the superseded video is found, at its size, and is reclaimable",
      (sorted(_found), _found["audio/demo/a.mp4"].bytes,
       _found["audio/demo/a.mp4"].safe),
      (["audio/demo/a.mp4", "audio/demo/orphan.mp4"], 3_000_000_000, True))
check("sweep: an object no row accounts for is reported and NOT reclaimable",
      _found["audio/demo/orphan.mp4"].safe, False)
check("sweep: the object a row points at is never a finding, at any size",
      _sw.bucket_findings({"audio/demo/a.opus": 999_000_000},
                          {"audio/demo/a.opus"}, {"audio/demo/a.opus"}), [])

# A running job's scratch directory has no row either: only age separates
# abandoned from in progress.
_now = 1_000_000.0
check("sweep: a file a running job is writing is spared; a stale one is not",
      [f.name for f in _sw.disk_findings(
          [("scratch/live/f.jpg", 10_000, _now - 60),
           ("scratch/dead/f.jpg", 10_000, _now - 90_000)],
          live_paths=set(), now=_now, max_age_s=24 * 3600)],
      ["scratch/dead/f.jpg"])

# Untagged images are load-bearing, and in-use is asked of docker, never
# inferred from `latest`.
check("sweep: only a superseded sha- tag goes",
      [f.name for f in _sw.docker_findings(
          [{"ref": "ghcr.io/x/api:sha-aaaaaaa", "bytes": 2_000_000_000},
           {"ref": "ghcr.io/x/api:sha-bbbbbbb", "bytes": 2_000_000_000},
           {"ref": "ghcr.io/x/api:latest", "bytes": 2_000_000_000},
           {"ref": "<none>:<none>", "bytes": 900_000_000}],
          in_use={"ghcr.io/x/api:sha-bbbbbbb"})],
      ["ghcr.io/x/api:sha-aaaaaaa"])

# The ones needing a person must not be buried among routine reclaims.
_rep = _sw.report([
    _sw.Finding("bucket", "audio/demo/a.mp4", 3_000_000_000,
                "video the row no longer points at", True),
    _sw.Finding("bucket", "audio/demo/orphan.mp4", 500_000_000,
                "no row names this object", False)])
check("sweep: the report separates what it would reclaim from what it holds",
      ("1 reclaimable, 1 held back for review" in _rep,
       "[needs a human]" in _rep), (True, True))

# `retain` must consult the bucket, not only `media_path`, or a deployment
# keeping no local copy logs success while `media_key` holds the video.
_src = pathlib.Path("src/stages/retain.py").read_text()
check("retain: the bucket is consulted before it concludes there is no media",
      (_retain.compaction.is_video_key("audio/demo/x.mp4"),
       _retain.compaction.is_video_key("audio/demo/x.opus"),
       _retain.compaction.is_video_key(None),
       _src.index("_compact_bucket(ctx)") < _src.index("no media to compact")),
      (True, False, False, True))


from src import calibration as _cal                                # noqa: E402

_TOTAL = 1462
# Mid-pass: cluster and build_prints finished, attribute 1,327 of 1,462
# through, the rest queued.
_mid = _cal.pass_state(
    "voice",
    corpus={"cluster": "2026-09-13 13:32:43",
            "build_prints": "2026-09-13 13:34:00",
            "settle_by_vote": "2026-09-12 11:09:19",
            "entity_stats": "2026-09-13 12:45:22"},
    done_since_head={"attribute": 1327}, total_content=_TOTAL,
    human_touch=None)
check("pass: a half-finished attribute reports running, with both numbers",
      [(s.stage, s.state, s.done, s.total) for s in _mid.steps],
      [("cluster", "done", 0, 0), ("build_prints", "done", 0, 0),
       ("attribute", "running", 1327, _TOTAL), ("vote_clusters", "queued", 0, 0),
       ("settle_by_vote", "queued", 0, 0), ("entity_stats", "queued", 0, 0)])
check("pass: and the pass itself is running", _mid.phase, "running")
check("pass: the clusters on screen are stamped with the pass that made them",
      _mid.clusters_as_of, "2026-09-13 13:32:43")

# A step that ran BEFORE the head is not this pass's work.
check("pass: a step that last ran before this pass began is not done",
      [s.state for s in _mid.steps if s.stage in ("settle_by_vote", "entity_stats")],
      ["queued", "queued"])
# ...and that must be the FRESHNESS rule doing the work, not the blocking rule:
# here nothing blocks, and build_prints ran before cluster regrouped the voices.
_stale = _cal.pass_state(
    "voice", corpus={"cluster": "2026-09-13 13:32:43",
                     "build_prints": "2026-09-10 08:00:00"},
    done_since_head={}, total_content=_TOTAL, human_touch=None)
# Progress through a per-content step is counted from what made it STALE, not
# from the head of the chain.
_corpus_live = {"cluster": "2026-09-13 13:32:43",
                "build_prints": "2026-09-13 16:41:07"}
check("pass: attribute's progress is measured from the prints, not the regroup",
      _cal.baseline_for(_cal.VOICE_STEPS, "attribute", _corpus_live),
      "2026-09-13 16:41:07")
check("pass: ...and the face chain measures from its own prints",
      _cal.baseline_for(_cal.FACE_STEPS, "identify_faces",
                        {"cluster_faces": "2026-09-13 04:33:07",
                         "build_faceprints": "2026-09-06 11:58:35"}),
      "2026-09-13 04:33:07")
check("pass: a chain whose inputs have never run has no baseline",
      _cal.baseline_for(_cal.VOICE_STEPS, "attribute", {}), None)

check("pass: prints older than the regroup are stale, not done",
      [(s.stage, s.state) for s in _stale.steps][:3],
      [("cluster", "done"), ("build_prints", "running"), ("attribute", "queued")])

_done = _cal.pass_state(
    "voice",
    corpus={"cluster": "2026-09-13 13:32:43", "build_prints": "2026-09-13 13:34:00",
            "vote_clusters": "2026-09-13 15:48:00",
            "settle_by_vote": "2026-09-13 15:50:00",
            "entity_stats": "2026-09-13 15:55:00"},
    done_since_head={"attribute": _TOTAL}, total_content=_TOTAL, human_touch=None)
check("pass: everything through means idle, not running",
      (_done.phase, [s.state for s in _done.steps]),
      ("idle", ["done", "done", "done", "done", "done", "done"]))

# A label made after the prints were built has not reached the archive.
_waiting = _cal.pass_state(
    "voice", corpus={"cluster": "2026-09-13 13:32:43",
                     "build_prints": "2026-09-13 13:34:00"},
    done_since_head={"attribute": _TOTAL}, total_content=_TOTAL,
    human_touch="2026-09-13 15:54:15", labels_waiting_count=7)
check("pass: a label newer than the prints is waiting, and says how many",
      (_waiting.labels_waiting, _waiting.labels_waiting_since,
       _waiting.labels_waiting_count),
      (True, "2026-09-13 15:54:15", 7))
_applied = _cal.pass_state(
    "voice", corpus={"cluster": "2026-09-13 13:32:43",
                     "build_prints": "2026-09-13 16:00:00"},
    done_since_head={"attribute": _TOTAL}, total_content=_TOTAL,
    human_touch="2026-09-13 15:54:15", labels_waiting_count=7)
check("pass: a label older than the prints has been applied and is not waiting",
      (_applied.labels_waiting, _applied.labels_waiting_count), (False, 0))

# Voice and face settle on their own clocks.
check("pass: the face chain is its own steps, not the voice ones",
      [s.stage for s in _cal.pass_state("face", {}, {}, _TOTAL, None).steps],
      ["cluster_faces", "build_faceprints", "identify_faces", "vote_clusters", "link_identities"])

# A workspace nothing has ever run: every step queued, nothing claimed done.
check("pass: an untouched workspace is queued throughout, not finished",
      [s.state for s in _cal.pass_state("voice", {}, {}, 0, None).steps],
      ["queued", "queued", "queued", "queued", "queued", "queued"])


# Paid work is counted apart from a backlog, decided in the scheduler, never in
# the client.
check("the stages that spend money are exactly analyze, readings, section_activities, content_summaries and moment_traits (trait_findings' stage)",
      sorted(e.stage for e in ENGINE
             if e.capability in _sched.PAID_CAPABILITIES),
      ["analyze", "content_summaries", "moment_traits", "readings", "section_activities"])
check("an account stop holds exactly the stages that spend money",
      _sched.PAID_STAGES, ("analyze", "content_summaries", "moment_traits", "readings", "section_activities"))
# A typo in the set would mark nothing and fail silently.
check("every paid capability is one an engine actually advertises",
      sorted(_sched.PAID_CAPABILITIES - {e.capability for e in ENGINE}), [])


# Evidence a reviewer can judge on: a turn with no words is a place to look,
# not evidence.
import src.review as _rv                                          # noqa: E402


class _Cfg:
    def __init__(self, review=None): self._r = review or {}
    def section(self, name): return self._r if name == "review" else {}


check("samples: a transcribed turn outranks a longer silent one",
      [r["external_id"] for r in _rv.rank_samples(
          [{"external_id": "silent", "words": "", "duration": 99.0},
           {"external_id": "spoken", "words": "the watch belongs here",
            "duration": 12.0}], 2)],
      ["spoken", "silent"])
# A ONE-WORD transcript is present and identifies nobody.
check("samples: a one-word turn does not count as evidence",
      [r["external_id"] for r in _rv.rank_samples(
          [{"external_id": "fragment", "words": "Would", "duration": 40.0},
           {"external_id": "sentence", "words": "your wrist bone right here",
            "duration": 9.0}], 2)],
      ["sentence", "fragment"])
# ...and among transcribed turns the longest still wins.
check("samples: among transcribed turns, the longest is first",
      [r["external_id"] for r in _rv.rank_samples(
          [{"external_id": "short", "words": "hello", "duration": 5.0},
           {"external_id": "long", "words": "a longer line", "duration": 40.0}], 2)],
      ["long", "short"])
# A silent turn is KEPT when there is nothing better: showing nothing is worse
# than showing where to listen.
check("samples: silent turns are kept when there is nothing better",
      len(_rv.rank_samples(
          [{"external_id": "a", "words": "", "duration": 9.0},
           {"external_id": "b", "words": "", "duration": 4.0}], 2)), 2)
check("samples: never more than asked for",
      len(_rv.rank_samples(
          [{"external_id": str(i), "words": "x", "duration": float(i)}
           for i in range(10)], 3)), 3)

check("samples: the count comes from config, not a literal in the code",
      (_rv.clips_for(_Cfg()), _rv.clips_for(_Cfg({"clips": 9}))),
      (_rv.DEFAULT_CLIPS, 9))
check("samples: an explicit argument still wins, and zero is refused",
      (_rv.clips_for(_Cfg({"clips": 9}), 2), _rv.clips_for(_Cfg({"clips": 0}))),
      (2, 1))


# A contested cluster brings each side's own evidence: two clips from the whole
# cluster can both come from the SAME side.
class _MixedStore(_QueueStore):
    """One cluster whose named part is split 55/45, under `MIXED_BELOW`."""
    def cluster_settled(self, modality="voice", only=None):
        # Dan is 25% of the cluster (over MIN_GUESS_BASIS, so offered), 0.55 of
        # the NAMED part (under MIXED_BELOW, so contested); 80% named is under
        # `settled_above`, so the cluster is still asked about.
        return {7: {"total_s": 3600.0, "settled_s": 2880.0, "people": 2,
                    "top_name": "Dan", "top_share": 0.55, "top_secs": 900.0}}


_mixed_rows = _review.queue(_MixedStore({7: [(1, 0.52), (2, 0.48)]}),
                            _QueueCfg(), top=5, modality="voice")
_m = next((r for r in _mixed_rows if r["cluster_id"] == 7), None)
check("review: a contested cluster is marked as one", bool(_m and _m["mixed"]), True)
check("review: ...and brings BOTH names, with their own turns",
      [(s["name"], s["samples"][0]["words"]) for s in (_m or {}).get("sides", [])],
      [("Dan", "the longer thing Dan said"),
       ("Elias", "the thing Elias said")])
# ...and ONLY for a contested one: two extra reads per cluster buy nothing on a
# cluster that is one person with a tail.
_plain = next((r for r in _review.queue(_QueueStore({49: [(1, 0.9)]}),
                                        _QueueCfg(), top=5, modality="voice")
               if r["cluster_id"] == 49), None)
check("review: a cluster that is one person carries no sides",
      (bool(_plain), (_plain or {}).get("mixed"), (_plain or {}).get("sides")),
      (True, False, []))


# "don't learn" is modality-agnostic, and its copy must be too.
_review_tsx = pathlib.Path("console/src/screens/Review.tsx").read_text()
check("review: the don't-learn control names the modality it is shown on",
      ('Don’t learn a voice from these turns' in _review_tsx,
       'Don’t learn a face from these frames' in _review_tsx),
      (True, True))
# Only `human` teaches a print: if the atypical method reached
# `labelled_vectors`, the control would be decoration.
_lv = pathlib.Path("src/adapters/postgres_store.py").read_text()
_lv = _lv[_lv.index("def labelled_vectors"):][:900]
check("prints learn from `human` only, never from an atypical label",
      ("a.method='human'" in _lv, "human_atypical" in _lv), (True, False))


# A hold on the SOURCE, not on a unit: a refused address is refused for the
# whole archive at once.
class _FailStore:
    def __init__(self, rows): self._rows = rows
    def failed_runs(self): return self._rows


class _SrcCfg:
    def __init__(self, **kw): self._kw = kw
    def section(self, name): return self._kw if name == "scheduler" else {}


_many = [("2026-09-13 10:0%d:00" % (i % 10), i) for i in range(12)]
_rows = [(cid, "ingest", 5, when) for when, cid in _many]
# `now` is pinned: the hold EXPIRES, so a past-dated fixture would stop being a
# hold. Newest failure 10:09 + the default 1800s window = 10:39, so 10:30 is
# inside it.
from datetime import datetime as _dt_src                              # noqa: E402
_SRC_NOW = _dt_src(2026, 9, 13, 10, 30)
_held = _sched.source_cooling(_FailStore(_rows), _SrcCfg(source_fail_contents=10),
                              now=_SRC_NOW)
# `.get`, not `[...]`: a check that raises takes the checks after it with it
_ing = _held.get("ingest")
check("source: enough contents failing one stage is a hold on the source",
      (sorted(_held), _ing[1] if _ing else None), (["ingest"], 11))
# The probe is the content waiting LONGEST, so the queue drains in order.
check("source: the content waiting longest is the probe",
      _ing[0] if _ing else None, _many[0][1])
# A handful of failures is not a source problem.
check("source: a few failures do not hold the source",
      _sched.source_cooling(_FailStore(_rows[:3]),
                            _SrcCfg(source_fail_contents=10), now=_SRC_NOW), {})
# Off by configuration, for a deployment whose source really is per-content
# flaky.
check("source: zero disables it outright",
      _sched.source_cooling(_FailStore(_rows), _SrcCfg(source_fail_contents=0),
                            now=_SRC_NOW), {})
# Failures on DIFFERENT stages are different problems and must not add up.
_mixed = [(i, "ingest" if i % 2 else "transcribe", 5, "2026-09-13 10:00:00")
          for i in range(12)]
check("source: stages are held separately, never pooled",
      sorted(_sched.source_cooling(_FailStore(_mixed),
                                   _SrcCfg(source_fail_contents=10), now=_SRC_NOW)), [])
# And it LETS GO: every consumer checks membership, so a hold that never
# expires stops fetching until a restart.
check("source: the hold expires once the retry window passes",
      _sched.source_cooling(_FailStore(_rows), _SrcCfg(source_fail_contents=10),
                            now=_dt_src(2026, 9, 13, 10, 40)), {})
# the boundary, from both sides of one second
check("source: and it stands right up to the moment it does not",
      (bool(_sched.source_cooling(_FailStore(_rows), _SrcCfg(source_fail_contents=10),
                                  now=_dt_src(2026, 9, 13, 10, 38, 59))),
       bool(_sched.source_cooling(_FailStore(_rows), _SrcCfg(source_fail_contents=10),
                                  now=_dt_src(2026, 9, 13, 10, 39, 1)))),
      (True, False))
# the expiry reads the config, not a constant
check("source: source_retry_s sets how long it stands",
      bool(_sched.source_cooling(_FailStore(_rows),
                                 _SrcCfg(source_fail_contents=10, source_retry_s=7200),
                                 now=_dt_src(2026, 9, 13, 11, 30))),
      True)


# The by-cluster queue refetches when you come back to it: an invalidated
# cache does not re-render a component that never asks again.
_rv_tsx = pathlib.Path("console/src/screens/Review.tsx").read_text()
check("review: switching view refetches the cluster queue",
      "useEffect(load, [load, view])" in _rv_tsx, True)
# ...and `view` has to be declared before `load` reads it, or the module is a
# temporal-dead-zone crash.
check("review: the view state is declared before the effect that depends on it",
      _rv_tsx.index("const [view, setView]") < _rv_tsx.index("const load = useCallback"),
      True)
# The invalidation is a PREFIX match, so one call clears both queues.
_api_ts = pathlib.Path("console/src/lib/api.ts").read_text()
check("review: a verdict drops both queues, not just the one it came from",
      ("k.startsWith(prefix)" in _api_ts,
       'invalidate(`/api/${ws}/admin/review`)' in _api_ts), (True, True))


# "Apply my labels now" starts the print stages and lets staleness carry the
# rest: queueing the chain here would be a second copy of `after`.
_mgmt = pathlib.Path("src/management.py").read_text()
_apply = _mgmt[_mgmt.index("def admin_apply_labels"):][:2200]
# Read the loop's TUPLE, not a literal call the loop never writes: that is the
# only way a stage would actually be added.
_started = re.search(r"for stage in \(([^)]*)\):", _apply)
check("apply: it starts the print stages and nothing downstream",
      sorted(x.strip().strip('"') for x in (_started.group(1) if _started
             else "").split(",") if x.strip()),
      ["build_faceprints", "build_prints"])
# `cluster` regroups after DIARIZE, not after labels: starting it here would
# renumber every cluster under the operator mid-session.
check("apply: it never starts the regroup",
      '"cluster"' in _apply, False)
# build_prints is what refreshes attribute, so starting the print is sufficient.
check("apply: attribute really does follow the prints",
      ("attribute" in dependents("build_prints"),
       "label" in AFTER["build_prints"]), (True, True))


from src import person as _pp                                        # noqa: E402


class _Ent:
    def __init__(self, id, name, meta=None, override=None):
        self.id, self.name, self.metadata, self.gallery_override = id, name, meta or {}, override


# Named in 5 episodes, 90 min, all after the last pass: enough evidence, no
# print yet. The era must read PENDING, not "below floor" and not "none".
_lab = [(7, "2024-03-01", 60.0 * 87), (7, "2021-06-01", 60.0 * 3)]
_eras = _pp.eras_for(7, _lab, prints=[], bucket=3, floor=300.0, forced=False,
                     prints_built_at="2026-09-14 06:05:02",
                     newest_label_at="2026-09-14 06:24:44")
check("person: enough evidence and no print yet reads as pending a pass",
      [(e.era, e.state) for e in _eras],
      [("2019-2021", "below_floor"), ("2022-2024", "pending")])
# after the pass: the 2024 era is printed, the thin one is still under the floor
check("person: after the pass the era with a print says so",
      [e.state for e in _pp.eras_for(7, _lab, prints=[(7, "2022-2024")], bucket=3,
                                     floor=300.0, forced=False,
                                     prints_built_at="2026-09-14 08:00:00",
                                     newest_label_at="2026-09-14 06:24:44")],
      ["below_floor", "printed"])
# A forced override: the floor still exists, this person is admitted under it,
# and the state says a decision was taken.
check("person: a forced override turns below-floor into forced, nothing else",
      [e.state for e in _pp.eras_for(7, _lab, prints=[], bucket=3, floor=300.0,
                                     forced=True, prints_built_at=None,
                                     newest_label_at=None)],
      ["forced", "pending"])
check("person: another entity's labels are not this person's",
      _pp.eras_for(8, _lab, prints=[], bucket=3, floor=300.0, forced=False,
                   prints_built_at=None, newest_label_at=None), [])

# WHY the gallery refuses someone: the failing clause, not the verdict.
_g = {"min_appearances": 3, "min_total_extent": 300, "rule": "all"}
_ninja = _pp.gallery_reason({"gallery_override": None, "appearances": 1,
                             "extent": 3206.5}, _g)
check("person: the gallery reason names the clause that fails",
      (_ninja.state, _ninja.how, _ninja.failing), ("out", "rule", ["appearances 1 < 3"]))
check("person: under rule any, one passing clause is enough",
      _pp.gallery_reason({"gallery_override": None, "appearances": 1, "extent": 3206.5},
                         {**_g, "rule": "any"}).state, "in")
check("person: an override is reported as an override, whichever way it goes",
      [(_pp.gallery_reason({"gallery_override": v, "appearances": 0, "extent": 0}, _g).state,
        _pp.gallery_reason({"gallery_override": v, "appearances": 0, "extent": 0}, _g).how)
       for v in (True, False)],
      [("in", "override"), ("out", "override")])
# The reason mirrors `gallery.qualifies` clause for clause; this catches drift.
from src import gallery as _gal                                      # noqa: E402
# `type` is in the product so the drift check sees the clause that excludes a
# type absolutely.
_rows = [{"gallery_override": o, "appearances": a, "extent": e, "type": t}
         for o in (None, True, False) for a in (0, 2, 3, 9)
         for e in (0.0, 299.0, 300.0, 5000.0) for t in ("person", "caller")]
_gk = {**_g, "exclude_types": ["caller"]}
check("person: the stated reason never disagrees with gallery.qualifies",
      [r for r in _rows if (_pp.gallery_reason(r, _gk).state == "in") != _gal.qualifies(r, _gk)],
      [])
check("person: ...including the clause that excludes a kind whatever the numbers say",
      [(_pp.gallery_reason({"type": "caller", "gallery_override": True,
                            "appearances": 9, "extent": 9000.0}, _gk).state,
        _pp.gallery_reason({"type": "caller", "gallery_override": True,
                            "appearances": 9, "extent": 9000.0}, _gk).how)],
      [("out", "kind")])
check("person: ...and it names the kind as the reason, so the page can say why",
      _pp.gallery_reason({"type": "caller", "gallery_override": None,
                          "appearances": 9, "extent": 9000.0}, _gk).failing,
      ["callers never enter the gallery"])
check("person: ...under rule any as well",
      [r for r in _rows if (_pp.gallery_reason(r, {**_gk, "rule": "any"}).state == "in")
                        != _gal.qualifies(r, {**_gk, "rule": "any"})], [])

# build_prints honours the exception and SAYS so in the run log.
_bp = pathlib.Path("src/stages/build_prints.py").read_text()
check("build_prints: the floor is skipped for a forced entity, and the log says FORCED",
      ("print_floor_override" in _bp, "k[0] not in forced" in _bp, "FORCED" in _bp),
      (True, True, True))


# The Inspector is composed from the queue's own reads, so it cannot say
# something the queue would not.
class _InspectStore(_MixedStore):
    def cluster_stats(self, floor=60.0, modality="voice"):
        return [(c, 3600.0, 4, 100) for c in sorted(self._plan)]
    def cluster_verdicts(self, modality, verdict):
        return {7: "two people"} if verdict == "split" else {}


_ic = _review.one_cluster(_InspectStore({7: [(1, 0.52), (2, 0.48)]}), _QueueCfg(), 7, "voice")
check("inspector: a contested cluster is marked mixed and brings both sides",
      (_ic["mixed"], [x["name"] for x in _ic["sides"]]), (True, ["Dan", "Elias"]))
check("inspector: the hours come from what is actually settled, not a guess",
      (_ic["hours"], _ic["works"], _ic["turns"]), (1.0, 4, 100))
check("inspector: a verdict a person gave is surfaced",
      _ic["verdict"], "split")
check("inspector: the prints' vote rides along with its rivals",
      (_ic["vote"] is not None, "rivals" in (_ic["vote"] or {})), (True, True))


class _PlainStore(_QueueStore):
    def cluster_stats(self, floor=60.0, modality="voice"):
        return [(c, 3600.0, 4, 100) for c in sorted(self._plan)]
    def cluster_verdicts(self, modality, verdict):
        return {}


_pc = _review.one_cluster(_PlainStore({49: [(1, 0.9)]}), _QueueCfg(), 49, "voice")
check("inspector: a cluster that is one person carries no sides and no verdict",
      (_pc["mixed"], _pc["sides"], _pc["verdict"]), (False, [], None))
# Cluster ids are renumbered by every pass: a stale link is ordinary.
check("inspector: an id nothing carries is None, not an empty cluster",
      _review.one_cluster(_PlainStore({49: [(1, 0.9)]}), _QueueCfg(), 10551, "voice"), None)


# Every sample carries the reach of a label scoped to ITS episode, so a card
# can offer "them, here" as well as "them, everywhere".
class _ReachStore:
    def __init__(self): self.calls = []
    def cluster_reach_in(self, cluster_id, content_id, modality="voice"):
        self.calls.append((cluster_id, content_id))
        return {"secs": 10.0 * content_id, "turns": content_id}


_rs = _ReachStore()
_with = _review.attach_here(_rs, 7, [
    {"external_id": "a", "content_id": 3, "start_pos": 1.0},
    {"external_id": "b", "content_id": 5, "start_pos": 2.0},
    {"external_id": "c", "content_id": 3, "start_pos": 9.0},   # same episode as the first
], "voice")
check("reach: each sample carries this cluster's reach in its own episode",
      [(x["content_id"], x["here"]) for x in _with],
      [(3, {"secs": 30.0, "turns": 3}), (5, {"secs": 50.0, "turns": 5}),
       (3, {"secs": 30.0, "turns": 3})])
# one count per DISTINCT episode, not per sample
check("reach: one read per distinct episode, not per sample",
      _rs.calls, [(7, 3), (7, 5)])
# a sample with no content id is left alone rather than crashing the page
check("reach: a sample without a content id is passed through with here=None",
      _review.attach_here(_ReachStore(), 7, [{"external_id": "z", "start_pos": 0.0}])[0]["here"],
      None)
check("reach: nothing else on the sample changes",
      {k: v for k, v in _with[0].items() if k != "here"},
      {"external_id": "a", "content_id": 3, "start_pos": 1.0})


# A stage on HOLD is never offered: not by the host planner, the engine plan or
# acquisition, and status() reports it as the reason nothing moves.
class _HoldStore:
    """One content; every dependency of `attribute` and `transcribe` done long
    ago, so both would be offered unless held."""
    workspace_slug = "demo"
    def all_content_ids(self): return [1]
    def list_sources(self, include_paused=True): return []
    def content_types(self): return {1: "episode"}
    def completed_runs(self):
        # ingest re-ran AFTER transcribe/diarize, so both engine units are stale
        # and offered; attribute is older than build_prints, so it is too.
        return [(1, "ingest", "2026-09-03 00:00:00"), (1, "transcribe", "2026-09-01 00:00:01"),
                (1, "diarize", "2026-09-01 00:00:01"), (1, "segment", "2026-09-01 00:00:02"),
                (None, "build_prints", "2026-09-02 00:00:00"),
                (1, "attribute", "2026-09-01 00:00:03")]
    def failed_runs(self): return []
    def content_ids_with_evidence(self, kind): return {1}
    def latest_human_touch(self, m): return None
    def list_requests(self, *a, **k): return []
    def get_request(self, *a, **k): return None
    def get_content(self, cid): return None
    def titles_for(self, ids):
        # `_by_content` reads a record per id, not a string
        return {i: {"title": f"content {i}", "external_id": f"ext{i}"} for i in ids}
    def workspace_metadata(self): return {}


_hs = _HoldStore()
_offered = [w.stage for w in Scheduler(_hs).host_ready()]
check("hold: without a hold, the stale attribute unit is offered",
      "attribute" in _offered, True)
check("hold: with attribute held, it is not -- and nothing else changes",
      [w.stage for w in Scheduler(_hs, holds={"attribute"}).host_ready()],
      [w for w in _offered if w != "attribute"])
check("hold: status() names the holds, so the page can say why nothing moves",
      Scheduler(_hs, holds={"attribute", "cluster"}).status()["holds"],
      ["attribute", "cluster"])
# The engine plan honours it too, whatever an engine advertises.
_eng = lambda holds: {u.stage for u in Scheduler(_hs, holds=holds).engine_plan()[0]}  # noqa: E731
_base = _eng(set())
# The unit must be OFFERED when unheld, or "gone when held" proves nothing.
check("hold: the stale engine unit is offered when nothing is held",
      "transcribe" in _base, True)
check("hold: a held engine stage is never offered to an engine",
      _eng({"transcribe"}), _base - {"transcribe"})


# ...and acquisition: unheld there is exactly one fetch to do.
class _FetchStore(_HoldStore):
    def completed_runs(self): return []                      # never fetched
    def list_requests(self, *a, **k): return [{"id": 9}]
    def get_request(self, rid):
        return {"id": 9, "capabilities": ["transcription"], "content_ids": [1], "params": {}}
    def get_content(self, cid):
        # a REAL Content, so every attribute the fetch path reads is present
        from src.models import Content as _Content
        return _Content(id=1, type="episode", external_id="ext1", title="T",
                        published_at=None, extent=100.0, extent_unit="seconds",
                        uri="u://1", media_path=None, media_key=None)


_fs = _FetchStore()
check("hold: unheld, the missing media is fetched",
      [(w.stage, w.content_id) for w in Scheduler(_fs).acquisition_ready()],
      [("ingest", 1)])
check("hold: a held ingest fetches nothing",
      Scheduler(_fs, holds={"ingest"}).acquisition_ready(), [])


# A gate must watch every modality its stage acts on.
class _TouchStore:
    def __init__(self, touches): self._t = touches
    def latest_human_touch(self, modality): return self._t.get(modality)


_voice_only = _TouchStore({"voice": "2026-09-14 13:00:00", "face": "2026-09-06 11:00:00"})
_s1 = Scheduler(_voice_only)
check("gate: a voice touch releases a stage watching both",
      _s1._human_touched_since(["voice", "face"], "2026-09-12 11:09:19"), True)
# ...and the single-modality form still means exactly that one.
check("gate: watching only face is not released by a voice touch",
      Scheduler(_voice_only)._human_touched_since("face", "2026-09-12 11:09:19"), False)
check("gate: a touch OLDER than the last run does not release it",
      Scheduler(_voice_only)._human_touched_since(["voice", "face"],
                                                  "2026-09-14 18:00:00"), False)
check("gate: no touch at all in any watched modality holds the stage",
      Scheduler(_TouchStore({}))._human_touched_since(["voice", "face"],
                                                      "2026-09-12 11:09:19"), False)
# The config must keep naming both, or the fix is undone by a value.
_sbv = _cfg_mod.load("config.yaml").section("scheduler")["corpus_settle"]["settle_by_vote"]
check("gate: settle_by_vote watches both modalities it settles",
      sorted(_sbv["modality"]), ["face", "voice"])
# ...and has a ceiling: `attribute` lands per content through a whole pass, so
# the quiet window may never be met.
check("gate: settle_by_vote cannot be starved forever",
      _sbv["max_stale_s"] > 0, True)


from src import guide as _guide                                     # noqa: E402

_people = [
    {"name": "Zach", "gain_hours": 3.5, "clusters": [{"cluster_id": 1, "content_count": 20},
                                                     {"cluster_id": 2, "content_count": 28}]},
    {"name": "Ninja", "gain_hours": 0.9, "clusters": [{"cluster_id": 3, "content_count": 1}]},
    {"name": "Sam Sayer", "gain_hours": 0.7, "clusters": [{"cluster_id": 4, "content_count": 2}]},
]
_rows = [{"cluster_id": 7, "hours": 0.43, "mixed": True, "named_mostly": "Elias",
          "rivals": [{"name": "Harun"}]},
         {"cluster_id": 8, "hours": 2.0, "mixed": False, "named_mostly": "Dan", "rivals": []}]
_turns = [{"content_id": 5, "external_id": "e", "title": "T", "cluster_id": 9,
           "start_pos": 10.0, "duration": 30.0, "words": "hello"}]
_p = _guide.plan(_people, _rows, _turns, labels_waiting=7, clusters_as_of="2026-09-14 13:32:43")
_by = {s["kind"]: s for s in _p["steps"]}
check("plan: steps come in value order and end with apply",
      [s["kind"] for s in _p["steps"]], ["batch", "contested", "guests", "turns", "apply"])
# A person in one or two episodes is a GUEST, named at the episode level.
check("plan: recurring people are a batch, one-or-two-episode people are guests",
      ([r["name"] for r in _by["batch"]["items"]], [r["name"] for r in _by["guests"]["items"]]),
      (["Zach"], ["Ninja", "Sam Sayer"]))
check("plan: only MIXED clusters are contested, with both names",
      [(c["cluster_id"], c["names"]) for c in _by["contested"]["items"]],
      [(7, ["Elias", "Harun"])])
check("plan: hours add up per step",
      (_by["batch"]["hours"], _by["guests"]["hours"], _by["contested"]["hours"]),
      (3.5, 1.6, 0.4))
check("plan: apply carries what is waiting, and the pass the clusters came from",
      (_by["apply"]["count"], _p["clusters_as_of"]), (7, "2026-09-14 13:32:43"))
check("plan: a turn carries its cluster so a verdict can be scoped",
      _by["turns"]["items"][0]["cluster_id"], 9)
# Capped: thirteen people -> twelve shown.
_many = [{"name": f"P{i}", "gain_hours": 1.0, "clusters": [{"cluster_id": i, "content_count": 9}]}
         for i in range(13)]
check("plan: each step shows at most twelve items but counts them all",
      (len(_guide.plan(_many, [], [], 0, None)["steps"][0]["items"]),
       _guide.plan(_many, [], [], 0, None)["steps"][0]["count"]), (12, 13))
# A batch row carries its EVIDENCE: the clusters a confirm would name, capped
# at six, the rest counted.
_ev_people = [{"name": "Elias", "gain_hours": 8.0, "clusters": [
    {"cluster_id": 100 + i, "hours": 1.0 - i / 10, "content_count": 5 + i, "share": 0.9, "score": 0.61,
     "sample": {"external_id": f"x{i}", "title": "T", "start_pos": 7.0, "duration": 4.0,
                "words": "the thing said", "url": "u"},
     **({"crops": [{"url": "c", "external_id": f"x{i}", "track": 1, "start_pos": 7.0}]} if i == 0 else {})}
    for i in range(8)]}]
_evb = _guide.plan(_ev_people, [], [], 0, None)["steps"][0]["items"][0]
check("plan: a batch row shows six clusters as evidence and counts the rest",
      ([e["cluster_id"] for e in _evb["evidence"]], _evb["more"]), ([100, 101, 102, 103, 104, 105], 2))
check("plan: each evidence cluster is a reference -- reach, vote, and the sample with its words",
      (_evb["evidence"][1]["hours"], _evb["evidence"][1]["episodes"], _evb["evidence"][1]["share"],
       _evb["evidence"][1]["score"], _evb["evidence"][1]["sample"]["words"], _evb["evidence"][1]["sample"]["start_pos"]),
      (0.9, 6, 0.9, 0.61, "the thing said", 7.0))
check("plan: a face cluster's crops ride along; a cluster without any says so with an empty list",
      ([k["url"] for k in _evb["evidence"][0]["crops"]], _evb["evidence"][1]["crops"]), (["c"], []))
# The batch row must open the cluster and the moment, not just the person.
_guide_tsx = pathlib.Path("console/src/screens/Guide.tsx").read_text()
_ev_fn = _guide_tsx[_guide_tsx.index("function Evidence("):]
check("guide screen: the evidence under a batch row references the cluster, the moment, and shows crops for a face",
      ('kind: "cluster", id: e.cluster_id, modality' in _ev_fn,
       'kind: "moment", externalId: e.sample.external_id' in _ev_fn,
       'className="crop"' in _ev_fn,
       "rows={p.evidence} more={p.more}" in _guide_tsx),
      (True, True, True, True))
# A batch confirm teaches the print from every cluster, so the row must be able
# to hold some out ("these are them, do not learn this one").
_batch_fn = _guide_tsx[_guide_tsx.index("function Batch("):_guide_tsx.index("function Evidence(")]
check("guide screen: a batch confirm splits the clusters -- the kept ones teach, the held ones are named without teaching",
      ("const hold = p.cluster_ids.filter((id) => noLearn.has(id));" in _batch_fn,
       "const teach = p.cluster_ids.filter((id) => !noLearn.has(id));" in _batch_fn,
       # ...and each says which clustering generation the plan showed
       "api.labelMany(ws, teach, p.name, modality, true, generation)" in _batch_fn,
       "api.labelMany(ws, hold, p.name, modality, false, generation)" in _batch_fn),
      (True, True, True, True))
check("guide screen: every evidence row carries the don't-learn modifier, wired to the row's own cluster",
      ("onChange={() => onToggle(e.cluster_id)}" in _ev_fn,
       'checked={noLearn?.has(e.cluster_id) ?? false}' in _ev_fn,
       "noLearn={noLearn} onToggle={toggle}" in _batch_fn),
      (True, True, True))
check("guide screen: the clusters the plan did not show are said to be taught, not left to inference",
      "confirmed and taught unseen" in _guide_tsx, True)

_insp_tsx = pathlib.Path("console/src/components/Inspector.tsx").read_text()
check("inspector: the person panel reviews and reports the modality the operator is in, never a fixed 'voices'",
      ('to={{ screen: "review", modality }}>Review {plural}' in _insp_tsx,
       'modality: "voice" }}>Review voices' in _insp_tsx,
       "api.personReport(ws, name, modality)" in _insp_tsx),
      (True, False, True))
_css = pathlib.Path("console/src/index.css").read_text()
check("inspector: an open reference is drawn in the accent, not in the ink meant for an accent fill",
      (".ref-on{text-decoration-color:var(--accent); color:var(--accent)}" in _css,
       "color:var(--accent-ink)}" in _css[_css.index(".ref:hover"):_css.index(".ref:hover") + 120]),
      (True, False))

# A stage whose sibling input just FAILED must not run on it: the ledger still
# holds that sibling's last SUCCESS, from the old media.
import src.scheduler as _sched_mod                                   # noqa: E402

_recut_runs = [(1, "ingest", "2026-09-15 13:54:00"), (1, "transcribe", "2026-09-15 14:12:08"),
               (1, "diarize", "2026-09-09 02:00:00"),          # last SUCCESS, old media
               (1, "segment", "2026-09-09 02:05:00")]
_recut_store = _SchedStore(_recut_runs, content_ids=(1,))
_offered = lambda failing: {w.stage for w in Scheduler(_recut_store).host_ready({}, failing=failing)}  # noqa: E731
check("planner: with diarize broken, nothing downstream of it is offered",
      "segment" in _offered({(1, "diarize")}), False)
check("planner: with nothing failing, the same unit IS offered -- the staleness rule is untouched",
      "segment" in _offered(set()), True)
# The failing stage's own retry is `cooling_off`'s decision, not this one.
check("planner: a stage failing does not stop ITS OWN work being planned elsewhere",
      _offered({(1, "diarize")}) == _offered(set()) - {"segment"} or
      "segment" not in _offered({(1, "diarize")}), True)
# A CORPUS dependency is keyed (None, stage), a content one by id.
check("planner: a failure on ANOTHER content does not hold this one back",
      "segment" in _offered({(2, "diarize")}), True)


# `failed_runs` counts failures SINCE the last success, so a zero there is a
# stage that recovered.
class _FailStore:
    def __init__(self, rows): self._rows = rows
    def failed_runs(self): return self._rows


check("planner: failing_now is the stages broken RIGHT NOW, not everything that ever failed",
      _sched_mod.failing_now(_FailStore([
          (1, "diarize", 2, "2026-09-15 14:12:10"),      # failed twice since it worked
          (1, "transcribe", 0, "2026-09-01 00:00:00"),   # failed once long ago, then recovered
          (None, "cluster", 1, "2026-09-15 15:00:00"),   # a corpus stage, keyed None
      ])),
      {(1, "diarize"), (None, "cluster")})

# The corpus lane takes a corpus unit first, or it spends the pass on content
# units the other lane could take.
import src.workers as _wk2                                           # noqa: E402
from src.scheduler import Work as _Work                             # noqa: E402
import inspect as _insp                                             # noqa: E402


class _LaneSched:
    def __init__(self, units): self._u = units
    def host_ready(self, cooling, failing=None): return list(self._u)


def _pick(units, corpus, attempted=()):
    """The selection rule of pass_once, lifted verbatim; the source is asserted
    below to still contain it."""
    ready = [w for w in _LaneSched(units).host_ready({})
             if (w.stage, w.content_id) not in attempted
             and (corpus or w.content_id is not None)]
    return next((w for w in ready if corpus and w.content_id is None),
                ready[0] if ready else None)


_units = [_Work("attribute", 1), _Work("attribute", 2), _Work("settle_by_vote", None)]
check("lane: the corpus lane picks the corpus unit even when content units come first",
      _pick(_units, corpus=True).stage, "settle_by_vote")
check("lane: the content lane never takes a corpus unit",
      _pick(_units, corpus=False).stage, "attribute")
check("lane: with no corpus unit ready the corpus lane helps with content",
      _pick([_Work("attribute", 1)], corpus=True).stage, "attribute")
_src_pass = pathlib.Path("src/workers.py").read_text()
check("lane: pass_once really prefers a corpus unit on the corpus lane",
      "if corpus and w.content_id is None" in _src_pass, True)



print("=== the rate limiter (#1148) ===")
from src.serving import Buckets as _Buckets

# A burst is spent, then refused, then refilled: exact values, because "some
# requests were refused" is true of a limiter that refuses everything.
_b = _Buckets(per_minute=60, burst=3)          # one token a second, three held
_t = 1000.0
check("rate limit: the burst is spendable at once",
      [_b.take("a", _t) for _ in range(3)], [0.0, 0.0, 0.0])
_wait = _b.take("a", _t)
check("rate limit: the next one is refused, and says how long to wait",
      (round(_wait, 3), _wait > 0), (1.0, True))
check("rate limit: waiting exactly that long is enough, and no longer",
      (_b.take("a", _t + 0.999) > 0, _b.take("a", _t + 1.0)), (True, 0.0))
# One caller's spending must not refuse another.
check("rate limit: a second caller has their own allowance",
      [_Buckets(60, 3).take(k, _t) for k in ("a", "b")] + [_b.take("b", _t)],
      [0.0, 0.0, 0.0])
# ONE bucket idle for a day holds `burst` and not a token more.
_idle = _Buckets(per_minute=60, burst=3)
_idle.take("a", _t)
check("rate limit: it never refills past the burst, however long the wait",
      [_idle.take("a", _t + 86400) for _ in range(4)], [0.0, 0.0, 0.0, 1.0])
# 0 per minute is the documented off switch, not a limit of zero.
check("rate limit: per_minute 0 lets everything through",
      [_Buckets(0, 3).take("a", _t) for _ in range(50)], [0.0] * 50)
# The key space is whatever the internet sends, so it is capped, evicting the
# LEAST RECENTLY seen: that can only grant extra allowance, never deny.
_cap = _Buckets(60, 1, max_keys=4)
for i in range(20):
    _cap.take(f"ip-{i}", _t)
check("rate limit: the map stays bounded whatever is thrown at it",
      (len(_cap._at), "ip-19" in _cap._at, "ip-0" in _cap._at), (4, True, False))

# A cap on expensive work IN FLIGHT, from every caller together: the
# per-caller limit exempts a site's own server.
import asyncio as _aio                                   # noqa: E402
from starlette.requests import Request as _Req           # noqa: E402
from starlette.responses import Response as _Resp        # noqa: E402
import src.service as _svc                               # noqa: E402
from src import serving as _serving_b                    # noqa: E402


async def _two_at_once():
    bh = _serving_b.Bulkhead(1, 0.15)
    got = await _aio.gather(bh.enter(), bh.enter())
    bh.leave()
    third = await bh.enter()
    return sorted(got), third, bh.busy


check("bulkhead: one slot, two at once: one computes, the other is refused after the wait; a freed slot is taken",
      _aio.run(_two_at_once()), ([False, True], True, 1))


def _req(path):
    return _Req({"type": "http", "method": "GET", "path": path, "headers": [], "query_string": b""})


async def _through_middleware(path, n):
    async def slow(_request):
        await _aio.sleep(0.4)
        return _Resp("ok")
    return sorted(r.status_code for r in await _aio.gather(
        *(_svc.costly_bulkhead(_req(path), slow) for _ in range(n))))


_real_bh = _svc._bulkhead
_svc._bulkhead = _serving_b.Bulkhead(1, 0.1)
try:
    check("bulkhead: through the middleware, a costly read past the cap is a quick 503 with Retry-After",
          _aio.run(_through_middleware("/api/demo/search", 2)), [200, 503])
    check("bulkhead: a cheap read is never held by it",
          _aio.run(_through_middleware("/api/demo/catalogue", 3)), [200, 200, 200])
    check("bulkhead: nor the operator's or the engines' traffic",
          [_svc.is_costly(p) for p in ("/api/demo/admin/search", "/api/dispatch/demo/jobs", "/api/demo/thread")],
          [False, False, True])
finally:
    _svc._bulkhead = _real_bh

# The stats engine takes the word_count rollup for exactly the shapes it
# answers, and the live query for every other.
from src import stats as _stats_wc                        # noqa: E402


class _WCStore:
    def __init__(self, built="2026-09-23 10:00:00"):
        self.built, self.asked, self.live = built, [], 0
    def word_counts_built_at(self): return (self.built, False)
    def word_count_series(self, term, by, who=None, conditions=None, limit=20):
        self.asked.append((term, by, who, conditions)); return [{"key": "2025", "label": "2025", "n": 4.0}]
    def stat_series(self, **kw):
        self.live += 1
        row = {"key": "2025", "label": "2025", "n": 4.0}
        return [dict(row, series="Nate", series_label="Nate")] if kw.get("split") else [row]
    def frequency_counts(self, *a, **k): return None


def _route(conditions, by="year", split=None, built="2026-09-23 10:00:00"):
    st = _WCStore(built)
    spec = {"metric": "term", "by": by, "conditions": conditions}
    if split:
        spec["split"] = split
    _stats_wc.run(st, spec)
    return ("rollup" if st.asked else "live") if not (st.asked and st.live) else "both"


_p = {"field": "what", "op": "is", "value": "pizza"}
check("word_count route: a word by year, by recording, by speaker -- off the rollup",
      [_route(_p, by) for by in ("year", "content", "speaker")], ["rollup", "rollup", "rollup"])
check("word_count route: with one speaker, a year range or one recording -- still the rollup",
      [_route({"all": [_p, {"field": "who", "op": "is", "value": "Nate"}]}),
       _route({"all": [_p, {"field": "when", "op": "between", "value": ["2020", "2022"]}]}),
       _route({"all": [_p, {"field": "where", "op": "is", "value": "abc"}]}, "speaker")],
      ["rollup", "rollup", "rollup"])
check("word_count route: everything it cannot answer exactly takes the live query",
      [_route({"field": "what", "op": "is not", "value": "pizza"}),
       _route({"any": [_p, {"field": "what", "op": "is", "value": "cheese"}]}),
       _route({"all": [_p, {"field": "who", "op": "is not", "value": "Nate"}]}),
       _route({"all": [_p, {"field": "reviewed", "op": "is", "value": "settled"}]}),
       _route({"all": [_p, {"field": "who", "op": "is", "value": "Nate"}]}, "speaker"),
       _route(_p, "year", split="speaker"),
       _route({"all": [_p, {"field": "when", "op": "is not", "value": "2020"}, {"field": "who", "op": "is", "value": "A"},
                       {"field": "who", "op": "is", "value": "A"}]}),
       _route(_p, built=None)],
      ["live"] * 8)

# WHO gets counted: cloudflared shares the compose network, so every internet
# request also has a private peer address. The tunnel's header separates them.
from src.service import counts_against_a_limit as _counts

_TUNNEL_PEER = "172.19.0.4"          # cloudflared, on the compose network
check("rate limit: a visitor through the tunnel is counted, private peer or not",
      _counts("/api/demo/search", _TUNNEL_PEER, "203.0.113.7"), True)
check("rate limit: a site rendering a page server-side is not",
      _counts("/api/demo/search", "172.19.0.9", None), False)
check("rate limit: a cheap read is not counted even from outside",
      [_counts(p, _TUNNEL_PEER, "203.0.113.7")
       for p in ("/api/demo/stats", "/api/demo/catalogue", "/api/demo/content/abc")],
      [False, False, False])
check("rate limit: every costly read IS counted",
      [_counts(f"/api/demo{p}", _TUNNEL_PEER, "203.0.113.7")
       for p in ("/search", "/find", "/sections", "/scenes", "/onscreen",
                 "/thread", "/stats/query", "/faces", "/moment/x")],
      [True] * 9)
# Which header names the outside caller is this deployment's, not the code's.
from src import service as _svc  # noqa: E402


class _Req:
    def __init__(self, headers): self.headers, self.client = headers, _types.SimpleNamespace(host="172.19.0.4")


class _PubCfg:
    def __init__(self, header): self._h = header
    def section(self, name): return {"client_ip_header": self._h} if name == "public" else {}


_was_cfg = _svc.state.get("cfg")
_via = {"cf-connecting-ip": "203.0.113.7", "x-proxy-client": "198.51.100.2"}
_svc.state["cfg"] = _PubCfg("X-Proxy-Client")
check("rate limit: the caller comes from the configured proxy header, any vendor's",
      (_svc._caller(_Req(_via)), _svc._client_ip(_Req(_via))), ("198.51.100.2", "198.51.100.2"))
_svc.state["cfg"] = _PubCfg("")
check("rate limit: with no proxy configured no header is trusted to mean outside",
      (_svc._caller(_Req(_via)), _svc._client_ip(_Req({}))), (None, "172.19.0.4"))
_svc.state["cfg"] = _was_cfg

check("rate limit: the operator and the engines are never throttled",
      [_counts(p, _TUNNEL_PEER, "203.0.113.7")
       for p in ("/api/demo/admin/search", "/api/demo/dispatch/claim")],
      [False, False])



# `embed.serve` keeps the read path in the complete old space until the new one
# is complete (`search` refuses a space with no vectors); the write path
# (`encoder_name`) never looks at it.
from src import semantic as _sem                                   # noqa: E402
from src.config import _apply_env as _cfg_apply_env                # noqa: E402
from src.extraction import engine_config as _engine_config         # noqa: E402
import src.management as _mgmt2                                    # noqa: E402
from fastapi import HTTPException as _HTTPExc                      # noqa: E402


class _EmbCfg:
    def __init__(self, **embed): self._e = embed
    def section(self, name): return self._e if name == "embed" else {}


_same = _EmbCfg(model="google/embeddinggemma-300m")
_window = _EmbCfg(model="google/embeddinggemma-300m", serve="intfloat/e5-large-v2")
check("serving_name is the writing model until embed.serve says otherwise",
      (_sem.serving_name(_same), _sem.encoder_name(_same)), ("embeddinggemma-300m", "embeddinggemma-300m"))
check("embed.serve moves the READ side only; the write side does not see it",
      (_sem.serving_name(_window), _sem.encoder_name(_window)), ("e5-large-v2", "embeddinggemma-300m"))
check("serving_spec names the writing encoder, whole, until embed.serve names another",
      (_sem.serving_spec(_EmbCfg(model="google/embeddinggemma-300m", dims=256)), _sem.serving_spec(_window)),
      ({"model": "google/embeddinggemma-300m", "dims": 256}, {"model": "intfloat/e5-large-v2"}))
check("encoder_status wants the SERVING space and says what is being written",
      {k: _sem.encoder_status(None, _window, counts=[("e5-large-v2", 5), ("embeddinggemma-300m", 2)])[k]
       for k in ("want", "writing", "matching", "other")},
      {"want": "e5-large-v2", "writing": "embeddinggemma-300m", "matching": 5, "other": [("embeddinggemma-300m", 2)]})


class _QEngine:
    calls = []
    def embed_texts(self, texts, kind="passage", **kw):
        self.calls.append((list(texts), kind, kw))
        class _O: vectors = np.ones((1, 3), dtype=np.float32)
        return _O()


_qe = _QEngine()
_sem.encode_query(_qe, _same, "hello")
_sem.encode_query(_qe, _window, "hello")
check("a query always names its encoder, never the engine's default",
      _QEngine.calls, [(["hello"], "query", {"encoder": {"model": "google/embeddinggemma-300m"}}), (["hello"], "query", {"encoder": {"model": "intfloat/e5-large-v2"}})])

_yaml = {"embed": {"model": "intfloat/e5-large-v2", "serve": None, "dims": None, "query_prefix": None}}
_cfg_apply_env(_yaml, env={"PROMYTHIUM_EMBED_SERVE": "intfloat/e5-large-v2", "PROMYTHIUM_EMBED_MODEL": "google/embeddinggemma-300m",
                           "PROMYTHIUM_EMBED_DIMS": "512", "PROMYTHIUM_EMBED_NOPE": "x"})
check("the environment reaches the encoder keys the yaml declares as null, and only those",
      _yaml["embed"], {"model": "google/embeddinggemma-300m", "serve": "intfloat/e5-large-v2", "dims": 512, "query_prefix": None})


# A section declared twice in config.yaml is silently one: YAML keeps the last,
# and the keys of the first can then be set by nothing.
import yaml as _yaml_mod  # noqa: E402


class _NoTwice(_yaml_mod.SafeLoader):
    pass


def _no_twice(loader, node, deep=False):
    keys = [loader.construct_object(k, deep=deep) for k, _v in node.value]
    twice = sorted({k for k in keys if keys.count(k) > 1})
    if twice:
        raise ValueError(f"declared twice: {twice}")
    return _yaml_mod.SafeLoader.construct_mapping(loader, node, deep)


_NoTwice.add_constructor(_yaml_mod.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _no_twice)
try:
    _yaml_mod.load((_ROOT / "config.yaml").read_text(), Loader=_NoTwice)
    _twice = None
except ValueError as e:
    _twice = str(e)
check("config.yaml declares no key twice", _twice, None)
_shipped = _yaml_mod.safe_load((_ROOT / "config.yaml").read_text())
_cfg_apply_env(_shipped, env={"PROMYTHIUM_MEDIA_URL": "https://media.example.org"})
check("the environment sets where images live, beside the decode settings",
      (_shipped["media"].get("url"), "ffmpeg" in _shipped["media"]), ("https://media.example.org", True))


class _XCfg:
    def __init__(self, embed): self._e = embed
    def section(self, name): return self._e if name == "embed" else {}


_tc = _engine_config(_XCfg({"model": "google/embeddinggemma-300m", "batch_size": 8, "query_prefix": None,
                            "passage_prefix": None, "dims": None, "serve": "intfloat/e5-large-v2"})).text
check("null prefix/dims cross to the engine as None, and `serve` never crosses -- it is the host's business",
      (_tc.model, _tc.query_prefix, _tc.dims), ("google/embeddinggemma-300m", None, None))


class _PruneStore:
    def __init__(self): self.pruned = []
    def prune_embeddings(self, modality, keep): self.pruned.append((modality, keep)); return 3


class _PruneWs:
    def __init__(self): self.store = _PruneStore()


_saved_cfg = _mgmt2.state.get("cfg")
try:
    _mgmt2.state["cfg"] = _window
    try:
        _mgmt2.admin_prune_embeddings(_mgmt2._PruneEmbeddings(keep="embeddinggemma-300m"), _PruneWs())
        check("prune refuses while queries still encode in another space", "pruned", "409")
    except _HTTPExc as e:
        check("prune refuses while queries still encode in another space", (e.status_code, "embed.serve" in e.detail), (409, True))
    _mgmt2.state["cfg"] = _same
    _pw = _PruneWs()
    _out = _mgmt2.admin_prune_embeddings(_mgmt2._PruneEmbeddings(keep="embeddinggemma-300m"), _pw)
    check("prune runs over text and reading vectors once serving == writing, keeping the configured encoder",
          (_pw.store.pruned, _out), ([("text", "embeddinggemma-300m"), ("reading", "embeddinggemma-300m")],
                                     {"kept": "embeddinggemma-300m", "removed": {"text": 3, "reading": 3}}))
    try:
        _mgmt2.admin_prune_embeddings(_mgmt2._PruneEmbeddings(keep="e5-large-v2"), _PruneWs())
        check("prune refuses to keep anything but the configured encoder", "pruned", "409")
    except _HTTPExc as e:
        check("prune refuses to keep anything but the configured encoder", e.status_code, 409)
finally:
    _mgmt2.state["cfg"] = _saved_cfg

from src.config import load as _load_cfg                          # noqa: E402
_real_embed = _load_cfg(pathlib.Path(__file__).resolve().parents[1] / "config.yaml").section("embed")
check("config.yaml declares the encoder keys as null so the environment can reach them",
      {k: _real_embed.get(k, "MISSING") for k in ("serve", "dims", "query_prefix", "passage_prefix")},
      {"serve": None, "dims": None, "query_prefix": None, "passage_prefix": None})




# A resident matrix survives a restart: a full build is saved and the next
# process loads it and appends from its watermark.
import tempfile as _tf9                                            # noqa: E402
from src import frames as _frames9                                 # noqa: E402


class _CountingVectorStore(_BulkVectorStore):
    def __init__(self, *a, **k):
        super().__init__(*a, **k); self.full_reads = 0; self.after_reads = []

    def iter_segment_vectors(self, modality="text", model=None, filters=None, after=None):
        if after is None: self.full_reads += 1
        else: self.after_reads.append(after)
        yield from super().iter_segment_vectors(modality, model, filters, after)


with _tf9.TemporaryDirectory() as _sd:
    _s1 = _CountingVectorStore(300, 16)
    _ids1, _m1 = semantic.VectorCache(_s1, snapshot_dir=_sd, snapshot_async=False, log=lambda m: None).matrix("mini")
    check("snapshot: a full build writes the matrix, its ids and a sidecar, named for the model",
          sorted(q.name for q in pathlib.Path(_sd).iterdir()), ["text-mini.ids.npy", "text-mini.json", "text-mini.npy"])
    _s2 = _CountingVectorStore(300, 16)
    _ids2, _m2 = semantic.VectorCache(_s2, snapshot_dir=_sd, snapshot_async=False, log=lambda m: None).matrix("mini")
    check("snapshot: the next process loads it and reads the store not at all",
          (_s2.full_reads, _s2.after_reads, _ids2 == _ids1, np.array_equal(_m2, _m1)), (0, [], True, True))
    _s3 = _CountingVectorStore(302, 16)         # two rows landed since the snapshot
    _ids3, _m3 = semantic.VectorCache(_s3, snapshot_dir=_sd, snapshot_async=False, log=lambda m: None).matrix("mini")
    check("snapshot: rows above its watermark are appended from the store, not missed",
          (_s3.full_reads, _s3.after_reads, len(_ids3), _m3.shape, _ids3[-1]), (0, [299], 302, (302, 16), 301))
    _s4 = _CountingVectorStore(300, 16)
    semantic.VectorCache(_s4, snapshot_dir=_sd, snapshot_async=False, log=lambda m: None).matrix("other")
    check("snapshot: another model finds no file of its own and builds from the store",
          (_s4.full_reads, (pathlib.Path(_sd) / "text-other.json").exists()), (1, True))
    # The sidecar is checked as well as the file name: files get copied and
    # renamed by hand.
    for ext in ("npy", "ids.npy", "json"):
        (pathlib.Path(_sd) / f"text-third.{ext}").write_bytes((pathlib.Path(_sd) / f"text-mini.{ext}").read_bytes())
    _s4b = _CountingVectorStore(300, 16)
    semantic.VectorCache(_s4b, snapshot_dir=_sd, snapshot_async=False, log=lambda m: None).matrix("third")
    check("snapshot: a file whose sidecar names a different model is refused, whatever it is called",
          _s4b.full_reads, 1)
    (pathlib.Path(_sd) / "text-mini.npy").write_bytes(b"not a matrix")
    _s5 = _CountingVectorStore(300, 16)
    try:
        _ids5, _m5 = semantic.VectorCache(_s5, snapshot_dir=_sd, snapshot_async=False, log=lambda m: None).matrix("mini")
        _s5_out = (_s5.full_reads, _m5.shape)
    except Exception as exc:                                        # noqa: BLE001
        _s5_out = ("raised " + type(exc).__name__,)
    check("snapshot: an unreadable file is the old behaviour -- build from the store, no error",
          _s5_out, (1, (300, 16)))
    _s6 = _CountingVectorStore(300, 16)
    if _s5_out == (1, (300, 16)):        # only meaningful once the rebuild above happened
        semantic.VectorCache(_s6, snapshot_dir=_sd, snapshot_async=False, log=lambda m: None).matrix("mini")
    check("snapshot: that rebuild replaced the unreadable file with a good one", _s6.full_reads, 0)
    _s7 = _CountingVectorStore(300, 16)
    semantic.VectorCache(_s7, snapshot_dir=None, log=lambda m: None).matrix("mini")
    check("snapshot: off by default -- no directory, no file, a full read", _s7.full_reads, 1)


class _CountingFrameStore(_FakeFrameStore):
    def __init__(self, *a, **k):
        super().__init__(*a, **k); self.full_reads = 0

    def iter_observations(self, modality=None, with_embedding=False, cluster_ids=None, per_cluster=None, after=None):
        if after is None: self.full_reads += 1
        yield from super().iter_observations(modality, with_embedding, cluster_ids, per_cluster, after)


with _tf9.TemporaryDirectory() as _sd:
    _f1 = _CountingFrameStore(300, 16)
    _r1, _fm1 = _frames9.FrameCache(_f1, snapshot_dir=_sd, snapshot_async=False, log=lambda m: None).matrix()
    _f2 = _CountingFrameStore(300, 16)
    _r2, _fm2 = _frames9.FrameCache(_f2, snapshot_dir=_sd, snapshot_async=False, log=lambda m: None).matrix()
    check("snapshot: the keyframe matrix round-trips too, rows as (content, second) tuples",
          (_f2.full_reads, _r2 == _r1, np.array_equal(_fm2, _fm1), type(_r2[0]).__name__), (0, True, True, "tuple"))
    _f3 = _CountingFrameStore(300, 16)
    _frames9.FrameCache(_f3, snapshot_dir=_sd, snapshot_async=False, stride=2, log=lambda m: None).matrix()
    check("snapshot: a different stride is a different matrix and finds no file", _f3.full_reads, 1)
    # ...and a stride-1 file copied under the stride-3 name is refused by its sidecar
    for ext in ("npy", "ids.npy", "json"):
        (pathlib.Path(_sd) / f"image-s3.{ext}").write_bytes((pathlib.Path(_sd) / f"image-s1.{ext}").read_bytes())
    _f4 = _CountingFrameStore(300, 16)
    _frames9.FrameCache(_f4, snapshot_dir=_sd, snapshot_async=False, stride=3, log=lambda m: None).matrix()
    check("snapshot: a frame file whose sidecar says another stride is refused, whatever it is called",
          _f4.full_reads, 1)




# An overdue full read is from the STORE, never the snapshot again: a loaded
# snapshot carries its age, and re-reading the same file rebuilds nothing.
def _age_snapshot(sd, stem, seconds):
    side = pathlib.Path(sd) / f"{stem}.json"
    meta = json.loads(side.read_text()); meta["saved_at"] -= seconds
    side.write_text(json.dumps(meta))


with _tf9.TemporaryDirectory() as _sd:
    semantic.VectorCache(_CountingVectorStore(300, 16), snapshot_dir=_sd, snapshot_async=False,
                         log=lambda m: None).matrix("mini")
    _age_snapshot(_sd, "text-mini", 7 * 3600)
    # one row deleted in the store since the snapshot: the read is needed
    _o1 = _CountingVectorStore(300, 16, count=299)
    _oc = semantic.VectorCache(_o1, snapshot_dir=_sd, snapshot_async=False, rebuild_after_s=6 * 3600.0,
                               log=lambda m: None)
    _oc.matrix("mini")
    _o_boot = _o1.full_reads
    _oc.warm("mini")
    _o_due = _o1.full_reads
    _oc.warm("mini")
    check("matrix: an old snapshot starts the process, the overdue warm reads the store once, the next reads nothing",
          (_o_boot, _o_due, _o1.full_reads), (0, 1, 1))

with _tf9.TemporaryDirectory() as _sd:
    _frames9.FrameCache(_CountingFrameStore(300, 16), snapshot_dir=_sd, snapshot_async=False,
                        log=lambda m: None).matrix()
    _age_snapshot(_sd, "image-s1", 7 * 3600)
    _p1 = _CountingFrameStore(300, 16, count=299)
    _pc = _frames9.FrameCache(_p1, snapshot_dir=_sd, snapshot_async=False, rebuild_after_s=6 * 3600.0,
                              log=lambda m: None)
    _pc.matrix()
    _p_boot = _p1.full_reads
    _pc.warm()
    _p_due = _p1.full_reads
    _pc.warm()
    check("keyframes: the same, an overdue warm reads the store once and not the old snapshot again",
          (_p_boot, _p_due, _p1.full_reads), (0, 1, 1))

# A full read exists to drop rows the store deleted: overdue with nothing
# deleted reads nothing, and the clock starts again.
with _tf9.TemporaryDirectory() as _sd:
    semantic.VectorCache(_CountingVectorStore(300, 16), snapshot_dir=_sd, snapshot_async=False,
                         log=lambda m: None).matrix("mini")
    _age_snapshot(_sd, "text-mini", 7 * 3600)
    _n1 = _CountingVectorStore(300, 16)
    _nc = semantic.VectorCache(_n1, snapshot_dir=_sd, snapshot_async=False, rebuild_after_s=6 * 3600.0,
                               log=lambda m: None)
    _nc.matrix("mini")
    _nc.warm("mini")
    _n_due = _n1.full_reads
    _nc.warm("mini")
    check("matrix: overdue with nothing deleted reads nothing in full, and is not overdue again at the next warm",
          (_n_due, _n1.full_reads, len(_nc.matrix("mini")[0])), (0, 0, 300))

with _tf9.TemporaryDirectory() as _sd:
    _frames9.FrameCache(_CountingFrameStore(300, 16), snapshot_dir=_sd, snapshot_async=False,
                        log=lambda m: None).matrix()
    _age_snapshot(_sd, "image-s1", 7 * 3600)
    _q1 = _CountingFrameStore(300, 16)
    _qc = _frames9.FrameCache(_q1, snapshot_dir=_sd, snapshot_async=False, rebuild_after_s=6 * 3600.0,
                              log=lambda m: None)
    _qc.matrix()
    _qc.warm()
    _q_due = _q1.full_reads
    _qc.warm()
    check("keyframes: the same, nothing deleted reads nothing in full",
          (_q_due, _q1.full_reads), (0, 0))

import yaml as _yaml9                                              # noqa: E402
# rankability, from the memoised census only
class _RankCache:
    def __init__(self, counts): self._c = counts
    def models_if_known(self): return self._c
_rcfg = _EmbCfg(model="google/embeddinggemma-300m")
check("rankability: nothing is said before the census has been counted -- a scrape must not force it",
      _sem.rankability(_RankCache(None), _rcfg), None)
check("rankability: how many vectors a query can rank, and how many are another encoder's",
      _sem.rankability(_RankCache([("embeddinggemma-300m", 1967226), ("e5-large-v2", 1967226)]), _rcfg),
      {"rankable": 1967226, "foreign": 1967226, "want": "embeddinggemma-300m"})
check("rankability: the deployment that answers every similar with a 503 reads as zero rankable",
      _sem.rankability(_RankCache([("e5-large-v2", 5)]), _rcfg)["rankable"], 0)

# the warmer WARNS when the encoder and the store disagree, naming both
_captured9 = []
_real_emit9 = _logs.emit
_logs.emit = lambda msg, level="info", stream=None, **f: _captured9.append((level, msg, f))
try:
    _warm_with([("some-other-encoder", 1000)], matching=False)
finally:
    _logs.emit = _real_emit9
_warns = [(lvl, msg) for lvl, msg, f in _captured9 if lvl == "warning"]
check("warm: an encoder the store holds nothing for is a WARNING at boot, naming the encoder and the remedy",
      (len(_warns), all(_wanted in m and "503" in m and "embed.model" in m for _, m in _warns)), (1, True))
_captured9.clear()
_logs.emit = lambda msg, level="info", stream=None, **f: _captured9.append((level, msg, f))
try:
    _warm_with([(_wanted, 1000)])
finally:
    _logs.emit = _real_emit9
check("warm: ...and a store that agrees with the encoder warns of nothing",
      [lvl for lvl, _, _ in _captured9 if lvl == "warning"], [])



# A source re-read moves `chapters`: the metadata READ is a ledger stage
# (`describe`), and chapters follows it under the ordinary timestamp rule.
from src import catalog as _cat9                                       # noqa: E402
from src import scheduler as scheduler_mod                             # noqa: E402
check("describe: the read is a content-scoped ledger stage nothing schedules",
      (scheduler_mod.LEDGER_SCOPE.get("describe"), scheduler_mod.AFTER.get("describe"),
       "describe" in {w.stage for w in scheduler_mod.DERIVATIONS}),
      (scheduler_mod.Scope.CONTENT, (), False))
check("describe: chapters depends on it, and so does everything after chapters",
      (scheduler_mod.AFTER["chapters"], "chapters" in scheduler_mod.dependents("describe"),
       "sections" in scheduler_mod.dependents("describe")), (("describe",), True, True))
# A content whose source was re-read AFTER its chapters ran gets chapters
# offered as stale; one whose read is older does not.
_r9 = [(1, "describe", "2026-01-01T00:00:00"), (1, "chapters", "2026-01-02T00:00:00"),
       (2, "describe", "2026-01-03T00:00:00"), (2, "chapters", "2026-01-02T00:00:00")]
_offered = {(w.content_id, w.reason) for w in _PlanScheduler(_PlanFakeStore(_r9)).host_ready() if w.stage == "chapters"}
check("describe: a re-read newer than the chapters run makes chapters stale for THAT content only",
      _offered, {(2, "stale: a dependency re-ran")})
check("describe: a content never described gets no chapters run -- the dependency gates it",
      {w.content_id for w in _PlanScheduler(_PlanFakeStore([(3, "ingest", "2026-01-01T00:00:00")])).host_ready()
       if w.stage == "chapters"}, set())


class _RealignStore:
    def __init__(self, chapters, title="Old", extent=1000.0):
        self.meta_writes, self.runs, self.titles, self.ent = [], [], [], []
        self._c = type("C", (), {"id": 7, "external_id": "x", "title": title, "extent": extent,
                                  "entitlement": None, "metadata": {"chapters": chapters}})()
    def get_content(self, cid): return self._c
    def set_content_metadata(self, cid, patch): self.meta_writes.append(patch)
    def set_content_title(self, cid, t): self.titles.append(t)
    def set_entitlement(self, cid, e): self.ent.append(e)
    def start_run(self, stage, cid=None, **k): self.runs.append((stage, cid)); return 1
    def finish_run(self, run_id, *a, **k): pass


class _Item9:
    def __init__(self, chapters, title="Old", availability=None):
        self.external_id, self.title, self.availability = "x", title, availability
        self.metadata = {"chapters": chapters}


_old = [{"start_time": 0, "end_time": 100, "title": "Intro"}]
_new = _old + [{"start_time": 100, "end_time": 400, "title": "Gabe Calls In"}]
_st = _RealignStore(_old)
_ch = _cat9.realign_described(_st, _st.get_content(7), _Item9(_new), log=lambda m: None)
check("realign: new chapters at the source land in the metadata and record a describe run, so chapters re-runs",
      (_ch, _st.meta_writes[-1].get("chapters") == _new, _st.runs,
       _cat9.REALIGN_CHECKED in _st.meta_writes[-1], _st.meta_writes[-1].get(_cat9.REALIGN_OFFERED, "kept")),
      (["chapters"], True, [("describe", 7)], True, None))
_st2 = _RealignStore(_old)
_ch2 = _cat9.realign_described(_st2, _st2.get_content(7), _Item9(list(_old)), log=lambda m: None)
check("realign: the same chapters record NOTHING but the check stamp -- no run, or every downstream stage goes stale for nothing",
      (_ch2, _st2.runs, "chapters" in _st2.meta_writes[-1], _cat9.REALIGN_CHECKED in _st2.meta_writes[-1]),
      ([], [], False, True))
_st3 = _RealignStore(_old)
_ch3 = _cat9.realign_described(_st3, _st3.get_content(7),
                               _Item9([{"title": "Intro", "end_time": 100.0, "start_time": 0.0}], title="Renamed"), log=lambda m: None)
check("realign: a reordered key or a float end is not a change; a new title still is, through the walk's own realign",
      (_ch3, _st3.runs, _st3.titles), (["title"], [], ["Renamed"]))
# A re-read that brings a length fills an EMPTY extent, and chapters re-run with
# the last one's end.
import dataclasses as _dc9  # noqa: E402


@_dc9.dataclass
class _C9:
    id: int = 7
    external_id: str = "x"
    title: str = "Old"
    extent: float | None = None
    entitlement: str | None = None
    metadata: dict = _dc9.field(default_factory=lambda: {"chapters": [{"start_time": 0, "end_time": 100, "title": "Intro"}]})


class _ExtentStore(_RealignStore):
    def __init__(self, extent):
        super().__init__(_old)
        self._c, self.upserts = _C9(extent=extent), []
    def upsert_content(self, c): self.upserts.append(c.extent); self._c = c


_ex = _ExtentStore(None)
_exi = _Item9(list(_old)); _exi.duration_s = 10420.0
_exc = _cat9.realign_described(_ex, _ex.get_content(7), _exi, log=lambda m: None)
check("realign: a re-read with a length fills an extent the row never had, and records a describe run so chapters re-cut",
      (_exc, _ex.upserts, _ex.get_content(7).extent, _ex.runs), (["extent"], [10420.0], 10420.0, [("describe", 7)]))
_ek = _ExtentStore(9000.0)
_eki = _Item9(list(_old)); _eki.duration_s = 10420.0
_ekc = _cat9.realign_described(_ek, _ek.get_content(7), _eki, log=lambda m: None)
check("realign: a KNOWN extent is never moved to the source's length: that is a re-cut, and #1055 keeps it on the held media",
      (_ekc, _ek.upserts, _ek.get_content(7).extent, _ek.runs), ([], [], 9000.0, []))
_ez = _ExtentStore(None)
_ezc = _cat9.realign_described(_ez, _ez.get_content(7), _Item9(list(_old)), log=lambda m: None)
check("realign: a re-read with no length (a stream) leaves the extent empty and records nothing",
      (_ezc, _ez.upserts, _ez.runs), ([], [], []))

_adm = _RealignStore([])
_cat9.record_described(_adm, 7)
check("describe: admission records the read", _adm.runs, [("describe", 7)])


# the pure parts of src/lore.py
from src import lore as _lore  # noqa: E402

# The phrase derive beats once per node, and a lost claim stops it before the
# rewrite.
class _DeriveStore:
    def __init__(self):
        self.replaced = None
    def lore_kinds(self):
        return [{"kind": "bit", "spoken": True, "chapters": False}]
    def lore_nodes(self):
        return [{"id": i, "slug": f"n{i}", "kind": "bit", "name": f"thing {i}", "aliases": [], "spoken": None} for i in range(4)]
    def phrase_mentions(self, ph):
        return [{"observation_id": hash(ph) % 997, "content_id": 1, "start_pos": 1.0, "end_pos": 2.0,
                 "published_at": "2020-01-01", "text": ph}]
    def replace_derived_lore_refs(self, method, run_id, rows):
        self.replaced = (method, run_id, len(rows)); return len(rows)
_beats = []
_st = _DeriveStore()
_lore.derive_phrases(_st, 7, beat=lambda: _beats.append(1) or True)
check("lore.derive_phrases: beats the run once per node it searches, then rewrites",
      (len(_beats), _st.replaced), (4, ("phrase", 7, 4)))
_st2 = _DeriveStore()
_calls = iter([True, True, False, True])
try:
    _lore.derive_phrases(_st2, 8, beat=lambda: next(_calls))
    _lost = None
except _lore.LeaseLost as exc:
    _lost = str(exc)
check("lore.derive_phrases: a lost claim stops it BEFORE the rewrite -- nothing lands under a failed run",
      (_st2.replaced, _lost is not None and "n2" in _lost), (None, True))

# A node's own `spoken: false` says its NAME is an ordinary word: the name is
# not searched, the aliases still are.
class _SaidStore(_DeriveStore):
    def __init__(self):
        super().__init__(); self.searched = []
    def lore_kinds(self):
        return [{"kind": "sponsor", "spoken": True, "chapters": False},
                {"kind": "person", "spoken": False, "chapters": False}]
    def lore_nodes(self):
        return [{"id": 1, "slug": "ring", "kind": "sponsor", "name": "Ring", "aliases": ["ring.com/demo"], "spoken": False},
                {"id": 2, "slug": "calm", "kind": "sponsor", "name": "Calm", "aliases": [], "spoken": False},
                {"id": 3, "slug": "honey", "kind": "sponsor", "name": "Honey", "aliases": ["Join Honey"], "spoken": None},
                {"id": 4, "slug": "dan", "kind": "person", "name": "Dan", "aliases": ["Dan the Man"], "spoken": None},
                {"id": 5, "slug": "zach", "kind": "person", "name": "Zach Lewin", "aliases": [], "spoken": True}]
    def phrase_mentions(self, ph):
        self.searched.append(ph); return super().phrase_mentions(ph)
_said = _SaidStore()
_lore.derive_phrases(_said, 9)
check("lore.derive_phrases: an ordinary-word name is skipped and its aliases still searched; an unspoken kind is not searched",
      _said.searched, ["ring.com/demo", "Honey", "Join Honey", "Zach Lewin"])

# `seek_position` places a quote inside its division: a cited second wins; else
# its place in the reading, scaled onto the division and snapped to the nearby
# speech line sharing its rarest words. Exact seconds throughout.
_ROLL_READING = (
    "Elias and Hana finish the Ben Ashford tattoo talk (t=6613) and Dan pulls up the back tattoo again, "
    "comparing it to a phoenix rising from a fire (t=6700). Hana says she would never tattoo her back and "
    "Elias jokes about getting her face on his chest (t=6820). They drift through the sponsor read, a "
    "mattress this time, and Elias admits he has slept on the floor for a week (t=6905). "
    "Elias introduces Loaf Patrol: a guy with a hidden camera filming the bread section in Ralph's, "
    "shot so low the lens seems to sit at knee height. They watch him roll between the aisles "
    "(t=7050) and Hana cannot stop laughing (t=7120).")
_ROLL_SPEECH = [
    (6613.0, "Anyway that's the Ben Ashford tattoo, it's massive."), (6700.0, "It looks like a phoenix, a big fire bird."),
    (6820.0, "I'd put your face on my chest."), (6905.0, "This mattress is great, I slept on the floor all week."),
    (6960.0, "Okay, what else do we have? Dan, what's next?"),
    (6985.0, "Let's see, there's a camera guy video people keep sending."),
    (7010.0, "It's just some dude who has like a hidden camera. He's in Ralph's, in the bread section."),
    (7038.0, "It's so low. The camera's so low."), (7050.0, "He's rolling down the aisle!"),
    (7120.0, "I can't stop laughing."),
    # the NEXT division's first line: outside [6613, 7203), it must not count,
    # though it is within reach of the second quote and shares four of its words
    (7203.0, "The lens at knee height, so low."),
    # the division before's: outside too
    (6500.0, "Ralph's Ralph's Ralph's")]
_ROLL_Q1 = "Elias introduces Loaf Patrol: a guy with a hidden camera filming the bread section in Ralph's"
_ROLL_Q2 = "shot so low the lens seems to sit at knee height"
check("lore.seek_position: the Loaf Patrol quote plays from 7010, where Elias introduces the clip, not the division's 6613",
      _lore.seek_position(6613.0, 7203.0, _ROLL_READING, _ROLL_Q1, _ROLL_SPEECH), 7010.0)
check("lore.seek_position: a second quote in the same division lands on its own line, 7038: not the first quote's, not the next division's first line",
      _lore.seek_position(6613.0, 7203.0, _ROLL_READING, _ROLL_Q2, _ROLL_SPEECH), 7038.0)
check("lore.seek_position: with no speech, the quote's place in the reading scaled onto the division (citations stripped)",
      (_lore.seek_position(6613.0, 7203.0, _ROLL_READING, _ROLL_Q1, []),
       _lore.seek_position(6613.0, 7203.0, _ROLL_READING, _ROLL_Q2, [])), (6977.44, 7076.65))
# the only line sharing the quote's words is 277 s from the estimate; without
# the 180 s window its idf outweighs the distance and it wins, at 6700
_ROLL_FAR = [x for x in _ROLL_SPEECH if x[0] not in (6700.0, 6985.0, 7010.0)] + [
    (6700.0, "Ralph's bread section, a hidden camera guy filming")]
check("lore.seek_position: a ref whose start moved inside its division is estimated over the DIVISION the reading narrates",
      (_lore.seek_position(6990.0, 7203.0, _ROLL_READING, _ROLL_Q1, [], division=(6613.0, 7203.0)),
       _lore.seek_position(6990.0, 7203.0, _ROLL_READING, "a cited one (t=6700)", [], division=(6613.0, 7203.0))),
      # the second: a citation before the ref's own start is not where the reader put it
      (6977.44, None))
check("lore.seek_position: no speech line within 180 s shares a word, so the estimate stands",
      _lore.seek_position(6613.0, 7203.0, _ROLL_READING, _ROLL_Q1, _ROLL_FAR), 6977.44)
check("lore.seek_position: a second the quote cites inside the division wins, whatever the reading says",
      _lore.seek_position(6613.0, 7203.0, _ROLL_READING, "they watch him roll (t=7050) and laugh (t=7120)", _ROLL_SPEECH),
      7050.0)
check("lore.seek_position: a citation outside the division is skipped for the first one inside it",
      _lore.seek_position(6613.0, 7203.0, _ROLL_READING, "as at (t=300), they watch him roll (t=7050)", _ROLL_SPEECH),
      7050.0)
check("lore.seek_position: a quote the reading does not carry is None, so Play keeps the division start",
      (_lore.seek_position(6613.0, 7203.0, _ROLL_READING, "words nobody wrote in this reading at all", _ROLL_SPEECH),
       _lore.seek_position(6613.0, 7203.0, None, _ROLL_Q1, _ROLL_SPEECH),
       _lore.seek_position(6613.0, 7203.0, _ROLL_READING, None, _ROLL_SPEECH),
       _lore.seek_position(6613.0, None, _ROLL_READING, _ROLL_Q1, _ROLL_SPEECH)),
      (None, None, None, None))

# derive_seek reads each content's readings and speech once, and finds a ref's
# reading as the one whose span HOLDS the ref's start, preferring the one
# ending where the ref ends. Not the exact span: refs 4 and 5 start on the
# cited second.
from types import SimpleNamespace as _NS  # noqa: E402
class _SeekStore:
    def __init__(self):
        self.set, self.asked = None, None
    def lore_refs_to_seek(self, ref_ids=None, missing_only=True):
        self.asked = (ref_ids, missing_only)
        return [{"id": 1, "content_id": 9, "start_pos": 6613.0, "end_pos": 7203.0, "quote": _ROLL_Q1, "seek_pos": None},
                {"id": 2, "content_id": 9, "start_pos": 6613.0, "end_pos": 7203.0, "quote": "a cited one (t=7120)", "seek_pos": None},
                {"id": 3, "content_id": 9, "start_pos": 0.0, "end_pos": 600.0, "quote": _ROLL_Q1, "seek_pos": None},
                # the start moved onto the cited second, the end kept
                {"id": 4, "content_id": 9, "start_pos": 7050.0, "end_pos": 7203.0,
                 "quote": "They watch him roll between the aisles (t=7050)", "seek_pos": None},
                # the same shape with a quote that cites nothing: placed over the DIVISION's span
                {"id": 5, "content_id": 9, "start_pos": 6990.0, "end_pos": 7203.0, "quote": _ROLL_Q1, "seek_pos": None}]
    def readings_for(self, cid):
        # a narrower orphan from a re-cut shares the division's start; the one
        # ending where the ref ends is the ref's reading
        return [{"start_pos": 6613.0, "end_pos": 6700.0, "reading": "an orphan over a shorter stretch"},
                {"start_pos": 6613.0, "end_pos": 7203.0, "reading": _ROLL_READING},
                {"start_pos": 6000.0, "end_pos": 9000.0, "reading": "an orphan over a longer stretch"}]
    def iter_segments(self, cid):
        return [_NS(start_pos=t, text=x) for t, x in _ROLL_SPEECH]
    def set_lore_seek(self, pairs):
        self.set = list(pairs); return len(self.set)
_sk = _SeekStore()
_skr = _lore.derive_seek(_sk, ref_ids={2, 1, 3, 5, 4})
check("lore.derive_seek: placed, cited and unplaced written back per ref, the batch asked for by id, unplaced only",
      (_sk.set, _sk.asked, _skr),
      ([(1, 7010.0), (2, 7120.0), (3, None), (4, 7050.0), (5, 7010.0)], ([1, 2, 3, 4, 5], True),
       {"method": "seek", "refs": 5, "cited": 2, "placed": 2, "unplaced": 1}))
check("lore._division_of: the reading overlapping the ref most, the narrowest on a tie; none overlapping is None",
      [_lore._division_of([(0.0, 900.0, "wide"), (0.0, 100.0, "narrow"), (0.0, 600.0, "division")], s, e)
       for s, e in ((50.0, 600.0), (120.0, 300.0), (50.0, 300.0), (950.0, 990.0), (50.0, 50.0))],
      [(0.0, 600.0, "division"), (0.0, 600.0, "division"), (0.0, 600.0, "division"), None,
       (0.0, 100.0, "narrow")])
# A ref stores its division's start rounded down; "the reading holding the
# start" would otherwise be the PREVIOUS one.
check("lore._division_of: a start rounded down below its reading's start still finds that reading, not the previous one",
      _lore._division_of([(2661.82, 3052.32, "previous"), (3052.32, 3804.6, "division")], 3052.0, 3804.0),
      (3052.32, 3804.6, "division"))
_lore.derive_seek(_sk, recompute=True)
check("lore.derive_seek: recompute asks for every authored ref, placed or not", _sk.asked, (None, False))

# The bundle's ceiling is on the EPISODE's readings: over it, every reading is
# cut by the same proportion, and none drops below the floor.
from types import SimpleNamespace as _NS  # noqa: E402
class _BundleStore:
    def entity_names(self): return {}
    def entity_spans(self, cid): return []
    def chapters_for(self, cid): return []
    def divisions_for(self, cid):
        return [{"start_pos": 0.0, "end_pos": 60.0}, {"start_pos": 60.0, "end_pos": 120.0}, {"start_pos": 120.0, "end_pos": 180.0}]
    def readings_for(self, cid):
        return [{"start_pos": 0.0, "end_pos": 60.0, "reading": "a" * 1000},
                {"start_pos": 60.0, "end_pos": 120.0, "reading": "b" * 3000},
                {"start_pos": 120.0, "end_pos": 180.0, "reading": "c" * 6000}]
_bc = _NS(id=1, title="Long stream", external_id="long1", published_at="2021-01-01", extent=180.0, extent_unit="seconds")
def _reading_lengths(text):
    return [len(line) for line in text.splitlines() if line and line[0] in "abc"]
check("lore.bundle: with no ceiling every reading is whole",
      _reading_lengths(_lore.bundle(_BundleStore(), _bc)), [1000, 3000, 6000])
check("lore.bundle: under the ceiling nothing is cut",
      _reading_lengths(_lore.bundle(_BundleStore(), _bc, max_reading_chars=20000)), [1000, 3000, 6000])
check("lore.bundle: over the ceiling each reading keeps its share of the EPISODE's, never under the floor",
      _reading_lengths(_lore.bundle(_BundleStore(), _bc, max_reading_chars=2000)), [302, 602, 1202])

check("lore.slugify: a name becomes the slug a reader would type",
      [_lore.slugify(x) for x in ("The Eel Pit", "  B-Man!! ", "Polar Fresh -- drop", "")],
      ["the-eel-pit", "b-man", "polar-fresh-drop", ""])
check("lore.links_in: every [[slug]] a body names, in order, once; a bad slug is not a link",
      _lore.links_in("See [[eel-pit]], then [[elias-kells]] and [[eel-pit]] again; not [[Bad Slug]]."),
      ["eel-pit", "elias-kells"])
check("lore.parse_proposals: blank lines and comments skipped, the line number kept",
      [(p["type"], p["_line"]) for p in _lore.parse_proposals(
          '# a comment\n\n{"type":"node","slug":"a","kind":"bit","name":"A"}\n{"type":"pass","content":"x","pass":"p"}\n')],
      [("node", 3), ("pass", 4)])
for _bad, _why in (('{"type":"node"}\nnot json\n', "line 2: not JSON"),
                   ('{"slug":"a"}\n', "line 1: expected an object with type"),
                   ('[1,2]\n', "line 1: expected an object with type")):
    try:
        _lore.parse_proposals(_bad)
        _got = "accepted"
    except _lore.ProposalError as e:
        _got = str(e)[:len(_why)]
    check(f"lore.parse_proposals: refuses and names the line -- {_why}", _got, _why)
# The product knows no kind by name: a template is usable only if every kind in
# it says what earns it, and names exactly one home for recurring chapter
# titles.
for _t in ("podcast", "general"):
    _ks = _lore.load_template(_t)
    check(f"lore template {_t}: every kind is a slug with a description, and exactly one takes the chapters",
          (all(_lore.SLUG.match(k["kind"]) and (k.get("description") or "").strip() for k in _ks),
           sum(1 for k in _ks if k.get("chapters")), len({k["kind"] for k in _ks}) == len(_ks)),
          (True, 1, True))
check("lore: nothing in the module names a kind any more -- no KINDS, no PHRASE_KINDS",
      (hasattr(_lore, "KINDS"), hasattr(_lore, "PHRASE_KINDS")), (False, False))
# the same function the site uses (hashHue in lib/brain.ts), checked against the
# same vector there, so a kind nobody gave a hue is one colour on both sides
check("lore.kind_hue: stable, and the vector the site is checked against too",
      [_lore.kind_hue(k) for k in ("person", "sponsor", "motif", "")], [213, 98, 63, 0])
check("lore: relations and roles stay starter lists, checked with a warning",
      ("involves" in _lore.RELATIONS and "originated_at" in _lore.RELATIONS, "origin" in _lore.ROLES), (True, True))
check("lore.normalize_title: spelling, spacing and trailing punctuation do not make two titles",
      [_lore.normalize_title(x) for x in ("Intro", "intro ", "INTRO:", "Gabe  Calls In...", "<untitled chapter 1", None)],
      ["intro", "intro", "intro", "gabe calls in", "<untitled chapter 1", ""])


# stray fragments of rare people
from src import strays as _st  # noqa: E402
_sc = _st.settings({})
check("strays: the defaults are the measured ones",
      [_sc[k] for k in ("max_contents", "gap_s", "main_s", "stray_s", "far_s")], [10, 30.0, 10.0, 5.0, 300.0])
# A compilation clip 1150 to 1545 (a long run of real speech), one fragment at
# 720 (2 s, seven minutes before it) and scraps at 2587 to 2590 (under 3 s).
# A turn 40 s after the clip ends is near enough to be him.
_ed = [(720.0, 722.1)] + [(1150.0 + 12 * i, 1160.0 + 12 * i) for i in range(33)] + \
      [(1585.0, 1588.0)] + [(2587.4, 2587.5), (2587.9, 2588.3), (2588.6, 2588.9), (2590.4, 2592.0)]
_si = _st.stray_indexes(_ed, _sc)
check("strays: a fragment minutes from the person's real run is a stray", 0 in _si, True)
check("strays: a cluster of scraps far from it is strays, every one", {35, 36, 37, 38} <= _si, True)
check("strays: the real run is never a stray", any(1 <= i <= 33 for i in _si), False)
check("strays: a short turn within a minute of the real run stays", 34 in _si, False)
check("strays: with no real run anywhere nothing is a stray (a caller's one line is all there is)",
      _st.stray_indexes([(10.0, 12.0), (400.0, 401.0)], _sc), set())
check("strays: a long run far away is not a stray, only a small one",
      _st.stray_indexes([(0.0, 40.0), (500.0, 510.0)], _sc), set())
# A remark BETWEEN two of the person's own stretches is theirs, however far
# from both.
check("strays: a remark BETWEEN two of the person's own stretches is theirs, however far from both",
      _st.stray_indexes([(0.0, 60.0), (1200.0, 1202.0), (2400.0, 2460.0)], _sc), set())
# a real clip of runs of 7, 19 and 9 seconds, and strays an hour before it
_my = [(695.7, 695.97), (697.0, 700.07), (911.5, 911.67), (912.4, 912.59),
       (4111.8, 4113.8), (4114.2, 4115.0), (4116.0, 4119.8), (4120.3, 4120.7),
       (4194.8, 4195.2), (4196.8, 4201.3), (4202.5, 4205.9), (4213.0, 4214.4), (4215.1, 4217.9), (4219.6, 4226.1),
       (4253.9, 4260.8), (4261.0, 4262.8)]
check("strays: a real clip split into short runs still counts, and the strays an hour before it are caught",
      sorted(_st.stray_indexes(_my, _sc)), [0, 1, 2, 3])
# attribute's turns: (start, end, label, entity, confidence, obs). Entity 1
# talks around a half-second the prints called entity 7, who has a real run
# later in the content.
_T = [(690.0, 695.3, "a", 1, 1.0, 11), (695.7, 696.0, "b", 7, 0.64, 12), (696.0, 697.0, "a", 1, 0.9, 13)] + \
     [(4111.0 + 10 * i, 4119.0 + 10 * i, "c", 7, 1.0, 20 + i) for i in range(6)]
_moved, _n = _st.reassign(_T, {7}, _sc)
check("strays: a machine-named stray of a rare person goes to whoever speaks on both sides of it",
      (_moved[1][3], _n), (1, 1))
check("strays: it takes the weaker of its two neighbours' confidences", _moved[1][4], 0.9)
_HH = list(_T); _HH[2] = (696.0, 697.0, "a", 1, 1.0, 13)
check("strays: between two human turns it is capped below a human's 0.999, so it never reads as a verdict",
      _st.reassign(_HH, {7}, _sc)[0][1][4], _st.CONTEXT_CAP)
check("strays: the person's real run is untouched", [t[3] for t in _moved[3:]], [7] * 6)
check("strays: a regular (not rare) keeps their scattered turns", _st.reassign(_T, set(), _sc)[1], 0)
_H = list(_T); _H[1] = (695.7, 696.0, "b", 7, 1.0, 12)
check("strays: a HUMAN stray is never moved by attribute; taking a verdict back is the repair's",
      _st.reassign(_H, {7}, _sc)[0][1][3], 7)
_D = list(_T); _D[2] = (696.0, 697.0, "a", 3, 0.9, 13)
check("strays: when the two sides disagree the stray is left unnamed, not guessed",
      _st.reassign(_D, {7}, _sc)[0][1][3:5], (None, 0.0))

class _StrayStore:
    # every content here came from YouTube, so its clips link there
    def find_content_by_external_id(self, ext):
        return _types.SimpleNamespace(uri=f"https://www.youtube.com/watch?v={ext}")

    """human_turns for one guest in one content: a real run (run 1, an old
    verdict) and two strays, one written by run 1 and one by run 2."""
    def __init__(self):
        self.rejected = []
    def human_turns(self, entity_id, modality="voice", content_ids=None):
        real = [{"assertion_id": 100 + i, "observation_id": 100 + i, "content_id": 9,
                 "start_pos": 1150.0 + 12 * i, "end_pos": 1160.0 + 12 * i, "run_id": 1} for i in range(10)]
        return real + [{"assertion_id": 1, "observation_id": 1, "content_id": 9, "start_pos": 720.0, "end_pos": 722.0, "run_id": 1},
                       {"assertion_id": 2, "observation_id": 2, "content_id": 9, "start_pos": 2587.0, "end_pos": 2589.0, "run_id": 2}]
    def record_assertion_verdict(self, aid, verdict, reviewer=None, note=None):
        self.rejected.append((aid, verdict, reviewer)); return True
_ss = _StrayStore()
check("strays: the human-labelled strays of a guest, every run",
      sorted(r["assertion_id"] for r in _st.human_strays(_ss, _sc, 5)), [1, 2])
check("strays: a fresh label takes back only what ITS run wrote, never an older verdict",
      [r["assertion_id"] for r in _st.human_strays(_ss, _sc, 5, run_id=2)], [2])
check("strays: taken back through the review trail as a rejection, under its own reviewer name",
      (_st.take_back(_ss, _st.human_strays(_ss, _sc, 5, run_id=2), "t"), _ss.rejected), (1, [(2, "rejected", _st.REVIEWER)]))

# a span the reading model refuses is recorded and not re-sent
import types as _ty  # noqa: E402
from src.stages import readings as _rd  # noqa: E402
from promythium_engine.types import Readings as _Rdg, as_jsonable as _aj  # noqa: E402
_REF = "gemini refused the prompt (PROHIBITED_CONTENT) -- real transcripts carry it"


class _RdStore:
    def __init__(self, meta=None):
        self.meta, self.added = dict(meta or {}), []
    def divisions_for(self, cid):
        return [{"idx": 0, "start_pos": 0.0, "end_pos": 60.0, "locator_type": "t", "title": None},
                {"idx": 1, "start_pos": 60.0, "end_pos": 120.0, "locator_type": "t", "title": None}]
    def observations_for(self, cid, modality=None, with_embedding=False): return []
    def entity_names(self): return {}
    def add_readings(self, cid, rows, run_id): self.added.extend(rows); return len(rows)
    def set_content_metadata(self, cid, patch): self.meta.update(patch)
    def words_for(self, cid): return [(1.0, 2.0, "hi"), (61.0, 62.0, "there")]
    def readings_for(self, cid): return []
    def observed_entities(self, cid, modality=None, role=None): return []


class _RdCfg:
    def __init__(self, model=None): self.m = model
    def section(self, name): return {"model": self.m} if (name == "readings" and self.m) else {}


def _persist(failed, store=None):
    st = store or _RdStore()
    body = _aj(_Rdg(items=(), model="gemini-3.8-flash", elapsed_s=0.1, failed=tuple(failed)))
    content = _ty.SimpleNamespace(id=1, metadata=st.meta, title="t", external_id="x")
    try:
        _rd.persist(st, _RdCfg(), content, 9, body, log=lambda *_: None)
        return st, "done"
    except RuntimeError as exc:
        return st, f"failed: {str(exc)[:40]}"
_s1, _o1 = _persist([(1, _REF)])
check("readings: a pass whose only failure is a refusal is complete, not failed", _o1, "done")
check("readings: the refusal is recorded on the content, with its span and the model that refused",
      [(r["start"], r["end"], r["model"]) for r in _s1.meta.get(_rd.REFUSED_KEY, [])], [(60.0, 120.0, "gemini-3.8-flash")])
_s2, _o2 = _persist([(0, "503 service unavailable"), (1, _REF)])
check("readings: a refusal beside a real failure still fails the pass, on the real one",
      _o2.startswith("failed: read none of 2 span(s): 503"), True)
check("readings: ...and the refusal in it is recorded all the same",
      len(_s2.meta.get(_rd.REFUSED_KEY, [])), 1)
_c = lambda st: _ty.SimpleNamespace(id=1, metadata=st.meta, title="t", external_id="x")  # noqa: E731
_spans = lambda st, cfg: [(s["start"], s["end"]) for s in (_rd.payload(st, cfg, _c(st)) or {}).get("spans", [])]  # noqa: E731
check("readings: a refused span is not offered again to the same model", _spans(_s1, _RdCfg()), [(0.0, 60.0)])
check("readings: nor when the operator names the model that refused it", _spans(_s1, _RdCfg("gemini-3.8-flash")), [(0.0, 60.0)])
check("readings: it goes back only when the operator names a different model",
      _spans(_s1, _RdCfg("gemini-4-pro")), [(0.0, 60.0), (60.0, 120.0)])

# review shows a cluster's small groups, where strays hide
from src import review as _rv  # noqa: E402


class _Space:
    """A cluster of three groups: 400 s in the guest's own episode, and two
    slivers (2 s and 9 s) in other episodes."""
    keys = [(10, "S0"), (11, "S3"), (12, "S1")]
    secs = [400.0, 2.0, 9.0]
    def groups_of(self, cid): return np.array([0, 1, 2])


class _SgStore:
    # every content here came from YouTube, so its clips link there
    def find_content_by_external_id(self, ext):
        return _types.SimpleNamespace(uri=f"https://www.youtube.com/watch?v={ext}")

    def cluster_samples(self, cluster_id, n=3, modality="voice", content_id=None):
        lab = {10: "S0", 11: "S3", 12: "S1"}[content_id]
        return [{"external_id": f"x{content_id}", "start_pos": 720.4, "local_label": lab,
                 "content_id": content_id, "words": "Zach, what the fuck?", "duration": 1.0}]


_sg = _rv.small_groups(_SgStore(), _Space(), 7)
check("review: the small groups are listed, smallest first, each with a sample to hear",
      [(g["content_id"], g["seconds"], g["sample"]["words"]) for g in _sg["groups"]],
      [(11, 2.0, "Zach, what the fuck?"), (12, 9.0, "Zach, what the fuck?")])
check("review: with how many, how much, and every one of them to leave out at once",
      (_sg["count"], _sg["seconds"], _sg["all"]), (2, 11.0, [[11, "S3"], [12, "S1"]]))
check("review: the group where the person really talks is never among them",
      any(g["content_id"] == 10 for g in _sg["groups"]), False)

# review lists a cluster's stray bits, inside any group
class _BitStore:
    # every content here came from YouTube, so its clips link there
    def find_content_by_external_id(self, ext):
        return _types.SimpleNamespace(uri=f"https://www.youtube.com/watch?v={ext}")

    """One diarizer label for a real clip AND the fragments, so no group is small;
    only the runs are."""
    def cluster_turns(self, cluster_id, modality="voice"):
        spans = [(695.7, 695.97), (697.0, 700.07), (911.5, 911.67), (912.4, 912.59),
                 (4111.8, 4113.8), (4114.2, 4115.0), (4116.0, 4119.8), (4120.3, 4120.7),
                 (4194.8, 4195.2), (4196.8, 4201.3), (4202.5, 4205.9), (4213.0, 4214.4),
                 (4215.1, 4217.9), (4219.6, 4226.1), (4253.9, 4260.8), (4261.0, 4262.8)]
        return [{"observation_id": 100 + i, "content_id": 293, "external_id": "loreXXXXXX1",
                 "title": "Zach The Sound Lad", "local_label": "SPEAKER_11", "start_pos": a, "end_pos": b}
                for i, (a, b) in enumerate(spans)]


_sb = _rv.stray_bits(_BitStore(), _types.SimpleNamespace(section=lambda n: {}), 4049)
check("review: the stray bits inside a group are found, one per run, where they start",
      [(b["start_pos"], b["observation_ids"]) for b in _sb["bits"]], [(695.7, [100, 101]), (911.5, [102, 103])])
check("review: with every stray turn to leave out, and none of the real clip",
      (_sb["count"], _sb["all"]), (2, [100, 101, 102, 103]))

# A stranger's picture is decoded under a ceiling, or refused. The oversized
# cases are a PNG HEADER declaring the size over a few bytes: the header is all
# a decompression bomb needs.
import io as _io  # noqa: E402
import struct as _struct  # noqa: E402
import zlib as _zlib  # noqa: E402

from PIL import Image as _PILImage  # noqa: E402

from promythium_engine import QueryImageRefused  # noqa: E402

from promythium_engine.capabilities.visual import decode_query_image as _decode_q  # noqa: E402


def _png_header(w, h):
    def chunk(t, d):
        return _struct.pack(">I", len(d)) + t + d + _struct.pack(">I", _zlib.crc32(t + d))
    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", _struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", _zlib.compress(b"\0" * 64)) + chunk(b"IEND", b""))


def _img(w, h, fmt="JPEG", **kw):
    b = _io.BytesIO()
    _PILImage.new("RGB", (w, h), (200, 30, 30)).save(b, fmt, **kw)
    return b.getvalue()


def _refusal(data, max_pixels=16_000_000):
    try:
        _decode_q(data, max_pixels)
    except QueryImageRefused as exc:
        return str(exc)
    return None


_MP = 16_000_000
# 24 MP is under Pillow's own 89 MP warning: only OUR ceiling refuses it, and
# the message proves which check did
check("picture: a header over the pixel ceiling is refused before any decode",
      _refusal(_png_header(6000, 4000)),
      "the picture is 6000x4000, over the 16,000,000 pixel limit")
# Pillow WARNS between 89 and 179 MP and decodes anyway; a caller who sets a
# ceiling that high must still not get a 100 MP decode
check("picture: Pillow's warning band is an error, whatever the ceiling",
      _refusal(_png_header(10000, 10000), 10 ** 9), "the picture is too large to read")
check("picture: a JPEG is drafted, never decoded at full size",
      _decode_q(_img(1920, 1080), _MP).size, (960, 540))
check("picture: a small one is left as it is",
      _decode_q(_img(64, 36, "PNG"), _MP).size, (64, 36))
_exif = _PILImage.Exif()
_exif[0x0112] = 6              # "rotate 90": a phone held upright
check("picture: a phone's rotation tag is applied",
      _decode_q(_img(200, 100, exif=_exif), _MP).size, (100, 200))
check("picture: a format off the list is refused",
      _refusal(_img(10, 10, "GIF")), "not a picture this can read (JPEG, PNG or WebP)")
check("picture: bytes that are no image are refused",
      _refusal(b"hello world"), "not a picture this can read (JPEG, PNG or WebP)")
_j = _img(1920, 1080)
check("picture: a truncated JPEG is refused at decode",
      _refusal(_j[: len(_j) // 3]), "the picture could not be decoded")


# Why the process ended. Watched on a stand-in `os`, never by wrapping the real
# `os._exit` of this test process.
import types as _types  # noqa: E402
from src import exitwatch as _exitwatch  # noqa: E402

_ew_lines, _ew_exits, _ew_hooks = [], [], []
_ew_os = _types.SimpleNamespace(_exit=lambda code: _ew_exits.append(code))
_exitwatch.install(emit=lambda msg, **kw: _ew_lines.append((msg, kw)), osmod=_ew_os,
                   register=_ew_hooks.append, fault_stream=None)


def _ew_library_that_bails():
    _ew_os._exit(0)


_ew_library_that_bails()
check("exitwatch: an os._exit still exits, with the code it was given", _ew_exits, [0])
# `or` a blank line, so a hook that wrote nothing FAILS here rather than
# crashing the file and hiding every check after it
_ew_first = (_ew_lines or [("", {})])[0]
check("exitwatch: ...after one line that names the caller and every thread",
      (_ew_first[0], _ew_first[1].get("code"), "_ew_library_that_bails" in _ew_first[1].get("caller", ""),
       "--- thread MainThread" in _ew_first[1].get("threads", "")),
      ("process ending through os._exit", 0, True, True))
for _h in _ew_hooks:
    _h()
_ew_last = (_ew_lines or [("", {})])[-1]
check("exitwatch: a normal finalisation writes its own line, with the stacks",
      (_ew_last[0], "--- thread" in _ew_last[1].get("threads", "")),
      ("process ending: the interpreter is finalising", True))


# section_activities: labels on a reading, each resting on a quote
from src.stages import section_activities as _tg  # noqa: E402
from promythium_engine.types import SectionActivities as _Tgs, ItemActivities as _TgI, ItemActivity as _TgT  # noqa: E402


class _TgCfg:
    def __init__(self, raw):
        self.raw = raw

    def section(self, name):
        return self.raw if name == "section_activities" else {}


_TG_LABELS = [{"name": "serious", "definition": "Something heavy.", "offered": True},
              {"name": "argument", "definition": "A  back-and-forth\n disagreement.", "offered": True},
              {"name": "story", "definition": "A narrated sequence.", "offered": False},
              {"name": "", "definition": "no name, dropped"},
              {"name": "story", "definition": "a second story, dropped"}]
check("section_activities: the settings keep each named, defined label once, in order",
      [(lab["name"], lab["definition"], lab["offered"])
       for lab in _tg.settings(_TgCfg({"version": "v2", "labels": _TG_LABELS}))["labels"]],
      [("serious", "Something heavy.", True), ("argument", "A back-and-forth disagreement.", True),
       ("story", "A narrated sequence.", False)])
check("section_activities: only the offered labels are offered",
      _tg.offered(_TgCfg({"version": "v2", "labels": _TG_LABELS})), ["serious", "argument"])
check("section_activities: no labels is off, and so is no section at all",
      (_tg.enabled(_TgCfg({"version": "v2", "labels": []})), _tg.enabled(_TgCfg({})),
       _tg.enabled(_TgCfg({"labels": _TG_LABELS}))), (False, False, True))
# whitespace, curly quotes, case and the punctuation a quote ends on do not
# count; a word that is not there does
check("section_activities: verbatim forgives the typography and nothing else",
      [_tg.verbatim(e, "Elias says “it’s over”.\nThey  argue.") for e in
       ("elias says \"it's over\"", "They argue.", "they argued", "", "Elias says it's over")],
      [True, True, False, False, False])


class _TgStore:
    def __init__(self, rows=()):
        self.rows, self.replaced = list(rows), None

    def divisions_for(self, cid):
        return [{"idx": i, "start_pos": i * 10.0, "end_pos": i * 10.0 + 10.0, "title": None}
                for i in range(3)]

    def readings_for(self, cid):
        return [{"id": 50 + i, "locator_type": "seconds", "start_pos": i * 10.0,
                 "end_pos": i * 10.0 + 10.0, "reading": text}
                for i, text in enumerate(("Dan and Elias argue about the rent for ten minutes.",
                                          "A caller tells a sad story about grief.",
                                          "They watch a clip."))]

    def section_activities_for(self, cid):
        return list(self.rows)

    def replace_section_activities(self, cid, tagged, run_id):
        self.replaced = (cid, list(tagged), run_id)
        return sum(max(1, len(t["activities"])) for t in tagged)


class _TgContent:
    id, external_id, title = 9, "vid9", "Ep"


_tg_on = _TgCfg({"version": "v2", "labels": _TG_LABELS})
# 50 labelled at v2, 51 labelled with NOTHING at v2 (one row, no label), 52 at v1
_tg_have = [{"reading_id": 50, "activity": "argument", "version": "v2"},
            {"reading_id": 51, "activity": None, "version": "v2"},
            {"reading_id": 52, "activity": "serious", "version": "v1"}]
_tgp = _tg.payload(_TgStore(_tg_have), _tg_on, _TgContent())
check("section_activities payload: only readings with no rows of the current version are handed over",
      [i["ref"] for i in _tgp.get("items") or []], ["52"])
check("section_activities payload: the item is the reading's text, keyed by position and by an opaque ref",
      (_tgp["items"][0]["idx"], _tgp["items"][0]["text"]), (0, "They watch a clip."))
check("section_activities payload: the labels ride along, with the version they are asked under",
      ([lab["name"] for lab in _tgp["labels"]], _tgp["version"], _tgp["instruction"]),
      (["serious", "argument", "story"], "v2", None))
check("section_activities payload: every reading labelled at this version is an empty payload",
      _tg.payload(_TgStore(_tg_have + [{"reading_id": 52, "activity": None, "version": "v2"}]),
                  _tg_on, _TgContent()), {})
check("section_activities payload: a new version offers every reading again",
      [i["ref"] for i in _tg.payload(_TgStore(_tg_have), _TgCfg({"version": "v3", "labels": _TG_LABELS}),
                                     _TgContent())["items"]], ["50", "51", "52"])
check("section_activities payload: no labels configured is an empty payload",
      _tg.payload(_TgStore(), _TgCfg({"version": "v2", "labels": []}), _TgContent()), {})

_tgs = _TgStore()
_tg_logs = []
_tg.persist(_tgs, _tg_on, _TgContent(), 77, {**_aj(_Tgs(items=(
    _TgI(idx=0, ref="50", activities=(_TgT("argument", "Dan and Elias argue about the rent."),
                                _TgT("serious", "a heated shouting match"),      # not in the reading
                                _TgT("prank", "the rent"))),                   # not a label
    _TgI(idx=1, ref="51", activities=(_TgT("story", "a sad story about GRIEF"),
                                _TgT("serious", "tells a sad story"))),
    _TgI(idx=2, ref="52", activities=(_TgT("serious", "nothing like this"),)),
    _TgI(idx=3, ref="999", activities=(_TgT("serious", "x"),))),                      # no such reading
    model="m", elapsed_s=0.0)), "version": "v1"}, log=_tg_logs.append)
_tg_rows = {t["reading_id"]: [(x["activity"], x["evidence"]) for x in t["activities"]] for t in _tgs.replaced[1]}
check("section_activities persist: a label is kept only when its quote is in the reading and its name configured",
      _tg_rows, {50: [("argument", "Dan and Elias argue about the rent.")],
                 51: [("story", "a sad story about GRIEF"), ("serious", "tells a sad story")],
                 52: []})
# asked under v1, landing after the config moved to v2: stamped v1, so the
# next payload offers them again under the definitions now configured
check("section_activities persist: each reading's rows carry its span, the version ASKED under and the reading id",
      [(t["reading_id"], t["start_pos"], t["end_pos"], t["version"]) for t in _tgs.replaced[1]],
      [(50, 0.0, 10.0, "v1"), (51, 10.0, 20.0, "v1"), (52, 20.0, 30.0, "v1")])
check("section_activities persist: what was dropped is counted in the run's line",
      [("2 label(s) dropped, the evidence is not in the reading" in _tg_logs[-1],
        "1 label(s) dropped, not in section_activities.labels" in _tg_logs[-1],
        "1 item(s) no longer match a reading" in _tg_logs[-1])], [(True, True, True)])
_tgs2 = _TgStore()
_tg.persist(_tgs2, _tg_on, _TgContent(), 78, _aj(_Tgs(items=(
    _TgI(idx=0, ref="50", activities=(_TgT("serious", "argue about the rent"),)),), model="m", elapsed_s=0.0)),
    log=lambda m: None)
check("section_activities persist: without an echoed version the configured one is stamped",
      _tgs2.replaced[1][0]["version"], "v2")
try:
    _tg.persist(_TgStore(), _tg_on, _TgContent(), 79, _aj(_Tgs(
        items=(), model="m", elapsed_s=0.0, failed=((0, "analyzer endpoint answered 503"),))),
        log=lambda m: None)
    _tg_loud = "landed"
except RuntimeError as exc:
    _tg_loud = str(exc)
check("section_activities persist: a pass that labelled nothing fails loudly, with the reason",
      _tg_loud, "labelled none of 1 reading(s): analyzer endpoint answered 503")

# The readings index carries the OFFERED labels under the current version only
from src.stages.index_readings import documents as _tg_docs  # noqa: E402


class _TgIxStore(_TgStore):
    def entity_names(self):
        return {}

    def entity_spans(self, cid, role="speaker", settled_only=False):
        return []

    def observed_entities(self, cid, modality="face", role="present"):
        return []

    def observations_for(self, cid, modality="text", with_embedding=False):
        return []

    def chapters_for(self, cid):
        return []


_TgContent.published_at = "2026-01-01"
_tg_ix = _TgIxStore([{"reading_id": 50, "activity": "argument", "version": "v2"},
                     {"reading_id": 50, "activity": "story", "version": "v2"},
                     {"reading_id": 51, "activity": "serious", "version": "v1"}])
check("index_readings: a document carries its offered labels of the current version",
      [(d["observation_id"], d["activities"]) for d in _tg_docs(_tg_ix, _TgContent(), _tg_on)],
      [(50, ["argument"]), (51, []), (52, [])])
check("index_readings: with labels off a document carries none",
      [d["activities"] for d in _tg_docs(_tg_ix, _TgContent())], [[], [], []])

# `index_readings` is REFRESHED by section_activities, not after them: a content
# never labelled is still indexed, and labels landing re-index it
_tg_base = [(1, "ingest", "2026-01-01T00:00:00"), (1, "transcribe", "2026-01-01T00:01:00"),
            (1, "diarize", "2026-01-01T00:01:00"), (1, "segment", "2026-01-01T00:02:00"),
            (1, "attribute", "2026-01-01T00:03:00"), (1, "sections", "2026-01-01T00:04:00"),
            (1, "readings", "2026-01-01T00:05:00")]
check("scheduler: a content never labelled is still offered to the readings index",
      ("index_readings", 1) in {(w.stage, w.content_id) for w in
                                _PlanScheduler(_PlanFakeStore(_tg_base)).host_ready()}, True)
_tg_indexed = _tg_base + [(1, "index_readings", "2026-01-01T00:06:00")]
check("scheduler: ...and once indexed it is current",
      ("index_readings", 1) in {(w.stage, w.content_id) for w in
                                _PlanScheduler(_PlanFakeStore(_tg_indexed)).host_ready()}, False)
check("scheduler: labels landing after the index make it stale",
      ("index_readings", 1) in {(w.stage, w.content_id) for w in _PlanScheduler(_PlanFakeStore(
          _tg_indexed + [(1, "section_activities", "2026-01-01T00:07:00")])).host_ready()}, True)
check("scheduler: a re-run of section_activities reaches the index in the dependents walk",
      "index_readings" in dependents("section_activities"), True)

# A new workspace: nobody has named a voice, so there are no prints, and what was
# said is still offered to be searched
_nw_offered = lambda runs: {(w.stage, w.content_id) for w in _PlanScheduler(_PlanFakeStore(runs)).host_ready()}  # noqa: E731
_nw_cut = [(1, "ingest", "2026-01-01T00:00:00"), (1, "transcribe", "2026-01-01T00:01:00"),
           (1, "diarize", "2026-01-01T00:01:00"), (None, "cluster", "2026-01-01T00:01:30"),
           (1, "segment", "2026-01-01T00:02:00")]
_nw_named = _nw_cut + [(1, "attribute", "2026-01-01T00:03:00"), (1, "index", "2026-01-01T00:04:00")]
check("scheduler: with nobody named yet, attribute runs once and the index follows it",
      [("attribute", 1) in _nw_offered(_nw_cut), ("index", 1) in _nw_offered(_nw_named[:-1]),
       ("attribute", 1) in _nw_offered(_nw_named), ("index", 1) in _nw_offered(_nw_named)],
      [True, True, False, False])
check("scheduler: the first prints make attribute stale",
      ("attribute", 1) in _nw_offered(_nw_named + [(None, "label", "2026-01-01T00:05:00"),
                                                   (None, "build_prints", "2026-01-01T00:06:00")]), True)

# An account stop holds paid work rather than re-offering it to fail again.
from src.scheduler import account_stop as _astop, hold_paid as _hold_paid  # noqa: E402
_A402 = ('persist failed: labelled none of 12 reading(s): RuntimeError: analyzer endpoint '
         'https://generativelanguage.googleapis.com/v1beta/models/gemini-3.8-flash:generateContent '
         'answered 402: {"error": {"code": 402, "message": "Your prepayment c')
_A429 = ('RuntimeError: analyzer endpoint https://generativelanguage.googleapis.com/v1beta/models/'
         'gemini-3.8-flash:generateContent answered 429: {"error": {"code": 429, "message": '
         '"You exceeded your current quota", "status": "RESOURCE_EXHAUSTED"}}')
check("account stop: the real 402 and 429 are read, and so is the not-sent note after one",
      [_astop(_A402), _astop(_A429), _astop("not sent: " + _A429[:180])], [402, 429, 429])
check("account stop: the engine's sentence alone is enough, with the body cut off",
      [_astop(_A402.split(" {")[0]), _astop("not sent: " + _A429.split(" {")[0])], [402, 429])
check("account stop: the endpoint's own JSON code counts, escaped by a wrapper or not",
      [_astop('POST /api/analyze: 424 {"detail":"x {\\"code\\": 402, y"}'),
       _astop('{"error": {"code": 429}}')], [402, 429])
check("account stop: an ordinary failure, a refusal and a 402 in passing hold nothing",
      [_astop("RuntimeError: analyzer endpoint https://x answered 503: overloaded"),
       _astop("gemini refused the prompt (PROHIBITED_CONTENT)"),
       _astop("the reading mentions code 402 and answered 4020 calls"), _astop(None)],
      [None, None, None, None])


class _HoldStore:
    def __init__(self, holds=None):
        self.meta = {"holds": dict(holds)} if holds else {}
    def workspace_metadata(self): return dict(self.meta)
    def set_workspace_metadata(self, patch): self.meta.update(patch)


class _ErrLog:
    def __init__(self): self.error_lines, self.info_lines = [], []
    def __call__(self, m): self.info_lines.append(m)
    def error(self, m): self.error_lines.append(m)


_hs, _hl = _HoldStore({"embed": "2026-09-01 00:00:00"}), _ErrLog()
from datetime import datetime as _hdt, timezone as _htz  # noqa: E402
_hnow = _hdt(2026, 9, 29, 20, 44, 5, tzinfo=_htz.utc)
_hnew = _hold_paid(_hs, 402, log=_hl, now=_hnow, workspace="demo")
check("account stop: every paid stage is held, with the status and the time as the reason",
      (_hnew, _hs.meta["holds"]),
      (["analyze", "content_summaries", "moment_traits", "readings", "section_activities"],
       {"embed": "2026-09-01 00:00:00",
        "analyze": "2026-09-29 20:44:05, the analyzer answered 402",
        "content_summaries": "2026-09-29 20:44:05, the analyzer answered 402",
        "moment_traits": "2026-09-29 20:44:05, the analyzer answered 402",
        "readings": "2026-09-29 20:44:05, the analyzer answered 402",
        "section_activities": "2026-09-29 20:44:05, the analyzer answered 402"}))
_hold_paid(_hs, 402, log=_hl, now=_hnow, workspace="demo")
_hold_paid(_hs, 429, log=_hl, now=_hnow, workspace="demo")
check("account stop: logged ONCE, at error level, naming the release endpoint",
      (len(_hl.error_lines), _hl.info_lines, "402" in _hl.error_lines[0],
       "POST /api/demo/admin/release-paid" in _hl.error_lines[0]), (1, [], True, True))

# a pass the account stopped part way keeps what landed and fails with the
# analyzer's words, so it is held rather than struck off as done
_tga_s = _TgStore()
try:
    _tg.persist(_tga_s, _tg_on, _TgContent(), 80, {**_aj(_Tgs(
        items=(_TgI(idx=0, ref="50", activities=(_TgT("argument", "argue about the rent"),)),),
        model="m", elapsed_s=0.0,
        failed=((1, "RuntimeError: " + _A402.split("RuntimeError: ", 1)[1]),
                (2, "not sent: RuntimeError: analyzer endpoint https://x answered 402: {")))),
        "refs": {"0": "50", "1": "51", "2": "52"}}, log=lambda m: None)
    _tga_out = "landed"
except RuntimeError as exc:
    _tga_out = str(exc)
check("section_activities persist: a pass the account stopped keeps what it labelled and fails as held",
      ([t["reading_id"] for t in _tga_s.replaced[1]], _tga_out.startswith(
          "labelled 1 of 3 reading(s), then the account stopped: RuntimeError: analyzer endpoint"),
       _astop(_tga_out)), ([50], True, 402))


# a refusal (PROHIBITED_CONTENT) is recorded by reading and never bought again
class _TgMetaStore(_TgStore):
    def __init__(self, rows=()):
        super().__init__(rows)
        self.meta = {}
    def set_content_metadata(self, cid, patch): self.meta.update(patch)


_tgr_s = _TgMetaStore()
_tgr_c = _ty.SimpleNamespace(id=9, external_id="vid9", title="Ep", metadata=_tgr_s.meta)
_tgr_logs = []
_tg.persist(_tgr_s, _tg_on, _tgr_c, 81, {**_aj(_Tgs(
    items=(_TgI(idx=0, ref="50", activities=()),), model="gemini-3.8-flash", elapsed_s=0.0,
    failed=((1, "RuntimeError: " + _REF),))), "refs": {"0": "50", "1": "51"}},
    log=_tgr_logs.append)
check("section_activities persist: a refused reading is recorded with the model, and the pass is complete",
      ([(r["reading_id"], r["model"]) for r in _tgr_s.meta.get(_tg.REFUSED_KEY, [])],
       "1 reading(s) refused by gemini-3.8-flash" in _tgr_logs[-1]),
      ([(51, "gemini-3.8-flash")], True))
check("section_activities payload: a refused reading is never handed over again",
      [i["ref"] for i in _tg.payload(_TgMetaStore([{"reading_id": 50, "activity": None, "version": "v2"}]),
                                     _tg_on, _tgr_c)["items"]], ["52"])
try:
    _tg.persist(_TgMetaStore(), _tg_on, _tgr_c, 82, {**_aj(_Tgs(
        items=(), model="m", elapsed_s=0.0, failed=((0, "RuntimeError: " + _REF),))),
        "refs": {"0": "50"}}, log=lambda m: None)
    _tgr_only = "landed"
except Exception as exc:                # noqa: BLE001
    _tgr_only = f"{type(exc).__name__}: {exc}"
check("section_activities persist: a pass whose only failure is a refusal lands, it does not fail",
      _tgr_only, "landed")

# readings: the same rule for a partial pass the account stopped
from promythium_engine.types import SpanReading as _SpanR  # noqa: E402
_rd_part = _RdStore()
try:
    _rd.persist(_rd_part, _RdCfg(), _ty.SimpleNamespace(id=1, metadata={}, title="t", external_id="x"), 9,
                _aj(_Rdg(items=(_SpanR(idx=0, start=0.0, end=60.0, text="They talk.", model="m"),),
                         model="m", elapsed_s=0.1, failed=((1, "RuntimeError: " + _A429.split(": ", 1)[1]),))),
                log=lambda *_: None)
    _rd_out = "landed"
except RuntimeError as exc:
    _rd_out = str(exc)
check("readings persist: a pass the account stopped keeps what it read and fails as held",
      (len(_rd_part.added), _rd_out.startswith("read 1 of 2 span(s), then the account stopped"),
       _astop(_rd_out)), (1, True, 429))


# content_summaries: a summary of each content, every point citing its moment.
from src.stages import content_summaries as _rc  # noqa: E402
from promythium_engine.types import ContentSummary as _RcR, SummaryPoint as _RcP  # noqa: E402
from src.scheduler import REFUSAL_MARKERS as _RC_MARKERS  # noqa: E402


class _RcCfg:
    def __init__(self, summaries=None, public=None):
        self.summaries, self.public = summaries, public

    def section(self, name):
        if name == "content_summaries":
            return self.summaries or {}
        return (self.public or {}) if name == "public" else {}


_RC_ON = {"version": "v1", "instruction": "Summarise this episode.", "min_points": 3,
          "max_points": 6, "min_kept": 2}
_RC_TEXT = {50: "Elias opens the show (t=5). Dan and Elias argue about the rent for ten "
                "minutes (t=120). They make up (t=400).",
            51: "A caller tells a “sad” story about grief (t=700), and nobody laughs.",
            52: "They watch a clip of a dog."}


class _RcStore:
    """Three readings on three divisions; a settled speaker per stretch and an
    UNSETTLED guess over the whole content, heard only with the gate off."""
    def __init__(self, summary=None):
        self.summary, self.replaced, self.meta = summary, None, {}

    def divisions_for(self, cid):
        return [{"idx": i, "start_pos": i * 600.0, "end_pos": i * 600.0 + 600.0,
                 "title": t, "locator_type": "seconds"}
                for i, t in enumerate(("Cold open", None, None))]

    def readings_for(self, cid):
        return [{"id": rid, "locator_type": "seconds", "start_pos": (rid - 50) * 600.0,
                 "end_pos": (rid - 50) * 600.0 + 600.0, "reading": text}
                for rid, text in _RC_TEXT.items()]

    def chapters_for(self, cid):
        return [{"start_pos": 600.0, "title": "Calls"}]

    def entity_names(self):
        return {1: "Elias", 2: "Dan", 3: "Unsure"}

    def entity_spans(self, cid, role="speaker", settled_only=False):
        rows = [(0.0, 500.0, 1, 0.9), (500.0, 600.0, 2, 0.9), (600.0, 700.0, 2, 0.9),
                (650.0, 660.0, 1, 0.9)]
        return rows if settled_only else rows + [(0.0, 1800.0, 3, 0.4)]

    def content_summary_for(self, cid):
        return self.summary

    def replace_observations(self, cid, observations, modality=None, run_id=None,
                             evidence_type=None, evidence_types=None, force=False):
        self.replaced = (cid, list(observations), modality, run_id, evidence_type)
        return [1]

    def set_content_metadata(self, cid, patch):
        self.meta.update(patch)


def _rc_content(meta=None):
    return _ty.SimpleNamespace(id=9, external_id="vid9", title="Ep 9", published_at="2026-04-17T00:00:00",
                               extent=1800.0, extent_unit="seconds",
                               metadata=meta if meta is not None else {})


check("content_summaries: an empty version is off, so is no instruction, and so is no section",
      (_rc.enabled(_RcCfg({**_RC_ON, "version": ""})), _rc.enabled(_RcCfg({**_RC_ON, "instruction": " "})),
       _rc.enabled(_RcCfg({})), _rc.enabled(_RcCfg(_RC_ON))), (False, False, False, True))
check("content_summaries: bounds from an environment override are numbers, and held sane",
      (lambda c: (c["min_points"], c["max_points"], c["min_kept"]))(
          _rc.settings(_RcCfg({"min_points": "4", "max_points": "2", "min_kept": "9"}))), (4, 4, 4))
from src import config as _rc_config  # noqa: E402
_rc_shipped = _rc.settings(_rc_config.load())
# A paid stage ships off: a deployment turns it on with its own version.
check("content_summaries: config.yaml ships it OFF, with an instruction and the limits in place",
      (_rc.enabled(_rc_config.load()), _rc_shipped["version"], bool(_rc_shipped["instruction"]),
       _rc_shipped["min_points"], _rc_shipped["max_points"], _rc_shipped["min_kept"]),
      (False, "", True, 3, 6, 2))
import yaml as _ns_yaml  # noqa: E402
_ns = _ns_yaml.safe_load((pathlib.Path(__file__).resolve().parents[1] / "config.yaml").read_text())
check("section_activities: config.yaml ships no labels, so it is off until a deployment lists its own",
      _ns["section_activities"]["labels"], [])
check("content_summaries: the shipped instruction has no double hyphen in it",
      "--" in _rc_shipped["instruction"], False)
check("content_summaries payload: switched off, nothing is offered",
      _rc.payload(_RcStore(), _RcCfg({**_RC_ON, "version": ""}), _rc_content()), {})

_rcp = _rc.payload(_RcStore(), _RcCfg(_RC_ON), _rc_content())
check("content_summaries payload: every published reading in order, keyed by position and an opaque ref",
      [(i["idx"], i["ref"], i["start"], i["end"], i["text"][:12]) for i in _rcp.get("items") or []],
      [(0, "50", 0.0, 600.0, "Elias opens "), (1, "51", 600.0, 1200.0, "A caller tel"),
       (2, "52", 1200.0, 1800.0, "They watch a")])
check("content_summaries payload: the chapter a reading starts in, else its division's title",
      [i["chapter"] for i in _rcp["items"]], ["Cold open", "Calls", "Calls"])
check("content_summaries payload: who spoke, most seconds first, through the public gate (no unsettled guess)",
      [i["speakers"] for i in _rcp["items"]], [["Elias", "Dan"], ["Dan", "Elias"], []])
check("content_summaries payload: ...and with the gate off the guess is heard too",
      _rc.payload(_RcStore(), _RcCfg(_RC_ON, {"heard_needs_settling": False}),
                  _rc_content())["items"][2]["speakers"], ["Unsure"])
check("content_summaries payload: the content's title and date, the instruction, the limits and the version",
      (_rcp["context"], _rcp["instruction"], _rcp["min_points"], _rcp["max_points"], _rcp["version"]),
      ({"title": "Ep 9", "date": "2026-04-17"}, "Summarise this episode.", 3, 6, "v1"))
check("content_summaries payload: a summary of the current version is bought, so nothing is offered",
      _rc.payload(_RcStore({"line": "x", "version": "v1", "points": []}), _RcCfg(_RC_ON), _rc_content()), {})
check("content_summaries payload: a summary of an older version is offered again",
      len(_rc.payload(_RcStore({"line": "x", "version": "v0", "points": []}), _RcCfg(_RC_ON),
                      _rc_content())["items"]), 3)

# A point's second: the first (t=N) in its reading at or after the quote,
# else the reading's start
_RC_T = _RC_TEXT[50]
check("content_summaries: a point lands on the first stamp at or after its quote, never one before it",
      [_rc.point_time(_RC_T, q, 0.0) for q in
       ("Elias opens the show", "argue about the rent", "They make up", "they   MAKE up.",
        "the rent for ten minutes (t=120)")],
      [5.0, 120.0, 400.0, 400.0, 120.0])
check("content_summaries: a quote after the last stamp, or not in the reading, lands on the reading's start",
      [_rc.point_time("A stamp (t=50) and then nothing more", "nothing more", 30.0),
       _rc.point_time(_RC_T, "not in it", 12.0), _rc.point_time(_RC_TEXT[52], "a clip", 1200.0)],
      [30.0, 12.0, 1200.0])

# ...and a stamp that cites a range or a list lands on its first second
check("content_summaries: a range or a list stamp counts, on its first second",
      [_rc.point_time("Nate says it (t=2847–2851). Later (t=3000).", "Nate says it", 0.0),
       _rc.point_time("The bar closes (t=1004–t=1021) and then (t=1100).", "the bar closes", 0.0),
       _rc.point_time("They rent two houses (t=101, t=124). Then (t=204).", "two houses", 0.0)],
      [2847.0, 1004.0, 101.0])

# The verbatim filter: a quote must be IN the reading its point names
_rc_s = _RcStore()
_rc_logs = []
_rc.persist(_rc_s, _RcCfg(_RC_ON), _rc_content(), 77, {**_aj(_RcR(
    line="Dan and Elias fight over rent, a caller grieves, and a dog.", points=(
        _RcP("They watch a dog.", "They watch a clip of a dog", idx=2, ref="52"),
        _RcP("They argue.", "Dan and Elias argue about the rent", idx=0, ref="50"),
        _RcP("Elias screams at the crew.", "Elias screams at the crew", idx=0, ref="50"),   # fabricated
        _RcP("A caller grieves.", 'tells a "sad" story about GRIEF', idx=1, ref="51"),
        _RcP("Elias opens.", "Elias opens the show", idx=1, ref="51"),     # quotes a DIFFERENT reading
        _RcP("Invented.", "anything", idx=-1, ref=None)),                   # a number naming no reading
    model="gemini-3.8-flash", elapsed_s=0.1)), "version": "v1"}, log=_rc_logs.append)
_rc_obs = _rc_s.replaced[1][0]
check("content_summaries persist: a point is kept only when its quote is verbatim in the reading it names",
      [(p["reading_id"], p["text"]) for p in _rc_obs.evidence["points"]],
      [(50, "They argue."), (51, "A caller grieves."), (52, "They watch a dog.")])
check("content_summaries persist: each kept point carries its second, and they are in the order they happen",
      [(p["t"], p["evidence"]) for p in _rc_obs.evidence["points"]],
      [(120.0, "Dan and Elias argue about the rent"), (700.0, 'tells a "sad" story about GRIEF'),
       (1200.0, "They watch a clip of a dog")])
check("content_summaries persist: ONE analysis/content_summary row spanning the content, the line as its text",
      (len(_rc_s.replaced[1]), _rc_obs.modality, _rc_obs.evidence_type, _rc_obs.start_pos, _rc_obs.end_pos,
       _rc_obs.text, _rc_obs.produced_by_run_id, _rc_s.replaced[2:]),
      (1, "analysis", "content_summary", 0.0, 1800.0,
       "Dan and Elias fight over rent, a caller grieves, and a dog.", 77, ("analysis", 77, "content_summary")))
check("content_summaries persist: the evidence is {version, model, line, points}, stamped with the version asked under",
      (sorted(_rc_obs.evidence), _rc_obs.evidence["version"], _rc_obs.evidence["model"]),
      (["line", "model", "points", "version"], "v1", "gemini-3.8-flash"))
check("content_summaries persist: what was dropped is counted in the run's line",
      ("2 dropped, the evidence is not in the reading" in _rc_logs[-1],
       "1 dropped, no such reading" in _rc_logs[-1], "3 point(s)" in _rc_logs[-1]), (True, True, True))
_rc_s0 = _RcStore()
_rc.persist(_rc_s0, _RcCfg(_RC_ON), _rc_content(), 78, {**_aj(_RcR(
    line="A line.", points=(_RcP("a", "They make up", 0, "50"), _RcP("b", "a clip of a dog", 2, "52")),
    model="m", elapsed_s=0.0)), "version": "v0"}, log=lambda m: None)
check("content_summaries persist: a version bumped since the claim does not relabel the old prompt's summary",
      _rc_s0.replaced[1][0].evidence["version"], "v0")

# Fewer than min_kept points surviving is a FAILED run, in words the planner
# reads as "will not pass on a retry"
_rc_few = _RcStore()
try:
    _rc.persist(_rc_few, _RcCfg(_RC_ON), _rc_content(), 79, {**_aj(_RcR(
        line="A line.", points=(_RcP("real", "They make up", 0, "50"),
                                _RcP("made up", "Dan storms out", 0, "50"),
                                _RcP("made up too", "a cat", 2, "52")),
        model="m", elapsed_s=0.0)), "version": "v1"}, log=lambda m: None)
    _rc_few_out = "landed"
except RuntimeError as exc:
    _rc_few_out = str(exc)
check("content_summaries persist: fewer than two points quoting their reading fails the run, and writes nothing",
      (_rc_few_out.startswith("no summary: 1 of 3 point(s) quote the reading they name, and a summary needs 2"),
       _rc_few.replaced), (True, None))
check("content_summaries persist: ...and the failure is one the planner holds rather than re-buying hourly",
      any(m in _rc_few_out for m in _RC_MARKERS), True)
try:
    _rc.persist(_RcStore(), _RcCfg(_RC_ON), _rc_content(), 80, _aj(_RcR(
        line=" ", points=(), model="m", elapsed_s=0.0)), log=lambda m: None)
    _rc_noline = "landed"
except RuntimeError as exc:
    _rc_noline = str(exc)
check("content_summaries persist: an answer with no line fails too", _rc_noline, "no summary: the answer has no line")

# A refusal is recorded on the content and never sent again
_rc_rs = _RcStore()
_rc_rc = _rc_content(_rc_rs.meta)
_rc_rlog = []
try:
    _rc.persist(_rc_rs, _RcCfg(_RC_ON), _rc_rc, 81, {**_aj(_RcR(
        line="", points=(), model="gemini-3.8-flash", elapsed_s=0.0, failed=("RuntimeError: " + _REF,))),
        "version": "v1"}, log=_rc_rlog.append)
    _rc_refused = "landed"
except Exception as exc:                # noqa: BLE001
    _rc_refused = f"{type(exc).__name__}: {exc}"
check("content_summaries persist: a refusal is recorded with the model and the version, and the run lands",
      (_rc_refused, (_rc_rs.meta.get(_rc.REFUSED_KEY) or {}).get("model"),
       (_rc_rs.meta.get(_rc.REFUSED_KEY) or {}).get("version"),
       _rc_rs.replaced, any("recorded and not re-sent" in m for m in _rc_rlog)),
      ("landed", "gemini-3.8-flash", "v1", None, True))
check("content_summaries payload: a refused content is never handed over again",
      _rc.payload(_RcStore(), _RcCfg(_RC_ON), _rc_rc), {})

# An account stop fails the run with the analyzer's own words: held, not struck off
for _rc_code, _rc_words in ((402, _A402), (429, _A429)):
    try:
        _rc.persist(_RcStore(), _RcCfg(_RC_ON), _rc_content(), 82, {**_aj(_RcR(
            line="", points=(), model="m", elapsed_s=0.0,
            failed=("RuntimeError: " + _rc_words.split("RuntimeError: ", 1)[1],))), "version": "v1"},
            log=lambda m: None)
        _rc_stop = "landed"
    except RuntimeError as exc:
        _rc_stop = str(exc)
    check(f"content_summaries persist: a {_rc_code} fails the run in words the dispatch surface reads as a hold",
          (_rc_stop.startswith("no summary, the account stopped: RuntimeError: analyzer endpoint"),
           _astop(_rc_stop)), (True, _rc_code))
try:
    _rc.persist(_RcStore(), _RcCfg(_RC_ON), _rc_content(), 83, _aj(_RcR(
        line="", points=(), model="m", elapsed_s=0.0,
        failed=("RuntimeError: analyzer endpoint https://x answered 503: busy",))), log=lambda m: None)
    _rc_503 = "landed"
except RuntimeError as exc:
    _rc_503 = str(exc)
check("content_summaries persist: an ordinary failure fails the run and holds nothing",
      (_rc_503, _astop(_rc_503)), ("no summary: RuntimeError: analyzer endpoint https://x answered 503: busy", None))

# The public shape: each point's ref is the moment ref the site links
check("content_summaries: the public summary is the line and each point at its second, as a moment ref",
      _rc.public_summary(_RcStore({"line": "L", "version": "v1", "points": [
          {"text": "They argue.", "evidence": "argue", "reading_id": 50, "t": 120.0},
          {"text": "A dog.", "evidence": "dog", "reading_id": 52, "t": 1200.5}]}), _rc_content()),
      {"version": "v1", "line": "L", "points": [{"text": "They argue.", "t": 120.0, "ref": "vid9@120.00"},
                                                {"text": "A dog.", "t": 1200.5, "ref": "vid9@1200.50"}]})
check("content_summaries: no summary is None, not an empty one",
      (_rc.public_summary(_RcStore(), _rc_content()),
       _rc.public_summary(_RcStore({"line": " ", "points": []}), _rc_content())), (None, None))


# A content_summaries unit on the agent: the readings to the engine, the version back.
class _RcEngine(_StubEngine):
    asked = []

    def content_summary(self, items, instruction, context=None, min_points=3, max_points=6):
        self.asked.append((list(items), instruction, context, min_points, max_points))
        return _RcR(line="L", points=(_RcP("p", "q", 0, "50"),), model="m", elapsed_s=0.1)


with _tf3.TemporaryDirectory() as _rctmp:
    _rcag = _Agent(host_url="http://host", engine=_RcEngine(), cfg=_StubCfg(),
                   media_dir=_rctmp, log=lambda m: None)
    _rcag.posted = []
    _rcag._post = lambda job, unit, body: (_rcag.posted.append(body), True)[1]
    _rcag._payload_unit({"workspace": "t"}, {"run_id": 9, "capability": "content_summaries", "input": {
        "items": [{"idx": 0, "ref": "50", "start": 0.0, "end": 600.0, "text": "They argue."}],
        "context": {"title": "Ep 9", "date": "2026-04-17"}, "instruction": "Summary.",
        "min_points": 2, "max_points": 4, "version": "v1"}})
    check("agent: a content_summaries unit hands the engine the readings, the instruction, the context and the limits",
          _RcEngine.asked[-1], ([{"idx": 0, "ref": "50", "start": 0.0, "end": 600.0, "text": "They argue."}],
                                "Summary.", {"title": "Ep 9", "date": "2026-04-17"}, 2, 4))
    check("agent: ...and posts the summary back with the version it was asked under",
          [(b["capability"], b["result"].get("version"), b["result"]["line"], b["result"]["points"][0]["ref"])
           for b in _rcag.posted], [("content_summaries", "v1", "L", "50")])

# The total and the exit must stay the LAST lines: a check below them never runs.
import subprocess as _sw_sp  # noqa: E402
_sw = _sw_sp.run([sys.executable, "-m", "src.sweep", "--help"], capture_output=True, text=True,
                 cwd=str(pathlib.Path(__file__).resolve().parents[1]))
check("python -m src.sweep runs as a command and offers --reclaim",
      (_sw.returncode, "--reclaim" in _sw.stdout, "--workspace" in _sw.stdout), (0, True, True))

# Borrowing another workspace's gallery (#57): its qualifying people and their
# prints, copied by name, forced in, replaced on the next borrow, and never
# wiped by a print built here.
import tempfile as _tf57  # noqa: E402
from src import borrow as _borrow  # noqa: E402
from src import gallery as _gal57  # noqa: E402
from src.adapters.sqlite_store import SqliteStore as _SS57  # noqa: E402
from src.models import Embedding as _Emb57  # noqa: E402

_d57 = _tf57.TemporaryDirectory()
_src57 = _SS57(f"{_d57.name}/w.db", workspace="source")
_dst57 = _SS57(f"{_d57.name}/w.db", workspace="target")


def _v57(i, dim=4):
    v = np.zeros(dim, dtype="float32")
    v[i % dim] = 1.0
    return v


def _print57(store, eid, modality, i, version=None):
    store.add_embeddings([_Emb57(id=None, entity_id=eid, modality=modality, model="m", model_version=version,
                                 dim=4, vec=_v57(i).tobytes(), partition="2020-2022",
                                 produced_by_run_id=_runs57.setdefault(store.workspace_slug, store.start_run("build_prints", None))
                                 if store.workspace_slug not in _runs57 else _runs57[store.workspace_slug])])


_runs57: dict = {}


_ana, _bo, _out = (_src57.entity_id(n) for n in ("Ana", "Bo", "Out"))
_caller = _src57.entity_id("Caller", "caller")
_gone = _src57.entity_id("Gone")
for _e in (_ana, _bo, _caller, _gone):
    _src57.set_gallery_override(_e, True)
_src57.set_gallery_override(_out, False)
for _e, _m, _i in ((_ana, "voice", 0), (_ana, "voice", 1), (_ana, "face", 2), (_bo, "voice", 3),
                   (_out, "voice", 0), (_caller, "voice", 1), (_gone, "voice", 2)):
    _print57(_src57, _e, _m, _i)
_thin = _src57.entity_id("Thin")  # qualifies by nothing: no appearances, no override
_print57(_src57, _thin, "voice", 3)
# a person labelled here already, with a print built here, and one purged here
_cy = _dst57.entity_id("Cy")
_print57(_dst57, _cy, "voice", 0)
_dst57.purge_entity(_dst57.entity_id("Gone"))
_gcfg57 = {"exclude_types": ["caller"]}
_got57 = _borrow.borrow(_src57, _dst57, _gcfg57, "source")
_here57 = {e.name: e for e in _dst57.get_entities()}
check("borrow: the source's gallery, by name, forced in here and saying where from; not those out of it, excluded, unqualified or purged here",
      (_got57, sorted(_here57), [(_here57[n].gallery_override, _here57[n].metadata.get("borrowed_from", {}).get("workspace")) for n in ("Ana", "Bo")]),
      ({"people": 2, "prints": {"voice": 3, "face": 1}, "refused": ["Gone"]}, ["Ana", "Bo", "Cy"], [(True, "source"), (True, "source")]))
_vox57 = lambda: sorted((_dst57.entity_names()[e], [round(float(x), 1) for x in v]) for e, v in _dst57.entity_vectors("voice"))
check("borrow: the prints as they are, beside the ones built here",
      _vox57(), [("Ana", [0.0, 1.0, 0.0, 0.0]), ("Ana", [1.0, 0.0, 0.0, 0.0]), ("Bo", [0.0, 0.0, 0.0, 1.0]), ("Cy", [1.0, 0.0, 0.0, 0.0])])
_borrow.borrow(_src57, _dst57, _gcfg57, "source")
check("borrow again: the borrowed prints replaced, not doubled", len(_dst57.entity_vectors("voice")), 4)
_dst57.clear_entity_embeddings("voice")
check("a print built here clears only this workspace's own: the borrowed stay",
      sorted({_dst57.entity_names()[e] for e, _ in _dst57.entity_vectors("voice")}), ["Ana", "Bo"])
_ids57, _ = _gal57.matrix(_dst57, {}, "voice")
check("borrowed people compete for turns here", sorted({_dst57.entity_names()[int(e)] for e in _ids57}), ["Ana", "Bo"])
_src57.close()
_dst57.close()
_d57.cleanup()

print(f"\n{PASS} passed, {FAIL} failed")
sys.exit(1 if FAIL else 0)
