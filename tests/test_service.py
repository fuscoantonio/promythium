"""The service's moving parts, against a real store and real routes.

    ./venv/bin/python tests/test_service.py

Covers the dispatch surface over HTTP (the protocol is what is under test), the
fence (a reclaimed lease refuses the late writer), and the workers.
"""
import json
import pathlib
import sys
import tempfile
import threading
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from fastapi import FastAPI, HTTPException  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from src import config as config_mod  # noqa: E402
from src import dispatch as dispatch_mod  # noqa: E402
from src import serving as serving_mod  # noqa: E402
from src import management as management_mod  # noqa: E402
from src import serving  # noqa: E402
from src import public  # noqa: E402
from src.rollup import PORTRAIT  # noqa: E402
from src import workers as workers_mod  # noqa: E402
from src.adapters.sqlite_store import SqliteStore  # noqa: E402
from src.adapters.store_queue import StoreQueue  # noqa: E402
from promythium_engine.types import (Diarization, SpeechTurn, Transcription,  # noqa: E402
                              Word, as_jsonable)
from src import moment as moment_mod  # noqa: E402
from src import logs  # noqa: E402
from src import media as media_mod  # noqa: E402
from src import public as public_mod  # noqa: E402
from src import review as review_mod  # noqa: E402
from src import gallery as _gal_svc  # noqa: E402
from src.models import (Assertion, Collection, Content,  # noqa: E402
                        Observation, Segment)
from src import scheduler as scheduler_mod  # noqa: E402
from src.scheduler import Scheduler, Work  # noqa: E402

PASS = FAIL = 0


def check(name, got, want):
    global PASS, FAIL
    if got == want:
        PASS += 1
    else:
        FAIL += 1
        print(f"  FAIL {name}\n       got  {got!r}\n       want {want!r}")


tmp = tempfile.TemporaryDirectory()
root = pathlib.Path(tmp.name)
db = root / "t.db"
media = root / "ep.mp4"
media.write_bytes(b"not really an mp4, but bytes that must round-trip")

cfg = config_mod.Config(
    store=config_mod.StoreConfig(url=f"sqlite:///{db}",
                                 media_dir=str(root)),
    search=config_mod.SearchConfig(backend="fts5", index="segments"),
    raw={"admin": {"token": "atok"}, "dispatch": {"token": "dtok"},
         "scheduler": {"lease_s": 900, "retry_base_s": 60,
                       "retry_max_s": 3600},
         "service": {"poll_s": 1}, "ingest": {}, "media": {},
         "search": {},
         # a deployment's own kinds, one of which never enters the gallery, so the
         # consequence endpoint runs against the real rule
         "review": {"entity_kinds": ["person", "caller", "character"]},
         "gallery": {"exclude_types": ["caller"]},
         "metrics": {"token": "mtok"},
         "embed": {"model": "sentence-transformers/all-MiniLM-L6-v2"}})

store = SqliteStore(str(db), workspace="t")
serving.state.clear()
serving._workspaces.clear()
serving.state.update(cfg=cfg, root=store, log=lambda m: None)

app = FastAPI()
app.include_router(dispatch_mod.router)
app.include_router(management_mod.router)
app.include_router(management_mod.workspace_router)
app.include_router(public_mod.router)
client = TestClient(app)
ADMIN = {"X-Promythium-Token": "atok"}
ENGINE = {"X-Dispatch-Token": "dtok"}

cid = store.upsert_content(Content(
    id=None, type="episode", external_id="vid01", title="Ep one",
    extent=3600.0, extent_unit="seconds", uri="u://one",
    media_path=str(media)))
# bytes exist, verified: the ingest run every extraction's `after` waits on
_ing = store.start_run("ingest", cid)
store.finish_run(_ing, "done")
cid2 = store.upsert_content(Content(
    id=None, type="episode", external_id="vid02", title="Ep two",
    extent=1800.0, extent_unit="seconds", uri="u://two"))
# admitted from a listing the walk read: the `describe` run `chapters` waits on
for _c in (cid, cid2):
    store.finish_run(store.start_run("describe", _c), "done")

check("workspaces: creating one needs the admin token",
      client.post("/api/workspaces",
                  json={"slug": "new-ws", "name": "New"}).status_code, 401)
_made = client.post("/api/workspaces", headers=ADMIN,
                    json={"slug": "new-ws", "name": "New"})
check("workspaces: created explicitly", _made.status_code, 201)
check("workspaces: the same slug twice is a conflict, not a silent reuse",
      client.post("/api/workspaces", headers=ADMIN,
                  json={"slug": "new-ws", "name": "Other"}).status_code, 409)
# The slug becomes a path segment AND a directory name, so it is validated before
# it can reach a filesystem.
check("workspaces: a slug that could escape a path is refused",
      [client.post("/api/workspaces", headers=ADMIN,
                   json={"slug": s, "name": "x"}).status_code
       for s in ("../etc", "Has Spaces", "UPPER", "-lead", "")],
      [422, 422, 422, 422, 422])
check("workspaces: an unknown one 404s rather than being invented",
      client.get("/api/nope-at-all/stats").status_code, 404)
check("workspaces: ...and asking the store directly confirms it was not made",
      store.get_workspace("nope-at-all"), None)
check("workspaces: display fields are per workspace, from the row",
      {k: client.get("/api/workspaces/new-ws", headers=ADMIN).json()[k]
       for k in ("slug", "name")},
      {"slug": "new-ws", "name": "New"})
check("workspaces: a theme is not accepted as a workspace field",
      client.post("/api/workspaces/new-ws", headers=ADMIN,
                  json={"theme": "dark"}).status_code, 422)
check("workspaces: renaming leaves the slug alone",
      (client.post("/api/workspaces/new-ws", headers=ADMIN,
                   json={"name": "Renamed"}).json()["name"],
       client.get("/api/workspaces/new-ws", headers=ADMIN).json()["slug"]),
      ("Renamed", "new-ws"))
check("workspaces: editing one that does not exist says so",
      client.post("/api/workspaces/nope-at-all", headers=ADMIN,
                  json={"name": "x"}).status_code, 404)


check("dispatch: no token, no claim",
      client.post("/api/dispatch/claim",
                  json={"capabilities": ["transcription"]}).status_code, 401)
check("management: no token, no request",
      client.post("/api/t/requests", json={"capabilities": ["transcription"],
                                           "content_ids": [cid]}).status_code,
      401)
check("dispatch: an unknown capability is a 422, not a silent skip",
      client.post("/api/dispatch/claim", headers=ENGINE,
                  json={"capabilities": ["telepathy"]}).status_code, 422)

check("dispatch: an empty request table hands out nothing",
      client.post("/api/dispatch/claim", headers=ENGINE,
                  json={"capabilities": ["transcription", "diarization"]}
                  ).status_code, 204)

# A slow claim says where its time went (#44): every part of the plan is timed,
# the fetch plan's included, and the line names them slowest first.
_got44 = []
_real44 = dispatch_mod._report_slow
dispatch_mod._report_slow = lambda total, spent, reads, answer: _got44.append((dict(spent), dict(reads), answer))
try:
    client.post("/api/dispatch/claim", headers=ENGINE,
                json={"capabilities": ["transcription"], "sources": ["youtube"]})
finally:
    dispatch_mod._report_slow = _real44
_parts44 = set(_got44[0][0]) if _got44 else set()
check("dispatch: a claim times each part of its plan, and of the fetch plan after it",
      sorted(p for p in ("t runs", "t failures", "t requests", "t planning", "t cooling",
                         "t fetch runs", "t fetch requests", "t fetch planning") if p in _parts44),
      ["t cooling", "t failures", "t fetch planning", "t fetch requests", "t fetch runs",
       "t planning", "t requests", "t runs"])
_said44 = []
_log44, _floor44 = serving.state.get("log"), cfg.raw["dispatch"].get("slow_claim_s")
serving.state["log"] = _said44.append
try:
    dispatch_mod._report_slow(9.84, {"t planning": 3.1, "t runs": 5.0, "t refused": 0.01}, {"content": 1490}, None)
    dispatch_mod._report_slow(1.2, {"t runs": 1.0}, {}, None)
    cfg.raw["dispatch"]["slow_claim_s"] = 0
    dispatch_mod._report_slow(99.0, {"t runs": 1.0}, {}, None)
finally:
    serving.state["log"] = _log44
    if _floor44 is None:
        cfg.raw["dispatch"].pop("slow_claim_s", None)
    else:
        cfg.raw["dispatch"]["slow_claim_s"] = _floor44
check("dispatch: a slow claim is one line, slowest part first, a trivial part left out; "
      "a claim under the floor says nothing, and a floor of 0 turns it off",
      _said44, ["[dispatch] slow claim 9.8 s, nothing to hand out: t runs 5.00, t planning 3.10; "
                "read one by one: content 1,490"])

check("requests: empty scope is refused -- a request over nothing looks real",
      client.post("/api/t/requests", headers=ADMIN,
                  json={"capabilities": ["transcription"],
                        "content_ids": []}).status_code, 422)
r = client.post("/api/t/requests", headers=ADMIN,
                json={"capabilities": ["transcription", "diarization"],
                      "content_ids": [cid],
                      "params": {"transcription": {"language": "de"}}})
check("requests: the decided shape is accepted", r.status_code, 201)
rid = r.json()["request_id"]

job = client.post("/api/dispatch/claim", headers=ENGINE,
                  json={"capabilities": ["transcription", "diarization"],
                        "engine": "test"}).json()
check("dispatch: one job bundles every ready unit of one content",
      sorted(u["capability"] for u in job["units"]),
      ["diarization", "transcription"])
check("dispatch: the job names the workspace and the content",
      (job["workspace"], job["content"]["external_id"]), ("t", "vid01"))
check("dispatch: request params ride the unit that asked",
      next(u["params"] for u in job["units"]
           if u["capability"] == "transcription"), {"language": "de"})
check("dispatch: run rows carry the request that drove them",
      {store.get_run(u["run_id"])["request_id"] for u in job["units"]}, {rid})

check("dispatch: a second ask gets nothing -- the units are claimed",
      client.post("/api/dispatch/claim", headers=ENGINE,
                  json={"capabilities": ["transcription", "diarization"]}
                  ).status_code, 204)

got = client.get(job["media"]["url"], headers=ENGINE)
check("dispatch: the engine receives the bytes the host holds",
      got.content, media.read_bytes())
check("dispatch: media without the token is refused",
      client.get(job["media"]["url"]).status_code, 401)

# Once the recording is in storage the host names where it is (signed) instead of
# streaming it.
import src.storage as _storage_mod  # noqa: E402

_old_signed, _old_conf = _storage_mod.signed_url, _storage_mod.configured
_storage_mod.signed_url = (
    lambda key, expires_s=3600, from_bucket=None: f"https://obj.example/{key}?sig=x")
_storage_mod.configured = lambda: True
_old_sign = _storage_mod.can_sign
_storage_mod.can_sign = lambda: True
_kept = store.get_content(cid).media_path
_WANT = (307, "https://obj.example/audio/t/vid01.flac?sig=x")


def _media_call():
    """Asserted where it is obtained: with no local file a regression raises inside
    FileResponse, and a crash between two checks hides the first one.
    """
    try:
        r = client.get(job["media"]["url"], headers=ENGINE,
                       follow_redirects=False)
        return r.status_code, r.headers.get("location")
    except Exception as exc:                       # noqa: BLE001
        return type(exc).__name__, None


try:
    store.set_media_key(cid, "audio/t/vid01.flac")
    check("dispatch: a recorded key is handed over, not the bytes",
          _media_call(), _WANT)
    # and with the local file gone, which is the state this exists for
    store.set_media_path(cid, None)
    check("dispatch: and it still works with no local file at all",
          _media_call(), _WANT)
    # A host that cannot sign must not OFFER the job, or the claim becomes a 500 at the
    # media call.
    _storage_mod.can_sign = lambda: False
    check("dispatch: a key it cannot sign for is not media it has",
          _media_call()[0], 404)
    _storage_mod.can_sign = lambda: True
finally:
    store.set_media_path(cid, _kept)
    store.set_media_key(cid, None)
    _storage_mod.signed_url, _storage_mod.configured = _old_signed, _old_conf
    _storage_mod.can_sign = _old_sign

t_unit = next(u for u in job["units"] if u["capability"] == "transcription")
d_unit = next(u for u in job["units"] if u["capability"] == "diarization")
check("dispatch: a result on the wrong unit is refused",
      client.post(f"/api/dispatch/t/jobs/{t_unit['run_id']}/result",
                  headers=ENGINE,
                  json={"capability": "diarization",
                        "result": as_jsonable(Diarization(
                            turns=(), pipeline="p", embedder="e",
                            elapsed_s=0.1))}).status_code, 422)
r = client.post(f"/api/dispatch/t/jobs/{t_unit['run_id']}/result",
                headers=ENGINE,
                json={"capability": "transcription",
                      "result": as_jsonable(Transcription(
                          words=(Word(0.0, 0.5, "hallo", 0.9),
                                 Word(0.5, 1.0, "welt", 0.8)),
                          model="large-v3", elapsed_s=2.0))})
check("dispatch: a posted result closes its run", r.json()["status"], "done")
check("dispatch: ...and the words are rows now",
      store.words_for(cid), [(0.0, 0.5, "hallo"), (0.5, 1.0, "welt")])
check("dispatch: the run row records done",
      store.get_run(t_unit["run_id"])["status"], "done")

r = client.post(f"/api/dispatch/t/jobs/{d_unit['run_id']}/fail",
                headers=ENGINE,
                json={"capability": "diarization", "error": "no audio track"})
check("dispatch: a failure closes the run as failed",
      store.get_run(d_unit["run_id"])["status"], "failed")
check("dispatch: a closed run cannot be failed again",
      client.post(f"/api/dispatch/t/jobs/{d_unit['run_id']}/fail",
                  headers=ENGINE, json={"error": "x"}).status_code, 409)

# a failed unit cools off instead of being re-handed to the next ask
check("dispatch: a failed unit cools off",
      client.post("/api/dispatch/claim", headers=ENGINE,
                  json={"capabilities": ["diarization"]}).status_code, 204)
# clear the failure so the fence scenario below gets a fresh claim
store.conn.execute("DELETE FROM run WHERE id=?", (d_unit["run_id"],))
store.conn.commit()

job2 = client.post("/api/dispatch/claim", headers=ENGINE,
                   json={"capabilities": ["diarization"]}).json()
old_run = job2["units"][0]["run_id"]
# age the claim past its lease, then let a rival reclaim the unit
store.conn.execute("UPDATE run SET heartbeat_at=datetime('now','-9999 seconds')"
                   " WHERE id=?", (old_run,))
store.conn.commit()
new_run = store.claim_work("diarize", cid, lease_s=900)
check("fence: the expired claim was reclaimed", new_run is not None, True)
check("fence: the stale run was marked failed",
      store.get_run(old_run)["status"], "failed")
check("fence: the late writer's heartbeat answers 410",
      client.post(f"/api/dispatch/t/jobs/{old_run}/heartbeat",
                  headers=ENGINE).status_code, 410)
late = client.post(f"/api/dispatch/t/jobs/{old_run}/result", headers=ENGINE,
                   json={"capability": "diarization",
                         "result": as_jsonable(Diarization(
                             turns=(SpeechTurn(0.0, 1.0, "SPEAKER_00", None),),
                             pipeline="p", embedder="e", elapsed_s=0.1))})
check("fence: the late writer's result answers 409", late.status_code, 409)
check("fence: and nothing it carried was persisted",
      [o for o, _v, _h in store.observations_for(cid, modality="voice",
                                                 with_embedding=False)], [])
check("fence: the live claim still heartbeats",
      client.post(f"/api/dispatch/t/jobs/{new_run}/heartbeat",
                  headers=ENGINE).json(), {"alive": True})
r = client.post(f"/api/dispatch/t/jobs/{new_run}/result", headers=ENGINE,
                json={"capability": "diarization",
                      "result": as_jsonable(Diarization(
                          turns=(SpeechTurn(0.0, 1.0, "SPEAKER_00", None),),
                          pipeline="p", embedder="ns/embedder-x",
                          elapsed_s=0.1))})
check("fence: the live claim's result lands", r.json()["status"], "done")

got = client.get(f"/api/t/requests/{rid}", headers=ADMIN).json()
check("requests: progress is derived from the ledger",
      got["progress"], {"units": 2, "satisfied": 2, "complete": True})
check("requests: escalation is one UPDATE",
      client.post(f"/api/t/requests/{rid}/priority?priority=9",
                  headers=ADMIN).json(), {"request_id": rid, "priority": 9})

# text vectors follow the cut, so the ledger needs a `segment` run for the unit
# to be ready
seg_run = store.start_run("segment", cid)
seg_ids = store.replace_segments(cid, [
    Segment(id=None, content_id=cid, locator_type="seconds", start_pos=0.0,
            end_pos=2.0, text="a line long enough to embed",
            produced_by_run_id=seg_run)], run_id=seg_run)
store.finish_run(seg_run, "done")
_attr_run0 = store.start_run("attribute", cid)
store.finish_run(_attr_run0, "done")
for stage in ("cluster", "label", "build_prints"):
    rid2 = store.start_run(stage)          # corpus rows feeding attribute
    store.finish_run(rid2, "done")
r = client.post("/api/t/requests", headers=ADMIN,
                json={"capabilities": ["text_vectors"], "content_ids": [cid]})
job3 = client.post("/api/dispatch/claim", headers=ENGINE,
                   json={"capabilities": ["text_vectors"]}).json()
check("dispatch: a payload unit travels alone, input inline",
      (len(job3["units"]), "media" in job3,
       job3["units"][0]["input"]["segments"][0]["text"]),
      (1, False, "a line long enough to embed"))
tv_run = job3["units"][0]["run_id"]
r = client.post(f"/api/dispatch/t/jobs/{tv_run}/result", headers=ENGINE,
                json={"capability": "text_vectors",
                      "result": {"vectors": [[0.1, 0.2, 0.3]],
                                 "model": "all-MiniLM-L6-v2", "elapsed_s": 0.1,
                                 "segment_ids": [seg_ids[0]]}})
check("dispatch: echoed segment ids land the vectors", r.json()["status"],
      "done")
check("dispatch: ...as segment-owned text embeddings",
      store.segment_vector_models("text"), [("all-MiniLM-L6-v2", 1)])

# Once a run with this exact payload is done, re-offering the unit lands `done`.
# The vector just landed, so the payload would be EMPTY now: clear it so the
# payload is the one the engine was handed.
store.clear_segment_embeddings(cid, "text")
import time as _time  # noqa: E402
_time.sleep(1.1)                       # run timestamps are second-resolution
_segrun_again = store.start_run("segment", cid); store.finish_run(_segrun_again, "done")
_again = client.post("/api/dispatch/claim", headers=ENGINE, json={"capabilities": ["text_vectors"]})
_last = store.conn.execute("SELECT id, status, error, inputs FROM run WHERE stage='embed' AND content_id=? ORDER BY id DESC LIMIT 1", (cid,)).fetchone()
check("dispatch: the same payload again is done without a hand-over, and says why",
      (_again.status_code, _last["id"] != tv_run, _last["status"], _last["error"]),
      (204, True, "done", "inputs unchanged"))
store.clear_segment_embeddings(cid, "text")
_prun = store.claim_work("embed", cid, lease_s=900)
_p1 = client.post(f"/api/dispatch/t/jobs/{_prun}/result", headers=ENGINE,
                  json={"capability": "text_vectors",
                        "result": {"vectors": [[0.5, 0.5, 0.5]], "model": "all-MiniLM-L6-v2", "elapsed_s": 0.0,
                                   "segment_ids": [seg_ids[0]], "part": 1, "of": 2}})
check("result in parts: the first part lands and the run stays claimed",
      (_p1.status_code, _p1.json().get("status"), store.get_run(_prun)["status"],
       store.segment_vector_models("text")),
      (200, "partial", "running", [("all-MiniLM-L6-v2", 1)]))
_p2 = client.post(f"/api/dispatch/t/jobs/{_prun}/result", headers=ENGINE,
                  json={"capability": "text_vectors",
                        "result": {"vectors": [[0.6, 0.6, 0.6]], "model": "all-MiniLM-L6-v2", "elapsed_s": 0.2,
                                   "segment_ids": [seg_ids[0]], "part": 2, "of": 2}})
check("result in parts: the last part closes the run",
      (_p2.status_code, _p2.json().get("status"), store.get_run(_prun)["status"]), (200, "done", "done"))
_bad = store.claim_work("embed", cid, lease_s=900)
check("result in parts: a position that is not one is refused, not guessed",
      client.post(f"/api/dispatch/t/jobs/{_bad}/result", headers=ENGINE,
                  json={"capability": "text_vectors",
                        "result": {"vectors": [[0.1, 0.1, 0.1]], "model": "m", "elapsed_s": 0.0,
                                   "segment_ids": [seg_ids[0]], "part": 3, "of": 2}}).status_code, 422)
store.finish_run(_bad, "failed", "test")
store.clear_segment_embeddings(cid, "text")

check("dispatch: both runs carry the payload's digest, and it is what last_inputs answers",
      (store.conn.execute("SELECT inputs FROM run WHERE id=?", (tv_run,)).fetchone()[0] == _last["inputs"],
       _last["inputs"] is not None, store.last_inputs("embed", cid) == _last["inputs"]), (True, True, True))

# Against a NON-EMPTY pile, so "outranks" is about ordering rather than being the
# only thing there.
client.post("/api/t/requests", headers=ADMIN,
            json={"capabilities": ["transcription"], "content_ids": [cid2],
                  "priority": 5})
workers_mod.redo_queue.add("t", [Work("transcribe", cid, "redo: asked for")])
job4 = client.post("/api/dispatch/claim", headers=ENGINE,
                   json={"capabilities": ["transcription"]}).json()
check("dispatch: a forced redo outranks the pile, priority and all",
      [(u["capability"], job4["content"]["id"]) for u in job4["units"]],
      [("transcription", cid)])
client.post(f"/api/dispatch/t/jobs/{job4['units'][0]['run_id']}/fail",
            headers=ENGINE, json={"error": "cleanup"})

# A popped redo that cannot be dispatched must go BACK: popping is destructive, so
# a drain into nothing would look exactly like progress.
workers_mod.redo_queue.add("t", [Work("transcribe", cid2, "redo: asked for")])
_before = len(workers_mod.redo_queue)
_reply = client.post("/api/dispatch/claim", headers=ENGINE,
                     json={"capabilities": ["transcription"]})
check("dispatch: an undispatchable redo is put back, not lost",
      (_reply.status_code, len(workers_mod.redo_queue)), (204, _before))
while workers_mod.redo_queue.pop("t", {"transcribe"}) is not None:
    pass                                  # leave the queue as it was found

workspace = serving.resolve("t")
from src import service as _service_mod  # noqa: E402
_fams = {f[0]: f for f in _service_mod._metric_families()}
check("metrics: promythium_text_vectors is exported per workspace",
      "promythium_text_vectors" in _fams and _fams["promythium_text_vectors"][1], "gauge")
_tv = {lab["workspace"]: v for lab, v in _fams["promythium_text_vectors"][3]} if "promythium_text_vectors" in _fams else {}
check("metrics: the gauge is the store's own count for the open workspace",
      _tv.get("t"), store.count_text_vectors())

check("serving: an unknown slug 404s instead of inventing a workspace",
      client.get("/api/nosuchworkspace/requests",
                 headers=ADMIN).status_code, 404)
check("serving: ...and a known one still resolves",
      client.get("/api/t/requests", headers=ADMIN).status_code, 200)

_ran = []


def _slow_executor(ctx):
    """Outlive the lease, then let a rival try to steal the unit.

    The rival must run AFTER lease_s, or it proves nothing: an immediate claim is
    refused by the live claim whether or not a heartbeat ever fires.
    """
    _ran.append(ctx.run_id)
    # lease_s=2 here, and the beat fires every lease_s/3
    time.sleep(3.5)
    rival = SqliteStore(str(db), workspace="t")
    try:
        stolen = rival.claim_work("chapters", ctx.content.id, lease_s=2)
        check("workers: the heartbeat holds the claim past its lease",
              stolen, None)
    finally:
        rival.close()


from src.stages import base as stages_base  # noqa: E402

_real = dict(stages_base.REGISTRY)
stages_base.REGISTRY["chapters"] = _slow_executor
try:
    ok = workers_mod.execute_unit(
        workspace,
        config_mod.Config(store=cfg.store, search=cfg.search,
                          raw={**cfg.raw, "scheduler": {"lease_s": 2}}),
        Work("chapters", cid, "test"), lambda m: None)
finally:
    stages_base.REGISTRY.clear()
    stages_base.REGISTRY.update(_real)
check("workers: the unit executed and recorded done",
      (ok, len(_ran)), (True, 1))
check("workers: no heartbeat thread survives the unit",
      [t.name for t in threading.enumerate() if "beat" in t.name.lower()], [])

_boom_calls = []


def _boom(ctx):
    _boom_calls.append(1)
    raise RuntimeError("executor fell over")


stages_base.REGISTRY["chapters"] = _boom
try:
    ok = workers_mod.execute_unit(workspace, cfg, Work("chapters", cid, "t"),
                                  lambda m: None)
finally:
    stages_base.REGISTRY.clear()
    stages_base.REGISTRY.update(_real)
row = store.conn.execute(
    "SELECT status, error FROM run WHERE stage='chapters' "
    "ORDER BY id DESC LIMIT 1").fetchone()
check("workers: a raising executor records a failed run with the reason",
      (ok, row["status"], "executor fell over" in (row["error"] or "")),
      (False, "failed", True))

class _FakeSource:
    name = "fake"
    content_type = "episode"

    def handles(self, uri):
        return uri.startswith("u://")

    def fetch_media(self, item, dest_dir):
        p = pathlib.Path(dest_dir) / f"{item.external_id}.opus"
        p.write_bytes(b"audio bytes")
        return p


client.post("/api/t/requests", headers=ADMIN,
            json={"capabilities": ["transcription"], "content_ids": [cid2]})
scheduler = Scheduler(store)
acq = scheduler.acquisition_ready()
check("acquisition: the requested, byteless content is offered",
      [w.content_id for w in acq], [cid2])

from src import acquisition as acquisition_mod  # noqa: E402

_orig_verify = acquisition_mod.verify_media
acquisition_mod.verify_media = lambda *a, **k: True
try:
    fetcher = workers_mod.AcquisitionWorker(cfg, lambda: [workspace],
                                            [_FakeSource()],
                                            log=lambda m: None)
    did = fetcher.pass_once(workspace)
finally:
    acquisition_mod.verify_media = _orig_verify
check("acquisition: the worker fetched and recorded the ledger row",
      (did, bool(store.get_content(cid2).media_path),
       store.conn.execute(
           "SELECT COUNT(*) c FROM run WHERE stage='ingest' AND content_id=? "
           "AND status='done'", (cid2,)).fetchone()["c"]),
      (True, True, 1))
check("acquisition: nothing left to fetch afterwards",
      [w.content_id for w in Scheduler(store).acquisition_ready()], [])
# A finished download whose lease was lost must not deadlock: a path is a cache;
# only a key or a finished ingest is acquisition. The done run becomes a lost lease,
# aged past the retry hold, and the content must be offered again...
store.conn.execute("UPDATE run SET status='failed', error='lease expired', "
                   "finished_at=datetime('now','-9999 seconds'), "
                   "started_at=datetime('now','-9999 seconds') "
                   "WHERE stage='ingest' AND content_id=?", (cid2,))
store.conn.commit()
check("acquisition: a local file with no key and no finished ingest is offered again",
      ([w.content_id for w in Scheduler(store).acquisition_ready()],
       bool(store.get_content(cid2).media_path)), ([cid2], True))
# ...and a KEY is acquisition on its own, whatever the run table says
store.set_media_key(cid2, "audio/t/x.opus")
check("acquisition: a content whose bytes are in storage is not offered",
      [w.content_id for w in Scheduler(store).acquisition_ready()], [])
store.set_media_key(cid2, None)
# ...and the refetch keeps the verified file and COMPLETES the ingest
_normalized = []
_orig_norm = acquisition_mod.normalize
acquisition_mod.normalize = lambda st, cid_, ext, path, log=print: _normalized.append((cid_, str(path)))
acquisition_mod.verify_media = lambda *a, **k: True
try:
    _redid = workers_mod.AcquisitionWorker(cfg, lambda: [workspace], [_FakeSource()],
                                           log=lambda m: None).pass_once(workspace)
finally:
    acquisition_mod.normalize = _orig_norm
    acquisition_mod.verify_media = _orig_verify
check("acquisition: the file already held is kept and the ingest finishes through normalize",
      (_redid, [c for c, _p in _normalized],
       store.conn.execute("SELECT COUNT(*) c FROM run WHERE stage='ingest' AND content_id=? "
                          "AND status='done'", (cid2,)).fetchone()["c"],
       [w.content_id for w in Scheduler(store).acquisition_ready()]),
      (True, [cid2], 1, []))

# `chapters` is the one derivation this fixture can satisfy (metadata, no media,
# no deps), so it is what a real pass must pick up.
_host_ran = []


def _record(ctx):
    _host_ran.append((ctx.run_id, ctx.content.id if ctx.content else None))


stages_base.REGISTRY["chapters"] = _record
try:
    worker = workers_mod.HostWorker(cfg, lambda: [workspace],
                                    log=lambda m: None)
    _busy = worker.pass_once(workspace)
finally:
    stages_base.REGISTRY.clear()
    stages_base.REGISTRY.update(_real)
# cid's chapters already ran (the lease test), so only cid2's is ready: asserted as
# the exact set rather than "something happened".
check("host worker: a pass claims and executes what is ready, and only that",
      (_busy, sorted(c for _r, c in _host_ran)), (True, [cid2]))
check("host worker: ...recorded as a done run",
      store.conn.execute(
          "SELECT COUNT(*) c FROM run WHERE stage='chapters' "
          "AND status='done' AND content_id=?", (cid2,)).fetchone()["c"], 1)
check("host worker: a second pass has nothing left to do",
      workers_mod.HostWorker(cfg, lambda: [workspace],
                             log=lambda m: None).pass_once(workspace), False)
# The extra lanes take content-scoped units only: with one corpus and one content
# unit ready, corpus=False runs the content one; corpus=True takes both.
class _LaneScheduler:
    def __init__(self, *a, **k): pass
    def host_ready(self, cooling, failing=None):
        return [workers_mod.Work("cluster", None), workers_mod.Work("chapters", cid2)]
_lane_ran = []
_real_sched, workers_mod.Scheduler = workers_mod.Scheduler, _LaneScheduler
_real_exec, workers_mod.execute_unit = workers_mod.execute_unit, (lambda ws, c, w, log: _lane_ran.append((w.stage, w.content_id)) or True)
try:
    workers_mod.HostWorker(cfg, lambda: [workspace], log=lambda m: None).pass_once(workspace, corpus=False)
    _content_only = list(_lane_ran); _lane_ran.clear()
    workers_mod.HostWorker(cfg, lambda: [workspace], log=lambda m: None).pass_once(workspace)
    _both = list(_lane_ran)
finally:
    workers_mod.Scheduler, workers_mod.execute_unit = _real_sched, _real_exec
check("host worker: an extra lane runs content units and never a corpus unit (#697)",
      _content_only, [("chapters", cid2)])
check("host worker: the primary lane takes corpus units too",
      sorted(_both, key=str), sorted([("cluster", None), ("chapters", cid2)], key=str))
_svc_workers_src = pathlib.Path("src/workers.py").read_text()
check("host worker: the extra threads are the content-only lanes",
      "self.pass_once(ws, corpus=False)" in _svc_workers_src[_svc_workers_src.index("def _pass_forever"):], True)
# Whatever the ledger says, a host pass must never execute an engine capability.
check("host worker: engine work is never executed here",
      [s for s in workers_mod.HOST_BY_NAME
       if s in {e.stage for e in scheduler_mod.ENGINE}], [])

# A BARRIER is the only assertion that separates concurrency from a fast loop: it
# cannot fill unless two threads are inside an executor together.
import threading as _th537  # noqa: E402
import time as _time537  # noqa: E402

_gate537 = _th537.Barrier(2, timeout=5)
_together = []
_seen537 = []


def _hold537(ctx):
    _seen537.append(ctx.content.id if ctx.content else None)
    try:
        _gate537.wait()
        _together.append(ctx.run_id)
    except _th537.BrokenBarrierError:
        pass                      # one worker only: nothing to join


class _TwoWorkerCfg:

    def __init__(self, inner):
        self._inner = inner
        self.store = inner.store

    def section(self, name):
        s = dict(self._inner.section(name))
        if name == "service":
            s["host_workers"] = 2
        return s


# Two contents with a ready `chapters` unit each, so a second thread has something
# to take.
_c537a = store.upsert_content(Content(
    id=None, type="episode", external_id="par01", title="Parallel one",
    published_at="2026-03-01", extent=10.0, extent_unit="seconds",
    metadata={"chapters": [{"start": 0.0, "title": "one"}]}))
_c537b = store.upsert_content(Content(
    id=None, type="episode", external_id="par02", title="Parallel two",
    published_at="2026-03-02", extent=10.0, extent_unit="seconds",
    metadata={"chapters": [{"start": 0.0, "title": "two"}]}))
# `chapters` runs after `describe`
for _c in (_c537a, _c537b):
    store.finish_run(store.start_run("describe", _c), "done")

stages_base.REGISTRY["chapters"] = _hold537
try:
    _w537 = workers_mod.HostWorker(_TwoWorkerCfg(cfg), lambda: [workspace],
                                   log=lambda m: None, poll_s=0.01)
    _w537.start()
    # Wait for the barrier rather than a fixed sleep: with one worker it never fills,
    # and its own timeout fails the check instead of a timing race.
    _deadline = _time537.monotonic() + 8
    while _time537.monotonic() < _deadline and len(_together) < 2:
        _time537.sleep(0.05)
    _w537.stop()
    _w537.join(timeout=10)
finally:
    stages_base.REGISTRY.clear()
    stages_base.REGISTRY.update(_real)

check("host worker: two workers hold two units at the same time",
      len(_together), 2)
# The claim is exactly-once, so the same unit twice would mean the queue had
# stopped being a queue.
check("host worker: ...and they are different units",
      sorted(set(_seen537)), sorted([_c537a, _c537b]))


from promythium_engine import media as _media_mod  # noqa: E402

_orig_verify_up = _media_mod.verify_media
_media_mod.verify_media = lambda *a, **k: True
try:
    _up = client.post(
        "/api/t/admin/content/upload?external_id=vid03&suffix=opus"
        "&type=episode&title=Uploaded&extent=12.5",
        headers=ADMIN, content=b"uploaded audio bytes")
finally:
    _media_mod.verify_media = _orig_verify_up
check("upload: verified bytes become content + media + an ingest row",
      (_up.status_code,
       bool(store.find_content_by_external_id("vid03").media_path),
       store.conn.execute(
           "SELECT COUNT(*) c FROM run r JOIN content c2 ON c2.id=r.content_id "
           "WHERE r.stage='ingest' AND r.status='done' "
           "AND c2.external_id='vid03'").fetchone()["c"]),
      (201, True, 1))

# A client that could not read the length leaves it to the probe (#15).
_orig_probe_up = _media_mod.probe_duration
_media_mod.verify_media = lambda *a, **k: True
_media_mod.probe_duration = lambda *a, **k: 321.0
try:
    client.post("/api/t/admin/content/upload?external_id=vid11&suffix=mp4&title=NoLength",
                headers=ADMIN, content=b"bytes with no length given")
    client.post("/api/t/admin/content/upload?external_id=vid13&suffix=opus&title=Sound",
                headers=ADMIN, content=b"sound alone")
    client.post("/api/t/admin/content/upload?external_id=vid12&suffix=mp4&type=episode&title=Told&extent=99",
                headers=ADMIN, content=b"bytes with a length given")
finally:
    _media_mod.verify_media, _media_mod.probe_duration = _orig_verify_up, _orig_probe_up
check("upload: with no length given, the probed length is stored; a given one is kept",
      (store.find_content_by_external_id("vid11").extent, store.find_content_by_external_id("vid12").extent),
      (321.0, 99.0))
check("upload: with no type given, the file says video or audio; a given type is kept",
      [store.find_content_by_external_id(e).type for e in ("vid11", "vid13", "vid12")],
      ["video", "audio", "episode"])

# Both intake doors must record a storage KEY. Storage is stubbed at the seam both
# go through, because what is under test is that BOTH call it.
from src import acquisition as _acq_mod  # noqa: E402

_put = []
_orig_can_write, _orig_bucket, _orig_put = (
    _acq_mod.storage.can_write, _acq_mod.storage.private_bucket,
    _acq_mod.storage.put_file)
_acq_mod.storage.can_write = lambda: True
_acq_mod.storage.private_bucket = lambda: "test-private"
_acq_mod.storage.put_file = lambda path, key, ct, **kw: _put.append((key, kw))
_media_mod.verify_media = lambda *a, **k: True
try:
    _up2 = client.post(
        "/api/t/admin/content/upload?external_id=vid10&suffix=opus"
        "&type=episode&title=Normalised&extent=9.0",
        headers=ADMIN, content=b"more uploaded bytes")
finally:
    (_acq_mod.storage.can_write, _acq_mod.storage.private_bucket,
     _acq_mod.storage.put_file) = _orig_can_write, _orig_bucket, _orig_put
    _media_mod.verify_media = _orig_verify_up

check("upload: the bytes go to storage, not only to this host's disk",
      [k for k, _kw in _put], ["audio/t/vid10.opus"])
check("upload: and the key is RECORDED on the row, not derived",
      store.find_content_by_external_id("vid10").media_key,
      "audio/t/vid10.opus")
check("upload: the response says where the bytes actually are",
      _up2.json().get("media_key"), "audio/t/vid10.opus")
# A recording is never edge-cached: a deletion from the bucket must be a deletion.
check("upload: a recording is not cached at an edge",
      _put[0][1].get("cache_control"), "private, no-store")
# Nothing a client sends may reach the filesystem as free text.
check("upload: a traversing external_id is refused",
      client.post("/api/t/admin/content/upload?external_id=../../etc/passwd"
                  "&suffix=opus&type=episode", headers=ADMIN,
                  content=b"x").status_code, 422)
# The intake door that accepts any medium must not assume one.
check("upload: the client must say what it is uploading",
      client.post("/api/t/admin/content/upload?external_id=vid09&suffix=opus",
                  headers=ADMIN, content=b"x").status_code, 422)
check("upload: a traversing suffix is refused",
      client.post("/api/t/admin/content/upload?external_id=vid04"
                  "&suffix=../sh&type=episode", headers=ADMIN,
                  content=b"x").status_code,
      422)
# Media that fails verification must leave NOTHING behind.
_orig = _media_mod.verify_media
_media_mod.verify_media = lambda *a, **k: False
try:
    _bad = client.post("/api/t/admin/content/upload?external_id=vid05"
                       "&suffix=opus&type=episode", headers=ADMIN,
                       content=b"truncated")
finally:
    _media_mod.verify_media = _orig
check("upload: unverifiable media is refused and leaves no partial file",
      (_bad.status_code,
       sorted(p.name for p in root.glob("vid05*"))), (422, []))

# A job must not stat media the host does not hold. `_try_claim` directly, not
# through `/claim`: the job BUILDER is under test, and the endpoint's ordering
# would make which content comes back depend on everything queued above.
from src.scheduler import EngineUnit as _EU  # noqa: E402

_sonly = store.upsert_content(Content(
    id=None, type="episode", external_id="storageonly", title="In storage",
    published_at="2026-03-03", extent=42.0, extent_unit="seconds",
    uri="https://www.youtube.com/watch?v=storageonlyX"))
# A stale path from another machine plus a key. The two deliberately DISAGREE about
# name and container: the bytes come from the key, so the filename must describe it.
store.set_media_path(_sonly, "/gone/on/another/host/old-name.opus")
store.set_media_key(_sonly, "audio/t/storageonly.flac")

_ws = serving_mod.resolve("t")
_seed = _EU("transcription", "transcribe", _sonly, "media")
_orig_sign = dispatch_mod.storage.can_sign
dispatch_mod.storage.can_sign = lambda: True
try:
    _sjob = dispatch_mod._try_claim(_ws, _seed, {}, {"transcription"})
finally:
    dispatch_mod.storage.can_sign = _orig_sign

check("job: storage-only media builds a job instead of raising",
      _sjob is not None and _sjob["content"]["external_id"], "storageonly")
check("job: bytes is absent rather than guessed -- the response carries it",
      _sjob["media"]["bytes"], None)
# The agent names its scratch file from this and the engine decodes by container.
check("job: the filename comes from the key, keeping the container right",
      _sjob["media"]["filename"], "storageonly.flac")
# Released, so nothing after this inherits a claimed run or a pending unit.
for _u in _sjob["units"]:
    StoreQueue(store).finish(_u["run_id"], "failed", "test only")


# Repair: urls for the images that are NOT in storage. Frame 1 is in the bucket,
# frame 2 is not, notes.txt is not a name the engine writes: one url, and the
# bucket listed once by prefix.
_orig_sign3 = dispatch_mod.storage.can_sign
_orig_bucket3 = dispatch_mod.storage.bucket
_orig_keys3 = dispatch_mod.storage.existing_keys
_orig_put3 = dispatch_mod.storage.signed_put_url
_listed = []
dispatch_mod.storage.can_sign = lambda: True
dispatch_mod.storage.bucket = lambda: "b"
dispatch_mod.storage.existing_keys = lambda prefix, from_bucket=None: (_listed.append(prefix), {media_mod.frame_key("t", "vid01", 1)})[1]
dispatch_mod.storage.signed_put_url = lambda key, expires_s=0, content_type="", to_bucket=None: f"https://put/{key}"
try:
    _rep = client.post("/api/dispatch/t/artifact-repair", headers=ENGINE,
                       json={"external_id": "vid01", "kind": "frames", "names": ["000001.jpg", "000002.jpg", "notes.txt"]})
    check("repair: urls only for the images the bucket lacks, and how many it has",
          (_rep.status_code, sorted((_rep.json() or {}).get("urls", {})), (_rep.json() or {}).get("present"), _listed),
          (200, ["000002.jpg"], 1, ["frames/t/vid01/"]))
    check("repair: an unknown content is 404, a bad kind 422",
          (client.post("/api/dispatch/t/artifact-repair", headers=ENGINE,
                       json={"external_id": "nope", "kind": "frames", "names": []}).status_code,
           client.post("/api/dispatch/t/artifact-repair", headers=ENGINE,
                       json={"external_id": "vid01", "kind": "posters", "names": []}).status_code), (404, 422))
finally:
    dispatch_mod.storage.can_sign = _orig_sign3
    dispatch_mod.storage.bucket = _orig_bucket3
    dispatch_mod.storage.existing_keys = _orig_keys3
    dispatch_mod.storage.signed_put_url = _orig_put3

_boom = store.upsert_content(Content(
    id=None, type="episode", external_id="boom", title="Build fails",
    published_at="2026-04-04", extent=9.0, extent_unit="seconds",
    uri="https://www.youtube.com/watch?v=boomXXXXXXX"))
store.set_media_key(_boom, "audio/t/boom.flac")

_seed2 = _EU("transcription", "transcribe", _boom, "media")
_orig_build = dispatch_mod._build_job
_orig_sign2 = dispatch_mod.storage.can_sign
dispatch_mod._build_job = lambda *a, **k: (_ for _ in ()).throw(
    RuntimeError("cannot build"))
dispatch_mod.storage.can_sign = lambda: True
_raised = ""
try:
    dispatch_mod._try_claim(_ws, _seed2, {}, {"transcription"})
except RuntimeError:
    _raised = "RuntimeError"
finally:
    dispatch_mod._build_job = _orig_build
    dispatch_mod.storage.can_sign = _orig_sign2

check("job: a build failure still propagates", _raised, "RuntimeError")
_left = store.conn.execute(
    "SELECT status FROM run WHERE content_id=%d AND stage='transcribe'"
    % _boom).fetchall()
check("job: ...and leaves nothing held -- the run is closed, not running",
      [r["status"] for r in _left], ["failed"])
# The reason belongs in the ledger, so the backoff spaces the retry out.
check("job: and the ledger says why",
      "could not be built" in (store.conn.execute(
          "SELECT error FROM run WHERE content_id=%d AND stage='transcribe'"
          % _boom).fetchone()["error"] or ""), True)
# The unit is claimable again at once, not after the lease.
_again = None
dispatch_mod.storage.can_sign = lambda: True
try:
    _again = dispatch_mod._try_claim(_ws, _seed2, {}, {"transcription"})
finally:
    dispatch_mod.storage.can_sign = _orig_sign2
check("job: the unit can be claimed again immediately",
      _again is not None and _again["content"]["external_id"], "boom")
for _u in (_again or {}).get("units", []):
    StoreQueue(store).finish(_u["run_id"], "failed", "test only")


# Fetching is a NODE capability: whether a source answers depends on the node's
# address, so fetch work goes only to a node advertising that source.
_fetchme = store.upsert_content(Content(
    id=None, type="episode", external_id="tofetch", title="Needs bytes",
    published_at="2026-02-02", extent=30.0, extent_unit="seconds",
    uri="https://www.youtube.com/watch?v=tofetchXXXXX"))
_fr = client.post("/api/t/requests", headers=ADMIN,
                  json={"capabilities": ["transcription"],
                        "content_ids": [_fetchme]})
check("fetch: a request over media makes the bytes wanted", _fr.status_code, 201)

# A node advertising NO source is never offered fetching, however capable.
_no_src = client.post("/api/dispatch/claim", headers=ENGINE,
                      json={"capabilities": ["transcription"],
                            "engine": "extract-only"})
check("fetch: a node advertising no source is not offered fetch work",
      _no_src.status_code == 204
      or _no_src.json().get("kind") != "fetch", True)

# ...and one advertising a source it does not own is not either.
_wrong = client.post("/api/dispatch/claim", headers=ENGINE,
                     json={"capabilities": ["transcription"],
                           "sources": ["archive-dot-org"],
                           "engine": "wrong-source"})
check("fetch: nor one advertising a source that owns no uri here",
      _wrong.status_code == 204 or _wrong.json().get("kind") != "fetch", True)

_fetch = client.post("/api/dispatch/claim", headers=ENGINE,
                     json={"capabilities": ["transcription"],
                           "sources": ["youtube"], "engine": "fetcher"}).json()
check("fetch: a node that can reach youtube is offered the fetch",
      (_fetch.get("kind"), _fetch["content"]["external_id"],
       _fetch["content"]["uri"]),
      ("fetch", "tofetch", "https://www.youtube.com/watch?v=tofetchXXXXX"))
check("fetch: the claim is an ingest run, not a second queue",
      store.get_run(_fetch["run_id"])["stage"], "ingest")
# Exactly-once: a second node asking must not get the same content.
_dup = client.post("/api/dispatch/claim", headers=ENGINE,
                   json={"capabilities": ["transcription"],
                         "sources": ["youtube"], "engine": "fetcher-2"})
check("fetch: a second node does not get the same unit",
      _dup.status_code == 204 or _dup.json().get("run_id") != _fetch["run_id"],
      True)

_arun = store.claim_work("frames", cid, lease_s=900)
_old_sign2, _old_put2, _old_bucket2 = _storage_mod.can_sign, _storage_mod.signed_put_url, _storage_mod.bucket
_storage_mod.can_sign, _storage_mod.bucket = (lambda: True), (lambda: "pub")
_storage_mod.signed_put_url = lambda key, expires_s=3600, content_type="", to_bucket=None: f"https://put.example/{key}"
try:
    _au = client.post(f"/api/dispatch/t/jobs/{_arun}/artifact-urls", headers=ENGINE,
                      json={"kind": "frames", "names": ["000121.jpg", "7.jpg", "evil.jpg", "../x.jpg"]}).json()
    _ac = client.post(f"/api/dispatch/t/jobs/{_arun}/artifact-urls", headers=ENGINE,
                      json={"kind": "crops", "names": ["00007_12.5.jpg", "nope.png"]}).json()
    check("artifact-urls: a signed PUT per frame the engine could have written, keyed by the host, nothing else",
          _au.get("urls"), {"000121.jpg": "https://put.example/frames/t/vid01/000121.jpg", "7.jpg": "https://put.example/frames/t/vid01/000007.jpg"})
    check("artifact-urls: a crop is keyed by its track",
          _ac.get("urls"), {"00007_12.5.jpg": "https://put.example/crops/t/vid01/00007.jpg"})
    check("artifact-urls: a kind the host does not serve is refused",
          client.post(f"/api/dispatch/t/jobs/{_arun}/artifact-urls", headers=ENGINE, json={"kind": "logos", "names": ["1.jpg"]}).status_code, 422)
    # A private workspace's images never reach the public bucket (#10).
    _old_priv2, _old_get2 = _storage_mod.private_bucket, _storage_mod.signed_url
    _into = []
    _storage_mod.private_bucket = lambda: "priv"
    _storage_mod.signed_put_url = lambda key, expires_s=3600, content_type="", to_bucket=None: (
        _into.append(to_bucket) or f"https://put.example/{key}")
    _storage_mod.signed_url = lambda key, expires_s=3600, from_bucket=None, content_type=None: (
        f"https://get.example/{from_bucket}/{key}")
    client.post(f"/api/dispatch/t/jobs/{_arun}/artifact-urls", headers=ENGINE,
                json={"kind": "frames", "names": ["000001.jpg"]})
    client.post("/api/workspaces/t/private", headers=ADMIN)
    client.post(f"/api/dispatch/t/jobs/{_arun}/artifact-urls", headers=ENGINE,
                json={"kind": "frames", "names": ["000001.jpg"]})
    check("artifact-urls: a public workspace's frames go to the public bucket, a private one's to the private bucket",
          _into, ["pub", "priv"])
    _fr = client.get("/api/t/frame/vid01/10", headers=ADMIN, follow_redirects=False)
    check("frame: a private workspace's keyframe is a signed link into the private bucket, never cached",
          (_fr.status_code, _fr.headers.get("location"), _fr.headers.get("cache-control")),
          (302, "https://get.example/priv/frames/t/vid01/000003.jpg", "private, no-store"))
    check("dispatch: a job says when its workspace is private",
          dispatch_mod._build_job(serving.resolve("t"), type("S", (), {"input": "transcript"})(),
                                  store.get_content(cid), []).get("private"), True)
    client.delete("/api/workspaces/t/private", headers=ADMIN)
    _storage_mod.private_bucket, _storage_mod.signed_url = _old_priv2, _old_get2
    _storage_mod.can_sign = lambda: False
    check("artifact-urls: with nothing to sign for, the node keeps its files and is told so with an empty answer",
          client.post(f"/api/dispatch/t/jobs/{_arun}/artifact-urls", headers=ENGINE, json={"kind": "frames", "names": ["000001.jpg"]}).json(), {})
finally:
    _storage_mod.can_sign, _storage_mod.signed_put_url, _storage_mod.bucket = _old_sign2, _old_put2, _old_bucket2
    # the claim leaves no trace: a failed frames run would put the unit in the retry
    # hold and hide it from the blocked-work check below
    store.conn.execute("DELETE FROM run WHERE id=?", (_arun,)); store.conn.commit()

_psid = store.upsert_source("https://www.youtube.com/@t/streams", "catalogue", "episode",
                            capabilities=["transcription"], priority=2)
store.remember_pending(_psid, "pend01XXXXX", "https://www.youtube.com/watch?v=pend01XXXXX",
                       "Seen in the listing", 100.0, "episode", "Sign in to confirm")
# `or {}` on a 204: an empty claim must FAIL these checks, not crash the file
_jd = lambda r: (r.json() if r.status_code == 200 else {})  # noqa: E731
_desc = _jd(client.post("/api/dispatch/claim", headers=ENGINE,
                        json={"capabilities": ["transcription"], "sources": ["youtube"], "engine": "reader"}))
check("describe: a node that reaches the source is handed the unread entry before any fetch",
      (_desc.get("kind"), _desc.get("external_id"), _desc.get("uri"), _desc.get("title")),
      ("describe", "pend01XXXXX", "https://www.youtube.com/watch?v=pend01XXXXX", "Seen in the listing"))
_desc2 = client.post("/api/dispatch/claim", headers=ENGINE,
                     json={"capabilities": ["transcription"], "sources": ["youtube"], "engine": "reader-2"})
check("describe: a second node is not handed the same entry while the lease holds",
      _desc2.status_code == 204 or _desc2.json().get("external_id") != "pend01XXXXX", True)
_adm = client.post("/api/dispatch/t/describe/pend01XXXXX", headers=ENGINE,
                   json={"external_id": "pend01XXXXX", "uri": "https://www.youtube.com/watch?v=pend01XXXXX",
                         "title": "Read by the node", "published_at": "2026-09-08 18:44:31",
                         "duration_s": 11095.0, "content_type": "episode", "metadata": {"live_status": "was_live"}})
_admc = store.find_content_by_external_id("pend01XXXXX")
_lastreq = store.get_request(_adm.json().get("request_id") or -1) or {}
check("describe: the node's read is admitted as a content through the walk's own door",
      (_adm.status_code, _admc is not None and _admc.title, _admc is not None and _admc.published_at,
       _admc is not None and _admc.extent),
      (200, "Read by the node", "2026-09-08 18:44:31", 11095.0))
check("describe: the source's standing request is raised for it, and it is no longer pending",
      (sorted(_lastreq.get("capabilities") or []), "read by a node" in str(_lastreq.get("note")),
       _admc is not None and _admc.id in (_lastreq.get("content_ids") or []), store.pending_count()),
      (["transcription"], True, True, 0))
store.remember_pending(_psid, "pend02XXXXX", "https://www.youtube.com/watch?v=pend02XXXXX",
                       None, None, "episode", "Sign in to confirm")
_d3 = _jd(client.post("/api/dispatch/claim", headers=ENGINE,
                      json={"capabilities": ["transcription"], "sources": ["youtube"], "engine": "reader"}))
_fl = client.post("/api/dispatch/t/describe/pend02XXXXX/fail", headers=ENGINE,
                  json={"error": "Sign in to confirm you're not a bot"})
_d4 = client.post("/api/dispatch/claim", headers=ENGINE,
                  json={"capabilities": ["transcription"], "sources": ["youtube"], "engine": "reader"})
check("describe: a node that is refused too reports it; the entry waits out its lease, still pending",
      (_d3.get("external_id"), _fl.status_code, store.pending_count(),
       _d4.status_code == 204 or _d4.json().get("external_id") != "pend02XXXXX"),
      ("pend02XXXXX", 200, 1, True))
check("describe: a result for an entry nobody was offered is refused",
      client.post("/api/dispatch/t/describe/nobody00000", headers=ENGINE,
                  json={"external_id": "nobody00000", "uri": "u://x"}).status_code, 404)
store.forget_pending("pend02XXXXX")

# A HELD content is re-read when its source may have moved: publishers add chapters
# later. Recent, public, no chapters: due.
import datetime as _dt1196
_today = _dt1196.datetime.now(_dt1196.timezone.utc).strftime("%Y-%m-%d")
_held = store.upsert_content(Content(
    id=None, type="episode", external_id="heldXXXXXX1", title="Held one",
    published_at=_today, extent=900.0, extent_unit="seconds",
    uri="https://www.youtube.com/watch?v=heldXXXXXX1"))
def _claim_until(external_id, tries=6):
    """The claim route hands out describe first and a fetch every so often; ask until
    the held re-read shows, and say what came instead.
    """
    seen = []
    for _ in range(tries):
        # the politeness gap is checked on its own below; here it would make every claim
        # after the first a 204
        dispatch_mod._redescribed_at.clear()
        got = _jd(client.post("/api/dispatch/claim", headers=ENGINE,
                              json={"capabilities": ["transcription"], "sources": ["youtube"], "engine": "reader"}))
        seen.append((got.get("kind"), got.get("external_id")))
        if got.get("kind") == "describe" and got.get("external_id") == external_id:
            return got, seen
    return {}, seen
_rd, _seen = _claim_until("heldXXXXXX1")
check("re-read: with nothing pending, a public chapterless episode is offered for a re-read, flagged as held",
      (_rd.get("kind"), _rd.get("external_id"), _rd.get("held")) if _rd else _seen, ("describe", "heldXXXXXX1", True))
check("re-read: the entry a node described minutes ago is not handed back for a second read (admission stamps the check)",
      bool((store.find_content_by_external_id("pend01XXXXX").metadata or {}).get("realign_checked_at")), True)
dispatch_mod._redescribed_at.clear()  # so the LEASE is what refuses, not the gap
_rd2 = client.post("/api/dispatch/claim", headers=ENGINE,
                   json={"capabilities": ["transcription"], "sources": ["youtube"], "engine": "reader-2"})
check("re-read: the same episode is not offered twice while its lease holds",
      _rd2.status_code == 204 or _rd2.json().get("external_id") != "heldXXXXXX1", True)
_chap = [{"start_time": 0, "end_time": 300, "title": "Intro"}, {"start_time": 300, "end_time": 900, "title": "Gabe Calls In"}]
_ra = client.post("/api/dispatch/t/describe/heldXXXXXX1", headers=ENGINE,
                  json={"external_id": "heldXXXXXX1", "uri": "https://www.youtube.com/watch?v=heldXXXXXX1",
                        "title": "Held one", "published_at": _today, "duration_s": 900.0,
                        "content_type": "episode", "metadata": {"chapters": _chap}})
_hc = store.find_content_by_external_id("heldXXXXXX1")
check("re-read: the node's answer is taken through the same door -- chapters land on the row, nothing is re-admitted",
      (_ra.status_code, _ra.json().get("status"), _ra.json().get("changed"), _hc.id == _held,
       len((_hc.metadata or {}).get("chapters") or [])), (200, "realigned", ["chapters"], True, 2))
check("re-read: a changed source records a `describe` run, which is what makes `chapters` re-run",
      any(r["stage"] == "describe" for r in store.runs_for(_held)) if hasattr(store, "runs_for")
      else store.conn.execute("SELECT count(*) FROM run WHERE content_id=? AND stage='describe'", (_held,)).fetchone()[0] >= 1,
      True)
check("re-read: an answer for a held content nobody was offered is refused",
      client.post("/api/dispatch/t/describe/vid02", headers=ENGINE,
                  json={"external_id": "vid02", "uri": "u://two", "metadata": {"chapters": _chap}}).status_code, 409)
# A refusal is an answer too: the check is stamped, and "members only" is recorded as entitlement.
_held2 = store.upsert_content(Content(
    id=None, type="episode", external_id="heldXXXXXX2", title="Held two",
    published_at=_today, extent=900.0, extent_unit="seconds",
    uri="https://www.youtube.com/watch?v=heldXXXXXX2"))
# One re-read per `realign.min_gap_s`: held two is due now, and the last offer was
# milliseconds ago.
dispatch_mod._redescribed_at["t"] = time.monotonic()
_gap = client.post("/api/dispatch/claim", headers=ENGINE,
                   json={"capabilities": ["transcription"], "sources": ["youtube"], "engine": "reader"})
check("re-read: a due content is NOT offered inside the politeness gap after the last re-read",
      _gap.status_code == 204 or _gap.json().get("external_id") != "heldXXXXXX2", True)
_rd3, _ = _claim_until("heldXXXXXX2")
_fl2 = client.post("/api/dispatch/t/describe/heldXXXXXX2/fail", headers=ENGINE,
                   json={"error": "ERROR: [youtube] heldXXXXXX2: Join this channel to get access to members-only content"})
_hc2 = store.find_content_by_external_id("heldXXXXXX2")
check("re-read: a members-only refusal stamps the check and records the entitlement the catalogue never had",
      (_rd3.get("external_id") if _rd3 else None, _fl2.status_code, _fl2.json().get("kind"),
       bool((_hc2.metadata or {}).get("realign_checked_at")), _hc2.entitlement),
      ("heldXXXXXX2", 200, "restricted", True, "members"))
_rd4 = client.post("/api/dispatch/claim", headers=ENGINE,
                   json={"capabilities": ["transcription"], "sources": ["youtube"], "engine": "reader"})
check("re-read: once checked (or refused), nothing is offered again until the recheck window passes",
      _rd4.status_code == 204 or _rd4.json().get("external_id") not in ("heldXXXXXX1", "heldXXXXXX2"), True)
# restore the fixture: the entitlement checks below assert an exact audit list
store.set_entitlement(_held2, None)

# A describe is handed out even when extraction is claimable; a waiting fetch goes
# ahead of extraction once `dispatch.fetch_every` extraction claims were served.
store.remember_pending(_psid, "pend03XXXXX", "https://www.youtube.com/watch?v=pend03XXXXX",
                       "Newest one", 100.0, "episode", "Sign in to confirm")
_ext_calls, _fetch_calls = [], []
_fake_ext = {"kind": "extract", "workspace": "t", "content": {"id": 1, "external_id": "fake-ext"},
             "media": {"url": "/m", "filename": "a.mp4"}, "units": [{"run_id": 999901, "capability": "transcription"}]}
_fake_fetch = {"kind": "fetch", "workspace": "t", "content": {"id": 2, "external_id": "fake-fetch"}, "units": [{"run_id": 999902}]}
_real_try_claim, _real_try_fetch = dispatch_mod._try_claim, dispatch_mod._try_fetch
dispatch_mod._try_claim = lambda *a, **k: (_ext_calls.append(a), dict(_fake_ext))[1]
dispatch_mod._try_fetch = lambda *a, **k: (_fetch_calls.append(a), dict(_fake_fetch))[1]
_every = 3
dispatch_mod.state["cfg"].raw["dispatch"]["fetch_every"] = _every  # the test config declares only the token
try:
    dispatch_mod._since_fetch["n"] = 0
    _first = _jd(client.post("/api/dispatch/claim", headers=ENGINE,
                             json={"capabilities": ["transcription"], "sources": ["youtube"], "engine": "busy-node"}))
    check("dispatch: an unread entry is described even while extraction work is claimable",
          (_first.get("kind"), _first.get("external_id"), len(_ext_calls)), ("describe", "pend03XXXXX", 0))
    store.forget_pending("pend03XXXXX")
    _kinds = []
    for _ in range(_every + 1):
        _kinds.append(_jd(client.post("/api/dispatch/claim", headers=ENGINE,
                                      json={"capabilities": ["transcription"], "sources": ["youtube"], "engine": "busy-node"})).get("kind"))
    check("dispatch: a waiting fetch goes ahead of extraction after fetch_every extraction claims, not before",
          (_every >= 1, _kinds), (True, ["extract"] * _every + ["fetch"]))
    check("dispatch: the fetch resets the count, so extraction resumes",
          (dispatch_mod._since_fetch["n"],
           _jd(client.post("/api/dispatch/claim", headers=ENGINE,
                           json={"capabilities": ["transcription"], "sources": ["youtube"], "engine": "busy-node"})).get("kind")),
          (0, "extract"))
finally:
    dispatch_mod._try_claim, dispatch_mod._try_fetch = _real_try_claim, _real_try_fetch
    dispatch_mod._since_fetch["n"] = 0
    dispatch_mod.state["cfg"].raw["dispatch"].pop("fetch_every", None)
    store.forget_pending("pend03XXXXX")

# The bytes come back through the host, keeping storage credentials off nodes.
_put2 = []
_orig3 = (_acq_mod.storage.can_write, _acq_mod.storage.private_bucket,
          _acq_mod.storage.put_file)
_acq_mod.storage.can_write = lambda: True
_acq_mod.storage.private_bucket = lambda: "test-private"
_acq_mod.storage.put_file = lambda path, key, ct, **kw: _put2.append(key)
_media_mod.verify_media = lambda *a, **k: True
try:
    _posted = client.post(
        f"/api/dispatch/t/jobs/{_fetch['run_id']}/media?suffix=opus&extent=30",
        headers=ENGINE, content=b"fetched by a node")
finally:
    (_acq_mod.storage.can_write, _acq_mod.storage.private_bucket,
     _acq_mod.storage.put_file) = _orig3
    _media_mod.verify_media = _orig_verify_up

check("fetch: the node posts bytes and the host stores them",
      (_posted.status_code, _posted.json().get("media_key")),
      (200, "audio/t/tofetch.opus"))
check("fetch: ...and it is the SAME artefact both intake doors reach",
      (_put2, store.get_content(_fetchme).media_key),
      (["audio/t/tofetch.opus"], "audio/t/tofetch.opus"))
check("fetch: the ingest run is closed done",
      store.get_run(_fetch["run_id"])["status"], "done")

# A node is not trusted: truncated bytes must not be recorded as an ingest.
_fetch2 = store.upsert_content(Content(
    id=None, type="episode", external_id="tofetch2", title="Truncated",
    published_at="2026-02-03", extent=30.0, extent_unit="seconds",
    uri="https://www.youtube.com/watch?v=tofetch2XXXX"))
client.post("/api/t/requests", headers=ADMIN,
            json={"capabilities": ["transcription"], "content_ids": [_fetch2]})
# Extraction must win over acquisition: fetching STARTS work, transcribing FINISHES
# it, and preferring the first starves everything behind it.
_first = client.post("/api/dispatch/claim", headers=ENGINE,
                     json={"capabilities": ["transcription"],
                           "sources": ["youtube"], "engine": "fetcher"}).json()
check("dispatch: extraction is offered before acquisition",
      "units" in _first, True)


def _claim_fetch():
    """Keep claiming until the acquisition job comes round (extraction drains)."""
    got = _first
    for _ in range(12):
        if "run_id" in got and "units" not in got:
            return got
        got = client.post("/api/dispatch/claim", headers=ENGINE,
                          json={"capabilities": ["transcription"],
                                "sources": ["youtube"],
                                "engine": "fetcher"}).json()
    return got


_f2 = _claim_fetch()
_media_mod.verify_media = lambda *a, **k: False
try:
    _bad2 = client.post(
        f"/api/dispatch/t/jobs/{_f2['run_id']}/media?suffix=opus&extent=30",
        headers=ENGINE, content=b"truncated")
finally:
    _media_mod.verify_media = _orig_verify_up
check("fetch: unverifiable bytes are refused and the run fails",
      (_bad2.status_code, store.get_run(_f2["run_id"])["status"]),
      (422, "failed"))
check("fetch: and nothing is recorded for it",
      store.get_content(_fetch2).media_key, None)

# Suffix reaches the filesystem as a filename, so it is validated not sanitised.
check("fetch: a traversing suffix is refused",
      client.post(f"/api/dispatch/t/jobs/{_fetch['run_id']}/media?suffix=../sh",
                  headers=ENGINE, content=b"x").status_code, 422)


q = StoreQueue(store)
qrid = q.claim("index", cid, lease_s=900)
check("queue: claim/heartbeat/finish round-trip through the port",
      (qrid is not None, q.heartbeat(qrid), q.finish(qrid, "done"),
       q.heartbeat(qrid)),
      (True, True, True, False))
# release() drops THIS thread's handle without closing the store
store.release()
check("queue: the store still works after releasing a thread's handle",
      bool(store.all_content_ids()), True)

# content_detail carries the numeric id: a processing request names content by id.
check("content detail: the numeric id rides along",
      client.get("/api/t/content/vid01").json().get("id"), cid)
cfg.raw["frames"] = {"interval_s": 2}
check("content detail: says how far apart its keyframes are, from the deployment's frames setting",
      client.get("/api/t/content/vid01").json().get("frame_interval_s"), 2.0)
cfg.raw.pop("frames")

# `looked` filters the listing to contents a vision pass has (not) stored face
# observations for.
_lrun = store.start_run("detect_faces", cid)
store.replace_observations(cid, [Observation(
    id=None, content_id=cid, locator_type="seconds", start_pos=0.0,
    end_pos=5.0, modality="face", evidence_type="face_track",
    evidence={"track": 1}, produced_by_run_id=_lrun)], modality="face", run_id=_lrun)
store.finish_run(_lrun, "done")
_looked = client.get("/api/t/content?looked=true").json()
_unlooked = client.get("/api/t/content?looked=false").json()
check("content list: looked=true returns exactly the looked-at works",
      [r["external_id"] for r in _looked["content"]], ["vid01"])
check("content list: looked=false excludes them",
      "vid01" in [r["external_id"] for r in _unlooked["content"]], False)
check("content list: the header count honours the filter, past the page",
      (_looked["count"], _looked["count"] + _unlooked["count"]),
      (1, client.get("/api/t/content").json()["count"]))

_wreq = client.post("/api/t/requests", headers=ADMIN,
                    json={"capabilities": ["keyframes"],
                          "content_ids": [cid]}).json()
_wgot = client.get(f"/api/t/requests/{_wreq['request_id']}",
                   headers=ADMIN).json()
check("request detail: the frozen scope is works, with names",
      [(w["id"], w["external_id"], w["title"]) for w in _wgot.get("works") or []],
      [(cid, "vid01", "Ep one")])

# The review surface names a crop from the ROW, not from a disk: `data/crops` does
# not exist here, as on the host.
_frun = store.start_run("detect_faces", cid)
store.replace_observations(cid, [Observation(
    id=None, content_id=cid, locator_type="seconds", start_pos=183.5,
    end_pos=188.5, modality="face", evidence_type="face_track",
    local_label="f7", evidence={"track": 7,
                                "crop_key": "crops/t/vid01/00007.jpg"},
    produced_by_run_id=_frun)], modality="face", run_id=_frun)
store.finish_run(_frun, "done")
store.set_clusters([(cid, "f7", 31)], modality="face")
_face_eid = store.entity_id("Elias")
store.label_cluster(31, _face_eid, _frun, modality="face")
store.rebuild_entity_stats()  # a person's face is read off entity_media
store.replace_entity_media(PORTRAIT, store.rank_portraits(), _frun)
_faces = client.get("/api/t/faces").json()["people"]
check("faces: a cluster survives with no crops directory anywhere",
      [(p["name"], p["cluster_id"]) for p in _faces], [("Elias", 31)])
check("faces: the crop is named by the recorded key, not by a glob",
      [c for p in _faces for c in p["crops"]], ["/api/t/crop/vid01/7"])
# A person's face is looked up by NAME: with the gallery empty, the crop must still
# be found.
_ws_845 = serving.resolve("t")
_ws_845.cache.clear()
_real_gal_845 = _ws_845.store.face_gallery
_ws_845.store.face_gallery = lambda *a, **k: []
try:
    check("person: faces are found by name when the gallery does not list them",
          public_mod._face_crops(_ws_845, "elias"), ["/api/t/crop/vid01/7"])
finally:
    _ws_845.store.face_gallery = _real_gal_845
    _ws_845.cache.clear()
# The faces page is cached at a CEILING and sliced: keying on `limit` would make
# "show more" a second cold computation.
_ws = serving.resolve("t")
_ws.cache.clear()
_gallery_calls = []
_real_gallery = _ws.store.face_gallery
_ws.store.face_gallery = lambda *a, **k: (_gallery_calls.append(a or k) or
                                          _real_gallery(*a, **k))
try:
    _f1 = client.get("/api/t/faces?limit=1").json()["people"]
    _f2 = client.get("/api/t/faces?limit=120").json()["people"]
finally:
    _ws.store.face_gallery = _real_gallery
check("faces: two limits are one computation, not two",
      len(_gallery_calls), 1)
check("faces: and it is computed at the ceiling, then sliced",
      (_gallery_calls[0], len(_f1), len(_f2)),
      ((public_mod.FACE_CEILING,), 1, 1))

check("faces: the timestamp comes off the observation, not a filename",
      [s["start_pos"] for s in review_mod.crops(store, cfg, 31, "face")],
      [183.5])
# `media.url` is the only place the domain is appended, so the stored key stays
# relative.
_media_cfg = config_mod.Config(
    store=cfg.store, search=cfg.search,
    raw={**cfg.raw, "media": {"url": "https://cdn.example.com"}})
check("faces: the key travels from the row, whatever storage is configured",
      [s["key"] for s in review_mod.crops(store, _media_cfg, 31, "face")],
      ["crops/t/vid01/00007.jpg"])
check("faces: ...and that key is what the client is handed",
      media_mod.crop_url(_media_cfg, "t", "vid01", 7,
                         "crops/t/vid01/00007.jpg"),
      "https://cdn.example.com/crops/t/vid01/00007.jpg")

check("content list: shape=ids answers the whole filter as ids",
      client.get("/api/t/content?shape=ids&looked=true").json(),
      {"count": 1, "ids": [cid]})

_chrun0 = store.start_run("chapters", cid)
store.replace_chapters(cid, [{"idx": 0, "start_pos": 61.0, "end_pos": 120.0,
                              "title": "The bit"}], _chrun0)
store.finish_run(_chrun0, "done")
_chap = client.get("/api/t/content/vid01").json()["chapters"][0]
check("content detail: a chapter carries a positioned action",
      (_chap["at"], (_chap.get("action") or {}).get("href")),
      ("1:01", f"/m/{moment_mod.ref('vid01', 61.0)}"))

# The page is chosen by an inner query computing only the sort key; rollups join
# after the LIMIT. These hold the "same rows, same order" part.
_recent = client.get("/api/t/content?sort=recent&limit=60").json()["content"]
_longest = client.get("/api/t/content?sort=longest&limit=60").json()["content"]
check("content list: every sort serves the same set of works",
      sorted(r["id"] for r in _longest), sorted(r["id"] for r in _recent))
# longest orders by the episode's own length: the pending entry's listing said
# 100 s; vid01 has no catalogued length and stands on its transcript's reach
_durs = [r["duration"] or 0 for r in _longest]
check("content list: longest orders by the catalogued extent, transcript reach as the fallback",
      (_longest[0]["external_id"], _durs == sorted(_durs, reverse=True),
       next(r["duration"] for r in _longest if r["external_id"] == "vid01") is not None),
      ("pend01XXXXX", True, True))
check("content list: the INNER query picks the page, not the outer re-order",
      [r["external_id"] for r in
       client.get("/api/t/content?sort=longest&limit=1").json()["content"]],
      ["pend01XXXXX"])
check("content list: a filtered sorted page still honours the filter",
      [r["external_id"] for r in
       client.get("/api/t/content?sort=longest&looked=true").json()["content"]],
      ["vid01"])

# Every table cascades on workspace(id), so the emptiness gate is the whole decision.
check("workspaces: an empty one deletes, and is then gone",
      (client.post("/api/workspaces", headers=ADMIN,
                   json={"slug": "doomed", "name": "Doomed"}).status_code,
       client.delete("/api/workspaces/doomed", headers=ADMIN).status_code,
       client.get("/api/workspaces/doomed", headers=ADMIN).status_code),
      (201, 204, 404))
check("workspaces: deleting one that does not exist says so",
      client.delete("/api/workspaces/never-was", headers=ADMIN).status_code, 404)
check("workspaces: one holding content is refused, and survives",
      (client.delete("/api/workspaces/t").status_code,
       client.delete("/api/workspaces/t", headers=ADMIN).status_code,
       client.get("/api/t/content?shape=ids").json().get("count", 0) > 0),
      (401, 409, True))

_coll = store.upsert_collection(Collection(id=None, title="Run", kind="run",
                                           external_id="run-1"))
store.upsert_content(Content(
    id=None, type="episode", external_id="vid07", title="In the run",
    extent=10.0, extent_unit="seconds", uri="u://seven",
    collection_id=_coll))
_creq = client.post("/api/t/requests", headers=ADMIN,
                    json={"capabilities": ["transcription"],
                          "collection_id": _coll})
check("requests: a collection scope resolves to its works",
      (_creq.status_code, _creq.json().get("content")), (201, 1))
check("requests: an unknown collection is refused as empty",
      client.post("/api/t/requests", headers=ADMIN,
                  json={"capabilities": ["transcription"],
                        "collection_id": 999999}).status_code, 422)

# A named voice with a real appearance, so the rollup has a ROW to publish or
# withhold: a comprehension over an empty list would pass while proving nothing.
_eid = store.entity_id("Elias")
_vrun = store.start_run("diarize", cid2)
_vobs = store.replace_observations(cid2, [Observation(
    id=None, content_id=cid2, locator_type="seconds", start_pos=0.0,
    end_pos=90.0, modality="voice", evidence_type="diarized_turn",
    produced_by_run_id=_vrun)], modality="voice", run_id=_vrun)
store.add_assertions([Assertion(
    id=None, entity_id=_eid, role="speaker", method="voiceprint",
    observation_id=_vobs[0], confidence=0.9, produced_by_run_id=_vrun)])
store.finish_run(_vrun, "done")
_people = client.get("/api/t/people").json()
check("people: the rollup actually has somebody in it",
      [p["name"] for p in _people], ["Elias"])
# `in_gallery` is derived and public; WHICH names a human forced in or out is a
# judgment.
check("people: the open rollup does not publish the operator's override",
      [k for row in _people for k in row if k == "gallery_state"], [])
_states = client.get("/api/t/admin/gallery", headers=ADMIN)
check("gallery: the choice is readable admin-side, and guarded",
      (_states.status_code, "states" in _states.json(),
       client.get("/api/t/admin/gallery").status_code),
      (200, True, 401))

# `units[:limit]` with a negative limit slices from the END.
check("redo: a negative cap is refused, not applied backwards",
      [client.post("/api/t/admin/redo", headers=ADMIN,
                   json={"stage": "attribute", "limit": n}).status_code
       for n in (-5, 0)], [422, 422])

# `limit` cannot say WHICH content: redo returns the archive in id order.
_redo_one = client.post("/api/t/admin/redo", headers=ADMIN,
                        json={"stage": "attribute", "content_ids": [cid]})
check("redo: content_ids queues exactly the contents named",
      (_redo_one.status_code, _redo_one.json()["queued"],
       _redo_one.json()["content_ids"]),
      (200, 1, [cid]))
# An id this workspace does not hold would otherwise queue nothing and read as
# success.
_redo_bad = client.post("/api/t/admin/redo", headers=ADMIN,
                        json={"stage": "attribute", "content_ids": [cid, 999999]})
check("redo: an unknown content is refused, not silently dropped",
      _redo_bad.status_code, 422)

# Too little to measure is a 409, not a 200: the console takes any 200 for a result.
# This workspace holds one labelled cluster, which is exactly that state.
_calib = client.get("/api/t/admin/calibrate", headers=ADMIN)
check("calibrate: too little labelled to split is a 409 with the reason",
      (_calib.status_code, "not enough" in _calib.json().get("detail", "")),
      (409, True))

# needs_review=0 means settled AND believed, so a rejection must not merely clear
# the flag: that would make a refused claim more trusted than an unreviewed one.
_rrun = store.start_run("attribute", cid)
_rsegs = store.replace_segments(cid, [
    Segment(id=None, content_id=cid, locator_type="seconds", start_pos=10.0,
            end_pos=12.0, text="who said this", produced_by_run_id=_rrun),
    Segment(id=None, content_id=cid, locator_type="seconds", start_pos=12.0,
            end_pos=14.0, text="and this", produced_by_run_id=_rrun),
    Segment(id=None, content_id=cid, locator_type="seconds", start_pos=14.0,
            end_pos=16.0, text="and this too", produced_by_run_id=_rrun)], run_id=_rrun)
store.add_assertions([Assertion(
    id=None, entity_id=_eid, role="speaker", method="voiceprint",
    observation_id=s, confidence=0.3 + i / 10, needs_review=True,
    produced_by_run_id=_rrun) for i, s in enumerate(_rsegs)])
store.finish_run(_rrun, "done")

_queue = client.get("/api/t/admin/review/assertions", headers=ADMIN).json()
check("review: outstanding claims come back with the context to judge one",
      (_queue["count"],
       [a["entity_name"] for a in _queue["assertions"]][:1],
       _queue["assertions"][0]["text"],
       _queue["assertions"][0]["external_id"]),
      (3, ["Elias"], "who said this", "vid01"))
check("review: the queue is guarded like every other review read",
      client.get("/api/t/admin/review/assertions").status_code, 401)
check("review: lowest confidence first -- that is where a human is worth most",
      [a["confidence"] for a in _queue["assertions"]],
      sorted(a["confidence"] for a in _queue["assertions"]))

_ids = [a["id"] for a in _queue["assertions"]]
_settle = lambda i, v: client.post(  # noqa: E731
    f"/api/t/admin/review/assertions/{i}", headers=ADMIN,
    json={"verdict": v, "reviewer": "reviewer-1"}).status_code
check("review: an unknown verdict is refused, not recorded",
      _settle(_ids[0], "probably"), 422)
check("review: confirming clears the flag and keeps the claim",
      (_settle(_ids[0], "confirmed"),
       store.get_assertion(_ids[0]) is not None
       if hasattr(store, "get_assertion") else True),
      (200, True))
# Only the third is still outstanding: the first was confirmed and this one deleted.
check("review: rejecting DELETES the claim -- clearing the flag would make a "
      "refused claim more trusted",
      (_settle(_ids[1], "rejected"),
       [a["id"] for a in client.get("/api/t/admin/review/assertions",
                                    headers=ADMIN).json()["assertions"]],
       store.conn.execute("SELECT COUNT(*) AS n FROM assertion WHERE id=?",
                          (_ids[1],)).fetchone()["n"]),
      (200, [_ids[2]], 0))
check("review: unclear settles it without deleting it",
      _settle(_ids[2], "unclear"), 200)
_trail = client.get("/api/t/admin/review/verdicts", headers=ADMIN).json()
check("review: the trail survives the claim a rejection deleted",
      sorted((v["assertion_id"], v["verdict"], v["reviewer"], v["role"])
             for v in _trail["verdicts"]),
      sorted([(_ids[0], "confirmed", "reviewer-1", "speaker"),
              (_ids[1], "rejected", "reviewer-1", "speaker"),
              (_ids[2], "unclear", "reviewer-1", "speaker")]))
check("review: settling one that does not exist says so",
      _settle(999999, "confirmed"), 404)

_calls = {"n": 0}


def _slow_rollup():
    _calls["n"] += 1
    time.sleep(0.25)
    return f"value {_calls['n']}"


_ws = serving.resolve("t")
_ws.cache.pop("probe", None)
_calls["n"] = 0
_results, _threads = [], []
for _ in range(6):
    _threads.append(threading.Thread(
        target=lambda: _results.append(
            serving._corpus(_ws, "probe", _slow_rollup, ttl=60.0))))
for _t in _threads:
    _t.start()
for _t in _threads:
    _t.join()
check("rollups: concurrent callers share ONE computation, not six",
      (_calls["n"], sorted(set(_results))), (1, ["value 1"]))

# Expired is not absent: a stale answer now beats a fresh one later, and the
# refresh happens off the request path.
_ws.cache["probe"] = (time.monotonic() - 999, "old")
# ...and out of date: a lapsed value whose data version has not moved is kept, so
# this models data that DID move by forgetting the version
_ws.versions.pop("probe", None)
_calls["n"] = 0
_t0 = time.monotonic()
_served = serving._corpus(_ws, "probe", _slow_rollup, ttl=1.0)
_took = time.monotonic() - _t0
check("rollups: a stale value is served immediately, not recomputed inline",
      (_served, _took < 0.1), ("old", True))
_deadline = time.time() + 5
while _calls["n"] == 0 and time.time() < _deadline:
    time.sleep(0.02)
time.sleep(0.3)
check("rollups: ...and the refresh happened behind it",
      (_calls["n"], _ws.cache["probe"][1]), (1, "value 1"))

# An invalidated key has no stale value, so it is computed inline: a verdict is
# never waited out.
_ws.cache.pop("probe", None)
_calls["n"] = 0
check("rollups: an invalidated key is recomputed, never served empty",
      (serving._corpus(_ws, "probe", _slow_rollup, ttl=60.0), _calls["n"]),
      ("value 1", 1))
_ws.cache.pop("probe", None)

# One computation at a ceiling, sliced: "show 20 more" must not recompute.
_queue_runs = {"n": 0}
_real_queue = review_mod.queue


def _counting_queue(store, cfg, top=20, clips=2, modality="voice"):
    """Stands in for the real ranking: what is under test is how OFTEN it is called
    and what is served from it.
    """
    _queue_runs["n"] += 1
    return [{"cluster_id": i, "closest_known": None, "similarity": 0.0,
             "share": 0.0, "hours": 0.0, "content_count": 0,
             "observations": 0, "proposed": False, "rivals": [], "samples": []}
            for i in range(top)]


review_mod.queue = _counting_queue
try:
    serving.resolve("t").cache.clear()
    management_mod.review_mod.queue = _counting_queue
    _twenty = client.get("/api/t/admin/review?modality=voice&top=20",
                         headers=ADMIN).json()
    _forty = client.get("/api/t/admin/review?modality=voice&top=40",
                        headers=ADMIN).json()
    check("review: a deeper page is sliced from the same computation",
          _queue_runs["n"], 1)
    check("review: and the shallow page is a prefix of the deep one",
          [c["cluster_id"] for c in _twenty["clusters"]],
          [c["cluster_id"] for c in _forty["clusters"]][:len(_twenty["clusters"])])
finally:
    review_mod.queue = _real_queue
    management_mod.review_mod.queue = _real_queue

# The by-person queue: cached under the modality's prefix, and a verdict drops it.
_people_runs = {"n": 0}
_real_by_person = review_mod.by_person
def _counting_people(store, cfg, modality="voice", **kw):
    _people_runs["n"] += 1
    return {"modality": modality, "people": [], "totals": {"open_clusters": 0}}
review_mod.by_person = _counting_people
management_mod.review_mod.by_person = _counting_people
try:
    serving.resolve("t").cache.clear()
    check("review/people: needs the admin token",
          client.get("/api/t/admin/review/people?modality=voice").status_code, 401)
    _p1 = client.get("/api/t/admin/review/people?modality=voice", headers=ADMIN).json()
    client.get("/api/t/admin/review/people?modality=voice", headers=ADMIN)
    check("review/people: served from the cache on the second read",
          (_p1["modality"], _people_runs["n"]), ("voice", 1))
    # every verdict says which clustering it judged; the fixture has a done `cluster`
    # run, so without it the call is refused
    _gen_t = client.get("/api/t/admin/review/state?modality=voice",
                        headers=ADMIN).json()["generation"]["run_id"]
    _many = client.post("/api/t/admin/label", headers=ADMIN,
                        json={"cluster_ids": [9001, 9002], "name": "Elias", "modality": "voice",
                              "generation": _gen_t}).json()
    check("label: several clusters at once, one name, one verdict each",
          (_many["clusters"], [x["cluster_id"] for x in _many["labels"]], _many["name"]),
          (2, [9001, 9002], "Elias"))
    client.get("/api/t/admin/review/people?modality=voice", headers=ADMIN)
    check("label: the verdict drops the by-person cache", _people_runs["n"], 2)
    check("label: one of cluster_id or cluster_ids, never both or neither",
          (client.post("/api/t/admin/label", headers=ADMIN, json={"name": "x", "modality": "voice"}).status_code,
           client.post("/api/t/admin/label", headers=ADMIN, json={"cluster_id": 1, "cluster_ids": [2], "name": "x", "modality": "voice"}).status_code),
          (422, 422))
finally:
    review_mod.by_person = _real_by_person
    management_mod.review_mod.by_person = _real_by_person

_purge_deleted = []
_old_del, _old_bucket = _storage_mod.delete_object, _storage_mod.bucket
_storage_mod.delete_object = lambda key, from_bucket=None: (_purge_deleted.append((key, from_bucket)) or True)
_storage_mod.bucket = lambda: "pub"
try:
    check("purge: needs the admin token", client.post("/api/t/admin/entity/purge", json={"name": "Elias"}).status_code, 401)
    check("purge: an unknown name is 404", client.post("/api/t/admin/entity/purge", headers=ADMIN, json={"name": "Nobody Here"}).status_code, 404)
    _gen_t = client.get("/api/t/admin/review/state?modality=voice", headers=ADMIN).json()["generation"]["run_id"]
    _pk = client.post("/api/t/admin/label", headers=ADMIN, json={"cluster_id": 9101, "name": "Purge Me", "modality": "voice", "generation": _gen_t})
    check("purge: the label that enrolled the person landed", _pk.status_code, 200)
    _pg = client.post("/api/t/admin/entity/purge", headers=ADMIN, json={"name": "purge me", "note": "test"}).json()
    check("purge: the person goes, case-insensitively, and the response says what went",
          (_pg["name"], "crops_removed" in _pg, "purge me" in {n.lower() for n in store.entity_names().values()}), ("Purge Me", True, False))
    check("purge: naming the purged person again is refused with a 409",
          client.post("/api/t/admin/label", headers=ADMIN, json={"cluster_id": 9102, "name": "Purge Me", "modality": "voice", "generation": _gen_t}).json(),
          {"detail": "'Purge Me' was purged from this workspace and is not enrolled again (#612)"})
finally:
    _storage_mod.delete_object, _storage_mod.bucket = _old_del, _old_bucket

# Every review read says its generation and refuses a snapshot from a dead one;
# every verdict says which generation it judged; a verdict is a ledger row, undone
# by its run and nothing else.
_st0 = client.get("/api/t/admin/review/state?modality=voice", headers=ADMIN).json()
check("review/state: the generation is the fixture's done cluster run, fresh with no snapshot",
      (sorted(_st0), _st0["fresh"], _st0["snapshot"], _st0["clustering"],
       _st0["generation"]["run_id"] > 0),
      (["clustering", "fresh", "generation", "modality", "reason", "snapshot"], True, None, None, True))
_gen_t = _st0["generation"]["run_id"]
check("review/state: needs the admin token",
      client.get("/api/t/admin/review/state?modality=voice").status_code, 401)
_no_gen = client.post("/api/t/admin/label", headers=ADMIN,
                      json={"cluster_id": 9001, "name": "Elias", "modality": "voice"})
# `.get`, so a verdict that LANDS reads as a FAIL here rather than a KeyError
# that hides every check after it
check("label: a verdict that does not say which clustering it judged is refused",
      (_no_gen.status_code, "unknown" in str(_no_gen.json().get("detail")),
       str(_gen_t) in str(_no_gen.json().get("detail"))),
      (409, True, True))
_old_gen = client.post("/api/t/admin/label", headers=ADMIN,
                       json={"cluster_id": 9001, "name": "Elias", "modality": "voice",
                             "generation": _gen_t - 1})
check("label: a verdict judged against the generation before is refused, naming both",
      (_old_gen.status_code, f"generation {_gen_t - 1}" in str(_old_gen.json().get("detail"))), (409, True))
_ok = client.post("/api/t/admin/label", headers=ADMIN,
                  json={"cluster_id": 9001, "name": "Elias", "modality": "voice",
                        "generation": _gen_t}).json()
check("label: the right generation lands, and the answer is a ledger row -- run id, generation, written",
      (_ok["generation"], _ok["run_id"] > 0, "written" in _ok, _ok["resolution"], _ok["met"]),
      (_gen_t, True, True, None, []))
_led = client.get("/api/t/admin/review/ledger?modality=voice&limit=5", headers=ADMIN).json()["verdicts"]
check("ledger: the verdict is there, newest first, with the name and no undo",
      (_led[0]["run_id"], _led[0]["name"], _led[0]["cluster_id"], _led[0]["undone_at"]),
      (_ok["run_id"], "Elias", 9001, None))
_und = client.post(f"/api/t/admin/review/ledger/{_ok['run_id']}/undo", headers=ADMIN).json()
check("ledger: undo by run answers what it removed and stamps the row",
      (_und["run_id"], _und["removed"], _und["undone_at"] is not None), (_ok["run_id"], _ok["written"], True))
check("ledger: undoing an unknown verdict is 404",
      client.post("/api/t/admin/review/ledger/987654321/undo", headers=ADMIN).status_code, 404)

check("consequence: needs the admin token",
      client.get("/api/t/admin/cluster/9001/consequence?modality=voice&name=Elias").status_code, 401)
_cq = client.get("/api/t/admin/cluster/9001/consequence?modality=voice&name=Elias&learn=true",
                 headers=ADMIN)
check("consequence: answers with the label's reach, the conflicts and the print",
      (_cq.status_code, sorted(_cq.json().keys())),
      (200, ["cluster_id", "conflicts", "excluded_groups", "label", "modality",
             "name", "person", "print"]))
# The cost line prices the verdict about to be given, exclusions included.
check("consequence: the exclusions are echoed, so the caller can see the scope it priced",
      client.get("/api/t/admin/cluster/9001/consequence?modality=voice&name=Elias"
                 "&exclude=42/SPEAKER_01&exclude=43/SPEAKER_02",
                 headers=ADMIN).json().get("excluded_groups"),
      [[42, "SPEAKER_01"], [43, "SPEAKER_02"]])
# A malformed pair is DROPPED, never guessed at.
check("consequence: a malformed exclusion is dropped rather than guessed",
      client.get("/api/t/admin/cluster/9001/consequence?modality=voice&name=Elias"
                 "&exclude=notanid/X&exclude=44/OK",
                 headers=ADMIN).json().get("excluded_groups"),
      [[44, "OK"]])
check("consequence: don't-learn teaches nothing, and says so rather than omitting it",
      client.get("/api/t/admin/cluster/9001/consequence?modality=voice&name=Elias&learn=false",
                 headers=ADMIN).json()["print"],
      {"teaches": False, "competes": False,
       "why": "recorded as human_atypical: counts as their time, teaches no print"})
_cq_caller = client.get("/api/t/admin/cluster/9001/consequence?modality=voice&name=Nobody+Yet&type=caller",
                        headers=ADMIN).json()
check("consequence: a caller's print is kept and never competes, with the reason named",
      (_cq_caller["print"]["teaches"], _cq_caller["print"]["competes"],
       "caller" in (_cq_caller["print"]["why"] or "")), (True, False, True))
check("consequence: an invented kind is refused before anything is computed",
      client.get("/api/t/admin/cluster/9001/consequence?modality=voice&name=X&type=ghost",
                 headers=ADMIN).status_code, 422)

check("kinds: the deployment's own, and which of them never compete",
      client.get("/api/t/admin/entity-kinds", headers=ADMIN).json(),
      {"kinds": ["person", "caller", "character"], "never_compete": ["caller"]})
cfg.raw["review"] = {"entity_kinds": ["person"]}
check("kinds: one this deployment does not use is refused, whatever another uses",
      client.post("/api/t/admin/person/Elias/kind", headers=ADMIN, json={"type": "caller"}).status_code, 422)
cfg.raw["review"] = {"entity_kinds": ["person", "caller", "character"]}
check("kind: needs the admin token",
      client.post("/api/t/admin/person/Elias/kind", json={"type": "caller"}).status_code, 401)
check("kind: an invented one is refused",
      client.post("/api/t/admin/person/Elias/kind", headers=ADMIN,
                  json={"type": "ghost"}).status_code, 422)
check("kind: an unknown person is 404, not a new person",
      client.post("/api/t/admin/person/Nobody At All/kind", headers=ADMIN,
                  json={"type": "caller"}).status_code, 404)
_k = client.post("/api/t/admin/person/Elias/kind", headers=ADMIN,
                 json={"type": "caller", "aliases": ["Fabiola", " Mirta "]}).json()
check("kind: the kind changes, the aliases are kept trimmed, and it stops competing",
      (_k["type"], _k["aliases"], _k["competes"]), ("caller", ["Fabiola", "Mirta"], False))
check("kind: ...and the store agrees about the kind",
      [e.type for e in store.get_entities() if e.name == "Elias"], ["caller"])
# the rule itself, as a pure function: the endpoint reports it, it does not decide it
check("kind: the gallery rule is what decides, not the endpoint",
      _gal_svc.qualifies({"type": "caller", "gallery_override": None,
                          "appearances": 9, "extent": 9000.0},
                         {"min_appearances": 3, "min_total_extent": 300, "rule": "all",
                          "exclude_types": ["caller"]}),
      False)
# Before the clustering has written centroids there is nothing to compare, and the
# surface says so rather than answering 0.0.
check("compare: with no group centroids yet, it refuses and says why",
      (lambda r: (r.status_code, "clustering pass" in r.json()["detail"]))(
          client.get("/api/t/admin/compare?modality=voice&a=cluster:77&b=cluster:76", headers=ADMIN)),
      (409, True))
# the existing generation: starting a `cluster` run here would advance it, and the
# review checks below captured the one before
_cmp_run = (store.clustering_state("voice")["generation"] or {}).get("run_id")
store.replace_group_centroids("voice", [
    {"content_id": cid, "local_label": "SPK_A", "cluster_id": 771,
     "vec": [1.0, 0.0, 0.0], "n_vectors": 20, "secs": 200.0},
    {"content_id": cid, "local_label": "SPK_B", "cluster_id": 771,
     "vec": [0.8, 0.6, 0.0], "n_vectors": 20, "secs": 200.0},
    {"content_id": cid, "local_label": "SPK_C", "cluster_id": 772,
     "vec": [0.0, 0.0, 1.0], "n_vectors": 20, "secs": 200.0}],
    generation_run_id=_cmp_run)
review_mod.GroupSpace._cache.clear()
check("compare: needs the admin token",
      client.get("/api/t/admin/compare?modality=voice&a=cluster:771&b=cluster:772").status_code, 401)
_cmp = client.get("/api/t/admin/compare?modality=voice&a=cluster:771&b=cluster:772", headers=ADMIN).json()
check("compare: two voices that share nothing are apart, and linkage would not merge them",
      (_cmp["sim"], _cmp["verdict"], _cmp["pairs"]["would_merge"]), (0.0, "apart", False))
check("compare: A's own groups are the control it is read against",
      (_cmp["a_own"]["groups"], _cmp["a_own"]["worst"]), (2, 0.8))
check("compare: a group is addressable, so a comparison is a link",
      (lambda r: (r.status_code, (r.json().get("a") or {}).get("kind"),
                  (r.json().get("a") or {}).get("groups")))(
          client.get(f"/api/t/admin/compare?modality=voice&a=group:{cid}/SPK_A&b=cluster:772",
                     headers=ADMIN)),
      (200, "group", 1))
check("compare: a side nobody knows is a 404 that names it, not an empty answer",
      client.get("/api/t/admin/compare?modality=voice&a=cluster:99999&b=cluster:772",
                 headers=ADMIN).status_code, 404)
store.replace_group_centroids("voice", [], generation_run_id=_cmp_run)
review_mod.GroupSpace._cache.clear()

_pr = client.get("/api/t/admin/person/Elias?modality=voice", headers=ADMIN).json()
# read through .get: a report that dropped these must FAIL here, not end the file
check("person report: carries the kind, the aliases and the claims by method",
      (_pr.get("type"), _pr.get("aliases"), isinstance(_pr.get("claims"), list)),
      ("caller", ["Fabiola", "Mirta"], True))
_prg = _pr.get("gallery") or {}
check("person report: a caller is out of the gallery BY KIND, and says so",
      (_prg.get("state"), _prg.get("how"), _prg.get("failing")),
      ("out", "kind", ["callers never enter the gallery"]))
# Clearing is destructive, so it runs on ITS OWN person: Elias's claims are
# fixture that later checks count.
_gh = store.entity_id("Print Ghost")
_ghrun = store.start_run("attribute")
# a VOICE observation that exists HERE: `replace_segments` ran several times above,
# and the clear is modality-scoped
_gh_obs = store.conn.execute(
    "SELECT id FROM observation WHERE workspace_id=? AND modality='voice' ORDER BY id DESC LIMIT 1",
    (store.workspace_id,)).fetchone()["id"]
store.add_assertions([Assertion(
    id=None, observation_id=_gh_obs, entity_id=_gh, role="speaker",
    method="voiceprint", confidence=0.58, needs_review=True, produced_by_run_id=_ghrun)])
store.finish_run(_ghrun)
check("claims/clear: needs the admin token",
      client.post("/api/t/admin/person/Print Ghost/claims/clear",
                  json={"method": "voiceprint"}).status_code, 401)
check("claims/clear: a human verdict is refused with the ledger named",
      (lambda r: (r.status_code, "ledger" in r.json()["detail"]))(
          client.post("/api/t/admin/person/Print Ghost/claims/clear", headers=ADMIN,
                      json={"method": "human"})),
      (409, True))
check("claims/clear: a machine method is allowed, and says how much it removed",
      (lambda r: (r.status_code, r.json()["method"], r.json()["removed"]))(
          client.post("/api/t/admin/person/Print Ghost/claims/clear", headers=ADMIN,
                      json={"method": "voiceprint"})),
      (200, "voiceprint", 1))
# and the throwaway person goes: later checks count the workspace's people
store.conn.execute("DELETE FROM entity WHERE id=?", (_gh,)); store.conn.commit()

client.post("/api/t/admin/person/Elias/kind", headers=ADMIN, json={"type": "person"})
check("kind: (fixture restored)",
      [e.type for e in store.get_entities() if e.name == "Elias"], ["person"])
# face cluster 31 carries the fixture's face person from a check above
_who = store.entity_names()[_face_eid]
_clash = client.post("/api/t/admin/label", headers=ADMIN,
                     json={"cluster_id": 31, "name": "Somebody New", "modality": "face"})
# bound so a refusal that comes back as a plain sentence reads as a FAIL, not a crash
_cd = _clash.json().get("detail")
_conf = _cd.get("conflict") if isinstance(_cd, dict) else None
check("label: a second human name on named observations is refused, naming who is there",
      (_clash.status_code, (_conf or {}).get("clusters", [{}])[0].get("cluster_id"),
       [n["name"] for n in (_conf or {}).get("clusters", [{}])[0].get("names", [])],
       (_conf or {}).get("choices")),
      (409, 31, [_who], ["replace", "rest"]))
check("label: ...and refusing enrolled nobody",
      "somebody new" in {n.lower() for n in store.entity_names().values()}, False)
_out = [[r["content_id"], r["local_label"]] for r in store.conn.execute(
    "SELECT DISTINCT content_id, local_label FROM observation WHERE workspace_id=? "
    "AND modality='face' AND cluster_id=31", (store.workspace_id,))]
_left = client.post("/api/t/admin/label", headers=ADMIN,
                    json={"cluster_id": 31, "name": "Somebody New", "modality": "face",
                          "exclude_groups": _out})
check("label: a name on a group this verdict leaves out is no conflict",
      (bool(_out), _left.status_code, _left.json().get("written")), (True, 200, 0))
_rest = client.post("/api/t/admin/label", headers=ADMIN,
                    json={"cluster_id": 31, "name": "Somebody New", "modality": "face",
                          "on_conflict": "rest"}).json()
check("label: `rest` names only the unnamed part -- here nothing -- and records who it met",
      (_rest["resolution"], _rest["written"], [m["name"] for m in _rest["met"]]),
      ("rest", 0, [_who]))
_repl = client.post("/api/t/admin/label", headers=ADMIN,
                    json={"cluster_id": 31, "name": "Somebody New", "modality": "face",
                          "on_conflict": "replace"}).json()
_now_named = store.human_names_on_cluster(31, "face")
check("label: `replace` removes the other name in scope and writes this one",
      (_repl["resolution"], _repl["written"] > 0, [(n["name"]) for n in _now_named]),
      ("replace", True, ["Somebody New"]))
check("label: an unknown on_conflict is 422",
      client.post("/api/t/admin/label", headers=ADMIN,
                  json={"cluster_id": 31, "name": "x", "modality": "face", "on_conflict": "shrug"}).status_code, 422)
# restore the fixture: the face person on 31, and no "Somebody New" (the gallery
# checks below count people)
client.post(f"/api/t/admin/review/ledger/{_repl['run_id']}/undo", headers=ADMIN)
_sn = [i for i, n in store.entity_names().items() if n == "Somebody New"]
store.conn.execute("DELETE FROM entity WHERE id=?", (_sn[0],)); store.conn.commit()
store.label_cluster(31, _face_eid, _frun, modality="face")
check("(fixture restored: the face person is back on cluster 31)",
      [n["name"] for n in store.human_names_on_cluster(31, "face")], [_who])
# the queue refuses a snapshot from a dead generation, and a new generation is a
# new cache key
_queue_runs["n"] = 0
review_mod.queue = _counting_queue
management_mod.review_mod.queue = _counting_queue
try:
    serving.resolve("t").cache.clear()
    store.replace_cluster_votes("voice", [{"cluster_id": 9001, "extent_s": 100.0, "n_content": 1, "n_obs": 1}],
                                "2026-09-16 17:03:00", generation_run_id=_gen_t - 1)
    _stale = client.get("/api/t/admin/review?modality=voice&top=20", headers=ADMIN)
    check("review: a snapshot from the generation before is refused, and the reason says so",
          (_stale.status_code, "closed until vote_clusters" in str(_stale.json().get("detail")), _queue_runs["n"]),
          (409, True, 0))
    check("review/people and the Inspector refuse the same way",
          (client.get("/api/t/admin/review/people?modality=voice", headers=ADMIN).status_code,
           client.get("/api/t/admin/cluster/9001?modality=voice", headers=ADMIN).status_code), (409, 409))
    check("review/state: says stale, and why",
          client.get("/api/t/admin/review/state?modality=voice", headers=ADMIN).json()["fresh"], False)
    store.replace_cluster_votes("voice", [{"cluster_id": 9001, "extent_s": 100.0, "n_content": 1, "n_obs": 1}],
                                "2026-09-16 18:30:00", generation_run_id=_gen_t)
    _fresh = client.get("/api/t/admin/review?modality=voice&top=20", headers=ADMIN).json()
    check("review: the snapshot of the current generation is served, and says which it is",
          (_fresh["generation"], _fresh["snapshot"]["generation_run_id"], _queue_runs["n"]), (_gen_t, _gen_t, 1))
    _g_next = store.start_run("cluster"); store.finish_run(_g_next, "done")
    check("review: a re-clustering that finished closes the queue at once",
          client.get("/api/t/admin/review?modality=voice&top=20", headers=ADMIN).status_code, 409)
    # Between the re-clustering and the vote the warmer computes a page from the OLD
    # snapshot: the key must follow the snapshot it was computed from, so this key is
    # NOT the one served.
    _k_between = management_mod.review_key(store, "voice", str(management_mod.QUEUE_CEILING))
    _c = serving.resolve("t")
    _c.cache[_k_between] = (time.monotonic(), _counting_queue(store, cfg, top=management_mod.QUEUE_CEILING))
    store.replace_cluster_votes("voice", [{"cluster_id": 9001, "extent_s": 100.0, "n_content": 1, "n_obs": 1}],
                                "2026-09-16 18:45:00", generation_run_id=_g_next)
    _k_after = management_mod.review_key(store, "voice", str(management_mod.QUEUE_CEILING))
    _next = client.get("/api/t/admin/review?modality=voice&top=20", headers=ADMIN).json()
    check("review: the new generation is a new cache key -- recomputed, not the old page under a new stamp",
          (_next["generation"], _queue_runs["n"]), (_g_next, 3))
    check("review: a page the warmer computed from the old snapshot is filed under THAT snapshot, and never served once it is replaced",
          (_k_between != _k_after, _k_after.endswith(f"g{_g_next}"), _k_between.endswith(f"g{_gen_t}")),
          (True, True, True))
finally:
    review_mod.queue = _real_queue
    management_mod.review_mod.queue = _real_queue
    store.replace_cluster_votes("voice", [], "2026-09-16 18:45:00")  # live reads again
    serving.resolve("t").cache.clear()

# One content's review page is NOT cached: an operator's verdict must appear on the
# page they gave it on.
check("review: an unknown work is 404, not an empty page",
      client.get("/api/t/admin/review/work/nope", headers=ADMIN).status_code,
      404)
check("review: a work's review page needs the admin token",
      client.get("/api/t/admin/review/work/nope").status_code, 401)

_work_calls = {"n": 0}
_real_for_content = review_mod.for_content


def _counting_for_content(store, cfg, content_id, modality="voice", clips=2):
    _work_calls["n"] += 1
    return _real_for_content(store, cfg, content_id, modality=modality,
                             clips=clips)


management_mod.review_mod.for_content = _counting_for_content
try:
    _w1 = client.get("/api/t/admin/review/work/vid01?modality=voice",
                     headers=ADMIN)
    _w2 = client.get("/api/t/admin/review/work/vid01?modality=voice",
                     headers=ADMIN)
    check("review: a work's page answers 200 and names the work",
          (_w1.status_code, _w1.json()["external_id"]), (200, "vid01"))
    # TWO calls for two requests: one would mean it was cached.
    check("review: a work's page is computed per request, not cached",
          _work_calls["n"], 2)
    _body = _w1.json()
    # Nothing is clustered in this fixture's content, so the ratio would prove nothing
    # (it is pinned at the store level). What a route can be held to is that an empty
    # content is an empty PAGE, not an error.
    check("review: a work with nothing clustered is an empty page, not an error",
          ({k: _body.get(k) for k in
            ("clusters", "spoken_s", "named_s", "coverage")},
           _body["title"]),
          ({"clusters": [], "spoken_s": 0, "named_s": 0, "coverage": 0.0},
           "Ep one"))
finally:
    management_mod.review_mod.for_content = _real_for_content

# The VALUE alone cannot tell the cheap path from the expensive one, so this
# asserts the aggregate is never touched. The ROUTE's store: `resolve` opens its
# own handle, so patching this module's watches nothing.
_route_store = serving.resolve("t").store
_agg_calls = {"n": 0}
_real_agg = _route_store.entity_gallery_stats


def _counting_agg(modality="voice"):
    _agg_calls["n"] += 1
    return _real_agg(modality)


_route_store.entity_gallery_stats = _counting_agg
try:
    _states = client.get("/api/t/admin/gallery", headers=ADMIN).json()["states"]
finally:
    _route_store.entity_gallery_stats = _real_agg
check("gallery: the states are read off the entity rows, not aggregated",
      (_states, _agg_calls["n"]), ({"Elias": "auto"}, 0))

# The work page groups by CONTENT, as `bundle()` dispatches.
from src import fleet as fleet_mod  # noqa: E402

fleet_mod.seen = fleet_mod.Fleet()          # a clean fleet for these checks
# ...and a clean SHARED one: the registry lives in the store, and a claim earlier
# in this file left a real row.
_fleet_store = serving.resolve("t").store
_fleet_store.conn.execute("DELETE FROM engine_seen")
_fleet_store.conn.commit()
_w = client.get("/api/t/admin/work", headers=ADMIN).json()
check("work: it answers per content as well as per step",
      ("by_content" in _w, "stages" in _w), (True, True))
# The VALUE, not the key, and the row count first: `all(...)` over an empty list is
# vacuously true.
check("work: there is outstanding work to group",
      len(_w["by_content"]) > 0, True)
check("work: and every content row carries its NAME, not just an id",
      (sum(1 for r in _w["by_content"] if r["external_id"]),
       len(_w["by_content"])),
      (len(_w["by_content"]), len(_w["by_content"])))
check("work: each step says why it is pending",
      all(st.get("reason") for r in _w["by_content"] for st in r["steps"]),
      True)

# Nobody has asked is not nobody can: with no engine seen, `runnable` is unknown
# and `blocked` empty.
check("work: with no engine seen, runnable is unknown rather than false",
      sorted({str(st["runnable"]) for r in _w["by_content"]
              for st in r["steps"] if st["kind"] == "engine"}) or ["(none)"],
      ["None"])
check("work: and nothing is called blocked on a guess", _w["blocked"], [])
check("work: nor is any engine claimed to be connected", _w["engines"], [])

# Once an engine HAS advertised, work it cannot do is a wall. The route caches for
# 5s, so the cache is dropped rather than slept through.
fleet_mod.fleet.advertised(_fleet_store, "probe", ["transcription"])
serving.resolve("t").cache.pop("admin_work", None)
_w2 = client.get("/api/t/admin/work", headers=ADMIN).json()
check("work: a connected engine makes its own capability runnable",
      sorted({str(st["runnable"]) for r in _w2["by_content"]
              for st in r["steps"]
              if st.get("capability") == "transcription"}) or ["(none)"],
      ["True"])
_blocked_caps = {b["capability"] for b in _w2["blocked"]}
check("work: and everything else is named as blocked",
      ("transcription" in _blocked_caps, len(_blocked_caps) > 0),
      (False, True))
check("work: the fleet is reported, so a zero can say why",
      [e["engine"] for e in _w2["engines"]], ["probe"])

# Escalation moves ONE content to the front: staleness-driven work has no request
# to raise.
_target = _w2["by_content"][0]["content_id"] if _w2["by_content"] else None
if _target is not None:
    workers_mod.redo_queue._by_workspace.clear() \
        if hasattr(workers_mod.redo_queue, "_by_workspace") else None
    _esc = client.post("/api/t/admin/escalate", headers=ADMIN,
                       json={"content_id": _target})
    check("escalate: it reports what it moved",
          (_esc.status_code, _esc.json()["content_id"],
           _esc.json()["escalated"] > 0),
          (200, _target, True))
    # Through `redo_queue`, which every worker pops BEFORE the backoff.
    check("escalate: and the units are in the redo queue",
          workers_mod.redo_queue.pop("t", {_esc.json()["stages"][0]}) is not None,
          True)
check("escalate: a content with no outstanding work is a 404, not a no-op",
      client.post("/api/t/admin/escalate", headers=ADMIN,
                  json={"content_id": 987654}).status_code, 404)
check("escalate: and it needs the admin token",
      client.post("/api/t/admin/escalate",
                  json={"content_id": 1}).status_code, 401)


# The warmer keeps its own clock: a verdict DROPS the review key, and re-warming on
# every verdict would recompute all session.
_warmed = {"n": 0}


class _CountingWarmer(workers_mod.RollupWarmer):
    def _plan(self, workspace):
        def fn():
            _warmed["n"] += 1
            return _warmed["n"]
        return [("probe-warm", fn, 300.0)]


_w = _CountingWarmer(cfg, lambda: [_ws], log=lambda m: None, poll_s=0.01)
_w.pass_once(_ws)
_first = _warmed["n"]
_w.pass_once(_ws)  # again, well inside the interval
_ws.cache.pop("probe-warm", None)  # ...even with the cache invalidated
_w.pass_once(_ws)
check("warmer: a key is warmed once per its own interval, cache or no cache",
      (_first, _warmed["n"]), (1, 1))
check("warmer: warming never reports busy, or the loop would never sleep",
      _w.pass_once(_ws), False)
_ws.cache.pop("probe-warm", None)

import io as _io  # noqa: E402

from src import service as service_mod  # noqa: E402

_audit_app = FastAPI()
_audit_app.include_router(public_mod.router)
_audit_app.middleware("http")(service_mod.audit)
_audit = TestClient(_audit_app)

_cap = _io.StringIO()
_real_emit, _lines = logs.emit, []


def _capture(msg, level="info", stream=None, **fields):
    # The id reaches a line through the ContextVar, so the capture reads it the same
    # way `logs.line` does.
    _lines.append({"msg": msg, "level": level,
                   "request_id": fields.pop("request_id", None)
                   or logs.request_id.get(), **fields})


logs.emit = _capture
try:
    _r = _audit.get("/api/t/content?limit=1",
                    headers={"Referer": "https://promythium.com/x",
                             "User-Agent": "curl/8", "X-Forwarded-For": "9.9.9.9, 10.0.0.1"})
    _mine = _audit.get("/api/t/content?limit=1",
                       headers={"X-Request-Id": "given-123"})
    _bad = _audit.get("/api/t/nope/content")
finally:
    logs.emit = _real_emit

_acc = [ln for ln in _lines if ln.get("component") == "access"]
check("audit: one line per request, with who and what",
      [(a["method"], a["path"], a["status"], a["ip"], a["referrer"], a["agent"])
       for a in _acc[:1]],
      [("GET", "/api/t/content", 200, "9.9.9.9",
        "https://promythium.com/x", "curl/8")])
check("audit: the query is its own field, so it can be dropped alone",
      _acc[0]["query"], "limit=1")
check("audit: an id is minted and returned, so a client can quote it",
      (len(_r.headers.get("X-Request-Id", "")), _acc[0]["request_id"] ==
       _r.headers.get("X-Request-Id")), (16, True))
check("audit: a sane id from the caller is kept, not replaced",
      _mine.headers.get("X-Request-Id"), "given-123")
# A header crosses a trust boundary: unbounded, it is a log-injection vector.
_ugly = _audit.get("/api/t/content?limit=1",
                   headers={"X-Request-Id": "no spaces or tabs" + "x" * 200})
check("audit: an unusable id is replaced rather than logged",
      len(_ugly.headers.get("X-Request-Id", "")), 16)
check("audit: a failed request is not logged as though it were fine",
      [a["level"] for a in _acc if a["status"] == 404], ["notice"])
check("audit: a good request is an audit line at debug, not news at info (#763)",
      [a["level"] for a in _acc if a["status"] == 200][:1], ["debug"])

# A passing probe is not an event, but a FAILING one is the line worth keeping, so
# the filter is on the way out, not the way in.
_probe_app = FastAPI()


@_probe_app.get("/healthz")
def _ok():
    return {"ok": True}


@_probe_app.get("/metrics")
def _boom():
    raise HTTPException(status_code=503, detail="scrape broke")


_probe_app.middleware("http")(service_mod.audit)
_probes = TestClient(_probe_app, raise_server_exceptions=False)
_lines.clear()
logs.emit = _capture
try:
    _probes.get("/healthz")
    _probes.get("/metrics")
finally:
    logs.emit = _real_emit
check("audit: a healthy probe is not a log line",
      [ln["path"] for ln in _lines if ln.get("component") == "access"],
      ["/metrics"])
check("audit: ...but a failing one is, at a level that says so",
      [(ln["status"], ln["level"]) for ln in _lines
       if ln.get("component") == "access"], [(503, "warning")])

# callers reaching for `warning` through getattr must not silently get `log`
_lg = logs.logger(component="probe")
check("logs: a logger has the level between fine and failed",
      (hasattr(_lg, "warning"), hasattr(_lg, "error")), (True, True))
check("logs: a bound line carries the id of the request that caused it",
      json.loads(logs.line("x", request_id="rid-9"))["request_id"], "rid-9")

# The user agent names the build, so a call can be traced to what made it.
from promythium_engine import client as _eclient  # noqa: E402
check("engine: the client says which build it is, not 1.0 forever",
      _eclient.USER_AGENT.startswith("promythium-engine-client/")
      and not _eclient.USER_AGENT.endswith("/1.0"), True)

# A recorded key is a receipt; an absent one is not a guess: track 7 has a key and
# redirects, track 3 has none and must 404.
import src.media as _media_mod  # noqa: E402

_old_url = _media_mod.url
_media_mod.url = lambda cfg, key: f"https://cdn.example/{key}" if key else None
try:
    _hit = client.get("/api/t/crop/vid01/7", follow_redirects=False)
    _miss = client.get("/api/t/crop/vid01/3", follow_redirects=False)
finally:
    _media_mod.url = _old_url
check("crop: the recorded key is where the browser is sent",
      (_hit.status_code, _hit.headers.get("location")),
      (302, "https://cdn.example/crops/t/vid01/00007.jpg"))
check("crop: no recorded key is a 404, not a guessed redirect",
      (_miss.status_code, _miss.headers.get("location")), (404, None))

# /sections looks a name UP: `words` is the default, over the keyword projection of
# the readings, and the cue inside the span is the first line carrying the words.
_sec_run = store.start_run("sections", cid)
store.replace_divisions(cid, [
    {"idx": 0, "locator_type": "seconds", "start_pos": 0.0, "end_pos": 60.0,
     "title": "The bit", "origin": "source", "inputs": "fixture"},
    {"idx": 1, "locator_type": "seconds", "start_pos": 60.0, "end_pos": 120.0,
     "title": None, "origin": "derived", "inputs": "fixture"},
], run_id=_sec_run)
_ch_run = store.start_run("chapters", cid)
store.replace_chapters(cid, [
    {"idx": 0, "start_pos": 0.0, "end_pos": 60.0, "title": "The bit"},
    {"idx": 1, "start_pos": 60.0, "end_pos": 3600.0, "title": "Poker talk"},
], _ch_run)
store.finish_run(_ch_run, "done")
store.finish_run(_sec_run, "done")
# The readings are rows of their own, on the spans.
_rd_run = store.start_run("readings", cid)
store.add_readings(cid, [
    {"locator_type": "seconds", "start_pos": 0.0, "end_pos": 60.0,
     "reading": "AB explains that the Kiwi Cabana clip channel was flagged.",
     "basis": None, "model": "m", "material": None},
    {"locator_type": "seconds", "start_pos": 60.0, "end_pos": 120.0,
     "reading": "Elias recounts a poker night in Vegas where Kiwi Cabana came up.",
     "basis": None, "model": "m", "material": None},
], _rd_run)
store.finish_run(_rd_run, "done")
_seg_run2 = store.start_run("attribute", cid)
_segs2 = store.replace_segments(cid, [
    Segment(id=None, content_id=cid, locator_type="seconds", start_pos=0.0,
            end_pos=2.0, text="we open the show", produced_by_run_id=_seg_run2),
    Segment(id=None, content_id=cid, locator_type="seconds", start_pos=10.0,
            end_pos=13.0, text="the Kiwi Cabana clip channel was flagged down",
            produced_by_run_id=_seg_run2),
    Segment(id=None, content_id=cid, locator_type="seconds", start_pos=70.0,
            end_pos=72.0, text="poker in Vegas", produced_by_run_id=_seg_run2),
], run_id=_seg_run2)
store.finish_run(_seg_run2, "done")
# the fixture episode has no date, and `None == None` would let a dropped column
# pass, so give it one and ask for that
store.upsert_content(Content(
    id=None, type="episode", external_id="vid01", title="Ep one",
    published_at="2026-04-17", extent=3600.0, extent_unit="seconds",
    uri="u://one", media_path=str(media)))
check("sections fixture: the episode now carries a date",
      store.get_content(cid).published_at, "2026-04-17")
serving.resolve("t").cache.clear()
# read but never indexed: the endpoint must say the word index is behind rather
# than answer "the archive lacks these words"
_before = client.get("/api/t/sections?q=kiwi+cabana").json()
check("sections: a read content the word index has not seen is reported",
      (_before["count"], _before.get("indexing")), (0, 1))
_ix_run = store.start_run("index_readings", cid)
stages_base.REGISTRY["index_readings"](stages_base.StageContext(
    store=store, cfg=cfg, content=store.get_content(cid), run_id=_ix_run,
    log=lambda m: None,
    extra={"readings_index": serving.resolve("t").readings_search}))
store.finish_run(_ix_run, "done")
# Two stretches from ONE content, counted on the store the endpoint uses
# (`serving.resolve("t").store`), which is not this file's `store`.
_ws_store = serving.resolve("t").store
_spans_calls = []
_real_spans = _ws_store.entity_spans
_ws_store.entity_spans = lambda *a, **k: (_spans_calls.append(a), _real_spans(*a, **k))[1]
_r = client.get("/api/t/sections?q=kiwi+cabana")
_ws_store.entity_spans = _real_spans
_j = _r.json()
# Find inside ONE content, without scanning the archive.
_fi = client.get("/api/t/content/vid01/find?q=kiwi+cabana")
_fij = _fi.json() if _fi.status_code == 200 else {}
check("content find: the line that says it, with a position, a ref and a way to play it",
      (_fi.status_code, _fij.get("count"),
       bool((_fij.get("hits") or [{}])[0].get("at")),
       bool(((_fij.get("hits") or [{}])[0].get("action") or {}).get("href")),
       bool((_fij.get("hits") or [{}])[0].get("ref"))),
      (200, 1, True, True, True))
# two lines say "the", at 0s and at 10s: the order is the episode's
_fi2 = client.get("/api/t/content/vid01/find?q=the").json()
check("content find: several hits come back in time order",
      (_fi2["count"], [h["t"] for h in _fi2["hits"]]), (2, [0.0, 10.0]))
check("content find: a word nobody said in it is an empty answer, not a 404",
      (lambda r: (r.status_code, r.json()["count"], r.json()["hits"]))(
          client.get("/api/t/content/vid01/find?q=zebra+crossing")), (200, 0, []))
check("content find: it is scoped to the content, and an unknown one is 404",
      client.get("/api/t/content/nope/find?q=kiwi").status_code, 404)
check("content find: a one-character query is refused, not scanned",
      client.get("/api/t/content/vid01/find?q=a").status_code, 422)

check("sections: words is the default, and the name is found in both stretches",
      (_r.status_code, _j["mode"], _j["count"], "indexing" in _j),
      (200, "words", 2, False))
# Zero: a word hit answers who-was-there from its indexed document.
check("sections (words): the content is not read for who was there",
      len(_spans_calls), 0)
_hit = next(h for h in _j["results"] if h["section_title"] == "The bit")
_hit2 = next(h for h in _j["results"] if h["section_title"] is None)
check("sections: a stretch says which chapter its cue falls in, like a moment",
      (_hit["chapter"], _hit2["chapter"]), ("The bit", "Poker talk"))
check("sections: a stretch carries its episode's date, like a moment",
      _hit.get("date", "MISSING"), "2026-04-17")
check("sections: the hit is the span, with what happened in it",
      (_hit["external_id"], _hit["section_title"], _hit["section_from"],
       _hit["section_until"], _hit["reading"].startswith("AB explains")),
      ("vid01", "The bit", "0:00", "1:00", True))
check("sections: the span is also given as numbers, like lines[].t on a moment",
      (_hit["section_start"], _hit["section_end"]), (0.0, 60.0))
check("sections: the cue is the line that carries the words, not the span's start",
      (_hit["at"], _hit["quote"]),
      ("0:10", "the Kiwi Cabana clip channel was flagged down"))
# The cue line gets a confirmed speaker for this check only, and loses it again
# after, so the presence checks further on see the fixture unchanged.
_cue_seg = next(s for s in store.iter_segments(cid) if s.text.startswith("the Kiwi Cabana"))
store.add_assertions([Assertion(id=None, entity_id=store.entity_id("Cue Speaker", "person"), role="speaker",
                                method="human", observation_id=_cue_seg.id, confidence=1.0,
                                needs_review=False, produced_by_run_id=_seg_run2)])
serving.resolve("t").cache.clear()
_qh = next(h for h in client.get("/api/t/sections?q=kiwi+cabana").json()["results"] if h["section_title"] == "The bit")
check("sections: the quoted line says who said it, and whether it is confirmed (#1371)",
      (_qh.get("quote_who"), _qh.get("quote_who_verified")), ("Cue Speaker", True))
for _aid in [r[0] for r in store.conn.execute(
        "SELECT a.id FROM assertion a JOIN entity e ON e.id=a.entity_id WHERE e.name='Cue Speaker'").fetchall()]:
    store.record_assertion_verdict(_aid, "rejected", reviewer="test", note="#1371 fixture")
serving.resolve("t").cache.clear()
check("sections: exact demands the order",
      client.get("/api/t/sections?q=cabana+kiwi&mode=exact").json()["count"], 0)

# section_activities end to end: a claim whose payload carries the readings and
# labels, a result through the dispatch surface, the host keeping only the labels
# whose quote is in the reading, the index, and the filter.
_tags_cfg = {"version": "v2", "instruction": "", "labels": [
    {"name": "serious", "definition": "A sincere discussion of something heavy.", "offered": True},
    {"name": "argument", "definition": "A back-and-forth disagreement.", "offered": True},
    {"name": "story", "definition": "A narrated sequence of events.", "offered": False}]}
cfg.raw["section_activities"] = {**_tags_cfg, "labels": []}
client.post("/api/t/requests", headers=ADMIN,
            json={"capabilities": ["section_activities"], "content_ids": [cid]})
# OFF: no labels, so no engine is handed a unit
_tg_off = client.post("/api/dispatch/claim", headers=ENGINE, json={"capabilities": ["section_activities"]})
check("section_activities: with no labels configured nothing is handed out, and no run is written",
      (_tg_off.status_code, store.conn.execute(
          "SELECT COUNT(*) FROM run WHERE stage='section_activities'").fetchone()[0]), (204, 0))
cfg.raw["section_activities"] = _tags_cfg
_tg_job = client.post("/api/dispatch/claim", headers=ENGINE, json={"capabilities": ["section_activities"]})
_tg_unit = (_tg_job.json()["units"][0] if _tg_job.status_code == 200 else {})
_tg_in = _tg_unit.get("input") or {}
_tg_reads = {r["reading"]: r["id"] for r in store.readings_for(cid)}
_tg_flag = _tg_reads["AB explains that the Kiwi Cabana clip channel was flagged."]
_tg_poker = _tg_reads["Elias recounts a poker night in Vegas where Kiwi Cabana came up."]
check("section_activities: switched on, the unit carries every reading, the labels and the version",
      (_tg_unit.get("capability"), sorted(i["ref"] for i in _tg_in.get("items") or []),
       [lab["name"] for lab in _tg_in.get("labels") or []], _tg_in.get("version")),
      ("section_activities", sorted([str(_tg_flag), str(_tg_poker)]), ["serious", "argument", "story"], "v2"))
_time.sleep(1.1)  # after the readings index, by the second
_tg_res = client.post(f"/api/dispatch/t/jobs/{_tg_unit.get('run_id')}/result", headers=ENGINE, json={
    "capability": "section_activities", "result": {
        "items": [
            {"idx": 0, "ref": str(_tg_flag), "activities": [
                {"activity": "serious", "evidence": "the Kiwi Cabana clip channel was flagged"},
                {"activity": "story", "evidence": "AB explains"}]},
            {"idx": 1, "ref": str(_tg_poker), "activities": [
                {"activity": "argument", "evidence": "A poker night in Vegas."},
                {"activity": "serious", "evidence": "a heated fight about money"}]}],
        "model": "m", "elapsed_s": 0.1, "failed": [], "version": "v2"}})
check("section_activities: the result lands through the dispatch surface and closes the run",
      (_tg_res.status_code, _tg_res.json().get("status")), (200, "done"))
check("section_activities: a label is kept only with its quote in the reading, stamped with the version",
      sorted((t["reading_id"], t["activity"], t["version"]) for t in store.section_activities_for(cid)),
      sorted([(_tg_flag, "serious", "v2"), (_tg_flag, "story", "v2"),
              (_tg_poker, "argument", "v2")]))
check("section_activities: labels landing make the readings index stale for that content",
      ("index_readings", cid) in {(w.stage, w.content_id) for w in Scheduler(store).host_ready()},
      True)
_ix_run2 = store.start_run("index_readings", cid)
stages_base.REGISTRY["index_readings"](stages_base.StageContext(
    store=store, cfg=cfg, content=store.get_content(cid), run_id=_ix_run2,
    log=lambda m: None,
    extra={"readings_index": serving.resolve("t").readings_search}))
store.finish_run(_ix_run2, "done")
serving.resolve("t").cache.clear()
_tg_s = client.get("/api/t/sections?q=kiwi+cabana&activity=serious").json()
check("section_activities: /sections?activity=serious returns only the stretch labelled serious",
      [(h["section_title"], h["activities"]) for h in _tg_s["results"]], [("The bit", ["serious"])])
check("section_activities: the filter holds in exact mode too",
      client.get("/api/t/sections?q=kiwi+cabana&mode=exact&activity=argument").json()["count"], 1)
check("section_activities: two labels asked for are either of them",
      client.get("/api/t/sections?q=kiwi+cabana&activity=serious&activity=argument").json()["count"], 2)
check("section_activities: without a label the same query still finds both",
      client.get("/api/t/sections?q=kiwi+cabana").json()["count"], 2)
_tg_story = client.get("/api/t/sections?q=kiwi+cabana&activity=story")
check("section_activities: a label that is stored but not offered is refused, naming what is",
      (_tg_story.status_code, "serious, argument" in _tg_story.text), (422, True))
check("section_activities: so is a label nobody configured",
      client.get("/api/t/sections?q=kiwi+cabana&activity=prank").status_code, 422)
# SIMILAR knows nothing about labels, so the filter applies to what the vectors
# return. The ranking is stood in for; everything after it is real.
from src import public as _tg_public  # noqa: E402
_tg_vrows = [{**r, "score": 0.5, "_query": None}
             for r in store.readings_by_id([_tg_flag, _tg_poker])]
_tg_real = (_tg_public.semantic.search_readings, _tg_public.semantic.locate_in_section)
_tg_public.semantic.search_readings = lambda *a, **k: list(_tg_vrows)
_tg_public.semantic.locate_in_section = lambda *a, **k: None
_tg_had_engine = "engine" in serving.state
serving.state.setdefault("engine", None)
try:
    _tg_sim = client.get("/api/t/sections?q=whatever&mode=similar&activity=argument").json()
    _tg_sim_all = client.get("/api/t/sections?q=whatever&mode=similar").json()
finally:
    _tg_public.semantic.search_readings, _tg_public.semantic.locate_in_section = _tg_real
    if not _tg_had_engine:
        serving.state.pop("engine", None)
check("section_activities (similar): the label filters what the vectors returned",
      ([h["reading"][:5] for h in _tg_sim["results"]], _tg_sim_all["count"]), (["Elias"], 2))
# ...and the episode outline carries the same labels, by the same rule
_tg_outline = client.get(f"/api/t/content/{store.get_content(cid).external_id}/sections").json()["sections"]
# ...and the episode's detail carries them as spans: only labelled stretches, only
# offered labels
_tg_detail = client.get(f"/api/t/content/{store.get_content(cid).external_id}").json()
_tg_spans = {(round(r["start_pos"]), round(r["end_pos"])): r["reading"][:5] for r in store.readings_for(cid)}
check("section_activities: the content detail lists each labelled stretch as a span with its offered labels",
      sorted((_tg_spans.get((round(a["start"]), round(a["end"]))), a["activities"]) for a in _tg_detail.get("activities") or []),
      [("AB ex", ["serious"]), ("Elias", ["argument"])])
check("section_activities: the episode outline carries each stretch's offered labels, never a stored-but-unoffered one",
      sorted((x["reading"][:5], x.get("activities")) for x in _tg_outline if x.get("reading")),
      [("AB ex", ["serious"]), ("Elias", ["argument"])])
cfg.raw.pop("section_activities", None)

# An account stop holds ALL paid work. Through the real surface: the engine's
# failure with the words a run really carried, the hold, the refused claim, and
# the release.
_A402 = ("persist failed: labelled none of 12 reading(s): RuntimeError: analyzer endpoint "
         "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.8-flash:generateContent "
         'answered 402: {"error": {"code": 402, "message": "Your prepayment c')
_A429 = _A402.replace("402", "429")
cfg.raw["section_activities"] = {**_tags_cfg, "version": "v3"}


def _hold_claim():
    """A section_activities unit for `cid`, forced by a redo; its run id or None."""
    client.post("/api/t/admin/redo", headers=ADMIN,
                json={"stage": "section_activities", "content_ids": [cid]})
    got = client.post("/api/dispatch/claim", headers=ENGINE,
                      json={"capabilities": ["section_activities", "readings", "analysis"]})
    return got.json()["units"][0]["run_id"] if got.status_code == 200 else None


def _holds():
    return store.workspace_metadata().get("holds") or {}


def _held_rid(rid):
    return (store.conn.execute("SELECT error FROM run WHERE id=?", (rid,)).fetchone()[0] or "")


_ha_rid = _hold_claim()
_ha_fail = client.post(f"/api/dispatch/t/jobs/{_ha_rid}/fail", headers=ENGINE,
                       json={"error": "RuntimeError: analyzer endpoint https://x answered 503: busy"})
check("account stop: an ordinary failure of a paid unit holds nothing",
      (_ha_fail.status_code, sorted(_holds()), _held_rid(_ha_rid).startswith("paid work held")),
      (200, [], False))
for _code, _words in ((402, _A402), (429, _A429)):
    _hb_rid = _hold_claim()
    _hb_fail = client.post(f"/api/dispatch/t/jobs/{_hb_rid}/fail", headers=ENGINE,
                           json={"error": _words})
    check(f"account stop: an engine failure answering {_code} holds every paid stage, saying why",
          (_hb_fail.status_code, {k: v.split(", ", 1)[-1] for k, v in _holds().items()}),
          (200, {k: f"the analyzer answered {_code}" for k in
                 ("analyze", "content_summaries", "moment_traits", "readings", "section_activities")}))
    check(f"account stop ({_code}): the run is closed as held, and no backoff counts it",
          (_held_rid(_hb_rid).startswith(f"paid work held: the analyzer answered {_code}: "),
           [(c, st, n) for c, st, n, _w in store.failed_runs() if st == "section_activities"]),
          (True, [(cid, "section_activities", 1)]))  # the 503 above, and only it
    check(f"account stop ({_code}): held paid work is not offered, even forced by a redo",
          _hold_claim(), None)
    _rel = client.post("/api/t/admin/release-paid", headers=ADMIN)
    check(f"account stop ({_code}): release-paid lifts every paid stage, and paid work is offered again",
          (_rel.status_code, _rel.json(), sorted(_holds())),
          (200, {"released": ["analyze", "content_summaries", "moment_traits", "readings", "section_activities"],
                 "holds": []}, []))
# the other door: a RESULT whose failed items carry the 402
_hc_rid = _hold_claim()
check("account stop: after a release the unit is handed out again", _hc_rid is not None, True)
_hc_res = client.post(f"/api/dispatch/t/jobs/{_hc_rid}/result", headers=ENGINE, json={
    "capability": "section_activities", "result": {
        "items": [], "model": "m", "elapsed_s": 0.1, "version": "v3",
        "failed": [[0, "RuntimeError: " + _A402.split("RuntimeError: ", 1)[1]],
                   [1, "not sent: RuntimeError: " + _A402.split("RuntimeError: ", 1)[1][:150]]]}})
check("account stop: a result whose items answered 402 holds paid work and closes the run as held",
      (_hc_res.status_code, sorted(_holds()),
       _held_rid(_hc_rid).startswith("paid work held: the analyzer answered 402: labelled none of 2")),
      (422, ["analyze", "content_summaries", "moment_traits", "readings", "section_activities"], True))
client.post("/api/t/admin/release-paid", headers=ADMIN)
cfg.raw.pop("section_activities", None)

# content_summaries end to end: off hands out nothing; on, the unit carries the
# readings, the host drops the point that does not quote its reading, the public
# read serves it under the public rules, and an account answer holds all paid work.
_rc_reads = sorted(store.readings_for(cid), key=lambda r: r["start_pos"])
client.post("/api/t/requests", headers=ADMIN,
            json={"capabilities": ["content_summaries"], "content_ids": [cid]})
cfg.raw["content_summaries"] = {"version": "", "instruction": "Summarise this episode.",
                             "min_points": 2, "max_points": 4, "min_kept": 2}
_rc_off = client.post("/api/dispatch/claim", headers=ENGINE, json={"capabilities": ["content_summaries"]})
check("content_summaries: with no version configured nothing is handed out, and no run is written",
      (_rc_off.status_code, store.conn.execute(
          "SELECT COUNT(*) FROM run WHERE stage='content_summaries'").fetchone()[0]), (204, 0))
cfg.raw["content_summaries"] = {**cfg.raw["content_summaries"], "version": "v1"}
_rc_job = client.post("/api/dispatch/claim", headers=ENGINE, json={"capabilities": ["content_summaries"]})
_rc_unit = (_rc_job.json()["units"][0] if _rc_job.status_code == 200 else {})
_rc_in = _rc_unit.get("input") or {}
check("content_summaries: switched on, the unit carries every reading in order, the instruction and the version",
      (_rc_unit.get("capability"), [i["ref"] for i in _rc_in.get("items") or []],
       (_rc_in.get("context") or {}).get("title"), _rc_in.get("instruction"), _rc_in.get("version")),
      ("content_summaries", [str(r["id"]) for r in _rc_reads], "Ep one", "Summarise this episode.", "v1"))
_rc_res = client.post(f"/api/dispatch/t/jobs/{_rc_unit.get('run_id')}/result", headers=ENGINE, json={
    "capability": "content_summaries", "result": {
        "line": "AB and Elias on Kiwi Cabana.", "model": "m", "elapsed_s": 0.1, "failed": [],
        "version": "v1", "points": [
            {"text": "The channel was flagged.", "evidence": "the Kiwi Cabana clip channel was flagged",
             "idx": 0, "ref": str(_rc_reads[0]["id"])},
            {"text": "A poker night.", "evidence": "a poker night in Vegas",
             "idx": 1, "ref": str(_rc_reads[1]["id"])},
            {"text": "Invented.", "evidence": "a fistfight in the studio",
             "idx": 1, "ref": str(_rc_reads[1]["id"])}]}})
_rc_have = store.content_summary_for(cid) or {}
check("content_summaries: the result lands through the dispatch surface and closes the run",
      (_rc_res.status_code, _rc_res.json().get("status")), (200, "done"))
check("content_summaries: the stored summary keeps only the points quoting their reading, each at a second",
      (_rc_have.get("line"), _rc_have.get("version"),
       [(p["reading_id"], p["t"]) for p in _rc_have.get("points") or []]),
      ("AB and Elias on Kiwi Cabana.", "v1",
       [(_rc_reads[0]["id"], float(_rc_reads[0]["start_pos"])),
        (_rc_reads[1]["id"], float(_rc_reads[1]["start_pos"]))]))
serving.resolve("t").cache.clear()
_rc_pub = client.get("/api/t/content/vid01/summary")
check("content_summaries: GET /content/{id}/summary serves the line and each point with its second and moment ref",
      (_rc_pub.status_code, _rc_pub.json()),
      (200, {"external_id": "vid01", "version": "v1", "line": "AB and Elias on Kiwi Cabana.",
             "points": [{"text": "The channel was flagged.", "t": float(_rc_reads[0]["start_pos"]),
                         "ref": f"vid01@{float(_rc_reads[0]['start_pos']):.2f}"},
                        {"text": "A poker night.", "t": float(_rc_reads[1]["start_pos"]),
                         "ref": f"vid01@{float(_rc_reads[1]['start_pos']):.2f}"}]}))
_rc_none = client.get("/api/t/content/vid02/summary")
check("content_summaries: a content with no summary is a 404 that says so, and an unknown one is a 404",
      (_rc_none.status_code, "no summary" in _rc_none.text,
       client.get("/api/t/content/no-such-id/summary").status_code), (404, True, 404))
store.set_entitlement(cid, "members")
serving.resolve("t").cache.clear()
_rc_mem = client.get("/api/t/content/vid01/summary")
check("content_summaries: a members-only content has no summary on the public surface, in the missing id's words",
      (_rc_mem.status_code, "no such content" in _rc_mem.text,
       client.get("/api/t/content/vid01/summary", headers=ADMIN).status_code), (404, True, 200))
store.set_entitlement(cid, None)
serving.resolve("t").cache.clear()
# bought at this version: a claim finds nothing to hand over
check("content_summaries: once bought at this version nothing more is handed out",
      client.post("/api/dispatch/claim", headers=ENGINE,
                  json={"capabilities": ["content_summaries"]}).status_code, 204)

# An account answer on THIS capability holds every paid stage, through both doors
cfg.raw["content_summaries"] = {**cfg.raw["content_summaries"], "version": "v2"}


def _rc_hold_claim():
    client.post("/api/t/admin/redo", headers=ADMIN,
                json={"stage": "content_summaries", "content_ids": [cid]})
    got = client.post("/api/dispatch/claim", headers=ENGINE, json={"capabilities": ["content_summaries"]})
    return got.json()["units"][0]["run_id"] if got.status_code == 200 else None


_rc_hrid = _rc_hold_claim()
_rc_hfail = client.post(f"/api/dispatch/t/jobs/{_rc_hrid}/fail", headers=ENGINE,
                        json={"error": "RuntimeError: " + _A402.split("RuntimeError: ", 1)[1]})
check("content_summaries: an engine failure answering 402 holds every paid stage, and closes the run as held",
      (_rc_hfail.status_code, sorted(_holds()), _held_rid(_rc_hrid).startswith("paid work held: the analyzer answered 402")),
      (200, ["analyze", "content_summaries", "moment_traits", "readings", "section_activities"], True))
check("content_summaries: held, it is not offered, even forced by a redo", _rc_hold_claim(), None)
client.post("/api/t/admin/release-paid", headers=ADMIN)
_rc_hrid2 = _rc_hold_claim()
_rc_hres = client.post(f"/api/dispatch/t/jobs/{_rc_hrid2}/result", headers=ENGINE, json={
    "capability": "content_summaries", "result": {
        "line": "", "points": [], "model": "m", "elapsed_s": 0.1, "version": "v2",
        "failed": ["RuntimeError: " + _A429.split("RuntimeError: ", 1)[1]]}})
check("content_summaries: a result whose call answered 429 holds paid work too, and keeps the summary it had",
      (_rc_hres.status_code, sorted(_holds()), _held_rid(_rc_hrid2).startswith("paid work held: the analyzer answered 429"),
       (store.content_summary_for(cid) or {}).get("version")),
      (422, ["analyze", "content_summaries", "moment_traits", "readings", "section_activities"], True, "v1"))
client.post("/api/t/admin/release-paid", headers=ADMIN)
cfg.raw.pop("content_summaries", None)
# the summary row goes, so the fixture is what later checks counted before this
store.conn.execute("DELETE FROM observation WHERE evidence_type='content_summary'")
store.conn.commit()

# /search in EXACT mode, answered by the store, not the index: this checks the two
# agree about the route's shape.
_ex = client.get("/api/t/search?q=Kiwi+Cabana+clip+channel&mode=exact").json()
check("search: exact returns the line that says it, in order",
      (_ex["count"], "kiwi cabana clip channel" in str(_ex).lower()),
      (1, True))
check("search: exact demands the order, so a shuffled phrase finds nothing",
      client.get("/api/t/search?q=channel+clip+Cabana+Kiwi&mode=exact").json()["count"], 0)
check("search: exact is a substring, not a bag of words",
      client.get("/api/t/search?q=Kiwi+flagged&mode=exact").json()["count"], 0)

# The speech word index is built here so "Kiwi Cabana" is findable by the word and
# the fusion has two rankers to agree.
_find_irun = store.start_run("index", cid)
stages_base.REGISTRY["index"](stages_base.StageContext(
    store=store, cfg=cfg, content=store.get_content(cid), run_id=_find_irun,
    log=lambda m: None, extra={"search_index": serving.resolve("t").search}))
store.finish_run(_find_irun, "done")
serving.resolve("t").cache.clear()
_f = client.get("/api/t/find?q=kiwi+cabana&mode=words").json()
check("find: answers in episode groups with facets, sources and a count",
      (sorted(k for k in _f if k in ("query", "mode", "count", "episodes", "groups", "facets", "sources")),
       _f["count"] >= 1, _f["episodes"] >= 1),
      (["count", "episodes", "facets", "groups", "mode", "query", "sources"], True, True))
_g1 = _f["groups"][0]
check("find: the stretch that says it and the line that says it land in ONE episode group",
      (_g1["external_id"], len(_g1["hits"]) >= 1, len(_g1["lines"]) >= 1,
       any("kiwi cabana" in (h.get("reading") or "").lower() for h in _g1["hits"]),
       any("kiwi cabana" in (l.get("text") or "").lower() for l in _g1["lines"])),
      ("vid01", True, True, True, True))
check("find: a fused hit says which rankers found it and carries a weight",
      all(h.get("found_by") and h.get("weight") for h in _g1["hits"] + _g1["lines"]), True)
check("find: members are in episode order inside the group",
      [l["t"] for l in _g1["lines"]] == sorted(l["t"] for l in _g1["lines"]), True)
check("find: exact demands the order, like every other surface",
      client.get("/api/t/find?q=cabana+kiwi&mode=exact").json()["count"], 0)
_fa = client.get("/api/t/find?q=kiwi+cabana&mode=auto")
check("find: auto with no vectors still answers by the word and names what it could not run",
      (_fa.status_code, _fa.json()["count"] >= 1,
       sorted(_fa.json().get("degraded") or []) in ([], ["happened:similar", "speech:similar"])),
      (200, True, True))
_th = client.get("/api/t/thread?q=kiwi+cabana").json()
check("thread: counts the lines, fills the months, and links the first mention",
      (_th["mentions"] >= 1, len(_th["months"]) >= 1, _th["first"]["external_id"],
       bool(_th["first"].get("ref")), bool((_th["first"].get("action") or {}).get("href"))),
      (True, True, "vid01", True, True))
check("thread: the biggest month explains itself with its episodes and playable moments",
      (_th["peaks"][0]["episodes"][0]["external_id"],
       all(m.get("ref") for m in _th["peaks"][0]["episodes"][0]["moments"])), ("vid01", True))
check("thread: a phrase nobody said is an empty thread, not an error",
      (client.get("/api/t/thread?q=zebra+crossing").status_code,
       client.get("/api/t/thread?q=zebra+crossing").json()["mentions"]), (200, 0))
# A source given no instruction asks for the whole free set.
_src_free = client.post("/api/t/admin/content", headers=ADMIN,
                        json={"uri": "https://www.youtube.com/@free/streams"}).json()
_src_none = client.post("/api/t/admin/content", headers=ADMIN,
                        json={"uri": "https://www.youtube.com/@none/streams", "capabilities": []}).json()
check("sources: omitted capabilities ask for every free capability the type can carry; [] asks for nothing",
      (sorted(_src_free["capabilities"] or []) == sorted(c for c in scheduler_mod.free_capabilities() if scheduler_mod.viable(c, "episode")),
       "readings" in (_src_free["capabilities"] or []), _src_none["capabilities"]),
      (True, False, None))
_src_one = client.post("/api/t/admin/content", headers=ADMIN,
                       json={"uri": "https://youtu.be/abcDEF12345", "capabilities": []}).json()
check("sources: one media's link says the id it will have, a channel's says none, and neither is an episode",
      (_src_one["external_id"], _src_one["type"], _src_free["external_id"], _src_free["type"]),
      ("abcDEF12345", "video", None, "video"))
check("sources: a caller that means one media is refused a link to many, and nothing is recorded",
      (client.post("/api/t/admin/content", headers=ADMIN,
                   json={"uri": "https://www.youtube.com/@many/videos", "kind": "work"}).status_code,
       any(r["uri"].endswith("@many/videos") for r in client.get("/api/t/admin/sources", headers=ADMIN).json()["sources"])),
      (422, False))
_srows = {r["uri"]: r for r in client.get("/api/t/admin/sources", headers=ADMIN).json()["sources"]}
check("sources: the listing carries what each source does not ask for",
      (_srows["https://www.youtube.com/@free/streams"]["not_asked"],
       "keyframes" in _srows["https://www.youtube.com/@none/streams"]["not_asked"]), ([], True))

# the Kiwi line, settled as Elias's: later checks read a line he SAID
store.add_assertions([Assertion(
    id=None, observation_id=_segs2[1], entity_id=_eid, role="speaker",
    method="voiceprint", confidence=0.95, needs_review=0, produced_by_run_id=_seg_run2)])
serving.resolve("t").cache.clear()

check("thread: a fragment inside a spoken word is not a mention",
      (client.get("/api/t/thread?q=asino").json()["mentions"],
       client.get("/api/t/thread?q=kin").json()["mentions"]), (0, 0))
check("thread: the whole word, in any case, is a mention",
      client.get("/api/t/thread?q=CABANA").json()["mentions"] >= 1, True)
_fp = client.get("/api/t/find?q=kiwi+cabana&mode=words&limit=1").json()
check("find: a page is `limit` episodes, and a cursor only appears when more remain",
      (len(_fp["groups"]), ("next" in _fp) == (_fp["episodes"] > 1)), (1, True))
check("sections: exact in order",
      client.get("/api/t/sections?q=kiwi+cabana&mode=exact").json()["count"], 2)
_pk = client.get("/api/t/sections?q=poker").json()["results"]
check("sections: another span, cued on its own line",
      [(h["section_from"], h["at"]) for h in _pk], [("1:00", "1:10")])
check("sections: a mode the surface does not have is refused",
      client.get("/api/t/sections?q=kiwi&mode=fuzzy").status_code, 422)

# The brain: a draft is not a page; a members-only episode's moments hide from a
# reader who may not see them; a re-import of the export changes nothing.
_lo1 = store.upsert_content(Content(id=None, type="episode", external_id="lore01", title="Lore one",
                                    published_at="2020-01-05", extent=3600.0, extent_unit="seconds", uri="u://lore1"))
_lo2 = store.upsert_content(Content(id=None, type="episode", external_id="lore02", title="Lore two",
                                    published_at="2022-06-06", extent=1800.0, extent_unit="seconds", uri="u://lore2"))
store.set_entitlement(_lo2, "members")
store.entity_id("Lore Person")
_lrun = store.start_run("chapters", _lo1)
store.replace_divisions(_lo1, [{"locator_type": "seconds", "start_pos": 0.0, "end_pos": 600.0, "idx": 0,
                                "title": "Opening", "origin": "chapter"}], _lrun)
store.finish_run(_lrun, "done")
_rrun = store.start_run("readings", _lo1)
store.add_readings(_lo1, [{"locator_type": "seconds", "start_pos": 0.0, "end_pos": 600.0,
                           "reading": "They dig the pit [0:02:00] (t=120) and name it.", "basis": "speech",
                           "model": "test", "material": "x"}], _rrun)
store.finish_run(_rrun, "done")
_PROPOSALS = """# a reader's first pass
{"type":"node","slug":"eel-pit","kind":"thing","name":"The eel pit","aliases":["eel pit"],"summary":"A pit of eels.","body":"Dug by [[lore-person]] in [[missing-node]].","status":"published"}
{"type":"node","slug":"lore-person","kind":"person","name":"Lore Person","entity":"Lore Person","status":"published"}
{"type":"node","slug":"draft-thing","kind":"topic","name":"Draft"}
{"type":"node","slug":"weird-thing","kind":"weird","name":"Weird"}
{"type":"edge","a":"eel-pit","b":"lore-person","relation":"involves","note":"whose pit"}
{"type":"ref","node":"eel-pit","content":"lore01","at":120.5,"until":180,"role":"origin","quote":"and so the pit"}
{"type":"ref","node":"eel-pit","content":"lore02","at":33,"role":"example"}
{"type":"ref","node":"eel-pit","entity":"Lore Person","role":"mention"}
{"type":"ref","edge":["eel-pit","lore-person","involves"],"content":"lore01","at":140}
{"type":"ref","node":"eel-pit","content":"nope","at":1}
{"type":"pass","content":"lore01","pass":"read-v1","notes":"one node"}
"""
# a workspace's lore is written in its OWN vocabulary: nothing lands until one is
# declared
_bare = client.post("/api/t/admin/lore/import", headers=ADMIN,
                    json={"proposals": '{"type":"node","slug":"too-soon","kind":"thing","name":"Too soon"}'}).json()
check("lore import: with no vocabulary declared, a node is refused and told to seed a template",
      (_bare["nodes"], "not declared" in (_bare["errors"] or [""])[0], "seed a template" in (_bare["errors"] or [""])[0]),
      (0, True, True))
_seed = client.post("/api/t/admin/lore/kinds/seed", headers=ADMIN, json={"template": "podcast"}).json()
check("lore kinds: a template seeds the vocabulary, and seeding it again adds nothing",
      (len(_seed["added"]), client.post("/api/t/admin/lore/kinds/seed", headers=ADMIN, json={"template": "podcast"}).json()["added"]),
      (12, []))
check("lore kinds: a template that does not exist is a 404, and the door is closed without the token",
      (client.post("/api/t/admin/lore/kinds/seed", headers=ADMIN, json={"template": "opera"}).status_code,
       client.post("/api/t/admin/lore/kinds/seed", json={"template": "podcast"}).status_code), (404, 401))
_imp = client.post("/api/t/admin/lore/import", headers=ADMIN, json={"proposals": _PROPOSALS, "authored_by": "reader-1"})
_rep = _imp.json()
check("lore import: nodes, edges, refs and passes land in one call; the bad lines are named, not fatal",
      (_imp.status_code, _rep["nodes"], _rep["edges"], _rep["refs"], _rep["passes"], len(_rep["errors"]),
       any("no content 'nope'" in e for e in _rep["errors"])),
      (200, 3, 1, 4, 1, 2, True))
check("lore import: a kind the workspace has not declared is REFUSED, named, with the declared ones listed",
      ([e for e in _rep["errors"] if "weird" in e] or [": (not refused)"])[0].split(": ", 1)[1][:48],
      "kind 'weird' is not declared in this workspace (")
check("lore import: a [[link]] to no node is a warning, since the node it wants may be the next session's",
      [w.split(":")[-1].strip()[:30] for w in _rep["warnings"]], ["[[missing-node]] names no node"])
check("lore import: proposals that are not JSON lines are a 422",
      client.post("/api/t/admin/lore/import", headers=ADMIN, json={"proposals": "{not json"}).status_code, 422)
check("lore import: the admin door is closed without the token",
      client.post("/api/t/admin/lore/import", json={"proposals": ""}).status_code, 401)
# a double hyphen is refused in anything a reader writes, and the line that
# carries it lands nothing while the rest of the batch does
_dd = client.post("/api/t/admin/lore/import", headers=ADMIN, json={"proposals": "\n".join([
    '{"type":"node","slug":"dash-node","kind":"thing","name":"Dash","body":"one -- two"}',
    '{"type":"ref","node":"eel-pit","content":"lore01","at":3,"quote":"said -- then"}',
    '{"type":"node","slug":"eel-pit","aliases":["the -- pit"]}',
    '{"type":"edge","a":"eel-pit","b":"lore-person","relation":"involves","note":"a -- b"}'])}).json()
check("lore import: '--' in a body, a quote, an alias or a note is refused, the field named",
      (_dd["nodes"], _dd["refs"], _dd["edges"], [e.split(": ", 1)[1][:13] for e in _dd["errors"]]),
      (0, 0, 0, ["'--' in body;", "'--' in quote", "'--' in alias", "'--' in note;"]))
_g = client.get("/api/t/lore").json()
check("lore graph: published nodes only, with degree, refs, distinct episodes, the authored share of both "
      "(#1318) and by-year shape; edges between them",
      ([(n["slug"], n["kind"], n["degree"], n["refs"], n["episodes"], n["authored"], n["authored_episodes"], n["by_year"])
        for n in _g["nodes"]],
       [(e["a"], e["b"], e["relation"], e["refs"]) for e in _g["edges"]]),
      ([("eel-pit", "thing", 1, 3, 2, 3, 2, {"2020": 1, "2022": 1}), ("lore-person", "person", 1, 0, 0, 0, 0, {})],
       [("eel-pit", "lore-person", "involves", 1)]))
check("lore graph: how far the reading has got, beside the graph it produced",
      ({k: _g["coverage"][k] for k in ("read", "first", "last")}, _g["coverage"]["of"] > _g["coverage"]["read"]),
      ({"read": 1, "first": "2020-01-05", "last": "2020-01-05"}, True))
# the card above search results: the WHOLE query must be a name or an alias,
# folded; a substring or a word of it is not a match
_lm = lambda q: client.get("/api/t/lore/match", params={"q": q}).json()["hit"]
check("lore match: the name, an alias, and either one in other case and punctuation all find the node",
      [(_lm(q) or {}).get("slug") for q in ("The eel pit", "eel pit", "EEL-PIT!", "  the Eel   Pit ")],
      ["eel-pit"] * 4)
check("lore match: the card carries what it shows: kind, summary, refs, episodes, first and last",
      {k: _lm("eel pit")[k] for k in ("kind", "name", "summary", "refs", "episodes", "first", "last")},
      {"kind": "thing", "name": "The eel pit", "summary": "A pit of eels.", "refs": 3, "episodes": 2,
       "first": "2020-01-05", "last": "2022-06-06"})
check("lore match: a word of a name, a longer query holding it, and nothing at all are no card",
      [_lm(q) for q in ("eel", "pit", "eel pit fight", "zebra")], [None] * 4)
check("lore match: a query is required", client.get("/api/t/lore/match").status_code, 422)
_pg = client.get("/api/t/lore/eel-pit").json()
check("lore page (a reader): body, its links, the edge with the other end named, moments grouped by episode "
      "-- the members-only episode's moments dropped -- each moment playable at its second",
      (_pg["name"], _pg["links"], [(e["slug"], e["relation"], e["direction"]) for e in _pg["edges"]],
       [(ep["external_id"], [(m["role"], m["ref"], m["action"]["href"]) for m in ep["moments"]]) for ep in _pg["episodes"]],
       _pg["people"], _pg["first"], _pg["last"]),
      ("The eel pit", ["lore-person", "missing-node"], [("lore-person", "involves", "out")],
       [("lore01", [("origin", "lore01@120.50", "/m/lore01@120.50")])],
       [{"name": "Lore Person", "role": "mention", "quote": None}], "2020-01-05", "2020-01-05"))
_pgo = client.get("/api/t/lore/eel-pit", headers=ADMIN).json()
check("lore page (the operator): the members-only episode is there too, newest episode first",
      [ep["external_id"] for ep in _pgo["episodes"]], ["lore02", "lore01"])
check("lore page: backlinks are the nodes whose bodies name this one",
      client.get("/api/t/lore/lore-person").json()["backlinks"], [{"slug": "eel-pit", "name": "The eel pit", "kind": "thing", "hue": 175}])
check("lore page: a draft is not a page, and neither is a slug nobody wrote",
      (client.get("/api/t/lore/draft-thing").status_code, client.get("/api/t/lore/no-such").status_code), (404, 404))
check("lore search: by name or alias, published only",
      ([h["slug"] for h in client.get("/api/t/lore/search?q=pit").json()["hits"]],
       client.get("/api/t/lore/search?q=Draft").json()["hits"]), (["eel-pit"], []))
# the graph read the other way round: what ONE episode is made of
_of = client.get("/api/t/content/lore01/lore").json()
check("lore of a content: the published nodes pointing into this episode, with the moments written inside it",
      ([(n["slug"], n["authored"], n["derived"],
         [(m["role"], m["at"], m["ref"], m["action"]["href"]) for m in n["moments"]]) for n in _of["nodes"]],
       _of["authored"], _of["derived"]),
      ([("eel-pit", 1, 0, [("origin", "2:00", "lore01@120.50", "/m/lore01@120.50")])], 1, 0))
check("lore of a content: a draft node is not in it, and neither is an edge's ref",
      [n["slug"] for n in client.get("/api/t/content/lore01/lore").json()["nodes"]], ["eel-pit"])
check("lore of a content: an episode nobody has read into carries nothing, and a content nobody has is a 404",
      (client.get("/api/t/content/lore02/lore", headers=ADMIN).json()["nodes"][0]["authored"],
       client.get("/api/t/content/no-such-ep/lore").status_code), (1, 404))
_pk = client.post("/api/t/admin/lore/import", headers=ADMIN, json={"proposals":
    '{"type":"kind","kind":"motif","label":"Motif","description":"An image the archive returns to.","spoken":true}\n'
    '{"type":"kind","kind":"vague"}\n'
    '{"type":"kind","kind":"topic","description":"trying to redefine one"}\n'
    '{"type":"node","slug":"the-red-door","kind":"motif","name":"The red door","status":"published"}'}).json()
check("lore import: a kind line proposes a kind, and a node of it lands in the same batch",
      (_pk["kinds"], _pk["proposed_kinds"], _pk["nodes"], store.lore_node("the-red-door")["kind"]), (1, ["motif"], 1, "motif"))
check("lore import: a proposed kind needs a description of what earns it, and a declared one is not a reader's to redefine",
      (any("vague" in e and "description" in e for e in _pk["errors"]), any("'topic' is already declared" in w for w in _pk["warnings"])),
      (True, True))
_ks = client.get("/api/t/admin/lore/kinds", headers=ADMIN).json()
check("lore kinds: the vocabulary with node counts, a reader's proposal marked proposed and by whom",
      ([(k["kind"], k["status"], k["nodes"]) for k in _ks["kinds"] if k["kind"] in ("motif", "thing", "person")],
       _ks["undeclared"], "podcast" in _ks["templates"]),
      ([("person", "accepted", 1), ("thing", "accepted", 1), ("motif", "proposed", 1)], [], True))
_acc = client.put("/api/t/admin/lore/kinds/motif", headers=ADMIN, json={"status": "accepted", "hue": 10, "ord": 20}).json()
check("lore kinds: the operator accepts a proposal and sets how it shows; absent fields keep what is there",
      (_acc["status"], _acc["hue"], _acc["ord"], _acc["label"], _acc["spoken"]), ("accepted", 10, 20, "Motif", True))
client.put("/api/t/admin/lore/kinds/motif", headers=ADMIN, json={"chapters": True})
check("lore kinds: exactly one kind carries the recurring chapter titles -- naming another moves it",
      sorted(k["kind"] for k in store.lore_kinds() if k["chapters"]), ["motif"])
client.put("/api/t/admin/lore/kinds/format", headers=ADMIN, json={"chapters": True})
check("lore kinds: a bad hue, status or kind name is a 422",
      (client.put("/api/t/admin/lore/kinds/motif", headers=ADMIN, json={"hue": 400}).status_code,
       client.put("/api/t/admin/lore/kinds/motif", headers=ADMIN, json={"status": "maybe"}).status_code,
       client.put("/api/t/admin/lore/kinds/Bad%20Kind", headers=ADMIN, json={}).status_code), (422, 422, 422))
_gk = client.get("/api/t/lore").json()
check("lore graph: every node carries its kind's label and hue, and the vocabulary comes with it, in declared order",
      ({n["slug"]: (n["kind_label"], n["hue"]) for n in _gk["nodes"]}.get("eel-pit"),
       [(k["kind"], k["label"], k["count"]) for k in _gk["kinds"]]),
      (("Thing", 175), [("person", "Person", 1), ("thing", "Thing", 1), ("motif", "Motif", 1)]))
_exp = client.get("/api/t/admin/lore/export", headers=ADMIN).json()
_re = client.post("/api/t/admin/lore/import", headers=ADMIN, json={"proposals": _exp["proposals"]}).json()
_eel = store.lore_node("eel-pit")
check("lore export -> import: the round trip lands with no errors and changes nothing -- same refs, same aliases",
      (_exp["lines"], _re["errors"], len(store.lore_refs(node_id=_eel["id"])), _eel["aliases"],
       len(client.get("/api/t/lore").json()["edges"])),
      # 13 kinds (the template and the proposal), 4 nodes, 1 edge, 4 refs
      (13 + 4 + 1 + 4, [], 3, ["eel pit"], 1))
# Two moments in one division are two refs, and a line the batch repeats is kept
# once, warned about and NOT counted.
_tw = client.post("/api/t/admin/lore/import", headers=ADMIN, json={"proposals": "\n".join([
    '{"type":"node","slug":"twice-node","kind":"thing","name":"Twice"}',
    '{"type":"ref","node":"twice-node","content":"lore01","at":3,"role":"origin","quote":"the first moment here"}',
    '{"type":"ref","node":"twice-node","content":"lore01","at":3,"role":"peak","quote":"the second moment here"}',
    '{"type":"ref","node":"twice-node","content":"lore01","at":3,"role":"peak","quote":"the second moment here"}'])}).json()
check("lore import: two quotes in one division are two refs; a repeated line is one, warned, not counted",
      (_tw["refs"], [w.split(": ", 1)[1] for w in _tw["warnings"] if "repeats" in w]),
      (2, ["repeats a ref this batch already wrote; kept once"]))
_bd = client.get("/api/t/admin/lore/bundle/lore01", headers=ADMIN).json()
check("lore bundle: one episode laid out for a reader -- title, the division with its reading and the seconds it cites",
      (_bd["title"], "# Lore one" in _bd["text"], "(t=0–600) Opening" in _bd["text"],
       "They dig the pit [0:02:00] (t=120)" in _bd["text"], _bd["chars"] == len(_bd["text"])),
      ("Lore one", True, True, True, True))
# A division is paired with the reading of ITS span, not whichever reading shares
# its start.
_lc = store.find_content_by_external_id("lore01")
_orun = store.start_run("readings", _lc.id)
store.add_readings(_lc.id, [{"locator_type": "seconds", "start_pos": 0.0, "end_pos": 900.0,
                             "reading": "AN ORPHAN reading of a longer stretch", "basis": "test",
                             "model": "m", "material": None}], _orun)
store.finish_run(_orun, "done")
_bd2 = client.get("/api/t/admin/lore/bundle/lore01", headers=ADMIN).json()["text"]
check("lore bundle: the division gets the reading of its exact span, not an overlapping orphan's",
      ("They dig the pit" in _bd2, "AN ORPHAN" in _bd2), (True, False))
check("lore bundle: an unknown episode is a 404",
      client.get("/api/t/admin/lore/bundle/nope", headers=ADMIN).status_code, 404)
_ps = client.get("/api/t/admin/lore/passes/read-v1", headers=ADMIN).json()
check("lore passes: what a pass has covered, and the oldest unread episodes next",
      (_ps["done"], "lore01" in [x["external_id"] for x in _ps["next"]], "lore02" in [x["external_id"] for x in _ps["next"]]),
      (1, False, True))
# `cid` carries the chapters "The bit" and "Poker talk"; lore01 gets "the bit" too,
# so a title in 2+ episodes is one format node and a title in one is not.
_lch = store.start_run("chapters", _lo1)
store.replace_chapters(_lo1, [{"idx": 0, "start_pos": 0.0, "end_pos": 600.0, "title": "the bit"}], _lch)
store.finish_run(_lch, "done")
_dv = client.post("/api/t/admin/lore/derive", headers=ADMIN, json={"method": "chapter", "min_episodes": 2}).json()
_tb = store.lore_node("the-bit")
check("lore derive chapter: a title in 2+ episodes is a draft format node named by its commonest spelling, "
      "the other spellings its aliases, every mark a ref; a title in one episode is not",
      (_dv["nodes"], _dv["refs"], _tb["kind"], _tb["status"], _tb["name"], sorted(_tb["aliases"]),
       sorted((r["external_id"], r["start_pos"], r["method"]) for r in store.lore_refs(node_id=_tb["id"])),
       store.lore_node("poker-talk")),
      (1, 2, "format", "draft", "The bit", ["the bit"], [("lore01", 0.0, "chapter"), ("vid01", 0.0, "chapter")], None))
_dv2 = client.post("/api/t/admin/lore/derive", headers=ADMIN, json={"method": "chapter", "min_episodes": 1}).json()
check("lore derive chapter: at 1+ the single-episode title is a node too, and the pass rewrites rather than doubles",
      (_dv2["nodes"], store.lore_node("poker-talk")["kind"], len(store.lore_refs(node_id=_tb["id"]))), (2, "format", 2))
client.post("/api/t/admin/lore/import", headers=ADMIN,
            json={"proposals": '{"type":"node","slug":"kiwi-cabana","kind":"topic","name":"Kiwi Cabana","aliases":["kiwi cabana"]}\n'
                               '{"type":"node","slug":"kc-as-format","kind":"format","name":"Kiwi Cabana"}\n'
                               '{"type":"node","slug":"kc-quiet","kind":"topic","name":"Kiwi Cabana","spoken":false}'})
_dp = client.post("/api/t/admin/lore/derive", headers=ADMIN, json={"method": "phrase"}).json()
check("lore derive phrase: only kinds declared spoken are looked for in the speech -- a format node with the same name gets nothing",
      len(store.lore_refs(node_id=store.lore_node("kc-as-format")["id"])), 0)
check("lore derive phrase: a node that says its own name is not spoken gets nothing, whatever its kind (#1242)",
      (store.lore_node("kc-quiet")["spoken"], len(store.lore_refs(node_id=store.lore_node("kc-quiet")["id"]))), (False, 0))
_kc = store.lore_node("kiwi-cabana")
_kr = store.lore_refs(node_id=_kc["id"])
_dp2 = client.post("/api/t/admin/lore/derive", headers=ADMIN, json={"method": "phrase"}).json()
check("lore derive phrase: a topic node gets a ref per spoken line naming it, each with the line as its quote, "
      "counted once across name and alias; a second pass rewrites, not doubles",
      (_dp["nodes"] >= 1, len(_kr) >= 1, all("kiwi cabana" in (r["quote"] or "").lower() and r["method"] == "phrase" for r in _kr),
       len(_kr) == len({r["observation_id"] for r in _kr}), _dp2["refs"] == _dp["refs"], len(store.lore_refs(node_id=_kc["id"])) == len(_kr)),
      (True, True, True, True, True, True))
# The graph counts authored refs apart from derived ones: kiwi-cabana carries
# phrase refs, and one authored ref must count as exactly that.
client.post("/api/t/admin/lore/import", headers=ADMIN, json={"proposals":
            '{"type":"node","slug":"kiwi-cabana","status":"published"}\n'
            '{"type":"ref","node":"kiwi-cabana","content":"lore01","at":5,"quote":"the cabana"}'})
for _k in ("lore:graph", "lore:graph:public"):
    serving.resolve("t").cache.pop(_k, None)
_kg = next(n for n in client.get("/api/t/lore").json()["nodes"] if n["slug"] == "kiwi-cabana")
check("lore graph: authored and authored_episodes count the reader's refs only, beside the derived matches",
      (_kg["refs"], _kg["episodes"], _kg["authored"], _kg["authored_episodes"]),
      (len(_kr) + 1, len({r["external_id"] for r in _kr} | {"lore01"}), 1, 1))
client.post("/api/t/admin/lore/import", headers=ADMIN, json={"proposals": '{"type":"node","slug":"kiwi-cabana","status":"draft"}'})
for _k in ("lore:graph", "lore:graph:public"):
    serving.resolve("t").cache.pop(_k, None)
check("lore derive: an unknown method is a 422",
      client.post("/api/t/admin/lore/derive", headers=ADMIN, json={"method": "magic"}).status_code, 422)
# An authored ref plays from where its quote sits inside the division: a division
# 6613 to 7203 whose reading places the quote late, at 7010. Play, ref and `at`
# move while `until` stays the division end.
_roll = store.upsert_content(Content(id=None, type="episode", external_id="roll01", title="Loaf Patrol episode",
                                     published_at="2020-02-02", extent=7300.0, extent_unit="seconds",
                                     uri="https://www.youtube.com/watch?v=roll01"))
_rr = store.start_run("readings", _roll)
store.add_readings(_roll, [{"locator_type": "seconds", "start_pos": 6613.0, "end_pos": 7203.0, "basis": "speech",
                            "model": "test", "material": None, "reading": (
    "Elias and Hana finish the Ben Ashford tattoo talk (t=6613) and Dan pulls up the back tattoo again, "
    "comparing it to a phoenix rising from a fire (t=6700). Hana says she would never tattoo her back and "
    "Elias jokes about getting her face on his chest (t=6820). They drift through the sponsor read, a "
    "mattress this time, and Elias admits he has slept on the floor for a week (t=6905). "
    "Elias introduces Loaf Patrol: a guy with a hidden camera filming the bread section in Ralph's, "
    "shot so low the lens seems to sit at knee height. They watch him roll between the aisles "
    "(t=7050) and Hana cannot stop laughing (t=7120).")}], _rr)
store.finish_run(_rr, "done")
_rsp = [(6613.0, "Anyway that's the Ben Ashford tattoo, it's massive."), (6700.0, "It looks like a phoenix, a big fire bird."),
        (6820.0, "I'd put your face on my chest."), (6905.0, "This mattress is great, I slept on the floor all week."),
        (6960.0, "Okay, what else do we have? Dan, what's next?"),
        (6985.0, "Let's see, there's a camera guy video people keep sending."),
        (7010.0, "It's just some dude who has like a hidden camera. He's in Ralph's, in the bread section."),
        (7038.0, "It's so low. The camera's so low."), (7050.0, "He's rolling down the aisle!"),
        (7120.0, "I can't stop laughing."), (7203.0, "Next segment.")]
_rs = store.start_run("segment", _roll)
store.replace_segments(_roll, [Segment(id=None, content_id=_roll, locator_type="seconds", start_pos=t,
                                       end_pos=t + 5.0, text=x, produced_by_run_id=_rs) for t, x in _rsp], run_id=_rs)
store.finish_run(_rs, "done")
_ri = client.post("/api/t/admin/lore/import", headers=ADMIN, json={"proposals": "\n".join([
    '{"type":"node","slug":"loaf-patrol","kind":"bit","name":"Loaf Patrol","status":"published"}',
    '{"type":"ref","node":"loaf-patrol","content":"roll01","at":6613,"until":7203,"role":"origin",'
    '"quote":"Elias introduces Loaf Patrol: a guy with a hidden camera filming the bread section in Ralph\'s"}',
    '{"type":"ref","node":"loaf-patrol","content":"roll01","at":6613,"until":7203,"role":"example",'
    '"quote":"they watch him roll between the aisles (t=7050)"}',
    '{"type":"ref","node":"loaf-patrol","content":"roll01","at":6613,"until":7203,"role":"mention",'
    '"quote":"a line the reading never carried"}'])}).json()
_rp = store.lore_node("loaf-patrol")
check("lore import: the batch's refs are placed as they land, the division kept as the span (#1326)",
      (_ri["refs"], _ri.get("seek"),
       [(r["role"], r["start_pos"], r["end_pos"], r["seek_pos"]) for r in store.lore_refs(node_id=_rp["id"])]),
      (3, {"cited": 1, "placed": 1, "unplaced": 1},
       [("origin", 6613.0, 7203.0, 7010.0), ("example", 6613.0, 7203.0, 7050.0), ("mention", 6613.0, 7203.0, None)]))
# Play's link carries the second less the configured two-second lead
_rpg = client.get("/api/t/lore/loaf-patrol").json()
check("lore page: a placed moment plays from its second, not the division's; an unplaced one keeps the division start",
      [(m["role"], m["seconds"], m["until"], m["ref"], m["at"], m["action"]["href"], m["action"]["position"])
       for ep in _rpg["episodes"] for m in ep["moments"]],
      [("origin", 7010.0, 7203.0, "roll01@7010.00", "1:56:50", "https://youtu.be/roll01?t=7008", "1:56:50"),
       ("example", 7050.0, 7203.0, "roll01@7050.00", "1:57:30", "https://youtu.be/roll01?t=7048", "1:57:30"),
       ("mention", 6613.0, 7203.0, "roll01@6613.00", "1:50:13", "https://youtu.be/roll01?t=6611", "1:50:13")])
_rof = client.get("/api/t/content/roll01/lore").json()
check("lore of a content: the same seconds, in the order they play",
      [(m["role"], m["seconds"], m["until"], m["ref"], m["at"], m["action"]["href"])
       for n in _rof["nodes"] for m in n["moments"]],
      [("mention", 6613.0, 7203.0, "roll01@6613.00", "1:50:13", "https://youtu.be/roll01?t=6611"),
       ("origin", 7010.0, 7203.0, "roll01@7010.00", "1:56:50", "https://youtu.be/roll01?t=7008"),
       ("example", 7050.0, 7203.0, "roll01@7050.00", "1:57:30", "https://youtu.be/roll01?t=7048")])
# A ref whose start is the second its quote cites and whose end is the division's:
# its reading is the one HOLDING the start.
_rb = client.post("/api/t/admin/lore/import", headers=ADMIN, json={"proposals": "\n".join([
    '{"type":"node","slug":"loaf-patrol-moved","kind":"bit","name":"Loaf Patrol, moved","status":"published"}',
    '{"type":"ref","node":"loaf-patrol-moved","content":"roll01","at":7050,"until":7203,"role":"example",'
    '"quote":"They watch him roll between the aisles (t=7050)"}',
    '{"type":"ref","node":"loaf-patrol-moved","content":"roll01","at":6990,"until":7203,"role":"origin",'
    '"quote":"Elias introduces Loaf Patrol: a guy with a hidden camera filming the bread section in Ralph\'s"}'])}).json()
check("lore import: a ref starting at its cited second keeps it; one starting inside the division is placed over the division",
      (_rb.get("seek"), [(r["role"], r["start_pos"], r["end_pos"], r["seek_pos"])
                         for r in store.lore_refs(node_id=store.lore_node("loaf-patrol-moved")["id"])]),
      ({"cited": 1, "placed": 1, "unplaced": 0},
       [("origin", 6990.0, 7203.0, 7010.0), ("example", 7050.0, 7203.0, 7050.0)]))
# the backfill: a ref with its seek cleared, then `derive seek` places what is
# missing and `all` places again
_rid = next(r["id"] for r in store.lore_refs(node_id=_rp["id"]) if r["role"] == "origin")
store.set_lore_seek([(_rid, None)])
_dsk = client.post("/api/t/admin/lore/derive", headers=ADMIN, json={"method": "seek"}).json()
_dska = client.post("/api/t/admin/lore/derive", headers=ADMIN, json={"method": "seek", "all": True}).json()
# The unplaced are this node's mention and eel-pit's origin (120.5 to 180 is no
# reading's span); the cited one is placed, so only `all` sees it.
check("lore derive seek: the backfill places the unplaced refs only, and `all` places every authored ref again",
      (_dsk, store.lore_refs_to_seek(ref_ids=[_rid], missing_only=False)[0]["seek_pos"], _dska),
      ({"method": "seek", "refs": 3, "cited": 0, "placed": 1, "unplaced": 2}, 7010.0,
       {"method": "seek", "refs": 6, "cited": 2, "placed": 2, "unplaced": 2}))
# the entitlement audit below asserts an exact list, so restore it
store.set_entitlement(_lo2, None)


# A vector hit carries the indexed document too. The ranking is stood in for (no
# encoder here); the endpoint must answer who was there from the readings index
# with NO read of the content.
from src import public as public_mod  # noqa: E402
_vsecs = {r["title"]: r for r in store.readings_by_id(
    [r["id"] for r in store.readings_for(cid)])}
_vrow = {**_vsecs["The bit"], "score": 0.7, "_query": None}
_real_sr, _real_loc = public_mod.semantic.search_readings, public_mod.semantic.locate_in_section
public_mod.semantic.search_readings = lambda *a, **k: [_vrow]
public_mod.semantic.locate_in_section = lambda *a, **k: None
_had_engine = "engine" in serving.state
serving.state.setdefault("engine", None)  # the stand-in never touches it
_spans_calls = []
_ws_store.entity_spans = lambda *a, **k: (_spans_calls.append(a), _real_spans(*a, **k))[1]
try:
    _vr = client.get("/api/t/sections?q=whatever&mode=similar").json()
finally:
    public_mod.semantic.search_readings, public_mod.semantic.locate_in_section = _real_sr, _real_loc
    _ws_store.entity_spans = _real_spans
    if not _had_engine:
        serving.state.pop("engine", None)
check("sections (similar): the hit is answered, from the index's document",
      (_vr["count"], _vr["results"][0]["section_title"],
       [p["name"] for p in _vr["results"][0]["heard"]]),
      (1, "The bit", [p["name"] for p in _hit["heard"]]))
check("sections (similar): the content is not read for who was there either",
      len(_spans_calls), 0)

# Before the index runs, the endpoint is behind and may fall back to the store's
# LIKE scan; after, it answers from the projection.
_ocr_run = store.start_run("ocr_frames", cid)
store.replace_observations(cid, [
    Observation(id=None, content_id=cid, locator_type="seconds", start_pos=15.0,
                end_pos=20.0, modality="text", evidence_type="ocr",
                text="KIWI CABANA responds to threats", evidence={"words": 5},
                produced_by_run_id=_ocr_run),
    Observation(id=None, content_id=cid, locator_type="seconds", start_pos=65.0,
                end_pos=70.0, modality="text", evidence_type="ocr",
                text="BREAKING: poker night", evidence={"words": 3},
                produced_by_run_id=_ocr_run),
], modality="text", run_id=_ocr_run)
store.finish_run(_ocr_run, "done")
serving.resolve("t").cache.clear()
_o0 = client.get("/api/t/onscreen?q=breaking").json()
check("onscreen: behind the OCR pass, the endpoint says so and does not scan the store (#687)",
      (_o0.get("indexing"), _o0["count"], hasattr(_ws_store, "search_onscreen")), (1, 0, False))
_oix = store.start_run("index_onscreen", cid)
stages_base.REGISTRY["index_onscreen"](stages_base.StageContext(
    store=store, cfg=cfg, content=store.get_content(cid), run_id=_oix,
    log=lambda m: None,
    extra={"onscreen_index": serving.resolve("t").onscreen_search}))
store.finish_run(_oix, "done")
_o1 = client.get("/api/t/onscreen?q=kiwi+cabana").json()
_o2 = client.get("/api/t/onscreen?q=nothing+like+this").json()
check("onscreen: indexed, the caption is found with its chapter and date, and nothing is behind",
      (_o1["count"], _o1["results"][0]["at"], _o1["results"][0]["chapter"],
       _o1["results"][0]["date"], "indexing" in _o1),
      (1, "0:15", "The bit", "2026-04-17", False))
check("onscreen: a miss is a miss", (_o2["count"], "indexing" in _o2), (0, False))

# a page is a window on the same ranked stream, and `more` says whether it goes on
_sall = [h["ref"] for h in client.get("/api/t/sections?q=kiwi+cabana&limit=10").json()["results"]]
_sp = [client.get(f"/api/t/sections?q=kiwi+cabana&limit=1&offset={o}").json() for o in (0, 1, 2)]
check("sections paging: two stretches, a page each, in the unpaged order, then an empty page; more only before the end",
      (len(_sall), [r["ref"] for p in _sp for r in p["results"]], [p["more"] for p in _sp], [p["offset"] for p in _sp]),
      (2, _sall, [True, False, False], [0, 1, 2]))
_op = [client.get(f"/api/t/onscreen?q=kiwi+cabana&limit=1&offset={o}").json() for o in (0, 1)]
check("onscreen paging: the one caption on the first page, none after it, and no more on either",
      ([p["count"] for p in _op], [p["more"] for p in _op]), ([1, 0], [False, False]))
check("paging: an offset past the depth the index answers is refused",
      [client.get(f"/api/t/{ep}?q=kiwi+cabana&mode=words&offset=901").status_code for ep in ("sections", "onscreen", "search")],
      [422, 422, 422])

# The fixture episode is dated 2026-04-17. The unfiltered count is asserted > 0 in
# the same tuple, or a broken index would pass both halves.
_ys = client.get("/api/t/sections?q=kiwi+cabana").json()["count"]
check("sections: a year range excludes an episode outside it and keeps one inside",
      (_ys > 0,
       client.get("/api/t/sections?q=kiwi+cabana&year_to=2020").json()["count"],
       client.get("/api/t/sections?q=kiwi+cabana&year_from=2026").json()["count"]),
      (True, 0, _ys))
check("onscreen: the same year range, the same way",
      (_o1["count"] > 0,
       client.get("/api/t/onscreen?q=kiwi+cabana&year_to=2020").json()["count"],
       client.get("/api/t/onscreen?q=kiwi+cabana&year_from=2026&year_to=2026").json()["count"]),
      (True, 0, _o1["count"]))
from src import public as _pub_f  # noqa: E402
# `getattr`, so a build without the helper FAILS this line rather than crashing
# the suite
_spk = getattr(_pub_f, "_speakers", lambda names: "MISSING")
# Admin answers are never cacheable (a browser reused stale ones); a public read
# must stay cacheable for the CDN.
_ns_admin = client.get("/api/t/admin/work", headers=ADMIN)
_ns_pub = client.get("/api/t/content?limit=1")
check("cache: an admin answer says no-store; a public read does not",
      (_ns_admin.status_code, _ns_admin.headers.get("cache-control"),
       _ns_admin.headers.get("pragma"),
       _ns_pub.status_code, _ns_pub.headers.get("cache-control")),
      (200, "no-store", "no-cache", 200, None))
# Every admin route: the dependency is on the router, so a later route cannot
# forget it.
_ns_all = {p: (lambda r: (r.status_code, r.headers.get("cache-control")))(
               client.get(p, headers=ADMIN))
           for p in ("/api/t/admin/work", "/api/t/admin/gallery")}
check("cache: no-store is on the router, so every admin route carries it",
      sorted(_ns_all.values()), [(200, "no-store"), (200, "no-store")])

check("speakers: repeated params become the distinct names, or None",
      (_spk(["Elias", " Hana ", "Elias", ""]), _spk([]), _spk(None), _spk("Dan")),
      (["Elias", "Hana"], None, None, ["Dan"]))

# An older readings document has no chapter: the endpoint says null rather than
# read the episode for it.
_bit = _vsecs["The bit"]
_old_doc = {"observation_id": _bit["id"], "content_id": cid, "external_id": "vid01",
            "content_title": "Ep one", "published_at": "2026-04-17", "start_pos": 0.0,
            "end_pos": 60.0, "section_title": "The bit", "reading": "an unrefreshed zebra stretch",
            "heard": ["Elias"], "seen": []}  # no `chapter`
serving.resolve("t").readings_search.upsert([_old_doc])
_spans_calls = []
_ws_store.entity_spans = lambda *a, **k: (_spans_calls.append(a), _real_spans(*a, **k))[1]
try:
    _oz = client.get("/api/t/sections?q=zebra").json()
finally:
    _ws_store.entity_spans = _real_spans
check("sections (words): a document without a chapter answers null and reads nothing",
      (_oz["count"], (_oz["results"] or [{}])[0].get("chapter", "MISSING"), len(_spans_calls)),
      (1, None, 0))
# The zebra document is heard by Elias alone: `speaker` REPEATED means "either",
# so `speaker=Elias&speaker=Nobody` answers what Elias alone does.
check("sections: two speakers keep a stretch heard by either of them",
      (client.get("/api/t/sections?q=zebra&speaker=Elias").json()["count"],
       client.get("/api/t/sections?q=zebra&speaker=Elias&speaker=Nobody").json()["count"],
       client.get("/api/t/sections?q=zebra&speaker=Nobody&speaker=Elias").json()["count"],
       client.get("/api/t/sections?q=zebra&speaker=Nobody").json()["count"]),
      (1, 1, 1, 0))
# put the real documents back for whatever reads the index after this
_ix_run2 = store.start_run("index_readings", cid)
stages_base.REGISTRY["index_readings"](stages_base.StageContext(
    store=store, cfg=cfg, content=store.get_content(cid), run_id=_ix_run2,
    log=lambda m: None,
    extra={"readings_index": serving.resolve("t").readings_search}))
store.finish_run(_ix_run2, "done")

# Elias speaks on the first two lines (0-2, 10-13); Kate is on camera for the first
# ninety seconds and never speaks. The second is what no transcript can carry.
_p_eid = store.entity_id("Elias")
store.add_assertions([Assertion(
    id=None, entity_id=_p_eid, role="speaker", method="voiceprint",
    observation_id=s, confidence=0.9, produced_by_run_id=_seg_run2) for s in _segs2[:2]])
_kate = store.entity_id("Kate")
_prun = store.start_run("detect_faces", cid)
# `force`: deliberately re-running detect_faces over labelled content, as setup.
_pobs = store.replace_observations(cid, [Observation(
    id=None, content_id=cid, locator_type="seconds", start_pos=0.0,
    end_pos=90.0, modality="face", evidence_type="face_track",
    evidence={"track": 1}, produced_by_run_id=_prun)], modality="face",
    run_id=_prun, force=True)
store.add_assertions([Assertion(
    id=None, entity_id=_kate, role="present", method="faceprint",
    observation_id=_pobs[0], confidence=0.9, produced_by_run_id=_prun)])
store.finish_run(_prun, "done")
# presence is cached per content; the fixture just changed it
serving.resolve("t").cache.clear()
_cs = client.get("/api/t/content/vid01/sections").json()
check("content sections: every stretch, in order, with its chapter",
      [(s["from"], s["until"], s["chapter"], s["section_title"]) for s in _cs["sections"]],
      [("0:00", "1:00", "The bit", "The bit"), ("1:00", "2:00", "Poker talk", None)])
check("content sections: who spoke and who was only on camera, per stretch",
      [([p["name"] for p in s["heard"]], [p["name"] for p in s["seen"]]) for s in _cs["sections"]],
      [(["Elias"], ["Kate"]), ([], ["Kate"])])
check("content sections: the account rides along, addressed to the stretch",
      (_cs["sections"][0]["reading"].startswith("AB explains"), _cs["sections"][0]["ref"],
       _cs["sections"][1]["start"], _cs["sections"][1]["end"]),
      (True, "vid01@0.00", 60.0, 120.0))
check("content sections: an unknown content is a 404, not an empty outline",
      client.get("/api/t/content/nope/sections").status_code, 404)
_pl = client.get("/api/t/content/vid01/presence").json()
check("presence: heard lanes are the attributed lines, runs apart stay apart",
      [(l["name"], l["seconds"], l["spans"]) for l in _pl["heard"]],
      [("Elias", 5.0, [[0.0, 2.0], [10.0, 13.0]])])
# Kate is seen and never heard: the heard map must not have her, the seen map
# must, and `via=seen` finds her stretch. The index is rebuilt because the face
# assertion landed after the last index run.
_hb2 = client.get("/api/t/catalogue/heard").json()
check("catalogue/heard: seen rides along -- Kate on camera, never heard",
      ("Kate" in (_hb2.get("heard", {}).get("vid01") or []), _hb2.get("seen", {}).get("vid01")),
      (False, ["Kate"]))
_ix_run3 = store.start_run("index_readings", cid)
stages_base.REGISTRY["index_readings"](stages_base.StageContext(
    store=store, cfg=cfg, content=store.get_content(cid), run_id=_ix_run3,
    log=lambda m: None,
    extra={"readings_index": serving.resolve("t").readings_search}))
store.finish_run(_ix_run3, "done")
_via = lambda v: client.get(f"/api/t/sections?q=kiwi+cabana&speaker=Kate&via={v}").json()["count"]  # noqa: E731
check("sections: via=seen finds the stretches Kate is on camera in; via=heard finds none",
      (_via("heard"), _via("seen") > 0, _via("either") == _via("seen"),
       client.get("/api/t/sections?q=kiwi+cabana&speaker=Kate&via=nope").status_code),
      (0, True, True, 422))
# Elias is the settled voice on vid01 for exactly the 5.0 s above; the endpoint
# applies the public gates and says which.
_hb = client.get("/api/t/catalogue/heard")
_hbj = _hb.json() if _hb.status_code == 200 else {}
check("catalogue/heard: names the settled voice under its work, and says its gates",
      (_hb.status_code, _hbj.get("heard", {}).get("vid01"), "floor_s" in _hbj, "settled_only" in _hbj),
      (200, ["Elias"], True, True))
check("presence: seen lanes are the faces asserted present",
      [(l["name"], l["seconds"], l["spans"]) for l in _pl["seen"]],
      [("Kate", 90.0, [[0.0, 90.0]])])
check("presence: a wider gap merges Elias's two lines into one run, time unchanged",
      client.get("/api/t/content/vid01/presence?gap=10").json()["heard"][0],
      {"name": "Elias", "seconds": 5.0, "spans": [[0.0, 13.0]]})
check("presence: the extent rides along so a client can scale the lanes",
      _pl["extent"], 3600.0)

# Re-run the stage now that Elias speaks and Kate is on camera, so the word path
# answers from the document.
_ix2 = store.start_run("index_readings", cid)
stages_base.REGISTRY["index_readings"](stages_base.StageContext(
    store=store, cfg=cfg, content=store.get_content(cid), run_id=_ix2,
    log=lambda m: None,
    extra={"readings_index": serving.resolve("t").readings_search}))
store.finish_run(_ix2, "done")
serving.resolve("t").cache.clear()
_ws_store = serving.resolve("t").store
_spans_calls2 = []
_real_spans2 = _ws_store.entity_spans
_ws_store.entity_spans = lambda *a, **k: (_spans_calls2.append(a), _real_spans2(*a, **k))[1]
_wj = client.get("/api/t/sections?q=kiwi+cabana").json()
_ws_store.entity_spans = _real_spans2
_wbit = next(h for h in _wj["results"] if h["section_title"] == "The bit")
check("sections (words): who was in the room comes from the indexed document",
      ([p["name"] for p in _wbit["heard"]], [p["name"] for p in _wbit["seen"]]),
      (["Elias"], ["Kate"]))
check("sections (words): ...so the content is not re-read per hit for it",
      len(_spans_calls2), 0)

store.rebuild_entity_stats()  # attribution landed above: the stage's rebuild, by hand
serving.resolve("t").cache.clear()
_pp = client.get("/api/t/person/Elias").json()
# The stretches are their OWN surface: the person payload holds only cheap facts.
check("person: the payload no longer carries the expensive ranking",
      "sections" in _pp, False)
_ps = client.get("/api/t/person/Elias/sections").json()["sections"]
check("person sections: the stretches they are part of come back, ranked",
      [s["section_title"] for s in _ps][:1], ["The bit"])
check("person sections: an entity nobody knows is a 404, not an empty list",
      client.get("/api/t/person/Nobody%20At%20All/sections").status_code, 404)
check("person: then and now name the episodes behind the two dates (#685)",
      ((_pp.get("first_appearance") or {}).get("external_id"),
       (_pp.get("last_appearance") or {}).get("external_id"),
       (_pp.get("first_appearance") or {}).get("at")),
      ("vid01", "vid01", 0.0))
# `u://one` has no provider, so the moment page IS the right action here: what is
# proved is that the field is built at read time.
check("person: then and now carry a positioned action, like every other stretch",
      ((_pp["first_appearance"].get("action") or {}).get("href"),
       (_pp["first_appearance"].get("action") or {}).get("external"),
       (_pp["first_appearance"].get("action") or {}).get("position"),
       _pp["first_appearance"].get("ref")),
      ("/m/vid01@0.00", False, "0:00", "vid01@0.00"))
# `presence` is keyed by MODALITY, and an extent by the content's own unit.
check("person: presence names channels, not one medium's two",
      (sorted(k for k in (_pp.get("presence") or {}) if "+" not in k),
       list(((_pp.get("presence") or {}).get("speech") or {}).get("extent") or {})),
      (["speech", "voice"], ["seconds"]))
# A channel key counts contents reached THROUGH it; `in_contents_with` tells "only
# heard" from "heard in something with no pictures".
check("person: a channel says which other channels those contents have",
      ("face" in (((_pp.get("presence") or {}).get("speech") or {})
                  .get("in_contents_with") or {})),
      True)
# /notables hands over each person's presence map; the arithmetic is the consumer's.
_nt = client.get("/api/t/notables").json()
check("notables: presence is a map per name, keyed by modality, and no pairs are pre-computed",
      (("presence" in _nt), ("only_through" in _nt),
       all(isinstance(v, dict) and all("+" in k or "contents" in (v[k] or {}) for k in v)
           for v in _nt["presence"].values())),
      (True, False, True))
# `newest` needs ten contents per name and no fixture reaches ten, so the row
# shape is unproven here; the honest claim:
check("notables: this fixture is too small to have a newest name",
      _nt["newest"], [])
# One crop per name, found by name, with the gallery emptied. (Whoever is most
# present stands in for a newest name: the lookup is the same for every list.)
_nn = _nt["most_present"][0]["name"]
_nn_cid = cid
_nrun = store.start_run("detect_faces", _nn_cid)
# Two tracks of one person: track 9 is sharper but only a flagged machine guess
# names it; track 8 a human named. The settled one represents the person, however
# the clusters are numbered.
store.replace_observations(_nn_cid, [Observation(
    id=None, content_id=_nn_cid, locator_type="seconds", start_pos=5.0, end_pos=9.0,
    modality="face", evidence_type="face_track", local_label="f9",
    evidence={"track": 9, "crop_key": "crops/t/x/00009.jpg", "score_median": 0.99, "frames": 400},
    produced_by_run_id=_nrun), Observation(
    id=None, content_id=_nn_cid, locator_type="seconds", start_pos=12.0, end_pos=15.0,
    modality="face", evidence_type="face_track", local_label="f8",
    evidence={"track": 8, "crop_key": "crops/t/x/00008.jpg", "score_median": 0.70, "frames": 12},
    produced_by_run_id=_nrun)], modality="face", run_id=_nrun)
store.finish_run(_nrun, "done")
store.set_clusters([(_nn_cid, "f9", 92), (_nn_cid, "f8", 91)], modality="face")
store.label_cluster(91, store.entity_id(_nn), _nrun, modality="face")
_f9 = [o[0].id for o in store.observations_for(_nn_cid, modality="face")
       if o[0].evidence.get("track") == 9][0]
store.add_assertions([Assertion(
    id=None, observation_id=_f9, entity_id=store.entity_id(_nn), role="present",
    method="cross_modal", confidence=0.95, needs_review=True, produced_by_run_id=_nrun)])
store.rebuild_entity_stats()  # the stage's job, done by hand here
store.replace_entity_media(PORTRAIT, store.rank_portraits(), _nrun)
_ws_845b = serving.resolve("t")
_ws_845b.cache.clear()
_ws_845b.store.face_gallery = lambda *a, **k: []
try:
    _nt3 = client.get("/api/t/notables").json()
    check("notables: a person's crop is the settled track, not the sharper flagged one (#887)",
          _nt3.get("faces", {}).get(_nn), f"/api/t/crop/{store.get_content(cid).external_id}/8")
    check("notables: presence covers every named entity, not the gallery's top rows",
          _nn in _nt3["presence"], True)
    # the clusters are renumbered underneath a held answer, and the sharper track
    # takes the settled one's number: the face does not move
    store.set_clusters([(_nn_cid, "f9", 91), (_nn_cid, "f8", 92)], modality="face")
    store.replace_entity_media(PORTRAIT, store.rank_portraits(), _nrun)
    _ws_845b.cache.clear()
    check("notables: re-clustering does not move a person's face (#887)",
          client.get("/api/t/notables").json().get("faces", {}).get(_nn),
          f"/api/t/crop/{store.get_content(cid).external_id}/8")
    # ...and a list of people draws the same face
    check("people: each row carries the person's face, the same one (#887)",
          next(r.get("face") for r in client.get("/api/t/people").json() if r["name"] == _nn),
          f"/api/t/crop/{store.get_content(cid).external_id}/8")
finally:
    store.clear_assertions("cross_modal", content_id=_nn_cid, modality="face")
    _ws_845b.store.face_gallery = _real_gal_845
    _crun = store.start_run("detect_faces", _nn_cid)
    # teardown of this block's setup, hence `force`
    store.replace_observations(_nn_cid, [], modality="face", run_id=_crun,
                               force=True)
    store.finish_run(_crun, "done")
    _ws_845b.cache.clear()
check("person: each stretch carries its span as numbers and a positioned action",
      (_ps[0].get("start"), _ps[0].get("end"), (_ps[0].get("action") or {}).get("href"),
       (_ps[0].get("action") or {}).get("external"), (_ps[0].get("action") or {}).get("position")),
      (0.0, 60.0, "/m/vid01@0.00", False, "0:00"))  # `u://one` has no provider: the moment page is the action

# A person page is held, and the most-heard are warmed: once each, then from the
# cache.
serving.resolve("t").cache.clear()
_prof_calls, _gal_calls = [], []
_real_prof, _real_gal = _ws_store.entity_profile, _ws_store.face_gallery
_ws_store.entity_profile = lambda *a, **k: (_prof_calls.append(a), _real_prof(*a, **k))[1]
_ws_store.face_gallery = lambda *a, **k: (_gal_calls.append(a), _real_gal(*a, **k))[1]
try:
    for _ in range(3):
        client.get("/api/t/person/Elias?limit=12")
    _others = [p["name"] for p in client.get("/api/t/people").json() if p["name"] != "Elias"][:1]
    for _n in _others:
        client.get(f"/api/t/person/{_n}?limit=12")
finally:
    _ws_store.entity_profile, _ws_store.face_gallery = _real_prof, _real_gal
check("person: three requests for one person read the profile once",
      len([a for a in _prof_calls]), 1 + len(_others))
# A person's crop is one lookup by name, held like the profile.
serving.resolve("t").cache.clear()
_gal_calls.clear()
_efc_calls = []
_real_efc = _ws_store.entity_media
_ws_store.face_gallery = lambda *a, **k: (_gal_calls.append(a), _real_gal(*a, **k))[1]
_ws_store.entity_media = lambda *a, **k: (_efc_calls.append(a), _real_efc(*a, **k))[1]
try:
    public_mod._face_crops(serving.resolve("t"), "Elias")
    public_mod._face_crops(serving.resolve("t"), "Nobody Here")
    public_mod._face_crops(serving.resolve("t"), "Elias")
finally:
    _ws_store.face_gallery, _ws_store.entity_media = _real_gal, _real_efc
check("person: a crop is one held lookup per name, and no gallery read",
      (len(_efc_calls), len(_gal_calls)), (2, 0))
_warmed = workers_mod._warm_people(serving.resolve("t"))
_eid_elias = next(k for k, v in _ws_store.entity_names().items() if v == "Elias")
# The key is asserted against what the PUBLIC route asks for, not spelled out
# twice: warming one key while the route reads another saves nobody.
_warm_key = f"person:{_eid_elias}:24:public"
check("warm: the most-heard people's pages are in the cache afterwards",
      (_warmed["warmed"] >= 1, _warm_key in serving.resolve("t").cache), (True, True))
# the thread their page draws is warmed under the key the public /thread asks for,
# found by asking
_th_before = {k for k in serving.resolve("t").cache if k.startswith("thread:")}
_ = client.get("/api/t/thread?q=Elias")
check("warm: a warmed person's thread is already held under the key the public route asks for",
      ({k for k in serving.resolve("t").cache if k.startswith("thread:")} - _th_before,
       any(k.startswith("thread:") and k.endswith(":elias") for k in _th_before)), (set(), True))
_ = client.get("/api/t/person/Elias?limit=24")
check("warm: and under the very key an unauthenticated reader asks for",
      [k for k in serving.resolve("t").cache
       if k.startswith(f"person:{_eid_elias}:24")], [_warm_key])
# The same trap for the stretches, the expensive half.
_sec_key = f"person-sections:{public_mod.SECTIONS_LIMIT}".replace(
    "person-sections:", f"person-sections:{_eid_elias}:") + ":public"
check("warm: the stretches are warmed too, under the key the route reads",
      _sec_key in serving.resolve("t").cache, True)
_ = client.get("/api/t/person/Elias/sections")
check("warm: and the route adds no second key beside it",
      [k for k in serving.resolve("t").cache
       if k.startswith(f"person-sections:{_eid_elias}:")], [_sec_key])
# ...and they SURVIVE churn: person keys are not pinned prefixes, so the warmer
# NAMES them or the open LRU evicts them.
_cache = serving.resolve("t").cache
for _i in range(serving.RollupCache.MAX_OPEN * 2):  # twice the open bound
    _cache[f"stat:churn={_i}"] = _i
check("warm: a warmed person survives twice the cache's open bound in stat churn",
      (_warm_key in _cache, _sec_key in _cache), (True, True))
# ...while the churn itself is still bounded.
check("warm: and the churn that evicted them is still capped",
      len([k for k in _cache if k.startswith("stat:churn=")])
      <= serving.RollupCache.MAX_OPEN, True)

# A warm key no request asks for is a build nobody uses: asked as a STRANGER, the
# keys that appear must be the ones the warmer names.
serving.resolve("t").cache.clear()
_ = client.get("/api/t/stats")
_ = client.get("/api/t/catalogue")
_asked = {k for k in serving.resolve("t").cache
          if k.startswith(("corpus_stats", "catalogue"))}
_warms = {name for name, _fn, _ttl in
          workers_mod.RollupWarmer(serving.state["cfg"], lambda: ["t"])
          ._plan(serving.resolve("t"))
          if name.startswith(("corpus_stats", "catalogue"))}
check("warm: every key an anonymous reader creates is one the warmer builds",
      sorted(_asked - _warms), [])

# /manifest calls the /stats route as a plain FUNCTION, so nothing injects its
# dependencies: both routes must ANSWER, and agree.
_mf = client.get("/api/t/manifest")
_stt = client.get("/api/t/stats")
check("manifest: it answers, and its count is the one /stats gives",
      (_mf.status_code, _stt.status_code,
       _mf.json()["stats"]["catalogued"] == _stt.json()["catalogued"]),
      (200, 200, True))
check("manifest: and that count is what the catalogue actually lists",
      _mf.json()["stats"]["catalogued"],
      client.get("/api/t/catalogue").json()["count"])

# The headers every answer carries.
_h = client.get("/api/t/stats").headers
check("security: every answer says how it may be treated",
      (_h.get("X-Content-Type-Options"),
       "frame-ancestors 'none'" in (_h.get("Content-Security-Policy") or ""),
       bool(_h.get("Strict-Transport-Security"))),
      ("nosniff", True, True))
# A dependency runs only once a route has MATCHED, so the router's own error paths
# (DELETE on a GET-only path, an unknown path) need the backstop middleware.
_bs_app = FastAPI()
_bs_app.include_router(public_mod.router)
_bs_app.middleware("http")(service_mod._security_headers_backstop)
_bs = TestClient(_bs_app)
check("security: the router's own 405 and 404 carry them too",
      [(r.status_code, r.headers.get("X-Content-Type-Options"))
       for r in (_bs.delete("/api/t/stats"), _bs.get("/api/t/no-such-route"))],
      [(405, "nosniff"), (404, "nosniff")])

# Added, never overwritten: the management router sets its own Cache-Control.
_ha = client.get("/api/t/admin/entitlement", headers=ADMIN).headers
check("security: and they do not overwrite a header the route chose",
      (_ha.get("X-Content-Type-Options"), "no-store" in (_ha.get("Cache-Control") or "")),
      ("nosniff", True))

# Who may SEE it, checked through HTTP because the question is what a STRANGER
# gets back.
_mid = store.upsert_content(Content(
    id=None, type="episode", external_id="members-1", title="A Members Episode",
    published_at="2026-06-02", extent=100.0, extent_unit="seconds", uri="u://mem"))
serving.resolve("t").cache.clear()
public_mod._HEARD.clear()
check("entitlement: the episode is on the website before anyone marks it",
      (client.get("/api/t/content/members-1").status_code,
       "members-1" in {r["external_id"]
                       for r in client.get("/api/t/catalogue").json()["content"]}),
      (200, True))
check("entitlement: marking it needs the admin token",
      client.post("/api/t/admin/entitlement",
                  json={"external_ids": ["members-1"]}).status_code, 401)
_marked = client.post("/api/t/admin/entitlement", headers=ADMIN,
                      json={"external_ids": ["members-1", "no-such-id"]}).json()
check("entitlement: it reports what it set and what it could not find",
      (_marked["set"], _marked["unknown"], _marked["entitlement"]),
      (["members-1"], ["no-such-id"], "members"))
# 404 and not 403: a distinguishable refusal tells a stranger the archive holds it.
check("entitlement: every per-episode route answers as if it were not there",
      sorted({client.get(u).status_code for u in (
          "/api/t/content/members-1",
          "/api/t/content/members-1/transcript",
          "/api/t/content/members-1/sections",
          "/api/t/content/members-1/presence",
          "/api/t/content/members-1/find?q=the")}),
      [404])
check("entitlement: and the listings drop it, count included",
      ("members-1" in {r["external_id"]
                       for r in client.get("/api/t/catalogue").json()["content"]},
       "members-1" in {r["external_id"]
                       for r in client.get("/api/t/content?limit=120").json()["content"]}),
      (False, False))
# The operator is the token, and the console browses through these same routes.
check("entitlement: the operator still sees all of it",
      (client.get("/api/t/content/members-1", headers=ADMIN).status_code,
       "members-1" in {r["external_id"] for r in
                       client.get("/api/t/catalogue", headers=ADMIN).json()["content"]}),
      (200, True))
check("entitlement: and it is listed for audit",
      [r["external_id"] for r in
       client.get("/api/t/admin/entitlement", headers=ADMIN).json()["content"]],
      ["members-1"])
# NOT the ban list: the planner still schedules it and nothing was deleted.
check("entitlement: the archive still holds and processes it",
      (_mid in store.all_content_ids(), store.get_content(_mid).excluded_at),
      (True, None))
_cleared = client.post("/api/t/admin/entitlement", headers=ADMIN,
                       json={"external_ids": ["members-1"], "entitlement": None}).json()
check("entitlement: clearing it puts the episode back, and says it must be re-indexed",
      (client.get("/api/t/content/members-1").status_code,
       _cleared["reindex_needed"]),
      (200, ["members-1"]))
# /thread scans the SPEECH directly, without the search index that protects the
# other surfaces. It reads its rows from `_mention_rows`.
_trun = store.start_run("segment", _mid)
store.replace_observations(_mid, [Observation(
    id=None, content_id=_mid, locator_type="seconds", start_pos=1.0, end_pos=4.0,
    modality="speech", evidence_type="segment",
    evidence={"text": "a members only secret", "voice": "SPEAKER_00"},
    text="a members only secret", produced_by_run_id=_trun)],
    modality="speech", run_id=_trun)
store.finish_run(_trun, "done")
# Re-marked: the check above cleared it, so without this the thread check would ask
# about a PUBLIC episode and prove nothing.
client.post("/api/t/admin/entitlement", headers=ADMIN,
            json={"external_ids": ["members-1"]})
serving.resolve("t").cache.clear()
check("entitlement: a thread over the speech does not surface it either",
      ("members-1" in client.get("/api/t/thread?q=members%20only").text,
       "members-1" in client.get("/api/t/thread?q=members%20only",
                                 headers=ADMIN).text),
      (False, True))
store.exclude_content(_mid, "fixture cleanup: not part of the ban-list checks below")


# The ban list: the content leaves the catalogue, its page is 404, the row keeps
# the reason, and the search indexes forget it.
_bid = store.upsert_content(Content(
    id=None, type="episode", external_id="banned-1", title="Banned twin",
    published_at="2026-06-01", extent=100.0, extent_unit="seconds", uri="u://banned"))
serving.resolve("t").cache.clear()
check("exclude: the id is catalogued before",
      "banned-1" in {r["external_id"] for r in client.get("/api/t/catalogue").json()["content"]}, True)
check("exclude: needs the admin token",
      client.post("/api/t/admin/exclude", json={"external_ids": ["banned-1"], "reason": "test"}).status_code, 401)
# ...and its objects leave the buckets: the recording by key, the frames and crops
# by prefix, and ONLY its prefix, not a neighbour whose id starts the same way.
class _FakeS3:
    def __init__(self):
        self.objects = {"pub": {"frames/t/banned-1/000001.jpg", "frames/t/banned-1/000002.jpg",
                                "crops/t/banned-1/00001.jpg", "frames/t/banned-10/000001.jpg"},
                        "priv": {"audio/t/banned-1.m4a", "audio/t/other.m4a"}}
        self.pages = 0
    def list_objects_v2(self, Bucket, Prefix, **kw):
        self.pages += 1
        # one key per page, so pagination is exercised; a token continues the listing
        # taken at the first call, as S3's does
        if kw.get("ContinuationToken"):
            keys = self.snapshot[1:]
            return {"Contents": [{"Key": k} for k in keys], "IsTruncated": False}
        keys = self.snapshot = sorted(k for k in self.objects[Bucket] if k.startswith(Prefix))
        return {"Contents": [{"Key": k} for k in keys[:1]], "IsTruncated": len(keys) > 1,
                "NextContinuationToken": "more" if len(keys) > 1 else None}
    def delete_objects(self, Bucket, Delete):
        self.objects[Bucket] -= {o["Key"] for o in Delete["Objects"]}
    def delete_object(self, Bucket, Key):
        self.objects[Bucket].discard(Key)
_s3 = _FakeS3()
_old_s3 = (_storage_mod._client, _storage_mod.can_write, _storage_mod.bucket, _storage_mod.private_bucket)
_storage_mod._client, _storage_mod.can_write = _s3, lambda: True
_storage_mod.bucket, _storage_mod.private_bucket = (lambda: "pub"), (lambda: "priv")
store.set_media_key(_bid, "audio/t/banned-1.m4a")
_ex = client.post("/api/t/admin/exclude", headers=ADMIN, json={"external_ids": ["banned-1", "never-was"], "reason": "duplicate of vid01"})
check("exclude: the recording, frames and crops are gone; the neighbour's frame and the other recording stay",
      (sorted(_s3.objects["pub"]), sorted(_s3.objects["priv"])),
      (["frames/t/banned-10/000001.jpg"], ["audio/t/other.m4a"]))
check("exclude: the listing was paginated, and the row forgot its key",
      (_s3.pages >= 3, store.find_content_by_external_id("banned-1").media_key), (True, None))
# A ban made while storage refused keeps its key, and the sweep catches it up.
_bid2 = store.upsert_content(Content(
    id=None, type="episode", external_id="banned-2", title="Banned earlier",
    published_at="2026-06-02", extent=100.0, extent_unit="seconds", uri="u://banned2"))
store.set_media_key(_bid2, "audio/t/banned-2.m4a")
_s3.objects["priv"].add("audio/t/banned-2.m4a"); _s3.objects["pub"].add("frames/t/banned-2/000001.jpg")
_storage_mod.can_write = lambda: False
_ex2 = client.post("/api/t/admin/exclude", headers=ADMIN, json={"external_ids": ["banned-2"], "reason": "storage was down"})
check("exclude: with storage refusing, the ban still lands, the id is reported unpurged and the key is kept",
      (_ex2.json()["excluded"], _ex2.json()["unpurged"], store.find_content_by_external_id("banned-2").media_key),
      (["banned-2"], ["banned-2"], "audio/t/banned-2.m4a"))
check("exclude: a purged ban reports nothing unpurged", _ex.json()["unpurged"], [])
# A banned content is out of every request, however scoped, whenever banned.
_bcol = store.upsert_collection(Collection(id=None, title="Banned test", kind="run", external_id="ban-run"))
_bkeep = store.upsert_content(Content(id=None, type="episode", external_id="ban-keep", title="Kept", published_at="2026-06-03",
                                      extent=100.0, extent_unit="seconds", uri="u://keep", collection_id=_bcol))
_bgone = store.upsert_content(Content(id=None, type="episode", external_id="ban-gone", title="Gone", published_at="2026-06-04",
                                      extent=100.0, extent_unit="seconds", uri="u://gone", collection_id=_bcol))
_storage_mod.can_write = lambda: True
client.post("/api/t/admin/exclude", headers=ADMIN, json={"external_ids": ["ban-gone"], "reason": "test"})
_breq = client.post("/api/t/requests", headers=ADMIN, json={"capabilities": ["transcription"], "collection_id": _bcol}).json()
check("requests: a collection scope leaves the banned content out",
      sorted(store.get_request(_breq["request_id"])["content_ids"]), [_bkeep])
_bexp = client.post("/api/t/requests", headers=ADMIN, json={"capabilities": ["transcription"], "content_ids": [_bkeep]}).json()
store.exclude_content(_bkeep, "banned after the request")
check("planner: a ban after the request drops the id from every walk of the requests",
      any(_bkeep in (r.get("content_ids") or []) for r in Scheduler(store)._requests()), False)
(_storage_mod._client, _storage_mod.can_write, _storage_mod.bucket, _storage_mod.private_bucket) = _old_s3
check("exclude: the known id is stamped and the unknown one is named",
      (_ex.status_code, _ex.json()["excluded"], _ex.json()["unknown"]), (200, ["banned-1"], ["never-was"]))
check("exclude: afterwards it is gone from the catalogue and the episode page is a 404",
      ("banned-1" in {r["external_id"] for r in client.get("/api/t/catalogue").json()["content"]},
       client.get("/api/t/content/banned-1").status_code), (False, 404))
check("exclude: the row remembers why",
      store.find_content_by_external_id("banned-1").excluded_reason, "duplicate of vid01")

_cat = client.get("/api/t/catalogue").json()
_cv = next((r for r in _cat["content"] if r["external_id"] == "vid01"), None)
check("catalogue: every content, light, with the three facts a calendar needs",
      (_cat["count"] >= 1, _cv and sorted(_cv), (_cv or {}).get("searchable"), (_cv or {}).get("published_at")),
      (True, ["duration", "external_id", "published_at", "searchable", "title"], True, "2026-04-17"))

# /search reads an episode's row once per episode. Three lines far enough apart
# that dedup keeps all three, in one episode.
_srun3 = store.start_run("attribute", cid)
store.replace_segments(cid, [
    Segment(id=None, content_id=cid, locator_type="seconds", start_pos=float(t),
            end_pos=float(t) + 2.0, text=f"line {t} alpha", produced_by_run_id=_srun3)
    for t in (0, 100, 200)], run_id=_srun3)
store.finish_run(_srun3, "done")
_irun = store.start_run("index", cid)
stages_base.REGISTRY["index"](stages_base.StageContext(
    store=store, cfg=cfg, content=store.get_content(cid), run_id=_irun,
    log=lambda m: None, extra={"search_index": serving.resolve("t").search}))
store.finish_run(_irun, "done")
serving.resolve("t").cache.clear()
_row_reads = []
_real_find = _ws_store.find_content_by_external_id
_ws_store.find_content_by_external_id = lambda *a, **k: (_row_reads.append(a), _real_find(*a, **k))[1]
try:
    _sr = client.get("/api/t/search?q=alpha&mode=words&limit=10").json()
finally:
    _ws_store.find_content_by_external_id = _real_find
check("search (words): three hits in one episode read its row once",
      (_sr["count"], len(_row_reads)), (3, 1))

# Paging: pages of three add up to the unpaged list, and a later page resolves only
# its own moments. Its own episode: replace_segments replaces ALL of one.
_pcid = store.upsert_content(Content(id=None, type="episode", external_id="pagewalk01", title="Paging",
                                     published_at="2025-02-02", extent=900.0, extent_unit="seconds", uri="u://pw"))
_prun = store.start_run("attribute", _pcid)
store.replace_segments(_pcid, [
    Segment(id=None, content_id=_pcid, locator_type="seconds", start_pos=float(t),
            end_pos=float(t) + 2.0, text=f"line {t} pagewalk", produced_by_run_id=_prun)
    for t in range(0, 700, 100)], run_id=_prun)
store.finish_run(_prun, "done")
_pirun = store.start_run("index", _pcid)
stages_base.REGISTRY["index"](stages_base.StageContext(
    store=store, cfg=cfg, content=store.get_content(_pcid), run_id=_pirun,
    log=lambda m: None, extra={"search_index": serving.resolve("t").search}))
store.finish_run(_pirun, "done")
serving.resolve("t").cache.clear()
_pall = [r["ref"] for r in client.get("/api/t/search?q=pagewalk&mode=words&limit=10").json()["results"]]
_resolved = []
_real_resolve = public.moment_mod.resolve
public.moment_mod.resolve = lambda *a, **k: (_resolved.append(a[2]), _real_resolve(*a, **k))[1]
try:
    _pp = [client.get(f"/api/t/search?q=pagewalk&mode=words&limit=3&offset={o}").json() for o in (0, 3, 6)]
finally:
    public.moment_mod.resolve = _real_resolve
check("search paging: seven moments in pages of three are the unpaged list exactly, more until the last page",
      (len(_pall), [r["ref"] for p in _pp for r in p["results"]], [p["count"] for p in _pp], [p["more"] for p in _pp]),
      (7, _pall, [3, 3, 1], [True, True, False]))
check("search paging: each page resolves only its own moments, never an earlier page's",
      len(_resolved), 7)

# A result that lands for a banned content writes nothing, and the run says why.
_bn = store.upsert_content(Content(id=None, type="episode", external_id="banned-late", title="Late",
                                   published_at="2024-01-01", extent=10.0, extent_unit="seconds"))
_bnrun = store.start_run("transcribe", _bn)
store.exclude_content(_bn, "fixture: a ban that lands while a unit is out")
_bnr = client.post(f"/api/dispatch/t/jobs/{_bnrun}/result", headers=ENGINE,
                   json={"capability": "transcription",
                         "result": as_jsonable(Transcription(
                             words=(Word(0.0, 0.5, "ghost", 0.9),), model="large-v3", elapsed_s=1.0))})
check("dispatch: a result for a banned content writes nothing, and the run is closed with the reason",
      (_bnr.status_code, _bnr.json().get("status"), len(store.words_for(_bn)),
       store.get_run(_bnrun)["status"],
       "banned" in (store.conn.execute("SELECT error FROM run WHERE id=?", (_bnrun,)).fetchone()[0] or "")),
      (200, "discarded", 0, "failed", True))

# /thread for an entity's NAME reads the mention rollup once built. Last in the
# file, because it names a new entity and every people count above would move.
_ws_m = serving.resolve("t")
_tc = _ws_m.store.upsert_content(Content(
    id=None, type="episode", external_id="thread-rollup-ep", title="Rollup",
    published_at="2024-05-01", extent=60.0, extent_unit="seconds"))
_trun = _ws_m.store.start_run("transcribe", _tc)
_ws_m.store.replace_segments(_tc, [
    Segment(id=None, content_id=_tc, locator_type="seconds", start_pos=float(i * 10),
            end_pos=float(i * 10 + 5), text=t, produced_by_run_id=_trun)
    for i, t in enumerate(["vine nation forever", "Vine Nation again", "a nation of vines"])], run_id=_trun)
_ws_m.store.finish_run(_trun, "done")
_ws_m.cache.clear()
_live = client.get("/api/t/thread?q=vine+nation").json()
_ws_m.store.entity_id("Vine Nation")
_ws_m.store.rebuild_entity_mentions()
_ws_m.cache.clear()
_real_pm = _ws_m.store.phrase_mentions
_scanned = []
_ws_m.store.phrase_mentions = lambda *a, **k: (_scanned.append(a), _real_pm(*a, **k))[1]
try:
    _rolled = client.get("/api/t/thread?q=Vine+Nation").json()
    _other = client.get("/api/t/thread?q=zebra+crossing").json()
finally:
    _ws_m.store.phrase_mentions = _real_pm
check("thread: an entity's name is answered off the mention rollup, the same thread, no scan",
      (_live["mentions"], _rolled["mentions"], _rolled["first"]["external_id"], _scanned[:1]),
      (2, 2, "thread-rollup-ep", [("zebra crossing",)]))
check("thread: a phrase that names nobody still takes the live scan",
      (_other["mentions"], len(_scanned)), (0, 1))

# Scenes by a stored frame and by a picture. A five-frame resident matrix stands
# in for the keyframe cache, and the fake engine runs the REAL decode, so the pixel
# ceiling the route passes is exercised. vid01 has frames at 0, 5 and 300 s; vid02
# at 10 and 600.
import asyncio as _asyncio  # noqa: E402
import io as _io  # noqa: E402
import struct as _struct  # noqa: E402
import zlib as _zlib  # noqa: E402

import numpy as _np  # noqa: E402
from PIL import Image as _PILImage  # noqa: E402

from promythium_engine.capabilities.visual import decode_query_image as _decode_q  # noqa: E402


class _Frames:
    def __init__(self, rows, mat):
        self.rows, self.mat = rows, mat

    def matrix(self):
        return self.rows, self.mat


_fr_rows = [(cid, 0.0), (cid, 5.0), (cid, 300.0), (cid2, 10.0), (cid2, 600.0)]
_fr_mat = _np.array([[1, 0, 0, 0], [0.99, 0.14, 0, 0], [0, 1, 0, 0],
                     [0.9, 0.44, 0, 0], [0, 0, 1, 0]], dtype=_np.float32)
_fr_mat /= _np.linalg.norm(_fr_mat, axis=1, keepdims=True)
serving.resolve("t").keyframes = _Frames(_fr_rows, _fr_mat)


class _PictureEngine:
    def __init__(self):
        self.pictures = []

    def encode_visual_texts(self, texts):
        return [_np.array([0, 1, 0, 0], dtype=_np.float32)]

    def encode_visual_images(self, blobs, max_pixels):
        # recorded BEFORE the decode, so "never reached the engine" is about the route
        self.pictures.append((len(blobs[0]), max_pixels))
        for b in blobs:
            _decode_q(b, max_pixels)  # raises QueryImageRefused
        return [_np.array([1, 0, 0, 0], dtype=_np.float32)]


_pe = _PictureEngine()
_saved_engine = serving.state.get("engine")
serving.state["engine"] = _pe
cfg.raw["public"] = {"image_max_bytes": 4096, "image_max_pixels": 16_000_000,
                     "image_slots": 1, "image_wait_s": 0.2}
public_mod._lane = None


def _refs(res):
    return [r["ref"] for r in res.json()["results"]]


def _jpeg(w, h):
    b = _io.BytesIO()
    _PILImage.new("RGB", (w, h), (200, 30, 30)).save(b, "JPEG", quality=60)
    return b.getvalue()


def _png_header(w, h):
    def chunk(t, d):
        return _struct.pack(">I", len(d)) + t + d + _struct.pack(">I", _zlib.crc32(t + d))
    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", _struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", _zlib.compress(b"\0" * 64)) + chunk(b"IEND", b""))


# the query [0,1,0,0] is vid01@300's picture
check("scenes: text still ranks the picture after the split",
      _refs(client.get("/api/t/scenes?q=a+mug&literal=1"))[:1], ["vid01@300.00"])

_sim = client.get("/api/t/scenes/similar?ref=vid01@0.00")
# vid01@5 is the SAME moment as the frame asked about (inside the 60 s window);
# vid02@10 is the real answer
check("similar: the frame's own moment is left out, the look-alike leads",
      (_sim.status_code, _sim.json()["like"], _refs(_sim)[:1],
       [r for r in _refs(_sim) if r.startswith("vid01@0") or r.startswith("vid01@5")]),
      (200, "vid01@0.00", ["vid02@10.00"], []))
_near = client.get("/api/t/scenes/similar?ref=vid01@3").json()
check("similar: a time between frames reads the nearest frame, and shows it",
      (_near["like"], _near["frame"]),
      ("vid01@5.00", media_mod.frame_url(cfg, "t", "vid01", 5.0, 5.0)))
_nokf = store.upsert_content(Content(
    id=None, type="episode", external_id="vid-noframes", title="No frames",
    extent=60.0, extent_unit="seconds", uri="u://nf"))
check("similar: unknown content, content with no frames, and a bad ref",
      [client.get(f"/api/t/scenes/similar?ref={r}").status_code
       for r in ("nosuch@1", "vid-noframes@1", "not-a-ref")], [404, 404, 422])
check("similar: no picture was encoded for any of it", _pe.pictures, [])

_ok = client.post("/api/t/scenes/image", content=_jpeg(64, 36),
                  headers={"content-type": "image/jpeg"})
check("image: a picture ranks the frames, one per moment",
      (_ok.status_code, _refs(_ok)[:2]), (200, ["vid01@0.00", "vid02@10.00"]))
check("image: the engine was handed the configured pixel ceiling",
      _pe.pictures[-1][1], 16_000_000)
check("image: the margin is the lead of the best moment over the next, in z",
      _ok.json()["margin"],
      round(_ok.json()["results"][0]["z"] - _ok.json()["results"][1]["z"], 2))

_n = len(_pe.pictures)
check("image: a body that is not a picture type is refused before reading",
      client.post("/api/t/scenes/image", content=b"x",
                  headers={"content-type": "text/plain"}).status_code, 415)
# the DECLARED length is over the cap and the body is ten bytes: only the
# Content-Length check can refuse this one
check("image: a declared length over the cap is refused before reading",
      client.post("/api/t/scenes/image", content=b"x" * 10,
                  headers={"content-type": "image/jpeg",
                           "content-length": "5000"}).status_code, 413)


def _chunks():
    for _ in range(10):
        yield b"x" * 1000


# a generator body goes out chunked, with no Content-Length: only the count of
# what arrived can refuse it
_chunked = client.post("/api/t/scenes/image", content=_chunks(),
                       headers={"content-type": "image/png"})
check("image: an undeclared body is counted as it arrives, and refused",
      _chunked.status_code, 413)
# the route's own refusal, by its words: otherwise an empty body still ends 422,
# from the decoder, after an admission and an engine call
_empty = client.post("/api/t/scenes/image", content=b"",
                     headers={"content-type": "image/png"})
check("image: an empty body is refused",
      (_empty.status_code, _empty.json()["detail"]),
      (422, "no picture in the request body"))
check("image: none of those reached the engine", len(_pe.pictures), _n)
_big = client.post("/api/t/scenes/image", content=_png_header(6000, 4000),
                   headers={"content-type": "image/png"})
check("image: a header over the pixel ceiling is refused, and says why",
      (_big.status_code, _big.json()["detail"]),
      (422, "the picture is 6000x4000, over the 16,000,000 pixel limit"))

# a machine without the headroom refuses at once, with Retry-After
public_mod._lane = serving_mod.ImageLane(1, 0.2, allowance=100, reserve=1000,
                                         memory=lambda: 500)
_short = client.post("/api/t/scenes/image", content=_jpeg(64, 36),
                     headers={"content-type": "image/jpeg"})
check("image: short of memory is a 503 that says when to come back",
      (_short.status_code, _short.headers.get("retry-after"),
       public_mod._lane.refused), (503, "5", {"busy": 0, "memory": 1}))
public_mod._lane = None


async def _lane_cases():
    """Slots bound concurrency, memory is read per admission and AFTER the slot is
    won, and a memory refusal gives its slot back.
    """
    free = {"now": 10_000}
    lane = serving_mod.ImageLane(1, 0.05, allowance=100, reserve=1000,
                                 memory=lambda: free["now"])
    first = await lane.enter()
    second = await lane.enter()            # the only slot is taken
    lane.leave()
    free["now"] = 1050                     # 1050 - 100 < 1000
    third = await lane.enter()
    free["now"] = 10_000
    fourth = await lane.enter()            # the refusal released its slot
    lane.leave()
    return (first, second, third, fourth, lane.refused)


check("lane: a slot, then busy, then memory, and the refusal frees its slot",
      _asyncio.run(_lane_cases()),
      (None, "busy", "memory", None, {"busy": 1, "memory": 1}))
_avail = serving_mod.available_memory()
check("lane: this machine reports a headroom", isinstance(_avail, int) and _avail > 0, True)

serving.state["engine"] = _saved_engine
cfg.raw.pop("public", None)
public_mod._lane = None

# The Recap reads, in a workspace of their own so nothing planted here moves
# another check's counts.
client.post("/api/workspaces", headers=ADMIN, json={"slug": "recap", "name": "Recap"})
_rs = serving.resolve("recap").store


def _rc_content(ext, when, extent=3600.0):
    return _rs.upsert_content(Content(id=None, type="episode", external_id=ext, title=f"T {ext}",
                                      published_at=when, extent=extent, extent_unit="seconds",
                                      uri=f"u://{ext}"))


_ra = _rc_content("rec-a", "2026-09-01")
_rcc = _rc_content("rec-c", "2026-09-04")
_rd = _rc_content("rec-d", "2026-09-05")
_rb = _rc_content("rec-b", "2026-09-07T20:00:00Z")      # the last day, with a time on it
_rm = _rc_content("rec-m", "2026-09-03")                  # members-only, in the range
_rs.set_entitlement(_rm, "members")
_rx = _rc_content("rec-x", "2026-09-04")                  # banned, in the range
_rs.exclude_content(_rx, "test")
_rlate = _rc_content("rec-late", "2026-09-08")            # the day after the range
_ro = _rc_content("rec-o", "2026-08-20")
_ro2 = _rc_content("rec-o2", "2025-01-01")
_ro3 = _rc_content("rec-o3", "2024-01-01")
_rmo = _rc_content("rec-mo", "2026-01-01")                # members-only, before the range
_rs.set_entitlement(_rmo, "members")

# rec-a: two stretches read and labelled, a summary citing each, three voices
_rc_run = _rs.start_run("readings", _ra)
_rs.replace_divisions(_ra, [
    {"locator_type": "seconds", "start_pos": 0.0, "end_pos": 600.0, "idx": 0, "title": "One", "origin": "chapter"},
    {"locator_type": "seconds", "start_pos": 600.0, "end_pos": 1200.0, "idx": 1, "title": "Two", "origin": "chapter"}],
    _rc_run)
_rs.add_readings(_ra, [
    {"locator_type": "seconds", "start_pos": 0.0, "end_pos": 600.0,
     "reading": "Alice opens the show (t=100) with the news.", "basis": "speech", "model": "m", "material": "x"},
    {"locator_type": "seconds", "start_pos": 600.0, "end_pos": 1200.0,
     "reading": "Bob argues about the eels (t=700) at length.", "basis": "speech", "model": "m", "material": "x"}],
    _rc_run)
_rs.finish_run(_rc_run, "done")
_rc_r1, _rc_r2 = sorted(_rs.readings_for(_ra), key=lambda r: r["start_pos"])
_rc_lab = _rs.start_run("section_activities", _ra)
_rs.replace_section_activities(_ra, [
    {"reading_id": _rc_r1["id"], "locator_type": "seconds", "start_pos": 0.0, "end_pos": 600.0,
     "version": "v9", "activities": [{"activity": "serious", "evidence": "the news"},
                                     {"activity": "story", "evidence": "opens the show"}]},
    {"reading_id": _rc_r2["id"], "locator_type": "seconds", "start_pos": 600.0, "end_pos": 1200.0,
     "version": "v9", "activities": [{"activity": "argument", "evidence": "argues"}]}], _rc_lab)
# a label from an older version: never shown. Written raw, since a relabel clears
# the span it writes
_rs.conn.execute(
    "INSERT INTO observation(workspace_id, content_id, locator_type, start_pos, end_pos, modality,"
    " evidence_type, evidence, text, produced_by_run_id)"
    " VALUES(?, ?, 'seconds', 600.0, 1200.0, 'analysis', 'section_activity', ?, 'serious', ?)",
    (_rs.workspace_id, _ra, json.dumps({"evidence": "the eels", "version": "v8",
                                        "reading_id": _rc_r2["id"]}), _rc_lab))
_rs.conn.commit()
_rs.replace_observations(_ra, [Observation(
    id=None, content_id=_ra, locator_type="seconds", start_pos=0.0, end_pos=3600.0,
    modality="analysis", evidence_type="content_summary", text="Alice and Bob on eels.",
    evidence={"version": "v1", "model": "m", "line": "Alice and Bob on eels.", "points": [
        {"text": "The news.", "evidence": "with the news", "reading_id": _rc_r1["id"], "t": 100.0},
        {"text": "The eels.", "evidence": "about the eels", "reading_id": _rc_r2["id"], "t": 700.0}]},
    produced_by_run_id=_rc_lab)], modality="analysis", run_id=_rc_lab, evidence_type="content_summary")
_rs.finish_run(_rc_lab, "done")
_rc_seg = _rs.start_run("transcribe", _ra)
_rs.replace_segments(_ra, [
    Segment(id=None, content_id=_ra, locator_type="seconds", start_pos=0.0, end_pos=300.0, text="hello all", produced_by_run_id=_rc_seg),
    Segment(id=None, content_id=_ra, locator_type="seconds", start_pos=100.0, end_pos=200.0, text="me too", produced_by_run_id=_rc_seg),
    Segment(id=None, content_id=_ra, locator_type="seconds", start_pos=650.0, end_pos=900.0, text="the eels", produced_by_run_id=_rc_seg)],
    _rc_seg)
_rs.finish_run(_rc_seg, "done")
_rc_segs = {s.text: s.id for s in _rs.iter_segments(_ra)}
_rs.add_assertions([
    Assertion(id=None, entity_id=_rs.entity_id("Alice", "person"), role="speaker", method="human",
              observation_id=_rc_segs["hello all"], confidence=1.0, needs_review=False, produced_by_run_id=_rc_seg),
    # the machine is unsure of this one, so the public surface does not say it
    Assertion(id=None, entity_id=_rs.entity_id("Unsure Guy", "person"), role="speaker", method="voiceprint",
              observation_id=_rc_segs["me too"], confidence=0.5, needs_review=True, produced_by_run_id=_rc_seg),
    Assertion(id=None, entity_id=_rs.entity_id("Bob", "person"), role="speaker", method="human",
              observation_id=_rc_segs["the eels"], confidence=1.0, needs_review=False, produced_by_run_id=_rc_seg)])
cfg.raw["section_activities"] = {"version": "v9", "instruction": "", "labels": [
    {"name": "serious", "definition": "A sincere discussion of something heavy.", "offered": True},
    {"name": "argument", "definition": "A back-and-forth disagreement.", "offered": True},
    {"name": "story", "definition": "A narrated sequence of events.", "offered": False}]}

_rc_sum = client.get("/api/recap/summaries?from=2026-09-01&to=2026-09-07")
_rc_body = _rc_sum.json()
check("recap summaries: the range's contents oldest first, the last day's evening in, banned and the next day out, "
      "members-only counted and not listed",
      (_rc_sum.status_code, [x["external_id"] for x in _rc_body.get("content") or []],
       _rc_body.get("count"), _rc_body.get("members_only")),
      (200, ["rec-a", "rec-c", "rec-d", "rec-b"], 4, 1))
check("recap summaries: the operator sees the members-only one listed, and nothing held back",
      (lambda b: ([x["external_id"] for x in b["content"]], b["members_only"]))(
          client.get("/api/recap/summaries?from=2026-09-01&to=2026-09-07", headers=ADMIN).json()),
      (["rec-a", "rec-m", "rec-c", "rec-d", "rec-b"], 0))
_rc_a = (_rc_body.get("content") or [{}])[0]
check("recap summaries: each point carries its reading's OFFERED labels under the current version, and the settled "
      "names heard in that reading's span",
      _rc_a.get("summary"),
      {"version": "v1", "line": "Alice and Bob on eels.", "points": [
          {"text": "The news.", "t": 100.0, "ref": "rec-a@100.00", "activities": ["serious"],
           "heard": [{"name": "Alice", "at": 0.0}]},
          {"text": "The eels.", "t": 700.0, "ref": "rec-a@700.00", "activities": ["argument"],
           "heard": [{"name": "Bob", "at": 650.0}]}]})
check("recap summaries: the cast is who was heard most, settled only, and the band is the detail's",
      (_rc_a.get("cast"), _rc_a.get("activities"), _rc_a.get("duration"), _rc_a.get("title")),
      ([{"name": "Alice", "minutes": 5.0}, {"name": "Bob", "minutes": 4.2}],
       client.get("/api/recap/content/rec-a").json()["activities"], 3600.0, "T rec-a"))
check("recap summaries: ...and that band is the offered labels only, stretch by stretch",
      _rc_a.get("activities"),
      [{"start": 0.0, "end": 600.0, "activities": ["serious"]},
       {"start": 600.0, "end": 1200.0, "activities": ["argument"]}])
check("recap summaries: a content with no summary says null, with an empty cast and band",
      [(x["summary"], x["cast"], x["activities"]) for x in _rc_body["content"][1:]],
      [(None, [], [])] * 3)
check("recap summaries: a range is refused with its reason: backwards, over 62 days, a date that is not one",
      [(lambda r: (r.status_code, r.json().get("detail")))(client.get(f"/api/recap/summaries?{q}"))
       for q in ("from=2026-09-08&to=2026-09-01", "from=2026-07-01&to=2026-09-01",
                 "from=20260901&to=2026-09-07", "from=2026-02-30&to=2026-03-01")],
      [(422, "`from` (2026-09-08) is after `to` (2026-09-01)"),
       (422, "a range covers at most 62 days, and 2026-07-01 to 2026-09-01 is 63"),
       (422, "`from` must be a date written YYYY-MM-DD, not '20260901'"),
       (422, "`from` must be a date written YYYY-MM-DD, not '2026-02-30'")])
check("recap summaries: 62 days counted with both ends is allowed",
      client.get("/api/recap/summaries?from=2026-07-02&to=2026-09-01").status_code, 200)

# Kinds are the workspace's own words.
_rc_derive = _rs.start_run("describe", _ra)
_rs.finish_run(_rc_derive, "done")


def _rc_node(slug, kind, status="published"):
    return _rs.upsert_lore_node({"slug": slug, "kind": kind, "name": slug.replace("-", " ").title(),
                                 "status": status})


def _rc_ref(node, content, at, quote=None, derived=False):
    _rs.add_lore_ref({"node_id": node, "content_id": content, "start_pos": at, "end_pos": at + 30.0,
                      "quote": quote, "method": "phrase" if derived else "authored",
                      "produced_by_run_id": _rc_derive if derived else None})


# fresh: first seen in the range, 2 of 2 -> 2 * 1 * 1.5 = 3.0; its members-only
# ref before the range counts nowhere, or it would be 2 of 3 and not fresh
_n_fresh = _rc_node("fresh-bit", "bit")
_rc_ref(_n_fresh, _ra, 120.0, "the bit is born")
_rc_ref(_n_fresh, _rcc, 40.0)
_rc_ref(_n_fresh, _rmo, 10.0, "members only")
# old: 3 of 4 -> 2.598; a phrase quote comes first, the authored one is chosen;
# its members-only ref in the range is not a fourth
_n_old = _rc_node("old-thread", "thing")
_rc_ref(_n_old, _ra, 50.0, "a phrase found", derived=True)
_rc_ref(_n_old, _rcc, 300.0, "a reader wrote this")
_rc_ref(_n_old, _rd, 10.0, derived=True)
_rc_ref(_n_old, _rm, 10.0, "members")
_rc_ref(_n_old, _ro, 10.0)
# evergreen: 3 of 6 -> 2.121; a banned episode's ref is not a fourth
_n_ever = _rc_node("evergreen", "thing")
for _c in (_ra, _rcc, _rb, _ro, _ro2, _ro3):
    _rc_ref(_n_ever, _c, 5.0)
_rc_ref(_n_ever, _rx, 5.0)
# never threads: one episode, a draft, a person, a place; a sponsor unless asked
_n_one = _rc_node("one-off", "thing")
_rc_ref(_n_one, _ra, 5.0)
_rc_ref(_n_one, _ro, 5.0)
_n_draft = _rc_node("draft-thread", "thing", status="draft")
_n_person = _rc_node("a-person", "person")
_n_place = _rc_node("a-place", "place")
_n_ad = _rc_node("ad-read", "sponsor")
for _n in (_n_draft, _n_person, _n_place, _n_ad):
    for _c in (_ra, _rcc, _rd):
        _rc_ref(_n, _c, 1.0)
# a thread only through a members-only episode: the public sees one episode
_n_mem = _rc_node("members-thing", "thing")
_rc_ref(_n_mem, _ra, 5.0)
_rc_ref(_n_mem, _rm, 5.0)

_rc_lr = client.get("/api/recap/lore/running?from=2026-09-01&to=2026-09-07")
_rc_lb = _rc_lr.json()
check("lore running: ranked by eps_in * sqrt(eps_in / all_eps), x1.5 first seen inside; people, places, sponsors, "
      "drafts and one-episode nodes left out",
      (_rc_lr.status_code, [(n["slug"], n["eps_in"], n["all_eps"], n["fresh"], n["score"])
                            for n in _rc_lb.get("nodes") or []], _rc_lb.get("count")),
      (200, [("fresh-bit", 2, 2, True, 3.0), ("old-thread", 3, 4, False, 2.598),
             ("evergreen", 3, 6, False, 2.121)], 3))
_rc_old = next((n for n in _rc_lb.get("nodes") or [] if n["slug"] == "old-thread"), {})
check("lore running: a node's days say which carry a ref a reader wrote, and its quote is the first authored one",
      (_rc_old.get("days"), _rc_old.get("quote"), _rc_old.get("first_seen")),
      ([{"date": "2026-09-01", "authored": False}, {"date": "2026-09-04", "authored": True},
        {"date": "2026-09-05", "authored": False}],
       {"text": "a reader wrote this", "ref": "rec-c@300.00"}, "2026-08-20"))
check("lore running: sponsors on request, and `limit` cuts the list after the count",
      (lambda b: ([n["slug"] for n in b["nodes"]], b["count"]))(
          client.get("/api/recap/lore/running?from=2026-09-01&to=2026-09-07&sponsors=true&limit=2").json()),
      (["ad-read", "fresh-bit"], 4))
check("lore running: the operator counts the members-only episodes, so members-thing is a thread and fresh-bit is not fresh",
      (lambda b: sorted((n["slug"], n["eps_in"], n["all_eps"], n["fresh"]) for n in b["nodes"]))(
          client.get("/api/recap/lore/running?from=2026-09-01&to=2026-09-07", headers=ADMIN).json()),
      [("evergreen", 3, 6, False), ("fresh-bit", 2, 3, False), ("members-thing", 2, 2, True),
       ("old-thread", 4, 5, False)])
check("lore running: the range is refused as /summaries refuses it",
      (lambda r: (r.status_code, r.json().get("detail")))(
          client.get("/api/recap/lore/running?from=2026-09-08&to=2026-09-01")),
      (422, "`from` (2026-09-08) is after `to` (2026-09-01)"))
cfg.raw.pop("section_activities", None)

# One claim reads each workspace's ledger and failures once, whatever it plans, and
# the contents its fetch plan asks about in one list, not one each (#44).
_new44 = [store.upsert_content(Content(id=None, type="video", external_id=f"want44-{i}", title=f"W {i}",
                                       uri=f"https://www.youtube.com/watch?v=w44{i:08d}")) for i in range(6)]
client.post("/api/t/requests", headers=ADMIN, json={"capabilities": ["keyframes"], "content_ids": _new44})
_stores44 = {id(w.store): w.store for w in serving.known_workspaces()}
_calls44: dict = {}
_saved44 = []
for _st in _stores44.values():
    for _name in ("completed_runs", "failed_runs", "get_content"):
        _real = getattr(_st, _name)
        _saved44.append((_st, _name, _real))
        def _counted(*a, _real=_real, _name=_name, **k):
            _calls44[_name] = _calls44.get(_name, 0) + 1
            return _real(*a, **k)
        setattr(_st, _name, _counted)
# Asked for what nothing here can use, so the claim plans engine work, finds none,
# and goes on to plan a fetch for the contents that want their bytes.
_parts44b = []
_real44b = dispatch_mod._report_slow
dispatch_mod._report_slow = lambda total, spent, reads, answer: _parts44b.append(set(spent))
try:
    _job44 = client.post("/api/dispatch/claim", headers=ENGINE,
                         json={"capabilities": ["document_text"], "sources": ["youtube"]})
finally:
    dispatch_mod._report_slow = _real44b
    for _st, _name, _real in _saved44:
        setattr(_st, _name, _real)
_n44 = len(_stores44)
check("a claim reads each workspace's run ledger and failures once, and does not read the contents it plans for one by one",
      (_calls44.get("completed_runs", 0) <= _n44, _calls44.get("failed_runs", 0) <= _n44,
       _calls44.get("get_content", 0) <= 2, "t fetch planning" in (_parts44b or [set()])[0]),
      (True, True, True, True))
if _job44.status_code == 200 and _job44.json().get("run_id"):
    client.post(f"/api/dispatch/t/jobs/{_job44.json()['run_id']}/fail", headers=ENGINE, json={"error": "cleanup"})

# Borrowing another workspace's gallery (#57), through its route.
from src.models import Embedding as _Emb57  # noqa: E402
import numpy as np  # noqa: E402
_p57 = store.entity_id("Borrowed Person")
store.set_gallery_override(_p57, True)
store.add_embeddings([_Emb57(id=None, entity_id=_p57, modality="voice", model="ecapa-voxceleb", dim=3,
                             vec=np.array([0.0, 1.0, 0.0], dtype="float32").tobytes(),
                             produced_by_run_id=store.start_run("build_prints", None))])
_b57 = lambda body, h=ADMIN: client.post("/api/new-ws/admin/gallery/borrow", headers=h, json=body)
check("borrow: an operator's action, from a workspace that exists, never its own, in modalities that have prints",
      [_b57({"from": "t"}, {}).status_code, _b57({"from": "new-ws"}).status_code, _b57({"from": "nope-at-all"}).status_code,
       _b57({"from": "t", "modalities": ["smell"]}).status_code, _b57({"from": "t", "modalities": []}).status_code],
      [401, 422, 404, 422, 422])
_r57 = _b57({"from": "t", "modalities": ["voice"]})
_here57 = serving.resolve("new-ws").store
check("borrow: the source's gallery copied here, forced in, and attribution named as what comes next",
      (_r57.status_code, {k: _r57.json()[k] for k in ("from", "people", "prints", "refused")},
       [(e.name, e.gallery_override) for e in _here57.get_entities() if e.name == "Borrowed Person"],
       len(_here57.entity_vectors("voice")), "attribute" in _r57.json()["next"]),
      (200, {"from": "t", "people": 1, "prints": {"voice": 1}, "refused": []}, [("Borrowed Person", True)], 1, True))

serving.state.clear()
serving._workspaces.clear()
store.close()
tmp.cleanup()

print(f"\n{PASS} passed, {FAIL} failed")
sys.exit(1 if FAIL else 0)
