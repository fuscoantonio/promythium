"""Moment traits, runnable without a network:

    ./venv/bin/python tests/test_moment_traits.py

A trait is the team's own word for a kind of moment; a moment trait is a
stretch of about a minute judged to carry one. Covered in the order the work
flows: the trait rules, stretches, serving, the stage, the agent, the engine's
judge, and the routes.
"""
import json
import pathlib
import re
import sys
import tempfile
import urllib.request as _ur

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from src import config as config_mod  # noqa: E402
from src import dispatch as dispatch_mod  # noqa: E402
from src import management as management_mod  # noqa: E402
from src import moment as moment_mod  # noqa: E402
from src import moment_traits as mt  # noqa: E402
from src import public as public_mod  # noqa: E402
from src import serving  # noqa: E402
from src.adapters.sqlite_store import SqliteStore  # noqa: E402
from src.agent import Agent  # noqa: E402
from promythium_engine.capabilities import analysis as analysis_mod  # noqa: E402
from promythium_engine.config import AnalysisConfig  # noqa: E402
from promythium_engine.types import MomentTraits, StretchTraits, TraitHit, as_jsonable  # noqa: E402
from src.models import Collection, Content, Observation, Segment  # noqa: E402
from src.stages import moment_traits as stage  # noqa: E402
from src.stages.section_activities import _norm  # noqa: E402

PASS = FAIL = 0


def check(name, got, want):
    global PASS, FAIL
    if got == want:
        PASS += 1
    else:
        FAIL += 1
        print(f"  FAIL {name}\n       got  {got!r}\n       want {want!r}")


def refused(fn, *args):
    try:
        fn(*args)
    except ValueError as exc:
        return str(exc)
    return None


T = {"slug": "deranged", "name": "Deranged conversation", "definition": "Unhinged, and agreed with."}
C = {"slug": "controversial", "name": "Controversial speech", "definition": "Hateful, in earnest."}

check("a trait is kept as the judge reads it, without how a client draws it",
      mt.check_traits([{**T, "short": "Deranged", "color": "red"}]),
      [{"slug": "deranged", "name": "Deranged conversation", "definition": "Unhinged, and agreed with."}])
check("a slug that is not URL-safe is refused", bool(refused(mt.check_traits, [{**T, "slug": "Der!"}])), True)
check("a slug declared twice is refused", "declared twice" in (refused(mt.check_traits, [T, T]) or ""), True)
check("a trait without a definition is refused",
      bool(refused(mt.check_traits, [{**T, "definition": " "}])), True)
v = mt.version([T])
check("the version names the prompt it was asked with", v.startswith(mt.PROMPT_VERSION + ":"), True)
check("the version moves with a definition", mt.version([{**T, "definition": "other"}]) != v, True)
check("...and not with a colour the judge never sees", mt.version([{**T, "color": "#FF0000"}]), v)
check("...nor with the order traits are listed in", mt.version([T, C]), mt.version([C, T]))

LINES = [{"t": 10.0, "who": "A", "text": "Lucky Strike, which by the way,"},
         {"t": 14.0, "who": "B", "text": "is the god Loki."},
         {"t": 70.0, "who": "A", "text": "Do you know who owns the cigarette companies?"}]
st = mt.stretches(LINES, 120.0)
check("stretches overlap by half and skip a minute with no words",
      [(s["start"], s["end"], len(s["lines"])) for s in st],
      [(0.0, 60.0, 2), (30.0, 90.0, 1), (60.0, 120.0, 1)])
check("a quote across two lines is placed at the first",
      mt.place("which by the way, is the god Loki", LINES, _norm)["t"], 10.0)
check("a quote not in the lines is placed nowhere", mt.place("the god Thor", LINES, _norm), None)

kept, why = mt.keep([TraitHit("deranged", 5, "a brand is a god", "is the god Loki."),
                     TraitHit("deranged", 2, "barely", "Lucky Strike"),
                     TraitHit("spicy", 5, "not declared", "Lucky Strike"),
                     TraitHit("deranged", 4, "made up", "the god Thor")],
                    LINES[:2], 120.0, {"deranged"}, _norm)
check("only a declared trait, at heat 3 to 5, quoting the stretch, is kept",
      ([(k["trait"], k["heat"], k["start"], k["end"], k["who"]) for k in kept], why),
      ([("deranged", 5, 11.0, 56.0, "B")], {"unknown": 1, "cool": 1, "unquoted": 1}))


def H(trait, heat, start):
    return {"trait": trait, "heat": heat, "start": float(start), "end": float(start) + 45, "why": "w",
            "quote": "q", "who": None, "signals": ["said"]}


got = mt.select([H("deranged", 4, 100), H("deranged", 5, 120), H("deranged", 5, 700),
                 H("controversial", 3, 105)], 480.0)
check("one per trait per place (the hotter stays), then at most one per 240 s per trait, wildest first",
      [(m["trait"], m["heat"], m["start"]) for m in got],
      [("deranged", 5, 120.0), ("deranged", 5, 700.0), ("controversial", 3, 105.0)])
check("two judgements of one trait 20 s apart are one moment, the hotter, even with room to spare",
      [(m["heat"], m["start"]) for m in mt.select([H("deranged", 4, 100), H("deranged", 5, 120)], 4800.0)],
      [(5, 120.0)])
got = mt.select([H("deranged", 5, s) for s in (0, 100, 200, 300)], 480.0)
check("the cap keeps the earliest of equally hot moments", [m["start"] for m in got], [0.0, 100.0])


class R:
    def __init__(self, etype, start, end, ev, text="w"):
        self.evidence_type, self.start_pos, self.end_pos, self.evidence, self.text = etype, start, end, ev, text


rows = [R(mt.STRETCH, 0, 60, {"version": v}),
        R(mt.HIT, 11, 56, {"trait": "deranged", "heat": 5, "quote": "q", "stretch": [0, 60]}),
        R(mt.HIT, 70, 115, {"trait": "gone", "heat": 5, "quote": "q", "stretch": [60, 120]})]
got = mt.public("vid", rows, 600.0, moment_mod.ref)
check("served: ready, a ref every surface links, and every trait stored: which to show is the client's (#33)",
      (got["status"], sorted((m["ref"], m["trait"]) for m in got["moments"])),
      ("ready", [("vid@11.00", "deranged"), ("vid@70.00", "gone")]))
check("never judged is not_asked", mt.public("vid", [], 600.0, moment_mod.ref)["status"], "not_asked")
check("a stored hit with no judged stretch beside it is not a judgement",
      mt.public("vid", rows[1:2], 600.0, moment_mod.ref)["status"], "not_asked")
check("judged and found nothing is ready with nothing; a whole-list mark from before names no slugs",
      mt.public("vid", rows[:1], 600.0, moment_mod.ref),
      {"external_id": "vid", "status": "ready", "traits": [], "moments": []})

U = {"slug": "weird", "name": "Weird on screen", "definition": "Odd, on screen."}
W = {"slug": "late", "name": "Added later", "definition": "Never asked of this one."}
per = [R(mt.STRETCH, 0, 60, {"traits": {"weird": "v1:old", "gone": "v1:x"}}), R(mt.STRETCH, 30, 90, {"version": v})]
check("analysed: every slug a stretch was judged for, at any version, sorted, and those of a moment found",
      mt.public("vid", per + rows[1:2], 600.0, moment_mod.ref)["traits"], ["deranged", "gone", "weird"])
check("analysed: nothing judged, nothing asked", mt.public("vid", [], 600.0, moment_mod.ref)["traits"], [])

tmp = tempfile.TemporaryDirectory()
db = pathlib.Path(tmp.name) / "t.db"
cfg = config_mod.Config(
    store=config_mod.StoreConfig(url=f"sqlite:///{db}", media_dir=tmp.name),
    search=config_mod.SearchConfig(backend="fts5", index="segments"),
    raw={"admin": {"token": "atok"}, "dispatch": {"token": "dtok"}, "service": {"poll_s": 1}, "ingest": {}, "media": {},
         "search": {}, "frames": {"interval_s": 5},
         "embed": {"model": "sentence-transformers/all-MiniLM-L6-v2"}})
store = SqliteStore(str(db), workspace="r")
cid = store.upsert_content(Content(id=None, type="video", external_id="vid", title="V",
                                   extent=120.0, extent_unit="seconds", uri="u://v"))
_seg = store.start_run("segment", cid)
store.replace_segments(cid, [Segment(id=None, content_id=cid, locator_type="seconds",
                                     start_pos=ln["t"], end_pos=ln["t"] + 3, text=ln["text"],
                                     produced_by_run_id=_seg) for ln in LINES], run_id=_seg)
store.finish_run(_seg, "done")
content = store.find_content_by_external_id("vid")

# the request's own traits (#33): promythium keeps no list to fall back on
P = {"traits": [T]}
check("a request that carries no traits is handed nothing", stage.payload(store, cfg, content), {})
p = stage.payload(store, cfg, content, params=P)
check("the payload: every stretch with words, its ref, and the traits as asked",
      ([(i["idx"], i["ref"], i["frames"]) for i in p["items"]], p["traits"], p["version"]),
      ([(0, "0.00:60.00", []), (1, "30.00:90.00", []), (2, "60.00:120.00", [])],
       [{"slug": "deranged", "name": "Deranged conversation", "definition": "Unhinged, and agreed with."}],
       {"deranged": mt.trait_version(T)}))
from src import storage as _storage  # noqa: E402
_old_signed = _storage.signed_url
_storage.signed_url = lambda key, expires_s=3600, from_bucket=None, content_type=None: f"https://get/{key}"
store.set_workspace_metadata({"private": True})
check("a private workspace's frames reach the judge as signed links, never public ones",
      stage.payload(store, cfg, content, params=P)["items"][0]["frames"],
      ["https://get/frames/r/vid/000004.jpg", "https://get/frames/r/vid/000010.jpg"])
store.set_workspace_metadata({"private": None})
_storage.signed_url = _old_signed
check("...a stretch is shown to the judge as [t=N] lines",
      p["items"][0]["text"].splitlines()[0], "[t=10] Speaker: Lucky Strike, which by the way,")
check("a video is judged in the engine's default frame, with no medium named", "medium" in p, False)

# a recording with no picture (#51): the same stretches, its words alone, in the audio frame
from src import scheduler as _sched  # noqa: E402
_aid = store.upsert_content(Content(id=None, type="audio", external_id="rec", title="R",
                                    extent=120.0, extent_unit="seconds", uri="u://r"))
_aseg = store.start_run("segment", _aid)
store.replace_segments(_aid, [Segment(id=None, content_id=_aid, locator_type="seconds",
                                      start_pos=ln["t"], end_pos=ln["t"] + 3, text=ln["text"],
                                      produced_by_run_id=_aseg) for ln in LINES], run_id=_aseg)
store.finish_run(_aseg, "done")
# private, where a video's frames would be signed links: a recording still has none
_storage.signed_url = lambda key, expires_s=3600, from_bucket=None, content_type=None: f"https://get/{key}"
store.set_workspace_metadata({"private": True})
_ap = stage.payload(store, cfg, store.find_content_by_external_id("rec"), params=P)
store.set_workspace_metadata({"private": None})
_storage.signed_url = _old_signed
check("a recording's stretches go with no frames, in the audio frame",
      ([(i["ref"], i["frames"]) for i in _ap["items"]], _ap.get("medium")),
      ([("0.00:60.00", []), ("30.00:90.00", []), ("60.00:120.00", [])], "audio"))
check("audio can be judged for traits, after its transcript alone; a video still waits for its frames, a document for its text",
      (_sched.viable("trait_findings", "audio"), _sched.after_for("moment_traits", "audio"),
       _sched.after_for("moment_traits", "episode"), _sched.after_for("moment_traits", "text")),
      (True, ("segment",), ("segment", "frames"), ("read_document",)))


def result(items, failed=(), frames=2):
    body = as_jsonable(MomentTraits(items=tuple(items), model="m1", elapsed_s=0.1,
                                    failed=tuple(failed), frames=frames))
    return {**body, "version": p["version"], "refs": {str(i["idx"]): i["ref"] for i in p["items"]}}


logs = []
_r1 = store.start_run("moment_traits", cid)
stage.persist(store, cfg, content, _r1, result([
    StretchTraits(0, (TraitHit("deranged", 5, "a brand is a god", "is the god Loki."),
                      TraitHit("deranged", 4, "invented", "the god Thor")), "0.00:60.00")]),
    log=logs.append)
check("a persist keeps the verbatim judgement and marks the stretch judged",
      sorted((r.evidence_type, r.start_pos) for r in stage.stored(store, content)),
      [("stretch", 0.0), ("trait", 11.0)])
check("...and says what it dropped", "1 dropped as unquoted" in logs[-1], True)
check("the next payload leaves the judged stretch out",
      [i["ref"] for i in stage.payload(store, cfg, content, params=P)["items"]], ["30.00:90.00", "60.00:120.00"])

store.finish_run(_r1, "done")
_r2 = store.start_run("moment_traits", cid)
stage.persist(store, cfg, content, _r2, result([StretchTraits(2, (), "60.00:120.00")],
              failed=[(1, "RuntimeError: gemini refused the prompt (SAFETY)")]), log=logs.append)
content = store.find_content_by_external_id("vid")
check("a later pass keeps what an earlier one kept",
      sorted((r.evidence_type, r.start_pos) for r in stage.stored(store, content)),
      [("stretch", 0.0), ("stretch", 60.0), ("trait", 11.0)])
check("a refused stretch is recorded and never handed over again",
      (stage.refused(content), stage.payload(store, cfg, content, params=P)), ({(30.0, 90.0)}, {}))

store.finish_run(_r2, "done")
_r3 = store.start_run("moment_traits", cid)
try:
    stage.persist(store, cfg, content, _r3,
                  result([], failed=[(0, "RuntimeError: analyzer endpoint x answered 429: quota")]))
    _raised = None
except RuntimeError as exc:
    _raised = str(exc)
store.finish_run(_r3, "failed")
check("a pass that judged nothing is a failure, in the analyzer's own words",
      bool(_raised and "answered 429" in _raised), True)

_r4 = store.start_run("moment_traits", cid)
try:
    stage.persist(store, cfg, content, _r4, result([], failed=[(0, "TimeoutError: the endpoint took too long")]))
    _raised = None
except RuntimeError as exc:
    _raised = str(exc)
store.finish_run(_r4, "failed")
check("...and so is one whose only failure is an ordinary one",
      bool(_raised and _raised.startswith("judged none of 1")), True)

check("a trait asked for the first time makes every stretch due again, except the refused one",
      [i["ref"] for i in stage.payload(store, cfg, content, params={"traits": [T, C]})["items"]], ["0.00:60.00", "60.00:120.00"])

# Per trait: a mark names each trait's version, so adding or editing one trait
# re-buys that trait only, and a request may ask for some traits.
_legacy = Observation(id=None, content_id=cid, locator_type="seconds", start_pos=0, end_pos=60,
                      modality=mt.MODALITY, evidence_type=mt.STRETCH,
                      evidence={"version": mt.version([T])})
check("a mark made over the whole list still counts for its traits after one is added",
      mt.done_traits(_legacy, mt.check_traits([T, C])), {"deranged"})
check("...and for none when a trait it was made under has been edited since",
      mt.done_traits(_legacy, mt.check_traits([{**T, "definition": "changed"}, C])), set())
check("a request's traits are the traits themselves, not slugs to look up in a list",
      refused(mt.check_params, {"traits": ["nope"]}),
      "moment_traits.traits are the traits themselves, each {slug, name, definition}, not their slugs: promythium keeps no list of traits")
check("...a non-empty list of them", bool(refused(mt.check_params, {"traits": []})), True)
check("...each with a definition to judge by", bool(refused(mt.check_params, {"traits": [{"slug": "x", "name": "X"}]})), True)

content = store.find_content_by_external_id("vid")
check("asking only for traits already judged hands over nothing",
      stage.payload(store, cfg, content, params={"traits": [T]}), {})
p = stage.payload(store, cfg, content, params={"traits": [C]})
check("asking for the new trait hands over only it, on every stretch it lacks",
      ([i["ref"] for i in p["items"]], [t["slug"] for t in p["traits"]], p["version"]),
      (["0.00:60.00", "60.00:120.00"], ["controversial"], {"controversial": mt.trait_version(C)}))
_r5 = store.start_run("moment_traits", cid)
stage.persist(store, cfg, content, _r5, result([
    StretchTraits(0, (TraitHit("controversial", 4, "said in earnest", "is the god Loki."),), "0.00:60.00")]))
store.finish_run(_r5, "done")
_marks = stage.done_by_stretch(stage.stored(store, content), mt.check_traits([T, C]))
check("judging one trait keeps the other's moments on the same stretch",
      sorted((r.evidence.get("trait"), r.start_pos) for r in stage.stored(store, content)
             if r.evidence_type == mt.HIT),
      [("controversial", 11.0), ("deranged", 11.0)])
check("...and the stretch's mark now names both",
      sorted(_marks.get((0.0, 60.0), {})), ["controversial", "deranged"])
check("a trait sent with new words is due again on its stretches, alone",
      sorted(stage.done_by_stretch(stage.stored(store, content),
                                   mt.check_traits([T, {**C, "definition": "Hateful, said in earnest."}])).get((0.0, 60.0), {})),
      ["deranged"])

from src import scheduler as _sch  # noqa: E402
_req = {"params": {"moment_traits": {"traits": [T]}}, "created_at": "2026-10-08 10:00:00"}
check("a request with params is satisfied only by a run at or after it",
      (_sch.Scheduler._satisfied_for(_req, "2026-10-08 09:59:59", "moment_traits"),
       _sch.Scheduler._satisfied_for(_req, "2026-10-08 10:00:00", "moment_traits"),
       _sch.Scheduler._satisfied_for(_req, "", "moment_traits")),
      (False, True, False))
check("...whatever the store's time format (a Postgres offset)",
      _sch.Scheduler._satisfied_for({**_req, "created_at": "2026-10-08 10:00:00+00:00"},
                                    "2026-10-08 09:59:59", "moment_traits"), False)
check("a capability named in rerun is satisfied only by a run at or after the request",
      (_sch.Scheduler._satisfied_for({"params": {"rerun": ["keyframes"]}, "created_at": "2026-10-08 10:00:00"},
                                     "2026-10-08 09:00:00", "keyframes"),
       _sch.Scheduler._satisfied_for({"params": {"rerun": ["keyframes"]}, "created_at": "2026-10-08 10:00:00"},
                                     "2026-10-08 09:00:00", "transcription")),
      (False, True))
check("rerun may name only what the request asks for, its dependencies included",
      (refused(_sch.validate_request, ["moment_traits"], {"rerun": ["faces"]}),
       _sch.validate_request(["moment_traits"], {"rerun": ["keyframes"]})[1]),
      ("rerun names capabilities this request does not ask for: faces", {"rerun": ["keyframes"]}))
check("...while one without params is satisfied by any past run, as before",
      _sch.Scheduler._satisfied_for({"created_at": "2026-10-08 10:00:00"},
                                    "2026-10-01 00:00:00", "moment_traits"), True)

ag = object.__new__(Agent)
ag.media_dir = pathlib.Path(tmp.name) / "pull"
fetched, seen_by_engine = [], {}


def _fake_fetch(url, dest):
    fetched.append(url)
    dest.write_bytes(b"\xff\xd8jpeg")


class _Eng:
    def moment_traits(self, items, traits, instruction=None, medium=None):
        seen_by_engine["frames"] = [[pathlib.Path(f).exists() for f in i["frames"]] for i in items]
        return MomentTraits(items=(), model="m", elapsed_s=0.0, frames=0)


ag.engine, ag._fetch_frame = _Eng(), _fake_fetch
_old_cw = _storage.can_write
_storage.can_write = lambda: True
ag._upload_via_host = lambda kind, dest, job: "through the host"
ag.log = lambda *a, **k: None
check("an agent holding its own storage key still sends a private workspace's images through the host",
      ag._upload_artifacts("frames", "r/vid", pathlib.Path(tmp.name), job={"private": True}), "through the host")
_storage.can_write = _old_cw
body = ag._moment_traits({"run_id": 7}, {"items": [
    {"idx": 0, "text": "x", "frames": ["https://cdn/a.jpg", "https://cdn/b.jpg"], "ref": "0.00:60.00"},
    {"idx": 1, "text": "y", "frames": ["https://cdn/b.jpg"], "ref": "30.00:90.00"}],
    "traits": [T], "version": "v1:x"})
check("the agent fetches each frame once and hands the engine paths that exist",
      (fetched, seen_by_engine["frames"]), (["https://cdn/a.jpg", "https://cdn/b.jpg"], [[True, True], [True]]))
check("...echoes the version and the refs back, and leaves no frames behind",
      (body["version"], body["refs"], (ag.media_dir / "traits-7").exists()),
      ("v1:x", {"0": "0.00:60.00", "1": "30.00:90.00"}, False))
ag2 = object.__new__(Agent)
for bad in ("http://cdn/a.jpg", "file:///etc/passwd"):
    try:
        Agent._fetch_frame(ag2, bad, pathlib.Path(tmp.name) / "x.jpg")
        _why = None
    except ValueError as exc:
        _why = str(exc)
    check(f"a frame address that is not https or the host's own is refused: {bad[:10]}", bool(_why), True)
_calls = []
ag2._download = lambda path, dest: _calls.append(path)
Agent._fetch_frame(ag2, "/api/r/frame/vid/15", pathlib.Path(tmp.name) / "y.jpg")
check("a path on the host goes through the agent's own download", _calls, ["/api/r/frame/vid/15"])
_sent = {}


class _Resp:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self, *a):
        return b""


_real = _ur.urlopen
_ur.urlopen = lambda req, timeout=None: (_sent.update(headers=dict(req.headers)), _Resp())[1]
try:
    Agent._fetch_frame(ag2, "https://cdn.example/f.jpg", pathlib.Path(tmp.name) / "z.jpg")
finally:
    _ur.urlopen = _real
check("a frame on the public asset host is fetched with no credentials",
      sorted(k.lower() for k in _sent["headers"]), ["user-agent"])


class _Judge(analysis_mod.HttpAnalyzer):
    def __init__(self, answers):
        self.config, self.answers, self.calls = AnalysisConfig(model="m", concurrency=1), list(answers), []

    def _complete(self, system, user, schema, images=()):
        self.calls.append((user, list(images)))
        nxt = self.answers.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return json.dumps(nxt)


frame = pathlib.Path(tmp.name) / "f.jpg"
frame.write_bytes(b"\xff\xd8img")
j = _Judge([{"traits": [{"trait": "deranged", "heat": 5, "why": "w", "quote": "q"},
                        {"trait": "deranged", "heat": 4, "why": "again", "quote": "q"},
                        {"trait": "spicy", "heat": 5, "why": "w", "quote": "q"},
                        {"trait": "controversial", "heat": 9, "why": "w", "quote": "q"}]}])
out = j.moment_traits([{"idx": 4, "text": "[t=1] A: q", "frames": [str(frame), "/missing.jpg"], "ref": "r"}],
                      [T, C])
check("the judge keeps a trait asked for once, at heat 1 to 5, and drops the rest",
      [(h.trait, h.heat) for h in out.items[0].traits], [("deranged", 5)])
check("...sends the frames that exist as images and counts them",
      (j.calls[0][1], out.frames, out.items[0].ref), ([b"\xff\xd8img"], 1, "r"))
j = _Judge([RuntimeError("analyzer endpoint x answered 402: balance"), {"traits": []}])
out = j.moment_traits([{"idx": 0, "text": "a"}, {"idx": 1, "text": "b"}], [T])
check("after an account answer nothing more is sent",
      (len(j.calls), [w.split(":")[0] for _, w in out.failed]), (1, ["RuntimeError", "not sent"]))

g = analysis_mod.GeminiAnalyzer(AnalysisConfig(backend="gemini", model="gemini-2.5-flash"))
check("a text-only Gemini request has exactly one text part, as before images existed",
      g.request_body("s", "u", {"type": "object"})["contents"][0]["parts"], [{"text": "u"}])
check("an image rides as an inline JPEG part after the text",
      g.request_body("s", "u", {"type": "object"}, [b"img"])["contents"][0]["parts"][1],
      {"inline_data": {"mime_type": "image/jpeg", "data": "aW1n"}})
# no temperature from Gemini 3 on: ignored there, refused by later models
check("a Gemini 3 request carries no sampling parameters",
      [k for k in ("temperature", "topP", "topK")
       if k in analysis_mod.GeminiAnalyzer(AnalysisConfig(backend="gemini", model="gemini-3.8-flash"))
       .request_body("s", "u", {"type": "object"})["generationConfig"]], [])
check("a Gemini 2.x request keeps its temperature",
      g.request_body("s", "u", {"type": "object"})["generationConfig"].get("temperature"), 0.0)
check("a call with images asks for medium resolution by default",
      g.request_body("s", "u", {"type": "object"}, [b"img"])["generationConfig"].get("mediaResolution"),
      "MEDIA_RESOLUTION_MEDIUM")
check("a text-only call sends no media resolution",
      "mediaResolution" in g.request_body("s", "u", {"type": "object"})["generationConfig"], False)
check("set empty, the model's own default",
      "mediaResolution" in analysis_mod.GeminiAnalyzer(AnalysisConfig(backend="gemini", model="m", media_resolution=""))
      .request_body("s", "u", {"type": "object"}, [b"img"])["generationConfig"], False)
check("and another level when set",
      analysis_mod.GeminiAnalyzer(AnalysisConfig(backend="gemini", model="m", media_resolution="low"))
      .request_body("s", "u", {"type": "object"}, [b"img"])["generationConfig"]["mediaResolution"], "MEDIA_RESOLUTION_LOW")

serving.state.clear()
serving._workspaces.clear()
serving.forget_privacy()
serving.state.update(cfg=cfg, root=store, log=lambda m: None)
app = FastAPI()
app.include_router(management_mod.router)
app.include_router(management_mod.workspace_router)
app.include_router(public_mod.router)
app.include_router(dispatch_mod.router)
client = TestClient(app)
ADMIN = {"X-Promythium-Token": "atok"}

check("promythium keeps no trait list: nothing writes one (#33)",
      client.put("/api/r/admin/traits", headers=ADMIN, json={"traits": [T]}).status_code in (404, 405), True)
store.set_workspace_metadata({"traits": mt.check_traits([T])})
check("...and a list held from before is read back once, for a client to import",
      [t["slug"] for t in client.get("/api/r/traits").json()["traits"]], ["deranged"])
got = client.get("/api/r/content/vid/moment_traits").json()
check("a video's moment traits are served from what the stage stored, every trait it judged",
      (got["status"], [(m["start"], m["trait"], m["heat"]) for m in got["moments"]]),
      ("ready", [(11.0, "deranged", 5), (11.0, "controversial", 4)]))

# The write key: one workspace, the routes that act inside it, nothing else.
check("a write key is minted by the admin token only",
      client.post("/api/workspaces/r/write-key").status_code, 401)
WRITE = {"X-Promythium-Token": client.post("/api/workspaces/r/write-key", headers=ADMIN).json()["write_key"]}
check("it reads its workspace",
      client.get("/api/r/traits", headers=WRITE).status_code, 200)
check("...but not an admin-only route there",
      client.post("/api/r/admin/entitlement", headers=WRITE,
                  json={"external_ids": ["vid"], "entitlement": "members"}).status_code, 401)
client.post("/api/workspaces", headers=ADMIN, json={"slug": "o", "name": "Other"})
check("...nor anything in another workspace",
      client.get("/api/o/requests", headers=WRITE).status_code, 401)
client.post("/api/workspaces/r/private", headers=ADMIN)
check("it reads its workspace when that is private, where no key gets a 404",
      (client.get("/api/r/traits", headers=WRITE).status_code, client.get("/api/r/traits").status_code),
      (200, 404))
client.delete("/api/workspaces/r/private", headers=ADMIN)

caps = {c["name"]: c for c in client.get("/api/r/capabilities", headers=WRITE).json()["capabilities"]}
check("the catalogue says what is paid and what it implies",
      (caps["trait_findings"]["paid"], caps["transcription"]["paid"], caps["face_vectors"]["implies"]),
      (True, False, ["faces"]))
check("...and which content each applies to",
      ("episode" in caps["keyframes"]["applies_to"], "book" in caps["keyframes"]["applies_to"]), (True, False))

_ask = {"capabilities": ["moment_traits"], "content_ids": [cid],
        "params": {"moment_traits": {"traits": [C]}}}
check("a request naming traits by slug alone is refused at the door",
      client.post("/api/r/requests", headers=WRITE,
                  json={**_ask, "params": {"moment_traits": {"traits": ["controversial"]}}}).status_code, 422)
check("...and so is one asking for moment traits with no traits at all",
      client.post("/api/r/requests", headers=WRITE, json={**_ask, "params": {}}).status_code, 422)
_est = {c["name"]: c for c in client.post("/api/r/requests/estimate", headers=WRITE, json=_ask)
        .json()["capabilities"]}["trait_findings"]
_left = len(stage.pending(store, store.find_content_by_external_id("vid"), {"traits": [C]})[1])
check("the estimate counts the stretches still lacking the asked traits, unpriced by default",
      (_est["contents"], _est["units"], _est["unit"], _est["usd"]), (1, float(_left), "stretch", None))
cfg.raw.setdefault("costs", {})["moment_traits"] = {"usd_per_unit": 0.5}
check("...and prices them where the deployment says what one costs",
      {c["name"]: c for c in client.post("/api/r/requests/estimate", headers=WRITE, json=_ask)
       .json()["capabilities"]}["trait_findings"]["usd"], _left * 0.5)
cfg.raw["costs"]["moment_traits"] = {"usd_per_unit": None}
check("...and counts nothing for a trait every stretch already has",
      {c["name"]: c for c in client.post("/api/r/requests/estimate", headers=WRITE,
                                         json={**_ask, "params": {"moment_traits": {"traits": [T]}}})
       .json()["capabilities"]}["trait_findings"]["units"], 0.0)
_nolen = store.upsert_content(Content(id=None, type="video", external_id="nolen", title="N",
                                      extent=None, uri="u://n"))
_unk = client.post("/api/r/requests/estimate", headers=WRITE,
                   json={**_ask, "content_ids": [_nolen]}).json()
check("a video with no transcript and no known length is not free: its cost is unknown",
      ({c["name"]: c for c in _unk["capabilities"]}["trait_findings"]["units"],
       {c["name"]: c for c in _unk["capabilities"]}["trait_findings"]["usd"], _unk["unknown"]),
      (None, None, ["trait_findings"]))
check("an estimate creates nothing", client.get("/api/r/requests", headers=WRITE).json(), [])
_rid = client.post("/api/r/requests", headers=WRITE,
                   json={"capabilities": ["keyframes"], "content_ids": [cid]}).json()["request_id"]
check("a request shows each video's capabilities and their state",
      [w["capabilities"] for w in client.get(f"/api/r/requests/{_rid}", headers=WRITE).json()["works"]],
      [{"keyframes": "pending"}])
# Media a client manages (#17): a state each, what has run, rename, delete, tidy.
import types as _types  # noqa: E402
from src import catalog as _catalog  # noqa: E402
from src import acquisition as _acq  # noqa: E402
_reading = store.upsert_source("https://www.youtube.com/watch?v=readingnow1", "work", "episode")
_broken = store.upsert_source("https://www.youtube.com/watch?v=brokenlink1", "work", "episode")
store.source_drained(_broken, "Video unavailable")
store.upsert_content(Content(id=None, type="video", external_id="covered", title="C", uri="https://example.org/c",
                             metadata={"thumbnail": "https://img.example.org/c.jpg"}))
store.upsert_content(Content(id=None, type="video", external_id="plaincover", title="P",
                             metadata={"thumbnail": "javascript:alert(1)"}))
_lib = client.get("/api/r/media", headers=WRITE).json()
check("media: a cover is the one its source gave, a web address only, and none otherwise",
      {m["external_id"]: m["cover"] for m in _lib["media"] if m["external_id"] in ("covered", "plaincover", "nolen")},
      {"covered": "https://img.example.org/c.jpg", "plaincover": None, "nolen": None})
check("...and the content's own page says the same",
      client.get("/api/r/content/covered").json()["cover"], "https://img.example.org/c.jpg")
store.upsert_content(Content(id=None, type="video", external_id="tubed", title="T",
                             uri="https://www.youtube.com/watch?v=tubed", extent=60.0, extent_unit="seconds"))
check("a content's own address at any second is a pattern from its host, and none for one with no host",
      (client.get("/api/r/content/tubed").json()["link_at"], client.get("/api/r/content/covered").json()["link_at"]),
      ("https://youtu.be/tubed?t={t}", None))
_held = client.post("/api/r/collections", headers=WRITE, json={"title": "Covers"}).json()["id"]
client.patch("/api/r/media/covered", headers=WRITE, json={"collection_id": _held})
check("...and so does a collection's cover",
      [x["cover"] for c in client.get("/api/r/collections", headers=WRITE).json()["collections"] if c["id"] == _held for x in c["cover"]],
      ["https://img.example.org/c.jpg"])
client.patch("/api/r/media/covered", headers=WRITE, json={"collection_id": None})
_states = {m["external_id"]: (m["state"], m["kind"], m["origin"]) for m in _lib["media"]}
check("media: each has a state, a kind and an origin (a request waits on vid's frames)",
      (_states["vid"], _states["nolen"]), (("processing", "video", "link"), ("unprocessed", "video", "link")))
check("media: a link not read yet is reading, one that could not be read has failed, with why",
      sorted((l["external_id"], l["state"], l["error"]) for l in _lib["links"]),
      [("brokenlink1", "failed", "Video unavailable"), ("readingnow1", "reading", None)])
_ran = client.get("/api/r/media/vid/processing", headers=WRITE).json()["capabilities"]
check("media: what has run on one, what a request waits for, and what never ran",
      (_ran["trait_findings"], _ran["keyframes"], _ran["faces"]), ("done", "pending", "never"))
client.patch("/api/r/media/vid", headers=WRITE, json={"title": "The team's name"})
_catalog.admit(store, {"content_type": "video"}, None, _types.SimpleNamespace(
    external_id="vid", title="The source's name", published_at=None, duration_s=120.0,
    uri="u://v", metadata={"channel": "x"}, content_type=None))
check("media: a name the team chose survives the catalogue reading the link again",
      (store.find_content_by_external_id("vid").title,
       (store.find_content_by_external_id("vid").metadata or {}).get(_catalog.TITLE_SET)),
      ("The team's name", True))
check("media: ...and the periodic re-read does not rename it either",
      _catalog.realign(store, _types.SimpleNamespace(external_id="vid", title="Again the source's",
                                                     availability=None),
                       {"vid": (cid,)}, log=lambda m: None), [])
from src import purge as _purge  # noqa: E402
_cw, _pc = _storage.can_write, _purge.purge_content
_storage.can_write = lambda: True
_purge.purge_content = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("bucket refused"))
_refused = client.delete("/api/r/media/nolen", headers=WRITE)
_storage.can_write, _purge.purge_content = _cw, _pc
check("media: when storage refuses to remove the files, nothing is deleted and it says so",
      (_refused.status_code, store.find_content_by_external_id("nolen") is not None), (502, True))
_nolen_src = store.upsert_source("u://n", "work", "video")
store.source_drained(_nolen_src, None)
_said, _quiet = [], serving.state["log"]
serving.state["log"] = _said.append
_del = client.delete("/api/r/media/nolen", headers=WRITE)
serving.state["log"] = _quiet
check("media: a delete says how long each step took, so a slow one names its step (#31)",
      [re.sub(r"=\d+", "=n", m) for m in _said if m.startswith("[media] nolen: deleted")],
      ["[media] nolen: deleted, ms files=n search=n rows=n links=n"])
check("media: deleting one removes it and the link that would read it again",
      (_del.status_code, store.find_content_by_external_id("nolen"),
       _nolen_src in [x["id"] for x in store.list_sources()]), (200, None, False))
check("media: a link that never became a media is deleted on its own",
      (client.delete(f"/api/r/links/{_reading}", headers=WRITE).status_code,
       _reading in [x["id"] for x in store.list_sources()]), (200, False))
with store.conn:
    store.conn.execute("UPDATE source SET added_at='2026-01-01 00:00:00' WHERE id=?", (_broken,))
_fresh_broken = store.upsert_source("https://www.youtube.com/watch?v=brokentoday", "work", "episode")
store.source_drained(_fresh_broken, "Video unavailable")
store.upsert_content(Content(id=None, type="video", external_id="wasreadonce", title="R",
                             uri="https://www.youtube.com/watch?v=wasreadonce"))
_reread = store.upsert_source("https://www.youtube.com/watch?v=wasreadonce", "work", "episode")
store.source_drained(_reread, "Sign in to confirm you're not a bot")
with store.conn:
    store.conn.execute("UPDATE source SET added_at='2026-01-01 00:00:00' WHERE id=?", (_reread,))
from src.adapters.sources import build as _build_sources  # noqa: E402
check("tidy: a link unreadable for a day is forgotten, one failing today is kept, "
      "and one whose video was read is kept whatever a re-read says",
      (_catalog.forget_unreadable(store, _build_sources(cfg), log=lambda m: None),
       sorted(x["id"] for x in store.list_sources() if x["id"] in (_broken, _fresh_broken, _reread))),
      (1, sorted([_fresh_broken, _reread])))
_parts = pathlib.Path(tempfile.mkdtemp())
(_parts / "old.mp4.part").write_bytes(b"x")
(_parts / "live.mp4.part").write_bytes(b"x")
import os as _os_p  # noqa: E402
_os_p.utime(_parts / "old.mp4.part", (0, 0))
check("tidy: a partial upload left by a dead service goes, one being written stays",
      (_acq.remove_partials(_parts, log=lambda m: None), sorted(p.name for p in _parts.iterdir())),
      (1, ["live.mp4.part"]))

# Collections (#21): a team makes them, files media in them, and deleting one
# keeps its media.
check("collections: only through the write key",
      client.post("/api/r/collections", json={"title": "x"}).status_code, 401)
_made = client.post("/api/r/collections", headers=WRITE, json={"title": "  Pitch  "})
_coll = _made.json()["id"]
_n = len(store.content_collections())
_cl = lambda: client.get("/api/r/collections", headers=WRITE).json()
check("collections: one is made with its title trimmed, empty, and every media is unfiled",
      (_made.status_code, [(x["title"], x["kind"], x["count"]) for x in _cl()["collections"] if x["id"] == _coll],
       _cl()["unfiled"]),
      (201, [("Pitch", None, 0)], _n))
_kinded = client.post("/api/r/collections", headers=WRITE, json={"title": "Batch", "kind": "  delivery "}).json()["id"]
check("collections: a kind is the caller's word, kept as given; none is assumed",
      [x["kind"] for x in _cl()["collections"] if x["id"] == _kinded], ["delivery"])
_filed = client.patch("/api/r/media/vid", headers=WRITE, json={"collection_id": _coll})
check("collections: a media is filed in one, and the cover shows it",
      (_filed.json()["collection_id"], [(x["count"], [m["external_id"] for m in x["cover"]])
                                        for x in _cl()["collections"] if x["id"] == _coll], _cl()["unfiled"]),
      (_coll, [(1, ["vid"])], _n - 1))
_ids = lambda q: [m["external_id"] for m in client.get(f"/api/r/media?collection={q}", headers=WRITE).json()["media"]]
check("collections: the list narrows to one collection, or to the unfiled",
      (_ids(_coll), "vid" in _ids("none"), len(_ids("none"))), (["vid"], False, _n - 1))
check("collections: renaming the media keeps it filed",
      client.patch("/api/r/media/vid", headers=WRITE, json={"title": "Filed and renamed"}).json()["collection_id"], _coll)
client.post("/api/workspaces", headers=ADMIN, json={"slug": "o2", "name": "Other two"})
_alien = SqliteStore(str(db), workspace="o2").upsert_collection(
    Collection(id=None, title="Theirs", kind="team"))
check("collections: another workspace's collection is refused, and the media stays where it was",
      (client.patch("/api/r/media/vid", headers=WRITE, json={"collection_id": _alien}).status_code,
       store.find_content_by_external_id("vid").collection_id), (404, _coll))
check("collections: an empty change is refused",
      client.patch("/api/r/media/vid", headers=WRITE, json={}).status_code, 422)
check("collections: renamed",
      (client.patch(f"/api/r/collections/{_coll}", headers=WRITE, json={"title": "Pitch ideas"}).status_code,
       [x["title"] for x in _cl()["collections"] if x["id"] == _coll]), (200, ["Pitch ideas"]))
_gone = client.delete(f"/api/r/collections/{_coll}", headers=WRITE)
check("collections: deleting one keeps its media, unfiled",
      (_gone.status_code, store.find_content_by_external_id("vid").collection_id,
       _coll in [x["id"] for x in _cl()["collections"]], _cl()["unfiled"]),
      (200, None, False, _n))
_two = client.post("/api/r/collections", headers=WRITE, json={"title": "Two"}).json()["id"]
client.patch("/api/r/media/vid", headers=WRITE, json={"collection_id": _two})
check("collections: null unfiles a media",
      client.patch("/api/r/media/vid", headers=WRITE, json={"collection_id": None}).json()["collection_id"], None)

_fr = store.start_run("frames", cid)
store.finish_run(_fr, "done")
# time passes: run times are stored to the second, and a request satisfied by a
# run in its own second would be satisfied by the runs just above
with store.conn:
    store.conn.execute("UPDATE run SET finished_at='2026-01-01 00:00:00' WHERE stage='moment_traits'")
client.post("/api/r/requests", headers=WRITE, json=_ask)
_job = client.post("/api/dispatch/claim", headers={"X-Dispatch-Token": "dtok"},
                   json={"capabilities": ["moment_traits"], "engine": "t"}).json()
check("the engine is handed only the traits the request asked for",
      [[t["slug"] for t in u["input"]["traits"]] for u in _job["units"] if u["capability"] == "trait_findings"],
      [["controversial"]])
client.delete("/api/workspaces/r/write-key", headers=ADMIN)
check("a revoked write key opens nothing",
      client.get("/api/r/requests", headers=WRITE).status_code, 401)

_ar = store.start_run("content_summaries", cid)
store.replace_observations(cid, [Observation(id=None, content_id=cid, locator_type="seconds", start_pos=0,
                                             end_pos=120, modality="analysis", evidence_type="content_summary",
                                             text="s", produced_by_run_id=_ar)],
                           modality="analysis", evidence_types={"content_summary"}, run_id=_ar)
check("an analysis pass leaves them where they were",
      len(client.get("/api/r/content/vid/moment_traits").json()["moments"]), 2)
check("a page of media is counted in one call, as each would be served, unknown ids left out",
      client.get("/api/r/moment_traits/counts?ids=vid,nosuch,vid").json(),
      {"media": {"vid": {"status": "ready", "traits": got["traits"],
                         "counts": {"deranged": 1, "controversial": 1}}}})
check("...and a page is a page",
      client.get("/api/r/moment_traits/counts?ids=" + ",".join(f"x{i}" for i in range(201))).status_code, 422)
client.post("/api/r/admin/entitlement", headers=ADMIN, json={"external_ids": ["vid"], "entitlement": "members"})
check("a members-only content's moment traits are as absent as the content",
      client.get("/api/r/content/vid/moment_traits").status_code, 404)
check("...and is left out of the counts as well",
      client.get("/api/r/moment_traits/counts?ids=vid").json(), {"media": {}})

serving.state.clear()
serving._workspaces.clear()
serving.forget_privacy()
store.close()
tmp.cleanup()

print(f"\n{PASS} passed, {FAIL} failed")
sys.exit(1 if FAIL else 0)
