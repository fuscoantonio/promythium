"""The vision stages, and the images a job leaves behind.

    ./venv/bin/python tests/test_serving.py

Keyframes and crops are served from object storage. What is covered here is
the half that still runs on a real filesystem: the stages reading a remote
bundle instead of a directory, and what the pull loop does with the images a
job leaves in its scratch.
"""
import pathlib
import shutil
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

PASS = FAIL = 0


def check(name, got, want):
    global PASS, FAIL
    if got == want:
        PASS += 1
    else:
        FAIL += 1
        print(f"  FAIL {name}\n       got  {got!r}\n       want {want!r}")


class _Cfg:
    """Only what frames_dir and crops_dir read."""

    def __init__(self, root):
        self._root = root

    def section(self, name):
        return {"frames": {"dir": f"{self._root}/frames"},
                "detect_faces": {"crops_dir": f"{self._root}/crops"},
                }.get(name, {})



# The vision stages from a remote bundle, against a fake store: the stages
# read the bundle instead of the filesystem.
import numpy as np  # noqa: E402

from promythium_engine import (Diarization, ExtractionResult, FaceTrack,  # noqa: E402
                        FaceTracking, FaceVectors, ImageVectors, KeyframeSample,
                        OcrPage, OcrResult, TrackCrop)
from src.stages import REGISTRY  # noqa: E402
from src.stages.base import StageContext  # noqa: E402


class _Store:
    """Only what these five stages touch."""

    def __init__(self, faces=()):
        # the stages put the workspace in the artifact path
        self.workspace_slug = "demo"
        self.observations = []
        self.embeddings = []
        self.labels = []
        self.cleared = []
        self._faces = list(faces)

    def replace_observations(self, content_id, rows, modality=None,
                             run_id=None):
        self.observations = list(rows)
        return [100 + i for i in range(len(rows))]

    def observations_for(self, content_id, modality=None, with_embedding=False):
        return list(self._faces)

    def add_embeddings(self, rows):
        self.embeddings.extend(rows)

    def clear_observation_embeddings(self, content_id, modality):
        self.cleared.append(modality)

    def set_local_labels(self, pairs):
        self.labels.extend(pairs)


class _StageCfg:
    def __init__(self, **sections):
        self._s = sections

    def section(self, name):
        return self._s.get(name, {})


_BUNDLE = ExtractionResult(
    media="/engine/side/ep.mp4",
    keyframes=KeyframeSample(directory="/engine/frames/vid1",
                             files=tuple(f"{i:06d}.jpg" for i in range(1, 7)),
                             interval_s=5.0, elapsed_s=1.0),
    frame_vectors=ImageVectors(
        vectors=np.arange(6 * 4, dtype=np.float32).reshape(6, 4),
        model="siglip2", elapsed_s=1.0),
    # the engine strided by 3, so pages describe files 1 and 4
    ocr=OcrResult(pages=(OcrPage(words=("PUT", "THAT")),
                         OcrPage(words=("ON", "SCREEN"))),
                  model="doctr", elapsed_s=1.0),
    face_tracking=FaceTracking(
        tracks=(FaceTrack(start=0.0, end=2.0, face_box=(1, 2, 3, 4),
                          body_box=(1, 2, 3, 9), trajectory=((0.0, 1, 2, 3, 4),),
                          score_median=0.9, frames=3,
                          crops=(TrackCrop(quality=0.8, time=1.0, image=None),)),),
        frame_width=1920, frame_height=1080, frames_seen=6, sample_fps=1.0,
        model="scrfd", elapsed_s=1.0),
    face_vectors=FaceVectors(vectors=np.arange(3, dtype=np.float32).reshape(1, 3),
                             labels=(0,), model="arcface", elapsed_s=1.0,
                             tracks=(0,)),
    diarization=Diarization(turns=(), pipeline="p", embedder="e", elapsed_s=0.1))


# The engine's OWN OCR stride decides which keyframe each page describes, so
# the agent asks the engine for it rather than assuming this host's config
# agrees.
from src.agent import Agent  # noqa: E402
from promythium_engine.types import as_jsonable  # noqa: E402


class _AgentEngine:
    """Only what Agent._post_results consults."""

    def capabilities(self):
        return {"extractable": [], "config": {"ocr": {"every_n": 3}}}


class _PostingAgent(Agent):
    def __init__(self):
        super().__init__(host_url="http://host", engine=_AgentEngine(),
                         cfg=_StageCfg(), log=lambda m: None)
        self.posted = []

    def _call(self, method, path, payload=None, retries=3):
        self.posted.append((path, payload))
        return {}


_agent = _PostingAgent()
_units = {"ocr": {"run_id": 9, "capability": "ocr"},
          "keyframes": {"run_id": 8, "capability": "keyframes"}}
_agent._post_results({"workspace": "t", "units": list(_units.values())},
                     _units, as_jsonable(_BUNDLE))
_ocr_post = next(p for _path, p in _agent.posted
                 if p and p.get("capability") == "ocr")
check("the agent attaches the ENGINE's stride, not this host's",
      (_ocr_post["result"]["files"], _ocr_post["result"]["every_n"]),
      (["000001.jpg", "000004.jpg"], 3))
_kf_post = next(p for _path, p in _agent.posted
                if p and p.get("capability") == "keyframes")
check("keyframes post before the capabilities that pair onto them",
      [p.get("capability") for _path, p in _agent.posted],
      ["keyframes", "ocr"])


# THE PIXELS MOVE BEFORE THE RESULT IS COLLECTED: with ENGINE_EVICT_ON_COLLECT
# collecting deletes the job scratch, the only copy of the keyframes and crops.
# Asserted as an ORDER, because both orders work until the eviction fires.
class _EvictingEngine(_AgentEngine):
    """Deletes its scratch on collect, exactly as the deployed engine does."""

    def __init__(self, scratch):
        self.scratch = pathlib.Path(scratch)
        self.events = []

    def submit(self, path, capabilities=None, config=None):
        return "job01"

    def status(self, job_id):
        return {"status": "done",
                "result_path": str(self.scratch / "result.json")}

    def collect(self, job_id):
        self.events.append("collect")
        shutil.rmtree(self.scratch, ignore_errors=True)
        return {"scratch": str(self.scratch), "result": {}}


with tempfile.TemporaryDirectory() as _evict_tmp:
    _scratch = pathlib.Path(_evict_tmp) / "job01"
    (_scratch / "frames").mkdir(parents=True)
    (_scratch / "frames" / "000001.jpg").write_bytes(b"pixels")
    _dest_root = pathlib.Path(_evict_tmp) / "data"
    _eng = _EvictingEngine(_scratch)

    class _MovingAgent(_PostingAgent):
        def __init__(self):
            Agent.__init__(self, host_url="http://host", engine=_eng,
                           cfg=_StageCfg(frames={"dir": str(_dest_root / "frames")},
                                         detect_faces={"crops_dir": str(_dest_root / "crops")}),
                           log=lambda m: None)
            self.posted = []

        def _download(self, path, dest):
            pathlib.Path(dest).parent.mkdir(parents=True, exist_ok=True)
            pathlib.Path(dest).write_bytes(b"media")

        def _place_artifacts(self, job, scratch):
            _eng.events.append("place")
            super()._place_artifacts(job, scratch)

    _mover = _MovingAgent()
    _mover.media_dir = pathlib.Path(_evict_tmp) / "pull"
    _mover._extract_job({"workspace": "t",
                         "units": [{"run_id": 5, "capability": "keyframes"}],
                         "media": {"url": "/m", "filename": "ep.mp4"},
                         "artifacts": {"frames": "t/vid1", "crops": "t/vid1"}})
    check("the agent moves the pixels BEFORE collecting the result",
          _eng.events, ["place", "collect"])
    check("...so the keyframes survive the engine's eviction",
          (_dest_root / "frames" / "t" / "vid1" / "000001.jpg").is_file(), True)

# face_vectors pair by TRACK NUMBER, not by position: a track can lose every
# crop to the quality gate, so the result may describe only some tracks.
from src.stages import embed_faces as _embed_faces  # noqa: E402


class _Obs:
    def __init__(self, track, obs_id):
        self.id = obs_id
        self.evidence = {"track": track, "crops": 1}
        self.start_pos, self.end_pos = 0.0, 2.0


class _Content:
    id = 1
    external_id = "vid1"
    title = "ep"
    extent = 30.0


_st = _Store(faces=[(_Obs(0, 50), None, None), (_Obs(1, 51), None, None)])
_embed_faces.persist(
    _st, _StageCfg(embed_faces={"fp16": True}), _Content(), 7,
    as_jsonable(FaceVectors(
        vectors=np.arange(3, dtype=np.float32).reshape(1, 3),
        labels=(4,), model="arcface", elapsed_s=1.0, tracks=(1,))),
    log=lambda m: None)
check("face_vectors pair by track number, not by position",
      (len(_st.embeddings), _st.embeddings[0].observation_id, _st.labels),
      (1, 51, [(51, "FACE_04")]))


print(f"\n{PASS} passed, {FAIL} failed")
sys.exit(1 if FAIL else 0)
