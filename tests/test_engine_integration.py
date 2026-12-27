"""Engine checks that need the core: the engine as this service uses it.

The import blocker and fake model libraries match the engine's own test, so
nothing here needs a GPU or a model download.

Run: python tests/test_engine_integration.py (from the repo root).
"""
import contextlib
import json
import sys
import tempfile
import threading as _thr
import time
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

PASS = FAIL = 0


def check(name, got, want=True):
    global PASS, FAIL
    ok = got == want
    PASS += ok
    FAIL += not ok
    if not ok:
        print(f"FAIL  {name}\n      got:  {got!r}\n      want: {want!r}")


def _raises(fn, needle):
    """True when fn() raises with `needle` in the message: the message is the
    contract, since an operator reads it."""
    try:
        fn()
    except Exception as exc:
        return needle in str(exc)
    return False


# Import discipline: CI installs no torch and no PIL, so a module-scope heavy
# import reachable from promythium_engine or src.stages kills every process
# that only plans or serves. The blocker stays installed for the whole file, so
# a fake that leans on the real library fails loudly.
HEAVY = {"torch", "transformers", "faster_whisper", "pyannote", "doctr",
         "insightface", "sentence_transformers", "PIL", "timm", "batch_face",
         "speechbrain", "onnxruntime"}


class _Blocker:
    # find_spec, not the legacy find_module: 3.12+ never calls the old hook.
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in HEAVY and name.split(".")[0] not in sys.modules:
            raise ImportError(f"module-scope import of {name} -- "
                              f"the engine promises to load this lazily")


sys.meta_path.insert(0, _Blocker())

# Prove the blocker actually fires on this interpreter.
try:
    import torch  # noqa: F401
    print("FAIL  the import blocker is inert -- every discipline check below "
          "is vacuous")
    sys.exit(1)
except ImportError:
    pass

import numpy as np  # noqa: E402

import promythium_engine  # noqa: E402
import promythium_engine.capabilities.diarization as diarization_mod  # noqa: E402
import promythium_engine.capabilities.faces as faces_mod  # noqa: E402
import promythium_engine.capabilities.ocr  # noqa: E402
import promythium_engine.capabilities.text  # noqa: E402
import promythium_engine.capabilities.transcription  # noqa: E402
import promythium_engine.capabilities.visual  # noqa: E402
import promythium_engine.media as media_mod  # noqa: E402
import promythium_engine.server.app  # noqa: E402
import promythium_engine.server.jobs  # noqa: E402
import src.stages  # noqa: E402
from src import extraction  # noqa: E402
from src.config import load  # noqa: E402
from promythium_engine import (Analysis, Diarization, DirectiveResult,  # noqa: E402
                        Engine, EngineConfig, FaceTrack, KeyframeSample,
                        FaceTracking, FaceVectors, ImageVectors, Lane, OcrPage,
                        OcrResult, SpeechTurn, TextVectors, TrackCrop,
                        Transcription, Word, as_jsonable, decode)
from promythium_engine import client as engine_client  # noqa: E402
from promythium_engine.protocols import DEFAULTS, PROTOCOLS  # noqa: E402
from promythium_engine.server.__main__ import config_from_env  # noqa: E402
from src.stages.base import StageContext  # noqa: E402

check("importing the engine and the stages needed no heavy module", True)


# Fake model libraries, inserted after the blocker: sys.modules wins over
# meta_path, so only these names resolve. Each records what it was told.
def _module(name, **attrs):
    mod = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(mod, k, v)
    sys.modules[name] = mod
    return mod


class _FakeTensor:
    def __init__(self, arr):
        self.arr = np.asarray(arr)

    def unsqueeze(self, dim):
        return _FakeTensor(np.expand_dims(self.arr, dim))

    def to(self, device):
        return self

    def squeeze(self):
        return _FakeTensor(np.squeeze(self.arr))

    def cpu(self):
        return self

    def numpy(self):
        return self.arr


_fake_torch = _module(
    "torch",
    from_numpy=lambda a: _FakeTensor(a),
    no_grad=lambda: contextlib.nullcontext(),
    inference_mode=lambda: contextlib.nullcontext(),
    device=lambda s: s,
    cuda=types.SimpleNamespace(is_available=lambda: False),
    backends=types.SimpleNamespace(
        cuda=types.SimpleNamespace(
            matmul=types.SimpleNamespace(allow_tf32=True)),
        cudnn=types.SimpleNamespace(allow_tf32=True)),
)

RECORDED = {}


class _Whisper:
    def __init__(self, model, **kw):
        RECORDED["whisper_init"] = (model, kw)
        RECORDED.setdefault("whisper_builds", []).append(kw)

    def transcribe(self, path, **kw):
        RECORDED["whisper_call"] = (path, kw)
        word = types.SimpleNamespace
        seg1 = types.SimpleNamespace(words=[
            word(word=" Hello ", start=0.0, end=0.4, probability=0.97),
            word(word="   ", start=0.4, end=0.5, probability=0.10),
            word(word="there", start=0.5, end=0.9, probability=None),
        ])
        seg2 = types.SimpleNamespace(words=None)
        return iter([seg1, seg2]), {"info": True}


class _Batched:
    def __init__(self, model):
        RECORDED["whisper_batched"] = type(model).__name__
        self._model = model

    def transcribe(self, path, **kw):
        return self._model.transcribe(path, **kw)


_module("faster_whisper", WhisperModel=_Whisper, BatchedInferencePipeline=_Batched)

_TURNS = [(0.0, 2.0, "SPEAKER_00"),      # long enough to embed
          (2.0, 2.5, "SPEAKER_01"),      # under min_turn_s -> no vector
          (2.5, 22.5, "SPEAKER_00")]     # over embed_max_s -> centre crop


class _Annotation:
    def itertracks(self, yield_label=True):
        for start, end, label in _TURNS:
            seg = types.SimpleNamespace(start=start, end=end,
                                        duration=end - start)
            yield seg, None, label


class _DiarizeOutput:
    """pyannote 4.x wraps results; the capability must unwrap to the
    non-overlapping annotation or the word->speaker lookup breaks."""
    exclusive_speaker_diarization = _Annotation()


class _Pipe:
    def __call__(self, payload):
        RECORDED["pyannote_call"] = {
            "keys": sorted(payload), "sr": payload["sample_rate"],
            "wave_shape": payload["waveform"].arr.shape}
        # as pyannote's fix_reproducibility does: both TF32 flags off,
        # process-global, never restored
        _fake_torch.backends.cuda.matmul.allow_tf32 = False
        _fake_torch.backends.cudnn.allow_tf32 = False
        return _DiarizeOutput()

    def to(self, device):
        RECORDED["pyannote_to"] = device
        return self


class _Pipeline:
    @staticmethod
    def from_pretrained(name, **kw):
        RECORDED["pyannote_init"] = (name, sorted(kw))
        return _Pipe()


_module("pyannote", audio=None)
_module("pyannote.audio", Pipeline=_Pipeline)


class _Ecapa:
    def encode_batch(self, tensor):
        RECORDED.setdefault("ecapa_chunks", []).append(tensor.arr.shape[-1])
        RECORDED.setdefault("ecapa_tf32", []).append(
            _fake_torch.backends.cudnn.allow_tf32)
        return _FakeTensor(np.array([[3.0, 4.0]], dtype=np.float32))

    @classmethod
    def from_hparams(cls, source=None, savedir=None, run_opts=None):
        RECORDED["ecapa_init"] = (source, savedir, run_opts)
        return cls()


_module("speechbrain")
_module("speechbrain.inference")
_module("speechbrain.inference.speaker", EncoderClassifier=_Ecapa)

_module("batch_face", RetinaFace=lambda gpu_id, network: RECORDED.update(
    retinaface=(gpu_id, network)) or (lambda frames, threshold: [[]] * len(frames)))


class _Timm:
    @staticmethod
    def create_model(name, pretrained=None, num_classes=None):
        RECORDED["timm_init"] = (name, pretrained, num_classes)

        class _M:
            def eval(self):
                return self
        return _M()


_module("timm", create_model=_Timm.create_model)


class _AutoModel:
    @staticmethod
    def from_pretrained(name):
        RECORDED["siglip_model"] = name

        class _M:
            def eval(self):
                return self
        return _M()


class _AutoProcessor:
    @staticmethod
    def from_pretrained(name):
        RECORDED["siglip_processor"] = name
        return object()


_module("transformers", AutoModel=_AutoModel, AutoProcessor=_AutoProcessor)


def _ocr_predictor(det_arch=None, reco_arch=None, det_bs=None,
                   pretrained=None, assume_straight_pages=None):
    RECORDED["doctr_init"] = (det_arch, reco_arch, det_bs, pretrained,
                              assume_straight_pages)

    class _M:
        def eval(self):
            return self
    return _M()


_module("doctr")
_module("doctr.models", ocr_predictor=_ocr_predictor)
_module("doctr.io", DocumentFile=None)


class _Sentence:
    _live = 0
    _live_lock = _thr.Lock()

    def __init__(self, name, device=None):
        RECORDED["sentence_init"] = (name, device)
        RECORDED["sentence_inits"] = RECORDED.get("sentence_inits", 0) + 1
        # transformers' meta-device init is process-global, so more than one
        # construction in flight at once is the bug
        with _Sentence._live_lock:
            _Sentence._live += 1
            RECORDED["sentence_peak"] = max(RECORDED.get("sentence_peak", 0), _Sentence._live)
        time.sleep(RECORDED.get("sentence_init_delay", 0.0))
        with _Sentence._live_lock:
            _Sentence._live -= 1

    def encode(self, texts, **kw):
        RECORDED["sentence_call"] = (list(texts), kw)
        return np.ones((len(texts), 4), dtype=np.float32)


_module("sentence_transformers", SentenceTransformer=_Sentence)


host_cfg = load(None)
eng_cfg = extraction.engine_config(host_cfg)
check("bridge: transcription carries the yaml section",
      (eng_cfg.transcription.model, eng_cfg.transcription.device,
       eng_cfg.transcription.compute_type, eng_cfg.transcription.batch_size,
       eng_cfg.transcription.vad_filter, eng_cfg.transcription.beam_size),
      (host_cfg.section("transcribe")["model"], "cuda", "float16", 8, True, 5))
check("bridge: diarization carries pipeline, embedder and the decode guard",
      (eng_cfg.diarization.pipeline, eng_cfg.diarization.embedder,
       eng_cfg.media.max_decode_bytes),
      (host_cfg.section("diarize")["pipeline"],
       host_cfg.section("diarize")["embedder"],
       host_cfg.section("media")["max_decode_bytes"]))
check("bridge: face tracking now carries appearance_min from the file",
      eng_cfg.face_tracking.appearance_min,
      host_cfg.section("detect_faces")["appearance_min"])
check("bridge: keep_crops takes the yaml 6 over the engine default 4",
      eng_cfg.face_tracking.keep_crops, 6)
check("bridge: ocr keeps its cost lever and its gates",
      (eng_cfg.ocr.every_n, eng_cfg.ocr.min_words, eng_cfg.ocr.batch,
       eng_cfg.ocr.det_arch, eng_cfg.ocr.reco_arch),
      (2, 2, 8, "fast_base", "crnn_vgg16_bn"))
check("bridge: text embedding keeps model and batch size",
      (eng_cfg.text.model, eng_cfg.text.batch_size),
      (host_cfg.section("embed")["model"], 128))
check("bridge: fp16 is storage, not extraction -- it must NOT cross",
      [k for k in ("fp16",) if hasattr(eng_cfg.visual, k)], [])

# Stage adapters: given the same capability output, every stage must write the
# expected store rows.
class _Store:
    def __init__(self):
        self.calls = []
        # Set explicitly: __getattr__ would otherwise return a recording closure
        # and the stage would join a function onto a path.
        self.workspace_slug = "demo"

    def __getattr__(self, name):
        def record(*a, **k):
            self.calls.append((name, a, k))
            if name == "replace_observations":
                return list(range(101, 101 + len(a[1])))
            return None
        return record


class _Cfg:
    def __init__(self, sections):
        self._s = sections

    def section(self, name):
        return self._s.get(name, {})


class _EngineFake:
    def __init__(self, **results):
        self.results = results
        self.asked = {}
        self.config = EngineConfig()

    def for_work(self, media_path):
        return self

    def face_vectors(self):
        return self.results.get("face_vectors")

    def keyframe_files(self, local_dir=None):
        if "keyframe_files" in self.results:
            return self.results["keyframe_files"]
        return tuple(sorted(p.name for p in Path(local_dir).glob("*.jpg"))) \
            if local_dir else ()

    def __getattr__(self, name):
        if name not in self.results:
            raise AttributeError(name)

        def call(*a, **k):
            self.asked[name] = (a, k)
            return self.results[name]
        return call


_content = types.SimpleNamespace(id=41, external_id="vid01", title="Ep",
                                 media_path="/media/ep.opus", extent=3600.0,
                                 extent_unit="seconds")

# Results go through the wire (as_jsonable -> json -> decode) on purpose: a
# shape that survives only in-process is not a result.
def _wire(result):
    return json.loads(json.dumps(as_jsonable(result)))


from src.stages import transcribe as transcribe_stage  # noqa: E402

store = _Store()
transcribe_stage.persist(
    store, _Cfg({"transcribe": {}}), _content, 71,
    _wire(Transcription(
        words=(Word(0.0, 0.4, "one", 0.9), Word(0.4, 0.9, "two", None)),
        model="large-v3", elapsed_s=10.0)), log=lambda m: None)
check("transcription persists the same word rows the stage wrote",
      store.calls, [("replace_words",
                     (41, [(0.0, 0.4, "one", 0.9), (0.4, 0.9, "two", None)], 71),
                     {})])

# The embedder name is taken from what the result says ran, not this host's config.
from src.stages import diarize as diarize_stage  # noqa: E402

_vec = np.array([0.6, 0.8], dtype=np.float32)
store = _Store()
diarize_stage.persist(
    store, _Cfg({"diarize": {}}), _content, 72,
    _wire(Diarization(
        turns=(SpeechTurn(0.0, 1.5, "SPEAKER_00", _vec),
               SpeechTurn(1.5, 3.0, "SPEAKER_01", None)),
        pipeline="p", embedder="speechbrain/spkrec-ecapa-voxceleb",
        elapsed_s=5.0)), log=lambda m: None)
_obs_call = store.calls[0]
# run_id fences the write against a lease the stage may no longer hold.
check("diarization replaces voice observations, modality-scoped, "
      "under the run that claimed the unit",
      (_obs_call[0], _obs_call[1][0], _obs_call[2]),
      ("replace_observations", 41, {"modality": "voice", "run_id": 72}))
check("diarization observation rows carry turn geometry and local label",
      [(o.start_pos, o.end_pos, o.local_label, o.modality, o.evidence_type,
        o.produced_by_run_id) for o in _obs_call[1][1]],
      [(0.0, 1.5, "SPEAKER_00", "voice", "diarized_turn", 72),
       (1.5, 3.0, "SPEAKER_01", "voice", "diarized_turn", 72)])
_emb_call = store.calls[1]
check("diarization stores the SHORT embedder name -- the gallery reads it back",
      [(e.observation_id, e.model, e.dim, e.vec) for e in _emb_call[1][0]],
      [(101, "spkrec-ecapa-voxceleb", 2, _vec.tobytes())])

from src.stages import embed as embed_stage  # noqa: E402
from src.stages.base import digest as stages_digest  # noqa: E402


class _SegStore(_Store):
    embedded: set = set()

    def iter_segments(self, content_id):
        seg = types.SimpleNamespace
        return [seg(id=7, text="long enough to embed"), seg(id=8, text="short"),
                seg(id=9, text="already carries a vector")]

    def segments_with_vectors(self, content_id, modality, model):
        self.calls.append(("segments_with_vectors", (content_id, modality, model), {}))
        return set(self.embedded)


_embed_cfg = _Cfg({"embed": {"model": "sentence-transformers/all-MiniLM-L6-v2",
                             "batch_size": 128, "fp16": True}})
_SegStore.embedded = {9}
check("text_vectors payload drops what has no meaning to embed (MIN_CHARS) and "
      "what already has a vector from this model (#529)",
      embed_stage.payload(_SegStore(), _embed_cfg, _content),
      {"segments": [{"id": 7, "text": "long enough to embed"}],
       "encoder": {"model": "sentence-transformers/all-MiniLM-L6-v2"}})
_SegStore.embedded = set()
check("text_vectors payload asks for the model this host searches with",
      _SegStore().segments_with_vectors and
      embed_stage.payload(_SegStore(), _embed_cfg, _content)["segments"][-1]["id"], 9)
_probe = _SegStore()
embed_stage.payload(_probe, _embed_cfg, _content)
check("text_vectors payload skips by the SHORT encoder name (what persist stores)",
      _probe.calls[0][1], (_content.id, "text", "all-MiniLM-L6-v2"))

store = _SegStore()
_tv = np.ones((1, 4), dtype=np.float32)
embed_stage.persist(
    store, _embed_cfg, _content, 73,
    {"vectors": _tv.tolist(),
     "model": "sentence-transformers/all-MiniLM-L6-v2", "elapsed_s": 1.0,
     "segment_ids": [7]}, log=lambda m: None)
check("text_vectors clears its own output before adding -- re-runs must not double",
      [c[0] for c in store.calls],
      ["clear_segment_embeddings", "add_embeddings"])
check("text_vectors clears ONLY the segments this result covers (#529)",
      store.calls[0][2]["segment_ids"], [7])
check("text_vectors stores the short name and casts to fp16 at the row",
      [(e.observation_id, e.model, e.dim, e.vec) for e in store.calls[1][1][0]],
      [(7, "all-MiniLM-L6-v2", 4,
        _tv[0].astype(np.float16).tobytes())])
check("text_vectors clears only THIS model's vectors, so the previous space survives the move (#1177)",
      store.calls[0][2].get("model"), "all-MiniLM-L6-v2")
# The host names the space on every unit; vectors from a node that ran another
# model would sit in a space no query is encoded in, so they are refused.
store = _SegStore()
try:
    embed_stage.persist(
        store, _embed_cfg, _content, 73,
        {"vectors": _tv.tolist(), "model": "BAAI/bge-small-en", "elapsed_s": 1.0,
         "segment_ids": [7]}, log=lambda m: None)
    check("text_vectors refuses vectors from a model the host did not ask for", "accepted", "refused")
except RuntimeError as exc:
    check("text_vectors refuses vectors from a model the host did not ask for",
          ("bge-small-en" in str(exc), "all-MiniLM-L6-v2" in str(exc), store.calls), (True, True, []))
_SegStore.embedded = set()
check("text_vectors payload carries the host's encoder, so the node embeds into THIS space "
      "and the digest moves with the model (#1177)",
      embed_stage.payload(_SegStore(), _embed_cfg, _content).get("encoder"),
      {"model": "sentence-transformers/all-MiniLM-L6-v2"})
_SegStore.embedded = {7, 9}
check("text_vectors payload is EMPTY when nothing is left, so the dispatcher lands `done` "
      "rather than handing over an encoder and no text",
      embed_stage.payload(_SegStore(), _embed_cfg, _content), {})
_SegStore.embedded = set()
_gemma_cfg = _Cfg({"embed": {"model": "google/embeddinggemma-300m", "dims": 512, "batch_size": 128}})
check("text_vectors payload's encoder carries dims and the prefixes only when configured",
      embed_stage.payload(_SegStore(), _gemma_cfg, _content).get("encoder"),
      {"model": "google/embeddinggemma-300m", "dims": 512})
check("two encoders make two payload digests for the same text -- the readings re-embed on a model change",
      stages_digest(embed_stage.payload(_SegStore(), _embed_cfg, _content))
      != stages_digest(embed_stage.payload(_SegStore(), _gemma_cfg, _content)), True)
try:
    embed_stage.persist(_SegStore(), _embed_cfg, _content, 73,
                        {"vectors": _tv.tolist(), "segment_ids": [9999]},
                        log=lambda m: None)
    check("text_vectors refuses a segment id from another content", "accepted",
          "RuntimeError")
except RuntimeError:
    check("text_vectors refuses a segment id from another content", True, True)
try:
    embed_stage.persist(_SegStore(), _embed_cfg, _content, 73,
                        {"vectors": _tv.tolist(), "segment_ids": [7, 8]},
                        log=lambda m: None)
    check("text_vectors refuses a vector/id count mismatch", "accepted",
          "RuntimeError")
except RuntimeError:
    check("text_vectors refuses a vector/id count mismatch", True, True)

# A posted result carries no pixels, so nothing lands on this host's disk.
from src.stages import detect_faces as detect_stage  # noqa: E402

_crop = np.zeros((112, 112, 3), dtype=np.uint8)
_track = FaceTrack(
    start=10.0, end=14.0, face_box=(5, 6, 25, 30), body_box=(0, 6, 40, 110),
    trajectory=((10.0, 5, 6, 25, 30), (11.0, 6, 6, 26, 30)),
    score_median=0.9876, frames=5,
    crops=(TrackCrop(quality=30.0, time=11.25, image=_crop),))
_tracking = FaceTracking(tracks=(_track,), frame_width=1280, frame_height=720,
                         frames_seen=200, sample_fps=1.0, model="mobilenet",
                         elapsed_s=3.0)
with tempfile.TemporaryDirectory() as tmp:
    store = _Store()
    detect_stage.persist(store, _Cfg({"detect_faces": {"crops_dir": tmp}}),
                         _content, 74, _wire(_tracking), log=lambda m: None)
    check("a posted faces result writes NO pixels here",
          sorted(Path(tmp).rglob("*.jpg")), [])
    obs = store.calls[0][1][1][0]
    check("the face observation locator is main's, mocked frame_size and all "
          "the other regressions excluded",
          obs.locator,
          {"bbox": [5, 6, 25, 30], "body": [0, 6, 40, 110],
           "trajectory": [[10.0, 5, 6, 25, 30], [11.0, 6, 6, 26, 30]],
           "frame_size": [1280, 720]})
    check("the face evidence names the track, its crops, and where it is served",
          obs.evidence,
          {"score_median": 0.9876, "frames": 5, "track": 0, "crops": 1,
           # recorded at persist time: the row knows whether the crop reached storage
           "crop_key": "crops/demo/vid01/00000.jpg"})
    store = _Store()
    detect_stage.persist(store, _Cfg({}), _content, 74, None,
                         log=lambda m: None)
    check("a shed faces result (audio-only media) persists nothing",
          store.calls, [])

from src.stages import embed_faces as embed_faces_stage  # noqa: E402


class _FaceStore(_Store):
    def observations_for(self, content_id, modality=None, with_embedding=None):
        obs = types.SimpleNamespace(id=301, evidence={"track": 0, "crops": 1})
        return [(obs, None, None)]


store = _FaceStore()
_fv = np.array([[0.6, 0.8]], dtype=np.float32)
embed_faces_stage.persist(
    store, _Cfg({"embed_faces": {"fp16": True}}), _content, 75,
    _wire(FaceVectors(vectors=_fv, labels=(1,), model="m", elapsed_s=1.0,
                      tracks=(0,))), log=lambda m: None)
_face_calls = [c for c in store.calls if c[0] != "observations_for"]
check("face_vectors clears, adds, then labels -- all three, in order",
      [c[0] for c in _face_calls],
      ["clear_observation_embeddings", "add_embeddings", "set_local_labels"])
row = _face_calls[1][1][0][0]
check("the face vector row is main's: hardcoded tag, obs id, fp16",
      (row.observation_id, row.model, row.dim,
       row.vec == _fv[0].astype(np.float16).tobytes()),
      (301, "vit_tiny_arcface_ms1mv3", 2, True))
check("local labels are FACE_%02d over the same observations",
      _face_calls[2][1][0], [(301, "FACE_01")])
# vectors pairing with no stored track mean the faces result never landed
try:
    embed_faces_stage.persist(
        store, _Cfg({}), _content, 75,
        _wire(FaceVectors(vectors=_fv, labels=(1,), model="m", elapsed_s=1.0,
                          tracks=(99,))), log=lambda m: None)
    check("face_vectors refuses vectors that pair with nothing", "accepted",
          "RuntimeError")
except RuntimeError:
    check("face_vectors refuses vectors that pair with nothing", True, True)

# frame_vectors + ocr: timestamps come from the files list the engine attaches
from src.stages import embed_frames as embed_frames_stage  # noqa: E402
from src.stages import ocr_frames as ocr_stage  # noqa: E402

store = _Store()
_iv = np.eye(4, dtype=np.float32)
embed_frames_stage.persist(
    store, _Cfg({"embed_frames": {"fp16": True}}), _content, 76,
    {"vectors": _iv.tolist(), "model": "google/siglip2-base-patch16-224",
     "elapsed_s": 1.0,
     "files": ["000001.jpg", "000002.jpg", "000003.jpg", "000004.jpg"],
     "interval_s": 5.0}, log=lambda m: None)
frames_obs = store.calls[0][1][1]
check("keyframe observations: (idx-1)*interval, one per parseable stem",
      [(o.start_pos, o.end_pos, o.locator["file"]) for o in frames_obs],
      [(0.0, 5.0, "000001.jpg"), (5.0, 10.0, "000002.jpg"),
       (10.0, 15.0, "000003.jpg"), (15.0, 20.0, "000004.jpg")])
check("keyframe vectors carry the full model id, one row per frame",
      [(e.observation_id, e.model) for e in store.calls[1][1][0]],
      [(101, "google/siglip2-base-patch16-224"),
       (102, "google/siglip2-base-patch16-224"),
       (103, "google/siglip2-base-patch16-224"),
       (104, "google/siglip2-base-patch16-224")])

store = _Store()
ocr_stage.persist(
    store, _Cfg({"ocr_frames": {"min_words": 2}}), _content, 77,
    {"pages": [{"words": ["BREAKING", "NEWS"]}, {"words": ["hi"]}],
     "model": "fast_base+crnn_vgg16_bn", "elapsed_s": 1.0,
     "files": ["000001.jpg", "000003.jpg"], "interval_s": 5.0, "every_n": 2},
    log=lambda m: None)
ocr_obs = store.calls[0][1][1]
check("ocr rows: min_words gate, end_pos spans the SKIPPED frames, "
      "text joined with single spaces",
      [(o.start_pos, o.end_pos, o.text, o.evidence) for o in ocr_obs],
      [(0.0, 10.0, "BREAKING NEWS", {"words": 2})])
check("ocr observations replace under modality text, fenced on the run",
      store.calls[0][2], {"modality": "text", "run_id": 77})


# The analyze stage: nothing lands without a located anchor, nothing auto-accepts.
from promythium_engine import DirectiveResult  # noqa: E402
from src.stages import analyze as analyze_stage  # noqa: E402
from src.stages.analyze import speaker_names  # noqa: E402

check("speaker_names: overlap majority wins, unattributed labels get nothing",
      speaker_names(
          turns=(SpeechTurn(0.0, 10.0, "SPEAKER_00", None),
                 SpeechTurn(10.0, 12.0, "SPEAKER_01", None)),
          spans=[(0.0, 2.0, 7, 0.9), (2.0, 10.0, 8, 0.9)],
          names={7: "Dan", 8: "Elias"}),
      {"SPEAKER_00": "Elias"})


class _AnalyzeStore(_Store):
    def words_for(self, content_id):
        return [(0.0, 0.5, "hello"), (0.5, 1.0, "world")]

    def observations_for(self, content_id, modality="voice",
                         with_embedding=True):
        if modality == "voice":
            obs = types.SimpleNamespace(start_pos=0.0, end_pos=1.0,
                                        local_label="SPEAKER_00")
            return [(obs, None, None)]
        ocr = types.SimpleNamespace(start_pos=5.0, text="LOWER THIRD",
                                    evidence={"words": 2})
        return [(ocr, None, None)]

    def entity_spans(self, content_id, role="speaker", settled_only=False):
        return [(0.0, 1.0, 7, 0.9)]

    def entity_names(self):
        return {7: "Elias Kells"}

    def entity_id(self, name, type="person"):
        return {"Joe Rowan": 41}.get(name, 99)

    def segments_in_range(self, content_id, start_pos, end_pos):
        if start_pos == 120.0:
            return [{"observation_id": 5005}]
        return []


_analysis_result = Analysis(results=(
    DirectiveResult(name="summary", data={"summary": "s", "one_liner": "o"},
                    model="qwen3:14b", elapsed_s=1.0),
    DirectiveResult(name="subjects", data={"subjects": [
        {"name": "Joe Rowan", "kind": "person", "description": "d",
         "evidence": [{"t": 120.0, "quote": "q"}]},
        {"name": "CRISPR", "kind": "concept", "description": "d",
         "evidence": [{"t": 120.0, "quote": "q"}]},
        {"name": "Ghost Guest", "kind": "person", "description": "d",
         "evidence": [{"t": 777.0, "quote": "q"}]}]},
        model="qwen3:14b", elapsed_s=1.0)),
    model="qwen3:14b", context_used=True, elapsed_s=2.0)


_payload = analyze_stage.payload(_AnalyzeStore(), _Cfg({}), _content)
check("analysis payload carries the derived speaker-name context",
      _payload["context"],
      {"title": "Ep", "speakers": {"SPEAKER_00": "Elias Kells"}})
check("analysis payload turns ocr observations into timestamped lines",
      _payload["ocr_lines"], [(5.0, "LOWER THIRD")])
check("analysis payload is empty when there is no transcript",
      analyze_stage.payload(_Store(), _Cfg({}), _content), {})

store = _AnalyzeStore()
analyze_stage.persist(store, _Cfg({}), _content, 91,
                      _wire(_analysis_result), log=lambda m: None)
_wr = {name: (a, k) for name, a, k in store.calls}
_an_call = [c for c in store.calls
            if c[0] == "replace_observations" and c[2].get("modality") == "analysis"]
# Scoped to the directives it writes: readings are 'analysis' observations too.
check("analyze: each directive becomes ONE analysis observation, scoped to the "
      "kinds it writes so it cannot touch the paid readings beside them",
      (len(_an_call), _an_call[0][2]),
      (1, {"modality": "analysis", "run_id": 91,
           "evidence_types": {"summary", "subjects"}}))
check("analyze: the rows carry the directive as evidence_type, the model and "
      "body in evidence, and span the work they were derived from",
      [(o.evidence_type, o.evidence["model"], o.start_pos, o.end_pos,
        o.locator_type)
       for o in _an_call[0][1][1]],
      [("summary", "qwen3:14b", 0.0, 3600.0, "seconds"),
       ("subjects", "qwen3:14b", 0.0, 3600.0, "seconds")])
check("analyze: the body is the directive's own JSON, unwrapped",
      _an_call[0][1][1][0].evidence["body"],
      {"summary": "s", "one_liner": "o"})
check("analyze: llm claims are cleared before being rewritten",
      [c[0] for c in store.calls if "assert" in c[0]],
      ["clear_assertions", "add_assertions"])
_claims = _wr["add_assertions"][0][0]
check("analyze: only ANCHORED person subjects become assertions -- the "
      "concept stays in the record (§9 deferral) and the anchorless one "
      "makes no claim at all",
      [(a.entity_id, a.role, a.method, a.observation_id, a.needs_review)
       for a in _claims],
      [(41, "mentioned", "llm", 5005, True)])



# RemoteEngine against the real server on a real socket, because a shim would
# skip the part under test.
import socket  # noqa: E402
import threading as _threading  # noqa: E402
import time as _time  # noqa: E402

import uvicorn  # noqa: E402

from promythium_engine import EngineClient  # noqa: E402
from promythium_engine.server.app import create_app  # noqa: E402


import os  # noqa: E402

from src import config as config_mod, extraction  # noqa: E402
from src.remote import RemoteEngine  # noqa: E402

CALLS = []


SAW = {}


from promythium_engine import QueryImageRefused  # noqa: E402


class _Counting(Engine):

    def encode_visual_images(self, blobs, max_pixels):
        SAW["image"] = (list(blobs), max_pixels)
        if blobs[0] == b"refuse me":
            raise QueryImageRefused("the picture could not be decoded")
        return np.ones((len(blobs), 3), dtype=np.float32)

    def analyze(self, transcription, diarization=None, ocr=None, context=None):
        SAW["analyze"] = (tuple(w.token for w in transcription.words),
                          None if diarization is None
                          else tuple(t.label for t in diarization.turns),
                          ocr, context)
        return Analysis(
            results=(DirectiveResult(name="summary", data={"ok": True},
                                     model="fake", elapsed_s=0.1),),
            model="fake", context_used=bool(context), elapsed_s=0.2)

    def extract(self, path, capabilities=None, scratch=None, progress=None,
                context=None, on_result=None):
        CALLS.append((path, tuple(capabilities or ()), context))
        if progress:
            progress("transcription", "done")
        return promythium_engine.ExtractionResult(
            media=path,
            transcription=Transcription(
                words=(Word(0.5, 1.0, "hey", 0.9),), model="m", elapsed_s=0.1),
            diarization=Diarization(
                turns=(SpeechTurn(0.0, 2.0, "SPEAKER_00",
                                  np.arange(3, dtype=np.float32)),),
                pipeline="p", embedder="e", elapsed_s=0.2),
            timings={"transcription": 0.1})


with tempfile.TemporaryDirectory() as _tmp:
    _media = Path(_tmp) / "ep.opus"
    _media.write_bytes(b"x")          # the server refuses a path it cannot see
    _app = create_app(
        _Counting(EngineConfig.from_mapping({"analysis": {"model": "m"}})),
        scratch_root=Path(_tmp) / "ws")
    _sock = socket.socket()
    _sock.bind(("127.0.0.1", 0))
    _port = _sock.getsockname()[1]
    _server = uvicorn.Server(uvicorn.Config(_app, log_level="error"))
    _th = _threading.Thread(target=lambda: _server.run(sockets=[_sock]),
                           daemon=True)
    _th.start()
    for _ in range(200):
        if _server.started:
            break
        _time.sleep(0.05)

    _client = EngineClient(f"http://127.0.0.1:{_port}", poll_s=0.05)

    _bundle = _client.extract(str(_media),
                              capabilities=("transcription", "diarization"))
    check("a job's results come back over the wire",
          _bundle.transcription.words[0].token, "hey")
    # `.tolist()` drops the dtype; float64 would double every stored vector.
    check("and a vector survived the trip as float32",
          _bundle.diarization.turns[0].vector.dtype, np.dtype("float32"))
    check("the engine ran exactly what was asked for",
          CALLS[-1][1], ("transcription", "diarization"))

    # Per-job context: speaker names the engine never saw at extraction.
    _client.extract(str(_media), capabilities=("transcription", "analysis"),
                    context={"speakers": {"SPEAKER_00": "Elias Kells"}})
    check("a caller can request analysis and hand the engine context",
          (CALLS[-1][1], CALLS[-1][2]),
          (("transcription", "analysis"),
           {"speakers": {"SPEAKER_00": "Elias Kells"}}))

    # `collect` returns the envelope raw: the agent forwards those bytes and
    # needs `scratch` to find the keyframes and crops left on disk.
    _job = _client.submit(str(_media), capabilities=("transcription",))
    while _client.status(_job)["status"] in ("queued", "running"):
        _time.sleep(0.02)
    _env = _client.collect(_job)
    check("collect carries the scratch the agent moves artifacts out of",
          sorted(k for k in _env if k in ("job_id", "scratch", "result")),
          ["job_id", "result", "scratch"])
    check("and its result is still jsonable, not decoded on the way through",
          isinstance(_env["result"], dict), True)

    # Analysis over a transcript the caller assembled, as the agent's payload
    # path does.
    _an = _client.analyze(
        Transcription(words=(Word(0.0, 1.0, "hey", None),
                             Word(1.0, 1.4, "dan", None)),
                      model="", elapsed_s=0.0),
        Diarization(turns=(SpeechTurn(0.0, 2.0, "SPEAKER_00", None),),
                    pipeline="", embedder="", elapsed_s=0.0),
        [(4.0, "PUT THAT ON SCREEN")],
        {"title": "ep", "speakers": {"SPEAKER_00": "Elias Kells"}})
    check("analyze crosses, and the ANSWER decodes",
          (_an.results[0].name, _an.results[0].data, _an.context_used),
          ("summary", {"ok": True}, True))
    check("the transcript, the turns, the ocr and the host context all arrived",
          SAW["analyze"],
          (("hey", "dan"), ("SPEAKER_00",), [(4.0, "PUT THAT ON SCREEN")],
           {"title": "ep", "speakers": {"SPEAKER_00": "Elias Kells"}}))

    # What the host still asks an engine: encode a query.
    remote = RemoteEngine(_client, EngineConfig(), log=lambda _m: None)
    check("the host's remote handle forwards text encoding",
          remote.embed_texts(["a", "b"]).vectors.shape[0], 2)
    check("...and nothing else",
          sorted(m for m in vars(type(remote)) if not m.startswith("_")),
          ["embed_texts", "encode_visual_images", "encode_visual_texts"])
    # The engine's refusal comes back as the same exception the in-process
    # engine raises, so the route needs no second except.
    _pic = remote.encode_visual_images([b"\x89PNG not really"], 1234)
    check("a picture crosses the wire with its ceiling, and a vector returns",
          (SAW["image"], [list(v) for v in _pic]),
          (([b"\x89PNG not really"], 1234), [[1.0, 1.0, 1.0]]))
    try:
        remote.encode_visual_images([b"refuse me"], 10)
        _kind = None
    except Exception as exc:  # noqa: BLE001 (the TYPE is what is asserted)
        _kind = type(exc).__name__
    check("the engine's refusal of a picture is QueryImageRefused on this side",
          _kind, "QueryImageRefused")

    _server.should_exit = True
    _th.join(timeout=10)

_cfg = config_mod.load("config.yaml")
check("no url means the in-process engine, exactly as before",
      type(extraction.engine(_cfg)).__name__, "Engine")
_switched = extraction.engine(_cfg, url="http://127.0.0.1:1", token="tok")
check("a url means the remote one, with the token it was handed",
      (type(_switched).__name__, _switched._client.token),
      ("RemoteEngine", "tok"))
check("and extraction.engine reads no environment of its own",
      "os.environ" in Path("src/extraction.py").read_text(), False)

# What must stay injectable is the agent's EngineClient.
import inspect  # noqa: E402

from src.agent import Agent  # noqa: E402

check("the agent takes its engine client as an argument",
      "engine" in inspect.signature(Agent.__init__).parameters, True)


print(f"\n{PASS} passed, {FAIL} failed")
sys.exit(1 if FAIL else 0)
