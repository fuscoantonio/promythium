"""The one place this application's settings become an EngineConfig.

Only keys the engine owns cross over, and only when config.yaml sets them, so
an absent key falls to the engine's default. Keys the HOST owns (directories,
storage width, row gates) never cross. `env.load()` runs here because the
engine reads credentials from the process environment and must not know about
.env files.
"""
from . import env
from promythium_engine import Engine, EngineConfig

# engine section -> (config.yaml section, keys that cross the boundary)
_SECTIONS = {
    "media": ("media", ("ffmpeg", "ffprobe", "max_decode_bytes")),
    "transcription": ("transcribe", ("model", "device", "compute_type",
                                     "language", "batch_size", "vad_filter",
                                     "beam_size")),
    "diarization": ("diarize", ("pipeline", "embedder", "hf_token_env",
                                "min_turn_s", "embed_max_s", "embedder_cache")),
    "keyframes": ("frames", ("interval_s", "max_height", "quality")),
    "face_tracking": ("detect_faces", ("network", "threshold", "sample_fps",
                                       "skip_frame", "max_height", "batch",
                                       "iou_min", "max_gap_s", "min_frames",
                                       "appearance_min", "keep_crops",
                                       "min_crop_quality")),
    "face_embedding": ("embed_faces", ("model", "batch", "group_distance")),
    "visual": ("embed_frames", ("model", "batch")),
    "ocr": ("ocr_frames", ("det_arch", "reco_arch", "det_bs", "min_confidence",
                           "min_words", "batch", "every_n")),
    "text": ("embed", ("model", "batch_size", "query_prefix", "passage_prefix", "dims")),
    "analysis": ("analysis", ("backend", "base_url", "model", "api_key_env",
                              "context_window", "max_output_tokens",
                              "temperature", "seed", "thinking",
                              "safety_threshold", "timeout_s", "max_retries",
                              "chars_per_token",
                              "directives")),
}


def engine_config(cfg) -> EngineConfig:
    data = {}
    for engine_section, (section, keys) in _SECTIONS.items():
        values = cfg.section(section)
        crossing = {k: values[k] for k in keys if k in values}
        if crossing:
            data[engine_section] = crossing
    return EngineConfig.from_mapping(data)


def engine(cfg, url: str = "", token: str = "", poll_s: float = 2.0,
           job_timeout_s: float = 7200.0, log=print,
           access_id: str = "", access_secret: str = ""):
    """The engine to run against: in-process, or a remote one when `url` says
    so. The entry point decides; this reads no environment for it.
    """
    env.load()
    if not str(url).strip():
        return Engine(engine_config(cfg))
    from promythium_engine import EngineClient
    from .remote import RemoteEngine
    client = EngineClient(str(url).strip(), token=token, poll_s=poll_s,
                          job_timeout_s=job_timeout_s,
                          access_id=access_id, access_secret=access_secret,
                          access_headers=env.access_headers())
    return RemoteEngine(client, engine_config(cfg), log=log)
