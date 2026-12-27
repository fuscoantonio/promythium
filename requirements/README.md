# Dependencies

Split by what a process needs, so a process installs only its own layers.
`requirements.txt` at the root installs every layer the service runs with.

| file | for |
|---|---|
| `core.txt` | the store, scheduler, derivations and search; every process |
| `postgres.txt` | the Postgres store |
| `web.txt` | the HTTP API |
| `ingest.txt` | downloading media (yt-dlp) |
| `storage.txt` | S3-compatible object storage |
| `encode.txt` | encoding search queries locally (CPU torch). Leave it out when an engine encodes them (`PROMYTHIUM_ENGINE_URL`) |
| `imaging.txt` | image handling used by some tests |
| `engine-package.txt` | the engine package `promythium_engine`, pinned by git tag |
| `lock.txt` | every package at an exact version, for reproducing a measured environment |

The engine's own model dependencies (CUDA torch, Whisper, pyannote, face and
vision models) are installed with the engine, from its repository.

`encode.txt` wants the CPU build of torch:

```bash
./venv/bin/python -m pip install -r requirements/encode.txt \
  --extra-index-url https://download.pytorch.org/whl/cpu
```

## Use `python -m pip`

Name the interpreter: `./venv/bin/python -m pip install ...`, never a bare
`pip`, which may belong to another Python on `PATH`. The code calls tools the
same way (`[sys.executable, "-m", "yt_dlp", ...]`), so they always run from the
environment the service runs in.

## Outside pip

- `ffmpeg` and `ffprobe` on `PATH`: every decode goes through them.
- A JavaScript runtime for yt-dlp (Deno, or `sources.youtube.js_runtime`), for
  YouTube's player.
- `goose`, to migrate a database ([how to install it](../db/migrations/README.md)).
- `git`, to install the engine package.
