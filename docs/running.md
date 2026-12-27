# Running it

The three parts on one machine: [your first video](first-video.md), with
[`compose.yaml`](../compose.yaml). This page is what each part needs when you
place them yourself.

## The image

One `Dockerfile`, at the root, builds everything the service is: the service,
its operator console, and goose for its migrations. This repository's `images`
workflow publishes it in two variants:

| image | |
|---|---|
| `promythium` | the service, with the local query encoder (CPU torch) |
| `promythium-slim` | the same built with `--build-arg ENCODER=0`, without torch. It asks an engine to encode search queries (`PROMYTHIUM_ENGINE_URL` is then required), and is what an agent runs from |

To build it yourself: `docker build -t promythium .`

```bash
docker run -d --name promythium -p 8000:8000 \
  -v promythium-data:/app/data \
  -e PROMYTHIUM_ADMIN_TOKEN=... \
  -e PROMYTHIUM_STORE_URL=postgresql://promythium:...@db:5432/promythium \
  ghcr.io/fuscoantonio/promythium:<tag>
```

- On start it upgrades its database (see [configuration](configuration.md#the-database)),
  then serves on port 8000, as user 10001; the volume at `/app/data` must be
  writable by it.
- `ffmpeg` and a JavaScript runtime for yt-dlp (Deno) are in the image.
- Settings: [configuration](configuration.md). An overlay file is mounted and
  named with `PROMYTHIUM_CONFIG_OVERLAY`.
- `GET /healthz` answers once it is up. After a restart, search by meaning
  loads its vectors in the background; on a large library the first minutes are
  slower.
- `promythium` encodes search queries itself. Set `HF_HOME=/app/data/models/hf`,
  and `HF_TOKEN` for the default encoder, which is gated:
  [the text encoder](configuration.md#the-text-encoder).

What you provide beside it is up to you: a Postgres (or nothing, with SQLite on
the volume), a Meilisearch (or nothing, with `fts5`), object storage (or
nothing, with local disk), and a reverse proxy with TLS in front.

Back up the database and `/app/data`. The names people gave exist nowhere else.

## The console

`/console` on the service is the operator console: review and naming of
speakers and faces, processing, coverage, workspaces. It asks for the admin
token in the browser and keeps it in memory only. Put access control in front
of `/console` (and of `/api/*/admin`) if the service is reachable from the
internet; the token is the only thing guarding them otherwise. With several
instances, `PROMYTHIUM_SERVICE_CONSOLE_DIR=null` turns the console off on the
ones the public reaches.

## Migrations

Automatic: the service applies them when it starts, one instance at a time.
To look without starting the service, from source with goose installed:
`make migrate A=status`.

## The engine and the agent

Processing needs an engine (the `promythium-engine` package, on a machine with
a GPU) and an agent beside it. Both are configured by environment.

**The service** needs a dispatch token, which agents present:

```bash
PROMYTHIUM_DISPATCH_TOKEN=...
```

**The engine** is a server from its own repository, listening on port 8600 by
default, with its own token (`ENGINE_TOKEN`). Diarization needs a Hugging Face
token (`HF_TOKEN`) whose account accepted the terms of both
`pyannote/speaker-diarization-3.1` and `pyannote/segmentation-3.0`; the
language-model capabilities need the key named by `analysis.api_key_env`, both
on the engine's machine.

**The agent** runs from the `promythium-slim` image with the command
`python -m src.agent`, sharing a volume with the engine (media reaches the
engine by path):

| variable | |
|---|---|
| `PROMYTHIUM_DISPATCH_URL` | the service's address. Required |
| `PROMYTHIUM_DISPATCH_TOKEN` | the service's dispatch token |
| `PROMYTHIUM_ENGINE_URL` | the engine, default `http://127.0.0.1:8600` |
| `PROMYTHIUM_ENGINE_TOKEN` | the engine's token |
| `PROMYTHIUM_AGENT_NAME` | how it shows in the service's status; default the host name |
| `PROMYTHIUM_AGENT_CAPABILITIES` | a comma list narrowing what it takes; default everything its engine can do |
| `PROMYTHIUM_AGENT_MEDIA_DIR` | where it puts media for the engine; default `scratch/pull`. The engine opens the same path, so set an absolute one both see, on the shared volume |
| `PROMYTHIUM_AGENT_POLL_S` | seconds between two questions when there is no work, default `10` |
| `PROMYTHIUM_AGENT_SWEEP_AFTER_S` | age at which a file left there is removed, default `3600` |
| `PROMYTHIUM_AGENT_FETCH` | `1` to also download media from YouTube for the service |
| `PROMYTHIUM_DISPATCH_ACCESS_ID`, `PROMYTHIUM_DISPATCH_ACCESS_SECRET` | a service token for an access gate in front of the service |
| `PROMYTHIUM_ENGINE_ACCESS_ID`, `PROMYTHIUM_ENGINE_ACCESS_SECRET` | the same for a gate in front of the engine |
| `PROMYTHIUM_ACCESS_HEADERS` | the two headers that gate reads the token from, `<id header>,<secret header>` (`CF-Access-Client-Id,CF-Access-Client-Secret` behind Cloudflare Access). Required with a token |

The agent only connects outward, so the GPU machine needs no open port. It
asks its engine how many jobs it can run at once and keeps that many busy,
moving the next job's bytes while the current ones compute.

## Running from source

Python 3.13 and `git`, with `ffmpeg` and `ffprobe` on `PATH`. For the console,
Node 24. For upgrading a database, [goose](../db/migrations/README.md):

```bash
python3.13 -m venv venv
./venv/bin/python -m pip install -r requirements.txt \
  --extra-index-url https://download.pytorch.org/whl/cpu
```

| | |
|---|---|
| `make serve` | the service on `127.0.0.1:8000` (`HOST`, `PORT` to change) |
| `make agent` | an agent |
| `make ui` | the console in development, on port 5173, after `npm ci` in `console/`. Built (`npm run build` there), the service serves it at `/console` |
| `make migrate` | apply migrations by hand (`A=status` to only look); the service also does it on start |

`requirements/README.md` explains the dependency layers, for installing only
what one process needs.

## Tests

```bash
make lint
make test
```

`make test` runs every suite, including the store suite against Postgres:
point `PROMYTHIUM_TEST_DSN` at one you can create and drop schemas in (default
`postgresql://promythium:promythium@localhost:5432/promythium`). A Postgres it
cannot reach is a failure, not a skip. The engine package must be installed (or
on `PYTHONPATH`); its models are faked, so no GPU is needed.

`make security` runs the static analysis, dependency audit and secret scan that
CI runs.
