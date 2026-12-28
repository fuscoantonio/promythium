<p align="center">
  <img src="docs/assets/logo.svg" alt="promythium logo" width="140">
</p>

<h1 align="center">promythium</h1>

promythium turns a library of recordings and documents into something you can
search and navigate: who said what and when, who was on screen, what was written
on screen, what each part is about, and the places a team cares about. You give
it media (YouTube links, or uploaded video, sound, PDFs, text files and
pictures); it transcribes, separates the speakers, samples frames, finds faces,
reads the text on screens and pages, and, if you connect a language model,
writes readings and summaries and finds what matches your own criteria.
Everything it finds is served over an HTTP API, organized in isolated
**workspaces**.

It is the core service only: what you build on top talks to its API.

## Built with it

Two open source examples, each a separate project on the same API:

| [promythium-archive](https://github.com/fuscoantonio/promythium-archive) | [Showdone](https://github.com/fuscoantonio/showdone) |
|---|---|
| [![Search results, with who was seen and heard](https://raw.githubusercontent.com/fuscoantonio/promythium-archive/main/docs/search.jpg)](https://github.com/fuscoantonio/promythium-archive) | [![A recording with its transcript, timeline and findings](https://raw.githubusercontent.com/fuscoantonio/showdone/main/docs/review.jpg)](https://github.com/fuscoantonio/showdone) |
| **A searchable archive** for any collection of recordings: find what was said, who said it and who was on screen, and jump to the moment | **A review tool** for videos, sound, documents and pictures: describe what you are looking for, get the exact second or page with a quote, save it and put it in order |

## What it does

| | |
|---|---|
| **Ingest** | YouTube videos, channels and playlists (followed over time), and uploaded files: video, sound, PDF, text (`txt`, `md`) and pictures (`jpg`, `png`, `webp`) |
| **Transcribe** | word-timed transcripts (Whisper large-v3 by default) |
| **Who spoke** | speaker turns per recording, then voices linked across the whole library into people, with a review flow to name them |
| **Who was seen** | face tracks, face vectors, and the same linking and naming for faces |
| **What was on screen** | keyframes, on-screen text (OCR), and search by description or by similar image |
| **Read documents** | the text of a PDF, a text file or a picture, passage by passage with its place on the page; scanned pages by OCR |
| **Search** | by meaning, by words, or exact phrase, over speech, over section readings and over on-screen text; filtered by speaker and year |
| **Readings and summaries** | with a language model connected: a written reading of every section, labelled activities, per-recording summaries with quotes |
| **Findings by trait** | with a language model connected: the places in a video, a recording or a document that carry a trait you describe ("awkward silence", "a promise with a date"), each with a quote |
| **Library management** | media with a state each, rename, delete, collections, re-running any step |
| **Costs** | an estimate before anything paid runs, from prices you configure |

## How it is built

```
             clients (sites, desks, scripts)
                        │  HTTP
              ┌─────────▼─────────┐
              │      service      │  API + scheduler + workers, one process
              │  store · search   │  SQLite or Postgres · FTS5 or Meilisearch
              └─────────▲─────────┘
                        │  pulls work (outbound only)
              ┌─────────┴─────────┐
              │  agent  │  engine │  GPU host: the engine does the models,
              └───────────────────┘  the agent moves work and results
```

- **The service** is one process: the HTTP API, the scheduler that decides what
  runs next, and worker threads that fetch media, walk sources and derive
  everything that does not need a GPU (segments, speaker attribution, sections,
  indexes).
- **The engine** (the separate [promythium-engine](https://github.com/fuscoantonio/promythium-engine) package) runs the models:
  media in, plain data out. It knows nothing about storage or workspaces.
- **The operator console** is part of the service: a web page at `/console`
  where the admin token holder reviews and names speakers and faces, follows
  processing and manages workspaces.
- **The agent** runs beside an engine. It asks the service for work over an
  outbound connection, drives the engine, and posts results back, so a GPU
  machine needs no inbound port. Any number of agents can serve one service.

Without an engine and agent the service still runs: it catalogues sources,
stores media and serves everything already processed.

![The console asking whether a voice is Sherlock Holmes, with what it said in each recording as evidence](docs/console.jpg)

*Naming a voice in the console: what it says and where, the name promythium
suggests, and the choice to accept it, say it is two people, or say it is not a person.*

## Quick start

**With Docker and an NVIDIA GPU**, everything runs from one compose file: the
service, an engine and an agent. [Your first video](docs/first-video.md) goes
from there to a video you can search.

**From source**, the service alone on one machine, with nothing else installed beside it: SQLite holds the data,
SQLite's own full-text search does word search. You need Python 3.13, `git`, and
`ffmpeg` and `ffprobe` on `PATH`.

```bash
python3.13 -m venv venv
./venv/bin/python -m pip install -r requirements.txt \
  --extra-index-url https://download.pytorch.org/whl/cpu
mkdir -p data
export PROMYTHIUM_ADMIN_TOKEN=$(openssl rand -hex 24)
./venv/bin/python -m src.service          # http://127.0.0.1:8000
```

`requirements.txt` includes the engine package, installed from its git
repository at the tag in `requirements/engine-package.txt`.

- **goose** applies the migrations. Without it a new database is still created
  whole, which is enough to try it; install it before you upgrade one
  ([how](db/migrations/README.md)). Another program is also called `goose`, an
  AI agent: with that one on `PATH` the service stops at startup.
- **The console** at `/console` is built with
  `cd console && npm ci && npm run build` (Node 24). The container image has it.
- **Search by meaning** needs a text encoder, and the default one is gated on
  Hugging Face: see [the encoder](docs/configuration.md#the-text-encoder), which
  also names one that needs no account. Everything else works without it.

Then make a workspace and give it something to read:

```bash
curl -X POST http://127.0.0.1:8000/api/workspaces \
  -H "X-Promythium-Token: $PROMYTHIUM_ADMIN_TOKEN" -H "content-type: application/json" \
  -d '{"slug": "demo", "name": "Demo"}'

curl -X POST http://127.0.0.1:8000/api/demo/admin/content \
  -H "X-Promythium-Token: $PROMYTHIUM_ADMIN_TOKEN" -H "content-type: application/json" \
  -d '{"uri": "https://www.youtube.com/watch?v=VIDEO_ID"}'
```

The catalogue reads the link within half a minute. Processing starts when an
engine and agent connect: see [Running it](docs/running.md#the-engine-and-the-agent).

## Documentation

- [Your first video](docs/first-video.md): the whole of it on one machine,
  with Docker.
- [Configuration](docs/configuration.md): the config file, environment
  variables, database, search, storage, tokens, language models.
- [Processing](docs/processing.md): every capability, what it produces, how
  requests and the scheduler work, what is kept, what costs money.
- [API](docs/api.md): authentication, workspaces, adding media, requests,
  the media library, reading, and the operator's routes.
- [Running it](docs/running.md): container images, migrations, the engine and
  agent, object storage, tests.

Beside the code: [dependencies](requirements/README.md),
[migrations](db/migrations/README.md) and [the console](console/README.md).
Then [contributing](CONTRIBUTING.md) and [security](SECURITY.md).

## Repository layout

| path | |
|---|---|
| `src/` | the service and the agent |
| `src/stages/` | each processing step |
| `src/adapters/` | store (SQLite, Postgres), search (FTS5, Meilisearch), sources (YouTube) |
| `db/migrations/` | the schema, one directory per database |
| `console/` | the operator console, served by the service at `/console` |
| `Dockerfile` | the image: the service, its console, and goose for its migrations |
| `config.yaml` | every setting and its default |
| `site/` | the [web page](https://fuscoantonio.github.io/promythium/) of the project |
| `tests/` | the test suites (`make test`) |

## License

[Apache 2.0](LICENSE), for the code. The models the engine downloads have
licenses of their own, and the default face model is for non-commercial use:
see [the engine's list](https://github.com/fuscoantonio/promythium-engine/blob/main/docs/configuration.md#the-models-and-their-terms).
