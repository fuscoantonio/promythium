# Configuration

Every setting has a default in `config.yaml`, at the root of the repository and
inside the image. You never edit that file for a deployment. You change a
setting in one of two ways:

1. **An environment variable** for a single value.
2. **An overlay file** for anything larger, such as a list.

## How a setting is resolved

From lowest to highest precedence:

1. `config.yaml`, which ships with the code.
2. The overlay: a YAML file named by `PROMYTHIUM_CONFIG_OVERLAY`, merged over
   `config.yaml`. Sections merge key by key; any other value, lists included,
   replaces. A key that `config.yaml` does not declare is an error at startup,
   so a typo cannot pass silently.
3. Environment variables. Every leaf of `config.yaml` can be set as
   `PROMYTHIUM_` followed by its path in capitals, joined with `_`:

   | setting | variable |
   |---|---|
   | `store.url` | `PROMYTHIUM_STORE_URL` |
   | `admin.token` | `PROMYTHIUM_ADMIN_TOKEN` |
   | `search.backend` | `PROMYTHIUM_SEARCH_BACKEND` |
   | `sources.youtube.cookies_file` | `PROMYTHIUM_SOURCES_YOUTUBE_COOKIES_FILE` |

   Values are read as `true`/`false`, `null` (or empty), a number, or else a
   string. A list cannot be set this way: use the overlay. A variable for a
   key `config.yaml` does not declare is ignored.

A `.env` file at the repository root is loaded into the environment at startup;
a variable already set in the environment wins over it.

The service reads `config.yaml` from its working directory, which is `/app` in
the image.

An overlay looks like this:

```yaml
# overlay.yaml, named by PROMYTHIUM_CONFIG_OVERLAY=/etc/promythium/overlay.yaml
section_activities:
  labels:
    - {name: debate, definition: Two people argue opposite sides., offered: true}
costs:
  trait_findings:
    stretch: 0.0018
    page: 0.0023
```

## The database

`store.url` (`PROMYTHIUM_STORE_URL`) selects it by its scheme.

| value | database |
|---|---|
| `sqlite:///data/promythium.db` (default) | a SQLite file, relative to the working directory |
| `sqlite:////var/lib/promythium/promythium.db` | a SQLite file at an absolute path |
| `postgresql://user:password@host:5432/dbname` | Postgres |

`store.schema` (`PROMYTHIUM_STORE_SCHEMA`) puts the tables in a Postgres schema
other than `public`; the service creates it if it is missing.

The service upgrades its database itself when it starts: goose (in the image)
applies any migration the database has not had. Several instances sharing one
Postgres take turns, under a database lock. Running from source without goose
installed, a new database is still created whole, and an existing one that is
behind is refused at startup with a message saying so.

SQLite suits one machine. Postgres is what to use when more than one process
serves the same data (a read replica, or the service and a separate worker
instance).

## Search

Word and exact-phrase search go through a search backend; search by meaning
uses vectors held in memory by the service and needs no backend.

| `search.backend` | |
|---|---|
| `fts5` (default) | SQLite's built-in full-text index, in the same SQLite file. Nothing to run. No typo tolerance |
| `meilisearch` | a Meilisearch server: typo tolerant, faster on large libraries |

For Meilisearch:

| setting | variable | default |
|---|---|---|
| `search.url` | `PROMYTHIUM_SEARCH_URL` | `http://localhost:7700` |
| `search.api_key` | `PROMYTHIUM_SEARCH_API_KEY` | none; sent as a bearer token when set |
| `search.index` | `PROMYTHIUM_SEARCH_INDEX` | `segments`; each workspace gets `<index>-<workspace>` |

After switching backends on an existing library, rebuild the indexes with
`POST /api/{workspace}/admin/reindex`.

## Where files go

Paths are relative to the working directory unless absolute. In the image, mount
a volume at `/app/data`, writable by user id 10001.

| setting | default | holds |
|---|---|---|
| `store.media_dir` | `data/audio` | downloaded and uploaded media |
| `frames.dir` | `data/frames` | keyframes |
| `pages.dir` | `data/pages` | pictures of a document's pages, where object storage is not configured |
| `detect_faces.crops_dir` | `data/crops` | face crops |
| `service.matrix_snapshots` | `data/matrices` | snapshots of the search vectors, for a fast restart (`null` turns them off) |
| `service.console_dir` | `console/dist` | the operator console's built files; missing means no console, and `null` (`PROMYTHIUM_SERVICE_CONSOLE_DIR=null`) turns it off, for an instance the public reaches |

`ingest.min_free_gb` (default 20) stops new downloads when the disk holding
`store.media_dir` has less free space than that.

## Object storage

Optional. Without it, everything stays on local disk and the service serves it.
With an S3-compatible store (AWS S3, Cloudflare R2, MinIO), images and media
move there. These are environment variables only:

| variable | |
|---|---|
| `PROMYTHIUM_STORAGE_ENDPOINT` | the S3 endpoint URL |
| `PROMYTHIUM_STORAGE_ACCESS_KEY_ID`, `PROMYTHIUM_STORAGE_SECRET_ACCESS_KEY` | a credential that can write both buckets |
| `PROMYTHIUM_STORAGE_REGION` | the region the endpoint expects (`auto` for Cloudflare R2); `us-east-1` when unset |
| `PROMYTHIUM_STORAGE_BUCKET` | the public bucket: derived images (keyframes, face crops) |
| `PROMYTHIUM_STORAGE_PUBLIC_URL` | the URL the public bucket is served from; browsers fetch images there |
| `PROMYTHIUM_STORAGE_PRIVATE_BUCKET` | the private bucket: source media and uploads, only ever reached through short-lived signed links |

Media is never written to the public bucket. Without a private bucket, uploads
to object storage are refused rather than made public.

`media.url` (`PROMYTHIUM_MEDIA_URL`) overrides where browsers fetch images
from; empty means `PROMYTHIUM_STORAGE_PUBLIC_URL`, or the service itself when
that is unset too.

## Tokens

All tokens travel in the `X-Promythium-Token` header, except the engine's
dispatch token. An unset token refuses everything it guards: nothing is open by
default.

| | set by | allows |
|---|---|---|
| admin | `PROMYTHIUM_ADMIN_TOKEN` | everything, in every workspace |
| dispatch | `PROMYTHIUM_DISPATCH_TOKEN` | agents claiming work (header `X-Dispatch-Token`) |
| metrics | `PROMYTHIUM_METRICS_TOKEN` | `GET /metrics` |
| workspace write key | minted through the API | adding media, requests, the library, in one workspace |
| workspace read token | minted through the API | reading one private workspace |

Write keys and read tokens are shown once when minted and stored only as a
hash. See [the API](api.md#authentication).

Generate tokens with something like `openssl rand -hex 24`.

## Sources

YouTube is the one source built in.

| setting | default | |
|---|---|---|
| `sources.youtube.min_duration_s` | `0` | videos shorter than this are skipped when a channel or playlist is walked (`900` leaves out shorts and clips) |
| `sources.youtube.content_type` | `video` | the type given to what comes from here |
| `sources.youtube.media_kind` | `video` | `audio` downloads sound only (no frames, faces or on-screen text) |
| `sources.youtube.max_height` | `1080` | |
| `sources.youtube.cookies_file` | empty | a Netscape cookie file, for when YouTube asks the server to sign in |
| `sources.youtube.cookies_from_browser` | empty | the same, read from a browser on this machine (`firefox`) |
| `sources.youtube.js_runtime` | empty | the JavaScript runtime yt-dlp uses; the image ships Deno |
| `catalogue.interval_s` | `21600` | how often a followed channel or playlist is walked again (6 hours) |
| `ingest.pause_s`, `sources.youtube.sleep_between` | `2`, `15` | seconds between downloads: raise them when YouTube slows you down |
| `ingest.retries` | `3` | attempts at one download before it waits for the scheduler |
| `realign.enabled` | `true` | re-read recent videos (`realign.window_days`, 30) about weekly for chapters added later |

Downloading from YouTube is subject to its terms and to the rights in what you
download.

## Language models

Readings, activities, summaries, findings by trait and `analysis` need a language
model. The
engine calls it with its own settings: only `analysis` takes the service's, which
travel with the job. So **set the same values on both**, here and as
`ENGINE_ANALYSIS_*` on the engine. The example `compose.yaml` fills both from the
`PROMYTHIUM_ANALYSIS_*` lines of `.env`. An agent takes paid work only when its
engine names a model.

| setting | default | |
|---|---|---|
| `analysis.backend` | `ollama` | `ollama`, `openai` (any OpenAI-compatible endpoint) or `gemini` |
| `analysis.model` | empty | the model name. **Empty turns every language-model capability off** |
| `analysis.base_url` | empty | the endpoint; empty means the backend's own default |
| `analysis.api_key_env` | empty | the *name* of the environment variable holding the key, read on the engine's machine. For `gemini`, empty means `GEMINI_API_KEY` |

When the model's account answers that it is out of credit or over its quota,
every paid step is held at once (nothing is retried against it) until an
operator calls `POST /api/{workspace}/admin/release-paid`.

Some capabilities have their own switch:

| setting | default | |
|---|---|---|
| `section_activities.labels` | `[]` | the activity labels to look for, each `{name, definition, offered}`; empty turns activities off |
| `section_activities.version` | `v2` | change it when you change a definition |
| `readings.refresh_changed` | `false` | buy a reading again when the words or names in its section change |
| `scheduler.min_coverage.readings` | `0.90` | **readings wait until this share of a recording's speech carries a name**, since on unnamed voices a reading can only say "someone". `0` does not wait |
| `content_summaries.version` | empty | any value turns summaries on. Summaries made under an older version are bought again only when an operator asks, with `POST /api/{workspace}/admin/redo` |

## Costs

`costs.<capability>.usd_per_unit` prices a paid capability for estimates, the
unit an hour of media. `trait_findings` is priced per unit, since its units
differ by medium: `costs.trait_findings.stretch` for a video's stretch of about
a minute and `costs.trait_findings.page` for a document's page (the older
`costs.moment_traits.usd_per_unit` still reads as the stretch's price). Unset (the default) means the estimate gives units but no price. Prices are only for estimates: promythium charges nothing, and
limits nothing either. Set a spending limit with the provider.

## Models the engine runs

These are sent to the engine with each job.

| setting | default |
|---|---|
| `transcribe.model` | `large-v3` (with `transcribe.language: en`, `transcribe.device: cuda`) |
| `diarize.pipeline` | `pyannote/speaker-diarization-3.1`, which needs a Hugging Face token in `HF_TOKEN` on the engine's machine |
| `embed.model` | `google/embeddinggemma-300m`, the text encoder for search by meaning |
| `embed_frames.model` | `google/siglip2-base-patch16-224`, for search by description |
| `embed_faces.model` | `hf_hub:gaunernst/vit_tiny_patch8_112.arcface_ms1mv3` |

### The text encoder

A search by meaning encodes the query with the model that wrote the vectors, so
**the service itself needs `embed.model`**, not only the engine.

- The default, `google/embeddinggemma-300m`, is gated: accept its terms on
  Hugging Face and set `HF_TOKEN` where the service first downloads it. Once it
  is in the cache the token can go.
- To use one that needs no account, set
  `PROMYTHIUM_EMBED_MODEL=sentence-transformers/all-MiniLM-L6-v2` before you
  process anything. It is smaller and finds less.
- In the container set `HF_HOME=/app/data/models/hf`: its user has no home
  directory, and models kept on the volume survive an upgrade.
- With `PROMYTHIUM_ENGINE_URL` the engine encodes the queries, and the service
  needs neither the model nor the token.

While the encoder cannot be loaded, `/search` with `mode=similar` (its default) answers 500; `words` and
`exact` work.

Changing `embed.model` on a library that already has vectors needs a re-embed;
`embed.serve` keeps queries on the old model until the new vectors are complete,
and `admin/embeddings/prune` then removes the old ones. Search refuses to compare
a query with vectors from a different model rather than return wrong results.

## What is kept

| setting | default | |
|---|---|---|
| `retain.discard_video` | `true` | **a video's file is deleted once its transcript, speakers, frames and faces are done**: the sound and the frames stay. `false` keeps it; so does `admin/keep-video`, for one workspace |
| `retain.audio_format` | `flac16` | the sound that stays, on local disk: 16 kHz mono FLAC, the rate the models hear, or `copy` for the original track. In object storage it is always the original track |
| `frames.interval_s`, `frames.max_height` | `5`, `1080` | the frames that stay |
| `detect_faces.keep_crops` | `6` | the face pictures kept per track |

## Naming people

Each is explained beside it in `config.yaml`.

| setting | default | |
|---|---|---|
| `attribute.min_assign`, `attribute.confident_above` | `0.55`, `0.65` | how alike a voice must be to be named, and to be named without review |
| `identify_faces.min_assign`, `identify_faces.confident_above` | `0.50`, `0.50` | the same for a face |
| `cluster.distance`, `cluster.distance_face` | `0.40`, `0.70` | lower makes more, smaller groups |
| `cluster.min_print_s` | `300` | seconds of named speech before a person has a voiceprint |
| `gallery.min_appearances`, `gallery.min_total_extent` | `3`, `300` | who competes for unnamed voices: people in this many contents, for this many seconds. **For a small library set `min_appearances: 1`** |
| `gallery.exclude_types` | `[]` | kinds from `review.entity_kinds` that never compete (voices heard down a phone line, say) |
| `review.entity_kinds` | `[person, character]` | what a reviewer can call someone, served at `GET /api/{workspace}/admin/entity-kinds` |
| `public.min_presence_s`, `public.heard_needs_settling` | `5`, `true` | what readers are told: at least this many seconds, and only settled names |

After you name voices, the passes that use the names wait for the library to be
quiet and run at most every `scheduler.corpus_min_interval_s` (30 minutes);
`scheduler.corpus_settle` holds each wait.

## The service process

| | default | |
|---|---|---|
| `HOST`, `PORT` | `127.0.0.1`, `8000` | where it listens; the image sets `0.0.0.0` |
| `PROMYTHIUM_API_THREADS` | `8` | request threads, also the Postgres connection budget |
| `service.workers` (`PROMYTHIUM_SERVICE_WORKERS`) | `true` | `false` makes a read-only replica that serves but processes nothing |
| `service.host_workers` | `2` | threads deriving results |
| `service.warm` | `true` | keep the search vectors and the figures loaded; a comma list of `public`, `matrices`, `review` loads only those |
| `service.matrix_ceiling_mb` | `6144` | memory for the search vectors. Lower it on a small machine: below what the library needs, searches reload them |
| `PROMYTHIUM_ENGINE_URL` | none | an engine to encode search queries with. Needed only when the service is installed without the local encoder (the `slim` image) |
| `PROMYTHIUM_ENGINE_TOKEN` | none | that engine's token |
| `PROMYTHIUM_ENGINE_ACCESS_ID`, `PROMYTHIUM_ENGINE_ACCESS_SECRET` | none | a service token for an access gate in front of that engine, sent in the headers `PROMYTHIUM_ACCESS_HEADERS` names ([the agent](running.md#the-engine-and-the-agent) has the format) |
| `HF_TOKEN`, `HF_HOME` | none | Hugging Face access and cache, for [the text encoder](#the-text-encoder) |
| `PROMYTHIUM_VERSION` | `dev` | the version `GET /healthz` reports |
| `PROMYTHIUM_LOG_FORMAT` | plain lines | `json` for one JSON object per line |
| `PROMYTHIUM_LOG_LEVEL` | `info` | |
| `public.rate_limit_per_minute`, `public.rate_limit_burst` | `60`, `20` | per client, on the expensive read endpoints only |
| `public.costly_slots`, `public.costly_wait_s` | `6`, `8` | how many searches run at once for everybody, and how long one waits before a 503 |
| `public.image_max_bytes`, `public.image_max_pixels` | `5242880`, `16000000` | the largest picture a search by image takes |
| `frequency.kinds.term` | `true` | keep a count of every word per person, for `stats/query`; costly on a large library |
| `stats.stop_words` | English | the words left out of a "says most" list |
| `public.client_ip_header` | `""` | the header a proxy in front sets to the caller's address (`cf-connecting-ip` behind Cloudflare); a request carrying it is counted as outside traffic even from a private address. Empty when nothing proxies |
| `analysis.safety_threshold` | `""` | the provider's content filter, for every harm category; empty keeps its own. `BLOCK_NONE` where filtered readings would misrepresent crude content |
| `PROMYTHIUM_APP_NAME`, `PROMYTHIUM_APP_TAGLINE` | `promythium`, empty | the product name and tagline, reported to clients by `GET /api/{workspace}/manifest` |

`config.yaml` documents every other setting beside it; most are tuning for the
steps described in [Processing](processing.md).
