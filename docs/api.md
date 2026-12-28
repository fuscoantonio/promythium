# API

Everything is under `/api`. Requests and responses are JSON unless noted. There
is no published OpenAPI schema: it would describe every admin and engine route
to anyone who asked.

## Authentication

One header, `X-Promythium-Token`, carries whichever credential a route needs:

| credential | from | reaches |
|---|---|---|
| admin token | `PROMYTHIUM_ADMIN_TOKEN` | everything |
| write key | `POST /api/workspaces/{slug}/write-key` | the [writer routes](#writer-routes) of that one workspace, and reading it |
| read token | `POST /api/workspaces/{slug}/private` | reading that one private workspace |

Engines use `X-Dispatch-Token` on `/api/dispatch/*`; that surface is for agents
only. The admin token cannot stand in for it.

A missing or wrong token is a 401 on a guarded route. A private workspace
answers 404 to anyone without a token for it, exactly as if it did not exist.
A rotated or revoked key can keep working for up to 10 seconds.

Cross-origin browser requests are allowed for `GET` and `POST` only. A browser
client that needs `PUT`, `PATCH` or `DELETE` should call through its own server,
which also keeps the key out of the browser.

## Workspaces

A workspace is an isolated library: its own content, people, search
indexes and tokens. All need the admin token, except the list.

| | |
|---|---|
| `POST /api/workspaces` | create: `{"slug", "name", "description"?}`. The slug is lowercase letters, digits and hyphens, up to 64, and can never change |
| `GET /api/workspaces` | list; public, private ones only for the admin token |
| `GET /api/workspaces/{slug}` | one, with whether it is private |
| `POST /api/workspaces/{slug}` | rename or re-describe: `{"name"?, "description"?}` |
| `DELETE /api/workspaces/{slug}` | only while it is empty |
| `POST /api/workspaces/{slug}/private` | make it private; returns `read_token` once. Calling again rotates it |
| `DELETE /api/workspaces/{slug}/private` | make it public again |
| `POST /api/workspaces/{slug}/write-key` | mint or rotate the write key; returns `write_key` once |
| `DELETE /api/workspaces/{slug}/write-key` | revoke it |

## Writer routes

These take the admin token or the workspace's write key. `{ws}` is the
workspace slug.

### Adding media

**A link**: `POST /api/{ws}/admin/content`

```json
{"uri": "https://www.youtube.com/watch?v=VIDEO_ID",
 "capabilities": ["transcription", "diarization"],
 "priority": 0}
```

- One video, a channel or a playlist. A channel or playlist is walked again
  every `catalogue.interval_s` and new videos are added as they appear.
- `capabilities` omitted: every free capability the type can carry. `[]`: only
  catalogue it, and ask for processing separately.
- `type` is optional: the source's own (`sources.youtube.content_type`) when
  omitted. `kind: "work"` refuses a channel or playlist with 422 instead of
  cataloging it whole.
- Nothing is downloaded yet. Returns `{"source_id", "external_id", "uri",
  "kind", ...}`, where `kind` is `work` for one video and `catalogue` for a
  channel or playlist, and `external_id` is the id the one video will have
  (`null` for a catalogue).

**A file**: `POST /api/{ws}/admin/content/upload?external_id=...&suffix=mp4`

- The body is the raw file, streamed (not a multipart form).
- Query: `external_id` (letters, digits, `-` and `_`, up to 64; your own id for
  it), `suffix` (`mp4`, `mkv`, `mp3`, `m4a`, `flac`, ...; `pdf`; `txt`, `md`;
  `jpg`, `jpeg`, `png`, `webp`), and optionally `type` (when omitted, `video` or
  `audio` by what is in the file, `document` for a PDF, `text` for a text file,
  `image` for a picture), `title`,
  `published_at`, and `extent` (seconds; measured when omitted; ignored for a
  document, whose length is its characters).
- A truncated or unreadable file is refused with 422; so is a text file that is
  not UTF-8.
- Returns `{"content_id", "external_id", ...}`. Nothing runs until you make a
  request for it.

### Requests

| | |
|---|---|
| `POST /api/{ws}/requests` | ask for capabilities over contents: see [Processing](processing.md#requests) |
| `POST /api/{ws}/requests/estimate` | the same body; what would run and cost, creating nothing |
| `GET /api/{ws}/requests?limit=50` | recent requests |
| `GET /api/{ws}/requests/{id}` | one, with progress and each content's state per capability |
| `GET /api/{ws}/capabilities` | every capability: what it implies, what it applies to, whether it is paid |

The body names either `content_ids` (the numeric `id` of each content, as
`GET /media` gives it) or `collection_id`, not both:

```json
{"capabilities": ["trait_findings"], "content_ids": [12],
 "params": {"trait_findings": {"traits": [{"slug": "awkward-silence", "name": "Awkward silence",
                                          "definition": "Nobody speaks for several seconds after something lands badly."}]},
            "rerun": ["trait_findings"]},
 "priority": 0, "note": "pitch for Friday"}
```

Raising a request's priority afterwards is admin-only:
`POST /api/{ws}/requests/{id}/priority?priority=10`.

### Traits

Promythium keeps no trait list: a request for `trait_findings` carries its
traits, each `{slug, name, definition}` (see [processing](processing.md#traits)).
Its older names, `moment_traits` and `document_traits`, are still read.
`GET /api/{ws}/traits` reads back the list a workspace held before, so a client
can import it once. Nothing writes it, and it will be removed.

### The media library

A client's view of everything in the workspace, with a state each
([states](processing.md#the-media-library)).

| | |
|---|---|
| `GET /api/{ws}/media?offset=0&limit=100&collection=` | `{count, links, media}`, newest first. `collection` is a collection id, or `none` for media in no collection. `links` are links not read yet, or unreadable |
| `GET /api/{ws}/media/{external_id}/processing` | each capability: `done`, `pending`, `failed`, `not_viable` or `never` |
| `PATCH /api/{ws}/media/{external_id}` | `{"title"?, "collection_id"?}`. A title set here is kept: the source never renames it back. `collection_id: null` takes it out of its collection |
| `DELETE /api/{ws}/media/{external_id}` | the media and everything made from it: stored files, search entries, results, and the link that would read it again. If stored files cannot be removed, nothing is deleted and the answer is 502 |
| `DELETE /api/{ws}/links/{source_id}` | a link not read yet, or unreadable |

A media row:

```json
{"id": 12, "external_id": "dQw4w9WgXcQ", "title": "...", "extent": 4332.0,
 "kind": "video", "origin": "link", "uri": "https://...", "collection_id": 3,
 "state": "processed", "failed": []}
```

### Collections

| | |
|---|---|
| `GET /api/{ws}/collections` | `{collections: [{id, title, kind, count, cover}], unfiled}`. `cover` is up to four of the newest media in it |
| `POST /api/{ws}/collections` | `{"title", "kind"?}`. `kind` is a word of your own, stored and given back |
| `PATCH /api/{ws}/collections/{id}` | `{"title", "kind"?}` |
| `DELETE /api/{ws}/collections/{id}` | the collection only: its media stay, in no collection |

## Reading

The read routes are open for a public workspace, and need a read token, the
write key or the admin token for a private one. Content that was excluded, or
that has an entitlement (to anyone but the admin token), is a 404 here. Years are `year_from` and `year_to`.

### Search

| | |
|---|---|
| `GET /api/{ws}/find?q=` | the main search: every method fused, grouped by content. `mode`: `auto`, `similar`, `words`, `exact`. `speaker`; `limit` (50 at most) contents, up to `per` (5 to 50) candidates from each method; `after` is the cursor the last page gave |
| `GET /api/{ws}/search?q=` | speech segments. `mode`: `similar` (by meaning, default), `words`, `exact`. `speaker` (repeatable), years, `limit` (50 at most), `offset` |
| `GET /api/{ws}/sections?q=` | sections, by their readings. `mode`: `words` (default), `similar`, `exact`. `speaker` with `via` (`heard`, `seen`, `either`), `activity`, years |
| `GET /api/{ws}/onscreen?q=` | text read from the screen. `mode`: `words`, `exact`; years, `limit`, `offset` |
| `GET /api/{ws}/scenes?q=` | keyframes by description. A known person's name keeps the frames they are in; `person` says it outright, `literal=1` reads a name as a word. `limit` 60 at most |
| `POST /api/{ws}/scenes/image` | keyframes like a picture: the body is a JPEG, PNG or WebP, which is not stored. `person`, `limit` |
| `GET /api/{ws}/scenes/similar?ref=` | keyframes like another one, `ref` being its `external_id@seconds` |
| `GET /api/{ws}/thread?q=` | a phrase over time: by month, and by who said it |

Search endpoints are rate limited per client (`public.rate_limit_per_minute`)
and answer 429 with `Retry-After` beyond it. A busy service answers 503.

### One content

| | |
|---|---|
| `GET /api/{ws}/content` | browse: `q`, `sort` (`recent`, `oldest`, `longest`, `shortest`, `named`, `title`), `limit` (120 at most), `offset`; `looked` for whether faces were looked for; `shape=ids` for every matching id |
| `GET /api/{ws}/catalogue`, `GET /api/{ws}/catalogue/heard` | every content in brief, and who is in each |
| `GET /api/{ws}/content/{external_id}` | one content: with `cover` (the picture its source gave), `link_at` (its own address, `{t}` for the second), `frame_interval_s`, and for a document `pages` and `document` (below) |
| `GET /api/{ws}/content/{external_id}/pages/{n}` | a document's page `n` (from 1) as a JPEG, once `pages` has run; content detail's `pages` is `{count, sizes}`, each size the page's width and height in points |
| `GET /api/{ws}/content/{external_id}/text?page=` | a document's text, once `document_text` has run: `length`, `model`, `ocr_pages` (pages read by OCR), `pages` (`{n, start, end}`, each page's range of the text) and `passages` (`{id, start, end, page, boxes, text}`, offsets in characters into the whole text, one box per line as `[x0, y0, x1, y1]` fractions of the page, y down); `page` narrows the passages to one page |
| `GET /api/{ws}/content/{external_id}/transcript?start=0&window=600` | the transcript, a window at a time (3600 seconds at most) |
| `GET /api/{ws}/content/{external_id}/find?q=` | every line with a phrase, inside one content |
| `GET /api/{ws}/content/{external_id}/sections` | its sections and readings |
| `GET /api/{ws}/content/{external_id}/summary` | its summary: a line, and points each at its second |
| `GET /api/{ws}/summaries?from=&to=` | everything published between two dates, with its summary |
| `GET /api/{ws}/content/{external_id}/lore` | the published [lore](#lore) that points into it |
| `GET /api/{ws}/content/{external_id}/findings` | its findings by trait (also at `/moment_traits`); for a document, in reading order, each its quote's characters with `passage_start`, `passage_end`, `page` and `cite` |
| `GET /api/{ws}/moment_traits/counts?ids=a,b` | per content, how many findings of each trait it has, counted as the line above serves them; up to 200 ids |
| `GET /api/{ws}/content/{external_id}/presence` | who is heard and seen, when: `gap` (seconds between two spans to join), `limit` people |
| `GET /api/{ws}/content/{external_id}/recording` | where to play the stored media, in `url`: a short-lived link or, with no object storage, a path on the service (`.../recording/file`, with ranges and the same token). Video, or sound for content that is sound alone (a video kept only as its audio is not served). Private workspaces only |
| `GET /api/{ws}/frame/{external_id}/{seconds}` | the nearest keyframe |
| `GET /api/{ws}/crop/{external_id}/{track}` | one face picture. Kept in object storage, it is a redirect to its address there; `?redirect=false` answers `{"url"}` instead, for a caller whose token header must not follow the redirect |
| `GET /api/{ws}/moment/{external_id}@{seconds}` | a permalink to one moment |

### People and the workspace

| | |
|---|---|
| `GET /api/{ws}/people`, `GET /api/{ws}/person/{name}` | everyone known, and one person's page |
| `GET /api/{ws}/person/{name}/sections` | the sections most theirs |
| `GET /api/{ws}/speakers` | the most present people |
| `GET /api/{ws}/faces` | recognized faces |
| `GET /api/{ws}/stats`, `GET /api/{ws}/stats/query` | figures about the workspace; `stats/query` answers one question (`metric`, `by`, `where`, `split`, `limit`) |
| `GET /api/{ws}/stats/vocabulary` | what `stats/query` can be asked |
| `GET /api/{ws}/trends`, `GET /api/{ws}/notables` | the library over time, and its extremes |
| `GET /api/{ws}/manifest` | what this workspace can show, for a client building its navigation |

### Lore

Lore is a graph a workspace can keep over its library: nodes (a running joke, a
format, an event), what connects them, and the places each points to. People, or
a reader of your own, write it through the [operator's routes](#lore-1).

| | |
|---|---|
| `GET /api/{ws}/lore` | every published node and edge |
| `GET /api/{ws}/lore/{slug}` | one node: its text, its places, what it connects to |
| `GET /api/{ws}/lore/search?q=`, `GET /api/{ws}/lore/match?q=` | nodes by name, alias or summary; the one a query names exactly |
| `GET /api/{ws}/lore/running?from=&to=` | what was running between two dates |

## Operating

Everything below is under `/api/{ws}/admin/` and needs the admin token. The
[console](running.md#the-console) is the interface to most of it. `modality` is
`voice` (default) or `face`.

### Processing

| | |
|---|---|
| `GET work` | what is pending, by stage; what is held and why; which engines are connected |
| `POST retry` | try again now what failed and is waiting |
| `POST escalate` | `{"content_id"}`: this content next |
| `POST redo` | `{"stage", "content_ids"?, "limit"?}`: run a stage again. **Without `content_ids` or `limit` it is the whole library**, and a paid stage is paid again |
| `POST hold` | `{"stage", "hold"}`: stop a stage, or let it go on. Survives a restart |
| `POST release-paid` | let the paid stages go on, after a 402 or 429 from the provider stopped them |
| `POST keep-video` | `{"keep"}`: keep videos, and fetch again those reduced to sound ([what is kept](processing.md#what-is-kept)) |
| `POST reindex` | rebuild the search index, in the background |
| `GET encoder` | the text encoder configured, against the vectors stored |
| `POST embeddings/prune` | `{"keep"}`: delete the vectors of every encoder but the one configured |

Stage names are in [processing](processing.md#stages). See there for which
process to send `retry`, `escalate` and `redo` to.

### Sources and content

| | |
|---|---|
| `GET sources` | every link followed, when it was last read, its last error |
| `POST sources/{id}/pause`, `POST sources/{id}/resume` | stop following one; follow it again, from now |
| `POST realign` | `{"stage": "chapters"}`: read again the sources of content without chapters |
| `POST exclude` | `{"external_ids", "reason"}`: hide content, never process it again, and **delete what was made from it** |
| `POST entitlement`, `GET entitlement` | `{"external_ids", "entitlement"}`: take content off the read routes without deleting anything, `members` by default. `null` puts it back |

### Naming voices and faces

Voices and faces are grouped into clusters across the library; a verdict names a
cluster. Every read carries the `generation` it was made from, and a verdict
sends it back: when the grouping has changed since, the answer is 409 and the
page must be read again.

| | |
|---|---|
| `GET review?top=20` | the unnamed clusters, largest first |
| `GET review/plan` | the same work as ordered steps |
| `GET review/people` | the unnamed clusters by who they are probably |
| `GET review/work/{external_id}` | the voices or faces of one content |
| `GET review/state` | the generation, and whether a grouping is running |
| `GET cluster/{id}` | one cluster, with examples |
| `GET cluster/{id}/consequence?name=` | what naming it would do |
| `GET compare?a=&b=` | how alike two are: `cluster:42`, `group:12/SPEAKER_01` or `person:Name` |
| `GET moment/{external_id}/{seconds}` | what was said at a second, and who it is said to be |
| `POST label` | `{"cluster_id" or "cluster_ids", "name", "modality", "generation"}`, and optionally `learn` (`false`: name it without learning from it), `content_id` (only there), `type` (the kind of a new person), `on_conflict` (`refuse`, `replace`, or `rest` for only the unnamed part), `exclude_groups`, `exclude_observations` |
| `POST unlabel` | take the names off a cluster |
| `POST dismiss`, `POST undismiss` | out of the queue unnamed, and back |
| `POST split` | record that it holds more than one person |
| `GET review/ledger`, `POST review/ledger/{run_id}/undo` | the verdicts, and taking exactly one back |
| `GET review/assertions` | single claims to check, least certain first |
| `POST review/assertions/{id}` | `{"verdict", "reviewer"?, "note"?}`: `confirmed`, `rejected` (deletes the claim) or `unclear` |
| `GET review/verdicts` | who settled which claim |
| `POST apply-labels` | use the new names now, instead of waiting for the library to be quiet |
| `GET calibrate` | how often attribution is right, measured on content held out |
| `GET calibration` | how far the library has caught up with the names given |
| `POST restore-labels` | load exported labels into a new workspace |

`unlabel`, `dismiss`, `undismiss` and `split` take
`{"cluster_id", "modality"?, "note"?, "content_id"?}`.

### People

| | |
|---|---|
| `GET entity-kinds` | the kinds a person can have (`review.entity_kinds`) |
| `GET person/{name}` | their prints, and why they compete for unnamed voices or do not |
| `GET person/{name}/faces` | the face clusters said to be them |
| `POST person/{name}/kind` | `{"type"?, "aliases"?}` |
| `POST person/{name}/portrait` | `{"observation_id", "pin"?}`: the picture that stands for them |
| `POST person/{name}/print-floor` | `{"force"}`: a print even with little speech |
| `POST person/{name}/claims/clear` | `{"method", "modality"?}`: drop what one automatic method claimed (`voiceprint`, `faceprint`, `cross_modal`) |
| `GET gallery`, `POST gallery` | `{"name", "state"}`: `in`, `out` or `auto`, whether they compete |
| `POST gallery/borrow` | `{"from", "modalities"?}`: copy the people and prints of another workspace here. Then `redo` `attribute` and `identify_faces` to name with them |
| `POST entity/purge` | `{"name", "note"?}`: **remove a person**, their prints, claims and face pictures, and refuse the name from then on |

### Lore

| | |
|---|---|
| `GET lore/kinds` | the kinds of node, and the templates to start from |
| `POST lore/kinds/seed` | `{"template"}`: start from one |
| `PUT lore/kinds/{kind}` | declare or change one: `label`, `description`, `spoken`, `chapters`, `ambient`, `hue`, `ord`, `status` |
| `GET lore/bundle/{external_id}` | one content laid out for a reader |
| `POST lore/import` | `{"proposals", "authored_by"?}`: nodes, edges, places and passes, a JSON object a line (the shapes are at the top of `src/lore.py`). Adds, never deletes |
| `GET lore/export` | the same lines back |
| `POST lore/derive` | `{"method"}`: places found automatically, by `chapter` title or spoken `phrase`; `seek` finds the second of each place written by hand |
| `GET lore/passes/{name}` | what a reader has covered, and what is left |

## The dispatch surface

What an agent speaks, under `/api/dispatch/`, with `X-Dispatch-Token`. The agent
in `src/agent.py` is its reference; you need this only to write another.

| | |
|---|---|
| `POST claim` | what this engine can do; answers a job, or 204 for none. The job names its capabilities, each with a `run_id`, their parameters and their input |
| `GET {ws}/jobs/{run_id}/media` | the media of a claimed job |
| `POST {ws}/jobs/{run_id}/heartbeat` | keep the claim (`scheduler.lease_s`, 15 minutes). 410: it was lost, stop |
| `POST {ws}/jobs/{run_id}/result` | one capability's result. 409: the claim was lost |
| `POST {ws}/jobs/{run_id}/fail` | it could not be done, and why |
| `POST {ws}/jobs/{run_id}/artifact-urls` | signed addresses to store frames and face pictures at |
| `POST {ws}/artifact-repair` | the same for pictures that never arrived |
| `POST {ws}/jobs/{run_id}/media` | an agent that downloads: the media it fetched |
| `POST {ws}/jobs/{run_id}/media-url`, `POST {ws}/jobs/{run_id}/media-stored` | the same, straight to object storage |
| `POST {ws}/describe/{external_id}`, `POST {ws}/describe/{external_id}/fail` | what the source says about one content |

## Health

`GET /healthz` is open: the version, the text encoder, whether the search
vectors are loaded, how many workers run, and the public workspaces.
`GET /metrics` serves Prometheus metrics to the metrics token.
