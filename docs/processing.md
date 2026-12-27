# Processing

What promythium can do to a recording or a document, how you ask for it, and how the work gets
done.

## Content

A **content** is one recording, book or other item in a workspace. Its **type**
says what media it carries, and so which capabilities can run on it:

| type | carries |
|---|---|
| `video` (the default for links, and for an uploaded video) | audio, video |
| `episode`, `film` | audio, video |
| `audio` (an uploaded sound file) | audio |
| `document` (a PDF) | pages, text |
| `image` (a picture, read as a document of one page) | pages, text |
| `text` (`txt`, `md`) | text |
| `book`, `comic_issue` | pages |

A video that was downloaded as audio only (`sources.youtube.media_kind: audio`)
has no frames to sample. What promythium knows about time is in seconds; what it
knows about a document is in characters, and in pages where it has them.

Contents can be grouped in **collections**: one per content at most. A YouTube
channel becomes a collection of its own; a team can make others (see
[the API](api.md#collections)).

## Capabilities

A **capability** is a step an engine performs. You ask for capabilities by
name; anything a capability needs is included automatically. The catalogue a
running service supports is `GET /api/{workspace}/capabilities`.

| capability | needs | what it produces | paid |
|---|---|---|---|
| `transcription` | audio | word-timed transcript | no |
| `diarization` | audio | who spoke when within the recording, and a voice vector per turn | no |
| `keyframes` | video | a frame every 5 seconds (`frames.interval_s`), kept as images | no |
| `faces` | video | face tracks, each with a few aligned crops | no |
| `face_vectors` | `faces` | one vector per face track, for linking faces across the library | no |
| `document_text` | text | a document's text in passages, each with its place: characters, and for a PDF or a picture its page and a box per line. A scanned page is read by OCR | no |
| `pages` | pages | a picture of each page | no |
| `text_vectors` | `transcription`, `diarization` | vectors over the transcript's segments, for search by meaning | no |
| `frame_vectors` | `keyframes` | one vector per keyframe, for search by description or by image | no |
| `ocr` | `keyframes` | text read from the screen | no |
| `readings` | `transcription`, `diarization` | a written reading of every section of the recording | yes |
| `section_vectors` | `readings` | vectors over the readings, a second search space | no, but needs `readings` |
| `section_activities` | `readings` | labels from your list (`section_activities.labels`), each with a quote | yes |
| `content_summaries` | `readings` | a one-line summary and 3 to 6 points, each quoting the recording at a second | yes |
| `trait_findings` | a video: `transcription`, `diarization`, `keyframes`; sound alone: the first two; a document: `document_text` | findings by the traits the request carries: a video judged a stretch of about a minute at a time, from the transcript and two frames; sound alone the same way, from its words; a document a page at a time, from its passages and the page's picture | yes |
| `analysis` | `transcription`, `diarization` | free-form observations by the language model, with people mentioned proposed for review | yes |

**Paid** capabilities call the language model configured under `analysis`
([configuration](configuration.md#language-models)), so each run costs money on
your model account. A free capability never implies a paid one. A source added
without naming capabilities gets every free capability its type can carry, and
never a paid one.

### What the service derives itself

Once an engine's results come back, the service builds the rest without a GPU:

- **Segments**: the transcript cut by speaker turn.
- **Speakers across the library**: voices clustered across every recording,
  then named. A human names a cluster once (in the operator console, or through
  the admin API); voiceprints built from named voices name the rest, with a
  confidence, and doubtful cases come back for review.
- **Faces across the library**: the same, for faces.
- **Sections**: each recording divided into spans that can be searched for what
  happened in them, using the source's chapter markers where there are any.
- **Indexes**: segments, readings and on-screen text pushed into the search
  backend.
- **Statistics**: hours per person, word counts, who appears with whom.

A derived result is rebuilt whenever something it was built from changes.

### Traits

A trait is something worth finding, described in words: what is said, how it
feels, what is on screen, what a passage argues. A **finding** is a place in a
content where a trait was found, with its evidence: a heat from 1 to 5, a line
of why, and a quote checked word for word against the content. Promythium keeps
no list of traits. The client owns its traits and sends them with each request
that asks for `trait_findings` (its older name, `moment_traits`, is still
read), in `params.trait_findings.traits`:

```json
{"traits": [
  {"slug": "awkward-silence", "name": "Awkward silence",
   "definition": "Nobody speaks for several seconds after something lands badly."}
]}
```

`slug`, `name` and `definition` are required. A request asking for
`trait_findings` without traits is refused.

Each judged stretch records which traits it was judged for, under which
words (a hash of slug, name and definition). Sending a trait again with the
same words costs nothing on stretches (or pages) that already have it; new
words, or a new trait, cost only that trait. A source or a redo that names
`trait_findings` without traits judges nothing.

`GET /api/{workspace}/content/{external_id}/findings` (also at `/moment_traits`)
serves every finding stored, each with its trait's slug, and `traits`: the slugs
it was judged for. Which to show is the client's choice. A video's findings are
stretches of seconds; a document's are its quotes, in characters, with
`passage_start` and `passage_end` for the passage around them and `cite`: `p. N`
for a PDF, `¶ N` (the passage's number) for a text file.

## Requests

Work happens because something asks for it:

- **A source** (a link added with `POST .../admin/content`) asks for its
  capabilities on everything it finds, now and on every later walk.
- **A request** (`POST /api/{workspace}/requests`) asks for capabilities over
  chosen contents or a collection, once.

```json
{"capabilities": ["trait_findings"],
 "content_ids": [12, 13],
 "params": {"trait_findings": {"traits": [
   {"slug": "awkward-silence", "name": "Awkward silence",
    "definition": "Nobody speaks for several seconds after something lands badly."}]}},
 "priority": 0}
```

A request's scope is fixed when it is made. Contents a capability cannot run on
are reported as skipped; the request is refused only if nothing at all can run.

**Already done is done.** A step that has run satisfies any later request for
it, unless the request carries parameters for that capability or names it in
`params.rerun`: then only a run finished after the request counts.

```json
{"capabilities": ["transcription"], "content_ids": [12],
 "params": {"rerun": ["transcription"]}}
```

**Estimate first.** `POST /api/{workspace}/requests/estimate` takes the same body,
creates nothing, and returns what would run and what it would cost: units per
paid capability and a price where `costs` sets one. When a recording's length
is unknown, the cost is reported as unknown, never as free.

`GET /api/{workspace}/requests/{id}` gives progress and, per content and
capability, `done`, `pending`, `failed` or `not_viable`.

## The scheduler

The scheduler inside the service decides what runs next.

- **Order**: higher priority first, then older requests. Among equals, the
  capability served longest ago goes next, so one kind of work cannot starve
  another.
- **One transfer per recording**: every media step an engine can do for one
  recording travels as one job.
- **Leases**: a claimed job belongs to its agent for `scheduler.lease_s`
  (15 minutes), renewed by heartbeats. A job whose agent disappears goes back
  to the queue, and a late result from a lost lease is refused.
- **Failures**: a failed step is retried with backoff, from a minute doubling
  to an hour, and never given up on. A step whose input is failing waits for
  it. When ten or more recordings fail the same step, it is probed once
  every 30 minutes instead of retried in full.
- **Waiting for names**: `readings`, and what is built on them, wait until 90% of
  a recording's speech carries a name (`scheduler.min_coverage.readings`). Until
  then `admin/work` lists it under `coverage_holds`. A request for readings that
  does not move is usually waiting for someone to name the voices.
- **Waiting for quiet**: the passes over the whole library (grouping voices and
  faces, linking them) run once results stop landing, and at most every
  half hour.
- **Staleness**: when an input is redone (a better transcript, a renamed
  speaker), everything built on it is offered again.

Operators steer it through the admin API: `admin/work` (what is ready, held and
why), `admin/retry`, `admin/escalate` (one content next), `admin/hold` (pause a
step), `admin/redo` (run a step again regardless).

`retry`, `escalate` and `redo` are kept in the memory of the process that was
asked, and a restart forgets them. With more than one instance, send them to the
one that does the work: the one agents claim from for an engine's step, one with
`service.workers` for the rest.

## Where the work runs

| | runs on |
|---|---|
| every capability above | an engine, through an agent |
| fetching media from YouTube | the service, or an agent started with `PROMYTHIUM_AGENT_FETCH=1` |
| cataloging sources, deriving, indexing, serving | the service |

An agent advertises what its engine can do, and only receives that work. The
language-model capabilities are advertised only when the engine has
`analysis.model` configured. `PROMYTHIUM_AGENT_CAPABILITIES` narrows an agent
further. Work no connected agent can do waits, and `admin/work` says so.

## Stages

A capability is what you ask for; a stage is the step that does it, the name
`admin/work`, `admin/redo` and `admin/hold` use.

| on an engine | |
|---|---|
| `transcribe`, `diarize`, `frames`, `detect_faces`, `embed_faces`, `ocr_frames`, `read_document`, `pages` | from the media |
| `embed`, `embed_frames`, `embed_sections` | search vectors, of speech, frames and readings |
| `readings`, `section_activities`, `content_summaries`, `moment_traits`, `analyze` | with the language model: paid |

| in the service | |
|---|---|
| `chapters`, `segment`, `sections` | a content divided: the source's chapters, lines with a speaker, stretches |
| `cluster`, `build_prints`, `attribute`, `vote_clusters`, `settle_by_vote` | voices grouped, learned from the names given, and named |
| `cluster_faces`, `build_faceprints`, `identify_faces`, `link_identities` | the same for faces, and faces with voices |
| `entity_stats`, `entity_readings`, `entity_mentions`, `word_counts` | figures per person |
| `index`, `index_readings`, `index_onscreen` | the search index |
| `retain` | what is kept, below |

## What is kept

Once the transcript, the speakers, the frames and the faces have been taken from
a video, all four, **its file is replaced by its sound**. The frames
and face pictures stay, so later models can still work from them; anything that
needs the moving picture again needs the video again. To keep videos, set
`retain.discard_video: false`, or `POST /api/{workspace}/admin/keep-video` with
`{"keep": true}` for one workspace. Documents and sound files stay as they
came.

## The media library

For a client managing its own media (an editorial desk, say), the library view
gives each media one **state**:

| state | |
|---|---|
| `reading` | a link not read yet |
| `failed` | a link that could not be read, or a media where a step failed and none has run |
| `unprocessed` | stored, nothing asked of it yet |
| `processing` | a request is waiting on it |
| `processed` | at least one step has run |

Incomplete media does not linger: a link still unreadable after 24 hours is
removed, and a half-written upload left by a stopped service, untouched for an
hour, is deleted when the service starts again. See [the API](api.md#the-media-library).
