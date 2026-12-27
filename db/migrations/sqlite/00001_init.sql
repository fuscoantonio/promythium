-- +goose Up
-- The schema as it stands, not a replay of how it got here: a column belongs
-- in the CREATE TABLE that declares it. `schema.SCHEMA` reads this file.

CREATE TABLE IF NOT EXISTS workspace(
  id          INTEGER PRIMARY KEY,
  slug        TEXT NOT NULL UNIQUE,     -- stable, URL-safe
  name        TEXT NOT NULL,
  description TEXT,
  -- workspace-level exceptions, e.g. stages on hold
  metadata    TEXT,
  created_at  TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS collection(
  id          INTEGER PRIMARY KEY,
  workspace_id    INTEGER NOT NULL REFERENCES workspace(id) ON DELETE CASCADE,
  parent_id   INTEGER REFERENCES collection(id),   -- NULL = top of this workspace's tree
  kind        TEXT,                                -- channel | series | season | run
  external_id TEXT,
  title       TEXT NOT NULL,
  metadata    TEXT,                                -- JSON
  UNIQUE(workspace_id, external_id)
);
CREATE INDEX IF NOT EXISTS idx_collection_workspace ON collection(workspace_id, parent_id);

CREATE TABLE IF NOT EXISTS content(
  id           INTEGER PRIMARY KEY,
  workspace_id     INTEGER NOT NULL REFERENCES workspace(id) ON DELETE CASCADE,
  collection_id INTEGER REFERENCES collection(id), -- NULL = standalone in this workspace
  type         TEXT NOT NULL,                       -- episode | book | comic_issue | film
  external_id  TEXT,                                -- e.g. YouTube video id
  title        TEXT,
  published_at TEXT,                                -- ISO8601 date
  extent       REAL,                                -- total length, in extent_unit
  extent_unit  TEXT,                                -- seconds | characters | panels
  uri          TEXT,
  media_path   TEXT,
  media_key    TEXT,
  metadata     TEXT,                                -- JSON: platform-specific
  excluded_at  TEXT,                                -- the ban list: set, and the row is a
  excluded_reason TEXT,                             -- memory that this id is not wanted
  -- Who may see it, not whether it is processed: NULL is anyone, any other
  -- value names what a viewer must hold (e.g. `members`). Restricted content
  -- is processed like the rest; the public read path refuses it.
  entitlement  TEXT,
  UNIQUE(workspace_id, external_id)
);
CREATE INDEX IF NOT EXISTS idx_content_workspace ON content(workspace_id, published_at DESC);
CREATE INDEX IF NOT EXISTS idx_content_entitlement ON content(workspace_id) WHERE entitlement IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_content_collection ON content(collection_id);


-- A review result for a cluster no human can answer: music, room
-- noise, someone too brief to name. Not a label: it creates no
-- entity and feeds no print, it only stops the question being asked.
CREATE TABLE IF NOT EXISTS cluster_verdict(
  -- `cluster_id` references nothing: there is no `cluster` table.
  workspace_id   INTEGER NOT NULL REFERENCES workspace(id) ON DELETE CASCADE,
  modality   TEXT NOT NULL,
  cluster_id INTEGER NOT NULL,
  verdict    TEXT NOT NULL,
  note       TEXT,
  decided_at TEXT NOT NULL,
  PRIMARY KEY (workspace_id, modality, cluster_id)
);
-- One row per cluster, written by `vote_clusters` after a pass and read by
-- every review surface instead of recomputing from raw rows. `extent_s` is
-- NULL for a cluster every turn of which a person has named.
CREATE TABLE IF NOT EXISTS cluster_vote(
  workspace_id  INTEGER NOT NULL REFERENCES workspace(id) ON DELETE CASCADE,
  modality      TEXT NOT NULL,
  cluster_id    INTEGER NOT NULL,
  extent_s      REAL,
  n_content     INTEGER NOT NULL DEFAULT 0,
  n_obs         INTEGER NOT NULL DEFAULT 0,
  total_s       REAL NOT NULL DEFAULT 0,
  settled_s     REAL NOT NULL DEFAULT 0,
  people        INTEGER NOT NULL DEFAULT 0,
  top_name      TEXT,
  top_share     REAL NOT NULL DEFAULT 0,
  top_secs      REAL NOT NULL DEFAULT 0,
  -- the same dominance measured over every claim, not only the settled ones:
  -- what says a cluster holds two people
  spread_share  REAL NOT NULL DEFAULT 0,
  vote_name     TEXT,
  vote_score    REAL,
  vote_share    REAL,
  rivals        TEXT NOT NULL DEFAULT '[]',
  proposal_name TEXT,
  proposal_conf REAL,
  computed_at   TEXT NOT NULL,
  -- The `cluster` / `cluster_faces` run that produced these ids. A
  -- re-clustering renumbers every cluster, so the review surface refuses to
  -- serve rows from an older generation. NULL is treated as stale once a
  -- generation exists.
  generation_run_id INTEGER,
  PRIMARY KEY (workspace_id, modality, cluster_id)
);

-- One row per (content, diarizer label) group of a modality: the unit complete
-- linkage clusters over, with its centroid. Written by the cluster stage,
-- stamped with its run (the generation), read by `review.GroupSpace`.
CREATE TABLE IF NOT EXISTS group_centroid(
  workspace_id      INTEGER NOT NULL REFERENCES workspace(id) ON DELETE CASCADE,
  modality          TEXT NOT NULL,
  content_id        INTEGER NOT NULL REFERENCES content(id) ON DELETE CASCADE,
  local_label       TEXT NOT NULL,
  cluster_id        INTEGER NOT NULL,
  n_vectors         INTEGER NOT NULL,
  secs              REAL NOT NULL DEFAULT 0,
  dim               INTEGER NOT NULL,
  vec               BLOB NOT NULL,
  generation_run_id INTEGER,
  computed_at       TEXT NOT NULL,
  PRIMARY KEY (workspace_id, modality, content_id, local_label)
);
CREATE INDEX IF NOT EXISTS idx_group_centroid_cluster
  ON group_centroid(workspace_id, modality, cluster_id);

CREATE TABLE IF NOT EXISTS cluster_verdict_member(
  workspace_id INTEGER NOT NULL REFERENCES workspace(id) ON DELETE CASCADE,
  modality     TEXT NOT NULL,
  content_id   INTEGER NOT NULL REFERENCES content(id) ON DELETE CASCADE,
  local_label  TEXT NOT NULL,
  verdict      TEXT NOT NULL,
  note         TEXT,
  decided_at   TEXT NOT NULL,
  PRIMARY KEY (workspace_id, modality, content_id, local_label)
);
-- A name the workspace refuses to enrol again.
CREATE TABLE IF NOT EXISTS entity_suppression(
  workspace_id INTEGER NOT NULL REFERENCES workspace(id) ON DELETE CASCADE,
  name         TEXT NOT NULL COLLATE NOCASE,
  note         TEXT,
  decided_at   TEXT NOT NULL,
  PRIMARY KEY (workspace_id, name)
);


-- What a human decided about one claim, and who and when. `needs_review`
-- alone cannot say who looked or what they concluded.
--
-- A rejected claim is deleted rather than flagged, because needs_review=0
-- means settled and believed to every query. The snapshot columns keep the
-- trail after its subject is gone.
CREATE TABLE IF NOT EXISTS assertion_verdict(
  workspace_id INTEGER NOT NULL REFERENCES workspace(id) ON DELETE CASCADE,
  assertion_id INTEGER NOT NULL,
  verdict      TEXT NOT NULL CHECK (verdict IN ('confirmed', 'rejected', 'unclear')),
  reviewer     TEXT,
  note         TEXT,
  entity_id    INTEGER,
  role         TEXT,
  decided_at   TEXT NOT NULL,
  PRIMARY KEY (workspace_id, assertion_id)
);
-- A client asked for something. Frozen scope, runs once: whatever grows a
-- collection issues a new request. The queue itself is `run` + `claim_work`;
-- this is the record that someone asked, with which capabilities and params.
CREATE TABLE IF NOT EXISTS request(
  id           INTEGER PRIMARY KEY,
  workspace_id INTEGER NOT NULL REFERENCES workspace(id) ON DELETE CASCADE,
  -- JSON array of `Stage.capability` values, the wire vocabulary.
  capabilities TEXT NOT NULL,
  -- Overrides keyed by capability, never global. JSON object, '{}' when none.
  -- There is deliberately no `exclude`: under dependency closure exclusion
  -- cannot be expressed without contradictions.
  params       TEXT NOT NULL DEFAULT '{}',
  -- Higher runs first.
  priority     INTEGER NOT NULL DEFAULT 0,
  created_at   TEXT NOT NULL DEFAULT (datetime('now')),
  note         TEXT
);
CREATE INDEX IF NOT EXISTS idx_request_workspace ON request(workspace_id, priority);

-- What the request is for. This join freezes the scope: the content set is
-- decided when the request is made.
CREATE TABLE IF NOT EXISTS source(
  id           INTEGER PRIMARY KEY AUTOINCREMENT,
  workspace_id INTEGER NOT NULL REFERENCES workspace(id) ON DELETE CASCADE,
  -- The address as given, verbatim: two tabs of one channel are two sources.
  uri          TEXT NOT NULL,
  -- 'catalogue' (a channel or playlist, drained repeatedly) or 'work' (one
  -- video, drained once).
  kind         TEXT NOT NULL CHECK (kind IN ('catalogue', 'work')),
  content_type TEXT NOT NULL,
  -- What to request for content this source discovers, as a JSON array of
  -- capability names. NULL means catalogue only.
  capabilities TEXT,
  -- Carried onto the requests this source raises.
  priority     INTEGER NOT NULL DEFAULT 0,
  added_at     TEXT NOT NULL DEFAULT (datetime('now')),
  -- NULL until the first drain. `catalogue` work is due when this is older
  -- than the interval, or absent.
  last_drained_at TEXT,
  -- The last drain's failure, shown on screen.
  last_error   TEXT,
  paused       INTEGER NOT NULL DEFAULT 0,
  -- One row per address per workspace: re-adding must not create a second source.
  UNIQUE (workspace_id, uri)
);
-- Not partial: `WHERE paused = 0` would exclude it from the plain workspace
-- listing.
CREATE INDEX IF NOT EXISTS idx_source_due
  ON source(workspace_id, kind, last_drained_at);

-- An entry a catalogue walk saw in a source's listing but could not read,
-- because the source refused this address. Not a content row: a node whose
-- address the source accepts reads it on the host's behalf (a `describe` job)
-- and it becomes a content then. Leased by `offered_at`, like a run.
CREATE TABLE IF NOT EXISTS pending_content(
  workspace_id  INTEGER NOT NULL REFERENCES workspace(id) ON DELETE CASCADE,
  source_id     INTEGER REFERENCES source(id) ON DELETE SET NULL,
  external_id   TEXT NOT NULL,
  uri           TEXT NOT NULL,
  title         TEXT,
  extent        REAL,
  content_type  TEXT,
  first_seen_at TEXT NOT NULL DEFAULT (datetime('now')),
  last_seen_at  TEXT NOT NULL DEFAULT (datetime('now')),
  offered_at    TEXT,
  attempts      INTEGER NOT NULL DEFAULT 0,
  last_error    TEXT,
  PRIMARY KEY (workspace_id, external_id)
);


CREATE TABLE IF NOT EXISTS request_content(
  request_id INTEGER NOT NULL REFERENCES request(id) ON DELETE CASCADE,
  content_id INTEGER NOT NULL REFERENCES content(id) ON DELETE CASCADE,
  PRIMARY KEY (request_id, content_id)
);
CREATE INDEX IF NOT EXISTS idx_request_content_content ON request_content(content_id);


-- Who is connected and what they advertise, in the store so every process
-- sees it. Not history: every read filters on `seen_at` inside the TTL.
CREATE TABLE IF NOT EXISTS engine_seen(
  engine       TEXT PRIMARY KEY,
  capabilities TEXT NOT NULL,          -- JSON array, as advertised
  seen_at      TEXT NOT NULL
);

-- Read by "who advertised inside the TTL", so the age is the access path.
CREATE INDEX IF NOT EXISTS idx_engine_seen_at ON engine_seen(seen_at);


CREATE TABLE IF NOT EXISTS run(
  id            INTEGER PRIMARY KEY,
  workspace_id      INTEGER NOT NULL REFERENCES workspace(id) ON DELETE CASCADE,
  content_id    INTEGER REFERENCES content(id) ON DELETE CASCADE,  -- NULL = workspace-wide
  stage         TEXT NOT NULL,
  status        TEXT NOT NULL CHECK (status IN ('running', 'done', 'failed')),
  started_at    TEXT,
  heartbeat_at  TEXT,       -- lease only; started_at is history
  finished_at   TEXT,
  code_version  TEXT,
  model_version TEXT,
  error         TEXT,
  -- Every derived row carries produced_by_run_id, so this answers "which
  -- request asked for this" for the whole chain. NULL is ordinary: the
  -- planner runs unrequested work.
  request_id    INTEGER REFERENCES request(id) ON DELETE SET NULL,
  -- A digest of what the unit read. A unit whose current inputs digest to the
  -- last done run's value finishes as done without running (stages are
  -- deterministic in their inputs). NULL where the stage records none.
  inputs        TEXT
);
CREATE INDEX IF NOT EXISTS idx_run_workspace ON run(workspace_id, stage, status);
CREATE INDEX IF NOT EXISTS idx_run_content ON run(content_id, stage);

-- The planner reads the latest done run per (content, stage) after every
-- unit, and run history grows forever. Partial and covering; the failed twin
-- bounds failed_runs the same way.
CREATE INDEX IF NOT EXISTS idx_run_done
  ON run(workspace_id, content_id, stage, finished_at) WHERE status='done';
CREATE INDEX IF NOT EXISTS idx_run_failed
  ON run(workspace_id, content_id, stage, finished_at) WHERE status='failed';
-- One live claim per unit of work. COALESCE because a corpus stage has a
-- NULL content_id, and NULLs do not collide in a unique index.
CREATE UNIQUE INDEX IF NOT EXISTS idx_run_claim
  ON run(workspace_id, stage, COALESCE(content_id, -1)) WHERE status='running';


-- A fact about a stretch of one content, with its producer recorded. The pair
-- (modality, evidence_type) says what KIND, and the row says how it was
-- established (inferred by a model, or declared by the source):
--   voice/diarized_turn  face/face_track  image/keyframe  text/ocr
--   structure/chapter    a boundary the publisher DECLARED (a video's chapter,
--                        a book's contents entry); evidence {title, idx}
--   structure/division   the working division the site navigates and a reading
--                        is bought for; evidence {origin: source|derived,
--                        title, idx, inputs: digest of what it was cut from}
--   analysis/<directive> what a directive concluded over the whole content
--   speech/segment       what one voice said: a stretch of transcript cut by the
--                        diarizer's turn labels; text is the transcript,
--                        locator {voice: <label>}
--   analysis/reading     a paid account of one span; text is the account,
--                        evidence {basis, model, material: digest of what it was
--                        written from}
-- A division and a reading meet by exact span, at read time; nothing that
-- rewrites divisions touches a reading.
CREATE TABLE IF NOT EXISTS observation(
  id         INTEGER PRIMARY KEY,
  workspace_id   INTEGER NOT NULL REFERENCES workspace(id) ON DELETE CASCADE,
  content_id INTEGER NOT NULL REFERENCES content(id) ON DELETE CASCADE,
  locator_type TEXT NOT NULL,
  start_pos  REAL NOT NULL,
  end_pos    REAL NOT NULL,
  locator    TEXT,                   -- JSON: e.g. face bbox
  modality   TEXT NOT NULL,          -- voice | face | text | image
  evidence_type TEXT NOT NULL,       -- diarized_turn | face_track | dialogue_tag
  local_label TEXT,                  -- per-content label before global clustering
  cluster_id INTEGER,                -- workspace-global cluster
  evidence   TEXT,                   -- JSON: modality-specific payload
  -- The words, where the observation has words. Every speech read filters
  -- modality='speech', which keeps a caption out of "who said it".
  text       TEXT,
  produced_by_run_id INTEGER NOT NULL REFERENCES run(id)
);
CREATE INDEX IF NOT EXISTS idx_observation_content ON observation(content_id, start_pos);
CREATE INDEX IF NOT EXISTS idx_observation_cluster ON observation(workspace_id, cluster_id);
-- The review queue ranks unlabelled clusters by extent over (workspace_id,
-- modality). The evidence index makes the whole-corpus counts a covering scan.
CREATE INDEX IF NOT EXISTS idx_observation_evidence
  ON observation(workspace_id, evidence_type, content_id);
CREATE INDEX IF NOT EXISTS idx_observation_cluster_rank
  ON observation(workspace_id, modality, cluster_id);
-- Every reader of one kind of observation filters on (modality, evidence_type).
CREATE INDEX IF NOT EXISTS idx_observation_kind ON observation(workspace_id, modality, evidence_type);
-- One content's speech in position order: the read behind every per-moment
-- surface. Partial on modality='speech'; the predicate is written at each read.
CREATE INDEX IF NOT EXISTS idx_observation_speech ON observation(content_id, start_pos)
  WHERE modality='speech';
-- Per-content lookups by modality, and `set_clusters`' per-label updates.
CREATE INDEX IF NOT EXISTS idx_observation_local_label
  ON observation(content_id, modality, local_label);
CREATE INDEX IF NOT EXISTS idx_observation_content_modality
  ON observation(content_id, modality);

-- Interpretive, whole-content results are observations too: modality='analysis'
-- with evidence_type naming the directive, body and model inside `evidence`.
-- They are positionally meaningless on purpose.
--
-- One row per (content, directive), enforced. `reading` and `section_activity`
-- are excluded because they answer per span; their uniqueness is kept by
-- `add_readings` and `replace_section_activities`.
CREATE UNIQUE INDEX IF NOT EXISTS uq_observation_analysis
  ON observation(content_id, evidence_type)
  WHERE modality='analysis' AND evidence_type NOT IN ('reading', 'section_activity');

CREATE TABLE IF NOT EXISTS entity(
  id      INTEGER PRIMARY KEY,
  workspace_id INTEGER NOT NULL REFERENCES workspace(id) ON DELETE CASCADE,
  type    TEXT NOT NULL DEFAULT 'person',   -- person | character
  name    TEXT NOT NULL COLLATE NOCASE,
  gallery_override INTEGER,          -- NULL = derive from appearances; else forced
  metadata TEXT,
  UNIQUE(workspace_id, name)             -- two workspaces may each have a "David"
);

CREATE TABLE IF NOT EXISTS assertion(
  id         INTEGER PRIMARY KEY,
  -- one anchor, never null: a claim is about one located fact
  observation_id INTEGER NOT NULL REFERENCES observation(id) ON DELETE CASCADE,
  entity_id  INTEGER NOT NULL REFERENCES entity(id) ON DELETE CASCADE,
  role       TEXT NOT NULL,          -- speaker | mentioned | present | playback | author
  method     TEXT NOT NULL,          -- human | voiceprint | faceprint | coreference
  confidence REAL,
  needs_review INTEGER NOT NULL DEFAULT 0,
  produced_by_run_id INTEGER NOT NULL REFERENCES run(id),
  created_at TEXT NOT NULL DEFAULT (datetime('now')),
  CHECK (observation_id IS NOT NULL)
);
-- No plain (observation_id) index: `idx_assertion_observation_entity` has it
-- as a prefix.
CREATE INDEX IF NOT EXISTS idx_assertion_entity ON assertion(entity_id);
CREATE INDEX IF NOT EXISTS idx_assertion_observation_entity
  ON assertion(observation_id, entity_id);
-- No (method) index: a method-only filter is a seq scan by design.
-- When a person last touched a modality, asked by the planner on every pass:
-- read newest-first. Partial on the human methods, or the scan wades through
-- machine claims first.
CREATE INDEX IF NOT EXISTS idx_assertion_human_created
  ON assertion(created_at) WHERE method IN ('human','human_atypical');

-- Which observations already carry a settled name, for the review queue.
-- Partial: the predicate is exactly the one every caller writes.
CREATE INDEX IF NOT EXISTS idx_assertion_settled_observation
  ON assertion(observation_id) WHERE needs_review=0 AND observation_id IS NOT NULL;
-- The same claim made twice is one claim; `add_assertions` relies on it for
-- ON CONFLICT DO NOTHING.
CREATE UNIQUE INDEX IF NOT EXISTS uq_assertion_claim ON assertion(
  observation_id, entity_id, role, method);
-- Which run wrote a human claim, so undo of one verdict is a delete by run id
-- and cannot take an earlier correct name with it. Partial on human methods.
CREATE INDEX IF NOT EXISTS idx_assertion_human_run
  ON assertion(produced_by_run_id) WHERE method IN ('human','human_atypical');

-- The verdict ledger: one row per verdict, keyed by the `label` run that wrote
-- it (the assertions are its effect). Undone by run id; `undone_at` keeps the
-- row, since an undone verdict is history.
CREATE TABLE IF NOT EXISTS verdict(
  run_id            INTEGER PRIMARY KEY REFERENCES run(id) ON DELETE CASCADE,
  workspace_id      INTEGER NOT NULL REFERENCES workspace(id) ON DELETE CASCADE,
  modality          TEXT NOT NULL,
  cluster_id        INTEGER NOT NULL,
  generation_run_id INTEGER,
  entity_id         INTEGER NOT NULL REFERENCES entity(id) ON DELETE CASCADE,
  learn             INTEGER NOT NULL DEFAULT 1,
  content_id        INTEGER REFERENCES content(id) ON DELETE CASCADE,
  -- observations the cluster held under the scope, and how many this run
  -- wrote: a name already there from an earlier verdict is that verdict's to undo
  observations      INTEGER NOT NULL DEFAULT 0,
  written           INTEGER NOT NULL DEFAULT 0,
  -- `met` is who a person had already named on these observations, as JSON
  -- [{entity_id, name, observations, seconds}]; `resolution` is what this
  -- verdict did about them: NULL (nobody was there), 'replace' (their names
  -- removed in scope) or 'rest' (their observations left alone)
  resolution        TEXT,
  met               TEXT NOT NULL DEFAULT '[]',
  created_at        TEXT NOT NULL,
  undone_at         TEXT
);
CREATE INDEX IF NOT EXISTS idx_verdict_workspace ON verdict(workspace_id, modality, run_id);

CREATE TABLE IF NOT EXISTS embedding(
  id         INTEGER PRIMARY KEY,
  observation_id INTEGER REFERENCES observation(id) ON DELETE CASCADE,
  entity_id  INTEGER REFERENCES entity(id) ON DELETE CASCADE,
  modality   TEXT NOT NULL,          -- voice | face | text
  model      TEXT NOT NULL,
  model_version TEXT,
  partition  TEXT,                   -- e.g. an era, for entity voiceprints
  dim        INTEGER NOT NULL,
  vec        BLOB NOT NULL,
  produced_by_run_id INTEGER NOT NULL REFERENCES run(id),
  -- a reading vector anchors to the reading, which is an observation
  CHECK ((observation_id IS NOT NULL) + (entity_id IS NOT NULL) = 1)
);
CREATE INDEX IF NOT EXISTS idx_embedding_observation ON embedding(observation_id);
CREATE INDEX IF NOT EXISTS idx_embedding_entity ON embedding(entity_id);
-- Every read of vectors is modality-scoped, and this is the largest table.
CREATE INDEX IF NOT EXISTS idx_embedding_modality ON embedding(modality, observation_id);

-- audio adapter only: raw ASR output. A book has no equivalent table.
CREATE TABLE IF NOT EXISTS word(
  id         INTEGER PRIMARY KEY,
  content_id INTEGER NOT NULL REFERENCES content(id) ON DELETE CASCADE,
  -- the speech observation the word was cut into, set by the segment stage
  observation_id INTEGER REFERENCES observation(id) ON DELETE SET NULL,
  start_s    REAL NOT NULL,
  end_s      REAL NOT NULL,
  token      TEXT NOT NULL,
  prob       REAL,
  produced_by_run_id INTEGER NOT NULL REFERENCES run(id)
);
CREATE INDEX IF NOT EXISTS idx_word_content ON word(content_id, start_s);
CREATE INDEX IF NOT EXISTS idx_word_observation ON word(observation_id);
-- A term's frequency over time. lower(token), because a case-sensitive index
-- cannot answer a case-insensitive question.
CREATE INDEX IF NOT EXISTS idx_word_token ON word(lower(token));

-- Per-entity rollups: what an entity's page reads instead of summing
-- assertions at request time. Rebuilt by the `entity_stats` stage; a missing
-- row is computed once on read and written. No column may name a medium:
-- `presence` is keyed by modality (see `rollup.py`):
--
--   {"speech": {"contents": 120, "extent": {"seconds": 44100.0}},
--    "face":   {"contents": 90,  "extent": {"seconds": 3000.0}},
--    "speech+face": {"contents": 85}}
--
-- A combination key holds only `contents`; `extent` is keyed by unit.
-- `first_appearance` / `last_appearance` are `{external_id, title,
-- published_at, at}`.
CREATE TABLE IF NOT EXISTS entity_stats(
  workspace_id  INTEGER NOT NULL REFERENCES workspace(id) ON DELETE CASCADE,
  entity_id     INTEGER NOT NULL REFERENCES entity(id) ON DELETE CASCADE,
  content_count INTEGER NOT NULL,
  presence      TEXT NOT NULL,
  first_appearance TEXT,
  last_appearance  TEXT,
  by_year       TEXT NOT NULL,
  alongside     TEXT NOT NULL,
  -- no freshness column: the rollup's stamp is its row in rollup_state
  PRIMARY KEY(workspace_id, entity_id)
);

-- The stretches an entity is most part of, precomputed and ranked. Ids and the
-- score only, never titles or uris, which change with the content row; the
-- read path joins for those.
CREATE TABLE IF NOT EXISTS entity_reading(
  workspace_id   INTEGER NOT NULL REFERENCES workspace(id) ON DELETE CASCADE,
  entity_id      INTEGER NOT NULL REFERENCES entity(id) ON DELETE CASCADE,
  rank           INTEGER NOT NULL,
  observation_id INTEGER NOT NULL REFERENCES observation(id) ON DELETE CASCADE,
  share          REAL NOT NULL,
  held           REAL NOT NULL,
  -- no freshness column: the rollup's stamp is its row in rollup_state
  PRIMARY KEY(workspace_id, entity_id, rank)
);

-- How often each word is said in each content, and by whom. `entity_id IS
-- NULL` is the content total, not "unattributed": a line with several speakers
-- counts a word once, so the total cannot be recovered by summing speakers.
-- Rebuilt wholesale by the `word_counts` stage, stamped in rollup_state.
CREATE TABLE IF NOT EXISTS word_count(
  workspace_id INTEGER NOT NULL REFERENCES workspace(id) ON DELETE CASCADE,
  term         TEXT NOT NULL,
  content_id   INTEGER NOT NULL REFERENCES content(id) ON DELETE CASCADE,
  entity_id    INTEGER REFERENCES entity(id) ON DELETE CASCADE,
  occurrences  INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_word_count_read ON word_count(workspace_id, term, entity_id, content_id, occurrences);
CREATE INDEX IF NOT EXISTS idx_word_count_content ON word_count(content_id);
-- Enforced so a rebuild that writes twice fails instead of doubling counts.
CREATE UNIQUE INDEX IF NOT EXISTS uq_word_count ON word_count(workspace_id, term, content_id, COALESCE(entity_id, -1));

-- Where each entity is named in the speech: one row per entity per line that
-- says its name, with text and speaker so the read touches nothing else.
-- Rebuilt wholesale by the `entity_mentions` stage, stamped in rollup_state.
CREATE TABLE IF NOT EXISTS entity_mention(
  workspace_id   INTEGER NOT NULL REFERENCES workspace(id) ON DELETE CASCADE,
  entity_id      INTEGER NOT NULL REFERENCES entity(id) ON DELETE CASCADE,
  observation_id INTEGER NOT NULL REFERENCES observation(id) ON DELETE CASCADE,
  content_id     INTEGER NOT NULL REFERENCES content(id) ON DELETE CASCADE,
  start_pos      REAL,
  end_pos        REAL,
  speaker        TEXT,
  text           TEXT,
  PRIMARY KEY(workspace_id, entity_id, observation_id)
);
-- The cascade from a replaced segment needs this, or each deleted line scans
-- the whole rollup.
CREATE INDEX IF NOT EXISTS idx_entity_mention_observation ON entity_mention(observation_id);

-- Any piece of media linked to an entity, as a pointer, never a copy: either a
-- span of a content or a URI outside the archive, exactly one. `kind` is from
-- `rollup.MEDIA_KINDS`; `sequence_number` orders within a kind. NULL
-- `produced_by_run_id` means a person pinned it, and rebuilds replace only
-- rows that carry a run, so pinned rows survive.
CREATE TABLE IF NOT EXISTS entity_media(
  workspace_id    INTEGER NOT NULL REFERENCES workspace(id) ON DELETE CASCADE,
  entity_id       INTEGER NOT NULL REFERENCES entity(id) ON DELETE CASCADE,
  kind            TEXT NOT NULL,
  sequence_number INTEGER NOT NULL,
  content_id      INTEGER REFERENCES content(id) ON DELETE CASCADE,
  start_pos       REAL,
  end_pos         REAL,
  observation_id  INTEGER REFERENCES observation(id) ON DELETE CASCADE,
  uri             TEXT,
  produced_by_run_id INTEGER REFERENCES run(id) ON DELETE CASCADE,
  PRIMARY KEY(workspace_id, entity_id, kind, sequence_number),
  CHECK ((content_id IS NOT NULL AND start_pos IS NOT NULL AND end_pos IS NOT NULL AND uri IS NULL)
      OR (content_id IS NULL AND start_pos IS NULL AND end_pos IS NULL AND observation_id IS NULL AND uri IS NOT NULL))
);

-- A count of something per entity; `kind` says what (`term` is the lowercased
-- word), and which kinds are kept is `frequency.kinds` in config.
--
-- `entity_id IS NULL` is the corpus partition, in the same table so `share`
-- is a join between two rows of one index. No PRIMARY KEY on purpose: a
-- NULLable column in a unique key is not unique, and the table is replaced
-- wholesale per kind in one transaction.
CREATE TABLE IF NOT EXISTS entity_frequency(
  workspace_id INTEGER NOT NULL REFERENCES workspace(id) ON DELETE CASCADE,
  entity_id    INTEGER REFERENCES entity(id) ON DELETE CASCADE,
  kind         TEXT NOT NULL,
  key          TEXT NOT NULL,
  occurrences  INTEGER NOT NULL
);
-- This entity's keys of one kind joined to the corpus count of each; kind leads
-- so one kind is one range, `occurrences` rides along to avoid the heap.
CREATE INDEX IF NOT EXISTS idx_entity_frequency_read
  ON entity_frequency(workspace_id, kind, entity_id, key, occurrences);

-- When a rollup was built, and whether anything has changed since; one row per
-- rollup.
--
-- `stale` is set by every writer that can move a count, enumerated in the port
-- rather than inferred: some writers UPDATE without a new row, so a derived
-- probe misses them. The warmer also rebuilds on `built_at` age, bounding the
-- damage of a forgotten writer.
CREATE TABLE IF NOT EXISTS rollup_state(
  workspace_id INTEGER NOT NULL REFERENCES workspace(id) ON DELETE CASCADE,
  rollup       TEXT NOT NULL,
  built_at     TEXT,
  stale        INTEGER NOT NULL DEFAULT 1,
  PRIMARY KEY(workspace_id, rollup)
);

-- The lore graph: authored nodes (a recurring bit, a person, a place, an arc)
-- and edges, each pointing at its evidence through lore_ref. Written by a
-- reader, not computed. A ref with NULL `produced_by_run_id` is authored and
-- survives every rebuild of the derived ones, which carry a run.
--
-- `kind` and `relation` are vocabulary in data (see src/lore.py), not a CHECK.
CREATE TABLE IF NOT EXISTS lore_node(
  id           INTEGER PRIMARY KEY,
  workspace_id INTEGER NOT NULL REFERENCES workspace(id) ON DELETE CASCADE,
  slug         TEXT NOT NULL,             -- the address: [[slug]] in a body, /brain/<slug> on the site
  kind         TEXT NOT NULL,             -- one of the workspace's lore_kind rows
  name         TEXT NOT NULL,
  aliases      TEXT,                      -- JSON list of other names; what phrase refs are derived from
  summary      TEXT,                      -- one line, for the graph and the card
  body         TEXT,                      -- Markdown with [[slug]] links; the page
  entity_id    INTEGER REFERENCES entity(id) ON DELETE SET NULL,  -- a person node is the entity's, never a copy
  status       TEXT NOT NULL DEFAULT 'draft' CHECK (status IN ('draft','published')),
  authored_by  TEXT,
  spoken       INTEGER CHECK (spoken IS NULL OR spoken IN (0,1)),  -- overrides the kind's; NULL follows it
  created_at   TEXT NOT NULL DEFAULT (datetime('now')),
  updated_at   TEXT NOT NULL DEFAULT (datetime('now')),
  UNIQUE(workspace_id, slug)
);
CREATE INDEX IF NOT EXISTS idx_lore_node_kind ON lore_node(workspace_id, kind, status);

-- The vocabulary a workspace's lore is written in. No kind is known by name in
-- code: behaviour lives on the row (`spoken`: the phrase derive searches
-- names of nodes of this kind; `chapters`: recurring chapter titles are
-- written as this kind). `description` goes to the reader so batches stay
-- consistent. A kind a reader proposes lands as `proposed`.
CREATE TABLE IF NOT EXISTS lore_kind(
  id           INTEGER PRIMARY KEY,
  workspace_id INTEGER NOT NULL REFERENCES workspace(id) ON DELETE CASCADE,
  kind         TEXT NOT NULL,             -- the label nodes carry
  label        TEXT,                      -- how the site shows it; the kind when NULL
  description  TEXT,                      -- what earns a node this kind
  spoken       INTEGER NOT NULL DEFAULT 0 CHECK (spoken IN (0,1)),
  chapters     INTEGER NOT NULL DEFAULT 0 CHECK (chapters IN (0,1)),
  ambient      INTEGER NOT NULL DEFAULT 0 CHECK (ambient IN (0,1)),  -- incidental to the lore: kept off the iceberg
  hue          INTEGER CHECK (hue IS NULL OR (hue >= 0 AND hue < 360)),
  ord          INTEGER,                   -- display order; by node count when NULL
  status       TEXT NOT NULL DEFAULT 'accepted' CHECK (status IN ('accepted','proposed')),
  proposed_by  TEXT,
  created_at   TEXT NOT NULL DEFAULT (datetime('now')),
  updated_at   TEXT NOT NULL DEFAULT (datetime('now')),
  UNIQUE(workspace_id, kind)
);

CREATE TABLE IF NOT EXISTS lore_edge(
  id           INTEGER PRIMARY KEY,
  workspace_id INTEGER NOT NULL REFERENCES workspace(id) ON DELETE CASCADE,
  a            INTEGER NOT NULL REFERENCES lore_node(id) ON DELETE CASCADE,
  b            INTEGER NOT NULL REFERENCES lore_node(id) ON DELETE CASCADE,
  relation     TEXT NOT NULL,             -- recurs_in | originated_at | involves | part_of | leads_to | mocks | same_as | contrasts ...
  weight       REAL NOT NULL DEFAULT 1.0,
  note         TEXT,                      -- why, in a sentence
  authored_by  TEXT,
  created_at   TEXT NOT NULL DEFAULT (datetime('now')),
  UNIQUE(workspace_id, a, b, relation),
  CHECK (a <> b)
);
CREATE INDEX IF NOT EXISTS idx_lore_edge_b ON lore_edge(workspace_id, b);

-- One pointer. Exactly one owner (a node or an edge) and at least one target;
-- a span needs its content. `role` says what the moment is to the owner
-- (origin, example, mention, peak), and `quote` is the line worth showing.
CREATE TABLE IF NOT EXISTS lore_ref(
  id             INTEGER PRIMARY KEY,
  workspace_id   INTEGER NOT NULL REFERENCES workspace(id) ON DELETE CASCADE,
  node_id        INTEGER REFERENCES lore_node(id) ON DELETE CASCADE,
  edge_id        INTEGER REFERENCES lore_edge(id) ON DELETE CASCADE,
  content_id     INTEGER REFERENCES content(id) ON DELETE CASCADE,
  start_pos      REAL,
  end_pos        REAL,
  -- where Play starts inside [start_pos, end_pos]; NULL plays from start_pos
  seek_pos       REAL,
  observation_id INTEGER REFERENCES observation(id) ON DELETE CASCADE,
  entity_id      INTEGER REFERENCES entity(id) ON DELETE CASCADE,
  role           TEXT,
  quote          TEXT,
  method         TEXT NOT NULL DEFAULT 'authored',   -- authored | chapter | phrase
  produced_by_run_id INTEGER REFERENCES run(id) ON DELETE CASCADE,
  created_at     TEXT NOT NULL DEFAULT (datetime('now')),
  CHECK ((node_id IS NOT NULL) <> (edge_id IS NOT NULL)),
  CHECK (content_id IS NOT NULL OR observation_id IS NOT NULL OR entity_id IS NOT NULL),
  CHECK (start_pos IS NULL OR content_id IS NOT NULL)
);
CREATE INDEX IF NOT EXISTS idx_lore_ref_node ON lore_ref(workspace_id, node_id, content_id);
CREATE INDEX IF NOT EXISTS idx_lore_ref_edge ON lore_ref(workspace_id, edge_id);
CREATE INDEX IF NOT EXISTS idx_lore_ref_content ON lore_ref(content_id);

-- Which contents a reader has been through, per pass, so the authoring loop
-- resumes where it stopped.
CREATE TABLE IF NOT EXISTS lore_pass(
  workspace_id INTEGER NOT NULL REFERENCES workspace(id) ON DELETE CASCADE,
  content_id   INTEGER NOT NULL REFERENCES content(id) ON DELETE CASCADE,
  pass         TEXT NOT NULL,
  read_at      TEXT NOT NULL DEFAULT (datetime('now')),
  notes        TEXT,
  PRIMARY KEY(workspace_id, content_id, pass)
);

-- Every reference to a row a content's delete removes is indexed (#31): for
-- each row deleted, Postgres looks up every reference to it, and without an
-- index that is a scan of the whole table per row. A live database gets these
-- by hand, CONCURRENTLY, before the deploy that carries them (RUNBOOK).
CREATE INDEX IF NOT EXISTS idx_group_centroid_content_id ON group_centroid(content_id);
CREATE INDEX IF NOT EXISTS idx_cluster_verdict_member_content_id ON cluster_verdict_member(content_id);
CREATE INDEX IF NOT EXISTS idx_observation_produced_by_run_id ON observation(produced_by_run_id);
CREATE INDEX IF NOT EXISTS idx_verdict_entity_id ON verdict(entity_id);
CREATE INDEX IF NOT EXISTS idx_verdict_content_id ON verdict(content_id);
CREATE INDEX IF NOT EXISTS idx_embedding_produced_by_run_id ON embedding(produced_by_run_id);
CREATE INDEX IF NOT EXISTS idx_word_produced_by_run_id ON word(produced_by_run_id);
CREATE INDEX IF NOT EXISTS idx_entity_stats_entity_id ON entity_stats(entity_id);
CREATE INDEX IF NOT EXISTS idx_entity_reading_entity_id ON entity_reading(entity_id);
CREATE INDEX IF NOT EXISTS idx_entity_reading_observation_id ON entity_reading(observation_id);
CREATE INDEX IF NOT EXISTS idx_word_count_entity_id ON word_count(entity_id);
CREATE INDEX IF NOT EXISTS idx_entity_mention_entity_id ON entity_mention(entity_id);
CREATE INDEX IF NOT EXISTS idx_entity_mention_content_id ON entity_mention(content_id);
CREATE INDEX IF NOT EXISTS idx_entity_media_entity_id ON entity_media(entity_id);
CREATE INDEX IF NOT EXISTS idx_entity_media_content_id ON entity_media(content_id);
CREATE INDEX IF NOT EXISTS idx_entity_media_observation_id ON entity_media(observation_id);
CREATE INDEX IF NOT EXISTS idx_entity_media_produced_by_run_id ON entity_media(produced_by_run_id);
CREATE INDEX IF NOT EXISTS idx_entity_frequency_entity_id ON entity_frequency(entity_id);
CREATE INDEX IF NOT EXISTS idx_lore_node_entity_id ON lore_node(entity_id);
CREATE INDEX IF NOT EXISTS idx_lore_ref_observation_id ON lore_ref(observation_id);
CREATE INDEX IF NOT EXISTS idx_lore_ref_entity_id ON lore_ref(entity_id);
CREATE INDEX IF NOT EXISTS idx_lore_ref_produced_by_run_id ON lore_ref(produced_by_run_id);
CREATE INDEX IF NOT EXISTS idx_lore_pass_content_id ON lore_pass(content_id);

-- +goose Down
DROP INDEX IF EXISTS idx_lore_ref_content;
DROP INDEX IF EXISTS idx_lore_ref_edge;
DROP INDEX IF EXISTS idx_lore_ref_node;
DROP INDEX IF EXISTS idx_lore_edge_b;
DROP INDEX IF EXISTS idx_lore_node_kind;
DROP TABLE IF EXISTS lore_pass;
DROP TABLE IF EXISTS lore_ref;
DROP TABLE IF EXISTS lore_edge;
DROP TABLE IF EXISTS lore_node;
DROP TABLE IF EXISTS lore_kind;
DROP INDEX IF EXISTS idx_content_entitlement;
DROP INDEX IF EXISTS idx_engine_seen_at;
DROP TABLE IF EXISTS engine_seen;
DROP TABLE IF EXISTS group_centroid;
DROP TABLE IF EXISTS verdict;
DROP TABLE IF EXISTS entity_media;
DROP TABLE IF EXISTS word_count;
DROP TABLE IF EXISTS entity_mention;
DROP TABLE IF EXISTS entity_reading;
DROP TABLE IF EXISTS entity_stats;
DROP TABLE IF EXISTS request_content;
DROP TABLE IF EXISTS request;
DROP TABLE IF EXISTS pending_content;
DROP TABLE IF EXISTS source;
DROP TABLE IF EXISTS rollup_state;
DROP TABLE IF EXISTS entity_frequency;
DROP TABLE IF EXISTS word;
DROP TABLE IF EXISTS embedding;
DROP TABLE IF EXISTS assertion;
DROP TABLE IF EXISTS entity;
DROP TABLE IF EXISTS observation;
DROP TABLE IF EXISTS run;
DROP TABLE IF EXISTS assertion_verdict;
DROP TABLE IF EXISTS entity_suppression;
DROP TABLE IF EXISTS cluster_vote;
DROP TABLE IF EXISTS cluster_verdict_member;
DROP TABLE IF EXISTS cluster_verdict;
DROP TABLE IF EXISTS content;
DROP TABLE IF EXISTS collection;
DROP TABLE IF EXISTS workspace;
