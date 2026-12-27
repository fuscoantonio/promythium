"""SQLite implementation of the Store port.

Imports nothing from ports: it satisfies the Protocol structurally, so the
dependency arrow points from business logic to the interface, never from the
interface to an adapter.

WORKSPACE SCOPING LIVES HERE. The store is constructed for one workspace and
injects workspace_id into every read and write; business logic never passes
it. A forgotten `WHERE workspace_id = ?` is silent cross-workspace
contamination, not an error, so the filter is applied in one place callers
cannot bypass.
"""
import json
import sqlite3
import threading
from typing import Any, Iterable, Iterator

import numpy as np

from .. import migrations
from .. import rollup as rollup_mod
from .. import schema
from .. import span as span_mod
from ..review import SHORTLIST, rank_samples
from ..models import ACCOUNT_HELD, HUMAN, HUMAN_ATYPICAL, HUMAN_METHODS, LabelledContent
from ..models import SearchHit
from ..models import (Assertion, Collection, Content, Embedding, Entity,
                      LeaseLost,
                      Observation, Segment)

# The human methods as SQL literals, the same idiom as the postgres store.
_HUMAN_IN = ", ".join(f"'{m}'" for m in HUMAN_METHODS)

# Byte width -> float type. The vec column is raw bytes with no format marker,
# so the width has to be recovered rather than assumed.
_FLOAT_WIDTHS = {2: np.float16, 4: np.float32, 8: np.float64}


def _json(value) -> str | None:
    return json.dumps(value) if value else None


def _unjson(value) -> dict:
    return json.loads(value) if value else {}


def _decode_vec(blob, dim):
    """Vector bytes -> float32 array, deriving the stored width from
    len(blob) // dim rather than assuming it.

    Callers must not read `vec` directly: a float32 read of a float16 vector
    yields half as many meaningless values with no error."""
    if blob is None or not dim:
        return None
    width = len(blob) // dim
    dtype = _FLOAT_WIDTHS.get(width)
    if dtype is None:
        raise ValueError(
            f"embedding blob is {len(blob)} bytes for dim {dim} "
            f"({width} bytes/value); not a known float width")
    return np.frombuffer(blob, dtype=dtype).astype(np.float32, copy=False)


# The speaker join, wherever a stat GROUPS by speaker. One row per
# (segment, entity), never one per assertion: `uq_assertion_claim` includes
# `method`, so a segment may carry both a `voiceprint` and a `human` claim for
# the same person, and a plain join counts its words twice. (The `who`
# CONDITION is an `IN` semi-join and cannot multiply rows.)
#
# Still a LEFT JOIN: a segment nobody is credited with must survive to be
# dropped by `{key} IS NOT NULL`, not vanish from the count silently. One
# fragment for `stat_series` and `term_series`. Only claims about what was SAID
# (speech observations) belong in the build side.
_SPEAKER_JOIN = (
    " LEFT JOIN (SELECT DISTINCT x.observation_id, x.entity_id FROM assertion x"
    "             JOIN observation xo ON xo.id = x.observation_id"
    "                                AND xo.modality = 'speech'"
    "             WHERE x.role = 'speaker' AND x.needs_review = 0"
    ") a"
    "        ON a.observation_id = {seg}"
    " LEFT JOIN entity e ON e.id = a.entity_id")


# The normalised term: `TERM` is registered on every connection in
# `schema.connect`, so the rule is the Python one and the twin's
# `regexp_replace` mirrors it. See `span.term_sql`.
_TERM_LITE = span_mod.term_sql("w.token", "sqlite")


def _entitled_gate(hide: bool) -> str:
    """The one predicate that hides content needing an entitlement.

    One spelling, because every listing that forgets it puts a members-only
    episode on the website. Starts with AND; `hide` is a bool, never user input."""
    return " AND c.entitlement IS NULL" if hide else ""


# What each searchable surface is, as a WHERE fragment. The twin of the
# Postgres map: they must agree about which rows `exact` looks at.
_SURFACE_SQL = {
    "speech": "o.modality = 'speech'",
    "reading": "o.modality = 'analysis' AND o.evidence_type = 'reading'",
    "onscreen": "o.modality = 'text'",
}


def _like_escape(s: str) -> str:
    """`%` and `_` are the characters typed, not wildcards."""
    return s.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


class SqliteStore:
    """One connection PER THREAD, not one per store.

    check_same_thread=False lets a connection cross threads; it does not make
    concurrent use of one safe (two FastAPI worker threads on one connection raise
    `InterfaceError` mid-request). WAL allows as many readers as connections.
    """

    def __init__(self, path: str | None = None, workspace: str | None = None,
                 workspace_name: str | None = None):
        self.path = path or schema.default_path()
        self._local = threading.local()
        self._conns: list[sqlite3.Connection] = []
        self._lock = threading.Lock()
        first = schema.connect(self.path)
        first.row_factory = sqlite3.Row
        self._local.conn = first
        self._conns.append((threading.get_ident(), first))
        # SHAPE, not version: a rewritten 00001 leaves goose reporting 1 while a
        # database misses whatever the rewrite added.
        migrations.verify_columns(first, "sqlite")
        self.workspace_slug = workspace
        # None means UNSCOPED, and unscoped never creates a workspace.
        self._ws_id = (schema.workspace_id(first, workspace, workspace_name)
                       if workspace is not None else None)

    @property
    def workspace_id(self) -> int:
        """This handle's workspace, or a refusal.

        An UNSCOPED handle exists only to list and create workspaces. Every scoped
        query interpolates this value, so returning None would make them match
        nothing and write NULLs: refusing is the point.
        """
        if self._ws_id is None:
            raise RuntimeError(
                "this store handle is unscoped: it can list and create "
                "workspaces and nothing else. Open one for a workspace.")
        return self._ws_id

    def _sweep(self) -> None:
        """Close connections whose owning thread is gone (see the Postgres twin).
        Otherwise file descriptors grow without bound."""
        alive = {t.ident for t in threading.enumerate()}
        keep = []
        for tid, c in self._conns:
            if tid in alive:
                keep.append((tid, c))
                continue
            try:
                c.close()
            except sqlite3.Error:
                pass
        self._conns = keep

    @property
    def conn(self) -> sqlite3.Connection:
        c = getattr(self._local, "conn", None)
        if c is None:
            c = schema.connect(self.path, create=False)
            c.row_factory = sqlite3.Row
            self._local.conn = c
            tid = threading.get_ident()
            with self._lock:
                self._sweep()
            # An ident is REUSED once its thread is gone, so `_sweep` can keep a dead
            # thread's entry under a live ident. This thread's local was empty a line ago,
            # so any entry under its ident belongs to an exited thread (or a connection
            # closed under us): close it.
                for _t, _old in [e for e in self._conns if e[0] == tid]:
                    self._conns.remove((_t, _old))
                    try:
                        _old.close()
                    except Exception:
                        pass
                self._conns.append((tid, c))
        return c

    def release(self) -> None:
        """Close and forget THIS thread's connection.

        A per-thread connection outlives its thread (`_conns` keeps a strong
        reference), which is fine for long-lived threads and a leak for short ones
        such as a heartbeat thread per unit. Every short-lived thread calls this.
        """
        c = getattr(self._local, "conn", None)
        if c is None:
            return
        self._local.conn = None
        with self._lock:
            self._conns = [(t, x) for t, x in self._conns if x is not c]
        try:
            c.close()
        except sqlite3.Error:
            pass

    def close(self) -> None:
        with self._lock:
            conns, self._conns = self._conns, []
        for _tid, c in conns:
            try:
                c.close()
            except sqlite3.Error:
                pass
        self._local = threading.local()

    @staticmethod
    def _source_kind(kind: str) -> str:
        if kind not in ("catalogue", "work"):
            raise ValueError(f"source kind must be catalogue or work: {kind!r}")
        return kind

    @staticmethod
    def _source_row(row) -> dict[str, Any]:
        d = dict(row)
        d["capabilities"] = (json.loads(d["capabilities"])
                             if d.get("capabilities") else None)
        d["paused"] = bool(d.get("paused"))
        return d

    def upsert_source(self, uri: str, kind: str, content_type: str,
                      capabilities=None, priority: int = 0) -> int:
        self._source_kind(kind)
        caps = json.dumps(sorted(set(capabilities))) if capabilities else None
        with self.conn:
            self.conn.execute(
                "INSERT INTO source(workspace_id,uri,kind,content_type,"
                "                   capabilities,priority)"
                " VALUES(?,?,?,?,?,?)"
                " ON CONFLICT(workspace_id,uri) DO UPDATE SET"
                "   kind=excluded.kind, content_type=excluded.content_type,"
                "   capabilities=excluded.capabilities,"
                "   priority=excluded.priority, paused=0",
                (self.workspace_id, uri, kind, content_type, caps,
                 int(priority)))
            # Read back rather than `lastrowid`: on the DO UPDATE path sqlite reports
            # the row it would have inserted, not the one it updated.
            row = self.conn.execute(
                "SELECT id FROM source WHERE workspace_id=? AND uri=?",
                (self.workspace_id, uri)).fetchone()
        return row["id"]

    def list_sources(self, include_paused: bool = True) -> list[dict[str, Any]]:
        # Two literals rather than one f-string, so the plan invariant can parse
        # every query.
        sql = ("SELECT * FROM source WHERE workspace_id=? ORDER BY id DESC"
               if include_paused else
               "SELECT * FROM source WHERE workspace_id=? AND paused=0"
               " ORDER BY id DESC")
        return [self._source_row(r)
                for r in self.conn.execute(sql, (self.workspace_id,))]

    def sources_due(self, interval_s: float) -> list[dict[str, Any]]:
        return [self._source_row(r) for r in self.conn.execute(
            "SELECT * FROM source WHERE workspace_id=? AND paused=0 AND ("
            "  last_drained_at IS NULL"
            "  OR (kind='catalogue' AND last_drained_at <= "
            "        datetime('now', '-' || ? || ' seconds'))"
            "  OR (kind='work' AND last_error IS NOT NULL))"
            " ORDER BY priority DESC, id",
            (self.workspace_id, float(interval_s)))]

    def source_drained(self, source_id: int, error: str | None = None) -> None:
        # `with self.conn` even for one statement: sqlite ends the implicit
        # transaction only on commit, so an uncommitted stamp leaves the source due.
        with self.conn:
            self.conn.execute(
                "UPDATE source SET last_drained_at=datetime('now'), last_error=?"
                " WHERE id=? AND workspace_id=?",
                (error, source_id, self.workspace_id))

    def remember_pending(self, source_id, external_id, uri, title, extent,
                         content_type, error) -> None:
        with self.conn:
            self.conn.execute(
                "INSERT INTO pending_content(workspace_id, source_id, external_id, uri, "
                "                            title, extent, content_type, last_error) "
                "VALUES(?,?,?,?,?,?,?,?) "
                "ON CONFLICT (workspace_id, external_id) DO UPDATE SET "
                "  last_seen_at=datetime('now'), "
                "  title=COALESCE(excluded.title, pending_content.title), "
                "  extent=COALESCE(excluded.extent, pending_content.extent), "
                "  last_error=excluded.last_error",
                (self.workspace_id, source_id, external_id, uri, title, extent,
                 content_type, error))

    def claim_pending(self, lease_s: float) -> dict[str, Any] | None:
        rows = [dict(r) for r in self.conn.execute(
            "UPDATE pending_content SET "
            "  offered_at=datetime('now'), attempts=attempts+1 "
            "WHERE workspace_id=? AND external_id = ("
            "  SELECT external_id FROM pending_content "
            "  WHERE workspace_id=? AND (offered_at IS NULL OR offered_at <= datetime('now', '-' || CAST(? AS INTEGER) || ' seconds')) "
            "  ORDER BY first_seen_at, external_id LIMIT 1) "
            "RETURNING *",
            (self.workspace_id, self.workspace_id, float(lease_s)))]
        self.conn.commit()
        return rows[0] if rows else None

    def pending_failed(self, external_id: str, error: str | None) -> None:
        with self.conn:
            self.conn.execute(
                "UPDATE pending_content SET last_error=? "
                "WHERE workspace_id=? AND external_id=?",
                (error, self.workspace_id, external_id))

    # See the Postgres twin: a public held content, chapterless or with no
    # extent, due a re-read of its source, leased by its own metadata stamp.
    _REDESCRIBE_WHERE = """
        c.workspace_id=? AND c.excluded_at IS NULL AND c.entitlement IS NULL
        AND c.uri IS NOT NULL
        AND (c.extent IS NULL
             OR NOT EXISTS (SELECT 1 FROM observation o
                             WHERE o.content_id=c.id AND o.evidence_type='chapter'))"""

    def claim_redescribe(self, lease_s: float, window_days: int,
                         recheck_s: float) -> dict[str, Any] | None:
        rows = [dict(r) for r in self.conn.execute(
            "UPDATE content SET metadata = json_set(coalesce(metadata,'{}'), "
            "  '$.realign_offered_at', strftime('%Y-%m-%d %H:%M:%S','now')) "
            "WHERE workspace_id=? AND id = ("
            f"  SELECT c.id FROM content c WHERE {self._REDESCRIBE_WHERE} "
            "    AND (json_extract(c.metadata,'$.realign_due') = 1 "
            "         OR c.published_at >= date('now', '-' || CAST(? AS INTEGER) || ' days')) "
            "    AND coalesce(json_extract(c.metadata,'$.realign_checked_at'),'') "
            "        < strftime('%Y-%m-%d %H:%M:%S','now','-' || CAST(? AS INTEGER) || ' seconds') "
            "    AND coalesce(json_extract(c.metadata,'$.realign_offered_at'),'') "
            "        < strftime('%Y-%m-%d %H:%M:%S','now','-' || CAST(? AS INTEGER) || ' seconds') "
            "  ORDER BY (json_extract(c.metadata,'$.realign_due') = 1) DESC, c.published_at DESC, c.id "
            "  LIMIT 1) "
            # the lease predicate on the updated row too, as in postgres; it cannot
            # fail under sqlite's single writer, but the two dialects say the same thing
            "  AND coalesce(json_extract(metadata,'$.realign_offered_at'),'') "
            "      < strftime('%Y-%m-%d %H:%M:%S','now','-' || CAST(? AS INTEGER) || ' seconds') "
            "RETURNING id AS content_id, external_id, uri, title",
            (self.workspace_id, self.workspace_id, int(window_days), float(recheck_s), float(lease_s),
             float(lease_s)))]
        self.conn.commit()
        return rows[0] if rows else None

    def mark_redescribe_due(self) -> int:
        with self.conn:
            cur = self.conn.execute(
                "UPDATE content SET metadata = json_set(coalesce(metadata,'{}'), '$.realign_due', json('true')) "
                f"WHERE id IN (SELECT c.id FROM content c WHERE {self._REDESCRIBE_WHERE})",
                (self.workspace_id,))
        return cur.rowcount or 0

    def forget_pending(self, external_id: str) -> None:
        with self.conn:
            self.conn.execute(
                "DELETE FROM pending_content WHERE workspace_id=? AND external_id=?",
                (self.workspace_id, external_id))

    def pending_count(self) -> int:
        row = self.conn.execute(
            "SELECT COUNT(*) AS n FROM pending_content WHERE workspace_id=?",
            (self.workspace_id,)).fetchone()
        return int(row["n"] if row is not None else 0)

    def get_source(self, source_id: int) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT * FROM source WHERE id=? AND workspace_id=?",
            (source_id, self.workspace_id)).fetchone()
        return self._source_row(row) if row is not None else None

    def set_source_paused(self, source_id: int, paused: bool) -> bool:
        with self.conn:
            cur = self.conn.execute(
                "UPDATE source SET paused=? WHERE id=? AND workspace_id=?",
                (1 if paused else 0, source_id, self.workspace_id))
        return cur.rowcount > 0

    def create_request(self, capabilities, content_ids=(), params=None,
                       priority=0, note=None) -> int:
        """Record a request and freeze its scope in one transaction: a request whose
        content rows failed to land would sit in a listing looking real."""
        with self.conn:
            caps = list(capabilities)
            ids = sorted(set(content_ids))
            cur = self.conn.execute(
                "INSERT INTO request(workspace_id,capabilities,params,priority,note) "
                "VALUES(?,?,?,?,?)",
                (self.workspace_id, json.dumps(caps), json.dumps(params or {}),
                 int(priority), note))
            request_id = cur.lastrowid
            if ids:
                self.conn.executemany(
                    "INSERT INTO request_content(request_id,content_id) VALUES(?,?)",
                    [(request_id, cid) for cid in ids])
        return request_id

    def get_request(self, request_id: int):
        row = self.conn.execute(
            "SELECT * FROM request WHERE id=? AND workspace_id=?",
            (request_id, self.workspace_id)).fetchone()
        if not row:
            return None
        out = dict(row)
        out["capabilities"] = json.loads(out["capabilities"])
        out["params"] = _unjson(out["params"])
        out["content_ids"] = [r[0] for r in self.conn.execute(
            "SELECT content_id FROM request_content WHERE request_id=? "
            "ORDER BY content_id", (request_id,))]
        return out

    def list_requests(self, limit: int = 50):
        return [{**dict(r), "capabilities": json.loads(r["capabilities"]),
                 "params": _unjson(r["params"])}
                for r in self.conn.execute(
                    "SELECT r.*, (SELECT COUNT(*) FROM request_content rc "
                    "             WHERE rc.request_id=r.id) AS content_count "
                    "FROM request r WHERE r.workspace_id=? "
                    "ORDER BY r.priority DESC, r.id DESC LIMIT ?",
                    (self.workspace_id, int(limit)))]

    def set_request_priority(self, request_id: int, priority: int) -> bool:
        cur = self.conn.execute(
            "UPDATE request SET priority=? WHERE id=? AND workspace_id=?",
            (int(priority), request_id, self.workspace_id))
        self.conn.commit()
        return cur.rowcount > 0

    def get_run(self, run_id: int):
        row = self.conn.execute(
            "SELECT id, stage, content_id, status, request_id "
            "FROM run WHERE id=? AND workspace_id=?",
            (run_id, self.workspace_id)).fetchone()
        return dict(row) if row else None

    def start_run(self, stage: str, content_id: int | None = None,
                  model_version: str | None = None) -> int:
        cur = self.conn.execute(
            "INSERT INTO run(workspace_id,content_id,stage,status,started_at,"
            "                heartbeat_at,model_version) "
            "VALUES(?,?,?,'running',datetime('now'),datetime('now'),?)",
            (self.workspace_id, content_id, stage, model_version))
        self.conn.commit()
        return cur.lastrowid

    def claim_work(self, stage: str, content_id: int | None = None,
                   lease_s: float = 900.0,
                   request_id: int | None = None) -> int | None:
        """Take exclusive ownership of one unit, or None if someone holds it.

        The claim IS the running run row: `idx_run_claim` allows one per (workspace,
        stage, content), so a race produces one winner and one integrity error. A
        claim whose heartbeat is older than `lease_s` is first expired as a failed run
        with a reason. COALESCE covers rows from before heartbeats existed.
        """
        self.conn.execute(
            "UPDATE run SET status='failed', error='lease expired', "
            "finished_at=datetime('now') "
            "WHERE workspace_id=? AND stage=? AND status='running' "
            "AND COALESCE(content_id,-1)=COALESCE(?,-1) "
            "AND COALESCE(heartbeat_at, started_at) <= datetime('now', ?)",
            (self.workspace_id, stage, content_id, f"-{int(lease_s)} seconds"))
        try:
            cur = self.conn.execute(
                "INSERT INTO run(workspace_id,content_id,stage,status,started_at,"
                "                heartbeat_at,request_id) "
                "VALUES(?,?,?,'running',datetime('now'),datetime('now'),?)",
                (self.workspace_id, content_id, stage, request_id))
        except sqlite3.IntegrityError:
            self.conn.rollback()
            return None
        self.conn.commit()
        return cur.lastrowid

    def expire_leases(self, lease_s: float = 900.0) -> int:
        """Fail every run in this workspace whose lease has run out. Returns how many.

        The claim path expires only the unit being claimed, so a lease nobody races
        for would sit 'running' forever without this sweep."""
        cur = self.conn.execute(
            "UPDATE run SET status='failed', error='lease expired', "
            "finished_at=datetime('now') "
            "WHERE workspace_id=? AND status='running' "
            "AND COALESCE(heartbeat_at, started_at) <= datetime('now', ?)",
            (self.workspace_id, f"-{int(lease_s)} seconds"))
        self.conn.commit()
        return cur.rowcount or 0

    def heartbeat(self, run_id: int) -> bool:
        """Push the lease out, so a slow stage is not reclaimed mid-work.

        Writes `heartbeat_at` ONLY: `started_at` is the run's duration. Returns False
        when the claim was already lost, so a remote holder can abandon the pass."""
        cur = self.conn.execute(
            "UPDATE run SET heartbeat_at=datetime('now') "
            "WHERE id=? AND status='running'", (run_id,))
        self.conn.commit()
        return cur.rowcount > 0

    def finish_run(self, run_id: int, status: str = "done",
                   error: str | None = None) -> bool:
        """Close a run while it still holds its claim.

        `status='running'` in the WHERE is the fence: after a lease expires a new
        holder may own the unit, so a late finisher is refused. Returns whether the
        close took."""
        cur = self.conn.execute(
            "UPDATE run SET status=?, finished_at=datetime('now'), error=? "
            "WHERE id=? AND status='running'",
            (status, error, run_id))
        self.conn.commit()
        return cur.rowcount > 0

    def upsert_collection(self, c: Collection) -> int:
        if c.external_id:
            row = self.conn.execute(
                "SELECT id FROM collection WHERE workspace_id=? AND external_id=?",
                (self.workspace_id, c.external_id)).fetchone()
            if row:
                return row["id"]
        cur = self.conn.execute(
            "INSERT INTO collection(workspace_id,parent_id,kind,external_id,title,metadata) "
            "VALUES(?,?,?,?,?,?)",
            (self.workspace_id, c.parent_id, c.kind, c.external_id, c.title,
             _json(c.metadata)))
        self.conn.commit()
        return cur.lastrowid

    def upsert_content(self, c: Content) -> int:
        cur = self.conn.execute("""
            INSERT INTO content(workspace_id,collection_id,type,external_id,title,published_at,
                extent,extent_unit,uri,media_path,media_key,metadata)
            VALUES(?,?,?,?,?,?,?,?,?,?,?,?)
            ON CONFLICT(workspace_id,external_id) DO UPDATE SET
              title=COALESCE(excluded.title, content.title),
              published_at=COALESCE(excluded.published_at, content.published_at),
              extent=COALESCE(excluded.extent, content.extent),
              collection_id=COALESCE(excluded.collection_id, content.collection_id),
              metadata=COALESCE(excluded.metadata, content.metadata)
            RETURNING id""",
            (self.workspace_id, c.collection_id, c.type, c.external_id, c.title,
             c.published_at, c.extent, c.extent_unit, c.uri, c.media_path,
             c.media_key, _json(c.metadata)))
        row = cur.fetchone()
        self.conn.commit()
        return row["id"]

    def _content(self, row) -> Content:
        return Content(
            id=row["id"], type=row["type"], external_id=row["external_id"],
            title=row["title"], published_at=row["published_at"],
            extent=row["extent"], extent_unit=row["extent_unit"], uri=row["uri"],
            media_path=row["media_path"], media_key=row["media_key"],
            collection_id=row["collection_id"],
            metadata=_unjson(row["metadata"]),
            excluded_at=row["excluded_at"], excluded_reason=row["excluded_reason"],
            entitlement=row["entitlement"])

    def get_content(self, content_id: int) -> Content | None:
        row = self.conn.execute("SELECT * FROM content WHERE id=? AND workspace_id=?",
                                (content_id, self.workspace_id)).fetchone()
        return self._content(row) if row else None

    def get_contents(self, ids) -> dict:
        ids = sorted({int(i) for i in ids})
        out = {}
        # in chunks: one IN() over a whole archive would overflow the bind-parameter limit
        for at in range(0, len(ids), 900):
            part = ids[at:at + 900]
            marks = ",".join(["?"] * len(part))
            for row in self.conn.execute(
                    f"SELECT * FROM content WHERE workspace_id=? AND id IN ({marks})",
                    (self.workspace_id, *part)):
                out[int(row["id"])] = self._content(row)
        return out

    def find_content_by_external_id(self, external_id: str) -> Content | None:
        row = self.conn.execute(
            "SELECT * FROM content WHERE external_id=? AND workspace_id=?",
            (external_id, self.workspace_id)).fetchone()
        return self._content(row) if row else None

    def content_pending(self, stage: str, limit: int | None = None,
                        require_media: bool = True) -> list[Content]:
        """Newest-first: an index stays most useful when it is current."""
        # Path OR key: bytes in storage and not on this disk are the ordinary state.
        # Whether a KEY is reachable depends on signing for the bucket, which the
        # database cannot know; `models.media_here` refines it.
        media = ("AND (c.media_path IS NOT NULL OR c.media_key IS NOT NULL)"
                 if require_media else "")
        q = f"""SELECT c.* FROM content c
                WHERE c.workspace_id=?
                  AND NOT EXISTS (SELECT 1 FROM run r WHERE r.content_id=c.id
                                  AND r.stage=? AND r.status='done')
                {media}
                ORDER BY c.published_at DESC"""
        if limit:
            q += f" LIMIT {int(limit)}"
        return [self._content(r) for r in
                self.conn.execute(q, (self.workspace_id, stage))]

    def set_media_path(self, content_id: int, path: str | None) -> None:
        self.conn.execute("UPDATE content SET media_path=? WHERE id=? AND workspace_id=?",
                          (path, content_id, self.workspace_id))
        self.conn.commit()

    def set_media_key(self, content_id: int, key: str | None) -> None:
        self.conn.execute("UPDATE content SET media_key=? WHERE id=? AND workspace_id=?",
                          (key, content_id, self.workspace_id))
        self.conn.commit()

    def exclude_content(self, content_id: int, reason: str) -> None:
        # derived rows first: assertions and embeddings go with their observation by
        # cascade, and a stamped row with nothing under it is what "excluded" means
        self.conn.execute("DELETE FROM observation WHERE content_id=?", (content_id,))
        self.conn.execute("DELETE FROM word WHERE content_id=?", (content_id,))
        self.conn.execute(
            "UPDATE content SET excluded_at=strftime('%Y-%m-%d %H:%M:%S','now'), excluded_reason=? "
            "WHERE id=? AND workspace_id=?",
            (reason, content_id, self.workspace_id))
        self.conn.commit()

    def delete_content(self, content_id: int) -> bool:
        # What its runs made that is anchored elsewhere (a voiceprint on the
        # entity, a claim on another content's observation) holds the run: it
        # goes first, in the same transaction, or the delete fails (#28).
        made = f"SELECT id FROM run WHERE content_id=? AND workspace_id=?"
        for table in ("embedding", "assertion"):
            self.conn.execute(f"DELETE FROM {table} WHERE produced_by_run_id IN ({made})",
                              (content_id, self.workspace_id))
        cur = self.conn.execute("DELETE FROM content WHERE id=? AND workspace_id=?",
                                (content_id, self.workspace_id))
        self.conn.commit()
        return cur.rowcount > 0

    def delete_source(self, source_id: int) -> bool:
        cur = self.conn.execute("DELETE FROM source WHERE id=? AND workspace_id=?",
                                (source_id, self.workspace_id))
        self.conn.commit()
        return cur.rowcount > 0

    def list_collections(self) -> list[Collection]:
        return [Collection(id=r["id"], title=r["title"], kind=r["kind"], parent_id=r["parent_id"],
                           external_id=r["external_id"], metadata=_unjson(r["metadata"]) or {})
                for r in self.conn.execute(
                    "SELECT * FROM collection WHERE workspace_id=? ORDER BY id",
                    (self.workspace_id,))]

    def content_collections(self) -> dict[int, int | None]:
        return {r["id"]: r["collection_id"] for r in self.conn.execute(
            "SELECT id, collection_id FROM content WHERE workspace_id=? AND excluded_at IS NULL",
            (self.workspace_id,))}

    def set_content_collection(self, content_id: int, collection_id: int | None) -> bool:
        cur = self.conn.execute(
            "UPDATE content SET collection_id=? WHERE id=? AND workspace_id=?",
            (collection_id, content_id, self.workspace_id))
        self.conn.commit()
        return cur.rowcount > 0

    def rename_collection(self, collection_id: int, title: str) -> bool:
        cur = self.conn.execute("UPDATE collection SET title=? WHERE id=? AND workspace_id=?",
                                (title, collection_id, self.workspace_id))
        self.conn.commit()
        return cur.rowcount > 0

    def delete_collection(self, collection_id: int) -> bool:
        self.conn.execute("UPDATE content SET collection_id=NULL WHERE collection_id=? AND workspace_id=?",
                          (collection_id, self.workspace_id))
        self.conn.execute("UPDATE collection SET parent_id=NULL WHERE parent_id=? AND workspace_id=?",
                          (collection_id, self.workspace_id))
        cur = self.conn.execute("DELETE FROM collection WHERE id=? AND workspace_id=?",
                                (collection_id, self.workspace_id))
        self.conn.commit()
        return cur.rowcount > 0

    def set_content_title(self, content_id: int, title: str) -> None:
        self.conn.execute(
            "UPDATE content SET title=? WHERE id=? AND workspace_id=?",
            (title, content_id, self.workspace_id))
        self.conn.commit()

    def set_entitlement(self, content_id: int, entitlement: "str | None") -> None:
        self.conn.execute(
            "UPDATE content SET entitlement=? WHERE id=? AND workspace_id=?",
            (entitlement, content_id, self.workspace_id))
        self.conn.commit()

    def entitled_content_ids(self) -> "set[int]":
        return {r["id"] for r in self.conn.execute(
            "SELECT id FROM content WHERE workspace_id=? AND entitlement IS NOT NULL",
            (self.workspace_id,))}

    def entitled_content(self) -> list[dict]:
        return [dict(r) for r in self.conn.execute(
            "SELECT id, external_id, title, published_at, entitlement FROM content "
            "WHERE workspace_id=? AND entitlement IS NOT NULL "
            "ORDER BY published_at DESC", (self.workspace_id,))]

    def content_ids_with_evidence(self, evidence_type: str) -> "set[int]":
        return {r["content_id"] for r in self.conn.execute(
            "SELECT DISTINCT content_id FROM observation"
            " WHERE workspace_id=? AND evidence_type=?"
            "   AND content_id IS NOT NULL",
            (self.workspace_id, evidence_type))}

    def has_evidence(self, content_id: int, evidence_type: str) -> bool:
        return self.conn.execute(
            "SELECT 1 FROM observation WHERE content_id=? AND evidence_type=? LIMIT 1",
            (content_id, evidence_type)).fetchone() is not None

    def all_content_ids(self) -> list[int]:
        return [r["id"] for r in self.conn.execute(
            "SELECT id FROM content WHERE workspace_id=? AND excluded_at IS NULL "
            "ORDER BY published_at DESC",
            (self.workspace_id,))]

    def content_types(self) -> dict[int, str]:
        return {r["id"]: r["type"] for r in self.conn.execute(
            "SELECT id, type FROM content WHERE workspace_id=?",
            (self.workspace_id,))}

    def content_held(self) -> dict[str, tuple[int, float | None]]:
        return {r["external_id"]: (r["id"], r["extent"])
                for r in self.conn.execute(
                    "SELECT id, external_id, extent FROM content "
                    "WHERE workspace_id=?", (self.workspace_id,))
                if r["external_id"]}

    def content_ids_marked(self, key: str) -> set[int]:
        return {r["id"] for r in self.conn.execute(
            "SELECT id, metadata FROM content "
            "WHERE workspace_id=? AND metadata IS NOT NULL",
            (self.workspace_id,))
            if key in (_unjson(r["metadata"]) or {})}

    def set_content_metadata(self, content_id: int, patch: dict) -> None:
        # Read-modify-write inside one transaction; a None value removes its key.
        with self.conn:
            row = self.conn.execute(
                "SELECT metadata FROM content WHERE id=? AND workspace_id=?",
                (content_id, self.workspace_id)).fetchone()
            if row is None:
                return
            meta = _unjson(row["metadata"]) or {}
            for k, v in patch.items():
                if v is None:
                    meta.pop(k, None)
                else:
                    meta[k] = v
            self.conn.execute(
                "UPDATE content SET metadata=? WHERE id=? AND workspace_id=?",
                (_json(meta), content_id, self.workspace_id))

    def record_inputs(self, run_id: int, digest: str) -> None:
        with self.conn:
            self.conn.execute("UPDATE run SET inputs=? WHERE id=?", (digest, run_id))

    def last_inputs(self, stage: str, content_id: int | None = None) -> str | None:
        """The digest the last DONE run of this unit recorded, or None."""
        row = self.conn.execute(
            "SELECT inputs FROM run WHERE workspace_id=? AND stage=?"
            " AND content_id IS ? AND status='done' AND inputs IS NOT NULL"
            " ORDER BY id DESC LIMIT 1", (self.workspace_id, stage, content_id)).fetchone()
        return row[0] if row else None

    def completed_runs(self):
        # MAX in SQL, one row per (content, stage): the planner only wants the latest,
        # while run history grows forever.
        return [(r["content_id"], r["stage"], r["finished_at"])
                for r in self.conn.execute(
                    "SELECT content_id, stage, MAX(finished_at) AS finished_at "
                    "FROM run WHERE status='done' AND workspace_id=? "
                    "GROUP BY content_id, stage", (self.workspace_id,))]

    def latest_failures(self, since: str) -> list[tuple]:
        """(content_id, stage, finished_at, error) for every unit whose MOST RECENT
        run failed, at or after `since`: lets the planner tell a refusal of this exact
        input from bad luck. The anti-join is on COALESCE(content_id, -1) so it hashes."""
        return [(r["content_id"], r["stage"], r["finished_at"], r["error"])
                for r in self.conn.execute("""
            SELECT r.content_id, r.stage, r.finished_at, r.error
              FROM run r
             WHERE r.workspace_id=? AND r.status='failed' AND r.finished_at >= ?
               AND NOT EXISTS (SELECT 1 FROM run s
                                WHERE s.workspace_id = r.workspace_id
                                  AND COALESCE(s.content_id, -1) = COALESCE(r.content_id, -1)
                                  AND s.stage = r.stage AND s.id > r.id)""",
                (self.workspace_id, since))]

    def failed_runs(self):
        """(content_id, stage, failures_since_last_success, last_failed_at).

        Failures followed by a success are excluded: "failing lately", not lifetime
        history. One aggregate query, not a probe per content.
        """
        # A run closed because the paid ACCOUNT stopped answering is not the
        # content's failure (models.ACCOUNT_HELD): no backoff counts it. Said here, not
        # in the SQL, where a comment confuses the driver and the plan check.
        return [(r["content_id"], r["stage"], r["n"], r["last_failed"])
                for r in self.conn.execute("""
            SELECT r.content_id, r.stage, COUNT(*) AS n,
                   MAX(r.finished_at) AS last_failed
            FROM run r
            WHERE r.status='failed' AND r.workspace_id=?
              AND (r.error IS NULL OR r.error NOT LIKE ?)
              AND NOT EXISTS (SELECT 1 FROM run s
                              WHERE COALESCE(s.content_id, -1) = COALESCE(r.content_id, -1)
                                AND s.stage = r.stage
                                AND s.status = 'done'
                                AND s.finished_at > r.finished_at)
            GROUP BY r.content_id, r.stage""", (self.workspace_id, ACCOUNT_HELD + "%"))]

    def _fence(self, run_id: int | None) -> None:
        """Refuse a write from a run that no longer holds its claim.

        No `FOR UPDATE`: sqlite serialises writers, so the enclosing `with self.conn`
        already holds the write lock. See the Postgres twin for why `run.id` is the
        fencing token.
        """
        if run_id is None:
            raise LeaseLost("this write carries no run id, so nothing "
                            "establishes that it still holds the unit")
        row = self.conn.execute(
            "SELECT status FROM run WHERE id=? AND workspace_id=?",
            (run_id, self.workspace_id)).fetchone()
        if row is None:
            raise LeaseLost(f"run {run_id} is not this workspace's")
        if row["status"] != "running":
            raise LeaseLost(
                f"run {run_id} is '{row['status']}', not 'running': it no "
                f"longer holds this unit and another run may")

    def segment_vectors_for(self, content_id: int, model=None):
        q = ("SELECT s.start_pos, s.end_pos, e.vec, e.dim FROM observation s "
             "JOIN embedding e ON e.observation_id=s.id AND e.modality='text' "
             "WHERE s.content_id=? AND s.workspace_id=?"
             " AND s.modality='speech'")
        args = [content_id, self.workspace_id]
        if model:
            q += " AND e.model=?"; args.append(model)
        return [(r[0], r[1], _decode_vec(r[2], r[3]))
                for r in self.conn.execute(q + " ORDER BY s.start_pos", args)]

    # Publisher markers, working divisions and paid readings are all observations
    # of a span of one content, told apart by (modality, evidence_type). Nothing
    # here touches a row of another kind: rewriting divisions cannot delete a
    # reading.
    def replace_chapters(self, content_id: int, chapters: Iterable[dict],
                         run_id: int) -> int:
        """The source's own markers, as declared. rows: {idx, start_pos, end_pos,
        title, locator_type?}."""
        obs = [Observation(
            id=None, content_id=content_id,
            locator_type=r.get("locator_type") or "seconds",
            start_pos=float(r["start_pos"]), end_pos=float(r["end_pos"]),
            modality="structure", evidence_type="chapter",
            evidence={"title": r.get("title"), "idx": int(r.get("idx", i))},
            produced_by_run_id=run_id) for i, r in enumerate(chapters)]
        self.replace_observations(content_id, obs, modality="structure",
                                  evidence_type="chapter", run_id=run_id)
        return len(obs)

    def chapters_for(self, content_id: int) -> list[dict[str, Any]]:
        return [{"id": r["id"], "idx": (_unjson(r["evidence"]) or {}).get("idx"),
                 "start_pos": r["start_pos"], "end_pos": r["end_pos"],
                 "title": (_unjson(r["evidence"]) or {}).get("title")}
                for r in self.conn.execute("""
            SELECT id, start_pos, end_pos, evidence FROM observation
            WHERE content_id=? AND workspace_id=?
              AND modality='structure' AND evidence_type='chapter'
            ORDER BY start_pos""", (content_id, self.workspace_id))]

    def replace_divisions(self, content_id: int, divisions: Iterable[dict],
                          run_id: int) -> int:
        """The working division of a content. rows: {idx, locator_type, start_pos,
        end_pos, title, origin, inputs, encoder}. Replaces divisions ONLY; the
        readings over the same spans are other rows and stay."""
        obs = [Observation(
            id=None, content_id=content_id, locator_type=r["locator_type"],
            start_pos=float(r["start_pos"]), end_pos=float(r["end_pos"]),
            modality="structure", evidence_type="division",
            evidence={"origin": r["origin"], "title": r.get("title"),
                      "idx": int(r["idx"]), "inputs": r.get("inputs"),
                      "encoder": r.get("encoder")},
            produced_by_run_id=run_id) for r in divisions]
        self.replace_observations(content_id, obs, modality="structure",
                                  evidence_type="division", run_id=run_id)
        # BEFORE the return, so a re-division stales the ranked stretches.
        self._stale_entity_readings(content_id)
        return len(obs)

    def divisions_for(self, content_id: int) -> list[dict[str, Any]]:
        out = []
        for r in self.conn.execute("""
            SELECT id, locator_type, start_pos, end_pos, evidence FROM observation
            WHERE content_id=? AND workspace_id=?
              AND modality='structure' AND evidence_type='division'
            ORDER BY start_pos""", (content_id, self.workspace_id)):
            ev = _unjson(r["evidence"]) or {}
            out.append({"id": r["id"], "idx": ev.get("idx"),
                        "locator_type": r["locator_type"],
                        "start_pos": r["start_pos"], "end_pos": r["end_pos"],
                        "title": ev.get("title"), "origin": ev.get("origin"),
                        "inputs": ev.get("inputs"),
                        "encoder": ev.get("encoder")})
        return out

    @staticmethod
    def _reading_row(r, ev=None) -> dict[str, Any]:
        ev = ev if ev is not None else (_unjson(r["evidence"]) or {})
        return {"id": r["id"], "locator_type": r["locator_type"],
                "start_pos": r["start_pos"], "end_pos": r["end_pos"],
                "reading": r["text"], "basis": ev.get("basis"),
                "model": ev.get("model"), "material": ev.get("material")}

    def readings_for(self, content_id: int) -> list[dict[str, Any]]:
        return [self._reading_row(r) for r in self.conn.execute("""
            SELECT id, locator_type, start_pos, end_pos, evidence, text FROM observation
            WHERE content_id=? AND workspace_id=?
              AND modality='analysis' AND evidence_type='reading'
            ORDER BY start_pos""", (content_id, self.workspace_id))]

    def _stale_entity_readings(self, content_id: int | None = None) -> None:
        """Drop the ranked stretches this content could have changed.

        A rollup only a stage rebuilds is confidently wrong in between: readings,
        claims and divisions all change which stretches an entity is most part of.
        Scoped to the entities this content names; the next read recomputes them.
        """
        if content_id is None:
            self.conn.execute("DELETE FROM entity_reading WHERE workspace_id=?",
                              (self.workspace_id,))
            return
        self.conn.execute("""
            DELETE FROM entity_reading
             WHERE workspace_id=? AND entity_id IN (
               SELECT DISTINCT a.entity_id FROM assertion a
               JOIN observation o ON o.id = a.observation_id
               WHERE o.content_id=?)""", (self.workspace_id, content_id))

    def add_readings(self, content_id: int, readings: Iterable[dict],
                     run_id: int) -> int:
        """Readings of spans of this content. rows: {locator_type, start_pos, end_pos,
        reading, basis, model, material}. A reading of the IDENTICAL span is
        superseded (its vectors go by cascade). Nothing else is touched: a reading is
        never deleted by a stage that did not buy it."""
        n = 0
        with self.conn:
            self._fence(run_id)
            for r in readings:
                if not (r.get("reading") or "").strip():
                    continue
                start, end = float(r["start_pos"]), float(r["end_pos"])
                self.conn.execute("""
                    DELETE FROM observation WHERE content_id=? AND workspace_id=?
                      AND modality='analysis' AND evidence_type='reading'
                      AND start_pos=? AND end_pos=?""",
                    (content_id, self.workspace_id, start, end))
                self.conn.execute("""
                    INSERT INTO observation(workspace_id,content_id,locator_type,
                        start_pos,end_pos,locator,modality,evidence_type,local_label,
                        cluster_id,evidence,text,produced_by_run_id)
                    VALUES(?,?,?,?,?,NULL,'analysis','reading',NULL,NULL,?,?,?)""",
                    (self.workspace_id, content_id, r.get("locator_type") or "seconds",
                     start, end,
                     _json({"basis": r.get("basis"), "model": r.get("model"),
                            "material": r.get("material")}),
                     r["reading"], run_id))
                n += 1
            # inside the write and before the return, so a new reading stales the
            # entity's ranked stretches
            if n:
                self._stale_entity_readings(content_id)
        return n

    def section_activities_for(self, content_id: int) -> list[dict[str, Any]]:
        out = []
        for r in self.conn.execute("""
            SELECT id, start_pos, end_pos, evidence, text FROM observation
            WHERE content_id=? AND workspace_id=?
              AND modality='analysis' AND evidence_type='section_activity'
            ORDER BY start_pos, id""", (content_id, self.workspace_id)):
            ev = _unjson(r["evidence"]) or {}
            out.append({"id": r["id"], "reading_id": ev.get("reading_id"),
                        "activity": r["text"] or None, "evidence": ev.get("evidence"),
                        "version": ev.get("version"),
                        "start_pos": r["start_pos"], "end_pos": r["end_pos"]})
        return out

    def content_summary_for(self, content_id: int) -> "dict[str, Any] | None":
        """The summary of this content: {id, line, version, model, points, run_id},
        or None. One row at most, which `uq_observation_analysis` enforces."""
        r = self.conn.execute("""
            SELECT id, evidence, text, produced_by_run_id FROM observation
            WHERE content_id=? AND workspace_id=?
              AND modality='analysis' AND evidence_type='content_summary'
            ORDER BY id DESC LIMIT 1""", (content_id, self.workspace_id)).fetchone()
        if r is None:
            return None
        ev = _unjson(r["evidence"]) or {}
        return {"id": r["id"], "line": ev.get("line") or r["text"] or "",
                "version": ev.get("version"), "model": ev.get("model"),
                "points": list(ev.get("points") or []),
                "run_id": r["produced_by_run_id"]}

    def replace_section_activities(self, content_id: int, labelled: Iterable[dict],
                                   run_id: int) -> int:
        """Labels of readings of this content. rows: {reading_id, locator_type,
        start_pos, end_pos, version, activities: [{activity, evidence}]}. The label
        rows on each reading's SPAN go first, whatever their version or reading: a
        span holds one reading, so this also clears labels of a reading the span no
        longer has. An empty `activities` writes one row with no label, the record
        that the reading was labelled and nothing applied."""
        n = 0
        with self.conn:
            self._fence(run_id)
            for r in labelled:
                start, end = float(r["start_pos"]), float(r["end_pos"])
                self.conn.execute("""
                    DELETE FROM observation WHERE content_id=? AND workspace_id=?
                      AND modality='analysis' AND evidence_type='section_activity'
                      AND start_pos=? AND end_pos=?""",
                    (content_id, self.workspace_id, start, end))
                for t in (r.get("activities") or [{"activity": None, "evidence": None}]):
                    self.conn.execute("""
                        INSERT INTO observation(workspace_id,content_id,locator_type,
                            start_pos,end_pos,locator,modality,evidence_type,local_label,
                            cluster_id,evidence,text,produced_by_run_id)
                        VALUES(?,?,?,?,?,NULL,'analysis','section_activity',NULL,NULL,?,?,?)""",
                        (self.workspace_id, content_id, r.get("locator_type") or "seconds",
                         start, end,
                         _json({"evidence": t.get("evidence"), "version": r["version"],
                                "reading_id": int(r["reading_id"])}),
                         t.get("activity") or None, run_id))
                    n += 1
        return n

    def readings_by_id(self, reading_ids):
        """Readings as renderable documents: the content they belong to and the title
        of the division on the same span, if one exists."""
        ids = [int(i) for i in reading_ids]
        if not ids:
            return []
        marks = ",".join("?" * len(ids))
        out = []
        for r in self.conn.execute(f"""
            SELECT o.id, o.content_id, o.locator_type, o.start_pos, o.end_pos,
                   o.evidence, o.text, c.external_id, c.title AS content_title, c.uri,
                   c.extent_unit, c.published_at,
                   (SELECT d.evidence FROM observation d
                     WHERE d.content_id=o.content_id AND d.modality='structure'
                       AND d.evidence_type='division'
                       AND d.start_pos=o.start_pos AND d.end_pos=o.end_pos
                     LIMIT 1) AS division
            FROM observation o JOIN content c ON c.id = o.content_id
            WHERE o.id IN ({marks}) AND o.workspace_id=?
              AND o.modality='analysis' AND o.evidence_type='reading'""",
                (*ids, self.workspace_id)):
            div = _unjson(r["division"]) or {}
            out.append({**self._reading_row(r), "content_id": r["content_id"],
                        "title": div.get("title"), "origin": div.get("origin"),
                        "external_id": r["external_id"],
                        "content_title": r["content_title"], "uri": r["uri"],
                        "extent_unit": r["extent_unit"],
                        "published_at": r["published_at"]})
        return out

    # How deep the rollup goes per entity: the most any caller reaches.
    READING_DEPTH = 150

    def phrase_hits(self, phrase: str, limit: int = 40,
                    filters: dict | None = None, surface: str = "speech"):
        """Segments whose text CONTAINS this phrase, literally.

        Not the relevance engine: its phrase matching depends on a tokenizer agreeing
        about what a phrase is, and a literal substring needs no opinion. Served by
        the trigram index. Ordered by position, not score: every hit is equally exact.
        """
        f = filters or {}
        where = ["o.workspace_id = ?", _SURFACE_SQL[surface], "lower(o.text) LIKE ? ESCAPE '\\'"]
        args: list = [self.workspace_id, f"%{_like_escape(phrase.lower())}%"]
        names = [n for n in (f.get("speaker") or []) if n]
        if names:
            where.append("""EXISTS (SELECT 1 FROM assertion a JOIN entity e ON e.id=a.entity_id
                            WHERE a.observation_id=o.id AND a.needs_review=0
                              AND lower(e.name) IN (SELECT value FROM json_each(?)))""")
            args.append(json.dumps([n.lower() for n in names]))
        if f.get("year_from"):
            where.append("c.published_at >= ?")
            args.append(f"{f['year_from']}-01-01")
        if f.get("year_to"):
            where.append("c.published_at <= ?")
            args.append(f"{f['year_to']}-12-31")
        args.append(limit)
        rows = self.conn.execute(f"""
            SELECT o.id AS observation_id, o.content_id, o.text, o.start_pos,
                   c.title AS content_title, c.published_at
            FROM observation o JOIN content c ON c.id = o.content_id
            WHERE {" AND ".join(where)}
            ORDER BY c.published_at DESC, o.start_pos
            LIMIT ?""", tuple(args)).fetchall()
        return [SearchHit(content_id=r["content_id"],
                          observation_id=r["observation_id"],
                          text=r["text"] or "", start_pos=r["start_pos"] or 0.0,
                          score=1.0, content_title=r["content_title"],
                          published_at=r["published_at"]) for r in rows]

    def entity_readings(self, entity_id: int, limit: int = 12,
                        sample: int = 1500):
        """Readings of the stretches an entity is part of, best share first.

        From the rollup, computing on a miss, so a rollup that has not caught up is
        slow, never wrong.
        """
        rows = self._entity_readings_rolled(entity_id, limit)
        # never built, or built before this entity existed. Read again once and no
        # more: an entity no reading covers stays empty however often it is built
        if not rows and self.rebuild_entity_readings(entity_id):
            rows = self._entity_readings_rolled(entity_id, limit)
        return [self._reading_out(r) for r in rows]

    def _entity_readings_rolled(self, entity_id: int, limit: int) -> list:
        # the biggest share first; among equals, the oldest first. Said here, not in
        # the SQL, where the plan check reads a comment as the rest of the query
        return self.conn.execute("""
            SELECT rd.id, rd.locator_type, rd.start_pos, rd.end_pos,
                   rd.evidence, rd.text,
                   c.external_id, c.title AS content_title, c.published_at,
                   c.extent_unit, c.uri,
                   (SELECT d.evidence FROM observation d
                     WHERE d.content_id=rd.content_id AND d.modality='structure'
                       AND d.evidence_type='division'
                       AND d.start_pos=rd.start_pos AND d.end_pos=rd.end_pos
                     LIMIT 1) AS division,
                   er.share
            FROM entity_reading er
            JOIN observation rd ON rd.id = er.observation_id
            JOIN content c ON c.id = rd.content_id
            WHERE er.workspace_id=? AND er.entity_id=?
            ORDER BY er.share DESC, c.published_at IS NULL, c.published_at ASC, rd.start_pos ASC
            LIMIT ?""", (self.workspace_id, entity_id, limit)).fetchall()

    def _reading_out(self, r) -> dict:
        div = _unjson(r["division"]) or {}
        return {**self._reading_row(r), "title": div.get("title"),
                "external_id": r["external_id"],
                "content_title": r["content_title"],
                "published_at": r["published_at"],
                "extent_unit": r["extent_unit"], "uri": r["uri"],
                "share": r["share"]}

    def rebuild_entity_readings(self, entity_id: int | None = None) -> int:
        """Recompute the ranked stretches, for one entity or every one."""
        ws = self.workspace_id
        ids = ([entity_id] if entity_id is not None
               else sorted(self.entity_names()))
        n = 0
        with self.conn:
            for eid in ids:
                got = self._entity_readings_live(eid, limit=self.READING_DEPTH)
                self.conn.execute(
                    "DELETE FROM entity_reading WHERE workspace_id=? AND entity_id=?",
                    (ws, eid))
                for rank, row in enumerate(got):
                    self.conn.execute("""
                        INSERT INTO entity_reading(workspace_id, entity_id, rank,
                            observation_id, share, held)
                        VALUES(?,?,?,?,?,?)""",
                        (ws, eid, rank, row["id"],
                         float(row.get("share") or 0.0),
                         float(row.get("share") or 0.0)))
                n += 1
            if entity_id is None:
                self.conn.execute("""
                    INSERT INTO rollup_state(workspace_id, rollup, built_at, stale)
                    VALUES(?, ?, datetime('now'), 0)
                    ON CONFLICT(workspace_id, rollup)
                    DO UPDATE SET built_at=excluded.built_at, stale=0""",
                    (ws, rollup_mod.ENTITY_READINGS))
        return n

    def _entity_readings_live(self, entity_id: int, limit: int = 12,
                        sample: int = 1500):
        """Readings of the stretches a person spoke or was seen in, best share
        first, ranked over the person's LONGEST `sample` spans.

        SETTLED CLAIMS ONLY: a `needs_review` assertion is the machine asking a
        question, and this feeds a PUBLIC page. The role stays open (a guest on camera
        without a line belongs here); the unreviewed method does not."""
        out = []
        for r in self.conn.execute("""
            WITH spoke AS (
                SELECT seg.content_id AS cid, seg.start_pos AS s, seg.end_pos AS e
                FROM assertion a JOIN observation seg ON seg.id = a.observation_id AND seg.modality='speech'
                WHERE a.entity_id = ? AND a.role = 'speaker' AND a.needs_review = 0
                ORDER BY seg.end_pos - seg.start_pos DESC LIMIT ?
            ), seen AS (
                SELECT o.content_id AS cid, o.start_pos AS s, o.end_pos AS e
                FROM assertion a JOIN observation o ON o.id = a.observation_id
                WHERE a.entity_id = ? AND a.role = 'present' AND a.needs_review = 0
                ORDER BY o.end_pos - o.start_pos DESC LIMIT ?
            ), spans AS (
                SELECT cid, s, e FROM spoke UNION ALL SELECT cid, s, e FROM seen
            ), appears AS (
                SELECT rd.id AS reading_id,
                       SUM(MIN(spans.e, rd.end_pos) - MAX(spans.s, rd.start_pos)) AS held
                FROM observation rd
                JOIN spans ON spans.cid = rd.content_id
                          AND spans.e > rd.start_pos AND spans.s < rd.end_pos
                WHERE rd.workspace_id = ? AND rd.modality='analysis'
                  AND rd.evidence_type='reading'
                GROUP BY rd.id)
            SELECT rd.id, rd.locator_type, rd.start_pos, rd.end_pos, rd.evidence, rd.text,
                   c.external_id, c.title AS content_title, c.published_at,
                   c.extent_unit, c.uri,
                   (SELECT d.evidence FROM observation d
                     WHERE d.content_id=rd.content_id AND d.modality='structure'
                       AND d.evidence_type='division'
                       AND d.start_pos=rd.start_pos AND d.end_pos=rd.end_pos
                     LIMIT 1) AS division,
                   MIN(appears.held / NULLIF(rd.end_pos - rd.start_pos, 0), 1.0) AS share
            FROM appears
            JOIN observation rd ON rd.id = appears.reading_id
            JOIN content c ON c.id = rd.content_id
            ORDER BY share DESC, appears.held DESC
            LIMIT ?""", (entity_id, sample, entity_id, sample, self.workspace_id, limit)):
            div = _unjson(r["division"]) or {}
            out.append({**self._reading_row(r), "title": div.get("title"),
                        "external_id": r["external_id"],
                        "content_title": r["content_title"],
                        "published_at": r["published_at"],
                        "extent_unit": r["extent_unit"], "uri": r["uri"],
                        "share": r["share"]})
        return out

    def iter_reading_vectors(self, model: str | None = None):
        """(reading_id, vector) for readings, streamed like the segment twin."""
        for r in self.conn.execute("""
            SELECT e.observation_id, e.vec, e.dim FROM embedding e
            JOIN observation o ON o.id = e.observation_id
            WHERE o.workspace_id=? AND e.modality='reading'
              AND o.modality='analysis' AND o.evidence_type='reading'
              AND (? IS NULL OR e.model=?)""", (self.workspace_id, model, model)):
            yield int(r[0]), _decode_vec(r[1], r[2])

    def clear_reading_embeddings(self, content_id: int, model: str | None = None) -> None:
        with self.conn:
            self.conn.execute("""
            DELETE FROM embedding WHERE modality='reading' AND (? IS NULL OR model=?)
            AND observation_id IN
            (SELECT id FROM observation WHERE content_id=? AND workspace_id=?
               AND modality='analysis' AND evidence_type='reading')""",
                (model, model, content_id, self.workspace_id))

    def replace_segments(self, content_id: int, segments: Iterable[Segment],
                         run_id: int) -> list[int]:
        """Make these this content's segments: observations of modality `speech`,
        evidence_type `segment`. A segment that comes back IDENTICAL (same span, same
        text) keeps its row and id, so what hangs off it by id survives: the text
        vector, the linked words, a mention. Returns ids in the order given."""
        ids, kept = [], []
        with self.conn:
            self._fence(run_id)
            existing = {(r["start_pos"], r["end_pos"], r["text"]): r["id"]
                        for r in self.conn.execute(
                            "SELECT id, start_pos, end_pos, text FROM observation"
                            " WHERE content_id=? AND modality='speech'",
                            (content_id,))}
            for s in segments:
                sid = existing.pop((s.start_pos, s.end_pos, s.text), None)
                if sid is not None:
                    kept.append((s.produced_by_run_id, _json(s.locator), sid))
                    ids.append(sid)
                    continue
                cur = self.conn.execute("""
                    INSERT INTO observation(workspace_id,content_id,locator_type,start_pos,end_pos,
                        locator,modality,evidence_type,local_label,cluster_id,evidence,text,
                        produced_by_run_id)
                    VALUES(?,?,?,?,?,?,'speech','segment',NULL,NULL,NULL,?,?)""",
                    (self.workspace_id, content_id, s.locator_type, s.start_pos, s.end_pos,
                     _json(s.locator), s.text, s.produced_by_run_id))
                ids.append(cur.lastrowid)
            self.conn.executemany("DELETE FROM observation WHERE id=? AND modality='speech'",
                                              [(sid,) for sid in existing.values()])
            self.conn.executemany(
                "UPDATE observation SET produced_by_run_id=?, locator=? WHERE id=?", kept)
            self._touch_frequency()
        return ids

    def replace_observations(self, content_id: int,
                             observations: Iterable[Observation],
                             modality: str | None = None,
                             run_id: int | None = None,
                             evidence_type: str | None = None,
                             evidence_types: "set[str] | None" = None,
                             force: bool = False) -> list[int]:
        """Replace this content's observations. Scope by modality when the caller owns
        only one: an unscoped delete lets a face pass wipe the voice turns.

        Refuses when the rows it would delete carry a human label (see the port)."""
        where = "o.content_id=?"
        args: list = [content_id]
        if modality:
            where += " AND o.modality=?"
            args.append(modality)
        if modality and evidence_types:
            marks = ",".join(["?"] * len(evidence_types))
            where += f" AND o.evidence_type IN ({marks})"
            args.extend(sorted(evidence_types))
        elif modality and evidence_type:
            where += " AND o.evidence_type=?"
            args.append(evidence_type)
        with self.conn:
            self._fence(run_id)
            if not force:
                marks = ",".join(["?"] * len(HUMAN_METHODS))
                row = self.conn.execute(
                    "SELECT COUNT(*) AS n FROM assertion a"
                    "  JOIN observation o ON o.id=a.observation_id"
                    f" WHERE {where} AND a.method IN ({marks})",
                    (*args, *HUMAN_METHODS)).fetchone()
                if row and row["n"]:
                    raise LabelledContent(
                        f"content {content_id} carries {row['n']} human "
                        f"label(s) on rows this run would delete; re-running "
                        f"would destroy them. `unlabel` first, or pass "
                        f"force=True having dealt with them (#1023)")
            if modality and evidence_types:
                # The kinds this caller writes, and nothing beside them: `analyze` shares
                # `modality='analysis'` with the PAID readings.
                marks = ",".join(["?"] * len(evidence_types))
                self.conn.execute(
                    "DELETE FROM observation WHERE content_id=? AND modality=?"
                    f" AND evidence_type IN ({marks})",
                    (content_id, modality, *sorted(evidence_types)))
            elif modality and evidence_type:
                # one KIND: divisions and chapters share `structure`, and a re-division
                # must not take the publisher's markers
                self.conn.execute(
                    "DELETE FROM observation WHERE content_id=? AND modality=?"
                    " AND evidence_type=?", (content_id, modality, evidence_type))
            elif modality:
                self.conn.execute(
                    "DELETE FROM observation WHERE content_id=? AND modality=?",
                    (content_id, modality))
            else:
                self.conn.execute("DELETE FROM observation WHERE content_id=?",
                                  (content_id,))
            ids = []
            for o in observations:
                cur = self.conn.execute("""
                    INSERT INTO observation(workspace_id,content_id,locator_type,start_pos,end_pos,
                        locator,modality,evidence_type,local_label,cluster_id,evidence,
                        text,produced_by_run_id) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (self.workspace_id, content_id, o.locator_type, o.start_pos, o.end_pos,
                     _json(o.locator),
                     o.modality, o.evidence_type, o.local_label, o.cluster_id,
                     _json(o.evidence), o.text, o.produced_by_run_id))
                ids.append(cur.lastrowid)
        return ids

    def add_assertions(self, assertions: Iterable[Assertion]) -> None:
        """The same claim made twice is one claim: the unique indexes make a duplicate
        impossible, and this turns the violation into a no-op, because re-asserting
        what is known is not a failure."""
        self.conn.executemany("""
            INSERT INTO assertion(observation_id,entity_id,role,method,
                confidence,needs_review,produced_by_run_id) VALUES(?,?,?,?,?,?,?)
            ON CONFLICT DO NOTHING""",
            [(a.observation_id, a.entity_id, a.role, a.method,
              a.confidence, int(a.needs_review), a.produced_by_run_id)
             for a in assertions])
        self._touch_frequency()
        self.conn.commit()
        self._stale_entity_readings()

    def iter_observations(self, modality: str | None = None,
                          with_embedding: bool = False,
                          cluster_ids: "set[int] | None" = None,
                          per_cluster: int | None = None,
                          after: int | None = None
                          ) -> Iterator[tuple[Observation, bytes | None]]:
        if per_cluster:
            yield from self._sampled_observations(modality, cluster_ids,
                                                  per_cluster)
            return
        if with_embedding:
            # One embedding per observation, the newest: a plain join yields a row per
            # vector, and a duplicate would enter clustering twice.
            #
            # A correlated MAX where Postgres uses a LATERAL: sqlite has none. The
            # conformance suite proves both dialects pick the same embedding.
            q = """SELECT o.*, e.vec, e.dim FROM observation o
                   JOIN embedding e ON e.id = (
                       SELECT MAX(x.id) FROM embedding x
                        WHERE x.observation_id=o.id)"""
        else:
            q = "SELECT o.*, NULL AS vec, NULL AS dim FROM observation o"
        q += " WHERE o.workspace_id=?"
        params: tuple = (self.workspace_id,)
        if modality:
            q += " AND o.modality=?"
            params = (self.workspace_id, modality)
        # Narrowed HERE, not by the caller afterwards: the cost is decoding every
        # vector, and a Python-side filter pays it in full.
        if cluster_ids:
            ids = [int(x) for x in cluster_ids]
            q += " AND o.cluster_id IN (" + ",".join(['?'] * len(ids)) + ")"
            params = params + tuple(ids)
        if after is not None:
            q += " AND o.id > ?"
            params = params + (int(after),)
        for r in self.conn.execute(q, params):
            yield self._observation(r), _decode_vec(r["vec"], r["dim"])

    @staticmethod
    def _observation(r) -> Observation:
        """One row to one Observation, shared by the sampled and the full path."""
        return Observation(
            id=r["id"], content_id=r["content_id"],
            locator_type=r["locator_type"], start_pos=r["start_pos"],
            end_pos=r["end_pos"], modality=r["modality"],
            evidence_type=r["evidence_type"], local_label=r["local_label"],
            cluster_id=r["cluster_id"], locator=_unjson(r["locator"]),
            evidence=_unjson(r["evidence"]), text=r["text"],
            produced_by_run_id=r["produced_by_run_id"])

    def iter_segments(self, content_id: int | None = None) -> Iterator[Segment]:
        q = "SELECT * FROM observation WHERE modality='speech' AND workspace_id=?"
        params: tuple = (self.workspace_id,)
        if content_id is not None:
            q += " AND content_id=?"
            params = (self.workspace_id, content_id)
        q += " ORDER BY content_id, start_pos"
        for r in self.conn.execute(q, params):
            yield Segment(
                id=r["id"], content_id=r["content_id"], locator_type=r["locator_type"],
                start_pos=r["start_pos"], end_pos=r["end_pos"], text=r["text"],
                locator=_unjson(r["locator"]),
                produced_by_run_id=r["produced_by_run_id"])

    def entity_id(self, name: str, type: str = "person") -> int:
        row = self.conn.execute("SELECT id FROM entity WHERE workspace_id=? AND name=?",
                                (self.workspace_id, name)).fetchone()
        if row:
            return row["id"]
        if self.conn.execute("SELECT 1 FROM entity_suppression WHERE workspace_id=? AND name=?",
                             (self.workspace_id, name)).fetchone():
            raise ValueError(f"{name!r} was purged from this workspace and is not enrolled again (#612)")
        cur = self.conn.execute("INSERT INTO entity(workspace_id,type,name) VALUES(?,?,?)",
                                (self.workspace_id, type, name))
        self.conn.commit()
        return cur.lastrowid

    def get_entities(self) -> list[Entity]:
        return [Entity(id=r["id"], name=r["name"], type=r["type"],
                       gallery_override=(None if r["gallery_override"] is None
                                         else bool(r["gallery_override"])),
                       metadata=_unjson(r["metadata"]))
                for r in self.conn.execute(
                    "SELECT * FROM entity WHERE workspace_id=? ORDER BY name",
                    (self.workspace_id,))]

    def set_gallery_override(self, entity_id: int, value: bool | None) -> None:
        self.conn.execute(
            "UPDATE entity SET gallery_override=? WHERE id=? AND workspace_id=?",
            (None if value is None else int(value), entity_id, self.workspace_id))
        self.conn.commit()

    def segment_vector_models(self, modality: str = "text") -> list[tuple[str, int]]:
        """(model, vector count) over this workspace's segment vectors, biggest first.

        The DB is the only witness to what wrote them: editing `embed.model` marks
        nothing stale, so config and storage can disagree indefinitely.
        """
        return [(r["model"], r["n"]) for r in self.conn.execute("""
            SELECT e.model AS model, COUNT(*) AS n FROM embedding e
            JOIN observation s ON s.id=e.observation_id AND s.workspace_id=? AND s.modality='speech'
            WHERE e.modality=?
            GROUP BY e.model ORDER BY n DESC""", (self.workspace_id, modality))]

    def set_entity_metadata(self, entity_id: int, patch: dict) -> None:
        # Read-modify-write inside one transaction; a None value removes its key.
        with self.conn:
            row = self.conn.execute(
                "SELECT metadata FROM entity WHERE id=? AND workspace_id=?",
                (entity_id, self.workspace_id)).fetchone()
            if row is None:
                return
            meta = _unjson(row["metadata"]) or {}
            for k, v in patch.items():
                if v is None:
                    meta.pop(k, None)
                else:
                    meta[k] = v
            self.conn.execute(
                "UPDATE entity SET metadata=? WHERE id=? AND workspace_id=?",
                (_json(meta), entity_id, self.workspace_id))

    def labelled_extent(self, modality: str = "voice"):
        # `labelled_vectors` minus the vector decode: the SAME embedding join, since
        # only a turn with an embedding can teach a print. A Python comment, because a
        # SQL comment would comment out the rest of the query once the planning
        # invariant collapses it to one line.
        return [(r["entity_id"], r["published_at"], float(r["extent"] or 0.0))
                for r in self.conn.execute("""
            SELECT a.entity_id, c.published_at,
                   (o.end_pos - o.start_pos) AS extent
            FROM assertion a
            JOIN observation o ON o.id = a.observation_id
            JOIN embedding e ON e.observation_id = o.id AND e.modality=?
            JOIN content c ON c.id = o.content_id
            WHERE a.method='human'
              AND o.workspace_id=?""", (modality, self.workspace_id))]

    def entity_prints(self, modality: str = "voice"):
        return [(r["entity_id"], r["partition"]) for r in self.conn.execute("""
            SELECT em.entity_id, em.partition FROM embedding em
            JOIN entity e ON e.id=em.entity_id AND e.workspace_id=?
            WHERE em.modality=? AND em.entity_id IS NOT NULL
            ORDER BY em.entity_id, em.partition""", (self.workspace_id, modality))]

    def iter_segment_vectors(self, modality: str = "text", model: str | None = None,
                             filters: dict | None = None, after: int | None = None
                             ) -> Iterator[tuple[int, "np.ndarray"]]:
        """(observation_id, decoded vector), streamed: only the store knows the stored
        float width (see _decode_vec).

        `filters` takes the same keys as `SearchIndex.query`, applied HERE rather than
        after ranking: a post-hoc filter over a fixed top-K returns too few hits for a
        rare speaker. The speaker predicate is a SUPERSET (any non-flagged speaker
        assertion), so callers must confirm against the returned document.

        One vector per segment, and the dedup respects `model`: otherwise filtering
        to one encoder drops every segment whose newest vector came from the other.
        """
        f = filters or {}
        speaker = f.get("speaker") or None
        if isinstance(speaker, str):
            speaker = [speaker]
        # sqlite has no array parameter: one `?` per name, spliced into the
        # subquery's `IN (...)`; the outer NULL guard keeps its one `?`
        names = ",".join("?" * len(speaker)) if speaker else "?"
        name_args = list(speaker) if speaker else [None]
        year_from = f"{f['year_from']}-01-01" if f.get("year_from") else None
        year_to = f"{f['year_to']}-12-31" if f.get("year_to") else None
        # The speaker predicate must stay `IN (subquery)`, not a correlated EXISTS:
        # orders of magnitude slower and nothing warns. Re-check EXPLAIN QUERY PLAN
        # before rewriting it.
        since = f" AND e.observation_id > {int(after)}" if after is not None else ""
        for r in self.conn.execute(f"""
            SELECT e.observation_id, e.vec, e.dim FROM embedding e
            JOIN observation s ON s.id=e.observation_id AND s.workspace_id=? AND s.modality='speech'
            JOIN content c ON c.id=s.content_id
            WHERE e.modality=?{since}
              AND (? IS NULL OR e.model=?)
              AND (? IS NULL OR c.published_at >= ?)
              AND (? IS NULL OR c.published_at <= ?)
              AND (? IS NULL OR e.observation_id IN (
                    SELECT a.observation_id FROM assertion a
                      JOIN entity en ON en.id=a.entity_id
                     WHERE en.workspace_id=? AND en.name IN ({names})
                       AND a.role='speaker' AND a.needs_review=0))
              AND e.id = (SELECT MAX(x.id) FROM embedding x
                          WHERE x.observation_id=e.observation_id AND x.modality=e.modality
                            AND (? IS NULL OR x.model=?))
            """, (self.workspace_id, modality, model, model, year_from, year_from,
                  year_to, year_to, speaker and 1, self.workspace_id, *name_args,
                  model, model)):
            yield r["observation_id"], _decode_vec(r["vec"], r["dim"])

    @staticmethod
    def _bool_flags(rows):
        """sqlite has no boolean, so a comparison comes back 1/0 where postgres
        returns true/false. The port promises one shape, so it is normalised here."""
        for r in rows:
            v = r.get("speaker_verified")
            if v is not None:
                r["speaker_verified"] = bool(v)
        return rows

    def segments_in_range(self, content_id: int, start_pos: float,
                          end_pos: float) -> list[dict[str, Any]]:
        """Segments overlapping a time window, in order. Same document shape as
        segments_by_id."""
        return self._bool_flags([dict(r) for r in self.conn.execute("""
            SELECT s.id AS observation_id, s.content_id, s.start_pos, s.end_pos,
                   s.text, c.title AS content_title, c.published_at,
                   c.external_id,
                   -- The best speaker this segment has, settled or not, with a
                   -- flag saying which (#532). See the postgres twin for why
                   -- only the DISPLAY queries do this.
                   (SELECT e.name FROM assertion a JOIN entity e ON e.id=a.entity_id
                     WHERE a.observation_id=s.id AND a.role='speaker'
                     ORDER BY a.needs_review ASC, a.confidence DESC
                     LIMIT 1) AS speaker,
                   (SELECT a.needs_review = 0 FROM assertion a
                     WHERE a.observation_id=s.id AND a.role='speaker'
                     ORDER BY a.needs_review ASC, a.confidence DESC
                     LIMIT 1) AS speaker_verified,
                   (SELECT json_extract(ch.evidence,'$.title') FROM observation ch
                     WHERE ch.content_id=s.content_id
                       AND ch.modality='structure' AND ch.evidence_type='chapter'
                       AND s.start_pos >= ch.start_pos
                       AND s.start_pos < ch.end_pos
                     ORDER BY ch.start_pos LIMIT 1) AS chapter
            FROM observation s JOIN content c ON c.id=s.content_id
            WHERE s.modality='speech' AND s.workspace_id=? AND s.content_id=?
              AND s.end_pos >= ? AND s.start_pos <= ?
            ORDER BY s.start_pos""",
            (self.workspace_id, content_id, start_pos, end_pos))])

    def segments_by_id(self, segment_ids) -> list[dict[str, Any]]:
        """Flat documents for specific segments, the shape segments_for_index
        produces, so a semantic hit and a keyword hit render identically."""
        ids = list(segment_ids)
        if not ids:
            return []
        marks = ",".join("?" * len(ids))
        rows = self.conn.execute(f"""
            SELECT s.id AS observation_id, s.content_id, s.start_pos, s.end_pos,
                   s.text, c.title AS content_title, c.published_at,
                   c.external_id,
                   -- The best speaker this segment has, settled or not, with a
                   -- flag saying which (#532). See the postgres twin for why
                   -- only the DISPLAY queries do this.
                   (SELECT e.name FROM assertion a JOIN entity e ON e.id=a.entity_id
                     WHERE a.observation_id=s.id AND a.role='speaker'
                     ORDER BY a.needs_review ASC, a.confidence DESC
                     LIMIT 1) AS speaker,
                   (SELECT a.needs_review = 0 FROM assertion a
                     WHERE a.observation_id=s.id AND a.role='speaker'
                     ORDER BY a.needs_review ASC, a.confidence DESC
                     LIMIT 1) AS speaker_verified,
                   (SELECT json_extract(ch.evidence,'$.title') FROM observation ch
                     WHERE ch.content_id=s.content_id
                       AND ch.modality='structure' AND ch.evidence_type='chapter'
                       AND s.start_pos >= ch.start_pos
                       AND s.start_pos < ch.end_pos
                     ORDER BY ch.start_pos LIMIT 1) AS chapter
            FROM observation s JOIN content c ON c.id=s.content_id
            WHERE s.modality='speech' AND s.workspace_id=? AND s.id IN ({marks})""",
            (self.workspace_id, *ids))
        return self._bool_flags([dict(r) for r in rows])

    def segments_for_index(self, since_run_id: int | None = None,
                           content_id: int | None = None
                           ) -> Iterator[dict[str, Any]]:
        """One flat document per segment. The speaker is the highest-confidence
        non-flagged assertion, so an index never surfaces a guess as settled."""
        q = """
        SELECT s.id AS observation_id, s.content_id, s.start_pos, s.end_pos, s.text,
               c.title AS content_title, c.published_at, c.external_id,
               (SELECT e.name FROM assertion a JOIN entity e ON e.id=a.entity_id
                 WHERE a.observation_id=s.id AND a.role='speaker' AND a.needs_review=0
                 ORDER BY a.confidence DESC LIMIT 1) AS speaker,
               (SELECT json_extract(ch.evidence,'$.title') FROM observation ch
                 WHERE ch.content_id=s.content_id
                   AND ch.modality='structure' AND ch.evidence_type='chapter'
                   AND s.start_pos >= ch.start_pos
                   AND s.start_pos < ch.end_pos
                 ORDER BY ch.start_pos LIMIT 1) AS chapter
        FROM observation s JOIN content c ON c.id=s.content_id
        WHERE s.modality='speech' AND s.workspace_id=?"""
        params: list = [self.workspace_id]
        if since_run_id is not None:
            q += " AND s.produced_by_run_id > ?"
            params.append(since_run_id)
        if content_id is not None:
            q += " AND s.content_id = ?"
            params.append(content_id)
        for r in self.conn.execute(q, tuple(params)):
            yield dict(r)

    # ORDER BY cannot be parameterised, so the clause is chosen from this fixed
    # map and never built from request text
    SORTS = {
        # Every order ends on c.id: the page is picked by an inner query and
        # re-ordered outside it, and only a deterministic order agrees about ties.
        "recent":   "c.published_at DESC, c.id DESC",
        "oldest":   "c.published_at ASC, c.id ASC",
        "longest":  "duration DESC NULLS LAST, c.id DESC",
        "shortest": "duration ASC NULLS LAST, c.id ASC",
        "named":    "speakers DESC, c.published_at DESC, c.id DESC",
        "title":    "c.title ASC, c.id ASC",
    }

    # The one aggregate a sort must evaluate corpus-wide for a correct global
    # order; every other rollup is display-only and waits for the page.
    _SORT_KEYS = {
        # the content's own length; the transcript's reach only where the source
        # gave none, as `catalogue()` reads it
        "longest":  ",\n                       COALESCE(c.extent, (SELECT MAX(end_pos) FROM observation s"
                    " WHERE s.content_id=c.id AND s.modality='speech')) AS duration",
        "shortest": ",\n                       COALESCE(c.extent, (SELECT MAX(end_pos) FROM observation s"
                    " WHERE s.content_id=c.id AND s.modality='speech')) AS duration",
        "named":    ",\n                       (SELECT COUNT(DISTINCT a.entity_id)"
                    " FROM assertion a JOIN observation s ON s.id=a.observation_id AND s.modality='speech'"
                    " WHERE s.content_id=c.id AND a.role='speaker'"
                    " AND a.needs_review=0) AS speakers",
    }

    # `looked` filters on the same EXISTS the projected column answers with,
    # duplicated because WHERE cannot reference a select alias.
    _LOOKED = {True: " AND EXISTS(SELECT 1 FROM observation o"
                     " WHERE o.content_id=c.id AND o.modality='face')",
               False: " AND NOT EXISTS(SELECT 1 FROM observation o"
                      " WHERE o.content_id=c.id AND o.modality='face')",
               None: ""}

    def evictable_media(self, limit: int = 200) -> list[dict]:
        return [dict(r) for r in self.conn.execute("""
            SELECT id, external_id, media_path, media_key
            FROM content c
            WHERE workspace_id=?
              AND media_path IS NOT NULL AND media_key IS NOT NULL
              AND NOT EXISTS (SELECT 1 FROM run r
                               WHERE r.content_id = c.id AND r.status='running')
            ORDER BY id
            LIMIT ?""", (self.workspace_id, int(limit)))]

    def heard_by_content(self, settled_only: bool = True, floor_s: float = 0.0):
        return self._names_by_content("speech", "speaker", settled_only, floor_s)

    def seen_by_content(self, settled_only: bool = True, floor_s: float = 0.0):
        return self._names_by_content("face", "present", settled_only, floor_s)

    def _names_by_content(self, modality: str, role: str, settled_only: bool,
                          floor_s: float):
        """The one grouped read behind heard/seen: who holds `role` on `modality`
        observations in each content, summed by extent, under the public gates."""
        gate = " AND a.needs_review=0" if settled_only else ""
        out: dict[str, list[str]] = {}
        for r in self.conn.execute(f"""
            SELECT c.external_id, e.name, SUM(o.end_pos - o.start_pos) AS secs
            FROM assertion a
            JOIN observation o ON o.id=a.observation_id AND o.modality=?
            JOIN content c ON c.id=o.content_id
            JOIN entity e ON e.id=a.entity_id
            WHERE c.workspace_id=? AND c.excluded_at IS NULL
              AND a.role=?{gate}
            GROUP BY c.external_id, e.name
            HAVING SUM(o.end_pos - o.start_pos) >= ?
            ORDER BY c.external_id, secs DESC""",
                (modality, self.workspace_id, role, float(floor_s))):
            out.setdefault(r["external_id"], []).append(r["name"])
        return out

    def content_published_between(self, start: str, end: str) -> list[dict[str, Any]]:
        return [dict(r) for r in self.conn.execute("""
            SELECT c.id, c.external_id, c.title, c.published_at,
                   COALESCE(c.extent, (SELECT MAX(s.end_pos) FROM observation s
                                        WHERE s.content_id=c.id
                                          AND s.modality='speech')) AS duration,
                   c.extent, c.extent_unit, c.uri, c.type, c.entitlement
            FROM content c WHERE c.workspace_id=? AND c.excluded_at IS NULL
              AND c.published_at >= ? AND c.published_at < ?
            ORDER BY c.published_at, c.id""", (self.workspace_id, str(start), str(end)))]

    def catalogue(self, hide_entitled: bool = False) -> list[dict[str, Any]]:
        # see the Postgres twin; sqlite sorts NULLs first on DESC, hence the
        # explicit NULL ordering, and EXISTS comes back 0/1
        return [{**dict(r), "searchable": bool(r["searchable"])}
                for r in self.conn.execute("""
            SELECT c.external_id, c.title, c.published_at,
                   COALESCE(c.extent, (SELECT MAX(s.end_pos) FROM observation s
                                        WHERE s.content_id=c.id
                                          AND s.modality='speech')) AS duration,
                   EXISTS(SELECT 1 FROM observation s WHERE s.content_id=c.id
                                                       AND s.modality='speech')
                     AS searchable
            FROM content c WHERE c.workspace_id=? AND c.excluded_at IS NULL
            """ + _entitled_gate(hide_entitled) + """
            ORDER BY c.published_at IS NULL, c.published_at DESC, c.id DESC""",
            (self.workspace_id,))]

    def list_content(self, query: str | None = None, limit: int = 60,
                     offset: int = 0, sort: str = "recent",
                     looked: bool | None = None,
                     hide_entitled: bool = False) -> list[dict[str, Any]]:
        """Page first, rollups after: the inner query picks the page's ids computing at
        most the ONE aggregate its sort needs; the display rollups then run for the
        page's rows only. Every sort ends on c.id, so the outer re-order cannot
        disagree about ties."""
        like = f"%{query}%" if query else None
        sort = sort if sort in self.SORTS else "recent"
        order = self.SORTS[sort]
        key = self._SORT_KEYS.get(sort, "")
        return [dict(r) for r in self.conn.execute(f"""
            SELECT c.id, c.external_id, c.title, c.published_at,
                   COALESCE(c.extent, (SELECT MAX(end_pos) FROM observation s
                     WHERE s.content_id=c.id AND s.modality='speech')) AS duration,
                   (SELECT COUNT(*) FROM observation s
                     WHERE s.content_id=c.id AND s.modality='speech') AS segments,
                   (SELECT COUNT(*) FROM observation ch
                     WHERE ch.content_id=c.id AND ch.modality='structure'
                       AND ch.evidence_type='chapter') AS chapters,
                   (SELECT COUNT(DISTINCT a.entity_id) FROM assertion a
                      JOIN observation s ON s.id=a.observation_id AND s.modality='speech'
                     WHERE s.content_id=c.id AND a.role='speaker'
                       AND a.needs_review=0) AS speakers,
                   (SELECT COUNT(DISTINCT a.entity_id) FROM assertion a
                      JOIN observation o ON o.id=a.observation_id
                     WHERE o.content_id=c.id AND o.modality='face') AS faces,
                   /* EXISTS, not COUNT: this asks "was this content looked
                      at for faces", and COUNT(*) counted every face
                      observation to answer it. The LIMIT 1 did nothing -- an
                      aggregate returns one row already. 728ms -> 0.8ms across
                      the archive, with idx_observation_content_modality. */
                   (SELECT EXISTS(SELECT 1 FROM observation o
                     WHERE o.content_id=c.id AND o.modality='face')) AS looked
            FROM content c JOIN (
                SELECT c.id AS page_id{key}
                FROM content c
                WHERE c.workspace_id=? AND c.excluded_at IS NULL AND (? IS NULL OR c.title LIKE ?)
                      {self._LOOKED[looked]}{_entitled_gate(hide_entitled)}
                ORDER BY {order}  /* inventory: whole-workspace rollup */
                LIMIT ? OFFSET ?
            ) page ON page.page_id = c.id
            ORDER BY {order}""",
            (self.workspace_id, like, like, limit, offset))]

    def count_content(self, query: str | None = None,
                      looked: bool | None = None,
                      hide_entitled: bool = False) -> int:
        like = f"%{query}%" if query else None
        return self.conn.execute(
            "SELECT COUNT(*) AS n FROM content c"
            " WHERE c.workspace_id=? AND c.excluded_at IS NULL AND (? IS NULL OR c.title LIKE ?)"
            f"{self._LOOKED[looked]}{_entitled_gate(hide_entitled)}"
            " /* inventory: whole-workspace rollup */",
            (self.workspace_id, like, like)).fetchone()["n"]

    def collection_content_ids(self, collection_id: int) -> list[int]:
        return [r["id"] for r in self.conn.execute(
            "SELECT id FROM content"
            " WHERE workspace_id=? AND collection_id=? AND excluded_at IS NULL"
            " ORDER BY id",
            (self.workspace_id, collection_id))]

    def content_ids_matching(self, query: str | None = None,
                             looked: bool | None = None,
                             hide_entitled: bool = False) -> list[int]:
        like = f"%{query}%" if query else None
        return [r["id"] for r in self.conn.execute(
            f"SELECT id FROM content c"
            f" /* inventory: whole-workspace rollup */"
            f" WHERE c.workspace_id=? AND c.excluded_at IS NULL AND (? IS NULL OR c.title LIKE ?)"
            f"{self._LOOKED[looked]}{_entitled_gate(hide_entitled)} ORDER BY c.id",
            (self.workspace_id, like, like))]

    def content_refs(self, ids: list[int]) -> list[dict[str, Any]]:
        if not ids:
            return []
        marks = ",".join("?" * len(ids))
        return [dict(r) for r in self.conn.execute(
            f"SELECT id, external_id, title FROM content"
            f" WHERE workspace_id=? AND id IN ({marks}) ORDER BY id",
            (self.workspace_id, *ids))]

    def outstanding_assertions(self, modality: str | None = None,
                               limit: int = 50) -> list[dict[str, Any]]:
        """Claims a human has not settled, with the context to judge one. Lowest
        confidence first; the id breaks ties so paging is stable."""
        rows = self.conn.execute("""
            SELECT a.id, a.entity_id, a.role, a.method, a.confidence,
                   e.name AS entity_name,
                   o.modality AS modality, o.content_id AS content_id,
                   c.external_id, c.title,
                   o.start_pos AS start_pos, o.end_pos AS end_pos,
                   o.text AS text
            FROM assertion a
            JOIN entity e ON e.id = a.entity_id
            JOIN observation o ON o.id = a.observation_id
            JOIN content c ON c.id = o.content_id
            WHERE e.workspace_id = ? AND a.needs_review = 1
              AND (? IS NULL OR o.modality = ?)
            ORDER BY COALESCE(a.confidence, 0) ASC, a.id ASC
            LIMIT ?""", (self.workspace_id, modality, modality, limit))
        return [dict(r) for r in rows]

    def record_assertion_verdict(self, assertion_id: int, verdict: str,
                                 reviewer: str | None = None,
                                 note: str | None = None) -> bool:
        """Settle one claim. False when it is not this workspace's.

        `needs_review=0` means settled AND believed, so the verdicts differ:

          confirmed -> clear the flag; every read model already trusts it
          rejected  -> DELETE the claim; the verdict keeps a snapshot, so the
                       trail survives its subject
          unclear   -> clear the flag, keep the claim; a human looked and
                       could not tell, and it must not return forever
        """
        with self.conn:
            row = self.conn.execute(
                "SELECT a.id, a.entity_id, a.role FROM assertion a"
                " JOIN entity e ON e.id = a.entity_id"
                " WHERE a.id = ? AND e.workspace_id = ?",
                (assertion_id, self.workspace_id)).fetchone()
            if not row:
                return False
            self.conn.execute(
                "INSERT INTO assertion_verdict(workspace_id,assertion_id,verdict,"
                "  reviewer,note,entity_id,role,decided_at)"
                " VALUES(?,?,?,?,?,?,?,datetime('now'))"
                " ON CONFLICT(workspace_id,assertion_id) DO UPDATE SET"
                "  verdict=excluded.verdict, reviewer=excluded.reviewer,"
                "  note=excluded.note, decided_at=excluded.decided_at",
                (self.workspace_id, assertion_id, verdict, reviewer, note,
                 row["entity_id"], row["role"]))
            if verdict == "rejected":
                self.conn.execute("DELETE FROM assertion WHERE id=?",
                                  (assertion_id,))
            else:
                self.conn.execute(
                    "UPDATE assertion SET needs_review=0 WHERE id=?",
                    (assertion_id,))
            # AFTER the branch: both arms move a word count.
            self._touch_frequency()
        return True

    def assertion_verdicts(self, limit: int = 50) -> list[dict[str, Any]]:
        """The trail, newest first, including verdicts whose claim is gone."""
        return [dict(r) for r in self.conn.execute(
            "SELECT assertion_id, verdict, reviewer, note, entity_id, role,"
            "       decided_at FROM assertion_verdict"
            " WHERE workspace_id=? ORDER BY decided_at DESC, assertion_id DESC"
            " LIMIT ?", (self.workspace_id, limit))]

    def list_workspaces(self) -> list[dict[str, Any]]:
        # `metadata` parsed, because whether a workspace is private lives there
        return [{**dict(r), "metadata": (_unjson(r["metadata"])
                                         if r["metadata"] else {}) or {}}
                for r in self.conn.execute(
            "SELECT id, slug, name, description, metadata FROM workspace"
            " /* unscoped: every workspace */ ORDER BY name")]

    def delete_workspace(self, slug: str) -> bool | None:
        """Delete an EMPTY workspace. None = no such slug, False = holds something,
        True = deleted.

        The emptiness test lives INSIDE the DELETE: count-then-delete races, and
        content committed in between would be cascaded away. Collections and requests
        are counted too, since they cascade as well and may exist without content.
        """
        with self.conn:
            row = self.conn.execute(
                "SELECT id FROM workspace WHERE slug=?"
                " /* unscoped: delete is by slug */", (slug,)).fetchone()
            if not row:
                return None
            wid = row["id"]
            cur = self.conn.execute(
                "DELETE FROM workspace WHERE id=?"
                " AND NOT EXISTS(SELECT 1 FROM content WHERE workspace_id=?)"
                " AND NOT EXISTS(SELECT 1 FROM collection WHERE workspace_id=?)"
                " AND NOT EXISTS(SELECT 1 FROM request WHERE workspace_id=?)",
                (wid, wid, wid, wid))
            if not cur.rowcount:
                return False
            # Belt and braces beside the cascade: sqlite reuses a freed INTEGER PRIMARY
            # KEY, so the next workspace would otherwise inherit these verdicts.
            self.conn.execute("DELETE FROM cluster_verdict WHERE workspace_id=?",
                              (wid,))
        return True

    def get_workspace(self, slug: str) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT id, slug, name, description, created_at "
            "FROM workspace WHERE slug=? /* unscoped: by slug */", (slug,)
        ).fetchone()
        return dict(row) if row else None

    def create_workspace(self, slug: str, name: str,
                         description: str | None = None) -> int | None:
        """Create one. None when the slug is taken. Explicit, never by side effect."""
        try:
            cur = self.conn.execute(
                "INSERT INTO workspace(slug,name,description) "
                "VALUES(?,?,?)", (slug, name, description))
        except sqlite3.IntegrityError:
            self.conn.rollback()
            return None
        self.conn.commit()
        return cur.lastrowid

    def workspace_metadata(self):
        row = self.conn.execute(
            "SELECT metadata FROM workspace WHERE id=?", (self.workspace_id,)).fetchone()
        return (_unjson(row["metadata"]) if row and row["metadata"] else {}) or {}

    def set_workspace_metadata(self, patch: dict) -> None:
        with self.conn:
            row = self.conn.execute(
                "SELECT metadata FROM workspace WHERE id=?",
                (self.workspace_id,)).fetchone()
            if row is None:
                return
            meta = (_unjson(row["metadata"]) if row["metadata"] else {}) or {}
            for k, v in patch.items():
                if v is None:
                    meta.pop(k, None)
                else:
                    meta[k] = v
            self.conn.execute("UPDATE workspace SET metadata=? WHERE id=?",
                              (_json(meta), self.workspace_id))

    def update_workspace(self, slug: str, **fields) -> bool:
        """Rename or re-describe. The SLUG never moves: every URL and artifact path
        is built from it."""
        allowed = {k: v for k, v in fields.items()
                   if k in ("name", "description") and v is not None}
        if not allowed:
            return False
        sets = ", ".join(f"{k}=?" for k in allowed)
        cur = self.conn.execute(
            f"UPDATE workspace SET {sets} WHERE slug=?",
            (*allowed.values(), slug))
        self.conn.commit()
        return cur.rowcount > 0

    # Per-entity rollups, keyed by modality. The Postgres twin carries the
    # reasoning; the fold is shared (`src/rollup.py`), so the dialects differ only
    # in how the rows are fetched.
    def _presence_rows(self, entity_id: int | None = None):
        """`(eid, modality, cid, extent, at)` for the rollup's fold.

        `role IN PRESENCE_ROLES`: a claim that puts the entity THERE, not one that
        talks about it. Spliced as literals (sqlite has no array parameter) from a
        module constant, never a caller.
        """
        roles = ", ".join("'%s'" % r.replace("'", "")
                          for r in rollup_mod.PRESENCE_ROLES)
        only = " AND a.entity_id=?" if entity_id is not None else ""
        args = (entity_id,) if entity_id is not None else ()
        return self.conn.execute(f"""
            SELECT a.entity_id AS eid, o.modality AS modality,
                   o.content_id AS cid,
                   SUM(o.end_pos - o.start_pos) AS extent,
                   MIN(o.start_pos) AS at
            FROM assertion a JOIN observation o ON o.id = a.observation_id
            WHERE o.workspace_id=? AND a.needs_review=0
              AND a.entity_id IS NOT NULL
              AND a.role IN ({roles}){only}
            GROUP BY a.entity_id, o.modality, o.content_id""",
            (self.workspace_id, *args)).fetchall()

    def _content_meta(self) -> dict[int, dict[str, Any]]:
        return {r["id"]: {"external_id": r["external_id"], "title": r["title"],
                          "published_at": r["published_at"],
                          "extent_unit": r["extent_unit"]}
                for r in self.conn.execute(
                    "SELECT id, external_id, title, published_at, extent_unit"
                    " FROM content WHERE workspace_id=?", (self.workspace_id,))}

    def _observable(self, content_ids=None) -> dict[str, set]:
        """modality -> every content where it is observed at all, by anyone."""
        if content_ids is not None:
            ids = [int(c) for c in content_ids]
            if not ids:
                return {}
            marks = ",".join("?" * len(ids))
            rows = self.conn.execute(
                "SELECT DISTINCT modality, content_id FROM observation"
                f" WHERE workspace_id=? AND content_id IN ({marks})",
                (self.workspace_id, *ids))
        else:
            rows = self.conn.execute(
                "SELECT DISTINCT modality, content_id FROM observation"
                " WHERE workspace_id=?", (self.workspace_id,))
        out: dict[str, set] = {}
        for r in rows:
            out.setdefault(r["modality"], set()).add(r["content_id"])
        return out

    def _rollup_for(self, entity_id: int | None) -> dict[int, dict[str, Any]]:
        names = self.entity_names()
        meta = self._content_meta()
        rows = [dict(r) for r in self._presence_rows(entity_id)]
        cids = {int(r["cid"]) for r in rows} if entity_id is not None else None
        return rollup_mod.fold(rows, meta, names, self._observable(cids))

    def _entity_profile_live(self, entity_id: int) -> dict[str, Any]:
        got = self._rollup_for(entity_id).get(entity_id)
        return got if got is not None else rollup_mod.empty()

    def rebuild_entity_stats(self, entity_id: int | None = None) -> int:
        ws = self.workspace_id
        built = self._rollup_for(entity_id)
        names = self.entity_names()
        ids = ([entity_id] if entity_id is not None
               else sorted(set(built) | set(names)))
        n = 0
        with self.conn:
            for eid in ids:
                if eid not in names:
                    continue
                got = built.get(eid) or rollup_mod.empty()
                self.conn.execute(
                    "DELETE FROM entity_stats WHERE workspace_id=? AND entity_id=?",
                    (ws, eid))
                self.conn.execute("""
                    INSERT INTO entity_stats(workspace_id, entity_id, content_count,
                        presence, first_appearance, last_appearance, by_year,
                        alongside)
                    VALUES(?,?,?,?,?,?,?,?)""",
                    (ws, eid, got["content_count"], json.dumps(got["presence"]),
                     _json(got["first_appearance"]), _json(got["last_appearance"]),
                     json.dumps(got["by_year"]), json.dumps(got["alongside"])))
                n += 1
            if entity_id is None:
                # the rollup was rebuilt: say so where every rollup says so
                self.conn.execute("""
                    INSERT INTO rollup_state(workspace_id, rollup, built_at, stale)
                    VALUES(?, ?, datetime('now'), 0)
                    ON CONFLICT(workspace_id, rollup)
                    DO UPDATE SET built_at=excluded.built_at, stale=0""",
                    (ws, rollup_mod.ENTITY_STATS))
        return n

    def entity_stats_built_at(self) -> str | None:
        r = self.conn.execute(
            "SELECT built_at FROM rollup_state WHERE workspace_id=? AND rollup=?",
            (self.workspace_id, rollup_mod.ENTITY_STATS)).fetchone()
        return r["built_at"] if r else None

    def _entity_stats_row(self, entity_id: int, write: bool = True):
        row = self.conn.execute(
            "SELECT * FROM entity_stats WHERE workspace_id=? AND entity_id=?",
            (self.workspace_id, entity_id)).fetchone()
        if row is None and write:
            self.rebuild_entity_stats(entity_id)
            row = self.conn.execute(
                "SELECT * FROM entity_stats WHERE workspace_id=? AND entity_id=?",
                (self.workspace_id, entity_id)).fetchone()
        return row

    def entity_profile(self, entity_id: int) -> dict[str, Any]:
        r = self._entity_stats_row(entity_id)
        if r is None:
            return rollup_mod.empty()
        return {"content_count": r["content_count"],
                "presence": _unjson(r["presence"]) or {},
                "first_appearance": _unjson(r["first_appearance"]),
                "last_appearance": _unjson(r["last_appearance"]),
                "alongside": _unjson(r["alongside"]) or [],
                "by_year": _unjson(r["by_year"]) or []}

    def presence(self, entity_id: int) -> dict[str, Any]:
        r = self._entity_stats_row(entity_id)
        if r is None:
            return {}
        return _unjson(r["presence"]) or {}

    def entity_moments(self, entity_id: int, limit: int = 20
                       ) -> list[dict[str, Any]]:
        return [dict(r) for r in self.conn.execute("""
            SELECT s.id AS observation_id, s.start_pos, s.end_pos, s.text,
                   c.external_id, c.title AS content_title, c.published_at
            FROM assertion a
            JOIN observation s ON s.id=a.observation_id AND s.modality='speech'
            JOIN content c ON c.id=s.content_id
            WHERE a.entity_id=? AND a.role='speaker' AND a.needs_review=0
              AND s.workspace_id=?
            ORDER BY (s.end_pos - s.start_pos) DESC
            LIMIT ?""", (entity_id, self.workspace_id, limit))]

    def inventory(self) -> dict[str, Any]:
        # deliberate whole-corpus aggregate: what a workspace CONTAINS cannot be
        # answered from an index
        types = {r["type"]: r["n"] for r in self.conn.execute("""
            SELECT type, COUNT(*) AS n FROM content WHERE workspace_id=? AND excluded_at IS NULL
            GROUP BY type /* inventory: whole-workspace rollup */""",
            (self.workspace_id,))}
        locators = {r["locator_type"]: r["n"] for r in self.conn.execute("""
            SELECT locator_type, COUNT(*) AS n FROM observation
             WHERE modality='speech' AND workspace_id=?
            GROUP BY locator_type /* inventory: whole-workspace rollup */""",
            (self.workspace_id,))}
        evidence = {r["evidence_type"]: r["n"] for r in self.conn.execute("""
            SELECT evidence_type, COUNT(*) AS n FROM observation WHERE workspace_id=?
            GROUP BY evidence_type /* inventory: whole-workspace rollup */""",
            (self.workspace_id,))}
        covered = {r["evidence_type"]: r["n"] for r in self.conn.execute("""
            SELECT evidence_type, COUNT(DISTINCT content_id) AS n
            FROM observation WHERE workspace_id=?
            GROUP BY evidence_type /* inventory: whole-workspace rollup */""",
            (self.workspace_id,))}
        # `covered["reading"]` falls out of the sweep above.
        return {"types": types, "locators": locators, "evidence": evidence,
                "covered": covered,
                "entities": self.conn.execute(
                    "SELECT COUNT(*) FROM entity WHERE workspace_id=?",
                    (self.workspace_id,)).fetchone()[0]}

    def observation_vector_count(self, modality: str) -> int:
        return self.conn.execute(
            "SELECT COUNT(*) FROM embedding e "
            "JOIN observation o ON o.id = e.observation_id "
            "WHERE e.modality=? AND o.workspace_id=?",
            (modality, self.workspace_id)).fetchone()[0]

    def observation_vector_watermark(self, modality: str) -> int:
        # See the postgres twin for why this names the observation's modality.
        row = self.conn.execute(
            "SELECT e.observation_id FROM embedding e "
            "WHERE e.modality=? AND EXISTS (SELECT 1 FROM observation o "
            " WHERE o.id = e.observation_id AND o.modality=?) "
            "ORDER BY e.observation_id DESC LIMIT 1",
            (modality, modality)).fetchone()
        return (row[0] if row else 0) or 0

    def segment_vector_watermark(self, modality: str = "text",
                                 model: str | None = None) -> int:
        row = self.conn.execute(
            "SELECT e.observation_id FROM embedding e "
            "WHERE e.modality=? AND (? IS NULL OR e.model=?) "
            "AND EXISTS (SELECT 1 FROM observation o "
            " WHERE o.id = e.observation_id AND o.modality='speech') "
            "ORDER BY e.observation_id DESC LIMIT 1",
            (modality, model, model)).fetchone()
        return (row[0] if row else 0) or 0

    def entity_stats_all(self) -> dict[int, dict[str, Any]]:
        return {int(r["entity_id"]): (_unjson(r["presence"]) or {}) for r in self.conn.execute(
            "SELECT entity_id, presence FROM entity_stats WHERE workspace_id=?",
            (self.workspace_id,))}

    def engine_advertised(self, engine: str, capabilities) -> None:
        """See the port, and the Postgres twin."""
        self.conn.execute(
            "INSERT INTO engine_seen(engine, capabilities, seen_at)"
            # Sub-second: at second granularity a row written and read in the same
            # second compares equal to the cutoff. ISO text compares lexicographically, so
            # this stays sargable.
            " VALUES (?, ?, strftime('%Y-%m-%d %H:%M:%f','now'))"
            " ON CONFLICT(engine) DO UPDATE SET"
            " capabilities=excluded.capabilities,"
            " seen_at=strftime('%Y-%m-%d %H:%M:%f','now')",
            (engine, json.dumps(sorted(set(capabilities or ())))))
        self.conn.commit()

    def engines_seen(self, within_s: float) -> list:
        """See the port, and the Postgres twin."""
        return [{"engine": r["engine"],
                 "capabilities": json.loads(r["capabilities"] or "[]"),
                 "seconds_ago": round(float(r["ago"]), 1)}
                for r in self.conn.execute(
            "SELECT engine, capabilities,"
            " (julianday('now') - julianday(seen_at)) * 86400.0 AS ago"
            " FROM engine_seen"
            # seen_at COMPARED against a cutoff, not an age per row, so it uses
            # idx_engine_seen_at. No ORDER BY: ordering by the primary key makes the planner
            # walk that index instead, which reads as a scan; the caller sorts.
            " WHERE seen_at >= strftime('%Y-%m-%d %H:%M:%f','now', ?)",
            (f"-{float(within_s)} seconds",))]

    def coverage_by_content(self, settled_only: bool = True) -> dict:
        """See the port, and the Postgres twin."""
        gate = " AND a.needs_review=0" if settled_only else ""
        return {int(r["cid"]): float(r["named_s"]) / float(r["spoken_s"])
                for r in self.conn.execute(f"""
            SELECT o.content_id AS cid,
                   SUM(o.end_pos - o.start_pos) AS spoken_s,
                   SUM(CASE WHEN EXISTS (SELECT 1 FROM assertion a
                                          WHERE a.observation_id = o.id
                                            AND a.role='speaker'{gate})
                            THEN o.end_pos - o.start_pos ELSE 0 END) AS named_s
            FROM observation o
            WHERE o.workspace_id=? AND o.modality='speech'
            GROUP BY o.content_id
            HAVING SUM(o.end_pos - o.start_pos) > 0""", (self.workspace_id,))}

    def bookends(self, entity_id: int, floor_s: float = 0.0,
                 settled_only: bool = True) -> dict:
        """See the port, and the Postgres twin."""
        flag = " AND a.needs_review=0" if settled_only else ""
        marks = ",".join("?" * len(rollup_mod.PRESENCE_ROLES))
        rows = self.conn.execute(f"""
            SELECT o.modality AS modality, c.external_id AS external_id,
                   c.title AS title, c.published_at AS published_at,
                   c.extent_unit AS extent_unit,
                   SUM(o.end_pos - o.start_pos) AS extent,
                   MIN(o.start_pos) AS at
            FROM assertion a
            JOIN observation o ON o.id = a.observation_id
            JOIN content c ON c.id = o.content_id
            WHERE o.workspace_id=? AND a.entity_id=?
              AND a.role IN ({marks}) AND c.published_at IS NOT NULL{flag}
            GROUP BY o.modality, c.external_id, c.title, c.published_at,
                     c.extent_unit
            ORDER BY c.published_at""",
            (self.workspace_id, entity_id, *rollup_mod.PRESENCE_ROLES))
        # dicts, not `sqlite3.Row`: the shared fold reads through `.get`
        return rollup_mod.bookends_from([dict(r) for r in rows], floor_s)

    def presence_all(self) -> dict[int, dict[str, Any]]:
        """`presence()` for every entity in one pass, the same fold the rollup
        writes, so a gallery and a person page cannot disagree."""
        return {eid: got["presence"] for eid, got in self._rollup_for(None).items()}

    def _presence_live(self, entity_id: int) -> dict[str, Any]:
        got = self._rollup_for(entity_id).get(entity_id)
        return got["presence"] if got else {}

    def face_gallery(self, limit: int = 60) -> list[dict[str, Any]]:
        return [dict(r) for r in self.conn.execute(
            "SELECT e.name, o.cluster_id, "
            "       COUNT(*) AS tracks, "
            "       COUNT(DISTINCT o.content_id) AS content_count, "
            "       MIN(a.needs_review) AS unreviewed, "
            "       MAX(a.confidence) AS confidence "
            "FROM assertion a JOIN observation o ON o.id = a.observation_id "
            "JOIN entity e ON e.id = a.entity_id "
            "WHERE o.workspace_id = ? AND o.modality = 'face' "
            "  AND o.cluster_id IS NOT NULL "
            "GROUP BY o.cluster_id, e.name "
            "ORDER BY tracks DESC LIMIT ?", (self.workspace_id, limit))]

    _FACE_RANK = ("a.needs_review ASC, (a.method = 'human') DESC, "
                  "json_extract(o.evidence, '$.score_median') DESC, "
                  "json_extract(o.evidence, '$.frames') DESC, o.id ASC")

    def rank_portraits(self, limit: int = 4) -> dict[int, list[dict[str, Any]]]:
        out: dict[int, list[dict[str, Any]]] = {}
        for r in self.conn.execute(
            "WITH ranked AS ("
            "  SELECT a.entity_id, o.id AS observation_id, o.content_id, o.start_pos, o.end_pos, "
            "         ROW_NUMBER() OVER (PARTITION BY a.entity_id ORDER BY " + self._FACE_RANK + ") AS rn "
            "  FROM assertion a JOIN observation o ON o.id = a.observation_id "
            "  WHERE o.workspace_id = ? AND o.modality = 'face' "
            "    AND json_extract(o.evidence, '$.crop_key') IS NOT NULL) "
            "SELECT entity_id, observation_id, content_id, start_pos, end_pos FROM ranked "
            "WHERE rn <= ? ORDER BY entity_id, rn", (self.workspace_id, limit)):
            out.setdefault(int(r["entity_id"]), []).append(
                {"observation_id": int(r["observation_id"]), "content_id": int(r["content_id"]),
                 "start_pos": float(r["start_pos"]), "end_pos": float(r["end_pos"])})
        return out

    def replace_entity_media(self, kind: str, rows: dict[int, list[dict[str, Any]]],
                             run_id: int) -> int:
        if kind not in rollup_mod.MEDIA_KINDS:
            raise ValueError(f"not an entity_media kind: {kind!r}. Declared: {rollup_mod.MEDIA_KINDS}")
        ws = self.workspace_id
        with self.conn:
            self.conn.execute(
                "DELETE FROM entity_media WHERE workspace_id=? AND kind=? "
                "AND produced_by_run_id IS NOT NULL", (ws, kind))
            # pinned rows keep their numbers; derived rows follow them
            taken = {int(r["entity_id"]): int(r["top"]) for r in self.conn.execute(
                "SELECT entity_id, MAX(sequence_number) AS top FROM entity_media "
                "WHERE workspace_id=? AND kind=? GROUP BY entity_id", (ws, kind))}
            n = 0
            for eid, spans in rows.items():
                base = taken.get(eid, 0)
                for k, sp in enumerate(spans, start=1):
                    self.conn.execute(
                        "INSERT INTO entity_media(workspace_id, entity_id, kind, sequence_number, "
                        "content_id, start_pos, end_pos, observation_id, uri, produced_by_run_id) "
                        "VALUES(?,?,?,?,?,?,?,?,NULL,?)",
                        (ws, eid, kind, base + k, sp["content_id"], sp["start_pos"], sp["end_pos"],
                         sp.get("observation_id"), run_id))
                    n += 1
        return n

    def pin_entity_media(self, entity_id: int, kind: str, *, content_id: int | None = None,
                         start_pos: float | None = None, end_pos: float | None = None,
                         observation_id: int | None = None, uri: str | None = None) -> int:
        if kind not in rollup_mod.MEDIA_KINDS:
            raise ValueError(f"not an entity_media kind: {kind!r}. Declared: {rollup_mod.MEDIA_KINDS}")
        ws = self.workspace_id
        with self.conn:
            row = self.conn.execute(
                "SELECT COALESCE(MAX(sequence_number), 0) AS top FROM entity_media "
                "WHERE workspace_id=? AND entity_id=? AND kind=?", (ws, entity_id, kind)).fetchone()
            seq = int(row["top"]) + 1
            self.conn.execute(
                "INSERT INTO entity_media(workspace_id, entity_id, kind, sequence_number, "
                "content_id, start_pos, end_pos, observation_id, uri, produced_by_run_id) "
                "VALUES(?,?,?,?,?,?,?,?,?,NULL)",
                (ws, entity_id, kind, seq, content_id, start_pos, end_pos, observation_id, uri))
        return seq

    _MEDIA_SELECT = (
        "SELECT m.entity_id, m.sequence_number, m.start_pos, m.end_pos, m.uri, "
        "       c.external_id, "
        "       CAST(json_extract(o.evidence, '$.track') AS INTEGER) AS track, "
        "       json_extract(o.evidence, '$.crop_key') AS key "
        "FROM entity_media m "
        "LEFT JOIN content c ON c.id = m.content_id "
        "LEFT JOIN observation o ON o.id = m.observation_id ")

    @staticmethod
    def _media_row(r) -> dict[str, Any]:
        return {"external_id": r["external_id"], "start_pos": r["start_pos"],
                "end_pos": r["end_pos"], "uri": r["uri"],
                "track": int(r["track"]) if r["track"] is not None else None,
                "key": r["key"]}

    def portrait_candidate(self, observation_id: int, entity_id: int) -> dict:
        """See the port, and the Postgres twin."""
        r = self.conn.execute(
            "SELECT o.content_id, o.start_pos, o.end_pos,"
            " EXISTS (SELECT 1 FROM assertion a WHERE a.observation_id=o.id"
            "         AND a.entity_id=? AND a.needs_review=0) AS settled"
            " FROM observation o WHERE o.id=? AND o.workspace_id=?",
            (entity_id, int(observation_id), self.workspace_id)).fetchone()
        return None if r is None else {
            "content_id": int(r["content_id"]), "start_pos": float(r["start_pos"]),
            "end_pos": float(r["end_pos"]), "settled": bool(r["settled"])}

    def unpin_entity_media(self, entity_id: int, kind: str,
                           observation_id: int) -> int:
        """See the port, and the Postgres twin."""
        cur = self.conn.execute(
            "DELETE FROM entity_media WHERE workspace_id=? AND entity_id=?"
            " AND kind=? AND observation_id=? AND produced_by_run_id IS NULL",
            (self.workspace_id, entity_id, kind, int(observation_id)))
        self.conn.commit()
        return cur.rowcount

    def entity_media(self, name: str, kind: str) -> list[dict[str, Any]]:
        return [self._media_row(r) for r in self.conn.execute(
            self._MEDIA_SELECT + "JOIN entity e ON e.id = m.entity_id "
            "WHERE m.workspace_id = ? AND m.kind = ? AND e.name = ? "
            "ORDER BY m.sequence_number", (self.workspace_id, kind, name))]

    def entity_media_all(self, kind: str) -> dict[int, list[dict[str, Any]]]:
        out: dict[int, list[dict[str, Any]]] = {}
        for r in self.conn.execute(
                self._MEDIA_SELECT + "WHERE m.workspace_id = ? AND m.kind = ? "
                "ORDER BY m.entity_id, m.sequence_number", (self.workspace_id, kind)):
            out.setdefault(int(r["entity_id"]), []).append(self._media_row(r))
        return out

    def clusters_touched_since(self, modality: str, when: str | None) -> "set[int]":
        marks = ",".join("?" * len(HUMAN_METHODS))
        return {r["cluster_id"] for r in self.conn.execute(
            "SELECT DISTINCT o.cluster_id FROM assertion a"
            "  JOIN observation o ON o.id = a.observation_id"
            " WHERE o.workspace_id=? AND o.modality=?"
            "   AND o.cluster_id IS NOT NULL"
            "   AND a.method IN (" + marks + ")"
            "   AND (? IS NULL OR a.created_at > ?)",
            (self.workspace_id, modality, *HUMAN_METHODS, when, when))}

    def clusters_labelled_since(self, modality: str,
                                when: str | None) -> int:
        # See the postgres adapter: counted by cluster, not by assertion.
        row = self.conn.execute(
            "SELECT COUNT(DISTINCT o.cluster_id) AS n FROM assertion a"
            "  JOIN observation o ON o.id = a.observation_id"
            " WHERE o.workspace_id=? AND o.modality=?"
            "   AND o.cluster_id IS NOT NULL"
            f"   AND a.method IN ({','.join('?' * len(HUMAN_METHODS))})"
            "   AND (? IS NULL OR a.created_at > ?)",
            (self.workspace_id, modality, *HUMAN_METHODS, when, when)).fetchone()
        return int(row["n"] or 0) if row else 0

    # The lore graph (see the port). Authored rows are the product: every write
    # is an upsert that keeps what it is not told to change, and nothing deletes an
    # authored row (`replace_derived_lore_refs` touches only refs with a run).
    _LORE_NODE_COLS = ("id", "slug", "kind", "name", "aliases", "summary", "body",
                       "entity_id", "status", "authored_by", "created_at", "updated_at", "spoken")

    @classmethod
    def _lore_node_row(cls, r) -> dict[str, Any]:
        d = {k: r[k] for k in cls._LORE_NODE_COLS}
        d["aliases"] = list(json.loads(r["aliases"])) if r["aliases"] else []
        d["spoken"] = None if r["spoken"] is None else bool(r["spoken"])
        return d

    def upsert_lore_node(self, node: dict) -> int:
        slug = node["slug"]
        aliases = [a for a in (node.get("aliases") or []) if a]
        # the node's own answer to "is this name said out loud": absent keeps what is
        # there, an explicit value overrides the kind
        spoken = None if node.get("spoken") is None else int(bool(node["spoken"]))
        with self.conn:
            cur = self.conn.execute(
                "SELECT id, aliases FROM lore_node WHERE workspace_id=? AND slug=?",
                (self.workspace_id, slug)).fetchone()
            if cur is None:
                row = self.conn.execute(
                    "INSERT INTO lore_node(workspace_id, slug, kind, name, aliases, summary, body,"
                    " entity_id, status, authored_by, spoken) VALUES(?,?,?,?,?,?,?,?,?,?,?) RETURNING id",
                    (self.workspace_id, slug, node["kind"], node["name"], json.dumps(aliases),
                     node.get("summary"), node.get("body"), node.get("entity_id"),
                     node.get("status") or "draft", node.get("authored_by"), spoken)).fetchone()
                return int(row["id"])
            held = list(json.loads(cur["aliases"])) if cur["aliases"] else []
            merged = held + [a for a in aliases if a not in held]
            self.conn.execute(
                "UPDATE lore_node SET kind=coalesce(?, kind), name=coalesce(?, name), aliases=?,"
                " summary=coalesce(?, summary), body=coalesce(?, body),"
                " entity_id=coalesce(?, entity_id), status=coalesce(?, status), spoken=coalesce(?, spoken),"
                f" authored_by=coalesce(?, authored_by), updated_at=strftime('%Y-%m-%d %H:%M:%S','now') WHERE id=?",
                (node.get("kind"), node.get("name"), json.dumps(merged), node.get("summary"),
                 node.get("body"), node.get("entity_id"), node.get("status"), spoken,
                 node.get("authored_by"), cur["id"]))
            return int(cur["id"])

    _LORE_NODE_SELECT = ("SELECT id, slug, kind, name, aliases, summary, body, entity_id, status,"
                         " authored_by, created_at, updated_at, spoken FROM lore_node WHERE workspace_id=?")

    def lore_node(self, slug: str) -> dict[str, Any] | None:
        r = self.conn.execute(self._LORE_NODE_SELECT + " AND slug=?",
                              (self.workspace_id, slug)).fetchone()
        return self._lore_node_row(r) if r is not None else None

    def lore_nodes(self, status: str | None = None) -> list[dict[str, Any]]:
        if status:
            rows = self.conn.execute(self._LORE_NODE_SELECT + " AND status=? ORDER BY id",
                                     (self.workspace_id, status))
        else:
            rows = self.conn.execute(self._LORE_NODE_SELECT + " ORDER BY id", (self.workspace_id,))
        return [self._lore_node_row(r) for r in rows]

    _LORE_KIND_COLS = ("kind", "label", "description", "spoken", "chapters", "ambient", "hue", "ord", "status", "proposed_by")

    def lore_kinds(self) -> list[dict[str, Any]]:
        out = []
        for r in self.conn.execute(
                "SELECT kind, label, description, spoken, chapters, ambient, hue, ord, status, proposed_by"
                " FROM lore_kind WHERE workspace_id=? ORDER BY (ord IS NULL), ord, kind", (self.workspace_id,)):
            d = dict(r)
            d["spoken"], d["chapters"], d["ambient"] = bool(d["spoken"]), bool(d["chapters"]), bool(d["ambient"])
            out.append(d)
        return out

    def upsert_lore_kind(self, k: dict) -> None:
        fields = {c: k[c] for c in self._LORE_KIND_COLS if c in k and c != "kind"}
        for b in ("spoken", "chapters", "ambient"):
            if b in fields:
                fields[b] = int(bool(fields[b]))
        with self.conn:
            have = self.conn.execute("SELECT id FROM lore_kind WHERE workspace_id=? AND kind=?",
                                     (self.workspace_id, k["kind"])).fetchone()
            if have is None:
                cols = ["workspace_id", "kind", *fields]
                self.conn.execute(
                    f"INSERT INTO lore_kind({', '.join(cols)}) VALUES({', '.join(['?'] * len(cols))})",
                    (self.workspace_id, k["kind"], *fields.values()))
            elif fields:
                sets = ", ".join(f"{c}=?" for c in fields)
                self.conn.execute(
                    f"UPDATE lore_kind SET {sets}, updated_at=strftime('%Y-%m-%d %H:%M:%S','now') WHERE id=?",
                    (*fields.values(), have["id"]))
            # one kind carries the recurring chapter titles; naming another moves it
            if fields.get("chapters"):
                self.conn.execute("UPDATE lore_kind SET chapters=0 WHERE workspace_id=? AND kind<>?",
                                  (self.workspace_id, k["kind"]))

    def upsert_lore_edge(self, a: int, b: int, relation: str, weight: float | None = 1.0,
                         note: str | None = None, authored_by: str | None = None) -> int:
        with self.conn:
          row = self.conn.execute(
            "INSERT INTO lore_edge(workspace_id, a, b, relation, weight, note, authored_by)"
            " VALUES(?,?,?,?,coalesce(?, 1.0),?,?)"
            " ON CONFLICT(workspace_id, a, b, relation) DO UPDATE SET"
            "  weight=coalesce(?, lore_edge.weight), note=coalesce(EXCLUDED.note, lore_edge.note),"
            "  authored_by=coalesce(EXCLUDED.authored_by, lore_edge.authored_by)"
            " RETURNING id",
            (self.workspace_id, a, b, relation, weight, note, authored_by, weight)).fetchone()
        return int(row["id"])

    def lore_edges(self, node_id: int | None = None) -> list[dict[str, Any]]:
        gate = " AND (e.a=? OR e.b=?)" if node_id is not None else ""
        args = (self.workspace_id, node_id, node_id) if node_id is not None else (self.workspace_id,)
        return [dict(r) for r in self.conn.execute(
            "SELECT e.id, e.a, e.b, e.relation, e.weight, e.note, e.authored_by,"
            "       na.slug AS a_slug, na.name AS a_name, nb.slug AS b_slug, nb.name AS b_name"
            "  FROM lore_edge e JOIN lore_node na ON na.id=e.a JOIN lore_node nb ON nb.id=e.b"
            f" WHERE e.workspace_id=?{gate} ORDER BY e.id", args)]

    def add_lore_ref(self, ref: dict) -> int:
        node_id, edge_id = ref.get("node_id"), ref.get("edge_id")
        if (node_id is None) == (edge_id is None):
            raise ValueError("a lore ref belongs to exactly one of a node or an edge")
        method = ref.get("method") or "authored"
        # the quote is part of a ref's identity: a re-import of the same line
        # collapses, a second moment in the same division does not
        keys = (self.workspace_id, node_id, edge_id, ref.get("content_id"), ref.get("start_pos"),
                ref.get("observation_id"), ref.get("entity_id"), method, ref.get("quote"))
        with self.conn:
            have = self.conn.execute(
                "SELECT id FROM lore_ref WHERE workspace_id=? AND node_id IS ?"
                " AND edge_id IS ? AND content_id IS ?"
                " AND start_pos IS ? AND observation_id IS ?"
                " AND entity_id IS ? AND method=? AND quote IS ? ORDER BY id LIMIT 1", keys).fetchone()
            if have is not None:
                return int(have["id"])
            row = self.conn.execute(
                "INSERT INTO lore_ref(workspace_id, node_id, edge_id, content_id, start_pos, end_pos,"
                " observation_id, entity_id, role, quote, method, produced_by_run_id)"
                " VALUES(?,?,?,?,?,?,?,?,?,?,?,?) RETURNING id",
                (self.workspace_id, node_id, edge_id, ref.get("content_id"), ref.get("start_pos"),
                 ref.get("end_pos"), ref.get("observation_id"), ref.get("entity_id"), ref.get("role"),
                 ref.get("quote"), method, ref.get("produced_by_run_id"))).fetchone()
            return int(row["id"])

    _LORE_REF_SELECT = (
        "SELECT r.id, r.node_id, r.edge_id, r.content_id, r.start_pos, r.end_pos, r.seek_pos, r.observation_id,"
        "       r.entity_id, r.role, r.quote, r.method, r.produced_by_run_id, r.created_at,"
        "       c.external_id, c.title, c.published_at, c.extent_unit, c.uri, c.entitlement,"
        "       en.name AS entity_name"
        "  FROM lore_ref r LEFT JOIN content c ON c.id=r.content_id"
        "  LEFT JOIN entity en ON en.id=r.entity_id"
        " WHERE r.workspace_id=? AND (c.id IS NULL OR c.excluded_at IS NULL)")

    def lore_refs(self, node_id: int | None = None, edge_id: int | None = None) -> list[dict[str, Any]]:
        if (node_id is None) == (edge_id is None):
            raise ValueError("lore_refs wants exactly one of node_id, edge_id")
        gate = " AND r.node_id=?" if node_id is not None else " AND r.edge_id=?"
        return [dict(r) for r in self.conn.execute(
            self._LORE_REF_SELECT + gate
            + " ORDER BY (c.published_at IS NULL), c.published_at, (r.start_pos IS NULL), r.start_pos, r.id",
            (self.workspace_id, node_id if node_id is not None else edge_id))]

    def lore_refs_for_content(self, content_id: int) -> list[dict[str, Any]]:
        return [dict(r) for r in self.conn.execute(
            "SELECT r.id, r.node_id, r.edge_id, r.content_id, r.start_pos, r.end_pos, r.seek_pos,"
            "       r.role, r.quote, r.method, r.produced_by_run_id,"
            "       n.slug, n.kind, n.name, n.summary, n.status"
            "  FROM lore_ref r JOIN lore_node n ON n.id=r.node_id"
            " WHERE r.workspace_id=? AND r.content_id=?"
            " ORDER BY (r.start_pos IS NULL), r.start_pos, r.id", (self.workspace_id, content_id))]

    # The refs a reader wrote, with a content and a span, for `lore.derive_seek`.
    # Derived refs are one spoken line already and are never placed.
    _SEEKABLE = ("SELECT id, content_id, start_pos, end_pos, quote, seek_pos FROM lore_ref"
                 " WHERE workspace_id=? AND produced_by_run_id IS NULL AND method NOT IN ('phrase', 'chapter')"
                 "   AND content_id IS NOT NULL AND start_pos IS NOT NULL AND end_pos IS NOT NULL")

    def lore_node_refs_between(self, start: str, end: str) -> list[dict[str, Any]]:
        return [dict(r) for r in self.conn.execute(
            "SELECT r.id, r.node_id, r.content_id, r.start_pos, r.end_pos, r.seek_pos,"
            "       r.role, r.quote, r.method, r.produced_by_run_id,"
            "       c.external_id, c.published_at, c.entitlement,"
            "       n.slug, n.kind, n.name, n.status"
            "  FROM lore_ref r JOIN content c ON c.id=r.content_id JOIN lore_node n ON n.id=r.node_id"
            " WHERE r.workspace_id=? AND c.excluded_at IS NULL"
            "   AND c.published_at >= ? AND c.published_at < ?"
            " ORDER BY c.published_at, c.id, (r.start_pos IS NULL), r.start_pos, r.id",
            (self.workspace_id, str(start), str(end)))]

    def lore_node_reach(self, node_ids, hide_entitled: bool = False) -> dict[int, dict]:
        ids = sorted({int(i) for i in node_ids})
        gate = " AND c.entitlement IS NULL" if hide_entitled else ""
        out: dict[int, dict] = {}
        for at in range(0, len(ids), 900):   # under SQLite's bound-parameter ceiling
            chunk = ids[at:at + 900]
            for r in self.conn.execute(
                    "SELECT r.node_id, count(DISTINCT r.content_id) AS episodes,"
                    "       min(c.published_at) AS first"
                    "  FROM lore_ref r JOIN content c ON c.id=r.content_id"
                    f" WHERE r.workspace_id=? AND c.excluded_at IS NULL{gate}"
                    f"   AND r.node_id IN ({','.join('?' * len(chunk))})"
                    " GROUP BY r.node_id", (self.workspace_id, *chunk)):
                out[int(r["node_id"])] = {"episodes": int(r["episodes"]), "first": r["first"]}
        return out

    def lore_refs_to_seek(self, ref_ids: list[int] | None = None,
                          missing_only: bool = True) -> list[dict[str, Any]]:
        gate = " AND seek_pos IS NULL" if missing_only else ""
        if ref_ids is None:
            return [dict(r) for r in self.conn.execute(
                self._SEEKABLE + gate + " ORDER BY content_id, id", (self.workspace_id,))]
        ids = [int(i) for i in ref_ids]
        out: list[dict[str, Any]] = []
        for at in range(0, len(ids), 900):   # under SQLite's bound-parameter ceiling
            chunk = ids[at:at + 900]
            out += [dict(r) for r in self.conn.execute(
                self._SEEKABLE + gate + f" AND id IN ({','.join('?' * len(chunk))})",
                (self.workspace_id, *chunk))]
        return sorted(out, key=lambda r: (r["content_id"], r["id"]))

    def set_lore_seek(self, pairs) -> int:
        params = [(None if pos is None else float(pos), int(rid), self.workspace_id) for rid, pos in pairs]
        with self.conn:
            self.conn.executemany("UPDATE lore_ref SET seek_pos=? WHERE id=? AND workspace_id=?", params)
        return len(params)

    def lore_ref_stats(self) -> dict[str, dict[int, dict]]:
        out: dict[str, dict[int, dict]] = {"node": {}, "edge": {}}
        for r in self.conn.execute(
                "SELECT r.node_id, r.edge_id, substr(c.published_at, 1, 4) AS year,"
                "       count(*) AS refs, count(DISTINCT r.content_id) AS episodes,"
                "       sum(CASE WHEN r.produced_by_run_id IS NULL THEN 1 ELSE 0 END) AS authored,"
                "       count(DISTINCT CASE WHEN r.produced_by_run_id IS NULL THEN r.content_id END) AS authored_episodes,"
                "       min(c.published_at) AS first, max(c.published_at) AS last,"
                "       min(CASE WHEN r.produced_by_run_id IS NULL THEN c.published_at END) AS authored_first,"
                "       max(CASE WHEN r.produced_by_run_id IS NULL THEN c.published_at END) AS authored_last"
                "  FROM lore_ref r LEFT JOIN content c ON c.id=r.content_id"
                " WHERE r.workspace_id=? AND (c.id IS NULL OR c.excluded_at IS NULL)"
                " GROUP BY r.node_id, r.edge_id, substr(c.published_at, 1, 4)", (self.workspace_id,)):
            side, key = ("node", r["node_id"]) if r["node_id"] is not None else ("edge", r["edge_id"])
            s = out[side].setdefault(int(key), {"refs": 0, "episodes": 0, "authored": 0, "authored_episodes": 0,
                                                "first": None, "last": None, "by_year": {},
                                                "authored_first": None, "authored_last": None,
                                                "authored_by_year": {}})
            for k in ("refs", "episodes", "authored", "authored_episodes"):
                s[k] += int(r[k])
            if r["year"]:
                s["by_year"][r["year"]] = s["by_year"].get(r["year"], 0) + int(r["refs"])
                # episodes, not refs: one busy episode is still one appearance
                if int(r["authored_episodes"]):
                    s["authored_by_year"][r["year"]] = int(r["authored_episodes"])
            for k, pick in (("first", min), ("last", max), ("authored_first", min), ("authored_last", max)):
                if r[k] is not None:
                    s[k] = r[k] if s[k] is None else pick(s[k], r[k])
        return out

    def chapter_marks(self) -> list[dict[str, Any]]:
        return [{"id": r["id"], "content_id": r["content_id"], "start_pos": r["start_pos"],
                 "end_pos": r["end_pos"], "title": (_unjson(r["evidence"]) or {}).get("title")}
                for r in self.conn.execute(
                    "SELECT o.id, o.content_id, o.start_pos, o.end_pos, o.evidence"
                    "  FROM observation o JOIN content c ON c.id=o.content_id"
                    " WHERE o.workspace_id=? AND o.modality='structure' AND o.evidence_type='chapter'"
                    "   AND c.excluded_at IS NULL"
                    " ORDER BY (c.published_at IS NULL), c.published_at, c.id, o.start_pos", (self.workspace_id,))]

    def replace_derived_lore_refs(self, method: str, run_id: int, rows: list[dict]) -> int:
        # One de-duplicated bulk insert, without `add_lore_ref`'s per-row duplicate
        # check (unindexed, quadratic): this method's rows were just deleted, and an
        # authored row cannot collide because the key includes the method. Only a
        # pointer handed over twice needs collapsing.
        seen: set = set()
        params = []
        for row in rows:
            key = (row.get("node_id"), row.get("edge_id"), row.get("content_id"), row.get("start_pos"),
                   row.get("observation_id"), row.get("entity_id"))
            if key in seen:
                continue
            seen.add(key)
            params.append((self.workspace_id, row.get("node_id"), row.get("edge_id"), row.get("content_id"),
                           row.get("start_pos"), row.get("end_pos"), row.get("observation_id"),
                           row.get("entity_id"), row.get("role"), row.get("quote"), method, run_id))
        with self.conn:
            self.conn.execute(
                "DELETE FROM lore_ref WHERE workspace_id=? AND method=? AND produced_by_run_id IS NOT NULL",
                (self.workspace_id, method))
            self.conn.executemany("INSERT INTO lore_ref(workspace_id, node_id, edge_id, content_id, start_pos, end_pos, observation_id, entity_id, role, quote, method, produced_by_run_id) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)", params)
        return len(params)

    def record_lore_pass(self, content_id: int, pass_name: str, notes: str | None = None) -> None:
        with self.conn:
          self.conn.execute(
            "INSERT INTO lore_pass(workspace_id, content_id, pass, notes) VALUES(?,?,?,?)"
            " ON CONFLICT(workspace_id, content_id, pass) DO UPDATE SET"
            f"  read_at=strftime('%Y-%m-%d %H:%M:%S','now'), notes=coalesce(EXCLUDED.notes, lore_pass.notes)",
            (self.workspace_id, content_id, pass_name, notes))

    def lore_passes(self, pass_name: str) -> set[int]:
        return {int(r["content_id"]) for r in self.conn.execute(
            "SELECT content_id FROM lore_pass WHERE workspace_id=? AND pass=?",
            (self.workspace_id, pass_name))}

    def lore_pass_coverage(self, pass_name: str) -> dict[str, Any]:
        row = next(iter(self.conn.execute(
            "SELECT count(*) AS of,"
            "       sum(CASE WHEN p.content_id IS NULL THEN 0 ELSE 1 END) AS read,"
            "       min(CASE WHEN p.content_id IS NULL THEN NULL ELSE c.published_at END) AS first,"
            "       max(CASE WHEN p.content_id IS NULL THEN NULL ELSE c.published_at END) AS last"
            "  FROM content c"
            "  LEFT JOIN lore_pass p ON p.content_id=c.id AND p.pass=? AND p.workspace_id=?"
            " WHERE c.workspace_id=? AND c.excluded_at IS NULL", (pass_name, self.workspace_id, self.workspace_id))), None)
        r = dict(row) if row is not None else {}
        return {"read": int(r.get("read") or 0), "of": int(r.get("of") or 0),
                "first": r.get("first"), "last": r.get("last")}

    def latest_human_touch(self, modality: str) -> str | None:
        # Newest first, stop at one, over the partial index on human methods; the
        # methods are inlined so the planner can match the index's predicate.
        row = self.conn.execute(f"""
            SELECT a.created_at AS touched FROM assertion a
            JOIN observation o ON o.id = a.observation_id
            WHERE a.method IN ({", ".join(f"'{m}'" for m in HUMAN_METHODS)})
              AND o.workspace_id=? AND o.modality=?
            ORDER BY a.created_at DESC LIMIT 1""",
            (self.workspace_id, modality)).fetchone()
        verdict = self.conn.execute(
            "SELECT MAX(decided_at) AS touched FROM cluster_verdict"
            " WHERE workspace_id=? AND modality=?",
            (self.workspace_id, modality)).fetchone()
        # `cluster_verdict.decided_at` carries fractional seconds and an offset on
        # postgres; cut to the ledger's 19-character format, since it is compared
        # against a run's `finished_at`.
        stamps = [str(r["touched"])[:19] for r in (row, verdict) if r and r["touched"]]
        return max(stamps) if stamps else None

    def notables(self, limit: int = 5) -> dict[str, Any]:
        def _rows(sql, *args):
            return [dict(r) for r in self.conn.execute(sql, args)]

        settled = "a.role='speaker' AND a.needs_review=0 AND s.workspace_id=?"
        present = _rows(
            "SELECT e.name, COUNT(DISTINCT s.content_id) AS content_count "
            "FROM assertion a JOIN observation s ON s.id = a.observation_id  AND s.modality='speech'"
            "JOIN entity e ON e.id = a.entity_id "
            "WHERE " + settled + " GROUP BY e.id "
            "ORDER BY content_count DESC LIMIT ?", self.workspace_id, limit)
        spoken = _rows(
            "SELECT e.name, SUM(s.end_pos - s.start_pos) AS seconds "
            "FROM assertion a JOIN observation s ON s.id = a.observation_id  AND s.modality='speech'"
            "JOIN entity e ON e.id = a.entity_id "
            "WHERE " + settled + " GROUP BY e.id "
            "ORDER BY seconds DESC LIMIT ?", self.workspace_id, limit)
        pairs = _rows(
            "WITH inwork AS ("
            "  SELECT DISTINCT s.content_id AS cid, a.entity_id AS eid "
            "  FROM assertion a JOIN observation s ON s.id = a.observation_id  AND s.modality='speech'"
            "  WHERE " + settled + ") "
            "SELECT e1.name AS one, e2.name AS two, COUNT(*) AS content_count "
            "FROM inwork x JOIN inwork y ON y.cid = x.cid AND y.eid > x.eid "
            "JOIN entity e1 ON e1.id = x.eid JOIN entity e2 ON e2.id = y.eid "
            "GROUP BY x.eid, y.eid, e1.name, e2.name "
            "ORDER BY content_count DESC LIMIT ?",
            self.workspace_id, limit)
        # the 1800s floor: without it a short clip with one voice takes every place
        # on the list at 100%
        dominated = _rows(
            "WITH talk AS ("
            "  SELECT s.content_id AS cid, a.entity_id AS eid,"
            "         SUM(s.end_pos - s.start_pos) AS secs "
            "  FROM assertion a JOIN observation s ON s.id = a.observation_id  AND s.modality='speech'"
            "  WHERE " + settled + " GROUP BY s.content_id, a.entity_id), "
            "whole AS (SELECT cid, SUM(secs) AS total FROM talk "
            "          GROUP BY cid HAVING SUM(secs) > 1800) "
            "SELECT e.name, c.title, c.external_id, "
            "       talk.secs / whole.total AS share "
            "FROM talk JOIN whole ON whole.cid = talk.cid "
            "JOIN entity e ON e.id = talk.eid JOIN content c ON c.id = talk.cid "
            "ORDER BY share DESC LIMIT ?", self.workspace_id, limit)
        fullest = _rows(
            "SELECT c.title, c.external_id, COUNT(DISTINCT a.entity_id) AS voices "
            "FROM assertion a JOIN observation s ON s.id = a.observation_id  AND s.modality='speech'"
            "JOIN content c ON c.id = s.content_id "
            "WHERE " + settled + " GROUP BY c.id "
            "ORDER BY voices DESC, c.published_at DESC LIMIT ?",
            self.workspace_id, limit)
        newest = _rows(
            "SELECT e.name, MIN(c.published_at) AS first_published, "
            "       COUNT(DISTINCT c.id) AS content_count "
            "FROM assertion a JOIN observation s ON s.id = a.observation_id  AND s.modality='speech'"
            "JOIN entity e ON e.id = a.entity_id "
            "JOIN content c ON c.id = s.content_id "
            "WHERE " + settled + " AND c.published_at IS NOT NULL "
            "GROUP BY e.id HAVING COUNT(DISTINCT c.id) >= 10 "
            "ORDER BY first_published DESC LIMIT ?", self.workspace_id, limit)
        return {"most_present": present, "most_spoken": spoken, "pairs": pairs,
                "dominated": dominated, "fullest": fullest, "newest": newest}

    # Compiling a condition tree. Every field and operator is a key into these
    # tables; the tree adds NESTING, not interpolation, and every value is bound.
    # `stats.validate_conditions` bounds depth and count first.
    _OPS = {"is": "=", "is not": "<>", "before": "<", "after": ">"}

    def _condition_sql(self, node, seg, word_scope):
        """(sql, params) for one node, recursively."""
        for joiner, glue in (("all", " AND "), ("any", " OR ")):
            if joiner in node:
                parts, params = [], []
                for kid in node[joiner]:
                    sql, p = self._condition_sql(kid, seg, word_scope)
                    parts.append(sql)
                    params.extend(p)
                return "(" + glue.join(parts) + ")", params

        field, op, value = node["field"], node["op"], node["value"]
        neg = op == "is not"

        if field == "when":
            col = "substr(c.published_at, 1, 4)"
            if op == "between":
                return f"({col} BETWEEN ? AND ?)", [str(value[0]), str(value[1])]
            return f"({col} {self._OPS[op]} ?)", [str(value)]

        if field == "where":
            return f"(c.external_id = ?)", [value]

        if field == "what":
            # On the term metric the word IS the thing counted, so it binds to the row;
            # elsewhere it narrows to segments containing it. Normalised on BOTH sides, or
            # a word stops matching the index it is counted in.
            inner = (f"{_TERM_LITE} = ?" if word_scope else
                     f"{seg} IN (SELECT wf.observation_id FROM word wf"
                     f"            WHERE {span_mod.term_sql('wf.token', 'sqlite')} = ?"
                     ")")
            return ((f"(NOT ({inner}))" if neg else f"({inner})"),
                    [span_mod.term(str(value))])

        if field == "who":
            # IN, not EXISTS: the same semi-join semantics, but the planner materialises
            # the set once instead of a correlated subquery per row.
            #
            # `observation_id IS NOT NULL` is load-bearing for the NEGATED form: one NULL in
            # the list makes `NOT IN` return no rows, so "not Alex" would answer nothing.
            inner = (f"{seg} IN (SELECT af.observation_id FROM assertion af"
                     f"            JOIN entity ef ON ef.id = af.entity_id"
                     f"           WHERE af.role = 'speaker' AND af.needs_review = 0"
                     f"             AND af.observation_id IS NOT NULL"
                     f"             AND ef.name = ?)")
            return (f"(NOT ({inner}))" if neg else f"({inner})"), [value]

        if field == "reviewed":
            flag = 0 if value == "settled" else 1
            inner = (f"EXISTS (SELECT 1 FROM assertion af2"
                     f"       WHERE af2.observation_id = {seg}"
                     f"         AND af2.role = 'speaker'"
                     f"         AND af2.needs_review = ?)")
            return f"({inner})", [flag]

        raise ValueError(f"no sql for field {field!r}")

    # The stat builder: one query composed from allowlisted fragments. Every piece
    # that reaches SQL is a key into a dict declared here; nothing a caller wrote is
    # interpolated. Checked again here even though `stats.validate` checks first.
    # The folded tail of a two-dimensional grouping matches `stats.OTHER_KEY`.
    _OTHER = "~other"

    _METRIC_SQL = {
        # metric -> (FROM, value expression, the observation it hangs off). The
        # speech predicate rides in the JOIN, so every metric that counts what was SAID
        # says so where it is read.
        "term": ("word w JOIN content c ON c.id = w.content_id",
                 "COUNT(*)", "w.observation_id"),
        "turns": ("observation s JOIN content c ON c.id = s.content_id"
                  " AND s.modality = 'speech'",
                  "COUNT(*)", "s.id"),
        "speech": ("observation s JOIN content c ON c.id = s.content_id"
                   " AND s.modality = 'speech'",
                   "SUM(s.end_pos - s.start_pos) / 3600.0", "s.id"),
        "recordings": ("observation s JOIN content c ON c.id = s.content_id"
                       " AND s.modality = 'speech'",
                       "COUNT(DISTINCT c.id)", "s.id"),
    }
    _DIM_SQL = {
        "year": ("substr(c.published_at, 1, 4)",
                 "substr(c.published_at, 1, 4)", "k"),
        "speaker": ("e.name", "e.name", "n DESC"),
        "content": ("c.external_id", "c.title", "n DESC"),
        # Only reachable from the `term` metric, whose FROM is the word table
        # (`stats.validate` refuses it otherwise). The normalised term, so "yeah",
        # "Yeah," and "Yeah." are one row.
        "word": (_TERM_LITE, _TERM_LITE, "n DESC"),
    }

    def stat_series(self, metric="term", by="year", conditions=None,
                    limit=20, split=None, split_limit=8, min_count=0):
        """Answer one composed stat. Returns [{key, label, n}].

        `conditions` is a tree (see stats.validate_conditions), compiled here because
        the SQL for a field belongs with the schema it reads.

        With `split`, a SECOND dimension: rows gain `series`/`series_label`. Both
        dimensions are bounded independently, because a plain LIMIT over a
        two-dimensional grouping returns a ragged grid.
        """
        if metric not in self._METRIC_SQL:
            raise ValueError(f"no such metric: {metric!r}")
        if by not in self._DIM_SQL:
            raise ValueError(f"cannot group by {by!r}")
        src, value, seg = self._METRIC_SQL[metric]
        key, label, order = self._DIM_SQL[by]

        joins, where, params = [], ["c.workspace_id = ?"], [self.workspace_id]
        if "speaker" in (by, split):
            joins.append(_SPEAKER_JOIN.format(seg=seg))
        if conditions:
            sql_c, params_c = self._condition_sql(
                conditions, seg, word_scope=(metric == "term"))
            where.append(sql_c)
            params.extend(params_c)
        where.append(f"{key} IS NOT NULL")

        if split is None:
            # A floor on the GROUP: `share` ranks by a ratio, and without one every word
            # said once scores 100%.
            having = f" HAVING COUNT(*) >= {int(min_count)}" if min_count else ""
            params.append(int(limit))
            sql = (f"SELECT {key} AS k, {label} AS label, {value} AS n"
                   f"  FROM {src}{''.join(joins)}"
                   f" WHERE {' AND '.join(where)}"
                   f" GROUP BY {key}, {label}{having}"
                   f" ORDER BY {order} LIMIT ?")
            return [{"key": str(r["k"]), "label": str(r["label"]),
                     "n": round(float(r["n"] or 0), 2)}
                    for r in self.conn.execute(sql, tuple(params))]

        if split not in self._DIM_SQL:
            raise ValueError(f"cannot group by {split!r}")
        if split == by:
            raise ValueError(f"cannot group by {by!r} twice")
        key2, label2, _ = self._DIM_SQL[split]
        where.append(f"{key2} IS NOT NULL")
        params.extend((int(split_limit), int(limit)))

        # An ordered axis keeps its own order; an unordered one ranks by size.
        axis_order = "k" if by == "year" else "SUM(n) DESC"
        row_order = "f.k" if by == "year" else "ax.tot DESC"
        # The tail FOLDS rather than being dropped, so totals match the bars. `se`
        # ranks the series over the whole grid, so every bucket keeps the same stack
        # order.
        other = self._OTHER
        keep = "k2 IN (SELECT k2 FROM se)"
        sql = (
            f"WITH g AS ("
            f"  SELECT {key} AS k, {label} AS label,"
            f"         {key2} AS k2, {label2} AS label2, {value} AS n"
            f"    FROM {src}{''.join(joins)}"
            f"   WHERE {' AND '.join(where)}"
            f"   GROUP BY {key}, {label}, {key2}, {label2}),"
            f" se AS (SELECT k2 FROM g GROUP BY k2"
            f"         ORDER BY SUM(n) DESC LIMIT ?),"
            f" f AS (SELECT k, label,"
            f"              CASE WHEN {keep} THEN k2 ELSE '{other}' END AS k2,"
            f"              CASE WHEN {keep} THEN label2 ELSE 'other' END"
            f"                AS label2,"
            f"              SUM(n) AS n"
            f"         FROM g GROUP BY 1, 2, 3, 4),"
            f" ax AS (SELECT k, SUM(n) AS tot FROM f GROUP BY k"
            f"         ORDER BY {axis_order} LIMIT ?)"
            f" SELECT f.k, f.label, f.k2, f.label2, f.n"
            f"   FROM f JOIN ax ON ax.k = f.k"
            f"  ORDER BY {row_order}, f.n DESC")
        return [{"key": str(r["k"]), "label": str(r["label"]),
                 "series": str(r["k2"]), "series_label": str(r["label2"]),
                 "n": round(float(r["n"] or 0), 2)}
                for r in self.conn.execute(sql, tuple(params))]

    # A term, counted. `by` is allowlisted here as well as by the caller: the
    # adapter never interpolates anything a client sent.
    _TERM_BY = {
        "year": ("substr(c.published_at, 1, 4)", "substr(c.published_at, 1, 4)", "k"),
        "speaker": ("e.name", "e.name", "n DESC"),
        "content": ("c.external_id", "c.title", "n DESC"),
    }

    def term_series(self, term, by="year", limit=200):
        """How often one token is spoken, grouped by year, speaker or content, matched
        on the normalised term."""
        if by not in self._TERM_BY:
            raise ValueError(f"cannot group a term by {by!r}")
        key, label, order = self._TERM_BY[by]
        join = ("" if by != "speaker"
                else _SPEAKER_JOIN.format(seg="w.observation_id"))
        sql = (f"SELECT {key} AS k, {label} AS label, COUNT(*) AS n"
               f"  FROM word w JOIN content c ON c.id = w.content_id{join}"
               f" WHERE {_TERM_LITE} = ? AND c.workspace_id = ?"
               f"   AND {key} IS NOT NULL"
               f" GROUP BY {key}, {label} ORDER BY {order} LIMIT ?")
        return [{"key": str(r["k"]), "label": str(r["label"]), "n": r["n"]}
                for r in self.conn.execute(
                    sql, (span_mod.term(term), self.workspace_id, int(limit)))]

    def titles_for(self, content_ids) -> dict[int, dict[str, Any]]:
        """{content_id: {external_id, title}}, in one lookup."""
        ids = [int(x) for x in (content_ids or [])]
        if not ids:
            return {}
        marks = ",".join(['?'] * len(ids))
        return {r["id"]: {"external_id": r["external_id"], "title": r["title"]}
                for r in self.conn.execute(
                    f"SELECT id, external_id, title FROM content"
                    f" WHERE workspace_id=? AND id IN ({marks})",
                    (self.workspace_id, *ids))}

    def word_frequencies(self) -> dict[str, int]:
        """Every token's total count in the workspace, {token: n}: one scan, held by
        the caller as a rollup (see the PostgresStore twin)."""
        sql = (f"SELECT {_TERM_LITE} AS tok, COUNT(*) AS n"
               f"  FROM word w JOIN content c ON c.id = w.content_id"
               f" WHERE c.workspace_id = ? AND {_TERM_LITE} <> '' GROUP BY 1")
        return {r["tok"]: r["n"]
                for r in self.conn.execute(sql, (self.workspace_id,))}

    def speaker_words(self, name: str, min_count: int = 30,
                      min_len: int = 4) -> list[dict[str, Any]]:
        """The words a person says, counted by NORMALISED term, scoped through the
        workspace-bound `entity`. DEDUPED before the join (see the Postgres twin)."""
        sql = (f"SELECT {_TERM_LITE} AS tok, COUNT(*) AS n"
               "  FROM word w"
               "  JOIN (SELECT DISTINCT x.observation_id, x.entity_id"
               "          FROM assertion x"
               "          JOIN observation xo ON xo.id = x.observation_id"
               "                             AND xo.modality = 'speech'"
               "         WHERE x.role = 'speaker' AND x.needs_review = 0"
               ") a"
               "    ON a.observation_id = w.observation_id"
               "  JOIN entity e ON e.id = a.entity_id"
               " WHERE e.workspace_id = ? AND e.name = ?"
               f"   AND length({_TERM_LITE}) >= ? AND {_TERM_LITE} <> ''"
               " GROUP BY 1 HAVING COUNT(*) >= ?")
        return [{"key": r["tok"], "occurrences": r["n"]}
                for r in self.conn.execute(
                    sql, (self.workspace_id, name, int(min_len), int(min_count)))]

    def rebuild_frequency(self, kind: str = "term") -> int:
        """One KIND of count, replaced wholesale. Only `term` is built here; a kind
        this adapter cannot count is refused rather than written empty.

        Two INSERTs where Postgres uses GROUPING SETS, which sqlite lacks. The
        assertion side is DEDUPED, or a segment proposed and then confirmed counts its
        words twice. Both INSERTs and the stamp are one transaction, so a reader sees
        the old snapshot or the new one.
        """
        if kind not in rollup_mod.FREQUENCY_KINDS:
            raise ValueError(f"cannot count {kind!r}; this build counts {list(rollup_mod.FREQUENCY_KINDS)}")
        with self.conn:
            self.conn.execute("DELETE FROM entity_frequency WHERE workspace_id=? AND kind=?",
                              (self.workspace_id, kind))
            n = self.conn.execute(f"""
                INSERT INTO entity_frequency(workspace_id, entity_id, kind, key, occurrences)
                SELECT ?, NULL, ?, {_TERM_LITE}, COUNT(*)
                  FROM word w JOIN content c ON c.id = w.content_id
                 WHERE c.workspace_id=? AND {_TERM_LITE} <> ''
                 GROUP BY {_TERM_LITE}""",
                (self.workspace_id, kind, self.workspace_id)).rowcount
            n += self.conn.execute(f"""
                INSERT INTO entity_frequency(workspace_id, entity_id, kind, key, occurrences)
                SELECT ?, a.entity_id, ?, {_TERM_LITE}, COUNT(*)
                  FROM word w
                  JOIN content c ON c.id = w.content_id
                  JOIN (SELECT DISTINCT a.observation_id, a.entity_id
                          FROM assertion a
                          JOIN observation ao ON ao.id = a.observation_id
                                             AND ao.modality = 'speech'
                         WHERE a.role='speaker' AND a.needs_review=0) a
                    ON a.observation_id = w.observation_id
                 WHERE c.workspace_id=? AND {_TERM_LITE} <> ''
                 GROUP BY a.entity_id, {_TERM_LITE}""",
                (self.workspace_id, kind, self.workspace_id)).rowcount
            self.conn.execute("""
                INSERT INTO rollup_state(workspace_id, rollup, built_at, stale)
                VALUES(?, ?, datetime('now'), 0)
                ON CONFLICT(workspace_id, rollup)
                DO UPDATE SET built_at=excluded.built_at, stale=0""",
                (self.workspace_id, rollup_mod.frequency_rollup(kind)))
        return int(n)

    def _touch_frequency(self) -> None:
        """Mark the rollup stale WITHOUT committing: callers run this inside
        `with self.conn:`, so the flag moves with the change that caused it."""
        self.conn.execute(
            "UPDATE rollup_state SET stale=1 WHERE workspace_id=?"
            " AND (rollup LIKE ? OR rollup IN (?, ?))",
            (self.workspace_id, rollup_mod.FREQUENCY_PREFIX + '%', rollup_mod.ENTITY_MENTIONS,
             rollup_mod.WORD_COUNTS))

    def mark_frequency_stale(self) -> None:
        with self.conn:
            self._touch_frequency()

    def frequency_built_at(self, kind: str = "term") -> tuple[str | None, bool]:
        r = self.conn.execute(
            "SELECT built_at, stale FROM rollup_state WHERE workspace_id=? AND rollup=?",
            (self.workspace_id, rollup_mod.frequency_rollup(kind))).fetchone()
        if r is None:
            return None, True
        return r["built_at"], bool(r["stale"])

    def frequency_shares(self, kind: str, name: str, min_count: int = 30,
                         min_len: int = 4, limit: int = 20, exclude=()):
        built_at, _stale = self.frequency_built_at(kind)
        if built_at is None:
            return None
        return [{"key": r["key"], "said": int(r["said"]),
                 "of": int(r["of"]), "share": float(r["share"])}
                for r in self.conn.execute("""
            SELECT t.key AS key, t.occurrences AS said, c.occurrences AS of,
                   CAST(t.occurrences AS REAL) / c.occurrences AS share
              FROM entity_frequency t
              JOIN entity e ON e.id = t.entity_id
              JOIN entity_frequency c ON c.workspace_id = t.workspace_id
                               AND c.kind = t.kind AND c.entity_id IS NULL AND c.key = t.key
             WHERE t.workspace_id=? AND t.kind=? AND e.workspace_id=? AND e.name=?
               AND t.occurrences >= ? AND length(t.key) >= ?
               AND c.occurrences > 0 AND t.occurrences <= c.occurrences
             AND t.key NOT IN (SELECT value FROM json_each(?))
             ORDER BY share DESC, said DESC LIMIT ?""",
            (self.workspace_id, kind, self.workspace_id, name,
             int(min_count), int(min_len), json.dumps([str(x) for x in exclude]), int(limit)))]

    def frequency_counts(self, kind: str, name: str, min_count: int = 30,
                         min_len: int = 4, limit: int = 20, exclude=()):
        built_at, _stale = self.frequency_built_at(kind)
        if built_at is None:
            return None
        return [{"key": r["key"], "occurrences": int(r["occurrences"])}
                for r in self.conn.execute("""
            SELECT t.key AS key, t.occurrences AS occurrences
              FROM entity_frequency t JOIN entity e ON e.id = t.entity_id
             WHERE t.workspace_id=? AND t.kind=? AND e.workspace_id=? AND e.name=?
               AND t.occurrences >= ? AND length(t.key) >= ?
             AND t.key NOT IN (SELECT value FROM json_each(?))
             ORDER BY t.occurrences DESC, t.key LIMIT ?""",
            (self.workspace_id, kind, self.workspace_id, name,
             int(min_count), int(min_len), json.dumps([str(x) for x in exclude]), int(limit)))]

    def phrase_mentions(self, phrase: str, limit: int = 100_000) -> list[dict[str, Any]]:
        from .. import span as span_mod
        like = "%" + span_mod.prefilter_token(phrase).lower().replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
        bounded = span_mod.whole_word_regex(phrase, "python")  # whole words
        return [dict(r) for r in self.conn.execute("""
            SELECT s.id AS observation_id, s.content_id, c.external_id,
                   c.title AS content_title, c.published_at, c.extent_unit,
                   s.start_pos, s.end_pos, s.text,
                   (SELECT e.name FROM assertion a JOIN entity e ON e.id = a.entity_id
                     WHERE a.observation_id = s.id AND a.role = 'speaker' AND a.needs_review = 0
                     ORDER BY a.confidence DESC LIMIT 1) AS speaker
              FROM observation s JOIN content c ON c.id = s.content_id
             WHERE s.modality = 'speech' AND s.workspace_id = ? AND c.excluded_at IS NULL
               AND lower(s.text) LIKE ? ESCAPE '\\' AND s.text REGEXP ?
             ORDER BY c.published_at, s.start_pos
             LIMIT ?""", (self.workspace_id, like, bounded, int(limit)))]

    def data_version(self) -> int:
        """The newest finished unit of work: moves whenever a stage lands anything a
        whole-corpus answer reads. One index probe."""
        r = self.conn.execute(
            "SELECT id FROM run WHERE workspace_id=? AND status='done' ORDER BY id DESC LIMIT 1",
            (self.workspace_id,)).fetchone()
        return int(r["id"]) if r else 0

    def rebuild_word_counts(self) -> int:
        """How often each word is said per content, in total and per speaker, into
        `word_count`. -> rows written.

        Two partitions, because the live query counts two ways: without a speaker a
        word counts ONCE; by speaker it counts once per distinct settled speaker of its
        line. Summing the second never stands in for the first."""
        with self.conn:
            self.conn.execute("DELETE FROM word_count WHERE workspace_id=?", (self.workspace_id,))
            n = self.conn.execute(f"""
                INSERT INTO word_count(workspace_id, term, content_id, entity_id, occurrences)
                SELECT ?, {_TERM_LITE}, w.content_id, NULL, COUNT(*)
                  FROM word w JOIN content c ON c.id = w.content_id
                 WHERE c.workspace_id = ? AND {_TERM_LITE} <> ''
                 GROUP BY {_TERM_LITE}, w.content_id""",
                (self.workspace_id, self.workspace_id)).rowcount
            n += self.conn.execute(f"""
                INSERT INTO word_count(workspace_id, term, content_id, entity_id, occurrences)
                SELECT ?, {_TERM_LITE}, w.content_id, a.entity_id, COUNT(*)
                  FROM word w JOIN content c ON c.id = w.content_id
                  JOIN (SELECT DISTINCT x.observation_id, x.entity_id FROM assertion x
                          JOIN observation xo ON xo.id = x.observation_id AND xo.modality = 'speech'
                         WHERE x.role = 'speaker' AND x.needs_review = 0) a
                    ON a.observation_id = w.observation_id
                 WHERE c.workspace_id = ? AND {_TERM_LITE} <> ''
                 GROUP BY {_TERM_LITE}, w.content_id, a.entity_id""",
                (self.workspace_id, self.workspace_id)).rowcount
            self.conn.execute("""
                INSERT INTO rollup_state(workspace_id, rollup, built_at, stale)
                VALUES(?, ?, datetime('now'), 0)
                ON CONFLICT(workspace_id, rollup) DO UPDATE SET built_at=excluded.built_at, stale=0""",
                (self.workspace_id, rollup_mod.WORD_COUNTS))
        return int(n)

    def word_count_series(self, term: str, by: str, who: str | None = None,
                          conditions=None, limit: int = 20) -> list[dict]:
        """`stat_series(metric="term", ...)` for one word, off the rollup: the same
        keys, labels and order. `who` narrows to one speaker's lines; `conditions` may
        only hold `when` and `where` leaves."""
        if by not in self._DIM_SQL:
            raise ValueError(f"cannot group by {by!r}")
        key, label, order = self._DIM_SQL[by]
        joins, where = "", ["wc.workspace_id = ?", "wc.term = ?", "c.excluded_at IS NULL"]
        params: list = [self.workspace_id, span_mod.term(str(term))]
        if by == "speaker":
            joins = " LEFT JOIN entity e ON e.id = wc.entity_id"
            where.append("wc.entity_id IS NOT NULL")
        elif who is not None:
            where.append("wc.entity_id IN (SELECT id FROM entity WHERE workspace_id = ? AND name = ?)")
            params.extend((self.workspace_id, who))
        else:
            where.append("wc.entity_id IS NULL")
        if conditions:
            sql_c, params_c = self._condition_sql(conditions, "wc.content_id", word_scope=True)
            where.append(sql_c)
            params.extend(params_c)
        where.append(f"{key} IS NOT NULL")
        params.append(int(limit))
        sql = (f"SELECT {key} AS k, {label} AS label, SUM(wc.occurrences) AS n"
               f"  FROM word_count wc JOIN content c ON c.id = wc.content_id{joins}"
               f" WHERE {' AND '.join(where)}"
               f" GROUP BY {key}, {label} ORDER BY {order} LIMIT ?")
        return [{"key": str(r["k"]), "label": str(r["label"]), "n": round(float(r["n"] or 0), 2)}
                for r in self.conn.execute(sql, tuple(params))]

    def word_counts_built_at(self) -> tuple[str | None, bool]:
        r = self.conn.execute(
            "SELECT built_at, stale FROM rollup_state WHERE workspace_id=? AND rollup=?",
            (self.workspace_id, rollup_mod.WORD_COUNTS)).fetchone()
        return (None, True) if r is None else (r["built_at"], bool(r["stale"]))

    def rebuild_entity_mentions(self) -> int:
        """See the Postgres twin: match every speech line once in Python, then let the
        database join the matches back to their lines and speakers, in one
        transaction."""
        from .. import mentions as mentions_mod
        matcher = mentions_mod.Matcher(
            (r["id"], r["name"]) for r in self.conn.execute(
                "SELECT id, name FROM entity WHERE workspace_id=?", (self.workspace_id,)).fetchall())
        pairs = [(eid, int(r["id"]))
                 for r in self.conn.execute("SELECT id, text FROM observation"
                                            " WHERE workspace_id=? AND modality='speech'",
                                            (self.workspace_id,)).fetchall()
                 for eid in matcher.names(r["text"])]
        with self.conn:
            self.conn.execute("DROP TABLE IF EXISTS temp._mention")
            self.conn.execute("CREATE TEMP TABLE _mention(entity_id INTEGER, observation_id INTEGER)")
            self.conn.executemany("INSERT INTO temp._mention VALUES(?, ?)", pairs)
            self.conn.execute("DELETE FROM entity_mention WHERE workspace_id=?", (self.workspace_id,))
            n = self.conn.execute("""
                INSERT INTO entity_mention(workspace_id, entity_id, observation_id, content_id,
                                           start_pos, end_pos, speaker, text)
                SELECT ?, m.entity_id, s.id, s.content_id, s.start_pos, s.end_pos,
                       (SELECT e.name FROM assertion a JOIN entity e ON e.id = a.entity_id
                         WHERE a.observation_id = s.id AND a.role = 'speaker' AND a.needs_review = 0
                         ORDER BY a.confidence DESC LIMIT 1),
                       s.text
                  FROM temp._mention m JOIN observation s ON s.id = m.observation_id
                 ORDER BY m.entity_id, s.content_id, s.start_pos""", (self.workspace_id,)).rowcount
            self.conn.execute("DROP TABLE temp._mention")
            self.conn.execute("""
                INSERT INTO rollup_state(workspace_id, rollup, built_at, stale)
                VALUES(?, ?, datetime('now'), 0)
                ON CONFLICT(workspace_id, rollup) DO UPDATE SET built_at=excluded.built_at, stale=0""",
                (self.workspace_id, rollup_mod.ENTITY_MENTIONS))
        return int(n)

    def entity_mentions(self, entity_id: int, limit: int = 100_000) -> list[dict[str, Any]]:
        """`phrase_mentions` for an entity's name, off the rollup."""
        return [dict(r) for r in self.conn.execute("""
            SELECT m.observation_id, m.content_id, c.external_id,
                   c.title AS content_title, c.published_at, c.extent_unit,
                   m.start_pos, m.end_pos, m.text, m.speaker
              FROM entity_mention m JOIN content c ON c.id = m.content_id
             WHERE m.workspace_id = ? AND m.entity_id = ? AND c.excluded_at IS NULL
             ORDER BY c.published_at, m.start_pos
             LIMIT ?""", (self.workspace_id, int(entity_id), int(limit)))]

    def mentions_built_at(self) -> tuple[str | None, bool]:
        r = self.conn.execute(
            "SELECT built_at, stale FROM rollup_state WHERE workspace_id=? AND rollup=?",
            (self.workspace_id, rollup_mod.ENTITY_MENTIONS)).fetchone()
        return (None, True) if r is None else (r["built_at"], bool(r["stale"]))

    def find_in_content(self, content_id: int, phrase: str,
                        limit: int = 500) -> list[dict[str, Any]]:
        # the letters typed, wherever they occur: a find box, not whole-word search
        like = "%" + phrase.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
        return [dict(r) for r in self.conn.execute("""
            SELECT s.id AS observation_id, s.start_pos, s.end_pos, s.text,
                   (SELECT e.name FROM assertion a JOIN entity e ON e.id = a.entity_id
                     WHERE a.observation_id = s.id AND a.role = 'speaker' AND a.needs_review = 0
                     ORDER BY a.confidence DESC LIMIT 1) AS speaker
              FROM observation s
             WHERE s.modality = 'speech' AND s.workspace_id = ? AND s.content_id = ?
               AND s.text LIKE ? ESCAPE '\\'
             ORDER BY s.start_pos
             LIMIT ?""", (self.workspace_id, int(content_id), like, int(limit)))]

    def corpus_trends(self) -> list[dict[str, Any]]:
        return [dict(r) for r in self.conn.execute("""
            WITH per_work AS (
              SELECT c.id, substr(c.published_at, 1, 4) AS year,
                     MAX(s.end_pos) AS runtime,
                     COUNT(s.id) AS segments,
                     COUNT(DISTINCT CASE WHEN a.needs_review = 0
                                         THEN a.observation_id END) AS named,
                     COUNT(DISTINCT CASE WHEN a.needs_review = 0
                                         THEN a.entity_id END) AS voices
              FROM content c
              JOIN observation s ON s.content_id = c.id AND s.modality='speech'
              LEFT JOIN assertion a
                     ON a.observation_id = s.id AND a.role = 'speaker'
              WHERE c.workspace_id = ? AND c.published_at IS NOT NULL
              GROUP BY c.id /* inventory: whole-workspace rollup */)
            SELECT year,
                   COUNT(*) AS content_count,
                   COALESCE(SUM(runtime), 0) AS runtime_s,
                   AVG(voices) AS voices,
                   COALESCE(SUM(named), 0) AS named,
                   COALESCE(SUM(segments), 0) AS segments
            FROM per_work GROUP BY year ORDER BY year""",
            (self.workspace_id,))]

    def corpus_stats(self, hide_entitled: bool = False) -> dict[str, Any]:
        # runtime is the sum of per-content MAX(end_pos): segments overlap, so summing
        # durations overstates it. Counts AND seconds, because short unnamed fragments
        # make the two ratios differ widely; faces likewise by track and by screen time.
        # `needs_review=0` on both sides: proposals are the review queue's business.
        # The face numerator JOINS rather than trusting `role` alone. `EXISTS` rather
        # than a join to a DISTINCT set, which exhausts shared memory on Postgres.
        # No SQL line comments inside the string: `test_invariants` flattens every
        # store query to one line.
        r = self.conn.execute("""
            SELECT
              (SELECT COUNT(DISTINCT content_id) FROM observation
                WHERE modality='speech' AND workspace_id=?) AS content_count,
              (SELECT COALESCE(SUM(dur),0) FROM
                 (SELECT MAX(end_pos) AS dur FROM observation
                     WHERE modality='speech' AND workspace_id=?
                   GROUP BY content_id)) AS runtime_s,
              (SELECT COUNT(*) FROM observation
                WHERE modality='speech' AND workspace_id=?) AS segments,
              (SELECT COUNT(DISTINCT a.observation_id) FROM assertion a
                 JOIN observation s ON s.id=a.observation_id AND s.modality='speech'
                WHERE s.workspace_id=? AND a.role='speaker'
                  AND a.needs_review=0) AS attributed,
              /* THE SAME CONTENT `catalogue()` RETURNS (#1155). This counted
                 every row, so the home page offered "All 1,541 episodes" into
                 a browse page listing 1,217 -- the difference being 252
                 members-only and 72 banned, neither of which a reader can
                 open. Two numbers for one question, and the bigger one was
                 the wrong one. */
              (SELECT COUNT(*) FROM content c WHERE c.workspace_id=?
                  AND c.excluded_at IS NULL
                  """ + _entitled_gate(hide_entitled) + """) AS catalogued,
              (SELECT COUNT(*) FROM observation
                WHERE workspace_id=? AND evidence_type='face_track') AS tracks,
              (SELECT COUNT(DISTINCT a.observation_id) FROM assertion a
                 JOIN observation o ON o.id=a.observation_id
                WHERE o.workspace_id=? AND o.evidence_type='face_track'
                  AND a.role='present' AND a.needs_review=0) AS tracks_named,
              (SELECT COALESCE(SUM(end_pos - start_pos),0) FROM observation
                WHERE modality='speech' AND workspace_id=?) AS spoken_s,
              (SELECT COALESCE(SUM(s.end_pos - s.start_pos),0) FROM observation s
                WHERE s.modality='speech' AND s.workspace_id=? AND EXISTS (SELECT 1 FROM assertion a
                  WHERE a.observation_id=s.id AND a.role='speaker'
                    AND a.needs_review=0)) AS spoken_named_s,
              (SELECT COALESCE(SUM(end_pos - start_pos),0) FROM observation
                WHERE workspace_id=? AND evidence_type='face_track') AS seen_s,
              (SELECT COALESCE(SUM(o.end_pos - o.start_pos),0) FROM observation o
                WHERE o.workspace_id=? AND o.evidence_type='face_track'
                  AND EXISTS (SELECT 1 FROM assertion a
                    WHERE a.observation_id=o.id AND a.role='present'
                      AND a.needs_review=0)) AS seen_named_s
            """, (self.workspace_id,) * 11).fetchone()
        return {"content_count": r["content_count"], "runtime_s": float(r["runtime_s"]),
                "segments": r["segments"], "attributed": r["attributed"],
                "catalogued": r["catalogued"], "tracks": r["tracks"],
                "tracks_named": r["tracks_named"],
                "spoken_s": float(r["spoken_s"]),
                "spoken_named_s": float(r["spoken_named_s"]),
                "seen_s": float(r["seen_s"]),
                "seen_named_s": float(r["seen_named_s"])}

    def replace_words(self, content_id: int, rows, run_id: int) -> None:
        """rows: iterable of (start_s, end_s, token, prob)."""
        with self.conn:
            self._fence(run_id)
            self.conn.execute("DELETE FROM word WHERE content_id=?", (content_id,))
            self.conn.executemany(
                "INSERT INTO word(content_id,start_s,end_s,token,prob,produced_by_run_id) "
                "VALUES(?,?,?,?,?,?)",
                [(content_id, s, e, t, p, run_id) for s, e, t, p in rows])
            self._touch_frequency()

    def words_for(self, content_id: int) -> list[tuple[float, float, str]]:
        return [(r["start_s"], r["end_s"], r["token"]) for r in self.conn.execute(
            "SELECT start_s,end_s,token FROM word WHERE content_id=? ORDER BY start_s",
            (content_id,))]

    def link_words_to_segments(self, content_id: int) -> int:
        """Materialise word -> segment once, rather than a range join on every read.

        ORDER BY start_pos DESC is the trick: idx_segment_content is (content_id,
        start_pos), so descending seeks straight to the last segment starting at or
        before the word's midpoint (one row), where ascending scans every earlier
        segment. Identical on non-overlapping segments, which is what attribute
        writes; with overlaps it picks the latest-starting container."""
        cur = self.conn.execute("""
            UPDATE word SET observation_id = (
                SELECT s.id FROM observation s
                WHERE s.modality = 'speech'
                  AND s.content_id = word.content_id
                  AND (word.start_s + word.end_s) / 2 >= s.start_pos
                  AND (word.start_s + word.end_s) / 2 <= s.end_pos
                ORDER BY s.start_pos DESC
                LIMIT 1)
            WHERE content_id = ?""", (content_id,))
        # Before the commit: the rollup flag lands in the same transaction as the
        # change it describes.
        self._touch_frequency()
        self.conn.commit()
        return cur.rowcount

    def add_embeddings(self, embeddings) -> None:
        self.conn.executemany("""
            INSERT INTO embedding(observation_id,entity_id,
                modality,model,model_version,partition,dim,vec,produced_by_run_id)
            VALUES(?,?,?,?,?,?,?,?,?)""",
            [(e.observation_id, e.entity_id,
              e.modality, e.model, e.model_version, e.partition, e.dim,
              e.vec, e.produced_by_run_id)
             for e in embeddings])
        self.conn.commit()

    def clear_entity_embeddings(self, modality: str, borrowed: bool = False) -> None:
        self.conn.execute(
            "DELETE FROM embedding WHERE modality=? AND entity_id IN "
            "(SELECT id FROM entity WHERE workspace_id=?)"
            " AND (COALESCE(model_version, '') LIKE 'borrowed:%') = ?",
            (modality, self.workspace_id, bool(borrowed)))
        self.conn.commit()

    def set_clusters(self, triples, modality: str = "voice") -> None:
        """triples: (content_id, local_label, cluster_id). Clears first so a
        re-cluster never leaves stale ids behind.

        Both statements must be modality-scoped: an unscoped clear wipes another
        modality's clusters, and local_label alone cross-assigns between modalities
        that share label names. Neither fails loudly.
        """
        with self.conn:
            self.conn.execute(
                "UPDATE observation SET cluster_id=NULL WHERE workspace_id=? AND modality=?",
                (self.workspace_id, modality))
            self.conn.executemany(
                "UPDATE observation SET cluster_id=? "
                "WHERE content_id=? AND local_label=? AND modality=?",
                [(cluster, cid, label, modality) for cid, label, cluster in triples])
            self._recarry_verdicts(modality)
            self._touch_frequency()

    def contents_by_id(self, ids) -> dict:
        ids = [int(i) for i in set(ids)]
        if not ids:
            return {}
        marks = ",".join(['?'] * len(ids))
        return {int(r["id"]): {"external_id": r["external_id"], "title": r["title"],
                              "published_at": r["published_at"]}
                for r in self.conn.execute(
                    f"SELECT id, external_id, title, published_at FROM content"
                    f" WHERE workspace_id=? AND id IN ({marks})", (self.workspace_id, *ids))}

    def claims_by_method(self, entity_id: int, modality: str = "voice") -> list[dict]:
        """How this person's claims were DECIDED: one row per method with turns,
        contents and the confidence range, so a person's page can show what a
        machine decided that no operator saw."""
        return [{"method": r["method"], "turns": int(r["turns"]), "works": int(r["works"]),
                 "secs": round(float(r["secs"] or 0.0), 1),
                 "min_confidence": (round(float(r["lo"]), 3) if r["lo"] is not None else None),
                 "max_confidence": (round(float(r["hi"]), 3) if r["hi"] is not None else None)}
                for r in self.conn.execute(
                    "SELECT a.method AS method, COUNT(*) AS turns,"
                    " COUNT(DISTINCT o.content_id) AS works,"
                    " SUM(o.end_pos-o.start_pos) AS secs,"
                    " MIN(a.confidence) AS lo, MAX(a.confidence) AS hi"
                    " FROM assertion a JOIN observation o ON o.id=a.observation_id"
                    " WHERE o.workspace_id=? AND o.modality=? AND a.entity_id=?"
                    " GROUP BY a.method ORDER BY COUNT(*) DESC",
                    (self.workspace_id, modality, entity_id))]

    def clear_entity_claims(self, entity_id: int, method: str,
                            modality: str = "voice") -> int:
        """Remove one METHOD's claims about one person: machine output regenerates
        from a pass, so it is safe to delete. Human methods are refused: those are
        verdicts, undone through the ledger."""
        if method in HUMAN_METHODS:
            raise ValueError(
                f"{method!r} is a person's verdict, not machine output: undo it by "
                f"its run in the verdict ledger, not by method")
        cur = self.conn.execute(
            "DELETE FROM assertion WHERE entity_id=? AND method=?"
            " AND observation_id IN (SELECT id FROM observation"
            "   WHERE workspace_id=? AND modality=?)",
            (entity_id, method, self.workspace_id, modality))
        self.conn.commit()
        return cur.rowcount or 0

    def replace_group_centroids(self, modality: str, rows: list[dict],
                                generation_run_id: int | None = None) -> int:
        with self.conn:
            self.conn.execute("DELETE FROM group_centroid WHERE workspace_id=? AND modality=?",
                              (self.workspace_id, modality))
            self.conn.executemany(
                "INSERT INTO group_centroid(workspace_id, modality, content_id, local_label, cluster_id,"
                " n_vectors, secs, dim, vec, generation_run_id, computed_at)"
                f" VALUES (?,?,?,?,?,?,?,?,?,?,datetime('now'))",
                [(self.workspace_id, modality, int(r["content_id"]), r["local_label"], int(r["cluster_id"]),
                  int(r.get("n_vectors") or 0), float(r.get("secs") or 0.0), int(len(r["vec"])),
                  np.asarray(r["vec"], dtype=np.float32).tobytes(), generation_run_id) for r in rows])
        return len(rows)

    def group_centroids(self, modality: str = "voice") -> list[dict]:
        out = []
        for r in self.conn.execute(
                "SELECT content_id, local_label, cluster_id, n_vectors, secs, dim, vec, generation_run_id"
                " FROM group_centroid WHERE workspace_id=? AND modality=?",
                (self.workspace_id, modality)):
            # written as float32 by `replace_group_centroids`, so read as such
            vec = np.frombuffer(bytes(r["vec"]), dtype=np.float32)
            out.append({"content_id": int(r["content_id"]), "local_label": r["local_label"],
                        "cluster_id": int(r["cluster_id"]), "n_vectors": int(r["n_vectors"]),
                        "secs": float(r["secs"] or 0.0), "vec": vec,
                        "generation_run_id": r["generation_run_id"]})
        return out

    def cluster_turns(self, cluster_id: int, modality: str = "voice") -> list[dict[str, Any]]:
        return [dict(r) for r in self.conn.execute("""
            SELECT o.id AS observation_id, o.content_id, c.external_id, c.title, o.local_label,
                   o.start_pos, o.end_pos
              FROM observation o JOIN content c ON c.id = o.content_id
             WHERE o.cluster_id=? AND o.modality=? AND o.workspace_id=?
             ORDER BY o.content_id, o.start_pos, o.id""", (cluster_id, modality, self.workspace_id))]

    def cluster_vectors(self, cluster_id: int, modality: str = "voice"):
        return [(int(r["content_id"]), r["local_label"], _decode_vec(r["vec"], r["dim"]))
                for r in self.conn.execute(
                    "SELECT o.content_id, o.local_label, e.vec, e.dim FROM observation o"
                    " JOIN embedding e ON e.observation_id=o.id AND e.modality=?"
                    " WHERE o.workspace_id=? AND o.modality=? AND o.cluster_id=?"
                    " ORDER BY o.content_id, o.start_pos",
                    (modality, self.workspace_id, modality, cluster_id))]

    def group_names(self, modality: str = "voice") -> dict:
        best: dict = {}
        for r in self.conn.execute(f"""
            SELECT o.content_id, o.local_label, e.name, SUM(o.end_pos-o.start_pos) AS s
            FROM assertion a
            JOIN observation o ON o.id=a.observation_id
            JOIN entity e ON e.id=a.entity_id
            WHERE o.workspace_id=? AND o.modality=? AND o.local_label IS NOT NULL
              AND a.method IN ({_HUMAN_IN})
            GROUP BY o.content_id, o.local_label, e.name""", (self.workspace_id, modality)):
            k = (int(r["content_id"]), r["local_label"])
            if k not in best or float(r["s"] or 0) > best[k][1]:
                best[k] = (r["name"], float(r["s"] or 0))
        return {k: v[0] for k, v in best.items()}

    def labelled_seconds_by_year(self, entity_id: int, modality: str = "voice") -> dict:
        return {str(r["y"]): float(r["s"] or 0.0) for r in self.conn.execute(
            "SELECT substr(c.published_at, 1, 4) AS y, SUM(o.end_pos-o.start_pos) AS s"
            " FROM assertion a"
            " JOIN observation o ON o.id=a.observation_id"
            " JOIN content c ON c.id=o.content_id"
            " JOIN embedding e ON e.observation_id=o.id AND e.modality=?"
            " WHERE o.workspace_id=? AND o.modality=? AND a.entity_id=? AND a.method='human'"
            " GROUP BY substr(c.published_at, 1, 4)",
            (modality, self.workspace_id, modality, entity_id)) if r["y"]}

    def set_entity_type(self, entity_id: int, type: str) -> None:
        self.conn.execute("UPDATE entity SET type=? WHERE id=? AND workspace_id=?",
                          (type, entity_id, self.workspace_id))
        self.conn.commit()

    def contents_labelled_since(self, modality: str, when: str | None) -> list[int]:
        return [r["cid"] for r in self.conn.execute(
            "SELECT DISTINCT o.content_id AS cid FROM assertion a"
            "  JOIN observation o ON o.id=a.observation_id"
            " WHERE o.workspace_id=? AND o.modality=?"
            f"   AND a.method IN (?,?)"
            "   AND (? IS NULL OR a.created_at > ?)"
            " ORDER BY o.content_id",
            (self.workspace_id, modality, *HUMAN_METHODS, when, when))]

    def cluster_sides(self, cluster_id: int, modality: str = "voice",
                      sides: int = 2, per_side: int = 3):
        # See the postgres adapter. No DISTINCT ON here, so the one-per-content
        # pick is a GROUP BY on content with the longest turn kept.
        top = self.conn.execute(
            "SELECT e.name AS name, COUNT(*) AS turns, SUM(d.dur) AS seconds"
            "  FROM (SELECT DISTINCT o.id AS oid, a.entity_id AS entity_id,"
            "               o.end_pos - o.start_pos AS dur"
            "          FROM observation o"
            "          JOIN assertion a ON a.observation_id=o.id"
            "         WHERE o.cluster_id=? AND o.workspace_id=?"
            "           AND o.modality=?) d"
            "  JOIN entity e ON e.id=d.entity_id"
            " GROUP BY e.name ORDER BY seconds DESC LIMIT ?",
            (cluster_id, self.workspace_id, modality, sides)).fetchall()

        out = []
        for row in top:
            picked = self.conn.execute(
                "WITH picked AS ("
                "  SELECT c.external_id AS external_id, c.title AS title,"
                "         o.content_id AS cid, o.local_label AS lab, o.start_pos AS start_pos,"
                "         o.end_pos AS end_pos,"
                "         o.end_pos - o.start_pos AS dur"
                "    FROM observation o"
                "    JOIN content c ON c.id=o.content_id"
                "    JOIN assertion a ON a.observation_id=o.id"
                "    JOIN entity e ON e.id=a.entity_id"
                "   WHERE o.cluster_id=? AND o.workspace_id=?"
                "     AND o.modality=? AND e.name=?"
                "   GROUP BY o.content_id"
                "   ORDER BY MAX(o.end_pos - o.start_pos) DESC LIMIT ?)"
                """
                SELECT external_id, title, cid, lab, start_pos, dur,
                       (SELECT string_agg(s.text, ' ' ORDER BY s.start_pos)
                          FROM observation s
                         WHERE s.modality='speech' AND s.content_id=picked.cid
                           AND (s.start_pos + s.end_pos) / 2 >= picked.start_pos
                           AND (s.start_pos + s.end_pos) / 2 < picked.end_pos)
                       AS words
                FROM picked ORDER BY dur DESC""",
                (cluster_id, self.workspace_id, modality, row["name"],
                 per_side * SHORTLIST)).fetchall()
            rows = [{"external_id": r["external_id"], "title": r["title"],
                     "content_id": r["cid"],
                     "start_pos": r["start_pos"], "duration": r["dur"],
                     "words": r["words"] or ""} for r in picked]
            out.append({"name": row["name"], "turns": int(row["turns"] or 0),
                        "seconds": float(row["seconds"] or 0.0),
                        "samples": rank_samples(rows, per_side)})
        return out

    def unnamed_turns(self, modality: str = "voice", limit: int = 40):
        return [{"content_id": r["cid"], "external_id": r["external_id"],
                 "title": r["title"], "cluster_id": r["cluster_id"],
                 "start_pos": r["start_pos"], "duration": r["dur"],
                 "words": r["words"] or ""}
                for r in self.conn.execute("""
            WITH picked AS (
              SELECT o.id AS oid, o.content_id AS cid, c.external_id, c.title,
                     o.cluster_id, o.start_pos, o.end_pos,
                     o.end_pos - o.start_pos AS dur
                FROM observation o JOIN content c ON c.id=o.content_id
               WHERE o.workspace_id=? AND o.modality=?
                 AND NOT EXISTS (SELECT 1 FROM assertion a WHERE a.observation_id=o.id)
               ORDER BY dur DESC LIMIT ?)
            SELECT external_id, title, cid, cluster_id, start_pos, dur,
                   (SELECT string_agg(s.text, ' ' ORDER BY s.start_pos)
                      FROM observation s
                     WHERE s.modality='speech' AND s.content_id=picked.cid
                       AND (s.start_pos + s.end_pos) / 2 >= picked.start_pos
                       AND (s.start_pos + s.end_pos) / 2 < picked.end_pos) AS words
              FROM picked ORDER BY dur DESC""",
            (self.workspace_id, modality, limit))]

    def cluster_reach_in(self, cluster_id: int, content_id: int,
                         modality: str = "voice"):
        r = self.conn.execute(
            "SELECT COUNT(*) AS turns, COALESCE(SUM(end_pos - start_pos), 0) AS secs"
            " FROM observation WHERE cluster_id=? AND content_id=?"
            " AND workspace_id=? AND modality=?",
            (cluster_id, content_id, self.workspace_id, modality)).fetchone()
        return {"secs": float(r["secs"] or 0.0), "turns": int(r["turns"] or 0)}

    def cluster_members(self, cluster_id: int, modality: str = "face",
                        limit: int = 200):
        """A cluster's observations as {external_id, track, content_id, local_label,
        start_pos, crop_key}: everything needed to name a crop, so serving never globs
        a directory.

        `content_id` and `local_label` are the GROUP the crop was drawn from, the unit
        a verdict can leave out: a face group holds several tracks, so the track alone
        is the wrong handle."""
        return [{"external_id": r["external_id"], "track": r["track"],
                 "content_id": r["cid"], "local_label": r["lab"],
                 "observation_id": r["oid"], "end_pos": r["end_pos"],
                 "start_pos": r["start_pos"], "crop_key": r["crop_key"]}
                for r in self.conn.execute("""
            SELECT c.external_id, o.start_pos, o.end_pos, o.id AS oid,
                   o.content_id AS cid, o.local_label AS lab,
                   CAST(json_extract(o.evidence,'$.track') AS INTEGER) AS track,
                   json_extract(o.evidence,'$.crop_key') AS crop_key
            FROM observation o JOIN content c ON c.id=o.content_id
            WHERE o.workspace_id=? AND o.modality=? AND o.cluster_id=?
              AND json_extract(o.evidence,'$.track') IS NOT NULL
            ORDER BY o.id LIMIT ?""", (self.workspace_id, modality, cluster_id, limit))]

    def cluster_proposals(self, modality: str, method: str):
        """{cluster_id: (entity_name, confidence)} from machine assertions, so review
        shows what a stage already worked out."""
        out = {}
        for r in self.conn.execute("""
            SELECT o.cluster_id, e.name, AVG(a.confidence) AS conf, COUNT(*) AS n
            FROM assertion a
            JOIN observation o ON o.id=a.observation_id
            JOIN entity e ON e.id=a.entity_id
            WHERE a.method=? AND o.modality=? AND o.workspace_id=?
              AND o.cluster_id IS NOT NULL
            GROUP BY o.cluster_id, e.id
            ORDER BY o.cluster_id, n DESC""", (method, modality, self.workspace_id)):
            out.setdefault(r["cluster_id"], (r["name"], r["conf"]))
        return out

    def sync_assertions(self, rows, methods, content_id=None, modality=None) -> dict[str, int]:
        if any(m in HUMAN_METHODS for m in methods):
            raise ValueError("refusing to sync human assertions")
        marks = ",".join(["?"] * len(methods))
        where, params = ["o.workspace_id=?", f"a.method IN ({marks})"], [self.workspace_id, *methods]
        if content_id is not None:
            where.append("o.content_id=?"); params.append(content_id)
        if modality is not None:
            where.append("o.modality=?"); params.append(modality)
        existing = {(r["observation_id"], r["entity_id"], r["role"], r["method"]):
                    (r["id"], float(r["confidence"] or 0.0), int(r["needs_review"] or 0))
                    for r in self.conn.execute(
                        "SELECT a.id, a.observation_id, a.entity_id, a.role, a.method,"
                        " a.confidence, a.needs_review FROM assertion a"
                        " JOIN observation o ON o.id = a.observation_id WHERE " + " AND ".join(where),
                        tuple(params))}
        wanted: dict = {}
        for a in rows:
            key = (a.observation_id, a.entity_id, a.role, a.method)
            wanted.setdefault(key, a)          # the unique index folds repeats; first wins
        inserts = [a for k, a in wanted.items() if k not in existing]
        deletes = [existing[k][0] for k in existing if k not in wanted]
        updates = []
        for k, a in wanted.items():
            if k in existing:
                aid, conf, nr = existing[k]
                if abs(conf - float(a.confidence)) > 1e-9 or nr != int(a.needs_review):
                    updates.append((float(a.confidence), int(a.needs_review), a.produced_by_run_id, aid))
        kept = len(wanted) - len(inserts) - len(updates)
        if inserts or deletes or updates:
            with self.conn:
                cur = self.conn.cursor()
                if deletes:
                    cur.executemany("DELETE FROM assertion WHERE id=?", [(i,) for i in deletes])
                if updates:
                    cur.executemany("UPDATE assertion SET confidence=?, needs_review=?,"
                                    " produced_by_run_id=? WHERE id=?", updates)
                if inserts:
                    cur.executemany("""
                        INSERT INTO assertion(observation_id,entity_id,role,method,
                            confidence,needs_review,produced_by_run_id)
                        VALUES(?,?,?,?,?,?,?) ON CONFLICT DO NOTHING""",
                        [(a.observation_id, a.entity_id, a.role, a.method, a.confidence,
                          int(a.needs_review), a.produced_by_run_id) for a in inserts])
                self._touch_frequency()
        return {"inserted": len(inserts), "updated": len(updates), "deleted": len(deletes), "kept": kept}

    def clear_assertions(self, method: str, content_id: int | None = None,
                         modality: str | None = None) -> int:
        """Remove machine assertions of one method, so a re-run replaces instead of
        accumulating. Observations outlive the stages that annotate them, so nothing
        cascades this for a stage annotating rows it does not own.

        Refuses method='human': no automated stage may delete what a person asserted."""
        if method == "human":
            raise ValueError("refusing to clear human assertions")
        obs = ["observation_id IN (SELECT id FROM observation WHERE workspace_id=?"]
        params: list = [method, self.workspace_id]
        if content_id is not None:
            obs.append(" AND content_id=?")
            params.append(content_id)
        if modality is not None:
            obs.append(" AND modality=?")
            params.append(modality)
        obs.append(")")
        where = "".join(obs)
        # Segments are observations, so one branch covers a claim on a turn, a track
        # or a segment; `modality` narrows to one kind (`speech` for segment claims,
        # `voice` for turn claims).
        cur = self.conn.execute(
            f"DELETE FROM assertion WHERE method=? AND {where}", params)  # noqa: S608
        self.conn.commit()
        return cur.rowcount
        self._stale_entity_readings(content_id)

    def entity_spans(self, content_id: int, role: str = "speaker",
                     settled_only: bool = False):
        """(start_pos, end_pos, entity_id, confidence) for attributed segments:
        who was asserted to hold `role` over which stretch, whoever asserted it.
        `settled_only` is the public surface's gate; see the port."""
        gate = " AND a.needs_review=0" if settled_only else ""
        return [tuple(r) for r in self.conn.execute("""
            SELECT s.start_pos, s.end_pos, a.entity_id, a.confidence
            FROM assertion a JOIN observation s ON s.id=a.observation_id AND s.modality='speech'
            WHERE s.content_id=? AND a.role=? AND a.entity_id IS NOT NULL""" + gate
            + " ORDER BY s.start_pos", (content_id, role))]

    def crop_key_for(self, content_id: int, track: int) -> str | None:
        """The storage key recorded for one face track, or None. None is ordinary for
        anything processed before uploads, and the api falls back to disk: this tells
        "in the bucket" from "not", which a derived key cannot."""
        row = self.conn.execute(
            "SELECT json_extract(evidence, '$.crop_key') AS k FROM observation"
            " WHERE workspace_id=? AND content_id=? AND modality='face'"
            "   AND json_extract(evidence, '$.track')=? LIMIT 1",
            (self.workspace_id, content_id, int(track))).fetchone()
        return (row["k"] if row else None) or None

    def screen_presence(self, content_id: int) -> dict[str, Any]:
        """Named faces and their on-screen time for one content.

        Three states, not two: `analysed` separates "nobody recognised" from "no frame
        looked at", and `confirmed` separates a faceprint match from a
        `link_identities` proposal, which is evidence rather than fact.
        """
        looked = self.conn.execute(
            "SELECT 1 FROM observation WHERE content_id=? AND modality='face'"
            " AND workspace_id=? LIMIT 1", (content_id, self.workspace_id)).fetchone()
        rows = self.conn.execute("""
            SELECT e.name AS name,
                   COALESCE(SUM(o.end_pos - o.start_pos), 0) AS seconds,
                   MIN(a.flagged) AS flagged
            FROM (SELECT observation_id, entity_id,
                         MIN(needs_review) AS flagged
                    FROM assertion
                   WHERE observation_id IN (SELECT id FROM observation
                                             WHERE content_id=PH AND modality='face'
                                               AND workspace_id=PH)
                   GROUP BY observation_id, entity_id) a
            JOIN observation o ON o.id = a.observation_id
            JOIN entity e ON e.id = a.entity_id
            WHERE o.content_id=PH AND o.modality='face' AND o.workspace_id=PH
            GROUP BY e.id, e.name
            ORDER BY seconds DESC""".replace("PH", "?"),
            (content_id, self.workspace_id, content_id, self.workspace_id))
        return {"analysed": looked is not None,
                "people": [{"name": r["name"], "seconds": float(r["seconds"]),
                            "confirmed": not r["flagged"]} for r in rows]}

    def clear_segment_embeddings(self, content_id: int, modality: str,
                                 segment_ids: Iterable[int] | None = None,
                                 model: str | None = None) -> None:
        """Drop this content's segment-owned vectors for one modality.

        Scoped to `segment_ids` when only some are replaced, so `embed` keeps vectors
        that are still current. Unscoped, it is the repeatability guard against a
        second vector per segment after a model change.
        """
        # `model` scopes the delete to one encoder's space
        if segment_ids is None:
            self.conn.execute("""
                DELETE FROM embedding WHERE modality=? AND (? IS NULL OR model=?)
                AND observation_id IN
                (SELECT id FROM observation
                   WHERE content_id=? AND modality='speech')""", (modality, model, model, content_id))
        else:
            self.conn.executemany("""
                DELETE FROM embedding WHERE modality=? AND (? IS NULL OR model=?)
                AND observation_id=?
                AND observation_id IN (SELECT id FROM observation
                   WHERE content_id=? AND modality='speech')""",
                [(modality, model, model, int(sid), content_id) for sid in segment_ids])
        self.conn.commit()

    def prune_embeddings(self, modality: str, keep_model: str) -> int:
        """Retire every space but `keep_model`'s for one vector modality, across the
        workspace: the deliberate end of an encoder change."""
        with self.conn:
            cur = self.conn.execute("""
                DELETE FROM embedding WHERE modality=? AND model<>? AND observation_id IN
                (SELECT id FROM observation WHERE workspace_id=?)""",
                (modality, keep_model, self.workspace_id))
        return cur.rowcount or 0

    def segments_with_vectors(self, content_id: int, modality: str,
                              model: str) -> set[int]:
        """Ids of this content's segments that already carry a vector of this modality
        from this model: what `embed` may skip."""
        return {r["observation_id"] for r in self.conn.execute("""
            SELECT e.observation_id FROM embedding e
            JOIN observation s ON s.id = e.observation_id AND s.modality='speech'
            WHERE s.content_id=? AND e.modality=? AND e.model=?""",
            (content_id, modality, model))}

    def count_text_vectors(self) -> int:
        """Segment text vectors in this workspace: the size of the semantic index."""
        return self.conn.execute("""
            SELECT COUNT(*) FROM embedding e JOIN observation s ON s.id = e.observation_id AND s.modality='speech'
            WHERE e.modality='text' AND s.workspace_id=?""",
            (self.workspace_id,)).fetchone()[0]

    def clear_observation_embeddings(self, content_id: int, modality: str) -> None:
        """Drop this content's observation-owned vectors for one modality.

        Any stage that adds embeddings without first replacing the observations must
        call this, or a re-run stacks a second vector onto every row and multiplies
        every count read through the join.
        """
        self.conn.execute("""
            DELETE FROM embedding WHERE modality=? AND observation_id IN
            (SELECT id FROM observation WHERE content_id=? AND modality=?)""",
            (modality, content_id, modality))
        self.conn.commit()

    def set_local_labels(self, pairs) -> None:
        """pairs: (observation_id, local_label). A visual modality's groups need the
        embeddings, so the embedding stage writes them rather than detection."""
        self.conn.executemany(
            "UPDATE observation SET local_label=? WHERE id=?",
            [(label, oid) for oid, label in pairs])
        self.conn.commit()

    def _sampled_observations(self, modality, cluster_ids, per_cluster):
        """At most `per_cluster` members of each cluster. See the Postgres twin for
        why ids are picked before vectors are fetched, and why the order is a hash of
        the id rather than the id."""
        where = ["o.workspace_id=?", "o.cluster_id IS NOT NULL"]
        params: list = [self.workspace_id]
        if modality:
            where.append("o.modality=?")
            params.append(modality)
        if cluster_ids:
            ids = [int(x) for x in cluster_ids]
            where.append("o.cluster_id IN (" + ",".join(["?"] * len(ids)) + ")")
            params.extend(ids)
        params.append(int(per_cluster))
        q = f"""
            WITH picked AS (
              SELECT o.id AS oid,
                     ROW_NUMBER() OVER (PARTITION BY o.cluster_id
                       ORDER BY (o.id * 2654435761) % 2147483647) AS rn
                FROM observation o
               WHERE {' AND '.join(where)})
            SELECT o.*, e.vec, e.dim
              FROM picked p
              JOIN observation o ON o.id = p.oid
              JOIN embedding e ON e.id = (
                    SELECT MAX(x.id) FROM embedding x WHERE x.observation_id=o.id)
             WHERE p.rn <= ?"""
        for r in self.conn.execute(q, tuple(params)):
            yield self._observation(r), _decode_vec(r["vec"], r["dim"])

    def observations_for(self, content_id: int, modality: str = "voice",
                         with_embedding: bool = True):
        """-> [(Observation, vec_bytes|None, human_entity_id|None)] by start_pos.

        The human label comes from the labelling ledger (method='human'); machine
        guesses are never read back, so a bad guess never becomes training data."""
        # ONE embedding per observation, the newest: a plain join multiplies the row
        # per vector and inflates every count downstream.
        vec_join = ("""
            LEFT JOIN embedding e ON e.id = (
                SELECT MAX(x.id) FROM embedding x
                 WHERE x.observation_id=o.id AND x.modality=?)"""
                    if with_embedding else "")
        vec_cols = ", e.vec, e.dim" if with_embedding else ", NULL AS vec, NULL AS dim"
        rows = self.conn.execute(f"""
            SELECT o.*{vec_cols},
                   (SELECT a.entity_id FROM assertion a
                     WHERE a.observation_id=o.id
                       AND a.method IN (?,?) LIMIT 1) AS human_id
            FROM observation o{vec_join}
            WHERE o.content_id=? AND o.modality=? AND o.workspace_id=?
            ORDER BY o.start_pos""",
            (*HUMAN_METHODS, *((modality,) if with_embedding else ()),
             content_id, modality, self.workspace_id))
        out = []
        for r in rows:
            # locator and evidence must be carried through: invisible for voice turns,
            # but they hold every face coordinate
            out.append((self._observation(r),
                        _decode_vec(r["vec"], r["dim"]), r["human_id"]))
        return out

    def labelled_vectors(self, modality: str = "voice"):
        """-> (entity_id, published_at, vec, extent, cluster_id) for human-labelled
        observations of this modality only.

        `cluster_id` lets `calibrate` hold out a whole CLUSTER: a face cluster spans
        contents, so a content-level split would train and test inside one cluster.
        Machine guesses are excluded: folding them back into the prints they came from
        compounds attribution errors."""
        return [(r["entity_id"], r["published_at"],
                 _decode_vec(r["vec"], r["dim"]), r["extent"], r["cluster_id"])
                for r in self.conn.execute("""
            SELECT a.entity_id, c.published_at, e.vec, e.dim, o.cluster_id,
                   (o.end_pos - o.start_pos) AS extent
            FROM assertion a
            JOIN observation o ON o.id = a.observation_id
            JOIN embedding e ON e.observation_id = o.id AND e.modality=?
            JOIN content c ON c.id = o.content_id
            WHERE a.method='human'
              AND o.workspace_id=?""",
            (modality, self.workspace_id))]

    def presence_spans(self, entity_id: int, modality: str = "face",
                       role: str = "present"):
        return [(r["content_id"], float(r["start_pos"]), float(r["end_pos"]))
                for r in self.conn.execute("""
            SELECT o.content_id, o.start_pos, o.end_pos
            FROM assertion a JOIN observation o ON o.id = a.observation_id
            WHERE a.entity_id=? AND o.modality=? AND a.role=?
              AND o.workspace_id=?
            ORDER BY o.content_id, o.start_pos""",
            (entity_id, modality, role, self.workspace_id))]

    def entity_spans_for(self, content_ids, role: str = "speaker",
                         settled_only: bool = False):
        gate = " AND a.needs_review=0" if settled_only else ""
        ids = sorted({int(i) for i in content_ids})
        out: dict[int, list] = {}
        for at in range(0, len(ids), 900):   # under SQLite's bound-parameter ceiling
            chunk = ids[at:at + 900]
            for r in self.conn.execute(f"""
                SELECT s.content_id, s.start_pos, s.end_pos, a.entity_id, a.confidence
                FROM assertion a JOIN observation s ON s.id=a.observation_id AND s.modality='speech'
                WHERE s.content_id IN ({','.join('?' * len(chunk))}) AND a.role=?
                  AND a.entity_id IS NOT NULL{gate}
                ORDER BY s.content_id, s.start_pos""", (*chunk, role)):
                out.setdefault(int(r[0]), []).append(tuple(r)[1:])
        return out

    def observed_entities(self, content_id: int, modality: str = "face",
                          role: str = "present"):
        """(start_pos, end_pos, name) for entities OBSERVED in a modality. Separate
        from `entity_spans` because the JOIN differs: speech is asserted on segments,
        everything seen on an observation."""
        return [(r[0], r[1], r[2]) for r in self.conn.execute("""
            SELECT o.start_pos, o.end_pos, e.name
            FROM assertion a
            JOIN observation o ON o.id = a.observation_id
            JOIN entity e ON e.id = a.entity_id
            WHERE o.content_id=? AND o.modality=? AND a.role=?
              AND e.name IS NOT NULL
            ORDER BY o.start_pos""", (content_id, modality, role))]

    def entity_names(self) -> dict:
        return {r["id"]: r["name"] for r in self.conn.execute(
            "SELECT id,name FROM entity WHERE workspace_id=?", (self.workspace_id,))}

    def modality_extent(self, modality: str) -> float:
        """Total observed seconds in one modality: the ceiling any per-entity sum must
        fit under. Only the conformance suite uses it, to catch double counting."""
        row = self.conn.execute(
            "SELECT COALESCE(SUM(end_pos - start_pos), 0) AS total FROM observation"
            " WHERE modality=PH AND workspace_id=PH".replace("PH", "?"),
            (modality, self.workspace_id)).fetchone()
        return float(row["total"])

    def human_turns(self, entity_id: int, modality: str = "voice", content_ids=None) -> list[dict[str, Any]]:
        scope, args = "", [entity_id, modality, self.workspace_id]
        if content_ids is not None:
            ids = [int(c) for c in content_ids]
            if not ids:
                return []
            scope = f" AND o.content_id IN ({', '.join(['?'] * len(ids))})"
            args += ids
        return [dict(r) for r in self.conn.execute(f"""
            SELECT a.id AS assertion_id, o.id AS observation_id, o.content_id, o.start_pos, o.end_pos,
                   a.produced_by_run_id AS run_id
              FROM assertion a JOIN observation o ON o.id = a.observation_id
             WHERE a.entity_id=? AND a.method IN ('human', 'human_atypical')
               AND o.modality=? AND o.workspace_id=?{scope}
             ORDER BY o.content_id, o.start_pos, o.id""", args)]

    def entity_human_contents(self, modality: str = "voice") -> dict[int, int]:
        return {int(r["entity_id"]): int(r["n"]) for r in self.conn.execute("""
            SELECT a.entity_id, COUNT(DISTINCT o.content_id) AS n
              FROM assertion a JOIN observation o ON o.id = a.observation_id
             WHERE a.method IN ('human', 'human_atypical') AND o.modality=? AND o.workspace_id=?
             GROUP BY a.entity_id""", (modality, self.workspace_id))}

    def entity_gallery_stats(self, modality: str = "voice") -> list[dict[str, Any]]:
        """Per entity, the numbers gallery membership is decided from (the rule is
        `gallery.qualifies`).

        The assertion side is DEDUPED before the join: a cluster proposed and then
        confirmed carries two assertions per observation, which would double every
        extent. One grouped pass; a correlated EXISTS is correct but unusably slow."""
        return [dict(r) for r in self.conn.execute("""
            SELECT e.id AS entity_id, e.type AS type, e.gallery_override,
                   COALESCE(s.appearances, 0) AS appearances,
                   COALESCE(s.extent, 0) AS extent
            FROM entity e
            LEFT JOIN (
                SELECT a.entity_id AS entity_id,
                       COUNT(DISTINCT o.content_id) AS appearances,
                       SUM(o.end_pos - o.start_pos) AS extent
                FROM (SELECT DISTINCT observation_id, entity_id FROM assertion
                       WHERE observation_id IS NOT NULL) a
                JOIN observation o ON o.id = a.observation_id
                WHERE o.modality=PH AND o.workspace_id=PH
                GROUP BY a.entity_id
            ) s ON s.entity_id = e.id
            WHERE e.workspace_id=PH""".replace("PH", "?"),
            (modality, self.workspace_id, self.workspace_id))]

    def entity_vectors(self, modality: str = "voice"
                       ) -> list[tuple[int, "np.ndarray"]]:
        """(entity_id, print) per stored print, ordered for reproducibility. An entity
        with four eras yields four rows under one id."""
        return [(r["entity_id"], _decode_vec(r["vec"], r["dim"]))
                for r in self.conn.execute("""
            SELECT em.entity_id, em.vec, em.dim FROM embedding em
            JOIN entity e ON e.id=em.entity_id AND e.workspace_id=?
            WHERE em.modality=? AND em.entity_id IS NOT NULL
            ORDER BY em.entity_id, em.id""", (self.workspace_id, modality))]

    def cluster_stats(self, min_extent_s: float = 60.0, modality: str = "voice"):
        """Ranked unlabelled clusters: (cluster_id, extent_s, n_content, n_obs),
        ordered by extent x content spread.

        MODALITY-SCOPED: cluster ids collide across modalities (face cluster 5 and
        voice cluster 5 are different people).
        """
        return [tuple(r) for r in self.conn.execute("""
            SELECT o.cluster_id,
                   SUM(o.end_pos - o.start_pos) AS extent,
                   COUNT(DISTINCT o.content_id)  AS n_content,
                   COUNT(*)                      AS n_obs
            FROM observation o
            WHERE o.workspace_id=? AND o.modality=? AND o.cluster_id IS NOT NULL
              AND NOT EXISTS (SELECT 1 FROM assertion a
                              WHERE a.observation_id=o.id
                                AND a.method IN (?,?))
            GROUP BY o.cluster_id
            HAVING extent >= ?
            ORDER BY extent * n_content DESC""",
            (self.workspace_id, modality, *HUMAN_METHODS, min_extent_s))]

    def cluster_settled(self, modality: str = "voice",
                        only=None) -> dict[int, dict]:
        """Per cluster: {total_s, settled_s, people, top_name, top_share}: how much
        already carries a settled name, and WHO that name mostly is. What the review
        queue retires on.

        `top_share` is the impurity signal; a raw count of names is NOT (a big
        cluster collects many single-turn misattributions). `total_s` is the WHOLE
        extent, unlike `cluster_stats.extent`. Any settled method counts. `only`
        restricts to a set of cluster ids.
        """
        # Built by concatenation, not an f-string, like the other optionally-filtered
        # reads: the plan invariant substitutes `?` into an f-string hole, and no filler
        # makes `IS NOT NULL<hole>` parse.
        args = [self.workspace_id, modality]
        where = ""
        if only is not None:
            ids = sorted(only)
            if not ids:
                return {}
            where = " AND o.cluster_id IN (" + ",".join(['?'] * len(ids)) + ")"
            args += ids
        q = ("""
            SELECT o.cluster_id,
                   COALESCE(SUM(o.end_pos - o.start_pos), 0) AS total_s,
                   COALESCE(SUM(CASE WHEN n.oid IS NOT NULL
                                     THEN o.end_pos - o.start_pos
                                     ELSE 0 END), 0) AS settled_s
            FROM observation o
            LEFT JOIN (SELECT DISTINCT observation_id AS oid FROM assertion
                        WHERE needs_review=0 AND observation_id IS NOT NULL) n
              ON n.oid = o.id
            WHERE o.workspace_id=? AND o.modality=?
              AND o.cluster_id IS NOT NULL""" + where
             + " GROUP BY o.cluster_id")
        out = {r["cluster_id"]: {"total_s": float(r["total_s"]),
                                 "settled_s": float(r["settled_s"]),
                                 "people": 0, "top_name": None,
                                 "top_share": 0.0, "top_secs": 0.0,
                                 "spread_share": 0.0, "spread_people": 0}
               for r in self.conn.execute(q, tuple(args))}
        # Seconds per (cluster, entity), deduped per observation so a turn with two
        # settled names is not counted twice. Two shares from one pass: `top_share`
        # counts only SETTLED names (how much the machine agrees with itself);
        # `spread_share` counts EVERY claim, which separates a stranger from a genuine
        # mixture.
        pq = ("""
            SELECT o.cluster_id, e.name AS name,
                   SUM(CASE WHEN d.settled=1 THEN d.secs ELSE 0 END) AS secs,
                   SUM(d.secs) AS all_secs
            FROM (SELECT a.observation_id AS oid, a.entity_id,
                         MAX(o2.end_pos - o2.start_pos) AS secs,
                         MAX(CASE WHEN a.needs_review=0 THEN 1 ELSE 0 END) AS settled
                    FROM assertion a
                    JOIN observation o2 ON o2.id=a.observation_id
                   WHERE o2.workspace_id=? AND o2.modality=?
                   GROUP BY a.observation_id, a.entity_id) d
            JOIN observation o ON o.id=d.oid
            JOIN entity e ON e.id=d.entity_id
            WHERE o.cluster_id IS NOT NULL""" + where
              + " GROUP BY o.cluster_id, e.name")
        tally: dict = {}
        spread: dict = {}
        for r in self.conn.execute(pq, tuple(args)):
            if float(r["secs"]) > 0:
                tally.setdefault(r["cluster_id"], []).append(
                    (float(r["secs"]), r["name"]))
            spread.setdefault(r["cluster_id"], []).append(float(r["all_secs"]))
        for cid, names in tally.items():
            if cid not in out:
                continue
            # Largest first, then alphabetical: deterministic on a tie.
            names.sort(key=lambda sn: (-sn[0], sn[1]))
            # The denominator is the sum of PER-ENTITY seconds, not the cluster's extent:
            # a turn with two settled names counts for both. The right denominator for
            # "whose name dominates the naming".
            total = sum(s for s, _ in names)
            out[cid]["people"] = len(names)
            out[cid]["top_name"] = names[0][1]
            out[cid]["top_share"] = (names[0][0] / total) if total else 0.0
            # The dominant name's own seconds, so a caller can tell a fact about the
            # cluster from a fact about one turn.
            out[cid]["top_secs"] = names[0][0]
        for cid, secs in spread.items():
            if cid in out and secs:
                whole = sum(secs)
                out[cid]["spread_share"] = (max(secs) / whole) if whole else 0.0
                out[cid]["spread_people"] = len(secs)
        return out

    def content_clusters(self, content_id: int,
                         modality: str = "voice") -> list[dict]:
        """Every cluster present in ONE content, ranked by its share of that content:
        the bottom-up half of review, which `cluster_stats`' corpus ranking is blind
        to (a guest's cluster sorts last there).

        Per row: `secs_here` and `share_here` against this content's total;
        `named_here` and `named_mostly`; and `corpus_secs` / `corpus_works` as the
        BLAST RADIUS, since a verdict can be scoped to this content or the whole
        cluster.
        """
        # `EXISTS` per observation, where `cluster_settled` joins to a deduped set:
        # opposite formulations for opposite row counts. Scoped question, scoped plan.
        rows = self.conn.execute("""
            SELECT o.cluster_id,
                   SUM(o.end_pos - o.start_pos) AS secs_here,
                   COUNT(*) AS turns_here,
                   COALESCE(SUM(CASE WHEN EXISTS (SELECT 1 FROM assertion a
                                     WHERE a.observation_id=o.id
                                       AND a.needs_review=0)
                                     THEN o.end_pos - o.start_pos
                                     ELSE 0 END), 0) AS named_here
            FROM observation o
            WHERE o.content_id=? AND o.workspace_id=? AND o.modality=?
              AND o.cluster_id IS NOT NULL
            GROUP BY o.cluster_id
            ORDER BY SUM(o.end_pos - o.start_pos) DESC""",
            (content_id, self.workspace_id, modality)).fetchall()
        if not rows:
            return []
        # The dominant name IN THIS CONTENT, which can differ from the corpus one.
        mine: dict = {}
        for r in self.conn.execute("""
            SELECT o.cluster_id, e.name AS name, SUM(d.secs) AS secs
            FROM (SELECT DISTINCT a.observation_id AS oid, a.entity_id,
                         o2.end_pos - o2.start_pos AS secs
                    FROM assertion a
                    JOIN observation o2 ON o2.id=a.observation_id
                   WHERE a.needs_review=0 AND o2.content_id=?
                     AND o2.modality=?) d
            JOIN observation o ON o.id=d.oid
            JOIN entity e ON e.id=d.entity_id
            WHERE o.cluster_id IS NOT NULL
            GROUP BY o.cluster_id, e.name""",
                (content_id, modality)):
            mine.setdefault(r["cluster_id"], []).append(
                (float(r["secs"]), r["name"]))
        # Blast radius, asked once for the clusters present here.
        ids = [r["cluster_id"] for r in rows]
        holes = ",".join(['?'] * len(ids))
        reach = {r["cluster_id"]: (float(r["corpus_secs"]), r["corpus_works"])
                 for r in self.conn.execute(
            "SELECT cluster_id, SUM(end_pos - start_pos) AS corpus_secs,"
            " COUNT(DISTINCT content_id) AS corpus_works"
            " FROM observation WHERE workspace_id=? AND modality=?"
            f" AND cluster_id IN ({holes}) GROUP BY cluster_id",
            (self.workspace_id, modality, *ids))}
        spoken = sum(float(r["secs_here"]) for r in rows)
        out = []
        for r in rows:
            cid = r["cluster_id"]
            names = sorted(mine.get(cid, []), key=lambda sn: (-sn[0], sn[1]))
            named_total = sum(s for s, _ in names)
            secs_here = float(r["secs_here"])
            corpus_secs, corpus_works = reach.get(cid, (secs_here, 1))
            out.append({
                "cluster_id": cid,
                "secs_here": secs_here,
                # The dominant name's own SECONDS: when almost nothing is named, `top_share`
                # can be 1.0 off one turn and mean nothing.
                "top_secs": names[0][0] if names else 0.0,
                "share_here": (secs_here / spoken) if spoken else 0.0,
                "turns_here": r["turns_here"],
                "named_here": float(r["named_here"]),
                "named_mostly": names[0][1] if names else None,
                "top_share": (names[0][0] / named_total) if named_total else 0.0,
                "people": len(names),
                "corpus_secs": corpus_secs,
                "corpus_works": corpus_works,
            })
        return out

    def cluster_samples(self, cluster_id: int, n: int = 3,
                        modality: str = "voice",
                        content_id: int | None = None):
        """Longest observations from DIFFERENT content, for identification.

        `words` makes this the voice equivalent of a face crop. A segment counts for a
        turn when its MIDPOINT falls inside it, not on any overlap, which would lend a
        short interjection its neighbour's sentence. The text is fetched for the
        PICKED rows only. `content_id` narrows to ONE content and drops the
        one-per-content dedup.
        """
        # Built by concatenation because the shape changes with the scope.
        args = [cluster_id, self.workspace_id, modality]
        base = ("SELECT c.external_id AS external_id, c.title AS title,"
                " o.content_id AS cid, o.local_label AS lab, o.start_pos AS start_pos,"
                " o.end_pos AS end_pos, o.end_pos - o.start_pos AS dur"
                " FROM observation o JOIN content c ON c.id=o.content_id"
                " WHERE o.cluster_id=? AND o.workspace_id=? AND o.modality=?")
        if content_id is None:
            # bare columns beside an aggregate: SQLite takes them from the row the MAX
            # came from (the longest turn), and `lab` must come from THAT row
            pick = (base + " GROUP BY o.content_id"
                           " ORDER BY MAX(o.end_pos - o.start_pos) DESC LIMIT ?")
        else:
            pick = base + " AND o.content_id=? ORDER BY dur DESC LIMIT ?"
            args.append(content_id)
        # A wider shortlist, then the ones carrying words first; both backends call
        # the same `rank_samples`.
        args.append(n * SHORTLIST)
        rows = [{"external_id": r["external_id"], "title": r["title"],
                 "content_id": r["cid"], "local_label": r["lab"],
                 "start_pos": r["start_pos"], "duration": r["dur"],
                 "words": r["words"] or ""}
                for r in self.conn.execute(
            "WITH picked AS (" + pick + ")" + """
            SELECT external_id, title, cid, lab, start_pos, dur,
                   (SELECT string_agg(s.text, ' ' ORDER BY s.start_pos)
                      FROM observation s
                     WHERE s.modality='speech'
                       AND s.content_id=picked.cid
                       AND (s.start_pos + s.end_pos) / 2 >= picked.start_pos
                       AND (s.start_pos + s.end_pos) / 2 < picked.end_pos)
                   AS words
            FROM picked ORDER BY dur DESC""", tuple(args))]
        return rank_samples(rows, n)

    def dismiss_cluster(self, cluster_id: int, modality: str = "voice",
                        note: str | None = None) -> None:
        """Record that a human looked and could not name this cluster.

        A verdict, NOT a label: it creates no entity and feeds no print. Idempotent."""
        self.set_cluster_verdict(cluster_id, modality, "unnameable", note)

    def undismiss_cluster(self, cluster_id: int, modality: str = "voice") -> int:
        with self.conn:
            self.conn.execute(
                "DELETE FROM cluster_verdict_member WHERE workspace_id=? AND modality=?"
                " AND (content_id, local_label) IN (SELECT content_id, local_label FROM observation"
                "  WHERE workspace_id=? AND modality=? AND cluster_id=?)",
                (self.workspace_id, modality, self.workspace_id, modality, cluster_id))
            cur = self.conn.execute(
                "DELETE FROM cluster_verdict WHERE workspace_id=? AND modality=?"
                " AND cluster_id=?", (self.workspace_id, modality, cluster_id))
        return cur.rowcount

    def dismissed_clusters(self, modality: str = "voice") -> set:
        # `suppressed` is a dismissal nobody may undo from the queue; `split` says
        # the cluster is two people. Kept separate from `unnameable` because only one
        # of them deserves a second look when the clustering changes.
        return {r["cluster_id"] for r in self.conn.execute(
            "SELECT cluster_id FROM cluster_verdict WHERE workspace_id=?"
            " AND modality=? AND verdict IN ('unnameable','suppressed','split')",
            (self.workspace_id, modality))}

    def suppressed_names(self) -> set:
        return {str(r["name"]).lower() for r in self.conn.execute(
            "SELECT name FROM entity_suppression WHERE workspace_id=?", (self.workspace_id,))}

    def purge_entity(self, entity_id: int, note: str | None = None) -> dict:
        row = self.conn.execute("SELECT name FROM entity WHERE id=? AND workspace_id=?",
                                (entity_id, self.workspace_id)).fetchone()
        if not row:
            raise LookupError(f"no entity {entity_id} in this workspace")
        name = str(row["name"])
        clusters = {"voice": [], "face": []}
        for r in self.conn.execute("""
            SELECT DISTINCT o.modality, o.cluster_id FROM assertion a
            JOIN observation o ON o.id=a.observation_id
            WHERE a.entity_id=? AND o.cluster_id IS NOT NULL AND o.modality IN ('voice','face')""",
            (entity_id,)):
            clusters[r["modality"]].append(r["cluster_id"])
        face_ids = sorted(set(clusters["face"])) or [-1]
        crop_keys = [r[0] for r in self.conn.execute(
            "SELECT DISTINCT json_extract(evidence,'$.crop_key') FROM observation"
            f" WHERE workspace_id=? AND modality='face' AND cluster_id IN ({','.join('?' * len(face_ids))})"
            " AND json_extract(evidence,'$.crop_key') IS NOT NULL", (self.workspace_id, *face_ids))]
        counts = {
            "assertion": self.conn.execute(
                "SELECT COUNT(*) FROM assertion WHERE entity_id=?", (entity_id,)).fetchone()[0],
            "embedding": self.conn.execute(
                "SELECT COUNT(*) FROM embedding WHERE entity_id=?", (entity_id,)).fetchone()[0]}
        for modality, ids in clusters.items():
            for cid in sorted(set(ids)):
                self.set_cluster_verdict(cid, modality, "suppressed", f"purged: {name}")
        with self.conn:
            self.conn.execute(
                "INSERT INTO entity_suppression(workspace_id,name,note,decided_at) VALUES(?,?,?, datetime('now'))"
                " ON CONFLICT(workspace_id,name) DO UPDATE SET note=excluded.note, decided_at=excluded.decided_at",
                (self.workspace_id, name, note))
            self.conn.execute("DELETE FROM entity WHERE id=? AND workspace_id=?", (entity_id, self.workspace_id))
            self._touch_frequency()
        return {"entity_id": entity_id, "name": name, "clusters": {k: sorted(set(v)) for k, v in clusters.items()},
                "assertions": counts["assertion"], "prints": counts["embedding"], "crop_keys": crop_keys}

    def settle_cluster_claims(self, cluster_id: int, entity_id: int,
                              modality: str = "voice",
                              methods: tuple[str, ...] = ("voiceprint", "faceprint")) -> int:
        marks = ",".join(["?"] * len(methods))
        cur = self.conn.execute(f"""
            UPDATE assertion SET needs_review=0
            WHERE needs_review=1 AND entity_id=? AND method IN ({marks})
              AND observation_id IN (SELECT id FROM observation
                                     WHERE cluster_id=? AND modality=? AND workspace_id=?)""",
            (entity_id, *methods, cluster_id, modality, self.workspace_id))
        n = cur.rowcount
        self.conn.commit()
        if n:
            self._touch_frequency()
        return n

    def replace_cluster_votes(self, modality: str, rows: list[dict],
                              computed_at: str,
                              generation_run_id: int | None = None) -> int:
        with self.conn:
            self.conn.execute("DELETE FROM cluster_vote WHERE workspace_id=? AND modality=?",
                              (self.workspace_id, modality))
            self.conn.executemany("""
                INSERT INTO cluster_vote(workspace_id, modality, cluster_id, extent_s,
                        n_content, n_obs, total_s, settled_s, people, top_name, top_share,
                        top_secs, spread_share, vote_name, vote_score, vote_share, rivals,
                        proposal_name, proposal_conf, computed_at, generation_run_id)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    [(self.workspace_id, modality, r["cluster_id"], r.get("extent_s"),
                      int(r.get("n_content") or 0), int(r.get("n_obs") or 0),
                      float(r.get("total_s") or 0), float(r.get("settled_s") or 0),
                      int(r.get("people") or 0), r.get("top_name"),
                      float(r.get("top_share") or 0), float(r.get("top_secs") or 0),
                      float(r.get("spread_share") or 0),
                      r.get("vote_name"), r.get("vote_score"), r.get("vote_share"),
                      json.dumps(r.get("rivals") or []), r.get("proposal_name"),
                      r.get("proposal_conf"), computed_at, generation_run_id) for r in rows])
        return len(rows)

    def cluster_votes(self, modality: str = "voice") -> list[dict]:
        out = []
        for r in self.conn.execute(
                "SELECT * FROM cluster_vote WHERE workspace_id=? AND modality=? ORDER BY cluster_id",
                (self.workspace_id, modality)):
            d = dict(r)
            d["rivals"] = json.loads(d["rivals"]) if d.get("rivals") else []
            out.append(d)
        return out

    def cluster_votes_at(self, modality: str = "voice") -> str | None:
        r = self.conn.execute(
            "SELECT MAX(computed_at) AS at FROM cluster_vote WHERE workspace_id=? AND modality=?",
            (self.workspace_id, modality)).fetchone()
        return r["at"] if r and r["at"] else None

    def cluster_votes_generation(self, modality: str = "voice") -> int | None:
        r = self.conn.execute(
            "SELECT MAX(generation_run_id) AS g FROM cluster_vote"
            " WHERE workspace_id=? AND modality=?",
            (self.workspace_id, modality)).fetchone()
        return int(r["g"]) if r and r["g"] is not None else None

    def clustering_state(self, modality: str = "voice") -> dict:
        stage = "cluster" if modality == "voice" else "cluster_faces"
        done = self.conn.execute(
            "SELECT id, finished_at FROM run WHERE workspace_id=? AND stage=?"
            " AND status='done' ORDER BY id DESC LIMIT 1",
            (self.workspace_id, stage)).fetchone()
        live = self.conn.execute(
            "SELECT started_at FROM run WHERE workspace_id=? AND stage=?"
            " AND status='running' ORDER BY id DESC LIMIT 1",
            (self.workspace_id, stage)).fetchone()
        return {"generation": ({"run_id": int(done["id"]), "finished_at": done["finished_at"]}
                               if done else None),
                "running_since": live["started_at"] if live else None}

    def clusters_with_flagged_claims(self, modality: str = "voice",
                                     methods: tuple[str, ...] = ("voiceprint", "faceprint")) -> set[int]:
        marks = ",".join(["?"] * len(methods))
        return {r["cluster_id"] for r in self.conn.execute(f"""
            SELECT DISTINCT o.cluster_id FROM assertion a
            JOIN observation o ON o.id = a.observation_id
            WHERE a.needs_review=1 AND a.method IN ({marks})
              AND o.workspace_id=? AND o.modality=? AND o.cluster_id IS NOT NULL""",
            (*methods, self.workspace_id, modality))}

    def set_cluster_verdict(self, cluster_id: int, modality: str, verdict: str,
                            note: str | None = None) -> None:
        # the row the queue reads, AND the groups it was really about
        with self.conn:
            self.conn.execute(
                "INSERT INTO cluster_verdict(workspace_id,modality,cluster_id,verdict,"
                "note,decided_at) VALUES(?,?,?,?,?, datetime('now'))"
                " ON CONFLICT(workspace_id,modality,cluster_id) "
                "DO UPDATE SET verdict=excluded.verdict, note=excluded.note,"
                " decided_at=excluded.decided_at",
                (self.workspace_id, modality, cluster_id, verdict, note))
            self.conn.execute(
                "INSERT INTO cluster_verdict_member(workspace_id,modality,content_id,local_label,"
                "verdict,note,decided_at)"
                " SELECT DISTINCT ?, ?, content_id, local_label, ?, ?, datetime('now')"
                " FROM observation WHERE workspace_id=? AND modality=? AND cluster_id=?"
                " AND local_label IS NOT NULL"
                " ON CONFLICT(workspace_id,modality,content_id,local_label)"
                " DO UPDATE SET verdict=excluded.verdict, note=excluded.note,"
                " decided_at=excluded.decided_at",
                (self.workspace_id, modality, verdict, note, self.workspace_id, modality, cluster_id))

    def _recarry_verdicts(self, modality: str) -> None:
        """After a re-cluster, re-derive cluster_verdict from the groups each verdict
        was written against: a new cluster inherits a verdict when MORE THAN HALF of
        its (content, local_label) groups carry one."""
        self.conn.execute(
            "DELETE FROM cluster_verdict WHERE workspace_id=? AND modality=?",
            (self.workspace_id, modality))
        groups = {r[0]: r[1] for r in self.conn.execute(
            "SELECT cluster_id, COUNT(*) FROM (SELECT DISTINCT cluster_id, content_id, local_label"
            " FROM observation WHERE workspace_id=? AND modality=? AND cluster_id IS NOT NULL)"
            " GROUP BY cluster_id", (self.workspace_id, modality))}
        votes: dict[int, dict[str, list]] = {}
        for cid, verdict, note, decided in self.conn.execute(
                "SELECT o.cluster_id, m.verdict, m.note, m.decided_at"
                " FROM (SELECT DISTINCT cluster_id, content_id, local_label FROM observation"
                "        WHERE workspace_id=? AND modality=? AND cluster_id IS NOT NULL) o"
                " JOIN cluster_verdict_member m ON m.workspace_id=? AND m.modality=?"
                "  AND m.content_id=o.content_id AND m.local_label=o.local_label",
                (self.workspace_id, modality, self.workspace_id, modality)):
            votes.setdefault(cid, {}).setdefault(verdict, []).append((decided, note))
        for cid, by_verdict in votes.items():
            verdict, rows = max(by_verdict.items(), key=lambda kv: len(kv[1]))
            if len(rows) * 2 > groups.get(cid, 0):
                decided, note = max(rows)
                self.conn.execute(
                    "INSERT INTO cluster_verdict(workspace_id,modality,cluster_id,verdict,note,decided_at)"
                    " VALUES(?,?,?,?,?,?)", (self.workspace_id, modality, cid, verdict, note, decided))

    def cluster_verdicts(self, modality: str, verdict: str) -> dict:
        return {r["cluster_id"]: r["note"] for r in self.conn.execute(
            "SELECT cluster_id, note FROM cluster_verdict WHERE workspace_id=?"
            " AND modality=? AND verdict=?", (self.workspace_id, modality, verdict))}

    def label_cluster(self, cluster_id: int, entity_id: int, run_id: int,
                      modality: str = "voice",
                      method: str = HUMAN,
                      content_id: int | None = None,
                      only_unnamed: bool = False,
                      exclude_groups=None, exclude_observations=None) -> int:
        """Attach a human assertion to every observation in the cluster.

        Modality-scoped: ids collide across modalities. `content_id` scopes the
        verdict to ONE content, for an operator who judged an episode rather than the
        whole cluster; prints still carry the name elsewhere through `build_prints`
        and `attribute`."""
        # Refused BEFORE the transaction: an unknown method is a label the review
        # queue cannot see as settled.
        if method not in HUMAN_METHODS:
            raise ValueError(f"not a human label method: {method!r}. "
                             f"known: {', '.join(HUMAN_METHODS)}")
        if self.conn.execute(
                "SELECT 1 FROM cluster_verdict WHERE workspace_id=? AND modality=?"
                " AND cluster_id=? AND verdict='suppressed'",
                (self.workspace_id, modality, cluster_id)).fetchone():
            raise ValueError(f"{modality} cluster {cluster_id} is suppressed and cannot be named (#612)")
        role = "speaker" if modality == "voice" else "present"
        scope, args = "", [cluster_id, self.workspace_id, modality]
        if content_id is not None:
            scope, args = " AND content_id=?", args + [content_id]
        for ex_c, ex_l in (exclude_groups or []):
            # leave one (content, diarizer label) group out of the verdict: a cluster
            # can be one person with one group that is not them
            scope += " AND NOT (content_id=? AND local_label=?)"
            args = args + [int(ex_c), ex_l]
        if only_unnamed:
            # "name the rest": an observation already carrying a human name for the
            # role is another verdict's and is left alone
            scope += (" AND NOT EXISTS (SELECT 1 FROM assertion h"
                      " WHERE h.observation_id=observation.id AND h.role=?"
                      f" AND h.method IN ({_HUMAN_IN}))")
            args = args + [role]
        with self.conn:
            obs = [r["id"] for r in self.conn.execute(
                "SELECT id FROM observation WHERE cluster_id=? AND workspace_id=? "
                "AND modality=?" + scope, tuple(args))]
            if exclude_observations:
                skip = {int(o) for o in exclude_observations}
                obs = [o for o in obs if o not in skip]
            self.conn.executemany(
                "INSERT INTO assertion(observation_id,entity_id,role,method,confidence,"
                "produced_by_run_id) VALUES(?,?,?,?,1.0,?) ON CONFLICT DO NOTHING",
                [(oid, entity_id, role, method, run_id) for oid in obs])
            self._touch_frequency()
        return len(obs)

    def unlabel_cluster(self, cluster_id: int, modality: str = "voice",
                        content_id: int | None = None,
                        entity_ids: Iterable[int] | None = None) -> int:
        """Remove the human labels from a cluster. -> rows deleted.

        `content_id` undoes only ONE content's verdict, never a corpus-wide one;
        `entity_ids` removes only those people's names (what a REPLACE takes away)."""
        scope, args = "", [*HUMAN_METHODS, cluster_id, self.workspace_id,
                           modality]
        if content_id is not None:
            scope, args = " AND content_id=?", args + [content_id]
        who = ""
        if entity_ids is not None:
            ids = [int(e) for e in entity_ids]
            if not ids:
                return 0
            who = f" AND entity_id IN ({','.join('?' * len(ids))})"
            args = args + ids
        cur = self.conn.execute(
            "DELETE FROM assertion"
            " WHERE method IN (?,?) AND observation_id IN"
            " (SELECT id FROM observation WHERE cluster_id=? AND workspace_id=?"
            " AND modality=?" + scope + ")" + who, tuple(args))
        self.conn.commit()
        return cur.rowcount

    def entity_face_clusters(self, entity_id: int, modality: str = "face") -> list:
        """See the port."""
        rows = self.conn.execute("""
            SELECT o.cluster_id AS cluster_id, a.method AS method,
                   COUNT(*) AS observations,
                   COUNT(DISTINCT o.content_id) AS works,
                   MIN(SUBSTR(c.published_at, 1, 10)) AS first_at,
                   MAX(SUBSTR(c.published_at, 1, 10)) AS last_at,
                   MIN(a.confidence) AS lo, MAX(a.confidence) AS hi
            FROM assertion a
            JOIN observation o ON o.id = a.observation_id
            JOIN content c ON c.id = o.content_id
            WHERE a.entity_id = ? AND o.workspace_id = ?
              AND o.modality = ? AND o.cluster_id IS NOT NULL
              -- SETTLED ONLY. A `cross_modal` proposal is the machine saying
              -- "a voice near theirs was heard while this face was on screen,
              -- someone should check" -- it is not a claim about them and it
              -- never reaches a reader. A regular carried 779,510 of them
              -- across 307 clusters against 65,099 human claims, so including
              -- them buried the answer under twelve times its own weight in
              -- questions, and put strangers on their own page (#1058, #1115).
              AND a.needs_review = 0
            GROUP BY o.cluster_id, a.method""",
                                 (entity_id, self.workspace_id, modality))
        return rollup_mod.fold_entity_clusters(rows)

    def clusters_with_rival_human_names(self, modality: str = "voice") -> set:
        """See the port, and the Postgres twin."""
        return {r["cluster_id"] for r in self.conn.execute(f"""
            SELECT o.cluster_id FROM assertion a
            JOIN observation o ON o.id = a.observation_id
            WHERE a.method IN ({_HUMAN_IN}) AND a.entity_id IS NOT NULL
              AND o.workspace_id=? AND o.modality=? AND o.cluster_id IS NOT NULL
            GROUP BY o.cluster_id
            HAVING COUNT(DISTINCT a.entity_id) > 1""",
            (self.workspace_id, modality))}

    def human_names_on_cluster(self, cluster_id: int, modality: str = "voice",
                               content_id: int | None = None,
                               exclude_groups: "list | None" = None) -> list[dict]:
        role = "speaker" if modality == "voice" else "present"
        scope, args = "", [self.workspace_id, modality, cluster_id, role]
        if content_id is not None:
            scope, args = " AND o.content_id=?", args + [content_id]
        # the groups the verdict will leave out are not its scope, so a name living
        # only there is not a conflict
        for cid_, lab in (exclude_groups or ()):
            scope += " AND NOT (o.content_id=? AND o.local_label=?)"
            args += [int(cid_), str(lab)]
        return [{"entity_id": int(r["entity_id"]), "name": r["name"],
                 "observations": int(r["observations"]),
                 "seconds": round(float(r["seconds"] or 0.0), 1)}
                for r in self.conn.execute(f"""
            SELECT x.entity_id, e.name, COUNT(*) AS observations, SUM(x.secs) AS seconds
            FROM (SELECT DISTINCT o.id, o.end_pos - o.start_pos AS secs, a.entity_id
                    FROM observation o JOIN assertion a ON a.observation_id = o.id
                   WHERE o.workspace_id=? AND o.modality=? AND o.cluster_id=?
                     AND a.role=? AND a.method IN ({_HUMAN_IN}){scope}) x
            JOIN entity e ON e.id = x.entity_id
            GROUP BY x.entity_id, e.name
            ORDER BY seconds DESC, x.entity_id""", tuple(args))]

    _VERDICT_SELECT = (
        "SELECT v.run_id, v.modality, v.cluster_id, v.generation_run_id, v.entity_id,"
        " e.name AS name, v.learn, v.content_id, c.external_id, c.title,"
        " v.observations, v.written, v.resolution, v.met, v.created_at, v.undone_at"
        " FROM verdict v LEFT JOIN entity e ON e.id = v.entity_id"
        " LEFT JOIN content c ON c.id = v.content_id")

    @staticmethod
    def _verdict_row(r) -> dict:
        d = dict(r)
        d["learn"] = bool(d["learn"])
        d["met"] = json.loads(d["met"]) if d.get("met") else []
        return d

    def record_verdict(self, run_id: int, modality: str, cluster_id: int,
                       entity_id: int, generation_run_id: int | None = None,
                       learn: bool = True, content_id: int | None = None,
                       observations: int = 0, resolution: str | None = None,
                       met: list[dict] | None = None) -> dict:
        written = self.conn.execute(
            # the methods as LITERALS, not `_HUMAN_IN`: idx_assertion_human_run is
            # partial on exactly this predicate, and a bound list cannot prove it matches
            "SELECT COUNT(*) AS n FROM assertion"
            " WHERE produced_by_run_id=? AND method IN ('human', 'human_atypical')",
            (run_id,)).fetchone()["n"]
        with self.conn:
            self.conn.execute(
                "INSERT INTO verdict(run_id, workspace_id, modality, cluster_id, generation_run_id,"
                " entity_id, learn, content_id, observations, written, resolution, met, created_at)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,datetime('now'))",
                (run_id, self.workspace_id, modality, cluster_id, generation_run_id, entity_id,
                 1 if learn else 0, content_id, int(observations), int(written), resolution,
                 json.dumps(list(met or []))))
        return self.verdict(run_id)

    def verdicts(self, modality: str | None = None, limit: int = 50) -> list[dict]:
        return [self._verdict_row(r) for r in self.conn.execute(
            self._VERDICT_SELECT
            + " WHERE v.workspace_id=? AND (? IS NULL OR v.modality=?)"
              " ORDER BY v.run_id DESC LIMIT ?",
            (self.workspace_id, modality, modality, int(limit)))]

    def verdict(self, run_id: int) -> dict | None:
        r = self.conn.execute(
            self._VERDICT_SELECT + " WHERE v.run_id=? AND v.workspace_id=?",
            (run_id, self.workspace_id)).fetchone()
        return self._verdict_row(r) if r else None

    def undo_verdict(self, run_id: int) -> int | None:
        if self.verdict(run_id) is None:
            return None
        with self.conn:
            cur = self.conn.execute(
                "DELETE FROM assertion"
                " WHERE produced_by_run_id=? AND method IN ('human', 'human_atypical')", (run_id,))
            self.conn.execute(
                "UPDATE verdict SET undone_at=datetime('now')"
                " WHERE run_id=? AND undone_at IS NULL", (run_id,))
        return cur.rowcount
