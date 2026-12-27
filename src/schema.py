"""Promythium core schema. Medium-agnostic: a collection groups related contents,
a content row is one content, a segment is a located textual unit inside it, an
observation is raw evidence that something was detected, an assertion is the
resolved claim tying evidence to an entity.

One deployment holds many workspaces, separated by workspace_id. Processing is
workspace-scoped (a voiceprint from one workspace must never compete for a turn
in another). workspace_id is denormalised only onto the tables queries enter
through (collection, content, entity, segment, observation, run); assertion and
embedding inherit the filter by join. The store adapter applies the scoping, so
business logic never sees workspace_id: a forgotten filter would be silent
cross-workspace contamination, not an error.

This module is the source of truth; any search index is a derived, disposable
projection.
"""
import os
import re
import sqlite3

from .migrations import schema_sql

# The schema lives in db/migrations/sqlite/*.sql, which goose applies. Read,
# not restated here: a second copy drifts.
SCHEMA = schema_sql("sqlite")


class _Conn(sqlite3.Connection):
    pass


def default_path() -> str:
    from .config import APP
    return f"data/{APP}.db"


def _regexp(pattern: str, value) -> bool:
    return value is not None and re.search(pattern, str(value), re.I) is not None


def _term(value) -> str:
    """`span.term` as sqlite's `TERM` operator. Imported lazily: `schema` is
    the bottom of the import graph and `span` sits above it."""
    from .span import term
    return term("" if value is None else str(value))


def connect(db_path=None, create=True):
    db_path = db_path or default_path()
    os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
    # check_same_thread=False because a claim is heartbeated from a background
    # thread. Safe only with sqlite3.threadsafety 3 (serialized), so assert it.
    if sqlite3.threadsafety < 3:
        raise RuntimeError(
            f"sqlite3.threadsafety is {sqlite3.threadsafety}, need 3 to share a "
            f"connection across threads")
    conn = sqlite3.connect(db_path, factory=_Conn, check_same_thread=False)
    # Registered on every connection (store, probe, test) so every connection
    # speaks the same SQL.
    conn.create_function("REGEXP", 2, _regexp, deterministic=True)
    # Python's own rule, so the dialects cannot drift: Postgres does the same
    # with `regexp_replace`, and `span.term_sql` names it per dialect.
    conn.create_function("TERM", 1, _term, deterministic=True)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("PRAGMA busy_timeout=30000;")
    conn.execute("PRAGMA foreign_keys=ON;")
    # Ask BEFORE applying SCHEMA: afterwards a new database and an old one look the same.
    fresh = conn.execute(
        "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='run'"
    ).fetchone()[0] == 0
    if fresh:
        conn.executescript(SCHEMA)
        conn.commit()
    # An existing database is goose's: `verify` reports, `make migrate` fixes.
    # Never migrate on open.
    from .migrations import verify
    verify(conn, "sqlite")
    return conn


def workspace_id(conn, slug, name=None):
    """Get-or-create a workspace. The only call that legitimately runs unscoped."""
    row = conn.execute("SELECT id FROM workspace WHERE slug=?", (slug,)).fetchone()
    if row:
        return row[0]
    cur = conn.execute("INSERT INTO workspace(slug,name) VALUES(?,?)",
                       (slug, name or slug))
    conn.commit()
    return cur.lastrowid


def list_workspaces(conn):
    return [dict(zip(("id", "slug", "name", "description"), r)) for r in
            conn.execute("SELECT id,slug,name,description FROM workspace ORDER BY name")]

