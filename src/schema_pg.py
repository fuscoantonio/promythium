"""The core schema, in PostgreSQL. A separate file from the sqlite one; an
invariant requires the two to define the same tables and columns.

`datetime('now')` becomes `to_char(...)` and the column stays TEXT: the planner
compares these values as STRINGS, so the format must match SQLite's exactly.
COLLATE NOCASE becomes citext, which is what merges "alex" into "Alex".
"""
import psycopg

from .migrations import schema_sql

SCHEMA = schema_sql("postgres")

# Every INSERT setting a timestamp must use this, so Postgres rows sort as
# strings against rows migrated from SQLite.
NOW = "to_char(now() AT TIME ZONE 'UTC', 'YYYY-MM-DD HH24:MI:SS')"

# For heartbeats: `now()` is transaction start time, so a stage holding a
# transaction open would heartbeat a frozen time and lose its lease.
CLOCK = ("to_char(clock_timestamp() AT TIME ZONE 'UTC', "
         "'YYYY-MM-DD HH24:MI:SS')")


def connect(dsn: str):
    conn = psycopg.connect(dsn, autocommit=False)
    with conn.cursor() as cur:
        cur.execute(SCHEMA)
    conn.commit()
    return conn


def workspace_id(conn, slug, name=None):
    """Get-or-create a workspace. The only call that legitimately runs unscoped."""
    with conn.cursor() as cur:
        cur.execute("SELECT id FROM workspace WHERE slug=%s", (slug,))
        row = cur.fetchone()
        if row:
            return row[0]
        cur.execute("INSERT INTO workspace(slug,name) VALUES(%s,%s) RETURNING id",
                    (slug, name or slug))
        new_id = cur.fetchone()[0]
    conn.commit()
    return new_id


def list_workspaces(conn):
    with conn.cursor() as cur:
        cur.execute("SELECT id,slug,name,description FROM workspace ORDER BY name")
        return [dict(zip(("id", "slug", "name", "description"), r))
                for r in cur.fetchall()]
