"""The migration files, and what happens when a database is behind them.

    ./venv/bin/python tests/test_migrations.py

Needs no goose binary. A database that is behind must be refused, not upgraded,
so these assert the refusal; and the initial migration must never rewrite rows,
asserted by running the schema over a populated database.
"""
import pathlib
import inspect
import re
import sqlite3
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from src import migrations, schema  # noqa: E402

PASS = FAIL = 0


def check(name, got, want):
    global PASS, FAIL
    if got == want:
        PASS += 1
    else:
        FAIL += 1
        print(f"  FAIL {name}\n       got  {got}\n       want {want}")


def raises(name, exc, fn):
    global PASS, FAIL
    try:
        fn()
    except exc:
        PASS += 1
        return
    except Exception as other:
        FAIL += 1
        print(f"  FAIL {name}\n       raised {type(other).__name__}: {other}")
        return
    FAIL += 1
    print(f"  FAIL {name}\n       returned instead of raising {exc.__name__}")


def _tables(conn):
    return sorted(r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' "
        "AND name NOT LIKE 'sqlite_%'"))


print("=== files ===")

for dialect in migrations.DIALECTS:
    got = migrations.files(dialect)
    check(f"{dialect}: every file is version-numbered",
          all(re.match(r"\d+_", p.name) for _, p in got), True)
    check(f"{dialect}: versions are unique and ascending",
          [v for v, _ in got], sorted({v for v, _ in got}))
    for _, p in got:
        body = p.read_text(encoding="utf-8")
        check(f"{dialect}/{p.name}: declares an Up", "-- +goose Up" in body, True)
        check(f"{dialect}/{p.name}: declares a Down", "-- +goose Down" in body, True)

check("both dialects carry the same versions",
      [v for v, _ in migrations.files("sqlite")],
      [v for v, _ in migrations.files("postgres")])

# Every live database is already at this shape and Postgres is created clean, so
# a column belongs in the CREATE TABLE that declares it.
for dialect in migrations.DIALECTS:
    # Only the initial file: a later ALTER is exactly what catches a live database up.
    _first = migrations.files(dialect)[0][1].read_text()
    check(f"{dialect}: the initial migration alters nothing",
          re.findall(r"\bALTER\s+TABLE\b", _first, re.I), [])

check("the sqlite migration is what schema.SCHEMA serves",
      schema.SCHEMA, migrations.schema_sql("sqlite"))


print("\n=== builds ===")

with tempfile.TemporaryDirectory() as tmp:
    built = str(pathlib.Path(tmp) / "built.db")
    conn = sqlite3.connect(built)
    conn.executescript(migrations.schema_sql("sqlite"))
    conn.commit()

    fresh = schema.connect(str(pathlib.Path(tmp) / "fresh.db"))
    check("the migration builds the same tables the store opens",
          _tables(conn), _tables(fresh))
    fresh.close()
    conn.close()


# An ALTER replayed onto a database that already has the column fails, so this
# asserts in source that `connect` applies SCHEMA only to a fresh database.
_connect_src = inspect.getsource(schema.connect)
check("connect applies SCHEMA only when the database is fresh",
      ("fresh" in _connect_src and "executescript(SCHEMA)" in _connect_src
       and _connect_src.index("fresh") < _connect_src.index("executescript(SCHEMA)")),
      True)

# Re-applying must be a no-op against data, not a rewrite.
print("\n=== idempotent against data ===")

with tempfile.TemporaryDirectory() as tmp:
    db = str(pathlib.Path(tmp) / "populated.db")
    conn = schema.connect(db)
    cid = schema.workspace_id(conn, "test", "Test")
    conn.execute("INSERT INTO content(workspace_id,type,external_id,title) "
                 "VALUES(?,?,?,?)", (cid, "episode", "abc", "An episode"))
    conn.execute("INSERT INTO run(workspace_id,stage,status) VALUES(?,?,?)",
                 (cid, "ingest", "done"))
    conn.commit()
    before = {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]  # noqa: S608
              for t in _tables(conn)}

    conn.executescript(migrations.schema_sql("sqlite"))
    conn.commit()
    after = {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]  # noqa: S608
             for t in _tables(conn)}
    check("re-applying the schema changes no row count", after, before)
    check("and the row is still the row it was",
          conn.execute("SELECT title FROM content").fetchone()[0], "An episode")
    conn.close()


print("\n=== verify ===")

with tempfile.TemporaryDirectory() as tmp:
    db = str(pathlib.Path(tmp) / "v.db")
    conn = schema.connect(db)

    check("a database goose has never touched cannot be judged, and is not",
          migrations.verify(conn, "sqlite"), None)

    # Stand in for goose's bookkeeping, only to be read back: src/migrations.py never
    # creates this table, since a hand-rolled copy that differs from goose's would
    # corrupt it.
    conn.execute(f"CREATE TABLE {migrations.VERSION_TABLE}("
                 "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                 "version_id INTEGER NOT NULL, is_applied INTEGER NOT NULL, "
                 "tstamp TIMESTAMP DEFAULT (datetime('now')))")
    head = migrations.head("sqlite")

    conn.execute(f"INSERT INTO {migrations.VERSION_TABLE}"
                 "(version_id,is_applied) VALUES(?,1)", (head,))
    conn.commit()
    check("at head, verify passes and says where it is",
          migrations.verify(conn, "sqlite"), head)

    conn.execute(f"UPDATE {migrations.VERSION_TABLE} SET version_id=?",
                 (head - 1,))
    conn.commit()
    raises("behind head, verify refuses rather than upgrading",
           migrations.Behind, lambda: migrations.verify(conn, "sqlite"))

    # The refusal must not have fixed anything on its way out.
    check("and the refusal changed nothing",
          conn.execute(f"SELECT MAX(version_id) FROM {migrations.VERSION_TABLE}"
                       ).fetchone()[0], head - 1)
    conn.close()

# Every query migrate.py issues must PARSE against the real schema. An empty
# database is enough: SQLite resolves column names when it prepares the statement.
from src.migrate import SCOPED  # noqa: E402

with tempfile.TemporaryDirectory() as _qtmp:
    conn = sqlite3.connect(str(pathlib.Path(_qtmp) / "queries.db"))
    conn.executescript(migrations.schema_sql("sqlite"))
    _broken = []
    for _table, _query in SCOPED.items():
        try:
            conn.execute(_query, (1,) * _query.count("?")).fetchall()
        except sqlite3.Error as _exc:
            _broken.append(f"{_table}: {_exc}")
    check("every migrate.py query runs against the real schema", _broken, [])
    check("the query check covered the whole table set", len(SCOPED) >= 12,
          True)
    conn.close()

# A rewritten 00001 leaves a database the wrong SHAPE at the right VERSION, and
# goose cannot tell.

with tempfile.TemporaryDirectory() as _td:
    _p = pathlib.Path(_td) / "stale.db"
    _c = sqlite3.connect(_p)
    _c.executescript(migrations.schema_sql("sqlite"))
    _c.executescript("DROP TABLE workspace;"
                     "CREATE TABLE workspace(id INTEGER PRIMARY KEY,"
                     " slug TEXT NOT NULL UNIQUE, name TEXT NOT NULL,"
                     " created_at TEXT);")
    _c.commit()

    # bound before the try: if the guard stops refusing, these checks must FAIL, not
    # die on a NameError
    _msg = ""
    try:
        migrations.verify_columns(_c, "sqlite")
        _verdict = "accepted a stale database"
    except migrations.Stale as _e:
        _verdict = "refused"
        _msg = str(_e)
    check("a database missing a rewritten column is refused", _verdict,
          "refused")
    check("the refusal names the column",
          "workspace.description" in _msg, True)
    check("the refusal names the remedy", "ALTER TABLE workspace" in _msg, True)
    _c.close()

# A whole missing table: an absent table means a fresh database only when they are
# ALL absent.
with tempfile.TemporaryDirectory() as _td:
    _p = pathlib.Path(_td) / "notable.db"
    _c = sqlite3.connect(_p)
    _c.executescript(migrations.schema_sql("sqlite"))
    _c.execute("DROP TABLE cluster_verdict")
    _c.commit()
    try:
        migrations.verify_columns(_c, "sqlite")
        _verdict, _msg = "accepted a database missing a table", ""
    except migrations.Stale as _e:
        _verdict, _msg = "refused", str(_e)
    check("a database missing a whole declared table is refused",
          _verdict, "refused")
    check("the refusal names the table", "cluster_verdict" in _msg, True)
    _c.close()

with tempfile.TemporaryDirectory() as _td:
    _p = pathlib.Path(_td) / "fresh.db"
    _c = sqlite3.connect(_p)
    check("an EMPTY database is fresh, not stale -- it is about to be migrated",
          migrations.verify_columns(_c, "sqlite"), [])
    _c.close()

with tempfile.TemporaryDirectory() as _td:
    _p = pathlib.Path(_td) / "current.db"
    _c = sqlite3.connect(_p)
    _c.executescript(migrations.schema_sql("sqlite"))
    _c.commit()
    _seen = migrations.verify_columns(_c, "sqlite")
    check("a current database is accepted", isinstance(_seen, list), True)
    # Anti-vacuity: a checker that reads nothing accepts everything.
    check("and the check actually compared some tables", len(_seen) > 10, True)
    check("it compared the table this is about", "workspace" in _seen, True)
    _c.close()


print(f"\n{PASS} passed, {FAIL} failed")
sys.exit(1 if FAIL else 0)
