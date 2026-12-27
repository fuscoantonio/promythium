"""The schema as SQL files that goose applies, and checks that a database is not behind.

`db/migrations/<dialect>/*.sql` is the only definition of the schema; every
change goes into BOTH dialects. The service upgrades its database itself when it
starts (`upgrade`); opening a store never does, and `verify` refuses one that is
still behind.
"""
import pathlib
import re
import subprocess
from urllib.parse import quote

_ROOT = pathlib.Path(__file__).resolve().parent.parent
MIGRATIONS = _ROOT / "db" / "migrations"

DIALECTS = ("sqlite", "postgres")

# Read, never written from here: a hand-made copy that differs from goose's by
# a column type is a corruption that only appears the first time goose runs.
VERSION_TABLE = "goose_db_version"

_DRIVER = {"sqlite": "sqlite3", "postgres": "postgres"}


class Behind(RuntimeError):
    """The database is at an older version than the migrations on disk."""


class Stale(RuntimeError):
    """The database is at the right VERSION and the wrong SHAPE.

    Before release a schema change is rewritten into `00001`, so goose's
    version still reads 1 and `verify` cannot see the gap.
    """


def _declared_columns(dialect: str) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    text = schema_sql(dialect)
    for table, body in re.findall(
            r"CREATE TABLE IF NOT EXISTS (\w+)\((.*?)\n\);", text, re.S):
        cols = set()
        for line in body.splitlines():
            line = re.sub(r"--.*", "", line).strip().rstrip(",")
            m = re.match(r"^(\w+)\s+\w", line)
            if m and m.group(1).upper() not in (
                    "UNIQUE", "CHECK", "PRIMARY", "FOREIGN", "CONSTRAINT"):
                cols.add(m.group(1))
        out[table] = cols
    return out


def _actual_columns(conn, dialect: str) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    if dialect == "sqlite":
        tables = [r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'")]
        for t in tables:
            out[t] = {r[1] for r in conn.execute(f"PRAGMA table_info({t})")}
        return out
    rows = conn.execute(
        "SELECT table_name, column_name FROM information_schema.columns "
        "WHERE table_schema = current_schema()").fetchall()
    for row in rows:
        table, col = ((row["table_name"], row["column_name"])
                      if isinstance(row, dict) else (row[0], row[1]))
        out.setdefault(table, set()).add(col)
    return out


def verify_columns(conn, dialect: str) -> list[str]:
    """Raise `Stale` when the database lacks a column or a whole table the
    code will select. Returns the tables checked, so a caller can assert it
    looked at something.
    """
    declared = _declared_columns(dialect)
    actual = _actual_columns(conn, dialect)
    missing = []
    # An EMPTY database is fresh and about to be migrated; one with some
    # declared tables but not others is stale.
    fresh = not any(t in actual for t in declared)
    for table, cols in declared.items():
        if table not in actual:
            if not fresh:
                missing.append(f"{table} (whole table)")
            continue
        for col in sorted(cols - actual[table]):
            missing.append(f"{table}.{col}")
    if missing:
        raise Stale(
            "this database is missing columns the code expects: "
            + ", ".join(missing)
            + ". Migrations do not advance before release (HANDOVER §9), so a "
              "schema change is rewritten into 00001 and goose still reports "
              "version 1 -- nothing else can notice. Either reload the "
              "database, or hand-align it, e.g. "
            + "; ".join(f"ALTER TABLE {m.split('.')[0]} ADD COLUMN "
                        f"{m.split('.')[1]} TEXT" for m in missing
                        if "." in m) + ".")
    return sorted(t for t in declared if t in actual)


def dsn_in_schema(dsn: str, schema: str | None) -> str:
    """A DSN that lands in `schema` for a connection goose makes itself.

    Goose opens its own connection, so the store's search_path does not reach
    it; without this it would track tables in public that it cannot see.
    """
    if not schema:
        return dsn
    sep = "&" if "?" in dsn else "?"
    return f"{dsn}{sep}options=" + quote(f"-csearch_path={schema},public")


def files(dialect: str) -> list[tuple[int, pathlib.Path]]:
    out = []
    for p in sorted((MIGRATIONS / dialect).glob("*.sql")):
        m = re.match(r"(\d+)_", p.name)
        if not m:
            raise ValueError(f"{p} does not start with a version number")
        out.append((int(m.group(1)), p))
    if not out:
        raise FileNotFoundError(f"no migrations in {MIGRATIONS / dialect}")
    return out


def head(dialect: str) -> int:
    return files(dialect)[-1][0]


def _up(path: pathlib.Path) -> str:
    body = path.read_text(encoding="utf-8").split("-- +goose Down")[0]
    body = body.replace("-- +goose Up", "", 1)
    return "\n".join(l for l in body.splitlines()
                     if not l.lstrip().startswith("-- +goose"))


def schema_sql(dialect: str) -> str:
    """Every Up section in order: the whole schema, correct ONLY for an
    empty database. An existing one is goose's job.
    """
    return "\n".join(_up(p) for _, p in files(dialect))


def _scalar(row):
    """First column of a row, whether dict (Postgres) or tuple (SQLite)."""
    if row is None:
        return None
    if isinstance(row, dict):
        return next(iter(row.values()), None)
    return row[0]


def _has_version_table(conn, dialect: str) -> bool:
    """Ask the catalogue rather than probe with a SELECT: a failed statement
    aborts the caller's whole Postgres transaction.
    """
    if dialect == "sqlite":
        return bool(_scalar(conn.execute(
            "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name=?",
            (VERSION_TABLE,)).fetchone()))
    return _scalar(conn.execute(
        "SELECT to_regclass(%s)", (VERSION_TABLE,)).fetchone()) is not None


def applied(conn, dialect: str) -> int | None:
    """Highest version goose has recorded, or None if it has never run here.

    None is not "empty": a database built by `schema_sql` has every table and
    no bookkeeping.
    """
    if not _has_version_table(conn, dialect):
        return None
    row = conn.execute(
        f"SELECT MAX(version_id) FROM {VERSION_TABLE} WHERE is_applied"  # noqa: S608
    ).fetchone()
    at = _scalar(row)
    return None if at is None else int(at)


def verify(conn, dialect: str) -> int | None:
    at = applied(conn, dialect)
    if at is not None and at < head(dialect):
        raise Behind(
            f"database is at migration {at}, code expects {head(dialect)}. "
            f"The service upgrades it when it starts, if goose is installed; "
            f"otherwise run `make migrate`.")
    return at


def goose(dialect: str, dsn: str, *args: str, binary: str = "goose") -> str:
    cmd = [binary, "-dir", str(MIGRATIONS / dialect), _DRIVER[dialect], dsn, *args]
    done = subprocess.run(cmd, capture_output=True, text=True)
    if done.returncode != 0:
        raise subprocess.CalledProcessError(
            done.returncode, cmd, done.stdout, done.stderr)
    return (done.stdout + done.stderr).strip()


#: One key for every instance sharing a database: two starting at once take turns.
ADVISORY_LOCK = 0x70726F6D   # "prom"


def upgrade(store_url: str, schema: str | None = None, binary: str = "goose",
            log=print) -> str | None:
    """Bring the database to head with goose, one instance at a time. None when
    goose is not installed: the store's own `verify` then says whether that matters."""
    import shutil

    from . import config as config_mod

    if shutil.which(binary) is None:
        log(f"[migrate] {binary} is not installed: the database is not upgraded")
        return None
    scheme, path = config_mod.parse_store_url(store_url)
    if scheme == "sqlite":
        pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
        out = goose("sqlite", path, "up", binary=binary)
    else:
        import psycopg

        dsn = f"{scheme}://{path}"
        with psycopg.connect(dsn, autocommit=True) as lock:
            # the lock first: two CREATE SCHEMA IF NOT EXISTS at once still collide
            lock.execute("SELECT pg_advisory_lock(%s)", (ADVISORY_LOCK,))
            try:
                if schema:
                    lock.execute(f'CREATE SCHEMA IF NOT EXISTS "{schema}"')
                out = goose("postgres", dsn_in_schema(dsn, schema), "up", binary=binary)
            finally:
                lock.execute("SELECT pg_advisory_unlock(%s)", (ADVISORY_LOCK,))
    log(f"[migrate] {out.splitlines()[-1] if out else 'up to date'}")
    return out


def main(argv: list[str] | None = None) -> None:
    """Workstation goose wrapper: `python -m src.migrations up|status|version`.
    The service runs `up` itself when it starts."""
    import sys

    from . import config as config_mod

    args = list(sys.argv[1:] if argv is None else argv)
    action = args[0] if args else "status"
    if action not in ("up", "status", "version"):
        sys.exit(f"usage: python -m src.migrations up|status|version "
                 f"(got {action!r})")

    cfg = config_mod.load("config.yaml")
    scheme, path = config_mod.parse_store_url(cfg.store.url)
    dialect = "sqlite" if scheme == "sqlite" else "postgres"
    dsn = path if scheme == "sqlite" else f"{scheme}://{path}"
    where = path if scheme == "sqlite" else dsn.split("@")[-1]
    try:
        out = goose(dialect, dsn, action)
    except FileNotFoundError:
        sys.exit("`goose` is not on PATH; see db/migrations/README.md")
    except subprocess.CalledProcessError as exc:
        sys.exit((exc.stderr or exc.stdout or "").strip()
                 or f"goose {action} failed ({exc.returncode})")
    if out:
        print(out)
    print(f"[migrate] {where}: head is {head(dialect)}")


if __name__ == "__main__":
    main()
