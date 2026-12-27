# Migrations

Plain SQL, applied by [goose](https://github.com/pressly/goose). One directory
per dialect, because the SQL is not the same in both and pretending otherwise
is how a Postgres-shaped `ALTER` reaches SQLite.

    db/migrations/sqlite/NNNNN_name.sql
    db/migrations/postgres/NNNNN_name.sql

## Why a binary and not a library

The schema's history should be readable by anything, not only by the language the
service happens to be written in.

`src/migrations.py` reads these files and runs goose to apply them: the service
does it when it starts, under a lock so instances sharing a database take turns.

## Installing goose

A single static binary. This is the version the image has:

```bash
curl -fsSL -o ~/.local/bin/goose \
  https://github.com/pressly/goose/releases/download/v3.28.0/goose_linux_x86_64
chmod +x ~/.local/bin/goose
```

Another program is also called `goose`, an AI agent. If that one comes first on
`PATH`, the service stops at startup; the right one answers `goose -version` with a
version.

## Running

```bash
make migrate            # up, against config.yaml's store
make migrate A=status   # what is applied and what is pending
```

Or directly, which is the same thing without config.yaml in the way:

```bash
goose -dir db/migrations/sqlite sqlite3 data/promythium.db status
goose -dir db/migrations/postgres postgres "$DSN" up
```

## Adding one

1. Write the same change in **both** dialects, `NNNNN_what_and_why.sql`.
2. `make test`: the suite checks the versions match across dialects and that
   an invariant still sees both declaring the same tables and columns.
3. `make migrate`.

There is no step that edits a Python literal. `schema.SCHEMA` and
`schema_pg.SCHEMA` read these files, so the schema is stated once.

**Append only.** Editing a shipped migration changes what a catching-up
database gets while leaving every already-migrated one as it was: the drift this
directory exists to prevent.

## Why 00001 has no ALTER

It is the schema as it stood when goose came in, not a replay of how it got
there.
