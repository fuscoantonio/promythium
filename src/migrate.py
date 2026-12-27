"""Copy a workspace from one Store backend to another.

    ./venv/bin/python -m src.migrate <store.db> <workspace> postgresql://...

Table-level, not through the Store port: the port rebuilds rows, this copies
them.

IDS ARE REMAPPED, not preserved. Preserving them only works into an empty
database, and this schema is multi-workspace on purpose -- the first version used
ON CONFLICT DO NOTHING, a workspace row was silently skipped because its id was
taken, and 2.5M child rows attached to the WRONG workspace with every count still
matching. The remap is arithmetic rather than RETURNING per row, which was
abandoned mid-run at 2.5M rows.
"""
import sys

# Tables keyed on something other than a synthetic id (joins or composite
# keys): no id to shift and no sequence to advance.
_ID_LESS = {"cluster_verdict", "cluster_verdict_member", "cluster_vote", "group_centroid", "entity_suppression", "assertion_verdict", "request_content", "verdict",
            "entity_frequency", "rollup_state", "entity_stats", "entity_reading", "entity_mention", "word_count",
            "pending_content", "entity_media", "lore_pass"}

#: Tables that are NOT a workspace's contents and are deliberately not copied
#: (`engine_seen` is who is connected to this deployment right now). Every
#: other table must be in TABLES, which `test_invariants` enforces: a name here
#: is a CLAIM that the table is runtime state rather than content.
NOT_WORKSPACE_CONTENT = frozenset({"engine_seen"})

# Copy order, and the foreign keys to translate in each. The order is the
# dependency order: a table is copied only after every table it references,
# or its id map is not built yet.
TABLES = (
    ("workspace", {}),
    ("collection", {"workspace_id": "workspace", "parent_id": "collection"}),
    ("content", {"workspace_id": "workspace", "collection_id": "collection"}),
    ("source", {"workspace_id": "workspace"}),
    ("pending_content", {"workspace_id": "workspace", "source_id": "source"}),
    ("request", {"workspace_id": "workspace"}),
    ("request_content", {"request_id": "request", "content_id": "content"}),
    ("run", {"workspace_id": "workspace", "content_id": "content",
             "request_id": "request"}),
    ("observation", {"workspace_id": "workspace", "content_id": "content",
                     "produced_by_run_id": "run"}),
    ("entity", {"workspace_id": "workspace"}),
    ("assertion", {"observation_id": "observation",
                   "entity_id": "entity", "produced_by_run_id": "run"}),
    ("embedding", {"observation_id": "observation",
                   "entity_id": "entity", "produced_by_run_id": "run"}),
    ("word", {"content_id": "content", "observation_id": "observation",
              "produced_by_run_id": "run"}),
    ("cluster_verdict", {"workspace_id": "workspace", "produced_by_run_id": "run"}),
    ("cluster_verdict_member", {"workspace_id": "workspace", "content_id": "content"}),
    ("cluster_vote", {"workspace_id": "workspace"}),
    ("group_centroid", {"workspace_id": "workspace", "content_id": "content"}),
    ("entity_suppression", {"workspace_id": "workspace"}),
    # assertion_id is deliberately NOT remapped: a rejected claim is deleted
    # and its verdict outlives it, so the id is a record, not a reference.
    ("assertion_verdict", {"workspace_id": "workspace", "entity_id": "entity"}),
    # Keyed by the `label` run that wrote it, so the key itself is remapped.
    ("verdict", {"run_id": "run", "workspace_id": "workspace", "entity_id": "entity",
                 "content_id": "content"}),
    # Rollups are derived but carried anyway, so a copy can be verified
    # against the original by counting rows.
    ("entity_frequency", {"workspace_id": "workspace", "entity_id": "entity"}),
    ("entity_stats", {"workspace_id": "workspace", "entity_id": "entity"}),
    ("entity_reading", {"workspace_id": "workspace", "entity_id": "entity",
                        "observation_id": "observation"}),
    ("entity_mention", {"workspace_id": "workspace", "entity_id": "entity",
                        "observation_id": "observation", "content_id": "content"}),
    ("word_count", {"workspace_id": "workspace", "entity_id": "entity", "content_id": "content"}),
    ("entity_media", {"workspace_id": "workspace", "entity_id": "entity", "content_id": "content",
                      "observation_id": "observation", "produced_by_run_id": "run"}),
    ("rollup_state", {"workspace_id": "workspace"}),
    # The lore graph is authored: no rebuild can make it again.
    ("lore_kind", {"workspace_id": "workspace"}),
    ("lore_node", {"workspace_id": "workspace", "entity_id": "entity"}),
    ("lore_edge", {"workspace_id": "workspace", "a": "lore_node", "b": "lore_node"}),
    ("lore_ref", {"workspace_id": "workspace", "node_id": "lore_node", "edge_id": "lore_edge",
                  "content_id": "content", "observation_id": "observation", "entity_id": "entity",
                  "produced_by_run_id": "run"}),
    ("lore_pass", {"workspace_id": "workspace", "content_id": "content"}),
)

# Tables without workspace_id are reached through the one that has it, the same
# join the store uses. A table with no `id` orders by its key, which the
# batching needs as a stable total order.
SCOPED = {
    "workspace": "SELECT * FROM workspace WHERE id=?",
    "collection": "SELECT * FROM collection WHERE workspace_id=? ORDER BY id",
    "content": "SELECT * FROM content WHERE workspace_id=? ORDER BY id",
    "source": "SELECT * FROM source WHERE workspace_id=? ORDER BY id",
    "pending_content": "SELECT * FROM pending_content WHERE workspace_id=? ORDER BY external_id",
    "request": "SELECT * FROM request WHERE workspace_id=? ORDER BY id",
    "request_content": "SELECT rc.* FROM request_content rc "
                       "JOIN request r ON r.id=rc.request_id "
                       "WHERE r.workspace_id=? ORDER BY rc.request_id, rc.content_id",
    "run": "SELECT * FROM run WHERE workspace_id=? ORDER BY id",
    "observation": "SELECT * FROM observation WHERE workspace_id=? ORDER BY id",
    "entity": "SELECT * FROM entity WHERE workspace_id=? ORDER BY id",
    "assertion": "SELECT a.* FROM assertion a WHERE a.entity_id IN "
                 "(SELECT id FROM entity WHERE workspace_id=?) ORDER BY a.id",
    "embedding": "SELECT e.* FROM embedding e WHERE "
                 "e.observation_id IN (SELECT id FROM observation WHERE workspace_id=?) "
                 "OR e.entity_id IN (SELECT id FROM entity WHERE workspace_id=?) "
                 "ORDER BY e.id",
    "word": "SELECT w.* FROM word w JOIN content c ON c.id=w.content_id "
            "WHERE c.workspace_id=? ORDER BY w.id",
    "cluster_verdict": "SELECT * FROM cluster_verdict WHERE workspace_id=? "
                       "ORDER BY modality, cluster_id",
    "cluster_verdict_member": "SELECT * FROM cluster_verdict_member WHERE workspace_id=? "
                              "ORDER BY modality, content_id, local_label",
    "cluster_vote": "SELECT * FROM cluster_vote WHERE workspace_id=? ORDER BY modality, cluster_id",
    "group_centroid": "SELECT * FROM group_centroid WHERE workspace_id=? ORDER BY modality, content_id, local_label",
    "verdict": "SELECT * FROM verdict WHERE workspace_id=? ORDER BY run_id",
    "entity_suppression": "SELECT * FROM entity_suppression WHERE workspace_id=? ORDER BY name",
    "assertion_verdict": "SELECT * FROM assertion_verdict WHERE workspace_id=? "
                         "ORDER BY assertion_id",
    # `entity_id` is NULL on the corpus partition, which still sorts
    # consistently: it is the same query every batch.
    "entity_frequency": "SELECT * FROM entity_frequency WHERE workspace_id=? "
                 "ORDER BY kind, entity_id, key",
    "entity_stats": "SELECT * FROM entity_stats WHERE workspace_id=? ORDER BY entity_id",
    "entity_reading": "SELECT * FROM entity_reading WHERE workspace_id=? ORDER BY entity_id, rank",
    "entity_mention": "SELECT * FROM entity_mention WHERE workspace_id=? ORDER BY entity_id, observation_id",
    "word_count": "SELECT * FROM word_count WHERE workspace_id=? ORDER BY term, content_id, entity_id",
    "entity_media": "SELECT * FROM entity_media WHERE workspace_id=? "
                    "ORDER BY entity_id, kind, sequence_number",
    "rollup_state": "SELECT * FROM rollup_state WHERE workspace_id=? "
                    "ORDER BY rollup",
    "lore_kind": "SELECT * FROM lore_kind WHERE workspace_id=? ORDER BY id",
    "lore_node": "SELECT * FROM lore_node WHERE workspace_id=? ORDER BY id",
    "lore_edge": "SELECT * FROM lore_edge WHERE workspace_id=? ORDER BY id",
    "lore_ref": "SELECT * FROM lore_ref WHERE workspace_id=? ORDER BY id",
    "lore_pass": "SELECT * FROM lore_pass WHERE workspace_id=? ORDER BY content_id, pass",
}


def migrate(sqlite_path: str, workspace: str, dsn: str, batch: int = 5000,
            log=print) -> dict:
    import sqlite3

    from . import schema_pg

    src = sqlite3.connect(f"file:{sqlite_path}?mode=ro", uri=True)
    row = src.execute("SELECT id FROM workspace WHERE slug=?", (workspace,)).fetchone()
    if not row:
        raise LookupError(f"no workspace '{workspace}' in {sqlite_path}")
    workspace_id = row[0]

    dst = schema_pg.connect(dsn)
    if dst.execute("SELECT 1 FROM workspace WHERE slug=%s", (workspace,)).fetchone():
        dst.close()
        raise RuntimeError(
            f"workspace '{workspace}' already exists in the destination. Migrating it "
            f"again would duplicate every row; drop it there first.")

    offset = {}
    for table, _ in TABLES:
        if table in _ID_LESS:
            offset[table] = 0
            continue
        got = dst.execute(f"SELECT COALESCE(MAX(id),0) AS m FROM {table}").fetchone()
        offset[table] = got["m"] if isinstance(got, dict) else got[0]

    counts = {}
    try:
        for table, fks in TABLES:
            q = SCOPED[table]
            cur = src.execute(q, (workspace_id,) * q.count("?"))
            cols = [d[0] for d in cur.description]
            collist = ",".join(cols)
            marks = ",".join(["%s"] * len(cols))
            shift = [offset[fks[c]] if c in fks else None for c in cols]
            # Not every table has an `id`.
            if "id" in cols:
                shift[cols.index("id")] = offset[table]
            n = 0
            with dst.cursor() as out:
                while True:
                    chunk = cur.fetchmany(batch)
                    if not chunk:
                        break
                    out.executemany(
                        f"INSERT INTO {table}({collist}) VALUES({marks})",
                        [[v if (s is None or v is None) else v + s
                          for v, s in zip(r, shift)] for r in chunk])
                    n += len(chunk)
            dst.commit()
            counts[table] = n
            log(f"  {table:<12} {n:>9,}")

        # Ids were supplied explicitly, so the identity sequences still sit
        # where they were and the next INSERT would collide.
        with dst.cursor() as out:
            for table, _ in TABLES:
                # pg_get_serial_sequence RAISES for a missing column rather
                # than returning NULL, aborting the whole pass.
                if table not in _ID_LESS:
                    out.execute(
                        f"SELECT setval(pg_get_serial_sequence('{table}','id'), "
                        f"GREATEST((SELECT COALESCE(MAX(id),1) FROM {table}), 1))")
        dst.commit()
        log("  sequences advanced past the copied ids")
    finally:
        src.close()
        dst.close()
    return counts


if __name__ == "__main__":
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    print(f"migrating workspace '{sys.argv[2]}' from {sys.argv[1]}")
    migrate(sys.argv[1], sys.argv[2], sys.argv[3])
