"""SQLite FTS5 search index: the zero-dependency default, with no typo tolerance.

One table per projection, shared by every workspace, so every row carries its
workspace. The index is disposable and rebuilt from the store, never edited.
"""
import json
import re
import sqlite3
import threading

from ..models import SEGMENTS, Projection, SearchHit, search_terms


def _list(cell) -> list:
    """A stored list back to Python. Older rows hold `|a|b|` instead of JSON."""
    if not cell:
        return []
    try:
        got = json.loads(cell)
        return list(got) if isinstance(got, list) else []
    except (ValueError, TypeError):
        return [x for x in str(cell).split("|") if x]


def columns(p: Projection) -> list[str]:
    return [p.text, "workspace", p.key, *p.carried]


def ddl(p: Projection) -> str:
    cols = ",\n    ".join([p.text] + [f"{c} UNINDEXED" for c in columns(p)[1:]])
    return (f"CREATE VIRTUAL TABLE IF NOT EXISTS {p.table} USING fts5(\n"
            f"    {cols}\n);\n")


DDL = ddl(SEGMENTS)


class FtsSearchIndex:
    """One table, every workspace: every read and delete must filter on the
    `workspace` column, which is the isolation boundary here."""

    def __init__(self, db_path: str, workspace: str = "default",
                 projection: Projection = SEGMENTS):
        self.db_path = db_path
        self.projection = projection
        self._local = threading.local()
        self._conns: list[tuple[int, sqlite3.Connection]] = []
        self._lock = threading.Lock()
        self.workspace = workspace
        self._ensure_shape()

    def _sweep(self) -> None:
        """Close connections whose owning thread is gone (threadpool threads
        are recycled, leaking their connections)."""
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
        """One connection per thread: a sqlite handle may only be used by the
        thread that created it, and several service threads share this index."""
        c = getattr(self._local, "conn", None)
        if c is None:
            c = sqlite3.connect(self.db_path)
            c.row_factory = sqlite3.Row
            self._local.conn = c
            with self._lock:
                self._sweep()
                self._conns.append((threading.get_ident(), c))
        return c

    def close(self) -> None:
        with self._lock:
            conns, self._conns = self._conns, []
        for _tid, c in conns:
            try:
                c.close()
            except sqlite3.Error:
                pass
        self._local = threading.local()

    def _ensure_shape(self) -> None:
        """Recreate the table if its columns are not this projection's; the
        index stage refills it."""
        p = self.projection
        cols = {r["name"] for r in
                self.conn.execute(f"PRAGMA table_info({p.table})")}
        if cols and cols != set(columns(p)):
            self.conn.execute(f"DROP TABLE {p.table}")
        self.conn.executescript(ddl(p))
        self.conn.commit()

    def drop(self) -> None:
        """This workspace's documents, not the table, which other workspaces
        share."""
        self.conn.execute(f"DELETE FROM {self.projection.table} WHERE workspace=?",
                          (self.workspace,))
        self.conn.commit()

    def rebuild(self, documents) -> int:
        self.drop()
        return self.upsert(documents)

    @staticmethod
    def _cell(value):
        """Lists are stored as JSON so a filter can match a quoted name whole,
        never a name that merely contains it."""
        if isinstance(value, (list, tuple)):
            return json.dumps(list(value), ensure_ascii=False)
        return value

    def upsert(self, documents) -> int:
        p = self.projection
        n = 0
        batch = []
        for d in documents:
            batch.append((d[p.text], self.workspace, d[p.key],
                          *(self._cell(d.get(c)) for c in p.carried)))
            if len(batch) >= 5000:
                self._flush(batch)
                n += len(batch)
                batch = []
        if batch:
            self._flush(batch)
            n += len(batch)
        self.conn.commit()
        return n

    def delete_content(self, content_id: int) -> None:
        self.conn.execute(
            f"DELETE FROM {self.projection.table} WHERE content_id=? AND workspace=?",
            (content_id, self.workspace))
        self.conn.commit()

    def _flush(self, batch) -> None:
        cols = columns(self.projection)
        self.conn.executemany(
            f"INSERT INTO {self.projection.table}({','.join(cols)}) "
            f"VALUES({','.join('?' * len(cols))})", batch)

    @staticmethod
    def _match(text: str, mode: str) -> str:
        """FTS5 syntax for the two modes. Quoting each term also stops a stray
        AND/OR/NEAR in the query being read as an operator."""
        terms = search_terms(text, mode)
        if not terms:
            return '""'
        if mode == "exact":
            return '"' + " ".join(terms) + '"'
        return " AND ".join(f'"{t}"' for t in terms)

    def documents(self, ids) -> dict[int, dict]:
        """By primary key, inside this workspace's rows, shaped like the
        Meilisearch backend's documents."""
        wanted = [int(i) for i in ids]
        if not wanted:
            return {}
        p = self.projection
        out: dict[int, dict] = {}
        for i in range(0, len(wanted), 500):
            chunk = wanted[i:i + 500]
            rows = self.conn.execute(
                f"SELECT * FROM {p.table} WHERE workspace = ? "
                f"AND {p.key} IN ({','.join('?' * len(chunk))})",
                [self.workspace, *chunk])
            for r in rows:
                fields = {k: r[k] for k in r.keys() if k != "workspace"}
                for k in p.lists:
                    if k in fields:
                        fields[k] = _list(fields[k])
                out[int(r[p.key])] = fields
        return out

    def query(self, text: str, filters: dict | None = None,
              limit: int = 20, mode: str = "words") -> list[SearchHit]:
        p = self.projection
        filters = filters or {}
        # The workspace predicate is the boundary, applied whatever `filters` says.
        where = [f"{p.table} MATCH ?", "workspace = ?"]
        params = [self._match(text, mode), self.workspace]
        if filters.get("speaker"):
            if not p.person:
                return []
            # several names OR together
            who = filters["speaker"]
            who = [who] if isinstance(who, str) else list(who)
            via = filters.get("via") or "heard"
            has_seen = "seen" in p.carried
            if via == "seen" and not has_seen:
                return []
            cols = (["seen"] if via == "seen" else
                    [p.person, "seen"] if via == "either" and has_seen else [p.person])
            if p.person_is_list:
                where.append("(" + " OR ".join(f"instr({c}, ?) > 0" for c in cols for _ in who) + ")")
                params.extend(json.dumps(w, ensure_ascii=False) for _ in cols for w in who)
            else:
                where.append("(" + " OR ".join(f"{c} IN ({','.join('?' * len(who))})" for c in cols) + ")")
                for _ in cols:
                    params.extend(who)
        if filters.get("activities"):
            if "activities" not in p.carried:
                return []
            # the quoted label matches whole within the stored JSON list
            wanted = list(filters["activities"])
            where.append("(" + " OR ".join("instr(activities, ?) > 0" for _ in wanted) + ")")
            params.extend(json.dumps(t, ensure_ascii=False) for t in wanted)
        if filters.get("year_from"):
            where.append("published_at >= ?")
            params.append(f"{filters['year_from']}-01-01")
        if filters.get("year_to"):
            where.append("published_at <= ?")
            params.append(f"{filters['year_to']}-12-31")
        params.append(limit)
        rows = self.conn.execute(
            f"SELECT *, bm25({p.table}) AS score FROM {p.table} "
            f"WHERE {' AND '.join(where)} ORDER BY score LIMIT ?", params)
        out = []
        for r in rows:
            keys = r.keys()
            fields = {k: r[k] for k in keys if k not in ("score", "workspace")}
            for k in p.lists:
                if k in fields:
                    fields[k] = _list(fields[k])
            out.append(SearchHit(
                content_id=r["content_id"],
                observation_id=r["observation_id"] if "observation_id" in keys else None,
                text=r[p.text],
                start_pos=r["start_pos"] or 0.0,
                score=-(r["score"] or 0.0),      # bm25 is lower-is-better; invert
                entity_name=r["speaker"] if "speaker" in keys else None,
                content_title=r["content_title"],
                published_at=r["published_at"],
                fields=fields))
        return out
