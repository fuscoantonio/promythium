"""Meilisearch index, over plain HTTP so the core installs without the client.

One index per projection per workspace (`{name}-{workspace}`), so a workspace
can be rebuilt or dropped without touching another's.

Every write is asynchronous: Meilisearch answers with a task id and may still
fail later, so every write is waited on (`_wait`).
"""
import json
import time
import urllib.error
import urllib.request

from ..models import SEGMENTS, Projection, SearchHit, search_terms


def _missing_index(exc: BaseException) -> bool:
    msg = str(exc)
    return ": 404 " in msg or "index_not_found" in msg


class MeiliSearchIndex:
    # A class attribute, so an instance built without one (the test double)
    # still answers for segments.
    projection: Projection = SEGMENTS

    def __init__(self, url: str, api_key: str = "", index: str = "segments",
                 workspace: str = "default",
                 projection: Projection = SEGMENTS):
        self.url = url.rstrip("/")
        self.api_key = api_key
        self.projection = projection
        self.index = f"{index}-{workspace}"
        self._ensure_index()

    def _call(self, method: str, path: str, payload=None):
        req = urllib.request.Request(
            f"{self.url}{path}", method=method,
            data=json.dumps(payload).encode() if payload is not None else None)
        req.add_header("Content-Type", "application/json")
        if self.api_key:
            req.add_header("Authorization", f"Bearer {self.api_key}")
        try:
            # The URL is the operator's config plus a fixed path; no request reaches it.
            # nosemgrep: python.lang.security.audit.dynamic-urllib-use-detected.dynamic-urllib-use-detected
            with urllib.request.urlopen(req, timeout=30) as resp:
                body = resp.read()
                return json.loads(body) if body else {}
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"meilisearch {method} {path}: "
                               f"{e.code} {e.read().decode()[:200]}") from e
        except urllib.error.URLError as e:
            raise ConnectionError(
                f"no meilisearch at {self.url} ({e.reason}). Point search.url at "
                f"a running one, or set search.backend to fts5 for the "
                f"zero-dependency path.") from e

    def _wait(self, resp, timeout: float = 300.0):
        uid = (resp or {}).get("taskUid")
        if uid is None:
            return resp
        deadline, delay = time.time() + timeout, 0.02
        while True:
            task = self._call("GET", f"/tasks/{uid}")
            status = task.get("status")
            if status == "succeeded":
                return task
            if status in ("failed", "canceled"):
                err = task.get("error") or {}
                raise RuntimeError(
                    f"meilisearch task {uid} ({task.get('type')}) {status}: "
                    f"{err.get('code')} {err.get('message', '')[:200]}")
            if time.time() > deadline:
                raise TimeoutError(
                    f"meilisearch task {uid} ({task.get('type')}) still "
                    f"{status} after {timeout:.0f}s")
            time.sleep(delay)
            delay = min(delay * 2, 1.0)

    def _ensure_index(self) -> None:
        p = self.projection
        try:
            self._call("GET", f"/indexes/{self.index}")
        except RuntimeError:
            # primaryKey must be explicit: several fields end in `id` and Meilisearch
            # refuses to guess between them.
            self._wait(self._call("POST", "/indexes",
                                  {"uid": self.index, "primaryKey": p.key}))
        # For readings the person field is a LIST, and an equality filter matches any element.
        self._wait(self._call("PATCH", f"/indexes/{self.index}/settings", {
            "filterableAttributes": [*([p.person] if p.person else []),
                                     *(["seen"] if "seen" in p.carried else []),
                                     *(["activities"] if "activities" in p.carried else []),
                                     "published_at", "content_id"],
            "sortableAttributes": ["published_at", "start_pos"],
            # ONE searchable field: Meilisearch counts a term found in ANY searchable
            # attribute, so a title there lets a query match half in the speech and half
            # in the title. Titles are searched by `/content`.
            "searchableAttributes": [p.text],
            # whole words only: the default prefix-matches the last query term, so
            # "Dan" would match "dangerous"
            "prefixSearch": "disabled",
            # EMPTY on purpose: a stop word list on the index also strips those words
            # from a PHRASE query, so `exact` would stop demanding the phrase. Stop words
            # are dropped client-side by `search_terms` in `query` instead.
            "stopWords": [],
        }))

    def drop(self) -> None:
        # Waited: otherwise _ensure_index still sees the old index, skips creation,
        # and the primary key is lost when the deletion lands.
        try:
            self._wait(self._call("DELETE", f"/indexes/{self.index}"))
        except RuntimeError:
            pass
        self._ensure_index()

    def rebuild(self, documents) -> int:
        self.drop()
        return self.upsert(documents)

    def upsert(self, documents) -> int:
        """Returns documents Meilisearch confirmed, not documents posted."""
        n, batch = 0, []
        for d in documents:
            batch.append(d)
            if len(batch) >= 10000:
                self._wait(self._call(
                    "POST", f"/indexes/{self.index}/documents", batch))
                n += len(batch)
                batch = []
        if batch:
            self._wait(self._call(
                "POST", f"/indexes/{self.index}/documents", batch))
            n += len(batch)
        return n

    def documents(self, ids) -> dict[int, dict]:
        """By primary key, one round trip, via `documents/fetch` (Meilisearch >= 1.12),
        not a filter: the key is not a filterable attribute."""
        wanted = [int(i) for i in ids]
        if not wanted:
            return {}
        p = self.projection
        out: dict[int, dict] = {}
        for i in range(0, len(wanted), 1000):
            try:
                res = self._call("POST", f"/indexes/{self.index}/documents/fetch",
                                 {"ids": wanted[i:i + 1000], "limit": 1000})
            except RuntimeError as exc:
                if not _missing_index(exc):
                    raise
                self._ensure_index()
                return {}
            for d in res.get("results", []):
                if d.get(p.key) is not None:
                    out[int(d[p.key])] = d
        return out

    def delete_content(self, content_id: int) -> None:
        # waited: the next upsert must not race a pending deletion
        self._ensure_index()
        self._wait(self._call("POST", f"/indexes/{self.index}/documents/delete",
                              {"filter": f"content_id = {int(content_id)}"}))

    def query(self, text: str, filters: dict | None = None,
              limit: int = 20, mode: str = "words") -> list[SearchHit]:
        p = self.projection
        filters = filters or {}
        clauses = []
        # escape quotes: a filter value is a quoted literal on a public route
        lit = lambda v: '"' + str(v).replace("\\", "\\\\").replace('"', '\\"') + '"'  # noqa: E731
        if filters.get("speaker"):
            if not p.person:
                # nobody is in this kind of document: an honest empty answer, not an unfiltered one
                return []
            # `IN` for a list; a bare string keeps `=`.
            who = filters["speaker"]
            names = list(who) if isinstance(who, (list, tuple, set)) else [who]
            lst = f'[{", ".join(lit(w) for w in names)}]'
            # heard is the person field; on camera is `seen`, which only some
            # projections carry: without it `seen` answers nothing, `either` heard only
            via = filters.get("via") or "heard"
            has_seen = "seen" in p.carried
            if via == "seen":
                if not has_seen:
                    return []
                clauses.append(f'seen IN {lst}')
            elif via == "either" and has_seen:
                clauses.append(f'({p.person} IN {lst} OR seen IN {lst})')
            elif len(names) == 1 and not isinstance(who, (list, tuple, set)):
                clauses.append(f'{p.person} = {lit(names[0])}')
            else:
                clauses.append(f'{p.person} IN {lst}')
        if filters.get("activities"):
            # a projection without labels holds none of them
            if "activities" not in p.carried:
                return []
            clauses.append(f'activities IN [{", ".join(lit(t) for t in filters["activities"])}]')
        if filters.get("year_from"):
            clauses.append(f'published_at >= {lit(f"{filters["year_from"]}-01-01")}')
        if filters.get("year_to"):
            clauses.append(f'published_at <= {lit(f"{filters["year_to"]}-12-31")}')

        # matchingStrategy "all": the default "last" DROPS trailing query words
        # until something matches.
        q = f'"{text}"' if mode == "exact" else " ".join(search_terms(text, mode))
        payload = {"q": q, "limit": limit, "showRankingScore": True,
                   "matchingStrategy": "all"}
        if clauses:
            payload["filter"] = " AND ".join(clauses)
        try:
            res = self._call("POST", f"/indexes/{self.index}/search", payload)
        except RuntimeError as exc:
            if not _missing_index(exc):
                raise
            # The index can be deleted under a running service (a rebuild with a new
            # primary key); a public route must not 500 for it.
            self._ensure_index()
            return []
        return [SearchHit(
            content_id=h.get("content_id"), observation_id=h.get("observation_id"),
            text=h.get(p.text, ""), start_pos=h.get("start_pos") or 0.0,
            score=h.get("_rankingScore", 1.0), entity_name=h.get("speaker"),
            content_title=h.get("content_title"),
            published_at=h.get("published_at"),
            fields=h) for h in res.get("hits", [])]


def build(cfg, workspace: str, db_path: str,
          projection: Projection = SEGMENTS):
    """Return whichever backend config asks for, over one projection. `search.index`
    names the SEGMENTS index; other projections are named for what they hold."""
    if cfg.search.backend == "meilisearch":
        name = cfg.search.index if projection == SEGMENTS else projection.name
        return MeiliSearchIndex(cfg.search.url, cfg.search.api_key,
                                name, workspace, projection)
    from .search_fts import FtsSearchIndex
    return FtsSearchIndex(db_path, workspace, projection)
