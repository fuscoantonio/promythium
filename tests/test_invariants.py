"""Invariants that hold for EVERY stage and store method, written as properties
of the system so a stage added later is covered without a new test.

    ./venv/bin/python tests/test_invariants.py

Not mechanizable, kept as a review checklist: what a human is shown must be
what the system used (a review UI showing a timestamp when the system clustered
a crop lets a person confirm the wrong thing); a dependency that keeps working
but much slower, or a pin that install changed, must be asserted at startup.
"""
import ast
import inspect
import pathlib
import re as _re
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from src import config as config_mod  # noqa: E402
from src import migrations as migrations_mod  # noqa: E402
from src import schema as schema_mod  # noqa: E402
from src.adapters.sqlite_store import SqliteStore, _decode_vec  # noqa: E402
from src.scheduler import (BY_CAPABILITY, DERIVATIONS, ENGINE,  # noqa: E402
                           LEDGER_SCOPE, RETENTION)
from src.ports import Store  # noqa: E402

PASS = FAIL = 0
SRC = pathlib.Path(__file__).resolve().parents[1] / "src"


def check(name, ok, detail=""):
    global PASS, FAIL
    if ok:
        PASS += 1
    else:
        FAIL += 1
        print(f"  FAIL {name}")
        if detail:
            print(f"       {detail}")


def _public(obj):
    return {n for n, _ in inspect.getmembers(obj, predicate=inspect.isfunction)
            if not n.startswith("_")}


drift = _public(Store) ^ _public(SqliteStore)
check("protocol and implementation declare the same methods", not drift, sorted(drift))

# Checked by PARSING rather than importing, so it still runs without psycopg.
def _is_property(node):
    """@property and its .setter/.getter: `_public` (inspect.isfunction) does
    not see properties, so parsing must skip them too or the two halves
    disagree about what a declared method is."""
    for d in node.decorator_list:
        if isinstance(d, ast.Name) and d.id == "property":
            return True
        if isinstance(d, ast.Attribute) and d.attr in ("setter", "getter"):
            return True
    return False


def _defs(path):
    return {n.name for n in ast.walk(ast.parse(pathlib.Path(path).read_text()))
            if isinstance(n, ast.FunctionDef) and not n.name.startswith("_")
            and not _is_property(n)}


_pg = SRC / "adapters" / "postgres_store.py"
if _pg.exists():
    pg_only = _defs(_pg) - _public(Store) - {"reset_schema"}
    missing = _public(Store) - _defs(_pg)
    check("PostgresStore declares every protocol method", not missing, sorted(missing))
    check("PostgresStore declares nothing the protocol lacks", not pg_only,
          sorted(pg_only))

    def _tables(text):
        out = {}
        for tbl, body in re.findall(
                r"CREATE TABLE IF NOT EXISTS (\w+)\((.*?)\n\);", text, re.S):
            cols = set()
            for line in body.splitlines():
                line = re.sub(r"--.*", "", line).strip().rstrip(",")
                m = re.match(r"^(\w+)\s+\w", line)
                if m and m.group(1).upper() not in ("UNIQUE", "CHECK", "PRIMARY",
                                                    "FOREIGN", "CONSTRAINT"):
                    cols.add(m.group(1))
            out[tbl] = cols
        return out

    # Up section only: Down is full of DROP TABLE.
    def _ddl(path):
        text = pathlib.Path(path).read_text()
        return _tables(text.split("-- +goose Down")[0])

    # Per dialect, per file: every table (and column) the Up creates, the Down
    # drops.
    for _dialect in ("postgres", "sqlite"):
        _files = sorted((SRC.parent / "db" / "migrations" / _dialect).glob("*.sql"))
        for _i, _mig in enumerate(_files):
            _up, _, _down = _mig.read_text().partition("-- +goose Down")
            _made = set(re.findall(r"CREATE TABLE IF NOT EXISTS (\w+)", _up))
            _dropped = set(re.findall(r"DROP TABLE IF EXISTS (\w+)", _down))
            # `IF NOT EXISTS` / `IF EXISTS` are optional: SQLite has neither.
            _added = set(re.findall(
                r"ADD COLUMN (?:IF NOT EXISTS )?(\w+)", _up, re.I))
            _removed = set(re.findall(
                r"DROP COLUMN (?:IF EXISTS )?(\w+)", _down, re.I))
            # Empty-parse guard: the initial file has >= 10 tables, a later one
            # touches at least a table or a column.
            _floor = len(_made) >= 10 if _i == 0 else bool(_made or _added)
            check(f"{_dialect}/{_mig.name}: every table the Up creates, the Down drops",
                  _floor and not (_made - _dropped) and not (_added - _removed),
                  f"created={len(_made)} undropped={sorted(_made - _dropped)} "
                  f"added={sorted(_added)} unremoved={sorted(_added - _removed)}")

    lite = _tables(migrations_mod.schema_sql("sqlite"))
    pg = _tables(migrations_mod.schema_sql("postgres"))

    # An empty parse is a FAILURE, or "the dialects agree" and "read nothing"
    # look the same.
    check("the parity check actually read some DDL",
          len(lite) >= 10 and len(pg) >= 10, f"sqlite={len(lite)} pg={len(pg)}")
    check("both schemas define the same tables",
          sorted(lite) == sorted(pg), (sorted(set(lite) ^ set(pg))))
    col_drift = {t: sorted(lite[t] ^ pg[t]) for t in lite if t in pg and lite[t] != pg[t]}
    check("both schemas define the same columns", not col_drift, col_drift)

    def _indexes(text):
        # Strip SQL comments FIRST, or a commented-out CREATE INDEX counts.
        live = "\n".join(re.sub(r"--.*", "", line) for line in text.splitlines())
        return {m.group(1) for m in re.finditer(
            r"CREATE (?:UNIQUE )?INDEX (?:IF NOT EXISTS )?(\w+)", live)}

    li = _indexes(migrations_mod.schema_sql("sqlite"))
    pi = _indexes(migrations_mod.schema_sql("postgres"))
    check("the index parity check actually read some indexes",
          len(li) >= 8 and len(pi) >= 8, f"sqlite={len(li)} pg={len(pi)}")
    # An index one dialect cannot express is named HERE with the reason, so a
    # deliberate difference and a forgotten one cannot look alike.
    DIALECT_ONLY = {
        "idx_observation_speech_text_trgm": "postgres: pg_trgm GIN; sqlite answers by FTS5",
        "idx_observation_reading_text_trgm": "postgres: pg_trgm GIN; sqlite answers by FTS5",
        "idx_observation_onscreen_text_trgm": "postgres: pg_trgm GIN; sqlite answers by FTS5",
    }
    check("both schemas declare the same indexes, bar the ones named as dialect-specific",
          sorted(li ^ pi) == sorted(DIALECT_ONLY), sorted((li ^ pi) ^ set(DIALECT_ONLY)))
    check("every index named as dialect-specific actually exists in exactly one dialect",
          all((n in li) != (n in pi) for n in DIALECT_ONLY), sorted(DIALECT_ONLY))

    # The CHECK must exist in BOTH dialects with the same vocabulary: a status
    # legal in one and not the other is a migration that fails halfway.
    def _status_vocab(text):
        m = re.search(r"status\s+TEXT NOT NULL CHECK \(status IN \(([^)]*)\)\)", text)
        return sorted(v.strip().strip("'") for v in m.group(1).split(",")) if m else []

    _lite_v = _status_vocab(migrations_mod.schema_sql("sqlite"))
    _pg_v = _status_vocab(migrations_mod.schema_sql("postgres"))
    _want_v = ["done", "failed", "running"]
    check("run.status is a closed vocabulary, in both dialects",
          _lite_v == _want_v and _pg_v == _want_v,
          f"sqlite={_lite_v} pg={_pg_v}")
    # A CHECK that forbids a status the store emits is worse than none.
    _written = set()
    for _f in ("sqlite_store.py", "postgres_store.py"):
        _t = (SRC / "adapters" / _f).read_text()
        _written |= set(re.findall(r"status\s*=\s*'([a-z]+)'", _t))
        _written |= set(re.findall(r"VALUES\([^)]*'(running|done|failed)'", _t))
    _stray = sorted(_written - set(_lite_v))
    check("every status the store writes is in the vocabulary", not _stray,
          f"written but not permitted: {_stray}")

import src.stages  # noqa: E402
from src.stages import PAYLOADS, PERSISTS, REGISTRY  # noqa: E402

_host_stages = {w.stage for w in (*DERIVATIONS, RETENTION)}
missing = sorted(_host_stages - set(REGISTRY))
check("every derivation and retention has an executor", not missing, missing)

orphan = sorted(set(REGISTRY) - _host_stages)
check("every executor is declared host work", not orphan, orphan)

# A posted result with no persist is accepted, dropped, and recorded done.
_caps = set(BY_CAPABILITY)
_no_persist = sorted(_caps - set(PERSISTS))
check("every capability has a persist", not _no_persist, _no_persist)
_orphan_persist = sorted(set(PERSISTS) - _caps)
check("every persist is a declared capability", not _orphan_persist,
      _orphan_persist)
_payload_caps = {e.capability for e in ENGINE if e.input != "media"}
_no_payload = sorted(_payload_caps - set(PAYLOADS))
check("every payload capability has a payload builder", not _no_payload,
      _no_payload)
_stray_payload = sorted(set(PAYLOADS) - _payload_caps)
check("no media capability grew a payload builder", not _stray_payload,
      _stray_payload)

# Nothing in stages/ may call an engine: a persist turns posted data into rows,
# an executor derives from the store.
_STAGE_DIR = SRC / "stages"
_engine_callers = []
_scanned = 0
for _f in sorted(_STAGE_DIR.glob("*.py")):
    if _f.stem in ("base", "__init__"):
        continue
    _scanned += 1
    if re.search(r"ctx\.engine\.|engine\.extract\(|engine\.transcribe\(",
                 _f.read_text()):
        _engine_callers.append(_f.stem)
check("nothing under stages/ calls an engine", not _engine_callers,
      _engine_callers)
check("the engine-call scan actually read the stage files", _scanned >= 15,
      f"scanned only {_scanned}")

# A capability no engine can serve would be dispatched and never claimed. The
# extras below are not in EXTRACTABLE because their input is host-derived (text,
# spans, readings), so each is served through its own engine route instead of
# an extraction pass over raw media.
from promythium_engine.core import EXTRACTABLE  # noqa: E402

_servable = set(EXTRACTABLE) | {"text_vectors", "readings", "section_vectors",
                                "section_activities", "content_summaries",
                                # through the engine's moment_traits route, a stretch or a page at a time (#49)
                                "trait_findings"}

# The processing contract: every unit is idempotent (no stacked duplicates),
# resumable (expensive work asks only for what is NOT done), loud (a pass that
# produced nothing does not report success) and ordered (completing paid work
# drains before starting new work). The structural parts are checked here.
from src import scheduler as _sched608  # noqa: E402
from src.stages import PAYLOADS, PERSISTS  # noqa: E402

_payload_caps = {e.capability for e in _sched608.ENGINE
                 if e.input != "media"}
_no_builder = sorted(_payload_caps - set(PAYLOADS))
_no_persist = sorted(_payload_caps - set(PERSISTS))
# A store-derived capability with no builder dispatches an empty job forever.
check("every store-derived capability builds a payload", not _no_builder,
      _no_builder)
check("and every capability persists its result", not _no_persist, _no_persist)
check("what is already paid for is embedded before more is read",
      _sched608._CAP_ORDER["section_vectors"]
      < _sched608._CAP_ORDER["readings"], True)
# Readings and labels spend the same daily request cap: readings drain first.
check("a reading is bought before a label for it",
      _sched608._CAP_ORDER["readings"] < _sched608._CAP_ORDER["section_activities"], True)
check("a reading is bought before a summary made of it",
      _sched608._CAP_ORDER["readings"] < _sched608._CAP_ORDER["content_summaries"], True)
check("...and a label before a summary",
      _sched608._CAP_ORDER["section_activities"] < _sched608._CAP_ORDER["content_summaries"], True)
_unservable = sorted(_caps - _servable)
check("every declared capability is one an engine can serve", not _unservable,
      f"declared but unservable: {_unservable}")

# config.yaml holds default FUNCTIONALITY PARAMETERS and no specific DATA, and
# every one of them is reachable from outside the container.
import yaml as _yaml_cfg  # noqa: E402

_CFG_PATH = pathlib.Path(__file__).resolve().parents[1] / "config.yaml"
_cfg_raw = _yaml_cfg.safe_load(_CFG_PATH.read_text()) or {}


def _cfg_leaves(d, path=()):
    for k, v in (d or {}).items():
        if isinstance(v, dict):
            yield from _cfg_leaves(v, path + (k,))
        else:
            yield path + (k,), v


_cfg_all = list(_cfg_leaves(_cfg_raw))
check("the config check actually read the file", len(_cfg_all) > 50,
      f"only {len(_cfg_all)} leaves")

_forbidden = sorted(s for s in ("workspace", "app", "canon") if s in _cfg_raw)
check("config.yaml declares no tenant or branding section", not _forbidden,
      _forbidden)
check("config.yaml names no source to draw content from",
      "channels" not in str(_cfg_raw), "a source list survives in config")
_homey = sorted(".".join(p) for p, v in _cfg_all
                if isinstance(v, str) and ("/home/" in v or "/Users/" in v))
check("config.yaml holds no absolute path into a home directory", not _homey,
      _homey)

# Probed by actually loading with the env var set, not by reading the mapping.
_unreachable = []
for _path, _ in _cfg_all:
    _var = config_mod.ENV_PREFIX + "_".join(_path).upper()
    _probe = config_mod._apply_env(
        _yaml_cfg.safe_load(_CFG_PATH.read_text()), {_var: "ZZPROBE"})
    _cur = _probe
    for _p in _path:
        _cur = _cur.get(_p) if isinstance(_cur, dict) else None
    if _cur != "ZZPROBE":
        _unreachable.append(".".join(_path) + f" ({_var})")
check("every config parameter is overridable from outside the container",
      not _unreachable, _unreachable)

# The loop above only sees keys the file DECLARES; a key the code reads and the
# file never declares is just as unreachable, since `_apply_env` overrides only
# declared keys. Section names count as declared.
_declared_names = set()
for _p, _v in _cfg_all:
    _declared_names.update(_p)


def _sections(node, out):
    if isinstance(node, dict):
        for _k, _v in node.items():
            out.add(_k)
            _sections(_v, out)
    return out


_declared_names |= _sections(_yaml_cfg.safe_load(_CFG_PATH.read_text()), set())
_asked: dict = {}
for _mod in sorted(SRC.rglob("*.py")):
    for _m in re.finditer(
            r'(?:cfg|config|section|self\.cfg)\.get\(\s*["\']'
            r'([a-z_][a-z0-9_]*)["\']', _mod.read_text()):
        _asked.setdefault(_m.group(1), set()).add(_mod.name)
_undeclared = sorted(f"{k} ({', '.join(sorted(v))})"
                     for k, v in _asked.items() if k not in _declared_names)
check("every config key the code reads is declared in config.yaml",
      not _undeclared, _undeclared)


# The file is the schema: a variable naming nothing invents no key.
_typo = config_mod._apply_env(
    _yaml_cfg.safe_load(_CFG_PATH.read_text()),
    {config_mod.ENV_PREFIX + "STORE_NOSUCHKEY": "x"})
check("a typo'd variable invents no config key",
      "nosuchkey" not in _typo.get("store", {}), _typo.get("store"))


cfg = config_mod.load(None)
sections = set(cfg.raw) if hasattr(cfg, "raw") else set()
if sections:
    code = "\n".join(p.read_text() for p in SRC.rglob("*.py"))
    unread = sorted(s for s in sections
                    if f'section("{s}")' not in code and f"cfg.{s}" not in code
                    and f'"{s}"' not in code)
    check("every config section is read by some module", not unread, unread)



# The workspace copier iterates TABLES, so a table missing from it copies zero
# rows and every workspace move silently loses it.
from src import migrate as migrate_mod  # noqa: E402

_schema_tables = set(re.findall(r"CREATE TABLE IF NOT EXISTS (\w+)\(",
                                schema_mod.SCHEMA))
_copied = {name for name, _ in migrate_mod.TABLES}
# Minus the tables `migrate.py` names as runtime state rather than content.
_uncopied = sorted(_schema_tables - _copied - migrate_mod.NOT_WORKSPACE_CONTENT)
_unscoped_copy = sorted(_copied - set(migrate_mod.SCOPED))
check("the workspace copier carries every table in the schema", not _uncopied,
      _uncopied)
check("and has a scoped read for each of them", not _unscoped_copy,
      _unscoped_copy)
check("the table check actually read a schema", len(_schema_tables) > 8,
      len(_schema_tables))


# cluster_id values are allocated per modality and COLLIDE across them.
# The SQL is read via the AST: Python folds adjacent literals into one constant,
# so it hands over each complete statement and nothing else (scanning source
# text splits queries or picks up words from the signature).
import ast  # noqa: E402

store_ast = ast.parse((SRC / "adapters" / "sqlite_store.py").read_text())
queries = []
for node in ast.walk(store_ast):
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
            and node.func.attr in ("execute", "executemany") and node.args:
        arg = node.args[0]
        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
            queries.append(arg.value)
        elif isinstance(arg, ast.JoinedStr):            # f-string
            queries.append("".join(v.value for v in arg.values
                                   if isinstance(v, ast.Constant)))

check("the AST scan actually found the store's SQL", len(queries) > 20,
      f"only {len(queries)} statements")

unscoped = []
for q in queries:
    low = " ".join(q.split()).lower()
    if re.search(r"cluster_id\s*=\s*\?", low) and "modality" not in low:
        unscoped.append(low[:78])
check("no SQL keys on cluster_id without constraining modality",
      not unscoped, unscoped)


# SQLite plans from the SCHEMA, not from data, so no corpus is needed: a scan
# here means no usable index EXISTS. This asserts "some index applies", not "the
# best index applies"; a read can get much worse while staying green.
import sqlite3  # noqa: E402
import tempfile  # noqa: E402

FULL_EXPORTS = (
    # rebuilding the search index legitimately reads every segment in the workspace
    "AS content_title, c.published_at, c.external_id",
    # what a workspace CONTAINS is a rollup; no index answers it
    "inventory: whole-workspace rollup",
    # the one read that is meant to see past the workspace it is scoped to
    "unscoped: every workspace",
)

# Re-extracted: `queries` above DROPS f-string holes, which leaves SQL that
# cannot be planned.
with_holes = []
for node in ast.walk(store_ast):
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
            and node.func.attr in ("execute", "executemany") and node.args:
        arg = node.args[0]
        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
            with_holes.append(arg.value)
        elif isinstance(arg, ast.JoinedStr):
            with_holes.append("".join(
                v.value if isinstance(v, ast.Constant) else "{}" for v in arg.values))

with tempfile.TemporaryDirectory() as tmp:
    from src import schema as _schema
    probe_conn = _schema.connect(str(pathlib.Path(tmp) / "plan.db"))
    _tables = {r[0] for r in probe_conn.execute(
        "SELECT name FROM sqlite_master WHERE type IN ('table','view')")}
    scanned, unplannable = [], []
    reads = 0
    for q in with_holes:
        flat = " ".join(q.split())
        if not re.match(r"(SELECT|WITH)", flat, re.I):
            continue
        reads += 1
        if any(marker in flat for marker in FULL_EXPORTS):
            continue
        # f-string holes are an IN-list of placeholders, a boolean joiner, or
        # an optional clause spliced in whole: try all three.
        for filler in ("?", " OR ", ""):
            probe = re.sub(r"\{[^}]*\}", filler, flat)
            try:
                plan = [r[3] for r in probe_conn.execute(
                    "EXPLAIN QUERY PLAN " + probe, tuple([1] * probe.count("?")))]
                break
            except sqlite3.Error:
                plan = None
        if plan is None:
            unplannable.append(flat[:70])
            continue
        # Only a scan of a real TABLE counts: "SCAN CONSTANT ROW" is a FROM-less
        # SELECT, and a "CO-ROUTINE x" / "MATERIALIZE x" is walked as "SCAN x"
        # while its own table access is checked separately.
        derived = {m.group(2) for m in
                   (re.match(r"(CO-ROUTINE|MATERIALIZE) (.+)", p) for p in plan)
                   if m}
        # A scanned NAME that is not a table is an alias of a derived row.
        hits = [p for p in plan
                if p.startswith("SCAN")
                and p != "SCAN CONSTANT ROW"
                and p[len("SCAN "):] not in derived
                and p[len("SCAN "):].split()[0] in _tables]
        if hits:
            scanned.append(f"{hits[0][:44]} <- {flat[:60]}")
    probe_conn.close()

check("the plan check actually read the store's queries", reads > 15, f"only {reads}")
check("no store read falls back to a full table scan", not scanned, scanned)
check("every store read could be planned", not unplannable, unplannable)


WRITES = ("add_assertions", "add_embeddings")
CLEARS = ("clear_assertions", "clear_segment_embeddings",
          "clear_observation_embeddings", "clear_entity_embeddings",
          "clear_reading_embeddings",
          "replace_observations", "replace_segments")
offenders = []
for path in sorted((SRC / "stages").glob("*.py")):
    text = path.read_text()
    if any(w in text for w in WRITES) and not any(c in text for c in CLEARS):
        offenders.append(path.name)
check("every stage that writes rows clears its previous output first",
      not offenders, offenders)


# Only the store knows the stored vector width. Any *_store.py under adapters/
# may decode; media.py handles raw frames, not vectors.
callers = []
for path in sorted(SRC.rglob("*.py")):
    is_store = path.parent.name == "adapters" and path.name.endswith("_store.py")
    if is_store or path.name == "media.py":
        continue
    if "frombuffer" in path.read_text():
        callers.append(path.name)
check("no module outside a store adapter decodes vector bytes", not callers, callers)

# link_words_to_segments seeks BACKWARDS from the word's midpoint, which is only
# safe because segments do not overlap. Words at the START and END of the
# timeline are where a direction bug would show first.
with tempfile.TemporaryDirectory() as _tmp:
    _st = SqliteStore(str(pathlib.Path(_tmp) / "link.db"), workspace="t",
                      workspace_name="T")
    _cid = _st.conn.execute(
        "INSERT INTO content(workspace_id,type,external_id,title) "
        "VALUES(1,'episode','v','E')").lastrowid
    _run = _st.start_run("transcribe", _cid)
    _st.conn.executemany(
        "INSERT INTO observation(workspace_id,content_id,locator_type,start_pos,"
        "end_pos,modality,evidence_type,text,produced_by_run_id)"
        " VALUES(1,?, 'seconds',?,?,'speech','segment',?,?)",
        [(_cid, i * 10.0, i * 10.0 + 9.9, f"s{i}", _run) for i in range(100)])
    _st.replace_words(_cid, [(1.0, 1.4, "early", 0.9),
                             (995.0, 995.4, "late", 0.9),
                             (9999.0, 9999.4, "orphan", 0.9)], _run)
    _st.link_words_to_segments(_cid)
    _linked = {t: sid for _, _, t, sid in _st.conn.execute(
        "SELECT start_s, end_s, token, observation_id FROM word "
        "WHERE content_id=?", (_cid,))}
    _seg_of = {r[0]: r[1] for r in _st.conn.execute(
        "SELECT id, start_pos FROM observation"
        " WHERE modality='speech' AND content_id=?", (_cid,))}
    check("a word at the start links to its containing segment",
          _seg_of.get(_linked["early"]) == 0.0, _seg_of.get(_linked["early"]))
    check("a word at the end links to its containing segment",
          _seg_of.get(_linked["late"]) == 990.0, _seg_of.get(_linked["late"]))
    check("a word outside every segment stays unlinked",
          _linked["orphan"] is None, _linked["orphan"])
    _st.close()


# A WHOLE-ARCHIVE STAGE IS A PURE FUNCTION OF THE ARCHIVE: running it once at
# the end must give exactly what running it after every episode gives, which
# is what makes deferring it (`corpus_settle`) safe.
#
# The fixture is a REACTION SHOT: in ep1 Carol's face is on screen while Ann
# talks, so ep1 alone names the face Ann; ep2 adds Carol speaking on camera.
# A stage carrying its previous answer forward keeps the wrong name. Faces
# x/y/z exercise clustering: complete linkage admits a cluster only if EVERY
# pair is within the cut, so a face arriving later (z) can forbid a merge the
# earlier faces allowed (x, y).
from src.models import Content as _Content, Embedding as _Emb  # noqa: E402
from src.models import Assertion as _Assn, Observation as _Obs  # noqa: E402
from src.stages.base import StageContext as _Ctx  # noqa: E402
from src.stages import cluster as _cluster_mod  # noqa: E402
from src.stages import link_identities as _li_mod  # noqa: E402

_FACE_VEC = {"ann":   (1, 0, 0, 0, 0, 0),    "bob": (0, 1, 0, 0, 0, 0),
             "carol": (0, 0, 1, 0, 0, 0),    "dan": (0, 0, 0, 1, 0, 0),
             "x": (0, 0, 0, 0, 1.0, 0.0),    "y": (0, 0, 0, 0, 0.4, 0.9165),
             "z": (0, 0, 0, 0, 0.5, -0.8660)}
#: ep1: Carol is on screen alone through Ann's speech and never speaks. x and
#: y sit after all speech, so they only exercise the clustering.
_EP1 = ("ep1", [("ann", 0, 90), ("carol", 100, 190), ("bob", 200, 290),
                ("x", 400, 490), ("y", 500, 590)],
        [("ann", 0, 190), ("bob", 200, 290)])
#: ep2: Carol on camera while she herself speaks.
_EP2 = ("ep2", [("carol", 0, 300), ("dan", 400, 490), ("z", 600, 690)],
        [("carol", 0, 300), ("dan", 400, 490)])


def _seed(store, ext, faces, speech):
    cid = store.upsert_content(_Content(id=None, type="episode",
                                        external_id=ext, title=ext))
    run = store.start_run("seed-face-" + ext, cid)
    ids = store.replace_observations(cid, [
        _Obs(id=None, content_id=cid, locator_type="seconds", start_pos=t0,
             end_pos=t1, modality="face", evidence_type="face_track",
             local_label="f%d" % i, locator={"bbox": [0, 0, 200, 200]},
             produced_by_run_id=run)
        for i, (_w, t0, t1) in enumerate(faces)], modality="face", run_id=run)
    store.add_embeddings([
        _Emb(id=None, modality="face", model="t", dim=6,
             vec=np.asarray(_FACE_VEC[w], dtype=np.float32).tobytes(),
             observation_id=oid, produced_by_run_id=run)
        for oid, (w, _a, _b) in zip(ids, faces)])
    # attribution is asserted on `speech`, which is what entity_spans reads
    run = store.start_run("seed-speech-" + ext, cid)
    sids = store.replace_observations(cid, [
        _Obs(id=None, content_id=cid, locator_type="seconds", start_pos=t0,
             end_pos=t1, modality="speech", evidence_type="segment", text=w,
             produced_by_run_id=run)
        for w, t0, t1 in speech], modality="speech", run_id=run)
    store.add_assertions([
        _Assn(id=None, observation_id=sid, entity_id=store.entity_id(w.title()),
              role="speaker", method="human", confidence=1.0,
              needs_review=False, produced_by_run_id=run)
        for sid, (w, _a, _b) in zip(sids, speech)])


def _corpus_state(store):
    """Everything those stages write. Cluster ids are arbitrary, so the
    PARTITION they induce is what is compared."""
    groups = {}
    for o, _v in store.iter_observations(modality="face"):
        groups.setdefault(o.cluster_id, set()).add((o.content_id, o.local_label))
    names = store.entity_names()
    named = sorted(
        (o.content_id, o.local_label, names.get(r["entity_id"]))
        for o, _v in store.iter_observations(modality="face")
        for r in store.conn.execute(
            "SELECT entity_id FROM assertion WHERE observation_id=?"
            " AND method='cross_modal'", (o.id,)))
    return sorted(tuple(sorted(g)) for g in groups.values()), named


def _derived(tmp, name, *steps):
    """`steps` is (episode, run the corpus stages after it?)."""
    st = SqliteStore(str(pathlib.Path(tmp) / (name + ".db")), workspace="t",
                     workspace_name="T")
    for n, (ep, run_now) in enumerate(steps):
        _seed(st, *ep)
        if run_now:
            for tag, stage in (("cluster_faces", _cluster_mod.run_faces),
                               ("link_identities", _li_mod.run)):
                stage(_Ctx(store=st, cfg=cfg, log=lambda *_a: None,
                           run_id=st.start_run("%s-%d" % (tag, n))))
    out = _corpus_state(st)
    st.close()
    return out


with tempfile.TemporaryDirectory() as _tmp:
    _every = _derived(_tmp, "every", (_EP1, True), (_EP2, True))
    _once = _derived(_tmp, "once", (_EP1, False), (_EP2, True))
    # The fixture must EXERCISE both halves, or "identical" is two empty
    # answers agreeing.
    _parts, _names = _every
    check("the deferral fixture clustered a face across both episodes",
          any(len(g) > 1 for g in _parts), _parts)
    check("...and named faces from speech across the archive",
          len([n for _c, _l, n in _names if n]) == 5, _names)
    # the reaction shot: ep1's own evidence says Ann, the archive says Carol
    check("...including the face whose episode-local evidence is wrong",
          (1, "f1", "Carol") in _names, _names)
    check("deferring a whole-archive stage to the end changes nothing",
          _every == _once, "%r != %r" % (_every, _once))


# A CHEAP STAGE MAY NOT DESTROY A PAID ONE. Readings share
# `modality='analysis'` with other kinds, so a replace scoped by modality alone
# deletes them. Asserted on a real store: what matters is what the DELETE does.
with tempfile.TemporaryDirectory() as _tmp:
    _st = SqliteStore(str(pathlib.Path(_tmp) / "paid.db"), workspace="t",
                      workspace_name="T")
    _cid = _st.upsert_content(_Content(id=None, type="episode",
                                       external_id="paid", title="Paid"))
    _run = _st.start_run("readings", _cid)
    _st.replace_observations(_cid, [
        _Obs(id=None, content_id=_cid, locator_type="seconds", start_pos=i * 60.0,
             end_pos=i * 60.0 + 60, modality="analysis", evidence_type="reading",
             text="a paid reading", produced_by_run_id=_run)
        for i in range(5)], modality="analysis", evidence_type="reading", run_id=_run)
    _paid = lambda: _st.conn.execute(                      # noqa: E731
        "SELECT COUNT(*) c FROM observation WHERE evidence_type='reading'").fetchone()["c"]
    check("the paid-reading fixture wrote something to destroy", _paid() == 5, _paid())

    # exactly what stages/analyze.py does: several directives, one modality
    _run2 = _st.start_run("analyze", _cid)
    _st.replace_observations(_cid, [
        _Obs(id=None, content_id=_cid, locator_type="seconds", start_pos=0.0,
             end_pos=3600.0, modality="analysis", evidence_type=name,
             produced_by_run_id=_run2)
        for name in ("subjects", "claims")],
        modality="analysis", run_id=_run2,
        evidence_types={"subjects", "claims"})
    check("an analysis pass does not destroy the readings beside it",
          _paid() == 5, f"{_paid()} of 5 paid readings survived")
    _own = _st.conn.execute("SELECT COUNT(*) c FROM observation"
                            " WHERE evidence_type IN ('subjects','claims')").fetchone()["c"]
    check("...and it still replaces its OWN kinds rather than stacking them",
          _own == 2, _own)
    # The unscoped form still sweeps the modality: that is what it is FOR.
    _run3 = _st.start_run("readings-again", _cid)
    _st.replace_observations(_cid, [], modality="analysis",
                             evidence_type="reading", run_id=_run3)
    check("a caller that owns one kind can still replace exactly that kind",
          _paid() == 0, _paid())
    _st.close()


# SOURCE MATERIAL CANNOT BE UPLOADED TO THE PUBLIC BUCKET. `put_file` defaults
# to the public bucket (right for frames and crops), and forgetting is silent:
# the key is derivable from a public id. Asserted on the arguments, client
# stubbed.
from src import storage as _storage  # noqa: E402

_seen: list = []


class _FakeS3:
    def upload_file(self, path, bucket, key, **kw):
        _seen.append((bucket, key))


_real_s3, _real_bucket, _real_private = _storage._s3, _storage.bucket, _storage.private_bucket
_storage._s3 = lambda: _FakeS3()
_storage.bucket = lambda: "promythium-media"
_storage.private_bucket = lambda: "promythium-source"
try:
    with tempfile.TemporaryDirectory() as _tmp:
        _f = pathlib.Path(_tmp) / "x.opus"
        _f.write_bytes(b"not really audio")

        _refused = None
        try:
            _storage.put_file(_f, "audio/demo/vid.opus", content_type="audio/ogg")
        except ValueError as exc:
            _refused = str(exc)
        check("audio may not be uploaded to the public bucket by default",
              _refused is not None and "public bucket" in _refused, _refused)
        check("...and nothing was uploaded when it refused", _seen == [], _seen)

        _storage.put_file(_f, "audio/demo/vid.opus", content_type="audio/ogg",
                          to_bucket=_storage.private_bucket())
        check("...while the private bucket is accepted",
              _seen == [("promythium-source", "audio/demo/vid.opus")], _seen)

        # Derived pixels still default to public: that is what put_file is for.
        _seen.clear()
        _storage.put_file(_f, "frames/demo/vid/000001.jpg")
        check("a keyframe still goes to the public bucket with no argument",
              _seen == [("promythium-media", "frames/demo/vid/000001.jpg")], _seen)
finally:
    _storage._s3, _storage.bucket, _storage.private_bucket = _real_s3, _real_bucket, _real_private


v = np.linspace(-1, 1, 128).astype(np.float32)
f32 = _decode_vec(v.tobytes(), 128)
f16 = _decode_vec(v.astype(np.float16).tobytes(), 128)
check("vectors round-trip at both stored widths",
      f32.shape == (128,) and f16.shape == (128,)
      and f32.dtype == np.float32 and f16.dtype == np.float32
      and float(np.abs(f16 - v).max()) < 1e-3,
      f"fp32{f32.shape} fp16{f16.shape}")


# Reads documented as "one row per observation" must be exactly that, even when
# an observation carries more than one embedding.
import sqlite3  # noqa: E402
import tempfile  # noqa: E402

from src.models import Content, Embedding, Observation, Segment  # noqa: E402

with tempfile.TemporaryDirectory() as tmp:
    db = str(pathlib.Path(tmp) / "t.db")
    s = SqliteStore(db, workspace="t")
    cid = s.upsert_content(Content(id=None, type="episode", external_id="v",
                                   title="t", extent=10.0, extent_unit="seconds"))
    run = s.start_run("diarize", cid)
    oid = s.replace_observations(cid, [Observation(
        id=None, content_id=cid, locator_type="seconds", start_pos=0, end_pos=5,
        modality="voice", evidence_type="diarized_turn",
        produced_by_run_id=run)], modality="voice", run_id=run)[0]
    vec = np.ones(8, dtype=np.float32)
    for _ in range(3):                       # three vectors on ONE observation
        s.add_embeddings([Embedding(id=None, observation_id=oid, modality="voice",
                                    model="m", dim=8, vec=vec.tobytes(),
                                    produced_by_run_id=run)])
    s.finish_run(run)
    n_for = len(s.observations_for(cid, modality="voice", with_embedding=True))
    n_iter = sum(1 for _ in s.iter_observations(modality="voice", with_embedding=True))
    check("observations_for returns one row per observation", n_for == 1, f"got {n_for}")
    check("iter_observations returns one row per observation", n_iter == 1, f"got {n_iter}")

    # A segment carrying two text vectors would be ranked twice by semantic
    # search. A fresh claim: the run above is finished, and writes are fenced.
    trun = s.start_run("attribute", cid)
    sid = s.replace_segments(cid, [Segment(
        id=None, content_id=cid, locator_type="seconds", start_pos=0, end_pos=5,
        text="a sentence with meaning in it", produced_by_run_id=trun)],
        run_id=trun)[0]
    for model in ("old-encoder", "new-encoder"):
        s.add_embeddings([Embedding(id=None, observation_id=sid, modality="text",
                                    model=model, dim=8, vec=vec.tobytes(),
                                    produced_by_run_id=run)])
    n_vec = sum(1 for _ in s.iter_segment_vectors("text"))
    n_pinned = sum(1 for _ in s.iter_segment_vectors("text", model="old-encoder"))
    check("iter_segment_vectors returns one vector per segment", n_vec == 1, f"got {n_vec}")
    # Pinning to an encoder must not drop the segment because a NEWER row from
    # the other encoder won the dedup.
    check("pinning to an encoder keeps the segment", n_pinned == 1, f"got {n_pinned}")
    check("segment_vector_models reports what wrote them",
          sorted(s.segment_vector_models("text")) == [("new-encoder", 1), ("old-encoder", 1)],
          s.segment_vector_models("text"))
    s.close()

# A process that only plans, reports status or serves search must not need a
# GPU stack. `stages/__init__` imports every executor for registration, so one
# module-level `import torch` anywhere under it reaches the planner and the API.
HEAVY = {"torch", "transformers", "faster_whisper", "pyannote", "doctr",
         "insightface", "sentence_transformers",
         # GPU-stack companions CI does not install; onnxruntime would also
         # drag the ASR stack in
         "PIL", "timm", "batch_face", "speechbrain", "onnxruntime"}


def _names(path: pathlib.Path) -> tuple[str, str]:
    """-> (module name, the package a relative import counts up from).

    For a package's __init__, `from .x` means the package itself; for an
    ordinary module it means the package containing it.
    """
    parts = list(path.with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
        return ".".join(parts), ".".join(parts)
    return ".".join(parts), ".".join(parts[:-1])


def _module_level_imports(tree: ast.Module, pkg: str) -> set[str]:
    """Only what runs at import time: an import inside a function is how a
    stage is supposed to reach its model."""
    out = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            out.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = pkg.split(".")[:len(pkg.split(".")) - (node.level - 1)]
                if node.module:
                    out.add(".".join(base + [node.module]))
                else:
                    # `from . import a, b`: the submodules are the aliases
                    # (how stages/__init__ registers every executor)
                    out.update(".".join(base + [a.name]) for a in node.names)
            elif node.module:
                out.add(node.module.split(".")[0])
    return out


# The engine is its own installed package: read from wherever it is installed.
import importlib.util  # noqa: E402

_ENGINE_PKG = pathlib.Path(importlib.util.find_spec("promythium_engine").origin).parent
_trees, _pkgs = {}, {}
for _f in pathlib.Path("src").rglob("*.py"):
    _mod, _pkg = _names(_f)
    _trees[_mod] = ast.parse(_f.read_text())
    _pkgs[_mod] = _pkg
for _f in _ENGINE_PKG.rglob("*.py"):
    _mod, _pkg = _names(_f.relative_to(_ENGINE_PKG.parent))
    _trees[_mod] = ast.parse(_f.read_text())
    _pkgs[_mod] = _pkg

# Every engine module is a root: capabilities load lazily, so a walk from the
# package __init__ would never reach them.
_seen, _offenders = set(), []
_stack = ["src.stages"] + [m for m in _trees if m.startswith("promythium_engine")]
while _stack:
    _mod = _stack.pop()
    if _mod in _seen or _mod not in _trees:
        continue
    _seen.add(_mod)
    for _dep in _module_level_imports(_trees[_mod], _pkgs[_mod]):
        if _dep in HEAVY:
            _offenders.append(f"{_mod} imports {_dep} at module level")
        elif _dep.startswith("src") or _dep.startswith("promythium_engine"):
            _stack.append(_dep)

check("the stage registry imports without a GPU stack", not _offenders, _offenders)

import subprocess  # noqa: E402

# And actually importable with cv2 ABSENT, as in the api image. CI installs
# opencv, so only a subprocess that blocks it can tell.
_blocked = subprocess.run(
    [sys.executable, "-c",
     "import sys\n"
     "class Block:\n"
     "    def find_module(self, name, path=None):\n"
     "        return self if name.split('.')[0] == 'cv2' else None\n"
     "    def find_spec(self, name, path=None, target=None):\n"
     "        if name.split('.')[0] == 'cv2':\n"
     "            raise ImportError('cv2 is not installed here')\n"
     "        return None\n"
     "sys.meta_path.insert(0, Block())\n"
     "import src.workers, src.scheduler, src.dispatch, src.stages\n"
     "print(len(src.stages.REGISTRY) + len(src.stages.PERSISTS))\n"],
    capture_output=True, text=True)
check("the service's work modules import with cv2 absent",
      _blocked.returncode == 0,
      _blocked.stderr.strip().splitlines()[-1] if _blocked.stderr else "")
check("and the registries are populated without it",
      int(_blocked.stdout.strip() or 0) > 15, _blocked.stdout.strip())
check("the import walk actually reached the stage modules", len(_seen) > 12, len(_seen))



# The api image must encode a query: stored vectors are written elsewhere, but
# a search still embeds the query locally. This reads the DEFAULT build;
# ENCODER=0 drops the layer on purpose for a host forwarding to a remote engine.
_dockerfile = pathlib.Path("Dockerfile")
_all_dockerfiles = sorted(str(p) for p in pathlib.Path(".").rglob("*Dockerfile*")
                          if "node_modules" not in p.parts)
check("the image is built from one Dockerfile, at the root, and nothing else",
      _dockerfile.exists() and _all_dockerfiles == ["Dockerfile"], _all_dockerfiles)
if _dockerfile.exists():
    _installed = set(re.findall(r"-r (requirements/[\w.-]+\.txt)",
                                _dockerfile.read_text()))
    _packages = set()
    for _req in _installed:
        _path = pathlib.Path(_req)
        if _path.exists():
            for _line in _path.read_text().splitlines():
                _line = _line.split("#")[0].strip()
                if _line and not _line.startswith("-"):
                    _packages.add(re.split(r"[=<>\[]", _line)[0].lower())

    # what src.semantic reaches for when it encodes a query
    _needed = {"sentence-transformers", "torch", "numpy"}
    check("the api image installs what encoding a query needs",
          _needed <= _packages, sorted(_needed - _packages))
    check("the invariant actually read the image's requirements",
          len(_packages) > 3, sorted(_packages))


# A Dockerfile COPYing a missing path fails only when the image is built, and
# nothing here builds images.
_missing_copies = []
for _df in [pathlib.Path("Dockerfile")]:
    for _line in _df.read_text().splitlines():
        _m = re.match(r"\s*COPY\s+(?!--from)(.+)$", _line)
        if not _m:
            continue
        # last token is the destination inside the image
        for _src in _m.group(1).split()[:-1]:
            if _src.startswith("--") or "$" in _src or _src.endswith("*"):
                continue
            if not pathlib.Path(_src.rstrip("/")).exists():
                _missing_copies.append(f"{_df.name}: {_src}")

check("every path a Dockerfile copies exists", not _missing_copies, _missing_copies)
check("the copy check actually read the Dockerfile",
      sum(1 for l in _dockerfile.read_text().splitlines() if l.lstrip().startswith("COPY ")) >= 5, True)

# `images` builds what is here: a Dockerfile it misses never ships, and one it
# names that is gone fails only on the tag.
import yaml as _yaml_img  # noqa: E402
_img_matrix = _yaml_img.safe_load(pathlib.Path(".github/workflows/images.yml").read_text())[
    "jobs"]["build"]["strategy"]["matrix"]["include"]
_dockerfiles = ["Dockerfile"]
_img_built = sorted({m["dockerfile"] for m in _img_matrix})
check("images builds every Dockerfile here, and only ones that exist",
      _img_built == _dockerfiles, f"built {_img_built}, here {_dockerfiles}")


# The build context is the repo root, where data/ holds the media archive.
# CI cannot catch a missing exclusion: a fresh checkout has no data/.
_di = pathlib.Path(".dockerignore")
check("the build context has an ignore file", _di.exists(), str(_di))
if _di.exists():
    _ignore = [l.strip() for l in _di.read_text().splitlines()
               if l.strip() and not l.startswith("#")]
    _bare = {p.rstrip("/") for p in _ignore}
    _heavy = [d for d in ("data", "venv", ".git", "console/node_modules")
              if d not in _bare]
    check("the build context excludes the heavy directories", not _heavy, _heavy)

    # The other direction: excluding a path some image COPYs breaks that build.
    _shadowed = []
    for _df in [pathlib.Path("Dockerfile")]:
        for _m in re.finditer(r"^\s*COPY\s+(?!--from)(.+)$", _df.read_text(), re.M):
            for _src in _m.group(1).split()[:-1]:
                if _src.startswith("--") or "$" in _src:
                    continue
                _s = _src.rstrip("/")
                for _pat in _bare:
                    if _pat.startswith("!"):
                        continue
                    if _s == _pat or _s.startswith(_pat + "/"):
                        _shadowed.append(f"{_df.name}: {_src} by {_pat}")
    check("no image copies a path the build context excludes",
          not _shadowed, _shadowed)


# The example compose file builds the engine from its repository, at a tag it
# names itself: a second copy of the pin.
_compose = _yaml_img.safe_load(pathlib.Path("compose.yaml").read_text())
_engine_tag = _compose["services"]["engine"]["build"]["context"].rpartition("#")[2]
_pinned_tag = pathlib.Path("requirements/engine-package.txt").read_text().rstrip().rpartition("@")[2]
check("compose builds the engine at the tag the service pins",
      _engine_tag == _pinned_tag and _engine_tag.startswith("v"), (_engine_tag, _pinned_tag))

# A variable for a setting that does not exist is ignored in silence.
_example_vars = re.findall(r"^(?:# )?(PROMYTHIUM_[A-Z_]+)=", pathlib.Path(".env.example").read_text(), re.M)
_leaves = set()
def _walk_leaves(node, path):
    for k, v in node.items():
        if isinstance(v, dict) and v:
            _walk_leaves(v, path + [k])
        else:
            _leaves.add("_".join(["PROMYTHIUM", *path, k]).upper())
_walk_leaves(_yaml_img.safe_load(pathlib.Path("config.yaml").read_text()), [])
check(".env.example names only settings that exist",
      len(_example_vars) >= 6 and not set(_example_vars) - _leaves, sorted(set(_example_vars) - _leaves))


# CI and `make test` must run the SAME suites, and every suite named must exist.
_ci_path = pathlib.Path(".github/workflows/ci.yml")
_mk = pathlib.Path("Makefile")
if _ci_path.exists() and _mk.exists():
    _ci_suites = set(re.findall(r"python (tests/test_\w+\.py)",
                                _ci_path.read_text()))
    _mk_suites = set(re.findall(r"\$\(PY\) (tests/test_\w+\.py)",
                                _mk.read_text()))
    check("the suite lists were actually read",
          len(_ci_suites) >= 5 and len(_mk_suites) >= 5,
          f"ci={sorted(_ci_suites)} make={sorted(_mk_suites)}")
    check("ci and `make test` run the same suites",
          _ci_suites == _mk_suites,
          f"only in ci: {sorted(_ci_suites - _mk_suites)}; "
          f"only in make: {sorted(_mk_suites - _ci_suites)}")
    _absent = sorted(s for s in _ci_suites | _mk_suites
                     if not pathlib.Path(s).exists())
    check("every suite named by ci or make exists", not _absent, _absent)

# pip-audit runs file by file, so a new requirements layer is never scanned
# unless listed. Exempt: engine.txt is `-r` includes only, which --disable-pip
# silently ignores; engine-package.txt is a git pin. Comment lines are stripped, or a layer named only in a comment would
# read as covered.
_ci = pathlib.Path(".github/workflows/ci.yml")
_mk = pathlib.Path("Makefile")
_reqs = pathlib.Path("requirements")
if _ci.exists() and _reqs.is_dir():
    _ci_text = _ci.read_text()
    _sec = _ci_text[_ci_text.index("  sast:"):] if "  sast:" in _ci_text else ""
    _code = "\n".join(l for l in _sec.splitlines() if not l.lstrip().startswith("#"))
    _audited = set(re.findall(r"requirements/([\w.-]+)\.txt", _code))
    for _words in re.findall(r"for layer in ([^;]+); do", _code):
        _audited |= set(_words.split())
    _audited.discard("$layer")
    _unaudited = sorted({f.stem for f in _reqs.glob("*.txt")}
                        - _audited - {"engine", "engine-package"})
    check("every requirements layer is audited in ci", not _unaudited, _unaudited)
    check("the layer audit check read the workflow", len(_audited) >= 7,
          sorted(_audited))

# `make security` must pin the same scanners as CI, or a local pass proves
# nothing about CI.
if _ci.exists() and _mk.exists():
    _mk_text = _mk.read_text()
    _drifted = []
    for _name, _in_ci, _in_make in [
            ("semgrep", r"semgrep==([\d.]+)", r"SEMGREP_VERSION\s*\??=\s*([\d.]+)"),
            ("pip-audit", r"pip-audit==([\d.]+)", r"PIP_AUDIT_VERSION\s*\??=\s*([\d.]+)"),
            ("gitleaks", r"GITLEAKS_VERSION:\s*([\d.]+)", r"GITLEAKS_VERSION\s*\??=\s*([\d.]+)"),
            ("gitleaks sha256", r"GITLEAKS_SHA256:\s*(\w+)", r"GITLEAKS_SHA256\s*\??=\s*(\w+)"),
            ("pyflakes", r"pyflakes==([\d.]+)", r"PYFLAKES_VERSION\s*\??=\s*([\d.]+)")]:
        _a = re.search(_in_ci, _ci_text)
        _b = re.search(_in_make, _mk_text)
        if not _a or not _b or _a.group(1) != _b.group(1):
            _drifted.append(f"{_name}: ci={_a and _a.group(1)} "
                            f"make={_b and _b.group(1)}")
    check("make security and ci pin the same scanners", not _drifted, _drifted)


import subprocess  # noqa: E402
import base64  # noqa: E402
import yaml  # noqa: E402
# Every path is public through the tunnel, so /metrics must be gated. A missing
# file FAILS rather than silently skipping.
_api_src = pathlib.Path("src/service.py")
check("the /metrics check reads a file that exists", _api_src.exists(),
      str(_api_src))
if _api_src.exists():
    _text = _api_src.read_text()
    _m = re.search(r"@app\.get\(\"/metrics\"[^)]*\)", _text)
    check("the service exposes /metrics", bool(_m), "no /metrics route")
    if _m:
        # require_metrics, NOT require_admin: a scraper must not hold the token
        # that authorises every write route
        check("and /metrics is gated by its own key",
              "require_metrics" in _m.group(0), _m.group(0))



# A `+cu128` pin is a LOCAL version that exists only on the torch index, so pip
# needs an index url for it. Checked per pip INVOCATION, not per RUN: an index
# url on another `&&` command does not cover it.
def _reqs_closure(name, seen=None):
    """A requirements file's own lines plus everything it `-r` includes."""
    seen = seen if seen is not None else set()
    path = pathlib.Path("requirements") / f"{name}.txt"
    if name in seen or not path.exists():
        return []
    seen.add(name)
    lines = path.read_text().splitlines()
    out = list(lines)
    for line in lines:
        m = re.match(r"\s*-r\s+(?:requirements/)?([\w.-]+)\.txt", line)
        if m:
            out += _reqs_closure(m.group(1), seen)
    return out


def _local_pin(line):
    """Whether it pins a local version pip can only get from an index other than PyPI."""
    return bool(re.search(r"==\S*\+(cu|cpu|rocm)", line.split("#")[0]))


def _needs_index(name):
    return any(_local_pin(l) for l in _reqs_closure(name))


_unindexed = []
for _df in [pathlib.Path("Dockerfile")]:
    _text = _df.read_text()
    # join continuations, then split into individual commands
    _joined = re.sub(r"\\\s*\n", " ", _text)
    for _run in re.findall(r"^\s*RUN\s+(.*)$", _joined, re.M):
        for _cmd in _run.split("&&"):
            if "pip install" not in _cmd:
                continue
            _files = re.findall(r"-r\s+requirements/([\w.-]+)\.txt", _cmd)
            if not any(_needs_index(f) for f in _files):
                continue
            if "index-url" not in _cmd:
                _named = [f for f in _files if _needs_index(f)]
                _unindexed.append(f"{_df.name}: {', '.join(_named)}")

check("every layer installing a local-version pin points pip at an index",
      not _unindexed, _unindexed)
check("the index check resolved the requirement closures",
      _local_pin("torch==2.11.0+cu128") and len(_reqs_closure("core")) > 3
      and not _needs_index("core"),
      f"core={_reqs_closure('core')}")


import tempfile as _tf2  # noqa: E402
# Every third-party import is a declared dependency, including imports inside
# functions, which fail only when first reached.
_IMPORT_TO_PACKAGE = {
    "yaml": "pyyaml", "cv2": "opencv-python", "PIL": "pillow",
    "psycopg": "psycopg", "sklearn": "scikit-learn", "skimage": "scikit-image",
    "yt_dlp": "yt-dlp", "faster_whisper": "faster-whisper",
    "sentence_transformers": "sentence-transformers", "doctr": "python-doctr",
    "pyannote": "pyannote.audio", "batch_face": "batch-face",
    "dateutil": "python-dateutil", "promythium_engine": "promythium-engine",
}
_declared = set()
for _req in sorted((SRC.parent / "requirements").glob("*.txt")):
    for _line in _req.read_text().splitlines():
        _line = _line.split("#")[0].strip()
        if not _line or _line.startswith("-r"):
            continue
        _declared.add(re.split(r"[=<>\[@]", _line)[0].strip().lower())

_third_party = {}
for _py in sorted(SRC.rglob("*.py")):
    for _node in ast.walk(ast.parse(_py.read_text())):
        if isinstance(_node, ast.Import):
            _names = [a.name.split(".")[0] for a in _node.names]
        elif isinstance(_node, ast.ImportFrom):
            _names = [(_node.module or "").split(".")[0]] if not _node.level else []
        else:
            continue
        for _n in _names:
            if _n and _n not in sys.stdlib_module_names and _n != "src":
                _third_party.setdefault(_n, _py.relative_to(SRC.parent))

_undeclared = sorted(
    f"{n} ({where})" for n, where in _third_party.items()
    if _IMPORT_TO_PACKAGE.get(n, n).lower() not in _declared)
check("every third-party import in src/ is a declared dependency",
      not _undeclared, f"undeclared: {_undeclared}")

# scheduler.py may not restate what a content TYPE is: that vocabulary belongs
# with the content model.
_sched_src = pathlib.Path("src/scheduler.py").read_text()
check("the scheduler does not declare what a content type carries",
      "MEDIA_BY_TYPE" not in _sched_src.replace("models.MEDIA_BY_TYPE", ""),
      [ln for ln in _sched_src.splitlines() if "MEDIA_BY_TYPE" in ln])
check("...and the content model does",
      "MEDIA_BY_TYPE" in pathlib.Path("src/models.py").read_text(), True)

# Planning must stay cheap to import, which is why scheduling is a table rather
# than job classes that would pull in executor modules.
_planner_imports = re.findall(r"^from \.(\w+) import|^from \. import (\w+)",
                              _sched_src, re.M)
_flat = sorted({a or b for a, b in _planner_imports})
check("the scheduler imports only cheap modules", _flat == ["models"], _flat)


# A check whose `ok` is not a boolean cannot fail: `check(name, ok, detail)`
# here, `check(name, got, want)` in test_units.py, and a value in the `ok` slot
# passes on anything truthy. Scanned as source. It names the shapes that are
# WRONG rather than whitelisting right ones, since what a method call returns
# cannot be known statically.
#: Builtins that return a VALUE. `bool`, `any` and `all` are absent on purpose.
_VALUE_CALLS = frozenset({
    "len", "sorted", "tuple", "list", "set", "dict", "sum", "min", "max",
    "round", "abs", "int", "float", "str", "next", "repr",
})


def _is_value_not_test(node) -> bool:
    if isinstance(node, (ast.Name, ast.List, ast.Dict, ast.Tuple, ast.Set,
                         ast.Subscript)):
        return True
    if isinstance(node, ast.Constant) and not isinstance(node.value, bool):
        return True
    if isinstance(node, ast.Call) and getattr(node.func, "id", None) in _VALUE_CALLS:
        return True
    return False


_bad = []
_tree = ast.parse(pathlib.Path("tests/test_invariants.py").read_text())
_seen_checks = 0
for _node in ast.walk(_tree):
    if not (isinstance(_node, ast.Call)
            and getattr(_node.func, "id", None) == "check"
            and len(_node.args) >= 2):
        continue
    _seen_checks += 1
    if _is_value_not_test(_node.args[1]):
        _label = (_node.args[0].value
                  if isinstance(_node.args[0], ast.Constant) else "?")
        _bad.append(f"line {_node.lineno}: {str(_label)[:56]}")

# The mirror in test_units.py (`got, want`): a boolean `got` must be compared
# against a boolean, or it can never pass.
_units_bad = []
for _node in ast.walk(ast.parse(pathlib.Path("tests/test_units.py").read_text())):
    if not (isinstance(_node, ast.Call)
            and getattr(_node.func, "id", None) == "check"
            and len(_node.args) >= 3):
        continue
    _got, _want = _node.args[1], _node.args[2]
    _got_is_bool = isinstance(_got, (ast.Compare, ast.BoolOp)) or (
        isinstance(_got, ast.UnaryOp) and isinstance(_got.op, ast.Not))
    _want_is_bool = isinstance(_want, ast.Constant) and isinstance(_want.value, bool)
    if _got_is_bool and not _want_is_bool:
        _label = (_node.args[0].value
                  if isinstance(_node.args[0], ast.Constant) else "?")
        _units_bad.append(f"line {_node.lineno}: {str(_label)[:56]}")
check("test_units compares a boolean against a boolean",
      not _units_bad, _units_bad)
check("every check in this file asserts a boolean, not a value",
      not _bad, _bad)
check("the boolean-shape check actually read the calls",
      _seen_checks > 50, _seen_checks)

# The engine may reach a MODEL, never for its INPUT: it must never acquire its
# own content. Source libraries are refused outright; network access is allowed
# only for model inference (analysis.py), the caller's opt-in callback
# (server/app.py), and the client the host uses to call the engine (client.py).
_NET_ROOTS = {"urllib", "requests", "httpx", "http", "ftplib", "aiohttp",
              "urllib3", "websockets", "socket", "boto3", "paramiko",
              "smtplib"}
_SOURCE_LIBS = {"yt_dlp", "youtube_dl", "pytube", "gallery_dl", "internetarchive"}
_EGRESS_ALLOWED = {
    (_ENGINE_PKG / "client.py").as_posix(),
    (_ENGINE_PKG / "server" / "app.py").as_posix(),
    (_ENGINE_PKG / "capabilities" / "analysis.py").as_posix(),
}

_egress, _sources = [], []
for _f in sorted(_ENGINE_PKG.rglob("*.py")):
    if "__pycache__" in str(_f):
        continue
    _rel = _f.as_posix()
    _tree = ast.parse(_f.read_text())
    _mods = set()
    for _n in ast.walk(_tree):
        if isinstance(_n, ast.Import):
            _mods |= {a.name for a in _n.names}
        elif isinstance(_n, ast.ImportFrom) and _n.module:
            _mods.add(_n.module)
    _roots = {m.split(".")[0] for m in _mods}
    if _roots & _SOURCE_LIBS:
        _sources.append(f"{_rel}: {sorted(_roots & _SOURCE_LIBS)}")
    if (_roots & _NET_ROOTS) and _rel not in _EGRESS_ALLOWED:
        _egress.append(f"{_rel}: {sorted(_roots & _NET_ROOTS)}")

check("the engine imports no source library, anywhere", not _sources, _sources)
check("and no module gains egress without being declared here",
      not _egress, _egress)
# The allowlist must name files that EXIST, or the check passes for the wrong
# reason.
_stale = sorted(f for f in _EGRESS_ALLOWED if not pathlib.Path(f).exists())
check("the egress allowlist names real files", not _stale, _stale)

# Every table scoping by workspace needs the FK, so its rows cascade: sqlite
# reuses a freed INTEGER PRIMARY KEY, so leftovers are inherited by the NEXT
# workspace.
_ddl = pathlib.Path("db/migrations/postgres/00001_init.sql").read_text()
_bodies = dict(re.findall(
    r"CREATE TABLE IF NOT EXISTS (\w+)\((.*?)\n\);", _ddl, re.S))
_no_fk = sorted(
    t for t, body in _bodies.items()
    if re.search(r"^\s*workspace_id\s+INTEGER", body, re.M | re.I)
    and "REFERENCES workspace(id)" not in body)
check("a table carrying workspace_id references workspace", not _no_fk, _no_fk)
check("the workspace-FK check read the schema", len(_bodies) >= 12,
      sorted(_bodies))


# The service upgrades its database before anything opens it: a store opened
# first would refuse a database that is behind, and never reach the upgrade.
_life = (pathlib.Path("src") / "service.py").read_text()
_life = _life[_life.index("async def lifespan"):]
_up_at, _open_at = _life.find("migrations.upgrade("), _life.find("open_store(cfg)")
check("on start, the database is upgraded before any store opens it",
      0 <= _up_at < _open_at, f"upgrade at {_up_at}, first open at {_open_at}")

# What counts as A PERSON DECIDED THIS is a closed set: a human method makes a
# claim print training data and hides its cluster from review.
from src.models import HUMAN, HUMAN_ATYPICAL, HUMAN_DERIVED, HUMAN_METHODS  # noqa: E402

check("a derived claim is not a human decision",
      HUMAN_DERIVED not in HUMAN_METHODS, HUMAN_METHODS)
check("...and the two that ARE both mean a person judged it",
      tuple(HUMAN_METHODS) == (HUMAN, HUMAN_ATYPICAL), HUMAN_METHODS)
# A re-attribution must be able to replace what it wrote.
check("only a human's own method is unclearable",
      HUMAN_DERIVED != HUMAN, (HUMAN_DERIVED, HUMAN))

# Every schedulable stage has a plain-English name in the console (which
# otherwise falls back to the raw stage name). Stage names are frozen
# vocabulary, so the label is the only end that can move.
from src import scheduler as scheduler_mod  # noqa: E402

_plain_src = pathlib.Path("console/src/screens/Processing.tsx").read_text()
_plain_block = _plain_src[_plain_src.index("const PLAIN"):
                          _plain_src.index("const KIND_NOTE")]
_plain = set(re.findall(r"^\s*(\w+):", _plain_block, re.M))
_declared = ({scheduler_mod.ACQUISITION_STAGE}
             | {e.stage for e in scheduler_mod.ENGINE}
             | {w.stage for w in (*scheduler_mod.DERIVATIONS,
                                  scheduler_mod.RETENTION)})
check("every schedulable stage has a plain-English name",
      not (_declared - _plain), sorted(_declared - _plain))
check("...and every plain name belongs to a stage",
      not (_plain - _declared), sorted(_plain - _declared))
check("the plain-name check read both sides",
      len(_declared) >= 15 and len(_plain) >= 15,
      f"{len(_declared)} stages, {len(_plain)} names")

# No stage may merge what a later stage would refuse: over-merging faces is
# unrecoverable. Complete linkage at distance d guarantees similarity 1-d, so
# embed_faces.group_distance and identify_faces.min_assign are ONE number
# written twice. The face gate is identify_faces.min_assign, not
# attribute.min_assign (voice only).
_ef = (_cfg_raw.get("embed_faces") or {})
_if = (_cfg_raw.get("identify_faces") or {})
_gd, _ma = _ef.get("group_distance"), _if.get("min_assign")
check("the gate-ordering check read both numbers",
      isinstance(_gd, (int, float)) and isinstance(_ma, (int, float)),
      f"group_distance={_gd!r} identify_faces.min_assign={_ma!r}")
check("face grouping never merges what identify_faces would refuse",
      _gd is not None and _ma is not None and (1 - _gd) >= _ma,
      f"grouping guarantees {1 - _gd if _gd is not None else '?'} similarity, "
      f"identify_faces demands {_ma}")

# The engine ships its own default for the same knob, used when the host sends
# no override: they must agree.
_ENGINE_CFG = _ENGINE_PKG / "config.py"
_eng_txt = _ENGINE_CFG.read_text()
_m_eng = _re.search(r"group_distance:\s*float\s*=\s*([0-9.]+)", _eng_txt)
check("the engine default for group_distance was found",
      _m_eng is not None, str(_ENGINE_CFG))
check("the engine's group_distance default matches config.yaml",
      _m_eng is not None and float(_m_eng.group(1)) == _gd,
      f"engine={_m_eng.group(1) if _m_eng else '?'} config.yaml={_gd}")


# A method defined twice in one class is silently the SECOND one; nothing else
# here warns about it.
_dupes = []
for _py in sorted(SRC.rglob("*.py")):
    try:
        _tree = ast.parse(_py.read_text())
    except SyntaxError:                     # nothing else here would parse either
        continue
    for _node in ast.walk(_tree):
        if not isinstance(_node, ast.ClassDef):
            continue
        _seen = {}
        for _item in _node.body:
            if not isinstance(_item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            # A property's setter or a singledispatchmethod register shares the
            # name legitimately; both are decorated.
            _decorated = bool(_item.decorator_list)
            if _item.name in _seen and not _decorated:
                _dupes.append(f"{_py.relative_to(SRC)}:{_node.name}.{_item.name} "
                              f"(lines {_seen[_item.name]} and {_item.lineno})")
            _seen[_item.name] = _item.lineno
check("no class defines the same method twice", not _dupes, _dupes)

# In `_claim` (the body `claim` times, #44), extraction comes BEFORE the acquisition fallback: with a back
# catalogue there is always something to fetch, so fetch-first starves every
# capability. Asserted on ORDER, which is the whole property.
_disp = ast.parse((SRC / "dispatch.py").read_text())
_claim_fn = next((n for n in ast.walk(_disp)
                  if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                  and n.name == "_claim"), None)
# Compared by line number: `ast.walk` is breadth-first, not source order, and
# `claim` also calls `_try_claim` early in the forced `redo` path, so the first
# of each proves nothing.
_lines = {"_try_claim": [], "_try_fetch": []}
for _n in ast.walk(_claim_fn) if _claim_fn else []:
    if isinstance(_n, ast.Call) and isinstance(_n.func, ast.Name) \
            and _n.func.id in _lines:
        _lines[_n.func.id].append(_n.lineno)
# One interleaved fetch may precede the extraction loop, inside an `if` reading
# `_since_fetch`; the unconditional fallback still follows every extraction.
_guarded: set[int] = set()
for _n in ast.walk(_claim_fn) if _claim_fn else []:
    if isinstance(_n, ast.If) and "_since_fetch" in ast.dump(_n.test):
        _guarded.update(c.lineno for c in ast.walk(_n)
                        if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)
                        and c.func.id == "_try_fetch")
_early = [ln for ln in _lines["_try_fetch"] if ln < max(_lines["_try_claim"] or [0])]
check("claim() attempts extraction before falling back to acquisition; an earlier fetch is only the counted one",
      bool(_lines["_try_claim"]) and bool(_lines["_try_fetch"])
      and max(_lines["_try_fetch"]) > max(_lines["_try_claim"])
      and all(ln in _guarded for ln in _early) and len(_early) >= 1,
      {"claim": _lines["_try_claim"], "fetch": _lines["_try_fetch"], "early": _early, "guarded": sorted(_guarded)})

# The test suite builds its own FastAPI app, so only the real one's source can
# say whether /docs is off.
_svc = pathlib.Path("src/service.py").read_text()
_ctor = re.search(r"app = FastAPI\((.*?)\)\n", _svc, re.S)
check("the service publishes no docs, redoc or openapi schema",
      bool(_ctor) and all(f"{k}=None" in _ctor.group(1) for k in ("docs_url", "redoc_url", "openapi_url")),
      _ctor.group(1) if _ctor else "no FastAPI( call found")

_svc_src = pathlib.Path("src/service.py").read_text()
check("uvicorn's own access log is off; the audit middleware is the access log",
      "access_log=False" in _svc_src[_svc_src.index("uvicorn.run("):], "uvicorn.run without access_log=False")

# attribute names, it never cuts: it syncs its own two methods (no human one)
# over its content and never writes a segment.
_attr_src = (SRC / "stages" / "attribute.py").read_text()
_attr_body = _attr_src[_attr_src.index("def run("):]
_syncs = re.findall(r"sync_assertions\((\w+), methods=\(([^)]*)\),\s*content_id=ctx\.content\.id\)", _attr_body)
check("attribute syncs exactly its own voiceprint and human_derived claims, scoped to its content",
      _syncs == [("assertions", '"voiceprint", HUMAN_DERIVED')]
      and "clear_assertions(" not in _attr_body and "add_assertions(" not in _attr_body, (_syncs,))
check("attribute never writes segments; segment never writes claims",
      "replace_segments(" not in _attr_src
      and "add_assertions(" not in (SRC / "stages" / "segment.py").read_text()
      and "sync_assertions(" not in (SRC / "stages" / "segment.py").read_text(), "")
check("attribute never touches a human's assertions",
      "\"human\"" not in _attr_body[_attr_body.index("sync_assertions("):_attr_body.index("sync_assertions(") + 200]
      and "HUMAN," not in _attr_body[_attr_body.index("sync_assertions("):_attr_body.index("sync_assertions(") + 200], "")

# `assertion.observation_id` names any located fact, so a subquery feeding a
# join on a segment or word must restrict to speech claims. Nothing wrong would
# match without it, only far more rows, so no conformance check can see it.
_SEGMENT_KEYED = (
    "a.observation_id = {seg}",            # _SPEAKER_JOIN, stat and term series
    "a.observation_id = w.observation_id",  # speaker_words, rebuild_frequency
)
for _adapter in ("postgres_store.py", "sqlite_store.py"):
    _src = (SRC / "adapters" / _adapter).read_text()
    _subqueries = re.findall(
        r"SELECT DISTINCT [ax]\.observation_id.{0,700}?\) a", _src, re.S)
    _keyed = [q for q in _subqueries
              if "modality" not in q or "'speech'" not in q]
    check(f"{_adapter}: every deduped claim subquery says modality='speech'",
          len(_subqueries) >= 3 and not _keyed,
          f"{len(_subqueries)} found, unrestricted: {[q[:60] for q in _keyed]}")

# No rollup column names a medium, a unit or a format: the schema is shared by
# every workspace, so rollups are keyed by MODALITY. Only the derived rollups;
# base tables name real things about one row.
_ROLLUP_TABLES = ("entity_stats", "entity_frequency", "rollup_state", "entity_media")
_MEDIUM_WORDS = ("seen", "heard", "spoken", "said", "voice", "face", "screen",
                 "camera", "audio", "video", "page", "panel", "frame", "json",
                 "hours", "seconds", "minutes")
for _dialect in ("postgres", "sqlite"):
    _ddl = (SRC.parent / "db" / "migrations" / _dialect / "00001_init.sql").read_text()
    _found, _bad = 0, []
    for _table in _ROLLUP_TABLES:
        _m = re.search(r"CREATE TABLE IF NOT EXISTS %s\((.*?)\n\);" % _table,
                       _ddl, re.S)
        if _m is None:
            _bad.append("%s: not declared" % _table)
            continue
        _found += 1
        for _line in _m.group(1).split("\n"):
            _col = _line.strip().split(" ")[0].strip(",").lower()
            if not _col or _col.startswith(("primary", "foreign", "--", ")")):
                continue
            _hit = [w for w in _MEDIUM_WORDS if w in _col]
            # a bare `_s` or `_n` suffix names a unit, or nothing at all
            if _col.endswith("_s") or _col.endswith("_n"):
                _hit.append("a bare unit/count suffix")
            if _hit:
                _bad.append("%s.%s (%s)" % (_table, _col, ", ".join(_hit)))
    check("%s: no rollup column names a medium, a unit or a format" % _dialect,
          _found == len(_ROLLUP_TABLES) and not _bad, _bad)

# Every column that points at a row deleted with a content has an index that
# starts with it (#31). Deleting a content cascades to its runs and
# observations, and for every row deleted Postgres looks up each reference to
# it: with no index that is a scan of the whole table per row. Three such
# columns on tables of 10 to 36 million rows made one delete run for hours.
_DELETED_WITH_CONTENT = ("content", "run", "observation", "entity", "segment")
for _dialect in ("postgres", "sqlite"):
    _sql = (SRC.parent / "db" / "migrations" / _dialect / "00001_init.sql").read_text()
    _sql = re.sub(r"--[^\n]*", "", _sql)
    _indexed = set()
    for _t, _cols in re.findall(r"CREATE (?:UNIQUE )?INDEX IF NOT EXISTS \w+\s+ON (\w+)\s*\(([^)]*)\)", _sql):
        _indexed.add((_t, _cols.split(",")[0].strip().split()[0].replace("lower(", "")))
    _missing = []
    for _t, _body in re.findall(r"CREATE TABLE IF NOT EXISTS (\w+)\((.*?)\n\);", _sql, re.S):
        for _key in re.findall(r"(?:PRIMARY KEY|UNIQUE)\s*\(([^)]*)\)", _body):
            _indexed.add((_t, _key.split(",")[0].strip()))
        for _line in _body.splitlines():
            _m = re.match(r"\s*(\w+)\s+\w+.*?REFERENCES (\w+)\s*\(", _line)
            if not _m or _m.group(2) not in _DELETED_WITH_CONTENT:
                continue
            if "PRIMARY KEY" in _line or (_t, _m.group(1)) in _indexed:
                continue
            _missing.append(f"{_t}.{_m.group(1)}")
    check("%s: every reference to a row a content's delete removes is indexed" % _dialect, not _missing, _missing)

print(f"\n{PASS} passed, {FAIL} failed")
sys.exit(1 if FAIL else 0)
