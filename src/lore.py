"""The brain: a persistent, authored lore graph, and how it is written.

    nodes   lore_node   what a reader would name; a page each
    edges   lore_edge   how two nodes connect, with a note saying why
    refs    lore_ref    every pointer at the evidence: an episode, a span of
                        one, a reading, a segment, a chapter mark, a person
    passes  lore_pass   which episodes a reader has been through, per pass

It is written, not computed: a reader reads one episode as `bundle()` lays it
out, writes proposals as JSON lines, and `import_proposals()` lands them.
Derived refs carry a `method` and a run id; `replace_derived_lore_refs` may
rebuild those and must never touch an authored row.

Nothing here knows a show or a kind by name. A workspace declares its kinds in
`lore_kind` (seeded from `lore_templates.json`), and per-kind behaviour lives on
the row. A node of an undeclared kind is refused; a `kind` line proposes one.

A proposal line is one JSON object with a `type`:

    {"type":"node","slug":"the-bet","kind":"thing","name":"The bet",
     "aliases":["the bet"],"summary":"...","body":"... [[alex-rivera]] ...",
     "entity":"Alex Rivera"?, "status":"published"?, "spoken":false?}
    {"type":"edge","a":"the-bet","b":"alex-rivera","relation":"involves",
     "weight":1.0,"note":"why, in a sentence"}
    {"type":"ref","node":"the-bet","content":"<external_id>","at":1234.5,
     "until":1300.0?,"observation":<id>?,"entity":"<name>"?,"role":"origin",
     "quote":"the line worth showing"}
    {"type":"ref","edge":["the-bet","alex-rivera","involves"], ...same targets...}
    {"type":"pass","content":"<external_id>","pass":"read-v1","notes":"..."}
    {"type":"kind","kind":"motif","label":"Motif","description":"what earns it",
     "spoken":true?}

`"spoken": false` on a node means its name is a common word and the phrase
derive must not search for it (aliases still count). Slugs are the addresses:
`[[slug]]` in a body, `/brain/<slug>` on the site.
"""
from __future__ import annotations

import json
import math
import re
from typing import Any, Iterable

from . import locator as locator_mod
from . import moment as moment_mod

# `a RELATION b` reads left to right. Checked with a warning only.
RELATIONS = ("recurs_in", "originated_at", "involves", "part_of", "leads_to",
             "mocks", "same_as", "contrasts", "features", "references")
ROLES = ("origin", "example", "mention", "peak", "callback", "end")
# The site reports read coverage beside the graph: a partly read archive looks
# exactly like a small one.
READ_PASS = "read-v1"
# Used when the workspace has marked no kind for recurring chapter titles.
CHAPTER_KIND = "chapter"


def kind_hue(kind: str) -> int:
    """A stable hue for a kind nobody gave one. Must match `hashHue` in the
    site's `lib/brain.ts` (not Python's salted `hash`)."""
    h = 0
    for ch in kind:
        h = (h * 31 + ord(ch)) % 360
    return h


def kind_styles(store) -> dict[str, dict[str, Any]]:
    """kind -> {label, hue, ord, status, description, spoken, chapters, ambient}.
    A kind carried by a node but never declared still resolves."""
    out: dict[str, dict[str, Any]] = {}
    for k in store.lore_kinds():
        out[k["kind"]] = {**k, "label": k.get("label") or k["kind"],
                          "hue": k["hue"] if k.get("hue") is not None else kind_hue(k["kind"])}
    return out


def style_of(styles: dict[str, dict], kind: str) -> dict[str, Any]:
    s = styles.get(kind)
    if s is not None:
        return s
    return {"kind": kind, "label": kind, "hue": kind_hue(kind), "ord": None, "status": "undeclared",
            "description": None, "spoken": False, "chapters": False, "ambient": False}


def load_template(name: str) -> list[dict]:
    import pathlib
    data = json.loads((pathlib.Path(__file__).with_name("lore_templates.json")).read_text())
    if name not in data["templates"]:
        raise KeyError(f"no lore template {name!r}; there are {', '.join(sorted(data['templates']))}")
    return data["templates"][name]["kinds"]


def seed_kinds(store, template: str) -> dict[str, Any]:
    """Declare a template's kinds in this workspace. Kinds it already has are
    left as they are: a template never overwrites a tuned vocabulary."""
    have = {k["kind"] for k in store.lore_kinds()}
    added = []
    for k in load_template(template):
        if k["kind"] in have:
            continue
        store.upsert_lore_kind({**k, "status": "accepted"})
        added.append(k["kind"])
    return {"template": template, "added": added, "kept": sorted(have)}

WIKILINK = re.compile(r"\[\[([a-z0-9][a-z0-9-]*)\]\]")
SLUG = re.compile(r"^[a-z0-9][a-z0-9-]*$")


def slugify(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", (name or "").lower()).strip("-")
    return re.sub(r"-{2,}", "-", s)


def links_in(body: str | None) -> list[str]:
    seen: list[str] = []
    for m in WIKILINK.finditer(body or ""):
        if m.group(1) not in seen:
            seen.append(m.group(1))
    return seen


class ProposalError(ValueError):
    """A line that cannot be landed; the report says which and why."""


def parse_proposals(text: str) -> list[dict]:
    """JSON lines -> dicts. Blank lines and `#` comments are skipped; a line
    that is not an object with a `type` is a ProposalError naming the line."""
    out = []
    for n, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        try:
            obj = json.loads(line)
        except ValueError as e:
            raise ProposalError(f"line {n}: not JSON ({e})") from None
        if not isinstance(obj, dict) or obj.get("type") not in ("kind", "node", "edge", "ref", "pass"):
            raise ProposalError(f"line {n}: expected an object with type kind|node|edge|ref|pass")
        obj["_line"] = n
        out.append(obj)
    return out


# The fields a reader writes in words, held to house style.
PROSE_FIELDS = ("name", "summary", "body", "aliases", "note", "quote", "notes", "label", "description")


def _text_of(v) -> str:
    return " ".join(x for x in v if isinstance(x, str)) if isinstance(v, list) else v if isinstance(v, str) else ""


def import_proposals(store, proposals: Iterable[dict], authored_by: str | None = None,
                     log=lambda m: None) -> dict[str, Any]:
    """Land proposals in dependency order (kinds, nodes, edges, refs, passes),
    so a line may name a node a later line defines. Idempotent and additive:
    nothing is deleted, a re-imported node keeps what the new line leaves out.

    -> {"nodes": n, "edges": n, "refs": n, "passes": n, "warnings": [...],
        "errors": [...]}. An error skips its line and names it; the rest land.
    A dangling [[link]] is only a warning: its node may come in a later batch."""
    props = list(proposals)
    report: dict[str, Any] = {"nodes": 0, "edges": 0, "refs": 0, "passes": 0, "kinds": 0,
                              "proposed_kinds": [], "warnings": [], "errors": []}
    warn, err = report["warnings"].append, report["errors"].append

    def where(p):
        return f"line {p.get('_line', '?')}"

    def node_id(slug: str, p: dict) -> int | None:
        row = store.lore_node(slug)
        if row is None:
            err(f"{where(p)}: no node {slug!r} (define it with a node line, before or after)")
            return None
        return int(row["id"])

    def entity_ref(name: str | None, p: dict) -> int | None:
        if not name:
            return None
        eid = _entity_id(store, name)
        if eid is None:
            warn(f"{where(p)}: no entity named {name!r}; the pointer is kept without it")
        return eid

    def content_ref(external_id: str | None, p: dict) -> int | None:
        if not external_id:
            return None
        c = store.find_content_by_external_id(external_id)
        if c is None:
            err(f"{where(p)}: no content {external_id!r}")
            return None
        return int(c.id)

    # A double hyphen in prose is refused, not rewritten: the reader picks the
    # punctuation the sentence wants.
    clean = []
    for p in props:
        bad = [f for f in PROSE_FIELDS if "--" in _text_of(p.get(f))]
        if bad:
            err(f"{where(p)}: '--' in {', '.join(bad)}; write a comma, a colon, a full stop or brackets")
        else:
            clean.append(p)
    props = clean

    # Kinds first: a batch may propose the kind its own nodes use. A proposal
    # never changes a declared kind; that is the operator's.
    declared = {k["kind"] for k in store.lore_kinds()}
    for p in (x for x in props if x["type"] == "kind"):
        k = p.get("kind")
        if not k or not SLUG.match(k):
            err(f"{where(p)}: bad kind {k!r}"); continue
        if k in declared:
            warn(f"{where(p)}: kind {k!r} is already declared; changes go through the kind admin"); continue
        if not (p.get("description") or "").strip():
            err(f"{where(p)}: proposed kind {k!r} needs a description of what earns it"); continue
        store.upsert_lore_kind({"kind": k, "label": p.get("label"), "description": p["description"],
                                "spoken": bool(p.get("spoken", False)), "status": "proposed",
                                "proposed_by": p.get("authored_by") or authored_by})
        declared.add(k)
        report["kinds"] += 1
        report["proposed_kinds"].append(k)

    for p in (x for x in props if x["type"] == "node"):
        slug = p.get("slug") or slugify(p.get("name", ""))
        if not SLUG.match(slug or ""):
            err(f"{where(p)}: bad slug {slug!r}"); continue
        if not p.get("name") and store.lore_node(slug) is None:
            err(f"{where(p)}: a new node needs a name"); continue
        kind = p.get("kind")
        if kind is None and store.lore_node(slug) is None:
            err(f"{where(p)}: a new node needs a kind"); continue
        if kind is not None and kind not in declared:
            # Refused, not warned: a free vocabulary drifts into synonyms.
            err(f"{where(p)}: kind {kind!r} is not declared in this workspace"
                f" ({', '.join(sorted(declared)) or 'none yet, seed a template'});"
                " propose it with a kind line"); continue
        status = p.get("status")
        if status not in (None, "draft", "published"):
            err(f"{where(p)}: status must be draft or published"); continue
        store.upsert_lore_node({
            "slug": slug, "kind": kind, "name": p.get("name"),
            "aliases": [a for a in (p.get("aliases") or []) if isinstance(a, str) and a.strip()],
            "summary": p.get("summary"), "body": p.get("body"),
            "entity_id": entity_ref(p.get("entity"), p), "status": status,
            "spoken": p.get("spoken") if isinstance(p.get("spoken"), bool) else None,
            "authored_by": p.get("authored_by") or authored_by})
        report["nodes"] += 1

    for p in (x for x in props if x["type"] == "edge"):
        a, b = node_id(p.get("a", ""), p), node_id(p.get("b", ""), p)
        if a is None or b is None:
            continue
        if a == b:
            err(f"{where(p)}: an edge needs two different nodes"); continue
        rel = p.get("relation")
        if not rel:
            err(f"{where(p)}: an edge needs a relation"); continue
        if rel not in RELATIONS:
            warn(f"{where(p)}: relation {rel!r} is outside the starter vocabulary")
        store.upsert_lore_edge(a, b, rel, weight=p.get("weight"), note=p.get("note"),
                               authored_by=p.get("authored_by") or authored_by)
        report["edges"] += 1

    batch_refs: set[int] = set()
    for p in (x for x in props if x["type"] == "ref"):
        owner: dict[str, int] = {}
        if p.get("node"):
            nid = node_id(p["node"], p)
            if nid is None:
                continue
            owner["node_id"] = nid
        elif p.get("edge"):
            e = p["edge"]
            if not (isinstance(e, list) and len(e) == 3):
                err(f"{where(p)}: an edge ref names [a, b, relation]"); continue
            a, b = node_id(e[0], p), node_id(e[1], p)
            if a is None or b is None:
                continue
            match = [x for x in store.lore_edges(a) if x["a"] == a and x["b"] == b and x["relation"] == e[2]]
            if not match:
                err(f"{where(p)}: no edge {e[0]} {e[2]} {e[1]}"); continue
            owner["edge_id"] = int(match[0]["id"])
        else:
            err(f"{where(p)}: a ref belongs to a node or an edge"); continue
        cid = content_ref(p.get("content"), p)
        if p.get("content") and cid is None:
            continue
        eid = entity_ref(p.get("entity"), p)
        if cid is None and p.get("observation") is None and eid is None:
            err(f"{where(p)}: a ref points at a content, an observation or an entity"); continue
        role = p.get("role")
        if role and role not in ROLES:
            warn(f"{where(p)}: role {role!r} is outside the starter vocabulary")
        at = p.get("at")
        rid = store.add_lore_ref({**owner, "content_id": cid,
                                  "start_pos": float(at) if at is not None else None,
                                  "end_pos": float(p["until"]) if p.get("until") is not None else None,
                                  "observation_id": p.get("observation"), "entity_id": eid,
                                  "role": role, "quote": p.get("quote"), "method": "authored"})
        # A repeat within this batch is the same row: count it once.
        if rid in batch_refs:
            warn(f"{where(p)}: repeats a ref this batch already wrote; kept once")
            continue
        batch_refs.add(rid)
        report["refs"] += 1

    # Place each new ref's Play position now, so none waits for a backfill.
    if batch_refs:
        seek = derive_seek(store, ref_ids=batch_refs)
        report["seek"] = {k: seek[k] for k in ("cited", "placed", "unplaced")}

    for p in (x for x in props if x["type"] == "pass"):
        cid = content_ref(p.get("content"), p)
        if cid is None or not p.get("pass"):
            if cid is not None:
                err(f"{where(p)}: a pass needs a name")
            continue
        store.record_lore_pass(cid, p["pass"], p.get("notes"))
        report["passes"] += 1

    known = {n["slug"] for n in store.lore_nodes()}
    for n in store.lore_nodes():
        for target in links_in(n.get("body")):
            if target not in known:
                warn(f"node {n['slug']}: [[{target}]] names no node yet")
    log(f"[lore] imported {report['nodes']} nodes, {report['edges']} edges, {report['refs']} refs, "
        f"{report['passes']} passes; {len(report['warnings'])} warnings, {len(report['errors'])} errors")
    return report


def _entity_id(store, name: str) -> int | None:
    """An entity's id by name, or None. Never creates one."""
    names = store.entity_names()
    low = name.strip().lower()
    for eid, n in names.items():
        if (n or "").strip().lower() == low:
            return int(eid)
    return None


def export_proposals(store) -> str:
    """The authored layer as proposal lines `import_proposals` accepts back.
    Passes and derived refs are left out."""
    lines = []
    # Kinds first; into another workspace they arrive as proposals.
    for k in store.lore_kinds():
        lines.append(json.dumps({"type": "kind", **{c: k[c] for c in
                                 ("kind", "label", "description", "spoken")}}, ensure_ascii=False))
    nodes = store.lore_nodes()
    by_id = {n["id"]: n for n in nodes}
    for n in nodes:
        row = {"type": "node", "slug": n["slug"], "kind": n["kind"], "name": n["name"],
               "aliases": n["aliases"], "summary": n["summary"], "body": n["body"],
               "status": n["status"]}
        if n.get("spoken") is not None:
            row["spoken"] = n["spoken"]
        if n.get("entity_id") is not None:
            ent = store.entity_names().get(n["entity_id"])
            if ent:
                row["entity"] = ent
        lines.append(json.dumps({k: v for k, v in row.items() if v not in (None, [], "")}, ensure_ascii=False))
    edges = store.lore_edges()
    for e in edges:
        lines.append(json.dumps({k: v for k, v in {
            "type": "edge", "a": e["a_slug"], "b": e["b_slug"], "relation": e["relation"],
            "weight": e["weight"], "note": e["note"]}.items() if v is not None}, ensure_ascii=False))
    for n in nodes:
        for r in store.lore_refs(node_id=n["id"]):
            if r["produced_by_run_id"] is not None:
                continue
            lines.append(json.dumps(_ref_line({"node": n["slug"]}, r), ensure_ascii=False))
    for e in edges:
        for r in store.lore_refs(edge_id=e["id"]):
            if r["produced_by_run_id"] is not None:
                continue
            lines.append(json.dumps(_ref_line({"edge": [e["a_slug"], e["b_slug"], e["relation"]]}, r),
                                    ensure_ascii=False))
    del by_id
    return "\n".join(lines) + ("\n" if lines else "")


def _ref_line(owner: dict, r: dict) -> dict:
    row = {"type": "ref", **owner, "content": r.get("external_id"), "at": r.get("start_pos"),
           "until": r.get("end_pos"), "observation": r.get("observation_id"),
           "entity": r.get("entity_name"), "role": r.get("role"), "quote": r.get("quote")}
    return {k: v for k, v in row.items() if v is not None}



def normalize_title(title: str | None) -> str:
    """A chapter title as a key across episodes: `Intro`, `intro `, `INTRO:`
    are one."""
    t = re.sub(r"\s+", " ", (title or "")).strip().lower()
    return re.sub(r"[\s\.,:;!?\-–—]+$", "", t)


def derive_chapters(store, run_id: int, min_episodes: int = 3, log=lambda m: None,
                    beat=lambda: True) -> dict[str, Any]:
    """Recurring chapter titles become nodes of the workspace's chapter kind,
    every mark a ref. A node lands as a draft with no summary. Refs are
    rewritten under `method=chapter`; an existing node keeps its name, summary
    and status and gains any new spelling as an alias."""
    # with no kind marked for chapters, declare the fallback so it is not orphaned
    chapter_kind = next((k["kind"] for k in store.lore_kinds() if k["chapters"]), None)
    if chapter_kind is None:
        chapter_kind = CHAPTER_KIND
        if chapter_kind not in {k["kind"] for k in store.lore_kinds()}:
            store.upsert_lore_kind({"kind": chapter_kind, "label": "Recurring chapter", "chapters": True,
                                    "description": "A chapter title the publisher used in several contents.",
                                    "status": "accepted"})
    by_key: dict[str, list[dict]] = {}
    for m in store.chapter_marks():
        key = normalize_title(m["title"])
        if not key or key.startswith("<") or key.isdigit():
            continue
        by_key.setdefault(key, []).append(m)
    nodes = refs = 0
    rows: list[dict] = []
    for key, marks in sorted(by_key.items()):
        if not beat():
            raise LeaseLost(f"run {run_id} lost its claim at title {key!r}; nothing rewritten")
        episodes = {m["content_id"] for m in marks}
        if len(episodes) < min_episodes:
            continue
        spellings: dict[str, int] = {}
        for m in marks:
            raw = re.sub(r"\s+", " ", (m["title"] or "")).strip()
            spellings[raw] = spellings.get(raw, 0) + 1
        name = max(spellings.items(), key=lambda kv: (kv[1], sum(ch.isupper() for ch in kv[0]), kv[0]))[0]
        slug = slugify(key)
        if not slug:
            continue
        node_id = store.upsert_lore_node({"slug": slug, "kind": chapter_kind, "name": name,
                                          "aliases": [sp for sp in spellings if sp != name],
                                          "authored_by": "derive:chapter"})
        nodes += 1
        for m in marks:
            rows.append({"node_id": node_id, "content_id": m["content_id"], "start_pos": m["start_pos"],
                         "end_pos": m["end_pos"], "observation_id": m["id"], "role": "example"})
    refs = store.replace_derived_lore_refs("chapter", run_id, rows)
    log(f"[lore] derive chapter: {nodes} format nodes from titles in {min_episodes}+ episodes, {refs} refs")
    return {"method": "chapter", "nodes": nodes, "refs": refs, "min_episodes": min_episodes}


class LeaseLost(RuntimeError):
    """The run this derive writes under was reaped while it worked."""


def derive_phrases(store, run_id: int, limit: int = 400, log=lambda m: None,
                   beat=lambda: True) -> dict[str, Any]:
    """Every node of a spoken kind gets a `phrase` ref for each spoken line
    containing its name or an alias. `limit` bounds one phrase's mentions,
    newest kept. Rewritten under `method=phrase`; authored refs stand.

    `beat` is called once per node and must return True while the run holds
    its claim. A lost claim stops the derive before it rewrites anything, since
    the run may already be failed."""
    rows: list[dict] = []
    nodes = 0
    # Spoken-ness is the node's own answer if it gave one, else its kind's. A
    # node's `spoken: false` skips its name but still searches its aliases.
    spoken_kinds = {k["kind"] for k in store.lore_kinds() if k["spoken"]}
    for n in store.lore_nodes():
        own = n.get("spoken")
        if own is None and n["kind"] not in spoken_kinds:
            continue
        said = [n["name"], *n["aliases"]] if own is not False else list(n["aliases"])
        phrases = [x for x in said if x and len(x.strip()) >= 3]
        if not phrases:
            continue
        if not beat():
            raise LeaseLost(f"run {run_id} lost its claim at node {n['slug']!r}; nothing rewritten")
        seen: set[int] = set()
        found: list[dict] = []
        for ph in phrases:
            for m in store.phrase_mentions(ph):
                if m["observation_id"] in seen:
                    continue
                seen.add(m["observation_id"])
                found.append(m)
        if not found:
            continue
        nodes += 1
        found.sort(key=lambda m: ((m.get("published_at") or ""), m.get("start_pos") or 0.0))
        for m in found[-limit:]:
            rows.append({"node_id": n["id"], "content_id": m["content_id"], "start_pos": m["start_pos"],
                         "end_pos": m["end_pos"], "observation_id": m["observation_id"], "role": "mention",
                         "quote": (m.get("text") or "")[:240] or None})
    refs = store.replace_derived_lore_refs("phrase", run_id, rows)
    log(f"[lore] derive phrase: {nodes} nodes found in the speech, {refs} refs")
    return {"method": "phrase", "nodes": nodes, "refs": refs, "limit": limit}


# Where in its division a quote sits. A ref's span is the reading division its
# quote came from; `seek_pos` is where Play starts inside it.

SEEK_CITE = re.compile(r"\(?\bt=\d+(?:[–-]\d+)?\)?")
_SEEK_CITED = re.compile(r"t=(\d+)")
_SEEK_WORD = re.compile(r"[a-z0-9']+")
# Too common to place a quote by.
SEEK_STOP = frozenset("""a an the and or but if of to in on at by for with from as is are was were be been being it
its this that these those he she they them his her their him we you i me my our your who whom whose which what when
where why how not no so than then there here about into over after before again also just very more most some any
all each other such only own same too can will would should could may might must do does did doing have has had
having says said say tells told asks asked while during because until up down out off one two three again""".split())
SEEK_KEY = 40         # characters of the quote looked for in the reading
SEEK_WINDOW = 180.0   # seconds either side of the estimate a speech line may be
SEEK_DISTANCE = 2.0   # score lost per minute away from the estimate


def _seek_words(text: str) -> list[str]:
    return [w for w in _SEEK_WORD.findall((text or "").lower()) if len(w) > 2 and w not in SEEK_STOP]


def seek_position(start: float | None, end: float | None, reading: str | None, quote: str | None,
                  speech: Iterable[tuple[float, str | None]], *,
                  division: tuple[float, float] | None = None) -> float | None:
    """The second inside a ref's span [start, end] that its quote describes,
    or None when there is nothing to place it by (Play keeps `start`).

    `division` is the span `reading` narrates, when it is not the ref's own.
    It defaults to [start, end].

    1. A second the quote cites (`t=N`) inside [start, end] wins. The first
       such citation, matching the site's `momentSeconds`.
    2. Otherwise the quote's first characters are found in the reading, with
       citations stripped from both, and their place in the text is scaled
       onto the division: a reading narrates its division in order. Not found
       is None.
    3. That estimate is snapped to the speech line within SEEK_WINDOW that
       shares the quote's rarest words (idf within the division), less a
       distance penalty; with no shared word, the estimate stands.

    `speech` is (start_pos, text) of spoken lines; only those starting inside
    the division, half open, count, so the word rarity is the division's own."""
    return _seek(start, end, reading, quote, speech, division)[0]


def _seek(start, end, reading, quote, speech, division=None) -> tuple[float | None, str]:
    """`seek_position` and how it got there: cited, placed or unplaced."""
    if start is None or end is None:
        return None, "unplaced"
    s, e = float(start), float(end)
    for m in _SEEK_CITED.finditer(quote or ""):
        t = float(m.group(1))
        if s <= t <= e:
            return t, "cited"
    if division is not None:
        s, e = float(division[0]), float(division[1])
    text = SEEK_CITE.sub("", reading or "")
    key = SEEK_CITE.sub("", quote or "").strip()[:SEEK_KEY]
    at = text.find(key) if key else -1
    if at < 0:
        return None, "unplaced"
    prior = s + (e - s) * at / max(1, len(text))
    lines = [(float(t), set(_seek_words(x or ""))) for t, x in speech if t is not None and s <= float(t) < e]
    if not lines:
        return round(prior, 2), "placed"
    df: dict[str, int] = {}
    for _, ws in lines:
        for w in ws:
            df[w] = df.get(w, 0) + 1
    n = len(lines)
    want = set(_seek_words(SEEK_CITE.sub("", quote or "")))
    best, best_t = 0.0, prior
    for t, ws in lines:
        if abs(t - prior) > SEEK_WINDOW:
            continue
        hit = want & ws
        if not hit:
            continue
        score = sum(math.log((n + 1) / (df[w] + 0.5)) for w in hit) - SEEK_DISTANCE * abs(t - prior) / 60
        if score > best:
            best, best_t = score, t
    return round(best_t, 2), "placed"


def _division_of(readings: list[tuple[float, float, str | None]], start: float, end: float):
    """The reading a ref's quote was lifted from: the one overlapping the ref's
    span the most, the narrowest of those on a tie. None when none overlaps.

    Not the one holding the ref's start: stored starts are rounded down and
    can fall in the previous division. A ref with no length falls back to the
    reading holding its point."""
    if end > start:
        scored = [(min(end, x[1]) - max(start, x[0]), x) for x in readings]
        scored = [(o, x) for o, x in scored if o > 0]
    else:
        scored = [(1.0, x) for x in readings if x[0] <= start < x[1]]
    if not scored:
        return None
    return min(scored, key=lambda ox: (-ox[0], ox[1][1] - ox[1][0], ox[1][0]))[1]


def derive_seek(store, *, ref_ids: Iterable[int] | None = None, recompute: bool = False,
                log=lambda m: None) -> dict[str, Any]:
    """Set `seek_pos` on authored refs with a content and a span; only those
    without one unless `recompute`. `ref_ids` narrows to a batch.

    -> {"method": "seek", "refs": considered, "cited": n, "placed": n,
        "unplaced": n}. `unplaced` refs keep NULL and play from the division
    start."""
    rows = store.lore_refs_to_seek(ref_ids=None if ref_ids is None else sorted(set(ref_ids)),
                                   missing_only=not recompute)
    by_content: dict[int, list[dict]] = {}
    for r in rows:
        by_content.setdefault(int(r["content_id"]), []).append(r)
    pairs: list[tuple[int, float | None]] = []
    how = {"cited": 0, "placed": 0, "unplaced": 0}
    for cid, refs in by_content.items():
        readings = [(float(x["start_pos"]), float(x["end_pos"]), x.get("reading"))
                    for x in store.readings_for(cid) if x.get("start_pos") is not None and x.get("end_pos") is not None]
        speech = [(seg.start_pos, seg.text) for seg in store.iter_segments(cid)]
        for r in refs:
            s, e = float(r["start_pos"]), float(r["end_pos"])
            div = _division_of(readings, s, e)
            pos, kind = _seek(s, e, div[2] if div else None, r.get("quote"), speech,
                              div[:2] if div else None)
            pairs.append((int(r["id"]), pos))
            how[kind] += 1
    store.set_lore_seek(pairs)
    log(f"[lore] derive seek: {len(pairs)} refs over {len(by_content)} contents; {how['cited']} cited, "
        f"{how['placed']} placed, {how['unplaced']} left at their division's start")
    return {"method": "seek", "refs": len(pairs), **how}


READING_FLOOR = 300  # characters a division keeps however tight the ceiling


def bundle(store, content, *, max_reading_chars: int | None = None) -> str:
    """One episode as a reader wants it: what it is, who was in it, its
    chapters, then every division with its reading. Plain text.

    `max_reading_chars` caps the episode's readings in total: over it, every
    reading is cut by the same proportion (down to READING_FLOOR), so a long
    stream is read evenly to the end."""
    lines = [f"# {content.title or content.external_id}",
             f"external_id: {content.external_id}   published: {content.published_at or '?'}   "
             f"length: {locator_mod.format_position(content.extent or 0, content.extent_unit)}"]
    names = store.entity_names()
    present: dict[str, float] = {}
    for start, end, eid, _conf in store.entity_spans(content.id):
        if eid in names:
            present[names[eid]] = present.get(names[eid], 0.0) + float(end - start)
    if present:
        lines.append("present: " + ", ".join(
            f"{n} ({locator_mod.format_position(s, content.extent_unit)})"
            for n, s in sorted(present.items(), key=lambda kv: -kv[1])))
    chapters = store.chapters_for(content.id)
    if chapters:
        lines.append("")
        lines.append("## chapters (the publisher's)")
        for ch in chapters:
            lines.append(f"- {locator_mod.format_position(ch['start_pos'], content.extent_unit)} {ch.get('title') or ''}".rstrip())
    # The exact span first: keyed by start alone, a division sharing its start
    # with an orphan reading could be handed the wrong account.
    exact = {(float(r["start_pos"]), float(r["end_pos"])): r for r in store.readings_for(content.id)}
    readings = {}
    for r in store.readings_for(content.id):
        readings.setdefault(r["start_pos"], r)
    lines.append("")
    lines.append("## divisions, each with its reading")
    sections: list[tuple[str, str]] = []
    for d in store.divisions_for(content.id):
        head = f"### [{locator_mod.format_position(d['start_pos'], content.extent_unit)}" \
               f"–{locator_mod.format_position(d['end_pos'], content.extent_unit)}] " \
               f"(t={int(d['start_pos'])}–{int(d['end_pos'])}) {d.get('title') or ''}".rstrip()
        r = exact.get((float(d["start_pos"]), float(d["end_pos"]))) or readings.get(d["start_pos"])
        if r is None:
            # a reading whose span starts inside the division, when the two were cut apart
            for s, cand in readings.items():
                if d["start_pos"] <= s < d["end_pos"]:
                    r = cand
                    break
        sections.append((head, (r or {}).get("reading") or "(no reading)"))
    total = sum(len(t) for _, t in sections)
    for head, text in sections:
        if max_reading_chars and total > max_reading_chars:
            share = max(READING_FLOOR, int(len(text) * max_reading_chars / total))
            if len(text) > share:
                text = text[:share].rstrip() + " …"
        lines.append(head)
        lines.append(text)
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def graph(store, hide_entitled: bool = False) -> dict[str, Any]:
    """The published graph: nodes with their degree and the shape of their
    evidence over time, and edges. One query each; a rollup-sized read."""
    stats = store.lore_ref_stats()
    styles = kind_styles(store)
    nodes = [n for n in store.lore_nodes(status="published")]
    ids = {n["id"] for n in nodes}
    edges = [e for e in store.lore_edges() if e["a"] in ids and e["b"] in ids]
    degree: dict[int, int] = {}
    for e in edges:
        degree[e["a"]] = degree.get(e["a"], 0) + 1
        degree[e["b"]] = degree.get(e["b"], 0) + 1
    out_nodes = []
    for n in nodes:
        s = stats["node"].get(n["id"], {})
        st = style_of(styles, n["kind"])
        out_nodes.append({"id": n["id"], "slug": n["slug"], "kind": n["kind"], "name": n["name"],
                          "kind_label": st["label"], "hue": st["hue"],
                          "summary": n["summary"], "degree": degree.get(n["id"], 0),
                          "refs": s.get("refs", 0), "episodes": s.get("episodes", 0),
                          # authored refs, apart from derived name matches
                          "authored": s.get("authored", 0), "authored_episodes": s.get("authored_episodes", 0),
                          "first": s.get("first"), "last": s.get("last"),
                          "by_year": s.get("by_year", {}),
                          # by year it counts episodes, not refs
                          "authored_first": s.get("authored_first"), "authored_last": s.get("authored_last"),
                          "authored_by_year": s.get("authored_by_year", {})})
    out_edges = [{"id": e["id"], "a": e["a_slug"], "b": e["b_slug"], "relation": e["relation"],
                  "weight": e["weight"], "note": e["note"],
                  "refs": stats["edge"].get(e["id"], {}).get("refs", 0)} for e in edges]
    counts: dict[str, int] = {}
    for n in out_nodes:
        counts[n["kind"]] = counts.get(n["kind"], 0) + 1
    # declared order first, then by node count
    kinds = [{**{c: style_of(styles, k)[c] for c in ("kind", "label", "hue", "ord", "status", "description", "ambient")},
              "count": c} for k, c in counts.items()]
    kinds.sort(key=lambda k: (k["ord"] is None, k["ord"] if k["ord"] is not None else 0, -k["count"], k["kind"]))
    return {"nodes": out_nodes, "edges": out_edges, "kinds": kinds,
            "coverage": store.lore_pass_coverage(READ_PASS)}


def _play_from(r: dict) -> float | None:
    """The second a ref's moment plays from: its placed quote, else the top
    of the division."""
    at = r.get("seek_pos") if r.get("seek_pos") is not None else r.get("start_pos")
    return None if at is None else float(at)


def page(store, slug: str, *, lead: float = 0.0, hide_entitled: bool = False) -> dict[str, Any] | None:
    """One node for its page: the row, its refs resolved to playable moments
    grouped by episode (newest first), its edges with the other end named,
    and the nodes whose bodies link to it. None for a slug that is not a
    published node."""
    n = store.lore_node(slug)
    if n is None or n["status"] != "published":
        return None
    styles = kind_styles(store)
    episodes: dict[str, dict] = {}
    people: list[dict] = []
    for r in store.lore_refs(node_id=n["id"]):
        if hide_entitled and r.get("entitlement"):
            continue
        if r.get("content_id") is None:
            if r.get("entity_name"):
                people.append({"name": r["entity_name"], "role": r.get("role"), "quote": r.get("quote")})
            continue
        ep = episodes.setdefault(r["external_id"], {
            "external_id": r["external_id"], "title": r["title"], "date": r["published_at"],
            "moments": []})
        pos = _play_from(r)
        m = {"role": r.get("role"), "quote": r.get("quote"), "method": r.get("method"),
             "seconds": pos, "until": r.get("end_pos")}
        if pos is not None:
            ref = moment_mod.ref(r["external_id"], pos)
            m["ref"] = ref
            m["at"] = locator_mod.format_position(pos, r.get("extent_unit"))
            m["action"] = locator_mod.action(uri=r.get("uri"), external_id=r["external_id"],
                                             locator_type=r.get("extent_unit"), position=pos,
                                             ref=ref, lead=lead)
        ep["moments"].append(m)
    ordered = sorted(episodes.values(), key=lambda e: (e["date"] or ""), reverse=True)
    edges = []
    for e in store.lore_edges(n["id"]):
        other_slug, other_name, direction = (e["b_slug"], e["b_name"], "out") if e["a"] == n["id"] \
            else (e["a_slug"], e["a_name"], "in")
        other = store.lore_node(other_slug)
        if other is None or other["status"] != "published":
            continue
        edges.append({"slug": other_slug, "name": other_name, "kind": other["kind"],
                      "hue": style_of(styles, other["kind"])["hue"],
                      "relation": e["relation"], "direction": direction, "weight": e["weight"],
                      "note": e["note"]})
    backlinks = [{"slug": o["slug"], "name": o["name"], "kind": o["kind"], "hue": style_of(styles, o["kind"])["hue"]}
                 for o in store.lore_nodes(status="published")
                 if o["slug"] != slug and slug in links_in(o.get("body"))]
    st = style_of(styles, n["kind"])
    return {"slug": n["slug"], "kind": n["kind"], "kind_label": st["label"], "hue": st["hue"],
            "name": n["name"], "aliases": n["aliases"],
            "summary": n["summary"], "body": n["body"], "links": links_in(n["body"]),
            "entity": (store.entity_names().get(n["entity_id"]) if n.get("entity_id") is not None else None),
            "episodes": ordered, "people": people, "edges": edges, "backlinks": backlinks,
            "first": ordered[-1]["date"] if ordered else None,
            "last": ordered[0]["date"] if ordered else None,
            "updated_at": n["updated_at"]}


def of_content(store, content, *, lead: float = 0.0) -> dict[str, Any]:
    """What one episode is made of: published nodes with their moments here.

    Authored refs are counted apart from derived ones and ranked first, so a
    phrase match does not borrow the standing of a quote a reader chose."""
    out: dict[str, dict] = {}
    styles = kind_styles(store)
    for r in store.lore_refs_for_content(content.id):
        if r.get("status") != "published":
            continue
        n = out.setdefault(r["slug"], {"slug": r["slug"], "kind": r["kind"], "name": r["name"],
                                       "kind_label": style_of(styles, r["kind"])["label"],
                                       "hue": style_of(styles, r["kind"])["hue"],
                                       "summary": r["summary"], "authored": 0, "derived": 0, "moments": []})
        authored = r.get("produced_by_run_id") is None
        n["authored" if authored else "derived"] += 1
        pos = _play_from(r)
        if not authored or pos is None:
            continue
        ref = moment_mod.ref(content.external_id, pos)
        n["moments"].append({
            "role": r.get("role"), "quote": r.get("quote"), "seconds": pos,
            "until": r.get("end_pos"), "ref": ref,
            "at": locator_mod.format_position(pos, content.extent_unit),
            "action": locator_mod.action(uri=content.uri, external_id=content.external_id,
                                         locator_type=content.extent_unit, position=pos,
                                         ref=ref, lead=lead)})
    nodes = sorted(out.values(), key=lambda n: (-n["authored"], -n["derived"], n["name"]))
    for n in nodes:
        n["moments"].sort(key=lambda m: m["seconds"])
    return {"external_id": content.external_id,
            "nodes": nodes,
            "authored": sum(n["authored"] for n in nodes),
            "derived": sum(n["derived"] for n in nodes)}


def fold(text: str) -> str:
    """A name as a query meets it: case, punctuation and a leading "the"
    dropped, so "The the bet" and "EEL-PIT!" are one name."""
    t = re.sub(r"[^0-9a-z]+", " ", (text or "").lower()).strip()
    return re.sub(r"^the ", "", t)


def names(store) -> dict[str, list[int]]:
    """Every published node's folded name and aliases, to the nodes carrying
    it. The caller caches it."""
    out: dict[str, list[int]] = {}
    for n in store.lore_nodes(status="published"):
        for name in {fold(x) for x in [n["name"], *n["aliases"]]}:
            if name:
                out.setdefault(name, []).append(n["id"])
    return out


def match(q: str, index: dict[str, list[int]], graph_nodes: list[dict]) -> dict[str, Any] | None:
    """The one node a search names, for the card above its results.

    The whole query must be a name or alias, folded, not a substring. On a
    shared name, the node with the most authored refs wins."""
    ids = index.get(fold(q), [])
    by_id = {n["id"]: n for n in graph_nodes}
    found = [by_id[i] for i in ids if i in by_id]
    if not found:
        return None
    best = max(found, key=lambda n: (n["authored"], n["refs"], -n["id"]))
    return {k: best[k] for k in ("slug", "kind", "kind_label", "hue", "name", "summary",
                                 "refs", "episodes", "first", "last")}


def search(store, q: str, limit: int = 12) -> list[dict[str, Any]]:
    """Published nodes whose name, alias or summary contains `q`, name
    matches first."""
    needle = (q or "").strip().lower()
    if not needle:
        return []
    hits = []
    for n in store.lore_nodes(status="published"):
        hay_name = (n["name"] or "").lower()
        aliases = " ".join(n["aliases"]).lower()
        rank = 0 if needle in hay_name else 1 if needle in aliases else 2 if needle in (n["summary"] or "").lower() else None
        if rank is not None:
            hits.append((rank, n["name"], {"slug": n["slug"], "kind": n["kind"], "name": n["name"],
                                          "summary": n["summary"]}))
    hits.sort(key=lambda h: (h[0], h[1]))
    return [h[2] for h in hits[:limit]]
