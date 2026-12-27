"""Documents (#42), against a real store, real routes and the real engine:

    PYTHONPATH=../promythium-engine ./venv/bin/python tests/test_documents.py

A PDF and a text file through the upload door, what may run over each, the
engine's own reading of the PDF posted back through dispatch, and the routes a
review reads: the text with its positions and the pictures of the pages.
"""
import pathlib
import sys
import tempfile
import types

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from promythium_engine.core import Engine  # noqa: E402
from promythium_engine.types import as_jsonable  # noqa: E402

from src import agent as agent_mod  # noqa: E402
from src import config as config_mod  # noqa: E402
from src import dispatch as dispatch_mod  # noqa: E402
from src import library as library_mod  # noqa: E402
from src import management as management_mod  # noqa: E402
from src import public as public_mod  # noqa: E402
from src import purge as purge_mod  # noqa: E402
from src import scheduler as scheduler_mod  # noqa: E402
from src import serving  # noqa: E402
from src import storage  # noqa: E402
from src.adapters.sqlite_store import SqliteStore  # noqa: E402

PASS = FAIL = 0


def check(name, got, want):
    global PASS, FAIL
    if got == want:
        PASS += 1
    else:
        FAIL += 1
        print(f"  FAIL {name}\n       got  {got!r}\n       want {want!r}")


def pdf(pages) -> bytes:
    """Per page, (x, y, text) lines of 12pt Helvetica on 612x792 points;
    an empty page has no text."""
    objs = ["<< /Type /Catalog /Pages 2 0 R >>", None,
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    kids = []
    for lines in pages:
        stream = "".join(f"BT /F1 12 Tf {x} {y} Td ({t}) Tj ET\n" for x, y, t in lines)
        objs.append(f"<< /Length {len(stream)} >>\nstream\n{stream}endstream")
        objs.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                    f"/Resources << /Font << /F1 3 0 R >> >> /Contents {len(objs)} 0 R >>")
        kids.append(len(objs))
    objs[1] = f"<< /Type /Pages /Kids [{' '.join(f'{k} 0 R' for k in kids)}] /Count {len(kids)} >>"
    out, offs = "%PDF-1.4\n", []
    for i, o in enumerate(objs, 1):
        offs.append(len(out))
        out += f"{i} 0 obj\n{o}\nendobj\n"
    xref = len(out)
    out += (f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n"
            + "".join(f"{o:010d} 00000 n \n" for o in offs)
            + f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n")
    return out.encode("latin-1")


tmp = tempfile.TemporaryDirectory()
root = pathlib.Path(tmp.name)
cfg = config_mod.Config(
    store=config_mod.StoreConfig(url=f"sqlite:///{root / 't.db'}", media_dir=str(root / "media")),
    search=config_mod.SearchConfig(backend="fts5", index="segments"),
    raw={"admin": {"token": "atok"}, "dispatch": {"token": "dtok"},
         "scheduler": {"lease_s": 900}, "media": {}, "search": {}, "ingest": {},
         "pages": {"dir": str(root / "pages")}})
store = SqliteStore(str(root / "t.db"), workspace="w")
serving.state.clear()
serving._workspaces.clear()
serving.forget_privacy()
serving.state.update(cfg=cfg, root=store, log=lambda m: None)
app = FastAPI()
for r in (dispatch_mod.router, management_mod.router, management_mod.workspace_router,
          public_mod.router):
    app.include_router(r)
client = TestClient(app)
ADMIN = {"X-Promythium-Token": "atok"}
ENGINE = {"X-Dispatch-Token": "dtok"}

THREE = pdf([[(72, 700, "First line"), (72, 686, "goes on"), (72, 600, "A new passage")],
             [],
             [(72, 700, "Third page")]])


def upload(external_id, suffix, body, **params):
    q = "&".join(f"{k}={v}" for k, v in params.items())
    return client.post(f"/api/w/admin/content/upload?external_id={external_id}&suffix={suffix}"
                       + (f"&{q}" if q else ""), headers=ADMIN, content=body)


# Upload.
r = upload("doc", "pdf", THREE, title="A paper")
doc = store.find_content_by_external_id("doc")
check("upload: a PDF is a document, its pages counted, its length left to the reading",
      (r.status_code, doc.type, doc.extent, doc.extent_unit, doc.metadata.get("pages")),
      (201, "document", None, "char_offset", {"count": 3}))
r = upload("cut", "pdf", THREE + b"9 0 obj\n<< /Length 9000 >>\nstream\n" + b"x" * 3000)
check("upload: a PDF cut while its last part was arriving is refused and kept nowhere",
      (r.status_code, "truncated" in r.text, store.find_content_by_external_id("cut"),
       sorted(p.name for p in (root / "media").iterdir())),
      (422, True, None, ["doc.pdf"]))
r = upload("notes", "md", "﻿# Notes\r\n\r\nSome words\r\n".encode())
notes = store.find_content_by_external_id("notes")
check("upload: a text file is text, its length its characters once line ends are plain",
      (r.status_code, notes.type, notes.extent, notes.extent_unit),
      (201, "text", float(len("# Notes\n\nSome words\n")), "char_offset"))
check("upload: a text file that is not UTF-8 is refused, not guessed at",
      (upload("latin", "txt", "caf\xe9".encode("latin-1")).status_code,
       store.find_content_by_external_id("latin")), (422, None))
check("library: a PDF is shown as pages, a text file as text",
      (library_mod.kind(doc), library_mod.kind(notes)), ("pages", "text"))

# What may run over each.
check("scheduler: a document's free capabilities are its text and its pages, a text file's its text",
      ([c for c in scheduler_mod.free_capabilities()
        if scheduler_mod.viable(c, "document") and c in ("document_text", "pages", "transcription")],
       [c for c in ("document_text", "pages") if scheduler_mod.viable(c, "text")],
       [c for c in ("document_text", "pages") if scheduler_mod.viable(c, "video")]),
      (["document_text", "pages"], ["document_text"], []))
check("request: pages over a text file is refused by name",
      (lambda r: (r.status_code, "pages" in r.text))(client.post(
          "/api/w/requests", headers=ADMIN,
          json={"capabilities": ["pages"], "content_ids": [notes.id]})), (422, True))

# Through dispatch, with the real engine's reading of the uploaded bytes.
r = client.post("/api/w/requests", headers=ADMIN,
                json={"capabilities": ["document_text", "pages"], "content_ids": [doc.id]})
check("request: text and pages over a document are accepted", r.status_code in (200, 201), True)
job = client.post("/api/dispatch/claim", headers=ENGINE,
                  json={"capabilities": ["document_text", "pages"]}).json()
check("claim: one job for the document, both capabilities, its pictures' place named",
      (job["content"]["external_id"], sorted(u["capability"] for u in job["units"]),
       job["media"]["filename"], job["artifacts"]["pages"]),
      ("doc", ["document_text", "pages"], "doc.pdf", "w/doc"))
bundle = Engine().extract(str(root / "media" / "doc.pdf"),
                          capabilities=("document_text", "pages"), scratch=root / "scratch")
check("engine: it read the uploaded file", bundle.errors, {})

posted = []
fake = types.SimpleNamespace(
    log=lambda m: None, _fail=lambda job, unit, err: posted.append(("failed", err)),
    _post=lambda job, unit, body: posted.append((unit["run_id"], body)))
agent_mod.Agent._post_results(fake, job, {u["capability"]: u for u in job["units"]},
                              as_jsonable(bundle))
check("agent: the pages post before the text, which makes the document's traits ready (#47)",
      [b["capability"] for _, b in posted], ["pages", "document_text"])
for run_id, body in posted:
    r = client.post(f"/api/dispatch/w/jobs/{run_id}/result", headers=ENGINE, json=body)
    check(f"result: {body['capability']} lands", (r.status_code, r.json().get("status")), (200, "done"))

# The pictures as the agent leaves them.
place = types.SimpleNamespace(cfg=cfg)
staged = agent_mod.Agent._place_artifacts(place, job, root / "scratch")
check("agent: the page pictures move from the scratch to the pages root, by content",
      ([(k, s) for k, s, _ in staged],
       sorted(p.name for p in (root / "pages" / "w" / "doc").iterdir())),
      ([("pages", "w/doc")], ["000001.jpg", "000002.jpg", "000003.jpg"]))

doc = store.find_content_by_external_id("doc")
text = "First line\ngoes on\n\nA new passage\n\n\n\nThird page"
check("persist: the length is the text's, once read",
      (doc.extent, doc.metadata["document"]), (float(len(text)), {
          "length": len(text), "model": "text layer", "ocr_pages": []}))
check("persist: each page's size, as the page is shown",
      doc.metadata["pages"], {"count": 3, "sizes": [[612.0, 792.0]] * 3})

t = client.get("/api/w/content/doc/text").json()
check("text: each passage with its own words, offsets and page",
      [(p["text"], p["start"], p["end"], p["page"], len(p["boxes"])) for p in t["passages"]],
      [("First line\ngoes on", 0, 18, 1, 2), ("A new passage", 20, 33, 1, 1),
       ("Third page", 37, 47, 3, 1)])
check("text: every page has a range of the text, an empty page an empty one",
      t["pages"], [{"n": 1, "start": 0, "end": 33}, {"n": 2, "start": 33, "end": 33},
                   {"n": 3, "start": 37, "end": 47}])
check("text: a box is a fraction of the page", all(
    0 <= v <= 1 for p in t["passages"] for b in p["boxes"] for v in b), True)
check("text: narrowed to one page",
      [p["text"] for p in client.get("/api/w/content/doc/text?page=3").json()["passages"]],
      ["Third page"])
check("text: none before the text is read",
      client.get("/api/w/content/notes/text").status_code, 404)

pic = client.get("/api/w/content/doc/pages/2")
check("pages: a page's picture, from disk where there is no object storage",
      (pic.status_code, pic.headers["content-type"], pic.content[:2]),
      (200, "image/jpeg", b"\xff\xd8"))
# a stray picture past the last page, so only the page count can refuse it
(root / "pages" / "w" / "doc" / "000004.jpg").write_bytes(b"\xff\xd8 not a page")
check("pages: none beyond the last page, or before the first, whatever is on disk",
      [(lambda r: (r.status_code, r.json()["detail"]))(client.get(f"/api/w/content/doc/pages/{n}"))
       for n in (4, 0)],
      [(404, "no page 4 in this content"), (404, "no page 0 in this content")])
check("detail: a document says its pages and its reading",
      {k: client.get("/api/w/content/doc").json()[k] for k in ("content_type", "locator_type", "pages")},
      {"content_type": "document", "locator_type": "char_offset",
       "pages": {"count": 3, "sizes": [[612.0, 792.0]] * 3}})

check("dispatch: a node may write a page picture under its own key, and nothing else",
      (dispatch_mod._artifact_key("w", "doc", "pages", "000002.jpg"),
       dispatch_mod._artifact_key("w", "doc", "pages", "../x.jpg")),
      ("pages/w/doc/000002.jpg", None))

cleared = []
_saved = (storage.can_write, storage.bucket, storage.private_bucket, storage.delete_prefix,
          storage.delete_object)
storage.can_write, storage.bucket, storage.private_bucket = (lambda: True), (lambda: "pub"), (lambda: "")
storage.delete_prefix = lambda prefix, from_bucket=None: cleared.append(prefix) or 0
storage.delete_object = lambda key, from_bucket=None: True
try:
    purge_mod.purge_content(store, doc, log=lambda m: None)
finally:
    (storage.can_write, storage.bucket, storage.private_bucket, storage.delete_prefix,
     storage.delete_object) = _saved
check("purge: a document's page pictures go with it", "pages/w/doc/" in cleared, True)

# Findings by trait, a page at a time (#47), one capability across media (#49). The
# requests here name it by its old name, `document_traits`, which still reads.
from src import document_traits as dt  # noqa: E402
from src.scheduler import REFUSAL_MARKERS  # noqa: E402

TRAITS = [{"slug": "bold", "name": "Bold", "definition": "says something daring"}]
pdf_id = store.find_content_by_external_id("doc").id
r = client.post("/api/w/requests", headers=ADMIN,
                json={"capabilities": ["document_traits"], "content_ids": [pdf_id],
                      "params": {"document_traits": {"traits": TRAITS}}})
check("request: findings by trait over a document are taken under their old name, as one capability",
      (r.status_code, r.json().get("capabilities")), (201, ["trait_findings"]))
_states = {cap: st for cap, st in client.get(f"/api/w/media/doc/processing", headers=ADMIN).json()["capabilities"].items()}
check("...and over a document they wait on its text, never on speech or frames",
      [(c, _states.get(c)) for c in ("document_text", "transcription", "keyframes")],
      [("document_text", "done"), ("transcription", "not_viable"), ("keyframes", "not_viable")])
est = client.post("/api/w/requests/estimate", headers=ADMIN,
                  json={"capabilities": ["document_traits"], "content_ids": [pdf_id],
                        "params": {"document_traits": {"traits": TRAITS}}}).json()
check("estimate: a document's units are its pages with text",
      [(c["name"], c.get("units"), c.get("unit")) for c in est["capabilities"] if c["name"] == "trait_findings"],
      [("trait_findings", 2.0, "page")])
job = client.post("/api/dispatch/claim", headers=ENGINE, json={"capabilities": ["document_traits"]}).json()
unit = job["units"][0]
given = unit["input"]
check("payload: one item a page that has text, its passages marked, said to be a document's, the traits",
      ([i["text"] for i in given["items"]], given.get("medium"), "instruction" in given, given["traits"], sorted(given["version"])),
      (["[p=1] First line\ngoes on\n\n[p=2] A new passage", "[p=1] Third page"], "document", False,
       TRAITS, ["bold"]))
check("payload: each item names its unit by its characters, as a marker will",
      [i["ref"] for i in given["items"]], ["0:33", "37:47"])

hit = lambda trait, heat, quote: {"trait": trait, "heat": heat, "why": f"{trait} at heat {heat}", "quote": quote}
answer = {"items": [{"idx": 0, "ref": "0:33", "traits": [hit("bold", 4, "a new passage."), hit("bold", 5, "never written"),
                                                         hit("bold", 2, "First line"), hit("nope", 5, "First line")]},
                    {"idx": 1, "ref": "37:47", "traits": []}],
          "model": "m", "elapsed_s": 1.0, "failed": [], "frames": 0,
          "version": given["version"], "refs": {"0": "0:33", "1": "37:47"}}
r = client.post(f"/api/dispatch/w/jobs/{unit['run_id']}/result", headers=ENGINE,
                json={"capability": "document_traits", "result": answer})
check("result: lands", (r.status_code, r.json().get("status")), (200, "done"))
got = client.get("/api/w/content/doc/moment_traits").json()
check("served: only a hit quoted from a passage, warm enough and of an asked trait, on its page",
      (got["status"], got["traits"], [(m["trait"], m["heat"], m["page"], m["quote"], m["cite"]) for m in got["moments"]]),
      ("ready", ["bold"], [("bold", 4, 1, "a new passage.", "p. 1")]))
check("served at /findings too, the same",
      client.get("/api/w/content/doc/findings").json() == got, True)
again = client.post("/api/dispatch/claim", headers=ENGINE, json={"capabilities": ["document_traits"]})
check("resumed: a page judged for a trait is not handed over again", again.status_code, 204)

MORE = TRAITS + [{"slug": "odd", "name": "Odd", "definition": "something strange"}]
# a later request, as a person adding a trait makes one: runs are stamped to the second,
# and one in the request's own second already satisfies it
import time as _time  # noqa: E402
_time.sleep(1.1)
client.post("/api/w/requests", headers=ADMIN, json={"capabilities": ["document_traits"], "content_ids": [pdf_id],
                                                    "params": {"document_traits": {"traits": MORE}}})
job2 = client.post("/api/dispatch/claim", headers=ENGINE, json={"capabilities": ["document_traits"]}).json()
unit2 = job2["units"][0]
check("a trait added later: every page is judged again for it",
      ([i["ref"] for i in unit2["input"]["items"]], sorted(unit2["input"]["version"])), (["0:33", "37:47"], ["bold", "odd"]))
refused = f"{REFUSAL_MARKERS[0]}SAFETY)"
answer2 = {"items": [{"idx": 0, "ref": "0:33", "traits": [hit("odd", 3, "goes on"), hit("bold", 4, "A new passage")]}], "model": "m", "elapsed_s": 1.0,
           "failed": [[1, refused]], "frames": 0, "version": unit2["input"]["version"], "refs": {"0": "0:33", "1": "37:47"}}
client.post(f"/api/dispatch/w/jobs/{unit2['run_id']}/result", headers=ENGINE,
            json={"capability": "document_traits", "result": answer2})
got = client.get("/api/w/content/doc/moment_traits").json()
check("judged again for every asked trait, as a video's stretch is: the answer replaces the page's findings, in reading order",
      [m["trait"] for m in got["moments"]], ["odd", "bold"])
check("a finding is its quote's own characters, inside the passage it is in",
      [(m["trait"], m["start"], m["end"], m["passage_start"], m["passage_end"]) for m in got["moments"]],
      [("odd", 11.0, 18.0, 0.0, 18.0), ("bold", 20.0, 33.0, 20.0, 33.0)])
check("a refused page is recorded, and not handed over again",
      ([x["unit"] for x in store.find_content_by_external_id("doc").metadata.get("refused_document_traits", [])],
       client.post("/api/dispatch/claim", headers=ENGINE, json={"capabilities": ["document_traits"]}).status_code),
      ([[37, 47]], 204))
# A later request for the same traits buys nothing: every page is judged for both
# at their versions, or was refused.
_time.sleep(1.1)
client.post("/api/w/requests", headers=ADMIN, json={"capabilities": ["document_traits"], "content_ids": [pdf_id],
                                                    "params": {"document_traits": {"traits": MORE}}})
check("a later request for traits already judged hands over nothing, a refused page included",
      client.post("/api/dispatch/claim", headers=ENGINE, json={"capabilities": ["document_traits"]}).status_code, 204)
# A request stored before #49 named the capability as it was then, and is planned as
# the one it is now.
_time.sleep(1.1)
store.create_request(["document_traits"], [pdf_id],
                     params={"document_traits": {"traits": [{"slug": "older", "name": "Older", "definition": "from before"}]}})
_old = client.post("/api/dispatch/claim", headers=ENGINE, json={"capabilities": ["trait_findings"]})
check("a request stored under the old name is planned under the new, its traits with it",
      (_old.status_code, _old.json()["units"][0]["capability"] if _old.status_code == 200 else None,
       sorted(_old.json()["units"][0]["input"]["version"]) if _old.status_code == 200 else None),
      (200, "trait_findings", ["older"]))
if _old.status_code == 200:
    client.post(f"/api/dispatch/w/jobs/{_old.json()['units'][0]['run_id']}/fail", headers=ENGINE, json={"error": "cleanup"})

# Located as the quote check matches, and cited where a reader finds it.
check("a quote is found in its passage case, curly quotes and runs of whitespace aside, its closing stop dropped",
      [dt.locate("it\u2019s  A Test.", "Well, It's a\ntest of it."), dt.locate("absent", "nothing here"),
       dt.locate("", "x")],
      [(6, 17), None, None])
check("a PDF's finding cites its page; a text file's, its passage's number",
      [dt.cite(3, 12), dt.cite(None, 12), dt.cite(None, None)], ["p. 3", "\u00b6 12", ""])
check("units of a text file: runs of passages of about a page, keyed by their characters",
      [u["key"] for u in dt.units([{"start": i * 3000, "end": i * 3000 + 2500, "text": "x" * 2500, "page": None}
                                   for i in range(3)])],
      [(0, 2500), (3000, 5500), (6000, 8500)])
check("a text file whose passages are short shares a unit among them",
      [len(u["passages"]) for u in dt.units([{"start": i * 10, "end": i * 10 + 5, "text": "short", "page": None}
                                             for i in range(4)])], [4])

# Images (#55): a picture is a document of one page, its words read by OCR.
import cv2  # noqa: E402
import numpy as np  # noqa: E402
_pic = np.full((300, 200, 3), 255, np.uint8)
_pic[20:60, 10:190] = 0
JPG = cv2.imencode(".jpg", _pic)[1].tobytes()
r = upload("photo", "jpg", JPG, title="A photo")
photo = store.find_content_by_external_id("photo")
check("upload: a picture is an image, of one page, its positions characters, its length left to the reading",
      (r.status_code, photo.type, photo.extent, photo.extent_unit, photo.metadata.get("pages"), library_mod.kind(photo)),
      (201, "image", None, "char_offset", {"count": 1}, "image"))
before = sorted(p.name for p in (root / "media").iterdir())
check("upload: a picture cut short, or a file that only calls itself one, is refused and kept nowhere",
      [(lambda r: (r.status_code, "picture failed verification" in r.text))(upload(x, sfx, body))
       for x, sfx, body in (("cutpic", "jpg", JPG[:-300]), ("notpic", "png", THREE))]
      + [store.find_content_by_external_id("cutpic"), sorted(p.name for p in (root / "media").iterdir()) == before],
      [(422, True), (422, True), None, True])
check("scheduler: a picture's free capabilities are its page and its text; it may be judged for traits, never transcribed",
      ([c for c in ("document_text", "pages", "transcription", "keyframes") if scheduler_mod.viable(c, "image")],
       scheduler_mod.viable("trait_findings", "image"), scheduler_mod.after_for("moment_traits", "image")),
      (["document_text", "pages"], True, ("read_document",)))


class _Lines:
    """OCR that reads two lines off the top of any picture it is shown."""
    def read(self, paths):
        raise AssertionError("a picture is read by read_lines")

    def read_lines(self, paths):
        return [[("A SIGN ON", (0.05, 0.07, 0.95, 0.12)), ("THE WALL", (0.05, 0.13, 0.8, 0.2))] for _ in paths]


client.post("/api/w/requests", headers=ADMIN, json={"capabilities": ["document_text", "pages"], "content_ids": [photo.id]})
job = client.post("/api/dispatch/claim", headers=ENGINE, json={"capabilities": ["document_text", "pages"]}).json()
check("claim: one job for the picture, its page and its text",
      (job["content"]["external_id"], sorted(u["capability"] for u in job["units"]), job["media"]["filename"]),
      ("photo", ["document_text", "pages"], "photo.jpg"))
bundle = Engine(overrides={"ocr_reader": _Lines()}).extract(
    str(root / "media" / "photo.jpg"), capabilities=("document_text", "pages"), scratch=root / "picscratch")
posted.clear()
agent_mod.Agent._post_results(fake, job, {u["capability"]: u for u in job["units"]}, as_jsonable(bundle))
for run_id, body in posted:
    client.post(f"/api/dispatch/w/jobs/{run_id}/result", headers=ENGINE, json=body)
agent_mod.Agent._place_artifacts(place, job, root / "picscratch")
photo = store.find_content_by_external_id("photo")
t = client.get("/api/w/content/photo/text").json()
check("persist: the picture's words, read by OCR, as passages on its one page with their boxes; its size in pixels",
      ([(p["text"], p["page"], len(p["boxes"])) for p in t["passages"]], photo.metadata["pages"], t["ocr_pages"]),
      ([("A SIGN ON\nTHE WALL", 1, 2)], {"count": 1, "sizes": [[200.0, 300.0]]}, [1]))
check("pages: the picture served as its page", (lambda r: (r.status_code, r.content[:2]))(client.get("/api/w/content/photo/pages/1")),
      (200, b"\xff\xd8"))
from src.stages import document_traits as dt_stage  # noqa: E402
_pl = dt_stage.payload(store, cfg, photo, {"traits": TRAITS})
check("findings: a picture is judged as one page, on the words in it",
      ([i["ref"] for i in _pl["items"]], _pl["items"][0]["text"], _pl["medium"]),
      (["0:18"], "[p=1] A SIGN ON\nTHE WALL", "document"))

serving.state.clear()
serving._workspaces.clear()
store.close()
tmp.cleanup()

print(f"\n{PASS} passed, {FAIL} failed")
sys.exit(1 if FAIL else 0)
