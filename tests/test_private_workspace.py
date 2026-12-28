"""A private workspace, runnable without a network:

    ./venv/bin/python tests/test_private_workspace.py

The route sweep asks EVERY route on the public router, so a read added later
that forgets the gate fails here.
"""
import json
import pathlib
import re
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from src import config as config_mod  # noqa: E402
from src import management as management_mod  # noqa: E402
from src import public as public_mod  # noqa: E402
from src import serving  # noqa: E402
from src.adapters.sqlite_store import SqliteStore  # noqa: E402
from src.models import Content, Observation  # noqa: E402

PASS = FAIL = 0


def check(name, got, want):
    global PASS, FAIL
    if got == want:
        PASS += 1
    else:
        FAIL += 1
        print(f"  FAIL {name}\n       got  {got!r}\n       want {want!r}")


tmp = tempfile.TemporaryDirectory()
root = pathlib.Path(tmp.name)
db = root / "t.db"
cfg = config_mod.Config(
    store=config_mod.StoreConfig(url=f"sqlite:///{db}", media_dir=str(root)),
    search=config_mod.SearchConfig(backend="fts5", index="segments"),
    raw={"admin": {"token": "atok"}, "dispatch": {"token": "dtok"},
         "service": {"poll_s": 1}, "ingest": {}, "media": {}, "search": {},
         "embed": {"model": "sentence-transformers/all-MiniLM-L6-v2"}})

rootstore = SqliteStore(str(db), workspace="pub")
serving.state.clear()
serving._workspaces.clear()
serving.forget_privacy()
serving.state.update(cfg=cfg, root=rootstore, log=lambda m: None)

app = FastAPI()
app.include_router(management_mod.router)
app.include_router(management_mod.workspace_router)
app.include_router(public_mod.router)
client = TestClient(app)
ADMIN = {"X-Promythium-Token": "atok"}

for slug in ("priv", "other"):
    client.post("/api/workspaces", headers=ADMIN, json={"slug": slug, "name": slug})
for slug, ext in (("pub", "open01"), ("priv", "secret01"), ("other", "other01")):
    s = SqliteStore(str(db), workspace=slug)
    s.upsert_content(Content(id=None, type="episode", external_id=ext,
                             title=f"{slug} one", extent=600.0,
                             extent_unit="seconds", uri=f"u://{ext}"))
    s.close()


def ids(r):
    return [c["external_id"] for c in r.json().get("content", [])] if r.status_code == 200 else r.status_code


# The control: without it, every 404 below could be a broken fixture rather than the gate.
check("control: a workspace that is not private answers anyone",
      ids(client.get("/api/priv/content")), ["secret01"])

check("making a workspace private needs the admin token",
      client.post("/api/workspaces/priv/private").status_code, 401)
made = client.post("/api/workspaces/priv/private", headers=ADMIN).json()
tok = made.get("read_token", "")
check("the token is handed over once, and is long", (made.get("private"), len(tok) >= 40), (True, True))
other_tok = client.post("/api/workspaces/other/private", headers=ADMIN).json()["read_token"]
check("the store keeps a digest, never the token",
      (lambda meta: (meta.get("read_token_sha256") == serving.token_digest(tok),
                     tok in json.dumps(meta)))(serving.resolve("priv").store.workspace_metadata()),
      (True, False))

unknown = client.get("/api/nosuch/content")
check("an unknown slug's 404 names only the public workspaces",
      (unknown.status_code, unknown.json().get("detail")),
      (404, "no workspace 'nosuch'. Known: pub"))

refused = client.get("/api/priv/content")
check("without a token a private workspace is the 404 an unknown slug gets, word for word",
      (refused.status_code, refused.json().get("detail") if isinstance(refused.json(), dict) else None),
      (404, "no workspace 'priv'. Known: pub"))
check("a wrong token is refused the same way",
      client.get("/api/priv/content", headers={"X-Promythium-Token": "nope"}).status_code, 404)
check("another private workspace's token does not open this one",
      client.get("/api/priv/content", headers={"X-Promythium-Token": other_tok}).status_code, 404)

ok = client.get("/api/priv/content", headers={"X-Promythium-Token": tok})
check("its own token reads it", ids(ok), ["secret01"])
check("...and the answer is cached nowhere", ok.headers.get("cache-control"), "private, no-store")
check("the admin token reads it too (the operator)",
      ids(client.get("/api/priv/content", headers=ADMIN)), ["secret01"])
check("a public workspace's answer is not marked private",
      (ids(client.get("/api/pub/content")),
       client.get("/api/pub/content").headers.get("cache-control")),
      (["open01"], None))

# Required query parameters are left out on purpose: the gate must answer before
# validation does.
FILL = {"external_id": "secret01", "seconds": "5", "track": "1", "name": "x",
        "slug": "x", "ref": "secret01@5.00", "pass_name": "x", "kind": "x"}
swept, leaked = 0, []
for route in public_mod.router.routes:
    if "{workspace}" not in route.path or "GET" not in route.methods:
        continue
    path = re.sub(r"\{(\w+)\}", lambda m: "priv" if m[1] == "workspace" else FILL.get(m[1], "x"),
                  route.path)
    swept += 1
    got = client.get(path)
    if got.status_code != 404 or "priv" in got.text.split("Known:")[-1]:
        leaked.append((route.path, got.status_code))
_declared = len(re.findall(r'@router\.get\("/api/\{workspace\}',
                           (pathlib.Path(__file__).resolve().parents[1] / "src" / "public.py").read_text()))
check("the sweep asked every read the source declares, and there are many",
      (swept, swept > 30), (_declared, True))
check("EVERY public read refuses a private workspace without its token", leaked, [])

check("the workspace listing leaves it out for a stranger",
      sorted(w["slug"] for w in client.get("/api/workspaces").json()), ["pub"])
check("...and shows it to the operator",
      sorted(w["slug"] for w in client.get("/api/workspaces", headers=ADMIN).json()),
      ["other", "priv", "pub"])
check("public_slugs (what /healthz lists) leaves it out", serving.public_slugs(), ["pub"])
_svc = (pathlib.Path(__file__).resolve().parents[1] / "src" / "service.py").read_text()
_health = _svc[_svc.index("def healthz"):_svc.index("\n\n\n", _svc.index("def healthz"))]
check("/healthz names workspaces through public_slugs, not the raw listing",
      ("public_slugs()" in _health, "list_workspaces()" in _health), (True, False))
got = client.get("/api/workspaces/priv", headers=ADMIN).json()
check("the admin view says private and never carries the digest or the token",
      (got.get("private"), "read_token" in json.dumps(got)), (True, False))

check("media from a private workspace is cached nowhere",
      public_mod._media_cache(serving.resolve("priv")), "private, no-store")
check("media from a public one keeps its day in the cache",
      public_mod._media_cache(serving.resolve("pub")), "public, max-age=86400")
_pub_src = (pathlib.Path(__file__).resolve().parents[1] / "src" / "public.py").read_text()
check("no route in public.py writes a public cache header of its own",
      _pub_src.count('"public, max-age=86400"'), 1)

new = client.post("/api/workspaces/priv/private", headers=ADMIN).json()["read_token"]
check("a rotated token stops the old one at once on the process that rotated it",
      (client.get("/api/priv/content", headers={"X-Promythium-Token": tok}).status_code,
       ids(client.get("/api/priv/content", headers={"X-Promythium-Token": new}))),
      (404, ["secret01"]))
# host-work opens it up; this process has not been told
serving.resolve("priv").store.set_workspace_metadata({"private": None, "read_token_sha256": None})
check("another process's change is not believed before the cache lapses",
      client.get("/api/priv/content").status_code, 404)
if serving._privacy["at"] is not None:
    serving._privacy["at"] -= serving.PRIVACY_TTL_S + 1
check("...and is believed once it has, without a restart",
      ids(client.get("/api/priv/content")), ["secret01"])

client.post("/api/workspaces/priv/private", headers=ADMIN)
check("making it public again needs the admin token",
      client.delete("/api/workspaces/priv/private").status_code, 401)
check("made public again, anyone reads it",
      (client.delete("/api/workspaces/priv/private", headers=ADMIN).json(),
       ids(client.get("/api/priv/content"))),
      ({"slug": "priv", "private": False}, ["secret01"]))


# A private workspace's own recordings: only with its token, only video, only as a
# link that expires. Signing is faked; what is pinned is who gets one.
_signed = []
public_mod.storage_mod.signed_url = (lambda key, expires_s=3600, from_bucket=None, content_type=None:
                                     _signed.append((key, expires_s, content_type)) or f"https://signed/{key}")


def _media(slug, ext, key):
    st = SqliteStore(str(db), workspace=slug)
    st.set_media_key(st.find_content_by_external_id(ext).id, key)
    st.close()


_media("pub", "open01", "audio/pub/open01.mp4")
_media("other", "other01", "audio/other/other01.opus")
OT = {"X-Promythium-Token": other_tok}
check("a PUBLIC workspace's recording is never handed out, as if there were no such route",
      client.get("/api/pub/content/open01/recording").status_code, 404)
check("a private workspace's recording needs its token",
      client.get("/api/other/content/other01/recording").status_code, 404)
_snd = client.get("/api/other/content/other01/recording", headers=OT)
check("sound alone is served as sound, typed for an audio player (#40)",
      (_snd.status_code, _snd.json().get("content_type"), _signed[-1]),
      (200, "audio/ogg", ("audio/other/other01.opus", public_mod.RECORDING_TTL_S, "audio/ogg")))
_kf = SqliteStore(str(db), workspace="other")
_kf_id = _kf.find_content_by_external_id("other01").id
_kf_run = _kf.start_run("frames", _kf_id)
_kf.replace_observations(_kf_id, [Observation(id=None, content_id=_kf_id, locator_type="seconds", start_pos=0.0,
                                              end_pos=0.0, modality="image", evidence_type="keyframe",
                                              produced_by_run_id=_kf_run)],
                         modality="image", evidence_types={"keyframe"}, run_id=_kf_run)
_kf.close()
check("a video kept only as its audio is not handed out: its picture is gone, and the source plays it",
      client.get("/api/other/content/other01/recording", headers=OT).status_code, 404)
_signed.clear()
_media("other", "other01", "audio/other/other01.mp4")
_rec = client.get("/api/other/content/other01/recording", headers=OT)
check("its stored video is a signed link that expires, typed for a video player",
      (_rec.status_code, _rec.json().get("url"), _rec.json().get("content_type"),
       _rec.headers.get("cache-control"), _signed[-1]),
      (200, "https://signed/audio/other/other01.mp4", "video/mp4", "private, no-store",
       ("audio/other/other01.mp4", public_mod.RECORDING_TTL_S, "video/mp4")))
check("signing happened only for the one request that may have it", len(_signed), 1)

# With no object storage the file is on this disk, and the service plays it itself.
def _on_disk(slug, ext, path):
    st = SqliteStore(str(db), workspace=slug)
    cid = st.find_content_by_external_id(ext).id
    st.set_media_key(cid, None)
    st.set_media_path(cid, str(path))
    st.close()


_file = root / "other01.mp4"
_file.write_bytes(b"0123456789")
_on_disk("other", "other01", _file)
_on_disk("pub", "open01", _file)
_rec = client.get("/api/other/content/other01/recording", headers=OT)
_play = _rec.json().get("url") or "/none"
check("a video on this disk is played from the service",
      (_rec.status_code, _play, _rec.json().get("content_type")),
      (200, "/api/other/content/other01/recording/file", "video/mp4"))
_part = client.get(_play, headers={**OT, "Range": "bytes=2-4"})
check("...in ranges, so a player can seek, and kept by no shared cache",
      (_part.status_code, _part.content, _part.headers.get("content-type"), _part.headers.get("cache-control")),
      (206, b"234", "video/mp4", "private, no-store"))
check("...only with the token", client.get(_play).status_code, 404)
check("...and never from a public workspace",
      client.get("/api/pub/content/open01/recording/file").status_code, 404)
_file.unlink()
check("a file that is gone is nothing to play",
      [client.get(u, headers=OT).status_code for u in (_play, "/api/other/content/other01/recording")], [404, 404])

# A face picture in a private workspace. A browser keeps the token header across a
# redirect, so a caller that sends one can ask for the signed address instead.
_kf = SqliteStore(str(db), workspace="other")
_kf_run = _kf.start_run("detect_faces", _kf_id)
_kf.replace_observations(_kf_id, [Observation(id=None, content_id=_kf_id, locator_type="seconds", start_pos=0.0,
                                              end_pos=1.0, modality="face", evidence_type="face_track",
                                              evidence={"track": 7, "crop_key": "crops/other/other01/00007.jpg"},
                                              produced_by_run_id=_kf_run)],
                         modality="face", evidence_types={"face_track"}, run_id=_kf_run)
_kf.close()
_crop = "/api/other/crop/other01/7"
check("a private face picture needs the token, however it is asked for",
      [client.get(u, follow_redirects=False).status_code for u in (_crop, f"{_crop}?redirect=false")], [404, 404])
_r = client.get(_crop, headers=OT, follow_redirects=False)
check("...and is a redirect to its signed link by default",
      (_r.status_code, _r.headers.get("location")), (302, "https://signed/crops/other/other01/00007.jpg"))
_r = client.get(f"{_crop}?redirect=false", headers=OT, follow_redirects=False)
check("...or that link in the answer, for a caller that must not follow one, kept by no shared cache",
      (_r.status_code, _r.text, _r.headers.get("cache-control")),
      (200, '{"url":"https://signed/crops/other/other01/00007.jpg"}', "private, no-store"))

# An element that loads by address cannot send the token, so only Picture may hold one.
_console_src = pathlib.Path(__file__).resolve().parents[1] / "console" / "src"
_loads = {}
for _f in sorted(_console_src.rglob("*.tsx")):
    _n = len(re.findall(r"<(?:img|image|picture|video|audio|source|track|iframe|embed|object)\b", _f.read_text()))
    if _n:
        _loads[_f.relative_to(_console_src).as_posix()] = _n
check("the console draws every picture through Picture, which sends the token",
      _loads, {"components/Picture.tsx": 1})

check("keeping video is the admin's switch",
      client.post("/api/other/admin/keep-video", json={"keep": True}).status_code, 401)
client.post("/api/other/admin/keep-video", headers=ADMIN, json={"keep": True})
_meta = serving.resolve("other").store.workspace_metadata()
check("keeping video marks the workspace and holds retain, which would discard it again",
      (_meta.get("keep_video"), "retain" in (_meta.get("holds") or {})), (True, True))
client.post("/api/other/admin/keep-video", headers=ADMIN, json={"keep": False})
_meta = serving.resolve("other").store.workspace_metadata()
check("...and lifting it lifts both",
      (_meta.get("keep_video"), "retain" in (_meta.get("holds") or {})), (None, False))

serving.state.clear()
serving._workspaces.clear()
serving.forget_privacy()
rootstore.close()
tmp.cleanup()

print(f"\n{PASS} passed, {FAIL} failed")
sys.exit(1 if FAIL else 0)
