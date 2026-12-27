import { useCallback, useEffect, useMemo, useState } from "react";
import * as api from "../lib/api";
import type { ContentRow, Manifest, NewRequest, Work } from "../lib/api";
import { CAP_PLAIN } from "../lib/caps";
import { Link, useNav } from "../lib/nav";

/* Per-content state is DERIVED from what the row carries, never a stage
   ledger. The capability list comes from the scheduler (`admin/work`), never
   a copy in the client. The listing's search, sort and filter live in the
   URL, so a filtered view is a link. */

const fmt = (n: number) => n.toLocaleString("en-US");

export function Content({ ws }: { ws: string }) {
  const { route, go } = useNav();
  const { q, sort, looked, page } = route;
  const PER_PAGE = 60;

  const [rows, setRows] = useState<ContentRow[] | null>(null);
  const [count, setCount] = useState(0);
  const [sorts, setSorts] = useState<string[]>([]);
  const [manifest, setManifest] = useState<Manifest | null>(null);
  const [work, setWork] = useState<Work | null>(null);
  const [error, setError] = useState<string | null>(null);

  const [picked, setPicked] = useState<Set<number>>(new Set());
  const [caps, setCaps] = useState<string[]>(["transcription", "diarization"]);
  const [uri, setUri] = useState("");
  const [ctype, setCtype] = useState("episode");
  const [keepUp, setKeepUp] = useState(true);
  const [busy, setBusy] = useState(false);
  const [said, setSaid] = useState<string | null>(null);
  const [bad, setBad] = useState(false);
  const [made, setMade] = useState<NewRequest | null>(null);
  const [pickErr, setPickErr] = useState<string | null>(null);
  const [note, setNote] = useState("");
  const [urgent, setUrgent] = useState(false);
  const [srcs, setSrcs] = useState<api.SourceRow[] | null>(null);

  const [file, setFile] = useState<File | null>(null);
  const [upId, setUpId] = useState("");
  const [upTitle, setUpTitle] = useState("");
  const [upSecs, setUpSecs] = useState<number | undefined>(undefined);
  const [upPct, setUpPct] = useState<number | null>(null);

  const load = useCallback(() => {
    setError(null);
    api.contentList(ws, { q, sort, limit: PER_PAGE, offset: page * PER_PAGE,
                          looked: looked ?? undefined })
      .then((d) => { setRows(d.content); setCount(d.count); setSorts(d.sorts); })
      .catch((e) => setError(String((e as Error)?.message ?? e)));
  }, [ws, q, sort, looked, page]);

  useEffect(load, [load]);

  const loadSources = useCallback(() => {
    api.sources(ws).then(setSrcs).catch(() => setSrcs([]));
  }, [ws]);
  useEffect(loadSources, [loadSources]);
  useEffect(() => {
    api.manifest(ws).then(setManifest).catch(() => setManifest(null));
    api.work(ws).then(setWork).catch(() => setWork(null));
    setPicked(new Set());
  }, [ws]);

  const known = useMemo(() => {
    const seen: string[] = [];
    for (const s of work?.stages ?? []) {
      if (s.capability && !seen.includes(s.capability)) seen.push(s.capability);
    }
    return seen;
  }, [work]);

  const toggle = (id: number) => setPicked((p) => {
    const n = new Set(p);
    n.has(id) ? n.delete(id) : n.add(id);
    return n;
  });
  const allShown = !!rows?.length && rows.every((r) => picked.has(r.id));
  /* Filtering does not unpick, but the count must not hide what left the
     table. */
  const unshown = rows ? [...picked].filter((id) => !rows.some((r) => r.id === id)).length : 0;

  async function addContent(e: React.FormEvent) {
    e.preventDefault();
    if (!uri.trim()) return;
    setBusy(true); setSaid(null); setBad(false);
    try {
      const r = await api.addContent(ws, uri.trim(), ctype,
                                     keepUp ? caps : undefined);
      setSaid(r.kind === "catalogue"
        ? `Added as a source. It is walked in the background, newest first, `
          + `stopping when it reaches what is already here`
          + (keepUp ? ` — and what it finds is processed for ${caps.join(", ")}.`
                    : " — recorded only; ask for processing when you want it.")
        : `Added one work. It is fetched in the background`
          + (keepUp ? ` and processed for ${caps.join(", ")}.` : "."));
      setUri(""); load(); loadSources();
    } catch (err) {
      setBad(true); setSaid(err instanceof Error ? err.message : String(err));
    } finally { setBusy(false); }
  }

  /* The service requires ^[A-Za-z0-9_-]{1,64}$. Derived once and left
     editable: it is the key everything downstream joins on. */
  function slugId(name: string) {
    return name.replace(/\.[^.]+$/, "")
               .replace(/[^A-Za-z0-9_-]+/g, "-")
               .replace(/^-+|-+$/g, "")
               .slice(0, 64) || "upload";
  }

  async function pickFile(f: File | null) {
    setFile(f); setSaid(null); setBad(false); setUpPct(null);
    setUpSecs(undefined);
    if (!f) { setUpId(""); setUpTitle(""); return; }
    setUpId(slugId(f.name));
    setUpTitle(f.name.replace(/\.[^.]+$/, ""));
    /* Without an expected duration the service skips its tail-decode check
       and would accept a truncated file. */
    setUpSecs(await api.probeDuration(f));
  }

  async function upload(e: React.FormEvent) {
    e.preventDefault();
    if (!file || !upId.trim()) return;
    const suffix = (file.name.split(".").pop() || "").toLowerCase();
    if (!/^[a-z0-9]{1,5}$/.test(suffix)) {
      setBad(true);
      setSaid(`"${file.name}" has no usable extension — the service needs one `
              + "to name the file on disk (e.g. mp4, m4a, opus, flac).");
      return;
    }
    setBusy(true); setSaid(null); setBad(false); setUpPct(0);
    try {
      const r = await api.uploadContent(ws, file, {
        external_id: upId.trim(), suffix, type: ctype,
        title: upTitle.trim() || undefined, extent: upSecs,
      }, setUpPct);
      setSaid(`Uploaded ${upId.trim()} — ${fmt(Math.round(r.bytes / 1e6))} MB verified `
              + "on the host. The bytes are already here, so this work skips "
              + "acquisition; select it below and ask for processing.");
      setFile(null); setUpId(""); setUpTitle(""); setUpSecs(undefined);
      load();
    } catch (err) {
      setBad(true); setSaid(err instanceof Error ? err.message : String(err));
    } finally { setBusy(false); setUpPct(null); }
  }

  async function request() {
    if (!picked.size || !caps.length) return;
    setBusy(true); setSaid(null); setBad(false); setMade(null);
    try {
      const r = await api.createRequest(ws, {
        capabilities: caps, content_ids: [...picked],
        note: note.trim() || undefined, priority: urgent ? 10 : 0,
      });
      setMade(r);
      setPicked(new Set()); setNote(""); setUrgent(false);
      api.work(ws).then(setWork).catch(() => { /* keep the last good */ });
    } catch (err) {
      setBad(true); setSaid(err instanceof Error ? err.message : String(err));
    } finally { setBusy(false); }
  }

  const st = manifest?.stats;

  return (
    <div className="pane">
      {!st && (
        <div className="card kv" style={{ marginBottom: "1.2rem" }}>
          <div className="skeleton" style={{ width: "100%" }}><i /></div>
        </div>
      )}
      {st && (
        <div className="card kv" style={{ marginBottom: "1.2rem" }}>
          <div><span className="n">{fmt(st.content_count)}</span><span className="l">works</span></div>
          <div><Link to={{ screen: "people" }}>
            <span className="n">{fmt(st.entities)}</span><span className="l">people</span>
          </Link></div>
          <div><span className="n">{fmt(st.segments)}</span><span className="l">turns</span></div>
          <div><span className="n">{fmt(Math.round(st.extent.value))}</span><span className="l">{st.extent.unit}</span></div>
          <div><Link to={{ screen: "coverage" }}>
            <span className="n">{st.attributed_pct}%</span><span className="l">attributed</span>
          </Link></div>
        </div>
      )}

      <h2 className="sec">Add content</h2>
      <div className="card" style={{ marginBottom: "1.6rem" }}>
        <form className="form" onSubmit={addContent}>
          <div className="row3">
            <div className="field" style={{ gridColumn: "1 / span 2" }}>
              <label htmlFor="uri">Channel, playlist or video address</label>
              <input id="uri" value={uri} spellCheck={false}
                     placeholder="https://youtube.com/@…"
                     onChange={(e) => setUri(e.target.value)} />
            </div>
            <div className="field"><label htmlFor="ct">These are</label>
              <select id="ct" value={ctype} onChange={(e) => setCtype(e.target.value)}>
                <option value="episode">episodes</option>
                <option value="film">films</option>
                <option value="book">books</option>
                <option value="comic_issue">issues</option>
              </select></div>
            <div className="field">
              <label htmlFor="keep">And then</label>
              <select id="keep" value={keepUp ? "process" : "record"}
                      onChange={(e) => setKeepUp(e.target.value === "process")}>
                <option value="process">keep processing</option>
                <option value="record">just record</option>
              </select></div>
          </div>
          <div style={{ display: "flex", gap: ".7rem", alignItems: "center", flexWrap: "wrap" }}>
            <button className="btn" disabled={busy || !uri.trim()}>
              {busy ? "Adding…" : "Add source"}</button>
            <span className="hint" style={{ margin: 0 }}>
              <b>YouTube only</b> — the one source adapter installed. A channel or
              playlist is re-walked in the background; a single video is fetched
              once. <b>Keep processing</b> means whatever it finds later is
              requested too, at this priority.
            </span>
          </div>
          {said && !made && !file && !busy &&
            <p className={bad ? "cond-error" : "hint"} style={{ margin: 0 }}>{said}</p>}
        </form>

        <div className="intake-or"><span>or</span></div>

        <form className="form" onSubmit={upload}>
          <div className="field">
            <label htmlFor="up">A file on this computer</label>
            <input id="up" type="file" accept="audio/*,video/*"
                   onChange={(e) => pickFile(e.target.files?.[0] ?? null)} />
          </div>

          {file && (
            <>
              <div className="row3">
                <div className="field" style={{ gridColumn: "1 / span 2" }}>
                  <label htmlFor="uptitle">Title</label>
                  <input id="uptitle" value={upTitle} spellCheck={false}
                         onChange={(e) => setUpTitle(e.target.value)} />
                </div>
                <div className="field">
                  <label htmlFor="upid">Identifier</label>
                  <input id="upid" value={upId} spellCheck={false}
                         onChange={(e) => setUpId(e.target.value)} />
                </div>
              </div>
              <p className="hint" style={{ margin: 0 }}>
                {fmt(Math.round(file.size / 1e6))} MB
                {upSecs !== undefined
                  ? ` · ${Math.floor(upSecs / 3600)}h ${Math.round((upSecs % 3600) / 60)}m,
                      checked against the file after it lands`
                  : " · this browser could not read a duration, so the service "
                    + "will accept any readable file"}
              </p>
            </>
          )}

          {upPct !== null && (
            <div className="prog" role="progressbar" aria-valuenow={Math.round(upPct * 100)}
                 aria-valuemin={0} aria-valuemax={100}>
              <i style={{ width: `${Math.round(upPct * 100)}%` }} />
              <span>{Math.round(upPct * 100)}%</span>
            </div>
          )}

          <div style={{ display: "flex", gap: ".7rem", alignItems: "center", flexWrap: "wrap" }}>
            <button className="btn" disabled={busy || !file || !upId.trim()}>
              {busy && upPct !== null ? "Uploading…" : "Upload"}</button>
            <span className="hint" style={{ margin: 0 }}>
              The bytes arrive with the work, so it skips acquisition entirely —
              it is ready for processing the moment this finishes.
            </span>
          </div>
          {said && !made && (file || busy) &&
            <p className={bad ? "cond-error" : "hint"} style={{ margin: 0 }}>{said}</p>}
        </form>
      </div>

      {srcs && srcs.length > 0 && (
        <>
          <h2 className="sec">Sources</h2>
          <div className="card scroll" style={{ marginBottom: "1.6rem" }}>
            <table>
              <thead><tr>
                <th>Address</th><th>Kind</th><th>Then</th>
                <th>Last walked</th><th></th>
              </tr></thead>
              <tbody>
                {srcs.map((sr) => (
                  <tr key={sr.id} className={sr.last_error ? "row-bad" : undefined}>
                    <td>
                      <code>{sr.uri}</code>
                      {sr.last_error && (
                        <div className="cond-error" style={{ marginTop: ".25rem" }}>
                          {sr.last_error}</div>)}
                    </td>
                    <td>{sr.kind === "catalogue" ? "re-walked" : "one work"}</td>
                    <td>{sr.capabilities
                          ? sr.capabilities.map((cp) => CAP_PLAIN[cp] ?? cp).join(", ")
                          : <span style={{ color: "var(--faint)" }}>recorded only</span>}</td>
                    <td>{sr.paused
                          ? <span style={{ color: "var(--faint)" }}>paused</span>
                          : sr.last_drained_at ?? "not yet"}</td>
                    <td className="num">
                      <button className="rowbtn" disabled={busy}
                              onClick={async () => {
                                setBusy(true);
                                try {
                                  if (sr.paused) await api.resumeSource(ws, sr.id);
                                  else await api.pauseSource(ws, sr.id);
                                  loadSources();
                                } finally { setBusy(false); }
                              }}>
                        {sr.paused ? "Resume" : "Pause"}</button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}

      <div className="rv-head" style={{ marginBottom: ".8rem" }}>
        <input className="search" placeholder="Search titles" value={q}
               onChange={(e) => go({ q: e.target.value, page: 0 }, true)} spellCheck={false} />
        <select value={sort} onChange={(e) => go({ sort: e.target.value, page: 0 }, true)}
                aria-label="Sort">
          {(sorts.length ? sorts : ["recent"]).map((s) => <option key={s} value={s}>{s}</option>)}
        </select>
        <select aria-label="Looked at"
                value={looked === null ? "all" : looked ? "looked" : "unlooked"}
                onChange={(e) => go({ page: 0, looked: e.target.value === "all" ? null
                  : e.target.value === "looked" }, true)}>
          <option value="all">everything</option>
          <option value="looked">looked at</option>
          <option value="unlooked">never looked at</option>
        </select>
        <span className="cycle">
          {picked.size ? `${picked.size} selected of ${fmt(count)}` : `${fmt(count)} works`}
          {unshown > 0 && ` (${unshown} not shown)`}
        </span>
      </div>

      {error && <div className="card empty"><b>Could not load content</b><p>{error}</p></div>}

      {rows && !error && (
        <div className="card scroll" style={{ marginBottom: "1.2rem" }}>
          <table>
            <thead><tr>
              <th style={{ width: "2.2rem" }}>
                <input type="checkbox" checked={allShown} aria-label="Select all shown"
                       onChange={() => setPicked((p) => {
                         /* Union / subtract the SHOWN rows only, so picks made
                            under an earlier filter survive. */
                         const n = new Set(p);
                         rows.forEach((r) => allShown ? n.delete(r.id) : n.add(r.id));
                         return n;
                       })} />
              </th>
              <th>Work</th><th>Date</th><th className="num">Runtime</th>
              <th className="num">Turns</th><th className="num">Named voices</th>
              <th>Seen</th>
            </tr></thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.id} className={picked.has(r.id) ? "chosen" : ""}>
                  <td><input type="checkbox" checked={picked.has(r.id)}
                             aria-label={`Select ${r.title}`}
                             onChange={() => toggle(r.id)} /></td>
                  <td className="ttl">
                    <Link className="linkish" to={{ work: r.external_id }}>
                      {r.title}
                    </Link>
                  </td>
                  <td>{r.published_at ?? "—"}</td>
                  <td className="num">{r.duration_h}h</td>
                  <td className="num">{r.segments ? fmt(r.segments) : <span className="none">—</span>}</td>
                  <td className="num">{r.speakers || <span className="none">—</span>}</td>
                  <td>{r.looked
                    ? <span className="pill done">{r.faces} faces</span>
                    : <span className="pill wait">not looked at</span>}</td>
                </tr>
              ))}
              {!rows.length && <tr><td colSpan={7} className="none">Nothing matches.</td></tr>}
            </tbody>
          </table>
        </div>
      )}
      {rows && !error && count > PER_PAGE && (
        <div className="rv-head" style={{ marginTop: "-.6rem", marginBottom: "1.2rem" }}>
          <button className="rowbtn" disabled={page === 0}
                  onClick={() => go({ page: page - 1 })}>← Previous</button>
          <span className="cycle" style={{ marginLeft: 0 }}>
            {fmt(page * PER_PAGE + 1)}–{fmt(page * PER_PAGE + rows.length)} of {fmt(count)}
          </span>
          <button className="rowbtn"
                  disabled={(page + 1) * PER_PAGE >= count}
                  onClick={() => go({ page: page + 1 })}>Next →</button>
        </div>
      )}
      {rows && !error && count > rows.length && (
        <p className="listnote" style={{ marginTop: "-.6rem", marginBottom: "1.2rem" }}>
          This page shows {rows.length} of {fmt(count)} matching.{" "}
          <button className="rowbtn" disabled={busy}
                  onClick={async () => {
                    setPickErr(null);
                    try {
                      const r = await api.contentIds(ws, { q, looked: looked ?? undefined });
                      setPicked((p) => new Set([...p, ...r.ids]));
                    } catch (e) {
                      /* its own slot: under `said` it reads as a failed write */
                      setPickErr(e instanceof Error ? e.message : String(e));
                    }
                  }}>
            Select all {fmt(count)} matching</button>
          {pickErr && <span className="cond-error" style={{ marginLeft: ".6rem" }}>
            {pickErr}</span>}
        </p>
      )}

      <h2 className="sec">Ask for processing</h2>
      <div className="card" style={{ padding: "1.2rem 1.3rem" }}>
        {made ? (
          <>
            <p style={{ margin: "0 0 .6rem", fontSize: 14 }}>
              <b><Link className="linkish"
                       to={{ screen: "processing", request: made.request_id }}>
                Request {made.request_id}
              </Link></b>{" "}
              recorded over {fmt(made.content)} work{made.content === 1 ? "" : "s"}.
            </p>
            {made.expanded.length > made.capabilities.length && (
              <p className="hint" style={{ margin: "0 0 .6rem" }}>
                You asked for <b>{made.capabilities.join(", ")}</b>, which needs{" "}
                <b>{made.expanded.filter((c) => !made.capabilities.includes(c)).join(", ")}</b>{" "}
                first — the whole chain was queued.
              </p>
            )}
            <p className="hint" style={{ margin: 0 }}>
              Nothing runs on this page. The scheduler hands the work out when an
              engine claims it; watch it on{" "}
              <Link className="linkish"
                    to={{ screen: "processing", request: made.request_id }}>Processing</Link>.
            </p>
            <button className="btn ghost" style={{ marginTop: ".9rem" }}
                    onClick={() => setMade(null)}>Ask for something else</button>
          </>
        ) : (
          <>
            <div className="capgrid">
              {(known.length ? known : Object.keys(CAP_PLAIN)).map((id) => (
                <label key={id} className="cap">
                  <input type="checkbox" checked={caps.includes(id)}
                         onChange={(e) => setCaps((c) =>
                           e.target.checked ? [...c, id] : c.filter((x) => x !== id))} />
                  <span><b>{CAP_PLAIN[id] ?? id}</b><code>{id}</code></span>
                </label>
              ))}
            </div>
            <div className="acts" style={{ marginTop: "1rem", flexWrap: "wrap" }}>
              <input className="search" style={{ maxWidth: "16rem" }} value={note}
                     placeholder="note (optional)" spellCheck={false}
                     aria-label="Request note"
                     onChange={(e) => setNote(e.target.value)} />
              <label style={{ display: "inline-flex", gap: ".4rem", alignItems: "center",
                              fontSize: 12.5, color: "var(--muted)" }}>
                <input type="checkbox" checked={urgent}
                       onChange={(e) => setUrgent(e.target.checked)} />
                escalate from the start
              </label>
              <button className="btn" disabled={busy || !picked.size || !caps.length}
                      onClick={request}>
                {busy ? "Recording…"
                  : picked.size ? `Request over ${picked.size} work${picked.size === 1 ? "" : "s"}`
                  : "Select works above"}
              </button>
              {!!picked.size && (
                <button className="btn ghost" onClick={() => setPicked(new Set())}>
                  Clear selection</button>
              )}
            </div>
            {said && bad && <p className="cond-error" style={{ marginTop: ".6rem" }}>{said}</p>}
            <p className="hint" style={{ marginTop: ".7rem", marginBottom: 0 }}>
              Dependencies are added for you — asking to recognise faces also
              finds them first. The names in grey are what the scheduler and the
              logs call each step.
            </p>
          </>
        )}
      </div>

      <p className="listnote" style={{ marginTop: "1.2rem" }}>
        <b>Not here yet:</b> following a catalogue — pausing it, and fetching only
        what is new. Collections exist in the schema, but the following state and
        a last-checked marker do not, so there is nothing yet to draw.
      </p>
    </div>
  );
}
