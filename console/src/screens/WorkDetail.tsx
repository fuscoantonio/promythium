import { useEffect, useMemo, useState } from "react";
import * as api from "../lib/api";
import type { NewRequest, WorkDetail } from "../lib/api";
import { CAP_PLAIN } from "../lib/caps";
import { Link } from "../lib/nav";

/* One content, in full. Two facts an operator checks that a listing cannot
   give: who speaks and for how long (one voice holding 90% is a monologue or a
   diarization failure), and `appears.analysed` (an empty face list is either
   "nobody on camera" or "no pass has looked", which need opposite actions). */

const fmt = (n: number) => n.toLocaleString("en-US");

export function WorkPage({ ws, externalId, onBack }: {
  ws: string; externalId: string; onBack: () => void;
}) {
  const [d, setD] = useState<WorkDetail | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [work, setWork] = useState<api.Work | null>(null);

  const [caps, setCaps] = useState<string[]>([]);
  const [busy, setBusy] = useState(false);
  const [said, setSaid] = useState<string | null>(null);
  const [made, setMade] = useState<NewRequest | null>(null);

  useEffect(() => {
    setD(null); setErr(null); setMade(null); setSaid(null); setCaps([]);
    api.workDetail(ws, externalId).then(setD)
      .catch((e) => setErr(String((e as Error)?.message ?? e)));
    api.work(ws).then(setWork).catch(() => setWork(null));
  }, [ws, externalId]);

  const known = useMemo(() => {
    const seen: string[] = [];
    for (const s of work?.stages ?? []) {
      if (s.capability && !seen.includes(s.capability)) seen.push(s.capability);
    }
    return seen;
  }, [work]);

  async function request(asked: string[]) {
    if (!d || !asked.length) return;
    setBusy(true); setSaid(null);
    try {
      setMade(await api.createRequest(ws, {
        capabilities: asked, content_ids: [d.id],
      }));
    } catch (e) {
      setSaid(e instanceof Error ? e.message : String(e));
    } finally { setBusy(false); }
  }

  if (err) return (
    <div className="pane">
      <button className="back" onClick={onBack}>← All content</button>
      <div className="card empty"><b>Could not load that work</b><p>{err}</p></div>
    </div>
  );
  if (!d) return (
    <div className="pane">
      <button className="back" onClick={onBack}>← All content</button>
      <div className="skeleton"><i /><i /><i /><i /></div>
    </div>
  );

  const spoken = d.speakers.reduce((t, s) => t + s.minutes, 0);
  const top = d.speakers[0];

  return (
    <div className="pane"><div className="rv">
      <button className="back" onClick={onBack}>← All content</button>
      <p className="ask">{d.title}</p>
      <p className="asknote">
        {d.published_at ?? "no date"} · {d.extent_shown} {d.extent_label} · {d.content_type}
        {" · "}<code>{d.external_id}</code>
      </p>

      {/* The way in to reviewing this one content: the corpus queue ranks by
          reach and never surfaces a guest who owns one episode. */}
      <p style={{ margin: "0 0 1.1rem" }}>
        <Link className="btn ghost"
              to={{ screen: "review", work: d.external_id, modality: "voice" }}>
          Review this work's voices →
        </Link>
      </p>

      <div className="card kv" style={{ marginBottom: "1.1rem" }}>
        <div><span className="n">{d.speakers.length}</span><span className="l">named voices</span></div>
        <div><span className="n">{d.chapters.length}</span><span className="l">chapters</span></div>
        <div><span className="n">{Math.round(spoken)}</span><span className="l">minutes attributed</span></div>
        <div>
          <span className="n">{d.appears.analysed ? d.appears.people.length : "—"}</span>
          <span className="l">{d.appears.analysed ? "faces seen" : "not looked at"}</span>
        </div>
      </div>

      <div className="grid2">
        <div className="card" style={{ padding: "1.1rem 1.2rem" }}>
          <h3 className="sec" style={{ margin: "0 0 .8rem" }}>Who speaks</h3>
          {d.speakers.length ? (
            <>
              <ol className="sigwords">
                {d.speakers.map((s) => (
                  <li key={s.name}>
                    <span className="tok" style={{ fontFamily: "var(--sans)" }}>
                      <Link className="linkish" to={{ screen: "people", person: s.name }}>
                        {s.name}
                      </Link>
                    </span>
                    <span className="meter" aria-hidden="true">
                      <span style={{ width: `${Math.max(2, (s.minutes / (top?.minutes || 1)) * 100)}%` }} />
                    </span>
                    <span className="shr">{Math.round(s.minutes)}m</span>
                  </li>
                ))}
              </ol>
              <p className="cov-hint" style={{ marginTop: ".8rem" }}>
                {Math.round((spoken * 60 / (d.extent || 1)) * 100)}% of the runtime
                carries a name. The rest is unattributed speech, silence or music.
              </p>
            </>
          ) : (
            <p style={{ color: "var(--muted)", fontSize: 13, margin: 0 }}>
              No speech is attributed to anyone here yet. Naming voices in{" "}
              <Link className="linkish" to={{ screen: "review", modality: "voice" }}>Review</Link>{" "}
              is what fills this in.
            </p>
          )}
        </div>

        <div className="card" style={{ padding: "1.1rem 1.2rem" }}>
          <h3 className="sec" style={{ margin: "0 0 .8rem" }}>On camera</h3>
          {!d.appears.analysed ? (
            <>
              <p style={{ color: "var(--muted)", fontSize: 13, margin: 0 }}>
                <b>Nothing has looked at this work.</b> That is not the same as
                nobody being on camera — no vision pass has run, so there is
                nothing to be absent from.
              </p>
              <button className="rowbtn" style={{ marginTop: ".7rem" }}
                      disabled={busy || !!made}
                      onClick={() => request(["keyframes", "faces"])}>
                {made ? "Requested — see below" : busy ? "Recording…"
                  : "Ask for keyframes and faces"}
              </button>
            </>
          ) : d.appears.people.length ? (
            <div className="filters">
              {d.appears.people.map((p) => (
                <span key={p.name} className="chip">
                  <Link className="linkish" to={{ screen: "people", person: p.name }}>
                    {p.name}
                  </Link>{" "}
                  <span className="hrs">{Math.round(p.minutes)}m</span>
                  {!p.confirmed && <span className="pill wait" style={{ marginLeft: ".35rem" }}>unconfirmed</span>}
                </span>
              ))}
            </div>
          ) : (
            <p style={{ color: "var(--muted)", fontSize: 13, margin: 0 }}>
              Looked at, and nobody recognised was on camera.
            </p>
          )}
        </div>
      </div>

      {d.chapters.length > 0 && (
        <>
          <h2 className="sec" style={{ marginTop: "1.4rem" }}>Chapters</h2>
          <div className="card scroll">
            <table>
              <thead><tr><th className="num">At</th><th>Title</th></tr></thead>
              <tbody>
                {d.chapters.map((c) => (
                  <tr key={c.idx}>
                    <td className="num" style={{ fontFamily: "var(--mono)", fontSize: 11.5 }}>
                      {/* Only an external action is a link: the fallback href
                          `/m/<ref>` is a route on the audience site, not this
                          origin. The label already carries the position. */}
                      {c.action?.external
                        ? <a href={c.action.href} target="_blank" rel="noreferrer"
                             title={`${c.action.label} ↗`}
                             style={{ color: "inherit" }}>{c.at}</a>
                        : c.at}
                    </td>
                    <td className="ttl">{c.title}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}

      <h2 className="sec" style={{ marginTop: "1.4rem" }}>Ask for processing on this work</h2>
      <div className="card" style={{ padding: "1.1rem 1.2rem" }}>
        {made ? (
          <>
            <p style={{ margin: "0 0 .6rem", fontSize: 14 }}>
              <b><Link className="linkish"
                       to={{ screen: "processing", request: made.request_id }}>
                Request {made.request_id}
              </Link></b>{" "}
              recorded over this work.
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
            <div className="acts" style={{ marginTop: "1rem" }}>
              <button className="btn" disabled={busy || !caps.length}
                      onClick={() => request(caps)}>
                {busy ? "Recording…"
                  : caps.length ? "Request over this work" : "Pick what to run"}
              </button>
            </div>
            {said && <p className="cond-error" style={{ marginTop: ".6rem" }}>{said}</p>}
          </>
        )}
      </div>

      <p className="listnote" style={{ marginTop: "1.1rem" }}>
        <a href={d.action.href} target="_blank" rel="noreferrer">{d.action.label} ↗</a>
        {" — "}{fmt(Math.round(d.extent))} seconds of source.
      </p>
    </div></div>
  );
}
