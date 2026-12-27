import { useCallback, useEffect, useState } from "react";
import * as api from "../lib/api";
import type { Comparison } from "../lib/api";
import { Ref } from "../lib/inspector";

/* Each side is addressable as text, so a comparison is a link: `cluster:422`,
   `group:1238/SPEAKER_19`, `person:(Caller) Fabiola`. */

const VERDICT: Record<Comparison["verdict"], { title: string; tone: string }> = {
  same: { title: "Scores like one voice", tone: "ok" },
  outranks_own: { title: "Closer than its own groups are to each other", tone: "warn" },
  would_merge: { title: "Within the clusterer's floor, but not close", tone: "warn" },
  apart: { title: "Apart, by the clusterer's own floor", tone: "" },
};

export function Compare({ ws, modality, a: a0, b: b0, onModality }: {
  ws: string; modality: string; a: string | null; b: string | null;
  onModality: (m: string) => void;
}) {
  const [a, setA] = useState(a0 ?? "");
  const [b, setB] = useState(b0 ?? "");
  const [out, setOut] = useState<Comparison | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const run = useCallback(async (x: string, y: string) => {
    if (!x.trim() || !y.trim()) return;
    setBusy(true); setErr(null);
    try { setOut(await api.compare(ws, x.trim(), y.trim(), modality)); }
    catch (e) { setOut(null); setErr(e instanceof Error ? e.message : String(e)); }
    finally { setBusy(false); }
  }, [ws, modality]);

  useEffect(() => { if (a0 && b0) run(a0, b0); }, [a0, b0, run]);

  const field = out?.field;
  const same = field?.same;
  const diff = field?.different;
  return (
    <div className="pane"><div className="rv">
      <div className="rv-head">
        <div className="seg" role="group" aria-label="Which modality">
          {["voice", "face"].map((m) => (
            <button key={m} aria-pressed={m === modality} onClick={() => onModality(m)}>
              {m === "voice" ? "Voices" : "Faces"}</button>))}
        </div>
      </div>
      <p className="ask">Compare</p>
      <p className="asknote">
        Any two: <span className="mono">cluster:422</span>,{" "}
        <span className="mono">group:1238/SPEAKER_19</span>,{" "}
        <span className="mono">person:(Caller) Fabiola</span>. Measured at the group —
        the unit the clusterer decides over.
      </p>

      <div className="cmp-pick">
        <input className="whofield" value={a} onChange={(e) => setA(e.target.value)}
               placeholder="cluster:422" aria-label="First side"
               onKeyDown={(e) => { if (e.key === "Enter") run(a, b); }} />
        <span className="faint">vs</span>
        <input className="whofield" value={b} onChange={(e) => setB(e.target.value)}
               placeholder="group:1238/SPEAKER_19" aria-label="Second side"
               onKeyDown={(e) => { if (e.key === "Enter") run(a, b); }} />
        <button className="btn ghost" onClick={() => { setA(b); setB(a); run(b, a); }}
                disabled={busy} aria-label="Swap the two sides">⇄</button>
        <button className="btn" onClick={() => run(a, b)} disabled={busy || !a.trim() || !b.trim()}>
          {busy ? "Measuring…" : "Compare"}</button>
      </div>

      {err && <div className="card empty"><b>Could not compare</b><p>{err}</p></div>}

      {out && (
        <>
          <div className={`card ${VERDICT[out.verdict].tone}`}>
            <h3>{VERDICT[out.verdict].title}</h3>
            <p className="big-sim">{out.sim.toFixed(3)}</p>
            <p className="cost">
              <b>{out.a.label}</b> ({out.a.groups} {out.a.groups === 1 ? "group" : "groups"})
              {" against "}<b>{out.b.label}</b> ({out.b.groups}).
            </p>
            {same && diff && (
              <p className="cost">
                Two unrelated voices here score <b>{diff.p50.toFixed(3)}</b> at the median and
                only <b>{(diff.above_min_assign * 100).toFixed(1)}%</b> reach 0.55; two groups of
                one cluster sit at <b>{same.p5.toFixed(3)}</b> to <b>{same.p50.toFixed(3)}</b>.
              </p>
            )}
            {out.outranks_own && out.a_own.best !== null && (
              <p className="cost warnish">
                <b>This beats what {out.a.label}'s own groups score against each other</b>{" "}
                ({out.a_own.best.toFixed(3)}). Either the other side is the same person too, or
                the embedding cannot separate them — the number cannot decide which. Listen.
              </p>
            )}
            <dl className="facts">
              <dt>every pair between them</dt>
              <dd className="mono">{out.pairs.min.toFixed(3)} – {out.pairs.max.toFixed(3)}
                {" · "}<span className={out.pairs.would_merge ? "ok" : "faint"}>
                  {out.pairs.would_merge
                    ? `linkage would merge them (floor ${out.pairs.floor.toFixed(3)})`
                    : `under the ${out.pairs.floor.toFixed(3)} floor, so they stay apart`}</span></dd>
              {out.a_own.best !== null && (
                <>
                  <dt>{out.a.label}'s own</dt>
                  <dd className="mono">{out.a_own.worst?.toFixed(3)} – {out.a_own.best.toFixed(3)}
                    {" "}<span className="faint">over {out.a_own.groups} groups</span></dd>
                </>)}
              <dt>where the other ranks</dt>
              <dd>{out.rank_of_b === null
                ? <span className="faint">outside the list</span>
                : <><b>#{out.rank_of_b}</b> <span className="faint">of {out.groups.toLocaleString("en-US")} groups</span></>}</dd>
            </dl>
            <div className="acts">
              <button className="btn ghost" disabled={!out.pairs.would_merge && out.verdict !== "same"}
                      title={out.pairs.would_merge || out.verdict === "same"
                        ? "Offered because the measurement supports it"
                        : "Not offered: the measurement does not support one person"}>
                They are one person…
              </button>
            </div>
          </div>

          <div className="card">
            <h3>Nearest to {out.a.label}, anywhere</h3>
            <table className="cv-groups">
              <tbody>
                {out.nearest.map((g) => (
                  <tr key={`${g.content_id}-${g.local_label}`}>
                    <td className="mono">{g.sim?.toFixed(3)}</td>
                    <td><span className="cv-when">{g.date ?? "—"}</span>{" "}
                      {g.title ?? g.external_id} <span className="cv-lab">{g.local_label}</span>
                      {g.named && <> · <Ref to={{ kind: "person", name: g.named }}>{g.named}</Ref></>}</td>
                    <td className="num"><Ref to={{ kind: "cluster", id: g.cluster_id, modality }}>
                      cluster {g.cluster_id}</Ref></td>
                  </tr>))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </div></div>
  );
}
