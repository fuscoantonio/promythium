/* Is this name on the right faces? Lists the person's face CLUSTERS, widest
   span first, with dates, methods, confidences and crops from that cluster
   (not the gallery's): a span crossing impossible years is the cheapest
   wrongness to spot. */
import Picture from "./Picture";
import { useEffect, useState } from "react";
import * as api from "../lib/api";
import type { FaceCluster } from "../lib/api";

/** Above this many years a face cluster is read first. Not a verdict: a
 *  regular spans the whole archive. */
const WIDE_YEARS = 3;

export function FaceAudit({ ws, person }: { ws: string; person: string }) {
  const [rows, setRows] = useState<FaceCluster[] | null>(null);
  const [more, setMore] = useState(0);
  const [pinned, setPinned] = useState<Set<string>>(new Set());
  const [err, setErr] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [bump, setBump] = useState(0);

  useEffect(() => {
    setRows(null); setErr(null);
    let live = true;
    api.personFaces(ws, person)
      .then((d) => {
        if (!live) return;
        setRows(d.clusters);
        setMore(d.not_shown ?? 0);
        /* Matched on (episode, track): the read returns those for a
           portrait, not the observation id. */
        setPinned(new Set((d.portraits ?? [])
          .filter((p) => p.external_id && p.track !== null)
          .map((p) => `${p.external_id}-${p.track}`)));
      })
      .catch((e) => { if (live) setErr(e instanceof Error ? e.message : String(e)); });
    return () => { live = false; };
  }, [ws, person, bump]);

  async function choose(obsId: number | undefined, isPinned: boolean) {
    if (obsId === undefined || busy) return;
    setBusy(true); setErr(null);
    try {
      await api.pinPortrait(ws, person, obsId, !isPinned);
      setBump((b) => b + 1);
    } catch (e) {
      /* The service refuses a crop carrying only a proposal; show why
         rather than look like a dead button. */
      setErr(e instanceof Error ? e.message : String(e));
    } finally { setBusy(false); }
  }

  if (err) return <p className="cond-error">{err}</p>;
  if (rows === null) return <div className="skeleton"><i /><i /></div>;
  if (!rows.length) return null;

  return (
    <div className="faceaudit">
      <h4>Faces claimed as {person}</h4>
      <p className="cov-hint">
        Only settled claims — not the machine's unreviewed guesses.
        {" "}<b>Click a crop to make it the portrait.</b> A cluster spanning
        years this person was not around is two people, however good the crops
        look.
        {more > 0 && <> Showing the biggest {rows.length}; {more.toLocaleString()}
          {" "}smaller {more === 1 ? "cluster is" : "clusters are"} not drawn.</>}
      </p>
      {err && <p className="cond-error">{err}</p>}
      {rows.map((r) => {
        const wide = r.years >= WIDE_YEARS;
        const human = r.methods["human"]?.observations ?? 0;
        return (
          <div className={`fa-row${wide ? " warnish" : ""}`} key={r.cluster_id}>
            <div className="fa-meta">
              <code>cluster {r.cluster_id}</code>
              <b>{r.first ?? "?"} → {r.last ?? "?"}</b>
              {wide && <span className="fa-flag">{r.years} years</span>}
              <span className="fa-n">
                {r.observations.toLocaleString()} frames · {r.works} work
                {r.works === 1 ? "" : "s"}
              </span>
            </div>
            <div className="fa-methods">
              {Object.entries(r.methods).map(([m, v]) => (
                <span key={m}>
                  <code>{m}</code> {v.observations.toLocaleString()}
                  {/* `!= null`, so a genuine 0.0 confidence still prints */}
                  {v.lo != null && v.hi != null
                    && <> · {v.lo.toFixed(2)}–{v.hi.toFixed(2)}</>}
                </span>
              ))}
              {human > 0 && <span className="fa-human">named by hand</span>}
            </div>
            <div className="crops">
              {r.crops.map((c) => {
                const key = `${c.external_id}-${c.track}`;
                const on = pinned.has(key);
                return (
                  <button type="button" key={key} disabled={busy}
                          className={`croppick${on ? " on" : ""}`}
                          title={on ? "Release this portrait"
                                    : "Use this as the portrait"}
                          onClick={() => choose(c.observation_id, on)}>
                    <Picture className="crop" src={c.url}
                             alt={`cluster ${r.cluster_id}`} />
                    {on && <span className="cropmark">portrait</span>}
                  </button>
                );
              })}
            </div>
          </div>
        );
      })}
    </div>
  );
}
