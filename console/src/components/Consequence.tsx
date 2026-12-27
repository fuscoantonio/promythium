import { useEffect, useState } from "react";
import * as api from "../lib/api";
import type { Consequence as C } from "../lib/api";
import { Ref } from "../lib/inspector";

/* What the verdict will do before it is done: the reach of the label and of
   the print it arms, which is the larger blast radius. Debounced and never
   blocking: a verdict whose consequence is still loading may still be given. */
export function Consequence({ ws, clusterId, modality, name, learn, kind, contentId,
                              exclude, neverCompete = [] }: {
  ws: string; clusterId: number; modality: string;
  name: string; learn: boolean; kind?: string; contentId?: number;
  /** the deployment's kinds that never compete, offered for a crowded print */
  neverCompete?: string[];
  /** groups the verdict will leave out, so this prices what is about to be
   *  given rather than the whole cluster */
  exclude?: [number, string][];
}) {
  const [c, setC] = useState<C | null>(null);
  const [err, setErr] = useState<string | null>(null);
  /* Depended on by VALUE: `exclude` is a fresh array every render, so naming
     it in the deps would refetch every keystroke, and omitting it would never
     refetch when a box is ticked. */
  const exKey = (exclude ?? []).map(([cid, lab]) => `${cid}/${lab}`).sort().join(",");
  useEffect(() => {
    const want = name.trim();
    if (!want) { setC(null); return; }
    let live = true;
    const t = setTimeout(() => {
      api.consequence(ws, clusterId, modality, want, learn, kind, contentId, exclude)
        .then((v) => { if (live) { setC(v); setErr(null); } })
        .catch((e) => { if (live) setErr(e instanceof Error ? e.message : String(e)); });
    }, 250);
    return () => { live = false; clearTimeout(t); };
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ws, clusterId, modality, name, learn, kind, contentId, exKey]);

  if (err) return <p className="cost faint">Could not work out what this would do: {err}</p>;
  if (!c) return <p className="cost faint">…</p>;

  const thing = modality === "face" ? "frames" : "turns";
  const p = c.print;
  const share = (p.share ?? []).filter((e) => e.adds_s > 0);
  /* The share that makes don't-learn worth ticking; below it the toggle
     changes nothing measurable. */
  const heavy = share.find((e) => (e.share ?? 0) >= 0.10);
  return (
    <div className="conseq">
      <p>
        <b>Names</b> {c.label.turns_unnamed.toLocaleString("en-US")} unnamed {thing} in{" "}
        {c.label.works} {c.label.works === 1 ? "work" : "works"} · {c.label.hours.toFixed(1)} h
        {c.label.content_id !== null && <> <span className="faint">— this work only</span></>}
      </p>

      {c.conflicts.length > 0 && (
        <p className="bad">
          <b>Already named</b> by a person as{" "}
          {c.conflicts.map((x) => (
            <span key={x.entity_id}><Ref to={{ kind: "person", name: x.name }}>{x.name}</Ref>{" "}
              <span className="faint">({x.observations.toLocaleString("en-US")})</span>{" "}</span>
          ))}
          — you will be asked to keep, replace, or name the rest.
        </p>
      )}

      {!p.teaches ? (
        <p><b>Teaches nothing.</b> Recorded as present without training a print — it still
          counts as their time.</p>
      ) : !p.competes ? (
        <p className="ok"><b>Print kept, never competes.</b> {p.why}
          {p.reach && <> — it would otherwise have claimed{" "}
            <b>{p.reach.at_min_assign.clusters}</b> other clusters at{" "}
            <span className="mono">{p.reach.at_min_assign.bar}</span>.</>}</p>
      ) : (
        <>
          {share.length > 0 && (
            <p className={heavy ? "warn" : ""}>
              <b>Teaches</b>{" "}
              {share.map((e, i) => (
                <span key={e.era}>{i > 0 && " · "}
                  {Math.round(e.adds_s / 60)} min into <span className="mono">{e.era}</span>
                  {e.new_print
                    ? <> — <b>a new print</b>, this person has none for that era</>
                    : <> — <b>{((e.share ?? 0) * 100).toFixed(e.share && e.share < 0.01 ? 2 : 1)}%</b>{" "}
                        of the {(e.has_s / 3600).toFixed(0)} h it has</>}
                </span>
              ))}
              {heavy && <> — measured once, a costume at 31.5% pushed 126 of a person's real
                frames under the confidence bar.</>}
            </p>
          )}
          {p.reach && (
            <p className={p.reach.at_min_assign.clusters > 8 ? "warn" : ""}>
              <b>Its print would claim</b> {p.reach.at_min_assign.clusters} other clusters at{" "}
              <span className="mono">{p.reach.at_min_assign.bar}</span> — the bar attribution
              assigns at — {p.reach.at_confident.clusters} of them confidently.
              {p.crowded && <> This neighbourhood is <b>crowded</b>: a stranger scores{" "}
                {p.nearest_stranger?.toFixed(3)} against it while it coheres at{" "}
                {p.internal_min?.toFixed(3)}. It <em>will</em> claim voices that are not theirs.</>}
            </p>
          )}
          {p.crowded && !c.person.exists && neverCompete.length > 0 && (
            <p className="warn">Consider giving them a kind that never competes
              ({neverCompete.map((k, i) => <span key={k}>{i ? ", " : ""}<b>{k}</b></span>)}): recorded and
              searchable, and their print never enters the gallery.</p>
          )}
        </>
      )}
    </div>
  );
}
