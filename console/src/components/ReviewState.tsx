import { useEffect, useState } from "react";
import * as api from "../lib/api";
import type { ReviewState as State } from "../lib/api";

/* Every cluster id on a review page belongs to a clustering GENERATION, and
   the next `cluster` run renumbers them all. This bar shows which generation
   is served and whether it is safe to review; when it is not, the service has
   already closed the queue (409). */

const hm = (t: string | null | undefined) => (t ? t.slice(11, 16) : "—");

export function ReviewStateBar({ ws, modality, onState }: {
  ws: string; modality: string;
  onState?: (s: State) => void;
}) {
  const [st, setSt] = useState<State | null>(null);
  const [err, setErr] = useState<string | null>(null);
  useEffect(() => {
    let live = true;
    const tick = () => api.reviewState(ws, modality)
      .then((s) => { if (!live) return; setSt(s); setErr(null); onState?.(s); })
      .catch((e) => { if (live) setErr(e instanceof Error ? e.message : String(e)); });
    tick();
    const t = setInterval(tick, 15_000);
    return () => { live = false; clearInterval(t); };
  }, [ws, modality, onState]);

  if (err) return <div className="rv-state bad" role="status"><i /><span>Could not read the review state: {err}</span></div>;
  if (!st) return <div className="rv-state" role="status"><i /><span>Reading where review stands…</span></div>;

  const gen = st.generation;
  const kind = !st.fresh ? "bad" : st.clustering ? "warn" : "ok";
  return (
    <div className={`rv-state ${kind}`} role="status">
      <i aria-hidden="true" />
      <span className="rv-state-main">
        {!st.fresh ? (
          <><b>Queue closed.</b> {st.reason}</>
        ) : st.clustering ? (
          <><b>Re-clustering running</b> since {hm(st.clustering.running_since)}. What you see is
            generation {gen?.run_id ?? "—"} and stays valid until it finishes; the queue then
            closes on its own until the vote catches up.</>
        ) : (
          <><b>Safe to review.</b> Every verdict here is checked against this generation.</>
        )}
      </span>
      <span className="rv-state-meta">
        {gen ? <>generation <b>{gen.run_id}</b> · clustered {hm(gen.finished_at)}</> : <>never clustered</>}
        {st.snapshot && <> · snapshot {hm(st.snapshot.computed_at)}</>}
      </span>
    </div>
  );
}
