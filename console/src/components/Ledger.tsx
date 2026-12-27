import { useCallback, useEffect, useState } from "react";
import * as api from "../lib/api";
import type { Verdict } from "../lib/api";
import { Link } from "../lib/nav";
import { Ref } from "../lib/inspector";

/* The verdict ledger: each decision in order, with Undo per row. A row is a
   `label` run and undo deletes by its run id, so it takes back exactly that
   row's assertions and nothing else. */

const fmt = (n: number) => n.toLocaleString("en-US");
const hm = (t: string) => t.slice(11, 16);

export function Ledger({ ws, modality, limit = 15, compact = false, bump = 0 }: {
  ws: string; modality: string; limit?: number;
  /** the level-two footer: fewer rows, no heading */
  compact?: boolean;
  /** change to refetch; the screen bumps it after each verdict */
  bump?: number;
}) {
  const [rows, setRows] = useState<Verdict[] | null>(null);
  const [busy, setBusy] = useState<number | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const load = useCallback(() => {
    api.ledger(ws, modality, limit).then((r) => { setRows(r.verdicts); setErr(null); })
      .catch((e) => setErr(e instanceof Error ? e.message : String(e)));
  }, [ws, modality, limit]);
  useEffect(load, [load, bump]);

  const undo = async (v: Verdict) => {
    setBusy(v.run_id); setErr(null);
    try { await api.undoVerdict(ws, v.run_id); load(); }
    catch (e) { setErr(e instanceof Error ? e.message : String(e)); }
    finally { setBusy(null); }
  };

  if (err) return <p className="cond-error">{err}</p>;
  if (!rows) return <div className="skeleton"><i /><i /></div>;
  if (!rows.length) return <p className="listnote">No verdicts yet in this workspace{compact ? "" : " for " + (modality === "face" ? "faces" : "voices")}.</p>;
  return (
    <table className="ledger">
      {!compact && (
        <thead><tr>
          <th>when</th><th>who</th><th>over</th><th>reached</th><th></th>
        </tr></thead>
      )}
      <tbody>
        {rows.map((v) => (
          <tr key={v.run_id} className={v.undone_at ? "undone" : ""}>
            <td className="num">{hm(v.created_at)}</td>
            <td>
              <b>{v.name ? <Ref to={{ kind: "person", name: v.name }}>{v.name}</Ref> : <i>purged</i>}</b>
              {!v.learn && <span className="tag">not learned</span>}
              {v.resolution === "replace" && <span className="tag warn">replaced {v.met.map((m) => m.name).join(", ")}</span>}
              {v.resolution === "rest" && <span className="tag">left {v.met.map((m) => m.name).join(", ")}</span>}
            </td>
            <td>
              <Ref to={{ kind: "cluster", id: v.cluster_id, modality: v.modality }}>cluster {v.cluster_id}</Ref>
              {v.external_id && <> · <Link className="linkish" to={{ screen: "content", work: v.external_id }}>{v.title ?? v.external_id}</Link></>}
              {v.generation_run_id !== null && <span className="gen">g{v.generation_run_id}</span>}
            </td>
            <td className="num">{fmt(v.written)}{v.written !== v.observations && <span className="of"> of {fmt(v.observations)}</span>}</td>
            <td>
              {v.undone_at
                ? <span className="undone-at">undone {hm(v.undone_at)}</span>
                : <button className="undo" disabled={busy !== null} onClick={() => undo(v)}>
                    {busy === v.run_id ? "Undoing…" : "Undo"}</button>}
            </td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}
