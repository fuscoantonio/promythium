import { useCallback, useEffect, useState } from "react";
import * as api from "../lib/api";
import type { PeopleQueue, PersonClusters } from "../lib/api";
import { Link } from "../lib/nav";
import { Ref } from "../lib/inspector";

/* Review by person: once the big clusters are named, what is left is many
   small ones, and most already vote for someone known. So the question is
   asked per PERSON: the clusters that vote for them, one sample each, untick
   what is not them, confirm the rest at once.

   Split and weak clusters are never offered here; they are counted, and stay
   in the cluster queue where one is judged at a time. */

const clock = (s: number) => {
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60);
  return `${h ? h + ":" : ""}${String(m).padStart(h ? 2 : 1, "0")}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
};
const hrs = (h: number) => (h >= 10 ? h.toFixed(0) : h.toFixed(1)) + " h";
const pct = (x: number) => Math.round(x * 100) + "%";

function Person({ ws, modality, p, onDone, onOpen, generation }: {
  ws: string; modality: string; p: PersonClusters;
  /** the clustering these clusters belong to; sent with the verdict */
  generation: number | null;
  onDone: (name: string, clusters: number, hours: number) => void;
  onOpen: (id: number) => void;
}) {
  const [ticked, setTicked] = useState<Set<number>>(() => new Set(p.clusters.map((c) => c.cluster_id)));
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const chosen = p.clusters.filter((c) => ticked.has(c.cluster_id));
  const hours = chosen.reduce((a, c) => a + c.hours, 0);
  const contents = chosen.reduce((a, c) => a + c.content_count, 0);
  const conf = p.clusters.filter((c) => c.bucket === "confident").reduce((a, c) => a + c.hours, 0);
  const total = p.gain_hours + p.held.split_hours + p.held.weak_hours || 1;

  async function confirm() {
    if (!chosen.length || busy) return;
    setBusy(true); setErr(null);
    try {
      await api.labelMany(ws, chosen.map((c) => c.cluster_id), p.name, modality, true, generation);
      onDone(p.name, chosen.length, hours);
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  return (
    <details className="rp-person">
      <summary>
        <span className="rp-face" aria-hidden="true">{p.name.slice(0, 2).toUpperCase()}</span>
        <span className="rp-who">
          <b><Ref to={{ kind: "person", name: p.name }}>{p.name}</Ref></b>
          <span>{p.clusters.length} open {p.clusters.length === 1 ? "cluster votes" : "clusters vote"} {p.name}
            {p.held.split_clusters ? ` · ${p.held.split_clusters} split held back` : ""}
            {p.held.weak_clusters ? ` · ${p.held.weak_clusters} weak held back` : ""}</span>
        </span>
        <span className="rp-gain"><b>+{hrs(p.gain_hours)}</b><span>if confirmed</span></span>
      </summary>
      <div className="rp-body">
        <div className="rp-bar" aria-hidden="true">
          <i className="c" style={{ width: `${(conf / total) * 100}%` }} />
          <i className="l" style={{ width: `${((p.gain_hours - conf) / total) * 100}%` }} />
          <i className="s" style={{ width: `${(p.held.split_hours / total) * 100}%` }} />
          <i className="w" style={{ width: `${(p.held.weak_hours / total) * 100}%` }} />
        </div>
        <div className="rp-legend">
          <span><i className="c" />confident {hrs(conf)}</span>
          <span><i className="l" />likely {hrs(p.gain_hours - conf)}</span>
          {p.held.split_hours > 0 && <span><i className="s" />split, held back {hrs(p.held.split_hours)}</span>}
          {p.held.weak_hours > 0 && <span><i className="w" />weak, held back {hrs(p.held.weak_hours)}</span>}
        </div>
        <ul className="rp-rows">
          {p.clusters.map((c) => (
            <li key={c.cluster_id} className={ticked.has(c.cluster_id) ? "rp-row" : "rp-row off"}>
              <input type="checkbox" checked={ticked.has(c.cluster_id)}
                     aria-label={`include cluster ${c.cluster_id}`}
                     onChange={(e) => setTicked((t) => {
                       const n = new Set(t); if (e.target.checked) n.add(c.cluster_id); else n.delete(c.cluster_id); return n;
                     })} />
              <span className="rp-meta">
                <b>{hrs(c.hours)} · {c.content_count} {c.content_count === 1 ? "work" : "works"}</b>
                <button className="linkish" onClick={() => onOpen(c.cluster_id)}>cluster {c.cluster_id}</button>
              </span>
              <span className="rp-sample">
                {c.sample ? (
                  <>
                    {c.sample.words
                      ? <q>{c.sample.words.length > 220 ? c.sample.words.slice(0, 220) + "…" : c.sample.words}</q>
                      : <span className="none">no transcript over this turn</span>}
                    <span className="rp-from">
                      <Link className="linkish" to={{ screen: "content", work: c.sample.external_id }}>{c.sample.title}</Link>
                      {" · "}<a href={c.sample.url} target="_blank" rel="noreferrer">{clock(c.sample.start_pos)} ↗</a>
                    </span>
                  </>
                ) : <span className="none">no sample</span>}
              </span>
              <span className={c.bucket === "confident" ? "rp-vote" : "rp-vote likely"}>
                <b>{pct(c.share)} {p.name}</b>
                <span>{c.rivals.map((r) => `${r.name} ${pct(r.share)}`).join(" · ") || "no rival"} · score {c.score.toFixed(2)}</span>
              </span>
            </li>
          ))}
        </ul>
        <div className="rp-acts">
          <button className="btn" disabled={busy || !chosen.length} onClick={confirm}>
            {busy ? "Naming…" : `Confirm ${chosen.length} ${chosen.length === 1 ? "cluster" : "clusters"} as ${p.name}`}
          </button>
          <span className="rp-cost">
            This names <b>{hrs(hours)}</b> across up to <b>{contents}</b> works and re-runs their attribution.
            {chosen.length < p.clusters.length && ` The ${p.clusters.length - chosen.length} unticked stay in the cluster queue.`}
          </span>
          {err && <span className="rp-err">{err}</span>}
        </div>
      </div>
    </details>
  );
}

export function ReviewPeople({ ws, modality, onOpen }: {
  ws: string; modality: string; onOpen: (id: number) => void;
}) {
  const [data, setData] = useState<PeopleQueue | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [done, setDone] = useState<{ name: string; clusters: number; hours: number }[]>([]);

  const load = useCallback(() => {
    setData(null); setError(null);
    api.reviewPeople(ws, modality)
      .then(setData)
      .catch((e) => setError(e instanceof Error ? e.message : String(e)));
  }, [ws, modality]);
  useEffect(load, [load]);

  if (error) return (
    <div className="card empty">
      <b>Could not load the by-person queue</b>
      <p>{error}</p>
      <button className="btn ghost" onClick={load}>Try again</button>
    </div>
  );
  if (!data) return <div className="skeleton"><i /><i /><i /></div>;

  const t = data.totals;
  const named = done.reduce((a, d) => a + d.hours, 0);
  return (
    <div className="rp">
      {/* The four numbers below as one bar: how the open hours are SHARED
          OUT, which says whether this is batch confirming or a gallery missing
          people. */}
      {t.open_hours > 0 && (() => {
        const share = (h: number) => `${(h / t.open_hours) * 100}%`;
        const bands: [string, number, string][] = [
          ["ok", t.confident_hours, "Votes one person, confidently"],
          ["likely", t.likely_hours, "Votes one person, probably"],
          ["split", t.split_hours, "Two people in one cluster"],
          ["weak", t.weak_hours, "Nobody known is close"],
        ];
        return (
          <div className="rp-bar" role="img"
               aria-label={bands.map(([, h, l]) => `${l}: ${hrs(h)}`).join("; ")}>
            {bands.map(([cls, h, label]) => h > 0 && (
              <span key={cls} className={cls} style={{ width: share(h) }}
                    title={`${label} — ${hrs(h)}`} />
            ))}
          </div>
        );
      })()}
      <div className="rp-state" aria-label="What is left">
        <div><b>{hrs(t.open_hours)}</b><span>unnamed, in {t.open_clusters.toLocaleString("en-US")} open clusters</span></div>
        <div className="acc"><b>{hrs(t.confident_hours + t.likely_hours)}</b><span>already votes for a known person — asked here</span></div>
        <div><b>{hrs(t.split_hours)}</b><span>split between two people — the cluster queue</span></div>
        <div><b>{hrs(t.weak_hours)}</b><span>nobody known is close — the cluster queue, or an episode</span></div>
        {done.length > 0 && <div className="acc"><b>+{hrs(named)}</b><span>named this session in {done.length} {done.length === 1 ? "decision" : "decisions"}</span></div>}
      </div>
      {data.people.length === 0 ? (
        <div className="card empty">
          <b>Nothing votes for a known person right now.</b>
          <p>What is left is split or weak; the cluster queue has it, one at a time.</p>
        </div>
      ) : (
        <div className="rp-list">
          {data.people.map((p) => (
            <Person key={p.name} ws={ws} modality={modality} p={p} onOpen={onOpen} generation={data.generation}
                    onDone={(name, clusters, hours) => {
                      setDone((d) => [...d, { name, clusters, hours }]);
                      setData((cur) => cur && { ...cur, people: cur.people.filter((x) => x.name !== name) });
                    }} />
          ))}
        </div>
      )}
      {/* What a sitting did: naming teaches a voiceprint, and the print finds
          that person elsewhere, but only once the archive goes quiet, so the
          operator is shown it happened and what to press. */}
      {done.length > 0 && (
        <div className="card" style={{ padding: ".9rem 1rem", marginTop: "1rem" }}>
          <b>{done.length} {done.length === 1 ? "person" : "people"} named this
            sitting — {hrs(named)} of speech.</b>
          <p className="cost" style={{ margin: ".4rem 0 0" }}>
            Nothing else is needed: the archive learns a voice for each of them
            and re-attaches names everywhere on its own. To do it now rather
            than wait, use <Link className="linkish" to={{ screen: "processing" }}>
            Apply my labels</Link> on Processing, where you can also watch it run.
          </p>
        </div>
      )}
      <p className="rp-foot">The numbers refresh when host-work re-votes the open clusters, about every hour. A confirm here drops the cached queue, so the next load reflects it.</p>
    </div>
  );
}
