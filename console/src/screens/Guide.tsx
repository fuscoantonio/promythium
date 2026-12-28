import Picture from "../components/Picture";
import { useCallback, useEffect, useState } from "react";
import * as api from "../lib/api";
import type { Plan, PlanEvidence, PlanPerson, PlanStep } from "../lib/api";
import { Link } from "../lib/nav";
import { Ref } from "../lib/inspector";

/* The guided review sitting: the service's plan (`/admin/review/plan`), steps
   in value order, each a level of labelling with its control. */

const fmt = (n: number) => n.toLocaleString("en-US");
const hrs = (h: number) => (h >= 10 ? h.toFixed(0) : h.toFixed(1)) + " h";
const clock = (s: number) => {
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60);
  return `${h ? h + ":" : ""}${String(m).padStart(h ? 2 : 1, "0")}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
};

function Batch({ ws, modality, step, onDone, generation }: {
  ws: string; modality: string; step: PlanStep; onDone: () => void;
  /** the clustering the plan was built from; every verdict carries it */
  generation: number | null;
}) {
  const [busy, setBusy] = useState<string | null>(null);
  const [said, setSaid] = useState<string | null>(null);
  /* Clusters marked "this is them, do not learn it": a batch confirm teaches
     the print from every cluster, so a costume in the batch would skew it. */
  const [noLearn, setNoLearn] = useState<Set<number>>(new Set());
  const toggle = (id: number) => setNoLearn((was) => {
    const next = new Set(was);
    if (!next.delete(id)) next.add(id);
    return next;
  });
  const thing = modality === "face" ? "face" : "voice";

  async function confirm(p: PlanPerson) {
    const hold = p.cluster_ids.filter((id) => noLearn.has(id));
    const teach = p.cluster_ids.filter((id) => !noLearn.has(id));
    setBusy(p.name); setSaid(null);
    try {
      /* Two calls: `learn` is per request. Both write the claim. */
      if (teach.length) await api.labelMany(ws, teach, p.name, modality, true, generation);
      if (hold.length) await api.labelMany(ws, hold, p.name, modality, false, generation);
      setSaid(`${p.name}: ${p.cluster_ids.length} clusters named, ${hrs(p.hours)}.`
        + (hold.length ? ` ${hold.length} named without teaching a ${thing}print.` : ""));
      setNoLearn((was) => new Set([...was].filter((id) => !p.cluster_ids.includes(id))));
      onDone();
    } catch (e) { setSaid(e instanceof Error ? e.message : String(e)); }
    finally { setBusy(null); }
  }

  return (
    <ul className="g-list">
      {(step.items as PlanPerson[]).map((p) => {
        const held = p.cluster_ids.filter((id) => noLearn.has(id)).length;
        return (
          <li key={p.name} className="g-person">
            <div className="g-head-row">
              <div className="g-who">
                <b><Ref to={{ kind: "person", name: p.name }}>{p.name}</Ref></b>
                <span className="g-meta">{p.clusters} cluster{p.clusters === 1 ? "" : "s"} · {hrs(p.hours)} · {fmt(p.episodes)} episodes</span>
              </div>
              <button className="btn" disabled={busy !== null} onClick={() => confirm(p)}>
                {busy === p.name ? "Naming…"
                  : held ? `Confirm ${p.name} · ${held} not taught`
                  : `Confirm ${p.name}`}
              </button>
            </div>
            <Evidence modality={modality} rows={p.evidence} more={p.more}
                      noLearn={noLearn} onToggle={toggle} />
          </li>
        );
      })}
      {said && <li className="g-said">{said}</li>}
    </ul>
  );
}

/* What a batch confirm would name, one cluster per line, with a sample. */
function Evidence({ modality, rows, more, noLearn, onToggle }: {
  modality: string; rows: PlanEvidence[]; more: number;
  noLearn?: Set<number>; onToggle?: (id: number) => void;
}) {
  if (!rows.length) return null;
  return (
    <>
      <ul className="g-ev">
        {rows.map((e) => (
          <li key={e.cluster_id} className={noLearn?.has(e.cluster_id) ? "g-held" : undefined}>
            <Ref className="g-cl" to={{ kind: "cluster", id: e.cluster_id, modality }}>cluster {e.cluster_id}</Ref>
            <span className="g-vote">{hrs(e.hours)} · {fmt(e.episodes)} ep · votes {e.share !== null ? Math.round(e.share * 100) : "—"}% at {e.score !== null ? e.score.toFixed(2) : "—"}</span>
            {onToggle && (
              <label className="learn-toggle g-nl"
                     title={`Name them here, but do not let the ${modality === "face" ? "face" : "voice"}print learn from this cluster`}>
                <input type="checkbox" checked={noLearn?.has(e.cluster_id) ?? false}
                       onChange={() => onToggle(e.cluster_id)} />
                don’t learn
              </label>
            )}
            {e.sample && (
              <Ref to={{ kind: "moment", externalId: e.sample.external_id, seconds: e.sample.start_pos }}>
                ▶ {clock(e.sample.start_pos)} · {e.sample.title}</Ref>)}
            {modality === "face" ? (
              <div className="crops">
                {e.crops.map((k) => (
                  <Ref key={`${k.external_id}-${k.track}`}
                       to={{ kind: "moment", externalId: k.external_id, seconds: k.start_pos }}>
                    <Picture className="crop" src={k.url} alt={`track ${k.track}`} />
                  </Ref>))}
                {!e.crops.length && <span className="g-say none">no crops stored</span>}
              </div>
            ) : (
              e.sample && <p className={`g-say${e.sample.words ? "" : " none"}`}>
                {e.sample.words ? `“${e.sample.words}”` : "no transcript over this turn"}</p>
            )}
          </li>
        ))}
      </ul>
      {more > 0 && (
        <p className="g-more">and {more} more cluster{more === 1 ? "" : "s"} · confirmed and taught unseen · see them all under By person</p>)}
    </>
  );
}

function Contested({ modality, step }: { modality: string; step: PlanStep }) {
  return (
    <ul className="g-list">
      {step.items.map((c: any) => (
        <li key={c.cluster_id}>
          <div className="g-who">
            <b><Ref to={{ kind: "cluster", id: c.cluster_id, modality }}>Cluster {c.cluster_id}</Ref></b>
            <span className="g-meta">{hrs(c.hours)} · {c.names.filter(Boolean).join(" vs ")}</span>
          </div>
          <Link className="btn ghost" to={{ screen: "review", modality, cluster: c.cluster_id }}>
            Decide
          </Link>
        </li>
      ))}
    </ul>
  );
}

function Guests({ ws, modality, step, onDone, generation }: {
  ws: string; modality: string; step: PlanStep; onDone: () => void;
  /** the clustering the plan was built from; every verdict carries it */
  generation: number | null;
}) {
  return <Batch ws={ws} modality={modality} step={step} onDone={onDone} generation={generation} />;
}

function Turns({ ws, modality, step, onDone, generation }: {
  ws: string; modality: string; step: PlanStep; onDone: () => void;
  /** the clustering the plan was built from; every verdict carries it */
  generation: number | null;
}) {
  const [name, setName] = useState<Record<string, string>>({});
  const [busy, setBusy] = useState<string | null>(null);
  const [said, setSaid] = useState<string | null>(null);
  async function nameHere(t: any) {
    const key = `${t.external_id}-${t.start_pos}`;
    const who = (name[key] ?? "").trim();
    if (!who || t.cluster_id === null) return;
    setBusy(key); setSaid(null);
    try {
      /* This turn's cluster, in this turn's episode only. */
      await api.label(ws, t.cluster_id, who, modality, true, t.content_id, generation);
      setSaid(`${who}, in ${t.title}.`);
      onDone();
    } catch (e) { setSaid(e instanceof Error ? e.message : String(e)); }
    finally { setBusy(null); }
  }
  return (
    <ul className="g-list g-turns">
      {step.items.map((t: any) => {
        const key = `${t.external_id}-${t.start_pos}`;
        return (
          <li key={key}>
            <div className="g-turn">
              <div className="g-where">
                <Ref to={{ kind: "moment", externalId: t.external_id, seconds: t.start_pos }}>
                  ▶ {clock(t.start_pos)}</Ref>
                <span className="g-meta">{Math.round(t.duration)}s · {t.title}</span>
              </div>
              <p className="g-words">{t.words ? `“${t.words}”` : "no transcript over this turn"}</p>
              <div className="g-act">
                <input placeholder="Who is this, here?" value={name[key] ?? ""}
                       onChange={(e) => setName({ ...name, [key]: e.target.value })}
                       onKeyDown={(e) => { if (e.key === "Enter") nameHere(t); }} />
                <button className="btn" disabled={busy !== null || !(name[key] ?? "").trim() || t.cluster_id === null}
                        onClick={() => nameHere(t)}>
                  {busy === key ? "Naming…" : "Name, here"}
                </button>
              </div>
            </div>
          </li>
        );
      })}
      {said && <li className="g-said">{said}</li>}
    </ul>
  );
}

function Apply({ ws, step }: { ws: string; step: PlanStep }) {
  const [busy, setBusy] = useState(false);
  const [said, setSaid] = useState<string | null>(null);
  return (
    <div className="g-apply">
      <p className="g-meta">
        {step.count > 0
          ? `${fmt(step.count)} cluster${step.count === 1 ? "" : "s"} named since the archive last learned.`
          : "Nothing waiting: the archive has learned everything you have named."}
      </p>
      <button className="btn" disabled={busy || step.count === 0} onClick={async () => {
        setBusy(true); setSaid(null);
        try {
          const r = await api.applyLabels(ws, true);
          setSaid(r.started.length
            ? `Learning. Re-attaching names in ${fmt(r.scoped_to ?? 0)} episode${r.scoped_to === 1 ? "" : "s"} your labels touched.`
            : "Nothing to learn from.");
        } catch (e) { setSaid(e instanceof Error ? e.message : String(e)); }
        finally { setBusy(false); }
      }}>{busy ? "Starting…" : "Apply my labels now"}</button>
      {said && <p className="g-said">{said}</p>}
      <p className="g-meta">Watch it run on <Link className="linkish" to={{ screen: "processing" }}>Processing</Link>.</p>
    </div>
  );
}

export function Guide({ ws, modality }: { ws: string; modality: string }) {
  const [plan, setPlan] = useState<Plan | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [open, setOpen] = useState<string | null>(null);
  const [building, setBuilding] = useState<string | null>(null);
  const load = useCallback(() => {
    setErr(null);
    api.reviewPlan(ws, modality).then((p) => {
      setPlan(p); setBuilding(null);
      setOpen((cur) => cur ?? p.steps.find((s) => s.count > 0)?.kind ?? null);
    }).catch((e) => {
      /* 503: the plan is rebuilding after a restart; say so and retry. */
      if (e instanceof api.ApiError && e.status === 503) { setBuilding(e.message); return; }
      setErr(e instanceof Error ? e.message : String(e));
    });
  }, [ws, modality]);
  useEffect(load, [load]);
  useEffect(() => {
    if (!building) return;
    const t = setTimeout(load, 20_000);
    return () => clearTimeout(t);
  }, [building, load]);

  if (err) return <div className="card empty"><b>Could not build the plan</b><p>{err}</p>
    <button className="btn ghost" onClick={load}>Try again</button></div>;
  if (building && !plan) return <div className="card empty"><b>Building the plan</b><p>{building}</p>
    <p className="g-meta">Checking again every 20 seconds.</p></div>;
  if (!plan) return <div className="skeleton"><i /><i /><i /><i /></div>;

  const totalH = plan.steps.reduce((a, s) => a + s.hours, 0);
  return (
    <div className="guide">
      <p className="g-lede">
        <b>{hrs(totalH)}</b> can be named this sitting. The clusters here are from the pass
        that settled <b>{plan.clusters_as_of ? plan.clusters_as_of.slice(0, 16) : "—"}</b>
        {plan.generation !== null && <> (generation {plan.generation})</>}.
        Work top to bottom: each step is worth less than the one above it, and the last one
        teaches the archive everything you did.
      </p>
      <ol className="g-steps">
        {plan.steps.map((s, i) => {
          const on = open === s.kind;
          return (
            <li key={s.kind} className={`g-step${on ? " on" : ""}${s.count === 0 ? " empty" : ""}`}>
              <button className="g-head" onClick={() => setOpen(on ? null : s.kind)} aria-expanded={on}>
                <span className="g-n">{i + 1}</span>
                <span className="g-title"><b>{s.label}</b><small>{s.hint}</small></span>
                <span className="g-worth">
                  {s.kind === "apply" ? `${fmt(s.count)} waiting` : `${fmt(s.count)} · ${hrs(s.hours)}`}
                </span>
              </button>
              {on && (
                <div className="g-body">
                  {s.kind === "batch" && <Batch ws={ws} modality={modality} step={s} onDone={load} generation={plan.generation} />}
                  {s.kind === "contested" && <Contested modality={modality} step={s} />}
                  {s.kind === "guests" && <Guests ws={ws} modality={modality} step={s} onDone={load} generation={plan.generation} />}
                  {s.kind === "turns" && <Turns ws={ws} modality={modality} step={s} onDone={load} generation={plan.generation} />}
                  {s.kind === "apply" && <Apply ws={ws} step={s} />}
                  {s.count === 0 && s.kind !== "apply" && <p className="g-meta">Nothing here right now.</p>}
                </div>
              )}
            </li>
          );
        })}
      </ol>
    </div>
  );
}
