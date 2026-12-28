import Picture from "./Picture";
import { useCallback, useEffect, useState } from "react";
import * as api from "../lib/api";
import type { ClusterView, MomentView, PersonReport } from "../lib/api";
import { Link, useNav } from "../lib/nav";
import { Ref, useInspector } from "../lib/inspector";
import type { Target } from "../lib/inspector";

/* The panel the Inspector context opens: what this is, exactly where, how the
   machine arrived at it, and what the operator may do, without leaving the
   page. Nothing is derived in the client that the service does not also say. */

const fmt = (n: number) => n.toLocaleString("en-US");
const hrs = (s: number) => (s / 3600 >= 10 ? (s / 3600).toFixed(0) : (s / 3600).toFixed(1)) + " h";
const clock = (s: number) => {
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60);
  return `${h ? h + ":" : ""}${String(m).padStart(h ? 2 : 1, "0")}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
};

function Row({ k, v }: { k: string; v: React.ReactNode }) {
  return <div className="insp-row"><span>{k}</span><b>{v}</b></div>;
}
function Sec({ lab, children }: { lab: string; children: React.ReactNode }) {
  return <div className="insp-s"><div className="insp-lab">{lab}</div>{children}</div>;
}

function PersonPanel({ ws, name }: { ws: string; name: string }) {
  /* The panel answers for the modality the operator is in: on the faces tab the
     prints, the named extent and the "Review" button are all faces. */
  const { route } = useNav();
  const modality = route.modality === "face" ? "face" : "voice";
  const plural = modality === "face" ? "faces" : "voices";
  const [rep, setRep] = useState<PersonReport | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const load = useCallback(() => {
    setRep(null); setErr(null);
    api.personReport(ws, name, modality).then(setRep)
      .catch((e) => setErr(e instanceof Error ? e.message : String(e)));
  }, [ws, name, modality]);
  useEffect(load, [load]);
  /* Disowning a print's guesses is a real write, so it says what it removed and reloads. */
  const disown = useCallback(async (method: string) => {
    setBusy(method);
    try { await api.clearClaims(ws, name, method, modality); load(); }
    catch (e) { setErr(e instanceof Error ? e.message : String(e)); }
    finally { setBusy(null); }
  }, [ws, name, modality, load]);
  if (err) return <Sec lab="Person"><p className="cond-error">{err}</p></Sec>;
  if (!rep) return <div className="skeleton"><i /><i /><i /></div>;
  const printed = rep.eras.filter((e) => e.state === "printed").length;
  /* A human method is a verdict, undone by run in the ledger; only machine
     output may be disowned wholesale here. */
  const HUMAN = new Set(["human", "human_atypical", "human_derived"]);
  return (
    <>
      <Sec lab="Kind">
        <Row k="Kind" v={<>
          <b>{rep.type}</b>
          {rep.gallery.how === "kind" && <span className="tag"> never enters the gallery</span>}
        </>} />
        {rep.aliases.length > 0 && <Row k="Also called" v={rep.aliases.join(" · ")} />}
      </Sec>
      {/* How every claim was decided: a bare count of episodes cannot show that
          most were a print's guess. */}
      <Sec lab={`Claims · ${modality}`}>
        {rep.claims.length === 0
          ? <p className="insp-said">Nothing claims them in this modality.</p>
          : rep.claims.map((c) => (
              <Row key={c.method} k={c.method} v={<>
                {fmt(c.turns)} turns · {fmt(c.works)} works
                {c.max_confidence !== null && c.max_confidence < 1 && (
                  <span style={{ color: "var(--warn)" }}>
                    {" "}· {c.min_confidence?.toFixed(2)}–{c.max_confidence.toFixed(2)}
                  </span>)}
                {!HUMAN.has(c.method) && (
                  <> <button className="linkish" disabled={busy !== null}
                             onClick={() => disown(c.method)}>
                    {busy === c.method ? "removing…" : "disown"}</button></>)}
              </>} />))}
        {rep.claims.some((c) => !HUMAN.has(c.method)) && (
          <p className="insp-said">A print's guesses regenerate from a pass, so they are the
            one kind of claim safe to remove. A verdict is undone by its run in the ledger.</p>)}
      </Sec>
      <Sec lab={`How well · ${modality}`}>
        <Row k="Gallery" v={<>{rep.gallery.state} · {rep.gallery.how}</>} />
        {rep.gallery.failing.length > 0 && (
          <Row k="Because" v={<span style={{ color: "var(--warn)" }}>{rep.gallery.failing.join(", ")}</span>} />)}
        <Row k="Eras with a print" v={`${printed} of ${rep.eras.length}`} />
        <Row k={modality === "face" ? "Named on screen" : "Named speech"}
             v={hrs(rep.eras.reduce((a, e) => a + e.labelled_s, 0))} />
        {rep.labels_since_pass > 0 && (
          <Row k="Since the last pass" v={<span style={{ color: "var(--warn)" }}>{fmt(rep.labels_since_pass)} clusters, not learned yet</span>} />)}
      </Sec>
      <Sec lab="Eras">
        {rep.eras.map((e) => (
          <Row key={e.era} k={e.era} v={`${e.state.replace("_", " ")} · ${(e.labelled_s / 60).toFixed(0)} min`} />))}
      </Sec>
      <Sec lab="Act">
        <div className="acts" style={{ marginTop: 0 }}>
          <Link className="btn" to={{ screen: "people", person: name }}>Open person</Link>
          <Link className="btn ghost" to={{ screen: "review", modality }}>Review {plural}</Link>
        </div>
      </Sec>
    </>
  );
}

function ClusterPanel({ ws, id, modality }: { ws: string; id: number; modality: string }) {
  const [c, setC] = useState<ClusterView | null>(null);
  const [err, setErr] = useState<string | null>(null);
  useEffect(() => {
    setC(null); setErr(null);
    api.cluster(ws, id, modality).then(setC)
      .catch((e) => setErr(e instanceof Error ? e.message : String(e)));
  }, [ws, id, modality]);
  if (err) return <Sec lab="Cluster"><p className="cond-error">{err}</p></Sec>;
  if (!c) return <div className="skeleton"><i /><i /><i /></div>;
  return (
    <>
      <Sec lab="What">
        <Row k="Speech" v={hrs(c.hours * 3600)} />
        {c.works !== null && <Row k="Works" v={fmt(c.works)} />}
        {c.turns !== null && <Row k="Turns" v={fmt(c.turns)} />}
        {c.verdict && <Row k="Verdict" v={c.verdict} />}
      </Sec>
      <Sec lab="Who it is said to be">
        <Row k="Named" v={`${Math.round(c.named_share * 100)}%`} />
        {c.named_mostly && (
          <Row k="Mostly" v={<><Ref to={{ kind: "person", name: c.named_mostly }}>{c.named_mostly}</Ref>{" "}{Math.round(c.top_share * 100)}% of the named part</>} />)}
        {c.mixed && <Row k="" v={<span style={{ color: "var(--warn)" }}>two people in one cluster</span>} />}
      </Sec>
      {c.vote && (
        <Sec lab="How the prints vote">
          <Row k="Closest" v={<><Ref to={{ kind: "person", name: c.vote.name }}>{c.vote.name}</Ref> · {c.vote.score}</>} />
          <Row k="Share of votes" v={`${Math.round(c.vote.share * 100)}%`} />
          {c.vote.rivals.slice(0, 2).map((r) => (
            <Row key={r.name} k="Rival" v={<><Ref to={{ kind: "person", name: r.name }}>{r.name}</Ref> · {Math.round(r.share * 100)}%</>} />))}
        </Sec>
      )}
      {modality === "face" && (
        <Sec lab="What it looks like">
          <div className="crops">
            {(c.crops ?? []).map((k) => (
              <Ref key={`${k.external_id}-${k.track}`}
                   to={{ kind: "moment", externalId: k.external_id, seconds: k.start_pos }}>
                <Picture className="crop" src={k.url} alt={`track ${k.track}`} />
              </Ref>))}
            {!(c.crops ?? []).length && <p className="insp-said">No crops stored for this cluster.</p>}
          </div>
        </Sec>
      )}
      {(modality === "face" ? [] : (c.sides.length ? c.sides : [{ name: "Sample", turns: 0, seconds: 0, samples: c.samples }])).map((side) => (
        <Sec key={side.name} lab={c.sides.length ? `Votes ${side.name}` : "Where to listen"}>
          {side.samples.slice(0, 3).map((s) => (
            <div key={`${s.external_id}-${s.start_pos}`} className="insp-clip">
              <Ref to={{ kind: "moment", externalId: s.external_id, seconds: s.start_pos }}>
                {clock(s.start_pos)}</Ref>{" "}
              <span className="insp-of">{s.title}</span>
              <div className="insp-said">{s.words ? `“${s.words.slice(0, 110)}${s.words.length > 110 ? "…" : ""}”` : "no transcript over this turn"}</div>
            </div>))}
        </Sec>
      ))}
      <Sec lab="Act">
        <div className="acts" style={{ marginTop: 0 }}>
          <Link className="btn" to={{ screen: "review", modality, cluster: id }}>Open in review</Link>
        </div>
      </Sec>
    </>
  );
}

function MomentPanel({ ws, externalId, seconds }: { ws: string; externalId: string; seconds: number }) {
  const [m, setM] = useState<MomentView | null>(null);
  const [err, setErr] = useState<string | null>(null);
  useEffect(() => {
    setM(null); setErr(null);
    api.moment(ws, externalId, seconds).then(setM)
      .catch((e) => setErr(e instanceof Error ? e.message : String(e)));
  }, [ws, externalId, seconds]);
  if (err) return <Sec lab="Moment"><p className="cond-error">{err}</p></Sec>;
  if (!m) return <div className="skeleton"><i /><i /><i /></div>;
  return (
    <>
      <Sec lab="Where">
        <Row k="Episode" v={<Link className="linkish" to={{ screen: "content", work: m.external_id }}>{m.content_title}</Link>} />
        <Row k="At" v={`${clock(m.seconds)} · t ${m.seconds.toFixed(1)}`} />
        <Row k="Clip" v={`${clock(m.clip.start)} → ${clock(m.clip.end)}`} />
        {m.chapter && <Row k="Chapter" v={m.chapter} />}
        <Row k="" v={<a className="linkish" href={m.url} target="_blank" rel="noreferrer">Play here ↗</a>} />
      </Sec>
      <Sec lab="Who is claimed">
        <Row k="Speaker" v={m.speaker
          ? <><Ref to={{ kind: "person", name: m.speaker }}>{m.speaker}</Ref>{m.speaker_verified ? " · human" : " · machine"}</>
          : <span style={{ color: "var(--faint)" }}>nobody yet</span>} />
      </Sec>
      <Sec lab="What was said">
        {m.lines.map((l, i) => (
          <div key={i} className={`insp-line${Math.abs(l.start_pos - m.seconds) < 0.5 ? " insp-anchor" : ""}`}>
            <span className="insp-t">{clock(l.start_pos)}</span>
            {l.speaker && <b className="insp-who">{l.speaker}</b>}
            <span>{l.text}</span>
          </div>))}
      </Sec>
    </>
  );
}

export function Inspector({ ws }: { ws: string }) {
  const { target, close } = useInspector();
  if (!target) return null;
  const title = target.kind === "person" ? target.name
    : target.kind === "cluster" ? `Cluster ${target.id}`
    : clock(target.seconds);
  const kind = target.kind === "cluster" ? `cluster · ${target.modality}` : target.kind;
  return (
    <aside className="insp" aria-label="Inspector">
      <div className="insp-h">
        <div><b>{title}</b><span>{kind}</span></div>
        <button className="insp-x" onClick={close} aria-label="Close inspector">×</button>
      </div>
      <Body ws={ws} t={target} />
    </aside>
  );
}

function Body({ ws, t }: { ws: string; t: Target }) {
  if (t.kind === "person") return <PersonPanel ws={ws} name={t.name} />;
  if (t.kind === "cluster") return <ClusterPanel ws={ws} id={t.id} modality={t.modality} />;
  return <MomentPanel ws={ws} externalId={t.externalId} seconds={t.seconds} />;
}
