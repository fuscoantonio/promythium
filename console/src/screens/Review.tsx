import Picture from "../components/Picture";
import { useCallback, useEffect, useState } from "react";
import * as api from "../lib/api";
import { ApiError, conflictOf } from "../lib/api";
import type { Cluster, ClusterView, Conflict } from "../lib/api";
import { Link } from "../lib/nav";
import { Ref } from "../lib/inspector";
import { ReviewPeople } from "./ReviewPeople";
import { Guide } from "./Guide";
import { ReviewStateBar } from "../components/ReviewState";
import { Ledger } from "../components/Ledger";
import { ClusterEvidence } from "../components/ClusterEvidence";
import { Consequence } from "../components/Consequence";

/* Review, in two levels: the queue, to see how much there is and choose where
   to start, then one cluster. One screen serves every modality on purpose:
   voice and face return the same record and only the evidence differs.

   Every page of clusters belongs to a clustering generation. Every verdict
   sends the generation it judged and is refused if the archive moved on; a
   verdict that would put a second name on turns a person already named is
   refused and resolved here (keep, replace, or name the rest); and every
   verdict is a ledger row with its own Undo, which takes back exactly that row. */

const fmt = (n: number) => n.toLocaleString("en-US");
const clock = (s: number) => {
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60);
  return `${h ? h + ":" : ""}${String(m).padStart(h ? 2 : 1, "0")}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
};

type Verdict = "named" | "dismissed" | "reassigned" | "split";

export function Review({ ws, modality, cluster, onModality, onOpen }: {
  ws: string;
  modality: string;
  /** which cluster is open, from the URL, so Back leaves the detail view */
  cluster: number | null;
  onModality: (m: string) => void;
  onOpen: (id: number | null) => void;
}) {
  /* Guided is the default: the sitting as steps in value order. The other views
     stay as ways in to a specific level, and a cluster link still lands on the
     cluster view. */
  const [view, setView] = useState<"guide" | "people" | "clusters">(cluster !== null ? "clusters" : "guide");
  const [queue, setQueue] = useState<Cluster[] | null>(null);
  /* The endpoint's `count` is the page it returned, not the backlog. A full
     page means "there may be more", which is all "Show 20 more" claims. */
  const [fullPage, setFullPage] = useState(false);
  const [top, setTop] = useState(20);
  const [error, setError] = useState<string | null>(null);

  const [busy, setBusy] = useState(false);
  /* Whether the next naming verdict may teach a print. A modifier on `settle`,
     not a verdict of its own. */
  const [dontLearn, setDontLearn] = useState(false);
  /* `run_id` is the ledger row a naming verdict wrote; Undo takes back that row
     and nothing else. Dismissals and splits are cluster verdicts, undone by
     `undismiss`. */
  const [last, setLast] = useState<{ c: Cluster; verdict: Verdict; run_id?: number } | null>(null);
  /* The clustering generation this page of clusters belongs to, sent back with
     every verdict. From the page, not the state bar: what matters is what the
     reviewer looked at. */
  const [gen, setGen] = useState<number | null>(null);
  /* The service closed the queue: the snapshot describes a clustering that no
     longer exists (409). Shown as such, and retried on its own. */
  const [closed, setClosed] = useState<string | null>(null);
  /* A verdict refused because these turns already carry a person's name: the
     reviewer decides here what to do about it. */
  const [conflict, setConflict] = useState<{ c: Cluster; verdict: Verdict; name: string;
                                             contentId?: number; conflict: Conflict } | null>(null);
  /* something the reviewer should read but that is not a failure of the page */
  const [notice, setNotice] = useState<string | null>(null);
  /* bumped after every verdict so the ledger refetches */
  const [bump, setBump] = useState(0);
  /* The cluster as the service knows it: coherence, neighbours, and what a
     print from it would claim. Measured against every group in the archive, so
     asked for the one cluster being judged. */
  const [detail, setDetail] = useState<ClusterView | null>(null);
  /* The name being given, live, because the consequence line reads it as it is typed. */
  const [who, setWho] = useState("");
  /* The kind of person this verdict would create, from the deployment's own
     kinds; one that never competes keeps its print out of the gallery. */
  const [kind, setKind] = useState("person");
  const [kinds, setKinds] = useState<{ kinds: string[]; never_compete: string[] }>({ kinds: ["person"], never_compete: [] });
  useEffect(() => { api.entityKinds(ws).then(setKinds).catch(() => {}); }, [ws]);
  /* Groups this verdict leaves out: a cluster can be one person with one group that is not them. */
  const [excluded, setExcluded] = useState<Record<string, [number, string]>>({});
  /** single turns left out of the verdict: a stray bit shares its group with the real clip */
  const [excludedObs, setExcludedObs] = useState<Record<number, true>>({});

  const load = useCallback(() => {
    setQueue(null); setError(null); setClosed(null);
    api.reviewQueue(ws, modality, top)
      .then((q) => { setQueue(q.clusters); setGen(q.generation); setFullPage(q.clusters.length >= top); })
      .catch((e) => {
        if (e instanceof ApiError && e.status === 409) { setClosed(e.message); return; }
        setError(e instanceof Error ? e.message : String(e));
      });
  }, [ws, modality, top]);
  useEffect(() => {
    if (!closed) return;
    const t = setTimeout(load, 30_000);
    return () => clearTimeout(t);
  }, [closed, load]);

  /* `view` is a dependency: an invalidated cache does not re-render a component
     that never asks again, so switching views would show the queue from before
     the session's verdicts. */
  useEffect(load, [load, view]);
  /* Reset per cluster: it describes these frames, and carrying it forward would
     quietly stop the next cluster teaching a print. */
  useEffect(() => setDontLearn(false), [cluster]);
  useEffect(() => { setKind("person"); setConflict(null); setNotice(null); setExcluded({}); setExcludedObs({}); }, [cluster]);
  /* A refusal describes one verdict, and narrowing it makes a new one, so the
     conflict clears when the exclusions change. Keyed on the exclusions by
     value: the object is rebuilt on every tick, and its identity would clear an
     unanswered refusal on every render. */
  const excludedKey = Object.keys(excluded).sort().join(",");
  // eslint-disable-next-line react-hooks/exhaustive-deps
  useEffect(() => { setConflict(null); }, [excludedKey]);
  /* The facts for the open cluster. Cleared first, so a slow answer can never
     be read as belonging to the cluster now on screen. */
  useEffect(() => {
    setDetail(null);
    if (cluster === null) return;
    let live = true;
    api.cluster(ws, cluster, modality)
      .then((d) => { if (live) setDetail(d); })
      .catch(() => { if (live) setDetail(null); });
    return () => { live = false; };
  }, [ws, cluster, modality]);

  const settle = useCallback(async (c: Cluster, verdict: Verdict, name?: string,
                                    contentId?: number, onConflict?: "replace" | "rest") => {
    setBusy(true); setConflict(null); setNotice(null);
    try {
      let runId: number | undefined;
      if (verdict === "split") await api.split(ws, c.cluster_id, modality, name);
      /* The note is what tells dismissals apart (noise or two merged people),
         and which deserve re-opening when the clustering changes. */
      else if (verdict === "dismissed") await api.dismiss(ws, c.cluster_id, modality, name);
      else {
        const r = await api.label(ws, c.cluster_id, name ?? c.closest_known ?? "", modality,
                                  !dontLearn, contentId, gen, onConflict,
                                  kind === "person" ? undefined : kind,
                                  Object.values(excluded).length ? Object.values(excluded) : undefined,
                                  Object.keys(excludedObs).length ? Object.keys(excludedObs).map(Number) : undefined);
        runId = r.run_id;
      }
      setLast({ c, verdict, run_id: runId });
      setBump((b) => b + 1);
      /* Drop the settled cluster rather than refetching: a refetch would
         renumber the queue under the operator mid-pass. */
      const rest = (queue ?? []).filter((x) => x.cluster_id !== c.cluster_id);
      setQueue(rest);
      /* Straight on to the next one: a verdict is a rhythm. */
      onOpen(rest.length ? rest[0].cluster_id : null);
      /* Emptying a full page does not mean the backlog is empty, so the next
         page is fetched. Only a short page means the queue is clear. */
      if (!rest.length && fullPage) load();
    } catch (e) {
      /* A second name on turns a person already named: not an error, a
         decision, taken on the card below. */
      const k = conflictOf(e);
      if (k) { setConflict({ c, verdict, name: name ?? c.closest_known ?? "", contentId, conflict: k }); return; }
      /* The archive moved on under this page (a re-clustering finished): the
         verdict was refused, and the page reloads rather than letting a second
         click land on renumbered ids. */
      if (e instanceof ApiError && e.status === 409) { setNotice(e.message); load(); return; }
      setError(e instanceof Error ? e.message : String(e));
    } finally { setBusy(false); }
  }, [ws, modality, queue, onOpen, fullPage, load, dontLearn, gen, kind, excluded, excludedObs]);

  const undo = useCallback(async () => {
    if (!last) return;
    setBusy(true);
    try {
      /* by the run that wrote it, never the cluster-level unlabel, which takes
         every human name in scope, whoever gave it */
      if (last.run_id !== undefined) await api.undoVerdict(ws, last.run_id);
      else await api.undismiss(ws, last.c.cluster_id, modality);
      setQueue((q) => [last.c, ...(q ?? [])]);
      setLast(null);
      setBump((b) => b + 1);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally { setBusy(false); }
  }, [last, ws, modality]);

  /* Selected by cluster id from the URL, not by index: an index points at a
     different cluster once one is settled and drops out. */
  const current = cluster !== null && queue
    ? queue.find((c) => c.cluster_id === cluster) ?? null : null;
  /* The field opens on the guess only where the guess is asked; empty
     otherwise, so a name the headline declined to ask is never one keystroke
     from being asserted. Keyed on the cluster, not on the guess, so editing is
     never undone by a re-render. */
  useEffect(() => {
    const g = current?.guess;
    setWho((g ? (g.asks ? g.name : null) : current?.closest_known) ?? "");
  }, [cluster]);   // eslint-disable-line react-hooks/exhaustive-deps
  const rows = queue ?? [];

  /* No keyboard shortcuts, at the operator's request: single-key verdicts fired
     while typing a name, and a one-key path to writing human assertions under a
     text field is a hazard. */

  const modes = (
    <div className="seg" role="group" aria-label="What to review">
      {["voice", "face"].map((m) => (
        <button key={m} aria-pressed={m === modality}
                onClick={() => onModality(m)}>
          {m === "voice" ? "Voices" : "Faces"}
        </button>
      ))}
    </div>
  );

  if (error) return (
    <div className="pane">
      <div className="rv-head">{modes}</div>
      <div className="card empty">
        <b>{error.includes("token") ? "Not signed in" : "Could not load the queue"}</b>
        <p>{error}</p>
        <button className="btn ghost" onClick={load}>Try again</button>
      </div>
    </div>
  );

  if (!queue && !closed) return (
    <div className="pane">
      <div className="rv-head">{modes}</div>
      <ReviewStateBar ws={ws} modality={modality} />
      <div className="skeleton"><i /><i /><i /><i /></div>
    </div>
  );

  if (current) {
    // The service decides whether the vote may be put in the question, so the queue and the cluster
    // card cannot phrase one vote two ways. `closest_known` is the fallback for a row from an older
    // service.
    const g = current.guess ?? detail?.guess ?? null;
    const guess = g ? (g.asks ? g.name : null) : current.closest_known;
    const lean = g && !g.asks && g.name ? g : null;
    return (
      <div className="pane"><div className="rv">
        <button className="back" onClick={() => onOpen(null)}>
          ← All {modality === "voice" ? "voices" : "faces"} to review
        </button>
        <ReviewStateBar ws={ws} modality={modality} />
        {notice && <p className="cost warnish">{notice}</p>}

        <p className="ask">
          {guess
            ? <>Is this <em><Link to={{ screen: "people", person: guess }}>{guess}</Link></em>?</>
            : <>Who is this?</>}
        </p>
        {/* The lean, shown as a lean: a name under the attribution bar has no
            business in the question, but it is a place to start looking. */}
        {lean && (
          <p className="asknote lean">
            The vote leans{" "}
            <Link className="linkish" to={{ screen: "people", person: lean.name as string }}>
              {lean.name}
            </Link>{" "}
            at <b>{(lean.score ?? 0).toFixed(3)}</b>
            {lean.share !== null && <> on {Math.round(lean.share * 100)}% of its votes</>}
            {" "}— under the <b>{lean.bar.toFixed(2)}</b> this archive names people at
            {lean.outranked_by && (
              <>, and <em>{lean.outranked_by.name}</em> scores higher
                ({lean.outranked_by.score.toFixed(3)})</>
            )}. Not a name to confirm without listening.
          </p>
        )}
        <p className="asknote">Cluster {current.cluster_id} · {modality} · generation {gen ?? "—"}</p>

        <div className="card ev">
          <h3>Evidence — judge this before you read the guess</h3>
          {modality === "face" ? (
            /* Grouped, not a flat strip: the unit a verdict can leave out is
               the group (one face identity within one episode), and a group
               holds several tracks. Crops with no group fall back to one flat
               row, until `cluster_faces` has written face group centroids. */
            <div className="cropgroups">
              {Object.entries(
                (current.crops ?? []).reduce((acc, c) => {
                  const key = c.content_id != null && c.local_label
                    ? `${c.content_id}/${c.local_label}` : "";
                  (acc[key] ??= []).push(c);
                  return acc;
                }, {} as Record<string, NonNullable<typeof current.crops>>)
              ).map(([key, group]) => {
                const head = group[0];
                const agree = head.agreement;
                const odd = detail?.coherence?.odd_one_out;
                const isOdd = !!odd && odd.content_id === head.content_id
                                    && odd.local_label === head.local_label;
                return (
                  <div className="cropgroup" key={key || "ungrouped"}>
                    <div className="crops">
                      {group.map((c) => (
                        <Link key={`${c.external_id}-${c.track}`}
                              to={{ screen: "content", work: c.external_id }}
                              title="Open the work this was seen in">
                          <Picture className="crop" src={c.url} alt={`track ${c.track}`} />
                        </Link>
                      ))}
                    </div>
                    {key && agree !== null && agree !== undefined && (
                      <span className="scope">
                        <label className="kindpick">
                          <input type="checkbox" disabled={busy}
                                 checked={!!excluded[key]}
                                 onChange={(e) => setExcluded((was) => {
                                   const next = { ...was };
                                   if (e.target.checked)
                                     next[key] = [head.content_id as number,
                                                  head.local_label as string];
                                   else delete next[key];
                                   return next;
                                 })} />
                          not this one
                        </label>
                        <span className={`reach${isOdd ? " warnish" : ""}`}>
                          this face agrees <b>{agree.toFixed(3)}</b> with the rest
                          {isOdd && <> — the least of any group here</>}
                        </span>
                      </span>
                    )}
                  </div>
                );
              })}
              {!(current.crops ?? []).length && (
                <p style={{ color: "var(--faint)", fontSize: 12 }}>No crops stored for this cluster.</p>
              )}
              {/* What is not on screen: a verdict names every group in the
                  cluster, and the card draws only a handful. Say the number
                  rather than implying the sample is the whole. */}
              {(() => {
                const shown = new Set((current.crops ?? []).map(
                  (c) => `${c.content_id}/${c.local_label}`)).size;
                const total = detail?.coherence?.groups ?? 0;
                if (!total || shown >= total) return null;
                return (
                  <p className="cost warnish" style={{ flexBasis: "100%" }}>
                    Showing <b>{shown}</b> of <b>{total}</b> faces in this cluster.
                    A verdict names all {total} — including the {total - shown} not
                    drawn here, which cannot be ticked out.
                  </p>
                );
              })()}
            </div>
          ) : (
            /* A crop is the evidence; a timestamp is only a place to look, so
               the words of the turn go beside it, identifying the voice before
               a second is played. */
            <>
            {/* Evidence per side, when the cluster may hold two people:
                sampling the whole cluster can hand two clips from the same side
                and make a mixture look clean. Shown above the general samples
                because it is the thing to read first. */}
            {(current.sides ?? []).length > 1 && (
              <div className="sides">
                {(current.sides ?? []).map((side) => (
                  <div className="side" key={side.name}>
                    <div className="side-h">
                      <b>Votes <Ref to={{ kind: "person", name: side.name }}>{side.name}</Ref></b>
                      <span>{side.turns.toLocaleString("en-US")} turns · {clock(side.seconds)}</span>
                    </div>
                    {side.samples.map((s) => (
                      <div className="side-clip" key={`${s.external_id}-${s.start_pos}`}>
                        <a className="at" href={s.url} target="_blank" rel="noreferrer">▶</a>{" "}
                        <Ref to={{ kind: "moment", externalId: s.external_id, seconds: s.start_pos }}>
                          {clock(s.start_pos)}</Ref>{" "}
                        <span className="of">{s.title}</span>
                        {s.words
                          ? <p className="said">“{s.words}”</p>
                          : <p className="said faintish">no transcript over this turn</p>}
                      </div>
                    ))}
                  </div>
                ))}
              </div>
            )}
            {/* the queue's samples carry `here` (this episode's reach) and the
                detail's carry the group and its agreement, merged by (episode,
                position) so neither is lost */}
            {current.samples.map((q) => {
              // The queue row carries the group and its agreement; the merge is the fallback for an
              // older service, never the source.
              const extra = (detail?.samples ?? []).find(
                (d) => d.external_id === q.external_id && Math.abs(d.start_pos - q.start_pos) < 0.01);
              return { ...q,
                       local_label: q.local_label ?? extra?.local_label,
                       agreement: q.agreement ?? extra?.agreement };
            }).map((s) => (
              <div className="clip said" key={`${s.external_id}-${s.start_pos}`}>
                <a className="play" href={s.url} target="_blank" rel="noreferrer"
                   title="Play this bit ↗"
                   style={{ display: "inline-flex", alignItems: "center",
                            justifyContent: "center", textDecoration: "none" }}>
                  <span aria-hidden="true">▶</span>
                </a>
                <a className="at" href={s.url} target="_blank" rel="noreferrer"
                   style={{ textDecoration: "none" }}>{clock(s.start_pos)}</a>
                <span className="of">
                  <Link className="linkish" to={{ screen: "content", work: s.external_id }}>
                    {s.title}
                  </Link>
                </span>
                <span className="len">{Math.round(s.duration)}s</span>
                {/* Absent, not blank: a turn can have no transcript, and an
                    empty quote reads as "said nothing" rather than "we do not
                    know". */}
                {s.words
                  ? <q className="words">{s.words}</q>
                  : <span className="words none">no transcript over this turn</span>}
                {/* How much this sample's group agrees with the rest of the
                    cluster, and the control to leave it out. */}
                {s.local_label && s.agreement !== null && s.agreement !== undefined && (
                  <span className="scope">
                    <label className="kindpick">
                      <input type="checkbox" disabled={busy}
                             checked={!!excluded[`${s.content_id}/${s.local_label}`]}
                             onChange={(e) => setExcluded((was) => {
                               const key = `${s.content_id}/${s.local_label}`;
                               const next = { ...was };
                               if (e.target.checked) next[key] = [s.content_id as number, s.local_label as string];
                               else delete next[key];
                               return next;
                             })} />
                      not this one
                    </label>
                    <span className={`reach${detail?.coherence?.odd_one_out
                        && detail.coherence.odd_one_out.local_label === s.local_label
                        && detail.coherence.odd_one_out.content_id === s.content_id ? " warnish" : ""}`}>
                      this group agrees <b>{s.agreement.toFixed(3)}</b> with the rest
                      {detail?.coherence?.odd_one_out
                        && detail.coherence.odd_one_out.local_label === s.local_label
                        && detail.coherence.odd_one_out.content_id === s.content_id
                        && <> — the least of any group here</>}
                    </span>
                  </span>)}
                {/* Two scopes on one card, each with its reach: "Here" names
                    this cluster's turns in this episode only; "Whole cluster"
                    names everything the cluster reaches. */}
                {guess && s.content_id !== undefined && (
                  <div className="scope">
                    <button className="btn ghost" disabled={busy}
                            onClick={() => settle(current, "named", undefined, s.content_id)}>
                      {guess}, here
                    </button>
                    <span className="reach">
                      {s.here ? `${s.here.turns} turn${s.here.turns === 1 ? "" : "s"} · ${Math.round(s.here.secs)}s in this episode` : "this episode only"}
                      {" · whole cluster: "}{fmt(current.observations)} turns · {fmt(current.content_count)} works
                    </span>
                  </div>
                )}
              </div>
            ))}
            {/* The samples above are the cluster's longest turns, always the
                real person. A label names every turn, and the ones that do not
                belong hide in small groups nobody plays, so they are listed
                here, each one to hear. */}
            {/* Stray bits: a short run can share its diarizer label with the
                real clip, so no group is small. Listed, never removed here: for
                a regular it may be a real interjection, and only a person can
                hear which. */}
            {detail?.stray_bits && detail.stray_bits.count > 0 && (
              <div className="smallgroups">
                <h4>
                  {detail.stray_bits.count} stray bit{detail.stray_bits.count === 1 ? "" : "s"} ·{" "}
                  {Math.round(detail.stray_bits.seconds)}s, far from where this voice talks in its episode
                  <button className="btn ghost" disabled={busy} style={{ marginLeft: 8 }}
                          onClick={() => setExcludedObs((was) => {
                            const next = { ...was };
                            for (const id of detail.stray_bits!.all) next[id] = true;
                            return next;
                          })}>
                    leave them all out
                  </button>
                </h4>
                {detail.stray_bits.bits.map((b) => {
                  const out = b.observation_ids.every((id) => excludedObs[id]);
                  return (
                    <div className="clip said" key={`sb-${b.content_id}-${b.start_pos}`}>
                      <a className="play" href={b.url} target="_blank" rel="noreferrer" title="Play this bit ↗"
                         style={{ display: "inline-flex", alignItems: "center",
                                  justifyContent: "center", textDecoration: "none" }}>
                        <span aria-hidden="true">▶</span>
                      </a>
                      <a className="at" href={b.url} target="_blank" rel="noreferrer"
                         style={{ textDecoration: "none" }}>{clock(b.start_pos)}</a>
                      <span className="of">{b.title}</span>
                      <span className="len">{b.seconds}s</span>
                      <span className="scope">
                        <label className="kindpick">
                          <input type="checkbox" disabled={busy} checked={out}
                                 onChange={(e) => setExcludedObs((was) => {
                                   const next = { ...was };
                                   for (const id of b.observation_ids) {
                                     if (e.target.checked) next[id] = true; else delete next[id];
                                   }
                                   return next;
                                 })} />
                          not this one
                        </label>
                      </span>
                    </div>);
                })}
                {detail.stray_bits.count > detail.stray_bits.bits.length && (
                  <p className="faintish">
                    and {detail.stray_bits.count - detail.stray_bits.bits.length} more; "leave them all out" covers every one.
                  </p>)}
              </div>
            )}
            {detail?.stray_bits?.skipped && (
              <p className="faintish">Stray bits not listed: this cluster is {detail.stray_bits.skipped}.</p>)}
            {detail?.small_groups && detail.small_groups.count > 0 && (
              <div className="smallgroups">
                <h4>
                  {detail.small_groups.count} small group{detail.small_groups.count === 1 ? "" : "s"} ·{" "}
                  {Math.round(detail.small_groups.seconds)}s in all, each under{" "}
                  {Math.round(detail.small_groups.below_s)}s of one episode — strays hide here
                  <button className="btn ghost" disabled={busy} style={{ marginLeft: 8 }}
                          onClick={() => setExcluded((was) => {
                            const next = { ...was };
                            for (const [cid, lab] of detail.small_groups!.all) next[`${cid}/${lab}`] = [cid, lab];
                            return next;
                          })}>
                    leave them all out
                  </button>
                </h4>
                {detail.small_groups.groups.map((g) => (
                  <div className="clip said" key={`sg-${g.content_id}-${g.local_label}`}>
                    {g.sample
                      ? <a className="play" href={g.sample.url} target="_blank" rel="noreferrer"
                           title="Play this bit ↗"
                           style={{ display: "inline-flex", alignItems: "center",
                                    justifyContent: "center", textDecoration: "none" }}>
                          <span aria-hidden="true">▶</span>
                        </a>
                      : <span className="play" aria-hidden="true" />}
                    {g.sample && <a className="at" href={g.sample.url} target="_blank" rel="noreferrer"
                                    style={{ textDecoration: "none" }}>{clock(g.sample.start_pos)}</a>}
                    <span className="of">{g.sample?.title ?? `episode ${g.content_id}`}</span>
                    <span className="len">{Math.round(g.seconds)}s</span>
                    {g.sample?.words
                      ? <q className="words">{g.sample.words}</q>
                      : <span className="words none">no transcript over this turn</span>}
                    <span className="scope">
                      <label className="kindpick">
                        <input type="checkbox" disabled={busy}
                               checked={!!excluded[`${g.content_id}/${g.local_label}`]}
                               onChange={(e) => setExcluded((was) => {
                                 const key = `${g.content_id}/${g.local_label}`;
                                 const next = { ...was };
                                 if (e.target.checked) next[key] = [g.content_id, g.local_label];
                                 else delete next[key];
                                 return next;
                               })} />
                        not this one
                      </label>
                    </span>
                  </div>
                ))}
                {detail.small_groups.count > detail.small_groups.groups.length && (
                  <p className="faintish">
                    and {detail.small_groups.count - detail.small_groups.groups.length} more; "leave them all out" covers every one.
                  </p>)}
              </div>
            )}
            </>
          )}
        </div>

        <div className="card why">
          <h3>Why the machine thinks so</h3>
          <dl className="facts">
            <dt>closest</dt>
            <dd>{guess
              ? <Link className="linkish" to={{ screen: "people", person: guess }}>{guess}</Link>
              : "no proposal"}{" "}
              <span style={{ color: "var(--faint)", fontFamily: "var(--mono)", fontSize: 11 }}>
                similarity {current.similarity.toFixed(2)}
              </span></dd>
            <dt>share</dt><dd>{Math.round(current.share * 100)}% of this cluster</dd>
            <dt>rivals</dt>
            <dd>{current.rivals.length
              ? current.rivals.map((r) => (
                  <span className="rival" key={r.name}>
                    <b><Link className="linkish"
                             to={{ screen: "people", person: r.name }}>{r.name}</Link></b>
                    <i>{Math.round(r.share * 100)}%</i>
                  </span>))
              : <span style={{ color: "var(--faint)" }}>none close</span>}</dd>
          </dl>
          <p className="cost">
            A wrong name here reaches <b>{fmt(current.content_count)}</b> works and{" "}
            <b>{fmt(current.observations)}</b> observations — {current.hours.toFixed(1)}h of the corpus.
          </p>
          {/* What is already named here, and how firmly: state the basis, never
              an imperative. A count of names is not mixture, a dominant share
              of a tiny named part is not a basis, and high dominance is the
              norm. */}
          {current.mixed && (
            <p className="cost warnish">
              <b>This may be more than one {modality === "face" ? "face" : "voice"}.</b>{" "}
              {Math.round(current.named_share * 100)}% of it is named, and the
              commonest name — {current.named_mostly} — covers only{" "}
              {Math.round(current.top_share * 100)}% of that. Worth checking the
              evidence above before naming it.
            </p>
          )}
          {!current.mixed && current.named_mostly && (
            <p className="cost">
              {Math.round(current.named_share * 100)}% of this cluster is already
              named, {Math.round(current.top_share * 100)}% of that as{" "}
              <b>{current.named_mostly}</b> — so a verdict here settles the rest
              rather than deciding it.
            </p>
          )}
          {!current.mixed && !current.named_mostly && current.named_share > 0 && (
            <p className="cost">
              Only {Math.round(current.named_share * 100)}% of this cluster
              carries a name, and too little of it agrees to guess from.
            </p>
          )}
        </div>

        {conflict && conflict.c.cluster_id === current.cluster_id && (
          /* A person already named these turns as someone else. The service
             refused to stack a second name; the reviewer decides. */
          <div className="card conflict">
            <h3>A person already named this</h3>
            <p className="who">
              {conflict.conflict.clusters[0].names.map((n) => (
                <span key={n.entity_id}>
                  <b><Link className="linkish" to={{ screen: "people", person: n.name }}>{n.name}</Link></b>
                  {" "}on {fmt(n.observations)} {modality === "face" ? "frames" : "turns"}
                  {conflict.contentId !== undefined ? " in this episode" : ""}.{" "}
                </span>
              ))}
              Naming it <b>{conflict.name}</b> would put a second name on the same{" "}
              {modality === "face" ? "frames" : "turns"} — which is how 529 turns came to carry two.
            </p>
            <div className="acts" style={{ marginTop: 0 }}>
              <button className="btn ghost" disabled={busy} onClick={() => setConflict(null)}>
                Keep what is there
              </button>
              <button className="btn" disabled={busy}
                      onClick={() => settle(conflict.c, conflict.verdict, conflict.name, conflict.contentId, "rest")}>
                Name only the rest as {conflict.name}
              </button>
              <button className="btn danger" disabled={busy}
                      onClick={() => settle(conflict.c, conflict.verdict, conflict.name, conflict.contentId, "replace")}>
                Replace with {conflict.name}
              </button>
            </div>
          </div>
        )}

        <ClusterEvidence modality={modality} loaded={detail !== null}
                         coherence={detail?.coherence ?? null}
                         neighbourhood={detail?.neighbourhood ?? null}
                         reach={detail?.reach ?? null} />

        {/* What the verdict would do, read while deciding, so it stays with the
            evidence. The controls live in the sticky bar below. */}
        <div className="card">
          <h3>Your verdict</h3>
          {Object.keys(excluded).length > 0 && (
            <p className="cost warnish">
              Leaving <b>{Object.keys(excluded).length}</b>{" "}
              {Object.keys(excluded).length === 1 ? "group" : "groups"} out of this verdict —
              their turns keep whatever name they already have.
            </p>)}
          {Object.keys(excludedObs).length > 0 && (
            <p className="cost warnish">
              Leaving <b>{Object.keys(excludedObs).length}</b> stray{" "}
              {Object.keys(excludedObs).length === 1 ? "turn" : "turns"} out of this verdict —
              they keep whatever name they already have.
            </p>)}
          <Consequence ws={ws} clusterId={current.cluster_id} modality={modality} neverCompete={kinds.never_compete}
                       name={who} learn={!dontLearn} kind={kind}
                       exclude={Object.values(excluded)} />
        </div>

        {/* Sticky: a face cluster's evidence runs taller than the viewport, so
            the verdict follows the operator down it. */}
        <div className="acts sticky">
          {/* The name travels with the buttons, so the operator never scrolls
              back up to type it. */}
          <input className="whofield" type="text" value={who} disabled={busy}
                 placeholder="Who is this?" aria-label="Who is this?"
                 onChange={(e) => setWho(e.target.value)}
                 onKeyDown={(e) => { if (e.key === "Enter" && who.trim()) settle(current, "named", who.trim()); }} />
          <label className="kindpick">kind
            <select value={kind} disabled={busy} onChange={(e) => setKind(e.target.value)}>
              {kinds.kinds.map((k) => (
                <option key={k} value={k}>{k}{kinds.never_compete.includes(k) ? " — never competes" : ""}</option>
              ))}
            </select>
          </label>
          <button className="btn" disabled={busy || !who.trim()}
                  onClick={() => settle(current, who.trim() === guess ? "named" : "reassigned", who.trim())}>
            Name it{who.trim() ? `: ${who.trim()}` : ""}
          </button>
          {/* Offered only on a contested cluster: elsewhere it is the wrong
              answer, and a button that is usually wrong gets pressed by habit. */}
          {current.mixed && (
            <button className="btn danger" disabled={busy}
                    onClick={() => settle(current, "split",
                                          "two people in one cluster")}>
              These are two people
            </button>
          )}
          <button className="btn ghost" disabled={busy}
                  onClick={() => settle(current, "dismissed",
                                        "nobody could name it")}>
            Not a person
          </button>
          {last && <button className="undo" onClick={undo} disabled={busy}>
            Undo “{last.verdict}”{last.run_id !== undefined ? ` · verdict ${last.run_id}` : ""}
          </button>}
        </div>

        {/* A modifier, not a fourth verdict: who this is and whether a print
            may learn their face are independent questions. */}
        <label className="learn-toggle">
          <input type="checkbox" checked={dontLearn} disabled={busy}
                 onChange={(e) => setDontLearn(e.target.checked)} />
          {modality === "face"
            ? "Don’t learn a face from these frames"
            : "Don’t learn a voice from these turns"}
        </label>
        <p style={{ color: "var(--faint)", fontSize: 11.5, marginTop: ".7rem" }}>
          “Not a person” records a verdict, not a label — laughter and music are
          unnameable, not misnamed, so it creates no entity and feeds no voiceprint.
          {" "}“Don’t learn” applies to whichever name you give — the guess or one
          you type — because who this is and whether a print should learn them are
          separate questions. It still counts as their time either way.
          {modality === "face" ? (
            <> Use it for someone who <i>is</i> here and does not look like
            themselves: heavy makeup, a mask, an extreme angle. Measured once: one
            person in full makeup was 31.5% of their print for that era and pushed
            126 of their real faces below the confidence bar.</>
          ) : (
            <> Use it when the voice <i>is</i> theirs and the recording is not:
            a soundbite replayed on the show, a phone call, a clip from another
            channel. Prints are built per era because microphones and rooms drift,
            and audio-of-audio is a different room — a print that learns from it
            matches more loosely, and `attribute` then carries that everywhere.</>
          )}
        </p>

        {/* what you just did, and Undo on each row */}
        <div className="rv-ledger">
          <p className="listnote">Your last verdicts</p>
          <Ledger ws={ws} modality={modality} limit={5} compact bump={bump} />
        </div>
      </div></div>
    );
  }

  return (
    <div className="pane"><div className="rv">
      <div className="rv-head">
        {modes}
        <div className="seg" role="group" aria-label="Review by">
          <button aria-pressed={view === "guide"} onClick={() => setView("guide")}>Guided</button>
          <button aria-pressed={view === "people"} onClick={() => setView("people")}>By person</button>
          <button aria-pressed={view === "clusters"} onClick={() => setView("clusters")}>By cluster</button>
        </div>
        {view === "clusters" && !closed && <span className="cycle">{rows.length}{fullPage ? "+" : ""} unresolved</span>}
      </div>
      <ReviewStateBar ws={ws} modality={modality} />
      {notice && <p className="cost warnish">{notice}</p>}
      {closed && view === "clusters" && (
        <div className="card empty">
          <b>Queue closed.</b>
          <p>{closed}</p>
          <p className="listnote">Checking again every 30 seconds. Faces and voices are clustered
             separately, so the other one may be open.</p>
        </div>
      )}
      {view === "guide" && <Guide ws={ws} modality={modality} />}
      {view === "people" && <ReviewPeople ws={ws} modality={modality} onOpen={(id) => { setView("clusters"); onOpen(id); }} />}

      {view === "clusters" && !closed && cluster !== null && !current && (
        <div className="card empty" style={{ marginBottom: "1rem" }}>
          <b>Cluster {cluster} is not on this page of the queue.</b>
          {/* A full page cannot tell "settled" from "ranked below the cut".
              Only a short page knows. */}
          {fullPage ? (
            <p>It may be further down than the {rows.length} loaded, or
               already settled — this page cannot tell which. Load more to
               find out.</p>
          ) : (
            <p>It was settled, or fell below the size floor — a shared link
               outlives a verdict. The queue below is what is still open.</p>
          )}
          {fullPage && (
            <button className="btn ghost" onClick={() => setTop(top + 20)}>
              Show 20 more</button>
          )}
        </div>
      )}
      {view === "clusters" && !closed && (rows.length === 0 ? (
        <div className="card empty">
          <b>Queue clear.</b>
          <p>Every cluster above the size floor has a verdict. Labelling made the
             voiceprints stale — the next pass will be smaller, because clusters a
             print now matches are never asked again.</p>
        </div>
      ) : (
        <>
          <p className="listnote">
            Ranked by reach, so the cluster that would misattribute the most sits first.
          </p>
          <div className="card scroll">
            <table>
              <thead><tr>
                <th></th><th>Best guess</th><th className="num">Confidence</th>
                <th className="num">Share</th><th className="num">Reach</th><th></th>
              </tr></thead>
              <tbody>
                {rows.map((c, n) => (
                  <tr key={c.cluster_id} className="pick"
                      onClick={() => onOpen(c.cluster_id)}>
                    <td className="num" style={{ color: "var(--faint)", fontFamily: "var(--mono)", fontSize: 11 }}>{n + 1}</td>
                    <td><b>{c.closest_known
                      ? <Link className="linkish"
                              to={{ screen: "people", person: c.closest_known }}>
                          {c.closest_known}</Link>
                      : "unknown"}</b>{" "}
                      <span style={{ color: "var(--faint)", fontFamily: "var(--mono)", fontSize: 11 }}>{c.cluster_id}</span></td>
                    <td className="num">{c.similarity.toFixed(2)}</td>
                    <td className="num">{Math.round(c.share * 100)}%</td>
                    <td className="num">{fmt(c.content_count)} works · {c.hours.toFixed(1)}h</td>
                    <td><button className="rowbtn"
                          onClick={(e) => { e.stopPropagation(); onOpen(c.cluster_id); }}>
                          Review</button></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {fullPage && top < 100 && (
            <p className="listnote" style={{ marginTop: ".7rem" }}>
              <button className="rowbtn" onClick={() => setTop(top + 20)}>
                Show 20 more</button>
            </p>
          )}
        </>
      ))}
      {/* the ledger: every verdict this workspace took on this modality, newest
          first, each with its own Undo */}
      <details className="card rv-ledger">
        <summary>Your verdicts · {modality === "face" ? "faces" : "voices"}</summary>
        <Ledger ws={ws} modality={modality} limit={30} bump={bump} />
      </details>
    </div></div>
  );
}
