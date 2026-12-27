import { useCallback, useEffect, useState } from "react";
import * as api from "../lib/api";
import type { LearningPass, Learning, RequestDetail, RequestRow, Work } from "../lib/api";
import { Link } from "../lib/nav";

/* Processing: what was asked for, beside what the scheduler is doing. Both
   halves on one screen, because only together do they show a request that
   produced no work.

   Stage names come from the scheduler's own `status()`, never a copy: the
   capability -> stage mapping is its business. */

const PLAIN: Record<string, string> = {
  ingest: "Fetch the media",
  transcribe: "Transcribe speech",
  diarize: "Separate speakers",
  frames: "Take frames from video",
  detect_faces: "Find faces in frames",
  embed_faces: "Recognise those faces",
  embed: "Index speech for search",
  embed_frames: "Index frames for search",
  ocr_frames: "Read text on screen",
  analyze: "Summarise and label",
  chapters: "Split into chapters",
  cluster: "Group voices into people",
  cluster_faces: "Group faces into people",
  build_prints: "Learn each voice",
  build_faceprints: "Learn each face",
  identify_faces: "Name faces from the gallery",
  link_identities: "Carry names from voices to faces",
  segment: "Cut speech into segments",
  attribute: "Attach names to speech",
  sections: "Divide into searchable parts",
  read_document: "Read the text of a document",
  pages: "Picture each page of a document",
  readings: "Describe what happens in each part",
  section_activities: "Label what happens in each part",
  content_summaries: "Write a summary of each episode",
  moment_traits: "Find what carries a trait, a stretch or a page at a time",
  embed_sections: "Index those descriptions for search",
  index_readings: "Publish those descriptions to word search",
  index_onscreen: "Publish on-screen text to word search",
  vote_clusters: "Vote every cluster for review",
  settle_by_vote: "Settle names a whole cluster agrees on",
  entity_stats: "Recompute each person's numbers",
  entity_readings: "Rank the stretches each person is part of",
  entity_mentions: "Find where each person is named in the speech",
  word_counts: "Count each word per episode and per speaker",
  index: "Publish to search",
  retain: "Tidy up storage",
};

const KIND_NOTE: Record<string, string> = {
  acquisition: "fetches media",
  engine: "runs on an engine",
  host: "runs here",
};

const fmt = (n: number) => n.toLocaleString("en-US");
const ago = (iso: string) => {
  const s = (Date.now() - new Date(iso).getTime()) / 1000;
  if (!Number.isFinite(s)) return iso;
  if (s < 60) return "just now";
  if (s < 3600) return `${Math.floor(s / 60)} min ago`;
  if (s < 86400) return `${Math.floor(s / 3600)}h ago`;
  return `${Math.floor(s / 86400)}d ago`;
};


/* The learning pass: a label sets `cluster`, `build_prints` and every
   `attribute` unit in motion. This half cycles rather than drains, and answers
   "are the clusters I am looking at current". */
const MODALITY: Record<string, string> = { voice: "Voices", face: "Faces" };

function stamp(iso: string | null) {
  if (!iso) return "never";
  const d = new Date(iso.replace(" ", "T") + "Z");
  return Number.isNaN(d.getTime()) ? iso
    : d.toLocaleString(undefined, { day: "numeric", month: "short",
                                    hour: "2-digit", minute: "2-digit" });
}

function Pass({ pass, ws, holds, onApplied }: {
  pass: LearningPass; ws: string; holds: Record<string, string>; onApplied: () => void;
}) {
  const running = pass.phase === "running";
  const [applying, setApplying] = useState(false);
  const [said, setSaid] = useState<string | null>(null);
  /* Scope: re-attribute only the episodes your labels touched. On by default,
     since it is what makes a label affordable; off re-reads the whole archive
     against the new prints. */
  const [scoped, setScoped] = useState(true);
  const [holding, setHolding] = useState<string | null>(null);

  async function apply() {
    setApplying(true); setSaid(null);
    try {
      const r = await api.applyLabels(ws, scoped);
      setSaid(r.started.length
        ? (r.scoped_to !== null && r.scoped_to !== undefined
            ? `Learning from your labels; re-attaching names in ${fmt(r.scoped_to)} episode${r.scoped_to === 1 ? "" : "s"} they touched.`
            : `Learning from your labels. ${r.then[0]} follows across the archive.`)
        : "Nothing to learn from yet — label something first.");
      onApplied();
    } catch (e) {
      setSaid(e instanceof Error ? e.message : String(e));
    } finally { setApplying(false); }
  }

  /* Hold: a person saying "not now" about one step. Recorded on the workspace,
     honoured by every planner, and shown here as the reason the step is not
     moving. Not a configuration change. */
  async function toggleHold(stage: string) {
    setHolding(stage);
    try { await api.hold(ws, stage, !(stage in holds)); onApplied(); }
    catch (e) { setSaid(e instanceof Error ? e.message : String(e)); }
    finally { setHolding(null); }
  }
  return (
    <div className="card" style={{ padding: "1rem 1.1rem", marginBottom: ".9rem" }}>
      <div style={{ display: "flex", alignItems: "baseline", gap: ".7rem",
                    flexWrap: "wrap", marginBottom: ".6rem" }}>
        <b>{MODALITY[pass.modality] ?? pass.modality}</b>
        <span className={running ? "pill run" : "pill done"}>
          {running ? "Relearning" : "Settled"}
        </span>
        {pass.labels_waiting && (
          <span className="pill wait">
            {pass.labels_waiting_count ? `${fmt(pass.labels_waiting_count)} ` : ""}
            label{pass.labels_waiting_count === 1 ? "" : "s"} not yet applied
          </span>
        )}
      </div>

      {/* While labelling, which pass produced the clusters on screen is what
          the operator needs to know. */}
      <p className="cost" style={{ margin: "0 0 .8rem" }}>
        The clusters in <Link className="linkish" to={{ screen: "review" }}>Review</Link>{" "}
        are the ones from the pass that settled <b>{stamp(pass.clusters_as_of)}</b>.
        {pass.labels_waiting
          ? " Labels made since then reach the archive on the next pass."
          : ""}
      </p>

      {/* Re-align on demand. Offered only on the voice panel: one press starts
          both print stages. */}
      {pass.modality === "voice" && (
        <div className="acts" style={{ margin: "0 0 .8rem" }}>
          <button className="btn" disabled={applying || running} onClick={apply}>
            {applying ? "Starting…" : "Apply my labels now"}
          </button>
          <label className="rp-cost" style={{ display: "inline-flex", gap: ".35rem", alignItems: "center" }}>
            <input type="checkbox" checked={scoped} onChange={(e) => setScoped(e.target.checked)}
                   disabled={applying || running} />
            only the episodes my labels touched
          </label>
          <span className="rp-cost">
            {running
              ? "A pass is already running; your labels are in it."
              : scoped
                ? "Learns a voice and a face for everyone you have named, then re-attaches names where those labels are."
                : "Learns a voice and a face for everyone you have named, then re-attaches names across the whole archive."}
          </span>
          {said && <span className="rp-cost"><b>{said}</b></span>}
        </div>
      )}

      <ul className="steps">
        {pass.steps.map((st) => (
          <li key={st.stage}>
            <div>
              <b>{st.label}</b>
              <code>{st.stage}</code>
            </div>
            <span className={`bar ${st.state}`} style={{ display: "block", height: 6 }}>
              <span style={{ width: st.total
                ? `${Math.min(100, Math.round((st.done / st.total) * 100))}%`
                : st.state === "done" ? "100%" : "0%" }} />
            </span>
            <span className="num">
              {st.stage in holds ? "on hold" : st.total ? `${fmt(st.done)}/${fmt(st.total)}` : st.state}
            </span>
            <button className="rowbtn" disabled={holding === st.stage}
                    title={st.stage in holds ? `held since ${holds[st.stage]}` : "stop offering this step until you say otherwise"}
                    onClick={() => toggleHold(st.stage)}>
              {st.stage in holds ? "resume" : "hold"}
            </button>
          </li>
        ))}
      </ul>
    </div>
  );
}

export function Processing({ ws, requestId, onOpen }: {
  ws: string;
  requestId: number | null;
  onOpen: (id: number | null) => void;
}) {
  const [work, setWork] = useState<Work | null>(null);
  const [learning, setLearning] = useState<Learning | null>(null);
  const [rows, setRows] = useState<RequestRow[] | null>(null);
  const [one, setOne] = useState<RequestDetail | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const load = useCallback(() => {
    setError(null);
    api.work(ws).then(setWork).catch((e) => setError(String(e?.message ?? e)));
    /* A pass that fails to load must not blank the page: the rest of Processing
       is still true without it. */
    api.learning(ws).then(setLearning).catch(() => setLearning(null));
    api.requests(ws).then(setRows).catch((e) => setError(String(e?.message ?? e)));
  }, [ws]);

  useEffect(load, [load]);

  useEffect(() => {
    if (requestId === null) { setOne(null); return; }
    setOne(null);
    api.request(ws, requestId).then(setOne)
      .catch((e) => setError(String(e?.message ?? e)));
  }, [ws, requestId]);

  /* Polling, because progress is derived and nothing pushes. Only while a
     request is open and unfinished. */
  useEffect(() => {
    if (!one || one.progress?.complete) return;
    const t = setInterval(() => {
      api.request(ws, one.id).then(setOne).catch(() => { /* keep the last good */ });
    }, 5000);
    return () => clearInterval(t);
  }, [ws, one]);

  /* Poll only while something is actually moving. */
  useEffect(() => {
    if (!learning?.passes.some((p) => p.phase === "running")) return;
    const t = setInterval(() => {
      api.learning(ws).then(setLearning).catch(() => { /* keep the last good */ });
    }, 10000);
    return () => clearInterval(t);
  }, [ws, learning]);

  async function escalate(id: number, priority: number) {
    setBusy(true);
    try { await api.setPriority(ws, id, priority); load();
          if (one?.id === id) setOne(await api.request(ws, id)); }
    catch (e) { setError(String((e as Error)?.message ?? e)); }
    finally { setBusy(false); }
  }

  if (requestId !== null) {
    const p = one?.progress;
    const pct = p && p.units ? Math.round((p.satisfied / p.units) * 100) : 0;
    return (
      <div className="pane">
        <button className="back" onClick={() => onOpen(null)}>← All requests</button>
        {!one ? <div className="skeleton"><i /><i /><i /><i /></div> : (
          <div className="rv">
            <p className="ask">Request {one.id}</p>
            <p className="asknote">
              {one.capabilities.join(", ")} · over {fmt(one.content_count)} works
              {one.note ? ` · ${one.note}` : ""}
            </p>

            <div className="card kv" style={{ marginBottom: "1rem" }}>
              <div><span className="n">{fmt(p?.units ?? 0)}</span><span className="l">units</span></div>
              <div><span className="n">{fmt(p?.satisfied ?? 0)}</span><span className="l">done</span></div>
              <div><span className="n">{pct}%</span><span className="l">complete</span></div>
              <div>
                <span className="n">{one.priority}</span>
                <span className="l">priority</span>
              </div>
            </div>

            <div className="card" style={{ padding: "1rem 1.1rem" }}>
              <h3 style={{ fontFamily: "var(--mono)", fontSize: 10, letterSpacing: ".12em",
                           textTransform: "uppercase", color: "var(--faint)", margin: "0 0 .7rem" }}>
                Progress
              </h3>
              <span className="bar" style={{ display: "block", height: 8 }}>
                <span style={{ width: `${pct}%` }} />
              </span>
              <p className="cost" style={{ marginTop: ".8rem" }}>
                {p?.complete
                  ? "Every unit this request asked for has been satisfied."
                  : `${fmt((p?.units ?? 0) - (p?.satisfied ?? 0))} units still to do. `
                    + "Work is handed out when an engine claims it, so this moves "
                    + "without anything happening on this page."}
              </p>
              <div className="acts" style={{ marginTop: ".9rem" }}>
                <button className="btn ghost" disabled={busy || one.priority >= 10}
                        onClick={() => escalate(one.id, 10)}>Escalate</button>
                <button className="btn ghost" disabled={busy || one.priority <= 0}
                        onClick={() => escalate(one.id, 0)}>Normal priority</button>
              </div>
            </div>

            {!!one.works?.length && (
              <div className="card" style={{ padding: "1rem 1.1rem", marginTop: "1rem" }}>
                <h3 style={{ fontFamily: "var(--mono)", fontSize: 10, letterSpacing: ".12em",
                             textTransform: "uppercase", color: "var(--faint)", margin: "0 0 .7rem" }}>
                  Over these works
                </h3>
                <ul className="reqworks">
                  {one.works.slice(0, 30).map((w) => (
                    <li key={w.id}>
                      <Link className="linkish" to={{ screen: "content", work: w.external_id }}>
                        {w.title}
                      </Link>
                    </li>
                  ))}
                </ul>
                {(one.content_ids?.length ?? one.works.length) > 30 && (
                  <p className="hint" style={{ margin: ".6rem 0 0" }}>
                    …and {fmt((one.content_ids?.length ?? one.works.length) - 30)} more.
                    The scope was frozen when the request was recorded.
                  </p>
                )}
              </div>
            )}
          </div>
        )}
      </div>
    );
  }

  /* One content to the front, which is different from raising a request's
     priority: most work is staleness-driven and has no request. This goes
     through `redo_queue`, which every worker pops before consulting the
     backoff. */
  const [escalating, setEscalating] = useState<number | null>(null);
  const escalateContent = useCallback(async (cid: number) => {
    setEscalating(cid);
    try {
      await api.escalate(ws, cid);
      await load();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally { setEscalating(null); }
  }, [ws, load]);

  const stages = (work?.stages ?? []).filter((s) => s.pending > 0);
  const byContent = work?.by_content ?? [];
  const blocked = work?.blocked ?? [];
  const engines = work?.engines ?? [];
  const idle = (work?.stages ?? []).length - stages.length;

  return (
    <div className="pane">
      {error && <div className="card empty" style={{ marginBottom: "1rem" }}>
        <b>Could not read the scheduler</b><p>{error}</p>
        <button className="btn ghost" onClick={load}>Try again</button></div>}

      {work && (() => {
        /* Intake: the queue that drains, and the only half that can be
           finished. Free work is the headline; paid work is stated separately
           and never added into it. */
        const paidStages = work.stages.filter((s) => s.paid && s.pending > 0);
        const idle = work.free_ready === 0 && work.host_ready === 0
          && work.acquisition_ready === 0;
        return (
          <div style={{ marginBottom: "1.4rem" }}>
            <h2 className="sec">Intake — what is still being extracted</h2>
            <div className="card kv">
              <div><span className="n">{fmt(work.free_ready)}</span><span className="l">ready for an engine</span></div>
              <div><span className="n">{fmt(work.host_ready)}</span><span className="l">ready here</span></div>
              <div><span className="n">{fmt(work.acquisition_ready)}</span><span className="l">to fetch</span></div>
              <div><Link to={{ screen: "review" }}>
                <span className="n">{work.human_queue_open ? "open" : "clear"}</span>
                <span className="l">review queue</span>
              </Link></div>
            </div>
            {idle && (
              <p className="cost" style={{ margin: ".6rem 0 0" }}>
                Everything asked for has been extracted.
                {work.held_count > 0 && <> {fmt(work.held_count)} unit
                  {work.held_count === 1 ? " is" : "s are"} waiting on a
                  source that refused them; the backoff will try again.</>}
              </p>
            )}
            {paidStages.length > 0 && (
              <p className="cost" style={{ margin: ".6rem 0 0" }}>
                <b>{fmt(work.paid_ready)}</b> unit{work.paid_ready === 1 ? "" : "s"} of
                paid work {work.paid_ready === 1 ? "is" : "are"} outstanding
                {" — "}
                {paidStages.map((s) => `${PLAIN[s.name] ?? s.name} ${fmt(s.pending)}`).join(", ")}.
                {" "}Every unit is an API call that costs money, so this is not
                a backlog to clear; it is spending to decide on.
              </p>
            )}
          </div>
        );
      })()}

      {learning && (
        <div style={{ marginBottom: "1.4rem" }}>
          <h2 className="sec">Learning — what your labels have taught it</h2>
          {learning.passes.map((p) => (
            <Pass key={p.modality} pass={p} ws={ws} holds={learning.holds ?? {}}
                  onApplied={() => api.learning(ws).then(setLearning).catch(() => {})} />
          ))}
        </div>
      )}

      <div className="grid2">
        <div>
          <h2 className="sec">Requests — what was asked for</h2>
          {!rows ? <div className="skeleton"><i /><i /><i /><i /></div>
           : rows.length === 0 ? (
            <div className="card empty" style={{ padding: "1.6rem" }}>
              <b>No requests yet.</b>
              <p><Link className="linkish" to={{ screen: "content" }}>Add content</Link>,
                 then ask for processing over it. A request is a
                 record that someone asked — the scheduler hands the work out.</p>
            </div>
          ) : (
            <div className="card scroll">
              <table>
                <thead><tr>
                  <th>#</th><th>Capabilities</th><th className="num">Works</th>
                  <th>Asked</th><th></th>
                </tr></thead>
                <tbody>
                  {rows.map((r) => (
                    <tr key={r.id} className="pick" onClick={() => onOpen(r.id)}>
                      <td className="num" style={{ fontFamily: "var(--mono)", fontSize: 11 }}>{r.id}</td>
                      <td>{r.capabilities.join(", ")}
                        {r.priority > 0 && <span className="pill run" style={{ marginLeft: ".4rem" }}>priority</span>}</td>
                      <td className="num">
                        {r.content_count === 0
                          ? <span className="pill none">no work</span>
                          : fmt(r.content_count)}
                      </td>
                      <td style={{ color: "var(--faint)", fontSize: 12 }}>{ago(r.created_at)}</td>
                      <td><button className="rowbtn"
                            onClick={(e) => { e.stopPropagation(); onOpen(r.id); }}>
                            Watch</button></td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
          {rows?.some((r) => r.content_count === 0) && (
            <p className="listnote" style={{ marginTop: ".7rem" }}>
              A request over <b>no work</b> is the failure worth seeing: its
              capabilities were already satisfied, or its content set was empty.
              It is invisible in a queue view.
            </p>
          )}
        </div>

        <div>
          {/* Contents first, steps second: a job is a content (`bundle()` hands
              an engine every media unit of one content), so a list of steps
              would teach the wrong model of the dispatcher. */}
          <h2 className="sec">Work — what the scheduler is doing</h2>
          {byContent.length > 0 && (
            <>
              <div className="card scroll" style={{ marginBottom: "1.1rem" }}>
                <table>
                  <thead><tr>
                    <th>Next up — by content</th><th>Outstanding</th><th></th>
                  </tr></thead>
                  <tbody>
                    {byContent.map((r) => (
                      <tr key={r.content_id}>
                        <td>
                          <b>{r.title ?? r.external_id ?? `#${r.content_id}`}</b>
                          {r.priority > 0 && (
                            <span className="prio">priority {r.priority}</span>)}
                          <br />
                          <code>{r.external_id ?? r.content_id}</code>
                        </td>
                        <td>
                          {r.steps.map((st, i) => (
                            <span key={i}
                                  className={"chip" + (st.runnable === false
                                                       ? " chip-blocked" : "")}
                                  title={(st.reason || "pending")
                                         + (st.runnable === false
                                            ? " — no connected engine offers "
                                              + (st.capability ?? "this")
                                            : "")}>
                              {st.stage}
                            </span>
                          ))}
                        </td>
                        <td className="num">
                          <button className="rowbtn" disabled={escalating !== null}
                                  onClick={() => escalateContent(r.content_id)}>
                            {escalating === r.content_id ? "…" : "Do next"}
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p className="listnote" style={{ marginTop: "-.5rem" }}>
                A job is a content, not a step: one media transfer carries every
                step that content still needs. “Do next” puts one content ahead
                of the plan — it changes the order, never whether a step can run.
                Hover a step for why it is pending.
              </p>
            </>
          )}
          {/* Held for coverage, neither a wall nor a failure: phrased as
              progress, since these free themselves as the operator labels, and
              `closest` decides whether to keep going or lower the bar. */}
          {(work?.coverage_holds ?? []).length > 0 && (
            <div className="card" style={{ margin: "1.1rem 0", padding: "1.2rem 1.3rem" }}>
              <h3 className="sec" style={{ margin: "0 0 .3rem" }}>
                Waiting for the naming to be worth paying for</h3>
              <p className="cov-hint" style={{ margin: "0 0 .6rem" }}>
                These cost money per unit, and a reading of an episode whose
                speakers are unnamed can only say “someone says”. They are not
                stuck: every name you give moves an episode closer, and they
                join the queue on their own.
              </p>
              {(work?.coverage_holds ?? []).map((h) => (
                <div key={h.capability} style={{ fontSize: 13 }}>
                  <code>{h.capability}</code> — {fmt(h.contents)} episode
                  {h.contents === 1 ? "" : "s"} under{" "}
                  <b>{h.bar.toFixed(2)}</b> named; the nearest is at{" "}
                  <b>{h.closest.toFixed(3)}</b>
                </div>
              ))}
            </div>
          )}
          {blocked.length > 0 && (
            <div className="card" style={{ margin: "1.1rem 0", padding: "1.2rem 1.3rem" }}>
              <h3 className="sec" style={{ margin: "0 0 .3rem" }}>
                Waiting for a capability nobody offers</h3>
              <p className="cov-hint" style={{ margin: "0 0 .6rem" }}>
                This is a wall, not a queue. No connected engine advertises
                {" "}{blocked.length === 1 ? "this capability" : "these capabilities"},
                so the work will not move however long it waits — an engine that
                names no model for a capability correctly declines to offer it.
              </p>
              {blocked.map((b) => (
                <div key={b.capability} style={{ fontSize: 13 }}>
                  <code>{b.capability}</code> — {fmt(b.pending)} pending
                </div>
              ))}
              {engines.length === 0
                ? <p className="cov-hint" style={{ margin: ".6rem 0 0" }}>
                    No engine has asked for work in the last minute.
                  </p>
                : <p className="cov-hint" style={{ margin: ".6rem 0 0" }}>
                    Connected: {engines.map((e) => e.engine).join(", ")}.
                  </p>}
            </div>
          )}
          {!work ? <div className="skeleton"><i /><i /><i /><i /></div>
           : stages.length === 0 ? (
            <div className="card empty" style={{ padding: "1.6rem" }}>
              <b>Nothing pending.</b>
              <p>All {idle} steps are idle. Everything catalogued has had every
                 step it was asked for.</p>
            </div>
          ) : (
            <>
              <div className="card scroll">
                <table>
                  <thead><tr><th>Step</th><th>Runs</th><th className="num">Pending</th></tr></thead>
                  <tbody>
                    {stages.map((s) => (
                      <tr key={s.name}>
                        <td>
                          <b>{PLAIN[s.name] ?? s.name}</b><br />
                          <code>{s.name}</code>
                          {s.capability && <code> · {s.capability}</code>}
                        </td>
                        <td style={{ color: "var(--faint)", fontSize: 12 }}>
                          {KIND_NOTE[s.kind] ?? s.kind}
                        </td>
                        <td className="num">{fmt(s.pending)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p className="listnote" style={{ marginTop: ".7rem" }}>
                {idle} other step{idle === 1 ? "" : "s"} idle. The grey word under
                each name is what it is called in the logs.
              </p>
            </>
          )}

          {/* "Nothing pending" and "units waiting out a backoff" can both be
              true, and the second explains the first, so this sits outside the
              pending/idle branch. */}
          {work && work.held_count > 0 && (
            <div className="card" style={{ marginTop: "1.1rem", padding: "1.2rem 1.3rem" }}>
              <h3 className="sec" style={{ margin: "0 0 .3rem" }}>
                Held after failing</h3>
              <p className="cov-hint" style={{ margin: "0 0 1rem" }}>
                {work.held_count} unit{work.held_count === 1 ? "" : "s"} failed and
                are spaced out before the next attempt — doubling each time, up to
                an hour. Nothing gives up. Release them now only if you have
                changed something the machine cannot see: credentials, a cookie
                file, free disk, a source that came back.
              </p>
              <div className="card scroll" style={{ border: 0, padding: 0 }}>
                <table>
                  <thead><tr>
                    <th>Step</th><th className="num">Work</th>
                    <th className="num">Attempts</th><th>Next try</th>
                  </tr></thead>
                  <tbody>
                    {work.held.slice(0, 12).map((h) => (
                      <tr key={`${h.stage}:${h.content_id}`}>
                        <td><code>{h.stage}</code></td>
                        <td className="num">{h.content_id ?? "corpus"}</td>
                        <td className="num">{h.attempts}</td>
                        <td>{h.retry_at} UTC</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              {work.held_count > 12 && (
                <p className="listnote">…and {work.held_count - 12} more.</p>)}
              <button className="btn" style={{ marginTop: ".9rem" }}
                      disabled={busy}
                      onClick={async () => {
                        setBusy(true);
                        try { await api.retryHeld(ws); load(); }
                        finally { setBusy(false); }
                      }}>
                Try all now</button>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
