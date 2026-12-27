import { useCallback, useEffect, useRef, useState } from "react";
import * as api from "../lib/api";
import type { Calibration, Manifest, Work } from "../lib/api";
import { Link } from "../lib/nav";

/* Coverage: is this workspace actually finished? It answers "what is
   missing", which no queue can: an empty queue looks the same whether nothing
   was asked for or everything is done.

   Three gaps, failing independently and fixed by different acts:

     derived     the pipeline has not looked at this content yet   -> request work
     attributed  speech exists but carries no name                 -> review voices
     trusted     names exist but nobody measured whether they are right -> calibrate

   Every "do this next" LINKS to where the doing happens, carrying its scope
   (a count opens the listing filtered to exactly those works). */

const fmt = (n: number) => n.toLocaleString("en-US");
const pct = (a: number, b: number) => (b ? Math.round((a / b) * 100) : 0);

function Meter({ done, total, label, hint, tone = "ok" }: {
  done: number; total: number; label: string; hint: string; tone?: "ok" | "warn";
}) {
  const p = pct(done, total);
  return (
    <div className="cov">
      <div className="cov-head">
        <span className="cov-label">{label}</span>
        <span className="cov-num">{p}%</span>
      </div>
      <span className={`bar${tone === "warn" ? " warn" : ""}`} style={{ display: "block", height: 8 }}>
        <span style={{ width: `${p}%` }} />
      </span>
      <p className="cov-hint">
        <b>{fmt(done)}</b> of {fmt(total)} — {hint}
      </p>
    </div>
  );
}

export function Coverage({ ws }: { ws: string }) {
  /* Maintenance is behind a confirmation: `redo` queues real work over the
     WHOLE corpus. */
  const [confirming, setConfirming] = useState<string | null>(null);
  const [maintBusy, setMaintBusy] = useState(false);
  const [maintSaid, setMaintSaid] = useState<string | null>(null);
  const [maintBad, setMaintBad] = useState(false);
  const [manifest, setManifest] = useState<Manifest | null>(null);
  const [work, setWork] = useState<Work | null>(null);
  const [cal, setCal] = useState<Calibration | null>(null);
  const [calBusy, setCalBusy] = useState(false);
  const [calErr, setCalErr] = useState<string | null>(null);
  /* which naming gets measured; switching clears the numbers so a voice
     result is never read as a face one. */
  const [calMod, setCalMod] = useState<"voice" | "face">("voice");
  const [redoLimit, setRedoLimit] = useState("");

  const load = useCallback(() => {
    api.manifest(ws).then(setManifest).catch(() => setManifest(null));
    api.work(ws).then(setWork).catch(() => setWork(null));
    /* No content listing: coverage is about the WHOLE corpus, and the
       manifest carries the real per-derivation counts. */
  }, [ws]);
  useEffect(load, [load]);

  const st = manifest?.stats;
  const cov = manifest?.coverage ?? {};
  const total = st?.content_count ?? 0;
  /* Named by what the evidence IS, so a missing key reads as "nothing has
     produced this yet" rather than as zero coverage. */
  const of = (kind: string) => cov[kind]?.content ?? 0;
  const transcribed = of("diarized_turn");
  const looked = of("keyframe");
  const read = of("ocr");
  const faces = of("face_track");
  const pending = (work?.stages ?? []).reduce((n, s) => n + s.pending, 0);

  /* Which measurement is in flight. Clearing on toggle does NOT guard a
     promise already running, so a result is dropped unless its ticket is
     still the current one. */
  const calRun = useRef(0);

  async function runCalibrate() {
    const asked = calMod;
    const ticket = ++calRun.current;
    setCalBusy(true); setCalErr(null);
    try {
      const got = await api.calibrate(ws, asked);
      if (calRun.current !== ticket) return;   // superseded; not ours to show
      setCal(got);
    } catch (e) {
      if (calRun.current !== ticket) return;
      setCalErr(String((e as Error)?.message ?? e));
    } finally {
      if (calRun.current === ticket) setCalBusy(false);
    }
  }

  async function doRedo(stage: string) {
    setMaintBusy(true); setMaintSaid(null); setMaintBad(false);
    try {
      const r = await api.redo(ws, stage, capped);
      setMaintSaid(`Queued ${fmt(r.queued)} unit${r.queued === 1 ? "" : "s"} of ${stage}.`);
      api.work(ws).then(setWork).catch(() => { /* keep the last good */ });
    } catch (e) {
      setMaintBad(true); setMaintSaid(String((e as Error)?.message ?? e));
    } finally { setMaintBusy(false); setConfirming(null); setRedoLimit(""); }
  }

  async function doReindex() {
    setMaintBusy(true); setMaintSaid(null); setMaintBad(false);
    try { await api.reindex(ws); setMaintSaid("Rebuilding the search index in the background."); }
    catch (e) { setMaintBad(true); setMaintSaid(String((e as Error)?.message ?? e)); }
    finally { setMaintBusy(false); setConfirming(null); }
  }

  /* A positive integer or nothing: the server slices `units[:limit]`, so a
     negative cap would queue almost the whole archive. */
  const capped = (() => {
    const n = Math.floor(Number(redoLimit));
    return Number.isFinite(n) && n >= 1 ? n : undefined;
  })();

  const REDOABLE: [string, string][] = [
    ["attribute", "Re-attach names to speech using the current voiceprints"],
    ["cluster", "Re-group voices into people"],
    ["build_prints", "Re-learn each voice from the labels that exist now"],
  ];

  return (
    <div className="pane">
      {!st && (
        <div className="card kv" style={{ marginBottom: "1.4rem" }}>
          <div className="skeleton" style={{ width: "100%" }}><i /></div>
        </div>
      )}
      {st && (
        <div className="card kv" style={{ marginBottom: "1.4rem" }}>
          <div><Link to={{ screen: "content" }}>
            <span className="n">{fmt(st.content_count)}</span><span className="l">works</span>
          </Link></div>
          <div><span className="n">{fmt(st.segments)}</span><span className="l">turns</span></div>
          <div><Link to={{ screen: "review", modality: "voice" }}>
            <span className="n">{pct(st.spoken_named_hours, st.spoken_hours)}%</span>
            <span className="l">speech named</span>
          </Link></div>
          {/* Both modalities: a face label never moves speech attribution. */}
          {st.faces_named_pct !== null && (
            <div><Link to={{ screen: "review", modality: "face" }}>
              <span className="n">{pct(st.seen_named_hours, st.seen_hours)}%</span>
              <span className="l">faces named</span>
            </Link></div>
          )}
          <div><Link to={{ screen: "people" }}>
            <span className="n">{fmt(st.entities)}</span><span className="l">people</span>
          </Link></div>
          <div><Link to={{ screen: "processing" }}>
            <span className="n">{fmt(pending)}</span><span className="l">units pending</span>
          </Link></div>
        </div>
      )}

      <h2 className="sec">What is covered</h2>
      <div className="card" style={{ padding: "1.2rem 1.3rem", marginBottom: "1.4rem" }}>
        {!manifest ? <div className="skeleton"><i /><i /><i /><i /></div> : (
          <>
            <Meter label="Transcribed and split into turns" done={transcribed} total={total}
                   tone={transcribed < total ? "warn" : "ok"}
                   hint="works with speech turns stored" />
            <Meter label="Frames taken from video" done={looked} total={total}
                   tone={looked < total ? "warn" : "ok"}
                   hint="works the vision pass has looked at — the rest are not 'no faces', they are unlooked" />
            <Meter label="Faces found" done={faces} total={total}
                   tone={faces < total ? "warn" : "ok"}
                   hint="works with face tracks stored" />
            <Meter label="Screen text read" done={read} total={total}
                   tone={read < total ? "warn" : "ok"}
                   hint="works with OCR stored" />
            <p className="listnote" style={{ margin: ".9rem 0 0" }}>
              Every catalogued work in this workspace — {fmt(total)} of them —
              counted by the store, not by a page of the listing.
            </p>
          </>
        )}
      </div>

      {/* A SECOND block: the meters above count WORKS, these count what is
          inside them, and mixing the two units invites misreading. */}
      <h2 className="sec">How much of it carries a name</h2>
      <div className="card" style={{ padding: "1.2rem 1.3rem", marginBottom: "1.4rem" }}>
        {!st ? <div className="skeleton"><i /><i /></div> : (
          <>
            {/* BY TIME, the count demoted to the hint: a turn is a
                transcription boundary, so counting turns misweights them. */}
            <Meter label="Speech attributed to someone"
                   done={st.spoken_named_hours} total={st.spoken_hours}
                   tone={pct(st.spoken_named_hours, st.spoken_hours) < 60 ? "warn" : "ok"}
                   hint={`hours of speech with a settled speaker — ${fmt(st.attributed)} of ${fmt(st.segments)} turns, and the unnamed ones are mostly fragments a second long`} />
            {st.faces_named_pct !== null && (
              <Meter label="Faces given a name"
                     done={st.seen_named_hours} total={st.seen_hours}
                     tone={pct(st.seen_named_hours, st.seen_hours) < 60 ? "warn" : "ok"}
                     hint={`hours of screen time with a settled name — ${fmt(st.tracks_named)} of ${fmt(st.tracks)} face tracks`} />
            )}
            <p className="listnote" style={{ margin: ".9rem 0 0" }}>
              Measured in hours, not in turns. A turn is wherever the transcript
              broke, so counting them equally lets a one-word fragment outvote a
              paragraph — which is the whole difference between the bars above
              and the counts beside them.
              {" "}Settled names only: a machine proposal still waiting for a
              verdict is the review queue's business and is counted by neither.
            </p>
          </>
        )}
      </div>

      <div className="grid2">
        <div>
          <h2 className="sec">Is the naming any good?</h2>
          <div className="card" style={{ padding: "1.2rem 1.3rem" }}>
            <div className="seg" role="group" aria-label="Which naming to measure"
                 style={{ marginBottom: ".9rem" }}>
              {(["voice", "face"] as const).map((m) => (
                <button key={m} aria-pressed={m === calMod} disabled={calBusy}
                        onClick={() => { calRun.current++; setCalMod(m);
                                         setCal(null); setCalErr(null);
                                         setCalBusy(false); }}>
                  {m === "voice" ? "Voices" : "Faces"}
                </button>
              ))}
            </div>
            {!cal && !calErr && (
              <>
                <p style={{ margin: "0 0 .9rem", color: "var(--muted)", fontSize: 13 }}>
                  A corpus can be fully attributed and still wrong.{" "}
                  {calMod === "voice"
                    ? <>This holds out whole works, rebuilds the voiceprints
                        without them, and measures how often the result is
                        right</>
                    : <>This holds out face clusters — not whole works, which
                        the server refuses as a broken split for faces — and
                        measures how often the result is right</>}
                  {" "}— the only number that says whether the labelling is
                  working.
                </p>
                <button className="btn" onClick={runCalibrate} disabled={calBusy}>
                  {calBusy ? "Measuring…" : "Measure it"}
                </button>
                <p className="cov-hint" style={{ marginTop: ".6rem" }}>
                  Takes a while — it is a real evaluation, not a lookup.
                </p>
              </>
            )}
            {calErr && (
              <>
                <p style={{ color: "var(--danger)", fontSize: 13 }}>{calErr}</p>
                <button className="btn ghost" onClick={runCalibrate}>Try again</button>
              </>
            )}
            {cal && (
              <>
                {/* The OPERATING POINT first (the configured min_assign), then
                    the grid a threshold decision is made from. */}
                <p style={{ margin: "0 0 .6rem", color: "var(--muted)", fontSize: 13 }}>
                  Naming {calMod === "voice" ? "voices" : "faces"} at{" "}
                  <b>{cal.threshold.toFixed(2)}</b>, the threshold this archive runs at:
                </p>
                <div className="kv" style={{ padding: 0, borderBottom: 0 }}>
                  <div><span className="n">{Math.round(cal.precision * 100)}%</span>
                       <span className="l">precision</span></div>
                  <div><span className="n">
                         {cal.false_accept === null ? "—" : `${(cal.false_accept * 100).toFixed(1)}%`}
                       </span>
                       <span className="l">false accept</span></div>
                  <div><span className="n">{Math.round(cal.coverage * 100)}%</span>
                       <span className="l">coverage</span></div>
                  <div><span className="n">{fmt(cal.tested)}</span>
                       <span className="l">tested</span></div>
                </div>
                <p className="cov-hint" style={{ marginTop: ".8rem" }}>
                  <b>False accept</b> is the one to watch on a guest-heavy archive:
                  it is how often someone never {calMod === "voice" ? "heard" : "seen"}
                  {" "}before gets given a name. Precision alone cannot see that.
                  {" "}Held out {fmt(cal.tested)} from {fmt(cal.entities)} people,
                  against {fmt(cal.impostor_observations)} nobody in the gallery
                  {" "}— the case precision is blind to.
                </p>
                <div style={{ overflowX: "auto", marginTop: ".9rem" }}>
                  <table style={{ fontSize: 12.5 }}>
                    <thead>
                      <tr><th>threshold</th><th>coverage</th><th>precision</th><th>false accept</th></tr>
                    </thead>
                    <tbody>
                      {cal.table.map((r) => (
                        <tr key={r.threshold}
                            style={r.threshold === cal.threshold ? { fontWeight: 700 } : undefined}>
                          <td>{r.threshold.toFixed(2)}{r.threshold === cal.threshold ? " ◂" : ""}</td>
                          <td>{Math.round(r.coverage * 100)}%</td>
                          <td>{(r.precision * 100).toFixed(1)}%</td>
                          <td>{r.false_accept === null ? "—" : `${(r.false_accept * 100).toFixed(1)}%`}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                <p className="cov-hint" style={{ marginTop: ".6rem" }}>
                  Each row is what naming at that threshold would give. Raising
                  it trades coverage for fewer strangers named; the marked row
                  is where this archive is set.
                </p>
                <button className="btn ghost" onClick={runCalibrate} disabled={calBusy}
                        style={{ marginTop: ".7rem" }}>
                  {calBusy ? "Measuring…" : "Measure again"}
                </button>
              </>
            )}
          </div>
        </div>

        <div>
          <h2 className="sec">What to do next</h2>
          <div className="card" style={{ padding: "1.2rem 1.3rem" }}>
            <ul className="todo">
              {faces < total && (
                <li>
                  {/* the FACE predicate, deliberately: the linked listing's
                      looked filter keys on it, so the counts agree. */}
                  <b>{fmt(total - faces)} of {fmt(total)} works have never been
                    looked at for faces.</b>
                  <span>The face pass has stored nothing for them — absent
                    rather than empty.</span>
                  <Link className="rowbtn" to={{ screen: "content", looked: false }}>
                    Open those works</Link>
                </li>
              )}
              {work?.human_queue_open && (
                <li>
                  <b>Voices are waiting to be named.</b>
                  <span>Every named cluster rebuilds the voiceprints, so the next
                    pass is smaller than this one.</span>
                  <Link className="rowbtn" to={{ screen: "review", modality: "voice" }}>
                    Open the queue</Link>
                </li>
              )}
              {pending > 0 && (
                <li>
                  <b>{fmt(pending)} units are pending.</b>
                  <span>Work is waiting for an engine to claim it.</span>
                  <Link className="rowbtn" to={{ screen: "processing" }}>See the scheduler</Link>
                </li>
              )}
              {!cal && (
                <li>
                  <b>Nobody has measured whether the names are right.</b>
                  <span>Attribution percentage counts names; it does not check
                    them. Use <i>Is the naming any good?</i> on the left — it is
                    the same measurement, and it belongs beside its result.</span>
                </li>
              )}
              {looked >= total && read >= total && !work?.human_queue_open
                && pending === 0 && cal && (
                <li><b>This workspace is covered.</b>
                    <span>Everything catalogued is derived, named and measured.</span></li>
              )}
            </ul>
          </div>
        </div>
      </div>
      <h2 className="sec" style={{ marginTop: "1.6rem" }}>Apply changed rules</h2>
      <div className="card" style={{ padding: "1.2rem 1.3rem" }}>
        <p className="cov-hint" style={{ margin: "0 0 1rem" }}>
          These re-run a step over everything, ignoring whether it looks
          up-to-date. That is the point — a threshold or a new label changes what
          the step <i>would</i> produce, and nothing marks the old output stale.
          <b> They queue real work.</b>
        </p>
        <ul className="todo">
          {REDOABLE.map(([stage, what]) => (
            <li key={stage} style={{ listStyle: "none" }}>
              <b>{what}</b>
              <span><code>{stage}</code></span>
              {confirming === stage ? (
                <div className="acts" style={{ marginTop: ".4rem", flexWrap: "wrap" }}>
                  <button className="btn danger" disabled={maintBusy}
                          onClick={() => doRedo(stage)}>
                    {maintBusy ? "Queueing…"
                      : capped
                        ? `Yes, re-run ${stage} over ${capped}`
                        : `Yes, re-run ${stage} over everything`}
                  </button>
                  <label style={{ display: "inline-flex", gap: ".4rem", alignItems: "center",
                                  fontSize: 12.5, color: "var(--muted)" }}>
                    at most
                    <input className="search" style={{ width: "5.5rem" }} value={redoLimit}
                           type="number" min={1} step={1} placeholder="all"
                           aria-label="Cap the re-run"
                           onChange={(e) => setRedoLimit(e.target.value)} />
                  </label>
                  <button className="btn ghost" disabled={maintBusy}
                          onClick={() => { setConfirming(null); setRedoLimit(""); }}>
                    Cancel</button>
                </div>
              ) : (
                <button className="rowbtn" onClick={() => setConfirming(stage)}>
                  Re-run…
                </button>
              )}
            </li>
          ))}
          <li style={{ listStyle: "none" }}>
            <b>Rebuild the search index</b>
            <span>Drops documents whose content is gone, and republishes the rest.</span>
            {confirming === "reindex" ? (
              <div className="acts" style={{ marginTop: ".4rem" }}>
                <button className="btn" disabled={maintBusy} onClick={doReindex}>
                  {maintBusy ? "Starting…" : "Yes, rebuild it"}</button>
                <button className="btn ghost" disabled={maintBusy}
                        onClick={() => setConfirming(null)}>Cancel</button>
              </div>
            ) : (
              <button className="rowbtn" onClick={() => setConfirming("reindex")}>Rebuild…</button>
            )}
          </li>
        </ul>
        {maintSaid && (
          <p className={maintBad ? "cond-error" : "hint"} style={{ marginTop: ".9rem" }}>
            {maintSaid}
            {!maintBad && (
              <> Watch it on{" "}
                <Link className="linkish" to={{ screen: "processing" }}>Processing</Link>.</>
            )}
          </p>
        )}
      </div>
    </div>
  );
}
