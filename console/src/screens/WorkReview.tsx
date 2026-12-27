import { useCallback, useEffect, useState } from "react";
import * as api from "../lib/api";
import type { WorkReview as WorkReviewData, WorkCluster } from "../lib/api";
import { Link } from "../lib/nav";

/* Reviewing one content, from the bottom: answers "is this episode finished",
   which the corpus queue (ranked by reach) cannot; a guest's cluster sorts last
   there by construction.

   The verdict is TWO acts: "this is them, in this episode" is what one listen
   justifies; "in every episode this cluster reaches" is a much larger claim.
   The buttons are separate and the blast radius is printed next to them. */

const fmt = (n: number) => n.toLocaleString("en-US");
const clock = (s: number) => {
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60);
  return `${h ? h + ":" : ""}${String(m).padStart(h ? 2 : 1, "0")}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
};
const mins = (s: number) => `${Math.round(s / 60)}m`;
const pct = (a: number, b: number) => (b ? Math.round((a / b) * 100) : 0);

export function WorkReview({ ws, externalId, modality, onModality, onBack }: {
  ws: string;
  externalId: string;
  modality: string;
  onModality: (m: string) => void;
  onBack: () => void;
}) {
  const [data, setData] = useState<WorkReviewData | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState<number | null>(null);
  /* cluster -> the ledger row a verdict on THIS screen wrote. Undo is by that
     row, so it never removes a name someone else gave. */
  const [mine, setMine] = useState<Record<number, number>>({});

  const load = useCallback(() => {
    setData(null); setError(null);
    api.reviewWork(ws, externalId, modality)
      .then(setData)
      .catch((e) => setError(e instanceof Error ? e.message : String(e)));
  }, [ws, externalId, modality]);
  useEffect(load, [load]);

  /* Reload after either scope: the coverage figure at the top is what the
     operator works against, and a page that did not move would read as a
     no-op. */
  const settle = useCallback(async (c: WorkCluster, name: string,
                                    scope: "here" | "everywhere") => {
    setBusy(c.cluster_id);
    try {
      const r = await api.label(ws, c.cluster_id, name, modality, true,
                                scope === "here" ? data?.content_id : undefined,
                                data?.generation ?? null);
      setMine((m) => ({ ...m, [c.cluster_id]: r.run_id }));
      load();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally { setBusy(null); }
  }, [ws, modality, data, load]);

  const undo = useCallback(async (c: WorkCluster) => {
    const run = mine[c.cluster_id];
    if (run === undefined) return;
    setBusy(c.cluster_id);
    try {
      await api.undoVerdict(ws, run);
      setMine((m) => { const n = { ...m }; delete n[c.cluster_id]; return n; });
      load();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally { setBusy(null); }
  }, [ws, mine, load]);

  const modes = (
    <div className="seg" role="group" aria-label="Which modality to review">
      {["voice", "face"].map((m) => (
        <button key={m} className={m === modality ? "on" : ""}
                onClick={() => onModality(m)}>
          {m === "voice" ? "Voices" : "Faces"}
        </button>
      ))}
    </div>
  );

  if (error) return (
    <div className="pane"><div className="rv">
      <button className="back" onClick={onBack}>← Back</button>
      <div className="card empty">
        <b>Could not load this work</b><p>{error}</p>
        <button className="btn ghost" onClick={load}>Try again</button>
      </div>
    </div></div>
  );
  if (!data) return (
    <div className="pane"><div className="rv">
      <div className="skeleton"><i /><i /><i /></div>
    </div></div>
  );

  const done = pct(data.named_s, data.spoken_s);
  return (
    <div className="pane"><div className="rv">
      <button className="back" onClick={onBack}>← All works</button>
      <div className="rv-head">
        {modes}
        <span className="cycle">{done}% named</span>
      </div>
      <p className="ask">{data.title ?? externalId}</p>
      <p className="asknote">
        <Link className="linkish" to={{ screen: "content", work: externalId }}>
          {externalId}
        </Link>
        {" · "}{mins(data.named_s)} of {mins(data.spoken_s)} of{" "}
        {modality === "voice" ? "speech" : "screen time"} carries a name
      </p>

      <span className={`bar${done < 60 ? " warn" : ""}`}
            style={{ display: "block", height: 8, marginBottom: "1.2rem" }}>
        <span style={{ width: `${done}%` }} />
      </span>

      {!data.clusters.length ? (
        <div className="card empty">
          <b>Nothing clustered here yet.</b>
          <p>This work has no {modality === "voice" ? "voices" : "faces"} to
             review — the pass that finds them has not run, or found none.</p>
        </div>
      ) : data.clusters.map((c) => {
        const here = pct(c.named_here, c.secs_here);
        const guess = c.named_mostly;
        return (
          <div className={`card wrv${c.settled ? " settled" : ""}`}
               key={c.cluster_id}>
            <div className="wrv-head">
              <b>{Math.round(c.share_here * 100)}% of this work</b>
              <span className="len">{mins(c.secs_here)} · {fmt(c.turns_here)} turns</span>
              {c.settled && <span className="tag">settled</span>}
            </div>

            <p className="cost">
              {/* `top_share` is a share of the NAMED part, so it reads 100%
                  off one named turn: show the basis, not just the share. */}
              {c.mixed
                ? <><b>May be more than one person.</b> {here}% of it is named
                    and the commonest name — {guess} — covers only{" "}
                    {Math.round(c.top_share * 100)}% of that.</>
                : guess
                ? <>{here}% of it is named, {Math.round(c.top_of_cluster * 100)}% of
                    the whole thing as <b>{guess}</b>.</>
                : here
                  ? <>Only {c.named_here < 60 ? `${Math.round(c.named_here)}s` : mins(c.named_here)} of
                      it carries a name — too little to guess from.</>
                  : <>Nothing here carries a name yet.</>}
              {" "}This voice also appears in <b>{fmt(c.corpus_works)}</b>{" "}
              {c.corpus_works === 1 ? "work" : "works"} ({mins(c.corpus_secs)} in all).
            </p>

            <div className="clips">
              {c.samples.map((s) => (
                <div className="clip said" key={`${s.external_id}-${s.start_pos}`}>
                  <a className="play" href={s.url} target="_blank" rel="noreferrer"
                     title="Play this bit ↗"
                     style={{ display: "inline-flex", alignItems: "center",
                              justifyContent: "center", textDecoration: "none" }}>
                    <span aria-hidden="true">▶</span>
                  </a>
                  <a className="at" href={s.url} target="_blank" rel="noreferrer"
                     style={{ textDecoration: "none" }}>{clock(s.start_pos)}</a>
                  <span className="len">{Math.round(s.duration)}s</span>
                  {s.words
                    ? <q className="words">{s.words}</q>
                    : <span className="words none">no transcript over this turn</span>}
                </div>
              ))}
            </div>

            <div className="acts">
              <button className="btn" disabled={busy === c.cluster_id}
                      onClick={() => {
                        /* Confirm only when there IS a guess; otherwise ask
                           openly, rather than put a name in the operator's
                           mouth. */
                        const who = guess && window.confirm(`Name this ${guess}?`)
                          ? guess
                          : window.prompt("Who is this?", "")?.trim();
                        if (who) settle(c, who, "here");
                      }}>
                Name in this work
              </button>
              <button className="btn ghost" disabled={busy === c.cluster_id}
                      onClick={() => {
                        const who = window.prompt(
                          `Name this voice across all ${c.corpus_works} works?`,
                          guess ?? "")?.trim();  /* guess is null without a basis */
                        if (who) settle(c, who, "everywhere");
                      }}>
                …and in {fmt(c.corpus_works - 1)} other{c.corpus_works === 2 ? "" : "s"}
              </button>
              {/* only a verdict given HERE; anything older is undone from
                  the ledger on the review screen */}
              {mine[c.cluster_id] !== undefined && (
                <button className="undo" disabled={busy === c.cluster_id}
                        onClick={() => undo(c)}>
                  Undo my verdict
                </button>
              )}
            </div>
          </div>
        );
      })}
    </div></div>
  );
}
