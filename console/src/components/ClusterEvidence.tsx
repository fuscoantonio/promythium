import type { Coherence, GroupRef, Neighbourhood, Reach } from "../lib/api";
import { Ref } from "../lib/inspector";

/* Cluster coherence, neighbourhood and reach, measured over group centroids
   (one diarizer label in one content, the unit linkage decides over). Each
   view carries its control: the floor linkage guarantees, the same-sitting
   ceiling, and the whole archive as the field. */

const n3 = (x: number | null | undefined) => (x === null || x === undefined ? "—" : x.toFixed(3));
const mins = (s: number) => (s >= 90 ? `${Math.round(s / 60)}m` : `${Math.round(s)}s`);

/* A similarity is shown against the two bars attribution actually uses. */
function Sim({ v, tone }: { v: number | null; tone?: "own" | "stranger" }) {
  if (v === null) return <span className="faint">—</span>;
  return (
    <span className="cv-sim">
      <span className="n">{v.toFixed(3)}</span>
      <span className="bar"><i className={tone ?? ""} style={{ width: `${Math.max(0, Math.min(1, v)) * 100}%` }} /></span>
    </span>
  );
}

function Group({ g, showSim }: { g: GroupRef; showSim?: boolean }) {
  return (
    <>
      <span className="cv-when">{g.date ?? "—"}</span>{" "}
      <span className="cv-title">{g.title ?? g.external_id ?? `content ${g.content_id}`}</span>{" "}
      <span className="cv-lab">{g.local_label} · {g.n_vectors} vec · {mins(g.secs)}</span>
      {g.named && <> · <Ref to={{ kind: "person", name: g.named }}>{g.named}</Ref></>}
      {showSim && <> · <Sim v={g.sim} tone={g.own ? "own" : (g.sim ?? 0) >= 0.55 ? "stranger" : undefined} /></>}
    </>
  );
}

export function ClusterEvidence({ coherence, neighbourhood, reach, modality, loaded }: {
  coherence: Coherence | null; neighbourhood: Neighbourhood | null; reach: Reach | null;
  modality: string;
  /** whether the cluster card has answered: a missing answer is not a fact
   *  about the archive. */
  loaded: boolean;
}) {
  if (!loaded) {
    return (
      <div className="card">
        <h3>Is it one person?</h3>
        <p className="faint" style={{ fontSize: 12.5, margin: 0 }}>Measuring…</p>
      </div>
    );
  }
  if (!coherence && !neighbourhood && !reach) {
    /* Reached only once the card has answered, so this describes the archive,
       not the network. */
    return (
      <div className="card">
        <h3>Is it one person?</h3>
        <p className="faint" style={{ fontSize: 12.5, margin: 0 }}>
          Nothing to measure for this cluster — no group centroids cover it. They are
          written by the clustering pass; the next one fills this in.
        </p>
      </div>
    );
  }
  const thing = modality === "face" ? "appearance" : "call";
  return (
    <>
      {coherence && (
        <div className={`card${coherence.crowded ? " warnish" : ""}`}>
          <h3>Is it one person?</h3>
          <dl className="facts">
            <dt>its own worst pair</dt>
            <dd><Sim v={coherence.internal_min} tone="own" />{" "}
              <span className="faint">of {coherence.groups} {coherence.groups === 1 ? thing : `${thing}s`}</span>
              {coherence.field.same && (
                <div className="cv-field">
                  a real cluster's pairs sit at <b>{coherence.field.same.p5.toFixed(3)}</b> (5th pct)
                  to <b>{coherence.field.same.p50.toFixed(3)}</b> (median), over{" "}
                  {coherence.field.same.pairs.toLocaleString("en-US")} pairs —{" "}
                  {coherence.weak
                    ? <b className="warnish">this is below almost all of them</b>
                    : <span>this one is ordinary</span>}
                </div>)}
            </dd>
            <dt>nearest stranger</dt>
            <dd><Sim v={coherence.nearest_stranger} tone={coherence.crowded ? "stranger" : undefined} />
              {coherence.field.different && (
                <div className="cv-field">
                  two unrelated voices normally score <b>{coherence.field.different.p50.toFixed(3)}</b>;
                  only <b>{(coherence.field.different.above_min_assign * 100).toFixed(1)}%</b> of pairs
                  reach 0.55{coherence.stranger_percentile !== null && <> — this one is past the{" "}
                    <b>{coherence.stranger_percentile}th</b> percentile</>}
                </div>)}
            </dd>
            <dt>same {thing} split in half</dt>
            <dd>{coherence.per_group.map((g) => (
              <span key={`${g.group.content_id}-${g.group.local_label}`} className="cv-chip">
                {g.group.date ?? "?"} <b>{n3(g.split_half)}</b>
              </span>
            ))}
              <span className="faint"> — the ceiling this audio allows</span>
            </dd>
          </dl>
          {coherence.crowded ? (
            <p className="cost warnish">
              <b>A stranger is closer to this than it is to itself.</b> The embedding cannot
              separate this voice from its neighbours, so the similarity here is not evidence
              either way — listen before naming it.
            </p>
          ) : (
            <p className="cost">
              Its own {thing}s are nearer to each other than anything else in the archive is
              to them. That is what makes this cluster a person rather than a channel.
            </p>
          )}
          <table className="cv-groups">
            <thead><tr><th>{thing}</th><th className="num">own rank</th><th>nearest anywhere</th></tr></thead>
            <tbody>
              {coherence.per_group.map((g) => (
                <tr key={`${g.group.content_id}-${g.group.local_label}`}>
                  <td><Group g={g.group} /></td>
                  <td className="num">{g.own_rank === null
                    ? <span className="faint">alone</span>
                    : <b className={g.own_rank === 1 ? "ok" : "warnish"}>#{g.own_rank}</b>}</td>
                  <td>{g.nearest.slice(0, 3).map((x) => (
                    <div key={`${x.content_id}-${x.local_label}`} className="cv-near">
                      <Sim v={x.sim} tone={x.own ? "own" : (x.sim ?? 0) >= 0.55 ? "stranger" : undefined} />{" "}
                      {x.own ? <b className="ok">its own {thing}</b> : <span className="faint">cluster {x.cluster_id}</span>}
                      {x.named && <> · <Ref to={{ kind: "person", name: x.named }}>{x.named}</Ref></>}
                    </div>
                  ))}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {neighbourhood && (
        <div className="card">
          <h3>What sits next to it</h3>
          <p className="cost">
            <b>{neighbourhood.groups_above_min_assign}</b> of{" "}
            {neighbourhood.groups.toLocaleString("en-US")} groups score at or above{" "}
            <span className="mono">{neighbourhood.bars.min_assign}</span> — the bar attribution
            assigns at — and <b>{neighbourhood.groups_above_confident}</b> above{" "}
            <span className="mono">{neighbourhood.bars.confident_above}</span>, where a name is trusted.
            {neighbourhood.field_share_above_min_assign !== undefined && (
              <> Across the archive only{" "}
                <b>{(neighbourhood.field_share_above_min_assign * 100).toFixed(1)}%</b> of any two
                groups clear that bar, against{" "}
                <b>{(neighbourhood.share_above_min_assign * 100).toFixed(1)}%</b> here.</>)}
          </p>
          <table className="cv-groups">
            <tbody>
              {neighbourhood.nearest.map((g) => (
                <tr key={`${g.content_id}-${g.local_label}`}>
                  <td><Sim v={g.sim} tone={(g.sim ?? 0) >= 0.55 ? "stranger" : undefined} /></td>
                  <td><Group g={g} /></td>
                  <td className="num"><Ref to={{ kind: "cluster", id: g.cluster_id, modality }}>
                    cluster {g.cluster_id}</Ref></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {reach && (
        <div className="card">
          <h3>What a print from this would claim</h3>
          {/* Both bars, always: claims between the two are still made, so the
              confident column alone understates the reach. */}
          <dl className="facts">
            <dt>at {reach.at_min_assign.bar} — assigns</dt>
            <dd><b>{reach.at_min_assign.clusters}</b> clusters · {reach.at_min_assign.hours.toFixed(1)} h</dd>
            <dt>at {reach.at_confident.bar} — trusted</dt>
            <dd><b>{reach.at_confident.clusters}</b> clusters · {reach.at_confident.hours.toFixed(1)} h</dd>
          </dl>
          <p className="cost">
            The first number is the one that matters: attribution claims a turn at{" "}
            <span className="mono">{reach.at_min_assign.bar}</span>, not at{" "}
            <span className="mono">{reach.at_confident.bar}</span>. <span className="faint">{reach.proxy}.</span>
          </p>
          {reach.top.length > 0 && (
            <table className="cv-groups">
              <tbody>
                {reach.top.slice(0, 6).map((t) => (
                  <tr key={t.cluster_id}>
                    <td><Sim v={t.sim} tone="stranger" /></td>
                    <td><Ref to={{ kind: "cluster", id: t.cluster_id, modality }}>cluster {t.cluster_id}</Ref>{" "}
                      <span className="faint">{mins(t.secs)}</span></td>
                    <td>{t.named ? <Ref to={{ kind: "person", name: t.named }}>{t.named}</Ref>
                                 : <span className="faint">nobody</span>}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      )}
    </>
  );
}
