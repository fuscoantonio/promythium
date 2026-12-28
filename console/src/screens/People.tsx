import Picture from "../components/Picture";
import { useCallback, useEffect, useState } from "react";
import * as api from "../lib/api";
import type { Person, PersonDetail, PersonReport } from "../lib/api";
import { FaceAudit } from "../components/FaceAudit";
import { Link } from "../lib/nav";

/* People. A gallery member is a voiceprint attribution matches against; a
   person outside it exists in the data and nothing is ever attributed to them. */

const fmt = (n: number) => n.toLocaleString("en-US");
const hrs = (n?: number) => (n === undefined ? "—" : `${n.toFixed(n < 10 ? 1 : 0)}h`);

export function People({ ws, person, onOpen }: {
  ws: string;
  person: string | null;
  onOpen: (name: string | null) => void;
}) {
  const [rows, setRows] = useState<Person[] | null>(null);
  const [q, setQ] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [who2, setWho2] = useState<PersonDetail | null>(null);
  const [rep, setRep] = useState<PersonReport | null>(null);
  const [floorBusy, setFloorBusy] = useState(false);
  const [sigBusy, setSigBusy] = useState(false);
  const [sigErr, setSigErr] = useState<string | null>(null);
  const [galBusy, setGalBusy] = useState(false);
  const [galErr, setGalErr] = useState<string | null>(null);
  /* The stored choice, admin-side: `in_gallery` says what attribution does,
     this says what a human asked for, and it does not ride the open read surface. */
  const [states, setStates] = useState<Record<string, string>>({});

  const load = useCallback(() => {
    setError(null);
    api.people(ws).then(setRows)
      .catch((e) => setError(String((e as Error)?.message ?? e)));
    api.galleryStates(ws).then((g) => setStates(g.states))
      .catch(() => setStates({}));
  }, [ws]);
  useEffect(load, [load]);

  useEffect(() => {
    if (!person) { setWho2(null); setSigErr(null); return; }
    setWho2(null); setSigErr(null); setSigBusy(true);
    api.personReport(ws, person).then(setRep).catch(() => setRep(null));
    api.person(ws, person).then(setWho2)
      .catch((e) => setSigErr(String((e as Error)?.message ?? e)))
      .finally(() => setSigBusy(false));
  }, [ws, person]);

  async function gallery(name: string, state: "in" | "out" | "auto") {
    setGalBusy(true); setGalErr(null);
    try { await api.setGallery(ws, name, state); load(); }
    catch (e) { setGalErr(String((e as Error)?.message ?? e)); }
    finally { setGalBusy(false); }
  }

  if (person) {
    const who = rows?.find((r) => r.name === person);
    return (
      <div className="pane"><div className="rv">
        <button className="back" onClick={() => onOpen(null)}>← All people</button>
        <p className="ask">{person}</p>
        <p className="asknote">
          {rep ? (rep.gallery.state === "in"
              ? `In the gallery${rep.gallery.how === "override" ? " — forced in by you" : ""} — speech is attributed against this voice`
              : `Not in the gallery — ${rep.gallery.how === "override"
                  ? "forced out by you"
                  : rep.gallery.failing.join(", ") || "the rule refuses it"}. Nothing is attributed to this person.`)
            : (who?.in_gallery
              ? "In the gallery — speech is attributed against this voice"
              : "Not in the gallery — nothing is attributed to this person")}
        </p>

        {rep && rep.labels_since_pass > 0 && (
          <div className="card" style={{ padding: ".8rem 1.1rem", marginBottom: "1.1rem",
                                         borderColor: "var(--warn)" }}>
            <b>{fmt(rep.labels_since_pass)} cluster{rep.labels_since_pass === 1 ? "" : "s"} named
              since the last pass{rep.last_pass_at ? ` (${rep.last_pass_at.slice(0, 16)})` : ""}.</b>
            <p className="cov-hint" style={{ margin: ".3rem 0 0" }}>
              Until a pass runs, that work is not in this person's print and the
              queue cannot propose them. <Link className="linkish" to={{ screen: "processing" }}>
              Apply my labels</Link> to learn it now.
            </p>
          </div>
        )}

        {rep && (
          <div className="card" style={{ padding: "1rem 1.2rem", marginBottom: "1.1rem" }}>
            <h3 className="sec" style={{ margin: "0 0 .55rem" }}>Prints, by era</h3>
            <p className="cov-hint" style={{ margin: "0 0 .8rem" }}>
              A print is learned per 3-year era, because microphones and voices
              drift. <b>pending</b> means enough evidence and no pass yet;
              <b> below floor</b> means under the minimum evidence, which exists
              because thin prints match broadly (#617).
            </p>
            {rep.eras.length === 0 ? (
              <p style={{ color: "var(--muted)", fontSize: 13 }}>Nothing named for this person yet.</p>
            ) : (
              <div className="eras">
                {rep.eras.map((e) => (
                  <div key={e.era} className={`era ${e.state}`}>
                    <div className="yr">{e.era}</div>
                    <div className="st">{{ printed: "Print exists", pending: "Pending a pass",
                                            below_floor: "Below floor", forced: "Forced",
                                            none: "No evidence" }[e.state]}</div>
                    <div className="ev">{(e.labelled_s / 60).toFixed(0)} min named</div>
                  </div>
                ))}
              </div>
            )}
            {rep.eras.some((e) => e.state === "below_floor" || e.state === "forced") && (
              <div className="acts" style={{ marginTop: ".8rem" }}>
                <button className="btn ghost" disabled={floorBusy}
                        onClick={async () => {
                          setFloorBusy(true);
                          try { await api.setPrintFloor(ws, person, !rep.print_floor_forced);
                                setRep(await api.personReport(ws, person)); }
                          finally { setFloorBusy(false); }
                        }}>
                  {rep.print_floor_forced ? "Stop forcing prints under the floor" : "Force a print under the floor"}
                </button>
                <span className="cov-hint">
                  An exception for this person only — the floor still governs everyone
                  else. Recorded on their row; takes effect on the next pass.
                </span>
              </div>
            )}
          </div>
        )}

        <div className="card" style={{ padding: "1rem 1.2rem", marginBottom: "1.1rem" }}>
          <h3 className="sec" style={{ margin: "0 0 .55rem" }}>Attribution</h3>
          <p className="cov-hint" style={{ margin: "0 0 .8rem" }}>
            A voice <b>in</b> the gallery is a print speech is matched against.
            Out of it, this person still exists and nothing is attributed to
            them. <b>Auto</b> lets how much they appear decide.
          </p>
          <div className="seg" role="group" aria-label="Gallery membership">
            {(["in", "auto", "out"] as const).map((st) => (
              <button key={st} disabled={galBusy}
                      aria-pressed={(states[person] ?? "auto") === st}
                      onClick={() => gallery(person, st)}>{st}</button>
            ))}
          </div>
          {galErr && <p className="cond-error" style={{ marginTop: ".5rem" }}>{galErr}</p>}
        </div>

        {who && (
          <div className="card kv" style={{ marginBottom: "1.1rem" }}>
            <div><span className="n">{hrs(who.hours)}</span><span className="l">heard</span></div>
            <div><span className="n">{fmt(who.content_count)}</span><span className="l">works heard in</span></div>
            <div><span className="n">{hrs(who.seen_hours)}</span><span className="l">seen</span></div>
            <div><span className="n">{fmt(who.seen_content_count ?? 0)}</span><span className="l">works seen in</span></div>
          </div>
        )}

        <div className="card" style={{ padding: "1.2rem 1.3rem" }}>
          <h3 className="sec" style={{ margin: "0 0 .3rem" }}>This face</h3>
          <p className="cov-hint" style={{ margin: "0 0 1rem" }}>
            Crops from the face cluster carrying this name. If they are not the
            same person, the cluster is named wrong — settle it in{" "}
            <Link className="linkish" to={{ screen: "review", modality: "face" }}>
              Review</Link>.
          </p>
          {sigBusy && <div className="skeleton"><i /><i /><i /></div>}
          {sigErr && <p className="cond-error">{sigErr}</p>}
          {who2 && (who2.faces.length ? (
            <>
            <div className="facestrip">
              {who2.faces.map((src) => (
                <Picture key={src} src={src} alt={`${person}, detected face`} width={104} height={104} />
              ))}
            </div>
            <FaceAudit ws={ws} person={person} />
            </>
          ) : (
            <p style={{ color: "var(--muted)", fontSize: 13 }}>
              No face cluster carries this name. They may be heard and never
              seen, or the faces are still unnamed.
            </p>
          ))}
        </div>

        {who2 && who2.alongside.length > 0 && (
          <div className="card" style={{ padding: "1.2rem 1.3rem", marginTop: "1.1rem" }}>
            <h3 className="sec" style={{ margin: "0 0 .3rem" }}>Heard alongside</h3>
            <p className="cov-hint" style={{ margin: "0 0 1rem" }}>
              Who else speaks in the same works. A name that appears beside
              nobody it should is usually a mis-attributed cluster.
            </p>
            <ol className="alongside">
              {who2.alongside.slice(0, 8).map((a) => (
                <li key={a.name}>
                  <button className="linkish" onClick={() => onOpen(a.name)}>
                    {a.name}</button>
                  <span className="cnt">{fmt(a.content_count)} works</span>
                </li>
              ))}
            </ol>
          </div>
        )}
      </div></div>
    );
  }

  const shown = (rows ?? []).filter((r) =>
    !q.trim() || r.name.toLowerCase().includes(q.trim().toLowerCase()));
  const inGallery = (rows ?? []).filter((r) => r.in_gallery).length;

  return (
    <div className="pane">
      {!rows && !error && (
        <>
          <div className="card kv" style={{ marginBottom: "1.2rem" }}>
            <div className="skeleton" style={{ width: "100%" }}><i /></div>
          </div>
          <div className="skeleton"><i /><i /><i /><i /><i /><i /></div>
        </>
      )}
      {rows && (
        <div className="card kv" style={{ marginBottom: "1.2rem" }}>
          <div><span className="n">{fmt(rows.length)}</span><span className="l">people known</span></div>
          <div><span className="n">{fmt(inGallery)}</span><span className="l">in the gallery</span></div>
          <div><span className="n">{fmt(rows.length - inGallery)}</span><span className="l">not attributed against</span></div>
        </div>
      )}

      <div className="rv-head" style={{ marginBottom: ".8rem" }}>
        <input className="search" placeholder="Find a person" value={q}
               spellCheck={false} onChange={(e) => setQ(e.target.value)} />
        <span className="cycle">{fmt(shown.length)} shown</span>
      </div>

      {error && <div className="card empty"><b>Could not load people</b><p>{error}</p>
        <button className="btn ghost" onClick={load}>Try again</button></div>}

      {rows && !error && (
        <>
          <div className="card scroll">
            <table>
              <thead><tr>
                <th>Name</th><th></th>
                <th className="num">Heard</th><th className="num">Works</th>
                <th className="num">Seen</th><th></th>
              </tr></thead>
              <tbody>
                {shown.map((r) => (
                  <tr key={r.name} className="pick" onClick={() => onOpen(r.name)}>
                    <td className="ttl">{r.name}</td>
                    <td>{r.in_gallery
                      ? <span className="pill done">gallery</span>
                      : <span className="pill wait">not attributed</span>}</td>
                    <td className="num">{hrs(r.hours)}</td>
                    <td className="num">{fmt(r.content_count)}</td>
                    <td className="num">{hrs(r.seen_hours)}</td>
                    <td><button className="rowbtn"
                          onClick={(e) => { e.stopPropagation(); onOpen(r.name); }}>
                          Open</button></td>
                  </tr>
                ))}
                {!shown.length && <tr><td colSpan={6} className="none">Nobody matches.</td></tr>}
              </tbody>
            </table>
          </div>
          <p className="listnote" style={{ marginTop: ".7rem" }}>
            <b>In the gallery</b> means this voice is a print attribution matches
            against. A person outside it exists in the data, but nothing is ever
            attributed to them — which is why the two numbers above differ.
          </p>
        </>
      )}
    </div>
  );
}
