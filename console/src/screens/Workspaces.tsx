import { Fragment, useCallback, useEffect, useState } from "react";
import * as api from "../lib/api";
import type { Workspace } from "../lib/api";
import { Link } from "../lib/nav";

/* Workspaces: the only screen not scoped to the workspace in the rail. The slug
   is immutable (it is the path segment in every URL and a directory name under
   frames/ and crops/); name and description edit. */

const SLUG = /^[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?$/;

export function Workspaces({ current, onPick, onChanged }: {
  current: string;
  onPick: (slug: string) => void;
  onChanged: () => void;
}) {
  const [rows, setRows] = useState<Workspace[] | null>(null);
  const [slug, setSlug] = useState("");
  const [name, setName] = useState("");
  const [desc, setDesc] = useState("");
  const [busy, setBusy] = useState(false);
  const [said, setSaid] = useState<string | null>(null);
  const [bad, setBad] = useState(false);
  const [made, setMade] = useState<Workspace | null>(null);

  const [editing, setEditing] = useState<string | null>(null);
  const [eName, setEName] = useState("");
  const [eDesc, setEDesc] = useState("");
  const [eBusy, setEBusy] = useState(false);
  const [eErr, setEErr] = useState<string | null>(null);

  const load = useCallback(() => {
    api.workspaces().then(setRows).catch(() => setRows(null));
  }, []);
  useEffect(load, [load]);

  /* Suggest a slug from the name until the operator edits the slug themselves. */
  const [touched, setTouched] = useState(false);
  useEffect(() => {
    if (touched) return;
    setSlug(name.toLowerCase().replace(/[^a-z0-9]+/g, "-")
                .replace(/^-+|-+$/g, "").slice(0, 64));
  }, [name, touched]);

  const slugOk = slug === "" || SLUG.test(slug);
  const taken = !!rows?.some((r) => r.slug === slug);

  async function create(e: React.FormEvent) {
    e.preventDefault();
    if (!slug || !name.trim() || !slugOk || taken) return;
    setBusy(true); setSaid(null); setBad(false); setMade(null);
    try {
      const w = await api.createWorkspace({ slug, name: name.trim(), description: desc.trim() || undefined });
      setMade(w);
      setSlug(""); setName(""); setDesc(""); setTouched(false);
      load(); onChanged();
    } catch (err) {
      setBad(true);
      setSaid(err instanceof Error ? err.message : String(err));
    } finally { setBusy(false); }
  }

  function startEdit(r: Workspace) {
    setEditing(r.slug); setEName(r.name); setEDesc(r.description ?? "");
    setEErr(null); setDeleting(false);
  }

  const [deleting, setDeleting] = useState(false);

  async function doDelete() {
    if (!editing) return;
    setEBusy(true); setEErr(null);
    try {
      await api.deleteWorkspace(editing);
      setEditing(null); setDeleting(false);
      load(); onChanged();
    } catch (err) {
      /* the server refuses a workspace that holds content; show its reason */
      setEErr(err instanceof Error ? err.message : String(err));
      setDeleting(false);
    } finally { setEBusy(false); }
  }

  async function saveEdit(e: React.FormEvent) {
    e.preventDefault();
    if (!editing || !eName.trim()) return;
    setEBusy(true); setEErr(null);
    try {
      /* description always sent, empty string included: `undefined` means
         "leave it", and clearing a description is an edit. */
      await api.editWorkspace(editing, {
        name: eName.trim(), description: eDesc.trim(),
      });
      setEditing(null);
      load(); onChanged();
    } catch (err) {
      setEErr(err instanceof Error ? err.message : String(err));
    } finally { setEBusy(false); }
  }

  return (
    <div className="pane">
      <div className="grid2">
        <div>
          <h2 className="sec">Every corpus on this deployment</h2>
          {!rows ? <div className="skeleton"><i /><i /><i /><i /></div> : (
            <div className="card scroll">
              <table>
                <thead><tr><th>Name</th><th>Slug</th><th></th></tr></thead>
                <tbody>
                  {rows.map((r) => (
                    <Fragment key={r.slug}>
                    <tr className={r.slug === current ? "" : "pick"}
                        onClick={() => r.slug !== current && onPick(r.slug)}>
                      <td className="ttl">
                        {r.name}
                        {r.slug === current && (
                          <span className="pill done" style={{ marginLeft: ".45rem" }}>current</span>)}
                        {r.description && (
                          <><br /><span style={{ color: "var(--faint)", fontSize: 12 }}>{r.description}</span></>)}
                      </td>
                      <td><code>{r.slug}</code></td>
                      <td style={{ whiteSpace: "nowrap" }}>
                        {r.slug !== current && (
                          <button className="rowbtn"
                                  onClick={(e) => { e.stopPropagation(); onPick(r.slug); }}>
                            Switch to</button>)}
                        <button className="rowbtn" style={{ marginLeft: ".4rem" }}
                                onClick={(e) => { e.stopPropagation();
                                  editing === r.slug ? setEditing(null) : startEdit(r); }}>
                          {editing === r.slug ? "Cancel" : "Edit…"}
                        </button>
                      </td>
                    </tr>
                    {editing === r.slug && (
                      <tr>
                        <td colSpan={3}>
                          <form className="form" onSubmit={saveEdit}
                                style={{ padding: ".4rem 0" }}>
                            <div className="field">
                              <label htmlFor="ename">Name</label>
                              <input id="ename" value={eName}
                                     onChange={(e) => setEName(e.target.value)} />
                            </div>
                            <div className="field">
                              <label htmlFor="edesc">Description</label>
                              <input id="edesc" value={eDesc} placeholder="optional"
                                     onChange={(e) => setEDesc(e.target.value)} />
                            </div>
                            <div className="acts">
                              <button className="btn" disabled={eBusy || !eName.trim()}>
                                {eBusy ? "Saving…" : "Save"}
                              </button>
                              {deleting ? (
                                <>
                                  <button type="button" className="btn danger" disabled={eBusy}
                                          onClick={doDelete}>
                                    {eBusy ? "Deleting…" : `Yes, delete ${r.slug}`}
                                  </button>
                                  <button type="button" className="btn ghost" disabled={eBusy}
                                          onClick={() => setDeleting(false)}>Keep it</button>
                                </>
                              ) : (
                                <button type="button" className="rowbtn" disabled={eBusy}
                                        onClick={() => setDeleting(true)}>Delete…</button>
                              )}
                              <span className="hint" style={{ margin: 0 }}>
                                The slug <code>{r.slug}</code> stays — it is the
                                path segment every URL and artifact directory is
                                built from. Delete works only while the
                                workspace is empty (#340).
                              </span>
                            </div>
                            {eErr && <p className="cond-error" style={{ margin: 0 }}>{eErr}</p>}
                          </form>
                        </td>
                      </tr>
                    )}
                    </Fragment>
                  ))}
                </tbody>
              </table>
            </div>
          )}
          <p className="listnote" style={{ marginTop: ".7rem" }}>
            Each workspace is a separate corpus with its own content, people and
            review queue. Nothing is shared between them.
          </p>
        </div>

        <div>
          <h2 className="sec">New workspace</h2>
          <div className="card">
            <form className="form" onSubmit={create}>
              <div className="field">
                <label htmlFor="wname">Name</label>
                <input id="wname" value={name} onChange={(e) => setName(e.target.value)}
                       placeholder="Film Noir Archive" />
                <span className="hint">What people see. This can be changed later.</span>
              </div>
              <div className="field">
                <label htmlFor="wslug">Slug</label>
                <input id="wslug" value={slug} spellCheck={false}
                       className={!slugOk || taken ? "invalid" : ""}
                       aria-invalid={!slugOk || taken}
                       onChange={(e) => { setTouched(true); setSlug(e.target.value); }} />
                {!slugOk && <p className="cond-error">lowercase letters, digits and hyphens only</p>}
                {slugOk && taken && <p className="cond-error">a workspace with this slug already exists</p>}
                <span className="hint">
                  <b>Permanent.</b> It is the path segment in every URL and the
                  directory name under <code>frames/</code> and <code>crops/</code>,
                  so it cannot be changed afterwards — only the name can.
                </span>
              </div>
              <div className="field">
                <label htmlFor="wdesc">Description</label>
                <input id="wdesc" value={desc} onChange={(e) => setDesc(e.target.value)}
                       placeholder="optional" />
              </div>
              <div>
                <button className="btn" disabled={busy || !slug || !name.trim() || !slugOk || taken}>
                  {busy ? "Creating…" : "Create workspace"}
                </button>
              </div>
              {made && (
                <p className="hint" style={{ margin: 0 }}>
                  Created {made.name}. It is empty —{" "}
                  <Link className="linkish"
                        to={{ ws: made.slug, screen: "content" }}>
                    add content to it</Link> next.
                </p>
              )}
              {said && bad && (
                <p className="cond-error" style={{ margin: 0 }}>{said}</p>
              )}
            </form>
          </div>
        </div>
      </div>
    </div>
  );
}
