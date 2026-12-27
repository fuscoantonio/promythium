import { useCallback, useEffect, useState } from "react";
import * as api from "./lib/api";
import type { Work, Workspace } from "./lib/api";
import { useRoute } from "./lib/route";
import type { Screen } from "./lib/route";
import { InspectorProvider } from "./lib/inspector";
import { Inspector } from "./components/Inspector";
import { NavProvider } from "./lib/nav";
import { Review } from "./screens/Review";
import { WorkReview } from "./screens/WorkReview";
import { Content } from "./screens/Content";
import { People } from "./screens/People";
import { WorkPage } from "./screens/WorkDetail";
import { Processing } from "./screens/Processing";
import { Compare } from "./screens/Compare";
import { Coverage } from "./screens/Coverage";
import { Workspaces } from "./screens/Workspaces";
import {
  IconReview, IconContent, IconPeople, IconProcessing, IconCoverage,
  IconWorkspaces,
} from "./lib/icons";

/* The console shell. Where you are lives in the URL. Everything but
   Workspaces is scoped to the workspace in the rail. Auth is a gate, asked
   once, not a per-click failure. */

function SignIn({ onDone }: { onDone: () => void }) {
  const [value, setValue] = useState("");
  const [tried, setTried] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    setBusy(true); setErr(null); setTried(true);
    api.setToken(value);
    try {
      /* Reject a wrong token here, where the field still is. */
      await api.workspaces();
      onDone();
    } catch (e2) {
      const s = (e2 as api.ApiError)?.status;
      setErr(s === 401 || s === 403
        ? "That token was refused."
        : `Could not reach the service: ${(e2 as Error)?.message ?? e2}`);
      api.setToken("");
    } finally { setBusy(false); }
  }

  return (
    <div className="signin">
      <form className="card" onSubmit={submit}>
        <div className="brand" style={{ marginBottom: ".9rem" }}>promy<b>thium</b></div>
        <h1>Console</h1>
        <p className="lede">
          Management needs the admin token. It is kept in memory for this session
          only — nothing is written to disk, so you will enter it again next time.
        </p>
        <div className="field">
          <label htmlFor="tok">Admin token</label>
          <input id="tok" type="password" value={value} autoFocus
                 autoComplete="off" spellCheck={false}
                 className={tried && err ? "invalid" : ""}
                 aria-invalid={!!(tried && err)}
                 onChange={(e) => setValue(e.target.value)} />
          {err && <p className="cond-error">{err}</p>}
        </div>
        <button className="btn" type="submit" disabled={busy || !value.trim()}>
          {busy ? "Checking…" : "Continue"}
        </button>
      </form>
    </div>
  );
}

type IconFn = (p: { size?: number }) => React.ReactElement;
const NAV: [Screen, IconFn, string][] = [
  ["review", IconReview, "Review"],
  ["content", IconContent, "Content"],
  ["people", IconPeople, "People"],
  ["compare", IconReview, "Compare"],
  ["processing", IconProcessing, "Processing"],
  ["coverage", IconCoverage, "Coverage"],
  ["workspaces", IconWorkspaces, "Workspaces"],
];

const BLURB: Partial<Record<Screen, string>> = {
  review: "Biggest unresolved clusters first — a wrong name here costs the most",
  content: "Catalogued works and what has been derived from them",
  people: "Who the corpus knows, and whose voice it attributes against",
  processing: "What you asked for, beside what the scheduler is doing",
  coverage: "What is still missing, and whether the names can be trusted",
  workspaces: "Every corpus on this deployment",
};

export default function App() {
  const [authed, setAuthed] = useState(api.hasToken());
  const [route, go] = useRoute();

  /* A 401 mid-session brings the gate back; nothing else resets `authed`. */
  useEffect(() => {
    api.setOnAuthFail(() => { api.setToken(""); setAuthed(false); });
    return () => api.setOnAuthFail(null);
  }, []);
  const [spaces, setSpaces] = useState<Workspace[]>([]);
  const [work, setWork] = useState<Work | null>(null);
  const [rail, setRail] = useState(() => {
    try { return localStorage.getItem("rail") !== "off"; } catch { return true; }
  });

  const loadSpaces = useCallback(() => {
    api.workspaces()
      .then((w) => {
        setSpaces(w);
        if (!w.some((x) => x.slug === route.ws)) {
          go({ ws: w[0]?.slug ?? "" }, true);   // replace: not a history entry
        }
      })
      .catch(() => setSpaces([]));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [route.ws]);

  useEffect(() => { if (authed) loadSpaces(); }, [authed, loadSpaces]);

  /* The rail badge. Keyed on the workspace, not the screen, so navigating
     does not refetch it. */
  useEffect(() => {
    if (!authed || !route.ws) return;
    api.work(route.ws).then(setWork).catch(() => setWork(null));
  }, [authed, route.ws]);

  if (!authed) return <SignIn onDone={() => setAuthed(true)} />;

  const here = spaces.find((s) => s.slug === route.ws);
  const toggleRail = () => setRail((open) => {
    try { localStorage.setItem("rail", open ? "off" : "on"); } catch { /* fine */ }
    return !open;
  });

  return (
    <NavProvider value={{ route, go }}>
    <InspectorProvider>
    <div className="app" data-rail={rail ? "on" : "off"}>
      <aside className="rail">
        <div className="railtop">
          <div className="brand">promy<b>thium</b></div>
          <button className="collapse" onClick={toggleRail} aria-expanded={rail}
                  title={rail ? "Collapse sidebar" : "Expand sidebar"}>
            {rail ? "«" : "»"}
          </button>
        </div>

        <label className="ws" title={here?.name ?? "Workspace"}>
          <span className="dot" />
          <span className="who">
            <span className="nm">{here?.name ?? "…"}</span>
            <span className="slug">{route.ws || "no workspace"}</span>
          </span>
          <select value={route.ws} aria-label="Workspace"
                  onChange={(e) => go({ ws: e.target.value })}>
            {spaces.map((s) => <option key={s.slug} value={s.slug}>{s.name}</option>)}
          </select>
          <span className="caret">▾</span>
        </label>

        <nav>
          {NAV.map(([id, Ico, lbl]) => (
            <button key={id} onClick={() => go({ screen: id })} title={lbl}
                    aria-current={route.screen === id ? "page" : undefined}>
              <span className="ico"><Ico /></span>
              <span>{lbl}</span>
              {id === "review" && work?.human_queue_open && (
                <span className="badge" title="voices or faces are waiting">•</span>)}
            </button>
          ))}
        </nav>

        <div className="foot">
          <div className="auth"><span className="key">●</span>
            <span>Signed in for this session</span></div>
          <button className="rowbtn" style={{ marginTop: ".4rem" }}
                  onClick={() => { api.setToken(""); setAuthed(false); }}>
            Sign out</button>
        </div>
      </aside>

      <main>
        <div className="topbar">
          <h1>{NAV.find(([id]) => id === route.screen)?.[2]}</h1>
          <span className="note">{BLURB[route.screen]}</span>
        </div>

        {!route.ws && route.screen !== "workspaces" ? (
          <div className="pane"><div className="card empty">
            <b>No workspace yet.</b>
            <p>Create one, then add content to it.</p>
            <button className="btn" onClick={() => go({ screen: "workspaces" })}>
              Go to Workspaces</button>
          </div></div>
        ) : (
          <>
            {/* With `work`, review is that content's own voices; without,
                the corpus queue. */}
            {route.screen === "review" && (route.work
              ? <WorkReview ws={route.ws} externalId={route.work}
                      modality={route.modality}
                      onModality={(m) => go({ modality: m })}
                      onBack={() => go({ work: null })} />
              : <Review ws={route.ws} modality={route.modality} cluster={route.cluster}
                      onModality={(m) => go({ modality: m, cluster: null })}
                      onOpen={(id) => go({ cluster: id })} />
            )}
            {route.screen === "content" && (route.work
              ? <WorkPage ws={route.ws} externalId={route.work}
                      onBack={() => go({ work: null })} />
              : <Content ws={route.ws} />)}
            {route.screen === "people" && (
              <People ws={route.ws} person={route.person}
                      onOpen={(n) => go({ person: n })} />
            )}
            {route.screen === "compare" && (
              <Compare ws={route.ws} modality={route.modality} a={route.a} b={route.b}
                       onModality={(m) => go({ modality: m })} />
            )}
            {route.screen === "processing" && (
              <Processing ws={route.ws} requestId={route.request}
                          onOpen={(id) => go({ request: id })} />
            )}
            {route.screen === "coverage" && <Coverage ws={route.ws} />}
            {route.screen === "workspaces" && (
              <Workspaces current={route.ws}
                          onPick={(slug) => go({ ws: slug, screen: "coverage" })}
                          onChanged={loadSpaces} />
            )}
          </>
        )}
      </main>
      <Inspector ws={route.ws} />
    </div>
    </InspectorProvider>
    </NavProvider>
  );
}
