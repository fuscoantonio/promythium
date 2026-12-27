import { createContext, useContext, useState } from "react";

/* The Inspector: one side panel any object on any page can open, so a
   person, a cluster or a moment is answered beside <main> without leaving the
   page. Three kinds, each with its own exact reference and its own read; a
   fourth kind needs its own read too, not a looser panel. */

export type Target =
  | { kind: "person"; name: string }
  | { kind: "cluster"; id: number; modality: string }
  | { kind: "moment"; externalId: string; seconds: number };

type Inspector = {
  target: Target | null;
  open: (t: Target) => void;
  close: () => void;
};

const Ctx = createContext<Inspector | null>(null);

export function InspectorProvider({ children }: { children: React.ReactNode }) {
  const [target, setTarget] = useState<Target | null>(null);
  return (
    <Ctx.Provider value={{ target, open: setTarget, close: () => setTarget(null) }}>
      {children}
    </Ctx.Provider>
  );
}

export function useInspector(): Inspector {
  const v = useContext(Ctx);
  if (!v) throw new Error("useInspector outside <InspectorProvider>");
  return v;
}

/* A rendered reference that opens the Inspector. Not a Link: a Link leaves
   the page. */
export function Ref({ to, className, children }: {
  to: Target; className?: string; children: React.ReactNode;
}) {
  const { open, target } = useInspector();
  const same = target !== null && JSON.stringify(target) === JSON.stringify(to);
  return (
    <button type="button" className={`ref${same ? " ref-on" : ""}${className ? " " + className : ""}`}
            onClick={(e) => { e.stopPropagation(); open(to); }}
            aria-pressed={same || undefined}>
      {children}
    </button>
  );
}
