import { useEffect, useRef, useState } from "react";

/* Where you are, kept in the URL: `?ws=demo&screen=review&cluster=4993`. That
   makes the browser's Back button work, makes a view a link someone can send,
   and survives a reload. */

export type Screen =
  | "review" | "compare" | "content" | "people" | "processing" | "coverage" | "workspaces";

export type Route = {
  ws: string;
  screen: Screen;
  /** review: which modality's queue */
  modality: string;
  /** review: the cluster being judged; absent means the queue list */
  cluster: number | null;
  /** processing: the request being watched; absent means the list */
  request: number | null;
  /** content: the work being inspected */
  work: string | null;
  /** content: the listing's filter state, in the URL so a filtered view is addressable */
  q: string;
  sort: string;
  looked: boolean | null;
  /** content: which page of the listing, 0-based */
  page: number;
  /** people: whose page is open */
  person: string | null;
  /**
   * compare: the two sides, so a comparison is a link: `cluster:422`,
   * `group:1238/SPEAKER_19`, `person:Name`
   */
  a: string | null;
  b: string | null;
};

const SCREENS: Screen[] = ["review", "compare", "content", "people", "processing",
                           "coverage", "workspaces"];

function parse(): Route {
  const p = new URLSearchParams(window.location.search);
  const screen = p.get("screen") as Screen | null;
  const n = (k: string) => {
    const v = Number(p.get(k));
    return p.get(k) && Number.isFinite(v) ? v : null;
  };
  return {
    ws: p.get("ws") ?? "",
    screen: screen && SCREENS.includes(screen) ? screen : "review",
    modality: p.get("modality") === "face" ? "face" : "voice",
    cluster: n("cluster"),
    a: p.get("a"),
    b: p.get("b"),
    request: n("request"),
    work: p.get("work"),
    q: p.get("q") ?? "",
    sort: p.get("sort") ?? "recent",
    page: Math.max(0, Number(p.get("page")) || 0),
    /* yes/no is what serialize writes; true/false is the API's spelling,
       accepted so a hand-derived URL is not silently inverted. Anything else
       means unfiltered. */
    looked: ((v) => v === null ? null
      : ["yes", "true", "1"].includes(v) ? true
      : ["no", "false", "0"].includes(v) ? false : null)(p.get("looked")),
    person: p.get("person"),
  };
}

function serialize(r: Route): string {
  const p = new URLSearchParams();
  if (r.ws) p.set("ws", r.ws);
  p.set("screen", r.screen);
  if (r.screen === "review") {
    if (r.modality !== "voice") p.set("modality", r.modality);
    if (r.cluster !== null) p.set("cluster", String(r.cluster));
    if (r.a) p.set("a", r.a);
    if (r.b) p.set("b", r.b);
  }
  if (r.screen === "processing" && r.request !== null) p.set("request", String(r.request));
  if (r.screen === "content") {
    if (r.work) p.set("work", r.work);
    if (r.q) p.set("q", r.q);
    if (r.sort !== "recent") p.set("sort", r.sort);
    if (r.page) p.set("page", String(r.page));
    if (r.looked !== null) p.set("looked", r.looked ? "yes" : "no");
  }
  if (r.screen === "people" && r.person) p.set("person", r.person);
  return `${window.location.pathname}?${p}`;
}

/* Changing screen clears the sub-selections (a stale `cluster` in Processing's
   URL), but the patch is spread afterwards, so a cross-screen deep link keeps
   its params. Shared by `go` and `hrefOf`, so a link's href and its click
   agree. */
export function merge(cur: Route, patch: Partial<Route>): Route {
  return patch.screen && patch.screen !== cur.screen
    ? { ...cur, cluster: null, request: null, work: null, person: null, a: null, b: null,
        q: "", sort: "recent", looked: null, page: 0, ...patch }
    : { ...cur, ...patch };
}

/**
 * What a `go(patch)` from here would put in the address bar, so a Link can be a
 * real <a href> that middle-click and copy-link understand.
 */
export const hrefOf = (cur: Route, patch: Partial<Route>): string =>
  serialize(merge(cur, patch));

export function useRoute(): [Route, (patch: Partial<Route>, replace?: boolean) => void] {
  const [route, setRoute] = useState<Route>(parse);
  /* Set by go(), cleared by the effect: whether the next route commit needs a
     URL write, and which kind. Null for popstate and the initial render, where
     the URL is already right. */
  const nav = useRef<{ replace: boolean } | null>(null);

  /* popstate is the Back button: without this the URL would change and the view would not. */
  useEffect(() => {
    const onPop = () => { nav.current = null; setRoute(parse()); };
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, []);

  /* The URL write lives here, not inside the setState updater: StrictMode
     double-invokes updaters, so a pushState there runs twice per hop. The
     equality guard makes a no-op patch write no history entry. */
  useEffect(() => {
    if (!nav.current) return;
    const { replace } = nav.current;
    nav.current = null;
    const url = serialize(route);
    if (url !== window.location.pathname + window.location.search) {
      if (replace) window.history.replaceState(null, "", url);
      else window.history.pushState(null, "", url);
    }
  }, [route]);

  const go = (patch: Partial<Route>, replace = false) => {
    nav.current = { replace };
    setRoute((cur) => merge(cur, patch));
  };

  return [route, go];
}
