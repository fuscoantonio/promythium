/* The console's client for the management API.

   Every write requires the admin token, and an unset token is refused, so
   without it the console can only read. The token is held in memory only,
   never `localStorage`: any script on this origin could read it there, and it
   can relabel an archive. */

const BASE = ""; // same-origin; the dev server proxies /api to the service

let token = "";

type Entry = { at: number; value: unknown };
const cache = new Map<string, Entry>();
const inflight = new Map<string, Promise<unknown>>();

export const setToken = (t: string) => {
  token = t.trim();
  /* Reads are cached by URL alone, so a new token must not be answered from
     the previous token's responses. */
  cache.clear();
  inflight.clear();
};
export const hasToken = () => token.length > 0;

/* A 401 anywhere means the token died; the shell re-shows the gate rather
   than every screen failing separately. */
let onAuthFail: (() => void) | null = null;
export const setOnAuthFail = (fn: (() => void) | null) => { onAuthFail = fn; };

export class ApiError extends Error {
  /** The parsed body: a 409 with a `conflict` (who already named these turns,
   *  and the choices) is resolved by the screen rather than printed. */
  constructor(readonly status: number, message: string, readonly body: unknown = null) {
    super(message);
  }
}

/** The structured half of a 409 label refusal, or null. */
export type Conflict = {
  message: string; name: string;
  clusters: { cluster_id: number;
              names: { entity_id: number; name: string; observations: number; seconds: number }[] }[];
  choices: ("replace" | "rest")[];
};
export const conflictOf = (e: unknown): Conflict | null => {
  if (!(e instanceof ApiError) || e.status !== 409) return null;
  const d = (e.body as { detail?: { conflict?: Conflict } } | null)?.detail;
  return d && typeof d === "object" && d.conflict ? d.conflict : null;
};

/** FastAPI returns `detail` as a string for a raised HTTPException but as an
 *  array of objects for a 422, so rendering it blind prints "[object Object]". */
function detail(body: unknown): string | null {
  if (!body || typeof body !== "object" || !("detail" in body)) return null;
  const d = (body as { detail: unknown }).detail;
  if (typeof d === "string") return d;
  /* a structured refusal carries its own sentence */
  if (d && typeof d === "object" && !Array.isArray(d)) {
    const c = (d as { conflict?: { message?: string } }).conflict;
    if (c?.message) return c.message;
  }
  if (Array.isArray(d)) {
    return d
      .map((x) => {
        const loc = Array.isArray(x.loc) ? x.loc[x.loc.length - 1] : null;
        return loc ? `${loc}: ${x.msg}` : String(x.msg);
      })
      .join("; ");
  }
  return null;
}

async function call<T>(method: string, path: string, body?: unknown): Promise<T> {
  const headers: Record<string, string> = {};
  if (token) headers["X-Promythium-Token"] = token;
  if (body !== undefined) headers["Content-Type"] = "application/json";

  const res = await fetch(BASE + path, {
    method,
    headers,
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (!res.ok) {
    if (res.status === 401 && token) onAuthFail?.();
    const parsed = await res.json().catch(() => null);
    throw new ApiError(res.status, detail(parsed) ?? `${res.status} ${res.statusText}`, parsed);
  }
  return res.status === 204 ? (undefined as T) : ((await res.json()) as T);
}

/* Reads are deduped and briefly cached, for load, not speed: the service runs
   sync endpoints on a small threadpool, and several screens (doubled by
   StrictMode) ask for the same rollup at once. In-flight dedup shares one
   request per URL; a short TTL serves a screen mounting a moment later.
   GET only; every mutation drops the keys it invalidates. */

/** How long a read stays fresh: long enough to collapse a burst of
 *  simultaneous mounts. */
const TTL_MS = 4000;

/** ...except the whole-corpus rollups, which cost seconds and change minutes
 *  apart. The server invalidates on every write that moves them, so this holds
 *  a slow answer, never a wrong one. */
const ROLLUP_TTL_MS = 120_000;

export function invalidate(prefix: string) {
  for (const k of [...cache.keys()]) if (k.startsWith(prefix)) cache.delete(k);
}

export function get<T>(p: string, ttl = TTL_MS): Promise<T> {
  const hit = cache.get(p);
  if (hit && Date.now() - hit.at < ttl) return Promise.resolve(hit.value as T);
  const running = inflight.get(p);
  if (running) return running as Promise<T>;

  const req = call<T>("GET", p)
    .then((v) => { cache.set(p, { at: Date.now(), value: v }); return v; })
    .finally(() => { inflight.delete(p); });
  inflight.set(p, req);
  return req;
}

/** A picture on the service: its bytes, or the signed address the storage
 *  holds it at. A redirect is never followed: fetch keeps custom headers
 *  across one, so the storage host would be sent the token. */
export async function picture(path: string, signal: AbortSignal): Promise<Blob | string> {
  const res = await fetch(`${BASE}${path}?redirect=false`, {
    headers: token ? { "X-Promythium-Token": token } : {}, redirect: "error", signal,
  });
  if (!res.ok) throw new ApiError(res.status, `${res.status} ${res.statusText}`);
  return res.headers.get("Content-Type")?.startsWith("application/json")
    ? ((await res.json()) as { url: string }).url : res.blob();
}

export const post = <T>(p: string, body?: unknown) => call<T>("POST", p, body ?? {});
export const del = <T>(p: string) => call<T>("DELETE", p);

/** A verdict changes the queue and the scheduler's human-queue flag, so both
 *  are dropped: you never wait out a TTL to see your own action. */
const afterVerdict = (ws: string) => <T,>(v: T): T => {
  invalidate(`/api/${ws}/admin/review`);   // prefix: covers /people and /plan too
  invalidate(`/api/${ws}/admin/work`);
  return v;
};


export type Workspace = {
  id?: number; slug: string; name: string; description?: string;
};

/** Whether the vote may be put in the question, decided by the service so the
 *  queue and the cluster card phrase it the same way. `asks` false means the
 *  surface must ask "Who is this?" and show the lean as a lean. `bar` is the
 *  threshold attribution actually names at, never `confident_above`. */
export type Guess = {
  name: string | null;
  score: number | null;
  share: number | null;
  bar: number;
  asks: boolean;
  outranked_by: { name: string; score: number } | null;
};

export type Cluster = {
  cluster_id: number;
  closest_known: string | null;
  guess?: Guess;
  similarity: number;
  share: number;
  hours: number;
  content_count: number;
  observations: number;
  proposed: boolean;
  /** How much of this cluster's speech already carries a settled name, who it
   *  is mostly named as, and that name's share of the named seconds.
   *  `top_share` is the mixture signal; `people` is not (one person often
   *  carries many name variants). */
  named_share: number;
  people: number;
  named_mostly: string | null;
  top_share: number;
  top_of_cluster: number;
  /** Decided server-side so both review surfaces agree: the commonest name
   *  covers under 60% of what is named here. */
  mixed: boolean;
  rivals: { name: string; share: number; score: number }[];
  /** `words` is the transcript of that turn ("" where none covers it).
   *  `content_id` and `here`: the reach of a label scoped to this sample's
   *  content, so the card can price "Name, here" beside "Name, whole cluster". */
  samples: { external_id: string; title: string; start_pos: number;
             duration: number; url: string; words: string;
             content_id?: number; here?: { secs: number; turns: number } | null;
             /** the group this sample was drawn from, and how much it agrees
              *  with the rest of the cluster */
             local_label?: string; agreement?: number | null }[];
  /** `content_id` + `local_label` are the group a crop was drawn from, and
   *  `agreement` how much that group agrees with the rest of the cluster. A
   *  face group holds several tracks, so the pair is the handle, never the
   *  track. `agreement` is null until `cluster_faces` has written face group
   *  centroids. */
  crops?: { url: string; external_id: string; track: number; start_pos: number;
            content_id?: number; local_label?: string;
            agreement?: number | null }[];
  /** Evidence per side, present only on a contested cluster: sampling the
   *  whole cluster can make a mixture look clean. */
  sides?: { name: string; turns: number; seconds: number;
            samples: { external_id: string; title: string; start_pos: number;
                       duration: number; url: string; words: string }[] }[];
};

export type ReviewQueue = {
  modality: string; count: number; clusters: Cluster[];
  /** The clustering generation these ids belong to. Sent back with every
   *  verdict, so it cannot land on ids a later re-clustering reassigned. */
  generation: number | null;
  snapshot: { computed_at: string; generation_run_id: number | null } | null;
};

/** Where review stands for one modality, shown before any cluster. `fresh`
 *  false means the vote snapshot describes a clustering that no longer exists:
 *  the queue is closed and reads answer 409 with `reason` until
 *  `vote_clusters` rewrites it. */
export type ReviewState = {
  modality: string;
  generation: { run_id: number; finished_at: string } | null;
  clustering: { running_since: string } | null;
  snapshot: { computed_at: string; generation_run_id: number | null } | null;
  fresh: boolean;
  reason: string | null;
};

/** One row of the verdict ledger: the decision, keyed by the `label` run that
 *  wrote it, with what it reached and whether it was undone. */
export type Verdict = {
  run_id: number; modality: string; cluster_id: number; generation_run_id: number | null;
  entity_id: number; name: string | null; learn: boolean;
  content_id: number | null; external_id: string | null; title: string | null;
  observations: number; written: number;
  resolution: "replace" | "rest" | null;
  met: { entity_id: number; name: string; observations: number; seconds: number }[];
  created_at: string; undone_at: string | null;
};

/** What a verdict answers with: the ledger row's essentials. */
export type Labelled = {
  cluster_id: number; modality: string; name: string; entity_id: number;
  observations: number; written: number; learn: boolean; content_id: number | null;
  run_id: number; generation: number | null;
  resolution: "replace" | "rest" | null;
  met: { entity_id: number; name: string; observations: number; seconds: number }[];
};

/** One cluster as it appears inside one content. `share_here` is against that
 *  content's own clustered total; `corpus_works` is the reach of naming the
 *  whole cluster instead. */
export type WorkCluster = {
  cluster_id: number;
  secs_here: number; share_here: number; turns_here: number; hours_here: number;
  named_here: number; named_share: number; named_mostly: string | null;
  top_share: number; people: number; settled: boolean; mixed: boolean;
  /** The dominant name's own seconds, and its share of the whole cluster.
   *  `top_share` is a share of the named part only; `named_mostly` is withheld
   *  below 5% of the cluster. */
  top_secs: number; top_of_cluster: number;
  corpus_secs: number; corpus_works: number;
  samples: { external_id: string; title: string; start_pos: number;
             duration: number; url: string; words: string }[];
};

export type WorkReview = {
  external_id: string; title: string | null; content_id: number;
  modality: string; clusters: WorkCluster[];
  generation: number | null;
  /** In seconds, so a one-word fragment does not outvote a paragraph. */
  spoken_s: number; named_s: number; coverage: number;
};

export type ContentRow = {
  id: number; external_id: string; title: string;
  published_at: string | null; duration: number; duration_h: number;
  segments: number; chapters: number; speakers: number;
  faces: number; looked: number;
};

export type Manifest = {
  app: { name: string; tagline: string };
  workspace: { slug: string };
  nouns: { one: string; many: string; section: string };
  stats: {
    content_count: number; catalogued: number; segments: number;
    entities: number; attributed: number; attributed_pct: number;
    /** Face tracks held, and how many carry a settled name. `faces_named_pct`
     *  is null where there are no tracks at all: not applicable, not 0%. */
    tracks: number; tracks_named: number; faces_named_pct: number | null;
    /** Coverage by time, which counted ratios misstate (a short "So" weighs as
     *  much as a long sentence). Divide these for the honest share. */
    spoken_hours: number; spoken_named_hours: number;
    seen_hours: number; seen_named_hours: number;
    extent: { value: number; unit: string };
  };
  sections: { id: string; label: string; count?: number }[];
  /** Whole-corpus coverage per derivation: {content, of} against every
   *  catalogued content. */
  coverage: Record<string, { content: number; of: number }>;
};


export const workspaces = () => get<Workspace[]>("/api/workspaces");
export const manifest = (ws: string) =>
  get<Manifest>(`/api/${ws}/manifest`, ROLLUP_TTL_MS);

export const reviewQueue = (ws: string, modality: string, top = 20) =>
  get<ReviewQueue>(`/api/${ws}/admin/review?modality=${modality}&top=${top}`);

/** The open clusters grouped by who they already vote for. One decision names
 *  a set; split and weak clusters are held back and counted. */
export type PersonClusters = {
  name: string; gain_hours: number; contents: number;
  held: { split_hours: number; split_clusters: number; weak_hours: number; weak_clusters: number };
  clusters: {
    cluster_id: number; hours: number; content_count: number; observations: number;
    bucket: "confident" | "likely"; share: number; score: number;
    rivals: { name: string; share: number }[];
    sample: { external_id: string; title: string; start_pos: number; duration: number;
              words?: string | null; url: string } | null;
  }[];
};
export type PeopleQueue = {
  modality: string; people: PersonClusters[];
  totals: { open_clusters: number; open_hours: number; confident_hours: number;
            likely_hours: number; split_hours: number; weak_hours: number };
  generation: number | null;
};
/** One cluster under a batch row, as evidence the operator can check before
 *  confirming. */
export type PlanEvidence = {
  cluster_id: number; hours: number; episodes: number;
  share: number | null; score: number | null;
  sample: { external_id: string; title: string; start_pos: number; duration: number;
            url: string; words: string | null } | null;
  crops: { url: string; external_id: string; track: number; start_pos: number }[];
};
export type PlanPerson = {
  name: string; clusters: number; hours: number; episodes: number;
  cluster_ids: number[]; evidence: PlanEvidence[]; more: number;
};
export type PlanStep = {
  kind: "batch" | "contested" | "guests" | "turns" | "apply";
  label: string; count: number; hours: number; items: any[]; hint: string;
};
export type Plan = { clusters_as_of: string | null; labels_waiting: number; steps: PlanStep[];
                     generation: number | null };
export const reviewPlan = (ws: string, modality: string) =>
  get<Plan>(`/api/${ws}/admin/review/plan?modality=${modality}`, 5_000);

export const reviewPeople = (ws: string, modality: string) =>
  get<PeopleQueue>(`/api/${ws}/admin/review/people?modality=${modality}`);

/** What the verdict would do, asked as the operator types, so the consequence
 *  is on screen before the press. */
export type Consequence = {
  cluster_id: number; modality: string; name: string;
  label: { turns_unnamed: number; works: number; hours: number; named_share: number; content_id: number | null };
  conflicts: { entity_id: number; name: string; observations: number; seconds: number }[];
  person: { exists: boolean; entity_id: number | null; type: string; gallery_override: boolean | null };
  print: {
    teaches: boolean; competes: boolean; why: string | null;
    share?: { era: string; adds_s: number; has_s: number; share: number | null; new_print: boolean }[];
    reach?: Reach | null;
    crowded?: boolean; nearest_stranger?: number | null; internal_min?: number | null;
  };
};

/** Are these two the same voice? Each side is `cluster:422`,
 *  `group:1238/SPEAKER_19` or `person:Name`, so a comparison is a link. The
 *  number is judged against A's own groups, whether linkage would merge the
 *  pair, and where B ranks among every group in the archive. */
export type Comparison = {
  modality: string;
  a: { kind: string; id: string | number; label: string; groups: number; secs: number };
  b: { kind: string; id: string | number; label: string; groups: number; secs: number };
  sim: number;
  pairs: { min: number; max: number; floor: number; would_merge: boolean };
  a_own: { best: number | null; worst: number | null; groups: number };
  rank_of_b: number | null;
  groups: number;
  field: Coherence["field"];
  verdict: "same" | "outranks_own" | "would_merge" | "apart";
  /** true when the pair beats what A's own groups score against each other:
   *  a missed merge when the score is high, a confusion when it is not */
  outranks_own: boolean;
  nearest: GroupRef[];
};

export const compare = (ws: string, a: string, b: string, modality = "voice", k = 6) =>
  get<Comparison>(`/api/${ws}/admin/compare?${new URLSearchParams(
    { a, b, modality, k: String(k) })}`, 5_000);

export const consequence = (ws: string, cluster_id: number, modality: string,
                            name: string, learn: boolean, type?: string,
                            content_id?: number,
                            exclude?: [number, string][]) => {
  const p = new URLSearchParams({ modality, name, learn: String(learn) });
  if (type) p.set("type", type);
  if (content_id !== undefined) p.set("content_id", String(content_id));
  /* the same scope the verdict will take, so the price and the conflict guard
     describe the verdict actually being given */
  for (const [cid, label] of exclude ?? []) p.append("exclude", `${cid}/${label}`);
  return get<Consequence>(`/api/${ws}/admin/cluster/${cluster_id}/consequence?${p}`, 1_000);
};

/** What a reviewer may call someone in this deployment, and which of those
 *  kinds never compete: their print is kept and never claims a turn. */
export const entityKinds = (ws: string) =>
  get<{ kinds: string[]; never_compete: string[] }>(`/api/${ws}/admin/entity-kinds`, 60_000);

/** The kind of a person, and the names they went by. A kind that never
 *  competes keeps its print out of the gallery. */
export const setKind = (ws: string, name: string, body: { type?: string; aliases?: string[] }) =>
  post<{ name: string; type: string; aliases: string[]; competes: boolean }>(
    `/api/${ws}/admin/person/${encodeURIComponent(name)}/kind`, body)
    .then((v) => { invalidate(`/api/${ws}/admin/review`); invalidate(`/api/${ws}/people`); return v; });

export const reviewState = (ws: string, modality: string) =>
  get<ReviewState>(`/api/${ws}/admin/review/state?modality=${modality}`, 1_000);

/** The verdict ledger, newest first. */
export const ledger = (ws: string, modality: string, limit = 20) =>
  get<{ verdicts: Verdict[] }>(`/api/${ws}/admin/review/ledger?modality=${modality}&limit=${limit}`, 1_000);

/** Take back exactly one verdict, by the run that wrote it. */
export const undoVerdict = (ws: string, run_id: number) =>
  post<Verdict & { removed: number }>(`/api/${ws}/admin/review/ledger/${run_id}/undo`)
    .then(afterVerdict(ws));

/** Several clusters, one name, one verdict each. `generation` is the
 *  clustering the page that offered them was showing. */
export const labelMany = (ws: string, cluster_ids: number[], name: string,
                          modality: string, learn = true,
                          generation: number | null = null) =>
  post<{ clusters: number; observations: number; run_ids: number[]; generation: number | null }>(
    `/api/${ws}/admin/label`, { cluster_ids, name, modality, learn, generation })
    .then(afterVerdict(ws));

/** `learn=false` records that this person is here without letting a print
 *  learn their face from these frames (makeup, a mask, an extreme angle). It
 *  still counts as their screen time.
 *
 *  `generation` is the clustering the reviewer judged; the service refuses a
 *  verdict against one that has moved on. `on_conflict` is what to do when a
 *  person has already named these turns as someone else: absent, the service
 *  refuses with who is there (`conflictOf`), and the screen asks. */
export const label = (ws: string, cluster_id: number, name: string,
                      modality: string, learn = true,
                      content_id?: number, generation: number | null = null,
                      on_conflict?: "replace" | "rest", type?: string,
                      exclude_groups?: [number, string][],
                      exclude_observations?: number[]) =>
  post<Labelled>(`/api/${ws}/admin/label`, { cluster_id, name, modality, learn,
                                             content_id, generation, on_conflict, type,
                                             exclude_groups, exclude_observations })
    .then(afterVerdict(ws));

/** Put one content ahead of the plan. It changes the order, never whether a
 *  step can run. */
export const escalate = (ws: string, content_id: number) =>
  post<{ content_id: number; external_id: string | null; escalated: number;
         stages: string[] }>(`/api/${ws}/admin/escalate`, { content_id });

export const unlabel = (ws: string, cluster_id: number, modality: string,
                        content_id?: number) =>
  post(`/api/${ws}/admin/unlabel`, { cluster_id, modality, content_id })
    .then(afterVerdict(ws));

/** One content's review page: its voices ranked by their share of that
 *  content. `reviewQueue` ranks by corpus reach and so cannot say whether any
 *  single content is finished. */
export const reviewWork = (ws: string, external_id: string, modality: string) =>
  get<WorkReview>(`/api/${ws}/admin/review/work/${encodeURIComponent(external_id)}`
                  + `?modality=${modality}`);

/** "These are two people": a verdict on the cluster's shape, neither a name
 *  nor a dismissal. It leaves the queue like a dismissal but stays a distinct
 *  verdict, so a later clustering change can re-open exactly these clusters. */
export const split = (ws: string, cluster_id: number, modality: string,
                      note?: string) =>
  post<{ verdict: string }>(`/api/${ws}/admin/split`,
                            { cluster_id, modality, note })
    .then(afterVerdict(ws));

export const dismiss = (ws: string, cluster_id: number, modality: string, note?: string) =>
  post(`/api/${ws}/admin/dismiss`, { cluster_id, modality, note })
    .then(afterVerdict(ws));

export const undismiss = (ws: string, cluster_id: number, modality: string) =>
  post(`/api/${ws}/admin/undismiss`, { cluster_id, modality })
    .then(afterVerdict(ws));

export const contentList = (ws: string,
    o: { q?: string; sort?: string; limit?: number; offset?: number;
         looked?: boolean } = {}) => {
  const p = new URLSearchParams();
  if (o.q) p.set("q", o.q);
  if (o.sort) p.set("sort", o.sort);
  if (o.limit) p.set("limit", String(o.limit));
  if (o.offset) p.set("offset", String(o.offset));
  if (o.looked !== undefined) p.set("looked", String(o.looked));
  return get<{ count: number; shown: number; sorts: string[]; content: ContentRow[] }>(
    `/api/${ws}/content?${p}`);
};

/** Every matching id, no page cap: what "select all N matching" resolves
 *  through. */
export const contentIds = (ws: string, o: { q?: string; looked?: boolean } = {}) => {
  const p = new URLSearchParams({ shape: "ids" });
  if (o.q) p.set("q", o.q);
  if (o.looked !== undefined) p.set("looked", String(o.looked));
  return get<{ count: number; ids: number[] }>(`/api/${ws}/content?${p}`);
};

/** Catalogues a URI without downloading: acquisition fetches the bytes when a
 *  request wants work over them. */
export type AddedSource = {
  source_id: number; uri: string; kind: "catalogue" | "work";
  type: string; capabilities: string[] | null; priority: number;
};

/** Records a source and returns immediately; the catalogue worker walks it.
 *  `capabilities` makes the source a standing instruction: whatever it
 *  discovers, now and on every later walk, is requested at this priority. */
export const addContent = (
  ws: string, uri: string, type: string,
  capabilities?: string[], priority = 0,
) =>
  post<AddedSource>(`/api/${ws}/admin/content`,
                    { uri, type, capabilities, priority })
    .then((v) => { invalidate(`/api/${ws}/content`);
                   invalidate(`/api/${ws}/manifest`);
                   invalidate(`/api/${ws}/admin/sources`); return v; });

export type SourceRow = {
  id: number; uri: string; kind: "catalogue" | "work"; content_type: string;
  capabilities: string[] | null; priority: number;
  added_at: string; last_drained_at: string | null;
  last_error: string | null; paused: boolean;
};

export const sources = (ws: string) =>
  get<{ sources: SourceRow[] }>(`/api/${ws}/admin/sources`)
    .then((d) => d.sources);

/** Stop or resume walking one source. Two literal paths rather than an
 *  interpolated verb: the endpoint invariant reads these URLs out of the
 *  source and cannot resolve a conditional inside one. */
const afterSource = (ws: string) => <T,>(v: T): T => {
  invalidate(`/api/${ws}/admin/sources`);
  return v;
};

export const pauseSource = (ws: string, id: number) =>
  post<{ id: number; paused: boolean }>(`/api/${ws}/admin/sources/${id}/pause`)
    .then(afterSource(ws));

export const resumeSource = (ws: string, id: number) =>
  post<{ id: number; paused: boolean }>(`/api/${ws}/admin/sources/${id}/resume`)
    .then(afterSource(ws));

/** Release everything the backoff is holding. It does not "un-fail" anything;
 *  it skips the wait, worth doing when a human changed something the machine
 *  cannot see. */
export const retryHeld = (ws: string) =>
  post<{ released: number; stages: string[] }>(`/api/${ws}/admin/retry`)
    .then((v) => { invalidate(`/api/${ws}/admin/work`); return v; });

/** Upload the bytes directly. XHR, not fetch: fetch reports no upload
    progress, and files run to gigabytes. The body is the raw file and the
    metadata rides query parameters; the service streams the body to disk. */
export function uploadContent(
  ws: string,
  file: File,
  meta: { external_id: string; suffix: string; type: string;
          title?: string; published_at?: string; extent?: number },
  onProgress?: (fraction: number) => void,
): Promise<{ content_id: number; external_id: string; media_path: string; bytes: number }> {
  const q = new URLSearchParams();
  for (const [k, v] of Object.entries(meta)) {
    if (v !== undefined && v !== null && v !== "") q.set(k, String(v));
  }
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", `${BASE}/api/${ws}/admin/content/upload?${q}`);
    if (token) xhr.setRequestHeader("X-Promythium-Token", token);
    xhr.setRequestHeader("Content-Type", "application/octet-stream");
    xhr.upload.onprogress = (e) => {
      if (e.lengthComputable && onProgress) onProgress(e.loaded / e.total);
    };
    xhr.onload = () => {
      let parsed: unknown = null;
      try { parsed = JSON.parse(xhr.responseText); } catch { /* not json */ }
      if (xhr.status >= 200 && xhr.status < 300) {
        invalidate(`/api/${ws}/content`);
        invalidate(`/api/${ws}/manifest`);
        resolve(parsed as never);
        return;
      }
      if (xhr.status === 401 && token) onAuthFail?.();
      reject(new ApiError(xhr.status,
                          detail(parsed) ?? `${xhr.status} ${xhr.statusText}`));
    };
    xhr.onerror = () => reject(new ApiError(0, "the upload could not reach the service"));
    xhr.onabort = () => reject(new ApiError(0, "upload cancelled"));
    xhr.send(file);
  });
}

/** What the browser can tell us about a media file's duration before upload.
    Without an expected duration the service's tail-decode check accepts any
    readable file, so a truncated upload would pass. */
export function probeDuration(file: File): Promise<number | undefined> {
  return new Promise((resolve) => {
    const url = URL.createObjectURL(file);
    const el = document.createElement(file.type.startsWith("audio/") ? "audio" : "video");
    const done = (v: number | undefined) => { URL.revokeObjectURL(url); resolve(v); };
    el.preload = "metadata";
    el.onloadedmetadata = () =>
      done(Number.isFinite(el.duration) && el.duration > 0 ? el.duration : undefined);
    // a container this browser cannot demux is not an error: send no duration
    el.onerror = () => done(undefined);
    el.src = url;
  });
}


export type Stage = {
  /** decided by the scheduler, never by a list in here */
  paid?: boolean;
  name: string; kind: "acquisition" | "engine" | "host" | string;
  capability: string | null; pending: number;
};
export type Held = {
  content_id: number | null; stage: string; attempts: number;
  retry_at: string; delay_s: number;
};

/** One step a content still needs. `runnable` is three-valued: false means no
 *  connected engine offers the capability, `null` means nobody has asked for
 *  work recently. Unknown is not no. */
export type PendingStep = {
  stage: string; kind: string; capability: string | null;
  reason: string; runnable: boolean | null;
};

/** Work grouped by content, the way `bundle()` dispatches it. */
export type ContentWork = {
  content_id: number; external_id: string | null; title: string | null;
  priority: number; steps: PendingStep[];
};

export type Work = {
  holds?: string[];
  engine_ready: number; host_ready: number; acquisition_ready: number;
  /** Work that spends money on every unit, counted apart so paused paid work
   *  does not read as a backlog. `engine_ready` still counts every engine unit. */
  paid_ready: number; free_ready: number;
  human_queue_open: boolean; stages: Stage[];
  /** What the backoff is holding, excluded from the ready counts above. */
  held: Held[]; held_count: number;
  by_content: ContentWork[];
  /** A wall, not a queue: capabilities no connected engine advertises. Empty
   *  when nobody has asked yet, because that is unknown rather than none. */
  blocked: { capability: string; pending: number }[];
  /** Paid work the coverage gate is holding: the content's speech is not
   *  named enough for a reading to be worth buying. These come free as the
   *  operator labels; `closest` decides whether to keep labelling or lower
   *  the bar. */
  coverage_holds?: { capability: string; contents: number;
                     bar: number; closest: number }[];
  engines: { engine: string; capabilities: string[]; seconds_ago: number }[];
};

/** The scheduler's own answer, so an operator page cannot disagree with the
 *  dispatcher, and the capability list is not copied into the client. */
export const work = (ws: string) =>
  get<Work>(`/api/${ws}/admin/work`, ROLLUP_TTL_MS);

/** How far the archive has got through learning from the operator's labels:
 *  a label starts hours of re-derivation. */
export type PassStep = {
  stage: string; label: string;
  state: "done" | "running" | "queued";
  /** only `attribute` and `identify_faces` run per content, so only they can
   *  report a real fraction; the rest carry 0 and show none. */
  done: number; total: number;
  finished_at: string | null;
};
export type LearningPass = {
  modality: string;
  phase: "idle" | "running";
  started_at: string | null;
  /** when the clusters on screen were made */
  clusters_as_of: string | null;
  labels_applied_at: string | null;
  labels_waiting: boolean;
  labels_waiting_since: string | null;
  labels_waiting_count: number | null;
  steps: PassStep[];
};
export type Learning = {
  total_content: number; cadence_s: number; passes: LearningPass[];
  /** stages the operator has put on hold, keyed by stage with when */
  holds?: Record<string, string>;
};
export const learning = (ws: string) =>
  get<Learning>(`/api/${ws}/admin/calibration`, ROLLUP_TTL_MS);

export type RequestRow = {
  id: number; capabilities: string[]; params?: Record<string, unknown>;
  priority: number; note: string | null; created_at: string;
  /** The frozen scope as a count. The list endpoint calls it `content_count`
   *  while the create endpoint calls the same number `content`. */
  content_count: number; status?: string;
};
export type RequestDetail = RequestRow & {
  content_ids?: number[];
  /** the frozen scope as the contents it names, not only a count */
  works?: { id: number; external_id: string; title: string }[];
  progress: { units: number; satisfied: number; complete: boolean };
};

export const requests = (ws: string, limit = 50) =>
  get<RequestRow[]>(`/api/${ws}/requests?limit=${limit}`);

export const request = (ws: string, id: number) =>
  get<RequestDetail>(`/api/${ws}/requests/${id}`);

/** The response carries `expanded`, the dependency closure, so the UI can say
 *  "you asked for face_vectors, which means faces too". */
export type NewRequest = {
  request_id: number; capabilities: string[]; expanded: string[];
  content: number; priority: number;
};
export const createRequest = (ws: string, body: {
  capabilities: string[]; content_ids?: number[];
  params?: Record<string, unknown>; priority?: number; note?: string;
}) => post<NewRequest>(`/api/${ws}/requests`, body)
      .then((v) => { invalidate(`/api/${ws}/requests`);
                     invalidate(`/api/${ws}/admin/work`); return v; });

/** `priority` is a query parameter on this route, not a body field. */
export const setPriority = (ws: string, id: number, priority: number) =>
  post<{ request_id: number; priority: number }>(
    `/api/${ws}/requests/${id}/priority?priority=${priority}`)
    .then((v) => { invalidate(`/api/${ws}/requests`); return v; });


export const createWorkspace = (b: { slug: string; name: string; description?: string }) =>
  post<Workspace>("/api/workspaces", b)
    .then((v) => { invalidate("/api/workspaces"); return v; });

/** Rename or re-describe. Never the slug: it is the path segment every URL
 *  and artifact directory is built from, so the server refuses it. */
export const editWorkspace = (slug: string, b: { name?: string; description?: string }) =>
  post<Workspace>(`/api/workspaces/${slug}`, b)
    .then((v) => { invalidate("/api/workspaces"); return v; });

/** Delete an empty workspace. The server refuses one holding content (409). */
export const deleteWorkspace = (slug: string) =>
  del<void>(`/api/workspaces/${slug}`)
    .then((v) => { invalidate("/api/workspaces"); return v; });


/** One row of the threshold grid: what naming at `threshold` would give. */
export type CalibrationRow = {
  threshold: number; coverage: number; precision: number;
  false_accept: number | null;
};
/** The operating point (the row at the configured `min_assign` for the
 *  modality) plus the grid it was chosen from. */
export type Calibration = {
  modality: string; threshold: number;
  precision: number; false_accept: number | null; coverage: number;
  tested: number; entities: number; impostor_observations: number;
  ceiling: number; table: CalibrationRow[];
};
/** Measured precision and false-accept on held-out content. 409 when there is
 *  too little labelled to split; the message says so. */
export const calibrate = (ws: string, modality = "voice") =>
  get<Calibration>(`/api/${ws}/admin/calibrate?modality=${modality}`);

export type Person = {
  name: string; hours: number; content_count: number;
  seen_hours?: number; seen_content_count?: number;
  /** in the gallery = this voice is a print attribution matches against.
   *  Out of it, the person exists but nothing is attributed to them. */
  in_gallery?: boolean;
};
export const people = (ws: string) =>
  get<Person[]>(`/api/${ws}/people`, ROLLUP_TTL_MS);

/** What the operator asked for per name (in/out/auto), from the admin surface.
 *  `in_gallery` on the people rollup is derived and public; which names a
 *  human forced is an editorial judgment and is not. */
export const galleryStates = (ws: string) =>
  get<{ states: Record<string, "in" | "out" | "auto"> }>(
    `/api/${ws}/admin/gallery`);

export type WorkDetail = {
  /** the numeric id a processing request names content by */
  id: number;
  external_id: string; title: string; published_at: string | null;
  extent: number; extent_shown: string; extent_label: string;
  content_type: string; locator_type: string;
  action: { label: string; href: string; external: boolean };
  chapters: { idx: number; start_pos: number; end_pos: number; title: string; at: string;
              /** positioned into the source at this chapter's start */
              action?: { label: string; href: string; external: boolean } }[];
  speakers: { name: string; minutes: number }[];
  /** `analysed` tells "no faces here" from "nothing has looked yet". */
  appears: { analysed: boolean; people: { name: string; minutes: number; confirmed: boolean }[] };
};
export const workDetail = (ws: string, externalId: string) =>
  get<WorkDetail>(`/api/${ws}/content/${encodeURIComponent(externalId)}`);

/** Whether this person's voice competes for attribution.
 *  in = always, out = never, auto = derived from how much they appear. */
export const setGallery = (ws: string, name: string, state: "in" | "out" | "auto") =>
  post<{ name: string; state: string }>(`/api/${ws}/admin/gallery`, { name, state })
    .then((v) => { invalidate(`/api/${ws}/people`);
                   invalidate(`/api/${ws}/admin/gallery`); return v; });

/** Teach the archive what has been labelled, now: starts the prints, and the
 *  dependency graph does the rest. `scoped`: re-attribute only the contents a
 *  label touched since the prints were last built. */
export const applyLabels = (ws: string, scoped = false) =>
  // the query is built outside the template: the UI/route drift check reads
  // template literals up to the first quote
  post<{ started: string[]; queued: number; then: string[]; scoped_to: number | null }>(
    `/api/${ws}/admin/apply-labels` + (scoped ? "?scoped=true" : ""))
    .then((v) => { invalidate(`/api/${ws}/admin/calibration`);
                   invalidate(`/api/${ws}/admin/work`); return v; });

/** Put one stage on hold, or lift it: recorded on the workspace, honoured by
 *  every planner, shown as the reason nothing is moving. */
export const hold = (ws: string, stage: string, holdIt: boolean) =>
  post<{ stage: string; held: boolean; holds: string[] }>(
    `/api/${ws}/admin/hold`, { stage, hold: holdIt })
    .then((v) => { invalidate(`/api/${ws}/admin/calibration`);
                   invalidate(`/api/${ws}/admin/work`); return v; });

/** Re-run one stage over everything, ignoring staleness. Queues real work. */
export const redo = (ws: string, stage: string, limit?: number) =>
  post<{ stage: string; queued: number }>(`/api/${ws}/admin/redo`, { stage, limit });

/** Rebuild the search index from the store. 409 while one is already running. */
export const reindex = (ws: string) =>
  post<Record<string, unknown>>(`/api/${ws}/admin/reindex`);

/** What the person view shows: what a reviewer can act on. Crops and
 *  co-occurrence: who someone appears alongside is the best signal that an
 *  attribution is wrong. */
export type PersonDetail = {
  name: string;
  /** Contents this entity is in at all: the union over channels. */
  content_count: number;
  /** Channels keyed by modality: `{contents, extent: {unit: n},
   *  in_contents_with}` per key, and a `+`-joined key per intersection. */
  presence: Record<string, { contents: number; extent?: Record<string, number>;
                             in_contents_with?: Record<string, number> }>;
  first_appearance: { external_id: string; title: string;
                      published_at: string; at: number } | null;
  last_appearance: { external_id: string; title: string;
                     published_at: string; at: number } | null;
  /** Crops of whichever face cluster carries this name; empty when none does,
   *  which is itself worth showing. */
  faces: string[];
  alongside: { name: string; content_count: number }[];
  moments: { ref: string; text: string; title: string; date: string;
             external_id: string; at: string; extent: number }[];
};

/** One person as the operator needs them: prints per era, why the gallery
 *  admits or refuses them, and what the last pass has not learned yet. */
export type PersonReport = {
  entity_id: number; name: string;
  eras: { era: string; labelled_s: number; has_print: boolean;
          state: "printed" | "pending" | "below_floor" | "forced" | "none" }[];
  /** `how` says which clause decided. `kind` beats both the numbers and an
   *  override: a kind that never competes never enters the gallery. */
  gallery: { state: "in" | "out"; how: "kind" | "override" | "rule";
             appearances: number; extent_s: number; failing: string[] };
  print_floor_forced: boolean;
  labels_since_pass: number;
  last_pass_at: string | null;
  /** one of the deployment's entity kinds (`entityKinds`) */
  type: string;
  aliases: string[];
  /** How every claim about them was decided, so a page can show how many
   *  were a print's guess. */
  claims: { method: string; turns: number; works: number; secs: number;
            min_confidence: number | null; max_confidence: number | null }[];
};
/** One (content, diarizer label) group: the unit complete linkage decides
 *  over, and the unit "is this the same voice" is measured at, since a
 *  cluster-level number can flatter. */
export type GroupRef = {
  content_id: number; local_label: string; cluster_id: number;
  external_id: string | null; title: string | null; date: string | null;
  n_vectors: number; secs: number;
  sim: number | null;
  /** in the cluster being asked about */
  own: boolean;
  /** the name a person put on this group, if any */
  named: string | null;
};

/** Is this cluster one person? Three tests, each with its control. */
export type Coherence = {
  groups: number;
  /** the worst pair inside the cluster; linkage guarantees `floor` */
  internal_min: number | null;
  floor: number;
  pairs: { a: GroupRef; b: GroupRef; sim: number }[];
  /** the group agreeing least with the rest, when it is unusually low */
  odd_one_out: { content_id: number; local_label: string; agreement: number } | null;
  per_group: {
    group: GroupRef;
    /** mean similarity to the rest of its own cluster */
    agreement: number | null;
    /** same voice, same sitting: the ceiling this audio allows */
    split_half: number | null;
    nearest: GroupRef[];
    /** where this group's own cluster first appears in its ranking */
    own_rank: number | null;
    nearest_stranger: number | null;
  }[];
  nearest_stranger: number | null;
  /** a stranger sits closer than the cluster does to itself: the embedding
   *  cannot separate this voice from its neighbours */
  crowded: boolean;
  /** What a similarity means here: the distributions for groups of different
   *  clusters and of one cluster, against which a bare number is readable. */
  field: {
    groups: number;
    different?: { p50: number; p95: number; p99: number; above_min_assign: number };
    same?: { p5: number; p25: number; p50: number; pairs: number };
  };
  /** its own worst pair is below the 5th percentile of what a real cluster
   *  holds */
  weak: boolean;
  stranger_percentile: number | null;
  generation: number | null;
  stale: boolean;
};

export type Neighbourhood = {
  nearest: GroupRef[];
  groups_above_min_assign: number;
  groups_above_confident: number;
  groups: number;
  share_above_min_assign: number;
  /** what share of any two groups clears that bar, so the line above can be
   *  read as unusual or ordinary */
  field_share_above_min_assign?: number;
  bars: { min_assign: number; confident_above: number };
};

/** What a print built from this cluster would claim. Both bars, always:
 *  claims below the confident bar are still made. */
export type Reach = {
  proxy: string;
  at_min_assign: { bar: number; clusters: number; hours: number };
  at_confident: { bar: number; clusters: number; hours: number };
  top: { cluster_id: number; sim: number; secs: number; named: string | null }[];
};

export type ClusterView = {
  cluster_id: number; modality: string;
  generation: number | null;
  /** absent until the cluster stage has written its centroids once */
  coherence: Coherence | null;
  neighbourhood: Neighbourhood | null;
  reach: Reach | null;
  hours: number; works: number | null; turns: number | null;
  named_share: number; named_mostly: string | null; top_share: number; mixed: boolean;
  vote: { name: string; score: number; share: number;
          rivals: { name: string; share: number; score: number }[] } | null;
  /** the same decision the queue row carries, from the same helper */
  guess: Guess;
  verdict: string | null;
  /** each says which group it came from and how much that group agrees
   *  with the rest of the cluster */
  samples: { external_id: string; title: string; start_pos: number; duration: number;
             content_id?: number; local_label?: string; agreement?: number | null;
             url: string; words: string }[];
  /** a face cluster's evidence; `content_id` + `local_label` are the group a
   *  crop was drawn from, as on `Cluster.crops` */
  crops?: { url: string; external_id: string; track: number; start_pos: number;
            content_id?: number; local_label?: string;
            agreement?: number | null }[];
  sides: { name: string; turns: number; seconds: number;
           samples: { external_id: string; title: string; start_pos: number;
                      duration: number; url: string; words: string }[] }[];
  /** the groups with only a few seconds, where strays hide; the samples
   *  above are the cluster's longest turns */
  small_groups?: { below_s: number; count: number; seconds: number;
                   groups: { content_id: number; local_label: string; seconds: number;
                             sample: { external_id: string; title: string; start_pos: number;
                                       url: string; words: string } | null }[];
                   all: [number, string][] } | null;
  /** short runs far outside where this voice talks in a content: they share
   *  a diarizer label with the real clip, so no group is small */
  stray_bits?: { count: number; seconds: number; skipped?: string;
                 bits: { content_id: number; external_id: string; title: string; start_pos: number;
                         seconds: number; observation_ids: number[]; url: string }[];
                 all: number[] } | null;
};
export const cluster = (ws: string, id: number, modality = "voice") =>
  get<ClusterView>(`/api/${ws}/admin/cluster/${id}?modality=${modality}`, 30_000);

/** The exact reference every reviewed thing shares: content, second, words,
 *  who is claimed. The public site's own resolution, so operator and reader
 *  see one moment. */
export type MomentView = {
  ref: string; external_id: string; content_id: number; content_title: string;
  published_at: string | null; seconds: number; chapter: string | null;
  speaker: string | null; speaker_verified: boolean | null; text: string | null;
  clip: { start: number; end: number }; url: string;
  lines: { start_pos: number; end_pos: number; text: string;
           speaker?: string | null; speaker_verified?: boolean | null }[];
};
export const moment = (ws: string, externalId: string, seconds: number) =>
  get<MomentView>(`/api/${ws}/admin/moment/${encodeURIComponent(externalId)}/${seconds}`, 60_000);

export const personReport = (ws: string, name: string, modality = "voice") =>
  get<PersonReport>(`/api/${ws}/admin/person/${encodeURIComponent(name)}?modality=${modality}`, 5_000);
/** An exception, not a configuration change: the floor still governs everyone
 *  else. Recorded on the person's own row; takes effect on the next pass. */
export const setPrintFloor = (ws: string, name: string, force: boolean) =>
  post<{ print_floor_forced: boolean }>(
    `/api/${ws}/admin/person/${encodeURIComponent(name)}/print-floor`, { force })
    // exactly this person's report, a real route, as the UI/route drift check requires
    .then((v) => { invalidate(`/api/${ws}/admin/person/${encodeURIComponent(name)}`); return v; });

/** Disown one machine method's claims about a person. A human verdict is
 *  refused: those are undone by run in the ledger. */
export const clearClaims = (ws: string, name: string, method: string, modality = "voice") =>
  post<{ removed: number; method: string }>(
    `/api/${ws}/admin/person/${encodeURIComponent(name)}/claims/clear`, { method, modality })
    .then((v) => { invalidate(`/api/${ws}/admin/person/${encodeURIComponent(name)}`);
                   invalidate(`/api/${ws}/admin/review`); return v; });

/** Every cluster a person's face is claimed in, widest date span first, with
 *  crops from that cluster: for checking the name is right, which the gallery
 *  crops cannot show. */
export type FaceCluster = {
  cluster_id: number; observations: number; works: number;
  first: string | null; last: string | null; years: number;
  methods: Record<string, { observations: number; lo: number | null; hi: number | null }>;
  crops: { url: string; external_id: string; track: number; start_pos: number;
           content_id?: number; local_label?: string; agreement?: number | null;
           /** which observation this crop is: what a portrait is pinned by */
           observation_id?: number }[];
};

/** Choose which face stands for a person, or release one. A pinned portrait
 *  survives every rebuild; a crop carrying only a proposal is refused. */
export const pinPortrait = (ws: string, name: string, observation_id: number, pin = true) =>
  post<{ name: string; pinned: boolean; sequence_number?: number; released?: number }>(
    `/api/${ws}/admin/person/${encodeURIComponent(name)}/portrait`,
    { observation_id, pin });

export const personFaces = (ws: string, name: string) =>
  get<{ name: string; modality: string; clusters: FaceCluster[]; observations: number;
        cluster_count: number; not_shown: number;
        portraits: { external_id: string | null; track: number | null;
                     start_pos: number | null; key: string | null }[] }>(
    `/api/${ws}/admin/person/${encodeURIComponent(name)}/faces`);

export const person = (ws: string, name: string) =>
  get<PersonDetail>(`/api/${ws}/person/${encodeURIComponent(name)}?limit=6`);
