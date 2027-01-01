// Typed client for the Agent Replay JSON API (see docs/API.md).

export type Kind =
  | "user"
  | "agent"
  | "thinking"
  | "output"
  | "tool_call"
  | "tool_result"
  | "context"
  | "event";

export const KINDS: Kind[] = ["user", "agent", "thinking", "output", "tool_call", "tool_result", "context", "event"];

export interface SessionSummary {
  id: string;
  source: string;
  harness: string | null;
  provider: string | null;
  model: string | null;
  models: string[];
  providers: string[];
  title: string | null;
  project: string | null;
  git_branch: string | null;
  started_at: number | null;
  updated_at: number | null;
  parent_id: string | null;
  root_id: string | null;
  relation: string | null;
  origin: string | null;
  n_messages: number;
  counts: Partial<Record<Kind, number>>;
  n_children: number;
  hidden: boolean;
}

export interface SessionDetail {
  session: SessionSummary & { extra?: Record<string, unknown>; archive_path?: string | null };
  parent: SessionSummary | null;
  ancestors: SessionSummary[];
  children: SessionSummary[];
  mirrors: SessionSummary[];
  mirror_of: SessionSummary | null;
  links: { src: string; dst: string; kind: string }[];
}

export interface Message {
  id: number;
  uid: string;
  session_id: string;
  seq: number;
  ts: number | null;
  kind: Kind;
  final: boolean;
  direction: "in" | "out" | "reply" | null;
  author_kind: string | null;
  author: string | null;
  recipient: string | null;
  provider: string | null;
  model: string | null;
  tool: string | null;
  link_session: string | null;
  text: string;
  text_len: number;
  truncated: boolean;
  inherited: boolean;
  session_title?: string | null;
  session_source?: string | null;
}

export interface Page<T> {
  total: number;
  offset?: number;
  items: T[];
}

export interface Status {
  archive_dir: string;
  db_path: string;
  collector: { state: string; updated_at: number; [k: string]: unknown };
  totals: {
    sessions: number;
    visible_sessions: number;
    messages: number;
    segments: number;
    embedded: number;
    archive_files: number;
    archive_bytes: number;
    [k: string]: number;
  };
  sources: { id: string; label: string; sessions: number; files: number; last_sync: number | null; [k: string]: unknown }[];
  embedding: { backend: string; model: string; [k: string]: unknown };
  map: { built_at: number | null; sessions: number; topics: number; levels: number; [k: string]: unknown };
}

export interface Facet {
  id: string;
  label?: string;
  provider?: string | null;
  count: number;
}

export interface Facets {
  sources: Facet[];
  providers: Facet[];
  models: Facet[];
  harnesses: Facet[];
  projects: Facet[];
  kinds: Facet[];
}

export type GroupBy = "project" | "source" | "provider" | "model" | "date";

export interface TreeGroup {
  key: string;
  label: string;
  count: number;
  latest: number | null;
}

export interface SearchHit {
  session_id: string;
  session_title: string | null;
  segment_id: number | null;
  /** Not in docs/API.md, but sent for semantic hits: the turn's index and first message seq. */
  segment_idx?: number | null;
  first_seq?: number | null;
  message_id: number | null;
  score: number;
  snippet: string;
  label: string | null;
  ts: number | null;
  kind: Kind | null;
  model: string | null;
  provider: string | null;
  x: number | null;
  y: number | null;
}

export interface MapSession {
  id: string;
  x: number;
  y: number;
  title: string | null;
  source: string;
  provider: string | null;
  model: string | null;
  harness: string | null;
  project: string | null;
  started_at: number | null;
  updated_at: number | null;
  n_messages: number;
  parent_id: string | null;
  relation: string | null;
  topic_path: number[];
}

export interface MapTopic {
  id: number;
  level: number;
  parent_id: number | null;
  label: string;
  keywords: string[];
  x: number;
  y: number;
  radius: number;
  size: number;
  /** Same sessions as its parent (the cluster doesn't split at this level): no label of its own. */
  same_as_parent?: boolean;
}

export interface MapData {
  built_at: number | null;
  bounds: [number, number, number, number];
  levels: number;
  sessions: MapSession[];
  topics: MapTopic[];
  edges: { src: string; dst: string; kind: string }[];
  /** Built from vectors of earlier embedding settings; a rebuild follows re-embedding. */
  stale?: boolean;
}

export interface Segment {
  id: number;
  session_id: string;
  idx: number;
  x: number;
  y: number;
  label: string;
  ts: number | null;
  subtopic: number;
  first_seq: number;
  last_seq: number;
}

export interface Subtopic {
  session_id: string;
  idx: number;
  label: string;
  x: number;
  y: number;
  size: number;
}

export interface SegmentData {
  segments: Segment[];
  subtopics: Subtopic[];
}

export class ApiError extends Error {
  constructor(
    public status: number,
    public url: string,
    message: string,
  ) {
    super(message);
  }
}

type Params = Record<string, string | number | boolean | null | undefined>;

export function qs(params: Params): string {
  const sp = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) {
    if (v === undefined || v === null || v === "" || v === false) continue;
    sp.set(k, v === true ? "1" : String(v));
  }
  const s = sp.toString();
  return s ? `?${s}` : "";
}

export async function get<T>(path: string, params: Params = {}, signal?: AbortSignal): Promise<T> {
  const url = `api${path}${qs(params)}`;
  const res = await fetch(url, { signal, headers: { Accept: "application/json" } });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = body.detail ? (typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail)) : detail;
    } catch {
      /* not json */
    }
    throw new ApiError(res.status, url, `${res.status} ${detail}`);
  }
  return res.json() as Promise<T>;
}

const enc = encodeURIComponent;

// /api/facets is slow (seconds) on a large index; share one result for a minute.
let facetsCache: { at: number; p: Promise<Facets> } | null = null;
function cachedFacets(signal?: AbortSignal): Promise<Facets> {
  if (!facetsCache || Date.now() - facetsCache.at > 60_000) {
    const p = get<Facets>("/facets");
    facetsCache = { at: Date.now(), p };
    p.catch(() => (facetsCache = null));
  }
  const p = facetsCache.p;
  if (!signal) return p;
  return new Promise((resolve, reject) => {
    signal.addEventListener("abort", () => reject(new DOMException("Aborted", "AbortError")), { once: true });
    p.then(resolve, reject);
  });
}

export const api = {
  status: (signal?: AbortSignal) => get<Status>("/status", {}, signal),
  facets: (signal?: AbortSignal) => cachedFacets(signal),
  tree: (by: GroupBy, signal?: AbortSignal) => get<{ by: GroupBy; groups: TreeGroup[] }>("/tree", { by }, signal),
  sessions: (params: Params, signal?: AbortSignal) => get<Page<SessionSummary>>("/sessions", params, signal),
  session: (id: string, signal?: AbortSignal) => get<SessionDetail>(`/sessions/${enc(id)}`, {}, signal),
  messages: (id: string, params: Params, signal?: AbortSignal) =>
    get<Page<Message>>(`/sessions/${enc(id)}/messages`, params, signal),
  fullText: (messageId: number, signal?: AbortSignal) => get<{ text: string; complete: boolean }>(`/messages/${messageId}/full`, {}, signal),
  feed: (params: Params, signal?: AbortSignal) =>
    get<{ items: Message[]; next_before: number | null; next_before_id: number | null }>("/messages", params, signal),
  search: (q: string, mode: "semantic" | "text", limit = 50, signal?: AbortSignal) =>
    get<{ mode: string; items: SearchHit[] }>("/search", { q, mode, limit }, signal),
  map: (signal?: AbortSignal) => get<MapData>("/map", {}, signal),
  segments: (sessionId?: string, signal?: AbortSignal) =>
    get<SegmentData>("/map/segments", { session_id: sessionId }, signal),
};
