import { useSyncExternalStore } from "react";

export interface Route {
  /** First path segment: replay | map | browse | messages | search | status */
  view: string;
  /** Remaining decoded path segments. */
  rest: string[];
  params: URLSearchParams;
  hash: string;
}

function parse(hash: string): Route {
  const raw = hash.replace(/^#\/?/, "");
  const qi = raw.indexOf("?");
  const path = qi >= 0 ? raw.slice(0, qi) : raw;
  const query = qi >= 0 ? raw.slice(qi + 1) : "";
  const parts = path.split("/").filter(Boolean);
  // Session ids are encoded as one segment; decode each segment.
  const decoded = parts.map((p) => {
    try {
      return decodeURIComponent(p);
    } catch {
      return p;
    }
  });
  return { view: decoded[0] || "replay", rest: decoded.slice(1), params: new URLSearchParams(query), hash };
}

let current = parse(window.location.hash);
const listeners = new Set<() => void>();
window.addEventListener("hashchange", () => {
  current = parse(window.location.hash);
  listeners.forEach((l) => l());
});

export function useRoute(): Route {
  return useSyncExternalStore(
    (cb) => {
      listeners.add(cb);
      return () => listeners.delete(cb);
    },
    () => current,
  );
}

export function navigate(hash: string, replace = false) {
  const h = hash.startsWith("#") ? hash : `#${hash}`;
  if (replace) {
    history.replaceState(null, "", h);
    current = parse(h);
    listeners.forEach((l) => l());
  } else {
    window.location.hash = h;
  }
}

export function sessionHref(id: string, opts: { m?: number | null; seq?: number | null; reveal?: string } = {}): string {
  const sp = new URLSearchParams();
  if (opts.m != null) sp.set("m", String(opts.m));
  if (opts.seq != null) sp.set("seq", String(opts.seq));
  if (opts.reveal) sp.set("reveal", opts.reveal);
  const q = sp.toString();
  return `#/browse/${encodeURIComponent(id)}${q ? `?${q}` : ""}`;
}

export function withParams(view: string, params: Record<string, string | null | undefined>): string {
  const sp = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) if (v) sp.set(k, v);
  const q = sp.toString();
  return `#/${view}${q ? `?${q}` : ""}`;
}
