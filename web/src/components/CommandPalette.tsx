import { useEffect, useMemo, useRef, useState } from "react";
import { api, type SearchHit, type SessionSummary } from "../api";
import { useDebounced } from "../lib/hooks";
import { navigate, sessionHref, withParams } from "../lib/router";
import { fmtDate, sourceLabel, titleOf } from "../lib/format";
import { SourceIcon, IconSearch, IconSpark } from "./icons";

interface Item {
  key: string;
  group: string;
  title: string;
  meta?: string;
  source?: string;
  href: string;
}

const VIEWS: Item[] = [
  { key: "v-replay", group: "Go to", title: "Replay", meta: "Failure signals, instruction fixes and eval runs", href: "#/replay" },
  { key: "v-map", group: "Go to", title: "Map", meta: "Semantic atlas of all sessions", href: "#/map" },
  { key: "v-browse", group: "Go to", title: "Browse", meta: "Sessions by project, source, model", href: "#/browse" },
  { key: "v-messages", group: "Go to", title: "Messages", meta: "Messages by model and provider", href: "#/messages" },
  { key: "v-status", group: "Go to", title: "Status", meta: "Collector and index health", href: "#/status" },
];

export function CommandPalette({ onClose }: { onClose: () => void }) {
  const [q, setQ] = useState("");
  const dq = useDebounced(q.trim(), 180);
  const [sessions, setSessions] = useState<SessionSummary[]>([]);
  const [hits, setHits] = useState<SearchHit[]>([]);
  const [loading, setLoading] = useState(false);
  const [sel, setSel] = useState(0);
  const inputRef = useRef<HTMLInputElement>(null);
  const listRef = useRef<HTMLDivElement>(null);

  useEffect(() => inputRef.current?.focus(), []);

  useEffect(() => {
    if (!dq) {
      setSessions([]);
      setHits([]);
      return;
    }
    const ctl = new AbortController();
    setLoading(true);
    Promise.allSettled([
      api.sessions({ q: dq, limit: 8, sort: "updated" }, ctl.signal),
      api.search(dq, "semantic", 8, ctl.signal),
    ]).then(([s, h]) => {
      if (ctl.signal.aborted) return;
      setSessions(s.status === "fulfilled" ? s.value.items : []);
      setHits(h.status === "fulfilled" ? h.value.items : []);
      setLoading(false);
    });
    return () => ctl.abort();
  }, [dq]);

  const items = useMemo<Item[]>(() => {
    if (!q.trim()) return VIEWS;
    const out: Item[] = [
      {
        key: "search-all",
        group: "Search",
        title: `Search everything for “${q.trim()}”`,
        meta: "Semantic and full-text results",
        href: withParams("search", { q: q.trim() }),
      },
    ];
    for (const s of sessions)
      out.push({
        key: `s-${s.id}`,
        group: "Sessions",
        title: titleOf(s),
        meta: `${sourceLabel(s.source)} · ${fmtDate(s.updated_at)}`,
        source: s.source,
        href: sessionHref(s.id),
      });
    for (const h of hits)
      out.push({
        key: `h-${h.session_id}-${h.segment_id ?? h.message_id}`,
        group: "Related turns",
        title: h.label || h.session_title || "Untitled",
        meta: h.session_title && h.label ? h.session_title : h.snippet?.slice(0, 90),
        href: sessionHref(h.session_id, h.message_id != null ? { m: h.message_id } : { seq: h.first_seq }),
      });
    return out;
  }, [q, sessions, hits]);

  useEffect(() => setSel(0), [items]);
  useEffect(() => {
    listRef.current?.querySelector(`[data-idx="${sel}"]`)?.scrollIntoView({ block: "nearest" });
  }, [sel]);

  const go = (it: Item | undefined) => {
    if (!it) return;
    navigate(it.href);
    onClose();
  };

  let lastGroup = "";
  return (
    <div className="palette-backdrop" onMouseDown={onClose}>
      <div
        className="palette"
        role="dialog"
        aria-modal="true"
        aria-label="Search"
        onMouseDown={(e) => e.stopPropagation()}
        onKeyDown={(e) => {
          if (e.key === "Escape") onClose();
          else if (e.key === "ArrowDown") {
            e.preventDefault();
            setSel((s) => Math.min(items.length - 1, s + 1));
          } else if (e.key === "ArrowUp") {
            e.preventDefault();
            setSel((s) => Math.max(0, s - 1));
          } else if (e.key === "Enter") {
            e.preventDefault();
            go(items[sel]);
          }
        }}
      >
        <div className="palette-input">
          <IconSearch size={16} />
          <input spellCheck={false}
            ref={inputRef}
            value={q}
            onChange={(e) => setQ(e.target.value)}
            placeholder="Search sessions, turns and topics…"
            aria-label="Search query"
          />
          {loading && <span className="spinner" aria-label="Loading" />}
          <kbd>Esc</kbd>
        </div>
        <div className="palette-list" ref={listRef} role="listbox">
          {items.map((it, i) => {
            const header = it.group !== lastGroup ? it.group : null;
            lastGroup = it.group;
            return (
              <div key={it.key}>
                {header && <div className="palette-group">{header}</div>}
                <button
                  data-idx={i}
                  role="option"
                  aria-selected={i === sel}
                  className="palette-item"
                  onMouseEnter={() => setSel(i)}
                  onClick={() => go(it)}
                >
                  <span className="palette-icon">
                    {it.source ? <SourceIcon source={it.source} /> : it.group === "Related turns" ? <IconSpark /> : <IconSearch size={14} />}
                  </span>
                  <span className="palette-title">{it.title}</span>
                  {it.meta && <span className="palette-meta">{it.meta}</span>}
                </button>
              </div>
            );
          })}
          {q.trim() && !loading && sessions.length === 0 && hits.length === 0 && dq === q.trim() && (
            <div className="palette-empty">No sessions match. Press Enter to run a full search.</div>
          )}
        </div>
      </div>
    </div>
  );
}
