import { useStatus } from "../lib/status";
import { fmtAgo, fmtNum } from "../lib/format";
import { IconSearch } from "./icons";

const TABS = [
  { id: "replay", label: "Replay", href: "#/replay" },
  { id: "map", label: "Map", href: "#/map" },
  { id: "browse", label: "Browse", href: "#/browse" },
  { id: "messages", label: "Messages", href: "#/messages" },
  { id: "search", label: "Search", href: "#/search" },
  { id: "status", label: "Status", href: "#/status" },
];

const isMac = navigator.platform.toLowerCase().includes("mac");

export function TopBar({ view, onOpenPalette }: { view: string; onOpenPalette: () => void }) {
  const { status, online } = useStatus();
  // A map rebuild runs beside collection; show it while the collector is otherwise idle.
  const mapping = Boolean(status?.collector?.map_build_started_at);
  const raw = status?.collector?.state ?? "unknown";
  const state = mapping && ["idle", "watching"].includes(raw) ? "mapping" : raw;
  const busy = online && !["idle", "watching", "unknown"].includes(state);

  return (
    <header className="topbar">
      <a className="brand" href="#/replay" aria-label="Agent Replay home">
        <svg width="20" height="20" viewBox="0 0 20 20" aria-hidden="true">
          <circle cx="6.5" cy="8" r="2.4" fill="var(--ion)" />
          <circle cx="14" cy="6" r="1.6" fill="var(--k-user)" />
          <circle cx="12" cy="14" r="2" fill="var(--k-agent)" />
          <path d="M6.5 8L14 6M6.5 8L12 14M14 6L12 14" stroke="var(--fog)" strokeWidth="0.6" opacity="0.7" />
        </svg>
        <span>Agent Replay</span>
      </a>
      <nav className="tabs" aria-label="Views">
        {TABS.map((t) => (
          <a key={t.id} href={t.href} className="tab" aria-current={view === t.id ? "page" : undefined}>
            {t.label}
          </a>
        ))}
      </nav>
      <div className="topbar-right">
        <button className="search-trigger" onClick={onOpenPalette} aria-label="Search (Ctrl+K)">
          <IconSearch size={14} />
          <span>Search sessions</span>
          <kbd>{isMac ? "⌘" : "Ctrl"} K</kbd>
        </button>
        <a
          href="#/status"
          className={`live ${online ? (busy ? "live-busy" : "live-ok") : "live-down"}`}
          title={
            online
              ? `Collector ${state} · updated ${fmtAgo(status?.collector?.updated_at)} · ${fmtNum(status?.totals?.sessions)} sessions`
              : "API unreachable"
          }
        >
          <i />
          <span>{online ? (busy ? state : "live") : "offline"}</span>
        </a>
      </div>
    </header>
  );
}
