import { useStatus } from "../lib/status";
import { fmtAgo, fmtBytes, fmtDateTime, fmtNum, sourceLabel } from "../lib/format";
import { SourceIcon } from "../components/icons";
import { css, sourceColor } from "../lib/colors";

function Stat({ label, value, sub }: { label: string; value: string; sub?: string }) {
  return (
    <div className="stat">
      <div className="stat-value">{value}</div>
      <div className="stat-label">{label}</div>
      {sub && <div className="stat-sub">{sub}</div>}
    </div>
  );
}

export function StatusView() {
  const { status, online, lastPoll, refresh } = useStatus();
  if (!status)
    return (
      <div className="status-view">
        <div className="list-empty">{online ? "Loading status…" : "The API is not reachable. Start it with `agent-replay serve`, then wait for the next check."}</div>
      </div>
    );
  const t = status.totals;
  const c = status.collector ?? {};
  // Totals are shown once, in the headline stats above.
  const extra = Object.entries(c).filter(
    ([k]) => !["state", "updated_at", "sessions", "messages", "archive_files", "segments", "embedded"].includes(k),
  );
  const embeddedPct = t.segments ? Math.round((t.embedded / t.segments) * 100) : 0;

  return (
    <div className="status-view">
      <header className="status-head">
        <h1>Index status</h1>
        <p className="dim">
          {online ? "Live" : "Offline"} · checked {fmtAgo(lastPoll / 1000)} ·{" "}
          <button className="link-btn" onClick={refresh}>
            Check now
          </button>
        </p>
      </header>

      <div className="stats">
        <Stat label="Sessions" value={fmtNum(t.sessions)} sub={`${fmtNum(t.visible_sessions)} visible`} />
        <Stat label="Messages" value={fmtNum(t.messages)} sub="in visible sessions · copies not counted" />
        <Stat label="Turns (segments)" value={fmtNum(t.segments)} sub={`${fmtNum(t.embedded)} embedded · ${embeddedPct}%`} />
        <Stat label="Archive" value={fmtBytes(t.archive_bytes)} sub={`${fmtNum(t.archive_files)} files`} />
      </div>

      <div className="status-grid">
        <section className="panel">
          <h2>Collector</h2>
          <dl className="kv">
            <dt>State</dt>
            <dd>
              <span className={`state-pill state-${c.state ?? "unknown"}`}>{c.state || "not reported"}</span>
            </dd>
            <dt>Updated</dt>
            <dd>{c.updated_at ? `${fmtDateTime(c.updated_at)} (${fmtAgo(c.updated_at)})` : "—"}</dd>
            {extra.map(([k, v]) => (
              <div key={k} className="kv-row">
                <dt>{k.replace(/_/g, " ")}</dt>
                <dd className="mono-sm">
                  {typeof v === "number" && /(_at|_cycle)$/.test(k) && v > 1e9
                    ? `${fmtDateTime(v)} (${fmtAgo(v)})`
                    : typeof v === "number"
                      ? fmtNum(v)
                      : typeof v === "object"
                        ? JSON.stringify(v)
                        : String(v)}
                </dd>
              </div>
            ))}
          </dl>
        </section>

        <section className="panel">
          <h2>Semantic map</h2>
          <dl className="kv">
            <dt>Built</dt>
            <dd>{status.map.built_at ? `${fmtDateTime(status.map.built_at)} (${fmtAgo(status.map.built_at)})` : "Not built yet"}</dd>
            <dt>Sessions</dt>
            <dd>{fmtNum(status.map.sessions)}</dd>
            <dt>Topics</dt>
            <dd>
              {fmtNum(status.map.topics)} across {status.map.levels} level{status.map.levels === 1 ? "" : "s"}
            </dd>
            <dt>Embedding</dt>
            <dd className="mono-sm">
              {status.embedding.model} <span className="dim">({status.embedding.backend})</span>
            </dd>
          </dl>
        </section>

        <section className="panel">
          <h2>Storage</h2>
          <dl className="kv">
            <dt>Archive</dt>
            <dd className="mono-sm break">{status.archive_dir}</dd>
            <dt>Index</dt>
            <dd className="mono-sm break">{status.db_path}</dd>
          </dl>
        </section>
      </div>

      <section className="panel">
        <h2>Sources</h2>
        <table className="table">
          <thead>
            <tr>
              <th>Source</th>
              <th className="num">Sessions</th>
              <th className="num">Files</th>
              <th className="num">Size</th>
              <th>Last sync</th>
            </tr>
          </thead>
          <tbody>
            {status.sources.map((s) => (
              <tr key={s.id}>
                <td>
                  <span className="src-cell" style={{ color: css(sourceColor(s.id)) }}>
                    <SourceIcon source={s.id} />
                  </span>
                  {s.label || sourceLabel(s.id)}
                </td>
                <td className="num">{fmtNum(s.sessions)}</td>
                <td className="num">{fmtNum(s.files)}</td>
                <td className="num">{typeof s.bytes === "number" ? fmtBytes(s.bytes) : "—"}</td>
                <td title={fmtDateTime(s.last_sync)}>{fmtAgo(s.last_sync)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>
    </div>
  );
}
