import { useEffect, useRef, useState } from "react";
import { get } from "../api";
import { sourceLabel } from "../lib/format";
import { useAsync } from "../lib/hooks";
import { sessionHref, type Route } from "../lib/router";
import { ReplayFixes } from "./ReplayFixes";
import { ReplayRuns } from "./ReplayRuns";
import "../styles/replay.css";

interface Hit {
  kind: string;
  category: string;
  evidence: string;
  seq: number;
  prompt_seq: number | null;
  model: string | null;
}
interface Session {
  session_id: string;
  title: string;
  source: string;
  project: string;
  hits: Hit[];
  hit_count: number;
}
interface Signal {
  category: string;
  sessions: number;
  description: string;
}
interface Models {
  mode: string;
  selected: Array<{ family: string; model: string; reasons: string[] }>;
  sessions_excluded: number;
}
interface Report {
  sources: string[];
  models: Models;
  sessions_scanned: number;
  sessions_with_failures: number;
  signals: Signal[];
  hit_counts: Record<string, number>;
  sessions: Session[];
  matching: number;
}
interface Draft {
  id: string;
  prompt: string;
}
const pageSize = 12;
const labels: Record<string, string> = {
  test_failure: "Failed tests",
  user_correction: "User corrections",
  tool_error: "Tool errors",
  missing_path: "Missing paths",
  incomplete: "Unfinished turns",
  turn_aborted: "Interrupted turns",
  permission_denied: "Permission issues",
  context_pressure: "Context compaction",
  api_error: "Provider errors",
};

function DraftEditor({ draft }: { draft: Draft }) {
  const [prompt, setPrompt] = useState(draft.prompt);
  const [expected, setExpected] = useState("");
  const excess = Array.from(prompt).length - 128000;
  function save() {
    const checks = expected.trim() ? [{ kind: "contains", needles: [expected] }] : [];
    const content = JSON.stringify({ ...draft, prompt, checks }, null, 2);
    const link = document.createElement("a");
    link.download = draft.id + ".json";
    link.href = URL.createObjectURL(new Blob([content], { type: "application/json" }));
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  }
  return (
    <>
      <label>
        Prompt
        <textarea value={prompt} onChange={(e) => setPrompt(e.target.value)} rows={7} aria-invalid={excess > 0} />
      </label>
      {excess > 0 && (
        <p role="alert">Shorten the prompt by {excess.toLocaleString()} characters to fit the 128,000-character limit.</p>
      )}
      <label>
        Required answer text <span>· optional</span>
        <input
          value={expected}
          onChange={(e) => setExpected(e.target.value)}
          maxLength={128000}
          placeholder="Exact phrase to check, ignoring case"
        />
      </label>
      <p>
        Review the prompt for private data. For code changes, add starting files and behavioral checks to the
        downloaded JSON before running it.
      </p>
      <button className="rp-primary" disabled={!prompt.trim() || excess > 0} onClick={save}>
        {expected.trim() ? "Download task" : "Download draft"}
      </button>
    </>
  );
}

function Editor({ session, seq, close }: { session: string; seq: number; close: () => void }) {
  const ref = useRef<HTMLDialogElement>(null);
  const draft = useAsync(
    (signal) => get<Draft>("/replay/draft", { session_id: session, seq }, signal),
    [session, seq],
  );
  useEffect(() => {
    const el = ref.current!;
    el.showModal();
    return () => el.close();
  }, []);
  return (
    <dialog className="rp-dialog" ref={ref} onCancel={close} aria-labelledby="rp-create">
      <div className="rp-row">
        <h2 id="rp-create">Create an eval</h2>
        <button onClick={close} aria-label="Close editor">
          Close
        </button>
      </div>
      {draft.error ? (
        <p role="alert">{draft.error.message}</p>
      ) : draft.data ? (
        <DraftEditor draft={draft.data} />
      ) : (
        <p>Reading turn…</p>
      )}
    </dialog>
  );
}

function Evidence({
  session,
  selected,
  allModels,
  edit,
}: {
  session: Session;
  selected: string;
  allModels: boolean;
  edit: (seq: number) => void;
}) {
  const [more, setMore] = useState(false);
  const [offset, setOffset] = useState(0);
  const page = useAsync(
    (signal) =>
      offset === 0
        ? Promise.resolve({ hits: session.hits, hit_count: session.hit_count, offset })
        : get<{ hits: Hit[]; hit_count: number; offset: number }>(
            "/replay/hits",
            { session_id: session.session_id, category: selected, all_models: allModels, offset, limit: pageSize },
            signal,
          ),
    [session, selected, allModels, offset],
  );
  const current = offset === 0 ? session : page.data?.offset === offset ? page.data : undefined;
  const hits = more ? current?.hits ?? [] : session.hits.slice(0, 1);
  const count = current?.hit_count ?? session.hit_count;
  return (
    <article className="rp-session">
      <div className="rp-row">
        <a className="rp-title" href={sessionHref(session.session_id, { seq: session.hits[0].seq, reveal: session.hits[0].kind })}>
          {session.title}
        </a>
        <span className="rp-tags">{sourceLabel(session.source)}</span>
      </div>
      {hits.map((hit) => (
        <div className="rp-evidence" key={hit.category + hit.seq}>
          <div>
            <a href={sessionHref(session.session_id, { seq: hit.seq, reveal: hit.kind })}>
              #{hit.seq} {!selected && labels[hit.category]}
            </a>
            {hit.model && <span className="rp-tags"> · {hit.model}</span>}
            <p dir="auto">{hit.evidence}</p>
          </div>
          {hit.prompt_seq != null && (
            <button className="rp-link" onClick={() => edit(hit.prompt_seq!)}>
              Create eval
            </button>
          )}
        </div>
      ))}
      {session.hits.length > 1 && (
        <button
          className="rp-more"
          onClick={() => {
            setOffset(0);
            setMore(!more);
          }}
          aria-expanded={more}
        >
          {more ? "Show less" : "Show " + (session.hits.length - 1) + " more"}
        </button>
      )}
      {more && (offset > 0 || count > pageSize) && (
        <div className="rp-pager">
          <button disabled={!offset} onClick={() => setOffset(offset - pageSize)}>
            Previous hits
          </button>
          {offset > 0 && page.error ? (
            <button onClick={page.reload}>Retry loading hits</button>
          ) : (
            <span aria-live="polite">
              {!current ? "Loading hits…" : hits.length ? `${offset + 1}–${offset + hits.length} of ${count} hits` : "No more hits"}
            </span>
          )}
          <button disabled={!current || offset + pageSize >= count} onClick={() => setOffset(offset + pageSize)}>
            Next hits
          </button>
        </div>
      )}
    </article>
  );
}

function Signals() {
  const [source, setSource] = useState("");
  const [recent, setRecent] = useState(500);
  const [allModels, setAllModels] = useState(false);
  const [category, setCategory] = useState("");
  const [offset, setOffset] = useState(0);
  const [editing, setEditing] = useState<{ session: string; seq: number } | null>(null);
  function filter(value: string) {
    setCategory(value);
    setOffset(0);
  }
  const { data, error, loading, reload } = useAsync(
    (signal) => get<Report>("/replay/report", { source, category, recent, all_models: allModels, limit: pageSize, offset }, signal),
    [source, category, recent, allModels, offset],
  );
  const current = data?.signals.find((s) => s.category === category);
  return (
    <>
      <div className="rp-row rp-toolbar">
        <div>
          <select
            aria-label="Source"
            value={source}
            onChange={(e) => {
              setSource(e.target.value);
              filter("");
            }}
          >
            <option value="">All sources</option>
            {data?.sources.map((s) => (
              <option key={s} value={s}>
                {sourceLabel(s)}
              </option>
            ))}
          </select>
          <select
            aria-label="Scan window"
            value={recent}
            onChange={(e) => {
              setRecent(Number(e.target.value));
              filter("");
            }}
          >
            {[50, 200, 500, 1000, 2000].map((n) => (
              <option key={n} value={n}>
                Latest {n.toLocaleString()} sessions
              </option>
            ))}
          </select>
          <label className="rp-check">
            <input
              type="checkbox"
              checked={allModels}
              onChange={(e) => {
                setAllModels(e.target.checked);
                filter("");
              }}
            />
            All models
          </label>
          <button onClick={reload} disabled={loading}>
            {loading ? "Scanning…" : "Refresh"}
          </button>
        </div>
        <span>Signals can include errors the agent later fixed.</span>
      </div>
      {error ? (
        <p role="alert" className="rp-empty">
          {error.message}
        </p>
      ) : (
        data && (
          <div className="rp-columns" aria-busy={loading} inert={loading}>
            <aside>
              <h2>Failure signals</h2>
              <div className="rp-count">
                <strong>{data.sessions_with_failures.toLocaleString()}</strong> of{" "}
                {data.sessions_scanned.toLocaleString()} sessions flagged
              </div>
              <button className="rp-all" aria-pressed={!category} onClick={() => filter("")}>
                All flagged sessions <span>{data.sessions_with_failures}</span>
              </button>
              {data.signals.map((s) => (
                <button
                  className="rp-bar"
                  key={s.category}
                  aria-pressed={category === s.category}
                  onClick={() => filter(category === s.category ? "" : s.category)}
                >
                  <span className="rp-row">
                    {labels[s.category]}
                    <b>{s.sessions}</b>
                  </span>
                  <span className="rp-track">
                    <i style={{ width: (s.sessions / data.sessions_scanned) * 100 + "%" }} />
                  </span>
                </button>
              ))}
              {data.signals.length > 0 && <small>Each session counts once per category.</small>}
              {data.models.selected.length > 0 && (
                <div className="rp-models">
                  <h3>Models counted</h3>
                  {data.models.selected.map((m) => (
                    <p key={m.model}>
                      <code>{m.model}</code>
                      {m.reasons.join(", ")}
                    </p>
                  ))}
                  {data.models.sessions_excluded > 0 && (
                    <p>{data.models.sessions_excluded.toLocaleString()} sessions on other models are left out.</p>
                  )}
                </div>
              )}
            </aside>
            <section className="rp-list">
              <div className="rp-row">
                <h2>{category ? labels[category] : "Flagged sessions"}</h2>
                <span className="rp-tags">
                  {data.matching} sessions{current && " · " + data.hit_counts[category] + " hits"}
                </span>
              </div>
              {current && <p className="rp-note">{current.description}</p>}
              {data.sessions.map((s) => (
                <Evidence
                  session={s}
                  selected={category}
                  allModels={allModels}
                  key={category + s.session_id}
                  edit={(seq) => setEditing({ session: s.session_id, seq })}
                />
              ))}
              {!data.matching && (
                <p className="rp-empty">
                  {data.sessions_scanned
                    ? "No matching signals. Try a different source or a wider window."
                    : "No indexed sessions yet. Run agent-replay collect to build your first archive."}
                </p>
              )}
              {(offset > 0 || data.matching > pageSize) && (
                <div className="rp-pager">
                  <button disabled={!offset} onClick={() => setOffset(offset - pageSize)}>
                    Previous
                  </button>
                  {offset + 1}–{Math.min(offset + pageSize, data.matching)} of {data.matching}
                  <button
                    disabled={offset + pageSize >= data.matching}
                    onClick={() => setOffset(offset + pageSize)}
                  >
                    Next
                  </button>
                </div>
              )}
            </section>
          </div>
        )
      )}
      {editing && <Editor {...editing} close={() => setEditing(null)} />}
    </>
  );
}

export function ReplayView({ route }: { route: Route }) {
  const tab = route.rest[0] ?? "";
  const tabs = [
    ["", "Signals"],
    ["fixes", "Fixes"],
    ["runs", "Eval runs"],
  ];
  return (
    <div className="rp">
      <div className="rp-inner">
        <header className="rp-row">
          <h1>Replay</h1>
          <nav aria-label="Replay">
            {tabs.map(([path, label]) => (
              <a key={path} href={"#/replay" + (path && "/" + path)} aria-current={tab === path ? "page" : undefined}>
                {label}
              </a>
            ))}
          </nav>
        </header>
        {tab === "runs" ? <ReplayRuns selected={route.params.get("run")} /> : tab === "fixes" ? <ReplayFixes /> : <Signals />}
      </div>
    </div>
  );
}
