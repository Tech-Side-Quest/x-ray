import { Component, createContext, ReactNode, useCallback, useContext, useEffect, useState } from "react";
import { api, JobInfo, Task, useTasks } from "./api";
import { Studio } from "./views/Studio";
import { Compare } from "./views/Compare";
import { TimeMachine } from "./views/TimeMachine";
import { GeometryLab } from "./views/GeometryLab";
import { Inspector } from "./views/Inspector";
import { Bench } from "./views/Bench";

type Ctx = {
  job: JobInfo | null; setJobId: (id: string | null) => void; refresh: () => Promise<void>;
  t: number; setT: React.Dispatch<React.SetStateAction<number>>; run: string | null; setRun: (r: string | null) => void;
  tasks: Task[]; health: any;
};
export const AppCtx = createContext<Ctx>(null as any);
export const useApp = () => useContext(AppCtx);

const VIEWS = [
  { id: "studio", n: "01", label: "X-RAY Studio", C: Studio },
  { id: "compare", n: "02", label: "Comparison Studio", C: Compare },
  { id: "time", n: "03", label: "Time Machine", C: TimeMachine },
  { id: "geo", n: "04", label: "Geometry Lab", C: GeometryLab },
  { id: "reality", n: "05", label: "Reality Inspector", C: Inspector },
  { id: "bench", n: "06", label: "Benchmark Arena", C: Bench },
];

export function App() {
  const [view, setView] = useState(() => new URLSearchParams(location.search).get("view") || "studio");
  const [jobs, setJobs] = useState<any[]>([]);
  const [jobId, setJobId] = useState<string | null>(() => new URLSearchParams(location.search).get("job"));
  const [job, setJob] = useState<JobInfo | null>(null);
  const [t, setT] = useState(0);
  const [run, setRun] = useState<string | null>(() => new URLSearchParams(location.search).get("run"));
  const [health, setHealth] = useState<any>(null);
  const tasks = useTasks(null);

  const loadJobs = useCallback(() => api.get<any[]>("/api/jobs").then(setJobs).catch(() => {}), []);
  const refresh = useCallback(async () => {
    if (!jobId) { setJob(null); return; }
    try {
      const j = await api.get<JobInfo>(`/api/jobs/${jobId}`);
      setJob(j);
      setRun((r) => (r && j.runs.some((x) => x.id === r) ? r : (j.runs.filter((x) => x.complete).slice(-1)[0]?.id ?? null)));
      setT((tt) => Math.min(tt, Math.max(0, j.frames - 1)));
    } catch { setJob(null); setJobId(null); }
  }, [jobId]);

  useEffect(() => { loadJobs(); api.get("/api/health").then(setHealth).catch(() => {}); }, [loadJobs]);
  useEffect(() => { refresh(); }, [refresh]);
  useEffect(() => {
    const q = new URLSearchParams(location.search);
    q.set("view", view); jobId ? q.set("job", jobId) : q.delete("job");
    history.replaceState(null, "", `?${q}`);
  }, [view, jobId]);
  // refresh project + list whenever a task of this project finishes
  const finishedKey = tasks.filter((x) => x.state === "done" || x.state === "error").map((x) => x.id).join();
  useEffect(() => { refresh(); loadJobs(); }, [finishedKey, refresh, loadJobs]);

  const V = VIEWS.find((v) => v.id === view) ?? VIEWS[0];
  const ctx: Ctx = { job, setJobId: (id) => { setJobId(id); setT(0); setRun(null); loadJobs(); }, refresh, t, setT, run, setRun, tasks, health };
  return (
    <AppCtx.Provider value={ctx}>
      <div className="shell">
        <aside className="side">
          <div className="brand">
            <div className="tsq">TECH SIDE QUEST · 007</div>
            <h1>PROJECT <span>X-RAY</span></h1>
            <div className="tag">Why generate something we already have?</div>
          </div>
          <nav className="nav">
            <div className="sep">EDIT</div>
            {VIEWS.slice(0, 2).map((v) => <button key={v.id} className={v.id === view ? "on" : ""} onClick={() => setView(v.id)}><span className="n">{v.n}</span>{v.label}</button>)}
            <div className="sep">ENGINEERING</div>
            {VIEWS.slice(2).map((v) => <button key={v.id} className={v.id === view ? "on" : ""} onClick={() => setView(v.id)}><span className="n">{v.n}</span>{v.label}</button>)}
          </nav>
          <div className="foot">
            {health ? <>v{health.version} · {health.device.toUpperCase()}<br />SAM 2.1 {health.models?.sam2_variant}<br />disk free {health.disk_free_gb} GB</> : "connecting…"}
            <br />local only · 127.0.0.1
          </div>
        </aside>
        <main className="main">
          {health?.disk_warning && <div className="warn-banner">Low disk space: {health.disk_free_gb} GB free. Exports and new projects need room.</div>}
          <div className="topbar">
            <span className="proj">PROJECT</span>
            <select value={jobId ?? ""} onChange={(e) => ctx.setJobId(e.target.value || null)} aria-label="Project">
              <option value="">— new project —</option>
              {jobs.map((j) => <option key={j.id} value={j.id}>{j.name} · {j.frames} fr · {j.id.slice(9, 15)}</option>)}
            </select>
            {job && <span className="chip">{job.processing?.width}×{job.processing?.height} · {job.fps?.toFixed(2)} fps · {job.frames} frames</span>}
            {job && job.runs.length > 0 && (
              <>
                <span className="proj" style={{ marginLeft: 8 }}>RUN</span>
                <select value={run ?? ""} onChange={(e) => setRun(e.target.value || null)} aria-label="Reconstruction run">
                  {job.runs.filter((r) => r.complete).map((r) => <option key={r.id} value={r.id}>{r.label || r.id} · {r.coverage ? `${(r.coverage.observed * 100).toFixed(1)}% observed` : ""}</option>)}
                </select>
              </>
            )}
            <span style={{ flex: 1 }} />
            <TaskPill />
          </div>
          <div className="page"><Boundary key={view + (jobId ?? "")}>{job && (!job.processing || !job.frames) ? <Preparing /> : <V.C />}</Boundary></div>
        </main>
      </div>
    </AppCtx.Provider>
  );
}

function TaskPill() {
  const { tasks } = useApp();
  const act = tasks.filter((t) => t.state === "running" || t.state === "queued");
  if (!act.length) return <span className="chip">IDLE</span>;
  const t = act[0];
  return <span className="chip" style={{ background: "var(--lime)" }}>{t.kind.toUpperCase()} · {t.stage} {t.total ? `${t.done}/${t.total}` : ""}{act.length > 1 ? ` (+${act.length - 1})` : ""}</span>;
}

export function TaskBar({ kinds }: { kinds?: string[] }) {
  const { tasks, job } = useApp();
  const act = tasks.filter((t) => (t.state === "running" || t.state === "queued" || t.state === "error" || t.state === "cancelled") && (!job || t.job === job.id || t.job === null) && (!kinds || kinds.includes(t.kind)));
  if (!act.length) return null;
  return (
    <div className="col">
      {act.map((t) => (
        <div className="taskbar" key={t.id} role="status">
          <b style={{ color: "var(--lime)" }}>{t.kind.toUpperCase()}</b>
          <span>{t.state === "error" ? `ERROR: ${t.error}` : t.state === "cancelled" ? "CANCELLED" : t.stage}</span>
          {t.state !== "error" && t.state !== "cancelled" && <div className="progress"><div style={{ width: t.total ? `${(100 * t.done) / t.total}%` : "6%" }} /></div>}
          <span>{t.total ? `${t.done}/${t.total}` : ""} {t.elapsed ? `${t.elapsed}s` : ""}</span>
          {(t.state === "running" || t.state === "queued") && <button className="btn red" onClick={() => api.post(`/api/tasks/${t.id}/cancel`)}>CANCEL</button>}
        </div>
      ))}
    </div>
  );
}

function Preparing() {
  const { job } = useApp();
  return (
    <div className="col" style={{ maxWidth: 760 }}>
      <TaskBar />
      <div className="panel">
        <div className="ph lime">Preparing {job?.name}</div>
        <div className="pb hint" style={{ fontSize: 14 }}>Decoding frames (rotation, colour and frame timing are normalised). The editor opens automatically when this finishes.{job?.state === "error" ? " Ingest failed: see the message above." : ""}</div>
      </div>
    </div>
  );
}

class Boundary extends Component<{ children: ReactNode }, { err: Error | null }> {
  state = { err: null as Error | null };
  static getDerivedStateFromError(err: Error) { return { err }; }
  render() {
    if (!this.state.err) return this.props.children;
    return (
      <div className="panel" style={{ maxWidth: 760 }}>
        <div className="ph red">This workspace hit an error</div>
        <div className="pb col">
          <code className="small">{String(this.state.err.message || this.state.err)}</code>
          <button className="btn" onClick={() => this.setState({ err: null })}>Try again</button>
        </div>
      </div>
    );
  }
}
