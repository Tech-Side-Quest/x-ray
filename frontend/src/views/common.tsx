import { useEffect, useState } from "react";
import { api } from "../api";
import { useApp } from "../App";

export function NoJob({ what = "this workspace" }: { what?: string }) {
  return (
    <div className="panel" style={{ maxWidth: 560 }}>
      <div className="ph lime">No project open</div>
      <div className="pb hint" style={{ fontSize: 14 }}>Open or create a project in <b>X-RAY Studio</b> (or pick one from the PROJECT menu above) to use {what}.</div>
    </div>
  );
}

export function NeedRun() {
  return <div className="err">This project has no finished reconstruction yet. Press <b>X-RAY · REMOVE</b> in the Studio first.</div>;
}

export function useSummary() {
  const { job, run } = useApp();
  const [s, setS] = useState<any>(null);
  useEffect(() => {
    if (!job || !run) { setS(null); return; }
    api.get(`/api/jobs/${job.id}/runs/${run}`).then(setS).catch(() => setS(null));
  }, [job?.id, run]); // eslint-disable-line react-hooks/exhaustive-deps
  return s;
}

/** Minimal bar chart (SVG). values may contain null (drawn as gaps). */
export function Bars({ values, h = 80, color = "var(--ink)", colors, labels, onPick, pick, max }: {
  values: (number | null)[]; h?: number; color?: string; colors?: string[]; labels?: string[]; onPick?: (i: number) => void; pick?: number; max?: number;
}) {
  const n = values.length || 1;
  const m = max ?? Math.max(1e-9, ...values.map((v) => v ?? 0));
  return (
    <svg viewBox={`0 0 ${n} ${h}`} preserveAspectRatio="none" style={{ width: "100%", height: h, display: "block", background: "#fff", border: "2px solid var(--ink)", cursor: onPick ? "pointer" : undefined }}
      onPointerDown={(e) => { if (!onPick) return; const r = (e.currentTarget as SVGElement).getBoundingClientRect(); onPick(Math.min(n - 1, Math.floor(((e.clientX - r.left) / r.width) * n))); }}>
      {values.map((v, i) => v == null ? null : <rect key={i} x={i + 0.08} width={0.84} y={h - (h - 2) * (v / m)} height={(h - 2) * (v / m)} fill={colors?.[i] ?? color}><title>{labels?.[i] ?? i}: {v}</title></rect>)}
      {pick != null && <rect x={pick} width={Math.max(0.6, n / 300)} y={0} height={h} fill="var(--red)" />}
    </svg>
  );
}

/** Line chart for several series over a shared x index. */
export function Lines({ series, h = 120, pick, onPick }: { series: { name: string; color: string; values: (number | null)[] }[]; h?: number; pick?: number; onPick?: (i: number) => void }) {
  const n = Math.max(1, ...series.map((s) => s.values.length));
  const all = series.flatMap((s) => s.values.filter((v): v is number => v != null));
  const lo = Math.min(0, ...all), hi = Math.max(1e-9, ...all);
  const Y = (v: number) => h - 4 - ((v - lo) / (hi - lo || 1)) * (h - 8);
  const W = 1000;
  return (
    <div>
      <svg viewBox={`0 0 ${W} ${h}`} preserveAspectRatio="none" style={{ width: "100%", height: h, display: "block", background: "#fff", border: "2px solid var(--ink)", cursor: onPick ? "pointer" : undefined }}
        onPointerDown={(e) => { if (!onPick) return; const r = (e.currentTarget as SVGElement).getBoundingClientRect(); onPick(Math.round(((e.clientX - r.left) / r.width) * (n - 1))); }}>
        {lo < 0 && <line x1={0} x2={W} y1={Y(0)} y2={Y(0)} stroke="#bbb" strokeDasharray="6 6" />}
        {series.map((s) => {
          let d = "", pen = false;
          s.values.forEach((v, i) => { if (v == null) { pen = false; return; } d += `${pen ? "L" : "M"}${((i / Math.max(1, n - 1)) * W).toFixed(1)},${Y(v).toFixed(1)}`; pen = true; });
          return <path key={s.name} d={d} fill="none" stroke={s.color} strokeWidth={2.5} vectorEffect="non-scaling-stroke" />;
        })}
        {pick != null && <line x1={(pick / Math.max(1, n - 1)) * W} x2={(pick / Math.max(1, n - 1)) * W} y1={0} y2={h} stroke="var(--red)" strokeWidth={2} vectorEffect="non-scaling-stroke" />}
      </svg>
      <div className="legend" style={{ marginTop: 4 }}>
        {series.map((s) => <span key={s.name}><i className="dot" style={{ background: s.color }} />{s.name}</span>)}
        <span className="muted">range {lo.toFixed(2)} … {hi.toFixed(2)}</span>
      </div>
    </div>
  );
}
