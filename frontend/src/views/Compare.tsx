import { useEffect, useRef, useState } from "react";
import { frameUrl, pct } from "../api";
import { useApp } from "../App";
import { prefetch, Timeline, Transport } from "./Player";
import { NoJob } from "./common";

type Layer = { run: string | null; kind: string };
const KINDS: Record<string, string> = { orig: "Original", pure: "X-RAY result (unresolved ▦)", out: "X-RAY result (raw)", mask: "Selection masks", reality: "Reality map", conf: "Reliability map", source: "Temporal source map" };

/** Two images of identical size with linked zoom/pan, shown side by side, as a wipe, or flickering. */
export function ZoomPair({ a, b, la, lb, mode, W, H, c, lc }: { a: string; b: string; la: string; lb: string; mode: "sbs" | "wipe" | "flicker" | "three"; W: number; H: number; c?: string; lc?: string }) {
  const [z, setZ] = useState(1);
  const [p, setP] = useState({ x: 0, y: 0 });
  const [wipe, setWipe] = useState(0.5);
  const [flip, setFlip] = useState(false);
  const drag = useRef<{ x: number; y: number; px: number; py: number; wipe: boolean } | null>(null);
  useEffect(() => { if (mode !== "flicker") return; const i = setInterval(() => setFlip((f) => !f), 650); return () => clearInterval(i); }, [mode]);
  const tf = { transform: `translate(${p.x}px, ${p.y}px) scale(${z})`, transformOrigin: "center center" };
  const onWheel = (e: React.WheelEvent) => { const nz = Math.max(1, Math.min(8, z * (e.deltaY < 0 ? 1.2 : 1 / 1.2))); setZ(nz); if (nz === 1) setP({ x: 0, y: 0 }); };
  const down = (e: React.PointerEvent, box: HTMLElement) => {
    (e.target as HTMLElement).setPointerCapture(e.pointerId);
    const r = box.getBoundingClientRect();
    const nearWipe = mode === "wipe" && Math.abs((e.clientX - r.left) / r.width - wipe) < 0.04;
    drag.current = { x: e.clientX, y: e.clientY, px: p.x, py: p.y, wipe: nearWipe || (mode === "wipe" && z === 1) };
    if (drag.current.wipe) setWipe(Math.max(0, Math.min(1, (e.clientX - r.left) / r.width)));
  };
  const move = (e: React.PointerEvent, box: HTMLElement) => {
    const d = drag.current; if (!d || !e.buttons) return;
    if (d.wipe) { const r = box.getBoundingClientRect(); setWipe(Math.max(0, Math.min(1, (e.clientX - r.left) / r.width))); }
    else if (z > 1) setP({ x: d.px + e.clientX - d.x, y: d.py + e.clientY - d.y });
  };
  const ar = `${W} / ${H}`;
  const pane = (src: string, label: string, side: "l" | "r", extra?: React.ReactNode) => (
    <div className="zpane" style={{ aspectRatio: ar, width: `min(100%, calc(70vh * ${(W / H).toFixed(4)}))` }} onWheel={onWheel}
      onPointerDown={(e) => down(e, e.currentTarget)} onPointerMove={(e) => move(e, e.currentTarget)} onPointerUp={() => (drag.current = null)}>
      <img src={src} alt={label} style={tf} draggable={false} />
      {extra}
      <span className={`badge ${side === "r" ? "r" : ""}`}>{label}</span>
    </div>
  );
  return (
    <div className="col" style={{ gap: 6 }}>
      {mode === "sbs" && <div className="zgrid" style={{ gridTemplateColumns: W > H * 1.1 ? "1fr" : "1fr 1fr" }}>{pane(a, la, "l")}{pane(b, lb, "r")}</div>}
      {mode === "three" && c && <div className="zgrid" style={{ gridTemplateColumns: W > H * 1.1 ? "1fr" : "1fr 1fr 1fr" }}>{pane(a, la, "l")}{pane(b, lb, "l")}{pane(c, lc ?? "", "r")}</div>}
      {mode === "flicker" && <div className="zgrid one">{pane(flip ? b : a, flip ? lb : la, flip ? "r" : "l")}</div>}
      {mode === "wipe" && (
        <div className="zgrid one">
          {pane(a, la, "l", <>
            <img src={b} alt={lb} style={{ ...tf, clipPath: `inset(0 0 0 ${wipe * 100}%)` }} draggable={false} />
            <div className="wipe" style={{ left: `calc(${wipe * 100}% - 1px)` }} />
            <span className="badge r">{lb}</span>
          </>)}
        </div>
      )}
      <div className="row small" style={{ color: "#ccc", padding: "0 10px 6px" }}>
        <span>zoom {z.toFixed(1)}× (scroll)</span>
        {[1, 2, 4].map((k) => <button key={k} className={z === k ? "on" : ""} onClick={() => { setZ(k); if (k === 1) setP({ x: 0, y: 0 }); }}>{k}×</button>)}
        <span className="muted">{mode === "wipe" ? (z > 1 ? "drag near the line to wipe, elsewhere to pan" : "drag to move the wipe") : z > 1 ? "drag to pan" : ""}</span>
      </div>
    </div>
  );
}

export function Compare() {
  const { job, t, run } = useApp();
  const [mode, setMode] = useState<"sbs" | "wipe" | "flicker" | "three">("wipe");
  const [A, setA] = useState<Layer>({ run: null, kind: "orig" });
  const [B, setB] = useState<Layer>({ run: null, kind: "pure" });
  const [Cl, setC] = useState<Layer>({ run: null, kind: "pure" });
  useEffect(() => { setB((b) => ({ ...b, run: b.run && job?.runs.some((r) => r.id === b.run) ? b.run : run })); }, [run, job]);
  useEffect(() => {
    if (!job) return;
    const urls: string[] = [];
    const need = (L: Layer) => L.kind !== "orig" && L.kind !== "mask";
    if ([A, B].some((L) => need(L) && !(L.run ?? run))) return;
    const Ls = mode === "three" ? [A, B, Cl] : [A, B];
    for (let i = 1; i < 24 && t + i < job.frames; i++) Ls.forEach((L) => urls.push(frameUrl(job.id, t + i, L.kind, need(L) ? L.run ?? run : null)));
    prefetch(urls);
  }, [t, A, B, Cl, mode, job, run]);
  if (!job) return <NoJob />;
  const runs = job.runs.filter((r) => r.complete);
  const url = (L: Layer) => frameUrl(job.id, t, L.kind, L.kind === "orig" || L.kind === "mask" ? null : L.run ?? run);
  const label = (L: Layer) => `${KINDS[L.kind].toUpperCase()}${L.kind !== "orig" && L.kind !== "mask" ? " · " + (runs.find((r) => r.id === L.run)?.label || L.run) : ""}`;
  const picker = (L: Layer, set: (l: Layer) => void, name: string) => (
    <div className="row">
      <b className="small">{name}</b>
      <select value={L.kind} onChange={(e) => set({ ...L, kind: e.target.value, run: L.run ?? run })} aria-label={`${name} layer`}>
        {Object.entries(KINDS).map(([k, v]) => <option key={k} value={k} disabled={(k !== "orig" && k !== "mask" && !runs.length) || (k === "mask" && !job.has_masks)}>{v}</option>)}
      </select>
      {L.kind !== "orig" && L.kind !== "mask" && (
        <select value={L.run ?? ""} onChange={(e) => set({ ...L, run: e.target.value })} aria-label={`${name} run`}>
          {runs.map((r) => <option key={r.id} value={r.id}>{r.label || r.id} · {pct(r.coverage?.observed)}</option>)}
        </select>
      )}
    </div>
  );
  return (
    <div className="col">
      <div className="panel">
        <div className="pb row" style={{ justifyContent: "space-between" }}>
          {picker(A, setA, "LEFT")}
          <div className="seg">{(["sbs", "wipe", "flicker", "three"] as const).map((m) => <button key={m} className={mode === m ? "on" : ""} onClick={() => setMode(m)}>{{ sbs: "SIDE BY SIDE", wipe: "WIPE", flicker: "FLICKER", three: "3-UP" }[m]}</button>)}</div>
          {picker(B, setB, mode === "three" ? "MIDDLE" : "RIGHT")}
          {mode === "three" && picker(Cl, setC, "RIGHT")}
        </div>
      </div>
      {!runs.length && <div className="err">No reconstruction yet. Run X-RAY in the Studio first; until then only the original and masks can be compared.</div>}
      <div className="viewer">
        <ZoomPair a={url(A)} b={url(B)} la={label(A)} lb={label(B)} c={url(Cl)} lc={label(Cl)} mode={mode} W={job.processing.width} H={job.processing.height} />
        <Transport T={job.frames} fps={job.fps} />
        <Timeline T={job.frames} />
      </div>
      <div className="row">
        {runs.map((r) => (
          <div key={r.id} className="stat" style={{ minWidth: 190 }}>
            <div className="l">{r.label || r.id}</div>
            <div className="v">{pct(r.coverage?.observed)}</div>
            <div className="small muted">observed · {pct(r.coverage?.unresolved)} unresolved · {pct(r.coverage?.fallback)} completed · {r.seconds}s</div>
          </div>
        ))}
      </div>
      <div className="hint">Flicker mode alternates the two layers: any change outside the removed region would show up as a jump. X-RAY only replaces pixels inside the dilated removal mask.</div>
    </div>
  );
}
