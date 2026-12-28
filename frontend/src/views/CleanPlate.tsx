// Phase III: CLEAN PLATE controls: camera stability, clean-plate candidate timeline, plate-source selection and
// manually drawn affected regions. Everything here talks to the local X-RAY server only.
import { useEffect, useRef, useState } from "react";
import { api, pct } from "../api";
import { useApp } from "../App";

const CLASS_COLOR: Record<string, string> = {
  stationary: "#d4ff00", "minor shake": "#80bfff", "rotation / panning": "#c5b3ff", "translation with parallax": "#ffaa00", "complex dynamic": "#ff3b3b",
};
const CLASS_NAME: Record<string, string> = {
  stationary: "STATIONARY", "minor shake": "MINOR SHAKE", "rotation / panning": "ROTATING / PANNING", "translation with parallax": "MOVING (PARALLAX)", "complex dynamic": "COMPLEX / DYNAMIC",
};
export type Region = { start: number; end: number; polygon: number[][] };

/** Scene classification + clean-plate availability. Clicking the candidate strip seeks to that frame. */
export function SceneCard({ busy, onPrepare }: { busy: boolean; onPrepare: () => void }) {
  const { job, t, setT, tasks } = useApp();
  const J = job!;
  const [scene, setScene] = useState<any>(null);
  const [err, setErr] = useState<string | null>(null);
  const strip = useRef<HTMLCanvasElement>(null);
  const doneKey = tasks.filter((x) => x.job === J.id && x.state === "done").length;
  useEffect(() => {
    setErr(null);
    api.get(`/api/jobs/${J.id}/scene`).then(setScene).catch((e) => { setScene(null); setErr(e.message); });
  }, [J.id, doneKey, J.has_geometry]);
  const tl: number[] = scene?.clean_plate?.timeline ?? [];
  useEffect(() => {
    const c = strip.current; if (!c || !tl.length) return;
    const n = tl.length; c.width = n; c.height = 30;
    const g = c.getContext("2d")!;
    g.fillStyle = "#111"; g.fillRect(0, 0, n, 30);
    tl.forEach((v, i) => { const h = Math.round(v * 28); g.fillStyle = v > 0.6 ? "#00fff0" : v > 0.3 ? "#80bfff" : "#ff8cba"; g.fillRect(i, 30 - h, 1, h); });
    g.fillStyle = "#fff"; g.fillRect(Math.min(n - 1, t), 0, Math.max(1, n / 300), 30);
  }, [tl, t]);
  if (err) return (
    <div className="col" style={{ gap: 6 }}>
      <div className="hint">AUTO and CLEAN PLATE first look at how the camera moves and where a clean view of the background exists.</div>
      <button className="btn sky" disabled={busy} onClick={onPrepare}>ANALYSE CAMERA & CLEAN VIEWS</button>
      {!/build masks/.test(err) && <div className="err" style={{ margin: 0 }}>{err}</div>}
    </div>
  );
  if (!scene) return <div className="hint">classifying the camera…</div>;
  const r = scene.recommendation;
  return (
    <div className="col" style={{ gap: 6 }} aria-label="Camera stability and clean-plate availability">
      {scene.shots.map((s: any) => (
        <div key={s.shot} className="row small" style={{ gap: 6, alignItems: "flex-start" }}>
          <span className="chip" style={{ background: CLASS_COLOR[s.class] ?? "#999", color: "#111" }}>{CLASS_NAME[s.class] ?? s.class}</span>
          <span className="muted" style={{ flex: 1 }}>{scene.shots.length > 1 ? `shot ${s.shot + 1} (${s.start}–${s.end - 1}): ` : ""}{s.reasons?.[0]}</span>
        </div>
      ))}
      <div className="row small" style={{ gap: 6 }}>
        <b>camera stability</b>
        <div style={{ flex: 1, height: 10, border: "2px solid #111" }}><div style={{ width: `${100 * Math.min(...scene.shots.map((s: any) => s.stability ?? 0))}%`, height: "100%", background: "#111" }} /></div>
      </div>
      <div className="small"><b>clean views available</b> for {pct(scene.clean_plate?.availability)} of the area the removed people affect</div>
      <canvas ref={strip} onClick={(e) => { const b = e.currentTarget.getBoundingClientRect(); setT(Math.max(0, Math.min(J.frames - 1, Math.round(((e.clientX - b.left) / b.width) * J.frames)))); }}
        style={{ width: "100%", height: 30, border: "2px solid #111", cursor: "pointer", imageRendering: "pixelated" }} aria-label="Clean-plate candidates over time; click to jump" />
      <div className="hint">Bars: share of the affected area that is clean and settled in that frame (cyan = mostly clean). Click to jump there.</div>
      <div className="small" style={{ background: "#f6f5ef", border: "2px solid #111", padding: 6 }}>
        <b>AUTO recommends: {r.engine === "cleanplate" ? `CLEAN PLATE${r.env ? " + environmental restoration" : ""}` : `${r.engine.toUpperCase()} (${r.preset})`}</b><br />{r.why}
      </div>
    </div>
  );
}

/** Which moments the clean plate may come from. Empty = automatic. */
export function PlateSources({ value, onChange }: { value: number[]; onChange: (v: number[]) => void }) {
  const { t, setT } = useApp();
  return (
    <div className="col" style={{ gap: 4 }}>
      <div className="row small" style={{ gap: 6, flexWrap: "wrap" }}>
        <b>plate sources:</b>
        {!value.length && <span className="muted">automatic (best matching clean moment per region)</span>}
        {value.map((f) => (
          <span key={f} className="chip" style={{ background: "#00fff0", color: "#111", cursor: "pointer" }} title="jump to this frame" onClick={() => setT(f)}>
            frame {f} <button className="btn" style={{ padding: "0 4px", boxShadow: "none" }} aria-label={`Remove frame ${f}`} onClick={(e) => { e.stopPropagation(); onChange(value.filter((x) => x !== f)); }}>✕</button>
          </span>
        ))}
      </div>
      <div className="row" style={{ gap: 6 }}>
        <button className="btn" disabled={value.includes(t)} onClick={() => onChange([...value, t].sort((a, b) => a - b))}>+ USE FRAME {t} AS PLATE SOURCE</button>
        {value.length > 0 && <button className="btn" onClick={() => onChange([])}>AUTOMATIC</button>}
      </div>
    </div>
  );
}

/** Manually drawn affected regions (things the automatic impact mask missed). Drawing happens on the viewer. */
export function RegionList({ regions, drawing, onStart, onFinish, onCancel, onDelete }: {
  regions: Region[]; drawing: number[][] | null; onStart: () => void; onFinish: (start: number, end: number) => void; onCancel: () => void; onDelete: (i: number) => void;
}) {
  const { job, t } = useApp();
  const T = job!.frames;
  const [a, setA] = useState(t), [e, setE] = useState(T);
  useEffect(() => { if (!drawing) { setA(t); setE(T); } }, [drawing, t, T]);
  return (
    <div className="col" style={{ gap: 4 }}>
      <b className="small">extra affected regions (optional)</b>
      {regions.map((r, i) => (
        <div key={i} className="row small" style={{ gap: 6 }}>
          <i className="dot" style={{ background: "#ff00d4", border: "1px solid #111" }} />
          <span style={{ flex: 1 }}>{r.polygon.length}-point area · frames {r.start}–{r.end - 1}</span>
          <button className="btn" aria-label="Delete region" onClick={() => onDelete(i)}>✕</button>
        </div>
      ))}
      {!drawing ? <button className="btn" onClick={onStart}>+ DRAW AFFECTED AREA</button> : (
        <div className="col" style={{ gap: 4, border: "2px dashed #111", padding: 6 }}>
          <div className="hint">Click around the area on the frame (ORIGINAL view). {drawing.length} point{drawing.length !== 1 ? "s" : ""} so far.</div>
          <div className="row small" style={{ gap: 6 }}>
            from <input type="number" min={0} max={T - 1} value={a} onChange={(x) => setA(+x.target.value)} style={{ width: 64 }} aria-label="First frame" />
            to <input type="number" min={1} max={T} value={e} onChange={(x) => setE(+x.target.value)} style={{ width: 64 }} aria-label="Last frame (exclusive)" />
          </div>
          <div className="row" style={{ gap: 6 }}>
            <button className="btn lime" disabled={drawing.length < 3} onClick={() => onFinish(a, Math.max(a + 1, e))}>SAVE AREA</button>
            <button className="btn" onClick={onCancel}>CANCEL</button>
          </div>
        </div>
      )}
      <div className="hint">These areas are always replaced from the clean plate (layer MANUAL), on top of what is detected automatically.</div>
    </div>
  );
}
