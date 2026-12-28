import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api, frameUrl, Obj, pct, Prompt } from "../api";
import { TaskBar, useApp } from "../App";
import { loadImg, prefetch, Timeline, Transport } from "./Player";
import { PlateSources, Region, RegionList, SceneCard } from "./CleanPlate";

type Tool = "click+" | "click-" | "box" | "brush+" | "brush-";
const ROLE_COLOR = { remove: "#ff3b3b", protect: "#d4ff00" };

export function tint(img: CanvasImageSource, w: number, h: number, color: string) {
  const c = document.createElement("canvas");
  c.width = w; c.height = h;
  const g = c.getContext("2d")!;
  g.drawImage(img, 0, 0, w, h);
  const d = g.getImageData(0, 0, w, h);
  const [r, gg, b] = [1, 3, 5].map((i) => parseInt(color.slice(i, i + 2), 16));
  for (let i = 0; i < d.data.length; i += 4) {
    const on = d.data[i] > 127;
    d.data[i] = r; d.data[i + 1] = gg; d.data[i + 2] = b; d.data[i + 3] = on ? 255 : 0;
  }
  g.putImageData(d, 0, 0);
  return c;
}

export function Studio() {
  const { job } = useApp();
  return job ? <Editor /> : <Upload />;
}

function Upload() {
  const { setJobId } = useApp();
  const [over, setOver] = useState(false);
  const [prog, setProg] = useState<number | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [opts, setOpts] = useState({ preset: "balanced", start: 0, duration: 0, stride: 1, max_frames: 450 });
  const input = useRef<HTMLInputElement>(null);
  const go = async (f: File) => {
    setErr(null); setProg(0);
    try {
      const r = await api.upload(f, opts, setProg);
      setJobId(r.job.id);
    } catch (e: any) { setErr(e.message); setProg(null); }
  };
  return (
    <div className="grid2" style={{ alignItems: "start" }}>
      <div className="panel">
        <div className="ph lime"><span className="k">STEP 1</span> Open a video</div>
        <div className="pb col">
          <div className={`drop ${over ? "over" : ""}`} onClick={() => input.current?.click()} onDragOver={(e) => { e.preventDefault(); setOver(true); }}
            onDragLeave={() => setOver(false)} onDrop={(e) => { e.preventDefault(); setOver(false); e.dataTransfer.files[0] && go(e.dataTransfer.files[0]); }}>
            DROP A VIDEO HERE<br /><span className="muted">or click to choose · MP4 · MOV · WebM · MKV</span>
          </div>
          <input ref={input} type="file" accept="video/mp4,video/quicktime,video/webm,.mkv,.m4v" hidden onChange={(e) => e.target.files?.[0] && go(e.target.files[0])} />
          {prog != null && <div className="progress"><div style={{ width: `${prog * 100}%` }} /></div>}
          {err && <div className="err">{err}</div>}
          <div className="grid2">
            <label className="field">Quality preset
              <select value={opts.preset} onChange={(e) => setOpts({ ...opts, preset: e.target.value })}>
                <option value="fast">FAST PREVIEW · 640 px</option><option value="balanced">BALANCED · 960 px</option><option value="high">HIGH QUALITY · 1280 px</option>
              </select></label>
            <label className="field">Max frames<input type="number" min={8} max={900} value={opts.max_frames} onChange={(e) => setOpts({ ...opts, max_frames: +e.target.value })} /></label>
            <label className="field">Start (s)<input type="number" min={0} step={0.1} value={opts.start} onChange={(e) => setOpts({ ...opts, start: +e.target.value })} /></label>
            <label className="field">Duration (s, 0 = all)<input type="number" min={0} step={0.1} value={opts.duration} onChange={(e) => setOpts({ ...opts, duration: +e.target.value })} /></label>
            <label className="field">Use every Nth frame<input type="number" min={1} max={8} value={opts.stride} onChange={(e) => setOpts({ ...opts, stride: +e.target.value })} /></label>
          </div>
          <div className="hint">Everything runs on this computer. Long or 60 fps clips: use a shorter range or every 2nd frame for faster iteration.</div>
        </div>
      </div>
      <div className="panel dark">
        <div className="ph">How X-RAY works</div>
        <div className="pb col hint" style={{ fontSize: 13, color: "#ddd" }}>
          <div><b style={{ color: "var(--lime)" }}>1 · Select</b> — click the people or objects to remove. Mark anyone who must stay as <b>protected</b>.</div>
          <div><b style={{ color: "var(--lime)" }}>2 · Track</b> — the selection follows them through the whole clip (SAM 2.1).</div>
          <div><b style={{ color: "var(--lime)" }}>3 · X-RAY</b> — the background behind them is recovered from other moments of the same video, aligned to the camera, and checked for agreement.</div>
          <div><b style={{ color: "var(--lime)" }}>4 · Honest</b> — anything the camera never saw is marked <span style={{ color: "var(--red)" }}>unresolved</span>, never silently invented.</div>
        </div>
      </div>
    </div>
  );
}

function Editor() {
  const { job, t, setT, run, refresh, setRun } = useApp();
  const J = job!;
  const T = J.frames;
  const W = J.processing.width, H = J.processing.height;
  const [mode, setMode] = useState<"orig" | "mask" | "out" | "split" | "impact" | "plate">(run ? "out" : "orig");
  const [markUnresolved, setMarkUnresolved] = useState(true);
  const [tool, setTool] = useState<Tool>("click+");
  const [active, setActive] = useState<number | null>(J.objects[0]?.id ?? null);
  const [preview, setPreview] = useState<{ oid: number; frame: number; img: HTMLCanvasElement } | null>(null);
  const [tracked, setTracked] = useState<Record<number, HTMLCanvasElement>>({});
  const [showMasks, setShowMasks] = useState(true);
  const [split, setSplit] = useState(0.5);
  const [busy, setBusy] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [preset, setPreset] = useState<string>("balanced");
  const [xmode, setXmode] = useState<"auto" | "clean" | "pure" | "hybrid">("auto");
  const [envOn, setEnvOn] = useState(true);
  const [allowGen, setAllowGen] = useState(false);
  const [plateSrc, setPlateSrc] = useState<number[]>([]);
  const [regions, setRegions] = useState<Region[]>([]);
  const [drawing, setDrawing] = useState<number[][] | null>(null);
  const [envLayer, setEnvLayer] = useState("all");
  const [splitLeft, setSplitLeft] = useState<string>("orig");
  const [engine, setEngine] = useState<"memory" | "v1">("memory");
  const [fallback, setFallback] = useState("none");
  const [exp, setExp] = useState({ resolution: "native", crf: 18, audio: true, unresolved: "checker" });
  const [summary, setSummary] = useState<any>(null);
  const outKind = markUnresolved ? "pure" : "out";
  const cv = useRef<HTMLCanvasElement>(null);
  const brush = useRef<HTMLCanvasElement | null>(null);
  const drag = useRef<{ x0: number; y0: number; x1: number; y1: number } | null>(null);
  const [, force] = useState(0);
  const obj = J.objects.find((o) => o.id === active) ?? null;

  useEffect(() => { if (run) api.get(`/api/jobs/${J.id}/runs/${run}`).then(setSummary).catch(() => setSummary(null)); else setSummary(null); }, [run, J.id]);
  useEffect(() => { api.get<any>(`/api/jobs/${J.id}/affected`).then((r) => setRegions(r.regions ?? [])).catch(() => setRegions([])); setDrawing(null); }, [J.id]);
  const isClean = summary?.engine === "cleanplate";
  useEffect(() => { if (!isClean && (mode === "impact" || mode === "plate")) setMode("out"); }, [isClean]); // eslint-disable-line
  // restoration on/off: default the split's left side to the run this clean run is paired with
  useEffect(() => {
    if (!summary) { setSplitLeft("orig"); return; }
    const pair = isClean ? J.runs.find((r) => r.complete && r.id !== run && r.engine === "cleanplate" && r.base_run === summary.base_run && r.mode !== summary.mode) : null;
    setSplitLeft(pair ? pair.id : "orig");
  }, [summary?.id]); // eslint-disable-line
  const saveRegions = async (r: Region[]) => { const o = await api.post<any>(`/api/jobs/${J.id}/affected`, { regions: r }); setRegions(o.regions); };
  useEffect(() => { if (run && mode === "orig") setMode("out"); }, [run]); // eslint-disable-line
  useEffect(() => { prefetch(Array.from({ length: Math.min(T, 40) }, (_, i) => frameUrl(J.id, Math.min(T - 1, t + i), mode === "out" || mode === "split" ? outKind : mode === "mask" ? "mask" : "orig", run))); }, [t, mode, run, J.id, T, outKind]);

  // tracked masks of every object on the current frame
  useEffect(() => {
    let alive = true;
    if (!showMasks || mode === "out" || mode === "split") { setTracked((p) => (Object.keys(p).length ? {} : p)); return; }
    Promise.all(J.tracked.map(async (oid) => {
      const im = await loadImg(`/api/jobs/${J.id}/objmask/${oid}/${t}?v=${J.runs.length}-${J.tracked.join()}`).catch(() => null);
      const o = J.objects.find((x) => x.id === oid);
      return im && o ? [oid, tint(im, W, H, ROLE_COLOR[o.role])] as const : null;
    })).then((r) => { if (alive) setTracked(Object.fromEntries(r.filter(Boolean) as any)); });
    return () => { alive = false; };
  }, [t, J.tracked, J.objects, showMasks, mode, J.id, W, H, J.runs.length]);

  const draw = useCallback(async () => {
    const c = cv.current; if (!c) return;
    const g = c.getContext("2d")!;
    c.width = W; c.height = H;
    const kind = mode === "split" ? "orig" : mode === "out" ? outKind : mode === "mask" ? "mask" : mode === "impact" ? "env" : mode === "plate" ? "plate" : "orig";
    try {
      const url = mode === "split" && splitLeft !== "orig" ? frameUrl(J.id, t, outKind, splitLeft) : frameUrl(J.id, t, kind, run) + (mode === "impact" ? `&layer=${envLayer}` : "");
      const base = await loadImg(url);
      g.drawImage(base, 0, 0, W, H);
      if (mode === "split" && run) {
        const out = await loadImg(frameUrl(J.id, t, outKind, run));
        const x = Math.round(split * W);
        g.drawImage(out, x, 0, W - x, H, x, 0, W - x, H);
        g.fillStyle = "#d4ff00"; g.fillRect(x - 2, 0, 4, H);
      }
    } catch { g.fillStyle = "#111"; g.fillRect(0, 0, W, H); }
    if (mode === "orig" || mode === "mask") {
      g.globalAlpha = 0.45;
      Object.values(tracked).forEach((m) => g.drawImage(m, 0, 0));
      if (preview && preview.frame === t) g.drawImage(preview.img, 0, 0);
      if (brush.current && obj) g.drawImage(tint(brush.current, W, H, ROLE_COLOR[obj.role]), 0, 0);
      g.globalAlpha = 1;
      J.objects.forEach((o) => o.prompts.filter((p) => p.frame === t).forEach((p) => {
        p.points.forEach(([x, y], i) => {
          g.beginPath(); g.arc(x, y, Math.max(5, W / 140), 0, Math.PI * 2);
          g.fillStyle = p.labels[i] ? (o.role === "protect" ? "#d4ff00" : "#ff3b3b") : "#111"; g.fill();
          g.lineWidth = 3; g.strokeStyle = p.labels[i] ? "#111" : "#fff"; g.stroke();
        });
        if (p.box) { g.lineWidth = 3; g.strokeStyle = ROLE_COLOR[o.role]; g.strokeRect(p.box[0], p.box[1], p.box[2] - p.box[0], p.box[3] - p.box[1]); }
      }));
      if (drag.current) { const d = drag.current; g.setLineDash([8, 6]); g.lineWidth = 3; g.strokeStyle = "#d4ff00"; g.strokeRect(d.x0, d.y0, d.x1 - d.x0, d.y1 - d.y0); g.setLineDash([]); }
    }
    if (mode !== "split") {
      const polys = [...regions.filter((r) => r.start <= t && t < r.end).map((r) => ({ p: r.polygon, closed: true })), ...(drawing ? [{ p: drawing, closed: false }] : [])];
      polys.forEach(({ p, closed }) => {
        if (!p.length) return;
        g.beginPath(); p.forEach(([x, y], i) => (i ? g.lineTo(x, y) : g.moveTo(x, y))); if (closed) g.closePath();
        g.lineWidth = 3; g.strokeStyle = "#ff00d4"; g.setLineDash(closed ? [] : [6, 4]); g.stroke(); g.setLineDash([]);
        if (closed) { g.globalAlpha = 0.18; g.fillStyle = "#ff00d4"; g.fill(); g.globalAlpha = 1; }
        else p.forEach(([x, y]) => { g.beginPath(); g.arc(x, y, 5, 0, Math.PI * 2); g.fillStyle = "#ff00d4"; g.fill(); });
      });
    }
  }, [W, H, mode, J.id, t, run, split, tracked, preview, J.objects, obj, outKind, envLayer, splitLeft, regions, drawing]);
  useEffect(() => { draw(); }, [draw]);

  const toXY = (e: React.PointerEvent) => {
    const r = cv.current!.getBoundingClientRect();
    return [((e.clientX - r.left) / r.width) * W, ((e.clientY - r.top) / r.height) * H];
  };

  const saveObj = async (o: Obj) => { await api.post(`/api/jobs/${J.id}/objects`, o); await refresh(); };
  const promptFor = (o: Obj): Prompt => o.prompts.find((p) => p.frame === t) ?? { frame: t, points: [], labels: [], box: null };
  const runPreview = async (o: Obj, p: Prompt) => {
    if (!p.points.length && !p.box) { setPreview(null); return; }
    setBusy("preview");
    try {
      const r = await api.post<any>(`/api/jobs/${J.id}/preview`, { frame: t, points: p.points, labels: p.labels, box: p.box });
      const im = await loadImg(r.mask);
      setPreview({ oid: o.id, frame: t, img: tint(im, W, H, ROLE_COLOR[o.role]) });
    } catch (e: any) { setErr(e.message); }
    setBusy(null);
  };
  const ensureObj = async (role: "remove" | "protect" = "remove"): Promise<Obj> => {
    if (obj) return obj;
    const o = await api.post<Obj>(`/api/jobs/${J.id}/objects`, { role, prompts: [] });
    setActive(o.id); await refresh();
    return o;
  };

  const onDown = async (e: React.PointerEvent) => {
    if (mode !== "orig" && mode !== "mask") { if (mode === "split") { const [x] = toXY(e); setSplit(Math.max(0.02, Math.min(0.98, x / W))); } return; }
    const [x, y] = toXY(e);
    if (drawing) { setDrawing([...drawing, [Math.round(x), Math.round(y)]]); return; }
    if (tool === "box") { drag.current = { x0: x, y0: y, x1: x, y1: y }; (e.target as HTMLElement).setPointerCapture(e.pointerId); return; }
    if (tool.startsWith("brush")) {
      const o = await ensureObj();
      if (!brush.current) {
        const c = document.createElement("canvas"); c.width = W; c.height = H;
        const g = c.getContext("2d")!; g.fillStyle = "#000"; g.fillRect(0, 0, W, H);
        const src = (preview && preview.oid === o.id && preview.frame === t) ? preview.img : tracked[o.id];
        if (src) { g.drawImage(src, 0, 0); const d = g.getImageData(0, 0, W, H); for (let i = 0; i < d.data.length; i += 4) { const on = d.data[i + 3] > 0 && (d.data[i] + d.data[i + 1] + d.data[i + 2]) > 0; d.data[i] = d.data[i + 1] = d.data[i + 2] = on ? 255 : 0; d.data[i + 3] = 255; } g.putImageData(d, 0, 0); }
        brush.current = c;
      }
      paint(x, y);
      (e.target as HTMLElement).setPointerCapture(e.pointerId);
      return;
    }
    const o = await ensureObj();
    const p = promptFor(o);
    const np: Prompt = { ...p, points: [...p.points, [Math.round(x), Math.round(y)]], labels: [...p.labels, tool === "click+" ? 1 : 0], brush: false };
    const no = { ...o, prompts: [...o.prompts.filter((q) => q.frame !== t), np] };
    await saveObj(no);
    runPreview(no, np);
  };
  const paint = (x: number, y: number) => {
    const g = brush.current!.getContext("2d")!;
    g.fillStyle = tool === "brush+" ? "#fff" : "#000";
    g.beginPath(); g.arc(x, y, Math.max(6, W / 60), 0, Math.PI * 2); g.fill();
    force((n) => n + 1);
  };
  const onMove = (e: React.PointerEvent) => {
    if (!e.buttons) return;
    const [x, y] = toXY(e);
    if (drag.current) { drag.current.x1 = x; drag.current.y1 = y; draw(); }
    else if (brush.current && tool.startsWith("brush")) paint(x, y);
  };
  const onUp = async () => {
    if (drag.current) {
      const d = drag.current; drag.current = null;
      if (Math.abs(d.x1 - d.x0) < 6 || Math.abs(d.y1 - d.y0) < 6) { draw(); return; }
      const o = await ensureObj();
      const p = promptFor(o);
      const np: Prompt = { ...p, box: [Math.min(d.x0, d.x1), Math.min(d.y0, d.y1), Math.max(d.x0, d.x1), Math.max(d.y0, d.y1)].map(Math.round), brush: false };
      const no = { ...o, prompts: [...o.prompts.filter((q) => q.frame !== t), np] };
      await saveObj(no); runPreview(no, np);
    }
  };
  const applyBrush = async () => {
    if (!brush.current || !obj) return;
    await api.post(`/api/jobs/${J.id}/brush`, { id: obj.id, frame: t, png: brush.current.toDataURL("image/png") });
    brush.current = null; await refresh(); force((n) => n + 1);
  };

  const doTask = async (label: string, fn: () => Promise<any>) => {
    setErr(null); setBusy(label);
    try { await fn(); } catch (e: any) { setErr(e.message); }
    setBusy(null);
  };
  const removeObjsCount = J.objects.filter((o) => o.role === "remove").length;
  const markers = useMemo(() => J.objects.flatMap((o) => o.prompts.map((p) => ({ t: p.frame, color: ROLE_COLOR[o.role] }))), [J.objects]);
  const cov = summary?.per_frame?.map((f: any) => f.observed) as (number | null)[] | undefined;

  return (
    <>
      <TaskBar />
      {err && <div className="err">{err}</div>}
      <div className="studio">
        <div className="col">
          <div className="panel">
            <div className="ph lime"><span className="k">1</span> Select</div>
            <div className="pb col">
              <div className="seg" role="group" aria-label="Tool">
                {(["click+", "click-", "box", "brush+", "brush-"] as Tool[]).map((k) => (
                  <button key={k} className={tool === k ? "on" : ""} onClick={() => { setTool(k); brush.current = null; }}>{{ "click+": "+CLICK", "click-": "−CLICK", box: "BOX", "brush+": "+BRUSH", "brush-": "−BRUSH" }[k]}</button>
                ))}
              </div>
              <div className="hint">Click on a person. <b>− click</b> removes wrong parts. Corrections can be added on any frame; brush edits become prompts when you propagate.</div>
              <div className="col" style={{ gap: 6 }}>
                {J.objects.map((o) => (
                  <div key={o.id} className="row objrow" style={{ border: `2px solid ${o.id === active ? "#111" : "#ccc"}`, padding: 6, background: o.id === active ? "#f6f5ef" : "#fff", cursor: "pointer" }} onClick={() => { setActive(o.id); brush.current = null; }}>
                    <span className={`chip ${o.role}`}>{o.role === "remove" ? "REMOVE" : "PROTECT"}</span>
                    <b style={{ fontSize: 13 }}>{o.label}</b>
                    <span className="muted small">{o.prompts.length} prompt{o.prompts.length !== 1 ? "s" : ""}{J.tracked.includes(o.id) ? " · tracked" : ""}</span>
                    <span style={{ flex: 1 }} />
                    <button className="btn" title="Switch role" onClick={(e) => { e.stopPropagation(); saveObj({ ...o, role: o.role === "remove" ? "protect" : "remove" }); }}>⇄</button>
                    <button className="btn" aria-label="Delete selection" onClick={(e) => { e.stopPropagation(); api.del(`/api/jobs/${J.id}/objects/${o.id}`).then(refresh); if (active === o.id) setActive(null); }}>✕</button>
                  </div>
                ))}
              </div>
              <div className="row">
                <button className="btn red" onClick={async () => { const o = await api.post<Obj>(`/api/jobs/${J.id}/objects`, { role: "remove", prompts: [] }); setActive(o.id); setPreview(null); refresh(); }}>+ OBJECT TO REMOVE</button>
                <button className="btn lime" onClick={async () => { const o = await api.post<Obj>(`/api/jobs/${J.id}/objects`, { role: "protect", prompts: [] }); setActive(o.id); setPreview(null); refresh(); }}>+ PROTECT SUBJECT</button>
              </div>
              {tool.startsWith("brush") && brush.current && <button className="btn lav" onClick={applyBrush}>APPLY BRUSH CORRECTION ON FRAME {t}</button>}
              <label className="row small" style={{ fontWeight: 600 }}>
                <input type="checkbox" checked={J.auto_people} onChange={(e) => api.post(`/api/jobs/${J.id}/auto_people`, { enabled: e.target.checked }).then(refresh)} />
                Remove ALL people automatically (protected subjects stay)
              </label>
              <button className="btn sky" disabled={!!busy || J.objects.every((o) => !o.prompts.length)} onClick={() => doTask("track", () => api.post(`/api/jobs/${J.id}/track`))}>⟲ PROPAGATE SELECTION THROUGH CLIP</button>
              {J.auto_people && <button className="btn" disabled={!!busy} onClick={() => doTask("people", () => api.post(`/api/jobs/${J.id}/people`, { stride: 1 }))}>DETECT PEOPLE IN EVERY FRAME</button>}
            </div>
          </div>
          <div className="panel">
            <div className="ph sky"><span className="k">2</span> Remove</div>
            <div className="pb col">
              <div className="seg" role="group" aria-label="Mode">
                {(["auto", "clean", "pure", "hybrid"] as const).map((m) => <button key={m} className={xmode === m ? "on" : ""} disabled={engine === "v1"} onClick={() => setXmode(m)}>{{ auto: "AUTO", clean: "CLEAN PLATE", pure: "PURE", hybrid: "HYBRID" }[m]}</button>)}
              </div>
              <div className="hint">{engine === "v1" ? "V1 baseline engine (Phase I), kept for comparison." : {
                auto: <><b>AUTO</b>: looks at how the camera moves and picks the method below that fits, then runs it.</>,
                clean: <><b>CLEAN PLATE</b>: for a still (or nearly still) camera. Replaces the whole affected area with a real moment when it was empty and settled, so shadows, dents and folds go too. A clean plate is a real view from <i>another</i> moment, not proof of how the area looked at that instant.</>,
                pure: <><b>PURE</b>: only background the camera really saw. Anything it never saw stays <span style={{ color: "var(--red)" }}>unresolved</span> and is shown as a checkerboard.</>,
                hybrid: <><b>HYBRID</b>: recover first, then complete what was never seen ONCE on a background plate and reproject it, so the fill holds still. Completed pixels are labelled.</>,
              }[xmode]}</div>
              {engine !== "v1" && (xmode === "auto" || xmode === "clean") && <SceneCard busy={!!busy} onPrepare={() => doTask("prepare", () => api.post(`/api/jobs/${J.id}/prepare`))} />}
              {engine !== "v1" && xmode === "clean" && <>
                <label className="row small" style={{ fontWeight: 600 }}><input type="checkbox" checked={envOn} onChange={(e) => setEnvOn(e.target.checked)} /> Also restore what they left behind (shadows, dents, folds)</label>
                <PlateSources value={plateSrc} onChange={setPlateSrc} />
                <RegionList regions={regions} drawing={drawing}
                  onStart={() => { setDrawing([]); setMode("orig"); }} onCancel={() => setDrawing(null)}
                  onFinish={async (a, e) => { await saveRegions([...regions, { start: a, end: e, polygon: drawing! }]); setDrawing(null); }}
                  onDelete={(i) => saveRegions(regions.filter((_, k) => k !== i))} />
              </>}
              {engine !== "v1" && (xmode === "auto" || xmode === "clean") && <label className="row small"><input type="checkbox" checked={allowGen} onChange={(e) => setAllowGen(e.target.checked)} /> Where no real view exists, allow a generated fill (labelled GENERATED). Off = leave it marked unresolved.</label>}
              {(xmode === "pure" || xmode === "hybrid" || engine === "v1") && <div className="seg" role="group" aria-label="Quality">
                {["fast", "balanced", "cinematic"].map((p) => <button key={p} className={preset === p ? "on" : ""} onClick={() => setPreset(p)}>{p.toUpperCase()}</button>)}
              </div>}
              <label className="field">Engine
                <select value={engine} onChange={(e) => setEngine(e.target.value as any)}>
                  <option value="memory">X-RAY temporal memory (Phase II)</option>
                  <option value="v1">V1 baseline (Phase I, for comparison)</option>
                </select>
              </label>
              {engine === "v1" && <label className="field">Background the camera never saw
                <select value={fallback} onChange={(e) => setFallback(e.target.value)}>
                  <option value="none">Leave it visible and mark it (strict, honest)</option>
                  <option value="interpolate">Smooth fill from surroundings (labelled INTERPOLATED)</option>
                  <option value="lama">LaMa inpainting (labelled GENERATED)</option>
                </select>
              </label>}
              <button className="btn big lime" disabled={!!busy || !!drawing || (!removeObjsCount && !J.auto_people)} onClick={() => doTask("process", () =>
                engine !== "v1" && xmode === "auto" ? api.post(`/api/jobs/${J.id}/auto`, { allow_generated: allowGen })
                  : engine !== "v1" && xmode === "clean" ? api.post(`/api/jobs/${J.id}/cleanplate`, { env: envOn, allow_generated: allowGen, manual_sources: plateSrc,
                    label: `CLEAN PLATE${envOn ? " + ENV" : ""}${plateSrc.length ? ` (frames ${plateSrc.join(",")})` : ""}` })
                  : api.post(`/api/jobs/${J.id}/process`, engine === "v1" ? { engine, preset, fallback, label: `V1 ${preset}${fallback !== "none" ? "+" + fallback : ""}` }
                    : { engine, preset, mode: xmode, label: `${xmode.toUpperCase()} ${preset}` }))}>X-RAY · REMOVE</button>
              <div className="hint">Tracks anything not yet tracked, estimates camera motion, then recovers the background from other frames.{xmode === "clean" || xmode === "auto" ? " CLEAN PLATE first runs a PURE pass (reused if one exists) for spots with no clean view." : ""}</div>
            </div>
          </div>
          {run && summary && (
            <div className="panel">
              <div className="ph lav"><span className="k">3</span> Result & export</div>
              <div className="pb col">
                <div className="grid2" style={{ gap: 8 }}>
                  <div className="stat"><div className="l">recovered from video</div><div className="v">{pct(summary.coverage?.observed)}</div></div>
                  <div className="stat"><div className="l">unresolved</div><div className="v" style={{ color: summary.coverage?.unresolved > 0.001 ? "var(--red)" : undefined }}>{pct(summary.coverage?.unresolved)}</div></div>
                </div>
                {isClean && <div className="col" style={{ gap: 4, border: "2px solid #111", padding: 6, background: "#f6f5ef" }}>
                  <div className="row small" style={{ gap: 6 }}><i className="dot" style={{ background: "#00fff0", border: "1px solid #111" }} /><span style={{ flex: 1 }}>person area from a clean plate</span><b>{pct(summary.person_coverage?.clean_plate)}</b></div>
                  <div className="row small" style={{ gap: 6 }}><i className="dot" style={{ background: "#c5b3ff", border: "1px solid #111" }} /><span style={{ flex: 1 }}>person area from temporal recovery</span><b>{pct(summary.person_coverage?.temporal)}</b></div>
                  <div className="row small" style={{ gap: 6 }}><i className="dot" style={{ background: "#ff2828", border: "1px solid #111" }} /><span style={{ flex: 1 }}>person area unresolved</span><b>{pct(summary.person_coverage?.unresolved)}</b></div>
                  {summary.person_coverage?.fallback > 0 && <div className="row small" style={{ gap: 6 }}><i className="dot" style={{ background: "#fff", border: "1px solid #111" }} /><span style={{ flex: 1 }}>person area generated (labelled)</span><b>{pct(summary.person_coverage?.fallback)}</b></div>}
                  {summary.env_layers_px && Object.entries(summary.env_layers_px).filter(([k]) => !k.startsWith("removed person")).map(([k, v]: any) => (
                    <div key={k} className="row small" style={{ gap: 6 }}><span style={{ flex: 1 }} className="muted">{k}</span><b>{(v / summary.frames / 1000).toFixed(1)}k px/frame</b></div>))}
                  {summary.mode === "clean" && <div className="hint">Environmental restoration was off: only the people themselves were replaced.</div>}
                </div>}
                <div className="muted small">{summary.engine === "memory" ? `${String(summary.mode ?? "pure").toUpperCase()} · temporal memory` : isClean ? `CLEAN PLATE${summary.mode === "clean_env" ? " + environmental restoration" : ""} · fallback ${summary.base_run}` : "V1 baseline"} · {summary.frames} frames · {summary.seconds}s · {summary.fps} fps · completed {pct(summary.coverage?.fallback)}</div>
                {summary.evidence_from && <div className="muted small">evidence pass reused from PURE run {summary.evidence_from} ({summary.evidence_seconds}s); this run only completed the plate</div>}
                <CategoryBars by={summary.coverage?.by_category} />
                {summary.coverage?.unresolved > 0.001 && !markUnresolved && <div className="err" style={{ margin: 0 }}>PARTIAL REMOVAL — unresolved pixels are showing the original footage.</div>}
                <div className="grid2" style={{ gap: 8 }}>
                  <label className="field">Resolution<select value={exp.resolution} onChange={(e) => setExp({ ...exp, resolution: e.target.value })}><option value="native">Original ({J.source.display_width}×{J.source.display_height})</option><option value="processing">Processing ({W}×{H})</option></select></label>
                  <label className="field">Quality<select value={exp.crf} onChange={(e) => setExp({ ...exp, crf: +e.target.value })}><option value={16}>High (CRF 16)</option><option value={18}>Standard (CRF 18)</option><option value={23}>Small (CRF 23)</option></select></label>
                </div>
                {summary.coverage?.unresolved > 0.001 && <label className="field">Unresolved pixels in the export
                  <select value={exp.unresolved} onChange={(e) => setExp({ ...exp, unresolved: e.target.value })}>
                    <option value="checker">Mark them (checkerboard)</option>
                    <option value="original">Keep the original footage (file tagged PARTIAL REMOVAL)</option>
                  </select></label>}
                <label className="row small"><input type="checkbox" checked={exp.audio} onChange={(e) => setExp({ ...exp, audio: e.target.checked })} /> Keep original audio{J.source.audio?.length ? "" : " (clip has none)"}</label>
                <button className="btn lav" disabled={!!busy} onClick={() => doTask("export", () => api.post(`/api/jobs/${J.id}/runs/${run}/export`, exp))}>EXPORT MP4</button>
                {J.exports.map((n) => <a key={n} className="btn" href={`/api/jobs/${J.id}/files/exports/${n}`} download>⬇ {n}</a>)}
                <button className="btn" onClick={() => { if (confirm("Delete this reconstruction run?")) api.del(`/api/jobs/${J.id}/runs/${run}`).then(() => { setRun(null); refresh(); }); }}>Delete run</button>
              </div>
            </div>
          )}
        </div>
        <div className="col">
          <div className="viewer">
            <div className="transport" style={{ borderTop: 0, borderBottom: "2px solid #333" }}>
              {(["orig", "mask", "out", "split", "impact", "plate"] as const).map((m) => (
                <button key={m} className={mode === m ? "on" : ""} disabled={(m === "out" || m === "split") && !run || (m === "mask" && !J.has_masks) || ((m === "impact" || m === "plate") && !isClean)}
                  title={m === "impact" ? "What was restored: person, shadow, surface, lingering, manual" : m === "plate" ? "The clean observations the result was assembled from" : undefined} onClick={() => setMode(m)}>
                  {{ orig: "ORIGINAL", mask: "MASKS", out: "RESULT", split: "SPLIT", impact: "IMPACT", plate: "PLATE" }[m]}
                </button>
              ))}
              {mode === "impact" && <select value={envLayer} onChange={(e) => setEnvLayer(e.target.value)} aria-label="Impact layer">
                {[["all", "all layers"], ["person", "person"], ["shadow", "shadow"], ["surface", "surface / deformation"], ["persist", "lingering"], ["manual", "drawn by hand"]].map(([k, v]) => <option key={k} value={k}>{v}</option>)}
              </select>}
              {mode === "split" && <select value={splitLeft} onChange={(e) => setSplitLeft(e.target.value)} aria-label="Left side of the split">
                <option value="orig">left: original</option>
                {J.runs.filter((r) => r.complete && r.id !== run).map((r) => <option key={r.id} value={r.id}>left: {r.label || r.id}</option>)}
              </select>}
              <button className={showMasks ? "on" : ""} onClick={() => setShowMasks(!showMasks)}>SELECTION OVERLAY</button>
              <button className={markUnresolved ? "on" : ""} disabled={!run} title="Show pixels that could not be recovered as a checkerboard" onClick={() => setMarkUnresolved(!markUnresolved)}>▦ UNRESOLVED</button>
              <span style={{ flex: 1 }} />
              <span className="tc" style={{ minWidth: 0 }}>{busy ? `… ${busy}` : obj ? `ACTIVE: ${obj.label}` : "click to start a selection"}</span>
            </div>
            <div className="stage">
              <canvas ref={cv} onPointerDown={onDown} onPointerMove={onMove} onPointerUp={onUp} style={{ cursor: mode === "split" ? "ew-resize" : "crosshair" }} aria-label="Video frame" />
              {mode === "split" && <><span className="badge">{splitLeft === "orig" ? "ORIGINAL" : (J.runs.find((r) => r.id === splitLeft)?.label ?? splitLeft).toUpperCase()}</span><span className="badge r">{(summary?.label ?? "X-RAY").toUpperCase()}</span></>}
              {mode === "impact" && <span className="badge" style={{ top: "auto", bottom: 8 }}>RED person · PURPLE shadow · ORANGE surface · YELLOW lingering · WHITE drawn · LIME protected</span>}
              {mode === "plate" && <span className="badge" style={{ top: "auto", bottom: 8 }}>CLEAN OBSERVATIONS (from other moments)</span>}
              {(mode === "out" || mode === "split") && run && summary?.coverage?.unresolved > 0.001 && !markUnresolved && <span className="badge" style={{ top: "auto", bottom: 8, background: "var(--red)", color: "#fff" }}>PARTIAL REMOVAL</span>}
            </div>
            <Transport T={T} fps={J.fps} />
            <Timeline T={T} markers={markers} coverage={mode === "out" || mode === "split" ? cov : undefined} />
          </div>
          <div className="legend">
            <span><i className="dot" style={{ background: "#ff3b3b" }} /> remove</span>
            <span><i className="dot" style={{ background: "#d4ff00" }} /> protected</span>
            <span><i className="dot" style={{ background: "#888" }} /> not used as evidence</span>
            <span className="muted">Space play · ←/→ step · Shift = 10 frames</span>
            {(mode === "out" || mode === "split") && <span>timeline bars: per-frame unresolved share (green = fully recovered)</span>}
          </div>
          <SourcePanel />
        </div>
      </div>
    </>
  );
  void setT;
}

const CAT_COLOR: Record<string, string> = {
  "RECOVERED · SAME POSITION": "#d4ff00", "RECOVERED · GEOMETRICALLY WARPED": "#80bfff", "RECOVERED · MULTI-FRAME FUSION": "#c5b3ff",
  "RECOVERED · LOW RELIABILITY": "#ffaa00", "UNRESOLVED · NEVER OBSERVED": "#ff2828", "UNRESOLVED · OBSERVED BUT UNRELIABLE": "#ff3c8c",
  "FALLBACK · CLASSICAL INTERPOLATION": "#c8c8c8", "FALLBACK · GENERATIVE INPAINTING (LaMa)": "#ffffff", "FALLBACK · BACKGROUND PLATE (UNVERIFIED)": "#5a78a0",
  "CLEAN PLATE · DIRECT OBSERVATION": "#00fff0", "CLEAN PLATE · GEOMETRICALLY REPROJECTED": "#3d7bff",
};

export function CategoryBars({ by }: { by?: Record<string, number> }) {
  if (!by) return null;
  const items = Object.entries(by).filter(([, v]) => v > 0.0005);
  return (
    <div className="col" style={{ gap: 3 }} aria-label="Where the removed pixels came from">
      <div className="row" style={{ height: 14, border: "2px solid #111", gap: 0 }}>
        {items.map(([k, v]) => <div key={k} title={`${k}: ${pct(v)}`} style={{ width: `${v * 100}%`, background: CAT_COLOR[k] ?? "#999", height: "100%" }} />)}
      </div>
      {items.map(([k, v]) => <div key={k} className="row small" style={{ gap: 6 }}><i className="dot" style={{ background: CAT_COLOR[k] ?? "#999", border: "1px solid #111" }} /><span style={{ flex: 1 }}>{k}</span><b>{pct(v)}</b></div>)}
    </div>
  );
}

function SourcePanel() {
  const { job } = useApp();
  const s = job!.source;
  return (
    <div className="panel">
      <div className="ph">Source</div>
      <div className="pb kv">
        <span className="k">file</span><span className="v">{job!.name}</span>
        <span className="k">video</span><span className="v">{s.display_width}×{s.display_height} · {s.fps?.toFixed(3)} fps · {s.codec} · {s.duration?.toFixed(2)} s{s.rotation ? ` · rotated ${s.rotation}°` : ""}</span>
        <span className="k">colour</span><span className="v">{s.color_transfer ?? "unknown"}{s.hdr ? " (HDR: processed as SDR)" : ""}{s.vfr_suspected ? " · variable frame rate" : ""}</span>
        <span className="k">audio</span><span className="v">{s.audio?.length ? s.audio.map((a: any) => `${a.codec} ${a.channels}ch`).join(", ") : "none"}</span>
        <span className="k">processing</span><span className="v">{job!.processing.width}×{job!.processing.height} · {job!.frames} frames{job!.processing.stride > 1 ? ` · every ${job!.processing.stride}th` : ""}{job!.processing.truncated ? " · truncated at max frames" : ""}</span>
      </div>
    </div>
  );
}
