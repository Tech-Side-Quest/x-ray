import { useEffect, useRef, useState } from "react";
import { api, fmtTime, frameUrl, pct } from "../api";
import { TaskBar, useApp } from "../App";
import { Timeline, Transport } from "./Player";
import { Bars, NeedRun, NoJob, useSummary } from "./common";

const LAYERS: Record<string, string> = { reality: "REALITY MAP", conf: "RELIABILITY", source: "TEMPORAL SOURCE", pure: "RESULT ▦", out: "RESULT (RAW)", orig: "ORIGINAL", env: "IMPACT", plate: "CLEAN PLATE" };
const TIER_COLOR: Record<string, string> = { HIGH: "#d4ff00", MEDIUM: "#80bfff", LOW: "#ffaa00", UNOBSERVED: "#ff6b6b", "UNRESOLVED (REJECTED)": "#ff8cba", SYNTHETIC: "#ffffff", "UNVERIFIED (PLATE)": "#a9b8cc" };

export function Inspector() {
  const { job, run, t, health } = useApp();
  const summary = useSummary();
  const [layer, setLayer] = useState("reality");
  const [pix, setPix] = useState<any>(null);
  const [pt, setPt] = useState<{ x: number; y: number } | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [blend, setBlend] = useState(0.0);
  const box = useRef<HTMLDivElement>(null);
  useEffect(() => { if (pt && job && run) inspect(pt.x, pt.y); }, [t, run]); // eslint-disable-line
  if (!job) return <NoJob what="the Reality Inspector" />;
  if (!run) return <NeedRun />;
  const W = job.processing.width, H = job.processing.height;
  async function inspect(x: number, y: number) {
    setErr(null);
    try { setPix(await api.get(`/api/jobs/${job!.id}/runs/${run}/inspect?t=${t}&x=${x}&y=${y}`)); } catch (e: any) { setPix(null); setErr(e.message); }
  }
  const click = (e: React.MouseEvent) => {
    const r = box.current!.getBoundingClientRect();
    const x = Math.round(((e.clientX - r.left) / r.width) * W), y = Math.round(((e.clientY - r.top) / r.height) * H);
    setPt({ x, y }); inspect(x, y);
  };
  const colors: Record<string, string> = health?.category_colors ?? {};
  const cov = summary?.coverage;
  const byCat = cov?.by_category ?? {};
  const totalHole = cov?.hole_px_total || 1;
  const usage: number[] = summary?.source_usage ?? [];
  const per = summary?.per_frame ?? [];
  return (
    <div className="col">
      <TaskBar kinds={["export", "diagnostic"]} />
      <div className="studio" style={{ gridTemplateColumns: "1fr 360px" }}>
        <div className="col">
          <div className="viewer">
            <div className="transport" style={{ borderTop: 0, borderBottom: "2px solid #333" }}>
              {Object.entries(LAYERS).map(([k, v]) => <button key={k} className={layer === k ? "on" : ""} onClick={() => setLayer(k)}>{v}</button>)}
              {["reality", "conf", "source"].includes(layer) && <label className="row small" style={{ color: "#ccc", gap: 6 }}>see-through <input type="range" min={0} max={0.9} step={0.05} value={blend} onChange={(e) => setBlend(+e.target.value)} /></label>}
              <span style={{ flex: 1 }} />
              <span className="tc" style={{ minWidth: 0 }}>click any pixel</span>
            </div>
            <div className="stage">
              <div ref={box} onClick={click} style={{ position: "relative", aspectRatio: `${W} / ${H}`, maxHeight: "66vh", height: W > H ? undefined : "66vh", width: W > H ? "100%" : undefined, cursor: "crosshair" }}>
                <img src={frameUrl(job.id, t, layer, layer === "orig" ? null : run)} alt={LAYERS[layer]} style={{ position: "absolute", inset: 0, width: "100%", height: "100%" }} draggable={false} />
                {blend > 0 && ["reality", "conf", "source"].includes(layer) && <img src={frameUrl(job.id, t, "out", run)} alt="" style={{ position: "absolute", inset: 0, width: "100%", height: "100%", opacity: blend }} draggable={false} />}
                {pt && <div className="crosshair" style={{ left: `${(100 * pt.x) / W}%`, top: `${(100 * pt.y) / H}%` }} />}
                {pix?.source_xy && pix.source_frame === t && <div className="crosshair src" style={{ left: `${(100 * pix.source_xy[0]) / W}%`, top: `${(100 * pix.source_xy[1]) / H}%` }} />}
              </div>
            </div>
            <Transport T={job.frames} fps={job.fps} />
            <Timeline T={job.frames} coverage={per.map((f: any) => f.observed)} />
          </div>
          {layer === "reality" && <div className="legend">{Object.entries(colors).map(([k, c]) => <span key={k}><i className="dot" style={{ background: c }} />{k}</span>)}</div>}
          {layer === "conf" && <div className="legend"><span>dark = original footage · black→lime = reliability 0→1 of recovered pixels · red = unresolved</span></div>}
          {layer === "source" && <div className="legend"><span><i className="dot" style={{ background: "#3a7bd5" }} />borrowed from the past</span><span><i className="dot" style={{ background: "#ff8c1a" }} />borrowed from the future</span><span>brighter = further away in time</span></div>}
        </div>
        <div className="col">
          <div className="panel">
            <div className="ph lime"><span className="k">PIXEL</span> {pix ? `(${pix.x}, ${pix.y}) · frame ${pix.frame}` : "inspector"}</div>
            <div className="pb col">
              {!pix && !err && <div className="hint">Click a pixel to see where it came from. All values are read from the provenance stored with this run.</div>}
              {err && <div className="err">{err}</div>}
              {pix && (
                <>
                  <div className="chip" style={{ background: colors[pix.category] ?? "#fff", color: pix.code === 0 || pix.code === 6 ? "#fff" : "#111", fontSize: 12, alignSelf: "flex-start" }}>{pix.category}</div>
                  <div style={{ fontWeight: 800, fontSize: 14 }}>{pix.method}</div>
                  {pix.confidence_tier && <div className="row small" style={{ gap: 6 }}><span>confidence</span><b className="chip" style={{ background: TIER_COLOR[pix.confidence_tier] ?? "#eee", color: "#111" }}>{pix.confidence_tier}</b><span className="muted">category, not a probability</span></div>}
                  {pix.blend_note && <div className="hint" style={{ borderLeft: "4px solid var(--lav)", paddingLeft: 6 }}>{pix.blend_note}</div>}
                  <div className="kv">
                    <span className="k">time</span><span className="v">{fmtTime(pix.time)}</span>
                    {pix.observed && <>
                      <span className="k">source frame</span><span className="v">{pix.source_frame} · {fmtTime(pix.source_time)} ({pix.source_frame - pix.frame > 0 ? "+" : ""}{pix.source_frame - pix.frame} frames)</span>
                      <span className="k">position in source</span><span className="v">{pix.source_xy ? `(${pix.source_xy[0]}, ${pix.source_xy[1]})` : "—"}</span>
                      <span className="k">weight</span><span className="v">{pix.source_weight}</span>
                      {pix.second_source != null && <><span className="k">2nd source</span><span className="v">frame {pix.second_source} · weight {pix.second_weight}</span></>}
                      {pix.clean_plate ? <>
                        <span className="k">plate level</span><span className="v">{pix.clean_plate.level}{pix.clean_plate.residual_region ? " (residual region)" : ""}</span>
                        <span className="k">state match</span><span className="v">ring error {pix.clean_plate.state_error} levels (surroundings now vs then)</span>
                        <span className="k">settled</span><span className="v">{pix.clean_plate.settled_for_frames} frames unchanged at the source</span>
                        <span className="k">seen</span><span className="v">{pix.clean_plate.observed_after_contact > 0.5 ? "after a removed person had touched this area (settled since)" : "before any removed person touched this area"}</span>
                      </> : <><span className="k">agreeing views</span><span className="v">{pix.agreeing_observations}</span></>}
                      <span className="k">transform</span><span className="v">{pix.transform ?? "—"}{pix.layer ? ` · plane ${pix.layer}` : ""}{pix.local_flow ? " + local flow" : ""}</span>
                      <span className="k">colour gain</span><span className="v">{(pix.gain ?? pix.clean_plate?.gain) ? (pix.gain ?? pix.clean_plate.gain).map((g: number) => g.toFixed(3)).join(" / ") : "—"}</span>
                      {!pix.clean_plate && <><span className="k">ring error</span><span className="v">{pix.ring_error ?? "—"}</span></>}
                      {pix.geometric_residual_px != null && <><span className="k">geometry residual</span><span className="v">{pix.geometric_residual_px} px (rigid matches near the hole)</span></>}
                      <span className="k">reliability</span><span className="v">{pix.reliability}</span>
                    </>}
                    {pix.restored_layer && <><span className="k">restored from</span><span className="v">{pix.restored_layer}</span></>}
                    {pix.engine && <><span className="k">engine</span><span className="v">{pix.engine === "memory" ? `temporal memory · ${String(pix.mode ?? "pure").toUpperCase()}` : pix.engine === "cleanplate" ? `CLEAN PLATE${pix.mode === "clean_env" ? " + environmental restoration" : ""}` : "V1 baseline"}</span></>}
                    <span className="k">generative</span><span className="v" style={{ color: pix.generative_fallback ? "var(--red)" : undefined }}>{pix.generative_fallback ? "YES · LaMa inpainting" : pix.code === 9 ? "no · background plate value, not verified for this frame" : pix.code === 7 ? "no · classical interpolation (not observed)" : "no"}</span>
                  </div>
                  {pix.unresolved_reason && <div className="hint"><b>Why not recovered:</b> {pix.unresolved_reason}</div>}
                  {pix.rejected_sources?.length > 0 && (
                    <div className="col" style={{ gap: 2 }}>
                      <div className="small"><b>Sources rejected for this frame</b> ({pix.rejected_total} total, nearest shown)</div>
                      {pix.rejected_sources.map((r: any, i: number) => (
                        <div key={i} className="row small" style={{ gap: 6 }}><b style={{ minWidth: 70 }}>frame {r.s}</b><span className="muted" style={{ minWidth: 44 }}>{r.dt > 0 ? "+" : ""}{r.dt}</span><span style={{ flex: 1 }}>{String(r.status).replace("rejected: ", "")}</span><span className="muted">{r.geo_px != null ? `${r.geo_px} px` : r.ring_err != null ? `err ${r.ring_err}` : ""}</span></div>
                      ))}
                    </div>
                  )}
                  {pix.observed && <div className="hint">Reliability combines alignment quality, sharpness, distance from the mask edge, agreement between views and number of supporting observations. It is a heuristic score, not a calibrated probability.</div>}
                  {pix.observed && pix.source_frame !== t && (
                    <div className="col" style={{ gap: 4 }}>
                      <div className="small"><b>Source frame {pix.source_frame}</b> (cross = the pixel used)</div>
                      <div style={{ position: "relative", aspectRatio: `${W} / ${H}`, border: "2px solid var(--ink)", maxHeight: 360, margin: W > H ? undefined : "0 auto", height: W > H ? undefined : 360 }}>
                        <img src={frameUrl(job.id, pix.source_frame, "orig")} alt="source frame" style={{ position: "absolute", inset: 0, width: "100%", height: "100%" }} />
                        {pix.source_xy && <div className="crosshair src" style={{ left: `${(100 * pix.source_xy[0]) / W}%`, top: `${(100 * pix.source_xy[1]) / H}%` }} />}
                      </div>
                    </div>
                  )}
                </>
              )}
            </div>
          </div>
          {cov && (
            <div className="panel">
              <div className="ph sky">Coverage · whole clip</div>
              <div className="pb col">
                <div className="small muted">{totalHole.toLocaleString()} removed pixels over {summary.frames} frames</div>
                {Object.entries(byCat).filter(([, v]) => (v as number) > 0).sort((a, b) => (b[1] as number) - (a[1] as number)).map(([k, v]) => (
                  <div key={k} className="col" style={{ gap: 2 }}>
                    <div className="row small" style={{ justifyContent: "space-between" }}><span><i className="dot" style={{ background: colors[k] ?? "#999" }} /> {k}</span><b>{pct(v as number, 2)}</b></div>
                    <div className="progress" style={{ height: 10 }}><div style={{ width: `${100 * (v as number)}%`, background: colors[k] ?? "#999" }} /></div>
                  </div>
                ))}
                <div className="small"><b>Reliability histogram</b> (recovered pixels, 0 → 1)</div>
                <Bars values={summary.reliability_hist ?? []} h={60} colors={(summary.reliability_hist ?? []).map((_: any, i: number) => (i < 2 ? "#ff3b3b" : i < 5 ? "#ffaa00" : "#9acd00"))} />
                <div className="small"><b>Frames used as sources</b> (how often each frame supplied pixels)</div>
                <Bars values={usage} h={50} color="var(--lav)" pick={t} />
                <div className="kv">
                  <span className="k">runtime</span><span className="v">{summary.seconds}s · {summary.fps} fps{summary.evidence_from ? ` (+ ${summary.evidence_seconds}s evidence pass, run ${summary.evidence_from})` : ""}</span>
                  <span className="k">peak memory</span><span className="v">{summary.peak_rss_mb} MB</span>
                  <span className="k">fallback</span><span className="v">{summary.config?.fallback}</span>
                </div>
              </div>
            </div>
          )}
          <Diagnostics />
        </div>
      </div>
    </div>
  );
}

function Diagnostics() {
  const { job, run, tasks } = useApp();
  const fin = tasks.filter((t) => t.kind === "diagnostic" && t.state === "done").length;
  const [files, setFiles] = useState<string[]>([]);
  const [busy, setBusy] = useState<string | null>(null);
  const load = () => job && api.get<string[]>(`/api/jobs/${job.id}/diagnostics`).then(setFiles).catch(() => {});
  useEffect(() => { load(); }, [job?.id, run, fin]); // eslint-disable-line
  if (!job || !run) return null;
  const kinds = { side_by_side: "Side by side", quad: "4-up (orig · result · reality · sources)", reality: "Reality map", confidence: "Reliability map", sources: "Temporal sources", masks: "Masks" };
  return (
    <div className="panel">
      <div className="ph lav">Diagnostic videos</div>
      <div className="pb col">
        <div className="row">{Object.entries(kinds).map(([k, v]) => <button key={k} className="btn" disabled={!!busy} onClick={async () => { setBusy(k); try { await api.post(`/api/jobs/${job.id}/runs/${run}/diagnostic`, { kind: k }); } finally { setBusy(null); } }}>{v}</button>)}</div>
        <div className="hint">Diagnostics are separate files; the clean export never contains overlays.</div>
        {files.map((f) => <a key={f} className="btn" href={`/api/jobs/${job.id}/files/diagnostics/${f}`} download>⬇ {f}</a>)}
      </div>
    </div>
  );
}
