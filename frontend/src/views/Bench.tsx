import { useEffect, useMemo, useState } from "react";
import { api } from "../api";
import { TaskBar, useApp } from "../App";

const METRICS: Record<string, { label: string; better: "hi" | "lo"; fmt: (v: number) => string; help: string }> = {
  psnr_observable: { label: "PSNR (observable) dB", better: "hi", fmt: (v) => (v >= 99 ? "exact" : v.toFixed(2)), help: "Quality inside the removed region, only where the true background was visible in some other frame. Unresolved pixels count with the original (wrong) footage, so leaving holes is penalised." },
  ssim_observable: { label: "SSIM (observable)", better: "hi", fmt: (v) => v.toFixed(3), help: "Structural similarity on the same pixels." },
  mae_observable: { label: "MAE (observable)", better: "lo", fmt: (v) => v.toFixed(2), help: "Mean absolute error, 0–255." },
  coverage_observed: { label: "Recovered from footage", better: "hi", fmt: (v) => `${(100 * v).toFixed(1)}%`, help: "Share of removed pixels filled with observed evidence (copy, warp or fusion)." },
  unresolved: { label: "Unresolved", better: "lo", fmt: (v) => `${(100 * v).toFixed(1)}%`, help: "Left visible and flagged. Correct when the background was never visible." },
  false_confident_rate: { label: "False-confident rate", better: "lo", fmt: (v) => `${(100 * v).toFixed(2)}%`, help: "Pixels labelled confidently recovered (reliability ≥ 0.45) that are actually wrong by > 30 levels. The honesty metric." },
  temporal_error: { label: "Temporal flicker", better: "lo", fmt: (v) => v.toFixed(2), help: "Mean frame-to-frame change inside the region where the ground truth is static." },
  unobservable_flagged: { label: "Never-seen flagged", better: "hi", fmt: (v) => `${(100 * v).toFixed(1)}%`, help: "Of pixels that were never visible in any frame, the share the method honestly marked as unresolved/unreliable." },
  outside_modification: { label: "Changed outside mask", better: "lo", fmt: (v) => `${(100 * v).toFixed(3)}%`, help: "Pixels changed outside the removal mask. Should be 0." },
  fps: { label: "Speed (fps)", better: "hi", fmt: (v) => v.toFixed(1), help: "Reconstruction frames per second at 640×360 on this machine (geometry excluded)." },
};

const CMETRICS: Record<string, { label: string; better: "hi" | "lo"; fmt: (v: number) => string; help: string }> = {
  psnr_visible: { label: "PSNR of what you see (dB)", better: "hi", fmt: (v) => v.toFixed(2), help: "Every pixel of the removal area as displayed: recovered, completed, or (PURE) the original person still there. The viewer's experience." },
  psnr_recovered: { label: "PSNR of recovered pixels (dB)", better: "hi", fmt: (v) => v.toFixed(2), help: "Only pixels the engine claims it recovered from footage: how right the claims are." },
  coverage: { label: "Recovered from footage", better: "hi", fmt: (v) => `${(100 * v).toFixed(1)}%`, help: "Share of the removal area filled with observed evidence. Masks are exact, so it cannot be inflated by shrinking them." },
  bad_confident: { label: "Wrong but confident", better: "lo", fmt: (v) => `${(100 * v).toFixed(2)}%`, help: "Recovered pixels labelled same-position / warped / fused that are wrong by more than 30 levels. A system that fills 95% incorrectly is worse than 70% accurately." },
  leakage: { label: "Person still visible", better: "lo", fmt: (v) => `${(100 * v).toFixed(1)}%`, help: "Share of the removal area that still shows the removed person (unresolved in PURE, or wrong fills)." },
  flicker: { label: "Temporal flicker", better: "lo", fmt: (v) => v.toFixed(2), help: "Mean |frame-to-frame change of the output − frame-to-frame change of the true background| in the removal area." },
  generated: { label: "Completed (not observed)", better: "lo", fmt: (v) => `${(100 * v).toFixed(1)}%`, help: "HYBRID only: pixels filled by plate completion or interpolation, always labelled." },
  err_rate_high: { label: "Error rate of HIGH tier", better: "lo", fmt: (v) => `${(100 * v).toFixed(1)}%`, help: "Share of HIGH-confidence pixels that are wrong by more than 30 levels." },
  fps: { label: "Speed (fps)", better: "hi", fmt: (v) => v.toFixed(2), help: "Reconstruction frames per second (854×480 composites, M4)." },
};

function Composite({ list }: { list: any }) {
  const comp: any[] = list?.composite ?? [];
  const [tag, setTag] = useState<string | null>(null);
  const [res, setRes] = useState<any>(null);
  const [metric, setMetric] = useState("psnr_visible");
  const [cond, setCond] = useState("gt");
  const [video, setVideo] = useState<string | null>(null);
  // open the final round (with videos) if there is one, otherwise the newest
  useEffect(() => { if (!tag && comp.length) setTag((comp.find((c) => /final$/.test(c.tag) && c.videos?.length) ?? comp[comp.length - 1]).tag); }, [comp.length]); // eslint-disable-line
  useEffect(() => { setRes(null); setVideo(null); if (tag) api.get(`/api/bench/${tag}`).then((r: any) => { setRes(r); if (!r.meta.conds.includes(cond)) setCond(r.meta.conds[0]); }).catch(() => setRes(null)); }, [tag]); // eslint-disable-line
  if (!comp.length) return null;
  const M = CMETRICS[metric];
  const meta = comp.find((c) => c.tag === tag);
  const rows = (res?.rows ?? []).filter((r: any) => r.cond === cond);
  const scenes = [...new Set(rows.map((r: any) => r.scene))] as string[];
  const engines: string[] = res?.meta.engines ?? [];
  const get = (s: string, e: string) => rows.find((r: any) => r.scene === s && r.engine === e);
  const mean = (e: string) => { const v = scenes.map((s) => get(s, e)?.[metric]).filter((x: any) => x != null && isFinite(x)); return v.length ? v.reduce((a: number, b: number) => a + b, 0) / v.length : null; };
  return (
    <div className="panel">
      <div className="ph sky"><span className="k">06·B</span> DAVIS composites · real camera motion, exact ground truth</div>
      <div className="pb col">
        <div className="row">
          <label className="field" style={{ flexDirection: "row", alignItems: "center" }}>RUN
            <select value={tag ?? ""} onChange={(e) => setTag(e.target.value)}>{comp.map((c) => <option key={c.tag} value={c.tag}>{c.tag} · {c.meta.created} · {c.rows} rows</option>)}</select></label>
          <div className="seg">{(res?.meta.conds ?? []).map((c: string) => <button key={c} className={cond === c ? "on" : ""} onClick={() => setCond(c)}>{c === "gt" ? "EXACT MASKS" : "SELECTED ONLY"}</button>)}</div>
          <label className="field" style={{ flexDirection: "row", alignItems: "center" }}>METRIC
            <select value={metric} onChange={(e) => setMetric(e.target.value)}>{Object.entries(CMETRICS).map(([k, v]) => <option key={k} value={k}>{v.label}</option>)}</select></label>
        </div>
        <div className="hint"><b>{M.label}:</b> {M.help} {cond === "gt" ? "Exact masks: every moving thing is excluded, so only reconstruction is tested." : "Selected only: the clip's own movers are not excluded; the engine must reject them itself."} DAVIS clips are used locally for research evaluation only.</div>
        {res && (
          <div style={{ overflowX: "auto", maxHeight: "60vh" }}>
            <table className="t">
              <thead><tr><th>scene</th>{engines.map((e) => <th key={e}>{e}</th>)}<th>video</th></tr></thead>
              <tbody>
                {scenes.map((s) => {
                  const vals = engines.map((e) => get(s, e)?.[metric] as number | null | undefined);
                  const fin = vals.filter((v): v is number => v != null && isFinite(v));
                  const best = fin.length ? (M.better === "hi" ? Math.max(...fin) : Math.min(...fin)) : null;
                  const vid = `${s}_${cond}`;
                  return (
                    <tr key={s}><td>{s}</td>
                      {vals.map((v, i) => <td key={i} className={v != null && best != null && Math.abs(v - best) < 1e-9 && fin.length > 1 ? "best" : ""}>{v == null || !isFinite(v) ? "—" : M.fmt(v)}</td>)}
                      <td>{meta?.videos?.includes(vid) ? <button className="btn" style={{ padding: "1px 6px" }} onClick={() => setVideo(video === vid ? null : vid)}>{video === vid ? "hide" : "play"}</button> : <a className="btn" style={{ padding: "1px 6px" }} href={`/api/bench/${tag}/file/${vid}.jpg`} target="_blank" rel="noreferrer">strip</a>}</td>
                    </tr>
                  );
                })}
                <tr style={{ borderTop: "3px solid #111" }}><td><b>mean</b></td>{engines.map((e) => { const m = mean(e); return <td key={e}><b>{m == null ? "—" : M.fmt(m)}</b></td>; })}<td /></tr>
              </tbody>
            </table>
          </div>
        )}
        {video && tag && (
          <div className="col" style={{ gap: 4 }}>
            <div className="small"><b>{video}</b> · input · ground truth · {engines.join(" · ")} (all panes in one synchronised video, full consecutive segment)</div>
            <video key={video} src={`/api/bench/${tag}/file/${video}.mp4`} controls loop autoPlay muted playsInline style={{ maxWidth: "100%", border: "2px solid var(--ink)", background: "#000" }} />
            <div className="row small"><span className="muted">slow motion:</span>{[1, 0.5, 0.25].map((r) => <button key={r} className="btn" style={{ padding: "1px 6px" }} onClick={(e) => { const v = (e.currentTarget.closest(".col") as HTMLElement).querySelector("video"); if (v) v.playbackRate = r; }}>{r}×</button>)}</div>
          </div>
        )}
      </div>
    </div>
  );
}

export function Bench() {
  const { tasks } = useApp();
  const [list, setList] = useState<any>(null);
  const [tag, setTag] = useState<string | null>(null);
  const [res, setRes] = useState<any>(null);
  const [metric, setMetric] = useState("psnr_observable");
  const [strip, setStrip] = useState<string | null>(null);
  const [runOpts, setRunOpts] = useState({ scenes: ["s02_multi_static", "s08_pan", "s12_permanent"], methods: ["masked_median", "nearest", "xray"], T: 48 });
  const done = tasks.filter((t) => t.kind === "benchmark" && t.state === "done").length;
  useEffect(() => { api.get<any>("/api/bench").then((l) => { setList(l); setTag((t) => t ?? (l.synthetic.length ? l.synthetic[l.synthetic.length - 1].tag : null)); }); }, [done]);
  useEffect(() => { setRes(null); if (tag) api.get(`/api/bench/${tag}`).then(setRes).catch(() => setRes(null)); }, [tag]);
  const table = useMemo(() => {
    if (!res) return null;
    const scenes = [...new Set(res.rows.map((r: any) => r.scene))] as string[];
    const methods = Object.keys(res.meta.methods);
    const get = (s: string, m: string) => res.rows.find((r: any) => r.scene === s && r.method === m);
    return { scenes, methods, get };
  }, [res]);
  const M = METRICS[metric];
  const allScenes: string[] = list?.scenes ?? [];
  return (
    <div className="col">
      <TaskBar kinds={["benchmark"]} />
      <div className="panel">
        <div className="ph lime"><span className="k">06</span> Synthetic benchmark · known ground truth</div>
        <div className="pb col">
          <div className="row">
            <label className="field" style={{ flexDirection: "row", alignItems: "center" }}>RUN
              <select value={tag ?? ""} onChange={(e) => setTag(e.target.value)}>{list?.synthetic.map((s: any) => <option key={s.tag} value={s.tag}>{s.tag} · {s.meta.created} · T={s.meta.T} · {s.rows} rows</option>)}</select></label>
            <label className="field" style={{ flexDirection: "row", alignItems: "center" }}>METRIC
              <select value={metric} onChange={(e) => setMetric(e.target.value)}>{Object.entries(METRICS).map(([k, v]) => <option key={k} value={k}>{v.label}</option>)}</select></label>
            {tag && <a className="btn" href={`/api/bench/${tag}/file/results.csv`}>⬇ CSV</a>}
          </div>
          <div className="hint"><b>{M.label}:</b> {M.help} Best per scene in lime; “exact” = bit-identical to ground truth. Pixels that were never visible anywhere are excluded from PSNR, so inventing them is never rewarded.</div>
          {table && (
            <div style={{ overflowX: "auto", maxHeight: "60vh" }}>
              <table className="t">
                <thead><tr><th>scene</th>{table.methods.map((m) => <th key={m} title={JSON.stringify(res.meta.methods[m])}>{m}</th>)}<th>strip</th></tr></thead>
                <tbody>
                  {table.scenes.map((s) => {
                    const vals = table.methods.map((m) => table.get(s, m)?.[metric] as number | null | undefined);
                    const finite = vals.filter((v): v is number => v != null && isFinite(v));
                    const best = finite.length ? (M.better === "hi" ? Math.max(...finite) : Math.min(...finite)) : null;
                    return (
                      <tr key={s}>
                        <td>{s}</td>
                        {vals.map((v, i) => <td key={i} className={v != null && best != null && Math.abs(v - best) < 1e-9 && finite.length > 1 ? "best" : ""}>{v == null || !isFinite(v) ? "—" : M.fmt(v)}</td>)}
                        <td><button className="btn" style={{ padding: "1px 6px" }} onClick={() => setStrip(strip === s ? null : s)}>{strip === s ? "hide" : "view"}</button></td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
          {strip && tag && <div className="col" style={{ gap: 4 }}><div className="small"><b>{strip}</b> · middle frame: input · ground truth · {table?.methods.join(" · ")}</div><img src={`/api/bench/${tag}/file/${strip}.jpg`} alt={strip} style={{ maxWidth: "100%", border: "2px solid var(--ink)" }} /></div>}
        </div>
      </div>
      <Composite list={list} />
      <div className="grid2" style={{ alignItems: "start" }}>
        <div className="panel">
          <div className="ph sky">DAVIS 2017 · segmentation & tracking</div>
          <div className="pb col">
            {!list?.davis?.length && <div className="muted">No DAVIS evaluation stored yet.</div>}
            {list?.davis?.map((d: any) => (
              <div key={d.file} className="col" style={{ gap: 4 }}>
                <div className="row"><b>{d.protocol?.toUpperCase()} prompts</b><span className="chip">{d.model}</span><span className="muted small">{d.sequences} seq · ≤{d.max_frames} frames · {d.created}</span></div>
                <div className="row"><div className="stat"><div className="l">J (IoU)</div><div className="v">{d.J_mean?.toFixed(3)}</div></div><div className="stat"><div className="l">F (boundary)</div><div className="v">{d.F_mean?.toFixed(3)}</div></div><div className="stat"><div className="l">J&amp;F</div><div className="v">{d["J&F"]?.toFixed(3)}</div></div></div>
                <div style={{ overflowX: "auto", maxHeight: 260 }}>
                  <table className="t"><thead><tr><th>sequence</th><th>obj</th><th>frames</th><th>J</th><th>F</th><th>fps/obj</th></tr></thead>
                    <tbody>{d.rows.map((r: any) => <tr key={r.seq}><td>{r.seq}</td><td>{r.objects}</td><td>{r.frames}</td><td className={r.J < 0.5 ? "bad" : ""}>{r.J?.toFixed(3)}</td><td>{r.F?.toFixed(3)}</td><td>{r.fps_per_object}</td></tr>)}</tbody></table>
                </div>
              </div>
            ))}
            <div className="hint">"click" = one positive click on the first frame per object (what a user does in the Studio). "mask" = first-frame ground-truth mask (the standard semi-supervised protocol).</div>
          </div>
        </div>
        <div className="panel">
          <div className="ph lav">Run a quick benchmark</div>
          <div className="pb col">
            <div className="small"><b>Scenes</b></div>
            <div className="row" style={{ gap: 4 }}>{allScenes.map((s) => (
              <button key={s} className={`btn ${runOpts.scenes.includes(s) ? "on" : ""}`} style={{ padding: "2px 6px", fontSize: 11 }} onClick={() => setRunOpts({ ...runOpts, scenes: runOpts.scenes.includes(s) ? runOpts.scenes.filter((x) => x !== s) : [...runOpts.scenes, s] })}>{s}</button>
            ))}</div>
            <div className="small"><b>Methods</b></div>
            <div className="row" style={{ gap: 4 }}>{(list?.methods ?? []).map((m: string) => (
              <button key={m} className={`btn ${runOpts.methods.includes(m) ? "on" : ""}`} style={{ padding: "2px 6px", fontSize: 11 }} onClick={() => setRunOpts({ ...runOpts, methods: runOpts.methods.includes(m) ? runOpts.methods.filter((x) => x !== m) : [...runOpts.methods, m] })}>{m}</button>
            ))}</div>
            <label className="field">Frames per scene<input type="number" min={16} max={120} value={runOpts.T} onChange={(e) => setRunOpts({ ...runOpts, T: +e.target.value })} /></label>
            <button className="btn lav" disabled={!runOpts.scenes.length || !runOpts.methods.length} onClick={() => api.post("/api/bench/run", runOpts)}>RUN BENCHMARK</button>
            <div className="hint">Scenes are generated procedurally at 640×360 with exact ground truth (background, masks, never-visible pixels). Results land in the run list above.</div>
          </div>
        </div>
      </div>
    </div>
  );
}
