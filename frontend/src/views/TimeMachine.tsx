import { useEffect, useState } from "react";
import { api, fmtTime, frameUrl } from "../api";
import { useApp } from "../App";
import { Timeline, Transport } from "./Player";
import { Bars, NeedRun, NoJob, useSummary } from "./common";

type TM = { t: number; hole_px: number; info: any; engine?: string; mosaic?: string; unresolved_px?: number; other_sources_px?: number; n_distinct_sources?: number;
  sources: { frame: number; layer: number; dt: number; time: number | null; visible_px: number; provided_px: number; visible_pct: number; cumulative_pct: number; colour?: string; align?: string; geo_px?: number; images: Record<string, string> }[] };

export function TimeMachine() {
  const { job, run, t, setT } = useApp();
  const summary = useSummary();
  const [tm, setTm] = useState<TM | null>(null);
  const [k, setK] = useState(0);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [auto, setAuto] = useState(false);
  const [fi, setFi] = useState<any>(null);
  const [plate, setPlate] = useState<any>(null);
  const [plateBusy, setPlateBusy] = useState(false);
  useEffect(() => { setTm(null); setK(0); setAuto(false); }, [t, run]);
  useEffect(() => { setPlate(null); }, [run]);
  useEffect(() => { if (job && run) api.get(`/api/jobs/${job.id}/runs/${run}/frameinfo/${t}`).then(setFi).catch(() => setFi(null)); }, [job, run, t]);
  useEffect(() => {
    if (!auto || !tm) return;
    const i = setInterval(() => setK((x) => (x + 1 < tm.sources.length ? x + 1 : (setAuto(false), x))), 900);
    return () => clearInterval(i);
  }, [auto, tm]);
  if (!job) return <NoJob what="the Time Machine" />;
  if (!run) return <NeedRun />;
  const trace = async () => {
    setBusy(true); setErr(null);
    try { const r = await api.post<TM>(`/api/jobs/${job.id}/runs/${run}/timemachine/${t}`); setTm(r); setK(0); } catch (e: any) { setErr(e.message); }
    setBusy(false);
  };
  const loadPlate = async () => {
    setPlateBusy(true); setErr(null);
    try { setPlate(await api.post(`/api/jobs/${job.id}/runs/${run}/plate/${t}`)); } catch (e: any) { setErr(e.message); }
    setPlateBusy(false);
  };
  const img = (n: string) => `/api/jobs/${job.id}/runs/${run}/tm/${t}/${n}?v=${tm?.sources.length}-${t}`;
  const S = tm?.sources[k];
  const ts = job.timestamps;
  const holeFrames = summary?.per_frame?.map((f: any) => f.hole_px) ?? [];
  return (
    <div className="col">
      <div className="panel">
        <div className="ph lime"><span className="k">03</span> Borrowing from time · frame {t} · {fmtTime(ts[t])}</div>
        <div className="pb col">
          <div className="hint">Pick a frame with a selection (tall bars = more pixels to recover), then trace it. {summary?.engine === "memory"
            ? "The trace is read from the provenance stored with this run: for every recovered pixel, which other moment of the video supplied it and where. Nothing here is a pre-made animation."
            : "The engine re-runs that frame with tracing on and records which other moments of the video actually supplied each hidden pixel: nothing here is a pre-made animation."}</div>
          <Bars values={holeFrames} h={46} pick={t} onPick={setT} color="var(--sky)" />
          <div className="row">
            <button className="btn lime" disabled={busy || !summary || !(summary.per_frame?.[t]?.hole_px > 0)} onClick={trace}>{busy ? "TRACING…" : `TRACE FRAME ${t}`}</button>
            {summary && !(summary.per_frame?.[t]?.hole_px > 0) && <span className="muted">Nothing is removed on this frame. Pick a frame with a bar.</span>}
            {tm && <><button className="btn" onClick={() => { setK(0); setAuto(true); }}>▶ REPLAY</button>
              <button className="btn" disabled={k <= 0} onClick={() => setK(k - 1)}>◀ prev source</button>
              <button className="btn" disabled={k >= tm.sources.length - 1} onClick={() => setK(k + 1)}>next source ▶</button></>}
            <button className="btn sky" disabled={plateBusy} title="The shot's background memory in reference coordinates: median of every valid observation" onClick={loadPlate}>{plateBusy ? "BUILDING PLATE…" : "❄ FROZEN BACKGROUND PLATE"}</button>
          </div>
          {err && <div className="err">{err}</div>}
        </div>
      </div>
      {!tm && (
        <div className="viewer">
          <div className="stage"><img src={frameUrl(job.id, t, job.has_masks ? "mask" : "orig")} alt="frame" style={{ maxWidth: "100%", maxHeight: "60vh" }} /></div>
          <Transport T={job.frames} fps={job.fps} />
          <Timeline T={job.frames} />
        </div>
      )}
      {plate && (
        <div className="panel dark">
          <div className="ph" style={{ fontSize: 12 }}>FROZEN BACKGROUND PLATE · shot {plate.shot[0]}–{plate.shot[1] - 1} · {plate.samples} sampled frames · {plate.observed_pct}% of the canvas observed</div>
          <div className="card-img" style={{ maxHeight: "60vh", display: "flex", justifyContent: "center" }}><img src={`/api/jobs/${job.id}/runs/${run}/tm/${t}/${plate.image}`} alt="background plate" style={{ maxHeight: "60vh", width: "auto" }} /></div>
          <div className="pb small" style={{ color: "#ddd" }}>Every person and moving object is excluded; what is left is the median of what the camera saw of the static scene. <span style={{ color: "#ff6b6b" }}>Red</span> = never observed in the sampled frames. HYBRID completes only those pixels, once, and reprojects the plate into every frame.</div>
        </div>
      )}
      {tm && !tm.sources.length && <div className="err">No source contributed on this frame ({tm.info?.alignment_failed ?? 0} failed alignment, {tm.info?.rejected ?? 0} rejected). The hidden region stays unresolved.</div>}
      {tm && S && (
        <>
          <div className="grid3">
            <Card title={`TARGET · frame ${t}`} sub="the region to recover (red)"><img src={img("mask.jpg")} alt="target" /></Card>
            <Card title={`SOURCE · frame ${S.frame}${S.layer ? ` · plane ${S.layer}` : ""}`} sub={`${S.dt > 0 ? "+" : ""}${S.dt} frames · ${fmtTime(S.time)}`}><img src={img(S.images.source)} alt="source" /></Card>
            <Card title={tm.engine === "memory" ? "WHAT IT SUPPLIED" : "WHAT IT CAN SEE"} sub={tm.engine === "memory" ? "pixels where this moment was the dominant observation, outlined in its colour (the source frame marks the same pixels at their source position)" : "lime: hidden area visible in this source · sky: area it supplied after voting"}><img src={img(S.images.visible)} alt="visible" /></Card>
          </div>
          <div className="grid2" style={{ gridTemplateColumns: "2fr 1fr" }}>
            {tm.mosaic ? (
              <div className="grid2" style={{ gap: 10 }}>
                <Card title={`RECONSTRUCTION AFTER ${k + 1} SOURCE${k ? "S" : ""}`} sub={`${S.cumulative_pct}% of the hidden region recovered so far`} dark><img src={img(S.images.progress)} alt="progress" /></Card>
                <Card title={`WHICH MOMENT SUPPLIED EACH PIXEL · ${tm.n_distinct_sources} frames`} sub="one colour per source frame (table) · grey: further minor sources · checkerboard: unresolved" dark><img src={img(tm.mosaic)} alt="source mosaic" /></Card>
              </div>
            ) : <Card title={`RECONSTRUCTION AFTER ${k + 1} SOURCE${k ? "S" : ""}`} sub={`${S.cumulative_pct}% of the hidden region recovered so far`} dark><img src={img(S.images.progress)} alt="progress" /></Card>}
            <div className="panel">
              <div className="ph sky">Contribution of each moment</div>
              <div className="pb col">
                <table className="t">
                  <thead><tr><th>source</th><th>Δt</th><th>sees</th><th>supplied</th><th>cum.</th></tr></thead>
                  <tbody>
                    {tm.sources.map((s, i) => (
                      <tr key={i} onClick={() => setK(i)} style={{ cursor: "pointer", background: i === k ? "var(--lime)" : i > k ? "#f3f3f3" : undefined }}>
                        <td>{s.colour && <i className="dot" style={{ background: s.colour, border: "1px solid #111" }} />} f{s.frame}{s.layer ? `·p${s.layer}` : ""}{s.align ? <span className="muted"> · {s.align}</span> : null}{(s as any).clean_plate && <span className="chip" style={{ background: "#00fff0", color: "#111", fontSize: 10, marginLeft: 4 }} title={`clean plate level ${(s as any).clean_plate.level}, surroundings error ${(s as any).clean_plate.err}, settled ${(s as any).clean_plate.stable_run} frames${(s as any).clean_plate.post_contact ? ", seen after the person had touched the area" : ""}`}>CLEAN PLATE · err {(s as any).clean_plate.err}</span>}</td><td>{s.dt > 0 ? "+" : ""}{s.dt}</td><td>{s.visible_pct}%</td>
                        <td>{((100 * s.provided_px) / Math.max(1, tm.hole_px)).toFixed(1)}%</td><td>{s.cumulative_pct}%</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
                {summary?.engine === "cleanplate" && <div className="hint"><b>CLEAN PLATE</b>: each region is copied whole from ONE clean, settled moment whose surroundings matched this frame (err = how different those surroundings looked, in grey levels). A clean plate is a genuine observation from that other moment, not proof of how the area looked at this frame. Small sources are the temporal fallback for spots with no clean view.</div>}
                {tm.engine === "memory" && summary?.engine !== "cleanplate" && <div className="hint">Temporal memory: each pixel blends up to {summary?.config?.pool ?? 10} agreeing observations; the table shows the <b>dominant</b> source per pixel ("supplied") and pixels where it was dominant or second ("sees"). Fused pixels never come from one frame alone.</div>}
                <div className="hint">"sees" = share of the hidden region visible in that frame after alignment. "supplied" = share of the final pixels where it was the dominant vote. Several sources can see the same pixel; they vote.</div>
              </div>
            </div>
          </div>
        </>
      )}
      {fi && fi.plates && (
        <div className="panel">
          <div className="ph">Engine log for frame {t} · CLEAN PLATE (stored with the run)</div>
          <div className="pb col">
            <div className="kv">
              <span className="k">affected pixels</span><span className="v">{fi.affected_px}</span>
              {fi.layers && <><span className="k">layers</span><span className="v">{Object.entries(fi.layers).filter(([, v]) => (v as number) > 0).map(([k, v]) => `${k}: ${v}`).join(" · ") || "—"}</span></>}
              <span className="k">clean moments used</span><span className="v">{fi.plates.length}</span>
              <span className="k">gap-filled (LOW)</span><span className="v">{fi.gap_fill_px ?? 0} px</span>
            </div>
            {fi.plates.length > 0 && (
              <div style={{ overflowX: "auto" }}>
                <table className="t">
                  <thead><tr><th>frame</th><th>Δt</th><th>level</th><th>cells</th><th>state error</th><th>cover</th><th>gain (BGR)</th><th>pixels</th><th>transform</th></tr></thead>
                  <tbody>{fi.plates.map((s: any, i: number) => (
                    <tr key={i}><td>{s.s}</td><td>{s.dt}</td><td>{s.level}</td><td>{s.cells}</td><td>{s.err}</td><td>{s.cover}</td>
                      <td>{(s.applied_gain || s.gain || []).map((g: number) => g.toFixed(2)).join(" ") || "—"}</td><td>{s.px ?? "—"}</td><td>{s.direct ? "same position" : "reprojected"}</td></tr>))}</tbody>
                </table>
              </div>
            )}
            <div className="muted small">Each row is one real moment of the video whose (empty, settled) view of the area was copied in. State error = how different that moment's surroundings were from this frame's (lower is better).</div>
          </div>
        </div>
      )}
      {fi && !fi.plates && (
        <div className="panel">
          <div className="ph">Engine log for frame {t} (stored with the run)</div>
          <div className="pb col">
            <div className="kv">
              <span className="k">pixels to recover</span><span className="v">{fi.hole_px}</span>
              <span className="k">retrieval plan</span><span className="v">{fi.retrieval?.planned?.join(", ") || "—"}</span>
              <span className="k">tried / used</span><span className="v">{fi.tried ?? fi.examined} / {fi.used} · {fi.alignment_failed ?? fi.no_geometry ?? 0} alignment failures · {fi.rejected} rejected</span>
              {fi.memory && <><span className="k">memory states</span><span className="v">{Object.entries(fi.memory).map(([k, v]) => `${k.replace(/_/g, " ")} ${v}`).join(" · ")}</span></>}
              <span className="k">time</span><span className="v">{fi.recon_ms} ms</span>
            </div>
            {fi.regions && <div className="muted small">{fi.regions.length} separate hole regions, each solved with its own alignment and geometric check: {fi.regions.map((r: any, k: number) => `#${k + 1} ${r.hole_px} px (${r.used} used, ${r.rejected} rejected)`).join(" · ")}</div>}
            {fi.sources?.length > 0 && (
              <div style={{ overflowX: "auto" }}>
                <table className="t">
                  {fi.method === "memory" ? <>
                  <thead><tr>{fi.regions && <th>region</th>}<th>frame</th><th>Δt</th><th>status</th><th>alignment</th><th>geometry residual px</th><th>ring err</th><th>gain (BGR)</th><th>pixels</th></tr></thead>
                  <tbody>{fi.sources.map((s: any, i: number) => (
                    <tr key={i}>{fi.regions && <td>{(s.region ?? 0) + 1}</td>}<td>{s.s}</td><td>{s.dt}</td><td className={s.status === "used" ? "best" : "bad"}>{s.status}</td><td>{s.align ?? "—"}</td><td>{s.geo_px ?? "—"}</td><td>{s.ring_err ?? "—"}</td>
                      <td>{s.gain ? s.gain.map((g: number) => g.toFixed(2)).join(" ") : "—"}</td><td>{s.px ?? "—"}</td></tr>
                  ))}</tbody></> : <>
                  <thead><tr><th>frame</th><th>Δt</th><th>status</th><th>transform</th><th>plane</th><th>inliers</th><th>rms px</th><th>ring err</th><th>local flow</th><th>gain (BGR)</th><th>align score</th><th>sharpness</th></tr></thead>
                  <tbody>{fi.sources.map((s: any, i: number) => (
                    <tr key={i}><td>{s.s}</td><td>{s.dt}</td><td className={s.status === "used" ? "best" : "bad"}>{s.status}</td><td>{s.method ?? "—"}</td><td>{s.layer ?? 0}/{s.layers ?? 1}</td>
                      <td>{s.inliers ?? "—"}</td><td>{s.rms ?? "—"}</td><td>{s.ring_err ?? "—"}</td><td>{s.refined ? "yes" : "no"}</td>
                      <td>{s.gain ? s.gain.map((g: number) => g.toFixed(2)).join(" ") : "—"}</td><td>{s.s_align ?? "—"}</td><td>{s.w_sharp ?? "—"}</td></tr>
                  ))}</tbody></>}
                </table>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}

function Card({ title, sub, children, dark }: { title: string; sub?: string; children: React.ReactNode; dark?: boolean }) {
  return (
    <div className={`panel ${dark ? "dark" : ""}`}>
      <div className="ph" style={{ fontSize: 12 }}>{title}</div>
      <div className="card-img">{children}</div>
      {sub && <div className="pb small" style={{ paddingTop: 6, paddingBottom: 8 }}>{sub}</div>}
    </div>
  );
}
