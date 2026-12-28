import { useEffect, useState } from "react";
import { api } from "../api";
import { TaskBar, useApp } from "../App";
import { Transport } from "./Player";
import { Bars, Lines, NoJob } from "./common";

function useInfoImage(url: string | null) {
  const [st, setSt] = useState<{ src: string; info: any } | null>(null);
  const [err, setErr] = useState<string | null>(null);
  useEffect(() => {
    if (!url) return;
    let alive = true, obj = "";
    setErr(null);
    fetch(url).then(async (r) => {
      if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
      const info = JSON.parse(r.headers.get("X-Info") || "{}");
      obj = URL.createObjectURL(await r.blob());
      if (alive) setSt({ src: obj, info });
    }).catch((e) => alive && setErr(e.message));
    return () => { alive = false; if (obj) setTimeout(() => URL.revokeObjectURL(obj), 2000); };
  }, [url]);
  return { st, err };
}

export function GeometryLab() {
  const { job, t, setT, refresh } = useApp();
  const [g, setG] = useState<any>(null);
  const [err, setErr] = useState<string | null>(null);
  const [k, setK] = useState(10);
  const [view, setView] = useState<"matches" | "flow" | "residual">("matches");
  const [mosaic, setMosaic] = useState<any>(null);
  const [mbusy, setMbusy] = useState(false);
  const [mv, setMv] = useState(0);
  useEffect(() => {
    setG(null); setErr(null); setMosaic(null);
    if (job?.has_geometry) api.get(`/api/jobs/${job.id}/geometry`).then(setG).catch((e) => setErr(e.message));
  }, [job?.id, job?.has_geometry]); // eslint-disable-line react-hooks/exhaustive-deps
  const imgUrl = job?.has_geometry ? `/api/jobs/${job.id}/geometry/${view}/${t}?k=${view === "flow" ? Math.min(k, 30) : k}` : null;
  const { st, err: ierr } = useInfoImage(imgUrl);
  if (!job) return <NoJob what="the Geometry Lab" />;
  if (!job.has_geometry) return (
    <div className="col">
      <TaskBar kinds={["analyze"]} />
      <div className="panel" style={{ maxWidth: 620 }}>
        <div className="ph sky">Camera motion not analysed yet</div>
        <div className="pb col">
          <div className="hint">Analysis estimates how the camera moved between frames using SIFT features on the background only (selected objects are excluded), then classifies each shot.</div>
          <button className="btn sky" onClick={async () => { await api.post(`/api/jobs/${job.id}/analyze`).catch((e) => setErr(e.message)); }}>ANALYSE CAMERA MOTION</button>
          <button className="btn" onClick={refresh}>refresh</button>
          {err && <div className="err">{err}</div>}
        </div>
      </div>
    </div>
  );
  if (!g) return <div className="muted">{err ?? "loading geometry…"}</div>;
  const tr = g.trajectory as { t: number; x: number; y: number; rot: number; scale: number }[];
  const pairs = g.pairs as { t: number; ok: boolean; inliers: number; rms: number; step_px: number; reason: string }[];
  const okRate = pairs.length ? pairs.filter((p) => p.ok).length / pairs.length : 1;
  return (
    <div className="col">
      <div className="grid2" style={{ gridTemplateColumns: "1fr 1fr", alignItems: "start" }}>
        <div className="panel">
          <div className="ph lime"><span className="k">D</span> Shot classification</div>
          <div className="pb col">
            {g.classification.map((c: any) => (
              <div key={c.shot} className="col" style={{ gap: 6, borderBottom: "2px dashed #ccc", paddingBottom: 8 }}>
                <div className="row"><b>Shot {c.shot + 1}</b><span className="muted small">frames {c.start}–{c.end - 1}</span>{c.labels.map((l: string) => <span key={l} className="chip" style={{ background: l.includes("unreliable") || l.includes("insufficient") ? "var(--red)" : l.includes("parallax") || l.includes("dynamic") ? "var(--amber)" : "var(--lime)" }}>{l.toUpperCase()}</span>)}</div>
                <div className="kv">
                  <span className="k">max corner displacement</span><span className="v">{c.max_corner_displacement_px} px</span>
                  <span className="k">mean step</span><span className="v">{c.mean_step_px} px / frame</span>
                  <span className="k">rotation range</span><span className="v">{c.rotation_range_deg}°</span>
                  <span className="k">residual after homography</span><span className="v">{c.residual_flow_px} px (parallax / non-planar)</span>
                  <span className="k">moving background</span><span className="v">{(100 * c.dynamic_fraction).toFixed(1)}%</span>
                  <span className="k">excluded (selected)</span><span className="v">{(100 * c.excluded_fraction).toFixed(1)}%</span>
                  <span className="k">registration success</span><span className="v">{(100 * c.registration_success).toFixed(1)}%</span>
                </div>
              </div>
            ))}
            <div className="kv">
              <span className="k">features</span><span className="v">{g.features.detector} · {g.features.n_features} · ratio {g.features.ratio} · {g.features.ransac}</span>
              <span className="k">acceptance</span><span className="v">≥{g.features.min_inliers} inliers, rms ≤{g.features.max_rms_px} px</span>
              <span className="k">analysis time</span><span className="v">{g.seconds} s</span>
              <span className="k">shots / cuts</span><span className="v">{g.shots.length} shot{g.shots.length > 1 ? "s" : ""}{g.static_shots?.length ? ` · ${g.static_shots.length} static` : ""}</span>
            </div>
          </div>
        </div>
        <div className="panel">
          <div className="ph sky">Camera trajectory (relative to shot reference frame)</div>
          <div className="pb col">
            <Lines h={130} pick={t} onPick={setT} series={[
              { name: "x shift px", color: "#111", values: tr.map((p) => p.x) },
              { name: "y shift px", color: "#3a7bd5", values: tr.map((p) => p.y) },
            ]} />
            <Lines h={80} pick={t} onPick={setT} series={[{ name: "rotation °", color: "#8a5cf6", values: tr.map((p) => p.rot) }, { name: "scale−1 ×100", color: "#e07b00", values: tr.map((p) => (p.scale - 1) * 100) }]} />
            <div className="small"><b>Pairwise registration</b> (inliers to next frame; red = rejected) · {(100 * okRate).toFixed(1)}% accepted</div>
            <Bars h={50} pick={t} onPick={setT} values={pairs.map((p) => p.inliers)} colors={pairs.map((p) => (p.ok ? "#111" : "#ff3b3b"))} labels={pairs.map((p) => `t${p.t} ${p.ok ? "ok" : p.reason} rms ${p.rms}`)} />
            {g.shots.length > 1 || g.cut_scores?.some((c: number) => c > 0.3) ? <>
              <div className="small"><b>Cut detector score</b> (colour histogram change)</div>
              <Bars h={36} pick={t} onPick={setT} values={g.cut_scores} color="var(--lav)" />
            </> : null}
          </div>
        </div>
      </div>
      <div className="panel">
        <div className="ph lav"><span className="k">F</span> Alignment at frame {t}</div>
        <div className="pb col">
          <div className="row">
            <div className="seg">
              <button className={view === "matches" ? "on" : ""} onClick={() => setView("matches")}>FEATURE MATCHES</button>
              <button className={view === "flow" ? "on" : ""} onClick={() => setView("flow")}>RESIDUAL MOTION</button>
              <button className={view === "residual" ? "on" : ""} onClick={() => setView("residual")}>CHAIN vs PAIRWISE</button>
            </div>
            <label className="row small">to frame t + <input type="number" min={1} max={60} value={k} onChange={(e) => setK(Math.max(1, +e.target.value))} style={{ width: 60 }} /></label>
            {st?.info && view === "matches" && <span className="chip" style={{ background: st.info.ok ? "var(--lime)" : "var(--red)" }}>{st.info.ok ? "ALIGNED" : `REJECTED · ${st.info.reason}`} · {st.info.inliers}/{st.info.matches} inliers · rms {st.info.rms ?? "—"} px</span>}
            {st?.info && view === "residual" && <span className="chip">chain median {st.info.chain?.p50 ?? "—"} px · pairwise median {st.info.direct?.p50 ?? "—"} px · {st.info.rigid ?? 0} rigid / {st.info.non_rigid ?? 0} non-rigid matches</span>}
            {st?.info && view === "flow" && <span className="chip">{st.info.aligned ? `aligned (${st.info.method})` : "not aligned"} · median residual {st.info.median_residual_px} px</span>}
          </div>
          <div className="viewer">
            <div className="stage">{ierr ? <div className="err">{ierr}</div> : st ? <img src={st.src} alt={view} style={{ maxWidth: "100%", maxHeight: "62vh" }} /> : <span className="muted">loading…</span>}</div>
            <Transport T={job.frames} fps={job.fps} />
          </div>
          <div className="hint">{view === "residual" ? "Each dot is a background feature that obeys one rigid scene (epipolar geometry), drawn where it really is in frame t; its line points to where the transform puts it (3× longer than the error). Lime < 2 px, amber 2–6 px, red > 6 px. Blue crosses are correspondences that break the rigid-scene constraint (people, cars). Left: the composed frame-to-frame chain accumulates drift over long gaps. Right: one direct homography fits the dominant depth; things at other depths (near walls when walking forward) stay red: that is parallax. X-RAY checks this residual near each hole and rejects sources that do not fit." : view === "matches" ? "Lines join SIFT features matched between the two frames on the background (selected objects are masked out). Lime = inliers of the accepted homography, red = outliers." : "Colour = motion still left after aligning the two frames with one homography. Dark = explained by the camera model. Bright areas are moving objects or parallax (things at a different depth): where X-RAY switches to multiple planes or rejects sources."}</div>
        </div>
      </div>
      <div className="panel">
        <div className="ph">Background mosaic (all frames warped into the reference view, selected objects removed)</div>
        <div className="pb col">
          <div className="row">
            <button className="btn" disabled={mbusy} onClick={async () => { setMbusy(true); try { setMosaic(await api.post(`/api/jobs/${job.id}/geometry/mosaic`)); setMv((v) => v + 1); } catch (e: any) { setErr(e.message); } setMbusy(false); }}>{mbusy ? "BUILDING…" : "BUILD MOSAIC"}</button>
            {mosaic && <span className="muted small">{mosaic.frames_used} frames · {mosaic.size?.join("×")} · {(100 * mosaic.coverage).toFixed(1)}% of canvas covered · shot {mosaic.shot?.join("–")}</span>}
          </div>
          {mosaic && mosaic.frames_used > 0 && <img src={`/api/jobs/${job.id}/geometry/mosaic.jpg?v=${mv}`} alt="mosaic" style={{ maxWidth: "100%", border: "2px solid var(--ink)" }} />}
          {err && <div className="err">{err}</div>}
        </div>
      </div>
    </div>
  );
}
