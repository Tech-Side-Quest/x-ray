// Frame-accurate playback: frames are individual JPEGs drawn on a canvas, so two players driven by the same
// frame index always show the identical moment (no video-element drift).
import { ReactNode, useEffect, useRef, useState } from "react";
import { fmtTime } from "../api";
import { useApp } from "../App";

export function usePlayback(T: number, fps: number) {
  const { t, setT } = useApp();
  const [playing, setPlaying] = useState(false);
  const [loop, setLoop] = useState(true);
  const tRef = useRef(t);
  tRef.current = t;
  useEffect(() => {
    if (!playing || T < 2) return;
    let raf = 0, last = performance.now(), acc = 0;
    const step = (now: number) => {
      acc += now - last; last = now;
      const dt = 1000 / Math.max(1, fps);
      if (acc >= dt) {
        const n = Math.floor(acc / dt); acc -= n * dt;
        let nt = tRef.current + n;
        if (nt >= T) { if (loop) nt = nt % T; else { nt = T - 1; setPlaying(false); } }
        setT(nt);
      }
      raf = requestAnimationFrame(step);
    };
    raf = requestAnimationFrame(step);
    return () => cancelAnimationFrame(raf);
  }, [playing, T, fps, loop, setT]);
  return { t, setT, playing, setPlaying, loop, setLoop };
}

export function Transport({ T, fps, extra }: { T: number; fps: number; extra?: ReactNode }) {
  const { job } = useApp();
  const p = usePlayback(T, fps);
  const pr = useRef(p);
  pr.current = p;
  useEffect(() => {
    // one stable listener; reads the latest state through a ref so rapid key repeats never act on a stale frame
    // frame steps are buffered and applied once per animation frame, so key-repeat bursts cannot flood React with updates
    let pending = 0, raf = 0;
    const flush = () => { raf = 0; const d = pending; pending = 0; if (d) pr.current.setT((tt) => Math.max(0, Math.min(T - 1, tt + d))); };
    const k = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement)?.tagName === "INPUT" || (e.target as HTMLElement)?.tagName === "SELECT") return;
      const c = pr.current;
      if (e.key === " ") { e.preventDefault(); c.setPlaying(!c.playing); }
      if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
        e.preventDefault();
        pending += (e.key === "ArrowRight" ? 1 : -1) * (e.shiftKey ? 10 : 1);
        if (!raf) raf = requestAnimationFrame(flush);
      }
    };
    window.addEventListener("keydown", k);
    return () => { window.removeEventListener("keydown", k); if (raf) cancelAnimationFrame(raf); };
  }, [T]);
  const ts = job?.timestamps?.[p.t];
  return (
    <div className="transport">
      <button onClick={() => p.setT(0)} aria-label="First frame">|◀</button>
      <button onClick={() => p.setT(Math.max(0, p.t - 1))} aria-label="Previous frame">◀</button>
      <button className={p.playing ? "on" : ""} onClick={() => p.setPlaying(!p.playing)} aria-label="Play or pause">{p.playing ? "❚❚ PAUSE" : "▶ PLAY"}</button>
      <button onClick={() => p.setT(Math.min(T - 1, p.t + 1))} aria-label="Next frame">▶</button>
      <button onClick={() => p.setT(T - 1)} aria-label="Last frame">▶|</button>
      <button className={p.loop ? "on" : ""} onClick={() => p.setLoop(!p.loop)}>LOOP</button>
      <span className="tc">FRAME {String(p.t).padStart(4, "0")} / {T - 1} · {fmtTime(ts)}</span>
      <span style={{ flex: 1 }} />
      {extra}
    </div>
  );
}

export function Timeline({ T, markers = [], coverage }: { T: number; markers?: { t: number; color: string }[]; coverage?: (number | null)[] }) {
  const { t, setT } = useApp();
  const ref = useRef<HTMLDivElement>(null);
  const seek = (e: React.PointerEvent) => {
    const r = ref.current!.getBoundingClientRect();
    setT(Math.max(0, Math.min(T - 1, Math.round(((e.clientX - r.left) / r.width) * (T - 1)))));
  };
  return (
    <div className="timeline" ref={ref} role="slider" aria-label="Timeline" aria-valuemin={0} aria-valuemax={T - 1} aria-valuenow={t}
      onPointerDown={(e) => { (e.target as HTMLElement).setPointerCapture(e.pointerId); seek(e); }} onPointerMove={(e) => e.buttons && seek(e)}>
      {coverage && coverage.map((c, i) => c == null ? null : (
        <div key={i} className="cov" style={{ left: `${(100 * i) / Math.max(1, T - 1)}%`, height: `${Math.max(2, 24 * (1 - c))}px`, background: c > 0.98 ? "var(--lime)" : c > 0.8 ? "var(--amber)" : "var(--red)", opacity: 0.85 }} />
      ))}
      {markers.map((m, i) => <div key={i} className="mk" style={{ left: `${(100 * m.t) / Math.max(1, T - 1)}%`, background: m.color }} />)}
      <div className="ph2" style={{ left: `calc(${(100 * t) / Math.max(1, T - 1)}% - 1px)` }} />
    </div>
  );
}

/** Draw an image (by URL) onto a canvas; returns canvas ref and natural size. Caches decoded images. */
const cache = new Map<string, HTMLImageElement>();
export function loadImg(url: string): Promise<HTMLImageElement> {
  const c = cache.get(url);
  if (c && c.complete && c.naturalWidth) return Promise.resolve(c);
  return new Promise((res, rej) => {
    const im = new Image();
    im.onload = () => { cache.set(url, im); if (cache.size > 900) cache.delete(cache.keys().next().value!); res(im); };
    im.onerror = rej;
    im.src = url;
  });
}
export function prefetch(urls: string[]) { urls.forEach((u) => { if (!cache.has(u)) loadImg(u).catch(() => {}); }); }
