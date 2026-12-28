// Thin typed client for the local X-RAY server. Everything here talks to 127.0.0.1 only.
import { useEffect, useRef, useState } from "react";

export type Prompt = { frame: number; points: number[][]; labels: number[]; box: number[] | null; brush?: boolean };
export type Obj = { id: number; role: "remove" | "protect"; label: string; prompts: Prompt[] };
export type RunInfo = { id: string; label: string; created: string; config: any; coverage: any; complete: boolean; seconds: number; engine?: string; mode?: string | null; base_run?: string | null };
export type JobInfo = {
  id: string; name: string; created: string; state: string; frames: number; fps: number; timestamps: number[];
  source: any; processing: any; runs: RunInfo[]; exports: string[]; has_masks: boolean; has_geometry: boolean;
  objects: Obj[]; auto_people: boolean; tracked: number[];
};
export type Task = { id: string; kind: string; job: string | null; state: string; stage: string; done: number; total: number; error: string | null; result: any; elapsed: number };

async function j<T>(r: Response): Promise<T> {
  if (!r.ok) {
    let msg = `${r.status} ${r.statusText}`;
    try { const b = await r.json(); msg = b.detail || msg; } catch { /* not json */ }
    throw new Error(msg);
  }
  return r.json();
}
export const api = {
  get: <T,>(u: string) => fetch(u).then((r) => j<T>(r)),
  post: <T,>(u: string, body?: any) => fetch(u, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body ?? {}) }).then((r) => j<T>(r)),
  del: <T,>(u: string) => fetch(u, { method: "DELETE" }).then((r) => j<T>(r)),
  upload: (file: File, opts: Record<string, string | number>, onProgress: (p: number) => void) =>
    new Promise<any>((resolve, reject) => {
      const fd = new FormData();
      fd.append("file", file);
      Object.entries(opts).forEach(([k, v]) => fd.append(k, String(v)));
      const x = new XMLHttpRequest();
      x.open("POST", "/api/jobs");
      x.upload.onprogress = (e) => e.lengthComputable && onProgress(e.loaded / e.total);
      x.onload = () => { try { const b = JSON.parse(x.responseText); x.status < 300 ? resolve(b) : reject(new Error(b.detail || x.statusText)); } catch { reject(new Error(x.statusText)); } };
      x.onerror = () => reject(new Error("upload failed"));
      x.send(fd);
    }),
};

export const frameUrl = (jid: string, t: number, kind = "orig", run?: string | null, w?: number) =>
  `/api/jobs/${jid}/frame/${t}?kind=${kind}${run ? `&run=${run}` : ""}${w ? `&w=${w}` : ""}`;

export function useTasks(job?: string | null) {
  const [tasks, setTasks] = useState<Task[]>([]);
  useEffect(() => {
    const es = new EventSource(`/api/events${job ? `?job=${job}` : ""}`);
    es.onmessage = (e) => setTasks(JSON.parse(e.data));
    return () => es.close();
  }, [job]);
  return tasks;
}

/** Resolve when a task finishes (polling; SSE drives the visible progress). */
export async function waitTask(id: string, onTick?: (t: Task) => void): Promise<Task> {
  for (;;) {
    const t = await api.get<Task>(`/api/tasks/${id}`);
    onTick?.(t);
    if (["done", "error", "cancelled"].includes(t.state)) return t;
    await new Promise((r) => setTimeout(r, 500));
  }
}

/** Preload a frame sequence into HTMLImageElements; returns images and how many are loaded. */
export function useFrames(urls: string[]) {
  const [loaded, setLoaded] = useState(0);
  const imgs = useRef<HTMLImageElement[]>([]);
  const key = urls.length ? urls[0] + urls.length : "";
  useEffect(() => {
    let alive = true;
    setLoaded(0);
    imgs.current = urls.map(() => new Image());
    let n = 0;
    const order = urls.map((_, i) => i);
    let next = 0;
    const pump = () => {
      if (!alive || next >= order.length) return;
      const i = order[next++];
      const im = imgs.current[i];
      im.onload = im.onerror = () => { if (!alive) return; n++; setLoaded(n); pump(); };
      im.src = urls[i];
    };
    for (let k = 0; k < 6; k++) pump();
    return () => { alive = false; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key]);
  return { imgs: imgs.current, loaded };
}

export const fmtTime = (s: number | null | undefined) => {
  if (s == null || !isFinite(s)) return "--:--.---";
  const m = Math.floor(s / 60);
  return `${String(m).padStart(2, "0")}:${(s - m * 60).toFixed(3).padStart(6, "0")}`;
};
export const pct = (v: number | null | undefined, d = 1) => (v == null ? "—" : `${(v * 100).toFixed(d)}%`);
