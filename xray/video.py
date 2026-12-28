"""Video ingestion (ffprobe/ffmpeg), frame cache, and MP4 export.

Decoding is a single ffmpeg pass: rotation applied (pixels upright), scaled to the processing resolution, optional
trim and temporal stride; per-frame presentation timestamps are recovered from ffmpeg's showinfo output so
variable-frame-rate inputs keep their real timing. Intermediate frames are cached as high-quality JPEG files.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

FFMPEG = shutil.which("ffmpeg") or "ffmpeg"
FFPROBE = shutil.which("ffprobe") or "ffprobe"
ALLOWED_EXT = {".mp4", ".mov", ".m4v", ".webm", ".mkv"}


class IngestError(Exception):
    pass


def _frac(x):
    try:
        f = Fraction(x)
        return float(f) if f.denominator else 0.0
    except Exception:
        return 0.0


def probe(path: Path) -> dict:
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        raise IngestError("file is empty or missing")
    r = subprocess.run([FFPROBE, "-v", "error", "-print_format", "json", "-show_streams", "-show_format", str(path)],
                       capture_output=True, text=True, timeout=60)
    if r.returncode != 0:
        last = (r.stderr.strip().splitlines() or ["ffprobe failed"])[-1]
        last = last.replace(str(path), path.name).replace(str(path.resolve()), path.name)
        raise IngestError("not a readable video file (" + last.split(": ", 1)[-1][:160] + ")")
    info = json.loads(r.stdout or "{}")
    vids = [s for s in info.get("streams", []) if s.get("codec_type") == "video" and not s.get("disposition", {}).get("attached_pic")]
    if not vids:
        raise IngestError("no video stream found")
    v = vids[0]
    rot = 0
    for sd in v.get("side_data_list", []) or []:
        if "rotation" in sd:
            rot = int(round(float(sd["rotation"])))
    if "rotate" in (v.get("tags") or {}):
        rot = int(v["tags"]["rotate"])
    w, h = int(v.get("width", 0)), int(v.get("height", 0))
    if w <= 0 or h <= 0:
        raise IngestError("video stream has no frame size")
    dw, dh = (h, w) if abs(rot) % 180 == 90 else (w, h)
    r_fps, a_fps = _frac(v.get("r_frame_rate", "0/1")), _frac(v.get("avg_frame_rate", "0/1"))
    dur = float(v.get("duration") or info.get("format", {}).get("duration") or 0)
    auds = [s for s in info.get("streams", []) if s.get("codec_type") == "audio"]
    return {
        "width": w, "height": h, "display_width": dw, "display_height": dh, "rotation": rot,
        "fps": a_fps or r_fps, "r_frame_rate": v.get("r_frame_rate"), "avg_frame_rate": v.get("avg_frame_rate"),
        "vfr_suspected": bool(r_fps and a_fps and abs(r_fps - a_fps) / max(r_fps, 1e-6) > 0.01),
        "duration": dur, "nb_frames": int(v["nb_frames"]) if str(v.get("nb_frames", "")).isdigit() else None,
        "codec": v.get("codec_name"), "pix_fmt": v.get("pix_fmt"), "profile": v.get("profile"),
        "color_space": v.get("color_space"), "color_transfer": v.get("color_transfer"), "color_primaries": v.get("color_primaries"),
        "hdr": v.get("color_transfer") in ("arib-std-b67", "smpte2084"),
        "video_stream_index": v.get("index"),
        "audio": [{"codec": a.get("codec_name"), "channels": a.get("channels"), "sample_rate": a.get("sample_rate")} for a in auds],
        "container": info.get("format", {}).get("format_name"), "size_bytes": int(info.get("format", {}).get("size", 0) or 0),
    }


def proc_size(meta, long_side):
    dw, dh = meta["display_width"], meta["display_height"]
    s = min(1.0, long_side / max(dw, dh))
    return int(round(dw * s / 2) * 2), int(round(dh * s / 2) * 2)


def _matrix(meta):
    cs = meta.get("color_space") or ""
    return "bt2020" if cs.startswith("bt2020") else ("bt601" if cs in ("bt470bg", "smpte170m") else "bt709")


def decode(path, meta, out_dir: Path, long_side=960, start=0.0, duration=0.0, stride=1, max_frames=600, say=lambda **k: None, cancel=lambda: False):
    """Decode to out_dir/00000.jpg ... at processing resolution. Returns (n_frames, timestamps, (w, h))."""
    out_dir.mkdir(parents=True, exist_ok=True)
    W, H = proc_size(meta, long_side)
    vf = []
    if stride > 1:
        vf.append(f"select='not(mod(n\\,{stride}))'")
    vf.append(f"scale={W}:{H}:flags=area:in_color_matrix={_matrix(meta)}:out_color_matrix=bt709")
    vf.append("showinfo")
    cmd = [FFMPEG, "-hide_banner", "-nostdin", "-v", "info"]
    if start > 0:
        cmd += ["-ss", f"{start:.3f}"]
    cmd += ["-i", str(path)]
    if duration > 0:
        cmd += ["-t", f"{duration:.3f}"]
    cmd += ["-map", "0:v:0", "-vf", ",".join(vf), "-fps_mode", "passthrough", "-frames:v", str(max_frames),
            "-q:v", "2", "-start_number", "0", str(out_dir / "%05d.jpg")]
    p = subprocess.Popen(cmd, stderr=subprocess.PIPE, text=True)
    ts = []
    pat = re.compile(r"pts_time:\s*([-0-9.]+)")
    for line in p.stderr:
        if "showinfo" in line and "pts_time" in line:
            m = pat.search(line)
            if m:
                ts.append(float(m.group(1)) + start)
                if len(ts) % 20 == 0:
                    say(stage="decoding", done=len(ts), total=min(max_frames, int((duration or meta["duration"]) * meta["fps"] / stride) or max_frames))
        if cancel():
            p.kill()
            raise InterruptedError("cancelled")
    p.wait()
    n = len(sorted(out_dir.glob("*.jpg")))
    if p.returncode != 0 or n == 0:
        raise IngestError("ffmpeg could not decode the video")
    return n, ts[:n], (W, H)


class Frames:
    """Random access to cached processing-resolution frames (all in RAM; bounded by max_frames x proc size)."""

    def __init__(self, d: Path):
        self.paths = sorted(Path(d).glob("*.jpg"))
        self.frames = [cv2.imread(str(p), cv2.IMREAD_COLOR) for p in self.paths]

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, i):
        return self.frames[i]


# ----------------------------------------------------------------------------------------------- export
def encode(frames_iter, out_path: Path, fps, size, audio_src: Path | None = None, audio_start=0.0, audio_dur=0.0, crf=18, preset="medium", say=lambda **k: None, total=0):
    """Encode BGR frames to H.264 MP4 (yuv420p, BT.709 tags, faststart). Optional audio from the source file."""
    W, H = size
    cmd = [FFMPEG, "-hide_banner", "-nostdin", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
           "-r", f"{fps:.6f}", "-i", "-"]
    if audio_src is not None:
        if audio_start > 0:
            cmd += ["-ss", f"{audio_start:.3f}"]
        cmd += ["-i", str(audio_src)]
    cmd += ["-map", "0:v:0"]
    if audio_src is not None:
        cmd += ["-map", "1:a:0?"]
        if audio_dur > 0:
            cmd += ["-t", f"{audio_dur:.3f}"]
        cmd += ["-c:a", "aac", "-b:a", "192k"]
    # explicit BT.709 limited-range conversion, and tag the frames: ffmpeg >= 7 takes colour tags from frame properties,
    # so output options alone leave primaries/transfer "unknown" for raw RGB input
    cmd += ["-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,"
                   "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv"]
    cmd += ["-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p",
            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-movflags", "+faststart", str(out_path)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    n = 0
    try:
        for f in frames_iter:
            if f.shape[1] != W or f.shape[0] != H:
                f = cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA)
            p.stdin.write(np.ascontiguousarray(f).tobytes())
            n += 1
            if n % 15 == 0:
                say(stage="encoding", done=n, total=total)
        p.stdin.close()
    except BrokenPipeError:
        pass
    err = p.stderr.read().decode(errors="ignore")
    p.wait()
    if p.returncode != 0:
        raise RuntimeError("ffmpeg encode failed: " + err[-300:])
    return n


def decode_native(path, meta, start=0.0, duration=0.0, stride=1, max_frames=600):
    """Yield full-resolution upright BGR frames with the same selection as decode()."""
    W, H = meta["display_width"], meta["display_height"]
    vf = []
    if stride > 1:
        vf.append(f"select='not(mod(n\\,{stride}))'")
    vf.append(f"scale={W}:{H}:in_color_matrix={_matrix(meta)}:out_color_matrix=bt709")
    cmd = [FFMPEG, "-hide_banner", "-nostdin", "-v", "error"]
    if start > 0:
        cmd += ["-ss", f"{start:.3f}"]
    cmd += ["-i", str(path)]
    if duration > 0:
        cmd += ["-t", f"{duration:.3f}"]
    cmd += ["-map", "0:v:0", "-vf", ",".join(vf), "-fps_mode", "passthrough", "-frames:v", str(max_frames),
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    sz = W * H * 3
    try:
        while True:
            b = p.stdout.read(sz)
            if len(b) < sz:
                break
            yield np.frombuffer(b, np.uint8).reshape(H, W, 3)
    finally:
        p.kill()
        p.wait()
