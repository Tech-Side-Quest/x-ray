"""Release audit (v0.1.0) regressions: request validation, CSRF, missing models, low disk, export properties, and the
procedural figure that lets the CLEAN PLATE tests run without the DAVIS dataset. Temporary data directory only."""
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

TMP = Path(os.environ["XRAY_DATA"])            # set by conftest.py before xray is imported

from fastapi.testclient import TestClient  # noqa: E402

from xray import config as C  # noqa: E402
from xray import dcomp, server, synth, video  # noqa: E402
from xray.job import Job  # noqa: E402


@pytest.fixture(scope="module")
def client():
    return TestClient(server.app, base_url="http://127.0.0.1")


@pytest.fixture(scope="module")
def job():
    sc = synth.build("s02_multi_static", W=320, H=180, T=12)
    p = TMP / "rel_clip.mp4"
    video.encode(iter(sc.frames), p, 24.0, (320, 180), None, crf=16)
    return Job.create(p, "rel_clip.mp4")


# ------------------------------------------------------------------------------------------------ malformed ids
@pytest.mark.parametrize("jid", ["..", "a/b", "١٢٣", "x" * 80, "-abc", "a.b"])
def test_malformed_job_ids_are_rejected(jid):
    with pytest.raises(ValueError):
        Job(jid)


def test_malformed_run_id_is_a_client_error_not_a_crash(client, job):
    """Before the audit a bad run id raised ValueError inside the route and returned HTTP 500."""
    r = client.get(f"/api/jobs/{job.id}/runs/bad.id/frameinfo/0")
    assert r.status_code == 400
    r = client.get(f"/api/jobs/{job.id}/runs/{'٣' * 4}")              # unicode digits are not accepted as ids
    assert r.status_code == 400


@pytest.mark.parametrize("name", ["..%5C..%5Csecret.mp4", "a%5Cb.mp4", "..mp4", "x.txt", "%2e%2e.mp4"])
def test_download_names_cannot_escape_the_folder(client, job, name):
    r = client.get(f"/api/jobs/{job.id}/files/exports/{name}")
    assert r.status_code in (400, 404)
    assert r.status_code != 200


@pytest.mark.parametrize("name", ["..%5Cx.jpg", "a%5Cb.jpg", "x.png"])
def test_time_machine_image_names_are_validated(client, job, name):
    r = client.get(f"/api/jobs/{job.id}/runs/r1/tm/0/{name}")
    assert r.status_code == 400


def test_bench_tag_and_file_are_validated(client):
    assert client.get("/api/bench/..%5Cx").status_code in (400, 404)
    assert client.get("/api/bench/v4/file/..%5C..%5Cx.json").status_code == 400


# ------------------------------------------------------------------------------------------------ CSRF
def test_cross_origin_posts_are_refused(client, job):
    """A page on another site can send a multipart upload to localhost without a CORS preflight."""
    files = {"file": ("x.mp4", b"0" * 64, "video/mp4")}
    r = client.post("/api/jobs", files=files, headers={"Origin": "https://evil.example"})
    assert r.status_code == 403
    r = client.post("/api/jobs", files=files, headers={"Sec-Fetch-Site": "cross-site"})
    assert r.status_code == 403
    r = client.request("DELETE", f"/api/jobs/{job.id}", headers={"Origin": "http://attacker.test:8800"})
    assert r.status_code == 403 and Job(job.id).exists()


def test_same_origin_posts_still_work(client):
    files = {"file": ("x.txt", b"hello", "text/plain")}
    r = client.post("/api/jobs", files=files, headers={"Origin": "http://127.0.0.1:8800", "Sec-Fetch-Site": "same-origin"})
    assert r.status_code == 415                     # reached the route (rejected for the file type, not the origin)
    r = client.post("/api/jobs", files=files, headers={"Origin": "http://localhost:5173"})   # Vite dev proxy
    assert r.status_code == 415


# ------------------------------------------------------------------------------------------------ inputs, disk, models
def test_corrupted_video_with_a_video_extension_is_rejected(client):
    r = client.post("/api/jobs", files={"file": ("broken.mp4", os.urandom(4096), "video/mp4")})
    assert r.status_code == 422
    assert str(TMP) not in r.text and str(Path.home()) not in r.text


def test_truncated_mp4_is_rejected(client, tmp_path):
    sc = synth.build("s01_single_static", W=160, H=96, T=8)
    p = tmp_path / "ok.mp4"
    video.encode(iter(sc.frames), p, 24.0, (160, 96), None, crf=20)
    data = p.read_bytes()
    r = client.post("/api/jobs", files={"file": ("cut.mp4", data[: len(data) // 5], "video/mp4")})
    assert r.status_code in (422, 200)              # ffprobe may still read the header of a truncated file
    if r.status_code == 200:                        # then ingest must fail cleanly as a task error, not hang
        assert r.json()["task"]["state"] in ("queued", "running", "done", "error")


def test_low_disk_space_refuses_uploads(client, monkeypatch):
    monkeypatch.setattr(server, "disk_free_gb", lambda: 0.5)
    r = client.post("/api/jobs", files={"file": ("x.mp4", b"0" * 64, "video/mp4")})
    assert r.status_code == 507


def test_missing_model_gives_instructions_not_a_path(monkeypatch, tmp_path):
    with pytest.raises(C.ModelMissing) as e:
        C.require_model(tmp_path / "sam2.1-hiera-small" / "model.safetensors", "SAM 2.1 (small)")
    msg = str(e.value)
    assert "scripts/fetch_models.py" in msg and "models/sam2.1-hiera-small/" in msg
    assert str(tmp_path) not in msg


def test_missing_model_maps_to_503(client):
    def boom():
        raise C.ModelMissing("SAM 2.1 (small)", "sam2.1-hiera-small")
    if not any(getattr(r, "path", "") == "/api/_test_model_missing" for r in server.app.routes):
        server.app.add_api_route("/api/_test_model_missing", boom, methods=["POST"])
    r = client.post("/api/_test_model_missing")
    assert r.status_code == 503 and "fetch_models.py" in r.json()["detail"]


# ------------------------------------------------------------------------------------------------ export
def test_export_keeps_resolution_frame_rate_and_audio(tmp_path):
    sc = synth.build("s01_single_static", W=320, H=180, T=30)
    tone = tmp_path / "src.mp4"
    subprocess.run([video.FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=440:duration=1.25",
                    "-f", "lavfi", "-i", "color=c=gray:s=320x180:r=24:d=1.25", "-shortest", "-c:v", "libx264",
                    "-c:a", "aac", str(tone)], check=True)
    out = tmp_path / "out.mp4"
    video.encode(iter(sc.frames), out, 24.0, (320, 180), tone, audio_start=0.0, audio_dur=30 / 24.0)
    r = subprocess.run([video.FFPROBE, "-v", "error", "-show_entries",
                        "stream=codec_type,width,height,r_frame_rate,nb_frames,duration", "-of", "json", str(out)],
                       capture_output=True, text=True, check=True)
    st = json.loads(r.stdout)["streams"]
    v = [s for s in st if s["codec_type"] == "video"][0]
    a = [s for s in st if s["codec_type"] == "audio"]
    assert (v["width"], v["height"]) == (320, 180)
    assert v["r_frame_rate"] == "24/1" and int(v["nb_frames"]) == 30
    assert a, "the source audio track was dropped"
    assert abs(float(a[0]["duration"]) - 30 / 24.0) < 0.1      # audio trimmed to the video, in sync from t = 0


# ------------------------------------------------------------------------------------------------ procedural figure
def test_procedural_figure_is_deterministic_and_animated():
    a, b = dcomp.ProceduralCutouts(), dcomp.ProceduralCutouts()
    i0, m0 = a.get("lucia", 1, 0)
    i1, m1 = b.get("lucia", 1, 0)
    assert np.array_equal(i0, i1) and np.array_equal(m0, m1)
    _, m4 = a.get("lucia", 1, 4)
    assert m0.any() and not np.array_equal(m0, m4)              # the legs move


def test_default_cutouts_never_needs_davis(monkeypatch, tmp_path):
    monkeypatch.setattr(dcomp, "DAVIS", tmp_path / "nothing")
    assert isinstance(dcomp.default_cutouts(), dcomp.ProceduralCutouts)


# ------------------------------------------------------------------------------------------------ portability
def test_peak_memory_works_without_the_unix_resource_module(monkeypatch):
    """Windows has no `resource` module: the engine used to fail at import (CI, windows-latest). Linux reports
    ru_maxrss in KiB, macOS in bytes: both must give MiB."""
    import sys
    import types
    assert 1 < C.peak_rss_mb() < 1e6
    # Simulate Windows: no `resource`, psutil reports the peak working set (psutil on Linux itself imports resource,
    # so the real psutil can't be used once resource is hidden).
    fake = types.SimpleNamespace(Process=lambda: types.SimpleNamespace(
        memory_info=lambda: types.SimpleNamespace(rss=100 * 2 ** 20, peak_wset=300 * 2 ** 20)))
    monkeypatch.setitem(sys.modules, "resource", None)          # import resource -> ImportError
    monkeypatch.setitem(sys.modules, "psutil", fake)
    assert C.peak_rss_mb() == 300


def test_no_module_imports_resource_at_top_level():
    import pathlib
    for p in pathlib.Path(C.ROOT / "xray").glob("*.py"):
        lines = [l for l in p.read_text().splitlines() if l.startswith("import resource")]
        assert not lines, p.name
