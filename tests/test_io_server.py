"""Video I/O and server behaviour: invalid inputs, local-only access, no path leaks, export properties.
Uses a temporary data directory, so existing projects are never touched."""
import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest

TMP = Path(os.environ["XRAY_DATA"])            # set by conftest.py before xray is imported

from fastapi.testclient import TestClient  # noqa: E402

from xray import config as C  # noqa: E402
from xray import server, synth, video  # noqa: E402
from xray.job import Job  # noqa: E402


@pytest.fixture(scope="module")
def clip():
    sc = synth.build("s02_multi_static", W=320, H=180, T=24)
    p = TMP / "clip.mp4"
    video.encode(iter(sc.frames), p, 24.0, (320, 180), None, crf=16)
    return p


@pytest.fixture(scope="module")
def client():
    return TestClient(server.app, base_url="http://127.0.0.1")


def test_data_dir_is_isolated():
    assert str(C.DATA).startswith(str(TMP))


def test_probe_rejects_garbage_without_leaking_paths():
    bad = TMP / "fake.mp4"
    bad.write_bytes(b"not a video" * 50)
    with pytest.raises(video.IngestError) as e:
        video.probe(bad)
    assert str(TMP) not in str(e.value)


def test_probe_empty_file():
    p = TMP / "empty.mp4"
    p.write_bytes(b"")
    with pytest.raises(video.IngestError):
        video.probe(p)


def test_encode_tags_bt709(clip):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=color_primaries,color_transfer,color_space,nb_frames",
                        "-of", "json", str(clip)], capture_output=True, text=True)
    s = json.loads(r.stdout)["streams"][0]
    assert s["color_primaries"] == "bt709" and s["color_transfer"] == "bt709" and s["color_space"] == "bt709"
    assert int(s["nb_frames"]) == 24


def test_job_ingest_and_frames(clip):
    j = Job.create(clip, "clip.mp4")
    n = j.ingest(preset="fast")
    assert n == 24
    assert j.frames[0].shape[:2] == (180, 320) or max(j.frames[0].shape[:2]) <= 640


def test_host_header_must_be_local(client):
    assert client.get("/api/health").status_code == 200
    r = client.get("/api/health", headers={"Host": "evil.example"})
    assert r.status_code == 403


def test_upload_rejects_bad_type_and_garbage(client):
    r = client.post("/api/jobs", files={"file": ("x.txt", b"hello", "text/plain")})
    assert r.status_code == 415
    r = client.post("/api/jobs", files={"file": ("x.mp4", b"garbage" * 100, "video/mp4")})
    assert r.status_code == 422
    assert str(Path.home()) not in r.text and str(C.ROOT) not in r.text


def test_unknown_project_and_traversal(client):
    assert client.get("/api/jobs/does-not-exist").status_code in (400, 404)
    assert client.get("/api/jobs/..%2F..%2Fetc/frame/0").status_code in (400, 404)
    assert client.get("/api/bench/..%2Fjobs").status_code in (400, 404)


def test_no_local_paths_in_listing(client, clip):
    client.post("/api/jobs", files={"file": ("clip.mp4", clip.read_bytes(), "video/mp4")}, data={"preset": "fast"})
    body = client.get("/api/jobs").text + client.get("/api/health").text
    assert str(Path.home()) not in body


def test_protected_person_is_never_removed_by_auto_people(clip):
    """Regression (urban-explorer clip): the person detector's mask of a protected subject is wider than the protect
    mask (bag, outline). Protection must apply to the whole detected person, not pixel by pixel."""
    from xray.job import pack
    j = Job.create(clip, "clip.mp4")
    j.ingest(preset="fast")
    T = len(j.frames)
    H, W = j.frames[0].shape[:2]
    (j.dir / "masks").mkdir(exist_ok=True)
    pro = np.zeros((T, H, W), bool); pro[:, 40:120, 100:140] = True              # protect click mask (body only)
    person = np.zeros((T, H, W), bool); person[:, 30:130, 90:170] = True        # detector mask: body + backpack
    other = np.zeros((T, H, W), bool); other[:, 50:100, 240:280] = True         # a passer-by
    labels = np.zeros((T, H, W), np.uint8); labels[person] = 1; labels[other] = 2
    np.savez_compressed(j.dir / "masks" / "obj_1.npz", **pack(pro))
    np.savez_compressed(j.dir / "masks" / "people.npz", **pack(person | other))
    np.savez_compressed(j.dir / "masks" / "people_labels.npz", labels=labels)
    j.save_objects({"objects": [{"id": 1, "role": "protect", "label": "subject", "prompts": []}], "auto_people": True})
    j.build_masks()
    remove, exclude, protect = j.masks()
    assert not (remove & person).any()            # no part of the protected person, including the bag
    assert (remove & other).sum() == other.sum()  # the passer-by is removed
    assert exclude[person].all()                  # and the protected person is never used as evidence
