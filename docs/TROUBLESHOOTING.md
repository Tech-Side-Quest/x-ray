# Troubleshooting

Start with `python3 scripts/doctor.py`. It checks Python, PyTorch device, FFmpeg/libx264, models, the dashboard build
and the port, without printing personal data. Include its output in any issue.

| Symptom | Cause | Fix |
|---|---|---|
| `X-RAY is not set up yet` | no `.venv` | `python3 scripts/setup.py` |
| `Python 3.13 was not found` | pins are tested on 3.13 | install [uv](https://docs.astral.sh/uv/) (it downloads 3.13), or Python 3.13 |
| `SAM 2.1 (small) weights are not installed … Run: python scripts/fetch_models.py` (HTTP 503) | model missing | run the command shown; `--check` verifies hashes |
| "remove all people" fails with a Grounding DINO message | optional model missing | `python3 scripts/fetch_models.py --people` |
| `BAD HASH` while fetching models | interrupted or changed download | delete `models/<folder>/` and fetch again |
| `ffmpeg/ffprobe not found` | FFmpeg not on PATH | install it (see INSTALLATION.md) and open a new terminal |
| Export fails; doctor says `libx264: False` | minimal FFmpeg build | install a full FFmpeg build |
| Upload rejected: `unsupported file type` | not MP4/MOV/M4V/WebM/MKV | convert with ffmpeg |
| Upload rejected: HTTP 422 | the file isn't a readable video (corrupt or truncated) | re-export or remux it: `ffmpeg -i in.mp4 -c copy out.mp4` |
| Upload rejected: HTTP 507 | less than 3 GB free disk | free space; delete old projects in the dashboard |
| `Port 8800 is already in use` | another server | `XRAY_PORT=8810 python3 scripts/start.py` |
| HTTP 403 `forbidden host` | opened via a LAN IP or another host name | use `http://127.0.0.1:8800`; remote access only through an SSH tunnel |
| HTTP 403 `cross-origin request refused` | a request from another web page, or a custom client sending a foreign `Origin` | use the dashboard itself, or don't send an `Origin` header |
| Tracking is very slow | CPU device, or many objects | check `device` in doctor; on Apple Silicon it should be `mps`; use FAST preset, stride, shorter range |
| Only part of the person is selected | one click on a striped / high-contrast subject | add +clicks, a box, or brush; correct a later frame and propagate again |
| Big holes marked UNRESOLVED (checkerboard) | that background was never visible in the clip | expected; film longer, or let the person move, or allow HYBRID's labelled fill |
| Ghost or smear next to the removed area | an unselected person or a shadow was used as evidence | select or protect them; draw the shadow with the brush; try CLEAN PLATE + environment on still shots |
| Wobbly or bent fills while the camera moves | parallax: the scene isn't planar | known limitation; PURE leaves such pixels unresolved rather than misaligned |
| Out of memory | long clip at high resolution | lower the preset (FAST = 640 px), process a shorter range (`max_frames`) |
| HDR (HLG/PQ) footage looks flat | processed as SDR BT.709, no tone mapping | known limitation |

Logs: `runtime/server.log`. Project data: `data/jobs/<id>/` (frames, masks, runs, exports). Deleting a project in the
dashboard removes that folder.
