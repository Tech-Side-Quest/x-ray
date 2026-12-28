# Security policy

## Reporting a vulnerability

Please report vulnerabilities **privately** through GitHub's private vulnerability reporting: open the repository's
**Security** tab and choose **Report a vulnerability**. Do not open a public issue.

Include the affected version or commit, steps to reproduce and the expected impact. You should get a first response
within 7 days. This is a community project, so fixes are best-effort.

## Supported versions

Only the latest release on `main` is supported. v0.1.x is experimental.

## Security model

X-RAY is a **single-user, local application** with no login. It is meant to run on your own computer and to be reached
only from that computer.

* **Network**
  * The server binds to `127.0.0.1` only.
  * Requests must carry a local `Host` header (`127.0.0.1` or `localhost`), which blocks DNS-rebinding pages.
  * State-changing requests (POST/DELETE) from another origin are refused: they are checked with `Origin` and
    `Sec-Fetch-Site`, so a web page you visit cannot upload, process or delete projects.
  * Do not expose the port. For remote access, use an SSH tunnel.
* **Files**
  * Uploads are limited to MP4/MOV/M4V/WebM/MKV and 4 GB. Every upload is probed with `ffprobe` before it is accepted.
  * Uploads are refused when less than 3 GB of disk space is free.
  * Project, run and benchmark IDs and file names are validated against ASCII allow-lists. File-serving routes are tested
    against path traversal, including Windows backslashes.
  * Error messages sent to the browser are scrubbed of local paths.
* **Processes:** FFmpeg runs as a subprocess with argument lists, never through a shell.
* **Supply chain**
  * Model weights are downloaded only by `scripts/fetch_models.py`, from pinned Hugging Face revisions, and checked
    against SHA-256.
  * The app itself never downloads anything at runtime.
  * Python dependencies are pinned in `requirements.txt`, npm dependencies in `frontend/package-lock.json`.
* **Secrets:** none are needed. There are no API keys, tokens or accounts.
* **Privacy:** uploaded videos and every intermediate stay in `data/` on your machine. They are git-ignored and never
  uploaded anywhere.

## Responsible use

X-RAY edits video. Don't use it to fabricate evidence or to mislead people about what a recording shows. Only
process footage you have the right to edit.
