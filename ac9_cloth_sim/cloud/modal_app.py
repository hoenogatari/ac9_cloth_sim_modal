# SPDX-License-Identifier: GPL-3.0-or-later
"""The Modal app of Cloud GPU: the add-on's unchanged solver (solver/run_stages.py, NVIDIA Newton VBD on Warp) on a
rented GPU in the user's own Modal workspace. Deployed by cloud/connect.py (Preferences > Connect).

Contract with cloud/runner.py:
  * the runner sends a tar.gz holding the job folder, the add-on's solver/ folder and any other file config.json
    points at, all under their *local absolute paths*; they are unpacked at the same paths here, so every absolute
    path in config.json / argv stays valid without rewriting
  * the solver runs as `python <same path>/solver/run_stages.py <argv>` with the forwarded environment
  * every file the solver writes or changes under the job folder is streamed back as ('file', path, bytes), process
    output as ('out', text), and finally ('exit', code)
  * files Blender writes while the run goes on (the 'stop' file, Live's grab/params files) arrive through a
    modal.Dict under the call's job id and are written here at the same path

GPU: AC9_MODAL_GPU at deploy time (default L40S). It is baked into the image, so the deployed app reports it.
"""
import hashlib
import io
import os
import tarfile
import time

import modal

APP_NAME = "ac9-cloth-sim"
GPU = os.environ.get("AC9_MODAL_GPU", "L40S")
# This file's contents: Connect redeploys when the deployed app reports another version (an add-on update).
with open(__file__, "rb") as _f:
    VERSION = hashlib.sha256(_f.read()).hexdigest()[:12]
# The exact runtime the add-on pins (blender_manifest.toml wheels). newton_vbd.py checks the sha256 of Newton's vbd
# sources at start, so these must not float.
NEWTON = "newton==1.6.0"
WARP = "warp-lang==1.17.0"

app = modal.App(APP_NAME)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("numpy<2.4", WARP, NEWTON)
    .env({"PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1", "AC9_MODAL_GPU": GPU})
)
info_image = modal.Image.debian_slim(python_version="3.12").env({"AC9_MODAL_GPU": GPU})
# Warp's compiled kernels (a first run compiles for minutes; later runs load them in ms). Keyed by source hash, so
# add-on updates add entries instead of breaking old ones.
kernel_cache = modal.Volume.from_name("ac9-warp-kernel-cache", create_if_missing=True)
inbox = modal.Dict.from_name("ac9-job-inbox", create_if_missing=True)

CACHE = "/kcache"
POLL_S = 0.15


def _snapshot(root):
    out = {}
    for dirpath, _dirs, files in os.walk(root):
        for f in files:
            p = os.path.join(dirpath, f)
            try:
                st = os.stat(p)
            except OSError:
                continue
            out[p] = (st.st_mtime_ns, st.st_size)
    return out


def _read_stable(path):
    """Contents of a file the solver may still be writing: read until two reads agree (the solver mostly writes
    to a temp name and renames, but stdout.txt and run_log.json are written in place)."""
    last = None
    for _ in range(5):
        try:
            with open(path, "rb") as f:
                data = f.read()
        except OSError:
            return None
        if data == last:
            return data
        last = data
        time.sleep(0.02)
    return last


@app.function(image=image, gpu=GPU, volumes={CACHE: kernel_cache}, timeout=3 * 3600, max_containers=4)
def run_stages(bundle: bytes, job_root: str, script: str, argv: list, env: dict, job_id: str):
    import subprocess
    import threading

    with tarfile.open(fileobj=io.BytesIO(bundle), mode="r:gz") as tar:
        tar.extractall("/", filter="data")
    yield ("out", f"[ac9-modal] job unpacked ({len(bundle) / 1e6:.1f} MB) on {GPU}\n")

    run_env = dict(os.environ)
    run_env.update(env)
    run_env["WARP_CACHE_PATH"] = f"{CACHE}/warp"
    run_env.setdefault("AC9_LIFECYCLE_DIR", "/tmp/ac9_lifecycle")
    proc = subprocess.Popen(["python", script, *argv], cwd=os.path.dirname(script), env=run_env,
                            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    chunks, lock = [], threading.Lock()

    def pump():
        for line in iter(proc.stdout.readline, b""):
            with lock:
                chunks.append(line.decode("utf-8", "replace"))

    threading.Thread(target=pump, daemon=True).start()

    seen = _snapshot(job_root)
    applied = set()

    def drain_inbox():
        """Files Blender wrote locally during the run (stop, grab.json ...) and a kill request."""
        try:
            msgs = inbox.get(job_id, None)
        except Exception:
            return False
        if not msgs:
            return False
        kill = False
        for i, m in enumerate(msgs):
            if i in applied:
                continue
            applied.add(i)
            if m[0] == "kill":
                kill = True
            elif m[0] == "file":
                _kind, path, data = m
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, "wb") as f:
                    f.write(data)
                st = os.stat(path)
                seen[path] = (st.st_mtime_ns, st.st_size)      # not echoed back
        return kill

    def changed_files():
        nonlocal seen
        now = _snapshot(job_root)
        for p, sig in now.items():
            if seen.get(p) != sig:
                data = _read_stable(p)
                if data is not None:
                    yield ("file", p, data)
        seen = now

    try:
        while True:
            done = proc.poll() is not None
            if drain_inbox() and not done:
                proc.kill()
                yield ("out", "[ac9-modal] killed on request\n")
            with lock:
                text, chunks[:] = "".join(chunks), []
            if text:
                yield ("out", text)
            yield from changed_files()
            if done:
                time.sleep(POLL_S)                 # last output lines from the pump thread
                with lock:
                    text = "".join(chunks)
                if text:
                    yield ("out", text)
                yield from changed_files()
                break
            time.sleep(POLL_S)
        yield ("exit", proc.returncode)
    finally:
        if proc.poll() is None:
            proc.kill()
        try:
            kernel_cache.commit()
        except Exception:
            pass
        try:
            inbox.pop(job_id, None)
        except Exception:
            pass


@app.function(image=info_image, timeout=60)
def info() -> dict:
    """What is deployed (no GPU: a check costs a CPU second)."""
    return {"version": VERSION, "gpu": os.environ.get("AC9_MODAL_GPU", GPU), "newton": NEWTON, "warp": WARP}
