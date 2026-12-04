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
  * files Blender writes or removes while the run goes on (the 'stop' file, Live's grab.json / params.json; a
    drag ends by removing grab.json) arrive through a modal.Queue partition named by the job id, and are written
    or removed here at the same path; a file the solver removes is removed locally too ('gone', path)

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
# the version in the image: a new version always starts new containers (a warm old one never answers for it)
info_image = modal.Image.debian_slim(python_version="3.12").env({"AC9_MODAL_GPU": GPU, "AC9_APP_VERSION": VERSION})
# Warp's compiled kernels (a first run compiles for minutes; later runs load them in ms). Keyed by source hash, so
# add-on updates add entries instead of breaking old ones.
kernel_cache = modal.Volume.from_name("ac9-warp-kernel-cache", create_if_missing=True)
# Blender -> GPU during a run: one partition per job (the stop file, Ctrl+drag's grab.json written and removed ...)
inbox = modal.Queue.from_name("ac9-job-inbox", create_if_missing=True)

CACHE = "/kcache"
POLL_S = 0.15
# The live preview, rewritten every frame (~0.3 MB for 23k vertices, many times a second): sent newest-first, one
# at a time, the next only once the runner confirms the last ('ack', seq) or after ACK_WAIT_S. Sent as fast as it
# was written, it queued up faster than a home connection carries it, and Blender showed frames seconds old.
HOT = ("live.npy",)
ACK_WAIT_S = 2.0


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
    hot = {}                                      # path -> newest contents not sent yet
    flow = {"sent": 0, "acked": 0, "t": 0.0}

    def drain_inbox():
        """What Blender wrote or removed locally during the run, in order, and a kill request. Applied changes are
        put into `seen`, so they are not sent back."""
        try:
            msgs = inbox.get_many(64, block=False, partition=job_id)
        except Exception:
            return False
        kill = False
        for m in msgs:
            if m[0] == "ack":
                flow["acked"] = max(flow["acked"], m[1])
            elif m[0] == "kill":
                kill = True
            elif m[0] == "file":
                _kind, path, data = m
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path + ".ac9in", "wb") as f:
                    f.write(data)
                os.replace(path + ".ac9in", path)     # the solver never reads half a file
                st = os.stat(path)
                seen[path] = (st.st_mtime_ns, st.st_size)
            elif m[0] == "gone":
                try:
                    os.remove(m[1])
                except OSError:
                    pass
                seen.pop(m[1], None)
        return kill

    def changed_files():
        nonlocal seen
        now = _snapshot(job_root)
        for p, sig in now.items():
            if seen.get(p) != sig and not p.endswith(".ac9in"):
                data = _read_stable(p)
                if data is None:
                    continue
                if os.path.basename(p) in HOT:
                    hot[p] = data                 # replaces an older frame not sent yet
                else:
                    yield ("file", p, data)
        for p in seen.keys() - now.keys():
            hot.pop(p, None)
            yield ("gone", p)
        seen = now

    def hot_files(final=False):
        """The newest preview frame, when the runner has the last one (or at the end, whatever it has)."""
        if not hot:
            return
        ready = flow["acked"] >= flow["sent"] or time.time() - flow["t"] > ACK_WAIT_S
        if not (ready or final):
            return
        for p in list(hot):
            flow["sent"] += 1
            flow["t"] = time.time()
            yield ("file", p, hot.pop(p), flow["sent"])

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
            yield from hot_files()
            if done:
                time.sleep(POLL_S)                 # last output lines from the pump thread
                with lock:
                    text = "".join(chunks)
                if text:
                    yield ("out", text)
                yield from changed_files()
                yield from hot_files(final=True)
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
            inbox.clear(partition=job_id)
        except Exception:
            pass


# scaledown_window=2: a warm container of the previous version answered Connect's checks for minutes after a
# redeploy (each check kept it warm); this one is gone between two checks
@app.function(image=info_image, timeout=60, scaledown_window=2)
def info() -> dict:
    """What is deployed (no GPU: a check costs a CPU second)."""
    return {"version": VERSION, "gpu": os.environ.get("AC9_MODAL_GPU", GPU), "newton": NEWTON, "warp": WARP}
