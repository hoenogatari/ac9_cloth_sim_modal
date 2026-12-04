# SPDX-License-Identifier: GPL-3.0-or-later
"""Cloud GPU: stands in for `python run_stages.py ...` and runs the stages on a Modal GPU.

With Compute set to Cloud GPU the add-on starts (dress.solver_command), with Blender's own Python and the
extension's site-packages on PYTHONPATH:

    python cloud/runner.py <addon>/solver/run_stages.py <job>/scene.idx.npz <job>/avatar.npz <job>/s1 [<job>/s2 ...]
    python cloud/runner.py <addon>/solver/run_stages.py --standby <job>/s1/config.json   (waiting process)

and the stages run in the user's Modal workspace (cloud/modal_app.py, deployed by Connect). Everything the solver writes
is mirrored into the local job folder as it appears (progress.txt and live.npy each frame, frames.npy and
run_log.json at the end), and files Blender writes meanwhile (the 'stop' file) are forwarded to the GPU, so the
add-on sees an ordinary local solver process.

Other solver entry points (the Live session worker, the prepared-build worker) are not forwarded: the runner exits
with code 2 and a message (the add-on does not start them with Cloud GPU).

The Modal token comes in MODAL_TOKEN_ID / MODAL_TOKEN_SECRET (or Modal's own configuration) and is never forwarded
into the solver's environment on the GPU.
"""
import io
import json
import os
import signal
import sys
import tarfile
import threading
import time
import uuid

APP_NAME = os.environ.get("AC9_MODAL_APP", "ac9-cloth-sim")
POLL_S = 0.2
# Environment the solver reads (compile-time switches NEWTON_VBD_*, Warp's WP_*, the add-on's AC9_* run flags).
# Machine-local AC9 values (process ownership, trace dir, preload status, runtime-guard paths) stay here.
FORWARD_PREFIXES = ("NEWTON_", "WP_", "AC9_")
LOCAL_ONLY = {"AC9_OWNED_SOLVER_JOB", "AC9_LIFECYCLE_DIR", "AC9_PRELOAD_STATUS", "AC9_CLOTH_SIM_PYTHON",
              "AC9_MODAL_APP", "AC9_MODAL_GPU"}


def log(msg):
    sys.stdout.write(f"[ac9-modal] {msg}\n")
    sys.stdout.flush()


def _paths_in(value):
    """Absolute paths of existing files named anywhere in a config value."""
    if isinstance(value, str):
        if os.path.isabs(value) and os.path.isfile(value):
            yield value
    elif isinstance(value, dict):
        for v in value.values():
            yield from _paths_in(v)
    elif isinstance(value, (list, tuple)):
        for v in value:
            yield from _paths_in(v)


def build_bundle(job_root, solver_dir, stage_dirs, extra_args):
    """tar.gz with every input at its absolute local path: the job folder, the add-on's solver folder (so the GPU
    runs exactly the installed add-on's code), runtime_contract.json if the release has one, and any other file a
    stage config points at."""
    files = set()
    for root in (job_root, solver_dir):
        for dirpath, dirs, names in os.walk(root):
            dirs[:] = [d for d in dirs if d != "__pycache__"]
            files.update(os.path.join(dirpath, n) for n in names)
    # What this run writes into its own stage folders is not uploaded: a rerun in the same folder would otherwise
    # send the previous frames back up (frames.npy is tens of MB). Only config.json is an input there.
    stage_set = {os.path.abspath(sd) for sd in stage_dirs}

    def is_input(p):
        return os.path.dirname(p) not in stage_set or os.path.basename(p) == "config.json"
    contract = os.path.join(os.path.dirname(solver_dir), "runtime_contract.json")
    if os.path.isfile(contract):
        files.add(contract)
    for p in extra_args:
        if os.path.isabs(p) and os.path.isfile(p):
            files.add(p)
    for sd in stage_dirs:
        cfg = os.path.join(sd, "config.json")
        try:
            with open(cfg, encoding="utf-8") as f:
                files.update(_paths_in(json.load(f)))
        except (OSError, ValueError):
            pass
    files = {p for p in files if is_input(p)}
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=3) as tar:
        for p in sorted(files):
            tar.add(p, arcname=p.lstrip("/"), recursive=False)
    return buf.getvalue(), len(files)


def snapshot(root):
    out = {}
    for dirpath, _dirs, names in os.walk(root):
        for n in names:
            p = os.path.join(dirpath, n)
            try:
                st = os.stat(p)
            except OSError:
                continue
            out[p] = (st.st_mtime_ns, st.st_size)
    return out


class Mirror:
    """Writes and removes solver files locally as the GPU reports them; forwards what others write or remove
    locally (Blender's stop file, Ctrl+drag's grab.json, which a drag's end removes) to the GPU."""

    def __init__(self, job_root, inbox, job_id):
        self.job_root, self.inbox, self.job_id = job_root, inbox, job_id
        self.ours = {}                  # path -> (mtime, size) we wrote; None: we removed it
        self.lock = threading.Lock()
        self.seen = snapshot(job_root)
        self.stopped = threading.Event()
        self.done = False               # the run ended: nothing more goes to the GPU (its client is closing)
        self.threads = []

    def write(self, path, data):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = f"{path}.ac9modal.{os.getpid()}.tmp"
        with open(tmp, "wb") as f:
            f.write(data)
        with self.lock:
            os.replace(tmp, path)
            st = os.stat(path)
            self.ours[path] = (st.st_mtime_ns, st.st_size)

    def acker(self):
        """A thread confirming the newest preview frame written ('ack', seq): the GPU sends the next only then.
        Only the newest number goes out, so writing frames never waits on the network."""
        self.ack_seq, self.ack_sent, self.ack_wake = 0, 0, threading.Event()

        def loop():
            while not self.done:
                self.ack_wake.wait(1.0)
                self.ack_wake.clear()
                seq = self.ack_seq
                if seq > self.ack_sent:
                    self.send(("ack", seq))
                    self.ack_sent = seq

        th = threading.Thread(target=loop, daemon=True)
        th.start()
        self.threads.append(th)

    def ack(self, seq):
        self.ack_seq = max(self.ack_seq, seq)
        self.ack_wake.set()

    def remove(self, path):
        with self.lock:
            try:
                os.remove(path)
            except OSError:
                pass
            self.ours[path] = None

    def send(self, msg):
        for attempt in range(3):
            if self.done and msg[0] != "kill":
                return
            try:
                self.inbox.put(msg, partition=self.job_id)
                return
            except Exception as exc:
                log(f"forward failed ({type(exc).__name__}), retrying")
                time.sleep(0.2 * (attempt + 1))
        log(f"forward of {msg[0]} {msg[1] if len(msg) > 1 else ''} gave up")

    @staticmethod
    def _ignored(p):
        # our own temp names, and a writer's temp file that is renamed into place a moment later (grab.json.tmp)
        return ".ac9modal." in p or p.endswith(".tmp")

    def watch(self):
        while not self.stopped.wait(POLL_S):
            with self.lock:
                now = snapshot(self.job_root)
                fresh = [p for p, sig in now.items()
                         if self.seen.get(p) != sig and self.ours.get(p) != sig and not self._ignored(p)]
                for p in fresh:
                    if p in self.ours and self.ours[p] is None:
                        del self.ours[p]        # someone else made it again: its later removal is theirs
                gone = [p for p in self.seen.keys() - now.keys()
                        if not (p in self.ours and self.ours[p] is None) and not self._ignored(p)]
                for p in gone:
                    self.ours.pop(p, None)
                self.seen = now
            for p in fresh:
                try:
                    with open(p, "rb") as f:
                        data = f.read()
                except OSError:
                    continue
                self.send(("file", p, data))
            for p in gone:
                self.send(("gone", p))


def _note_failure(stage_dirs, reason):
    """The reason into the stages' run_log.json, where the add-on reads why a run ended (as run_stages.py does);
    a stage that already wrote its own error keeps it."""
    for sd in stage_dirs:
        path = os.path.join(sd, "run_log.json")
        try:
            row = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {"t_total": 0}
        except (OSError, ValueError):
            row = {"t_total": 0}
        if row.get("error"):
            return
        if os.path.exists(os.path.join(sd, "frames.npy")) and os.path.exists(path):
            continue                            # finished before the failure
        row["error"] = reason
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(row, f)
        except OSError:
            pass
        break                                   # the first stage that did not finish is the one that failed


def standby_handshake(cfg_path):
    """Emulate run_stages.py --standby: report ready at once (the GPU is not touched until a request comes, so
    nothing is billed while Blender keeps this process waiting), then read the one request line."""
    status = os.environ.get("AC9_PRELOAD_STATUS", "")
    if status:
        row = dict(version=1, completed=4, total=4, phase="ready", state="ready", error="")
        with open(status + ".tmp", "w", encoding="utf-8") as f:
            json.dump(row, f)
        os.replace(status + ".tmp", status)
    print("ready", flush=True)
    try:
        req = json.loads(sys.stdin.readline() or "null")
    except ValueError:
        req = None
    if not req:
        sys.exit(0)
    fd = os.open(req["log"], os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
    sys.stdout.flush()
    sys.stderr.flush()
    os.dup2(fd, 1)
    os.dup2(fd, 2)
    return list(req["args"])


def run(script, argv):
    import modal

    idx, _avatar, *stage_dirs = argv
    job_root = os.path.dirname(os.path.abspath(idx))
    solver_dir = os.path.dirname(os.path.abspath(script))
    t0 = time.perf_counter()
    bundle, n = build_bundle(job_root, solver_dir, stage_dirs, argv)
    env = {k: v for k, v in os.environ.items() if k.startswith(FORWARD_PREFIXES) and k not in LOCAL_ONLY
           and not k.startswith("AC9_RUNTIME_")}
    job_id = uuid.uuid4().hex
    log(f"job {job_id[:8]}: {n} files, {len(bundle) / 1e6:.2f} MB, {len(stage_dirs)} stage(s) -> Modal app {APP_NAME}")

    fn = modal.Function.from_name(APP_NAME, "run_stages")
    inbox = modal.Queue.from_name("ac9-job-inbox", create_if_missing=True)
    mirror = Mirror(job_root, inbox, job_id)

    def on_signal(signum, _frame):
        log(f"signal {signum}: stopping the GPU run")
        mirror.send(("kill",))
        mirror.stopped.set()
        os._exit(128 + signum)

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    watcher = threading.Thread(target=mirror.watch, daemon=True)
    watcher.start()
    mirror.threads.append(watcher)
    mirror.acker()

    code = 1
    first = None
    try:
        for kind, *rest in fn.remote_gen(bundle, job_root, os.path.abspath(script), list(argv), env, job_id):
            if first is None:
                first = time.perf_counter() - t0
                log(f"GPU container answered after {first:.1f} s")
            if kind == "out":
                sys.stdout.write(rest[0])
                sys.stdout.flush()
            elif kind == "file":
                mirror.write(rest[0], rest[1])
                if len(rest) > 2:                  # a preview frame (flow-controlled): say it arrived
                    mirror.ack(rest[2])
            elif kind == "gone":
                mirror.remove(rest[0])
            elif kind == "exit":
                code = int(rest[0] if rest[0] is not None else 1)
    except Exception as exc:
        log(f"remote run failed: {type(exc).__name__}: {exc}")
        name = type(exc).__name__
        if name in ("AuthError", "PermissionError") or "token" in str(exc).lower():
            reason = "Cloud GPU: the Modal token was refused. Check it in the add-on preferences and press Connect"
        elif name == "NotFoundError":
            reason = "Cloud GPU: the solver is not set up in this Modal workspace. Press Connect in the add-on preferences"
        elif first is None:
            reason = f"Cloud GPU: could not reach Modal ({name})"
        else:
            reason = f"Cloud GPU: the run was cut off ({name})"
        _note_failure(stage_dirs, reason)
        code = 1
    finally:
        mirror.done = True
        mirror.stopped.set()
        mirror.ack_wake.set()
        for th in mirror.threads:              # before the Modal client closes at exit
            th.join(timeout=3)
    log(f"done: exit {code} after {time.perf_counter() - t0:.1f} s")
    return code


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    script, argv = sys.argv[1], sys.argv[2:]
    if os.path.basename(script) != "run_stages.py":
        log(f"only Simulate runs on Modal; '{os.path.basename(script)}' is not forwarded "
            "(turn off Fast Simulation Start for Live)")
        return 2
    if argv[:1] == ["--standby"]:
        argv = standby_handshake(argv[1])
    return run(script, argv)


if __name__ == "__main__":
    sys.exit(main())
