# SPDX-License-Identifier: GPL-3.0-or-later
"""Connect (Preferences > Cloud GPU): check the Modal token and set the solver up in the user's Modal workspace.

    python cloud/connect.py <status.json>

Run by the add-on in a background process (Blender's own Python, the extension's site-packages on PYTHONPATH, the
token in MODAL_TOKEN_ID / MODAL_TOKEN_SECRET). Writes {"state", "message", ...} to <status.json> as it goes:
checking -> deploying -> ready, or failed. Deploys only when the workspace has no app yet, or one from another
add-on version or for another GPU type.
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
STATUS = sys.argv[1]


def status(state, message, **extra):
    row = dict(state=state, message=message, t=time.time(), **extra)
    with open(STATUS + ".tmp", "w", encoding="utf-8") as f:
        json.dump(row, f)
    os.replace(STATUS + ".tmp", STATUS)
    print(f"[ac9-connect] {state}: {message}", flush=True)


def main():
    status("checking", "Checking the Modal token")
    try:
        import modal
        from modal.exception import AuthError, NotFoundError
    except Exception as exc:                     # the wheels are missing (a development checkout)
        status("failed", f"The Modal client is not installed ({type(exc).__name__})")
        return 1
    sys.path.insert(0, HERE)
    import modal_app                             # the app definition shipped with this add-on version

    want = {"version": modal_app.VERSION, "gpu": modal_app.GPU}
    have = None
    try:
        have = modal.Function.from_name(modal_app.APP_NAME, "info").remote()
    except NotFoundError:
        have = None
    except AuthError:
        status("failed", "Modal refused the token: check the token ID and secret")
        return 1
    except Exception as exc:
        text = str(exc)
        if "token" in text.lower() or "auth" in text.lower():
            status("failed", "Modal refused the token: check the token ID and secret")
        else:
            status("failed", f"Could not reach Modal: {type(exc).__name__}: {text[:200]}")
        return 1

    if have and have.get("version") == want["version"] and have.get("gpu") == want["gpu"]:
        status("ready", "Connected", gpu=want["gpu"], version=want["version"], deployed=False)
        return 0

    why = "first setup" if not have else ("GPU type changed" if have.get("gpu") != want["gpu"] else "add-on updated")
    status("deploying", f"Setting up the solver in your Modal workspace ({why})", gpu=want["gpu"])
    try:
        with modal.enable_output():
            modal_app.app.deploy(name=modal_app.APP_NAME)
        # Right after a deploy a still-warm container of the old version may answer: ask until the new one does
        got, t = None, time.time()
        while time.time() - t < 120:
            got = modal.Function.from_name(modal_app.APP_NAME, "info").remote()
            if got.get("version") == want["version"]:
                break
            time.sleep(6)                        # longer than info()'s scaledown_window: the old one stops
    except AuthError:
        status("failed", "Modal refused the token: check the token ID and secret")
        return 1
    except Exception as exc:
        status("failed", f"Setup failed: {type(exc).__name__}: {str(exc)[:200]}")
        return 1
    if not got or got.get("version") != want["version"]:
        status("failed", "The deployed solver still reports another version; press Connect again in a minute")
        return 1
    status("ready", "Connected. The first Simulate prepares the GPU programs and takes a few minutes longer",
           gpu=want["gpu"], version=want["version"], deployed=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
