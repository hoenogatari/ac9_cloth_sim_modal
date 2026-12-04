# SPDX-License-Identifier: GPL-3.0-or-later
"""Build the Cloud GPU release: the add-on for macOS (Apple Silicon) and Linux with the Modal client bundled.

    python3 tools/build_cloud_release.py --blender <blender executable> [--out dist]
    python3 tools/build_cloud_release.py --lock          # re-resolve the pinned wheels into cloud/wheels.lock.json

The Windows release (local NVIDIA GPU, newton and warp-lang wheels) is built as before by the release workflow;
this script leaves blender_manifest.toml as it is and writes the cloud build's manifest into a staging copy:
platforms macos-arm64 and linux-x64, the Modal client wheels for each, and the network permission.

Wheels come from PyPI and must match the sha256 recorded in cloud/wheels.lock.json.
"""
import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # the add-on folder
LOCK = ROOT / 'cloud' / 'wheels.lock.json'
PYTHON = '3.13'                                      # Blender 5.2's Python
REQUIREMENTS = ['modal==1.7.0', 'cbor2==5.9.0']      # cbor2 pinned: the newest one has no wheel for every platform
PLATFORMS = {                                        # Blender platform -> pip platform tag
    'macos-arm64': 'macosx_11_0_arm64',
    'linux-x64': 'manylinux_2_28_x86_64',
}
PERMISSIONS = {                                      # Blender allows at most 64 characters each
    'network': "Send simulation jobs to your Modal cloud GPU (Cloud GPU)",
    'files': "Import patterns, write simulation results to disk",
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def download(platform_tag, out, requirements):
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, '-m', 'pip', 'download', '-q', '--only-binary=:all:', '--no-cache-dir',
                    '--platform', platform_tag, '--python-version', PYTHON, '--implementation', 'cp',
                    '-d', str(out), *requirements], check=True)
    return sorted(p for p in out.iterdir() if p.suffix == '.whl')


def make_lock():
    lock = {'python': PYTHON, 'requirements': REQUIREMENTS, 'platforms': {}}
    with tempfile.TemporaryDirectory() as tmp:
        for name, tag in PLATFORMS.items():
            wheels = download(tag, Path(tmp) / name, REQUIREMENTS)
            lock['platforms'][name] = {w.name: sha256(w) for w in wheels}
            print(f"{name}: {len(wheels)} wheels")
    LOCK.write_text(json.dumps(lock, indent=1) + '\n', encoding='utf-8')
    print(f"wrote {LOCK}")


def fetch_locked(wheels_dir):
    """Every wheel of the lock into wheels_dir, checked against its sha256. Returns {platform: [file names]}."""
    lock = json.loads(LOCK.read_text(encoding='utf-8'))
    out = {}
    for name, files in lock['platforms'].items():
        pins = sorted({'=='.join(re.match(r'([^-]+)-([^-]+)-', f).groups()) for f in files})
        with tempfile.TemporaryDirectory() as tmp:
            got = {w.name: w for w in download(PLATFORMS[name], Path(tmp), ['--no-deps', *pins])}
            for f, digest in files.items():
                if f not in got:
                    raise SystemExit(f"{name}: {f} was not downloaded")
                if sha256(got[f]) != digest:
                    raise SystemExit(f"{name}: {f} does not match its sha256 in the lock")
                shutil.copy2(got[f], wheels_dir / f)
        out[name] = sorted(files)
    return out


def manifest(text, wheels):
    """The cloud build's manifest from the add-on's: platforms, wheels and permissions replaced."""
    text = re.sub(r'(?m)^platforms = \[[^\]]*\]', 'platforms = ' + json.dumps(sorted(PLATFORMS)), text)
    names = sorted({f for files in wheels.values() for f in files})
    block = 'wheels = [\n' + ''.join(f'  "./wheels/{n}",\n' for n in names) + ']'
    text = re.sub(r'(?ms)^wheels = \[.*?\]', block, text)
    text = re.sub(r'(?ms)^\[permissions\].*?(?=^\[|\Z)', '', text)
    perms = '[permissions]\n' + ''.join(f'{k} = {json.dumps(v)}\n' for k, v in PERMISSIONS.items()) + '\n'
    return re.sub(r'(?m)^\[build\]', perms + '[build]', text, count=1)


def build(blender, out):
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp) / ROOT.name
        shutil.copytree(ROOT, stage, ignore=shutil.ignore_patterns('__pycache__', 'wheels', '*.zip'))
        (stage / 'wheels').mkdir()
        wheels = fetch_locked(stage / 'wheels')
        m = stage / 'blender_manifest.toml'
        m.write_text(manifest(m.read_text(encoding='utf-8'), wheels), encoding='utf-8')
        subprocess.run([blender, '--factory-startup', '--command', 'extension', 'build', '--split-platforms',
                        '--source-dir', str(stage), '--output-dir', str(out)], check=True)
    for z in sorted(out.glob('*.zip')):
        print(f"{z.name}  {z.stat().st_size / 1e6:.1f} MB  sha256 {sha256(z)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--lock', action='store_true', help="re-resolve the pinned wheels into the lock file")
    ap.add_argument('--blender', help="the Blender executable that builds the extension")
    ap.add_argument('--out', default='dist')
    a = ap.parse_args()
    if a.lock:
        make_lock()
    elif a.blender:
        build(a.blender, a.out)
    else:
        ap.error('--blender or --lock')


if __name__ == '__main__':
    main()
