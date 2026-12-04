# SPDX-License-Identifier: GPL-3.0-or-later
"""Cloud GPU runner (cloud/runner.py), no Blender and no network: what a job sends and how a failure is reported."""
import io
import json
import os
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'cloud'))
import runner  # noqa: E402

sys.path.pop(0)
import cloud  # noqa: E402  (the package: constants and the environment)


class Bundle(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name)
        self.job, self.solver, self.other = base / 'job', base / 'addon' / 'solver', base / 'elsewhere'
        for d in (self.job / 's1', self.job / 's2', self.solver / '__pycache__', self.other):
            d.mkdir(parents=True)
        for f in ('scene.idx.npz', 'avatar.npz', 'pattern.npz'):
            (self.job / f).write_bytes(b'x')
        (self.solver / 'run_stages.py').write_text('')
        (self.solver / '__pycache__' / 'run_stages.cpython-313.pyc').write_bytes(b'x')
        (self.other / 'attach.npz').write_bytes(b'x')
        (self.job / 's1' / 'config.json').write_text(json.dumps({'attach': {'file': str(self.other / 'attach.npz')}}))
        (self.job / 's2' / 'config.json').write_text(json.dumps({'start': str(self.job / 's1' / 'frames.npy')}))
        for stale in ('frames.npy', 'live.npy', 'progress.txt', 'run_log.json', 'stdout.txt'):
            (self.job / 's1' / stale).write_bytes(b'old run')

    def tearDown(self):
        self.tmp.cleanup()

    def names(self):
        stages = [str(self.job / 's1'), str(self.job / 's2')]
        data, n = runner.build_bundle(str(self.job), str(self.solver), stages, [str(self.job / 'scene.idx.npz')])
        with tarfile.open(fileobj=io.BytesIO(data), mode='r:gz') as tar:
            got = {'/' + m.name for m in tar.getmembers()}
        self.assertEqual(len(got), n)
        return got

    def test_inputs_at_their_absolute_paths(self):
        got = self.names()
        for f in ('scene.idx.npz', 'avatar.npz', 'pattern.npz', 's1/config.json', 's2/config.json'):
            self.assertIn(str(self.job / f), got)
        self.assertIn(str(self.solver / 'run_stages.py'), got)
        # a file a stage config points at outside the job folder (Continue reads the previous job's files)
        self.assertIn(str(self.other / 'attach.npz'), got)

    def test_previous_outputs_and_caches_stay_home(self):
        got = self.names()
        for stale in ('frames.npy', 'live.npy', 'progress.txt', 'run_log.json', 'stdout.txt'):
            # not even when the next stage's config names it (s2 reads s1/frames.npy: written by this run)
            self.assertNotIn(str(self.job / 's1' / stale), got)
        self.assertFalse(any('__pycache__' in g for g in got))


class Failure(unittest.TestCase):
    def test_reason_goes_to_the_first_unfinished_stage(self):
        with tempfile.TemporaryDirectory() as tmp:
            s1, s2, s3 = (os.path.join(tmp, s) for s in ('s1', 's2', 's3'))
            for s in (s1, s2, s3):
                os.mkdir(s)
            Path(s1, 'frames.npy').write_bytes(b'x')
            Path(s1, 'run_log.json').write_text(json.dumps({'t_total': 3}))
            runner._note_failure([s1, s2, s3], 'Cloud GPU: test reason')
            self.assertNotIn('error', json.loads(Path(s1, 'run_log.json').read_text()))
            self.assertEqual(json.loads(Path(s2, 'run_log.json').read_text())['error'], 'Cloud GPU: test reason')
            self.assertFalse(Path(s3, 'run_log.json').exists())

    def test_a_stage_own_error_is_kept(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, 'run_log.json').write_text(json.dumps({'error': 'stopped at frame 4'}))
            runner._note_failure([tmp], 'Cloud GPU: other')
            self.assertEqual(json.loads(Path(tmp, 'run_log.json').read_text())['error'], 'stopped at frame 4')


class Relay(unittest.TestCase):
    """Blender -> GPU during a run: what one watch pass forwards (a fake queue stands in for Modal's)."""

    class Queue:
        def __init__(self):
            self.sent = []

        def put(self, msg, partition=None):
            self.sent.append((partition, msg[0], os.path.basename(msg[1]) if len(msg) > 1 else None))

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.job = self.tmp.name
        self.q = self.Queue()
        self.m = runner.Mirror(self.job, self.q, 'job1')

    def tearDown(self):
        self.tmp.cleanup()

    def tick(self):
        """One pass of Mirror.watch(): its first wait says 'go on', the second 'stopped'."""
        self.q.sent.clear()
        waits = iter((False, True))
        self.m.stopped = type('Once', (), {'wait': lambda _self, timeout=None: next(waits)})()
        self.m.watch()
        return [(k, n) for _p, k, n in self.q.sent]

    def test_a_drag_and_its_release_reach_the_gpu(self):
        grab = os.path.join(self.job, 'grab.json')
        Path(grab + '.tmp').write_text('{}')     # a writer's temp file: never forwarded
        os.replace(grab + '.tmp', grab)
        self.assertEqual(self.tick(), [('file', 'grab.json')])
        os.remove(grab)                           # the drag ends
        self.assertEqual(self.tick(), [('gone', 'grab.json')])
        self.assertTrue(all(p == 'job1' for p, _k, _n in self.q.sent))

    def test_what_the_gpu_sent_is_not_sent_back(self):
        live = os.path.join(self.job, 'live.npy')
        self.m.write(live, b'frame 1')
        self.assertEqual(self.tick(), [])
        self.m.remove(live)
        self.assertEqual(self.tick(), [])
        Path(live).write_bytes(b'made by someone else')   # then made and removed by another writer: theirs
        self.assertEqual(self.tick(), [('file', 'live.npy')])
        os.remove(live)
        self.assertEqual(self.tick(), [('gone', 'live.npy')])


class Environment(unittest.TestCase):
    def test_token_only_when_both_parts_are_given(self):
        self.assertNotIn('MODAL_TOKEN_ID', cloud.environment('ak-1', '', 'L4'))
        env = cloud.environment(' ak-1 ', ' as-2 ', 'L4')
        self.assertEqual((env['MODAL_TOKEN_ID'], env['MODAL_TOKEN_SECRET'], env['AC9_MODAL_GPU']), ('ak-1', 'as-2', 'L4'))

    def test_the_token_never_reaches_the_gpu(self):
        local = dict(MODAL_TOKEN_ID='ak-1', MODAL_TOKEN_SECRET='as-2', AC9_MODAL_GPU='L4', NEWTON_VBD_X='1',
                     AC9_DRESS='1', AC9_OWNED_SOLVER_JOB='x')
        sent = {k for k in local if k.startswith(runner.FORWARD_PREFIXES) and k not in runner.LOCAL_ONLY}
        self.assertEqual(sent, {'NEWTON_VBD_X', 'AC9_DRESS'})


if __name__ == '__main__':
    unittest.main()
