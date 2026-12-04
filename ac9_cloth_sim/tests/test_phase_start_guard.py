"""Exercise the direct PHASE launch and the real polling branch without Blender or a subprocess."""
import ast
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace
from unittest.mock import patch
import uuid


class EnteredProgress(Exception):
    """The polling code has completed its launch checks and entered normal progress reporting."""


class Phase:
    mode = 'PHASE'
    python = 'fixture-python'

    def _advance_prepared(self, context):
        return False

    def _garment(self, context):
        raise EnteredProgress


def run(source, denial):
    tree = ast.parse(source)
    operator = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'AC9_OT_SimDress')
    methods = [n for n in operator.body if isinstance(n, ast.FunctionDef) and n.name in ('_next_stage', '_poll')]
    assert len(methods) == 2
    pkg = 'phase_guard_fixture'
    modules = {name: ModuleType(name) for name in (pkg, pkg+'.distribution', pkg+'.solver', pkg+'.solver.runtime_guard')}
    runtime = modules[pkg+'.distribution']
    locked = True
    spawned = []

    def gate(where):
        if locked and denial == where:
            raise RuntimeError('Runtime guard denied this fixture launch')

    def environment(python, env):
        gate('runtime_environment')
        return env

    def spawn(*args, **kwargs):
        spawned.append(SimpleNamespace(pid=1234))
        return spawned[-1]

    runtime.worker_blocked = lambda: locked and denial == 'worker_blocked'
    runtime.runtime_environment = environment
    modules[pkg+'.solver.runtime_guard'].before_launch = lambda env: gate('before_launch')
    scope = dict(__package__=pkg, os=os, Path=Path, uuid=uuid, subprocess=subprocess,
                 RUN_STAGES='fixture-runner', _PRELOAD={}, _trace=lambda *a, **kw: None,
                 solver_process_env=lambda *a: {}, retired_running=lambda: False,_session_invalidate=lambda:None,
                 reap_retired=lambda: None, _prepared_end=lambda *a: None,
                 _standby_take=lambda *a: None, _prepared_candidate=SimpleNamespace(OwnedProcess=spawn),
                 # the local-GPU command line (Cloud GPU off): python script args
                 cloud_ui=SimpleNamespace(solver_command=lambda python, script, args: [python, script, *args]))
    exec(compile(ast.Module(body=methods, type_ignores=[]), 'dress.py', 'exec'), scope)
    ctx = SimpleNamespace(scene=SimpleNamespace(ac9_cloth_sim=SimpleNamespace()))
    with tempfile.TemporaryDirectory() as root, patch.dict(sys.modules, modules):
        op = Phase()
        op.info = {'dir': root, 'stages': [{}]}
        try:
            scope['_next_stage'](op)
            assert op.proc is None and callable(op._deferred_start), 'initial denial dropped the start request'
            for _ in range(2):
                scope['_poll'](op, ctx)
                assert op.proc is None and callable(op._deferred_start)
            assert not spawned
            locked = False
            progress = 0
            for _ in range(2):
                try:
                    scope['_poll'](op, ctx)
                except EnteredProgress:
                    progress += 1
            assert len(spawned) == 1 and op.proc is spawned[0] and op._deferred_start is None
            assert progress == 2
        finally:
            op.log.close()
    return dict(denial=denial, pending_while_denied=True, entered_progress_while_denied=0,
                spawns_while_denied=0, spawns_after_release=len(spawned))


import unittest

class PhaseGuardTests(unittest.TestCase):
    def test_denial_stays_pending_and_launches_once_after_release(self):
        source = (Path(__file__).resolve().parents[1]/'dress.py').read_text(encoding='utf8')
        for reason in ('before_launch', 'runtime_environment', 'worker_blocked'):
            with self.subTest(reason=reason):
                row = run(source, reason)
                self.assertEqual(row['spawns_while_denied'], 0)
                self.assertEqual(row['spawns_after_release'], 1)

if __name__ == '__main__':
    unittest.main()
