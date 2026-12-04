"""Owned startup barriers: cancellation, transfer, errors and UI non-waiting."""
import importlib
import ast
from pathlib import Path
import sys
import threading
import time
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
PKG='_session_acquire_tests'
for name,path in [(PKG,ROOT),(PKG+'.core',ROOT/'core'),(PKG+'.solver',ROOT/'solver')]:
    module=ModuleType(name);module.__path__=[str(path)];sys.modules[name]=module
C=importlib.import_module(PKG+'.core.session_acquire')


class Resource:
    def __init__(self):
        self.closed=0;self.killed=0;self.cleaned=0;self.waits=0
        self.process=NS(kill=self.kill,wait=self.wait)
    def close(self):self.closed+=1
    def kill(self):self.killed+=1
    def wait(self):self.waits+=1
    def cleanup(self):self.cleaned+=1;return True


class AcquisitionTests(unittest.TestCase):
    def start(self,factory):
        task=C.Acquisition('generation',factory);task.start()
        self.addCleanup(lambda:(task.cancel(),task.thread.join(3)) if task.thread.ident else None)
        return task
    def test_blocked_spawn_never_blocks_request_or_following_input(self):
        entered=threading.Event();release=threading.Event();resource=Resource();events=[]
        def spawn():
            entered.set();release.wait(3);events.append('spawn');return dict(session=resource,owned=True)
        task=self.start(spawn)
        self.assertTrue(entered.wait(1));self.assertIsNone(task.take())
        events.append('input');self.assertEqual(events,['input'])
        release.set();self.assertTrue(task.done.wait(1))
        self.assertIs(task.take()['session'],resource);self.assertIsNone(task.take())
        task.cancel();task.thread.join(1)
        self.assertEqual(events,['input','spawn']);self.assertEqual(resource.killed,0)
    def test_cancel_during_spawn_disposes_late_child_without_any_ui_poll(self):
        entered=threading.Event();release=threading.Event();resource=Resource()
        def spawn():
            entered.set();release.wait(3);return dict(session=resource,owned=True)
        task=self.start(spawn);self.assertTrue(entered.wait(1));task.cancel()
        self.assertFalse(task.retired());release.set();task.thread.join(1)
        self.assertTrue(task.retired());self.assertIsNone(task.take())
        self.assertEqual((resource.killed,resource.cleaned),(1,1))
    def test_cancel_ready_before_transfer_disposes_exactly_once(self):
        resource=Resource();task=self.start(lambda:dict(session=resource,owned=True))
        self.assertTrue(task.done.wait(1));task.cancel();task.thread.join(1)
        self.assertIsNone(task.take());self.assertEqual(resource.killed,1)
    def test_borrowed_session_is_never_disposed_by_cancel(self):
        resource=Resource();task=self.start(lambda:dict(session=resource,owned=False))
        self.assertTrue(task.done.wait(1));task.cancel();task.thread.join(1)
        self.assertEqual(resource.killed,0)
    def test_thread_start_failure_is_a_completed_error(self):
        with patch.object(C.threading.Thread,'start',side_effect=RuntimeError('thread limit')):
            task=C.Acquisition('g',lambda:self.fail('must not run'));task.start()
        self.assertTrue(task.retired());self.assertIsInstance(task.error,RuntimeError)
    def test_spawn_failure_has_no_transfer(self):
        def fail():raise OSError('CreateProcess failed')
        task=self.start(fail);self.assertTrue(task.done.wait(1))
        self.assertIsNone(task.take());self.assertIsInstance(task.error,OSError)
    def test_dispose_retries_close_failure_and_still_kills(self):
        resource=Resource();count=[0]
        def close():
            count[0]+=1
            if count[0]==1:raise OSError('close')
        resource.close=close;C.dispose(resource)
        self.assertEqual(resource.killed,2);self.assertEqual(resource.cleaned,1)


class RendezvousTests(unittest.TestCase):
    def setUp(self):
        module=ModuleType(PKG+'.distribution')
        module.worker_blocked=lambda:False
        module.runtime_environment_snapshot=lambda:None
        module.apply_runtime_environment=lambda p,e,s:e
        module.runtime_environment=lambda p,e:e
        sys.modules[module.__name__]=module
        tree=ast.parse((ROOT/'dress.py').read_text(encoding='utf8'))
        names={'_session_request','_session_acquired','_session_get','_session_pending_collect',
               '_session_invalidate','retired_running','_session_prepare','_session_reserve'}
        self.scope=dict(__package__=PKG,_session_acquire=C,_LIVE_SESSION=None,_SESSION_ACQUIRE=None,
            _SESSION_ACQUIRE_RETIRED=[],_STANDBY={'proc':None,'used':time.time()},
            _PREPARED=NS(candidate=None),_legacy_retired_running=lambda:False,
            reap_retired=lambda:None,_gpu_free_mb=lambda:10000,_PRELOAD={},
            _SESSION_FOREGROUND=False,_SESSION_WARM_FAILURE=None,_SESSION_PRELOAD_OBSERVED=None,STANDBY_IDLE_S=900,
            STANDBY_MIN_FREE_MB=1024,time=time,json=__import__('json'),
            _session_snapshot=lambda ctx:{'scene':1},_prepared_automatic=lambda ctx:None)
        exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names],
                                type_ignores=[]),'<actual dress acquisition>','exec'),self.scope)
        def end():
            self.scope['_session_invalidate']();self.scope['_LIVE_SESSION']=None
        self.scope['_session_end']=end
        self.scope['_prepared_end']=lambda *a:None
        self.addCleanup(self.cleanup)
    def cleanup(self):
        self.scope['_session_invalidate']()
        for task in self.scope['_SESSION_ACQUIRE_RETIRED']:
            if task.thread.ident:task.thread.join(2)
    def poll(self,callback,timeout=2):
        end=time.monotonic()+timeout
        while time.monotonic()<end:
            result=callback()
            if result is not None:return result
            time.sleep(.01)
        self.fail('acquisition did not complete')
    def test_warm_start_and_foreground_share_one_spawn(self):
        entered=threading.Event();release=threading.Event();spawns=[]
        class Session(Resource):
            def __init__(self,*a):
                super().__init__();self.lease=None;spawns.append(self);entered.set();release.wait(2)
            def compatible(self,*a):return True
            def status(self):return {'phase':'idle'}
        with patch.object(C,'warm_args',return_value=('python',{},'warm')),patch.object(C.live_session,'Session',Session):
            self.scope['_session_prepare'](None);self.assertTrue(entered.wait(1))
            get=lambda:self.scope['_session_get']('python',{},'actual')
            self.assertIsNone(get());self.assertEqual(len(spawns),1)
            release.set();session=self.poll(get)
            self.assertIs(session,spawns[0]);self.assertEqual(len(spawns),1)
    def test_cancelled_acquisition_fences_other_spawn_routes_until_disposal(self):
        entered=threading.Event();release=threading.Event();resource=Resource()
        def factory():entered.set();release.wait(2);return dict(session=resource,owned=True)
        self.scope['_session_request']('old',factory);self.assertTrue(entered.wait(1))
        self.scope['_session_invalidate']()
        self.assertTrue(self.scope['retired_running']())
        self.assertFalse(self.scope['_session_request']('new',lambda:self.fail('overlapping spawn')))
        release.set()
        self.poll(lambda:True if not self.scope['retired_running']() else None)
        self.assertEqual(resource.killed,1)
    def test_guard_denial_never_becomes_fallback_permission(self):
        with patch.object(C,'acquire',side_effect=C.GuardDenied('locked')):
            self.scope['_session_get']('python',{},'actual')
            self.assertTrue(self.scope['_SESSION_ACQUIRE'].done.wait(1))
            self.assertIsNone(self.scope['_session_get']('python',{},'actual'))
            self.assertEqual(self.scope['_PRELOAD']['state'],'failed')
    def test_gpu_two_session_threshold_is_preserved(self):
        session=NS(compatible=lambda *a:True,status=lambda:{'phase':'idle'})
        for free,expected in [(1023,False),(1536,False),(2048,True),(None,True)]:
            row=C.acquire(('python',{},'cfg'),session,lambda:free,1024)
            self.assertEqual(row['allow_prepared'],expected)

    def active(self):
        entered=threading.Event();release=threading.Event();resource=Resource()
        def factory():entered.set();release.wait(2);return dict(session=resource,owned=True)
        self.scope['_session_request']('active',factory)
        self.assertTrue(entered.wait(1))
        self.addCleanup(release.set)
        return release,resource

    def test_direct_cold_invalidates_active_acquisition_before_start(self):
        import os,subprocess,tempfile
        release,resource=self.active();spawned=[]
        tree=ast.parse((ROOT/'dress.py').read_text(encoding='utf8'))
        operator=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='AC9_OT_SimDress')
        stage=next(n for n in operator.body if isinstance(n,ast.FunctionDef) and n.name=='_next_stage')
        launch=next(n for n in ast.walk(stage) if isinstance(n,ast.FunctionDef) and n.name=='launch')
        with tempfile.TemporaryDirectory() as area:
            with open(os.path.join(area,'solver_stdout.txt'),'w') as stream:
                process=object()
                def spawn(*a,**kw):spawned.append(1);return process
                self.scope.update(self=NS(python='python',log=stream,_native_io=None),os=os,d=area,
                    subprocess=subprocess,env={},args=[],RUN_STAGES='fixture-worker',_trace=lambda *a,**kw:None,
                    _prepared_candidate=NS(OwnedProcess=spawn),
                    cloud_ui=NS(solver_command=lambda python,script,args:[python,script,*args]))
                # The post-spawn trace reads pid.
                process=NS(pid=123)
                exec(compile(ast.Module(body=[launch],type_ignores=[]),'<actual cold entry>','exec'),self.scope)
                self.assertIsNone(self.scope['launch']());self.assertEqual(spawned,[])
                release.set();self.poll(lambda:True if not self.scope['retired_running']() else None)
                self.assertIs(self.scope['launch'](),process)
                self.assertEqual((len(spawned),resource.killed),(1,1))

    def test_prepared_keep_session_invalidates_untransferred_acquisition(self):
        release,resource=self.active()
        tree=ast.parse((ROOT/'dress.py').read_text(encoding='utf8'))
        fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='_prepared_offer')
        self.scope.update(standby_end=lambda **kw:None,AC9_OT_SimDress=NS(running=lambda:False),
                          _prepared_candidate=NS(Candidate=lambda *a,**k:self.fail('overlap')))
        exec(compile(ast.Module(body=[fn],type_ignores=[]),'<actual prepared entry>','exec'),self.scope)
        self.assertFalse(self.scope['_prepared_offer']('python',{},'idx','avatar','cfg',keep_session=True))
        release.set();self.poll(lambda:True if not self.scope['retired_running']() else None)
        self.assertEqual(resource.killed,1)


if __name__=='__main__':unittest.main()
