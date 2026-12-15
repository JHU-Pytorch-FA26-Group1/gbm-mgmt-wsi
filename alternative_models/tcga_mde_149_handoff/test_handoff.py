"""User-run synthetic/mocked checks; no real processes are signalled."""
import importlib
import json
import os
from pathlib import Path
import signal
import sys
import tempfile
import unittest
from unittest.mock import patch
import gpu_handoff as h
from inputs import put,sha
from swin_inputs import activate_source


class HandoffChecks(unittest.TestCase):
    def test_pid_reuse_never_signals_replacement(self):
        record=dict(pid=123,start='old')
        with patch.object(h.os,'pidfd_open',return_value=7),patch.object(h.os,'close'),\
             patch.object(h,'same',return_value=False),patch.object(h.signal,'pidfd_send_signal') as send:
            self.assertFalse(h.signal_exact(record,signal.SIGSTOP))
            send.assert_not_called()

    def test_only_this_authorized_worker_can_exempt_stopped_process(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'handoff.json'
            trainer=dict(pid=12,start='x',state='T')
            worker=dict(pid=os.getpid(),start='w')
            state=dict(namespace={'fixture':True},restored=False,analysis_process=worker,
                controller=dict(pid=99,start='c'),script_sha256=sha(h.__file__),pause_intentions=[trainer])
            put(path,state)
            with patch.object(h,'namespace',return_value={'fixture':True}),\
                 patch.object(h,'same',return_value=True),patch.object(h,'proc',return_value=trainer):
                self.assertEqual(set(h.authorized_pauses(path)),{12})
                state['analysis_process']['pid']=os.getpid()+1;put(path,state)
                with self.assertRaises(ValueError):h.authorized_pauses(path)

    def test_an_active_trainer_cannot_be_exempted(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'handoff.json'
            state=dict(namespace={'fixture':True},restored=False,
                analysis_process=dict(pid=os.getpid(),start='w'),controller=dict(pid=99,start='c'),
                script_sha256=sha(h.__file__),pause_intentions=[dict(pid=12,start='t')])
            put(path,state)
            with patch.object(h,'namespace',return_value={'fixture':True}),patch.object(h,'same',return_value=True),\
                 patch.object(h,'proc',return_value=dict(pid=12,start='t',state='R')):
                with self.assertRaises(ValueError):h.authorized_pauses(path)

    def test_restore_resumes_children_before_coordinator_and_is_idempotent(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'handoff.json'
            records=[dict(pid=12,start='t',state='T'),dict(pid=13,start='d',state='T')]
            state=dict(namespace={'fixture':True},pause_intentions=records,restored=False)
            put(path,state);live={r['pid']:dict(r) for r in records};calls=[]
            def signal_fake(record,sig):
                calls.append((record['pid'],sig));live[record['pid']]['state']='S';return True
            with patch.object(h,'namespace',return_value={'fixture':True}),patch.object(h,'same',return_value=True),\
                 patch.object(h,'proc',side_effect=lambda pid:live[pid]),patch.object(h,'stop_analysis'),\
                 patch.object(h,'signal_exact',side_effect=signal_fake):
                r=h.restore(path);h.restore(path)
            self.assertTrue(r['trainer_resumed_same_pid_and_start'])
            self.assertEqual(calls,[(13,signal.SIGCONT),(12,signal.SIGCONT)])

    def test_different_workspace_namespace_refuses_restore(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'handoff.json';put(path,dict(namespace={'other':True},restored=False))
            with patch.object(h,'namespace',return_value={'fixture':True}),patch.object(h,'signal_exact') as send:
                with self.assertRaises(ValueError):h.restore(path)
                send.assert_not_called()

    def test_switching_fold_sources_reloads_engine_and_loader(self):
        names=lambda n:n in ('loader','common','training','alternative_models') or n.startswith(('training.','alternative_models.'))
        old_modules={n:m for n,m in sys.modules.items() if names(n)}
        old_path=list(sys.path)
        try:
            with tempfile.TemporaryDirectory(prefix='tcga-cache-source-fixture-') as td:
                roots=[Path(td)/'a',Path(td)/'b']
                for i,root in enumerate(roots):
                    (root/'alternative_models').mkdir(parents=True)
                    (root/'alternative_models/__init__.py').write_text('')
                    (root/'alternative_models/engine.py').write_text(f'FOLD={i}\n')
                    (root/'data_prep').mkdir()
                    (root/'data_prep/loader.py').write_text(f'FOLD={i}\n')
                for i,root in enumerate(roots):
                    activate_source(root)
                    self.assertEqual(importlib.import_module('alternative_models.engine').FOLD,i)
                    self.assertEqual(importlib.import_module('loader').FOLD,i)
        finally:
            for name in list(sys.modules):
                if names(name):del sys.modules[name]
            sys.modules.update(old_modules);sys.path[:]=old_path


if __name__=='__main__':
    unittest.main(verbosity=2)
