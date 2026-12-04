import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import switch as s
import worker as w

class Fixture(unittest.TestCase):
    def setup_files(self,base):
        root=base/'experiments/alternative-models'/s.TAG;root.mkdir(parents=True)
        manifest=root/'manifest/manifest.json'
        s.atomic(manifest,dict(protocol='he-mixed-cohort-cptac65-holdout-v1',cptac_test_patients=54,
            cptac_development_patients=29,tcga_development_patients=151,input_signature='unchanged',
            training={'batch_size':128}))
        python=base/'alternative-models-training-env/bin/python';python.parent.mkdir(parents=True);python.touch()
        (root/'initial.pt').write_bytes(b'initial weights')
        (root/'inner-selection/macenko/inner-frozen').mkdir(parents=True)
        (root/'inner-selection/macenko/inner-frozen/progress.pt').write_bytes(b'model optimizer rng next-batch')
        return root
    def fake_call(self,seen,fail_submit=False):
        def call(args,check=True,timeout=60):
            args=list(map(str,args));seen.append(args)
            if args[0]=='git' and args[-1]=='HEAD' and 'rev-parse' in args:
                return subprocess.CompletedProcess(args,0,s.COMMIT+'\n','')
            if 'submit' in args and fail_submit:return subprocess.CompletedProcess(args,1,'','quota error')
            return subprocess.CompletedProcess(args,0,'ok\n','')
        return call
    def statuses(self):
        queries=[]
        def describe(name):
            queries.append(name)
            if name!=s.FULL:return None
            full_queries=queries.count(s.FULL)
            return dict(name=name,phase='pending' if full_queries==1 else 'stopped',
                requested_gpu=1.,allocated_gpu=0.,describe='actual state')
        return describe
    def test_pending_full_is_suspended_and_half_submitted_with_same_checkpoints(self):
        with TemporaryDirectory() as temp:
            base=Path(temp);root=self.setup_files(base);before=s.checkpoint_inventory(root);manifest=s.sha(root/'manifest/manifest.json')
            seen=[]
            with patch.object(s,'call',side_effect=self.fake_call(seen)),patch.object(s,'describe',side_effect=self.statuses()),\
                 patch.object(s.subprocess,'run',return_value=subprocess.CompletedProcess([],0)):
                s.switch(base)
            self.assertEqual(before,s.checkpoint_inventory(root));self.assertEqual(manifest,s.sha(root/'manifest/manifest.json'))
            stop=[a for a in seen if 'suspend' in a and '--help' not in a]
            self.assertEqual(len(stop),1);self.assertIn(s.FULL,stop[0])
            submit=[a for a in seen if 'submit' in a][0]
            self.assertEqual(submit[submit.index('--gpu-portion-request')+1],'0.5')
            self.assertNotIn('mgmt-he-patch-convnext-v2-t-workers0-half-return',' '.join(sum(seen,[])))
            record=json.loads((root/'current-allocation.json').read_text())
            self.assertEqual(record['gpu_request'],.5);self.assertEqual(record['code_commit'],s.COMMIT)
            self.assertEqual(json.loads((Path(record['record'])/'preserved-checkpoints.json').read_text()),before)
    def test_existing_half_request_prevents_duplicate_and_suspension(self):
        with TemporaryDirectory() as temp:
            base=Path(temp);self.setup_files(base);seen=[]
            def described(name):return dict(phase='running',requested_gpu=.5,allocated_gpu=.5) if name==s.HALF else None
            with patch.object(s,'call',side_effect=self.fake_call(seen)),patch.object(s,'describe',side_effect=described),\
                 patch.object(s.subprocess,'run',return_value=subprocess.CompletedProcess([],0)):
                s.switch(base)
            self.assertFalse(any('submit' in a for a in seen));self.assertFalse(any('suspend' in a and '--help' not in a for a in seen))
    def test_submission_failure_keeps_all_committed_weights_and_manifest(self):
        with TemporaryDirectory() as temp:
            base=Path(temp);root=self.setup_files(base);before=s.checkpoint_inventory(root);seen=[]
            with patch.object(s,'call',side_effect=self.fake_call(seen,True)),patch.object(s,'describe',side_effect=self.statuses()),\
                 patch.object(s.subprocess,'run',return_value=subprocess.CompletedProcess([],0)):
                with self.assertRaisesRegex(RuntimeError,'saved data preserved'):s.switch(base)
            self.assertEqual(before,s.checkpoint_inventory(root));self.assertFalse((root/'current-allocation.json').exists())
    def test_wrong_manifest_is_rejected_before_scheduler_changes(self):
        with TemporaryDirectory() as temp:
            base=Path(temp);root=self.setup_files(base);m=root/'manifest/manifest.json';data=json.loads(m.read_text());data['cptac_test_patients']=55;s.atomic(m,data)
            seen=[]
            with patch.object(s,'call',side_effect=self.fake_call(seen)):
                with self.assertRaisesRegex(ValueError,'manifest'):s.switch(base)
            self.assertFalse(any(a[0]=='runai' for a in seen))

class ResourceWorker(unittest.TestCase):
    setup_files=Fixture.setup_files
    def record(self,base):
        root=self.setup_files(base);record=root/'runai/resource-half';record.mkdir(parents=True)
        for name in ['switch.py','worker.py']:(record/name).write_bytes(Path(__file__).with_name(name).read_bytes())
        plan=dict(root=str(root),manifest_sha256=s.sha(root/'manifest/manifest.json'),gpu_request=.5,
            control_sha256={name:s.sha(record/name) for name in ['switch.py','worker.py']})
        s.atomic(record/'allocation.json',plan)
        return root,record,plan
    def test_old_benchmark_is_preserved_while_scientific_phase_stays_unchanged(self):
        with TemporaryDirectory() as temp:
            root,record,plan=self.record(Path(temp));benchmark=root/'benchmark';benchmark.mkdir()
            (benchmark/'summary.json').write_text('{"rate":100,"valid_for_results":false}')
            (root/'runtime_forecast.json').write_text('{"seconds":123}')
            before=s.checkpoint_inventory(root);old=(benchmark/'summary.json').read_bytes()
            w.prepare_resource_run(record)
            self.assertFalse(benchmark.exists());self.assertEqual((record/'previous-allocation-benchmark/summary.json').read_bytes(),old)
            self.assertTrue((record/'benchmark-archive.json').exists())
            self.assertEqual(before,s.checkpoint_inventory(root));self.assertEqual((record/'previous-runtime_forecast.json').read_text(),'{"seconds":123}')
    def test_active_scientific_lock_blocks_benchmark_changes(self):
        import fcntl
        with TemporaryDirectory() as temp:
            root,record,plan=self.record(Path(temp));benchmark=root/'benchmark';benchmark.mkdir()
            with (root/'run.lock').open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                with self.assertRaises(BlockingIOError):w.prepare_resource_run(record)
            self.assertTrue(benchmark.exists());self.assertFalse((record/'previous-allocation-benchmark').exists())
    def test_hardware_request_is_corrected_without_changing_scientific_state(self):
        with TemporaryDirectory() as temp:
            root,record,plan=self.record(Path(temp));before=s.checkpoint_inventory(root)
            original=dict(gpu='RTX',visible_memory_GiB=50,gpu_request=1.0,cuda='12.8',batch_size=128)
            s.atomic(root/'hardware.json',original);manifest=s.sha(root/'manifest/manifest.json')
            self.assertTrue(w.correct_hardware(record,plan,0));after=json.loads((root/'hardware.json').read_text())
            self.assertEqual(after['gpu_request'],.5);self.assertEqual(after['original_code_declared_gpu_request'],1.)
            self.assertEqual(after['gpu'],original['gpu']);self.assertEqual(after['batch_size'],128)
            self.assertEqual(before,s.checkpoint_inventory(root));self.assertEqual(manifest,s.sha(root/'manifest/manifest.json'))
            self.assertEqual(json.loads((record/'hardware-before-resource-correction.json').read_text()),original)
            self.assertTrue(w.correct_hardware(record,plan,0))
    def test_stale_hardware_file_is_not_mistaken_for_current_worker(self):
        with TemporaryDirectory() as temp:
            root,record,plan=self.record(Path(temp));s.atomic(root/'hardware.json',{'gpu_request':1})
            self.assertFalse(w.correct_hardware(record,plan,10**30))
            self.assertEqual(json.loads((root/'hardware.json').read_text()),{'gpu_request':1})

class Parsing(unittest.TestCase):
    def test_pending_zero_gpu_is_not_released_until_terminal(self):
        self.assertFalse(s.released(dict(phase='pending',allocated_gpu=0)))
        self.assertFalse(s.released(dict(phase='stopped',allocated_gpu=.5)))
        self.assertTrue(s.released(dict(phase='stopped',allocated_gpu=0)))
    def test_actual_describe_format_and_auth_failure(self):
        text='Name: job\nPhase: Pending\nGPU Compute           1.00                    0.00\n'
        with patch.object(s,'call',return_value=subprocess.CompletedProcess([],0,text,'')):
            result=s.describe(s.FULL);self.assertEqual(result['allocated_gpu'],0);self.assertEqual(result['requested_gpu'],1)
        with patch.object(s,'call',return_value=subprocess.CompletedProcess([],1,'','token expired')):
            with self.assertRaisesRegex(RuntimeError,'token expired'):s.describe(s.FULL)

if __name__=='__main__':unittest.main()
