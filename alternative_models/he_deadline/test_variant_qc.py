import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from alternative_models.he_deadline import catalog,variant_qc as v
from alternative_models.patch_level import protocol as p

class Discovery(unittest.TestCase):
    def test_receipt_outside_generation_tree_is_found(self):
        with TemporaryDirectory() as temp:
            base=Path(temp);folder=base/'experiments/old-qc/shard-0';folder.mkdir(parents=True)
            (folder/'accepted.csv').write_text('accepted')
            p.atomic_json(folder/'receipt.json',dict(complete=True,protocol='synthetic-light-v4',manifest_sha256='fixed'))
            self.assertEqual(v.discover([base/'GBM_MGMT']),[])
            rows=v.discover([base/'GBM_MGMT',base/'experiments',base/'experiments'])
            self.assertEqual(len(rows),1);self.assertEqual(rows[0][0],folder/'accepted.csv')
    def test_relocated_batch_string_does_not_discard_exact_receipt(self):
        from alternative_models.he_deadline.test_deadline import VariantLineage
        fixture=VariantLineage()
        with TemporaryDirectory() as temp,patch.object(catalog,'BATCHES',{'A':('a',1,'A','resize')}):
            args=fixture.fixture(Path(temp))
            for receipt in args[0].glob('qc/*/receipt.json'):
                record=json.loads(receipt.read_text());record['batch']='/old/mount/now-moved'
                p.atomic_json(receipt,record)
            rows,_,_=catalog.variant_catalog(*args,{})
            self.assertEqual(len(rows),2)
    def test_missing_qc_is_completed_then_all_lineage_checks_still_run(self):
        from alternative_models.he_deadline.test_deadline import VariantLineage
        fixture=VariantLineage()
        with TemporaryDirectory() as temp,patch.object(catalog,'BATCHES',{'A':('a',1,'A','resize')}):
            args=fixture.fixture(Path(temp));root=args[0];expected=[]
            for receipt in root.glob('qc/*/receipt.json'):
                record=json.loads(receipt.read_text());expected.append((receipt.parent/'accepted.csv',receipt,record))
            expected.sort(key=lambda x:x[2]['shard'])
            class Manager:
                def __init__(self):self.calls=[]
                def discover(self):return []
                def complete(self,tag,batch,shard):self.calls.append((tag,shard));return expected[shard]
                def policy_check(self,record):pass
            manager=Manager();rows,_,_=catalog.variant_catalog(*args,{},manager)
            self.assertEqual(len(rows),2);self.assertEqual(manager.calls,[('A',0),('A',1)])
            # A completed QC receipt never licenses a held-out ancestor.
            args[3]['P']='test'
            with self.assertRaisesRegex(ValueError,'validation/test'):catalog.variant_catalog(*args,{},manager)

class Completion(unittest.TestCase):
    def manager(self,base):
        folder=base/'GBM_MGMT/hismmdm-pilot/half-B-fold-0-matched-32000/templates';folder.mkdir(parents=True)
        ref=dict(complete=True,protocol='synthetic-light-v4',effective_policy={'blur_reject_below':10},
                 runtime={'python':'pinned'},parent_policy_sha256='policy',tiling_sha256='tiling')
        p.atomic_json(folder/'shard-0-light-qc-v4-receipt.json',ref)
        return v.QCManager(base)
    def test_cpu_only_completion_uses_exact_command_and_reuses_receipt(self):
        with TemporaryDirectory() as temp:
            base=Path(temp);manager=self.manager(base)
            python=base/'patch-env/bin/python';python.parent.mkdir(parents=True);python.touch()
            code=base/'frozen-qc';script=base/'recorded-qc.py';calls=[]
            def run(command,env,stdout,stderr):
                calls.append(command);out=Path(command[command.index('--out')+1]);out.mkdir(parents=True)
                (out/'accepted.csv').write_text('fixed CSV')
                p.atomic_json(out/'receipt.json',dict(manager.reference,manifest_sha256='fixed',
                    output_sha256={'accepted.csv':p.sha(out/'accepted.csv')}))
                self.assertEqual(env['LD_PRELOAD'],'');self.assertEqual(env['OMP_NUM_THREADS'],'1')
                return subprocess.CompletedProcess(command,0)
            with patch.object(manager,'frozen_code',return_value=(code,script)),patch.object(v.subprocess,'run',side_effect=run):
                a=manager.complete('A-resize-additional',base/'batch',0)
                b=manager.complete('A-resize-additional',base/'batch',0)
            self.assertEqual(a,b);self.assertEqual(len(calls),1)
            self.assertEqual(calls[0][:2],[str(python),str(script)])
            self.assertEqual(calls[0][calls[0].index('--blur-reject-below')+1],'10')
            self.assertNotIn('runai',' '.join(calls[0]));self.assertNotIn('worker',calls[0])
    def test_incomplete_qc_directory_is_preserved_before_cpu_retry(self):
        with TemporaryDirectory() as temp:
            base=Path(temp);manager=self.manager(base)
            python=base/'patch-env/bin/python';python.parent.mkdir(parents=True);python.touch()
            folder=manager.out/'A'/ 'shard-0';folder.mkdir(parents=True)
            p.atomic_json(folder/'receipt.json',dict(complete=False))
            (folder/'interrupted.txt').write_text('preserve me')
            def run(command,env,stdout,stderr):
                out=Path(command[command.index('--out')+1]);out.mkdir(parents=True)
                (out/'accepted.csv').write_text('fresh')
                p.atomic_json(out/'receipt.json',dict(manager.reference,manifest_sha256='fixed'))
                return subprocess.CompletedProcess(command,0)
            with patch.object(manager,'frozen_code',return_value=(base/'code',base/'qc.py')),patch.object(v.subprocess,'run',side_effect=run):
                _,_,record=manager.complete('A',base/'batch',0)
            self.assertTrue(record['complete'])
            self.assertEqual(len(list(folder.parent.glob('shard-0.incomplete-*/interrupted.txt'))),1)

    def test_policy_or_runtime_changes_are_rejected(self):
        with TemporaryDirectory() as temp:
            manager=self.manager(Path(temp))
            for key,value in [('runtime',{'python':'changed'}),('effective_policy',{'blur_reject_below':1})]:
                with self.assertRaisesRegex(ValueError,'frozen v4'):manager.policy_check({**manager.reference,key:value})
    def test_failed_cpu_qc_reports_log_without_faking_success(self):
        with TemporaryDirectory() as temp:
            base=Path(temp);manager=self.manager(base)
            python=base/'patch-env/bin/python';python.parent.mkdir(parents=True);python.touch()
            def run(command,env,stdout,stderr):stdout.write('actual QC failure\n');return subprocess.CompletedProcess(command,1)
            with patch.object(manager,'frozen_code',return_value=(base/'code',base/'qc.py')),patch.object(v.subprocess,'run',side_effect=run):
                with self.assertRaisesRegex(RuntimeError,'actual QC failure'):manager.complete('A-resize-additional',base/'batch',0)
            self.assertFalse(list(manager.out.glob('**/receipt.json')))

class FrozenSource(unittest.TestCase):
    def test_historical_qc_snapshot_preserves_dirty_live_checkout(self):
        with TemporaryDirectory() as temp:
            base=Path(temp);repo=base/'gbm-mgmt-wsi-alternative-models';repo.mkdir()
            subprocess.run(['git','init','-q',str(repo)],check=True)
            files={f'data_prep/{name}':name for name in ['qc.py','slides.py','common.py','grandqc.py','download.py']}
            files.update({'configs/qc_policy.yaml':'policy','configs/tiling.yaml':'tiling'})
            for name,value in files.items():
                f=repo/name;f.parent.mkdir(parents=True,exist_ok=True);f.write_text(value)
            subprocess.run(['git','-C',str(repo),'add','.'],check=True)
            subprocess.run(['git','-C',str(repo),'-c','user.name=Test','-c','user.email=test@example.org','commit','-qm','original'],check=True)
            commit=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
            templates=base/'templates';templates.mkdir();script=templates/'qc_synthetics_light.py';script.write_text('frozen runner')
            reference=dict(repo_commit=commit,code_sha256={str(repo/name):p.sha(repo/name) for name in files if name.startswith('data_prep/')},
                parent_policy_sha256=p.sha(repo/'configs/qc_policy.yaml'),tiling_sha256=p.sha(repo/'configs/tiling.yaml'))
            reference['code_sha256'][str(script)]=p.sha(script)
            reference_path=templates/'receipt.json';p.atomic_json(reference_path,reference)
            (repo/'data_prep/slides.py').write_text('new live code')
            manager=v.QCManager.__new__(v.QCManager);manager.base=base;manager.templates=templates
            manager.reference=reference;manager.reference_path=reference_path
            code,runner=manager.frozen_code()
            self.assertEqual((code/'data_prep/slides.py').read_text(),'slides.py')
            self.assertEqual((repo/'data_prep/slides.py').read_text(),'new live code')
            self.assertEqual(runner,script)
            (code/'data_prep/slides.py').write_text('tamper')
            with self.assertRaisesRegex(ValueError,'snapshot changed'):manager.frozen_code()

if __name__=='__main__':unittest.main()
