import copy
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
from alternative_models.he_deadline import budget,catalog,cli,pixels
from alternative_models.patch_level import protocol as p,runtime as r
from alternative_models.patch_level.test_patch_level import model_factory,FakeDataset,config

class Splits(unittest.TestCase):
    def canonical(self):
        return {**{f'T{i:03}':dict(source='TCGA',label=i%2,original_fold=str(i%5)) for i in range(151)},
                **{f'C{i:03}':dict(source='CPTAC',label=i%2,original_fold='external') for i in range(83)}}
    def test_65_percent_cptac_test_and_no_tcga_test(self):
        c=self.canonical();roles=catalog.split_patients(c)
        self.assertEqual(roles,catalog.split_patients(c))
        test={k for k,v in roles.items() if v=='test'}
        self.assertEqual(len(test),54)
        self.assertTrue(all(c[k]['source']=='CPTAC' for k in test))
        self.assertEqual(sum(k.startswith('C') and v!='test' for k,v in roles.items()),29)
        self.assertTrue(all(roles[k]=='inner_validation' for k in c if k.startswith('T') and c[k]['original_fold']=='0'))

class Sampling(unittest.TestCase):
    def setUp(self):
        self.labels={'a':0,'b':0,'c':1,'d':1}
        self.rows=pd.DataFrame([dict(patient_id=k,patch_id=f'{k}-{i}',kind='real',feature=i/100)
            for k in self.labels for i in range(9)]+[
            dict(patient_id='a',patch_id='S0',kind='synthetic',feature=.1),
            dict(patient_id='c',patch_id='S1',kind='synthetic',feature=.4)])
        self.cfg={**config(),'real_per_class':5}
    def test_every_synthetic_and_every_patient_each_epoch_deterministic(self):
        a=budget.epoch_rows(self.rows,self.labels,self.cfg,'P',1)
        b=budget.epoch_rows(self.rows.sample(frac=1,random_state=9),self.labels,self.cfg,'P',1)
        self.assertEqual(a.patch_id.tolist(),b.patch_id.tolist())
        self.assertEqual(set(a.loc[a.kind.eq('synthetic'),'patch_id']),{'S0','S1'})
        self.assertEqual(set(a.patient_id),set(self.labels))
        self.assertEqual(len(a),12)
    def test_cyclic_real_draws_do_not_skip_unseen_tiles(self):
        ledger={k:[] for k in self.labels}
        for epoch in range(1,6):
            a=budget.epoch_rows(self.rows,self.labels,self.cfg,'P',epoch)
            for k in ledger:ledger[k]+=a.loc[a.kind.eq('real') & a.patient_id.eq(k),'patch_id'].tolist()
        for ids in ledger.values():self.assertEqual(len(set(ids[:9])),9)
    def test_mid_epoch_resume_sampled_model_and_rng_exact(self):
        torch.set_num_threads(1)
        with TemporaryDirectory() as tmp:
            root=Path(tmp);model=model_factory('convnext_v2_t',7)
            initial=root/'initial.pt';r.save_torch(initial,dict(model=model.state_dict()))
            cfg={**self.cfg,'batch_size':2,'checkpoint_steps':1}
            def run(out,fail=None):
                return r.train_stage(model=model,dataset_factory=lambda rows,epoch,training,out:FakeDataset(rows,self.labels,fail),
                    rows=self.rows,labels=self.labels,config=cfg,normalization={},facts={'evidence_sha256':'fixture'},
                    phase='sampled',epochs=2,initial=initial,out=out,fine_tune=True)
            done=run(root/'baseline');expected=r.load_torch(done['best_path'])['model']
            model=model_factory('convnext_v2_t',7)
            with self.assertRaisesRegex(RuntimeError,'simulated interruption'):run(root/'resume',[0])
            model=model_factory('convnext_v2_t',7);again=run(root/'resume')
            actual=r.load_torch(again['best_path'])['model']
            for k in expected:torch.testing.assert_close(expected[k],actual[k],rtol=0,atol=0)
            used=pd.read_csv(root/'resume/epoch-001-tiles.csv')
            self.assertTrue({'S0','S1'}<=set(used.patch_id))

class Deadline(unittest.TestCase):
    def test_deadline_and_forecast_gate(self):
        with self.assertRaises(TimeoutError):budget.deadline_check({'deadline_utc':budget.DEADLINE},now=10**12)
        budget.deadline_check({'deadline_utc':budget.DEADLINE},now=0)
        rates=dict(frozen_tiles_per_second=100,finetune_tiles_per_second=50,evaluation_tiles_per_second=100)
        self.assertEqual(budget.forecast_seconds(100,20,30,rates),2*(45*100/50+(30*20+30)/100)+3600)
        with self.assertRaises(ValueError):budget.forecast_seconds(100,20,30,{**rates,'finetune_tiles_per_second':0})
    def test_deadline_mid_training_keeps_resumable_checkpoint(self):
        torch.set_num_threads(1)
        with TemporaryDirectory() as tmp:
            root=Path(tmp);labels={'a':0,'b':1}
            rows=pd.DataFrame([dict(patient_id='a' if i<4 else 'b',patch_id=str(i),feature=i/10) for i in range(8)])
            model=model_factory('convnext_v2_t',7);initial=root/'initial.pt';r.save_torch(initial,dict(model=model.state_dict()))
            cfg=config();cfg['checkpoint_steps']=1
            calls=[0]
            def deadline(*a,**k):
                calls[0]+=1
                if calls[0]==4:raise TimeoutError('deadline')
            with patch.object(budget,'deadline_check',side_effect=deadline):
                with self.assertRaises(TimeoutError):r.train_stage(model,lambda rows,*args:FakeDataset(rows,labels),
                    rows,labels,cfg,{},dict(evidence_sha256='fixture'),'x',2,initial,root/'run')
            self.assertTrue((root/'run/progress.pt').exists())
            self.assertFalse((root/'run/complete.json').exists())

class Normalization(unittest.TestCase):
    def test_target_uses_training_originals_and_fails_on_changed_patient_pool(self):
        rows=pd.DataFrame([dict(patient_id='TRAIN',patch_id='R',kind='real',feature=.1),
                           dict(patient_id='TRAIN',patch_id='S',kind='synthetic',feature=.2)])
        observed=[]
        class Reader:
            def __init__(self,*a):pass
            def read(self,row):observed.append(row['patch_id']);return np.full((4,4,3),120,np.uint8)
            def close(self):pass
        with TemporaryDirectory() as tmp,patch.object(pixels,'Pixels',Reader),patch.object(pixels.stain,'fit_stains',return_value=(np.ones((2,3)),np.ones(2))):
            path=Path(tmp)/'norm.json'
            state=pixels.fit_target(rows,'pkg','team_slide_vahadane',path)
            self.assertEqual(observed,['R']);self.assertEqual(state['target_patients'],['TRAIN'])
            with self.assertRaises(ValueError):pixels.fit_target(rows.assign(patient_id='TEST'),'pkg','team_slide_vahadane',path)
    def test_synthetic_sources_are_separate_from_real_and_test_cannot_change_target(self):
        rows=pd.DataFrame([dict(patient_id='TEST',patch_id='R',kind='real',source='CPTAC',part='B',slide_id='SL',design='real'),
                           dict(patient_id='TRAIN',patch_id='S',kind='synthetic',source='TCGA',part='A',slide_id='SL',design='resize')])
        state=dict(method='team_slide_vahadane',target=[[1,0,0],[0,1,0]],target_max_c=[1,1],sources={})
        class Reader:
            def __init__(self,*a):pass
            def read(self,row):return np.full((4,4,3),120,np.uint8)
            def close(self):pass
        with TemporaryDirectory() as tmp,patch.object(pixels,'Pixels',Reader),patch.object(pixels.stain,'fit_stains',return_value=(np.ones((2,3)),np.ones(2))):
            after=pixels.add_sources(state,rows,'pkg',Path(tmp)/'test.json')
            self.assertEqual(state['sources'],{})
            self.assertEqual(after['target'],state['target'])
            self.assertEqual(len(after['sources']),2)

class ROI(unittest.TestCase):
    def test_both_cohorts_exact_roi_join_and_duplicate_detection(self):
        with TemporaryDirectory() as tmp:
            rows=pd.DataFrame([dict(part=h,slide_id=h,source=c,patient_id=h,patch_id=h,fold=f,x_target=0,y_target=0)
                for h,c,f in [('A','TCGA','1'),('B','CPTAC','external')]])
            for row in rows.to_dict('records'):
                q={**row,'half':row['part'],'tumor_fraction':'.7','reason':''}
                p.write_csv(Path(tmp)/f'{row["part"]}-{row["slide_id"]}.csv',[q],list(q))
            self.assertEqual(catalog.join_roi(rows,tmp,{}),{'A','B'})
            with (Path(tmp)/'B-B.csv').open('a') as stream:stream.write('B,B,CPTAC,B,B,external,0,0,B,.7,\n')
            with self.assertRaises((ValueError,KeyError)):catalog.join_roi(rows,tmp,{})

class VariantLineage(unittest.TestCase):
    def fixture(self,root):
        pilot=root/'pilot';batch=pilot/'a';accepted=[]
        canonical={'P':dict(source='TCGA',label=1,original_fold='1')}
        original=pd.DataFrame([dict(patch_id='PARENT',patient_id='P',source='TCGA',fold='1',
            part='A',slide_id='SL',pixel_sha256='pixels',tumor_selected=False)])
        (batch/'references').mkdir(parents=True)
        p.write_csv(batch/'references/input_manifest.csv',[{'patient_id':'P'}],['patient_id'])
        (batch/'references/patient_folds.csv').write_text('fixed folds')
        (batch/'batch_plan.json').write_text('{}')
        for shard in (0,1):
            folder=batch/'generated'/f'shard-{shard}';folder.mkdir(parents=True)
            image=folder/'x.png';image.write_bytes(b'unchanged image')
            row=dict(variant_id=f'V{shard}',patient_id='P',patch_id='PARENT',source='TCGA',
                slide_id='SL',held_out_fold='0',assigned_fold='1',pixel_sha256='pixels',
                classifier_path='x.png',classifier_sha256=p.sha(image),mgmt_patient_label='methylated')
            p.write_csv(folder/'generation_manifest.csv',[row],list(row))
            p.atomic_json(folder/'completed.json',dict(outputs=1,manifest_sha256=p.sha(folder/'generation_manifest.csv')))
            (folder/'batch_run.json').write_text('{}')
            out=pilot/'qc'/f'shard-{shard}';out.mkdir(parents=True)
            acc={**row,'pixel_qc_decision':'accept'}
            p.write_csv(out/'accepted.csv',[acc],list(acc))
            q=dict(complete=True,protocol='synthetic-light-v4',batch=str(batch),shard=shard,
                manifest_sha256=p.sha(folder/'generation_manifest.csv'),counts={'accept':1},
                folds_sha256=p.sha(batch/'references/patient_folds.csv'),
                batch_plan_sha256=p.sha(batch/'batch_plan.json'),batch_run_sha256=p.sha(folder/'batch_run.json'),
                output_sha256={'accepted.csv':p.sha(out/'accepted.csv')})
            p.atomic_json(out/'receipt.json',q)
        return pilot,original,canonical,{'P':'inner_train'}
    def test_every_accepted_variant_is_retained_and_non_tumor_parent_is_explicit(self):
        with TemporaryDirectory() as tmp,patch.object(catalog,'BATCHES',{'A':('a',1,'A','resize')}):
            args=self.fixture(Path(tmp));evidence={}
            rows,counts,people=catalog.variant_catalog(*args,evidence)
            self.assertEqual(len(rows),2);self.assertFalse(rows.parent_tumor_selected.any())
            self.assertEqual(people,['P']);self.assertEqual(sum(x['raw'] for x in counts),2)
            self.assertEqual(set(rows.role),{'inner_train'})
    def test_validation_generation_ancestor_blocks_run(self):
        with TemporaryDirectory() as tmp,patch.object(catalog,'BATCHES',{'A':('a',1,'A','resize')}):
            pilot,original,c,roles=self.fixture(Path(tmp));roles['P']='inner_validation'
            with self.assertRaisesRegex(ValueError,'validation/test'):
                catalog.variant_catalog(pilot,original,c,roles,{})
    def test_changed_variant_pixels_block_run(self):
        with TemporaryDirectory() as tmp,patch.object(catalog,'BATCHES',{'A':('a',1,'A','resize')}):
            args=self.fixture(Path(tmp));(args[0]/'a/generated/shard-0/x.png').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'hash mismatch'):catalog.variant_catalog(*args,{})

class EndToEnd(unittest.TestCase):
    def test_inner_selection_refit_and_cptac_only_scoring_with_all_variants(self):
        torch.set_num_threads(1)
        with TemporaryDirectory() as tmp:
            base=Path(tmp);root=base/'run';mroot=root/'manifest';mroot.mkdir(parents=True)
            people=[dict(patient_id=f'P{i}',label=i%2,role='inner_train' if i<4 else 'inner_validation' if i<8 else 'test') for i in range(12)]
            labels={r['patient_id']:r['label'] for r in people}
            real=pd.DataFrame([dict(patient_id=r['patient_id'],patch_id=f'{r["patient_id"]}-{j}',label=r['label'],role=r['role'],kind='real',
                source='CPTAC' if r['role']=='test' else 'TCGA',part='A',slide_id=r['patient_id'],design='real',feature=(r['label']+j)/4)
                for r in people for j in range(2)])
            syn=real.iloc[:2].copy();syn['patch_id']=['S0','S1'];syn['kind']='synthetic';syn['design']='resize'
            real.to_csv(mroot/'real_tiles.csv',index=False);syn.to_csv(mroot/'variants.csv',index=False)
            pd.DataFrame(people).to_csv(mroot/'patients.csv',index=False)
            manifest=dict(protocol='fixture',input_signature='fixture',limitations=[],evidence={},
                files={name:p.sha(mroot/name) for name in ['real_tiles.csv','variants.csv','patients.csv']})
            p.atomic_json(mroot/'manifest.json',manifest)
            cfg={**config(),'real_per_class':4,'device':'cpu','frozen_epochs':1,'fine_epochs':1,'deadline_utc':budget.DEADLINE}
            seen=[]
            def datafactory(package,norm,l,seed):
                def made(rows,epoch,training,out):
                    seen.append((set(rows.patient_id),training,str(out)))
                    ds=FakeDataset(rows,l);ds.close=lambda:None;return ds
                return made
            def norm(rows,inputs,package,method,path,config):
                state=dict(method=method,target=[1],training_patients=sorted(rows.patient_id.unique()),sources={})
                p.atomic_json(path,state);return state
            def sources(state,*a,**kw):return state
            rates={m:dict(frozen_tiles_per_second=1e6,finetune_tiles_per_second=1e6,evaluation_tiles_per_second=1e6,
                normalization_fit_seconds=0,normalization_source_groups=1) for m in cli.METHODS}
            class Properties:total_memory=100*2**30
            with patch.object(cli,'prepare',return_value=manifest),patch.object(cli,'settings',return_value=cfg),\
                patch.object(cli,'normalization',side_effect=norm),patch.object(cli,'factory',side_effect=datafactory),\
                patch.object(cli,'benchmark',return_value=rates),patch.object(pixels,'add_sources',side_effect=sources),\
                patch.object(r,'build',side_effect=model_factory),patch.object(torch.cuda,'is_available',return_value=True),\
                patch.object(torch.cuda,'get_device_name',return_value='fake'),patch.object(torch.cuda,'get_device_properties',return_value=Properties()),\
                patch.object(importlib_metadata,'version',return_value='fixture'):
                with patch.object(cli,'forecast_seconds',return_value=10**12):
                    with self.assertRaisesRegex(RuntimeError,'does not fit the deadline'):cli.train(base,root)
                self.assertFalse((root/'scientific_training_started.json').exists())
                cli.train(base,root)
            summary=json.loads((root/'summary.json').read_text())
            self.assertTrue(summary['complete']);self.assertEqual(summary['accepted_variants_used'],2)
            test={f'P{i}' for i in range(8,12)}
            for patients,training,out in seen:
                if training:self.assertFalse(patients&test)
                if 'cptac-test' in out:self.assertEqual(patients,test)
            pred=pd.read_csv(root/'cptac-test/patient_predictions.csv')
            self.assertEqual(set(pred.patient_id),test)
            self.assertEqual(summary['test']['expected_patients'],4)
            self.assertTrue(json.loads((root/'variant_exposure.json').read_text())['all_accepted_variants_used'])

import importlib.metadata as importlib_metadata
if __name__=='__main__':unittest.main()
