"""Prepare a locked manifest, benchmark on training tissue, then train and score once."""
import argparse
import csv
from datetime import datetime,timezone
import fcntl
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time

REPO=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(REPO/'data_prep'))
from alternative_models.patch_level import protocol as p
from alternative_models.he_deadline.catalog import prepare
from alternative_models.he_deadline.budget import DEADLINE,deadline_check,forecast_seconds,epoch_rows

NAME='he-convnext-cptac65-aug-full-v1'
METHODS=('macenko','team_slide_vahadane')

def settings(manifest):
    config=dict(backbone='convnext_v2_t',seed=0,device='cuda:0',batch_size=128,workers=0,
        frozen_epochs=3,fine_epochs=12,frozen_lr=1e-4,head_lr=1e-5,encoder_lr=1e-6,
        patience=4,min_delta=1e-4,checkpoint_steps=50,inner_fraction=.2,smoke=False,
        real_per_class=20000,deadline_utc=DEADLINE,input_signature=manifest['input_signature'])
    return config

def bounded_validation(rows, count=512):
    import pandas as pd
    groups=[]
    for person,group in rows.groupby('patient_id',sort=True):
        ordered=group.sort_values('patch_id')
        groups.append(ordered.sample(n=min(count,len(ordered)),random_state=p.seed_for(0,person,'validation-tiles')%(2**32)))
    return pd.concat(groups,ignore_index=True) if groups else rows

def subset(rows, per_patient, people):
    return rows.loc[rows.patient_id.isin(people)].sort_values('patch_id').groupby('patient_id',sort=True).head(per_patient)

def factory(package,normalization,labels,seed):
    from alternative_models.he_deadline.pixels import AugDataset
    return lambda rows,epoch,training,out:AugDataset(rows,package,normalization,labels,seed,epoch,training,
        str(Path(out)/'normalization_failures.csv'))

def train_pair(rows,dev,expected,normalization,config,facts,out,initial,model):
    from alternative_models.patch_level import runtime as r
    dataset=factory(facts['package'],normalization,facts['labels'],config['seed'])
    kwargs=dict(model=model,dataset_factory=dataset,rows=rows,labels=facts['labels'],config=config,
                normalization=normalization,facts=facts,validation=(dev,expected))
    frozen=r.train_stage(phase=str(out/'inner-frozen'),epochs=config['frozen_epochs'],initial=initial,
                         out=out/'inner-frozen',**kwargs)
    fine=r.train_stage(phase=str(out/'inner-finetune'),epochs=config['fine_epochs'],initial=frozen['best_path'],
                       out=out/'inner-finetune',fine_tune=True,**kwargs)
    use_fine=fine['best_loss']<frozen['best_loss']
    selected=dict(frozen_epochs=frozen['best_epoch'],fine_epochs=fine['best_epoch'] if use_fine else 0,
                  selected_stage='finetune' if use_fine else 'frozen',
                  inner_patient_loss=min(frozen['best_loss'],fine['best_loss']))
    p.atomic_json(out/'selection.json',selected)
    return selected

def normalization(rows, inputs, package, method, path, config):
    from alternative_models.he_deadline.pixels import fit_target,add_sources
    deadline_check(config)
    state=fit_target(rows,package,method,path)
    return add_sources(state,inputs,package,path,progress=lambda:deadline_check(config))

def benchmark(train,dev,labels,config,facts,root,initial,model):
    """No final-test images/metrics used; discarded models, unchanged scientific run."""
    import pandas as pd
    result={};bench=root/'benchmark'
    chosen=[];dev_people=[]
    for y in (0,1):
        chosen+=sorted(p for p in train.loc[train.kind.eq('real'),'patient_id'].unique() if labels[p]==y)[:2]
        dev_people+=sorted(p for p in dev.patient_id.unique() if labels[p]==y)[:2]
    if len(chosen)!=4 or len(dev_people)!=4:raise ValueError('Benchmark needs two patients per class in each inner role')
    a=subset(train.loc[train.kind.eq('real')],512,chosen)
    # Exercise every augmentation design without turning a smoke into a complete synthetic epoch.
    sy=train.loc[train.kind.eq('synthetic')]
    sy=sy.sort_values('patch_id').groupby(['part','design'],sort=True).head(32)
    a=pd.concat([a,sy],ignore_index=True)
    b=subset(dev,256,dev_people)
    for method in METHODS:
        out=bench/method;out.mkdir(parents=True,exist_ok=True)
        c={**config,'real_per_class':1024,'frozen_epochs':1,'fine_epochs':1,'smoke':True}
        start=time.monotonic()
        norm=normalization(a,pd.concat([a,b],ignore_index=True),facts['package'],method,out/'normalization.json',c)
        fit_seconds=time.monotonic()-start
        train_pair(a,b,{p:labels[p] for p in dev_people},norm,c,facts,out,initial,model)
        rates=[]
        for stage in ('inner-frozen','inner-finetune'):
            with (out/stage/'epochs.csv').open() as f:h=list(csv.DictReader(f))[-1]
            rates.append(float(h['patches'])/float(h['training_seconds']))
        with (out/'inner-finetune/epochs.csv').open() as f:h=list(csv.DictReader(f))[-1]
        result[method]=dict(frozen_tiles_per_second=rates[0],finetune_tiles_per_second=rates[1],
            evaluation_tiles_per_second=len(b)/float(h['validation_seconds']),
            normalization_fit_seconds=fit_seconds,normalization_source_groups=len(norm['sources']))
    p.atomic_json(bench/'summary.json',dict(complete=True,valid_for_results=False,methods=result,
        train_patients=sorted(a.patient_id.unique()),validation_patients=dev_people,
        synthetic_designs=sorted(set(zip(sy.part,sy.design))),test_images_read=0))
    return result

def verify_manifest(manifest,manifest_root):
    for name,expected in manifest['evidence'].items():
        if p.sha(name)!=expected:raise ValueError(f'Manifest input changed: {name}')
    for name,expected in manifest['files'].items():
        if p.sha(manifest_root/name)!=expected:raise ValueError(f'Manifest table changed: {name}')

def train(base,root):
    import pandas as pd
    import torch
    from alternative_models.patch_level import runtime as r
    root.mkdir(parents=True,exist_ok=True)
    with (root/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        manifest_root=root/'manifest';manifest=prepare(base,REPO,manifest_root)
        verify_manifest(manifest,manifest_root)
        identity=dict(manifest=manifest['input_signature'],source_sha256={
          str(f.relative_to(REPO)):p.sha(f) for folder in [REPO/'alternative_models/he_deadline',REPO/'alternative_models/patch_level']
          for f in sorted(folder.glob('*.py'))},versions={k:importlib.metadata.version(k) for k in
          ['torch','torchvision','numpy','pandas','timm','h5py','tiatoolbox','scikit-learn','Pillow']})
        from alternative_models.patch_level.cli import source_identity
        identity['base_sources']=source_identity()
        config=settings(manifest);config['input_signature']=p.fingerprint(identity)
        deadline_check(config)
        run_config=root/'run_config.json'
        identity['config']=config
        if run_config.exists() and json.loads(run_config.read_text())!=identity:
            raise ValueError('Run settings/code/runtime changed; refusing to mix results')
        p.atomic_json(run_config,identity)
        done=root/'summary.json'
        if done.exists():
            summary=json.loads(done.read_text())
            for name,digest in summary['output_sha256'].items():
                if p.sha(root/name)!=digest:raise ValueError('Completed result changed')
            if p.sha(summary['checkpoint'])!=summary['checkpoint_sha256']:raise ValueError('Completed model changed')
            if summary['input_signature']!=config['input_signature']:raise ValueError('Completed input signature changed')
            print(json.dumps(summary,indent=2));return
        if not torch.cuda.is_available():raise ValueError('CUDA unavailable; no CPU fallback')
        torch.set_num_threads(1)
        table=pd.read_csv(manifest_root/'real_tiles.csv',dtype={'fold':str}).fillna('')
        syn=pd.read_csv(manifest_root/'variants.csv',dtype={'fold':str}).fillna('')
        patients=pd.read_csv(manifest_root/'patients.csv')
        labels=dict(zip(patients.patient_id,patients.label.astype(int)))
        train_real=table.loc[table.role.eq('inner_train')]
        dev=bounded_validation(table.loc[table.role.eq('inner_validation')])
        dev.to_csv(root/'inner_validation_tiles.csv',index=False)
        inner=pd.concat([train_real,syn],ignore_index=True).fillna('')
        refit=pd.concat([table.loc[~table.role.eq('test')],syn],ignore_index=True).fillna('')
        test=table.loc[table.role.eq('test')]
        expected_dev={p:labels[p] for p in dev.patient_id.unique()}
        expected_test={p:labels[p] for p in patients.loc[patients.role.eq('test'),'patient_id']}
        facts=dict(package=str(base/'packages/AB_qc-v5'),labels=labels,evidence_sha256=manifest['input_signature'])
        model=r.build(config['backbone'],config['seed'],pretrained=True)
        initial=root/'initial.pt'
        if not initial.exists():r.save_torch(initial,dict(model=model.state_dict()))
        else:model.load_state_dict(r.load_torch(initial)['model'])
        hardware=dict(gpu=torch.cuda.get_device_name(0),visible_memory_GiB=torch.cuda.get_device_properties(0).total_memory/2**30,
            cuda=torch.version.cuda,batch_size=config['batch_size'],gpu_request=1.0)
        p.atomic_json(root/'hardware.json',hardware)
        rates_path=root/'benchmark/summary.json'
        rates=json.loads(rates_path.read_text())['methods'] if rates_path.exists() else benchmark(
            inner,dev,labels,config,facts,root,initial,model)
        conservative={key:min(x[key] for x in rates.values()) for key in
            ['frozen_tiles_per_second','finetune_tiles_per_second','evaluation_tiles_per_second']}
        # Real rows and all accepted variants are supplied at each epoch; budget counts actual draws.
        maximum_epoch_tiles=max(len(epoch_rows(x,labels,config,'forecast',1)) for x in (inner,refit))
        from alternative_models.he_deadline.pixels import source_groups
        group_count=len(source_groups(pd.concat([refit,dev,test],ignore_index=True)))
        fitted=rates['team_slide_vahadane']
        norm_seconds=3*group_count*fitted['normalization_fit_seconds']/max(1,fitted['normalization_source_groups'])
        forecast=forecast_seconds(maximum_epoch_tiles,len(dev),len(test),conservative,norm_seconds)
        remaining=datetime.fromisoformat(config['deadline_utc']).timestamp()-time.time()
        estimate=dict(complete=True,rates=conservative,maximum_training_draws=45*maximum_epoch_tiles,
            estimated_seconds_including_twofold_margin=forecast,deadline_utc=DEADLINE,
            remaining_until_deadline_seconds=remaining,maximum_hours_from_gpu_start=72,
            safe_to_start=forecast<min(remaining,70*3600),not_a_completion_guarantee=True)
        p.atomic_json(root/'runtime_forecast.json',estimate)
        print(json.dumps(estimate,indent=2),flush=True)
        # Once scientific training started, resume it rather than treating completed work as remaining work.
        started=root/'scientific_training_started.json'
        if not started.exists():
            if not estimate['safe_to_start']:
                raise RuntimeError('Measured worst-case estimate does not fit the deadline. No full experiment started; inspect runtime_forecast.json')
            p.atomic_json(started,dict(started_utc=datetime.now(timezone.utc).isoformat(),forecast=estimate))
        selected_path=root/'normalization_selection.json'
        if selected_path.exists():chosen=json.loads(selected_path.read_text())
        else:
            candidates=[]
            for method in METHODS:
                out=root/'inner-selection'/method;out.mkdir(parents=True,exist_ok=True)
                norm=normalization(inner,pd.concat([inner,dev],ignore_index=True),facts['package'],method,out/'normalization.json',config)
                selection=train_pair(inner,dev,expected_dev,norm,config,facts,out,initial,model)
                candidates.append(dict(method=method,**selection))
            chosen=min(candidates,key=lambda x:x['inner_patient_loss'])
            p.atomic_json(selected_path,dict(chosen,compared=candidates,test_metrics_accessed=False))
        out=root/'final-refit';out.mkdir(parents=True,exist_ok=True)
        norm=normalization(refit,refit,facts['package'],chosen['method'],out/'normalization.json',config)
        dataset=factory(facts['package'],norm,labels,config['seed'])
        common=dict(model=model,dataset_factory=dataset,rows=refit,labels=labels,config=config,
                    normalization=norm,facts=facts)
        final=r.train_stage(phase='final-refit/frozen',epochs=chosen['frozen_epochs'],initial=initial,
                            out=out/'frozen',**common)
        if chosen['fine_epochs']:
            final=r.train_stage(phase='final-refit/finetune',epochs=chosen['fine_epochs'],initial=final['best_path'],
                out=out/'finetune',fine_tune=True,**common)
        # Require every accepted variant to have appeared in the actual final fit, not just the eligible pool.
        seen=pd.read_csv(out/'frozen/epoch-001-tiles.csv')['patch_id']
        if not set(syn.patch_id)<=set(seen):raise ValueError('Final fit omitted accepted synthetic variants')
        p.atomic_json(root/'variant_exposure.json',dict(all_accepted_variants_used=True,variants=len(syn),
            actual_epoch_ledger=str(out/'frozen/epoch-001-tiles.csv'),ledger_sha256=p.sha(out/'frozen/epoch-001-tiles.csv')))
        verify_manifest(manifest,manifest_root)
        from alternative_models.he_deadline.pixels import add_sources
        # Test-local source estimation begins only after model selection/refit are irrevocably complete.
        p.atomic_json(root/'test_scoring_started.json',dict(checkpoint=final['best_path'],checkpoint_sha256=p.sha(final['best_path']),
            selection_sha256=p.sha(selected_path),training_target_sha256=p.sha(out/'normalization.json')))
        norm=add_sources(norm,test,facts['package'],out/'test-input-source-statistics.json',progress=lambda:deadline_check(config))
        model.load_state_dict(r.load_torch(final['best_path'])['model']);model.to(config['device'])
        test_dataset=factory(facts['package'],norm,labels,config['seed'])(test,0,False,root/'cptac-test')
        try:report,_=r.evaluate(model,test_dataset,expected_test,config,root/'cptac-test',root/'cptac-test/patch_predictions.csv')
        finally:test_dataset.close()
        outputs=['manifest/manifest.json','manifest/patients.csv','manifest/variants.csv','manifest/real_tiles.csv',
            'normalization_selection.json','variant_exposure.json','cptac-test/patient_predictions.csv',
            'cptac-test/patient_metrics.json','cptac-test/confusion_matrix.csv','cptac-test/patch_predictions.csv']
        summary=dict(complete=True,valid_for_results=True,protocol=manifest['protocol'],test=report,
            selection=chosen,checkpoint=final['best_path'],checkpoint_sha256=p.sha(final['best_path']),
            input_signature=config['input_signature'],accepted_variants_used=len(syn),
            test_cohort='54 CPTAC patient holdout; CPTAC also represented in development',
            limitations=manifest['limitations'],output_sha256={name:p.sha(root/name) for name in outputs})
        p.atomic_json(done,summary);print(json.dumps(summary,indent=2),flush=True)

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('command',choices=['prepare','train','status'])
    a.add_argument('--base',type=Path,default=Path('/workspace/persist/crivas4-microscopy'))
    args=a.parse_args();root=args.base/'experiments/alternative-models'/NAME
    if args.command=='prepare':prepare(args.base,REPO,root/'manifest')
    elif args.command=='train':
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
        try:train(args.base,root)
        except Exception as e:
            p.atomic_json(root/'last_failure.json',dict(error=type(e).__name__,message=str(e),
                at_utc=datetime.now(timezone.utc).isoformat(),complete=False,checkpoints_preserved=True))
            raise
    else:
        for name in ['manifest/manifest.json','runtime_forecast.json','normalization_selection.json','summary.json','last_failure.json']:
            f=root/name
            if f.exists():
                doc=json.loads(f.read_text());doc.pop('evidence',None);print(name,json.dumps(doc,indent=2))
        for f in sorted(root.glob('**/epochs.csv')):
            with f.open() as stream:rows=list(csv.DictReader(stream))
            print(str(f.relative_to(root)),rows[-1] if rows else 'not started')
        logs=sorted(root.glob('runai/*/runtime.log'),key=lambda f:f.stat().st_mtime)
        if logs:
            print('Latest log:',logs[-1]);print('\n'.join(logs[-1].read_text(errors='replace').splitlines()[-20:]))

if __name__=='__main__':main()
