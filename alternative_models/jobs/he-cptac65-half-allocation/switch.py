#!/usr/bin/env python3
"""Replace only the new CPTAC65 full-GPU request with a resumable 0.5-GPU worker."""
import argparse
from datetime import datetime,timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

BASE=Path('/workspace/persist/crivas4-microscopy')
TAG='he-convnext-cptac65-aug-full-v1'
FULL='mgmt-he-cptac65-aug-full-v1'
HALF='mgmt-he-cptac65-aug-half-v1'
COMMIT='b032b9ac6a976026e3e76027ea7e401646b2dd97'
PROJECT='runai-users'
DEADLINE='2026-12-08T17:00:00+00:00'
TERMINAL={'stopped','suspended','failed','completed','succeeded','deleted','terminated'}


def sha(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):value.update(chunk)
    return value.hexdigest()

def atomic(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.partial')
    with tmp.open('w') as f:
        json.dump(value,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    tmp.replace(path)

def call(args,check=True,timeout=60):
    result=subprocess.run(list(map(str,args)),capture_output=True,text=True,timeout=timeout)
    if check and result.returncode:raise RuntimeError((result.stdout+result.stderr).strip())
    return result

def describe(job):
    result=call(['runai','training','standard','describe',job,'--project',PROJECT],False)
    text=result.stdout+result.stderr
    if result.returncode:
        if re.search(r'not found|does not exist|404',text,re.I):return None
        raise RuntimeError(text.strip())
    phase=re.search(r'^Phase:\s*(\S+)',text,re.M)
    gpu=re.search(r'^\s*GPU Compute\s+(.+)$',text,re.M)
    values=re.findall(r'\d+(?:\.\d+)?',gpu.group(1)) if gpu else []
    if not phase or len(values)<2:raise RuntimeError('Cannot parse workload phase/GPU allocation; stopped safely')
    return dict(name=job,phase=phase.group(1).lower(),requested_gpu=float(values[0]),
                allocated_gpu=float(values[-1]),describe=text)

def released(status):return status is None or (status['phase'] in TERMINAL and status['allocated_gpu']==0)

def checkpoint_inventory(root):
    # Hash only committed checkpoints after the old allocation is released. Never load/rewrite tensors.
    return {str(f.relative_to(root)):dict(bytes=f.stat().st_size,sha256=sha(f))
            for f in root.rglob('*.pt') if f.is_file()}

def submit_command(job,record,python):
    return ['runai','training','standard','submit',job,'--project',PROJECT,
        '--image','nvcr.io/nvidia/pytorch:25.06-py3',
        '--gpu-devices-request','1','--gpu-request-type','portion','--gpu-portion-request','0.5',
        '--cpu-core-request','4','--cpu-memory-request','24G',
        '--existing-pvc','claimname=persistant-datasource-runai-cluster1-f06e9,path=/workspace/persist',
        '--environment-variable',f'PATCH_RECORD={record}',
        '--auto-deletion-time-after-completion','10m','--backoff-limit','0','--restart-policy','Never',
        '--command','--','timeout','--kill-after=2m','72h',str(python),str(record/'worker.py'),str(record)]

def switch(base=BASE):
    base=Path(base);root=base/'experiments/alternative-models'/TAG
    root.mkdir(parents=True,exist_ok=True)
    with (root/'.allocation-switch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if datetime.now(timezone.utc)>=datetime.fromisoformat(DEADLINE):raise ValueError('Tuesday noon Eastern deadline has passed')
        if (root/'summary.json').exists() and json.loads((root/'summary.json').read_text()).get('complete'):
            raise ValueError('Experiment is already complete; no replacement submitted')
        code=base/'experiments/alternative-models/checkouts'/f'he-cptac65-{COMMIT}'
        head=call(['git','-C',code,'rev-parse','HEAD']).stdout.strip()
        if head!=COMMIT:raise ValueError('Scientific checkout identity differs')
        call(['git','-C',code,'diff','--exit-code','HEAD'])
        manifest=root/'manifest/manifest.json'
        facts=json.loads(manifest.read_text())
        if (facts['protocol'],facts['cptac_test_patients'],facts['cptac_development_patients'],facts['tcga_development_patients']) != (
            'he-mixed-cohort-cptac65-holdout-v1',54,29,151):raise ValueError('Unexpected scientific manifest; no scheduler changes')
        initial_manifest_sha=sha(manifest)
        python=base/'alternative-models-training-env/bin/python'
        if not python.is_file():raise ValueError('Existing training environment is missing')
        # Validate all local inputs before touching a workload; the existing immutable manifest is reused.
        env=os.environ.copy();env.update(PYTHONPATH=str(code),LD_PRELOAD='',
            LD_LIBRARY_PATH=str(base/'alternative-models-training-env/lib/python3.12/site-packages/torch/lib'))
        result=subprocess.run([str(python),'-u','-m','alternative_models.he_deadline.cli','prepare'],env=env)
        if result.returncode:raise ValueError('Input verification failed; no scheduler changes')
        if sha(manifest)!=initial_manifest_sha:raise ValueError('Manifest changed during input verification')
        call(['runai','cluster','set','runai-cluster1'])
        call(['runai','training','standard','suspend','--help'])
        # Also recognize a timestamped replacement created by an earlier retry.
        names={HALF}
        for name in root.glob('runai/*/job-name.txt'):
            value=name.read_text().strip()
            if value.startswith('mgmt-he-cptac65-aug-half-'):names.add(value)
        known={name:describe(name) for name in sorted(names)}
        for name,status in known.items():
            if status and not released(status):
                if status['requested_gpu']!=.5:raise ValueError('Unexpected allocation on an existing half-GPU name')
                print(f'Half-GPU job already active or queued: {name}. No duplicate submitted.');return
        job=HALF if known[HALF] is None else 'mgmt-he-cptac65-aug-half-'+datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')
        record=root/'runai'/(datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')+'-allocation-half')
        record.mkdir(parents=True,exist_ok=False)
        for name in ['switch.py','worker.py']:
            shutil.copy2(Path(__file__).with_name(name),record/name)
        (record/'job-name.txt').write_text(job+'\n')
        plan=dict(gpu_request=.5,job=job,previous_job=FULL,code=str(code),code_commit=COMMIT,
            root=str(root),manifest_sha256=initial_manifest_sha,input_signature=facts['input_signature'],
            cpu_cores=4,cpu_memory='24G',batch_size=facts['training']['batch_size'],
            scientific_settings_changed=False,deadline_utc=DEADLINE,
            created_utc=datetime.now(timezone.utc).isoformat(),
            control_sha256={name:sha(record/name) for name in ['switch.py','worker.py']})
        atomic(record/'allocation.json',plan)
        old=describe(FULL)
        atomic(record/'previous-workload-before.json',old)
        if old and not released(old):
            print(f'Suspending only {FULL} ({old["phase"]}); all saved checkpoints stay on persistent storage.',flush=True)
            result=call(['runai','training','standard','suspend',FULL,'--project',PROJECT]);print(result.stdout,flush=True)
        limit=time.monotonic()+300
        while not released(describe(FULL)):
            if time.monotonic()>=limit:raise ValueError('Old workload has not released its GPU; no replacement submitted. Rerun the same command later.')
            time.sleep(5)
        atomic(record/'previous-workload-after.json',describe(FULL))
        atomic(record/'preserved-checkpoints.json',checkpoint_inventory(root))
        command=submit_command(job,record,python);atomic(record/'submit-command.json',command)
        print('Submitting 0.5 GPU: same code, manifest, 58,004 accepted variants, batch size, learning rates and output paths.',flush=True)
        result=call(command,False,timeout=120)
        (record/'submission.txt').write_text(result.stdout+result.stderr)
        print(result.stdout+result.stderr,flush=True)
        if result.returncode:raise RuntimeError('Old request is suspended and saved data preserved. New submission failed; fix the displayed scheduler error and rerun this same script.')
        atomic(root/'current-allocation.json',{**plan,'record':str(record),'submitted':True})
        print(f'Submitted: {job}\nGPU request: 0.5\nLog: {record}/runtime.log\nManifest unchanged: {manifest}\nOther workloads were not changed.',flush=True)

def status(base=BASE):
    root=Path(base)/'experiments/alternative-models'/TAG
    result=call(['runai','training','standard','list','--project',PROJECT],False);print(result.stdout+result.stderr)
    f=root/'current-allocation.json'
    if f.exists():print(json.dumps(json.loads(f.read_text()),indent=2))
    for name in ['runtime_forecast.json','summary.json','last_failure.json']:
        f=root/name
        if f.exists():print(name,json.dumps(json.loads(f.read_text()),indent=2))
    logs=list(root.glob('runai/*/runtime.log'))
    if logs:
        f=max(logs,key=lambda x:x.stat().st_mtime);print('Latest log:',f)
        print('\n'.join(f.read_text(errors='replace').splitlines()[-25:]))

if __name__=='__main__':
    os.environ['PATH']=str(BASE/'bin')+':/root/.runai/bin:'+os.environ.get('PATH','')
    os.environ['RUNAI_CLI_CONFIG_PATH']=str(BASE/'runai-config')
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('mode',choices=['switch','status'],default='switch',nargs='?')
    try:
        args=parser.parse_args();switch() if args.mode=='switch' else status()
    except Exception as e:raise SystemExit('Half-GPU switch stopped: '+str(e))
