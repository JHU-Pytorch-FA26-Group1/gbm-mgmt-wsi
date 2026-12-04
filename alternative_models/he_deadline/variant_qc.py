"""Discover immutable QC evidence and finish missing CPU shards with frozen v4 code."""
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from alternative_models.patch_level import protocol as p

PRUNE={'.git','__pycache__','variants','classifier_tiles','native_inputs','originals',
       'reconstruction_eta0','crops','tiles','code','checkouts','qc-code','node_modules'}

def require(ok,message):
    if not ok:raise ValueError(message)

def discover(roots):
    """Search metadata only, including QC outputs kept outside the generation tree."""
    seen=set();found=[]
    for root in roots:
        root=Path(root)
        if not root.is_dir():continue
        for folder,dirs,names in os.walk(root,followlinks=False):
            dirs[:]=[n for n in dirs if n not in PRUNE and '.incomplete-' not in n and not n.endswith('.venv')]
            if 'accepted.csv' not in names:continue
            receipt=Path(folder)/'receipt.json'
            if not receipt.is_file() or str(receipt.resolve()) in seen:continue
            seen.add(str(receipt.resolve()))
            try:record=json.loads(receipt.read_text())
            except (ValueError,OSError):continue
            if record.get('complete') and record.get('protocol')=='synthetic-light-v4':
                found.append((Path(folder)/'accepted.csv',receipt,record))
    return found

class QCManager:
    def __init__(self,base):
        self.base=Path(base)
        self.pilot=self.base/'GBM_MGMT/hismmdm-pilot'
        self.templates=self.pilot/'half-B-fold-0-matched-32000/templates'
        self.reference_path=self.templates/'shard-0-light-qc-v4-receipt.json'
        self.reference=json.loads(self.reference_path.read_text())
        require(self.reference.get('complete') and self.reference.get('protocol')=='synthetic-light-v4',
                'Missing/incorrect frozen v4 policy receipt')
        require(self.reference['effective_policy']['blur_reject_below']==10,
                'Frozen v4 receipt does not record blur cutoff 10')
        self.out=self.base/'experiments/alternative-models/he-convnext-cptac65-aug-full-v1/preflight-qc'
        self.roots=[self.pilot,self.base/'experiments',
            self.base/'gbm-mgmt-wsi-alternative-models/experiments',self.base/'gbm-mgmt-wsi/experiments',
            self.base/'packages']

    def discover(self):return discover(self.roots)

    def policy_check(self,record):
        for key in ('protocol','effective_policy','runtime','parent_policy_sha256','tiling_sha256'):
            require(record.get(key)==self.reference.get(key),f'QC differs from frozen v4 evidence: {key}')

    def _git(self,repo,*args):
        return subprocess.check_output(['git','-C',str(repo),*args],stderr=subprocess.PIPE,timeout=30)

    def frozen_code(self):
        ref=self.reference;commit=ref['repo_commit']
        require(re.fullmatch('[0-9a-f]{40}',commit) is not None,'Invalid recorded QC Git commit')
        expected={}
        names=set()
        script=self.templates/'qc_synthetics_light.py'
        for name,digest in ref['code_sha256'].items():
            filename=Path(name).name
            if filename=='qc_synthetics_light.py':
                require(p.sha(script)==digest,'Frozen QC runner template changed')
            else:
                expected[f'data_prep/{filename}']=digest;names.add(filename)
        require(names=={'qc.py','slides.py','common.py','grandqc.py','download.py'},'Unexpected QC dependency set')
        expected.update({'configs/qc_policy.yaml':ref['parent_policy_sha256'],
                         'configs/tiling.yaml':ref['tiling_sha256']})
        target=self.base/'experiments/alternative-models/qc-code'/f'he-variants-{p.fingerprint(expected)[:16]}'
        def verify():
            require(self._git(target,'rev-parse','HEAD').decode().strip()==commit,'QC snapshot commit changed')
            for name,digest in expected.items():require(p.sha(target/name)==digest,f'QC snapshot changed: {name}')
            require(not self._git(target,'diff','--name-only','HEAD').strip(),'QC snapshot has edited tracked files')
        if target.exists():verify();return target,script
        target.parent.mkdir(parents=True,exist_ok=True)
        for repo in [self.base/'gbm-mgmt-wsi-alternative-models',self.base/'gbm-mgmt-wsi']:
            try:
                for name,digest in expected.items():
                    import hashlib
                    require(hashlib.sha256(self._git(repo,'show',f'{commit}:{name}')).hexdigest()==digest,
                            f'Historical QC Git bytes differ: {name}')
            except (subprocess.CalledProcessError,subprocess.TimeoutExpired,ValueError):continue
            self._git(repo,'worktree','add','--detach',str(target),commit)
            verify()
            p.atomic_json(target.with_suffix('.json'),dict(commit=commit,files=expected,
                receipt_sha256=p.sha(self.reference_path),purpose='Frozen CPU QC only'))
            return target,script
        raise ValueError(f'No local Git checkout contains the exact frozen QC revision {commit}; no QC was run')

    def complete(self,tag,batch,shard):
        """Run no generation code, no new review policy, no package installs, no GPU job."""
        self.out.mkdir(parents=True,exist_ok=True)
        with (self.out/'qc.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            folder=self.out/tag/f'shard-{shard}'
            receipt=folder/'receipt.json'
            if receipt.exists():
                try:record=json.loads(receipt.read_text())
                except (ValueError,OSError):record={}
                if record.get('complete') is True:
                    self.policy_check(record)
                    return folder/'accepted.csv',receipt,record
            code,script=self.frozen_code()
            if folder.exists():folder.rename(folder.with_name(folder.name+f'.incomplete-{time.time_ns()}'))
            folder.parent.mkdir(parents=True,exist_ok=True)
            python=self.base/'patch-env/bin/python'
            require(python.is_file(),'The existing patch-env Python is missing; no environment was changed')
            env=os.environ.copy()
            env.update(LD_PRELOAD='',LD_LIBRARY_PATH=str(self.base/'patch-env/lib/python3.12/site-packages/torch/lib'))
            env.update({k:'1' for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS')})
            command=[str(python),str(script),'--repo',str(code),'--batch',str(batch),
                     '--shard',str(shard),'--blur-reject-below','10','--out',str(folder)]
            print(f'{tag}/shard-{shard}: no matching saved QC receipt; completing CPU v4 QC, no image generation',flush=True)
            log=folder.parent/f'shard-{shard}-qc.log'
            with log.open('a') as stream:
                stream.write('COMMAND '+json.dumps(command)+'\n');stream.flush()
                run=subprocess.run(command,env=env,stdout=stream,stderr=subprocess.STDOUT)
            if run.returncode:
                tail='\n'.join(log.read_text(errors='replace').splitlines()[-20:])
                raise RuntimeError(f'CPU QC stopped; log: {log}\n{tail}')
            record=json.loads(receipt.read_text());self.policy_check(record)
            require(record.get('complete'),'CPU QC did not complete')
            p.atomic_json(folder.parent/f'shard-{shard}-completion.json',dict(cpu_qc_complete=True,
                no_generation=True,receipt=str(receipt),receipt_sha256=p.sha(receipt)))
            return folder/'accepted.csv',receipt,record
