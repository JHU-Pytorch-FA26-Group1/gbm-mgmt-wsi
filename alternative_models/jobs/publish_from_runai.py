"""Publish prepared branches using RunAI's saved GitHub CLI login; never touches jobs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from datetime import datetime, timezone

REMOTE='https://github.com/JHU-Pytorch-FA26-Group1/gbm-mgmt-wsi.git'
CATALOG='repro/training-job-catalog'
RESUME='repro/paired-cv-resumable'

def run(args, cwd=None, capture=False, env=None):
 return subprocess.check_output(args,cwd=cwd,env=env,text=True).strip() if capture else subprocess.run(args,cwd=cwd,env=env,check=True)

def publish(base, bundle):
 base,bundle=Path(base).resolve(),Path(bundle).resolve()
 env=dict(os.environ)
 env.update(GH_CONFIG_DIR=str(base/'github-cli-config'),GIT_TERMINAL_PROMPT='0',
            PATH=str(base/'bin')+':/root/.runai/bin:'+env.get('PATH',''))
 gh=shutil.which('gh',path=env['PATH'])
 if not gh:
  candidates=[base/'github-cli/bin/gh',base/'gh/bin/gh',*sorted(base.glob('gh_*/bin/gh'))]
  gh=next((str(p) for p in candidates if p.is_file() and os.access(p,os.X_OK)),None)
 if not gh:raise RuntimeError('GitHub CLI not found; no repository or job was modified')
 # Authentication stays in saved configuration, never in command arguments or Git files.
 subprocess.run([gh,'auth','status','--hostname','github.com'],env=env,check=True)
 subprocess.run([gh,'auth','setup-git','--hostname','github.com'],env=env,check=True)
 work=base/'experiments/alternative-models/publication/training-job-catalog'
 if not work.exists():
  work.parent.mkdir(parents=True,exist_ok=True)
  source=base/'gbm-mgmt-wsi-alternative-models'
  if source.is_dir():
   run(['git','clone','--no-hardlinks','--no-checkout',str(source),str(work)],env=env)
  else:
   run(['git','clone','--filter=blob:none','--no-checkout',REMOTE,str(work)],env=env)
  run(['git','remote','set-url','origin',REMOTE],cwd=work,env=env)
  run(['git','checkout','--detach','HEAD'],cwd=work,env=env)
  run(['git','bundle','verify',str(bundle)],cwd=work,env=env)
  run(['git','fetch',str(bundle),'refs/heads/'+CATALOG+':refs/heads/'+CATALOG],cwd=work,env=env)
  run(['git','checkout',CATALOG],cwd=work,env=env)
 else:
  if run(['git','remote','get-url','origin'],cwd=work,capture=True,env=env)!=REMOTE:
   raise RuntimeError('Existing publication checkout has an unexpected remote')
  if run(['git','branch','--show-current'],cwd=work,capture=True,env=env)!=CATALOG:
   raise RuntimeError('Existing publication checkout has an unexpected branch')
  if run(['git','status','--porcelain'],cwd=work,capture=True,env=env):
   raise RuntimeError('Publication checkout is dirty; inspect it before retrying')
  # Fast-forward only, so a retry never discards previous captured metadata.
  run(['git','fetch',str(bundle),'refs/heads/'+CATALOG],cwd=work,env=env)
  run(['git','merge','--ff-only','FETCH_HEAD'],cwd=work,env=env)
 run(['git','fetch',str(bundle),'refs/heads/'+RESUME+':refs/heads/'+RESUME],cwd=work,env=env)
 # Publication-only author config. Do not change the team or live scientific checkouts.
 run(['git','config','user.name','Codex'],cwd=work,env=env)
 run(['git','config','user.email','codex@openai.com'],cwd=work,env=env)
 capture=work/'alternative_models/jobs/deployed-capture/runai-20261130'
 if not capture.exists():
  report=run(['python3',str(work/'alternative_models/jobs/capture_live_scripts.py'),
              '--base',str(base),'--out',str(capture)],cwd=work,capture=True,env=env)
  print('Deployed source capture: '+report,flush=True)
  run(['git','add','--','alternative_models/jobs/deployed-capture'],cwd=work,env=env)
  run(['git','diff','--cached','--check'],cwd=work,env=env)
  run(['git','commit','-m','Archive actual RunAI launchers with source hashes'],cwd=work,env=env)
 # Confirm staged/committed source bytes before publishing; never include a data tree.
 for manifest in (work/'alternative_models/jobs/source_manifest.json',capture/'manifest.json'):
  entries=json.loads(manifest.read_text())['files']
  for row in entries:
   path=(work/row['path']) if manifest.name=='source_manifest.json' else (capture/row['path'])
   data=subprocess.check_output(['git','show','HEAD:'+path.relative_to(work).as_posix()],cwd=work,env=env)
   if hashlib.sha256(data).hexdigest()!=row['sha256']:
    raise RuntimeError('Committed source bytes do not match the provenance manifest: '+str(path))
 refs=['refs/heads/'+CATALOG,'refs/heads/'+RESUME]
 run(['git','push','--atomic','origin',*refs],cwd=work,env=env)
 expected={ref:run(['git','rev-parse',ref],cwd=work,capture=True,env=env) for ref in refs}
 actual=dict((ref,sha) for sha,ref in (line.split() for line in run(['git','ls-remote','origin',*refs],cwd=work,capture=True,env=env).splitlines()))
 if expected!=actual:raise RuntimeError('Remote branch verification failed; inspect the push output')
 receipt=dict(verified_at=datetime.now(timezone.utc).isoformat(),remote=REMOTE,branches=expected,
              publication_checkout=str(work),jobs_modified=False)
 receipt_path=base/'experiments/alternative-models/publication/training-job-push-receipt.json'
 receipt_path.write_text(json.dumps(receipt,indent=2)+'\n')
 print('Verified GitHub publication. No training or generation job was changed.',flush=True)
 print('Catalog: https://github.com/JHU-Pytorch-FA26-Group1/gbm-mgmt-wsi/blob/'+CATALOG+'/alternative_models/jobs/README.md')
 print('Receipt: '+str(receipt_path))

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--base',type=Path,default=Path('/workspace/persist/crivas4-microscopy'))
 p.add_argument('--bundle',type=Path,required=True)
 args=p.parse_args()
 try:publish(args.base,args.bundle)
 except (RuntimeError,subprocess.CalledProcessError) as e:raise SystemExit('Publication stopped: '+str(e))
