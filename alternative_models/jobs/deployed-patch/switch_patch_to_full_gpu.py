"""Preserve a verified full-run snapshot, then resume this patch experiment on one full GPU.
Run with python3; --rate records/compares two checkpoints saved after migration.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone

BASE=Path('/workspace/persist/crivas4-microscopy')
EXP=BASE/'experiments/alternative-models'
ROOT=EXP/'he-patch-convnext-v2-t-v1'
CODE=EXP/'checkouts/he-patch-1614c6fa30b0c4542a75a0f9ac53993a944e36e6'
PYTHON=BASE/'alternative-models-training-env/bin/python'
OLD='mgmt-he-patch-convnext-v2-t-workers0'
CANDIDATES=(OLD,OLD+'-half',OLD+'-full',OLD+'-half-return')
GENERATION=datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S%f')
NEW=OLD+'-full-'+GENERATION
assert len(NEW)<=63
SOURCE_SHA='a49a89802b6f4113aba7a0b09ba6c559e453ab99f26243b329dc7829d14d3a7b'


def environment():
    env=dict(os.environ)
    env.update(PATH=str(BASE/'bin')+':/root/.runai/bin:'+env.get('PATH',''),
               RUNAI_CLI_CONFIG_PATH=str(BASE/'runai-config'), LD_PRELOAD='',
               LD_LIBRARY_PATH=str(BASE/'alternative-models-training-env/lib/python3.12/site-packages/torch/lib'),
               PYTHONPATH=str(CODE), OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    env.pop('PYTHONHOME',None)
    return env


def run(args, capture=False):
    result=subprocess.run([str(x) for x in args],env=environment(),text=True,
                          stdout=subprocess.PIPE if capture else None,
                          stderr=subprocess.STDOUT if capture else None)
    if result.returncode:
        if result.stdout: print(result.stdout,flush=True)
        raise RuntimeError('Command failed: '+' '.join(str(x) for x in args[:5]))
    return result.stdout if capture else ''


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()


def derive_launcher(source):
    if hashlib.sha256(source.encode()).hexdigest()!=SOURCE_SHA:
        raise ValueError('The quarter-GPU launcher differs from the verified version; stopped before suspension.')
    edits=[('--gpu-portion-request 0.25','--gpu-portion-request 1'),
           ('JOB='+OLD,'JOB='+NEW),
           ('GPU request: 0.25','GPU request: 1.0'),
           ('RECORD="$ROOT/runai/$(date -u +%Y%m%d-%H%M%S)-workers0"',
            'RECORD="$ROOT/runai/'+GENERATION+'-full-preserved"'),
           ('a NEW 0.25 GPU job','a NEW 1.0 GPU job')]
    text=source
    for before,after in edits:
        if text.count(before)!=1:raise ValueError('Unexpected launcher layout: '+before)
        text=text.replace(before,after,1)
    return text


def workload_row(listing,name):
    for line in listing.splitlines():
        parts=line.split()
        if parts and parts[0]==name:return parts
    return None


def released(listing,name):
    row=workload_row(listing,name)
    if row is None:return True
    try:allocation=float(row[-1])
    except ValueError:return False
    # Both scheduler state and actual GPU release must agree.
    return allocation==0 and len(row)>3 and row[3].lower() in (
        'stopped','suspended','failed','succeeded','completed','deleted')



def candidate_names():
    names=set(CANDIDATES)
    receipt=ROOT/'full-gpu-migration.json'
    if receipt.exists():
        previous=json.loads(receipt.read_text()).get('new_job','')
        suffix=previous.removeprefix(OLD+'-full-') if isinstance(previous,str) else ''
        if isinstance(previous,str) and previous.startswith(OLD+'-full-') and suffix.isdigit():
            names.add(previous)
    return sorted(names)


def preserve_run(root,code,destination,tracked,launcher=None,updater=None):
    """Independent byte copies of every live-run file and tracked code; publish only after hashing."""
    root,code,destination=map(Path,(root,code,destination))
    if destination.resolve().is_relative_to(root.resolve()):
        raise ValueError('Snapshot must be outside the live run directory.')
    destination.parent.mkdir(parents=True,exist_ok=True)
    temporary=destination.with_name(destination.name+'.partial')
    temporary.mkdir()
    files={};total=0;last_notice=time.monotonic()

    def copy_one(source,relative):
        nonlocal total,last_notice
        source=Path(source)
        if source.is_symlink() or not source.is_file():
            raise ValueError('Snapshot source is not a regular file: '+str(source))
        target=temporary/relative
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(source,target)
        with target.open('rb') as stream:os.fsync(stream.fileno())
        digest=sha(source)
        if digest!=sha(target):
            raise ValueError('Snapshot verification failed: '+str(relative))
        size=target.stat().st_size
        files[str(relative)]=dict(sha256=digest,bytes=size)
        total+=size
        if time.monotonic()-last_notice>=20:
            print(f'Snapshot verified {len(files):,} files, {total/2**30:.2f} GiB...',flush=True)
            last_notice=time.monotonic()

    paths=sorted(root.rglob('*'))
    if any(p.is_symlink() for p in paths):raise ValueError('Run snapshot contains a symbolic link.')
    for directory in (p for p in paths if p.is_dir()):
        (temporary/'run'/directory.relative_to(root)).mkdir(parents=True,exist_ok=True)
    for source in (p for p in paths if p.is_file()):
        copy_one(source,Path('run')/source.relative_to(root))
    for name in tracked:
        relative=Path(name)
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('Unsafe tracked-code path.')
        copy_one(code/relative,Path('code')/relative)
    if launcher:copy_one(launcher,Path('next-launcher.sh'))
    if updater:copy_one(updater,Path('migration-script.py'))
    manifest=dict(created_at=datetime.now(timezone.utc).isoformat(),live_run=str(root),
                  scientific_code=str(code),files=files,total_bytes=total)
    manifest_path=temporary/'manifest.json'
    manifest_path.write_text(json.dumps(manifest,indent=2)+'\n')
    (temporary/'RESTORE.txt').write_text(
        'run/ is an independent copy of the experiment at the allocation change.\n'
        'code/ contains the tracked scientific source. manifest.json records every file SHA-256.\n'
        'Preserve the current live folder separately before restoring run/ to its original path.\n'
        'Restore only while all patch workers are stopped. Original datasets remain in their recorded persistent paths.\n')
    complete=temporary/'complete.json'
    complete.write_text(json.dumps(dict(complete=True,files=len(files),total_bytes=total,
                                       manifest_sha256=sha(manifest_path)),indent=2)+'\n')
    for path in (manifest_path,temporary/'RESTORE.txt',complete):
        with path.open('rb') as stream:os.fsync(stream.fileno())
    temporary.rename(destination)
    return manifest


def latest_checkpoint():
    files=list((ROOT/'cv').glob('fold-*/*/progress.pt'))
    if not files:raise ValueError('No saved full-run checkpoint found; no workload was suspended.')
    return max(files,key=lambda p:p.stat().st_mtime)


def checkpoint_info(path):
    # Trusted outputs of this trainer only; map everything to CPU, not the GPU.
    code="""import json,os,sys,torch
with open(sys.argv[1],'rb') as f:
    when=os.fstat(f.fileno()).st_mtime
    state=torch.load(f,map_location='cpu',weights_only=False)['state']
print(json.dumps(dict(path=sys.argv[1],mtime=when,epoch=state['epoch'],steps=state['steps'],
    processed=sum(x['patches'] for x in state['history'])+state['seen'])))
"""
    return json.loads(run([PYTHON,'-c',code,path],capture=True))


def unlocked():
    with (ROOT/'.worker.lock').open('a') as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return False
    return True


def wait_for_release(timeout=180):
    deadline=time.monotonic()+timeout
    while True:
        listing=run(['runai','training','standard','list','--project','runai-users'],capture=True)
        if all(released(listing,name) for name in candidate_names()) and unlocked():return
        if time.monotonic()>=deadline:
            raise RuntimeError('A previous patch workload has not fully released its allocation/worker lock yet. Check its status, then rerun this script.')
        print('Waiting for the old patch workload to release its GPU...',flush=True)
        time.sleep(5)


def migrate():
    if not PYTHON.is_file():raise ValueError('Existing training Python is missing.')
    run(['git','-C',CODE,'diff','--exit-code','HEAD'])
    if run(['git','-C',CODE,'rev-parse','HEAD'],True).strip()!='1614c6fa30b0c4542a75a0f9ac53993a944e36e6':
        raise ValueError('Unexpected scientific checkout; stopped.')
    if run(['git','-C',CODE,'status','--porcelain'],True).strip():
        raise ValueError('Scientific checkout contains local changes; stopped.')
    config=json.loads((ROOT/'cv/run_config.json').read_text())['config']
    if config.get('workers')!=0 or config.get('smoke') is not False or config.get('batch_size')!=32:
        raise ValueError('The existing full-run configuration is unexpected; stopped.')
    if (ROOT/'cv/summary.json').exists() and json.loads((ROOT/'cv/summary.json').read_text()).get('complete'):
        print('Full CV is already complete; no migration needed.');return
    sources=[BASE/'run_patch_inprocess.sh',ROOT/'runai/20261130-044122-workers0/worker.sh']
    source=next((p for p in sources if p.is_file() and sha(p)==SOURCE_SHA),None)
    if source is None:raise ValueError('Cannot find the verified quarter-GPU launcher; stopped.')
    text=derive_launcher(source.read_text())
    target=BASE/('run_patch_full_gpu_'+GENERATION+'.sh')
    if target.exists() and target.read_text()!=text:
        raise ValueError('The full-GPU launcher path already contains different code; stopped.')
    if not target.exists():
        target.write_text(text);target.chmod(0o500)
    run(['bash','-n',target])
    # Check all inputs, credentials and saved state before interrupting the old job.
    run(['bash',CODE/'alternative_models/patch_level/job.sh','preflight'])
    run(['runai','training','standard','suspend','--help'],True)
    listing=run(['runai','training','standard','list','--project','runai-users'],True)
    if workload_row(listing,NEW):
        raise ValueError('The full-GPU workload already exists; inspect it instead of submitting a duplicate.')
    tracked=run(['git','-C',CODE,'ls-files'],True).splitlines()
    files=[p for p in ROOT.rglob('*') if p.is_file()]
    if any(p.is_symlink() for p in ROOT.rglob('*')):
        raise ValueError('Run contains symbolic links; inspect their targets before taking an independent snapshot.')
    required=sum(p.stat().st_size for p in files)+sum((CODE/p).stat().st_size for p in tracked)
    if shutil.disk_usage(EXP).free<required+max(required//20,256*1024**2):
        raise ValueError('Insufficient space for a complete independent snapshot; no workload was suspended.')
    before=checkpoint_info(latest_checkpoint())
    stamp=datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S-%f')
    record=ROOT/('gpu-migration-full-'+stamp);record.mkdir()
    (record/'workloads-before.txt').write_text(listing)
    (record/'checkpoint-before.json').write_text(json.dumps(before,indent=2)+'\n')
    (record/'launcher.sha256').write_text(sha(target)+'  '+str(target)+'\n')
    print('Prepared: same code, batch size, workers, learning rates, folds and output paths; GPU allocation -> 1.0 (full GPU).',flush=True)
    suspended=[]
    for name in candidate_names():
        row=workload_row(listing,name)
        if row and not released(listing,name):
            print('Suspending only '+name+'; saved progress remains on persistent storage.',flush=True)
            run(['runai','training','standard','suspend',name,'--project','runai-users'])
            suspended.append(name)
    wait_for_release()
    path=latest_checkpoint();after=checkpoint_info(path)
    backup=record/'resume-checkpoint.pt';shutil.copy2(path,backup)
    after.update(sha256=sha(path),backup=str(backup),backup_sha256=sha(backup))
    if after['sha256']!=after['backup_sha256']:raise RuntimeError('Checkpoint backup verification failed; no new job submitted.')
    (record/'checkpoint-resume.json').write_text(json.dumps(after,indent=2)+'\n')
    print('Resume checkpoint: '+str(path)+f"; saved steps={after['steps']:,}, epoch={after['epoch']}",flush=True)
    # All previous writers have stopped; prevent another patch writer during backup.
    with (ROOT/'.worker.lock').open('a') as worker_lock:
        fcntl.flock(worker_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        snapshot=EXP/'preserved-runs'/ROOT.name/stamp
        try:
            preserve_run(ROOT,CODE,snapshot,tracked,launcher=target,updater=Path(__file__))
        except Exception:
            print('Snapshot did not complete. Live results/checkpoints remain intact; no new GPU job was submitted.',flush=True)
            raise
    print('Verified independent run snapshot: '+str(snapshot),flush=True)
    submitted=time.time()
    try:run(['bash',target,'submit'])
    except Exception:
        print('The old patch workload is suspended and its checkpoints are safe. New submission failed; rerun this script after correcting the reported error.',flush=True)
        raise
    receipt=dict(old_jobs=suspended,new_job=NEW,gpu_portion=1.0,submitted_at=submitted,
                 checkpoint=after,record=str(record),snapshot=str(snapshot))
    (ROOT/'full-gpu-migration.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print('Full-GPU job submitted. It resumes the SAME checkpoints; other jobs were not changed.',flush=True)
    print('To measure the new rate: python3 '+str(Path(__file__).absolute())+' --rate',flush=True)


def measure():
    receipt=json.loads((ROOT/'full-gpu-migration.json').read_text())
    current=checkpoint_info(latest_checkpoint())
    if current['mtime']<=receipt['submitted_at']:
        print('The full-GPU job has not saved a new CV checkpoint yet.');return
    sample=ROOT/'full-gpu-rate-sample.json'
    previous=json.loads(sample.read_text()) if sample.exists() else None
    if previous and previous['mtime']<=receipt['submitted_at']:
        previous=None
    if previous and previous['path']==current['path']:
        dt=current['mtime']-previous['mtime'];count=current['processed']-previous['processed']
        if dt>0 and count>0:
            print(f"Full-GPU measured throughput: {count/dt:.2f} training tiles/second over {dt/60:.1f} minutes.")
            print('Phase: '+str(Path(current['path']).parent))
        else:
            print('No newer checkpoint since the last sample; run --rate again after a few minutes.');return
    else:print('Saved the first full-GPU rate sample. Run --rate again after a few minutes.')
    sample.write_text(json.dumps(current,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--rate',action='store_true')
    args=parser.parse_args()
    try:
        with (ROOT/'.half-gpu-migration.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            measure() if args.rate else migrate()
    except (ValueError,RuntimeError,BlockingIOError,OSError) as exc:
        raise SystemExit('Full-GPU operation stopped: '+str(exc))
