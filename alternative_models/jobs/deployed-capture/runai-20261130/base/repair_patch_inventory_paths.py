"""Recover failed-startup metadata only after proving checkout-path-only differences."""
import contextlib
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

BASE = Path('/workspace/persist/crivas4-microscopy')
EXP = BASE/'experiments/alternative-models'
OLD_SHA = '163f384f2eadfcc25c026529d90546601c8770be'
NEW_SHA = '1614c6fa30b0c4542a75a0f9ac53993a944e36e6'
OLD_CODE = EXP/('checkouts/he-patch-'+OLD_SHA)
NEW_CODE = EXP/('checkouts/he-patch-'+NEW_SHA)
ROOT = EXP/'he-patch-convnext-v2-t-v1'
PYTHON = BASE/'alternative-models-training-env/bin/python'


def fingerprint(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,allow_nan=False,
        separators=(',',':')).encode()).hexdigest()


def comparable(facts, checkout_roots):
    value = json.loads(json.dumps(facts,allow_nan=False))
    evidence = value.pop('evidence')
    if value.pop('evidence_sha256') != fingerprint(evidence):
        raise ValueError('Saved inventory evidence checksum is inconsistent; stopped.')
    aliases = {str(Path(root)/'manifests'/name):'canonical-manifest:'+name
               for root in checkout_roots
               for name in ('patient_folds.csv','patient_labels.csv')}
    normalized = {aliases.get(name,name):digest for name,digest in evidence.items()}
    if len(normalized) != len(evidence):
        raise ValueError('Ambiguous manifest aliases; stopped.')
    expected = {'canonical-manifest:patient_folds.csv','canonical-manifest:patient_labels.csv'}
    if not expected <= set(normalized):
        raise ValueError('Unrecognized canonical-manifest locations; stopped.')
    value['evidence'] = normalized
    return value


def assert_same(old, fresh, checkout_roots):
    before, after = comparable(old,checkout_roots), comparable(fresh,checkout_roots)
    if before != after:
        changed = sorted(k for k in set(before)|set(after) if before.get(k)!=after.get(k))
        details=''
        if 'evidence' in changed:
            keys=sorted(k for k in set(before['evidence'])|set(after['evidence'])
                        if before['evidence'].get(k)!=after['evidence'].get(k))
            details='; differing evidence files: '+', '.join(keys[:8])
        raise ValueError('A real input/content difference remains in '+', '.join(changed)+details+
                         '; no metadata archived and no job submitted.')


def assert_untrained(root):
    # This repair must never migrate or discard model progress/results.
    for name in ('smoke','cv'):
        folder = root/name
        if not folder.exists():
            continue
        if any(folder.rglob('*.pt')) or any(folder.rglob('complete.json')) or (folder/'summary.json').exists():
            raise ValueError('Training/checkpoint/completion files exist in '+str(folder)+
                             '; this startup-only repair refuses to proceed.')
    if (root/'cv').exists():
        raise ValueError('A CV output directory already exists; stopped to preserve it.')


def archive_startup(root, fresh, checkout_roots):
    assert_untrained(root)
    if not (root/'preflight/input_inventory.json').is_file():
        raise ValueError('Expected failed preflight inventory is missing; stopped.')
    targets=[]
    for name in ('preflight','smoke'):
        folder=root/name
        if not folder.exists():
            continue
        source=folder/'input_inventory.json'
        if not source.is_file():
            raise ValueError('Missing recorded inventory in '+str(folder)+'; stopped.')
        assert_same(json.loads(source.read_text()),fresh,checkout_roots)
        targets.append((name,folder,hashlib.sha256(source.read_bytes()).hexdigest()))
    archive=root/('startup-path-recovery-'+datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S-%f'))
    archive.mkdir()
    receipt=dict(reason='Canonical manifest checkout paths changed; all semantic input content equal',
                 fresh_evidence_sha256=fresh['evidence_sha256'],
                 scientific_trainer_files_changed=False,
                 inventories={name:digest for name,_,digest in targets},
                 archived_directories=[name for name,_,_ in targets])
    (archive/'recovery.json').write_text(json.dumps(receipt,indent=2)+'\n')
    for name,folder,_ in targets:
        folder.rename(archive/name)
    return archive


def main():
    if not PYTHON.is_file():
        raise RuntimeError('Existing training Python is missing: '+str(PYTHON))
    if Path(sys.executable).absolute()!=PYTHON:
        env=dict(os.environ,LD_PRELOAD='',
            LD_LIBRARY_PATH=str(BASE/'alternative-models-training-env/lib/python3.12/site-packages/torch/lib'),
            PYTHONPATH=str(NEW_CODE), OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
        env.pop('PYTHONHOME',None)
        os.execve(str(PYTHON),[str(PYTHON),str(Path(__file__).absolute())],env)
    for code,expected in ((OLD_CODE,OLD_SHA),(NEW_CODE,NEW_SHA)):
        actual=subprocess.check_output(['git','-C',str(code),'rev-parse','HEAD'],text=True).strip()
        if actual!=expected:
            raise RuntimeError('Unexpected checkout identity: '+str(code))
    subprocess.run(['git','-C',str(NEW_CODE),'diff','--exit-code',OLD_SHA,NEW_SHA,'--',
        'alternative_models/patch_level/cli.py','alternative_models/patch_level/protocol.py',
        'alternative_models/patch_level/runtime.py'],check=True)
    with contextlib.ExitStack() as stack:
        for name in ('.submit.lock','.worker.lock'):
            lock=stack.enter_context((ROOT/name).open('a'))
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        sys.path.insert(0,str(NEW_CODE/'data_prep'))
        sys.path.insert(0,str(NEW_CODE))
        from alternative_models.patch_level.protocol import inventory
        _,_,fresh=inventory(BASE/'packages/AB_qc-v5',EXP/'direct-wsi-roi-v1',NEW_CODE,0.5)
        archive=archive_startup(ROOT,fresh,(OLD_CODE,NEW_CODE))
        print('Verified: only checkout paths changed; all input content is identical.',flush=True)
        print('Failed startup metadata preserved at: '+str(archive),flush=True)
    # The native1 launcher retains the original model/data settings and worker-side library repair.
    subprocess.run(['bash',str(NEW_CODE/'alternative_models/patch_level/job.sh'),'submit'],check=True)


if __name__=='__main__':
    try:
        main()
    except (ValueError,RuntimeError,BlockingIOError,subprocess.CalledProcessError) as exc:
        raise SystemExit('Recovery stopped: '+str(exc))
