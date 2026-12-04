#!/usr/bin/env python3
"""Resource-only envelope: original scientific code, renewed timing, truthful hardware metadata."""
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from switch import atomic,sha


def prepare_resource_run(record):
    record=Path(record);plan=json.loads((record/'allocation.json').read_text())
    root=Path(plan['root']);manifest=root/'manifest/manifest.json'
    if sha(manifest)!=plan['manifest_sha256']:raise ValueError('Scientific manifest changed; no worker started')
    if plan['gpu_request']!=.5:raise ValueError('This control package permits only 0.5 GPU')
    for name,digest in plan['control_sha256'].items():
        if sha(record/name)!=digest:raise ValueError('Resource wrapper changed after submission')
    # Original Python owns run.lock while training. Do not move benchmark files if it is alive.
    with (root/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        source=root/'benchmark'
        if source.exists():
            archive=record/'previous-allocation-benchmark'
            if archive.exists():raise ValueError('Benchmark archive already exists; no original files replaced')
            source.rename(archive)
            atomic(record/'benchmark-archive.json',dict(original_path=str(source),preserved_at=str(archive),
                reason='Remeasure GPU throughput after resource change; preserve old benchmark bytes and path mapping'))
        for name in ['runtime_forecast.json','hardware.json']:
            old=root/name
            if old.exists():
                dest=record/('previous-'+name)
                if not dest.exists():dest.write_bytes(old.read_bytes())
                if name=='hardware.json':
                    # Metadata only: remove the stale root copy so the observer cannot mistake
                    # it for the new worker's report. The exact old bytes are preserved above.
                    old.unlink()
    return plan


def correct_hardware(record,plan,started_ns):
    """The original CLI hardcodes request=1.0; fix that one metadata field, never scientific state."""
    record=Path(record);hardware=Path(plan['root'])/'hardware.json'
    if not hardware.exists() or hardware.stat().st_mtime_ns<started_ns:return False
    data=json.loads(hardware.read_text())
    if data.get('allocation_record')==str(record/'allocation.json'):return True
    atomic(record/'hardware-before-resource-correction.json',data)
    actual=dict(data,original_code_declared_gpu_request=data.get('gpu_request'),
                gpu_request=.5,allocation_record=str(record/'allocation.json'))
    atomic(hardware,actual)
    atomic(record/'hardware-correction.json',dict(changed=['gpu_request','original_code_declared_gpu_request','allocation_record'],
        scientific_config_changed=False,hardware_sha256=sha(hardware)))
    return True


def main(record):
    record=Path(record);plan=prepare_resource_run(record)
    code=Path(plan['code']);env=os.environ.copy();env['PATCH_RECORD']=str(record)
    started=0  # prepare_resource_run archived the prior hardware report; next report is current.
    child=subprocess.Popen(['bash',str(code/'alternative_models/he_deadline/job.sh'),'worker'],env=env,start_new_session=True)
    def stop(signum,frame):
        if child.poll() is None:os.killpg(child.pid,signum)
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    corrected=False
    while child.poll() is None:
        if not corrected:corrected=correct_hardware(record,plan,started)
        time.sleep(1)
    if not corrected:correct_hardware(record,plan,started)
    atomic(record/'worker-exit.json',dict(returncode=child.returncode,checkpoints_preserved=True,
        gpu_request=.5,scientific_code_commit=plan['code_commit']))
    return child.returncode if child.returncode>=0 else 128-child.returncode

if __name__=='__main__':raise SystemExit(main(sys.argv[1]))
