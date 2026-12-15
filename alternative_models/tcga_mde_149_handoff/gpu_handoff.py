"""Pause the recorded workspace attention trainer, run Swin, then resume it.

Pure-stdlib supervision. PID/start/namespace checks and a detached watchdog.
No cluster scheduling changes, no trainer termination, no model-state edits.
The attention trainer and its CUDA allocation remain in RAM while paused.
"""
import argparse
from datetime import datetime,timezone
import fcntl
import gc
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import time
from inputs import BASE,OUT_REL,put,sha


def proc(pid):
    root=Path('/proc')/str(pid)
    try:
        text=(root/'stat').read_text();fields=text[text.rfind(')')+2:].split()
        return dict(pid=int(pid),start=fields[19],state=fields[0],parent=int(fields[1]),
            command=[p.decode() for p in (root/'cmdline').read_bytes().split(b'\0') if p])
    except (FileNotFoundError,ProcessLookupError):
        return None


def same(record):
    now=proc(record['pid'])
    return bool(now and now['start']==record['start'] and now['state']!='Z')


def namespace():
    return dict(host=socket.gethostname(),pid_namespace=os.readlink('/proc/self/ns/pid'),
        boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip())


def signal_exact(record,sig):
    try:
        fd=os.pidfd_open(record['pid'])
    except ProcessLookupError:
        return False
    try:
        if not same(record):
            return False
        signal.pidfd_send_signal(fd,sig)
        return True
    finally:
        os.close(fd)


def authorized_pauses(receipt):
    state=json.loads(receipt.read_text())
    if state['namespace']!=namespace() or state.get('restored'):
        raise ValueError('Handoff namespace differs or handoff is already restored')
    worker=state.get('analysis_process')
    if not worker or worker['pid']!=os.getpid() or not same(worker):
        raise ValueError('This worker is not the receipt-authorized Swin process')
    if state['script_sha256']!=sha(__file__) or not same(state['controller']):
        raise ValueError('Handoff controller/source identity no longer valid')
    result={}
    for r in state['pause_intentions']:
        now=proc(r['pid'])
        if not same(r) or now['state'] not in ('T','t'):
            raise ValueError('An owned trainer process is not identity-matched and stopped')
        result[r['pid']]=r
    return result


def children(root):
    allproc={}
    for path in Path('/proc').iterdir():
        if not path.name.isdigit():
            continue
        try:
            p=proc(int(path.name))
        except PermissionError:
            continue
        if p and p['state']!='Z':
            allproc[p['pid']]=p
    found={root['pid']:root}
    while True:
        new={pid:p for pid,p in allproc.items() if pid not in found and p['parent'] in found}
        if not new:
            return list(found.values())
        found.update(new)


def stop_exact(record):
    if not signal_exact(record,signal.SIGSTOP):
        raise ValueError('Trainer identity changed before pause')
    end=time.monotonic()+8
    while time.monotonic()<end:
        now=proc(record['pid'])
        if not same(record):
            raise ValueError('Trainer exited while being paused')
        if now['state'] in ('T','t'):
            return
        time.sleep(.05)
    raise ValueError('Trainer did not enter stopped state')


def stop_analysis(state):
    worker=state.get('analysis_process')
    if not worker or not same(worker):
        return
    for sig,seconds in ((signal.SIGTERM,10),(signal.SIGKILL,10)):
        signal_exact(worker,sig)
        end=time.monotonic()+seconds
        while same(worker) and time.monotonic()<end:
            time.sleep(.1)
        if not same(worker):
            return
    raise ValueError('Swin worker still present after termination; use resume to retry recovery')


def restore(receipt):
    with receipt.with_suffix('.restore.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        state=json.loads(receipt.read_text())
        if state['namespace']!=namespace():
            raise ValueError('Resume must run in the same workspace process namespace')
        if state.get('restored'):
            return state
        stop_analysis(state)
        resumed=[]
        for r in reversed(state['pause_intentions']):
            now=proc(r['pid'])
            if same(r) and now['state'] in ('T','t') and signal_exact(r,signal.SIGCONT):
                resumed.append(r['pid'])
        trainer=state['pause_intentions'][0]
        # SIGCONT delivery and /proc state change need not be simultaneous.
        end=time.monotonic()+5
        while same(trainer) and proc(trainer['pid'])['state'] in ('T','t') and time.monotonic()<end:
            time.sleep(.05)
        resumed_ok=bool(same(trainer) and proc(trainer['pid'])['state'] not in ('T','t'))
        still_paused=[r['pid'] for r in state['pause_intentions'] if same(r) and proc(r['pid'])['state'] in ('T','t')]
        state.update(restored=not still_paused,resumed_pids=resumed,still_paused_pids=still_paused,
            finished_utc=datetime.now(timezone.utc).isoformat(),
            trainer_resumed_same_pid_and_start=resumed_ok)
        put(receipt,state)
        return state


def watch(receipt):
    while True:
        state=json.loads(receipt.read_text())
        if state.get('restored'):
            return
        if not same(state['controller']):
            final=restore(receipt)
            print('Watchdog recovery:',final.get('trainer_resumed_same_pid_and_start'),flush=True)
            if final.get('restored'):
                return
        time.sleep(1)


def worker(receipt,task):
    end=time.monotonic()+15
    while True:
        state=json.loads(receipt.read_text())
        if state.get('analysis_process',{}).get('pid')==os.getpid():
            break
        if not same(state['controller']) or time.monotonic()>end:
            raise ValueError('Controller did not authorize Swin worker startup')
        time.sleep(.05)
    authorized_pauses(receipt)
    os.environ['TCGA_MDE_HANDOFF_RECEIPT']=str(receipt.resolve())
    from swin_inputs import main
    sys.argv=[str(Path(__file__).with_name('swin_inputs.py')),task,'--base',state['base']]
    main()


def target(base):
    pointer=base/'experiments/alternative-models/convnext-paired-fivefold-v1/parallel-current.json'
    launch=json.loads(pointer.read_text())
    trainer=proc(int(launch['replacement_pid']))
    if not trainer or trainer['start']!=str(launch['replacement_start']) or trainer['state']=='Z':
        raise ValueError('No live PID/start identity matches the saved workspace attention launcher; no signal sent')
    expected=str(base/'workspace-parallel-resume-fix/run_parallel.py')
    cmd=trainer['command']
    if expected not in cmd or '--record' not in cmd or cmd[cmd.index('--record')+1]!=launch['record']:
        raise ValueError('Live process is not the recorded attention coordinator; no signal sent')
    if trainer['state'] in ('T','t'):
        raise ValueError('Trainer is already stopped; inspect the earlier handoff before pausing it again')
    return trainer,str(pointer)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('task',choices=['benchmark','encode','status','resume','_worker','_watchdog'])
    ap.add_argument('--base',type=Path,default=BASE)
    ap.add_argument('--receipt',type=Path)
    ap.add_argument('--analysis-task',choices=['benchmark','encode'])
    ap.add_argument('--max-seconds',type=int)
    a=ap.parse_args()
    if a.task=='_worker':
        worker(a.receipt,a.analysis_task);return
    if a.task=='_watchdog':
        watch(a.receipt);return
    work=a.base/OUT_REL/'gpu-handoff';work.mkdir(parents=True,exist_ok=True)
    pointer=work/'current.json'
    if a.task in ('status','resume'):
        receipt=Path(json.loads(pointer.read_text())['receipt'])
        state=json.loads(receipt.read_text())
        if a.task=='resume':
            if same(state['controller']) and not state.get('restored'):
                raise ValueError('Handoff is active. Interrupt its terminal to end Swin and resume the trainer')
            state=restore(receipt)
        trainer=state['pause_intentions'][0]
        state['trainer_current_state']=proc(trainer['pid'])
        state['same_training_process_present']=same(trainer)
        from collections import deque
        lp=Path(state['trainer_log'])
        if lp.is_file():
            with lp.open(errors='replace') as f:
                state['training_log_tail']=''.join(deque(f,maxlen=10))
        print(json.dumps(state,indent=2),flush=True);return
    limit=a.max_seconds if a.max_seconds is not None else (1800 if a.task=='benchmark' else 10800)
    if limit<1:
        ap.error('Time limit must be positive')
    with (work/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if pointer.exists():
            previous=json.loads(Path(json.loads(pointer.read_text())['receipt']).read_text())
            if not previous.get('restored') and any(same(r) and proc(r['pid'])['state'] in ('T','t') for r in previous['pause_intentions']):
                raise ValueError('An earlier handoff still owns a paused process; use resume')
        trainer,launch_pointer=target(a.base)
        print('Verifying all fold sources/inputs before any trainer signal...',flush=True)
        from swin_inputs import context
        ctx=context(a.base)
        if ctx[0]['swin_ready']:
            print('Swin inputs are already complete; trainer left untouched.',flush=True);return
        source_receipts=ctx[5];del ctx;gc.collect()
        # Revalidate after potentially lengthy read-only preflight.
        current,_=target(a.base)
        if current['pid']!=trainer['pid'] or current['start']!=trainer['start']:
            raise ValueError('Attention trainer changed during source checks; no signal sent')
        record=Path(tempfile.mkdtemp(prefix='handoff-',dir=work));receipt=record/'handoff.json'
        state=dict(base=str(a.base.resolve()),namespace=namespace(),controller=proc(os.getpid()),
            pause_intentions=[trainer],training_launch_pointer=launch_pointer,source_receipts=source_receipts,
            trainer_log=str(Path(json.loads(Path(launch_pointer).read_text())['record'])/'runtime.log'),
            analysis_task=a.task,script_sha256=sha(__file__),restored=False,
            training_state='Paused in RAM; CUDA memory stays allocated',max_seconds=limit,
            started_utc=datetime.now(timezone.utc).isoformat())
        put(receipt,state);put(pointer,dict(receipt=str(receipt)))
        with (record/'watchdog.log').open('a') as log:
            guardian=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'_watchdog',
                '--receipt',str(receipt)],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        child=None
        def interrupted(sig,frame):
            raise KeyboardInterrupt('GPU handoff interrupted')
        for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):
            signal.signal(sig,interrupted)
        try:
            stop_exact(trainer)
            # The coordinator is stopped first; then freeze its CPU descendants.
            for _ in range(6):
                descendants=children(trainer)
                owned={r['pid'] for r in state['pause_intentions']}
                remaining=[r for r in descendants if r['pid'] not in owned]
                if not remaining:
                    break
                if any(r['state'] in ('T','t') for r in remaining):
                    raise ValueError('A descendant was already independently stopped; no ownership taken')
                for r in remaining:
                    state['pause_intentions'].append(r);put(receipt,state)
                    stop_exact(r)
            else:
                raise ValueError('Trainer process tree did not stabilize during pause')
            print('Paused recorded attention trainer in RAM. PID:',trainer['pid'],flush=True)
            print('CUDA memory remains allocated. Running only Swin '+a.task+'.',flush=True)
            print('Recovery receipt:',receipt,flush=True)
            child=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'_worker',
                '--receipt',str(receipt),'--analysis-task',a.task],start_new_session=True)
            state['analysis_process']=proc(child.pid)
            if state['analysis_process'] is None:
                raise ValueError('Swin worker exited before authorization')
            put(receipt,state)
            try:
                rc=child.wait(timeout=limit)
                state['analysis_returncode']=rc
                put(receipt,state)
                if rc:
                    raise ValueError('Swin worker stopped with exit code '+str(rc))
            except subprocess.TimeoutExpired:
                state['time_budget_expired']=True;put(receipt,state)
                print('Swin time budget reached; preserving saved cursors and restoring trainer.',flush=True)
        finally:
            final=restore(receipt)
            if child is not None:
                try:child.wait(timeout=2)
                except subprocess.TimeoutExpired:pass
            print('Trainer resumed, same PID/start:',final.get('trainer_resumed_same_pid_and_start'),flush=True)
            print('Handoff receipt:',receipt,flush=True)
            try:guardian.wait(timeout=3)
            except subprocess.TimeoutExpired:pass


if __name__=='__main__':
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit('Swin interrupted; automatic trainer recovery was attempted. Check handoff status.')
    except (ValueError,OSError,subprocess.SubprocessError) as e:
        raise SystemExit('Stopped: '+str(e))
