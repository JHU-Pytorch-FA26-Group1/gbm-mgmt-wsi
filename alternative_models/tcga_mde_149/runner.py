"""Fixed-N=149 conditional MMD power and minimum-detectable-effect brackets.

CPU only. Input features must already exist. No TCGA/CPTAC comparison.
Statistics are NOT run on import. See README.md for interpretation and commands.
"""
import os
for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_k] = '1'

import argparse
import csv
import fcntl
import hashlib
import json
import math
import multiprocessing as mp
import platform
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import scipy
from scipy.stats import beta, binomtest
import mmd_core as core
from inputs import BASE, HERE, OUT_REL, prepare, put, sha

ENCODERS = ('convnext_v2_t', 'swin_v2_t')
PROTOCOL = dict(
    version='tcga-mde-149-v1', patients=149, power_target=.8,
    alpha_per_tissue=.025, family='source and tumor tests within EACH encoder; no four-test joint claim',
    modes=['empirical', 'site_balanced', 'bootstrap_refit'], pcs=[1, 5],
    tissues=['qc_source', 'tumor_roi'], permutations=999,
    discovery_replicates=2000, null_replicates=5000, confirmation_replicates=5000,
    coarse_effects_sd=[0., .35, .65, 1., 1.5, 2., 2.5, 3.], resolution_sd=.05,
    maximum_effect_sd=3., maximum_confirmation_rounds=4,
    bootstrap_population='patient-level pooled-label training donors; PCA and kernel refit, encoder and stain fixed',
    effect='one class translated by delta * TRAINING PC score sample SD; full 768-D MMD test',
    pca='centered unscaled PCA on original training patients only; PC1 and PC5',
    null='both simulated classes sampled independently from identical pooled-label training donors',
    allocations='original 31/30/29/29/30 held-out fold sizes and 63 methylated / 86 unmethylated overall',
    seed=2026121501,
    mc_error_family=.05, scenarios=24,
    mc_error_spending='.05 / (24 scenarios * 2 endpoints * 2**round), rounds start at 1',
    mde_interpretation='effect grid bracket around 80% power, assuming locally nondecreasing power; not a biological-effect CI',
    neural_training=False, external_validation=False, classifier_auroc_power=False,
    scope='methylated versus unmethylated TCGA only; no data-source comparison',
)


def initialize(archive):
    core.SETTINGS['permutations'] = PROTOCOL['permutations']
    core.SETTINGS['alpha_per_arm'] = PROTOCOL['alpha_per_tissue']
    core.SETTINGS['base_seed'] = PROTOCOL['seed']
    core.initialize(archive)


def interval(k, n, error):
    # Simultaneously protect both statements using one-sided exact endpoints.
    lo = float(beta.ppf(error, k, n-k+1)) if k else 0.
    hi = float(beta.ppf(1-error, k+1, n-k)) if k < n else 1.
    return lo, hi


def block(job):
    path = Path(job['path'])
    if path.exists():
        with np.load(path, allow_pickle=False) as z:
            if str(z['signature']) != job['signature']:
                raise ValueError('Checkpoint identity mismatch: ' + str(path))
        return str(path)
    t = time.monotonic()
    pvalues, statistics = [], []
    for r in range(job['start'], job['end']):
        if time.time() >= job['stop_at']:
            # Whole blocks are atomic; interrupted blocks are replayed, never skipped.
            return None
        p, stat, _ = core.one_replicate(job, job['offset'] + r)
        pvalues.append(p)
        statistics.append(stat)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.temporary')
    with tmp.open('wb') as f:
        np.savez_compressed(f, pvalues=pvalues, mmd2=statistics,
            first=job['start'], last=job['end'], signature=job['signature'],
            seconds=time.monotonic()-t)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)
    return str(path)


def condition_key(mode, arm, pc, delta, stage, round_no):
    return f'{stage}_{mode}_{arm}_pc{pc}_d{round(delta*100):03d}_r{round_no}'


def condition(out, pool, identity, mode, arm, pc, delta, stage, count, stop_at, round_no=0):
    key = condition_key(mode, arm, pc, delta, stage, round_no)
    folder = out / 'replicates' / key
    offset = 0 if stage == 'discovery' else 10_000_000 if stage == 'null' else 20_000_000 + round_no*100_000
    jobs = []
    for start in range(0, count, 100):
        jobs.append(dict(mode=mode, arm=arm, pc=pc, shift=float(delta), patients=149,
            start=start, end=min(start+100, count), path=str(folder/f'{start:06d}.npz'),
            signature=identity, offset=offset, stop_at=stop_at))
    missing = [j for j in jobs if not Path(j['path']).exists()]
    futures = [pool.submit(block, j) for j in missing if time.time() < stop_at]
    for future in as_completed(futures):
        future.result()
    paths = [Path(j['path']) for j in jobs if Path(j['path']).exists()]
    if not paths:
        return None
    values, stats, seconds = [], [], 0.
    for path in paths:
        with np.load(path, allow_pickle=False) as z:
            if str(z['signature']) != identity:
                raise ValueError('Checkpoint identity mismatch')
            values.extend(z['pvalues'].tolist()); stats.extend(z['mmd2'].tolist())
            seconds += float(z['seconds'])
    n = len(values); k = int((np.array(values) <= PROTOCOL['alpha_per_tissue']).sum())
    low, high = core.wilson(k, n)
    row = dict(mode=mode, tissue=arm, pc=pc, effect_sd=float(delta), patients=149,
        stage=stage, round=round_no, replicates=n, requested=count, complete=n==count,
        detections=k, power=k/n, mc_95_low=low, mc_95_high=high,
        median_p=float(np.median(values)), median_mmd2=float(np.median(stats)), seconds=seconds)
    if stage == 'confirmation':
        error = PROTOCOL['mc_error_family']/(PROTOCOL['scenarios']*2*2**round_no)
        row['mc_error'] = error
        row['protected_low'], row['protected_high'] = interval(k, n, error)
    put(out/'conditions'/(key+'.json'), row)
    print(f"{out.name}: {key}: {n}/{count}, power={k/n:.3f}", flush=True)
    return row


def rows(out):
    return [json.loads(p.read_text()) for p in sorted((out/'conditions').glob('*.json'))]


def write_csv(path, records):
    if not records:
        return
    fields = list(dict.fromkeys(k for r in records for k in r))
    temp = path.with_name(path.name+'.temporary')
    with temp.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(records)
    os.replace(temp, path)


def null_gate(out):
    nulls = [r for r in rows(out) if r['stage']=='null']
    if len(nulls) != 6 or not all(r['complete'] for r in nulls):
        return False
    p = [float(binomtest(r['detections'], r['replicates'], .025, alternative='greater').pvalue) for r in nulls]
    order = np.argsort(p); previous = 0.
    for rank, ix in enumerate(order):
        previous = max(previous, min(1., (len(p)-rank)*p[ix]))
        nulls[ix]['inflation_p_holm'] = previous
        nulls[ix]['inflation_flag'] = previous < .05
    write_csv(out/'null_calibration.csv', nulls)
    return not any(r['inflation_flag'] for r in nulls)


def seed_identity(archive):
    source = {p.name: sha(p) for p in sorted(HERE.glob('*.py'))}
    identity = dict(protocol=PROTOCOL, input_sha256=sha(archive), source_sha256=source,
        python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__)
    signature = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return dict(**identity, signature=signature)


def estimate_encoder(encoder, archive, out, workers, stop_at):
    out.mkdir(parents=True, exist_ok=True)
    manifest = seed_identity(archive)
    mpth = out/'manifest.json'
    if mpth.exists() and json.loads(mpth.read_text()) != manifest:
        raise ValueError('Inputs, source, protocol or software changed; preserve output and use a new version directory')
    if not mpth.exists():
        put(mpth, manifest)
    initialize(str(archive))
    sizes, positives = core.allocations(149)
    if sizes.tolist() != [31,30,29,29,30] or int(positives.sum()) != 63:
        raise ValueError('Original TCGA fold/class allocation changed')
    original_stats = []
    for arm in core.ARMS:
        for fold, (d, t) in enumerate(zip(core.DATA, core.TEMPLATES[arm])):
            for j, pc in enumerate((1,5)):
                held = d['held_out']; y = d['label']; scores = t['scores'][:, j]
                gap = scores[held & (y==1)].mean()-scores[held & (y==0)].mean()
                original_stats.append(dict(encoder=encoder, tissue=arm, fold=fold, pc=pc,
                    training_score_sd=float(t['sd'][j]), all_149_score_sd=float(t['sd_all_149'][j]),
                    held_out_class_gap_sd=float(gap/t['sd'][j]), training_kernel_h=t['bandwidth']))
    write_csv(out/'sample_standard_deviations.csv', original_stats)
    brackets = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn'),
            initializer=initialize, initargs=(str(archive),)) as pool:
        for mode in PROTOCOL['modes']:
            for arm in core.ARMS:
                if time.time() >= stop_at:
                    return False
                condition(out,pool,manifest['signature'],mode,arm,0,0.,'null',5000,stop_at)
        if not null_gate(out):
            print('Power held: null calibration incomplete or inflation flagged. See null_calibration.csv.', flush=True)
            return False
        for mode in PROTOCOL['modes']:
            for arm in core.ARMS:
                for pc in (1,5):
                    if time.time() >= stop_at:
                        return False
                    for delta in PROTOCOL['coarse_effects_sd']:
                        r = condition(out,pool,manifest['signature'],mode,arm,pc,delta,
                                      'discovery',2000,stop_at)
                        if not r or not r['complete']:
                            return False
                    curve = sorted([r for r in rows(out) if r['mode']==mode and r['tissue']==arm
                        and r['pc']==pc and r['stage']=='discovery' and r['complete']], key=lambda r:r['effect_sd'])
                    passing = [r for r in curve if r['power'] >= .8]
                    if not passing:
                        brackets.append(dict(encoder=encoder,mode=mode,tissue=arm,pc=pc,
                            status='NO_80_PERCENT_CROSSING_THROUGH_3_SD',lower_sd=3.,upper_sd='',confirmed=False))
                        write_csv(out/'mde_brackets.csv',brackets)
                        continue
                    upper = passing[0]['effect_sd']
                    lower = max((r['effect_sd'] for r in curve if r['effect_sd']<upper and r['power']<.8), default=0.)
                    # Search only the local crossing; other coarse points remain visible.
                    while round(upper-lower, 8) > .05:
                        mid = round(round((lower+upper)/.1)*.05,2)
                        if not lower < mid < upper:
                            break
                        r = condition(out,pool,manifest['signature'],mode,arm,pc,mid,'discovery',2000,stop_at)
                        if not r or not r['complete']:
                            return False
                        if r['power'] >= .8:
                            upper = mid
                        else:
                            lower = mid
                    confirmed = False; lo = hi = None
                    for round_no in range(1,5):
                        lo = condition(out,pool,manifest['signature'],mode,arm,pc,lower,
                            'confirmation',5000,stop_at,round_no)
                        hi = condition(out,pool,manifest['signature'],mode,arm,pc,upper,
                            'confirmation',5000,stop_at,round_no)
                        if not lo or not hi or not lo['complete'] or not hi['complete']:
                            return False
                        below = lo['protected_high'] < .8
                        above = hi['protected_low'] >= .8
                        if below and above:
                            confirmed = True
                            break
                        if round_no < 4:
                            if not below:
                                lower = round(max(0.,lower-.05),2)
                            if not above:
                                upper = round(min(3.,upper+.05),2)
                    # Explicitly report nonmonotonic-looking discovery points.
                    curve = sorted([r for r in rows(out) if r['mode']==mode and r['tissue']==arm
                        and r['pc']==pc and r['stage']=='discovery' and r['complete']],key=lambda r:r['effect_sd'])
                    reversal = any(b['mc_95_high'] < a['mc_95_low'] for a,b in zip(curve,curve[1:]))
                    brackets.append(dict(encoder=encoder,mode=mode,tissue=arm,pc=pc,
                        status='CONFIRMED_LOCAL_GRID_BRACKET' if confirmed and not reversal else
                               'NONMONOTONIC_CURVE_REVIEW' if reversal else 'UNRESOLVED_MC_BRACKET',
                        lower_sd=lower,upper_sd=upper,confirmed=confirmed and not reversal,
                        lower_power=lo['power'],lower_power_protected_high=lo['protected_high'],
                        upper_power=hi['power'],upper_power_protected_low=hi['protected_low'],
                        assumptions='conditional donor generator and locally nondecreasing power; not biological-effect uncertainty'))
                    write_csv(out/'mde_brackets.csv',brackets)
                    write_csv(out/'power_curves.csv',rows(out))
                    put(out/'progress.json',dict(last_scenario=brackets[-1], scenarios_finished=len(brackets),expected=12))
    put(out/'complete.json',dict(computation_complete=len(brackets)==12,
        all_brackets_confirmed=all(r['confirmed'] for r in brackets), scenarios=len(brackets),
        input_signature=manifest['signature']))
    return True


def plot(root):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('Matplotlib unavailable; CSV results are complete without plotting.',flush=True)
        return
    for encoder in ENCODERS:
        out = root/encoder
        r = [x for x in rows(out) if x['stage']=='discovery' and x['complete']]
        if not r:
            continue
        fig, axes = plt.subplots(2,2,figsize=(10,7),sharey=True)
        for ai,arm in enumerate(core.ARMS):
            for pi,pc in enumerate((1,5)):
                ax = axes[ai,pi]
                for mode in PROTOCOL['modes']:
                    curve = sorted([x for x in r if x['mode']==mode and x['tissue']==arm and x['pc']==pc],key=lambda x:x['effect_sd'])
                    if curve:
                        x = [z['effect_sd'] for z in curve]
                        ax.plot(x,[z['power'] for z in curve],marker='.',label=mode)
                        ax.fill_between(x,[z['mc_95_low'] for z in curve],[z['mc_95_high'] for z in curve],alpha=.12)
                ax.axhline(.8,color='black',linestyle='--',linewidth=.8)
                ax.set(title=f"{'Source tissue' if ai==0 else 'Tumor-selected tissue'} · PC{pc}",
                    xlabel='Imposed class difference (training PC score SD)',ylabel='MMD rejection probability',ylim=(0,1.02))
        axes[0,0].legend(fontsize=8)
        fig.suptitle(f'{encoder}: conditional detection power with 149 TCGA patients')
        fig.tight_layout()
        for ext in ('png','pdf'):
            fig.savefig(out/f'TCGA_149_MDE.{ext}',dpi=180)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('task',choices=['prepare','benchmark','run','status'])
    ap.add_argument('--base',type=Path,default=BASE)
    ap.add_argument('--encoder',choices=['both',*ENCODERS],default='both')
    ap.add_argument('--workers',type=int,default=3)
    ap.add_argument('--budget-seconds',type=int,default=10800)
    a = ap.parse_args()
    if a.workers<1 or a.budget_seconds<1:
        ap.error('Workers and budget must be positive')
    root = a.base/OUT_REL
    if a.task=='status':
        for encoder in ENCODERS:
            out = root/encoder
            p = out/'complete.json'
            print(encoder, p.read_text() if p.exists() else 'Not complete')
            write_csv(out/'power_curves.csv',rows(out)) if out.is_dir() else None
            b = out/'mde_brackets.csv'
            if b.exists():
                print(b.read_text())
        plot(root)
        return
    state = prepare(a.base)
    if a.task=='prepare':
        return
    if a.task=='run' and a.encoder=='both' and not state['swin_ready']:
        raise SystemExit('Both encoders requested, but matched Swin inputs are missing. '
            'Run RUN.sh inventory and RUN.sh reuse-swin first. No simulation started. '
            'RUN.sh convnext explicitly runs the ready ConvNeXt study alone.')
    with (root/'analysis.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        selected = ENCODERS if a.encoder=='both' else (a.encoder,)
        stop_at = time.time()+a.budget_seconds
        for encoder in selected:
            archive = Path(state['input_archives'][encoder])
            if encoder=='swin_v2_t' and not state['swin_ready']:
                print('SWIN_NOT_READY: run RUN.sh inventory. No substitute representation used; no GPU work started.',flush=True)
                continue
            if a.task=='benchmark':
                initialize(str(archive))
                jobs = [dict(mode=m,arm='qc_source',pc=1,shift=.65,patients=149)
                        for m in PROTOCOL['modes']]
                rates = {}
                for job in jobs:
                    t = time.monotonic()
                    for i in range(10):
                        core.one_replicate(job,30_000_000+i)
                    rates[job['mode']] = (time.monotonic()-t)/10
                # 4 tissue/PC scenarios per mode, 8 coarse effects, refinements,
                # two 5000-replicate confirmation endpoints plus nulls.
                rough = sum(v*(4*(8*2000+4*2000+2*5000)+2*5000) for v in rates.values())/a.workers/3600
                rec = dict(encoder=encoder,serial_seconds_per_replicate=rates,
                    planning_hours_first_confirmation_round=rough,
                    note='Projection only; retries and storage contention additional. Benchmark outputs are excluded from scientific results.')
                put(root/f'benchmark-{encoder}.json',rec)
                print(json.dumps(rec,indent=2),flush=True)
            else:
                estimate_encoder(encoder,archive,root/encoder,a.workers,stop_at)
        plot(root)
        print('Results:',root,flush=True)
        print('Same command resumes atomic checkpoints; budget expiry is not completion.',flush=True)


if __name__=='__main__':
    main()
