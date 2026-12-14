"""Recover SD diagnostics from original seeded cohorts without rerunning MMD.

Consumes exactly the original donor/permutation RNG calls. Original detection
counts come from the archived CSV, already reproduced by replay_original_power.
"""
import os
for variable in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[variable]='1'
import argparse
import ast
import csv
import io
import json
from itertools import product
from pathlib import Path
import zipfile
import numpy as np
import mgmt_power_followup as study


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    study.load_data(args.archive)  # Input receipt and partition verification.
    code=(Path(__file__).parent/'original/recovered_inline_scripts.txt').read_text().split("<<'PY'\n")[2].split('\nPY\nBASH')[0]
    tree=ast.parse(code);scope={'np':np}
    node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='memberships')
    exec(compile(ast.Module(body=[node],type_ignores=[]),'original_memberships','exec'),scope)
    geometry={};folds=[]
    with zipfile.ZipFile(args.archive) as z:
        original=list(csv.DictReader(io.StringIO(z.read('results/mmd_power.csv').decode())))
        for f in range(5):
            with np.load(io.BytesIO(z.read(f'inputs/fold-{f}-patients.npz')),allow_pickle=False) as d:
                folds.append({k:d[k] for k in d.files})
    held=np.array([d['held_out'].sum() for d in folds]);weights=held/149
    positives=np.array([d['label'][d['held_out']].sum() for d in folds])
    for arm in study.ARMS:
        for f,d in enumerate(folds):
            x=d[arm][~d['held_out']];train=x-x.mean(axis=0)
            _,_,basis=np.linalg.svd(train,full_matrices=False)
            geometry[arm,f]=train,basis
    grid=list(product(study.ARMS,(149,200,300,500),[(0,0.),*product((1,5),(.35,.65,1.))]))
    rows=[];raw_diagnostics=[]
    for index,(arm,n,(pc,effect)) in enumerate(grid):
        rng=np.random.default_rng(20261206+index)
        raw=n*weights;counts=np.floor(raw).astype(int)
        counts[np.argsort(-(raw-counts))[:n-counts.sum()]]+=1
        n1s=np.rint(counts*positives/held).astype(int);details=[]
        for _ in range(200):
            trial=[]
            for f,(count,n1) in enumerate(zip(counts,n1s)):
                train,basis=geometry[arm,f];direction=basis[(pc or 1)-1]
                x=train[rng.integers(len(train),size=count)].copy()
                before=x@direction;scale=(train@direction).std(ddof=1)
                if pc:x[:n1]+=effect*scale*direction
                after=x@direction
                trial.append([scale,before.std(ddof=1),after.std(ddof=1),
                              before[:n1].std(ddof=1),after[:n1].std(ddof=1)])
                scope['memberships'](np.arange(count)<n1,199,rng)
            details.append(trial)
        details=np.asarray(details);assert np.max(abs(details[:,:,3]-details[:,:,4]))<1e-11
        raw_diagnostics.append(details);means=details.mean(axis=(0,1));old=original[index]
        assert (old['arm'],int(old['patients']),int(old['pc']),float(old['shift_sd']))==(arm,n,pc,effect)
        rows.append({'arm':arm,'patients':n,'pc':pc,'diagnostic_pc':pc or 1,'shift_sd':effect,
                     'mean_training_fold_score_sd':float(means[0]),
                     'mean_simulated_fold_pooled_sd_before':float(means[1]),
                     'mean_simulated_fold_pooled_sd_after':float(means[2]),
                     'mean_shifted_class_sd_before':float(means[3]),'mean_shifted_class_sd_after':float(means[4]),
                     'original_power':float(old['power']),'original_mc_lower':float(old['mc_lower']),
                     'original_mc_upper':float(old['mc_upper']),'replicates':200})
        print(f'{index+1}/56 original SD diagnostics recovered',flush=True)
    study.csv_write(args.out/'original_sd_and_power.csv',rows)
    np.savez_compressed(args.out/'original_sd_diagnostics.npz',sd=np.asarray(raw_diagnostics),
                        conditions=json.dumps(grid),columns=json.dumps(['training_sd','pooled_before','pooled_after','shifted_class_before','shifted_class_after']))
    lines=[r'\begin{table}[!htbp]',r'\centering',r'\small',r'\caption{PC-score SDs before and after the injected shifts in the original $N=149$ simulated cohorts, with the corresponding original MMD power.}',r'\label{tab:original-sd-power}',r'\begin{tabular}{llcrrrr}',r'\toprule',r'Tissue & PC & Shift (SD) & Training SD & Pooled before & Pooled after & Power \\',r'\midrule']
    for r in rows:
        if r['patients']!=149 or not r['pc']:continue
        name='Source tissue' if r['arm']=='qc_source' else 'Tumor-selected tissue'
        lines.append(f"{name} & PC{r['pc']} & {r['shift_sd']:.2f} & {r['mean_training_fold_score_sd']:.4f} & {r['mean_simulated_fold_pooled_sd_before']:.4f} & {r['mean_simulated_fold_pooled_sd_after']:.4f} & {r['original_power']:.3f} "+r'\\')
    lines += [r'\bottomrule',r'\end{tabular}',r'\par\smallskip',r'\begin{minipage}{\linewidth}\footnotesize',r'Training SDs come from the original fold-training PC scores. Simulated SDs average the five fold-level sample SDs over the original 200 seeded cohorts; they are pooled across the two simulated classes within each fold. A constant class translation preserves within-class SD but can change pooled SD. These diagnostics replay the original donor and permutation random-number calls; the original power counts were separately reproduced exactly. Power uses 199 label permutations per cohort and a per-arm significance threshold of 0.025. Shifts are assumed effects, not estimates of the observed MGMT effect.',r'\end{minipage}',r'\end{table}']
    (args.out/'original_sd_and_power_overleaf.tex').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':main()
