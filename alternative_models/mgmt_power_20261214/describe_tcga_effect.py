"""Describe observed held-out PC class gaps in the original 149 TCGA cases.

Intervals condition on the already fitted fold representations/PCA. They do not
account for training/analysis selection, and are not independent confirmation.
"""
import os
for variable in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[variable]='1'
import argparse
import csv
import io
from pathlib import Path
import zipfile
import numpy as np
import mgmt_power_followup as study


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();data,audit=study.load_data(args.archive)
    args.out.mkdir(parents=True,exist_ok=True)
    weights=np.array([d['held_out'].sum() for d in data])/149
    summary=[];fold_rows=[];rng=np.random.default_rng(2026121403)
    for arm in study.ARMS:
        differences=[];bootstrap=[];training_sd=[];all_sd=[]
        for f,d in enumerate(data):
            train=d[arm][~d['held_out']];center=train.mean(axis=0)
            _,_,basis=np.linalg.svd(train-center,full_matrices=False)
            axes=basis[[0,4]].copy()
            for axis in axes:
                if axis[np.argmax(abs(axis))]<0:axis*=-1
            sd=((train-center)@axes.T).std(axis=0,ddof=1)
            scores=(d[arm]-center)@axes.T
            positive=scores[d['held_out'] & (d['label']==1)]/sd
            negative=scores[d['held_out'] & (d['label']==0)]/sd
            gap=positive.mean(axis=0)-negative.mean(axis=0)
            boot=(positive[rng.integers(len(positive),size=(10000,len(positive)))].mean(axis=1)
                  -negative[rng.integers(len(negative),size=(10000,len(negative)))].mean(axis=1))
            differences.append(gap);bootstrap.append(boot);training_sd.append(sd)
            all_sd.append(scores.std(axis=0,ddof=1))
            for i,pc in enumerate((1,5)):
                fold_rows.append({'arm':arm,'fold':f,'pc':pc,'n_train':len(train),
                                  'n_held':int(d['held_out'].sum()),'training_score_sd':float(sd[i]),
                                  'all_149_score_sd':float(all_sd[-1][i]),'held_out_gap_training_sd':float(gap[i])})
        estimate=weights@np.array(differences)
        distribution=np.einsum('f,fbi->bi',weights,np.array(bootstrap))
        for i,pc in enumerate((1,5)):
            interval=np.quantile(distribution[:,i],[.025,.975,.00625,.99375])
            summary.append({'arm':arm,'pc':pc,'patients':149,
                            'mean_fold_training_score_sd':float(np.mean(training_sd,axis=0)[i]),
                            'min_fold_training_score_sd':float(np.min(training_sd,axis=0)[i]),
                            'max_fold_training_score_sd':float(np.max(training_sd,axis=0)[i]),
                            'patient_weighted_held_out_gap_training_sd':float(estimate[i]),
                            'conditional_bootstrap_95_lower':float(interval[0]),'conditional_bootstrap_95_upper':float(interval[1]),
                            'conditional_bootstrap_bonferroni_lower':float(interval[2]),
                            'conditional_bootstrap_bonferroni_upper':float(interval[3]),
                            'min_fold_held_out_gap_training_sd':float(np.min(differences,axis=0)[i]),
                            'max_fold_held_out_gap_training_sd':float(np.max(differences,axis=0)[i])})
    study.csv_write(args.out/'observed_tcga_effects.csv',summary)
    study.csv_write(args.out/'observed_tcga_effects_by_fold.csv',fold_rows)
    with zipfile.ZipFile(args.archive) as z:
        for name in ('mmd.csv','mutual_information.csv'):
            (args.out/('original_'+name)).write_bytes(z.read('results/'+name))
    study.atomic_json(args.out/'observed_effect_scope.json',{
        'patients':149,'source':'TCGA','independent_confirmation':False,
        'estimator':'Held-out methylated minus unmethylated PC-score means, divided by fold-training score SD, then weighted by held-out fold sizes.',
        'pc_sign':'Largest absolute loading positive, fitted without held-out labels.',
        'bootstrap':'10000 class-stratified patient resamples within held-out folds; fitted PCA and upstream embeddings remain fixed. Percentile intervals are approximate; Bonferroni quantiles account for four reported gaps asymptotically.',
        'limitations':['Does not include uncertainty from refitting image normalization, neural encoding, PCA, or selecting the analysis.',
                       'Overlapping training sets and prior use of this cohort prevent an independent-confirmation claim.',
                       'Fold PCs may rotate and are not one common global biological axis. Signed gaps can cancel.',
                       'Do not choose a simulation shift or recruitment requirement by matching an absolute noisy observed gap to the nearest assumed shift.'],
        'neural_training':False})
    for row in summary:print(row)


if __name__=='__main__':main()
