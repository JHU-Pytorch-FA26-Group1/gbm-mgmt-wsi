"""Observed TCGA MGMT class associations in existing frozen patient means.

CPU only; no shifted populations, neural training, images, feature caches or
GPU/process control. Supply this script to RunAI and run check/test/benchmark/run.
See PROTOCOL and the accompanying README for the inferential scope.
"""
import os
for _variable in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[_variable] = '1'

import argparse
import csv
import fcntl
import hashlib
import io
import json
import math
import multiprocessing as mp
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
import zipfile
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
from unittest.mock import patch

import numpy as np
import scipy
from scipy.linalg import eigh

BASE = Path('/workspace/persist/crivas4-microscopy')
EXPERIMENT = 'experiments/alternative-models/tcga-observed-effect-v1'
MDE = 'experiments/alternative-models/tcga-mde-149-v1'
ARMS = ('qc_source','tumor_roi')
SCHEMES = ('fold_site','fold_only')
REPO = 'https://github.com/JHU-Pytorch-FA26-Group1/gbm-mgmt-wsi.git'
BRANCH = 'feat/tcga-observed-effect'
GIT_SOURCE = 'alternative_models/tcga_observed_effect/tcga_observed_effect.py'
PROTOCOL = dict(
    version='tcga-observed-class-effect-v1', patients=149,
    bootstrap_seed=2026121601, permutation_seed=2026121602,
    bootstrap_replicates=5000, permutations_per_scheme=9999,
    bootstrap='Shared patient frequencies across folds/tissues; resample within original fold x actual MGMT class; retain original class labels and observed associations; refit training PCA; align each ordinal PC sign to its original training reference.',
    pc_effect='Held-out methylated minus unmethylated mean score, divided by that fit\'s training score sample SD, ddof=1.',
    pc_intervals='Pointwise approximate 95% patient-bootstrap percentile intervals; not simultaneous intervals across 20 reported fold/PC/tissue effects.',
    pc_stability='Ordinal PC1/PC5 retained; sign alignment does not fix axis rotations or eigenvalue crossings. Report cosine and nearest original PC among first six.',
    pc_omnibus='Held-out-size-weighted sum of squared fold-specific standardized gaps. A permutation test statistic with a positive sampling-noise floor, not a pooled signed effect size.',
    mmd='Unbiased MMD squared in each held-out fold; Gaussian k=exp(-squared_distance/h), h=median positive training-pair squared distance; combine with held-out-size weights.',
    primary_permutation='Shuffle actual labels within original fold x TCGA tissue-source site. Single-class strata cannot move. Conditional exchangeability within strata is an assumption.',
    sensitivity_permutation='Shuffle within original fold only. Separate prespecified sensitivity analysis, not an independently selected favorable p-value.',
    multiplicity='Report two-arm Bonferroni MMD p-values to match the power study, plus Holm across all six MMD/PC tests within each permutation scheme. fold_site is primary; no joint twelve-test error-control claim.',
    significance_alpha=.05, power_study_alpha_per_tissue=.025,
    interval_scope='Encoder, patient means, image normalization, ROI selection, original fold partition and prior analysis choices remain fixed; bootstrap refits PCA only.',
    axis_stability_flag='Diagnostic flag if median cosine <.8, fifth-percentile cosine <.5, or same-nearest-reference-PC fraction <.8; these thresholds are not biological cutoffs.',
    scientific_scope='Exploratory within-TCGA association in these mean-pooled image features; not independent validation, causal identification or an effect in all possible image representations.',
    synthetic_shift_applied=False, neural_training=False, gpu_required=False,
    data_source_comparison=False, independent_validation=False, causal_effect=False,
)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()


def put(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.temporary')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');os.replace(tmp,path)


def save(path,**arrays):
    tmp=path.with_name(path.name+'.temporary')
    with tmp.open('wb') as f:
        np.savez_compressed(f,**arrays);f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)


def write_csv(path,records):
    if not records:return
    fields=list(dict.fromkeys(k for r in records for k in r));tmp=path.with_name(path.name+'.temporary')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(records)
    os.replace(tmp,path)


def read_csv(path):
    with path.open(newline='') as f:return list(csv.DictReader(f))


def load_inputs(path):
    data=[];canonical=None;seen=[]
    with zipfile.ZipFile(path) as z:
        receipt=json.loads(z.read('export_receipt.json'))
        for r in receipt['files']:
            raw=z.read(r['archive_path'])
            if len(raw)!=r['bytes'] or hashlib.sha256(raw).hexdigest()!=r['sha256']:
                raise ValueError('Original patient-input receipt mismatch: '+r['archive_path'])
        for fold in range(5):
            with np.load(io.BytesIO(z.read(f'inputs/fold-{fold}-patients.npz')),allow_pickle=False) as a:
                d={k:a[k] for k in a.files}
            order=np.argsort(d['patient_id']);d={k:v[order] for k,v in d.items()}
            ids=d['patient_id'];y=d['label'];held=d['held_out']
            if len(ids)!=149 or len(set(ids))!=149 or not all(str(p).startswith('TCGA-') for p in ids):
                raise ValueError('Expected exactly 149 unique TCGA patients')
            if y.shape!=(149,) or not np.array_equal(np.bincount(y),[86,63]) or held.dtype.kind!='b':
                raise ValueError('Patient labels or held-out roles differ')
            if canonical is None:canonical=(ids.copy(),y.copy())
            elif not all(np.array_equal(a,b) for a,b in zip(canonical,(ids,y))):
                raise ValueError('Patient identities/labels differ across fold representations')
            for arm in ARMS:
                if d[arm].shape!=(149,768) or not np.isfinite(d[arm]).all():
                    raise ValueError('Invalid patient feature array: '+arm)
            seen.extend(ids[held]);data.append(d)
    if len(seen)!=149 or len(set(seen))!=149 or [int(d['held_out'].sum()) for d in data]!=[31,30,29,29,30]:
        raise ValueError('Held-out roles are not the original five-fold partition')
    return data,receipt


def squared_distances(x):
    q=np.einsum('ij,ij->i',x,x)
    d=np.maximum(q[:,None]+q[None,:]-2*x@x.T,0.)
    np.fill_diagonal(d,0.)
    return d


def weighted_pca(x,frequency):
    """Dual weighted PCA, equivalent to explicitly repeating sampled patients.

    Reuses the earlier user-specific tcga_robustness.py mathematical method.
    """
    n=int(frequency.sum());keep=frequency>0
    if n<8 or int(keep.sum())<8:raise ValueError('Insufficient bootstrap training support')
    mean=np.average(x,axis=0,weights=frequency)
    a=(x[keep]-mean)*np.sqrt(frequency[keep])[:,None]
    eigen,vec=eigh(a@a.T,subset_by_index=(len(a)-6,len(a)-1),driver='evr')
    eigen=eigen[::-1];vec=vec[:,::-1]
    if eigen[-1]<=0:raise ValueError('Degenerate first six training PCs')
    axes=(vec.T@a)/np.sqrt(eigen)[:,None]
    for v in axes:
        if v[np.argmax(abs(v))]<0:v*=-1
    return mean,axes,np.sqrt(eigen/(n-1)),eigen


def class_gap(scores,y,held,frequency):
    a=held&(y==1);b=held&(y==0)
    return np.average(scores[a],axis=0,weights=frequency[a])-np.average(scores[b],axis=0,weights=frequency[b])


def mmd_statistics(kernel,groups):
    n1=groups.sum(axis=1);n0=kernel.shape[0]-n1
    if min(n1.min(),n0.min())<2:raise ValueError('Insufficient class support')
    within=np.einsum('ij,ij->i',groups@kernel,groups)
    subtotal=groups@kernel.sum(axis=1)
    return (within/(n1*(n1-1))+(kernel.sum()-2*subtotal+within)/(n0*(n0-1))
            -2*(subtotal-within)/(n1*n0))


def initialize(archive):
    global DATA,Y,FOLD,STRATA,REF,KERNEL,WEIGHTS
    DATA,_=load_inputs(Path(archive));Y=DATA[0]['label']
    FOLD=np.array([next(f for f,d in enumerate(DATA) if d['held_out'][i]) for i in range(149)])
    sites=np.array([str(p).split('-')[1] for p in DATA[0]['patient_id']])
    STRATA={
        'fold_only':[np.flatnonzero(FOLD==f) for f in range(5)],
        'fold_site':[np.flatnonzero((FOLD==f)&(sites==s)) for f in range(5)
            for s in sorted(set(sites)) if ((FOLD==f)&(sites==s)).any()]}
    WEIGHTS=np.array([d['held_out'].sum() for d in DATA])/149
    REF={};KERNEL={}
    for ai,arm in enumerate(ARMS):
        for f,d in enumerate(DATA):
            train=~d['held_out'];x=d[arm]
            mean,axes,sd,eigen=weighted_pca(x,train.astype(int))
            scores=(x-mean)@axes[[0,4]].T
            dist=squared_distances(x);ix=np.flatnonzero(train)
            pairs=dist[np.ix_(ix,ix)][np.triu_indices(len(ix),1)]
            h=float(np.median(pairs[pairs>0]))
            if not math.isfinite(h) or h<=0:raise ValueError('Invalid training kernel scale')
            held=np.flatnonzero(d['held_out']);k=np.exp(-dist[np.ix_(held,held)]/h)
            np.fill_diagonal(k,0.)
            REF[ai,f]=dict(mean=mean,axes=axes,sd=sd,eigen=eigen,scores=scores,
                standardized=scores/sd[[0,4]],kernel_h=h)
            KERNEL[ai,f]=k


def statistics(labels):
    """Six sign-invariant omnibus test statistics; not signed PC effect sizes."""
    result=np.zeros((len(labels),2,3))
    for ai,arm in enumerate(ARMS):
        for f,d in enumerate(DATA):
            held=d['held_out'];g=labels[:,held].astype(float)
            n1=g.sum(axis=1);n0=int(held.sum())-n1
            result[:,ai,0]+=WEIGHTS[f]*mmd_statistics(KERNEL[ai,f],g)
            z=REF[ai,f]['standardized'][held]
            gap=(g@z)/n1[:,None]-((1-g)@z)/n0[:,None]
            result[:,ai,1:]+=WEIGHTS[f]*gap**2
    return result


def bootstrap_frequency(index):
    rng=np.random.default_rng(np.random.SeedSequence([PROTOCOL['bootstrap_seed'],index]))
    frequency=np.zeros(149,dtype=int)
    for f in range(5):
        for c in (0,1):
            ix=np.flatnonzero((FOLD==f)&(Y==c));np.add.at(frequency,rng.choice(ix,len(ix)),1)
    return frequency


def bootstrap_one(index):
    frequency=bootstrap_frequency(index)
    effect=np.zeros((2,5,2));raw=np.zeros_like(effect);scales=np.zeros_like(effect)
    cosine=np.zeros_like(effect);nearest=np.zeros_like(effect,dtype=int);eiggap=np.zeros((2,5))
    for ai,arm in enumerate(ARMS):
        for f,d in enumerate(DATA):
            mean,axes,sd,eigen=weighted_pca(d[arm],frequency*(~d['held_out']))
            reference=REF[ai,f]['axes']
            for j,k in enumerate((0,4)):
                dot=float(axes[k]@reference[k])
                if dot<0:axes[k]*=-1
                cosine[ai,f,j]=abs(dot)
                nearest[ai,f,j]=1+int(np.argmax(abs(axes[k]@reference.T)))
            scores=(d[arm]-mean)@axes[[0,4]].T
            raw[ai,f]=class_gap(scores,Y,d['held_out'],frequency)
            scales[ai,f]=sd[[0,4]];effect[ai,f]=raw[ai,f]/scales[ai,f]
            eiggap[ai,f]=min(eigen[3]-eigen[4],eigen[4]-eigen[5])/eigen[4]
    return effect,raw,scales,cosine,nearest,eiggap


def permutation_labels(start,end,scheme):
    result=[]
    for index in range(start,end):
        rng=np.random.default_rng(np.random.SeedSequence([PROTOCOL['permutation_seed'],SCHEMES.index(scheme),index]))
        y=Y.copy()
        for ix in STRATA[scheme]:y[ix]=rng.permutation(Y[ix])
        result.append(y)
    return np.array(result)


def verify_block(path,signature,start,end):
    with np.load(path,allow_pickle=False) as z:
        if str(z['signature'])!=signature or not np.array_equal(z['replicates'],np.arange(start,end)):
            raise ValueError('Checkpoint identity/range mismatch: '+str(path))


def bootstrap_block(job):
    path=Path(job['path']);start,end=job['start'],job['end']
    if path.exists():verify_block(path,job['signature'],start,end);return str(path)
    t=time.monotonic();rows=[]
    for i in range(start,end):
        if time.time()>=job['stop_at']:return None
        rows.append(bootstrap_one(i))
    save(path,signature=np.array(job['signature']),replicates=np.arange(start,end),
        effects=np.array([r[0] for r in rows]),raw_effects=np.array([r[1] for r in rows]),
        training_sd=np.array([r[2] for r in rows]),axis_cosine=np.array([r[3] for r in rows]),
        nearest_reference_pc=np.array([r[4] for r in rows]),pc5_relative_eigengap=np.array([r[5] for r in rows]),
        seconds=time.monotonic()-t)
    return str(path)


def permutation_block(job):
    path=Path(job['path']);start,end=job['start'],job['end']
    if path.exists():verify_block(path,job['signature'],start,end);return str(path)
    if time.time()>=job['stop_at']:return None
    t=time.monotonic();value=statistics(permutation_labels(start,end,job['scheme']))
    save(path,signature=np.array(job['signature']),replicates=np.arange(start,end),
        statistics=value,seconds=time.monotonic()-t)
    return str(path)


def jobs_for(out,signature,stop_at):
    jobs=[]
    for start in range(0,PROTOCOL['bootstrap_replicates'],100):
        jobs.append(dict(kind='bootstrap',start=start,end=min(start+100,PROTOCOL['bootstrap_replicates']),
            path=str(out/f'bootstrap-{start:06d}.npz'),signature=signature,stop_at=stop_at))
    for scheme in SCHEMES:
        for start in range(0,PROTOCOL['permutations_per_scheme'],500):
            jobs.append(dict(kind='permutation',scheme=scheme,start=start,
                end=min(start+500,PROTOCOL['permutations_per_scheme']),
                path=str(out/f'permutation-{scheme}-{start:06d}.npz'),signature=signature,stop_at=stop_at))
    return jobs


def do_job(job):
    return bootstrap_block(job) if job['kind']=='bootstrap' else permutation_block(job)


def holm(values):
    out=np.empty(len(values));previous=0.
    for rank,index in enumerate(np.argsort(values)):
        previous=max(previous,min(1.,(len(values)-rank)*values[index]));out[index]=previous
    return out


def summary(out,signature):
    alljobs=jobs_for(out,signature,float('inf'));complete=True;counts={'bootstrap':0,'fold_site':0,'fold_only':0}
    grouped={'bootstrap':[],**{s:[] for s in SCHEMES}}
    for job in alljobs:
        path=Path(job['path'])
        if not path.exists():complete=False;continue
        verify_block(path,signature,job['start'],job['end'])
        key='bootstrap' if job['kind']=='bootstrap' else job['scheme']
        grouped[key].append(path);counts[key]+=job['end']-job['start']
    boot=None;cosine=None;nearest=None;scales=None
    if counts['bootstrap']==PROTOCOL['bootstrap_replicates']:
        def collect(key):
            arrays=[]
            for path in grouped['bootstrap']:
                with np.load(path,allow_pickle=False) as z:arrays.append(z[key].copy())
            return np.concatenate(arrays)
        boot=collect('effects');cosine=collect('axis_cosine');nearest=collect('nearest_reference_pc');scales=collect('training_sd')
    records=[]
    for ai,arm in enumerate(ARMS):
        for f,d in enumerate(DATA):
            ref=REF[ai,f];held=d['held_out'];raw=class_gap(ref['scores'],Y,held,np.ones(149))
            for j,pc in enumerate((1,5)):
                row=dict(tissue='Source tissue' if ai==0 else 'Tumor-selected tissue',arm=arm,fold=f,pc=pc,
                    n_train=int((~held).sum()),n_held_out=int(held.sum()),
                    methylated=int(Y[held].sum()),unmethylated=int(held.sum()-Y[held].sum()),
                    training_score_sd=float(ref['sd'][pc-1]),
                    methylated_score_mean=float(ref['scores'][held&(Y==1),j].mean()),
                    unmethylated_score_mean=float(ref['scores'][held&(Y==0),j].mean()),
                    observed_mean_gap_score_units=float(raw[j]),
                    observed_gap_training_sd=float(raw[j]/ref['sd'][pc-1]),
                    bootstrap_replicates=counts['bootstrap'],bootstrap_complete=boot is not None,
                    bootstrap_95_low='',bootstrap_95_high='',axis_cosine_median='',axis_cosine_5th='',
                    same_nearest_pc_fraction='',axis_stability_flag='',refit_training_sd_95_low='',refit_training_sd_95_high='',
                    training_kernel_h=ref['kernel_h'])
                if boot is not None:
                    interval=np.quantile(boot[:,ai,f,j],[.025,.975]);c=np.quantile(cosine[:,ai,f,j],[.05,.5])
                    same=float((nearest[:,ai,f,j]==pc).mean());s=np.quantile(scales[:,ai,f,j],[.025,.975])
                    row.update(bootstrap_95_low=float(interval[0]),bootstrap_95_high=float(interval[1]),
                        axis_cosine_median=float(c[1]),axis_cosine_5th=float(c[0]),same_nearest_pc_fraction=same,
                        axis_stability_flag=bool(c[1]<.8 or c[0]<.5 or same<.8),
                        refit_training_sd_95_low=float(s[0]),refit_training_sd_95_high=float(s[1]))
                records.append(row)
    write_csv(out/'observed_pc_effects_by_fold.csv',records)
    observed=statistics(Y[None,:])[0];tests=[]
    for scheme in SCHEMES:
        if counts[scheme]!=PROTOCOL['permutations_per_scheme']:continue
        sim=[]
        for path in grouped[scheme]:
            with np.load(path,allow_pickle=False) as z:sim.append(z['statistics'].copy())
        sim=np.concatenate(sim);p=(1+(sim>=observed[None,:,:]-1e-12).sum(axis=0))/(len(sim)+1)
        adjusted=holm(p.ravel()).reshape(2,3)
        for ai,arm in enumerate(ARMS):
            for j,name in enumerate(('MMD_squared','PC1_squared_gap_test','PC5_squared_gap_test')):
                tests.append(dict(scheme=scheme,primary_scheme=scheme=='fold_site',arm=arm,test=name,
                    observed_statistic=float(observed[ai,j]),permutations=len(sim),p_value=float(p[ai,j]),
                    p_holm_six_tests=float(adjusted[ai,j]),
                    p_bonferroni_two_mmd_tests=min(1.,2*float(p[ai,j])) if j==0 else '',
                    interpretation='Distribution discrepancy' if j==0 else
                        'Sign-invariant omnibus statistic, NOT a pooled PC biological effect magnitude'))
    if tests:write_csv(out/'observed_class_tests.csv',tests)
    state=dict(complete=complete,patients=149,fold_pc_effect_rows=len(records),
        bootstrap_completed=counts['bootstrap'],bootstrap_requested=PROTOCOL['bootstrap_replicates'],
        permutations_completed={s:counts[s] for s in SCHEMES},permutations_requested_per_scheme=PROTOCOL['permutations_per_scheme'],
        primary_test_rows=sum(r['primary_scheme'] for r in tests),signature=signature,
        causal_effect_established=False,independent_validation=False)
    put(out/'status.json',state)
    if complete:put(out/'complete.json',state)
    return state,records,tests


def plot(out,records):
    if not all(r['bootstrap_complete'] for r in records):return
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:return
    fig,axes=plt.subplots(2,2,figsize=(10,7))
    for ai,arm in enumerate(ARMS):
        for j,pc in enumerate((1,5)):
            ax=axes[ai,j];rows=[r for r in records if r['arm']==arm and r['pc']==pc]
            for r in rows:
                color='#c44e52' if r['axis_stability_flag'] else '#1f77b4'
                ax.plot([r['bootstrap_95_low'],r['bootstrap_95_high']],[r['fold'],r['fold']],color=color,lw=2)
                ax.plot(r['observed_gap_training_sd'],r['fold'],'o',color=color)
            ax.axvline(0,color='gray',ls='--',lw=1)
            ax.set(title=f"{'Source tissue' if ai==0 else 'Tumor-selected tissue'} · PC{pc}",
                xlabel='Observed methylated minus unmethylated gap / training SD',ylabel='Held-out fold',yticks=range(5))
    fig.suptitle('TCGA observed class associations: pointwise 95% PCA-refit bootstrap intervals\nRed marks flag unstable PC directions; each point uses 29–31 held-out patients',fontsize=11)
    fig.tight_layout()
    for ext in ('pdf','png'):fig.savefig(out/f'TCGA_observed_PC_effects.{ext}',dpi=180)
    plt.close(fig)


def make_manifest(base,out,archive):
    prior=base/MDE/'convnext_v2_t/manifest.json'
    mde=json.loads(prior.read_text())
    if sha(archive)!=mde['input_sha256']:raise ValueError('Patient archive differs from the completed MDE study')
    identity=dict(protocol=PROTOCOL,source_sha256=sha(__file__),input_sha256=sha(archive),
        mde_signature=mde['signature'],mde_manifest_sha256=sha(prior),
        python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__)
    sig=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    manifest=dict(**identity,signature=sig)
    path=out/'manifest.json'
    if path.exists() and json.loads(path.read_text())!=manifest:
        raise ValueError('Source/input/protocol/software changed; refusing to mix saved blocks')
    if not path.exists():put(path,manifest)
    return manifest


def startup(base,out,archive):
    manifest=make_manifest(base,out,archive);initialize(str(archive))
    reference=read_csv(base/MDE/'convnext_v2_t/sample_standard_deviations.csv')
    if len(reference)!=20:raise ValueError('Original fold/PC reference table incomplete')
    for row in reference:
        ai=ARMS.index(row['tissue']);f=int(row['fold']);pc=int(row['pc']);j=0 if pc==1 else 1
        r=REF[ai,f];d=DATA[f]
        gap=class_gap(r['scores'],Y,d['held_out'],np.ones(149))[j]/r['sd'][pc-1]
        if not np.isclose(gap,float(row['held_out_class_gap_sd']),rtol=1e-6,atol=1e-8) or not np.isclose(r['sd'][pc-1],float(row['training_score_sd']),rtol=1e-6,atol=1e-8):
            raise ValueError('Observed PC effect or training SD differs from the existing MDE reference')
    strata=[]
    for ix in STRATA['fold_site']:
        strata.append(dict(fold=int(FOLD[ix[0]]),site=str(DATA[0]['patient_id'][ix[0]]).split('-')[1],
            patients=len(ix),methylated=int(Y[ix].sum()),movable=len(set(Y[ix]))>1))
    write_csv(out/'site_strata.csv',strata)
    # Reference only: these thresholds describe the full 149-patient MMD design,
    # not a detection threshold for a single held-out fold of about 30 patients.
    shutil.copyfile(base/MDE/'convnext_v2_t/mde_brackets.csv',out/'completed_mde_reference.csv')
    rec=dict(patients=149,class_counts_unmethylated_methylated=np.bincount(Y).tolist(),
        held_out_counts=[int(d['held_out'].sum()) for d in DATA],reference_pc_rows_matched=20,
        site_strata=len(strata),patients_in_mixed_label_strata=sum(r['patients'] for r in strata if r['movable']),
        neural_training=False,gpu_work=False,new_feature_cache=False,prior_cohort_use_disclosed=True)
    put(out/'startup_checks.json',rec);print(json.dumps(rec,indent=2),flush=True)
    return manifest


def export_results(out):
    state=json.loads((out/'status.json').read_text())
    if not state['complete']:raise ValueError('Analysis incomplete; repeat run before exporting final results')
    output=out/'TCGA_observed_effect_results.zip';tmp=output.with_name(output.name+'.temporary')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.iterdir()):
            if p.is_file() and p.suffix in ('.json','.csv','.npz','.pdf','.png'):
                z.write(p,'results/'+p.name)
        z.write(Path(__file__),'code/tcga_observed_effect.py')
    os.replace(tmp,output)
    print('ARCHIVE TO SHARE:',output,flush=True)
    return output


def git_call(folder,*args,check=True):
    p=subprocess.run(['git','-C',str(folder),*args],capture_output=True,check=False)
    if check and p.returncode:raise ValueError(p.stderr.decode(errors='replace')[:1500])
    return p


def publish(base,out):
    state=json.loads((out/'status.json').read_text());m=json.loads((out/'manifest.json').read_text())
    if not state['complete'] or m['source_sha256']!=sha(__file__):raise ValueError('Completed results and current code do not match')
    bundle=base/'tcga-observed-effect.bundle'
    if not bundle.is_file():raise ValueError('Place the supplied tcga-observed-effect.bundle in the workspace root')
    gh=shutil.which('gh') or str(base/'bin/gh')
    if subprocess.run([gh,'auth','status','--hostname','github.com'],capture_output=True).returncode:
        raise ValueError('Existing GitHub login unavailable; no new login flow or password prompt started')
    subprocess.run([gh,'auth','setup-git','--hostname','github.com'],check=True)
    folder=Path(tempfile.mkdtemp(prefix='publish-tcga-observed-',dir=base/'experiments/alternative-models/checkouts'))
    subprocess.run([gh,'repo','clone','JHU-Pytorch-FA26-Group1/gbm-mgmt-wsi',str(folder)],check=True)
    git_call(folder,'bundle','verify',str(bundle));git_call(folder,'fetch',str(bundle),'refs/heads/'+BRANCH)
    git_call(folder,'checkout','-b',BRANCH,'FETCH_HEAD')
    remote='refs/remotes/origin/'+BRANCH
    if git_call(folder,'rev-parse','--verify',remote,check=False).returncode==0:
        if git_call(folder,'merge-base','--is-ancestor','HEAD',remote,check=False).returncode==0:
            git_call(folder,'merge','--ff-only',remote)
        elif git_call(folder,'merge-base','--is-ancestor',remote,'HEAD',check=False).returncode:
            raise ValueError('Publication branch diverged; no force push attempted')
    source=git_call(folder,'show','HEAD:'+GIT_SOURCE).stdout
    if hashlib.sha256(source).hexdigest()!=sha(__file__):raise ValueError('Bundled source differs from the exact executed script')
    destination=folder/'alternative_models/tcga_observed_effect/results/convnext_v2_t';destination.mkdir(parents=True,exist_ok=True)
    files=['manifest.json','startup_checks.json','status.json','complete.json','site_strata.csv',
        'observed_pc_effects_by_fold.csv','observed_class_tests.csv','completed_mde_reference.csv',
        'TCGA_observed_PC_effects.pdf','TCGA_observed_PC_effects.png','benchmark.json']
    for name in files:
        if (out/name).is_file():shutil.copyfile(out/name,destination/name)
    git_call(folder,'add','alternative_models/tcga_observed_effect/results')
    if git_call(folder,'diff','--cached','--quiet',check=False).returncode:
        if git_call(folder,'config','user.name',check=False).returncode or git_call(folder,'config','user.email',check=False).returncode:
            login=subprocess.check_output([gh,'api','user','--jq','.login'],text=True).strip()
            git_call(folder,'config','user.name',login);git_call(folder,'config','user.email',login+'@users.noreply.github.com')
        git_call(folder,'commit','-m','Record observed TCGA class associations, bootstrap intervals and permutation tests')
    p=git_call(folder,'push','origin','HEAD:refs/heads/'+BRANCH,check=False)
    print(p.stdout.decode()+p.stderr.decode(),flush=True)
    if p.returncode:raise ValueError('Normal push failed; no force push attempted')
    print('Published exact code and aggregate results. Patient features and raw resampling blocks were not pushed.',flush=True)


class SyntheticChecks(unittest.TestCase):
    def test_bootstrap_preserves_original_fold_class_counts(self):
        y=np.arange(149)%2;fold=np.arange(149)%5
        with patch.dict(globals(),Y=y,FOLD=fold):
            frequency=bootstrap_frequency(123)
            np.testing.assert_array_equal(frequency,bootstrap_frequency(123))
        self.assertEqual(int(frequency.sum()),149)
        for f in range(5):
            for c in (0,1):
                ix=np.flatnonzero((fold==f)&(y==c))
                self.assertEqual(int(frequency[ix].sum()),len(ix))
        np.testing.assert_array_equal(y,np.arange(149)%2)

    def test_permutations_preserve_each_site_fold_class_count(self):
        y=np.arange(149)%2;fold=np.arange(149)%5;site=np.arange(149)%3
        groups=[np.flatnonzero((fold==f)&(site==s)) for f in range(5) for s in range(3)]
        with patch.dict(globals(),Y=y,STRATA={'fold_site':groups}):
            labels=permutation_labels(0,10,'fold_site')
        for ix in groups:
            np.testing.assert_array_equal(labels[:,ix].sum(axis=1),np.repeat(y[ix].sum(),10))

    def test_weighted_pca_matches_explicit_resampling(self):
        rng=np.random.default_rng(54);x=rng.normal(size=(30,40));w=rng.integers(0,4,30)
        m,a,sd,e=weighted_pca(x,w);xx=np.repeat(x,w,axis=0);_,s,v=np.linalg.svd(xx-xx.mean(0),full_matrices=False)
        np.testing.assert_allclose(m,xx.mean(0),atol=1e-14)
        np.testing.assert_allclose(sd,s[:6]/np.sqrt(len(xx)-1),rtol=1e-11)
        np.testing.assert_allclose(abs(np.diag(a@v[:6].T)),1,atol=1e-11)

    def test_held_out_patients_do_not_fit_pca(self):
        rng=np.random.default_rng(4);x=rng.normal(size=(30,40));w=np.ones(30,dtype=int);w[-5:]=0
        a=weighted_pca(x,w);x[-5:]+=1e7;b=weighted_pca(x,w)
        np.testing.assert_allclose(a[0],b[0],atol=1e-12);np.testing.assert_allclose(a[1],b[1],atol=1e-12)

    def test_mmd_matches_direct_class_sums(self):
        x=np.array([[0.],[1.],[3.],[4.],[7.]]);k=np.exp(-squared_distances(x));np.fill_diagonal(k,0)
        g=np.array([[0.,0.,1.,1.,1.]]);a=np.flatnonzero(g[0]);b=np.flatnonzero(1-g[0])
        expected=k[np.ix_(a,a)].sum()/6+k[np.ix_(b,b)].sum()/2-2*k[np.ix_(a,b)].mean()
        self.assertAlmostEqual(float(mmd_statistics(k,g)[0]),expected)

    def test_sign_invariant_omnibus_does_not_cancel(self):
        gap=np.array([.5,-.5]);w=np.array([.5,.5])
        self.assertEqual(float(w@gap),0.)
        self.assertEqual(float(w@(gap**2)),.25)
        self.assertEqual(float(w@(gap**2)),float(w@((-gap)**2)))

    def test_holm_adjustment(self):
        np.testing.assert_allclose(holm(np.array([.01,.04,.2])),[.03,.08,.2])

    def test_block_identity_and_resume(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'block.npz'
            job=dict(path=str(p),start=0,end=3,signature='fixture',stop_at=float('inf'))
            fake=(np.zeros((2,5,2)),)*5+(np.zeros((2,5)),)
            with patch(__name__+'.bootstrap_one',return_value=fake) as call:
                bootstrap_block(job);bootstrap_block(job)
                self.assertEqual(call.call_count,3)
            with self.assertRaises(ValueError):verify_block(p,'different',0,3)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('task',choices=['test','check','benchmark','run','status','export','publish'])
    ap.add_argument('--base',type=Path,default=BASE);ap.add_argument('--workers',type=int,default=3)
    ap.add_argument('--budget-seconds',type=int,default=1800)
    a=ap.parse_args()
    if a.workers<1 or a.budget_seconds<1:ap.error('Workers and time budget must be positive')
    if a.task=='test':
        suite=unittest.defaultTestLoader.loadTestsFromTestCase(SyntheticChecks)
        raise SystemExit(0 if unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful() else 1)
    out=a.base/EXPERIMENT
    if a.task=='status':
        for name in ('status.json','observed_class_tests.csv','observed_pc_effects_by_fold.csv'):
            p=out/name;print('\n'+name+'\n'+(p.read_text() if p.is_file() else 'Not yet available'))
        return
    if a.task=='export':export_results(out);return
    if a.task=='publish':publish(a.base,out);return
    out.mkdir(parents=True,exist_ok=True)
    with (out/'analysis.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        archive=a.base/MDE/'inputs/convnext_v2_t.zip'
        manifest=startup(a.base,out,archive)
        if a.task=='check':return
        if a.task=='benchmark':
            t=time.monotonic()
            for i in range(20):bootstrap_one(1_000_000+i)
            boot=(time.monotonic()-t)/20
            rates={}
            for scheme in SCHEMES:
                t=time.monotonic();statistics(permutation_labels(1_000_000,1_000_250,scheme))
                rates[scheme]=(time.monotonic()-t)/250
            rec=dict(bootstrap_serial_seconds_per_replicate=boot,permutation_serial_seconds_per_assignment=rates,
                requested_bootstrap_replicates=PROTOCOL['bootstrap_replicates'],
                requested_permutations_per_scheme=PROTOCOL['permutations_per_scheme'],workers=a.workers,
                projected_parallel_minutes=(boot*PROTOCOL['bootstrap_replicates']+sum(rates.values())*PROTOCOL['permutations_per_scheme'])/a.workers/60,
                note='Projection excludes contention, startup and output rendering. Timing probes are excluded from scientific resampling outputs.')
            put(out/'benchmark.json',rec);print(json.dumps(rec,indent=2),flush=True);return
        stop_at=time.time()+a.budget_seconds
        jobs=jobs_for(out,manifest['signature'],stop_at)
        pending=[]
        for job in jobs:
            if Path(job['path']).exists():verify_block(Path(job['path']),manifest['signature'],job['start'],job['end'])
            else:pending.append(job)
        with ProcessPoolExecutor(max_workers=a.workers,mp_context=mp.get_context('spawn'),
                initializer=initialize,initargs=(str(archive),)) as pool:
            futures=[pool.submit(do_job,j) for j in pending]
            for future in as_completed(futures):
                path=future.result()
                if path:print('Saved '+Path(path).name,flush=True)
        state,records,tests=summary(out,manifest['signature'])
        plot(out,records);print(json.dumps(state,indent=2),flush=True)
        if state['complete']:export_results(out)
        else:print('Time budget reached or blocks missing. Repeat the same run command to resume; final intervals/p-values are withheld until their resampling stage is complete.',flush=True)


if __name__=='__main__':
    main()
