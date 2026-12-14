"""Replay the recovered power functions with their original defaults and seeds.

The archived inline source is parsed, not run as a shell script. Only five
numeric function definitions are loaded; extraction, MI and classifier fits are
not executed. Supplied embeddings and original aggregate CSVs are read only.
"""
import os
for variable in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[variable]='1'
import argparse
import ast
import csv
import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
import zipfile
import numpy as np
from scipy.spatial.distance import cdist


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    source=Path(__file__).parent/'original/recovered_inline_scripts.txt'
    raw=source.read_text()
    code=raw.split("<<'PY'\n")[2].split('\nPY\nBASH')[0]
    names={'memberships','mmd','pvalue','allocate','power'}
    functions=[n for n in ast.parse(code).body if isinstance(n,ast.FunctionDef) and n.name in names]
    assert {n.name for n in functions}==names
    namespace={'np':np,'cdist':cdist}
    exec(compile(ast.Module(body=functions,type_ignores=[]),str(source),'exec'),namespace)
    folds=[]
    with zipfile.ZipFile(args.archive) as z:
        receipt=json.loads(z.read('export_receipt.json'))
        for item in receipt['files']:
            data=z.read(item['archive_path'])
            assert hashlib.sha256(data).hexdigest()==item['sha256'] and len(data)==item['bytes']
        for f in range(5):
            with np.load(io.BytesIO(z.read(f'inputs/fold-{f}-patients.npz')),allow_pickle=False) as d:
                folds.append({k:d[k] for k in d.files})
        archived=list(csv.DictReader(io.StringIO(z.read('results/mmd_power.csv').decode())))
        archived_mmd=list(csv.DictReader(io.StringIO(z.read('results/mmd.csv').decode())))
    arms=('qc_source','tumor_roi');pcs=(1,5)
    held_counts=np.array([d['held_out'].sum() for d in folds])
    class_counts=np.array([d['label'][d['held_out']].sum() for d in folds])
    weights=held_counts/held_counts.sum()
    geometry={};mmd_groups=[];rng=np.random.default_rng(42)
    for f,d in enumerate(folds):
        test=d['held_out'];y=d['label'][test]
        mmd_groups.append(namespace['memberships'](y,4999,rng))
        namespace['memberships'](y,999,rng)  # Original MI permutation RNG consumption.
        for arm in arms:
            center=d[arm][~test].mean(axis=0);train=d[arm][~test]-center
            _,_,basis=np.linalg.svd(train,full_matrices=False)
            geometry[arm,f]=train,d[arm][test]-center,basis
    namespace.update(geometry=geometry,weights=weights,class_counts=class_counts,
                     held_counts=held_counts,reps=200,perms=199)
    observed=[]
    for arm in arms:
        stats=np.stack([namespace['mmd'](geometry[arm,f][1],mmd_groups[f]) for f in range(5)])
        for f in range(5):
            old=next(r for r in archived_mmd if r['arm']==arm and r['fold']==str(f))
            observed.append({'arm':arm,'fold':f,'mmd_absolute_difference':abs(stats[f,0]-float(old['mmd2'])),
                             'p_matches':namespace['pvalue'](stats[f])==float(old['p'])})
        combined=weights@stats
        old=next(r for r in archived_mmd if r['arm']==arm and r['fold']=='combined')
        observed.append({'arm':arm,'fold':'combined','mmd_absolute_difference':abs(combined[0]-float(old['mmd2'])),
                         'p_matches':namespace['pvalue'](combined)==float(old['p'])})
    effects=[(0,0.),*product(pcs,(.35,.65,1.))]
    grid=list(product(arms,(149,200,300,500),effects))
    def run(task):
        i,_=task;path=args.out/f'condition-{i:02d}.json'
        if path.exists():return json.loads(path.read_text())
        row=namespace['power'](task)
        old=archived[i]
        assert (row['arm'],row['patients'],row['pc'],row['shift_sd'])==(old['arm'],int(old['patients']),int(old['pc']),float(old['shift_sd']))
        row.update(archived_detections=int(old['detections']),detections_match=row['detections']==int(old['detections']))
        path.write_text(json.dumps(row,indent=2)+'\n')
        return row
    result=[]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i,row in enumerate(pool.map(run,enumerate(grid)),1):
            result.append(row)
            print(f"{i}/56: {row['arm']} N={row['patients']} PC{row['pc']} shift={row['shift_sd']} detections={row['detections']}; archived={row['archived_detections']}",flush=True)
    with (args.out/'replay_comparison.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(result[0]));writer.writeheader();writer.writerows(result)
    report={'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
            'replay_script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'conditions':len(result),'exact_detection_matches':sum(r['detections_match'] for r in result),
            'observed_mmd_checks':observed,'numpy':np.__version__,
            'original_functions_used':sorted(names),'neural_training':False,
            'interpretation':'Seeded replay of the recovered original, not the fixed-training-bandwidth follow-up. Original software versions were not recorded; discrepancies must be retained.'}
    (args.out/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
