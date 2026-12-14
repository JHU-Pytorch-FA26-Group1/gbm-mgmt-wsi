"""Export existing CPTAC patient vectors and provenance for the TCGA power study.

Run unchanged with the existing alternative-models-training-env Python. Only a
new export directory is written. No torch, encoding, training, GPU, network or
scheduler operation is used. Missing features produce a diagnostic archive.
"""
import os
for variable in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[variable]='1'
import argparse
import csv
from datetime import datetime,timezone
import hashlib
import io
import json
from pathlib import Path
import tempfile
import zipfile
import numpy as np

BASE=Path('/workspace/persist/crivas4-microscopy')
PIN='paired-cv-c574a18fd9e64e196f525c87c9cbed8f744e6b04'
SKIP={'.git','.cache','__pycache__','site-packages','node_modules','tiles',
      'generated','images','checkouts','qc-code','His-MMDM','.hismmdm-tools',
      'hismmdm-env','alternative-models-training-env','.venv','venv',
      'cptac-power-export'}
FIELDS=('backbone','initial_model_sha256','preprocessing')
ID_KEYS=('patient_id','patient_ids','ids')
FEATURE_KEYS=('qc_source','tumor_roi','embeddings','features','X')


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda:f.read(4*1024*1024),b''):h.update(part)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def put_json(path,value):
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def safe_child(root,name):
    root=Path(root).resolve();p=(root/name).resolve()
    if not p.is_relative_to(root):raise ValueError('Cache file escapes its cache directory')
    return p


def normalization(record):
    n=record.get('normalization')
    if not isinstance(n,dict):raise ValueError('Missing normalization provenance')
    required={'reference_patient','reference_patch_id','stain_matrix_target','maxC_target','fold'}
    if not required.issubset(n):raise ValueError('Incomplete Macenko reference provenance')
    return {k:n[k] for k in sorted(required)}


def fingerprint(record):
    if record.get('protocol')!='alternative-feature-cache-v1' or record.get('complete') is not True:
        raise ValueError('Not a complete original-format frozen feature cache')
    if any(not record.get(k) for k in FIELDS):raise ValueError('Missing encoder/preprocessing identity')
    return {**{k:record[k] for k in FIELDS},'normalization':normalization(record)}


def patient_mean(folder,patient,record):
    p=safe_child(folder,record['file'])
    if not record.get('sha256') or digest(p)!=record['sha256']:
        raise ValueError('Patient cache checksum mismatch: '+patient)
    with np.load(p,allow_pickle=False) as z:
        x=z['embeddings'];tiles=z['tile_ids']
        if (x.ndim!=2 or x.shape[1]!=768 or len(x)!=int(record['tiles']) or not len(x)
            or len(tiles)!=len(x) or len(np.unique(tiles))!=len(tiles) or not np.isfinite(x).all()):
            raise ValueError('Invalid patient tile embeddings: '+patient)
        return x.mean(axis=0,dtype=np.float64),len(x)


def inventory(base):
    caches=[];arrays=[]
    for folder,dirs,files in os.walk(base):
        dirs[:]=sorted(d for d in dirs if d not in SKIP and not d.endswith('-env'))
        for name in sorted(files):
            p=Path(folder)/name
            if name=='cache.json':caches.append(p)
            elif p.suffix=='.npz' and not name.startswith('patient-'):
                # Inspect NPZ member names, never notebook output or huge tile arrays.
                try:
                    if p.stat().st_size>64*1024*1024:continue
                    with zipfile.ZipFile(p) as z:
                        if sum(i.file_size for i in z.infolist())>256*1024*1024:continue
                        keys=set(z.namelist())
                    if keys & {k+'.npy' for k in ID_KEYS} and keys & {k+'.npy' for k in FEATURE_KEYS}:
                        arrays.append(p)
                except (OSError,zipfile.BadZipFile):continue
    return caches,arrays


def canonical_labels(base,stage,report):
    candidates=[base/'experiments/alternative-models/checkouts'/PIN/'manifests/patient_labels.csv',
                base/'gbm-mgmt-wsi-alternative-models/manifests/patient_labels.csv',
                base/'gbm-mgmt-wsi/manifests/patient_labels.csv']
    tables=[]
    for p in candidates:
        if not p.is_file():continue
        with p.open(newline='',encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
        labels={}
        for r in rows:
            if r['source']!='CPTAC':continue
            if r['patient_id'] in labels or r['mgmt_status'] not in ('Methylated','Unmethylated'):
                raise ValueError('Duplicate/unknown canonical CPTAC label in '+str(p))
            labels[r['patient_id']]=int(r['mgmt_status']=='Methylated')
        if labels:tables.append((p,labels))
    if not tables:raise ValueError('No canonical CPTAC patient_labels.csv found')
    path,labels=tables[0]
    if any(other!=labels for _,other in tables[1:]):raise ValueError('Canonical CPTAC manifests disagree; refusing to select labels silently')
    (stage/'canonical_cptac_patient_labels.csv').write_bytes(path.read_bytes())
    report['canonical']={'path':str(path),'sha256':digest(path),'cptac_patients':len(labels),
                         'methylated':sum(labels.values()),'unmethylated':len(labels)-sum(labels.values())}
    return labels


def reference_records(base,stage,report):
    analysis=base/'experiments/alternative-models/paired-fivefold-analysis.vF64647i'
    root=base/'experiments/alternative-models/convnext-paired-fivefold-v1'
    coverage=read_json(analysis/'coverage.json');refs=[];discovery_ids=set()
    for f in range(5):
        a=analysis/f'fold-{f}-patients.npz';cache=root/f'fold-{f}/qc_source/cache/cache.json'
        item={'fold':f,'patient_arrays':str(a),'cache_metadata':str(cache)}
        try:
            with np.load(a,allow_pickle=False) as z:
                ids=z['patient_id'].astype(str);held=z['held_out'];x=z['qc_source']
                if len(ids)!=149 or len(set(ids))!=149 or x.shape!=(149,768) or not np.isfinite(x).all():
                    raise ValueError('Original TCGA array coverage differs')
                discovery_ids.update(ids.tolist());m=read_json(cache);fp=fingerprint(m)
                if m['normalization']['reference_patient']!=coverage[f]['embedding_reference']:
                    raise ValueError('Cache reference differs from original coverage.json')
                if m['normalization']['reference_patient'] not in set(ids[~held]):
                    raise ValueError('TCGA normalization reference is outside fold training')
                if set(m['patients'])!=set(ids):raise ValueError('Reference cache patient coverage changed')
                patient=min(m['patients'],key=lambda p:int(m['patients'][p]['tiles']))
                mean,count=patient_mean(cache.parent,patient,m['patients'][patient])
                if not np.array_equal(mean,x[np.flatnonzero(ids==patient)[0]]):
                    raise ValueError('TCGA cache probe mean differs from saved analysis vector')
            item.update(valid=True,array_sha256=digest(a),cache_sha256=digest(cache),
                        fingerprint=fp,probe_patient=patient,probe_tiles=count,
                        scope='One checksum-verified patient probe plus cache metadata; not a full re-audit of all reference tiles')
            target=stage/'reference'/f'fold-{f}';target.mkdir(parents=True)
            (target/a.name).write_bytes(a.read_bytes());(target/'cache.json').write_bytes(cache.read_bytes())
            refs.append((f,fp))
        except Exception as e:item.update(valid=False,error=str(e))
        report['references'].append(item)
    (stage/'reference/coverage.json').parent.mkdir(parents=True,exist_ok=True)
    (stage/'reference/coverage.json').write_bytes((analysis/'coverage.json').read_bytes())
    return refs,discovery_ids


def export_array(p,labels,discovery_ids,stage,index):
    with np.load(p,allow_pickle=False) as z:
        id_key=next(k for k in ID_KEYS if k in z)
        ids=z[id_key].astype(str)
        if ids.ndim!=1 or len(set(ids))!=len(ids):raise ValueError('Duplicate/nonvector patient IDs')
        keep=np.array([v in labels for v in ids]);selected=ids[keep]
        if not keep.any():return None
        if set(selected)&discovery_ids:raise ValueError('CPTAC/discovery patient overlap')
        result={'patient_id':selected,'label':np.array([labels[v] for v in selected])}
        for key in FEATURE_KEYS:
            if key in z:
                x=z[key]
                if x.shape!=(len(ids),768) or not np.isfinite(x).all():raise ValueError('Unexpected patient feature dimensions: '+key)
                result[key]=x[keep]
        if 'label' in z and not np.array_equal(z['label'][keep],result['label']):
            raise ValueError('Existing array labels disagree with canonical CPTAC labels')
    target=stage/'candidate_arrays'/f'candidate-{index:03d}';target.mkdir(parents=True)
    np.savez_compressed(target/'cptac-patients.npz',**result)
    evidence=[]
    for name in ('manifest.json','normalization.json','coverage.json','cache.json','provenance.json'):
        q=p.parent/name
        if q.is_file() and q.stat().st_size<4*1024*1024:
            (target/name).write_bytes(q.read_bytes());evidence.append({'path':str(q),'sha256':digest(q)})
    return {'path':str(p),'sha256':digest(p),'input_patient_id_key':id_key,'patients':len(selected),'missing_canonical_patients':sorted(set(labels)-set(selected)),
            'export':str((target/'cptac-patients.npz').relative_to(stage)),'keys':list(result),'adjacent_evidence':evidence,
            'compatibility':'Unverified candidate. Matching dimensions do not establish matching encoder or preprocessing.'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base',type=Path,default=BASE)
    args=parser.parse_args();base=args.base.resolve()
    out=base/'experiments/alternative-models/cptac-power-export';out.mkdir(parents=True,exist_ok=True)
    stamp=datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S-')
    stage=Path(tempfile.mkdtemp(prefix=stamp,dir=out))
    report={'created_utc':datetime.now(timezone.utc).isoformat(),'base':str(base),'references':[],
            'cache_inventory':[],'candidate_arrays':[],'errors':[],
            'prior_cptac_exposure':'Known earlier CPTAC model/test use. This export does not certify a pristine held-out cohort.',
            'neural_training':False,'new_encoding':False,'gpu_used':False}
    print('New export directory:',stage,flush=True)
    try:
        labels=canonical_labels(base,stage,report)
        refs,discovery=reference_records(base,stage,report)
        if set(labels)&discovery:raise ValueError('Canonical CPTAC patients overlap original TCGA IDs')
        caches,arrays=inventory(base)
        print(f'Found {len(caches)} cache metadata files and {len(arrays)} patient-array candidates.',flush=True)
        seen=set();exported=0
        for p in arrays:
            try:
                info=export_array(p,labels,discovery,stage,len(report['candidate_arrays']))
                if info:report['candidate_arrays'].append(info)
            except Exception as e:report['errors'].append({'path':str(p),'error':str(e)})
        for p in caches:
            try:
                m=read_json(p);patients=m.get('patients',{})
                ids=sorted(set(patients)&set(labels)) if isinstance(patients,dict) else []
                if not ids:continue
                info={'path':str(p),'sha256':digest(p),'cptac_patients':len(ids),'complete':m.get('complete'),
                      'backbone':m.get('backbone'),'preprocessing':m.get('preprocessing'),'matched_reference_folds':[]}
                report['cache_inventory'].append(info)
                evidence=stage/'cache_inventory'/f"cache-{len(report['cache_inventory'])-1:03d}"
                evidence.mkdir(parents=True)
                (evidence/'cache.json').write_bytes(p.read_bytes())
                fp=fingerprint(m);matched=[f for f,r in refs if fp==r];info['matched_reference_folds']=matched
                if not matched:info['status']='Encoder/normalization/preprocessing mismatch; embeddings not exported';continue
                signature=hashlib.sha256(json.dumps({'fingerprint':fp,'patients':patients},sort_keys=True).encode()).hexdigest()
                if signature in seen:info['status']='Duplicate cache metadata; already exported';continue
                target=stage/'matched_caches'/f'cache-{exported:03d}';target.mkdir(parents=True,exist_ok=True)
                means=[];counts=[]
                for i,patient in enumerate(ids,1):
                    mean,count=patient_mean(p.parent,patient,patients[patient]);means.append(mean);counts.append(count)
                    print(f'Cache {exported}: verified and pooled CPTAC patient {i}/{len(ids)}',flush=True)
                np.savez_compressed(target/'cptac-patients.npz',patient_id=np.asarray(ids),label=np.array([labels[v] for v in ids]),
                                    embeddings=np.stack(means),tile_count=np.asarray(counts))
                (target/'cache.json').write_bytes(p.read_bytes())
                plan=Path(m.get('plan',''))
                info.update(status='Hash-verified cached vectors pooled; tissue coverage/ROI requires review',
                            export=str((target/'cptac-patients.npz').relative_to(stage)),
                            missing_canonical_patients=sorted(set(labels)-set(ids)),
                            feature_label='embeddings; no assumption that this cache is source or tumor-only tissue')
                if plan.is_file():
                    info['plan']={'path':str(plan),'bytes':plan.stat().st_size,'sha256':digest(plan)}
                    if plan.stat().st_size<8*1024*1024:(target/'plan.json').write_bytes(plan.read_bytes())
                put_json(target/'export_provenance.json',info);seen.add(signature);exported+=1
            except Exception as e:report['errors'].append({'path':str(p),'error':str(e)})
        report['matched_cache_exports']=exported
        report['status']=('EXPORTED_EXISTING_FEATURES_REQUIRES_PROVENANCE_REVIEW' if exported or report['candidate_arrays']
                          else 'NO_COMPATIBLE_CPTAC_FEATURES_FOUND')
        # Preserve known prior mixed-cohort roles without reading training checkpoints.
        for folder in ('he-full-coverage-progress-v2','he-cptac65-fullgpu'):
            q=base/folder/'patient_split.csv'
            if q.is_file():
                (stage/(folder+'-patient_split.csv')).write_bytes(q.read_bytes())
    except Exception as e:
        report['status']='DIAGNOSTIC_ONLY';report['errors'].append({'error':str(e)})
    put_json(stage/'export_report.json',report)
    (stage/'README.txt').write_text('Existing patient vectors only. No training, new encoding or GPU use.\n'
        'Candidate vectors require encoder, stain-reference, tissue-selection, identity and prior-exposure review before analysis.\n'
        'The original CV cache builder skipped CPTAC; no embeddings may exist.\n'
        'If this is diagnostic-only, share it so a compatible frozen-encoding step can be planned explicitly.\n')
    files=[p for p in stage.rglob('*') if p.is_file()]
    receipt={'script_sha256':digest(Path(__file__)),'files':[{'path':str(p.relative_to(stage)),'bytes':p.stat().st_size,'sha256':digest(p)} for p in sorted(files)]}
    put_json(stage/'export_receipt.json',receipt)
    archive=stage.with_suffix('.zip')
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(stage.rglob('*')):
            if p.is_file():z.write(p,p.relative_to(stage))
    with zipfile.ZipFile(archive) as z:
        for item in receipt['files']:
            raw=z.read(item['path'])
            if len(raw)!=item['bytes'] or hashlib.sha256(raw).hexdigest()!=item['sha256']:raise ValueError('Archive verification failed')
    print('\nSTATUS:',report['status'])
    print('ARCHIVE TO SHARE:',archive)
    print('ARCHIVE SHA256:',digest(archive))
    print('ARCHIVE SIZE MiB:',round(archive.stat().st_size/1024**2,2))
    print('Training jobs, source data and existing checkpoints were not changed.')


if __name__=='__main__':main()
