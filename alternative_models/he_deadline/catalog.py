"""CPU-only, hash-pinned real/variant manifest and a new CPTAC patient holdout."""
import csv
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from alternative_models.patch_level import protocol as p

BATCHES={
 'A-resize-original':('fold-0-balanced-4000',2000,'A','resize'),
 'A-resize-additional':('fold-0-resize-matched-additional12000',6000,'A','resize'),
 'A-crop':('fold-0-corners-16000',8000,'A','crop'),
 'B-resize-original':('half-B-fold-0-matched-32000/resize-original-4000',2000,'B','resize'),
 'B-resize-additional':('half-B-fold-0-matched-32000/resize-additional12000',6000,'B','resize'),
 'B-crop':('half-B-fold-0-matched-32000/corners-16000',8000,'B','crop')}

def read_csv(path):
    with Path(path).open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def checked(path, expected, evidence):
    path=Path(path).resolve()
    actual=p.sha(path)
    if actual!=expected:raise ValueError(f'Input hash mismatch: {path}')
    evidence[str(path)]=actual
    return path

def split_patients(canonical, seed=0):
    tcga=sorted(k for k,r in canonical.items() if r['source']=='TCGA')
    cptac=sorted(k for k,r in canonical.items() if r['source']=='CPTAC')
    if len(tcga)!=151 or len(cptac)!=83:raise ValueError('Expected canonical 151 TCGA + 83 CPTAC patients')
    c_train,test=train_test_split(cptac,test_size=54,random_state=seed,
                                stratify=[canonical[k]['label'] for k in cptac])
    c_train=sorted(c_train)
    c_inner,c_dev=train_test_split(c_train,test_size=.2,random_state=p.seed_for(seed,'cptac-inner')%(2**32),
                                 stratify=[canonical[k]['label'] for k in c_train])
    dev=set(c_dev)|{k for k in tcga if canonical[k]['original_fold']=='0'}
    development=set(tcga)|set(c_train)
    roles={k:('test' if k in test else 'inner_validation' if k in dev else 'inner_train') for k in canonical}
    if dev&set(test) or development&set(test) or development|set(test)!=set(canonical):
        raise ValueError('Patient partition overlap/omission')
    return roles

def join_roi(table, folder, evidence):
    selected=set()
    if table.patch_id.duplicated().any():raise ValueError('Duplicate original patch IDs')
    for (half,slide),group in table.groupby(['part','slide_id'],sort=True):
        f=Path(folder)/f'{half}-{slide}.csv'
        evidence[str(f.resolve())]=p.sha(f)
        expected={r.patch_id:(r.patient_id,str(r.fold),int(r.x_target),int(r.y_target),r.source)
                  for r in group.itertuples()}
        for row in read_csv(f):
            identity=(row['patient_id'],str(row['fold']),int(row['x_target']),int(row['y_target']),row['source'])
            if (row['half']!=half or row['slide_id']!=slide or expected.pop(row['patch_id'],None)!=identity):
                raise ValueError(f'Wrong or duplicate ROI identity: {f}')
            if row['reason']:
                if row['tumor_fraction']!='':raise ValueError('Unscored ROI row also claims a fraction')
                continue
            v=float(row['tumor_fraction'])
            if not np.isfinite(v) or not 0<=v<=1:raise ValueError('Invalid ROI probability')
            if v>=.5:selected.add(row['patch_id'])
        if expected:raise ValueError(f'Incomplete ROI score map: {f}')
    return selected

def variant_catalog(pilot, originals, canonical, roles, evidence, qc_manager=None):
    from alternative_models.he_deadline.variant_qc import discover
    receipts=qc_manager.discover() if qc_manager else discover([pilot])
    original=originals.set_index('patch_id',verify_integrity=True)
    variants=[]; seen=set(); summary=[]; generation_patients=set()
    for tag,(relative,expected,half,design) in BATCHES.items():
        batch=Path(pilot)/relative
        for shard in (0,1):
            folder=batch/'generated'/f'shard-{shard}'
            manifest=folder/'generation_manifest.csv'
            done=json.loads((folder/'completed.json').read_text())
            checked(manifest,done['manifest_sha256'],evidence)
            if int(done['outputs'])!=expected:raise ValueError(f'Incomplete generation {tag}/{shard}')
            evidence[str((folder/'completed.json').resolve())]=p.sha(folder/'completed.json')
            # Relocated receipts are recognized by immutable generation content, not old directory strings.
            manifest_hash=p.sha(manifest)
            matches=[(a,b,c) for a,b,c in receipts if int(c['shard'])==shard
                     and c['manifest_sha256']==manifest_hash and int(c.get('images',expected))==expected]
            if not matches and qc_manager:
                candidate=qc_manager.complete(tag,batch,shard)
                require_candidate=candidate[2]
                if require_candidate.get('complete') is not True:
                    raise ValueError('CPU QC did not produce a complete receipt')
                if require_candidate['manifest_sha256']!=manifest_hash:
                    raise ValueError('Completed QC belongs to another generation manifest')
                receipts.append(candidate);matches=[candidate]
            if not matches:raise ValueError(f'No current completed v4 QC receipt: {tag}/shard-{shard}')
            if qc_manager:
                for _,_,candidate in matches:qc_manager.policy_check(candidate)
            # Multiple identical archived receipts are harmless, conflicting accepted tables are not.
            if len({c['output_sha256']['accepted.csv'] for _,_,c in matches})!=1:
                raise ValueError(f'Conflicting QC acceptance receipts: {tag}/{shard}')
            accepted,receipt,q=sorted(matches,key=lambda v:str(v[0]))[0]
            checked(accepted,q['output_sha256']['accepted.csv'],evidence)
            evidence[str(receipt.resolve())]=p.sha(receipt)
            checked(batch/'references/patient_folds.csv',q['folds_sha256'],evidence)
            checked(batch/'batch_plan.json',q['batch_plan_sha256'],evidence)
            checked(folder/'batch_run.json',q['batch_run_sha256'],evidence)
            if sum(q['counts'].values())!=expected:raise ValueError('QC does not account for every variant')
            generated={r['variant_id']:r for r in read_csv(manifest)}
            if len(generated)!=expected:raise ValueError('Duplicate/missing raw variant identity')
            # Record all generative input patients, not just accepted children. No inner/test source allowed.
            for r in generated.values():
                person=r['patient_id'];generation_patients.add(person)
                if roles.get(person)!='inner_train' or str(r['held_out_fold'])!='0':
                    raise ValueError(f'Generation source belongs to validation/test: {person}')
                if person not in canonical or canonical[person]['source']!='TCGA':
                    raise ValueError('Unexpected cohort in fold-0 synthetic generation')
            # Original reference lists include reconstruction/style source lineage as well.
            refs=batch/'references/input_manifest.csv'
            evidence[str(refs.resolve())]=p.sha(refs)
            for r in read_csv(refs):
                if roles.get(r['patient_id'])!='inner_train':raise ValueError('Held-out generation reference')
                generation_patients.add(r['patient_id'])
            kept=read_csv(accepted)
            if len(kept)!=q['counts'].get('accept',0):raise ValueError('QC accepted count mismatch')
            for r in kept:
                parent=r['patch_id'];person=r['patient_id']
                if r['pixel_qc_decision']!='accept' or parent not in original.index:
                    raise ValueError('Nonaccepted or missing original parent')
                source=original.loc[parent]
                if (source['patient_id']!=person or source['source']!='TCGA' or str(source['fold'])=='0'
                    or source['slide_id']!=r['slide_id'] or source['pixel_sha256']!=r['pixel_sha256']
                    or str(source['part'])!=half or str(source['fold'])!=str(r['assigned_fold'])):
                    raise ValueError('Synthetic parent identity, coordinates, pixel hash or split changed')
                if r['mgmt_patient_label'].lower()!=('methylated' if canonical[person]['label'] else 'unmethylated'):
                    raise ValueError('Synthetic inherited MGMT label mismatch')
                g=generated.get(r['variant_id'])
                if not g or any(g[k]!=r[k] for k in ('patient_id','patch_id','classifier_path','classifier_sha256')):
                    raise ValueError('Accepted variant does not exactly match generation manifest')
                image=(folder/r['classifier_path']).resolve()
                if not image.is_relative_to(folder.resolve()):raise ValueError('Variant path escapes generation')
                checked(image,r['classifier_sha256'],evidence)
                key=f'{half}:{design}:{r["variant_id"]}'
                if key in seen:raise ValueError(f'Duplicate variant: {key}')
                seen.add(key)
                variants.append(dict(patch_id=key,parent_patch_id=parent,patient_id=person,
                    slide_id=r['slide_id'],source='TCGA',part=half,fold=str(source['fold']),
                    kind='synthetic',design=design,path=str(image),image_sha256=r['classifier_sha256'],
                    label=canonical[person]['label'],role='inner_train',
                    parent_tumor_selected=bool(source.get('tumor_selected',False))))
            summary.append(dict(batch=tag,shard=shard,raw=expected,accepted=len(kept),counts=q['counts'],
                                receipt=str(receipt.resolve()),accepted_csv=str(accepted.resolve())))
    return pd.DataFrame(variants),summary,sorted(generation_patients)

def prepare(base, repo, out):
    import loader
    base,repo,out=Path(base),Path(repo),Path(out)
    out.mkdir(parents=True,exist_ok=True)
    if (out/'manifest.json').exists():
        old=json.loads((out/'manifest.json').read_text())
        for name,expected in old['evidence'].items():checked(name,expected,{})
        for name,expected in old['files'].items():checked(out/name,expected,{})
        return old
    package=base/'packages/AB_qc-v5';evidence={}
    canonical={}
    folds={r['patient_id']:r for r in read_csv(repo/'manifests/patient_folds.csv')}
    for row in read_csv(repo/'manifests/patient_labels.csv'):
        person=row['patient_id']
        if person in canonical or row['mgmt_status'] not in ('Methylated','Unmethylated'):
            raise ValueError('Duplicate/invalid canonical patient label')
        if row['source']!=folds[person]['source']:raise ValueError('Canonical source mismatch')
        canonical[person]=dict(patient_id=person,source=row['source'],label=int(row['mgmt_status']=='Methylated'),
                               original_fold=str(folds[person]['fold']))
    roles=split_patients(canonical)
    preregistered=repo/'alternative_models/he_deadline/patient_split.csv'
    plan=json.loads((repo/'alternative_models/he_deadline/RUN_MANIFEST.json').read_text())
    checked(repo/'manifests/patient_folds.csv',plan['canonical_folds_sha256'],evidence)
    checked(repo/'manifests/patient_labels.csv',plan['canonical_labels_sha256'],evidence)
    checked(preregistered,plan['patient_split_sha256'],evidence)
    pinned={r['patient_id']:r['role'] for r in read_csv(preregistered)}
    if pinned!=roles:raise ValueError('Computed split differs from preregistered patient identities')
    for f in [repo/'manifests/patient_folds.csv',repo/'manifests/patient_labels.csv',
              package/'combined_settings.json',package/'modeling_patches.csv',package/'patient_index.csv']:
        evidence[str(f.resolve())]=p.sha(f)
    combined=json.loads((package/'combined_settings.json').read_text())
    if not combined.get('complete') or set(combined.get('parts',{}))!={'A','B'}:
        raise ValueError('A complete A+B combined package is required')
    seen_roots=set()
    for half,part in combined['parts'].items():
        part_root=(package/part['path']).resolve();part_manifest=part_root/'package_manifest.json'
        meta=json.loads(part_manifest.read_text())
        if part_root in seen_roots or meta['subset']!=half or not meta.get('complete'):
            raise ValueError('Duplicated, incomplete or mislabeled A/B package')
        seen_roots.add(part_root);evidence[str(part_manifest)]=p.sha(part_manifest)
    table=loader.load_modeling(package)
    for row in table[['patient_id','source','fold']].drop_duplicates().itertuples(index=False):
        c=canonical[row.patient_id]
        if c['source']!=row.source or c['original_fold']!=str(row.fold):raise ValueError('Real package lineage mismatch')
    review=base/'experiments/alternative-models/roi-preview-fixed-20261125-034609/review'
    roi_receipt=json.loads((review/'receipt.json').read_text())
    reference=json.loads((review/roi_receipt['reference_region_id']/'provenance.json').read_text())
    if roles.get(reference['patient_id'])!='inner_train':
        raise ValueError('ROI normalization reference belongs to validation/test')
    checkpoint=base/'gbm-roi-checkpoint-evaluation/checkpoint/model_v3.onnx'
    checked(checkpoint,roi_receipt['checkpoint_sha256'],evidence)
    upstream=json.loads((repo/'alternative_models/records/roi-checkpoint-evaluation/checkpoint.json').read_text())
    if roi_receipt['checkpoint_sha256']!=upstream['observed_sha256']:
        raise ValueError('ROI checkpoint differs from the audited checkpoint')
    for f in [review/'receipt.json',review/roi_receipt['reference_region_id']/'provenance.json',
              review/'provisional_training_reference.png',repo/'alternative_models/records/roi-checkpoint-evaluation/checkpoint.json']:
        evidence[str(f.resolve())]=p.sha(f)
    selected=join_roi(table,base/'experiments/alternative-models/direct-wsi-roi-v1',evidence)
    table['tumor_selected']=table.patch_id.isin(selected)
    from alternative_models.he_deadline.variant_qc import QCManager
    qc_manager=QCManager(base)
    evidence[str(qc_manager.reference_path.resolve())]=p.sha(qc_manager.reference_path)
    variants,counts,gen_people=variant_catalog(base/'GBM_MGMT/hismmdm-pilot',table,canonical,roles,evidence,qc_manager)
    real=table.loc[table.tumor_selected].copy()
    real['parent_patch_id']=real.patch_id;real['kind']='real';real['design']='real'
    real['label']=real.patient_id.map({k:c['label'] for k,c in canonical.items()})
    real['role']=real.patient_id.map(roles)
    used=table.loc[table.patch_id.isin(set(real.patch_id)|set(variants.parent_patch_id))].copy()
    used['split_role']=used.patient_id.map(roles)
    conflicts=used.groupby('pixel_sha256')['split_role'].nunique()
    if int((conflicts>1).sum()):
        raise ValueError('Identical original pixel hashes cross patient partitions; refusing leakage')
    available=real.groupby('patient_id').size().to_dict()
    people=[{**canonical[k], 'role':roles[k], 'tumor_selected_real_tiles':int(available.get(k,0)),
             'synthetic_variants':int(variants.patient_id.eq(k).sum())} for k in sorted(canonical)]
    p.write_csv(out/'patients.csv',people,list(people[0]))
    real.to_csv(out/'real_tiles.csv',index=False)
    variants.to_csv(out/'variants.csv',index=False)
    manifest=dict(protocol='he-mixed-cohort-cptac65-holdout-v1',seed=0,
        cptac_test_fraction_requested=.65,cptac_test_patients=54,cptac_development_patients=29,
        tcga_development_patients=151,split='TCGA canonical fold 0 + stratified 20% of CPTAC development for inner validation',
        final_test_cohort='CPTAC only; patient-disjoint from all training/selection',
        normalization_candidates=['macenko','team_slide_vahadane'],normalization_selection='inner patient log loss',
        training=dict(real_per_class_per_epoch=20000,all_accepted_variants_every_epoch=True,
            frozen_epochs_cap=3,finetune_epochs_cap=12,patience=4,min_delta=.0001,
            batch_size=128,workers=0,frozen_lr=.0001,head_lr=.00001,encoder_lr=.000001,
            precision='FP32',optimizer='Adam',fine_tuning='final backbone stage + classifier',
            deadline_epoch_budget_exception='15 epoch cap, replacing 200 only for this deadline experiment'),
        source_generation_patients=gen_people,variant_qc=counts,
        raw_generated_variants=sum(x['raw'] for x in counts),accepted_training_variants=len(variants),
        roi_checkpoint_sha256=roi_receipt['checkpoint_sha256'],
        roi_training_reference_patient=reference['patient_id'],
        upstream_roi_patient_overlap_verified=False,
        upstream_roi_paper_dataset='Anonymized in-house 56 patients / 103 WSIs; exact patient overlap not independently matchable',
        upstream_roi_paper='https://doi.org/10.3233/SHTI250279',
        real_tumor_selected_tiles=len(real),patients_without_tumor_tiles=[k for k in canonical if not available.get(k)],
        generation_inputs_restricted_to_inner_training=True,
        cross_partition_identical_original_pixels=0,
        limitations=['He-inspired controlled comparison, not an exact He et al. reproduction.',
          'Synthetic tiles inherit patient MGMT labels; pixel QC and parent tumor scores do not prove synthetic tumor content.',
          'Rejected/review variants are inventoried but excluded from training.',
          'CPTAC is a patient holdout within a cohort also used for training, not an entirely external cohort.',
          'Existing variants cover fold-0 training ancestors; this is one prespecified inner split, not five-fold CV.',
          'All real tiles are eligible for rotating draws; this bounded run does not promise to visit every real tile.',
          'The upstream ROI model reports private in-house training data; exact training-patient overlap is unverified.'],
        evidence=evidence,files={n:p.sha(out/n) for n in ['patients.csv','real_tiles.csv','variants.csv']})
    manifest['input_signature']=p.fingerprint(manifest)
    target=out/'manifest.json'
    if target.exists() and json.loads(target.read_text())!=manifest:raise ValueError('Existing manifest differs; refusing overwrite')
    p.atomic_json(target,manifest)
    print(json.dumps({k:v for k,v in manifest.items() if k not in ('evidence','files','source_generation_patients')},indent=2),flush=True)
    return manifest
