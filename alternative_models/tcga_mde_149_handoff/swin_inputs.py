"""Matched Swin patient means: reuse compatible caches, or explicitly stream images.

No training and no per-tile feature cache. GPU tasks require an idle workspace;
this program never pauses, stops or signals a trainer. It is NOT run on import.
"""
import os
for _k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[_k] = '1'
import argparse
from contextlib import nullcontext
import fcntl
import hashlib
import importlib
import json
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import mmd_core as core
from inputs import BASE, HERE, OUT_REL, prepare, put, sha, make_archive
from recover_source import recover


def activate_source(source):
    """Unload only the recorded application namespaces before switching folds.

    Changing sys.path alone is insufficient: Python would reuse the previous
    fold's engine/loader from sys.modules. Torch and third-party libraries stay
    loaded. This affects only this new process, never the suspended trainer.
    """
    source = Path(source).resolve()
    for name in list(sys.modules):
        if (name in ('loader','common','alternative_models','training')
                or name.startswith(('alternative_models.','training.'))):
            del sys.modules[name]
    sys.path[:] = [p for p in sys.path if 'tcga-cache-source-' not in str(p)]
    sys.path[:0] = [str(source),str(source/'data_prep')]
    importlib.invalidate_caches()


def save(path, **arrays):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_name(path.name+'.temporary')
    with tmp.open('wb') as f:
        np.savez_compressed(f,**arrays)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp,path)


def context(base):
    state = prepare(base)
    data, _ = core.load_data(state['input_archives']['convnext_v2_t'])
    root = base/'experiments/alternative-models'
    cache_root = root/'convnext-paired-fivefold-v1'
    canonical_repo = root/'checkouts/paired-cv-c574a18fd9e64e196f525c87c9cbed8f744e6b04'
    metas, plans, plan_headers = [], [], []
    for f, d in enumerate(data):
        cp = cache_root/f'fold-{f}/qc_source/cache/cache.json'
        m = json.loads(cp.read_text())
        pp = Path(m['plan'])
        if not m.get('complete') or m.get('backbone')!='convnext_v2_t' or sha(pp)!=m['plan_sha256']:
            raise ValueError(f'Original frozen source cache/plan incomplete or changed, fold {f}')
        p = json.loads(pp.read_text())
        ids = set(d['patient_id']); held = set(d['patient_id'][d['held_out']])
        if set(p['validation'])!=held or set(p['pools']['real'])!=(ids-held):
            raise ValueError(f'Canonical patient roles differ, fold {f}')
        if m['normalization']['reference_patient'] not in ids-held:
            raise ValueError('Stain reference outside original training fold')
        if int(m['normalization']['fold'])!=f or set(m['patients'])!=ids:
            raise ValueError('Original fold/coverage differs')
        for i, patient in enumerate(d['patient_id']):
            rr = p['validation'].get(str(patient),p['pools']['real'].get(str(patient)))
            if len(rr)!=int(d['qc_tiles'][i]) or any(r['kind']!='real' for r in rr):
                raise ValueError('Original source rows/coverage differ')
        metas.append(m); plans.append(pp)
        plan_headers.append({k:p[k] for k in ('package','modeling_sha256','labels_sha256','folds_sha256')})
        # Full-coverage plans contain millions of row records. Never retain
        # all five parsed plans together in a student workspace.
        del rr, p
    sources, receipts = [], []
    for f, m in enumerate(metas):
        source, receipt = recover(canonical_repo,cache_root/f'fold-{f}/qc_source/cache/cache.json',root/'checkouts')
        for name, expected in m['source_sha256'].items():
            if sha(source/name)!=expected:
                raise ValueError(f'Exact recovered source differs in fold {f}: '+name)
        sources.append(source);receipts.append(receipt)
        print(f"Fold {f}: exact recorded source recovered and verified ({receipt['files_verified']} files)",flush=True)
    # ROI evidence is the same recorded analysis evidence. Fold-specific pixel
    # and model execution is activated separately in stream(), below.
    activate_source(sources[0])
    import loader
    from alternative_models.roi_pool import select_roi
    package = Path(plan_headers[0]['package'])
    for f, p in enumerate(plan_headers):
        if Path(p['package'])!=package or sha(package/'modeling_patches.csv')!=p['modeling_sha256']:
            raise ValueError('Original modeling table changed or fold packages differ')
        if sha(sources[f]/'manifests/patient_labels.csv')!=p['labels_sha256']:
            raise ValueError('Original canonical labels changed')
        if sha(sources[f]/'manifests/patient_folds.csv')!=p['folds_sha256']:
            raise ValueError('Original canonical folds changed')
    table = loader.load_modeling(package)
    selections, evidence = {}, {}
    original_dir = base/'experiments/alternative-models/paired-fivefold-analysis.vF64647i'
    for tag in ('direct-wsi-roi-v1','direct-wsi-roi-fold3-v1'):
        old = json.loads((original_dir/(tag+'.sha256.json')).read_text())
        for name, expected in old.items():
            if sha(name)!=expected:
                raise ValueError('Original ROI evidence changed: '+name)
        selected, ev, counts = select_roi(table,root/tag)
        if ev!=old:
            raise ValueError('ROI evidence set differs from original information analysis')
        selections[tag] = (selected,counts)
        evidence[tag] = hashlib.sha256(json.dumps(ev,sort_keys=True).encode()).hexdigest()
    del table
    for f,d in enumerate(data):
        tag = 'direct-wsi-roi-fold3-v1' if f==3 else 'direct-wsi-roi-v1'
        expected_ref = 'TCGA-06-0133' if f==3 else 'TCGA-02-0024'
        held = set(d['patient_id'][d['held_out']])
        if expected_ref in held:
            raise ValueError('ROI preprocessing reference leaks into held-out fold')
        for i,patient in enumerate(d['patient_id']):
            if selections[tag][1][str(patient)]!=int(d['tumor_tiles'][i]):
                raise ValueError('ROI tile counts differ from original analysis')
    return state,data,metas,plans,sources,receipts,selections,evidence


def finish(base, state, provenance):
    folder = base/OUT_REL/'inputs/swin-arrays'
    put(folder/'coverage.json',provenance['folds'])
    dest = base/OUT_REL/'inputs/swin_v2_t.zip'
    staged = dest.with_name('.'+dest.name+'.pending')
    make_archive(folder,staged)
    put(dest.parent/'swin_provenance.json',dict(protocol='matched-tcga-swin-means-v1',
        convnext_inputs_sha256=sha(state['input_archives']['convnext_v2_t']),
        archive_sha256=sha(staged),script_sha256=sha(__file__),**provenance))
    # Publish the final archive only after its provenance is durable. A crash
    # before this rename leaves no apparently-ready but unaudited Swin input.
    os.replace(staged,dest)
    print('Matched Swin archive:',dest,flush=True)
    prepare(base)


def cache_candidates(base):
    from inventory import inventory
    result = inventory(base)
    return [Path(r['path']) for r in result['metadata'] if r['encoder']=='swin_v2_t'
            and r['protocol']=='alternative-feature-cache-v1' and r['complete']]


def reuse(base, ctx):
    state,data,metas,plans,source,receipt,selections,evidence = ctx
    paths = cache_candidates(base)
    chosen = []
    for f, cm in enumerate(metas):
        matches = []
        for path in paths:
            sm = json.loads(path.read_text())
            if (sm.get('normalization')==cm['normalization'] and sm.get('preprocessing')==cm['preprocessing']
                    and sm.get('plan_sha256')==cm['plan_sha256'] and set(sm['patients'])==set(cm['patients'])
                    and sm.get('source_sha256')==cm['source_sha256']):
                matches.append((path,sm))
        if not matches:
            print(f'NO_MATCHED_SWIN_CACHE: fold {f}. No images encoded. Use swin-benchmark only if new encoding is acceptable.',flush=True)
            return False
        signatures = {m['initial_model_sha256'] for _,m in matches}
        if len(signatures)!=1:
            raise ValueError('Multiple Swin initial-weight identities; review required')
        chosen.append(matches[0])
    output = base/OUT_REL/'inputs/swin-arrays'
    output.mkdir(parents=True,exist_ok=True)
    folds = []
    for f, ((path,m),d,plan_path) in enumerate(zip(chosen,data,plans)):
        plan = json.loads(plan_path.read_text())
        if sha(path.parent/'initial_model.pt')!=m['initial_model_sha256']:
            raise ValueError('Swin initial weights changed')
        tag = 'direct-wsi-roi-fold3-v1' if f==3 else 'direct-wsi-roi-v1'
        selected = selections[tag][0]
        all_means, tumor_means = [], []
        for patient in d['patient_id']:
            r = m['patients'][str(patient)]; fp = path.parent/r['file']
            if sha(fp)!=r['sha256']:
                raise ValueError('Swin feature-file checksum mismatch')
            rr = plan['validation'].get(str(patient),plan['pools']['real'].get(str(patient)))
            expected = sorted(str(x['tile_id']) for x in rr)
            with np.load(fp,allow_pickle=False) as z:
                ids, x = z['tile_ids'], z['embeddings']
                if ids.tolist()!=expected or x.shape!=(len(expected),768) or not np.isfinite(x).all():
                    raise ValueError('Swin cache tile identities, dimensions or features differ')
                mask = np.array([str(t) in selected for t in ids])
                all_means.append(x.mean(axis=0,dtype=np.float64))
                tumor_means.append(x[mask].mean(axis=0,dtype=np.float64))
            print(f'Swin cache pooling fold {f}: {patient}',flush=True)
        save(output/f'fold-{f}-patients.npz',**{k:d[k] for k in ('patient_id','label','held_out','qc_tiles','tumor_tiles')},
             qc_source=np.array(all_means),tumor_roi=np.array(tumor_means))
        folds.append(dict(fold=f,cache_metadata_sha256=sha(path),initial_model_sha256=m['initial_model_sha256'],
            normalization=m['normalization'],patients=149,source_tiles=int(d['qc_tiles'].sum()),tumor_tiles=int(d['tumor_tiles'].sum())))
        del plan, rr
    finish(base,state,dict(method='reuse exact compatible frozen Swin tile features',folds=folds,
        roi_evidence=evidence,source_recovery=receipt,neural_training=False,new_tile_cache=False))
    return True


def idle_gpu():
    # An exemption requires an identity-checked, stopped process explicitly
    # owned by this handoff receipt; merely setting an environment flag cannot
    # exempt active GPU processes.
    exempt = {}
    handoff = os.environ.get('TCGA_MDE_HANDOFF_RECEIPT')
    if handoff:
        from gpu_handoff import authorized_pauses
        exempt = authorized_pauses(Path(handoff))
    p = subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],
        capture_output=True,text=True,check=True)
    live = [s.strip() for s in p.stdout.splitlines() if s.strip().isdigit()
        and int(s.strip())!=os.getpid() and (Path('/proc')/s.strip()/'cmdline').exists()]
    live = [p for p in live if int(p) not in exempt]
    if live:
        raise ValueError('Workspace GPU already has compute PIDs '+', '.join(live)+'. No process was paused or stopped.')


def stream(base, ctx, benchmark=False):
    idle_gpu()
    import torch
    if not torch.cuda.is_available():
        raise ValueError('CUDA unavailable; no CPU image-encoding fallback')
    state,data,metas,plans,sources,receipts,selections,evidence = ctx
    output = base/OUT_REL/'inputs/swin-arrays'; output.mkdir(parents=True,exist_ok=True)
    root = base/OUT_REL/'swin-stream'; root.mkdir(exist_ok=True)
    folds = []
    for f,(d,m,plan_path) in enumerate(zip(data,metas,plans)):
        activate_source(sources[f])
        from alternative_models.engine import build,Pixels,normalizer_from,encode_rows,runtime
        import alternative_models.engine as active_engine
        if Path(active_engine.__file__).resolve()!=sources[f]/'alternative_models/engine.py':
            raise ValueError('Python loaded an engine outside the exact recorded fold snapshot')
        receipt = receipts[f]
        plan = json.loads(plan_path.read_text())
        folder = root/f'fold-{f}'; folder.mkdir(exist_ok=True)
        cache = base/f'experiments/alternative-models/convnext-paired-fivefold-v1/fold-{f}/qc_source/cache'
        if sha(cache/'initial_model.pt')!=m['initial_model_sha256']:
            raise ValueError('Original ConvNeXt initial checkpoint changed')
        pixels = Pixels({'package':plan['package']},normalizer_from(m['normalization']),folder)
        try:
            # Verify native ConvNeXt execution against existing cached features
            # before encoding this fold's Swin images. No tolerance relaxation.
            conv,_ = build('convnext_v2_t',m['seed'],pretrained=False)
            conv.load_state_dict(torch.load(cache/'initial_model.pt',map_location='cpu',weights_only=True))
            conv.to('cuda:0').eval().requires_grad_(False)
            reports = []
            for patient in sorted(m['patients'],key=lambda p:(m['patients'][p]['tiles'],p))[:2]:
                rec = m['patients'][patient]; fp = cache/rec['file']
                if sha(fp)!=rec['sha256']:
                    raise ValueError('Original ConvNeXt probe-file checksum mismatch')
                rr = sorted(plan['validation'].get(patient,plan['pools']['real'].get(patient)),key=lambda r:r['tile_id'])
                with np.load(fp,allow_pickle=False) as z:
                    n = min(64,len(rr)); ids = z['tile_ids'][:n]; expected = z['embeddings'][:n]
                if ids.tolist()!=[r['tile_id'] for r in rr[:n]]:
                    raise ValueError('Original probe tile ordering differs')
                actual = encode_rows(conv,rr[:n],pixels,'cuda:0',32).numpy()
                np.testing.assert_allclose(actual,expected,rtol=1e-4,atol=2e-5)
                reports.append(dict(patient=patient,tiles=n,max_abs=float(np.max(np.abs(actual-expected))),passed=True))
            del conv
            torch.cuda.empty_cache()
            model, settings = build('swin_v2_t',m['seed'],pretrained=True)
            weights = folder/'initial_swin.pt'
            if not weights.exists():
                torch.save(model.state_dict(),weights)
            else:
                saved = torch.load(weights,map_location='cpu',weights_only=True)
                current = model.state_dict()
                if set(saved)!=set(current) or not all(torch.equal(saved[k],current[k]) for k in saved):
                    raise ValueError('Fresh pretrained Swin initialization differs from saved original state')
            model.to('cuda:0').eval().requires_grad_(False)
            identity = dict(fold=f,source_cache_metadata_sha256=sha(cache/'cache.json'),
                source_recovery=receipt,normalization=m['normalization'],settings=settings,
                initial_model_sha256=sha(weights),script_sha256=sha(__file__),runtime=runtime(torch),
                roi_evidence=evidence,convnext_inputs_sha256=sha(state['input_archives']['convnext_v2_t']),
                chunk=32,native_convnext_probe=reports,training=False,tile_cache=False)
            ip = folder/'protocol.json'
            if ip.exists() and json.loads(ip.read_text())!=identity:
                raise ValueError('Streaming source/software/model/probe identity changed; refusing stale partial sums')
            if not ip.exists():
                put(ip,identity)
            if benchmark:
                # Spread the sample across eight patients rather than one slide.
                probe = []
                for patient in d['patient_id'][:8]:
                    rr = plan['validation'].get(str(patient),plan['pools']['real'].get(str(patient)))
                    probe += sorted(rr,key=lambda r:r['tile_id'])[:32]
                encode_rows(model,probe[:32],pixels,'cuda:0',32)
                t = time.monotonic()
                encode_rows(model,probe,pixels,'cuda:0',32)
                elapsed = time.monotonic()-t
                total = sum(int(x['qc_tiles'].sum()) for x in data)
                rec = dict(tiles=len(probe),seconds=elapsed,tiles_per_second=len(probe)/elapsed,
                    five_fold_total_tiles=total,projected_encoding_hours=total*elapsed/len(probe)/3600,
                    planning_hours_with_2x_allowance=2*total*elapsed/len(probe)/3600,
                    note='Measured Swin read/normalization/forward; excludes future contention and repeated startup audits. No statistical analysis or full encoding executed.')
                put(root/'benchmark.json',rec); print(json.dumps(rec,indent=2),flush=True)
                return
            tag = 'direct-wsi-roi-fold3-v1' if f==3 else 'direct-wsi-roi-v1'
            selected = selections[tag][0]
            means, tumor_means = [], []
            for i, patient in enumerate(d['patient_id']):
                rr = sorted(plan['validation'].get(str(patient),plan['pools']['real'].get(str(patient))),key=lambda r:r['tile_id'])
                cp = folder/f'patient-{i:03d}.npz'
                total = np.zeros(768); tumor = np.zeros(768); cursor = 0; n_tumor = 0
                if cp.exists():
                    with np.load(cp,allow_pickle=False) as z:
                        if str(z['patient_id'])!=patient or str(z['identity'])!=sha(ip):
                            raise ValueError('Patient partial-sum identity mismatch')
                        cursor=int(z['cursor']);total=z['sum'].copy();tumor=z['tumor_sum'].copy();n_tumor=int(z['tumor_count'])
                    expected_tumor=sum(str(r['tile_id']) in selected for r in rr[:cursor])
                    if not 0<=cursor<=len(rr) or n_tumor!=expected_tumor or not np.isfinite(total).all() or not np.isfinite(tumor).all():
                        raise ValueError('Invalid streaming cursor or partial sums')
                for start in range(cursor,len(rr),32):
                    batch=rr[start:start+32]
                    x=encode_rows(model,batch,pixels,'cuda:0',32).numpy()
                    keep=np.array([str(r['tile_id']) in selected for r in batch])
                    total+=x.sum(axis=0,dtype=np.float64)
                    tumor+=x[keep].sum(axis=0,dtype=np.float64)
                    n_tumor+=int(keep.sum()); cursor=start+len(batch)
                    if cursor%640==0 or cursor==len(rr):
                        save(cp,patient_id=np.array(patient),identity=np.array(sha(ip)),cursor=cursor,
                             sum=total,tumor_sum=tumor,tumor_count=n_tumor)
                if n_tumor!=int(d['tumor_tiles'][i]) or len(rr)!=int(d['qc_tiles'][i]):
                    raise ValueError('Final Swin tile coverage differs from original ConvNeXt')
                means.append(total/len(rr));tumor_means.append(tumor/n_tumor)
                print(f'Swin fold {f}: patient {i+1}/149 {patient}, {len(rr)} source tiles',flush=True)
            save(output/f'fold-{f}-patients.npz',**{k:d[k] for k in ('patient_id','label','held_out','qc_tiles','tumor_tiles')},
                qc_source=np.array(means),tumor_roi=np.array(tumor_means))
            folds.append(dict(fold=f,protocol_sha256=sha(ip),normalization=m['normalization'],
                patients=149,source_tiles=int(d['qc_tiles'].sum()),tumor_tiles=int(d['tumor_tiles'].sum()),
                initial_model_sha256=sha(weights)))
            del model
            torch.cuda.empty_cache()
        finally:
            pixels.close()
            del plan
    finish(base,state,dict(method='native frozen Swin FP32 encoding, same tile IDs and fold-local Macenko targets',
        folds=folds,roi_evidence=evidence,source_recovery=receipts,neural_training=False,new_tile_cache=False))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('task',choices=['check','reuse','benchmark','encode'])
    ap.add_argument('--base',type=Path,default=BASE)
    a=ap.parse_args()
    root=a.base/OUT_REL;root.mkdir(parents=True,exist_ok=True)
    with (root/'inputs.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        # Only commands that can publish new feature inputs need the analysis
        # write lock. Check/benchmark do not replace scientific input archives.
        guard=(root/'analysis.lock').open('a') if a.task in ('reuse','encode') else nullcontext(None)
        with guard as analysis_lock:
            if analysis_lock is not None:
                fcntl.flock(analysis_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if a.task=='reuse' and not cache_candidates(a.base):
                print('NO_MATCHED_SWIN_CACHE: no complete original-engine Swin cache found. '
                      'No source reconstruction, image encoding or simulation started. '
                      'Share inventory output before choosing new GPU encoding.',flush=True)
                return
            ctx=context(a.base)
            if a.task=='check':
                print(json.dumps(dict(complete=True,source_checks_bypassed=False,
                    fold_sources=[str(p) for p in ctx[4]],source_receipts=ctx[5],
                    gpu_work_started=False,trainer_signalled=False),indent=2),flush=True)
                return
            if ctx[0]['swin_ready']:
                print('Verified Swin inputs already ready; no feature work needed.',flush=True)
                return
            if a.task=='reuse':
                reuse(a.base,ctx)
            else:
                stream(a.base,ctx,benchmark=a.task=='benchmark')


if __name__=='__main__':
    main()
