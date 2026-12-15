"""Metadata-only inventory for a TCGA class-comparison study; standard library only.

No analysis, training, encoding, hash scans of large arrays, or source writes.
Prints JSON candidates. Candidate metadata is not a completed provenance audit.
Run unchanged in the RunAI project with python3 inventory_tcga_encoders.py.
"""
import argparse,ast,json,os,struct,zipfile
from pathlib import Path
BASE=Path('/workspace/persist/crivas4-microscopy')
SKIP={'.git','.cache','__pycache__','site-packages','node_modules','tiles','images','generated','checkouts','hismmdm-pilot','alternative-models-training-env','.venv','venv','hismmdm-env','hismmdm-model-env'}
METADATA={'cache.json','record.json','progress.json','metadata.json','embedding_metadata.json','embeddings_manifest.json'}
FEATURES={'qc_source','tumor_roi','embeddings','features','X','patient_features','patient_embeddings'}
IDS={'patient_id','patient_ids','ids'}

def npy_header(stream):
    if stream.read(6)!=b'\x93NUMPY':raise ValueError('Not an NPY header')
    version=stream.read(2)
    if len(version)!=2:raise ValueError('Truncated NPY version')
    size=2 if version[0]==1 else 4 if version[0] in (2,3) else 0
    if not size:raise ValueError('Unknown NPY version')
    raw=stream.read(size)
    if len(raw)!=size:raise ValueError('Truncated NPY header length')
    length=struct.unpack('<H' if size==2 else '<I',raw)[0]
    if length>65536:raise ValueError('Unexpectedly large NPY header')
    text=stream.read(length).decode('utf-8' if version[0]==3 else 'latin1')
    d=ast.literal_eval(text)
    return dict(shape=list(d['shape']),dtype=str(d['descr']),fortran_order=bool(d['fortran_order']))

def encoder_name(record):
    # Never infer encoder from source_sha256: every cache can list both source files.
    candidates=[record.get('backbone'),record.get('model'),record.get('encoder'),record.get('model_id')]
    for value in candidates:
        if isinstance(value,dict):value=value.get('model') or value.get('name') or value.get('backbone')
        if not isinstance(value,str):continue
        lower=value.lower()
        if 'swin' in lower or 'convnext' in lower:return value
    return None

def metadata(path):
    if path.stat().st_size>4*1024*1024:return None
    d=json.loads(path.read_text());name=encoder_name(d)
    if not name:return None
    patients=d.get('patients',{});settings=d.get('settings',{})
    if not isinstance(settings,dict):settings={}
    normal=d.get('normalization',{})
    if not isinstance(normal,dict):normal={}
    tcga=sorted(p for p in patients if isinstance(p,str) and p.startswith('TCGA-')) if isinstance(patients,dict) else []
    count=sum(int(patients[p].get('tiles',0)) for p in tcga if isinstance(patients[p],dict))
    return dict(path=str(path),encoder=name,protocol=d.get('protocol'),complete=d.get('complete'),
        completion_record_present=path.name=='record.json' and bool(d.get('embeddings_sha256')),
        recorded_TCGA_patients=len(tcga),recorded_TCGA_tiles=count,
        tile_count=d.get('tiles',settings.get('tiles')),completed_tiles=d.get('done'),width=d.get('width'),
        fold=normal.get('fold'),normalization_reference=normal.get('reference_patient'),
        preprocessing=d.get('preprocessing'),stain=d.get('stain',settings.get('stain')),
        input_config=d.get('data_config'),initial_model_sha256=d.get('initial_model_sha256'),
        embeddings_npy_present=(path.parent/'embeddings.npy').is_file(),tiles_csv_present=(path.parent/'tiles.csv').is_file())

def inventory(base):
    records=[];arrays=[];errors=[]
    for folder,dirs,files in os.walk(base,followlinks=False):
        dirs[:]=sorted(n for n in dirs if n not in SKIP and not n.endswith('-env') and not n.lower().startswith('cptac-'))
        for name in sorted(files):
            path=Path(folder)/name
            try:
                if name in METADATA:
                    item=metadata(path)
                    if item:records.append(item)
                elif name.endswith('.npz') and not name.startswith('patient-'):
                    with zipfile.ZipFile(path) as z:
                        keys={n[:-4] for n in z.namelist() if n.endswith('.npy')}
                        if not keys&IDS or not keys&FEATURES:continue
                        heads={}
                        for key in sorted((keys&IDS)|(keys&FEATURES)|({'held_out','label'}&keys)):
                            with z.open(key+'.npy') as stream:heads[key]=npy_header(stream)
                    arrays.append(dict(path=str(path),kind='patient_array_candidate',headers=heads,encoder_not_inferred_from_array_values=True))
                elif name in ('embeddings.npy','patient_embeddings.npy','patient_features.npy'):
                    with path.open('rb') as stream:head=npy_header(stream)
                    arrays.append(dict(path=str(path),kind='npy_candidate',header=head,bytes=path.stat().st_size))
            except (OSError,ValueError,KeyError,TypeError,zipfile.BadZipFile,SyntaxError) as e:errors.append(dict(path=str(path),error=str(e)))
    return dict(base=str(base),scope='TCGA metadata inventory only; no data-source comparison or class analysis executed',
        metadata=records,array_candidates=arrays,errors=errors,
        notes=['No tile images or array payloads were loaded; NPZ/NPY headers only.',
               'Candidates still require identity, label, fold, weights, normalization and tile-coverage verification.',
               'Different stain methods or sampled tile counts cannot silently substitute for matched full-coverage representations.',
               'Both frozen pretrained and trained checkpoints may appear; this inventory does not certify either as the intended representation.'])

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base',type=Path,default=BASE);a=p.parse_args()
    if not a.base.is_dir():p.error('Project base is unavailable: '+str(a.base))
    print(json.dumps(inventory(a.base.resolve()),indent=2))
if __name__=='__main__':main()
