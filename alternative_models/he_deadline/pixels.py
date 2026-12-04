"""Original hash-checked pixels; training-only target; slide-local inference source statistics."""
import copy
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
from alternative_models.patch_level import protocol as p
from alternative_models.he_deadline import team_stain as stain


def group_key(row):
    return f'{row["source"]}:{row["part"]}:{row["slide_id"]}:{row["kind"]}:{row["design"]}'

class Pixels:
    def __init__(self,package):
        import loader
        self.reader=loader.TileReader(package)
    def read(self,row):
        if row['kind']=='real':return self.reader.read(row).copy()
        image=Path(row['path'])
        if p.sha(image)!=row['image_sha256']:raise ValueError('Synthetic pixels changed since manifest')
        with Image.open(image) as im:
            if im.mode!='RGB' or im.size!=(224,224):raise ValueError('Invalid classifier variant image')
            return np.array(im)
    def close(self):self.reader.close()


def source_groups(rows):
    groups={}
    for group,data in rows.assign(norm_group=rows.apply(group_key,axis=1)).groupby('norm_group',sort=True):
        if data.patient_id.nunique()!=1:raise ValueError('Stain group crosses patient identities')
        groups[group]=data.drop(columns='norm_group')
    return groups


def fit_target(rows, package, method, path, seed=0):
    """Fit target only from the supplied training-patient original images."""
    path=Path(path)
    eligible=rows.loc[rows.kind.eq('real')].sort_values('patch_id')
    allowed=set(eligible.patient_id)
    if not allowed:raise ValueError('No real training patients for normalization')
    if path.exists():
        old=json.loads(path.read_text())
        if old['method']!=method or set(old['training_patients'])!=allowed:
            raise ValueError('Normalizer training-patient set changed')
        return old
    people=sorted(allowed,key=lambda x:p.seed_for(seed,'stain-target-person',x))[:32]
    chosen=[eligible.loc[eligible.patient_id.eq(person)].iloc[
        p.seed_for(seed,person,'stain-target-tile')%int(eligible.patient_id.eq(person).sum())].to_dict()
        for person in people]
    reader=Pixels(package)
    try:image=np.concatenate([reader.read(row) for row in chosen],axis=0)
    finally:reader.close()
    if method=='macenko':
        from tiatoolbox.tools.stainnorm import MacenkoNormalizer
        norm=MacenkoNormalizer();norm.fit(image.copy())
        vectors,max_c=norm.stain_matrix_target,norm.maxC_target
    elif method=='team_slide_vahadane':vectors,max_c=stain.fit_stains(image,(seed,'target'))
    else:raise ValueError('Unknown normalization')
    state=dict(method=method,target=np.asarray(vectors).tolist(),target_max_c=np.asarray(max_c).tolist(),
        target_tiles=[r['patch_id'] for r in chosen],target_patients=people,
        training_patients=sorted(allowed),sources={},target_role='supplied training patients only')
    p.atomic_json(path,state)
    return state


def add_sources(state, rows, package, path, seed=0, progress=None):
    """Source stats are input-local; never change the learned training target.

    Validation/test slide source stats use only that slide's own images, without labels.
    Synthetic groups have their own source fits, never their real parent's fitted source.
    """
    if state['method']=='macenko':return state
    state=copy.deepcopy(state);reader=Pixels(package)
    try:
        groups=source_groups(rows)
        for index,(key,data) in enumerate(groups.items()):
            if progress:progress()
            if key in state['sources']:continue
            ordered=data.sort_values('patch_id')
            indices=np.random.default_rng(p.seed_for(seed,key,'stain-source')).permutation(len(ordered))[:16]
            chosen=ordered.iloc[indices]
            image=np.concatenate([reader.read(r) for r in chosen.to_dict('records')],axis=0)
            vectors,max_c=stain.fit_stains(image,(seed,key))
            state['sources'][key]=dict(vectors=np.asarray(vectors).tolist(),max_c=np.asarray(max_c).tolist(),
                patient=str(data.iloc[0].patient_id),patch_ids=chosen.patch_id.tolist())
            p.atomic_json(path,state)
            print(f'Vahadane source groups: {index+1}/{len(groups)}',flush=True)
    finally:reader.close()
    return state

class AugDataset(Dataset):
    def __init__(self,rows,package,normalization,labels,seed,epoch,training,log):
        self.rows=rows.reset_index(drop=True)
        self.pixels=Pixels(package);self.state=normalization
        self.labels,self.seed,self.epoch,self.training,self.log=labels,seed,epoch,training,log
        self.made={}
    def __len__(self):return len(self.rows)
    def __getitem__(self,index):
        import loader
        from training.data import augment,to_tensor
        row=self.rows.iloc[int(index)].to_dict();rgb=self.pixels.read(row)
        key='macenko' if self.state['method']=='macenko' else group_key(row)
        if key not in self.made:
            if key=='macenko':
                from tiatoolbox.tools.stainnorm import MacenkoNormalizer
                norm=MacenkoNormalizer()
                norm.stain_matrix_target=np.asarray(self.state['target'])
                norm.maxC_target=np.asarray(self.state['target_max_c'])
            else:
                s=self.state['sources'][key]
                norm=stain.SlideTransform(s['vectors'],s['max_c'],self.state['target'],self.state['target_max_c'])
            self.made[key]=norm
        rgb=loader.normalize_tile(self.made[key],rgb,row['patch_id'],self.log)
        if self.training:
            rng=np.random.default_rng(p.seed_for(self.seed,self.epoch,row['patch_id']))
            rgb=augment(rgb,rng,None,None)
        return to_tensor(rgb),float(self.labels[row['patient_id']]),row['patient_id'],row['patch_id']
    def close(self):self.pixels.close()
    def __del__(self):
        if hasattr(self,'pixels'):self.pixels.close()
