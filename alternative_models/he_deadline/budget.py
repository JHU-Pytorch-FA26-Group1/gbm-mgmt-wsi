"""Stable patient quotas, complete synthetic exposure and an absolute deadline."""
from datetime import datetime, timezone
import time
import numpy as np
from alternative_models.patch_level.protocol import seed_for

DEADLINE = '2026-12-08T17:00:00+00:00'  # Tuesday noon America/New_York

def deadline_check(config, now=None):
    end=config.get('deadline_utc')
    if end and (time.time() if now is None else now) >= datetime.fromisoformat(end).timestamp():
        raise TimeoutError('Absolute deadline reached; saved checkpoints remain resumable; no complete result declared')

def epoch_rows(rows, labels, config, phase, epoch):
    if not config.get('real_per_class'):
        return rows
    import pandas as pd
    synthetic=rows.loc[rows['kind'].eq('synthetic')].sort_values('patch_id')
    real=rows.loc[rows['kind'].eq('real')]
    pieces=[synthetic]
    for y in (0,1):
        group=real.loc[real['patient_id'].map(labels).eq(y)]
        patients=sorted(group['patient_id'].unique())
        quota=config['real_per_class']
        if not patients or quota<len(patients):
            raise ValueError('Real-patch budget must include every eligible patient in each class')
        order=np.random.default_rng(seed_for(config['seed'],phase,epoch,y,'quotas')).permutation(len(patients))
        extras={patients[int(i)] for i in order[:quota%len(patients)]}
        for person in patients:
            pool=group.loc[group['patient_id'].eq(person)].sort_values('patch_id')
            n=quota//len(patients)+int(person in extras)
            # Complete deterministic rotations visit every real tile before reusing it for this patient.
            order=np.random.default_rng(seed_for(config['seed'],phase,person,'tile-cycle')).permutation(len(pool))
            offset=(epoch-1)*(quota//len(patients))
            for previous in range(1,epoch):
                prior=np.random.default_rng(seed_for(config['seed'],phase,previous,y,'quotas')).permutation(len(patients))
                offset+=int(person in {patients[int(i)] for i in prior[:quota%len(patients)]})
            idx=order[np.arange(offset,offset+n)%len(pool)]
            pieces.append(pool.iloc[idx])
    result=pd.concat(pieces,ignore_index=True)
    if len(synthetic)!=int(result['kind'].eq('synthetic').sum()):
        raise ValueError('A declared synthetic variant was lost')
    return result

def forecast_seconds(train_tiles, dev_tiles, test_tiles, rates, source_fit_seconds=0):
    """Both normalizers (15 epochs each), one refit (15); twofold measured-time margin."""
    train=min(rates['frozen_tiles_per_second'],rates['finetune_tiles_per_second'])
    evaluation=rates['evaluation_tiles_per_second']
    if min(train,evaluation)<=0 or not np.isfinite([train,evaluation]).all():
        raise ValueError('Finite positive measured GPU rates required')
    work=45*train_tiles/train+(30*dev_tiles+test_tiles)/evaluation+source_fit_seconds
    return work*2+3600
