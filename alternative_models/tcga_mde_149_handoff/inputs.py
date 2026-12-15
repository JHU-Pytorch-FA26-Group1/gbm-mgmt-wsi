"""Prepare receipt-checked original TCGA arrays; never encode or train."""
import argparse
import hashlib
import io
import json
import os
import zipfile
from pathlib import Path

BASE = Path('/workspace/persist/crivas4-microscopy')
HERE = Path(__file__).resolve().parent
OUT_REL = 'experiments/alternative-models/tcga-mde-149-v1'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def put(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.temporary')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    os.replace(tmp, path)


def make_archive(folder, output):
    """Our existing MMD loader's receipt format, without including old results."""
    files = [folder / f'fold-{i}-patients.npz' for i in range(5)] + [folder / 'coverage.json']
    records = [dict(archive_path='inputs/' + p.name, bytes=p.stat().st_size,
                    sha256=sha(p), source=str(p.resolve())) for p in files]
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_name(output.name + '.temporary')
    with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED) as z:
        for p in files:
            z.write(p, 'inputs/' + p.name)
        z.writestr('export_receipt.json', json.dumps(dict(files=records)))
    os.replace(tmp, output)


def prepare(base):
    import mmd_core as core
    import numpy as np
    out = base / OUT_REL / 'inputs'
    out.mkdir(parents=True, exist_ok=True)
    references = json.loads((HERE / 'original_inputs.json').read_text())
    candidates = [base / 'experiments/alternative-models/paired-fivefold-analysis.vF64647i']
    candidates += sorted((base / 'experiments/alternative-models').glob('paired-fivefold-analysis.*'))
    source = next((p for p in candidates if all((p / Path(k).name).is_file()
                  and sha(p / Path(k).name) == r['sha256']
                  for k, r in references.items())), None)
    if source is None:
        # The earlier delivery contains the same arrays with their original hashes.
        archives = [base / 'mgmt-robustness-20261214/mgmt-sd-table-inputs.zip',
                    base / 'mgmt-sd-table-inputs.zip']
        archive = next((p for p in archives if p.is_file()), None)
        if archive is None:
            raise ValueError('Original receipt-matched TCGA arrays not found. Run RUN.sh inventory and share its output.')
        source = out / 'convnext-original-arrays'
        source.mkdir(exist_ok=True)
        with zipfile.ZipFile(archive) as z:
            for name, rec in references.items():
                raw = z.read(name)
                if hashlib.sha256(raw).hexdigest() != rec['sha256']:
                    raise ValueError('Original input hash mismatch: ' + name)
                dest = source / Path(name).name
                if not dest.exists():
                    dest.write_bytes(raw)
                elif sha(dest) != rec['sha256']:
                    raise ValueError('Existing prepared input differs: ' + str(dest))
    conv = out / 'convnext_v2_t.zip'
    # Avoid rewriting an established archive on resume (ZIP timestamps affect hashes).
    if not conv.exists():
        make_archive(source, conv)
    data, audit = core.load_data(conv)
    with zipfile.ZipFile(conv) as z:
        for name, rec in references.items():
            if hashlib.sha256(z.read(name)).hexdigest() != rec['sha256']:
                raise ValueError('Prepared ConvNeXt source differs: ' + name)
    swin = out / 'swin_v2_t.zip'
    ready = False
    if swin.exists():
        # A hash receipt alone cannot certify how a user-supplied array was produced.
        provenance = out / 'swin_provenance.json'
        if not provenance.is_file():
            raise ValueError('Swin archive lacks the paired extraction provenance receipt')
        p = json.loads(provenance.read_text())
        if p.get('protocol') != 'matched-tcga-swin-means-v1' or p.get('archive_sha256') != sha(swin):
            raise ValueError('Swin archive/provenance mismatch')
        other, _ = core.load_data(swin)
        for f, (a, b) in enumerate(zip(data, other)):
            for key in ('patient_id', 'label', 'held_out', 'qc_tiles', 'tumor_tiles'):
                if not np.array_equal(a[key], b[key]):
                    raise ValueError(f'Encoder pairing differs at fold {f}: {key}')
        if p.get('convnext_inputs_sha256') != sha(conv):
            raise ValueError('Swin and ConvNeXt scientific inputs differ')
        ready = True
    state = dict(patients=149, class_counts=audit['class_counts_unmethylated_methylated'],
                 convnext_ready=True, swin_ready=ready, source=str(source),
                 input_archives=dict(convnext_v2_t=str(conv), swin_v2_t=str(swin)),
                 training=False, encoding=False, new_tile_caches=False)
    put(out / 'status.json', state)
    print(json.dumps(state, indent=2), flush=True)
    return state


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('--base', type=Path, default=BASE)
    prepare(a.parse_args().base)
