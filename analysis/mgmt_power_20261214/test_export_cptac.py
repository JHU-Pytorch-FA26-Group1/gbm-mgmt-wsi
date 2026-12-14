"""Exporter integration checks on synthetic local files; no real CPTAC data used."""
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile
import numpy as np
import export_cptac_for_power as export


class ExportChecks(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.base=Path(self.tmp.name)
        manifests=self.base/'experiments/alternative-models/checkouts'/export.PIN/'manifests'
        manifests.mkdir(parents=True)
        with (manifests/'patient_labels.csv').open('w',newline='') as f:
            writer=csv.writer(f);writer.writerow(['patient_id','source','mgmt_status'])
            writer.writerows([['CPTAC-1','CPTAC','Unmethylated'],['CPTAC-2','CPTAC','Methylated']])
        analysis=self.base/'experiments/alternative-models/paired-fivefold-analysis.vF64647i'
        analysis.mkdir(parents=True);coverage=[];ids=np.array([f'TCGA-fixture-{i}' for i in range(149)])
        for fold in range(5):
            np.savez(analysis/f'fold-{fold}-patients.npz',patient_id=ids,label=np.arange(149)%2,
                     held_out=np.arange(149)%5==fold,qc_source=np.ones((149,768)),tumor_roi=np.ones((149,768)))
            reference=next(p for i,p in enumerate(ids) if i%5!=fold)
            cache=self.base/f'experiments/alternative-models/convnext-paired-fivefold-v1/fold-{fold}/qc_source/cache'
            cache.mkdir(parents=True)
            np.savez(cache/'probe.npz',embeddings=np.ones((2,768)),tile_ids=np.array(['a','b']))
            record={'file':'probe.npz','sha256':export.digest(cache/'probe.npz'),'tiles':2}
            meta={'protocol':'alternative-feature-cache-v1','complete':True,'backbone':'convnext_v2_t',
                  'initial_model_sha256':'fixture-weight-hash','preprocessing':'fixture-pixels',
                  'normalization':{'fold':fold,'reference_patient':reference,'reference_patch_id':'fixture',
                                   'stain_matrix_target':[[1,0],[0,1],[0,0]],'maxC_target':[1,1]},
                  'patients':{p:record for p in ids}}
            (cache/'cache.json').write_text(json.dumps(meta));coverage.append({'embedding_reference':reference})
            if fold==0:self.reference=meta
        (analysis/'coverage.json').write_text(json.dumps(coverage))
        self.cache=self.base/'external-cache';self.cache.mkdir()
        self.meta={**self.reference,'patients':{}}
        for i in (1,2):
            p=self.cache/f'patient-{i}.npz'
            np.savez(p,embeddings=np.full((3,768),float(i)),tile_ids=np.array(['a','b','c']))
            self.meta['patients'][f'CPTAC-{i}']={'file':p.name,'sha256':export.digest(p),'tiles':3}
        self.save_meta()

    def tearDown(self):self.tmp.cleanup()

    def save_meta(self):(self.cache/'cache.json').write_text(json.dumps(self.meta))

    def run_export(self):
        p=subprocess.run([sys.executable,str(Path(export.__file__)),'--base',str(self.base)],capture_output=True,text=True)
        self.assertEqual(p.returncode,0,p.stdout+p.stderr)
        archive=next((self.base/'experiments/alternative-models/cptac-power-export').glob('*.zip'))
        return zipfile.ZipFile(archive)

    def test_exports_hash_verified_patient_means(self):
        with self.run_export() as z:
            report=json.loads(z.read('export_report.json'))
            self.assertEqual(report['matched_cache_exports'],1)
            self.assertEqual(report['cache_inventory'][0]['matched_reference_folds'],[0])
            import io
            with np.load(io.BytesIO(z.read('matched_caches/cache-000/cptac-patients.npz')),allow_pickle=False) as a:
                self.assertEqual(a['patient_id'].tolist(),['CPTAC-1','CPTAC-2'])
                np.testing.assert_array_equal(a['embeddings'],np.array([[1.]*768,[2.]*768]))
                np.testing.assert_array_equal(a['label'],[0,1])
                self.assertNotIn('tumor_roi',a.files)
            for item in json.loads(z.read('export_receipt.json'))['files']:
                import hashlib
                self.assertEqual(hashlib.sha256(z.read(item['path'])).hexdigest(),item['sha256'])

    def test_wrong_normalization_is_not_pooled(self):
        self.meta['normalization']={**self.meta['normalization'],'maxC_target':[99,99]};self.save_meta()
        with self.run_export() as z:
            report=json.loads(z.read('export_report.json'))
            self.assertEqual(report['matched_cache_exports'],0)
            self.assertFalse(any(n.startswith('matched_caches/') for n in z.namelist()))
            self.assertIn('cache_inventory/cache-000/cache.json',z.namelist())

    def test_corrupt_cache_is_not_exported(self):
        self.meta['patients']['CPTAC-1']['sha256']='bad';self.save_meta()
        with self.run_export() as z:
            report=json.loads(z.read('export_report.json'))
            self.assertEqual(report['matched_cache_exports'],0)
            self.assertTrue(any('checksum mismatch' in r['error'] for r in report['errors']))
            self.assertFalse(any(n.endswith('cptac-patients.npz') for n in z.namelist()))

    def test_candidate_arrays_remain_explicitly_unverified(self):
        self.meta['preprocessing']='different';self.save_meta()
        np.savez(self.base/'cptac_vectors.npz',patient_id=np.array(['CPTAC-1','CPTAC-2']),
                 label=np.array([0,1]),qc_source=np.zeros((2,768)),tumor_roi=np.ones((2,768)))
        with self.run_export() as z:
            report=json.loads(z.read('export_report.json'))
            self.assertEqual(len(report['candidate_arrays']),1)
            self.assertIn('Unverified',report['candidate_arrays'][0]['compatibility'])
            self.assertEqual(report['matched_cache_exports'],0)


if __name__=='__main__':unittest.main(verbosity=2)
