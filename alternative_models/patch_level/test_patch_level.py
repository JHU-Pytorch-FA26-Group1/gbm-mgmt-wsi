"""Meaningful CPU regressions for patch supervision and patient-held-out scoring."""
import csv
import copy
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset

from alternative_models.patch_level import protocol as p, runtime as r, cli


class FakeEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.early = nn.Linear(2, 3)
        self.stages = nn.ModuleList([nn.Sequential(nn.Linear(3, 3), nn.Dropout(.2))])
        self.norm_pre = nn.Identity()
        self.head = nn.Identity()

    def forward(self, images):
        return self.stages[0](self.early(images))


def model_factory(backbone, seed, pretrained=True):
    torch.manual_seed(seed)
    model = r.PatchModel(FakeEncoder(), 3)
    model.backbone_name = backbone
    return model


class FakeDataset(Dataset):
    def __init__(self, rows, labels, failure=None):
        self.rows, self.labels, self.failure = rows.reset_index(drop=True), labels, failure

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        if self.failure is not None:
            self.failure[0] += 1
            if self.failure[0] == 5:
                raise RuntimeError("simulated interruption")
        row = self.rows.iloc[index]
        value = float(row["feature"])
        return torch.tensor([value,1.]), float(self.labels[row["patient_id"]]), row["patient_id"], row["patch_id"]


def config():
    return dict(backbone="convnext_v2_t", seed=7, device="cpu", batch_size=2, workers=0,
                frozen_epochs=1,fine_epochs=1,frozen_lr=.01,head_lr=.01,encoder_lr=.001,
                patience=2,min_delta=.0001,checkpoint_steps=1,inner_fraction=.25,smoke=False,
                input_signature="fixture")


class Protocol(unittest.TestCase):
    def test_he_weighting_is_global_per_patient_and_batch_partition_invariant(self):
        one,two=p.PatientScores(),p.PatientScores()
        values=[.9,.6,.5,.1]
        for q in values:one.add("P",1,q)
        for group in (values[:1],values[1:3],values[3:]):
            for q in group:two.add("P",1,q)
        self.assertEqual(one.rows({"P":1}),two.rows({"P":1}))
        self.assertAlmostEqual(one.rows({"P":1})[0]["score"],
                               sum(abs(q-.5)*q for q in values)/sum(abs(q-.5) for q in values))
        tie=p.PatientScores()
        tie.add("T",0,.5)
        self.assertEqual(tie.rows({"T":0})[0]["score"],.5)
        with self.assertRaises(ValueError):one.add("P",0,.2)

    def test_confusion_orientation_abstention_and_tied_auc(self):
        agg=p.PatientScores()
        for patient,label,q in [("tn",0,.1),("fp",0,.8),("fn",1,.2),("tp",1,.8)]:
            agg.add(patient,label,q)
        rows=agg.rows({"tn":0,"fp":0,"fn":1,"tp":1,"none":0})
        report=p.metrics(rows)
        self.assertEqual(report["confusion_matrix"],[[1,1],[1,1]])
        self.assertEqual(report["accuracy"],.5)
        self.assertEqual(report["scoring_coverage"],.8)
        self.assertEqual(report["unscored_patients"],["none"])
        self.assertAlmostEqual(report["auroc"],.625)

    def test_patient_split_is_reproducible_and_contains_no_outer_test_patient(self):
        labels={f"P{i}":i%2 for i in range(24)}
        outer=set(list(labels)[:20])
        a,b=p.split_inner(outer,labels,0,11)
        self.assertEqual((a,b),p.split_inner(outer,labels,0,11))
        self.assertFalse(set(a)&set(b))
        self.assertEqual(set(a)|set(b),outer)

    def test_roi_exact_join_rejects_duplicate_wrong_fold_and_nonfinite(self):
        with TemporaryDirectory() as temp:
            path=Path(temp)/"A-S.csv"
            table=pd.DataFrame([dict(part="A",source="TCGA",slide_id="S",
                patient_id="P",fold="0",patch_id=f"T{i}",x_target=i*224,y_target=0) for i in range(3)])
            rows=[dict(half="A",source="TCGA",slide_id="S",patient_id="P",fold="0",
                       patch_id=f"T{i}",x_target=i*224,y_target=0,tumor_fraction=v,reason=reason)
                  for i,(v,reason) in enumerate([(".7",""),(".2",""),("","insufficient_in_bounds_context")])]
            def save(records):
                p.write_csv(path,records,list(rows[0]))
            save(rows)
            keep,_,reasons=p.roi_join(table,temp,.5)
            self.assertEqual(keep,{"T0"})
            self.assertEqual(reasons,{"insufficient_in_bounds_context":1})
            for altered in [
                rows+[rows[0]],
                [{**rows[0],"fold":"4"},*rows[1:]],
                [{**rows[0],"tumor_fraction":"nan"},*rows[1:]],
                rows[:-1],
            ]:
                save(altered)
                with self.assertRaises((ValueError,KeyError)):p.roi_join(table,temp,.5)


class Training(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.temp=TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.labels={"A":0,"B":1}
        self.rows=pd.DataFrame([dict(patient_id="A" if i<4 else "B",
            patch_id=f"T{i}",feature=i/8) for i in range(8)])
        self.model=model_factory("convnext_v2_t",7)
        self.initial=self.root/"initial.pt"
        r.save_torch(self.initial,dict(model=self.model.state_dict()))
        self.cfg=config()
        self.facts=dict(evidence_sha256="fixture")

    def stage(self,out,factory=None,fine=False):
        return r.train_stage(model=self.model,
            dataset_factory=factory or (lambda rows,epoch,train,out:FakeDataset(rows,self.labels)),
            rows=self.rows,labels=self.labels,config=self.cfg,normalization={},
            facts=self.facts,phase="phase",epochs=2,initial=self.initial,out=out,fine_tune=fine)

    def test_patch_minibatches_make_multiple_updates_and_visit_every_tile(self):
        before=copy.deepcopy(self.model.backbone.state_dict())
        record=self.stage(self.root/"run")
        self.assertEqual(record["optimizer_steps"],8) # 8 patches / 2 per batch * 2 epochs
        self.assertEqual(record["epochs_completed"],2)
        self.assertTrue(all(torch.equal(v,self.model.backbone.state_dict()[k]) for k,v in before.items()))
        with (self.root/"run/epochs.csv").open() as stream:
            epochs=list(csv.DictReader(stream))
        self.assertEqual([int(x["patches"]) for x in epochs],[8,8])

    def test_mid_epoch_resume_matches_uninterrupted_weights_including_dropout(self):
        original=self.stage(self.root/"baseline",fine=True)
        expected=r.load_torch(original["best_path"])["model"]
        self.model=model_factory("convnext_v2_t",7)
        counter=[0]
        factory=lambda rows,epoch,train,out:FakeDataset(rows,self.labels,counter)
        with self.assertRaisesRegex(RuntimeError,"simulated interruption"):
            self.stage(self.root/"resumed",factory,fine=True)
        partial=r.load_torch(self.root/"resumed/progress.pt")["state"]
        self.assertEqual(partial["next_batch"],2)
        self.model=model_factory("convnext_v2_t",7)
        completed=self.stage(self.root/"resumed",fine=True)
        actual=r.load_torch(completed["best_path"])["model"]
        self.assertEqual(completed["optimizer_steps"],original["optimizer_steps"])
        for key in expected:torch.testing.assert_close(expected[key],actual[key],rtol=0,atol=0)

    def test_resume_rejects_changed_settings_and_completed_checkpoint(self):
        record=self.stage(self.root/"run")
        self.cfg["batch_size"]=4
        with self.assertRaisesRegex(ValueError,"settings/input"):self.stage(self.root/"run")
        self.cfg["batch_size"]=2
        Path(record["best_path"]).write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError,"checkpoint"):self.stage(self.root/"run")

    def test_full_outer_fold_uses_inner_selection_then_refits_without_outer_feedback(self):
        labels={f"P{i}":i%2 for i in range(20)}
        people=[dict(patient_id=k,label=y,fold="0" if i<4 else "1",qc_tiles=2,roi_tiles=2)
                for i,(k,y) in enumerate(labels.items())]
        table=pd.DataFrame([dict(patient_id=k,patch_id=f"{k}-{j}",feature=(y+j)/3)
                            for k,y in labels.items() for j in range(2)])
        facts=dict(package="fixture",patients=people,evidence_sha256="fixture")
        observed=[]
        def dataset(rows,epoch,training,out):
            observed.append((set(rows["patient_id"]),training,str(out)))
            return FakeDataset(rows,labels)
        def norm(rows,*args):
            return dict(reference_patient=rows.iloc[0]["patient_id"])
        record=cli.run_fold(table,labels,facts,self.cfg,0,self.root/"fold",
            model_factory=model_factory,normalizer_factory=norm,dataset_factory=dataset)
        outer={f"P{i}" for i in range(4)}
        self.assertTrue(record["complete"])
        self.assertFalse(record["attention_pooling"])
        for patients,training,_ in observed:
            if training:self.assertFalse(patients&outer)
        refit_calls=[x for x in observed if "outer-refit" in x[2] and x[1]]
        self.assertTrue(refit_calls)
        self.assertTrue(all(patients==set(labels)-outer for patients,_,_ in refit_calls))
        self.assertEqual(record["outer_test"]["expected_patients"],4)
        self.assertEqual(record["outer_test"]["patients"],4)
        # Completion re-entry verifies hashes without performing training or evaluation again.
        self.assertEqual(cli.run_fold(table,labels,facts,self.cfg,0,self.root/"fold",
            model_factory=model_factory,normalizer_factory=norm,dataset_factory=dataset),record)

    def test_real_package_join_and_hdf5_pixels_use_existing_hash_checked_reader(self):
        import h5py
        from PIL import Image
        from alternative_models.tests.test_real_data_smoke import RealData
        fixture=RealData("test_selection_spans_both_halves_classes_and_roles_without_cptac")
        fixture.setUp()
        try:
            import loader
            table=loader.load_modeling(fixture.package)
            folder=fixture.base/"roi"
            folder.mkdir()
            for (half,slide), group in table.groupby(["part","slide_id"]):
                rows=[dict(half=half,source="TCGA",fold=r.fold,patient_id=r.patient_id,
                     slide_id=slide,patch_id=r.patch_id,x_target=r.x_target,y_target=r.y_target,
                     tumor_fraction=".75",reason="") for r in group.itertuples()]
                p.write_csv(folder/f"{half}-{slide}.csv",rows,list(rows[0]))
            selected,labels,facts=p.inventory(fixture.package,folder,fixture.repo)
            self.assertEqual(len(selected),24)
            self.assertEqual(set(selected["part"]),{"A","B"})
            self.assertEqual(set(selected["source"]),{"TCGA"})
            self.assertEqual(len(facts["patients"]),8)
            class Identity:
                def transform(self,rgb):return rgb
            with patch("alternative_models.engine.normalizer_from",return_value=Identity()):
                data=r.PatchDataset(selected,fixture.package,{},labels,0,0,False,fixture.base/"failures.csv")
                image,_,_,_=data[0]
                self.assertEqual(tuple(image.shape),(3,2,2))
                data.pipeline.reader.close()
                data.pipeline=None
                row=selected.iloc[0]
                h5path=fixture.package/row["part_dir"]/row["h5"]
                with h5py.File(h5path,"r+") as handle:
                    stream=io.BytesIO()
                    Image.fromarray(np.full((2,2,3),190,np.uint8)).save(stream,format="PNG")
                    handle["tiles"][int(row["h5_index"])]=np.frombuffer(stream.getvalue(),np.uint8)
                with self.assertRaisesRegex(ValueError,"pixels differ"):data[0]
                data.pipeline.reader.close()
        finally:
            fixture.doCleanups()

    def test_actual_owner_backbone_forward_and_final_stage_gradients(self):
        model=r.build("convnext_v2_t",0,pretrained=False)
        self.assertFalse(any("pool" in k for k in model.state_dict()))
        selected=model.stage(True)
        self.assertTrue(selected)
        logits=model(torch.zeros(2,3,224,224))
        self.assertEqual(tuple(logits.shape),(2,))
        nn.BCEWithLogitsLoss()(logits,torch.tensor([0.,1.])).backward()
        self.assertTrue(any(x.grad is not None for x in selected))
        self.assertTrue(all(x.grad is None for x in model.backbone.stem.parameters()))


if __name__=="__main__":unittest.main()
