"""Kill a trainer after a durable patient update, then restart with a fresh PID."""
import csv
import json
import os
from unittest.mock import patch
import unittest
import torch
from alternative_models.tests import test_engine
from alternative_models.recovery import state

class Resume(unittest.TestCase):
    def test_restart(self):
        fixture = test_engine.Engine("test_one_optimizer_update_per_patient_in_both_stages")
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        args = fixture.args
        fixture.train()
        reference = args.out
        args.out = fixture.root/"interrupted"
        with patch.dict(os.environ, PAIRED_CV_RESUME="1"):
            for stage in ("frozen", "finetune"):
                pid = os.fork()
                if pid == 0:
                    original = state.save
                    def stop(folder, facts, model, optimizer, cursor):
                        original(folder, facts, model, optimizer, cursor)
                        if cursor["stage"] == stage and cursor["next_patient"] == 1:
                            with (folder/"chunk_audit.csv").open("a") as f:
                                f.write("uncommitted")
                            os._exit(65)
                    with patch.object(state, "save", stop):
                        fixture.train()
                    os._exit(99)
                self.assertEqual(os.waitpid(pid, 0)[1], 65 << 8)
            fixture.train()
        for name in ("predictions.csv", "validation_predictions.csv", "chunk_audit.csv"):
            self.assertEqual((reference/name).read_bytes(), (args.out/name).read_bytes())
        for name in ("frozen_best.pt", "finetune_best.pt", "selected_best.pt"):
            before, after = [torch.load(p/name, weights_only=True) for p in (reference,args.out)]
            self.assertTrue(all(torch.equal(v, after[k]) for k,v in before.items()))
        def metrics(folder):
            with (folder/"metrics.csv").open() as f: return [{k:v for k,v in r.items() if k!="seconds"} for r in csv.DictReader(f)]
        self.assertEqual(metrics(reference), metrics(args.out))
        final = torch.load(args.out/"patient-resume.pt",weights_only=False)
        self.assertTrue(all(s["step"].item()==2 for s in final["optimizer"]["state"].values()))
