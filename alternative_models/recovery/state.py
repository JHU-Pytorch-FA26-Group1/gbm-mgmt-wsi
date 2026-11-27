"""Durable patient-boundary snapshots; CSVs are rolled back to committed byte offsets."""
import json
import os
import random

import numpy as np
import torch

from alternative_models.prepare import sha

LOGS = ("chunk_audit.csv", "metrics.csv", "validation_predictions.csv", "predictions.csv")
LEGACY_CACHE = "2ccca3b97862d175f15770c2d1b20936de9b64d86abebc524f50119bacebbb11"
OLD_ENGINE = "381bb02c074ca49aecd324a3b34ffde6cf9036ab544dec563a975351b5aa7f87"


def import_frozen(folder, facts):
    receipt = json.loads((folder/"run_record.json").read_text())
    expected = dict(facts["source_sha256"], **{"alternative_models/engine.py": OLD_ENGINE})
    if (receipt["complete"] or receipt["source_sha256"] != expected
            or receipt["git_commit"] != "c574a18fd9e64e196f525c87c9cbed8f744e6b04"
            or receipt["cache_sha256"] != LEGACY_CACHE or receipt["best_cycles"] != {"frozen": 2}
            or set(receipt["stages"]) != {"frozen"}
            or (folder/"finetune_best.pt").exists()
            or any(receipt[k] != facts[k] for k in ("settings","runtime","plan_sha256","cache_sha256"))):
        raise ValueError("Existing fit does not match the supplied frozen-stage receipt")
    hashes = {"frozen_best.pt": "a3b6b994f12167dabe55743d2accac6fa817786624e403675a9e484fa31c7a91",
              "selected_best.pt": "3823a15a207d43fc538e44b0336f461dec2080b13790e337dc14ed21013e2c41"}
    for name, digest in hashes.items():
        if sha(folder/name) != digest:
            raise ValueError(f"Legacy checkpoint changed: {name}")
    for name in ("metrics.csv", "validation_predictions.csv"):
        if not (folder/name).is_file():
            raise ValueError(f"Missing frozen output: {name}")
    audit = folder/"chunk_audit.csv"
    if audit.exists():
        target = folder/"interrupted-first-finetune-chunk-audit.csv"
        if target.exists():
            raise ValueError("Already archived a different interrupted audit")
        audit.rename(target)
    facts["best_cycles"] = receipt["best_cycles"]
    facts["stages"] = receipt["stages"]
    facts["imported_frozen"] = hashes


def identity(facts):
    return {key: facts[key] for key in ("settings","runtime","plan_sha256","cache_sha256",
                                        "source_sha256","git_commit","recovery_code_sha256")}


def save(folder, facts, model, optimizer, cursor):
    state = dict(identity=identity(facts), facts=facts, model=model.state_dict(),
                 optimizer=optimizer.state_dict(), cursor=cursor,
                 cpu_rng=torch.get_rng_state(), python_rng=random.getstate(),
                 numpy_rng=np.random.get_state(), cuda_rng=None,
                 offsets={name: (folder/name).stat().st_size if (folder/name).exists() else 0
                          for name in LOGS})
    if next(model.parameters()).is_cuda:
        state["cuda_rng"] = torch.cuda.get_rng_state(next(model.parameters()).device)
    tmp = folder/"patient-resume.tmp"
    with tmp.open("wb") as handle:
        torch.save(state, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, folder/"patient-resume.pt")


def restore(folder, facts):
    # Trusted local checkpoint produced by this experiment only.
    state = torch.load(folder/"patient-resume.pt", map_location="cpu", weights_only=False)
    if state["identity"] != identity(facts):
        raise ValueError("Resume plan, cache, code, runtime or settings changed")
    for name, offset in state["offsets"].items():
        path = folder/name
        if offset == 0:
            path.unlink(missing_ok=True)
        elif not path.exists() or path.stat().st_size < offset:
            raise ValueError(f"Committed output missing: {name}")
        else:
            with path.open("r+b") as handle:
                handle.truncate(offset)
    return state


def restore_rng(state, device):
    torch.set_rng_state(state["cpu_rng"])
    random.setstate(state["python_rng"])
    np.random.set_state(state["numpy_rng"])
    if state["cuda_rng"] is not None:
        torch.cuda.set_rng_state(state["cuda_rng"], device)
