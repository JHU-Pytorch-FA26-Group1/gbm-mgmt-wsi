"""He-inspired patch training: preflight, bounded smoke, then patient-disjoint CV."""
import argparse
import fcntl
import json
import importlib.metadata
import os
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO/"data_prep"))

from alternative_models.patch_level.protocol import (
    atomic_json, fingerprint, inventory, metrics, seed_for, sha, split_inner,
    verify_evidence, write_csv,
)


def source_identity():
    names = ["data_prep/loader.py", "data_prep/common.py", "training/data.py",
             "training/backbones/convnext.py", "training/backbones/swin.py",
             "configs/tiling.yaml", "alternative_models/whole_patient.py",
             "alternative_models/engine.py", "alternative_models/patient_metrics.py"]
    names += [str(p.relative_to(REPO)) for p in (REPO/"alternative_models/patch_level").glob("*.py")]
    return {name: sha(REPO/name) for name in sorted(names)}


def subset_smoke(table, patients, labels, seed, per_class=2, tiles=32):
    selected = set()
    for label in (0, 1):
        people = sorted((p for p in patients if labels[p] == label),
                        key=lambda p: seed_for(seed, "smoke", p))
        selected.update(people[:per_class])
    result = table.loc[table["patient_id"].isin(selected)]
    return result.groupby("patient_id", sort=True).head(tiles).reset_index(drop=True)


def run_fold(table, labels, facts, config, fold, root, model_factory=None,
             normalizer_factory=None, dataset_factory=None):
    import torch
    from alternative_models.patch_level import runtime as r
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    done = root/"complete.json"
    if done.exists():
        old = json.loads(done.read_text())
        if old["input_signature"] != config["input_signature"]:
            raise ValueError("Completed fold belongs to different inputs/settings")
        for name, expected in old["output_sha256"].items():
            if sha(root/name) != expected:
                raise ValueError("Completed fold output changed")
        if sha(old["checkpoint"]) != old["checkpoint_sha256"]:
            raise ValueError("Completed fold model checkpoint changed")
        return old
    canonical = {p["patient_id"]: p for p in facts["patients"]}
    test_patients = {p for p, row in canonical.items() if row["fold"] == str(fold)}
    outer_training = {p for p, row in canonical.items() if row["fold"] != str(fold)}
    available = set(table["patient_id"]) & outer_training
    inner_training, inner_development = split_inner(
        available, labels, fold, config["seed"], config["inner_fraction"])
    if set(inner_training) & set(inner_development) or available & test_patients:
        raise ValueError("Patient role leakage")
    train = table.loc[table["patient_id"].isin(inner_training)].reset_index(drop=True)
    dev = table.loc[table["patient_id"].isin(inner_development)].reset_index(drop=True)
    refit = table.loc[table["patient_id"].isin(outer_training)].reset_index(drop=True)
    test = table.loc[table["patient_id"].isin(test_patients)].reset_index(drop=True)
    if config["smoke"]:
        train = subset_smoke(train, inner_training, labels, config["seed"])
        dev = subset_smoke(dev, inner_development, labels, config["seed"])
        test = subset_smoke(test, test_patients, labels, config["seed"])
        refit = table.loc[table["patient_id"].isin(set(train["patient_id"]) | set(dev["patient_id"]))]
        refit = refit.groupby("patient_id", sort=True).head(32).reset_index(drop=True)
        inner_training, inner_development = sorted(train["patient_id"].unique()), sorted(dev["patient_id"].unique())
        test_patients = set(test["patient_id"])
    roles = []
    for patient, row in sorted(canonical.items()):
        role = ("outer_test" if patient in test_patients else
                "inner_train" if patient in inner_training else
                "inner_development" if patient in inner_development else "outer_train_unavailable")
        roles.append({**row, "role":role})
    write_csv(root/"patients.csv", roles, ["patient_id","fold","label","qc_tiles","roi_tiles","role"])
    norm_path = root/"normalization.json"
    if norm_path.exists():
        normalization = json.loads(norm_path.read_text())
        if normalization["reference_patient"] not in inner_training:
            raise ValueError("Normalization reference is not inner-training tissue")
    else:
        normalization = (normalizer_factory or r.fit_normalization)(
            train, facts["package"], config["seed"], fold)
        atomic_json(norm_path, normalization)
    factory = model_factory or r.build
    model = factory(config["backbone"], config["seed"], pretrained=True)
    if config["device"].startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable; refusing CPU fallback for a GPU job")
    initial = root/"initial.pt"
    if not initial.exists():
        r.save_torch(initial, dict(model=model.state_dict()))
    else:
        model.load_state_dict(r.load_torch(initial)["model"])
    dataset = dataset_factory or (lambda rows, epoch, training, out:
        r.PatchDataset(rows, facts["package"], normalization, labels,
                       config["seed"], epoch, training, Path(out)/"normalization_failures.csv"))
    expected_dev = {p:labels[p] for p in inner_development}
    stage_kwargs = dict(model=model, dataset_factory=dataset, labels=labels,
                        config=config, normalization=normalization, facts=facts)
    chosen_path = root/"selection.json"
    if chosen_path.exists():
        selection = json.loads(chosen_path.read_text())
    else:
        frozen = r.train_stage(rows=train, phase=f"fold-{fold}/inner-frozen",
            epochs=config["frozen_epochs"], initial=initial, out=root/"inner-frozen",
            validation=(dev, expected_dev), **stage_kwargs)
        fine = r.train_stage(rows=train, phase=f"fold-{fold}/inner-finetune",
            epochs=config["fine_epochs"], initial=frozen["best_path"], out=root/"inner-finetune",
            fine_tune=True, validation=(dev, expected_dev), **stage_kwargs)
        use_fine = fine["best_loss"] < frozen["best_loss"]
        selection = dict(frozen_epochs=frozen["best_epoch"],
                         fine_epochs=fine["best_epoch"] if use_fine else 0,
                         selected_stage="finetune" if use_fine else "frozen",
                         inner_patient_loss=min(fine["best_loss"],frozen["best_loss"]))
        atomic_json(chosen_path, selection)
    # Refit from the same initial pretrained state on ALL eligible outer-training patients.
    # No outer-test images, losses or labels are used to select the number of updates.
    frozen_fit = r.train_stage(rows=refit, phase=f"fold-{fold}/outer-refit-frozen",
        epochs=selection["frozen_epochs"], initial=initial, out=root/"outer-refit-frozen",
        **stage_kwargs)
    final = frozen_fit
    if selection["fine_epochs"]:
        final = r.train_stage(rows=refit, phase=f"fold-{fold}/outer-refit-finetune",
            epochs=selection["fine_epochs"], initial=frozen_fit["best_path"],
            out=root/"outer-refit-finetune", fine_tune=True, **stage_kwargs)
    model.load_state_dict(r.load_torch(final["best_path"])["model"])
    model.to(config["device"])
    expected_test = {p:labels[p] for p in test_patients}
    reasons = {p:("no_qc_model_tiles" if not canonical[p]["qc_tiles"] else
                 "no_tile_meets_tumor_threshold") for p in test_patients}
    report, _ = r.evaluate(model, dataset(test, 0, False, root), expected_test, config,
        root/"outer-test", root/"outer-test/patch_predictions.csv", reasons)
    output_files = ["selection.json","patients.csv","normalization.json",
                    "outer-test/patient_predictions.csv","outer-test/patient_metrics.json",
                    "outer-test/confusion_matrix.csv","outer-test/patch_predictions.csv"]
    record = dict(complete=True, fold=fold, input_signature=config["input_signature"],
        valid_for_results=not config["smoke"], evaluation="outer-patient-holdout-with-inner-selection",
        real_only=True, attention_pooling=False, selection=selection,
        outer_test=report, outer_training_patients=len(outer_training),
        eligible_outer_training_patients=len(set(refit["patient_id"])),
        checkpoint=final["best_path"], checkpoint_sha256=sha(final["best_path"]),
        output_sha256={p:sha(root/p) for p in output_files},
        roi_anatomical_accuracy_validated=False,
        limitations=["Existing tumor checkpoint, 224px tiles, Macenko, controlled adaptation, and CV differ from He et al.",
                     "Unscored patients remain in the prediction ledger; metrics condition on scored patients.",
                     "Confidence weights are not calibrated uncertainty."])
    atomic_json(done, record)
    return record


def run(args):
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with (out/"run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        table, labels, facts = inventory(args.package, args.roi_scores, REPO, args.tumor_fraction)
        if (out/"input_inventory.json").exists() and json.loads((out/"input_inventory.json").read_text()) != facts:
            raise ValueError("Existing output input inventory changed; refusing overwrite")
        atomic_json(out/"input_inventory.json", facts)
        write_csv(out/"patient_inventory.csv", facts["patients"],
                  ["patient_id","fold","label","qc_tiles","roi_tiles"])
        if args.command == "preflight":
            print(json.dumps({k:v for k,v in facts.items() if k not in ("patients","evidence")},indent=2))
            return
        if min(args.frozen_epochs, args.fine_epochs, args.batch_size, args.checkpoint_steps, args.patience) < 1:
            raise ValueError("Positive stage budgets, batch/checkpoint sizes and patience required")
        if args.frozen_epochs+args.fine_epochs > 200 or args.workers < 0:
            raise ValueError("Maximum total 200 epochs and nonnegative workers required")
        if not 0 < args.inner_fraction < 0.5 or args.min_delta < 0:
            raise ValueError("Invalid inner fraction or plateau tolerance")
        config = {k:getattr(args,k) for k in [
            "backbone","seed","device","batch_size","workers","frozen_epochs","fine_epochs",
            "frozen_lr","head_lr","encoder_lr","patience","min_delta","checkpoint_steps","inner_fraction"]}
        config["smoke"] = args.command == "smoke"
        if config["smoke"]:
            config.update(frozen_epochs=1, fine_epochs=1)
        if min(config["frozen_lr"],config["head_lr"],config["encoder_lr"]) <= 0:
            raise ValueError("Positive learning rates required")
        if len(set(args.folds)) != len(args.folds):
            raise ValueError("Outer folds must be unique")
        versions = {name:importlib.metadata.version(name) for name in
                    ("torch", "torchvision", "timm", "numpy", "pandas", "h5py", "scikit-learn", "tiatoolbox", "Pillow")}
        identity = dict(config=config, inputs=facts["evidence_sha256"],
                        sources=source_identity(), package_versions=versions)
        config["input_signature"] = fingerprint(identity)
        record = out/"run_config.json"
        if record.exists() and json.loads(record.read_text()) != identity:
            raise ValueError("Existing output uses different code/settings/inputs; use a new run directory")
        atomic_json(record,identity)
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
        import torch
        hardware = dict(torch_version=str(torch.__version__), cuda_runtime=torch.version.cuda,
                        device=args.device)
        if args.device.startswith("cuda") and torch.cuda.is_available():
            properties = torch.cuda.get_device_properties(args.device)
            hardware.update(gpu=properties.name, visible_memory_GiB=properties.total_memory/2**30)
            torch.cuda.reset_peak_memory_stats(args.device)
        atomic_json(out/"hardware.json", hardware)
        print(f"Patch trainer: {config['backbone']}; device={args.device}; folds={args.folds}; "
              f"tumor-selected={len(table)} real TCGA tiles; no attention",flush=True)
        results = []
        for fold in args.folds:
            verify_evidence(facts)
            results.append(run_fold(table,labels,facts,config,fold,out/f"fold-{fold}"))
        pooled = []
        for fold in args.folds:
            with (out/f"fold-{fold}/outer-test/patient_predictions.csv").open(newline="") as stream:
                import csv
                for row in csv.DictReader(stream):
                    row["label"] = int(row["label"])
                    row["tiles"] = int(row["tiles"])
                    row["score"] = float(row["score"]) if row["score"] else None
                    row["mean_score"] = float(row["mean_score"]) if row["mean_score"] else None
                    row["predicted_label"] = int(row["predicted_label"]) if row["predicted_label"] else None
                    row["fold"] = fold
                    pooled.append(row)
        if len({r["patient_id"] for r in pooled}) != len(pooled):
            raise ValueError("Repeated patient across outer folds")
        write_csv(out/"outer_predictions.csv", pooled,
            ["patient_id","label","tiles","score","mean_score","predicted_label","correct","reason","fold"])
        summary = metrics(pooled)
        summary.update(complete=True, folds=args.folds, valid_for_results=not config["smoke"],
                       full_fivefold=set(args.folds)==set(range(5)),
                       input_signature=config["input_signature"], real_only=True)
        if args.device.startswith("cuda") and torch.cuda.is_available():
            summary["peak_allocated_GiB"] = torch.cuda.max_memory_allocated(args.device)/2**30
            summary["peak_reserved_GiB"] = torch.cuda.max_memory_reserved(args.device)/2**30
        atomic_json(out/"summary.json",summary)
        print(json.dumps(summary,indent=2),flush=True)


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("preflight","smoke","cv"))
    p.add_argument("--package",type=Path,required=True)
    p.add_argument("--roi-scores",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--folds",type=int,nargs="+",choices=range(5),default=list(range(5)))
    p.add_argument("--backbone",choices=("convnext_v2_t","swin_v2_t"),default="convnext_v2_t")
    p.add_argument("--tumor-fraction",type=float,default=0.5)
    p.add_argument("--seed",type=int,default=0)
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--batch-size",type=int,default=32)
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--frozen-epochs",type=int,default=20)
    p.add_argument("--fine-epochs",type=int,default=180)
    p.add_argument("--frozen-lr",type=float,default=1e-4)
    p.add_argument("--head-lr",type=float,default=1e-5)
    p.add_argument("--encoder-lr",type=float,default=1e-6)
    p.add_argument("--patience",type=int,default=10)
    p.add_argument("--min-delta",type=float,default=1e-4)
    p.add_argument("--checkpoint-steps",type=int,default=200)
    p.add_argument("--inner-fraction",type=float,default=0.2)
    return p


if __name__=="__main__":
    run(parser().parse_args())
