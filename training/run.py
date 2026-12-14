"""Command line for the training pipeline: python -m training.run <command>.

    python -m training.run verify --package data/packages/B_qc-v5
    python -m training.run references
    python -m training.run cohort-reference --package FOLDER --out FILE.npz
    python -m training.run train --backbone swin_v2_t --fold 0 [--set key=value ...]
    python -m training.run train --backbone swin_v2_t --fold final [--set key=value ...]
    python -m training.run vahadane-fit --package FOLDER --out FILE.npz [--workers N]
    python -m training.run benchmark --config configs/he2024.yaml --backbone swin_v2_t --device cuda
    python -m training.run embed --package FOLDER --out FOLDER
                                 [--model h0-mini|swin_v2_t|convnext_v2_t]
                                 [--device auto] [--workers N]
    python -m training.run probe --embeddings FOLDER [FOLDER ...] --out FOLDER [--folds-csv FILE]
                                 [--fold N ...] [--split tiles|slides [--hold-out FOLD]]
                                 [--tile-list FILE ...] [--labels-csv FILE]
                                 [--label-column NAME --positive VALUE --negative VALUE]
    python -m training.run signal --embeddings FOLDER [FOLDER ...] --out FOLDER
                                  [--source TCGA|CPTAC] [--folds-csv FILE] [--labels-csv FILE]
                                  [--label-column NAME --positive VALUE --negative VALUE]
                                  [--part tests|information|samples|equivalence|power|
                                          paired|external]

Exit codes: 0 done, 1 problems found, 2 setup or usage problem.
"""
import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

import loader
from training.config import DEFAULT_TRAIN_CONFIG


def verify(package):
    """Rehash a package against its manifest and print any problems; return the exit code."""
    try:
        problems = loader.verify_package(package)
    except (OSError, ValueError, KeyError) as error:
        print(f"cannot verify {package}: {error}", file=sys.stderr)
        return 2
    for problem in problems:
        print(problem)
    print("ok" if not problems else f"{len(problems)} problem(s)")
    return 1 if problems else 0


def fold_argument(text):
    """A fold from the command line: 0 to 4, or "final"."""
    if text == "final":
        return text
    if text in ("0", "1", "2", "3", "4"):
        return int(text)
    raise argparse.ArgumentTypeError(f"fold must be 0 to 4 or final: {text}")


def train(args):
    """Train one validation fold or the final fit and print the run folder; return the exit code."""
    # pylint: disable=import-outside-toplevel
    from training import config, experiment
    try:
        settings, record = config.load_config(args.config, args.backbone, args.overrides)
        name = args.name or (f"{args.backbone}_fold{args.fold}_"
                             f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}")
        run_dir = config.repo_path(settings["output_dir"]) / name
        print(experiment.run_fold(settings, record, args.fold, run_dir, args.device))
    except (RuntimeError, ValueError, NotImplementedError, OSError) as error:
        print(f"cannot train: {error}", file=sys.stderr)
        return 2
    return 0


def references(args):
    """Print a provisional Macenko reference tile per fold as config lines; return the exit code."""
    # pylint: disable=import-outside-toplevel
    from training import config, experiment, references as chooser
    try:
        settings, _ = config.load_config(args.config, "swin_v2_t")
        package = config.repo_path(settings["package_dir"])
        with loader.TileReader(package) as reader:
            chosen = chooser.choose_references(experiment.read_tiles(settings), reader,
                                               settings["seed"])
    except (RuntimeError, ValueError, OSError) as error:
        print(f"cannot choose references: {error}", file=sys.stderr)
        return 2
    print("macenko_reference_patch_ids:")
    for fold, patch_id in chosen.items():
        print(f'  "{fold}": {patch_id}')
    return 0


def cohort_reference(args):
    """Build a cohort stain reference from a package and save it; return the exit code."""
    # pylint: disable=import-outside-toplevel
    from training import references as builder
    try:
        package = Path(args.package).expanduser()
        tiles = loader.load_modeling(package)
        with loader.TileReader(package) as reader:
            he, max_c, facts = builder.build_cohort_reference(
                tiles, reader, args.seed, args.per_patient, tuple(args.sources))
        builder.save_cohort_reference(Path(args.out).expanduser(), he, max_c,
                                      {**facts, "modeling_sha256": loader.sha256_file(
                                          package / "modeling_patches.csv")})
    except (RuntimeError, ValueError, OSError) as error:
        print(f"cannot build the reference: {error}", file=sys.stderr)
        return 2
    print(f"{facts['tiles_used']} tiles from {facts['patients']} patients -> {args.out}")
    return 0


def vahadane_fit(args):
    """Fit the Vahadane target and one source per slide, and save them; return the exit code."""
    # pylint: disable=import-outside-toplevel
    from training import stain
    try:
        package = Path(args.package).expanduser()
        tiles = loader.load_modeling(package)
        target, target_max_c, slides, facts = stain.fit_package(
            tiles, package, seed=args.seed, per_slide=args.per_slide,
            target_tiles=args.target_tiles, workers=args.workers)
        stain.save(Path(args.out).expanduser(), target, target_max_c, slides,
                   {**facts, "package": package.name,
                    "modeling_sha256": loader.sha256_file(package / "modeling_patches.csv")})
    except (RuntimeError, ValueError, OSError) as error:
        print(f"cannot fit Vahadane: {error}", file=sys.stderr)
        return 2
    print(f"{facts['slides']} slides, target from {facts['target_patients']} patients "
          f"-> {args.out}")
    return 0


def benchmark(args):
    """Print how fast the tile model's loader and GPU step run; return the exit code."""
    # pylint: disable=import-outside-toplevel
    import json
    from training import benchmark as timer, config
    try:
        settings, _ = config.load_config(args.config, args.backbone, args.overrides)
        print(json.dumps(timer.run(settings, args.device, args.steps), indent=2))
    except (RuntimeError, ValueError, OSError) as error:
        print(f"cannot benchmark: {error}", file=sys.stderr)
        return 2
    return 0


def embed(args):
    """Embed every tile with --model into --out, resuming a stopped run; return the exit code."""
    from training import embed as embedder  # pylint: disable=import-outside-toplevel
    try:
        record = embedder.run(Path(args.package).expanduser(), Path(args.out).expanduser(),
                              device=args.device, batch_size=args.batch_size, workers=args.workers,
                              vahadane_file=args.vahadane_file,
                              model_loader=getattr(embedder, embedder.ENCODERS[args.model]))
    except (RuntimeError, ValueError, OSError) as error:
        print(f"cannot embed: {error}", file=sys.stderr)
        return 2
    print(f"{record['tiles']} tiles -> {args.out}")
    return 0


def probe(args):
    """Linear classifiers on frozen embeddings, every fold; return the exit code."""
    from training import probe as prober  # pylint: disable=import-outside-toplevel
    try:
        labels, default_folds = prober.labels_from_config(
            Path(args.labels_csv).expanduser() if args.labels_csv else None,
            column=args.label_column, positive=args.positive, negative=args.negative)
        common = {
            "folds_csv": Path(args.folds_csv).expanduser() if args.folds_csv else default_folds,
            "labels": labels, "folds_to_run": args.fold or None,
            "site_options": args.site_options, "tile_fit_per_patient": args.tile_fit_per_patient,
            "seed": args.seed, "resamples": args.resamples,
            "tile_lists": ([Path(p).expanduser() for p in args.tile_list] if args.tile_list
                           else None)}
        where = ([Path(e).expanduser() for e in args.embeddings], Path(args.out).expanduser())
        if args.split != "patients":
            results = prober.run_tile_split(*where, unit=args.split, hold_out=args.hold_out,
                                            **common)
        elif args.hold_out is not None:
            raise ValueError("--hold-out needs --split tiles or slides")
        else:
            results = prober.run(*where, final=not args.no_final, classifiers=args.classifiers,
                                 **common)
    except (RuntimeError, ValueError, OSError, KeyError) as error:
        print(f"cannot probe: {error}", file=sys.stderr)
        return 2
    columns = [c for c in ("classifier", "site_option", "aggregation", "pooled_auroc", "low",
                           "high", "cptac_auroc", "tile_auroc", "all_auroc", "all_low",
                           "all_high", "held_out_tile_auroc", "held_out_auroc", "held_out_low",
                           "held_out_high") if c in results]
    ends = ("_auroc", "_low", "_high")
    columns += [c for c in results if c.startswith("fold_") and c.endswith(ends)]
    print(results[columns].to_string(index=False, float_format="%.3f"))
    return 0


def print_information(summary):
    """Print the Part 2 summary; return 0."""
    print(f"{summary['source']}: {summary['patients']} patients ({summary['positives']} positive), "
          f"label entropy {summary['label_entropy_bits']} bits")
    for c_value, gain in summary["information_gain"].items():
        low, high = gain["interval"]
        print(f"information gain, C {c_value}: {gain['bits_per_patient']} bits/patient "
              f"[{low}, {high}] (p {gain['p']:.4f}); "
              f"upper bound ~ AUROC {gain['upper_bound_auroc']}")
        fit = gain["calibration"]
        print(f"  calibration, C {c_value}: Brier {fit['brier']} "
              f"(baseline {fit['brier_baseline']}), "
              f"{fit['confident_misses']} of {summary['patients']} confidently wrong")
    for name, test in summary["knn_information"].items():
        print(f"kNN information, {name}: {test['bits']} bits, null mean {test['null_mean']}, "
              f"excess {test['excess_bits']} (p {test['p']:.4f})")
    return 0


def print_samples(summary):
    """Print the Part 3 summary; return 0."""
    print(f"{summary['source']}: {summary['patients']} patients ({summary['positives']} positive); "
          f"smallest AUROC detectable now: {summary['smallest_detectable_auroc']}")
    for fraction, row in summary["learning_curve"].items():
        spread = f" (sd {row['auroc_sd']:.3f})" if "auroc_sd" in row else ""
        print(f"training fraction {fraction}: {row['training_patients']:.0f} patients, "
              f"AUROC {row['auroc_mean']:.3f}{spread}")
    slope = summary["trend"]
    print(f"trend (regression over draws): {slope['slope_per_ln_patients']} AUROC per "
          f"ln(patients) (p {slope['p']:.4f}, too small: draws share test folds)")
    if "permutation" in slope:
        test = slope["permutation"]
        print(f"trend (permutation): {test['slope_per_ln_patients']} (p {test['p']:.4f}, "
              f"{test['permutations']} permutations)")
    print("rising" if summary["rising"] else "no upward trend: no extrapolation")
    print(f"power-law fit: {summary['power_law']}")
    for target, patients in summary["training_patients_for"].items():
        print(f"training patients for AUROC {target}: "
              f"{'not reached' if patients is None else patients}")
    print("sample sizes by true AUROC: see sample_size.csv")
    return 0


def print_equivalence(summary):
    """Print the Part 4 summary; return 0."""
    level = summary["level"]
    print(f"{summary['source']}: {summary['patients']} patients ({summary['positives']} positive); "
          f"one-sided {level:.0%} bounds")
    for c_value, result in summary["by_c"].items():
        mark = " (primary)" if float(c_value) == summary["primary_c"] else ""
        tests = "; ".join(f"{m}: {'ruled out' if t['ruled_out'] else 'not ruled out'} "
                          f"(p {t['p_delong']:.4f} / {t['p_bootstrap']:.4f})"
                          for m, t in result["margins"].items())
        print(f"C {c_value}{mark}: AUROC {result['auroc']} (lower {result['lower']}, "
              f"upper {result['upper_delong']} DeLong / {result['upper_bootstrap']} bootstrap); "
              f"{tests}")
    print(f"smallest margin ruled out (primary C): {summary['smallest_margin_ruled_out']}")
    print("ruled out for every C: " + ", ".join(
        f"{m} {'yes' if v else 'no'}" for m, v in summary["ruled_out_for_every_c"].items()))
    return 0


def print_paired(summary):
    """Print the Part 6 summary; return 0."""
    print(f"{summary['source']}: {summary['patients']} patients ({summary['positives']} positive) "
          f"with listed tiles; {summary['patients_without_listed_tiles']} left out")
    for name in ("all_tissue", "tile_list"):
        result = summary[name]
        low, high = result["interval"]
        print(f"{name.replace('_', ' ')}: AUROC {result['auroc']} [{low}, {high}], Brier "
              f"{result['brier']} (baseline {result['brier_baseline']}), "
              f"{result['bits_per_patient']} bits/patient")
    difference = summary["auroc_difference"]
    print(f"tile list minus all tissue: {difference['estimate']} "
          f"[{difference['interval'][0]}, {difference['interval'][1]}] (paired bootstrap)")
    return 0


def print_external(summary):
    """Print the Part 7 summary; return 0."""
    internal, external = summary["tcga_cross_validation"], summary["tcga_to_cptac"]
    print(f"TCGA cross-validation: AUROC {internal['auroc']} (one-sided p {internal['p']:.4f}, "
          f"{internal['permutations']} permutations, {internal['patients']} patients)")
    print(f"TCGA -> CPTAC: AUROC {external['auroc']} [{external['interval'][0]}, "
          f"{external['interval'][1]}] (one-sided p {external['p']:.4f}, "
          f"{external['patients']} patients)")
    combined = summary["stouffer"]
    print(f"Stouffer (weights sqrt(patients)): z {combined['combined_z']}, p {combined['p']:.4f}")
    return 0


def print_power(summary):
    """Print the Part 5 summary; return 0."""
    print(f"{summary['source']}: {summary['patients']} patients ({summary['positives']} positive), "
          f"{summary['replicates']} cohorts per cell, generator {summary['generator']}, "
          f"hospitals {'kept' if summary.get('hospital_strata', True) else 'ignored'}")
    for size, rates in summary["null_rejection_rate"].items():
        print(f"{size} patients: null rejection classifier {rates['classifier']:.3f}, "
              f"energy {rates['energy']:.3f} (expected about 0.05)")
    for cell, sizes in summary["patients_for_80_percent"].items():
        point, bound = sizes["power"], sizes["lower_bound"]
        print(f"80% power, {cell}: {'not reached' if point is None else point} patients"
              f"{'' if bound is None else f' (lower bound reached at {bound})'}")
    print("power by cohort size: see power.csv and power.png")
    return 0


def signal_command(args):  # pylint: disable=too-many-return-statements
    """Permutation tests for any label signal in the embeddings; return the exit code."""
    # pylint: disable=import-outside-toplevel
    from training import probe as prober, signal_check, signal_compare
    try:
        labels, default_folds = prober.labels_from_config(
            Path(args.labels_csv).expanduser() if args.labels_csv else None,
            column=args.label_column, positive=args.positive, negative=args.negative)
        common = {
            "folds_csv": Path(args.folds_csv).expanduser() if args.folds_csv else default_folds,
            "labels": labels, "source": args.source, "seed": args.seed,
            "tile_lists": ([Path(p).expanduser() for p in args.tile_list] if args.tile_list
                           else None),
            "within_strata": not args.no_strata}
        where = ([Path(e).expanduser() for e in args.embeddings], Path(args.out).expanduser())
        if args.part == "samples":
            return print_samples(signal_check.run_samples(
                *where, draws=args.draws, c_value=args.c,
                trend_permutations=args.trend_permutations, trend_draws=args.trend_draws, **common))
        if args.part == "paired":
            common.pop("within_strata")
            return print_paired(signal_compare.run_paired(  # pylint: disable=unexpected-keyword-arg
                *where, c_value=args.c, resamples=args.resamples, **common))
        if args.part == "external":
            common.pop("source")
            return print_external(signal_compare.run_external(  # pylint: disable=unexpected-keyword-arg
                *where, c_value=args.c, permutations_count=args.permutations,
                classifier_permutations=args.classifier_permutations, **common))
        if args.part == "power":
            return print_power(signal_check.run_power(
                *where, effects=tuple(args.effects), sizes=tuple(args.sizes),
                directions=tuple(args.directions), replicates=args.replicates, c_value=args.c,
                generator=args.generator, **common))
        if args.part == "equivalence":
            common.pop("within_strata")
            return print_equivalence(signal_check.run_equivalence(  # pylint: disable=unexpected-keyword-arg
                *where, margins=tuple(args.margins), level=args.level, c_value=args.c,
                resamples=args.resamples, **common))
        if args.part == "information":
            return print_information(signal_check.run_information(
                *where, gain_permutations=args.gain_permutations,
                knn_permutations=args.knn_permutations, resamples=args.resamples, **common))
        summary = signal_check.run(*where, permutations_count=args.permutations,
                                   classifier_permutations=args.classifier_permutations,
                                   c_value=args.c, **common)
    except (RuntimeError, ValueError, OSError, KeyError) as error:
        print(f"cannot test: {error}", file=sys.stderr)
        return 2
    features, classifier = summary["features"], summary["classifier"]
    print(f"{summary['source']}: {summary['patients']} patients ({summary['positives']} positive), "
          f"{summary['strata']} strata, labels shuffled "
          f"{'within strata' if summary['within_strata'] else 'overall'}")
    print(f"features: {features['q_below_0.05']} of {features['features']} with q < 0.05; "
          f"largest AUROC {features['largest_effect']['auroc']} "
          f"(family-wise p {features['largest_effect']['family_wise_p']:.4f})")
    for name, test in summary["energy"].items():
        print(f"energy, {name}: {test['statistic']} (p {test['p']:.4f})")
    for name, test in summary["mmd"].items():
        print(f"MMD, {name}: {test['statistic']} (p {test['p']:.4f})")
    print(f"classifier (C {classifier['c']}): AUROC {classifier['auroc']} "
          f"(p {classifier['p']:.4f}, {classifier['permutations']} permutations)")
    return 0


def main(argv=None):  # pylint: disable=too-many-return-statements,too-many-statements
    """Run the chosen command and return its exit code."""
    parser = argparse.ArgumentParser(prog="python -m training.run",
                                     description=__doc__.split("\n", maxsplit=1)[0])
    commands = parser.add_subparsers(dest="command", required=True)
    verify_parser = commands.add_parser("verify", help="rehash a package against its manifest")
    verify_parser.add_argument("--package", required=True, help="package or combined folder")
    train_parser = commands.add_parser("train", help="train the real-only condition on a fold "
                                                     "or the final fit")
    train_parser.add_argument("--backbone", required=True, choices=["swin_v2_t", "convnext_v2_t"])
    train_parser.add_argument("--fold", required=True, type=fold_argument,
                              help="validation fold 0 to 4, or final (all TCGA, scored on CPTAC)")
    train_parser.add_argument("--config", default=DEFAULT_TRAIN_CONFIG)
    train_parser.add_argument("--set", dest="overrides", action="append", default=[],
                              metavar="KEY=VALUE", help="override a config key (YAML value)")
    train_parser.add_argument("--device", default="cpu")
    train_parser.add_argument("--name", help="run folder name (default: backbone, fold, UTC time)")
    cohort_parser = commands.add_parser("cohort-reference",
                                        help="build one stain reference from a package")
    cohort_parser.add_argument("--package", required=True, help="package or combined folder")
    cohort_parser.add_argument("--out", required=True, help="the .npz to write (.json beside it)")
    cohort_parser.add_argument("--sources", nargs="+", default=["TCGA"], choices=["TCGA", "CPTAC"])
    cohort_parser.add_argument("--per-patient", type=int, default=100)
    cohort_parser.add_argument("--seed", type=int, default=0)
    references_parser = commands.add_parser("references",
                                            help="draw provisional Macenko references")
    references_parser.add_argument("--config", default=DEFAULT_TRAIN_CONFIG)
    vahadane_parser = commands.add_parser("vahadane-fit",
                                          help="fit Vahadane stains: a target and one per slide")
    vahadane_parser.add_argument("--package", required=True, help="package or combined folder")
    vahadane_parser.add_argument("--out", required=True, help="the .npz to write (.json beside it)")
    vahadane_parser.add_argument("--per-slide", type=int, default=16)
    vahadane_parser.add_argument("--target-tiles", type=int, default=64)
    vahadane_parser.add_argument("--workers", type=int, default=0)
    vahadane_parser.add_argument("--seed", type=int, default=0)
    bench_parser = commands.add_parser("benchmark", help="time a tile model's loader and GPU step")
    bench_parser.add_argument("--config", default=DEFAULT_TRAIN_CONFIG)
    bench_parser.add_argument("--backbone", required=True, choices=["swin_v2_t", "convnext_v2_t"])
    bench_parser.add_argument("--set", dest="overrides", action="append", default=[],
                              metavar="KEY=VALUE", help="override a config key (YAML value)")
    bench_parser.add_argument("--device", default="cpu")
    bench_parser.add_argument("--steps", type=int, default=20)
    embed_parser = commands.add_parser("embed", help="embed every tile with a frozen encoder")
    embed_parser.add_argument("--model", choices=["h0-mini", "swin_v2_t", "convnext_v2_t"],
                              default="h0-mini",
                              help="h0-mini, or swin_v2_t / convnext_v2_t (pretrained weights, "
                                   "as our Swin and ConvNeXt runs start)")
    embed_parser.add_argument("--package", required=True, help="package or combined folder")
    embed_parser.add_argument("--out", required=True, help="folder for the embeddings (resumable)")
    embed_parser.add_argument("--device", default="auto", help="auto, cuda, mps or cpu")
    embed_parser.add_argument("--batch-size", type=int, default=64)
    embed_parser.add_argument("--workers", type=int, default=0)
    embed_parser.add_argument("--vahadane-file", help="normalize stains first (default: raw tiles)")
    probe_parser = commands.add_parser("probe", help="linear classifiers on frozen embeddings")
    probe_parser.add_argument("--embeddings", nargs="+", required=True,
                              help="folder(s) written by embed, joined (no patient in two)")
    probe_parser.add_argument("--out", required=True, help="new folder for the results")
    probe_parser.add_argument("--folds-csv", help="fold file (default: folds_csv in train.yaml)")
    probe_parser.add_argument("--fold", action="append", help="held-out fold to run (repeat); "
                              "default: every TCGA fold")
    probe_parser.add_argument("--no-final", action="store_true", help="skip the CPTAC fit")
    probe_parser.add_argument("--classifiers", nargs="+", default=["patient_mean", "tile"],
                              choices=["patient_mean", "tile"])
    probe_parser.add_argument("--site-options", nargs="+",
                              default=["none", "standardize", "balance"],
                              choices=["none", "standardize", "coral", "project", "balance"])
    probe_parser.add_argument("--tile-fit-per-patient", type=int, default=200)
    probe_parser.add_argument("--resamples", type=int, default=2000)
    probe_parser.add_argument("--seed", type=int, default=0)
    probe_parser.add_argument("--tile-list", nargs="+", help="keep only these tiles: patch ID "
                              "text files (.gz ok) or CSVs with a patch_id column")
    probe_parser.add_argument("--split", choices=["patients", "tiles", "slides"],
                              default="patients", help="tiles or slides: a random 6:2:2 split "
                              "of TCGA that ignores patients (leak demonstration); --fold names "
                              "folds to report")
    probe_parser.add_argument("--hold-out", help="with --split tiles or slides: keep this fold's "
                              "patients out of the split and score them from all their tiles")
    probe_parser.add_argument("--labels-csv", help="labels file instead of train.yaml's "
                              "(for example shuffled labels)")
    probe_parser.add_argument("--label-column", help="status column of the labels file "
                              "(default: train.yaml's, mgmt_status)")
    probe_parser.add_argument("--positive", help="status counted as 1 (default: Methylated)")
    probe_parser.add_argument("--negative", help="status counted as 0 (default: Unmethylated)")
    signal_parser = commands.add_parser("signal", help="permutation tests for any label signal")
    signal_parser.add_argument("--embeddings", nargs="+", required=True,
                               help="folder(s) written by embed, joined (no patient in two)")
    signal_parser.add_argument("--out", required=True, help="new folder for the results")
    signal_parser.add_argument("--source", choices=["TCGA", "CPTAC"], default="TCGA")
    signal_parser.add_argument("--folds-csv", help="fold file (default: folds_csv in train.yaml)")
    signal_parser.add_argument("--labels-csv", help="labels file instead of train.yaml's")
    signal_parser.add_argument("--label-column", help="status column (default: mgmt_status)")
    signal_parser.add_argument("--positive", help="status counted as 1 (default: Methylated)")
    signal_parser.add_argument("--negative", help="status counted as 0 (default: Unmethylated)")
    signal_parser.add_argument("--tile-list", nargs="+", help="keep only these tiles")
    signal_parser.add_argument("--permutations", type=int, default=10000)
    signal_parser.add_argument("--classifier-permutations", type=int, default=1000)
    signal_parser.add_argument("--c", type=float, default=0.01, help="fixed logistic C")
    signal_parser.add_argument("--seed", type=int, default=0)
    signal_parser.add_argument("--no-strata", action="store_true",
                               help="shuffle labels overall, not within each hospital; "
                                    "power: simulate labels independent of hospital")
    signal_parser.add_argument("--part",
                               choices=["tests", "information", "samples", "equivalence", "power",
                                        "paired", "external"],
                               default="tests", help="tests: Part 1 permutation tests; "
                               "information: Part 2; samples: Part 3; equivalence: Part 4; "
                               "power: Part 5; paired: Part 6 (needs --tile-list); "
                               "external: Part 7 (TCGA -> CPTAC)")
    signal_parser.add_argument("--draws", type=int, default=30,
                               help="samples: random training subsets per fraction")
    signal_parser.add_argument("--gain-permutations", type=int, default=200)
    signal_parser.add_argument("--knn-permutations", type=int, default=1000)
    signal_parser.add_argument("--resamples", type=int, default=2000)
    signal_parser.add_argument("--margins", type=float, nargs="+", default=[0.55, 0.6, 0.65],
                               help="equivalence: AUROC margins to rule out")
    signal_parser.add_argument("--level", type=float, default=0.95,
                               help="equivalence: one-sided confidence level")
    signal_parser.add_argument("--trend-permutations", type=int, default=100,
                               help="samples: shuffled-label curves for the trend p (0 = none)")
    signal_parser.add_argument("--trend-draws", type=int, default=5,
                               help="samples: draws per fraction in each trend curve")
    signal_parser.add_argument("--replicates", type=int, default=200,
                               help="power: simulated cohorts per cell")
    signal_parser.add_argument("--effects", type=float, nargs="+", default=[0.35, 0.65, 1.0],
                               help="power: planted shifts in SD")
    signal_parser.add_argument("--sizes", type=int, nargs="+", default=[149, 200, 300, 500],
                               help="power: simulated cohort sizes")
    signal_parser.add_argument("--directions", nargs="+", default=["pc1", "pc5", "random"],
                               choices=["pc1", "pc2", "pc3", "pc4", "pc5", "random"],
                               help="power: directions of the planted shift")
    signal_parser.add_argument("--generator", choices=["gaussian", "resample"],
                               default="gaussian", help="power: how cohorts are drawn")
    args = parser.parse_args(argv)
    if args.command == "signal":
        return signal_command(args)
    if args.command == "probe":
        return probe(args)
    if args.command == "embed":
        return embed(args)
    if args.command == "vahadane-fit":
        return vahadane_fit(args)
    if args.command == "benchmark":
        return benchmark(args)
    if args.command == "references":
        return references(args)
    if args.command == "cohort-reference":
        return cohort_reference(args)
    if args.command == "train":
        return train(args)
    return verify(args.package)


if __name__ == "__main__":
    sys.exit(main())
