"""Patient-level MGMT power simulator. Requires Python 3.9+ and NumPy.
Input: extracted analysis directory containing fold-{i}-patients.npz files.
fivefold: train-only PCA, donor pool and bandwidth for each fold; combine MMDs.
fold0: reconstruction of original exploratory design; all patients form donor pool.
"""
import argparse
import csv
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import NormalDist

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np


def load(root, mode):
    templates = {}
    held_sets = []
    canonical = None
    for fold in range(5 if mode == "fivefold" else 1):
        paths = list(root.rglob(f"fold-{fold}-patients.npz"))
        if len(paths) != 1:
            raise ValueError(f"Expected one fold-{fold}-patients.npz under {root}, found {paths}")
        with np.load(paths[0], allow_pickle=False) as data:
            ids, y, held = (data[key] for key in ("patient_id", "label", "held_out"))
            if (ids.shape != (149,) or len(set(ids)) != 149 or y.shape != ids.shape
                    or held.shape != ids.shape or held.dtype != bool or set(y) != {0, 1}):
                raise ValueError("Invalid patient IDs, labels or fold mask")
            mapping = dict(zip(ids, y))
            if canonical is not None and mapping != canonical:
                raise ValueError("Inconsistent identities or labels between folds")
            canonical = mapping
            held_sets.extend(ids[held])
            donor = ~held if mode == "fivefold" else np.ones_like(held)
            design_labels = y[held] if mode == "fivefold" else y
            for arm in ("qc_source", "tumor_roi"):
                x = data[arm][donor].astype(float)
                if x.shape != (donor.sum(), 768) or not np.isfinite(x).all():
                    raise ValueError(f"Invalid {arm} embeddings")
                x -= x.mean(axis=0)
                _, _, vt = np.linalg.svd(x, full_matrices=False)
                axes = vt[[0, 4]].copy()
                for axis in axes:
                    axis *= np.sign(axis[np.argmax(abs(axis))])
                scores = x @ axes.T
                sq = np.sum(x*x, axis=1)
                d2 = np.maximum(sq[:, None] + sq - 2*x@x.T, 0)
                np.fill_diagonal(d2, 0)
                h = np.median(d2[d2 > 0])
                sd = scores.std(axis=0, ddof=1)
                if not np.isfinite(h) or h <= 0 or min(sd) <= 0:
                    raise ValueError("Degenerate reference distribution")
                templates.setdefault(arm, []).append(
                    (d2, scores, sd, h, len(design_labels), design_labels.mean()))
    if mode == "fivefold" and (len(held_sets) != 149 or set(held_sets) != set(canonical)):
        raise ValueError("Held-out sets must partition the 149 patients")
    return templates


def mmd(k, labels):
    # Each row is a class assignment. Zero diagonal excludes self-comparisons.
    a = labels.sum(axis=1)
    b = len(k) - a
    projected = labels @ k
    aa = (projected * labels).sum(axis=1)
    ab = projected.sum(axis=1) - aa
    bb = k.sum() - aa - 2 * ab
    return aa/(a*(a-1)) + bb/(b*(b-1)) - 2*ab/(a*b)


def scenario(job):
    templates, arm, n, pc, shift, args = job
    rng = np.random.default_rng([args.seed, int(arm == "tumor_roi"), n, pc, round(100*shift)])
    folds = templates[arm]
    targets = n*np.array([f[4] for f in folds])/149
    counts = np.floor(targets).astype(int)
    counts[np.argsort(-(targets-counts), kind="stable")[:n-counts.sum()]] += 1
    hits = 0
    for _ in range(args.reps):
        combined = np.zeros(1+args.perms)
        for (d2, scores, sd, h, _, prevalence), count in zip(folds, counts):
            n1 = round(count*prevalence)
            if min(n1, count-n1) < 2:
                raise ValueError("Too few patients per class for unbiased MMD")
            index = rng.integers(len(d2), size=count)
            dist = d2[np.ix_(index, index)]
            axis = int(pc == 5)
            step = shift*sd[axis]
            # First n1 simulated patients are assigned methylated. Translating
            # them by step * unit_loading changes only cross-class distances.
            s = scores[index, axis]
            cross = dist[:n1, n1:] + 2*step*(s[:n1,None]-s[None,n1:]) + step**2
            dist[:n1,n1:] = cross
            dist[n1:,:n1] = cross.T
            kernel = np.exp(-np.maximum(dist, 0)/h)
            np.fill_diagonal(kernel, 0)
            group = (np.arange(count) < n1).astype(float)
            labels = np.broadcast_to(group, (1+args.perms, count)).copy()
            labels[1:] = rng.permuted(labels[1:], axis=1)
            combined += count/n*mmd(kernel, labels)
        p = (1+np.count_nonzero(combined[1:] >= combined[0]-1e-12))/(args.perms+1)
        hits += int(p <= .025)
    rate = hits/args.reps
    z = NormalDist().inv_cdf(.975)
    den = 1+z*z/args.reps
    mid = (rate+z*z/(2*args.reps))/den
    half = z*np.sqrt(rate*(1-rate)/args.reps + z*z/(4*args.reps**2))/den
    return arm,n,pc,shift,hits,args.reps,rate,max(0,mid-half),min(1,mid+half)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--mode", choices=["fivefold","fold0"], default="fivefold")
    p.add_argument("--sizes", nargs="+", type=int, default=[149,200,300,500])
    p.add_argument("--reps", type=int, default=200)
    p.add_argument("--perms", type=int, default=199)
    p.add_argument("--seed", type=int, default=20261205)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    if args.reps < 1 or args.perms < 39 or args.workers < 1 or args.seed < 0:
        p.error("Require positive reps/workers, at least 39 permutations and nonnegative seed")
    templates = load(args.input, args.mode)
    effects = [(0,0.)]+[(pc,s) for pc in (1,5) for s in (.35,.65,1.)]
    jobs = [(templates,a,n,pc,s,args) for a in templates for n in args.sizes for pc,s in effects]
    with args.out.open("x", newline="") as stream, ThreadPoolExecutor(args.workers) as pool:
        writer = csv.writer(stream)
        writer.writerow("mode seed permutations arm patients pc shift_sd detections replicates power wilson_low wilson_high".split())
        for i,row in enumerate(pool.map(scenario,jobs),1):
            writer.writerow((args.mode,args.seed,args.perms,*row))
            stream.flush()
            print(f"{i}/{len(jobs)} scenarios written",flush=True)


if __name__ == "__main__":
    main()
