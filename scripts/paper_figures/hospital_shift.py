"""Table 10: the methylated minus unmethylated difference along PC1, raw and within hospital.

For each encoder: the patient means of the frozen tile embeddings (the 149 TCGA patients of the
signal analysis), z-scored per feature; PC1 of all patients (signed so its largest loading is positive), its score scaled to unit SD (n - 1);
then the methylation coefficient of an OLS fit of that score without and with hospital (tissue
source site) indicators, each with a classical t 95% interval. Hospital mix = raw - within.

python scripts/paper_figures/hospital_shift.py \
    --encoder H0-mini=../embeddings/h0-mini_ab_qc-v5_cap1000 \
    --encoder "Swin V2-T=../embeddings/swin_v2_t_ab_qc-v5_cap1000" \
    --encoder "ConvNeXt V2-T=../embeddings/convnext_v2_t_ab_qc-v5_cap1000" \
    --out logs/signal/hospital_shift.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "data_prep")]
from training import probe, signal_check  # noqa: E402  pylint: disable=wrong-import-position


def pc1_score(means):
    """PC1 score of z-scored features (largest loading positive), scaled to unit sample SD."""
    z = (means - means.mean(axis=0)) / means.std(axis=0)
    _, _, vt = np.linalg.svd(z - z.mean(axis=0), full_matrices=False)
    loading = vt[0] * np.sign(vt[0][np.argmax(np.abs(vt[0]))])
    score = z @ loading
    return score / score.std(ddof=1)


def methylation_effect(score, y, hospitals=None):
    """(coefficient, low, high) of the methylation indicator in an OLS fit of the score."""
    columns = [np.ones_like(score), y.astype(float)]
    if hospitals is not None:
        dummies = pd.get_dummies(pd.Series(hospitals), drop_first=True, dtype=float)
        columns += [dummies[c].to_numpy() for c in dummies]
    x = np.column_stack(columns)
    beta, _, _, _ = np.linalg.lstsq(x, score, rcond=None)
    residual = score - x @ beta
    dof = len(score) - x.shape[1]
    sigma2 = residual @ residual / dof
    se = np.sqrt(sigma2 * np.linalg.inv(x.T @ x)[1, 1])
    half = stats.t.ppf(0.975, dof) * se
    return beta[1], beta[1] - half, beta[1] + half


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--encoder", action="append", required=True, metavar="NAME=DIR",
                        help="encoder name and its embedding folder (repeat)")
    parser.add_argument("--out", required=True, help="CSV to write")
    args = parser.parse_args()
    labels, folds_csv = probe.labels_from_config()
    rows = []
    for item in args.encoder:
        name, folder = item.split("=", 1)
        _, means, y, hospitals, _, _ = signal_check.cohort(
            [Path(folder).expanduser()], folds_csv, labels, "TCGA")
        score = pc1_score(np.asarray(means, dtype=float))
        raw = methylation_effect(score, y)
        within = methylation_effect(score, y, hospitals)
        rows.append({"encoder": name, "patients": len(y), "methylated": int(y.sum()),
                     "hospitals": len(set(hospitals)),
                     "raw": raw[0], "raw_low": raw[1], "raw_high": raw[2],
                     "within": within[0], "within_low": within[1], "within_high": within[2],
                     "hospital_mix": raw[0] - within[0]})
    table = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False, float_format="%.4f")
    print(table.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
