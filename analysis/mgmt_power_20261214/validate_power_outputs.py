"""Audit saved simulation arrays, exact confirmation bounds and error spending."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import beta, binom

import mgmt_power_followup as study


def validate(root):
    manifest = json.loads((root / "manifest.json").read_text())
    assert hashlib.sha256(Path(study.__file__).read_bytes()).hexdigest() == manifest["runner_sha256"]
    counts = Counter()
    cohorts = Counter()
    confirmations = []
    invariance_error = 0.0
    shift_error = 0.0
    for phase in ("replicates", "confirmation", "sensitivity_confirmation"):
        for path in sorted((root / phase).glob("*.npz")):
            record_path = path.with_suffix(".json")
            assert record_path.exists(), ("Incomplete saved condition", str(path))
            record = json.loads(record_path.read_text())
            with np.load(path, allow_pickle=False) as saved:
                job = json.loads(str(saved["job"]))
                p = saved["pvalues"]
                mmd = saved["mmd2"]
                sd = saved["fold_summaries"]
                assert str(saved["signature"]) == manifest["signature"]
                assert len(p) == record["replicates"]
                assert sd.shape == (len(p), 5, 8)
                assert np.isfinite(p).all() and np.isfinite(mmd).all() and np.isfinite(sd).all()
                assert ((p >= .001) & (p <= 1.)).all()
                assert np.max(np.abs(p * 1000 - np.rint(p * 1000))) < 1e-9
                assert (sd[:, :, :5] > 0).all()
                assert np.count_nonzero(p <= study.SETTINGS["alpha_per_arm"]) == record["detections"]
                assert abs(record["power"] - record["detections"] / len(p)) < 1e-14
                invariance_error = max(invariance_error, float(np.max(np.abs(sd[:, :, 3] - sd[:, :, 4]))))
                shift_error = max(shift_error, float(np.max(np.abs(sd[:, :, 6] - sd[:, :, 5] - job["shift"]))))
            counts[(phase, record["mode"], "null" if record["shift"] == 0 else "power")] += 1
            cohorts[phase] += record["replicates"]
            if phase != "replicates":
                assert record["replicates"] == 5000
                k, n, error = record["detections"], record["replicates"], record["mc_error_spent"]
                lower = float(beta.ppf(error, k, n-k+1)) if k else 0.
                actual = record.get("simultaneous_mc_lower", record.get("protected_mc_lower"))
                assert abs(lower - actual) < 1e-12
                # Independent binomial-tail verification of exact bound inversion.
                assert (lower >= .8) == (binom.sf(k-1, n, .8) <= error)
                assert record["confirmed_sufficient"] == (lower >= .8)
                confirmations.append(record)
    assert invariance_error < 1e-10
    assert shift_error < 1e-10
    primary = [r for r in confirmations if r["mode"] == "empirical"]
    sensitivity = [r for r in confirmations if r["mode"] != "empirical"]
    primary_spent = sum(r["mc_error_spent"] for r in primary)
    remaining = .05 - primary_spent
    for record in sensitivity:
        assert abs(record["mc_error_spent"] - remaining / (24 * 2**record["round"])) < 1e-14
    spent = sum(r["mc_error_spent"] for r in confirmations)
    assert spent <= .05
    passed = [r for r in confirmations if r["confirmed_sufficient"]]
    assert len(passed) == len({(r["mode"], r["arm"], r["pc"], r["shift"]) for r in passed})
    assert len(passed) == 36, 'All 12 primary and 24 sensitivity confirmations must finish'
    assert len(list((root/'replicates').glob('*.json'))) == 234, 'Frozen discovery/null grid incomplete'
    nulls = study.calibration(root)
    assert not any(r["inflation_flag"] for r in nulls)
    return {"status": "PASS", "main_protocol_signature": manifest["signature"],
            "condition_counts": {"/".join(k): v for k, v in sorted(counts.items())},
            "cohorts_by_phase": dict(cohorts), "all_saved_cohorts": sum(cohorts.values()),
            "confirmed_scenarios": len(passed), "confirmation_attempts": len(confirmations),
            "monte_carlo_error_spent_including_failed_checks": spent,
            "max_within_class_sd_invariance_error": invariance_error,
            "max_standardized_shift_identity_error": shift_error,
            "null_inflation_flags": 0,
            "scope": "Saved-array integrity, numerical identities, complete confirmation counts and exact Monte Carlo bounds. Biological MGMT effect and image/encoder provenance are not validated."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    result = validate(args.results)
    study.atomic_json(args.results / "validation.json", result)
    print(json.dumps(result, indent=2))
