MGMT conditional power follow-up, version 2

This analysis measures the probability that a five-fold MMD test detects a deliberately injected difference in frozen patient embeddings. It does not estimate the true biological MGMT effect, the number of patients required to train a neural network, or the number needed to achieve a particular classifier AUROC. No neural network is trained, no new images are encoded, and no GPU is used.

The input is the existing `mgmt-sd-table-inputs.zip`: five arrays of 149 patient vectors per tissue selection, 768 features per vector, the patient-level labels and fold indicators, the previous aggregate results, and an export receipt. All 11 receipt hashes and byte counts are verified. The 149 TCGA patients comprise 63 methylated and 86 unmethylated patients; the held-out folds are disjoint and contain 31, 30, 29, 29, and 30 patients.

The scope is the original 149 TCGA patients only. These patients have already influenced training, validation and analysis choices. Observed effects are internal, conditional descriptions; independent confirmation of the true MGMT image effect is not available from repeatedly reusing this cohort.

Original source was subsequently recovered in the user-supplied inline scripts. The exact pasted bytes are preserved in `original/recovered_inline_scripts.txt`; runnable copies of the two original shell blocks are adjacent. Block 1 creates the fold-specific patient vectors and checks patient partitions and normalization references. Block 2 computes observed MMD, mutual information, learning curves, predictions, and the original power simulations. Do not run either original shell block just to inspect it: block 1 reads full tile caches, and block 2 reruns all the original analyses.

`replay_original_power.py` loads only the original numeric functions and replays the power portion on saved patient arrays. All 56 seeded detection counts reproduced exactly; all 12 observed fold/combined MMD statistics and p-values also reproduced exactly. The report is `results/original_replay/verification.json`. This establishes a numerical match under the recorded replay environment, rather than just a matching filename or output schema.

The calibrated follow-up remains separately specified. The original study recomputed the median-distance kernel bandwidth from each simulated cohort after injection, used un-oriented SVD loadings, 200 cohorts, 199 permutations, and scenario-index seeds. The follow-up freezes bandwidth from training patients, fixes each PC sign, uses 2,000 discovery cohorts and 999 permutations, and has independent 5,000-cohort confirmations. Do not substitute one study's counts or intervals into the other's figures. The recovered original and the follow-up share training-only PCA/donor pools, the same types of standardized class translations, and weighted five-fold unbiased MMD statistics.

The runner and `manifest.json` are frozen to preserve checkpoint identity. Their `original_simulator_recovered: false` flag describes the knowledge available at protocol registration, before source recovery; `source_recovery.json` records the subsequent discovery and replay. No teammate information-analysis pipeline is used. Numerical tests now compare the statistic with the recovered original and independent explicit sums.

The primary protocol was fixed before the null-calibration simulations:

- Within each original training fold and tissue selection, center the 768-dimensional vectors without feature standardization, fit PCA, and record PC1 and PC5. Fix the sign so the largest absolute loading is positive. The SD scale uses the training PC scores with denominator n-1.
- Use a Gaussian kernel on all 768 features, `K(x,y)=exp(-||x-y||^2/h)`, where `h` is the median strictly positive squared distance between training observations. This bandwidth is fixed independently of evaluation labels. PCA defines the injected direction, not a dimensionality reduction of the MMD test.
- For every simulated evaluation fold, draw both classes independently with replacement from the same label-pooled training-patient distribution. This makes the zero-shift null genuinely exchangeable; the original observed MGMT differences are not carried into the null.
- Translate one simulated class by `delta * training_score_SD * PC_loading`, with delta in {0.35, 0.65, 1.0}. Within-class SD does not change under a constant translation. The pooled SD can change. Before/after SDs and realized class mean gaps are saved for each simulated fold and cohort.
- Allocate the total simulated cohort across five evaluation folds by the original held-out proportions, using largest-remainder rounding. Preserve each fold's original class fraction up to rounding. At N=149 this reproduces the original fold and class counts exactly.
- Compute unbiased MMD squared in each evaluation fold and combine the five statistics with evaluation-fold-size weights. Independently permute class membership within each fold 999 times. Use `(1 + exceedances)/(999 + 1)`, counting ties conservatively with tolerance 1e-12. The per-arm threshold is 0.025, corresponding to Bonferroni control at 0.05 for the two tissue selections.
- Check zero-shift rejection frequencies using 5,000 simulated cohorts per primary calibration condition. Calibration flags use one-sided exact binomial tests for inflation above 0.025 and Holm correction across the calibration conditions reported together. Null results do not tune the bandwidth or rejection threshold.
- Estimate alternative-scenario power from 2,000 simulated cohorts per condition. Report pointwise two-sided 95% Wilson intervals. The planning criterion requires the lower interval bound to reach 0.80.
- Start at N={149,200,300,500}, extend failing curves through the prespecified grid {750,1000,1500,2000,3000,4000}, and refine the crossing bracket to 25-patient resolution. A bracket is a pair of tested grid points, not a confidence interval for a biological recruitment requirement. All points already passing at N=149 are reported as at most 149, not as a proven minimum of 149.

Two sensitivity scenarios are evaluated around the primary crossing brackets:

- `site_balanced`: each available TCGA tissue-source site has equal donor probability within a training fold; patients are equiprobable within their site. This changes donor-population composition while retaining the original PCA axes, SD units, and kernel bandwidth. It is a hypothetical case-mix sensitivity, not evidence that hospital confounding has been eliminated from the real labels.
- `bootstrap_refit`: draw one multinomial bootstrap of the 149 donor identities per simulated cohort, restrict it to each original training fold, refit PCA and bandwidth, and sample the simulated classes from that resampled training distribution. The bootstrap is shared across folds to retain overlapping-donor structure. Averaging rejection over this mechanism is a sensitivity calculation over empirical donor populations; its Monte Carlo interval is not a confidence interval for true population power.

Both sensitivity mechanisms retain the supplied image normalization and frozen embeddings. Refitting the original image normalization or encoder on new patients is outside this analysis. Sensitivity null checks are run independently of their power simulations. If the initial sensitivity points do not bracket the power threshold, the result must be identified as unbracketed or extended explicitly rather than extrapolated silently.

Independent Monte Carlo confirmation was registered in `confirmation_protocol.json` before the final discovery crossings were selected. For each of the 12 primary tissue/PC/effect curves, the first candidate satisfying the discovery criterion is evaluated using 5,000 fresh cohorts with disjoint replicate-seed indices. A one-sided exact Clopper-Pearson lower bound must reach 0.80. In confirmation round j, the error budget is .05/(12*2**j), with at most four rounds. A failed candidate is increased by 25 patients and evaluated on another fresh stream. The sum of these conditional error budgets is below .05 across all 12 recommendations and attempts. This protects sufficient-N claims against Monte Carlo selection noise; it does not confer 95% coverage for a true biological recruitment number. It can recommend a larger N than the pointwise discovery bracket. The independent confirmation is run with `python confirm_power_thresholds.py --archive INPUT.zip --out RESULTS` before final summarization.

All 12 primary confirmations were then closed before registration of `sensitivity_confirmation_protocol.json`. Their 14 attempts, including the two failures, consumed 0.027083333333333334 of the 0.05 Monte Carlo error budget. Fresh checks of the 24 sensitivity scenarios use only the remaining 0.02291666666666667, spending `remaining/(24*2**round)` per attempt for at most four rounds. A candidate above the failing sensitivity grid points is chosen by the registered rule, and a failure increases N by at least 25 before another fresh check. Seed indices begin at 2,000,000, disjoint from discovery and primary confirmations. Exact one-sided lower bounds must again reach 0.80 after 5,000 cohorts. Charging every attempted check keeps the combined primary/sensitivity Monte Carlo overstatement probability below 0.05. These are conditional sufficient tested sizes, not estimates of the minimum N or biological recruitment confidence intervals. A range across assumptions describes sensitivity to those assumptions.

Each replicate has a reproducible NumPy PCG64 stream derived from the base seed, population mode, tissue selection, PC, shift, total N, and replicate index. This permits exact restart prefixes. Compressed duplicate-donor calculations are algebraically identical to full observation-level MMD; duplicate observations retain their distinct diagonal corrections. Eight tests check independent explicit sums, agreement with the recovered original MMD function, shift geometry, within-class SD invariance, duplicate compression, exact small-sample permutation level, cohort allocation, and restart seeds.

Run the following stages in order, supplying the same archive and output directory throughout:

```
python mgmt_power_followup.py --archive INPUT.zip --out RESULTS prepare
python confirm_power_thresholds.py --archive INPUT.zip --out RESULTS --register-only
python mgmt_power_followup.py --archive INPUT.zip --out RESULTS null
python mgmt_power_followup.py --archive INPUT.zip --out RESULTS power
python mgmt_power_followup.py --archive INPUT.zip --out RESULTS refine
python confirm_power_thresholds.py --archive INPUT.zip --out RESULTS
python confirm_population_sensitivity.py --archive INPUT.zip --out RESULTS --register-only
python mgmt_power_followup.py --archive INPUT.zip --out RESULTS sensitivity
python confirm_population_sensitivity.py --archive INPUT.zip --out RESULTS
python summarize_power_followup.py RESULTS
python validate_power_outputs.py RESULTS
```

The exact executed job definitions are retained with each replicate array. The final run also includes primary zero-effect checks at N=2,000. Its registered confirmation files record the chronology and source hashes; they must be retained when replaying or resuming this run.

The runner uses three CPU workers and one BLAS thread per worker by default. Every 100 cohorts it saves a checkpoint; completed conditions are skipped, and interrupted conditions continue from their saved replicate index. Input, source, and scientific-settings hashes must match. Every condition records its actual completed replicate count. A wall-time limit can stop an individual stage safely; incomplete conditions are not equivalent to a completed protocol.

Important outputs:

- `manifest.json`, `environment.json`, and `team_repository_audit.json`: scientific assumptions, input/source identities, software versions, and repository provenance.
- `power_results.csv`: one row per completed condition with rejection count, replicate count, power, Monte Carlo interval, median permutation p-value, and median MMD squared. These p-values and MMD values are simulation summaries, not observed-data evidence of MGMT signal.
- `calibration.csv`: zero-effect rejection rates, intervals, and inflation checks.
- `sample_size_ranges.csv`: tested threshold brackets and sensitivity results. A blank crossing is not evidence of no effect; it means the criterion was not reached in the tested range.
- `original_sample_statistics.csv`: original sample SDs and descriptive held-out class differences under the stated PCA convention.
- `replicates/*.npz`: every cohort's p-value, observed MMD squared, and five-fold before/after score-SD summaries. Draws and permutations can be regenerated from the source, original arrays, software versions, and replicate seeds.
- `MGMT_calibrated_power_149_500.*`, `MGMT_calibrated_power_extended.*`, `MGMT_null_calibration.*`, and `MGMT_power_sensitivity_065.*`: figures, using the label Source tissue consistently.
- `MGMT_power_ranges_overleaf.tex`: a numerical appendix table; it contains no new narrative manuscript section.
- `independent_confirmation.csv`, `confirmed_sample_sizes.csv`, and `MGMT_confirmed_sample_sizes_overleaf.tex`: independent simulation checks and sufficient cohort sizes with familywise protection against Monte Carlo overstatement.
- `sensitivity_independent_confirmation.csv`, `confirmed_scenario_ranges.csv`, and `MGMT_population_sensitivity_overleaf.tex`: fresh confirmation under the two population sensitivities and ranges across the three assumptions.
- `MGMT_power_followup_all_replicates.npz`: exact input archive bytes, Python source, scientific records and tables, and every saved cohort's p-value, MMD squared and SD diagnostics. It includes failed confirmation attempts. This is the reproducibility archive, not a new set of independent observed patients.
- `validation.json`: checks of saved replicate integrity, exact bound inversion, error spending, shift/SD identities and null calibration.

References for the test and simulation principles:

Gretton et al. (2012), A Kernel Two-Sample Test, JMLR 13:723-773. https://jmlr.org/papers/v13/gretton12a.html

Phipson and Smyth (2010), Permutation P-values Should Never Be Zero, Statistical Applications in Genetics and Molecular Biology 9(1). https://doi.org/10.2202/1544-6115.1585

Morris, White and Crowther (2019), Using simulation studies to evaluate statistical methods, Statistics in Medicine 38:2074-2102. https://doi.org/10.1002/sim.8086

Observed TCGA effects

`describe_tcga_effect.py` reports each original fold-training PC score SD and the held-out methylated-minus-unmethylated mean gap in that SD scale. Its patient-weighted summary is based on 149 unique held-out patient observations. The 10,000-draw class-stratified bootstrap keeps the fold representations and PCA fixed. These approximate intervals exclude uncertainty from refitting and analysis selection; overlapping training sets also prevent treating them as independent confirmation. Fold PC directions can rotate, and signed fold gaps can cancel. Do not select an assumed effect or a recruitment number by rounding a noisy observed gap to the nearest simulated shift. Original observed MMD and MI results are retained unchanged alongside these descriptive summaries.

Run from this directory:

```bash
python replay_original_power.py --archive INPUT.zip --out RESULTS/original_replay
python describe_tcga_effect.py --archive INPUT.zip --out RESULTS/observed_tcga
MGMT_POWER_ARCHIVE=INPUT.zip python -m unittest test_mgmt_power_followup -v
```

No CPTAC or newly recruited patients are included in these results. No neural model was trained and no new image encoding was performed. Establishing the true effect in independent patients remains a separate validation task.

Original SD table

`original_sd_diagnostics.py` replays the donor and permutation random-number calls from the recovered original generator. It computes SD before/after within the same simulated cohorts, without recomputing MMD. Its power column is the original archived power, already independently reproduced exactly. The pooled SD combines the two simulated classes within each evaluation fold; a constant translation leaves each class SD unchanged while changing pooled dispersion. Reported SDs average fold-level values across the original 200 seeded cohorts, not scores projected onto one common global PCA axis. `results/original_replay/original_sd_and_power_overleaf.tex` gives the N=149 table; the CSV also contains N=200,300,500. This corrects the earlier unavailable-draw limitation now that exact source and seeds are recovered.

```bash
python original_sd_diagnostics.py --archive INPUT.zip --out RESULTS/original_replay
```

The publication branch is `feat/mgmt-calibrated-power-20261214`, with this material under `alternative_models/mgmt_power_20261214`. Publishing the branch does not merge it into main or start any training job.

Reproducibility data

Patient embeddings and individual simulation arrays are excluded from Git. The separately retained `MGMT_power_followup_all_replicates.npz` contains the exact original input archive bytes, all simulation checkpoints, original SD diagnostics, and the scripts/records needed to reconstruct the results. To recover the original archive without changing its hash:

```python
from pathlib import Path
import numpy as np
with np.load("MGMT_power_followup_all_replicates.npz", allow_pickle=False) as saved:
    Path("INPUT.zip").write_bytes(saved["original_input_zip_bytes"].tobytes())
```

Published figures consistently use “Source tissue” and “Tumor-selected tissue.” Original code/data keys `qc_source` and `tumor_roi` are retained for reproducibility. Numerical TeX tables are supplied for the appendix; no manuscript body text has been edited.

CPTAC export (subsequent preparation; not part of the completed TCGA results)

`export_cptac_for_power.py` is a standalone NumPy/standard-library script for the user's RunAI filesystem. Upload it into `/workspace/persist/crivas4-microscopy` and run it with the existing training-environment Python. It writes only a fresh directory and verified ZIP under `experiments/alternative-models/cptac-power-export`; it does not change jobs, source data, caches or checkpoints.

The original CV cache builder explicitly excluded CPTAC. The exporter therefore inventories existing patient arrays and CPTAC-containing caches. Existing patient arrays remain unverified candidates until their provenance is reviewed. Original-format caches are pooled only when their recorded encoder weights, preprocessing and Macenko target/reference match a valid TCGA reference cache; each pooled patient file must pass its recorded SHA256 and structural checks. TCGA reference checks include a checksum-verified patient mean probe against the original saved patient array, not a complete re-audit of every tile. Pooled caches are exported under the generic key `embeddings`, without guessing whether they represent source tissue, tumor selection or a capped sample. Tissue coverage and prior exposure still require review.

If compatible vectors are absent, the same script produces a diagnostic archive containing cache/provenance inventory and errors. This does not run new encoding, fit normalization, train a model, request a GPU or certify CPTAC as untouched. Known earlier mixed-cohort split files are included when present. Only after inspecting the archive can external replication be planned accurately.

```bash
/workspace/persist/crivas4-microscopy/alternative-models-training-env/bin/python \
  /workspace/persist/crivas4-microscopy/export_cptac_for_power.py
```

Four synthetic-fixture integration tests cover pooled patient means and labels, checksum corruption, incompatible normalization, archive checksums, and explicit unverified-candidate handling. They do not validate actual CPTAC files.

Archived companion scripts

`original/mgmt_fivefold_figures.py` is the original figure/learning-curve script, preserved unchanged. `original/export_sd_inputs_runai.py`, when present, is the earlier small-input export helper. `reconstructions/mgmt_pca_shift.py` is the later new/reconstructed simulator and is explicitly separate from the numerically reproduced original. None of these companion files is executed by the calibrated follow-up.
