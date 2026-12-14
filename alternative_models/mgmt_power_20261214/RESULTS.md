Completed results (149 TCGA patients only)

Original recovery: all 56 power detection counts and all 12 observed MMD statistics/p-values reproduced exactly.
Follow-up: 694,000 saved simulation cohorts; 74 null-check scenarios / 184,000 zero-effect cohorts; 36 sufficient-N confirmations completed in 38 fresh-cohort attempts.
No Holm-adjusted null-inflation flags. Saved-array audit PASS; eight mathematical/input tests PASS. No neural training or new image encoding.

Tested sufficient N ranges across the three donor-population assumptions:

| Tissue | PC | Shift (SD) | Sufficient N range |
|---|---|---|---|
| Source tissue | PC1 | 0.35 | 900–1000 |
| Source tissue | PC1 | 0.65 | 275–275 |
| Source tissue | PC1 | 1.00 | 149–149 |
| Source tissue | PC5 | 0.35 | 1850–2100 |
| Source tissue | PC5 | 0.65 | 550–625 |
| Source tissue | PC5 | 1.00 | 225–275 |
| Tumor-selected tissue | PC1 | 0.35 | 850–975 |
| Tumor-selected tissue | PC1 | 0.65 | 250–300 |
| Tumor-selected tissue | PC1 | 1.00 | 149–149 |
| Tumor-selected tissue | PC5 | 0.35 | 1775–1975 |
| Tumor-selected tissue | PC5 | 0.65 | 525–600 |
| Tumor-selected tissue | PC5 | 1.00 | 225–275 |

These ranges describe sufficient tested sizes, not proven minima or recruitment confidence intervals. N=149 is the smallest tested cohort. Each confirmation used 5,000 fresh simulated cohorts and an exact one-sided lower bound >=.80; combined Monte Carlo error spending, including failures, was 0.03854166666666667 < .05.

The original generator recomputed bandwidth per simulated cohort; the separately calibrated follow-up fixes training bandwidth and PC sign. Figures and tables must retain their study labels.

Observed held-out TCGA PC gaps have conditional bootstrap intervals including zero, and original adjusted MMD/MI p-values equal 1. These results do not establish absence of a biological effect. All 149 patients have prior use; no independent confirmation or reliable final recruitment count is established.

The SD table uses replayed original donor/permutation streams. Within-class SD is unchanged by constant translation; pooled SD changes. The plot labels consistently use Source tissue.

GitHub publication is deferred pending review. No manuscript body text was edited.
