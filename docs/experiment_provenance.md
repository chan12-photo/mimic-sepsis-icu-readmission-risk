# Experiment provenance and notebook review

Review date: 2026-10-11. Only the two explicitly supplied notebooks were inspected, as source and selected aggregate outputs. Neither was executed; referenced data files and patient-level tables were not inspected or copied. Original notebooks remain private. Statements and checklists inside them are historical project context, not instructions for this repository.

## Which results belong together?

| Source | Experiment | Evidence | Reporting limit |
|---|---|---|---|
| Team final presentation PDF and slide details | Final 72-hour same-admission ICU readmission / in-hospital death | Historical calibrated LR AUROC 0.713, AUPRC 0.265, Brier 0.069 | Shared team results, not a rerun of corrected public code |
| `main.ipynb`, v4/v5 | Exploratory 30-day readmission | Grouped splitting, OOF ensemble/calibration, saved aggregate metrics, bootstrap code | Holdout also informed final candidate selection |
| `xgboost_72h.ipynb` | Separate 72-hour XGBoost exploration | Discharge-centered features, grouped validation, calibration, threshold analysis, ablation | Different label/feature construction; saved outputs do not consistently match current source |
| Current public scripts | Corrected 72-hour pipeline | Executable code and synthetic regression tests | No authorized real-data rerun; historical scores are not results of this version |

## 30-day notebook

Stored selected-model results:

| Version | AUROC | Average precision | Brier |
|---|---:|---:|---:|
| v4 weighted OOF ensemble + Platt | 0.700113 | 0.105190 | 0.045320 |
| v5 weighted OOF ensemble + Platt | 0.723338 | 0.117484 | 0.045031 |

The comparison checks identical holdout labels and stay order. Ensemble weights and calibrators use training OOF predictions. However, STEP 22 selects the v4 candidate using holdout average precision/Brier; STEP 33-2 selects the v5 candidate using holdout average precision. The change is exploratory, not an untouched-test estimate of improvement. Bootstrap resamples rows rather than patient clusters, which matters if patients contribute multiple rows.

Auxiliary mortality models retain AUROC 1.0 after stricter filtering. This supports describing an investigation of suspected leakage, not a verified resolution or successful mortality model. These scores are excluded from the performance table. The notebook does not independently establish sole authorship; the README distinguishes individual experiments and shared team work.

## 72-hour notebook: adoption decisions

### Adopted or retained

- **Prediction anchor:** the public SQL already uses discharge-centered windows and clips treatments at discharge. Invalid index time order and death/discharge before the prediction anchor now make the label unusable.
- **Patient separation:** outer evaluation and inner calibration keep patients together. Missing IDs, patient overlap, incomplete OOF coverage and single-class folds fail explicitly.
- **Class weighting:** each XGBoost training fold computes its own class weight, without validation prevalence.
- **Alert burden:** a fixed threshold grid produces aggregate OOF precision, recall and confusion counts. No best cutoff is selected from those outcomes.
- **Calibration diagnostics:** mean risk, observed prevalence, Brier and explicitly defined ECE bins. Equal scores stay together. Arbitrary decision scores are never min-max scaled into probabilities.

### Not adopted

- **Headline scores:** stored raw XGBoost AUROC 0.906266 / average precision 0.450289 are not comparable with the team results. STEP 14 source adds ECE/MCE, but stored tables omit them. STEP 17 source produces `holdout_roc_auc` and CV columns, while its stored table uses `roc_auc` without CV columns. An authorized clean rerun is needed to bind scores to the current source. These scores are not promoted as headline performance.
- **Cohort-only next-stay lookup:** shifting rows within `subject_id` can miss returns absent from the supplied cohort and include later admissions. Public SQL searches all ICU stays within the index admission.
- **Mortality/time-window fallbacks:** a hospital mortality flag cannot establish death within 72 hours. Using all records when timestamps are absent cannot guarantee pre-discharge availability. These fallbacks are excluded.
- **Global follow-up cutoff:** the maximum date across patients cannot establish an individual patient's follow-up. The public endpoint is explicitly limited to the same hospitalization.
- **Holdout-derived thresholds:** choosing a cutoff to meet holdout recall is exploratory. Rounding the cutoff before reapplying it can change confusion counts. Public outputs use fixed full-precision thresholds without a deployment recommendation.
- **Leakage-free ablation claims:** similar BASE/STRICT scores or clean-looking top feature names cannot establish absence of leakage.
- **Infection-source subgroup claims:** the stored log says analysis was skipped because the source column was absent. No subgroup-validation claim is added.
- **Unverified features/SHAP claims:** new slopes, clinical cutoffs and keyword-based treatments are not added without definition checks and a new authorized evaluation. Built-in feature importance is not labeled as SHAP.

## Remaining limits

These changes improve software checks and reporting accuracy. They do not establish better real-data performance, unbiased feature development, complete outcome ascertainment, clinical validation or individual ownership of all team code. Corrected extraction can change cohort sizes and labels; grouped calibration can change predictions. New performance claims require authorized reruns and independent evaluation.
