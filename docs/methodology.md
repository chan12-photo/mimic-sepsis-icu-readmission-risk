# Methodology

## Cohort

`src/data/extract_bigquery_mimic.py` queries MIMIC-IV v3.1 on BigQuery. The index stay is an adult patient's (age 18 or older) first ICU stay that meets the MIMIC-IV derived Sepsis-3 definition within each hospital admission.

### Historical label query and current correction

The team results (31,174 candidate stays; 26,902 modeled discharges) used the label query preserved in commit `8805d4f`. That query selected the admission's second ICU stay overall as the next stay. When sepsis first occurred on a later ICU stay, the index stay could be compared with itself or an earlier stay and dropped. The historical modeled cohort therefore effectively covered first ICU stays of an admission.

The current query searches **all ICU stays**, not just sepsis stays, within the same admission. It selects the earliest stay starting at or after index ICU discharge, excludes the index stay itself, and resolves equal start times by `stay_id`. Overlapping stays that began before discharge are not eligible returns. Index stays without an eligible later stay remain in the cohort with a negative readmission label, subject to the exclusions below.

A row gets no label if death occurred at or before index discharge, the index ICU times are missing/reversed, or hospital discharge precedes index ICU discharge. The extraction pipeline drops unlabeled rows before modeling. The corrected query includes `label_definition = post_discharge_next_icu_v2` in the modeling table, and the modeling summary preserves this provenance. Older inputs without this field are marked `legacy_or_unspecified`.

These changes require a new authorized extraction and evaluation. Historical cohort sizes and model scores have not been recomputed for this definition.

## Outcome

The outcome is a composite: ICU readmission or in-hospital death within 72 hours of index ICU discharge.

- **Readmission.** The next eligible ICU stay in the same admission starts at or after discharge and no later than exactly 72 hours later. Direct datetime comparison includes the exact boundary but excludes even one second after it:

  ```sql
  next_icu_intime >= index_icu_outtime
  AND next_icu_intime <= DATETIME_ADD(index_icu_outtime, INTERVAL 72 HOUR)
  ```

  The historical query used integer-minute differences. The corrected query avoids rounding a stay just beyond 72 hours into the outcome window.
- **Death.** `admissions.deathtime` must be strictly after ICU discharge and at or before 72 hours afterward. A hospital mortality flag alone cannot establish this interval and is not a substitute for the timestamp.

Deaths after hospital discharge and ICU returns in a later hospital admission are outside this outcome. Patients discharged alive from hospital within 72 hours with no observed event are labeled negative. This describes events observed within the index hospitalization, not complete 72-hour follow-up across institutions.

## Heuristic flags (kept out of the features)

| Flag | Rule |
|---|---|
| `possible_transfer_continuation_flag` | The next ICU stay starts within ±6 hours of index discharge. Gaps of 0 to 6 hours count as events in the composite label, and many are likely ICU-to-ICU transfers. |
| `possible_planned_readmission_flag` | The next ICU stay starts within 24 hours, with a procedure event, an ICD procedure, or a service change near the re-entry time. |
| `observation_issue_flag` | Any of: ICU death, hospital discharge within 72 hours, death within 72 hours, or a ±6-hour transfer. |

The modeling script reports counts with and without these flags. The team's separate sensitivity models showed that most of the signal comes from deaths and flagged returns (see the README).

### How much of the outcome is affected

Both figures come from [`label_summary.csv`](../reports/tables/label_summary.csv), which matches the team's final run (26,902 rows, 2,207 events).

- **Planned or transfer-like returns.** Every row with either flag is a readmission, and the flags can overlap. Of 1,744 readmissions, 903 carry the planned flag and 533 the transfer flag, so at least 903 (52%) carry one. The team's 3.04% prevalence without flagged returns implies about 930 to 960 flagged readmissions (53% to 55%), depending on whether they were relabeled or removed. The flags are heuristics: a procedure near re-entry can also mean an emergency return, so they may mark too many returns as planned.
- **Incomplete follow-up.** `observation_issue_flag` marks 10,407 rows. Removing at most 526 deaths and 533 transfer-like returns leaves at least 9,348 rows (35%) that were flagged only because the patient left the hospital alive within 72 hours. They are labeled negative unless a return was recorded first.

## Features

Nearly all features come from the 24 hours before ICU discharge. Two can be earlier in the stay: `sepsis3_sofa_score`, which is the SOFA score at Sepsis-3 onset, and `urine_output_last_value`, which is the last urine-output record of the stay. No feature uses data after discharge. Some 48-hour versions are extracted but not used.

| Family | Contents |
|---|---|
| Baseline (58) | age, gender, Sepsis-3 SOFA score, mean/min/max/last of seven vital signs, and mean/extreme/last of nine common labs |
| Marker (57), severity | SOFA components and their change, GCS |
| Marker (57), high-risk labs | lactate, pH, PaO2, PaCO2, bilirubin, INR, PTT |
| Marker (57), treatment intensity | vasopressor and ventilation hours, RRT, antibiotics, fluids, urine output |
| Marker (57), measurement process | measured and missing flags, measurement counts |

Interval treatments such as fluids, vasopressors, and ventilation are cut at the discharge time.

### Age and fluid corrections

The extraction SQL up to commit `c5694f0` defined two inputs incorrectly:

- **Age.** It used `patients.anchor_age`, the age in `anchor_year`, as the age at admission. Patients admitted in later years were recorded as too young, and the adult filter used the same value. Age is now `anchor_age + admission year - anchor_year`, following the MIMIC-IV [age concept](https://github.com/MIT-LCP/mimic-code/blob/main/mimic-iv/concepts/demographics/age.sql).
- **Fluid input.** It summed `inputevents.totalamount`, the volume of the bag, instead of `amount`, the volume given in that row. Each rate change adds a row that repeats the bag volume, so a 1,000 mL bag with two rate changes counted as 3,000 mL. The query now sums `amount`, converts litres to millilitres, and skips additives in non-volume units ([column definitions](https://mimic.mit.edu/docs/iv/modules/icu/inputevents.html)).

Both `age` and `fluid_input_total_24h` are model features. The published schema summary lists 73 distinct ages, which is consistent with uncorrected `anchor_age` values (18 to 89, and 91). The team results should therefore be read as using the earlier definitions. The size and direction of the effect on the metrics are unknown without a new authorized extraction.

## Validation

`src/models/run_marker_aware.py` uses `StratifiedGroupKFold(subject_id)` with 5 folds. Imputation (median, with missing indicators) and scaling are fit inside each fold. XGBoost's `scale_pos_weight` is also computed from each outer training fold. The sigmoid calibration folds for calibrated models are constructed inside each outer training fold and keep each `subject_id` together. The public entry point fails if `subject_id` is missing rather than silently switching to row-level validation.

The current feature list is fixed at 115 columns and missing required columns cause an error. Historical feature development used team EDA and outcome-group comparisons, so fixing the list now does not remove potential feature-selection bias. The current group-comparison output is descriptive only. Unknown or missing outcome labels are rejected rather than filled with zero. Both outer and calibration folds are checked for patient separation, both outcome classes, and exactly one validation prediction per row.

The reported team results used a stratified split. The team checked a patient-grouped split and found a difference of at most 0.004.

## Additional evaluation outputs

The additional evaluation ideas were reviewed against `xgboost_72h.ipynb`; see [experiment provenance](experiment_provenance.md) for what was adopted and excluded.

- `exp1_1_fold_metrics.csv`: per-fold sample counts, prevalence, AUROC, average precision and Brier. In this repository, **AUPRC means average precision**, not trapezoidal PR-curve area.
- `exp1_1_bootstrap_intervals.csv`: 95% percentile intervals for AUROC and AUPRC on the pooled OOF predictions, with 1,000 resamples of patients (not rows). It also gives each model's paired difference from the reference model. Models are not refitted, so training variability is not covered. Pooled estimates can differ slightly from the fold means in `exp1_1_model_results.csv`.
  - **Reference model.** Calibrated logistic regression on `age` and `sofa_total_last_24h` only. If the interval for a model's difference includes zero, the 115 features have not been shown to help.
  - **`observed_72h` set.** Keeps rows with a recorded event and event-free rows still in hospital after 72 hours. It removes event-free rows discharged earlier, whose outcome is unknown, so its prevalence is higher by construction. Models are still trained on all rows.
- `exp1_1_threshold_sweep.csv`: precision, recall, specificity, alert fraction and TP/FP/FN/TN at a fixed grid of probability thresholds. Calculations retain full precision. Thresholds are not optimized on the OOF outcomes, and no clinical cutoff is selected.
- `exp1_1_calibration_bins.csv`: ten equal-width probability bins, with empty bins omitted. Equal probabilities remain together; probabilities of zero and one are included. This table differs from the existing quantile-binned calibration plot.
- `exp1_1_calibration_summary.csv`: mean predicted risk versus observed event rate, sample-weighted OOF Brier, unweighted mean fold Brier, and bin-count-weighted absolute calibration error (ECE). ECE depends on binning and is descriptive. The Brier reference predicts each validation row with its training fold's prevalence; it does not learn that probability from the validation outcomes.
- `exp1_1_summary.json`: seed, package versions, feature names, label-definition metadata and aggregate metrics. It contains no patient IDs or individual predictions.

Top-k tables use `ceil(k * n)` rows, with score ties resolved in input order. Rankings with tied scores should be interpreted accordingly. The primary decile output remains calibrated LR, following the historical team choice; this run does not select a new winner from its OOF results.

All diagnostics are exploratory and reuse the available cohort. An independently evaluated improvement, clinical operating threshold, external validity, or patient benefit has not been established.

## Team analyses outside this repository

The team ran these analyses for the final report. Their code is not included here.

- **Prediction window.** Windows from 24 hours to 30 days gave AUROC 0.69 to 0.73. The 72-hour window keeps the outcome close to discharge while holding 59.1% of all 30-day events.
- **Clinician review.** One clinician reviewed the top features of two models. Calibrated logistic regression relied on creatinine, BUN, bicarbonate, urine output, MAP, platelets, WBC, SOFA, and respiratory rate, which the clinician read as signs of incomplete recovery. XGBoost relied on missing-value flags, which mostly reflect whether a test was ordered.
- **Readmission-only and flag-excluded models.** AUPRC was 0.148 at 6.48% prevalence for readmission alone, and 0.048 at 3.04% without flagged returns.
- **Split comparison.** A patient-grouped split changed the results by at most 0.004.

## Software verification

Tests fit all four models and the reference on generated synthetic rows, run the next-stay, cohort-age, and fluid-volume SQL in SQLite with substituted table and date functions, exercise temporal boundary cases, and inspect aggregate outputs. They do not query BigQuery, read credentialed files, or reproduce the reported clinical results. BigQuery service execution and corrected-cohort performance remain unverified.
