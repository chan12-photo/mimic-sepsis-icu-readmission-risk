# Who Needs Watching After ICU Discharge? Sepsis 72-Hour Risk Stratification

**English** · [한국어](README.ko.md)

Ranking adult sepsis patients by their risk of ICU readmission or death within 72 hours of ICU discharge, using only EHR data recorded before discharge, mostly from the final 24 hours (MIMIC-IV).

`Python` `SQL (BigQuery)` `pandas` `scikit-learn` `XGBoost` · Four-person team capstone, Sungkyunkwan University, spring 2026

- **Top 10% of risk scores held 33.4% of all events.** Their event rate was 27.4%, 3.3 times the 8.2% base rate.
- **The final model is calibrated logistic regression**, chosen over a slightly stronger XGBoost because it was better calibrated in this run (Brier 0.069 vs. 0.146) and a clinician judged its top features clinically interpretable.
- **26,902 ICU discharges from 22,113 patients.** Features are cut at ICU discharge time, and results held under a patient-grouped split (difference ≤ 0.004).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/topk_capture_dark.png">
  <img src="assets/topk_capture_light.png" alt="Bar chart: flagging the top 5, 10, 15 and 20 percent of risk scores captured 22.3, 33.4, 42.1 and 48.8 percent of all 72-hour events, against 5 to 20 percent for random selection" width="720">
</picture>

## My role

The team was 양준서 (lead), 모에, 박주상 (main modeling), and me. Modeling and analysis were shared. I was involved in most stages: cohort and label definition, feature design, model comparison, evaluation, and the final report. I presented feature design, results, and the 72-hour window analysis.

- **30-day readmission experiments.** Before the team settled on the 72-hour outcome, I ran the 30-day readmission experiments: patient-grouped cross-validation, out-of-fold ensembling and calibration, and bootstrap confidence intervals. Adding prior-admission, antibiotic, and derived clinical features raised holdout AUROC from 0.700 to 0.723.
- **Catching leakage.** An auxiliary mortality model reached AUROC 1.00. I treated that as leakage, not a result. The leak survived stricter feature filtering, so the model was dropped.
- **This repository.** I reorganized the team's shared notebooks into this repository.

## Results

Team final run, stratified 5-fold cross-validation.

| Model | AUROC | AUPRC | Brier | Event rate in top 10% |
|---|---:|---:|---:|---:|
| Logistic regression | 0.713 | 0.264 | 0.201 | 27.5% |
| Ridge classifier (calibrated) | 0.712 | 0.252 | 0.069 | 26.9% |
| XGBoost | 0.715 | 0.278 | 0.146 | 28.2% |
| **Calibrated logistic regression** | 0.713 | 0.265 | 0.069 | 27.4% |

- **Ranking.** A random ranking gives AUPRC ≈ 0.082, so the models reach 3.1–3.4 times chance. Overall discrimination (AUROC ≈ 0.71) is moderate. The value is in ranking: the team proposed watching the top 10%, about 3.65 flagged patients per event.
- **Calibration.** XGBoost and plain logistic regression were trained with class weighting, which inflates their probabilities. Calibrated LR is well calibrated, but a constant 8.2% prediction would already score a Brier of about 0.075.
- **Clinical review.** One clinician reviewed both models' top features. Calibrated LR leaned on creatinine, BUN, bicarbonate, urine output, MAP, platelets, WBC, SOFA, and respiratory rate, which the clinician read as signs of incomplete recovery. XGBoost leaned on missing-value flags, which mostly reflect whether a test was ordered. These are risk markers, not causes.
- **Prediction window.** Windows from 24 hours to 30 days gave AUROC 0.69–0.73. The 72-hour window keeps the outcome close to discharge while holding 59.1% of all 30-day events.

## What the pipeline does

- **Cohort.** BigQuery SQL builds the cohort from MIMIC-IV v3.1. The index stay is an adult patient's first ICU stay that meets Sepsis-3 in each hospital admission. Of 31,174 such stays, 26,902 had a usable label; patients who died in the ICU were removed. Because of how the label query picks the next stay (see [methodology](docs/methodology.md#known-issue-in-the-label-query)), admissions where sepsis first appears on a later ICU stay also drop out, so in practice the modeled stays are first ICU stays of an admission.
- **Outcome.** ICU readmission or death within 72 hours (4,320 minutes) of discharge. There were 2,207 events: 1,681 readmissions only, 463 deaths only, and 63 both. Readmissions are counted within the same hospitalization, and deaths are in-hospital deaths.
- **Features.** There are 115: 58 baseline features (vitals, labs, demographics, severity) and 57 marker features (SOFA components, lactate and blood gases, treatment intensity, test-ordering patterns). Nearly all come from the 24 hours before discharge; the Sepsis-3 SOFA score (at sepsis onset) and the last urine-output value can be from earlier in the stay. Nothing after discharge is used. Infusions running across the discharge time are cut at discharge, and IDs and outcome-related fields are excluded.
- **Validation.** Imputation and scaling are fit inside each fold.

## Limitations

- **Planned and transfer-like returns.** Returns to an ICU within 6 hours count as events; many are likely ICU-to-ICU transfers. Of 1,744 readmissions, 533 carry this flag and 903 carry a possible-planned flag; a readmission can carry both.
- **Weak on unplanned deterioration.** For readmission alone the AUPRC is 0.148 (prevalence 6.48%). Removing the flagged cases as well leaves 0.048 (prevalence 3.04%), only about 1.6 times chance.
- **Measurement markers.** Missingness and treatment features reflect how closely clinicians were watching, not physiology alone.
- **Single source, no prospective evidence.** The data come from one center and are retrospective, with no external or prospective validation. There is no evidence that acting on the score changes outcomes. This is not a clinical tool.

## About this code

- **Source of the numbers.** The results above come from the team's final run. My MIMIC-IV access ended after I reorganized the code, so this version has not been re-run on real data.
- **Synthetic check.** On synthetic data the modeling script runs end to end and builds the 115-feature set.
- **Analyses not included.** The team also ran the window comparison, readmission-only and flag-excluded models, split comparison, and clinician review. Those analyses are not part of this repository.
- **Cross-validation.** The script uses patient-grouped cross-validation (`StratifiedGroupKFold(subject_id)`) and also reports top-k capture.

```text
src/data/extract_bigquery_mimic.py   BigQuery cohort, labels, and pre-discharge features
src/models/run_marker_aware.py       Feature sets, four models, grouped CV, calibration, top-k
data/schema/, reports/tables/        Column-level and aggregate summaries only (no patient rows)
docs/                                Methodology, model card, data-quality notes
```

MIMIC-IV is a credentialed dataset, and no patient-level data are included here. Running the pipeline needs PhysioNet access and a Google Cloud billing project:

```bash
export MIMIC_BILLING_PROJECT="your-gcp-project-id"
python src/data/extract_bigquery_mimic.py
python src/models/run_marker_aware.py
```
