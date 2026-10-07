# Model Card

## Intended Use

This model is a retrospective risk-stratification experiment for portfolio and research-method demonstration. It is not a clinical decision system.

## Target Population

Adult MIMIC-IV ICU stays meeting Sepsis-3. In practice the modeled index stay is the first ICU stay of a hospital admission (see the known issue in `methodology.md`).

## Prediction Target

Composite endpoint: ICU readmission within 72 hours or death within 72 hours after ICU discharge.

## Inputs

Pre-discharge features, mostly from the final 24 hours: vitals, labs, SOFA/GCS, treatments, urine output, and measurement-process indicators.

## Validation Design

Team final run: stratified 5-fold cross-validation, with a patient-grouped (`subject_id`) comparison. The reorganized script in this repository uses `StratifiedGroupKFold(subject_id)`.

## Performance (team final run)

Stratified 5-fold CV on 26,902 index discharges (prevalence 8.20%). Calibrated logistic regression: AUROC 0.713, AUPRC 0.265, Brier 0.069; the top 10% of scores contained 33.4% of events. A patient-grouped split changed results by at most 0.004. For readmission alone, excluding suspected planned or transfer readmissions, AUPRC was 0.048 at 3.04% prevalence. See the README for the full table.

## Main Risks

- Structured data cannot perfectly distinguish planned and unplanned ICU returns.
- Treatment-intensity features can encode clinician concern and resource use.
- High-missingness labs can encode selective measurement rather than only physiology.
- MIMIC-IV is retrospective and deidentified; results do not establish prospective clinical utility.

## Public Release Constraints

Only code, aggregate summaries, and schema metadata are included. Raw and row-level derived MIMIC-IV files are excluded.
