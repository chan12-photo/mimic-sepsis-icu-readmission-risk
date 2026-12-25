# Model Card

## Intended Use

This model is a retrospective risk-stratification experiment for portfolio and research-method demonstration. It is not a clinical decision system.

## Target Population

Adult MIMIC-IV ICU stays meeting Sepsis-3: the first qualifying sepsis stay per admission. The historical results effectively covered first ICU stays because of a next-stay selection error. The current SQL corrects that error, so those results do not describe a re-evaluated corrected cohort (see `methodology.md`).

## Prediction Target

Composite endpoint: ICU readmission within 72 hours or death within 72 hours after ICU discharge.

## Inputs

Pre-discharge features, mostly from the final 24 hours: vitals, labs, SOFA/GCS, treatments, urine output, and measurement-process indicators.

## Validation Design

Team final run: stratified 5-fold cross-validation, with a patient-grouped (`subject_id`) comparison. The reorganized script in this repository uses `StratifiedGroupKFold(subject_id)` for its published entry point, including group-aware inner folds for probability calibration. It fails closed when `subject_id` is absent.

## Performance (team final run)

Stratified 5-fold CV on 26,902 index discharges (prevalence 8.20%). Calibrated logistic regression: AUROC 0.713, AUPRC 0.265, Brier 0.069; the top 10% of scores contained 33.4% of events. A patient-grouped split changed results by at most 0.004. For readmission alone, excluding suspected planned or transfer readmissions, AUPRC was 0.048 at 3.04% prevalence. See the README for the full table.

## Main Risks

- Structured data cannot perfectly distinguish planned and unplanned ICU returns.
- Treatment-intensity features can encode clinician concern and resource use.
- High-missingness labs can encode selective measurement rather than only physiology.
- XGBoost class weighting is computed within each outer training fold to avoid using validation prevalence.
- The reported results predate corrections to age at admission and fluid input (see `methodology.md`); their effect on performance has not been measured.
- The team run had no simple reference model and no confidence intervals. The current code produces both, but it has not been run on real data.
- MIMIC-IV is retrospective and deidentified; results do not establish prospective clinical utility.
- Feature choices were informed by historical team EDA. Fixing the list in this script does not establish independence from the evaluated data.
- Threshold and calibration-bin outputs are exploratory OOF diagnostics, not prospective operating rules.
- The additional notebooks use different outcomes or cohort construction and are not interchangeable with the team results; see `experiment_provenance.md`.

## Public Release Constraints

Only code, aggregate summaries, and schema metadata are included. Raw and row-level derived MIMIC-IV files are excluded.
