# Model Card

## Intended Use

This model is a retrospective risk-stratification experiment for portfolio and research-method demonstration. It is not a clinical decision system.

## Target Population

Adult MIMIC-IV sepsis ICU stays, using the first ICU stay within a hospital admission as the index stay.

## Prediction Target

Composite endpoint: ICU readmission within 72 hours or death within 72 hours after ICU discharge.

## Inputs

Pre-discharge 24-hour features from vitals, labs, SOFA/GCS, treatments, urine output, and measurement-process indicators.

## Validation Design

Five-fold grouped cross-validation by `subject_id`.

## Main Risks

- Structured data cannot perfectly distinguish planned and unplanned ICU returns.
- Treatment-intensity features can encode clinician concern and resource use.
- High-missingness labs can encode selective measurement rather than only physiology.
- MIMIC-IV is retrospective and deidentified; results do not establish prospective clinical utility.

## Public Release Constraints

Only code, aggregate summaries, and schema metadata are included. Raw and row-level derived MIMIC-IV files are excluded.
