# Methodology

## Cohort Construction

The extraction pipeline targets adult MIMIC-IV sepsis ICU stays and keeps the first ICU stay within each hospital admission as the index stay. The design avoids using measurements after index ICU outtime for feature generation.

## Outcome Definition

The primary readmission label is ICU readmission within 72 hours after index ICU discharge. The EXP1-1 composite label additionally counts death within 72 hours after ICU discharge.

The extraction script uses a minute-level cutoff:

```sql
DATETIME_DIFF(next_icu_intime, index_icu_outtime, MINUTE) <= 4320
```

This avoids the boundary issue that can occur when a 72-hour window is compared using integer hour differences.

## Feature Families

- demographics: age and gender
- vitals: heart rate, respiratory rate, blood pressure, temperature, SpO2
- labs: renal, electrolyte, hematology, coagulation, ABG, lactate, bilirubin
- severity: SOFA components and GCS
- treatment/resource markers: ventilation, vasopressors, RRT, antibiotics, fluids, urine output
- measurement-process markers: missingness and count features that may capture selective testing

## Validation

The model script uses `StratifiedGroupKFold` with `subject_id` as the grouping variable. This keeps rows from the same patient within the same fold and reduces leakage from repeated admissions or ICU stays.

## Sensitivity Analysis

The pipeline writes a separate sensitivity count table that excludes rows with observation, planned-readmission, or transfer-continuation flags. These rows are retained in the full analysis but should be interpreted separately because they can change the apparent outcome rate.
