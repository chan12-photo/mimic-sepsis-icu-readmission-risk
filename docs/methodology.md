# Methodology

## Cohort

`src/data/extract_bigquery_mimic.py` queries MIMIC-IV v3.1 on BigQuery. The index stay is an adult patient's (age 18 or older) first ICU stay that meets the MIMIC-IV derived Sepsis-3 definition within each hospital admission.

A row gets no label, and is dropped from modeling, in two cases:

- the patient died in the ICU during the index stay
- the next ICU stay in the same admission starts before the index stay ends

In the team's final run this left 26,902 of 31,174 index stays.

### Known issue in the label query

The label query takes the admission's second ICU stay overall as the "next" stay. If sepsis first appears on an admission's second or later ICU stay, that stay is compared with itself or an earlier stay, gets a negative gap, and is dropped. In practice, then, the modeled stays are first ICU stays of an admission that meet Sepsis-3. This is left unchanged because the reported results were produced with this logic. A fix would pick the first ICU stay that starts after the index discharge.

## Outcome

The outcome is a composite: ICU readmission or death within 72 hours of index ICU discharge.

- **Readmission.** The next ICU stay in the same hospital admission starts 0 to 4,320 minutes after index discharge. The comparison is minute-level, which avoids the boundary error of integer-hour differences:

  ```sql
  DATETIME_DIFF(next_icu_intime, index_icu_outtime, MINUTE) <= 4320
  ```

- **Death.** In-hospital death, from `admissions.deathtime`, within 72 hours after ICU discharge.

What is and is not counted:

- Deaths after hospital discharge are not captured.
- ICU readmissions in a later hospital admission are not captured.
- Patients discharged from hospital within 72 hours are labeled as having no event.

## Heuristic flags (kept out of the features)

| Flag | Rule |
|---|---|
| `possible_transfer_continuation_flag` | The next ICU stay starts within ±6 hours of index discharge. Gaps of 0 to 6 hours count as events in the composite label, and many are likely ICU-to-ICU transfers. |
| `possible_planned_readmission_flag` | The next ICU stay starts within 24 hours, with a procedure event, an ICD procedure, or a service change near the re-entry time. |
| `observation_issue_flag` | Any of: ICU death, hospital discharge within 72 hours, death within 72 hours, or a ±6-hour transfer. |

The modeling script reports counts with and without these flags. The team's separate sensitivity models showed that most of the signal comes from deaths and flagged returns (see the README).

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

## Validation

`src/models/run_marker_aware.py` uses `StratifiedGroupKFold(subject_id)` with 5 folds. Imputation (median, with missing indicators) and scaling are fit inside each fold.

The reported team results used a stratified split. The team checked a patient-grouped split and found a difference of at most 0.004.
