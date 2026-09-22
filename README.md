# Sepsis ICU 72-Hour Readmission Risk

This project builds a reproducible, portfolio-safe version of a data science capstone using MIMIC-IV ICU data. The analysis focuses on whether pre-discharge clinical signals from the final ICU window can stratify patients at risk of ICU readmission or death within 72 hours.

## Project Summary

- **Clinical question:** Can vitals, labs, organ-failure scores, and treatment-intensity markers near ICU discharge identify residual risk?
- **Cohort:** Adult MIMIC-IV sepsis ICU stays, restricted to the first ICU stay within each hospital admission.
- **Outcome:** ICU readmission within 72 hours, with an EXP1-1 composite endpoint that also counts death within 72 hours after ICU discharge.
- **Prediction window:** Pre-discharge features only. Vitals, labs, SOFA/GCS, urine output, ventilation, vasopressors, antibiotics, fluids, transfusion, and RRT markers are cut off at index ICU outtime.
- **Validation:** Patient-grouped cross-validation by `subject_id` to reduce leakage from repeated ICU stays for the same patient.

## Why This Repository Does Not Include Raw Data

MIMIC-IV is a credentialed clinical dataset. Raw patient-level files and derived row-level CSVs are intentionally excluded from this repository. The repository keeps public-safe code, schema summaries, aggregate audit tables, and documentation only.

To run the full extraction, you need authorized MIMIC-IV access through PhysioNet/BigQuery and a Google Cloud billing project:

```bash
export MIMIC_BILLING_PROJECT="your-gcp-project-id"
python src/data/extract_bigquery_mimic.py
```

## Repository Structure

```text
src/data/extract_bigquery_mimic.py      # BigQuery extraction and feature table generation
src/models/run_marker_aware.py          # Marker-aware risk model experiment
data/schema/                            # Public-safe schema and missingness summaries
reports/tables/                         # Public-safe aggregate audit outputs
docs/                                   # Portfolio notes and data-quality review
```

## Key Modeling Choices

- Uses 24-hour pre-discharge features for the main model to reduce post-index leakage risk.
- Excludes IDs, future ICU timing, label fields, discharge metadata, and outcome-derived variables from the feature matrix.
- Treats selective measurement and treatment intensity as markers, not necessarily causal risk factors.
- Uses `StratifiedGroupKFold(subject_id)` instead of row-level CV, because some patients have multiple ICU stays.
- Separates the full modeling population from a cleaner sensitivity subset that excludes observation/planned/transfer-continuation flags.

## Known Limitations

- Planned ICU readmission cannot be perfectly identified from structured tables; procedure/service proximity flags are heuristic.
- High-missingness labs such as lactate, ABG, bilirubin, INR, and PTT may partly reflect selective testing and clinician concern.
- Treatment variables are best interpreted as acuity/resource-use markers, not causal treatment effects.
- Public code requires credentialed data access and cannot reproduce results without MIMIC-IV authorization.

## Portfolio Value

This project demonstrates clinical cohort construction, leakage-aware labeling, feature engineering from irregular ICU time series, missingness-aware modeling, grouped validation, and transparent data-quality review.
