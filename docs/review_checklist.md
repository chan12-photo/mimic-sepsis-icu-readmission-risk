# Review Checklist

This checklist records the checks made before publishing this repository.

## Data Safety

- Raw MIMIC-IV and patient-level derived CSV files are excluded by `.gitignore`.
- Only public-safe schema summaries and aggregate tables are tracked.
- Local filesystem paths and the original Google Cloud billing project ID are not present in tracked files.
- `.env.example` documents the required variable without exposing credentials.

## Labeling

- The 72-hour ICU readmission label uses a minute-level cutoff of 4,320 minutes.
- Death within 72 hours after ICU discharge is handled separately and then combined for the EXP1-1 composite outcome.
- Planned-readmission, transfer-continuation, and observation-window flags are retained for sensitivity analysis.

## Leakage Controls

- Future ICU timing, outcome fields, patient/hospital/stay IDs, discharge metadata, and label-derived flags are excluded from the feature matrix.
- Source measurements are restricted to timestamps at or before index ICU outtime.
- Validation uses `subject_id` groups to avoid repeated-patient leakage across folds.

## Reproducibility

- BigQuery extraction uses `MIMIC_BILLING_PROJECT` instead of a hardcoded billing project.
- Dependencies are listed in `requirements.txt`.
- Public aggregate audit tables can be rebuilt with `scripts/build_public_audit_tables.py`.
- Repository safety can be checked with `scripts/check_repo_safety.py`.

## Remaining Limitations

- Full result reproduction requires authorized MIMIC-IV access.
- The local export behind the aggregate audit tables was not a single versioned export, and it does not match the final cohort exactly (see `data_quality_review.md`).
- The reported results come from the team's final run; this reorganized code has not been re-run end to end.
- High-missingness lab and treatment features require cautious interpretation as markers rather than causal drivers.
