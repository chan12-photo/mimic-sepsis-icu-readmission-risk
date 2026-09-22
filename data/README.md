# Data Policy

This repository intentionally excludes raw MIMIC-IV data and patient-level derived CSV files.

Allowed public artifacts:

- column-level schema summaries
- aggregate label and cohort counts
- aggregate feature summaries
- source code and documentation

Not allowed in public git history:

- raw MIMIC-IV tables
- patient-level extracted CSV files
- row-level modeling tables
- local ZIP archives
- credential files or cloud project secrets

Place local credentialed files under `data/raw/`, `data/interim/`, or `data/processed/`. These paths are ignored by git.
