# Data Quality Review

## Public-Safe Audit Summary

- Cohort rows in local `cohort_base.csv`: 24,739
- Modeling rows in local `modeling_table_72h_readmission.csv`: 26,902
- Composite positive rows: 2,207
- Composite prevalence: 8.20%
- Clean sensitivity rows excluding observation, planned, and transfer-continuation flags: 16,110
- Clean sensitivity composite positives: 767
- Raw time-series stays matching cohort stays: True
- Modeling stays not present in the local time-series/cohort files: 4,134

## Relation to the final cohort

The team's final run used 31,174 adult sepsis ICU discharges and 26,902 index discharges for modeling (2,207 events, 8.20%). The local `cohort_base.csv` used for the tables here has 24,739 rows, so it came from a different extraction than the final cohort. The modeling-table counts above (26,902 rows, 2,207 events) match the final run; the cohort and time-series files do not.

## Interpretation

The source files are useful, but they should not be treated as one perfectly versioned export. The local time-series file and `cohort_base.csv` match each other exactly by stay count, while the modeling table contains additional stays and excludes some stays present in the time-series file. For a public portfolio, the repository therefore documents the final modeling design and keeps raw patient-level files out of version control.

## Main Quality Risks

- Repeated patients require grouped validation by `subject_id`.
- Planned or transfer-continuation ICU returns need sensitivity analysis.
- High-missingness labs can reflect selective measurement and clinician concern.
- Treatment variables should be interpreted as resource-use or severity markers, not causal effects.
