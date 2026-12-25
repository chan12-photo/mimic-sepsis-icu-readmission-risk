# Who Needs Watching After ICU Discharge? Sepsis 72-Hour Risk Stratification

**English** · [한국어](README.ko.md)

Some sepsis patients return to the ICU or die within 72 hours of leaving it. This project ranks adult patients by that risk, using only records from before ICU discharge (MIMIC-IV).

`Python` `SQL (BigQuery)` `pandas` `scikit-learn` `XGBoost` · Four-person team capstone, Sungkyunkwan University, spring 2026

- **Result.** In the team's final run, the top 10% of risk scores held 33.4% of all events, against 10% for random selection.
- **Main limit.** More than half of the ICU returns look planned or transfer-like. For the remaining returns, ranking is only about 1.6 times better than chance.
- **Status.** The code has since been corrected and tested on synthetic data, but not re-run on real data. The numbers below predate the corrections.

## My contribution

The team was 양준서 (lead), 모에, 박주상 (main modeling), and me.

| | What I did |
|---|---|
| **On my own** | Ran the earlier 30-day readmission experiments: patient-grouped cross-validation, out-of-fold ensembling and calibration, bootstrap confidence intervals |
| **On my own** | Flagged an auxiliary mortality model with AUROC 1.00 as suspected leakage and kept it out of the reported results. The cause was not established |
| **With the team** | Cohort and label definition, feature design, model comparison, evaluation, final report |
| **Presented** | Feature design, results, and the choice of the 72-hour window |
| **After the project** | Reorganized the team's notebooks into this repository |

In the 30-day experiments, AUROC went from 0.700 to 0.723 after adding prior-admission, antibiotic, and derived clinical features. The holdout also informed model selection, so this is exploratory, not a validated gain. That code is not in this repository; see [experiment provenance](docs/experiment_provenance.md).

## Read this before the results

1. **About 55% of the ICU returns may not be deterioration.** Of 1,744 readmissions, 903 were flagged as possibly planned and 533 as possible ICU-to-ICU transfers, so at least 52% carry a flag; the reported rates imply about 55%. The flags are heuristics, not chart review. For readmission alone, AUPRC is 0.148 at 6.48% prevalence. Without the flagged returns it falls to **0.048 at 3.04%**.
2. **At least 35% of the patients could not be followed for 72 hours.** At least 9,348 of 26,902 left the hospital alive within 72 hours. Later events outside that hospital stay are not recorded, so most of these patients count as "no event". The model may partly be learning who is about to go home.

[How these two figures were derived](docs/methodology.md#how-much-of-the-outcome-is-affected).

## Results

Team final run: 26,902 ICU discharges from 22,113 patients, 2,207 events (8.2%), stratified 5-fold cross-validation.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/topk_capture_dark.png">
  <img src="assets/topk_capture_light.png" alt="Bar chart: flagging the top 5, 10, 15 and 20 percent of risk scores captured 22.3, 33.4, 42.1 and 48.8 percent of all 72-hour events, against 5 to 20 percent for random selection" width="720">
</picture>

| Model | AUROC | AUPRC | Brier | Event rate in top 10% |
|---|---:|---:|---:|---:|
| Logistic regression | 0.713 | 0.264 | 0.201 | 27.5% |
| Ridge classifier (calibrated) | 0.712 | 0.252 | 0.069 | 26.9% |
| XGBoost | 0.715 | 0.278 | 0.146 | 28.2% |
| **Calibrated logistic regression** (chosen) | 0.713 | 0.265 | 0.069 | 27.4% |

- **Discrimination is moderate.** Random ranking gives an AUPRC of about 0.082. Watching the top 10% means about 3.65 patients per event.
- **Calibration is only slightly better than a constant.** Predicting 8.2% for everyone already gives a Brier score of about 0.075.
- **Why this model.** The team chose it for its calibration and because a clinician found its top features interpretable. XGBoost was not calibrated, so the Brier comparison between the two is not like for like.
- **Patient-grouped split.** Keeping each patient in one fold changed the results by at most 0.004.

## Closest published work

[Hegselmann et al. (2022)](https://doi.org/10.3389/fmed.2022.960296) predict nearly the same outcome, ICU readmission or death within 3 days, for general ICU patients. Two differences matter when reading the numbers above.

| | Hegselmann et al. | This project |
|---|---|---|
| Patients | General adult ICU stays; 15,589 from Münster, 19,108 from MIMIC-IV as external validation | Sepsis only; 26,902 ICU discharges from MIMIC-IV |
| Stays without 3-day follow-up | **Excluded**, accepting some selection bias | Mostly **kept as "no event"**; at least 35% of discharges |
| On MIMIC-IV | AUROC 0.760, AUPRC 0.221 (interpretable model) | AUROC 0.713, AUPRC 0.265 |
| Compared with a clinical score | Yes, SAPS II | Not in the team run |

The metrics are **not comparable**: the cohorts differ, and the paper retrained on MIMIC-IV with event-free stays resampled to match its own event rate. What carries over is the design. The current code now also scores a two-variable reference (age and last SOFA), reports patient-level bootstrap intervals, and repeats the evaluation on stays whose 72-hour outcome was observable. These have run on synthetic data only, so there are no real-data numbers yet.

## Errors fixed after the team run

| Error in the original extraction | Fix |
|---|---|
| The next ICU stay was taken as the admission's second stay, which dropped patients whose sepsis began on a later stay | Take the first stay that starts after index discharge |
| Age came from `anchor_age`, which is the age in a reference year | Compute the age at admission |
| Fluid input summed the bag size on every rate change, so one 1,000 mL bag could count as 3,000 mL | Sum the volume actually given |

Each fix has a test that runs the SQL on synthetic rows. The effect on the metrics is unknown, because my MIMIC-IV access ended before these fixes. Details are in the [methodology](docs/methodology.md#historical-label-query-and-current-correction).

## How it works

1. **Cohort.** BigQuery SQL selects each admission's first Sepsis-3 ICU stay for adults in MIMIC-IV v3.1. The team run had 31,174 stays, of which 26,902 had a usable label.
2. **Outcome.** ICU readmission in the same hospital stay, or in-hospital death, within 72 hours: 1,681 readmissions only, 463 deaths only, 63 both.
3. **Features.** 115 pre-discharge features, mostly from the final 24 hours: vitals, labs, severity, treatments, and test-ordering patterns.
4. **Validation.** The current code keeps each patient in one fold, including during calibration. Imputation, scaling, and class weights are fit on training folds only.

## Other limitations

- **Not a clinical tool.** The data are retrospective and from one center, with no external or prospective validation.
- **Markers, not causes.** Missing-test and treatment features partly reflect how closely clinicians were watching.
- **Feature selection was not independent.** The team used exploratory group comparisons on the same data.
- **Some team analyses are not in this repository.** These are the window comparison, the readmission-only models, the split comparison, and the clinician review ([summary](docs/methodology.md#team-analyses-outside-this-repository)).

## Run it

Tests need no MIMIC data (Python 3.11 or 3.12). They check software behavior, not clinical performance.

```bash
python -m pip install -r requirements-dev.txt
python -m unittest discover -s tests -v
```

The full pipeline needs PhysioNet credentials and a Google Cloud billing project. No patient-level data are included here.

```bash
export MIMIC_BILLING_PROJECT="your-gcp-project-id"
python src/data/extract_bigquery_mimic.py
python src/models/run_marker_aware.py
```

```text
src/data/extract_bigquery_mimic.py   BigQuery cohort, labels, and pre-discharge features
src/models/run_marker_aware.py       Feature sets, four models and a reference, grouped CV, intervals, top-k
tests/                               Synthetic-data tests
data/schema/, reports/tables/        Column-level and aggregate summaries only (no patient rows)
docs/                                Methodology, model card, provenance, data-quality notes
```
