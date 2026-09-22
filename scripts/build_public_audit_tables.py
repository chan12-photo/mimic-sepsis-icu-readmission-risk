from __future__ import annotations

import argparse
import ast
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build public-safe aggregate audit tables from local MIMIC-IV capstone files."
    )
    parser.add_argument("--local-data-dir", required=True, type=Path)
    parser.add_argument("--repo-root", default=Path(__file__).resolve().parents[1], type=Path)
    parser.add_argument("--timeseries-csv", default=None, type=Path)
    return parser.parse_args()


def role_for_column(col: str) -> str:
    low = col.lower()
    if col in {"subject_id", "hadm_id", "stay_id", "index_stay_id"}:
        return "identifier"
    if any(token in low for token in ["readmission", "death", "label", "next_icu", "hours_to_next"]):
        return "outcome_or_followup"
    if any(token in low for token in ["time", "date", "charttime", "endtime", "starttime"]):
        return "timestamp"
    if any(low.startswith(prefix) for prefix in ["heart_rate", "respiratory_rate", "sbp", "dbp", "map", "temperature", "spo2"]):
        return "vital"
    if any(low.startswith(prefix) for prefix in [
        "lactate", "ph", "pao2", "paco2", "creatinine", "bun", "sodium",
        "potassium", "bicarbonate", "glucose", "wbc", "platelet",
        "hemoglobin", "inr", "ptt", "bilirubin",
    ]):
        return "lab"
    if low.startswith("sofa") or low.startswith("gcs") or low.startswith("sepsis3"):
        return "severity"
    if any(low.startswith(prefix) for prefix in [
        "antibiotic", "fluid", "urine_output", "invasive_vent",
        "noninvasive_support", "vasopressor", "rrt",
    ]):
        return "treatment_or_resource"
    if "missing" in low or "measured" in low or "row_count" in low or low.endswith("_count_24h") or low.endswith("_count_48h"):
        return "measurement_process"
    return "metadata_or_feature"


def schema_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in df.columns:
        rows.append({
            "column_name": col,
            "dtype": str(df[col].dtype),
            "role": role_for_column(col),
            "missing_rate": round(float(df[col].isna().mean()), 6),
            "n_unique": int(df[col].nunique(dropna=True)),
        })
    return pd.DataFrame(rows)


def load_feature_constants(model_script: Path) -> tuple[list[str], dict[str, list[str]]]:
    tree = ast.parse(model_script.read_text(encoding="utf-8"))
    values: dict[str, object] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in {"CONSERVATIVE_BASELINE", "MARKER_AWARE_ADDITIONS"}:
                    values[target.id] = ast.literal_eval(node.value)
    return values["CONSERVATIVE_BASELINE"], values["MARKER_AWARE_ADDITIONS"]


def feature_group(col: str) -> str:
    low = col.lower()
    if col in {"age", "gender"}:
        return "demographics"
    if "missing" in low or "measured" in low or "row_count" in low or low.endswith("_count_24h"):
        return "measurement_process"
    if role_for_column(col) == "vital":
        return "vitals"
    if role_for_column(col) == "lab":
        return "labs"
    if role_for_column(col) == "severity":
        return "severity"
    if role_for_column(col) == "treatment_or_resource":
        return "treatment_or_resource"
    return "other"


def build_feature_smd(model: pd.DataFrame, model_script: Path) -> pd.DataFrame:
    baseline, additions = load_feature_constants(model_script)
    features: list[tuple[str, str]] = []
    for col in baseline:
        if col in model.columns and col not in {name for name, _ in features}:
            features.append((col, "conservative_baseline"))
    for cols in additions.values():
        for col in cols:
            if col in model.columns and col not in {name for name, _ in features}:
                features.append((col, "marker_aware_addition"))

    y = (
        (model["readmission_72h"].fillna(0).astype(int) == 1)
        | (model["death_within_72h_after_icu_flag_label"].fillna(0).astype(int) == 1)
    )
    work = model.copy()
    if "gender" in work.columns:
        work["gender"] = work["gender"].astype(str).str.upper().eq("M").astype(float)

    rows = []
    for col, feature_set in features:
        series = pd.to_numeric(work[col], errors="coerce")
        pos = series[y]
        neg = series[~y]
        pos_mean = pos.mean()
        neg_mean = neg.mean()
        pos_std = pos.std(ddof=1)
        neg_std = neg.std(ddof=1)
        denom = np.sqrt((pos_std ** 2 + neg_std ** 2) / 2)
        smd = (pos_mean - neg_mean) / denom if pd.notna(denom) and denom > 0 else np.nan
        rows.append({
            "feature_name": col,
            "feature_group": feature_group(col),
            "feature_set": feature_set,
            "missing_rate": round(float(series.isna().mean()), 6),
            "positive_mean": round(float(pos_mean), 6) if pd.notna(pos_mean) else np.nan,
            "negative_mean": round(float(neg_mean), 6) if pd.notna(neg_mean) else np.nan,
            "smd": round(float(smd), 6) if pd.notna(smd) else np.nan,
            "abs_smd": round(abs(float(smd)), 6) if pd.notna(smd) else np.nan,
        })
    return pd.DataFrame(rows).sort_values("abs_smd", ascending=False, na_position="last")


def write_quality_review(path: Path, summary: dict[str, object]) -> None:
    text = f"""# Data Quality Review

## Public-Safe Audit Summary

- Cohort rows in local `cohort_base.csv`: {summary['cohort_rows']:,}
- Modeling rows in local `modeling_table_72h_readmission.csv`: {summary['model_rows']:,}
- Composite positive rows: {summary['composite_positive']:,}
- Composite prevalence: {summary['composite_prevalence']:.2%}
- Clean sensitivity rows excluding observation, planned, and transfer-continuation flags: {summary['clean_rows']:,}
- Clean sensitivity composite positives: {summary['clean_positive']:,}
- Raw time-series stays matching cohort stays: {summary['timeseries_matches_cohort']}
- Modeling stays not present in the local time-series/cohort files: {summary['model_not_in_timeseries']:,}

## Interpretation

The source files are useful, but they should not be treated as one perfectly versioned export. The local time-series file and `cohort_base.csv` match each other exactly by stay count, while the modeling table contains additional stays and excludes some stays present in the time-series file. For a public portfolio, the repository therefore documents the final modeling design and keeps raw patient-level files out of version control.

## Main Quality Risks

- Repeated patients require grouped validation by `subject_id`.
- Planned or transfer-continuation ICU returns need sensitivity analysis.
- High-missingness labs can reflect selective measurement and clinician concern.
- Treatment variables should be interpreted as resource-use or severity markers, not causal effects.
"""
    path.write_text(text, encoding="utf-8")


def main() -> None:
    args = parse_args()
    repo = args.repo_root
    local = args.local_data_dir

    model_path = local / "new_data" / "modeling_table_72h_readmission.csv"
    cohort_path = local / "cohort_base.csv"
    treatments_path = local / "treatments.csv"

    model = pd.read_csv(model_path, low_memory=False)
    cohort = pd.read_csv(cohort_path, low_memory=False)
    treatments = pd.read_csv(treatments_path, low_memory=False)

    (repo / "data/schema").mkdir(parents=True, exist_ok=True)
    (repo / "reports/tables").mkdir(parents=True, exist_ok=True)
    (repo / "docs").mkdir(parents=True, exist_ok=True)

    schema_table(model).to_csv(repo / "data/schema/modeling_table_schema.csv", index=False)
    schema_table(cohort).to_csv(repo / "data/schema/cohort_base_schema.csv", index=False)
    schema_table(treatments).to_csv(repo / "data/schema/treatments_schema.csv", index=False)

    readm = model["readmission_72h"].fillna(0).astype(int)
    death = model["death_within_72h_after_icu_flag_label"].fillna(0).astype(int)
    composite = (readm.eq(1) | death.eq(1)).astype(int)
    clean_mask = (
        model["observation_issue_flag"].eq(0)
        & model["possible_planned_readmission_flag"].eq(0)
        & model["possible_transfer_continuation_flag"].eq(0)
    )
    label_rows = [
        {"metric": "model_rows", "value": len(model)},
        {"metric": "unique_subjects", "value": int(model["subject_id"].nunique())},
        {"metric": "readmission_72h_positive", "value": int(readm.sum())},
        {"metric": "death_72h_positive", "value": int(death.sum())},
        {"metric": "composite_positive", "value": int(composite.sum())},
        {"metric": "composite_prevalence", "value": float(composite.mean())},
        {"metric": "observation_issue_flag_rows", "value": int(model["observation_issue_flag"].sum())},
        {"metric": "possible_planned_readmission_flag_rows", "value": int(model["possible_planned_readmission_flag"].sum())},
        {"metric": "possible_transfer_continuation_flag_rows", "value": int(model["possible_transfer_continuation_flag"].sum())},
        {"metric": "clean_sensitivity_rows", "value": int(clean_mask.sum())},
        {"metric": "clean_sensitivity_positive", "value": int(composite[clean_mask].sum())},
        {"metric": "clean_sensitivity_prevalence", "value": float(composite[clean_mask].mean())},
    ]
    pd.DataFrame(label_rows).to_csv(repo / "reports/tables/label_summary.csv", index=False)

    stay_sets = {
        "cohort_stays": set(cohort["stay_id"].dropna().astype(int)),
        "model_stays": set(model["index_stay_id"].dropna().astype(int)),
        "treatment_nonmissing_stays": set(treatments["stay_id"].dropna().astype(int)),
    }
    if args.timeseries_csv:
        ts_stays: set[int] = set()
        for chunk in pd.read_csv(args.timeseries_csv, usecols=["stay_id"], chunksize=500_000):
            ts_stays.update(chunk["stay_id"].dropna().astype(int).unique().tolist())
        stay_sets["timeseries_stays"] = ts_stays

    overlap_rows = []
    names = list(stay_sets)
    for name in names:
        overlap_rows.append({"comparison": name, "count": len(stay_sets[name])})
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            overlap_rows.append({
                "comparison": f"{left}_not_in_{right}",
                "count": len(stay_sets[left] - stay_sets[right]),
            })
            overlap_rows.append({
                "comparison": f"{right}_not_in_{left}",
                "count": len(stay_sets[right] - stay_sets[left]),
            })
    pd.DataFrame(overlap_rows).to_csv(repo / "reports/tables/stay_overlap_summary.csv", index=False)

    smd = build_feature_smd(model, repo / "src/models/run_marker_aware.py")
    smd.to_csv(repo / "reports/tables/feature_smd_summary.csv", index=False)
    smd.head(25).to_csv(repo / "reports/tables/top_25_feature_smd.csv", index=False)

    summary = {
        "cohort_rows": len(cohort),
        "model_rows": len(model),
        "composite_positive": int(composite.sum()),
        "composite_prevalence": float(composite.mean()),
        "clean_rows": int(clean_mask.sum()),
        "clean_positive": int(composite[clean_mask].sum()),
        "timeseries_matches_cohort": bool(
            "timeseries_stays" in stay_sets and stay_sets["timeseries_stays"] == stay_sets["cohort_stays"]
        ),
        "model_not_in_timeseries": len(
            stay_sets["model_stays"] - stay_sets.get("timeseries_stays", stay_sets["cohort_stays"])
        ),
    }
    write_quality_review(repo / "docs/data_quality_review.md", summary)


if __name__ == "__main__":
    main()
