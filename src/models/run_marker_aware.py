"""Marker-aware risk stratification for 72-hour ICU readmission or death after sepsis ICU discharge.

Reads the modeling table written by src/data/extract_bigquery_mimic.py, builds the 115-feature
set (58 baseline + 57 marker features), compares logistic regression, a calibrated ridge
classifier, XGBoost, and calibrated logistic regression with patient-grouped 5-fold CV against a
two-variable reference, adds patient-level bootstrap intervals, and writes aggregate tables and figures under outputs/ (git-ignored). "EXP1-1" in output names is the
experiment ID used in the course project.
"""

from __future__ import annotations

from collections.abc import Callable
from importlib.metadata import version
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

# ---------------------------------------------------------------------------
# Paths and constants
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
MODELING_TABLE = ROOT / "data" / "processed" / "modeling_table_72h_readmission.csv"
COHORT_BASE = ROOT / "data" / "interim" / "cohort_base.csv"

TABLES_DIR = ROOT / "outputs" / "tables"
FIG_DIR = ROOT / "outputs" / "figures" / "exp1_1"
REPORTS_DIR = ROOT / "reports"

SEED = 20260512
N_SPLITS = 5
LABEL_COL = "readmission_or_death_72h"
GROUP_COL = "subject_id"
N_BOOT = 1000
# Two bedside variables. If 115 features do not beat this, they add no ranking value.
SIMPLE_FEATURES = ["age", "sofa_total_last_24h"]

# Outcome / metadata columns that must NEVER enter feature matrix.
LEAKAGE_COLUMNS = {
    "readmission_72h",
    "readmission_or_death_72h",
    "death_within_72h_after_icu_flag_label",
    "death_within_72h_after_icu_flag",
    "icu_death_flag",
    "deathtime",
    "dischtime",
    "admittime",
    "icu_intime",
    "icu_outtime",
    "index_icu_intime",
    "index_icu_outtime",
    "next_icu_intime",
    "next_stay_id",
    "hours_to_next_icu",
    "has_next_icu_stay",
    "hospital_expire_flag",
    "discharged_within_72h_flag",
    "label_note",
    "label_definition",
    "subject_id",
    "hadm_id",
    "stay_id",
    "index_stay_id",
    "possible_planned_readmission_flag",
    "possible_transfer_continuation_flag",
    "observation_issue_flag",
    "procedureevents_near_next_flag",
    "procedures_icd_near_next_flag",
    "service_change_near_next_flag",
    "first_careunit",
    "last_careunit",
    "race",
    "admission_type",
    "admission_location",
    "discharge_location",
    "antibiotic_time",
    "culture_time",
    "suspected_infection_time",
    "sofa_time",
    "first_icu_stay_in_hadm_flag",
    "icu_los_days",
    "icu_los_hours",
}

# All charttime / timestamp suffixes we want to skip from features.
TIME_SUFFIXES = (
    "_charttime",
    "_endtime",
    "_starttime",
    "window_start",
    "window_end",
    "window_start_24h",
    "window_start_48h",
)


# ---------------------------------------------------------------------------
# Feature group classification
# ---------------------------------------------------------------------------
VITAL_PREFIXES = (
    "heart_rate_",
    "respiratory_rate_",
    "sbp_",
    "dbp_",
    "map_",
    "temperature_",
    "spo2_",
)
LAB_PREFIXES = (
    "lactate_",
    "ph_",
    "pao2_",
    "paco2_",
    "creatinine_",
    "bun_",
    "sodium_",
    "potassium_",
    "bicarbonate_",
    "glucose_",
    "wbc_",
    "platelet_",
    "hemoglobin_",
    "inr_",
    "ptt_",
    "bilirubin_",
)
SEVERITY_PREFIXES = ("sofa_", "gcs_", "sepsis3_")
TREATMENT_PREFIXES = (
    "antibiotic_",
    "fluid_",
    "urine_output_",
    "invasive_vent_",
    "noninvasive_support_",
    "vasopressor_",
    "rrt_",
)


def classify_group(col: str) -> str:
    """Return semantic feature group."""
    if col in {"age", "gender"}:
        return "demographics"
    if col.endswith(("_missing_flag_24h", "_missing_flag_48h")):
        return "measurement_missingness"
    if col.endswith(("_measured_flag_24h", "_measured_flag_48h")):
        return "measurement_missingness"
    if col.endswith(("_count_24h", "_count_48h")):
        return "measurement_missingness"
    if col in {
        "vitals_row_count_24h",
        "vitals_row_count_48h",
        "lab_row_count_24h",
        "lab_row_count_48h",
        "sofa_row_count_24h",
        "sofa_row_count_48h",
    }:
        return "measurement_missingness"
    if any(col.startswith(p) for p in VITAL_PREFIXES):
        return "vitals"
    if any(col.startswith(p) for p in LAB_PREFIXES):
        return "labs"
    if any(col.startswith(p) for p in SEVERITY_PREFIXES):
        return "severity"
    if any(col.startswith(p) for p in TREATMENT_PREFIXES):
        return "treatment_resource"
    return "other"


# ---------------------------------------------------------------------------
# Data prep
# ---------------------------------------------------------------------------
def ensure_output_dirs() -> None:
    for directory in (TABLES_DIR, FIG_DIR, REPORTS_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def load_data() -> pd.DataFrame:
    df = pd.read_csv(MODELING_TABLE).copy()
    keys = ["subject_id", "hadm_id", "index_stay_id"]
    if df.empty or df[keys].isna().any().any() or df.duplicated(keys).any():
        raise ValueError("Modeling rows must be nonempty with unique, nonmissing stay keys")
    # Missing outcomes are unknown, never evidence of no event.
    readm = df["readmission_72h"]
    death = df["death_within_72h_after_icu_flag_label"]
    if not readm.isin([0, 1]).all() or not death.isin([0, 1]).all():
        raise ValueError("Readmission and death labels must be complete binary outcomes")
    df[LABEL_COL] = ((readm == 1) | (death == 1)).astype(int)
    return df


def is_time_like(col: str) -> bool:
    return any(s in col for s in TIME_SUFFIXES) or "charttime" in col


def build_candidate_features(df: pd.DataFrame) -> list[str]:
    """All numeric columns - leakage - time fields. Prefer 24h window only."""
    candidates: list[str] = []
    for col in df.columns:
        if col in LEAKAGE_COLUMNS:
            continue
        if is_time_like(col):
            continue
        if col.endswith(("_48h", "_48h_numeric")):
            continue  # focus 24h window per project convention
        if col == "rrt_present_last_48h_numeric":
            continue
        s = df[col]
        # gender will be encoded separately
        if col == "gender":
            candidates.append(col)
            continue
        if not pd.api.types.is_numeric_dtype(s):
            continue
        candidates.append(col)
    return candidates


def encode_categoricals(X: pd.DataFrame) -> pd.DataFrame:
    out = X.copy()
    if "gender" in out.columns:
        out["gender"] = (out["gender"].astype(str).str.upper() == "M").astype(float)
    return out


# ---------------------------------------------------------------------------
# Group comparison (SMD)
# ---------------------------------------------------------------------------
def compute_smd(pos: pd.Series, neg: pd.Series) -> float:
    p = pd.to_numeric(pos, errors="coerce").dropna()
    n = pd.to_numeric(neg, errors="coerce").dropna()
    if len(p) < 5 or len(n) < 5:
        return np.nan
    mp, mn = p.mean(), n.mean()
    sp, sn = p.std(ddof=1), n.std(ddof=1)
    denom = np.sqrt((sp**2 + sn**2) / 2)
    if denom == 0 or not np.isfinite(denom):
        return np.nan
    return (mp - mn) / denom


def group_comparison(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    y = df[LABEL_COL]
    pos_mask = y == 1
    neg_mask = y == 0
    rows = []
    for col in features:
        s = pd.to_numeric(df[col], errors="coerce") if col != "gender" else df[col]
        p, n = s[pos_mask], s[neg_mask]
        try:
            pmean = float(pd.to_numeric(p, errors="coerce").mean())
            pmed = float(pd.to_numeric(p, errors="coerce").median())
            nmean = float(pd.to_numeric(n, errors="coerce").mean())
            nmed = float(pd.to_numeric(n, errors="coerce").median())
        except (TypeError, ValueError):
            pmean = pmed = nmean = nmed = np.nan
        miss_rate = float(df[col].isna().mean())
        smd = compute_smd(p, n)
        direction = "higher_in_positive" if (pd.notna(smd) and smd > 0) else "lower_in_positive"
        rows.append(
            {
                "feature_name": col,
                "feature_group": classify_group(col),
                "positive_mean": pmean,
                "positive_median": pmed,
                "negative_mean": nmean,
                "negative_median": nmed,
                "missing_rate": miss_rate,
                "smd": smd,
                "abs_smd": abs(smd) if pd.notna(smd) else np.nan,
                "direction": direction,
            }
        )
    return pd.DataFrame(rows).sort_values("abs_smd", ascending=False, na_position="last")


# ---------------------------------------------------------------------------
# Marker-aware feature set construction
# ---------------------------------------------------------------------------
CONSERVATIVE_BASELINE = [
    "age",
    "gender",
    "sepsis3_sofa_score",
    # vitals (24h) - mean/min/max/last for HR, RR, SBP, DBP, MAP, Temp, SpO2
    "heart_rate_mean_24h",
    "heart_rate_min_24h",
    "heart_rate_max_24h",
    "heart_rate_last_24h",
    "respiratory_rate_mean_24h",
    "respiratory_rate_min_24h",
    "respiratory_rate_max_24h",
    "respiratory_rate_last_24h",
    "sbp_mean_24h",
    "sbp_min_24h",
    "sbp_max_24h",
    "sbp_last_24h",
    "dbp_mean_24h",
    "dbp_min_24h",
    "dbp_max_24h",
    "dbp_last_24h",
    "map_mean_24h",
    "map_min_24h",
    "map_max_24h",
    "map_last_24h",
    "temperature_mean_24h",
    "temperature_min_24h",
    "temperature_max_24h",
    "temperature_last_24h",
    "spo2_mean_24h",
    "spo2_min_24h",
    "spo2_max_24h",
    "spo2_last_24h",
    # core labs (24h)
    "bun_mean_24h",
    "bun_max_24h",
    "bun_last_24h",
    "creatinine_mean_24h",
    "creatinine_max_24h",
    "creatinine_last_24h",
    "sodium_mean_24h",
    "sodium_max_24h",
    "sodium_last_24h",
    "potassium_mean_24h",
    "potassium_max_24h",
    "potassium_last_24h",
    "bicarbonate_mean_24h",
    "bicarbonate_min_24h",
    "bicarbonate_last_24h",
    "glucose_mean_24h",
    "glucose_max_24h",
    "glucose_last_24h",
    "hemoglobin_mean_24h",
    "hemoglobin_min_24h",
    "hemoglobin_last_24h",
    "wbc_mean_24h",
    "wbc_max_24h",
    "wbc_last_24h",
    "platelet_mean_24h",
    "platelet_min_24h",
    "platelet_last_24h",
]

# Historical feature choices informed by team EDA. Fixed for this script, but
# not evidence that feature development was independent of the evaluated data.
MARKER_AWARE_ADDITIONS = {
    # severity markers (full SOFA components & dynamics)
    "severity": [
        "sofa_total_mean_24h",
        "sofa_total_max_24h",
        "sofa_total_last_24h",
        "sofa_total_delta_24h",
        "sofa_respiration_max_24h",
        "sofa_respiration_last_24h",
        "sofa_coagulation_max_24h",
        "sofa_coagulation_last_24h",
        "sofa_liver_max_24h",
        "sofa_liver_last_24h",
        "sofa_cardiovascular_max_24h",
        "sofa_cardiovascular_last_24h",
        "sofa_cns_max_24h",
        "sofa_cns_last_24h",
        "sofa_renal_max_24h",
        "sofa_renal_last_24h",
        "gcs_mean_24h",
        "gcs_min_24h",
        "gcs_last_24h",
    ],
    # high-risk labs (selective measurement; lactate/abg/coag/bilirubin)
    "labs_high_risk": [
        "lactate_last_24h",
        "lactate_max_24h",
        "ph_last_24h",
        "ph_min_24h",
        "pao2_last_24h",
        "paco2_last_24h",
        "bilirubin_last_24h",
        "bilirubin_max_24h",
        "inr_last_24h",
        "inr_max_24h",
        "ptt_last_24h",
        "ptt_max_24h",
    ],
    # treatment/resource markers
    "treatment_resource": [
        "vasopressor_any_24h",
        "vasopressor_hours_24h",
        "invasive_vent_any_24h",
        "invasive_vent_hours_24h",
        "noninvasive_support_any_24h",
        "rrt_active_any_24h",
        "antibiotic_any_24h",
        "antibiotic_order_count_24h",
        "fluid_input_total_24h",
        "urine_output_total_24h",
        "urine_output_6hr_roll_last",
        "urine_output_12hr_roll_last",
        "urine_output_24hr_roll_last",
        "urine_output_last_value",
    ],
    # measurement / missingness markers (selective testing -> treatment intensity proxy)
    "measurement_missingness": [
        "lactate_measured_flag_24h",
        "lactate_missing_flag_24h",
        "ph_missing_flag_24h",
        "pao2_missing_flag_24h",
        "paco2_missing_flag_24h",
        "bilirubin_missing_flag_24h",
        "inr_missing_flag_24h",
        "ptt_missing_flag_24h",
        "urine_output_measured_flag_24h",
        "lactate_count_24h",
        "lab_row_count_24h",
        "vitals_row_count_24h",
    ],
}


def build_marker_aware_feature_set(df: pd.DataFrame) -> tuple[list[str], pd.DataFrame]:
    """Return final feature list + feature-list DataFrame."""
    expected = CONSERVATIVE_BASELINE + [
        name for names in MARKER_AWARE_ADDITIONS.values() for name in names
    ]
    missing = sorted(set(expected) - set(df.columns))
    if missing:
        raise ValueError(f"Missing required model features: {', '.join(missing)}")
    feats: list[str] = []
    rows = []

    def add(name: str, group: str, set_tag: str, reason: str) -> None:
        if name in df.columns and name not in feats:
            feats.append(name)
            rows.append(
                {
                    "feature_name": name,
                    "feature_group": group,
                    "feature_set": set_tag,
                    "missing_rate": float(df[name].isna().mean()),
                    "included_in_model": True,
                    "leakage_excluded_reason": "",
                    "reason_for_addition": reason,
                }
            )

    for c in CONSERVATIVE_BASELINE:
        add(
            c,
            classify_group(c),
            "conservative_baseline",
            "low-missing, clinically established vital/lab/severity context",
        )

    for g, cols in MARKER_AWARE_ADDITIONS.items():
        for c in cols:
            if g == "severity":
                reason = "expanded SOFA component / GCS / SOFA dynamics — organ-failure marker"
            elif g == "labs_high_risk":
                reason = "selective high-risk labs (lactate/ABG/coag/bilirubin) — perfusion & organ stress marker"
            elif g == "treatment_resource":
                reason = "treatment-intensity proxy reflecting clinician concern at discharge"
            else:
                reason = "measurement/missingness marker — selective testing proxy"
            add(c, classify_group(c), "marker_aware_addition", reason)

    feat_df = pd.DataFrame(rows)

    # Also log leakage exclusions
    leakage_rows = []
    for lc in sorted(LEAKAGE_COLUMNS):
        if lc in df.columns:
            leakage_rows.append(
                {
                    "feature_name": lc,
                    "feature_group": "metadata_or_outcome",
                    "feature_set": "leakage_excluded",
                    "missing_rate": float(df[lc].isna().mean()),
                    "included_in_model": False,
                    "leakage_excluded_reason": "outcome/metadata/post-index information or identifier",
                    "reason_for_addition": "",
                }
            )
    full = pd.concat([feat_df, pd.DataFrame(leakage_rows)], ignore_index=True)
    return feats, full


# ---------------------------------------------------------------------------
# Modeling utilities
# ---------------------------------------------------------------------------
def make_lr_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=5000,
                    solver="lbfgs",
                    C=1.0,
                ),
            ),
        ]
    )


def make_xgb_pipeline(scale_pos_weight: float) -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            (
                "clf",
                XGBClassifier(
                    n_estimators=400,
                    max_depth=4,
                    learning_rate=0.05,
                    subsample=0.9,
                    colsample_bytree=0.8,
                    min_child_weight=5,
                    reg_lambda=1.0,
                    eval_metric="logloss",
                    tree_method="hist",
                    random_state=SEED,
                    scale_pos_weight=scale_pos_weight,
                    n_jobs=4,
                ),
            ),
        ]
    )


def compute_scale_pos_weight(y: pd.Series) -> float:
    """Compute XGBoost's class weight from one training fold only."""
    positive = int((y == 1).sum())
    negative = int((y == 0).sum())
    if positive == 0 or negative == 0:
        raise ValueError("Each training fold must contain both outcome classes")
    return float(negative / positive)


def make_ridge_pipeline(cv: Any = 3) -> Any:
    """Ridge classifier (L2 regression on +/-1 labels), calibrated to produce probabilities."""
    base = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
            (
                "clf",
                RidgeClassifier(
                    alpha=1.0,
                    class_weight="balanced",
                    solver="auto",
                ),
            ),
        ]
    )
    # RidgeClassifier has no predict_proba; wrap with CalibratedClassifierCV
    return CalibratedClassifierCV(base, cv=cv, method="sigmoid")


def make_calibrated_lr(cv: Any = 3) -> Any:
    base = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=5000,
                    solver="lbfgs",
                    C=1.0,
                ),
            ),
        ]
    )
    return CalibratedClassifierCV(base, cv=cv, method="sigmoid")


def top_k_metrics(y_true: np.ndarray, y_score: np.ndarray, k: float) -> tuple[float, float, float]:
    """Event rate, lift over prevalence, and share of all events captured in the top k fraction."""
    y_true, y_score = _validate_predictions(y_true, y_score, probabilities=False)
    order = np.argsort(-y_score, kind="stable")
    return _top_k_metrics_from_order(y_true, order, k)


def _top_k_metrics_from_order(
    y_true: np.ndarray, order: np.ndarray, k: float
) -> tuple[float, float, float]:
    """Compute top-k metrics from one shared descending-score order."""
    if not 0 < k <= 1:
        raise ValueError("k must be in (0, 1]")
    n = len(y_true)
    if n == 0:
        return np.nan, np.nan, np.nan
    cutoff = max(int(np.ceil(k * n)), 1)
    sorted_y = y_true[order]
    event_count = float(sorted_y[:cutoff].sum())
    event_rate = event_count / cutoff
    base = float(y_true.mean())
    lift = event_rate / base if base > 0 else np.nan
    total_events = float(y_true.sum())
    capture = event_count / total_events if total_events > 0 else np.nan
    return event_rate, lift, capture


def _make_cv_splits(
    X: pd.DataFrame, y: pd.Series, groups: pd.Series | None
) -> tuple[list[tuple[np.ndarray, np.ndarray]], str]:
    """Materialize deterministic outer folds once for all model comparisons."""
    _validate_cv_inputs(X, y, groups)
    splitter = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    splits = list(splitter.split(X, y, groups=groups))
    _validate_splits(splits, y, groups)
    return splits, "StratifiedGroupKFold(subject_id)"


def _make_inner_calibration_cv(
    X_train: pd.DataFrame, y_train: pd.Series, groups_train: pd.Series | None, fold: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Build calibration folds inside an outer training fold.

    When subject IDs are available, the calibration folds keep each subject in
    one fold as well. This prevents the inner sigmoid calibration step from
    seeing the same patient's rows in both its fit and calibration partitions.
    """
    _validate_cv_inputs(X_train, y_train, groups_train)
    splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED + fold)
    splits = list(splitter.split(X_train, y_train, groups=groups_train))
    _validate_splits(splits, y_train, groups_train)
    return splits


def _validate_cv_inputs(X, y, groups) -> None:
    if groups is None or len(groups) != len(y) or groups.isna().any():
        raise ValueError("Grouped validation requires one nonmissing subject ID per row")
    if len(X) != len(y) or not X.index.equals(y.index) or not y.index.equals(groups.index):
        raise ValueError("X, y and groups must have aligned rows and indices")
    if not y.isin([0, 1]).all() or y.nunique() != 2:
        raise ValueError("Validation requires complete binary outcomes with both classes")


def _validate_splits(splits, y, groups) -> None:
    """Reject incomplete OOF predictions, patient overlap and undefined fold metrics."""
    visits = np.zeros(len(y), dtype=int)
    if not splits:
        raise ValueError("At least one validation fold is required")
    for train, valid in splits:
        joined = np.concatenate([train, valid])
        if len(joined) != len(y) or not np.array_equal(np.sort(joined), np.arange(len(y))):
            raise ValueError("Each fold must partition every row exactly once")
        if not set(groups.iloc[train]).isdisjoint(groups.iloc[valid]):
            raise ValueError("A subject appears in both training and validation")
        if y.iloc[train].nunique() != 2 or y.iloc[valid].nunique() != 2:
            raise ValueError("Each training and validation fold must contain both outcome classes")
        visits[valid] += 1
    if not np.all(visits == 1):
        raise ValueError("Every row must receive exactly one OOF prediction")


def _validate_predictions(
    y_true, probability, *, probabilities=True
) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y_true)
    p = np.asarray(probability, dtype=float)
    if y.ndim != 1 or p.ndim != 1 or len(y) != len(p) or len(y) == 0:
        raise ValueError("Labels and probabilities must be nonempty aligned vectors")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("Labels must be complete binary outcomes")
    if not np.isfinite(p).all() or (probabilities and ((p < 0) | (p > 1)).any()):
        raise ValueError("Probabilities must be finite and in [0, 1]")
    return y.astype(int), p


def threshold_sweep(
    y_true, probability, thresholds=(0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5)
) -> pd.DataFrame:
    """Descriptive OOF alert burden at fixed thresholds; does not choose a cutoff."""
    y, p = _validate_predictions(y_true, probability)
    rows = []
    for threshold in thresholds:
        if not np.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("Thresholds must be finite and in [0, 1]")
        alert = p >= threshold
        tp = int(((y == 1) & alert).sum())
        fp = int(((y == 0) & alert).sum())
        fn = int(((y == 1) & ~alert).sum())
        tn = int(((y == 0) & ~alert).sum())
        rows.append(
            {
                "threshold": threshold,
                "n": len(y),
                "n_alert": tp + fp,
                "alert_rate": float(alert.mean()),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
                "precision": tp / (tp + fp) if tp + fp else np.nan,
                "recall": tp / (tp + fn) if tp + fn else np.nan,
                "specificity": tn / (tn + fp) if tn + fp else np.nan,
            }
        )
    return pd.DataFrame(rows)


def calibration_bins(y_true, probability, n_bins=10) -> pd.DataFrame:
    """Equal-width bins; tied probabilities stay together, including p=0 and p=1."""
    y, p = _validate_predictions(y_true, probability)
    if not isinstance(n_bins, int) or n_bins < 1:
        raise ValueError("n_bins must be a positive integer")
    bin_id = np.minimum((p * n_bins).astype(int), n_bins - 1)
    work = pd.DataFrame({"bin": bin_id, "outcome": y, "probability": p})
    bins = (
        work.groupby("bin")
        .agg(
            n=("outcome", "size"),
            event_rate=("outcome", "mean"),
            mean_predicted_risk=("probability", "mean"),
        )
        .reset_index()
    )
    bins["lower_bound"] = bins["bin"] / n_bins
    bins["upper_bound"] = (bins["bin"] + 1) / n_bins
    bins["absolute_gap"] = (bins["event_rate"] - bins["mean_predicted_risk"]).abs()
    return bins


def cross_validate(
    X: pd.DataFrame,
    y: pd.Series,
    build_fn,
    model_name: str,
    groups: pd.Series | None = None,
    splits: list[tuple[np.ndarray, np.ndarray]] | None = None,
    calibration: bool = False,
    model_kwargs_fn: Callable[[pd.Series, pd.Series | None, int], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    _validate_cv_inputs(X, y, groups)
    if splits is None:
        split_iter, cv_strategy = _make_cv_splits(X, y, groups)
    else:
        split_iter = splits
        _validate_splits(split_iter, y, groups)
        cv_strategy = "StratifiedGroupKFold(subject_id)"

    oof_prob = np.full(len(y), np.nan)
    oof_reference = np.full(len(y), np.nan)
    fold_metrics = []
    for fold, (tr, va) in enumerate(split_iter, 1):
        model_kwargs: dict[str, Any] = {}
        if calibration:
            inner_cv = _make_inner_calibration_cv(
                X.iloc[tr], y.iloc[tr], groups.iloc[tr] if groups is not None else None, fold
            )
            model_kwargs["cv"] = inner_cv
        if model_kwargs_fn is not None:
            model_kwargs.update(
                model_kwargs_fn(y.iloc[tr], groups.iloc[tr] if groups is not None else None, fold)
            )
        model = build_fn(**model_kwargs)
        model.fit(X.iloc[tr], y.iloc[tr])
        prob = model.predict_proba(X.iloc[va])[:, 1]
        _validate_predictions(y.iloc[va], prob)
        oof_prob[va] = prob
        oof_reference[va] = y.iloc[tr].mean()
        yv = y.iloc[va].values
        fold_metrics.append(
            {
                "fold": fold,
                "train_n": len(tr),
                "validation_n": len(va),
                "train_prevalence": float(y.iloc[tr].mean()),
                "validation_prevalence": float(y.iloc[va].mean()),
                "auroc": roc_auc_score(yv, prob),
                "auprc": average_precision_score(yv, prob),
                "brier": brier_score_loss(yv, prob),
            }
        )
    fold_df = pd.DataFrame(fold_metrics)
    prev = float(y.mean())
    top_k = {}
    order = np.argsort(-oof_prob, kind="stable")
    for k in (0.05, 0.10, 0.15, 0.20):
        rate, lift, capture = _top_k_metrics_from_order(y.values, order, k)
        pct = round(k * 100)
        top_k[f"top{pct}_event_rate"] = rate
        top_k[f"top{pct}_lift"] = lift
        top_k[f"top{pct}_capture"] = capture
    return {
        "model_name": model_name,
        "n": len(y),
        "positive_count": int(y.sum()),
        "prevalence": prev,
        "n_features": X.shape[1],
        "cv_strategy": cv_strategy,
        "auroc_mean": float(fold_df["auroc"].mean()),
        "auroc_std": float(fold_df["auroc"].std()),
        "auprc_mean": float(fold_df["auprc"].mean()),
        "auprc_std": float(fold_df["auprc"].std()),
        "auprc_over_prevalence": float(fold_df["auprc"].mean() / prev) if prev > 0 else np.nan,
        "brier_mean": float(fold_df["brier"].mean()),
        "brier_oof": float(brier_score_loss(y, oof_prob)),
        "brier_train_prevalence_reference": float(brier_score_loss(y, oof_reference)),
        **top_k,
        "oof_prob": oof_prob,
        "fold_metrics": fold_df,
    }


INTERVAL_METRICS = {"auroc": roc_auc_score, "auprc": average_precision_score}


def bootstrap_intervals(
    y: np.ndarray,
    scores: dict[str, np.ndarray],
    groups: np.ndarray,
    reference: str,
    n_boot: int = 1000,
    seed: int = 0,
) -> pd.DataFrame:
    """95% percentile intervals per model, and for the paired difference from the reference.

    Resamples patients, not rows, because one patient can have several ICU stays. Models are not
    refitted, so the intervals cover sampling of patients and leave out training variability.
    """
    y = np.asarray(y).astype(int)
    if reference not in scores:
        raise ValueError(f"Unknown reference model: {reference}")
    if any(len(s) != len(y) for s in scores.values()) or len(groups) != len(y):
        raise ValueError("Labels, scores and groups must have the same length")
    if len(np.unique(y)) != 2:
        raise ValueError("Both outcome classes are required")
    _, patient = np.unique(np.asarray(groups), return_inverse=True)
    n_patients = patient.max() + 1
    rng = np.random.default_rng(seed)

    point = {(m, k): f(y, s) for m, s in scores.items() for k, f in INTERVAL_METRICS.items()}
    draws = {key: [] for key in point}
    while len(draws[reference, "auroc"]) < n_boot:
        weight = np.bincount(rng.integers(n_patients, size=n_patients), minlength=n_patients)[
            patient
        ]
        if len(np.unique(y[weight > 0])) != 2:
            continue
        for (model, metric), values in draws.items():
            values.append(INTERVAL_METRICS[metric](y, scores[model], sample_weight=weight))

    rows = []
    for (model, metric), estimate in point.items():
        values = np.asarray(draws[model, metric])
        gap = values - np.asarray(draws[reference, metric])
        lower, upper = np.quantile(values, [0.025, 0.975])
        gap_lower, gap_upper = np.quantile(gap, [0.025, 0.975])
        rows.append(
            {
                "model_name": model,
                "metric": metric,
                "estimate": estimate,
                "lower_95": lower,
                "upper_95": upper,
                "reference": reference,
                "difference": estimate - point[reference, metric],
                "difference_lower_95": gap_lower,
                "difference_upper_95": gap_upper,
                "n_rows": len(y),
                "n_patients": n_patients,
                "n_boot": n_boot,
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
GROUP_COLORS = {
    "vitals": "#5B9BD5",
    "labs": "#ED7D31",
    "severity": "#A5A5A5",
    "treatment_resource": "#70AD47",
    "measurement_missingness": "#7030A0",
    "demographics": "#BFBFBF",
    "other": "#404040",
    "metadata_or_outcome": "#C00000",
}


def fig_cohort_flow(cohort_n: int, modeling_n: int, readm_pos: int, comp_pos: int) -> None:
    _fig, ax = plt.subplots(figsize=(8, 5))
    labels = [
        "Cohort base\n(sepsis ICU stays)",
        "Modeling usable\n(label & 24h window)",
        "Readmission-only\npositive (EXP1)",
        "Composite positive\n(EXP1-1)",
    ]
    values = [cohort_n, modeling_n, readm_pos, comp_pos]
    colors = ["#4472C4", "#5B9BD5", "#ED7D31", "#C00000"]
    bars = ax.bar(labels, values, color=colors)
    for b, v in zip(bars, values):
        ax.text(
            b.get_x() + b.get_width() / 2,
            v,
            f"{v:,}",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )
    ax.set_ylabel("Number of ICU discharges")
    ax.set_title("EXP1-1 Cohort flow: sepsis ICU discharge -> composite outcome")
    ax.set_ylim(0, max(values) * 1.15)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "cohort_flow.png", dpi=160)
    plt.close()


def fig_outcome_composition(both: int, readm_only: int, death_only: int) -> None:
    _fig, ax = plt.subplots(figsize=(7, 5))
    labels = [
        "Readmission only\n(no 72h death)",
        "Death only\n(no readmission)",
        "Both readmission\n& death",
    ]
    values = [readm_only, death_only, both]
    colors = ["#ED7D31", "#C00000", "#7030A0"]
    bars = ax.bar(labels, values, color=colors)
    for b, v in zip(bars, values):
        ax.text(
            b.get_x() + b.get_width() / 2,
            v,
            f"{v:,}",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )
    ax.set_ylabel("Number of patients")
    ax.set_title("EXP1-1 Composite outcome (readmission OR death within 72h)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "outcome_composition.png", dpi=160)
    plt.close()


def fig_feature_group_summary(feat_df: pd.DataFrame) -> None:
    included = feat_df[feat_df["included_in_model"]]
    excluded = feat_df[~feat_df["included_in_model"]]
    counts = included.groupby("feature_group").size().sort_values(ascending=True)
    _fig, ax = plt.subplots(figsize=(8, 5))
    colors = [GROUP_COLORS.get(g, "#404040") for g in counts.index]
    bars = ax.barh(counts.index, counts.values, color=colors)
    for b, v in zip(bars, counts.values):
        ax.text(v + 0.5, b.get_y() + b.get_height() / 2, str(int(v)), va="center", fontsize=10)
    ax.set_xlabel("Number of features")
    ax.set_title(
        f"EXP1-1 Feature group composition (included={len(included)}, excluded={len(excluded)})"
    )
    plt.tight_layout()
    plt.savefig(FIG_DIR / "feature_group_summary.png", dpi=160)
    plt.close()


def fig_missingness(df: pd.DataFrame, feats: list[str]) -> None:
    miss = df[feats].isna().mean().sort_values(ascending=False).head(15)
    _fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(miss.index[::-1], (miss.values * 100)[::-1], color="#7030A0")
    for i, v in enumerate(miss.values[::-1]):
        ax.text(v * 100 + 0.5, i, f"{v * 100:.1f}%", va="center", fontsize=9)
    ax.set_xlabel("Missing rate (%)")
    ax.set_title("EXP1-1 Top 15 features by missing rate (selective measurement signal)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "missingness_top15.png", dpi=160)
    plt.close()


def fig_top_smd(gc: pd.DataFrame) -> None:
    top = gc.dropna(subset=["abs_smd"]).head(15).iloc[::-1]
    _fig, ax = plt.subplots(figsize=(10, 7))
    colors = [GROUP_COLORS.get(g, "#404040") for g in top["feature_group"]]
    bars = ax.barh(top["feature_name"], top["abs_smd"], color=colors)
    for b, v, d in zip(bars, top["abs_smd"], top["direction"]):
        tag = "↑pos" if d == "higher_in_positive" else "↓pos"
        ax.text(
            v + 0.005, b.get_y() + b.get_height() / 2, f"{v:.2f} {tag}", va="center", fontsize=9
        )
    ax.set_xlabel("|SMD| (positive vs negative group)")
    ax.set_title("EXP1-1 Top 15 features by group-difference (|SMD|)")
    # legend by group
    seen = []
    for g, c in GROUP_COLORS.items():
        if g in set(top["feature_group"]) and g not in seen:
            ax.bar(0, 0, color=c, label=g)
            seen.append(g)
    ax.legend(loc="lower right", fontsize=9, frameon=True)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "top_smd_features.png", dpi=160)
    plt.close()


def fig_pos_neg_compare(df: pd.DataFrame, features: list[str]) -> None:
    pos = df[df[LABEL_COL] == 1]
    neg = df[df[LABEL_COL] == 0]
    rows = []
    for f in features:
        rows.append(
            {
                "feature": f,
                "positive_median": float(pd.to_numeric(pos[f], errors="coerce").median()),
                "negative_median": float(pd.to_numeric(neg[f], errors="coerce").median()),
            }
        )
    cmp = pd.DataFrame(rows)
    n = len(cmp)
    x = np.arange(n)
    w = 0.4
    _fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(
        x - w / 2, cmp["negative_median"], w, color="#5B9BD5", label="Negative (no readm./death)"
    )
    ax.bar(
        x + w / 2, cmp["positive_median"], w, color="#C00000", label="Positive (readm. or death)"
    )
    ax.set_xticks(x)
    ax.set_xticklabels(cmp["feature"], rotation=35, ha="right", fontsize=9)
    ax.set_ylabel("Median value")
    ax.set_title("EXP1-1 Positive vs Negative group: selected discharge-window features")
    ax.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "positive_negative_feature_comparison.png", dpi=160)
    plt.close()


def fig_marker_expansion(feat_df: pd.DataFrame) -> None:
    inc = feat_df[feat_df["included_in_model"]]
    base = inc[inc["feature_set"] == "conservative_baseline"].groupby("feature_group").size()
    added = inc[inc["feature_set"] == "marker_aware_addition"].groupby("feature_group").size()
    groups = sorted(set(base.index) | set(added.index))
    base_vals = [int(base.get(g, 0)) for g in groups]
    add_vals = [int(added.get(g, 0)) for g in groups]
    x = np.arange(len(groups))
    _fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x, base_vals, color="#5B9BD5", label="Conservative baseline")
    ax.bar(x, add_vals, bottom=base_vals, color="#C00000", label="Marker-aware additions")
    for i, (a, b) in enumerate(zip(base_vals, add_vals)):
        total = a + b
        if a > 0:
            ax.text(i, a / 2, str(a), ha="center", va="center", color="white", fontsize=10)
        if b > 0:
            ax.text(i, a + b / 2, str(b), ha="center", va="center", color="white", fontsize=10)
        ax.text(
            i, total + 0.5, str(total), ha="center", va="bottom", fontsize=10, fontweight="bold"
        )
    ax.set_xticks(x)
    ax.set_xticklabels(groups, rotation=25, ha="right")
    ax.set_ylabel("Number of features")
    ax.set_title("EXP1-1 Marker-aware feature expansion (by feature group)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "marker_aware_feature_expansion.png", dpi=160)
    plt.close()


def fig_model_comparison(results_df: pd.DataFrame) -> None:
    _fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    names = results_df["model_name"].tolist()
    palette = ["#5B9BD5", "#70AD47", "#ED7D31", "#7030A0", "#A5A5A5"]
    colors = palette[: len(names)]
    axes[0].bar(
        names, results_df["auroc_mean"], yerr=results_df["auroc_std"], color=colors, capsize=4
    )
    for i, m in enumerate(results_df["auroc_mean"]):
        axes[0].text(i, m, f"{m:.3f}", ha="center", va="bottom", fontsize=10)
    axes[0].set_ylim(0, 1)
    axes[0].set_title("AUROC (5-fold CV)")
    axes[0].set_ylabel("AUROC")

    axes[1].bar(
        names, results_df["auprc_mean"], yerr=results_df["auprc_std"], color=colors, capsize=4
    )
    for i, m in enumerate(results_df["auprc_mean"]):
        axes[1].text(i, m, f"{m:.3f}", ha="center", va="bottom", fontsize=10)
    axes[1].set_ylim(0, max(0.4, results_df["auprc_mean"].max() * 1.3))
    axes[1].set_title("AUPRC (5-fold CV)")
    axes[1].set_ylabel("AUPRC")
    prev = float(results_df["prevalence"].iloc[0])
    axes[1].axhline(prev, color="gray", linestyle="--", label=f"prevalence={prev:.3f}")
    axes[1].legend()
    plt.suptitle("EXP1-1 Model comparison")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "model_comparison.png", dpi=160)
    plt.close()


def fig_risk_decile(y: np.ndarray, prob: np.ndarray, model_name: str) -> pd.DataFrame:
    order = np.argsort(-prob, kind="stable")
    y_sorted = y[order]
    n = len(y)
    deciles = np.array_split(np.arange(n), 10)
    rows = []
    for i, idx in enumerate(deciles, 1):
        rows.append(
            {
                "decile": i,
                "n": len(idx),
                "events": int(y_sorted[idx].sum()),
                "event_rate": float(y_sorted[idx].mean()),
            }
        )
    decile_df = pd.DataFrame(rows)
    _fig, ax = plt.subplots(figsize=(9, 5))
    colors = plt.cm.Reds(np.linspace(0.9, 0.3, 10))
    bars = ax.bar(decile_df["decile"].astype(str), decile_df["event_rate"] * 100, color=colors)
    for b, r in zip(bars, decile_df["event_rate"]):
        ax.text(
            b.get_x() + b.get_width() / 2,
            r * 100,
            f"{r * 100:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    prev = float(y.mean()) * 100
    ax.axhline(prev, color="black", linestyle="--", label=f"overall prevalence={prev:.2f}%")
    ax.set_xlabel("Risk decile (1 = highest predicted risk)")
    ax.set_ylabel("Observed event rate (%)")
    ax.set_title(f"EXP1-1 Risk stratification by decile — {model_name}")
    ax.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "risk_decile.png", dpi=160)
    plt.close()
    return decile_df


def fig_calibration(y: np.ndarray, prob: np.ndarray, brier: float, model_name: str) -> None:
    frac_pos, mean_pred = calibration_curve(y, prob, n_bins=10, strategy="quantile")
    _fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "--", color="gray", label="perfect")
    ax.plot(mean_pred, frac_pos, "o-", color="#C00000", label=model_name)
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed event fraction")
    ax.set_title(f"EXP1-1 Calibration curve — {model_name}\nBrier={brier:.4f}")
    ax.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "calibration_curve.png", dpi=160)
    plt.close()


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
def main() -> dict[str, Any]:
    ensure_output_dirs()
    print("[1/8] Loading data...")
    df_raw = load_data()
    print(f"  modeling_table rows: {len(df_raw)}")

    cohort_base_n = pd.read_csv(COHORT_BASE).shape[0]
    readm_pos = int((df_raw["readmission_72h"] == 1).sum())
    death_pos = int((df_raw["death_within_72h_after_icu_flag_label"] == 1).sum())
    both = int(
        (
            (df_raw["readmission_72h"] == 1)
            & (df_raw["death_within_72h_after_icu_flag_label"] == 1)
        ).sum()
    )
    readm_only = readm_pos - both
    death_only = death_pos - both
    comp_pos = int((df_raw[LABEL_COL] == 1).sum())
    print(
        f"  cohort_base={cohort_base_n} modeling={len(df_raw)} "
        f"readm={readm_pos} comp={comp_pos} (readm_only={readm_only}, "
        f"death_only={death_only}, both={both})"
    )

    sensitivity_rows = []
    sensitivity_rows.append(
        {
            "analysis_set": "all_modeling_rows",
            "n": len(df_raw),
            "positive": comp_pos,
            "prevalence": comp_pos / len(df_raw),
        }
    )
    required_flags = [
        "observation_issue_flag",
        "possible_planned_readmission_flag",
        "possible_transfer_continuation_flag",
    ]
    if all(c in df_raw.columns for c in required_flags):
        clean_mask = (
            (df_raw["observation_issue_flag"] == 0)
            & (df_raw["possible_planned_readmission_flag"] == 0)
            & (df_raw["possible_transfer_continuation_flag"] == 0)
        )
        clean_df = df_raw.loc[clean_mask]
        clean_pos = int((clean_df[LABEL_COL] == 1).sum())
        sensitivity_rows.append(
            {
                "analysis_set": "excluding_observation_planned_transfer_flags",
                "n": len(clean_df),
                "positive": clean_pos,
                "prevalence": clean_pos / len(clean_df) if len(clean_df) else np.nan,
            }
        )
    pd.DataFrame(sensitivity_rows).to_csv(
        TABLES_DIR / "exp1_1_sensitivity_cohort_counts.csv", index=False
    )

    print("[2/8] Building candidate feature pool & group comparison...")
    candidates = build_candidate_features(df_raw)
    print(f"  candidate numeric features: {len(candidates)}")

    df = encode_categoricals(df_raw)
    gc_df = group_comparison(df, candidates)
    gc_df["bias_warning"] = gc_df.apply(
        lambda r: (
            "measurement_bias"
            if r["feature_group"] == "measurement_missingness"
            else (
                "treatment_marker"
                if r["feature_group"] == "treatment_resource"
                else "relatively_clean"
            )
        ),
        axis=1,
    )
    gc_df.to_csv(TABLES_DIR / "exp1_1_group_comparison.csv", index=False)
    print("  saved group comparison: outputs/tables/exp1_1_group_comparison.csv")

    print("[3/8] Building marker-aware expanded feature set...")
    feats, feat_list_df = build_marker_aware_feature_set(df_raw)
    print(f"  final modeling features: {len(feats)}")
    feat_list_df.to_csv(TABLES_DIR / "exp1_1_feature_list.csv", index=False)

    # Build "added marker features" CSV (group_comparison enriched for additions)
    added = feat_list_df[feat_list_df["feature_set"] == "marker_aware_addition"].copy()
    added = added.merge(
        gc_df[["feature_name", "smd", "abs_smd", "direction", "missing_rate"]],
        on="feature_name",
        how="left",
        suffixes=("", "_gc"),
    )
    added["bias_warning"] = added["feature_group"].map(
        lambda g: (
            "measurement_bias"
            if g == "measurement_missingness"
            else ("treatment_marker" if g == "treatment_resource" else "relatively_clean")
        )
    )
    added_out = added[
        [
            "feature_name",
            "feature_group",
            "smd",
            "direction",
            "missing_rate",
            "reason_for_addition",
            "bias_warning",
        ]
    ]
    added_out.to_csv(TABLES_DIR / "exp1_1_added_marker_features.csv", index=False)

    print("[4/8] Preparing X / y...")
    X = df[feats].copy()
    y = df[LABEL_COL].astype(int)
    if GROUP_COL not in df_raw.columns:
        raise ValueError(
            f"{GROUP_COL} is required for the published patient-grouped validation contract"
        )
    groups = df_raw[GROUP_COL].reset_index(drop=True)
    if groups.isna().any():
        raise ValueError(f"{GROUP_COL} contains missing values; grouped validation cannot proceed")
    print(f"  X shape: {X.shape}, y positive: {int(y.sum())}, prevalence: {y.mean():.4f}")
    repeated_subjects = int((groups.value_counts() > 1).sum())
    print(
        f"  CV strategy: StratifiedGroupKFold by {GROUP_COL} "
        f"({repeated_subjects:,} repeated subjects kept within folds)"
    )
    outer_splits, _ = _make_cv_splits(X, y, groups)

    print("[5/8] Training models with 5-fold CV...")
    lr_res = cross_validate(X, y, make_lr_pipeline, "Logistic Regression", groups, outer_splits)
    print(f"  LR    AUROC={lr_res['auroc_mean']:.3f} AUPRC={lr_res['auprc_mean']:.3f}")
    ridge_res = cross_validate(
        X, y, make_ridge_pipeline, "Ridge Classifier", groups, outer_splits, calibration=True
    )
    print(f"  Ridge AUROC={ridge_res['auroc_mean']:.3f} AUPRC={ridge_res['auprc_mean']:.3f}")
    xgb_res = cross_validate(
        X,
        y,
        make_xgb_pipeline,
        "XGBoost",
        groups,
        outer_splits,
        model_kwargs_fn=lambda y_train, _groups, _fold: {
            "scale_pos_weight": compute_scale_pos_weight(y_train)
        },
    )
    print(f"  XGB   AUROC={xgb_res['auroc_mean']:.3f} AUPRC={xgb_res['auprc_mean']:.3f}")
    cal_res = cross_validate(
        X, y, make_calibrated_lr, "Calibrated LR", groups, outer_splits, calibration=True
    )
    print(f"  CalLR AUROC={cal_res['auroc_mean']:.3f} AUPRC={cal_res['auprc_mean']:.3f}")

    simple_res = cross_validate(
        X[SIMPLE_FEATURES],
        y,
        make_calibrated_lr,
        "Age + SOFA (reference)",
        groups,
        outer_splits,
        calibration=True,
    )
    print(f"  Ref   AUROC={simple_res['auroc_mean']:.3f} AUPRC={simple_res['auprc_mean']:.3f}")

    all_results = [lr_res, ridge_res, xgb_res, cal_res, simple_res]
    results_df = pd.DataFrame(
        [{k: v for k, v in r.items() if k not in {"oof_prob", "fold_metrics"}} for r in all_results]
    )
    results_df.to_csv(TABLES_DIR / "exp1_1_model_results.csv", index=False)
    print("  saved model results: outputs/tables/exp1_1_model_results.csv")

    # Intervals on the pooled OOF predictions, for all rows and for rows whose 72-hour outcome was
    # observable: an event was recorded, or the patient was still in hospital after 72 hours.
    followed = (y == 1) | (df_raw["discharged_within_72h_flag"] == 0)
    interval_tables = []
    for name, mask in (("all_rows", y >= 0), ("observed_72h", followed)):
        table = bootstrap_intervals(
            y[mask].to_numpy(),
            {r["model_name"]: r["oof_prob"][mask.to_numpy()] for r in all_results},
            groups[mask.to_numpy()].to_numpy(),
            reference=simple_res["model_name"],
            n_boot=N_BOOT,
            seed=SEED,
        )
        table.insert(0, "analysis_set", name)
        table["prevalence"] = float(y[mask].mean())
        interval_tables.append(table)
    pd.concat(interval_tables, ignore_index=True).to_csv(
        TABLES_DIR / "exp1_1_bootstrap_intervals.csv", index=False
    )

    # Calibration summary
    cal_summary_rows = []
    threshold_tables = []
    bin_tables = []
    fold_tables = []
    for r in all_results:
        bins = calibration_bins(y, r["oof_prob"])
        bins.insert(0, "model_name", r["model_name"])
        bin_tables.append(bins)
        thresholds = threshold_sweep(y, r["oof_prob"])
        thresholds.insert(0, "model_name", r["model_name"])
        threshold_tables.append(thresholds)
        folds = r["fold_metrics"].copy()
        folds.insert(0, "model_name", r["model_name"])
        fold_tables.append(folds)
        cal_summary_rows.append(
            {
                "model_name": r["model_name"],
                "brier_fold_mean": r["brier_mean"],
                "brier_oof": r["brier_oof"],
                "brier_train_prevalence_reference": r["brier_train_prevalence_reference"],
                "auroc_fold_mean": r["auroc_mean"],
                "auprc_fold_mean": r["auprc_mean"],
                "mean_predicted_risk": float(np.mean(r["oof_prob"])),
                "observed_event_rate": float(y.mean()),
                "ece_uniform_10_bins": float((bins["n"] * bins["absolute_gap"]).sum() / len(y)),
            }
        )
    pd.DataFrame(cal_summary_rows).to_csv(
        TABLES_DIR / "exp1_1_calibration_summary.csv", index=False
    )
    pd.concat(bin_tables, ignore_index=True).to_csv(
        TABLES_DIR / "exp1_1_calibration_bins.csv", index=False
    )
    pd.concat(threshold_tables, ignore_index=True).to_csv(
        TABLES_DIR / "exp1_1_threshold_sweep.csv", index=False
    )
    pd.concat(fold_tables, ignore_index=True).to_csv(
        TABLES_DIR / "exp1_1_fold_metrics.csv", index=False
    )

    print("[6/8] Generating figures...")
    fig_cohort_flow(cohort_base_n, len(df_raw), readm_pos, comp_pos)
    fig_outcome_composition(both, readm_only, death_only)
    fig_feature_group_summary(feat_list_df)
    fig_missingness(df_raw, feats)
    fig_top_smd(gc_df)

    selected = [
        c
        for c in [
            "heart_rate_mean_24h",
            "respiratory_rate_mean_24h",
            "map_mean_24h",
            "sofa_total_last_24h",
            "lactate_last_24h",
            "urine_output_total_24h",
            "lab_row_count_24h",
            "vasopressor_hours_24h",
            "invasive_vent_hours_24h",
            "bun_last_24h",
        ]
        if c in df_raw.columns
    ]
    fig_pos_neg_compare(df_raw, selected)
    fig_marker_expansion(feat_list_df)
    fig_model_comparison(results_df)

    # Retain the team's historical primary model; do not select a winner from
    # this run's OOF metrics or imply the historical ranking must recur.
    primary = cal_res
    decile_df = fig_risk_decile(y.values, primary["oof_prob"], primary["model_name"])
    decile_df.to_csv(TABLES_DIR / "exp1_1_risk_decile_table.csv", index=False)

    # Calibration curve from Calibrated LR
    fig_calibration(y.values, cal_res["oof_prob"], cal_res["brier_oof"], "Calibrated LR")

    print("[7/8] Saving auxiliary summaries...")
    # Save final summary file containing the key narrative numbers
    summary = {
        "cohort_base_n": cohort_base_n,
        "modeling_n": len(df_raw),
        "readmission_positive_incl_death_overlap": readm_pos,
        "composite_positive": comp_pos,
        "composite_prevalence": comp_pos / len(df_raw),
        "readmission_only_subset": readm_only,
        "death_only_subset": death_only,
        "both_subset": both,
        "n_features_final": len(feats),
        "n_conservative": int((feat_list_df["feature_set"] == "conservative_baseline").sum()),
        "n_marker_aware_added": int((feat_list_df["feature_set"] == "marker_aware_addition").sum()),
        "n_leakage_excluded": int((feat_list_df["feature_set"] == "leakage_excluded").sum()),
        "lr": {k: lr_res[k] for k in lr_res if k not in {"oof_prob", "fold_metrics"}},
        "ridge": {k: ridge_res[k] for k in ridge_res if k not in {"oof_prob", "fold_metrics"}},
        "xgb": {k: xgb_res[k] for k in xgb_res if k not in {"oof_prob", "fold_metrics"}},
        "calibrated_lr": {k: cal_res[k] for k in cal_res if k not in {"oof_prob", "fold_metrics"}},
        "simple_reference": {
            k: simple_res[k] for k in simple_res if k not in {"oof_prob", "fold_metrics"}
        },
        "primary_model": primary["model_name"],
        "label_definitions": (
            sorted(df_raw["label_definition"].dropna().unique().tolist())
            if "label_definition" in df_raw
            else ["legacy_or_unspecified"]
        ),
        "validation": {
            "seed": SEED,
            "outer_folds": N_SPLITS,
            "inner_calibration_folds": 3,
            "group_column": GROUP_COL,
            "evaluation": "exploratory_grouped_oof",
            "feature_names": feats,
            "package_versions": {
                package: version(package)
                for package in ("numpy", "pandas", "scikit-learn", "xgboost")
            },
        },
    }
    import json

    (TABLES_DIR / "exp1_1_summary.json").write_text(json.dumps(summary, indent=2, default=str))

    print("[8/8] Done.")
    return summary


if __name__ == "__main__":
    main()
