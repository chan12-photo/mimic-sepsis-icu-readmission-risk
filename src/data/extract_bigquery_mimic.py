"""Extract the sepsis ICU discharge cohort, 72-hour labels, and pre-discharge features from MIMIC-IV.

Runs BigQuery queries against PhysioNet's MIMIC-IV v3.1 datasets and writes row-level CSVs under
data/interim and data/processed (both git-ignored). Every feature uses only data recorded at or
before the index ICU discharge time.

Requires PhysioNet credentialing and MIMIC_BILLING_PROJECT set to a Google Cloud billing project.
"""

from __future__ import annotations

import math
import os
from datetime import datetime
from pathlib import Path

import pandas as pd
from google.cloud import bigquery

BILLING_PROJECT = os.getenv("MIMIC_BILLING_PROJECT")
DATASET_HOSP = "physionet-data.mimiciv_3_1_hosp"
DATASET_ICU = "physionet-data.mimiciv_3_1_icu"
DATASET_DERIVED = "physionet-data.mimiciv_3_1_derived"

ROOT = Path(__file__).resolve().parents[2]
SQL_DIR = ROOT / "sql"
SRC_DIR = ROOT / "src" / "data"
INTERIM_DIR = ROOT / "data" / "interim"
PROCESSED_DIR = ROOT / "data" / "processed"
REPORTS_DIR = ROOT / "reports"
OUTPUT_TABLE_DIR = ROOT / "outputs" / "tables"

COHORT_CSV = INTERIM_DIR / "cohort_base.csv"
LABEL_CSV = INTERIM_DIR / "icu_readmission_label_72h.csv"
VITALS_24H_CSV = INTERIM_DIR / "discharge_window_vitals_24h.csv"
VITALS_48H_CSV = INTERIM_DIR / "discharge_window_vitals_48h.csv"
LABS_24H_CSV = INTERIM_DIR / "discharge_window_labs_24h.csv"
LABS_48H_CSV = INTERIM_DIR / "discharge_window_labs_48h.csv"
SOFA_CSV = INTERIM_DIR / "discharge_window_sofa.csv"
TREATMENT_CSV = INTERIM_DIR / "discharge_window_treatments.csv"
URINE_CSV = INTERIM_DIR / "urine_output_features.csv"
VENT_VASO_CSV = INTERIM_DIR / "ventilation_vasopressor_features.csv"
MODELING_CSV = PROCESSED_DIR / "modeling_table_72h_readmission.csv"

SCHEMA_CSV = OUTPUT_TABLE_DIR / "modeling_table_schema.csv"
MISSINGNESS_CSV = OUTPUT_TABLE_DIR / "modeling_table_missingness.csv"
LABEL_DIST_CSV = OUTPUT_TABLE_DIR / "label_distribution.csv"

EXTRACTION_LOG_MD = REPORTS_DIR / "extraction_log.md"

SQL_01 = SQL_DIR / "01_create_cohort_base.sql"
SQL_02 = SQL_DIR / "02_create_readmission_label_72h.sql"
SQL_03 = SQL_DIR / "03_extract_vitals_features.sql"
SQL_04 = SQL_DIR / "04_extract_lab_features.sql"
SQL_05 = SQL_DIR / "05_extract_sofa_features.sql"
SQL_06 = SQL_DIR / "06_extract_treatment_features.sql"
SQL_07 = SQL_DIR / "07_build_modeling_table.sql"

KEY_COLS = ["subject_id", "hadm_id", "index_stay_id"]

ANTIBIOTIC_REGEX = (
    r"(vancomycin|vanc|cef|ceft|piperacillin|tazobactam|ampicillin|amoxicillin|"
    r"penicillin|meropenem|ertapenem|imipenem|doripenem|aztreonam|linezolid|"
    r"daptomycin|metronidazole|clindamycin|levofloxacin|ciprofloxacin|moxifloxacin|"
    r"azithromycin|clarithromycin|doxycycline|minocycline|gentamicin|tobramycin|"
    r"amikacin|trimethoprim|sulfamethoxazole|rifampin|colistin|polymyxin|"
    r"tigecycline|fidaxomicin|nafcillin|oxacillin|ceftaroline)"
)
EXCLUDED_ABX_ROUTE_REGEX = r"(ophth|topical|otic|cream|ointment|vaginal|enema|lock)"

VITAL_SPECS = [
    ("heart_rate", "heart_rate"),
    ("respiratory_rate", "resp_rate"),
    ("sbp", "sbp"),
    ("dbp", "dbp"),
    ("map", "mbp"),
    ("temperature", "temperature"),
    ("spo2", "spo2"),
]

LAB_SOURCE_SPECS = [
    (
        "bg",
        DATASET_DERIVED,
        "bg",
        "b",
        [
            ("lactate", "lactate"),
            ("ph", "ph"),
            ("pao2", "po2"),
            ("paco2", "pco2"),
        ],
    ),
    (
        "chemistry",
        DATASET_DERIVED,
        "chemistry",
        "ch",
        [
            ("creatinine", "creatinine"),
            ("bun", "bun"),
            ("sodium", "sodium"),
            ("potassium", "potassium"),
            ("bicarbonate", "bicarbonate"),
            ("glucose", "glucose"),
        ],
    ),
    (
        "cbc",
        DATASET_DERIVED,
        "complete_blood_count",
        "cbc",
        [
            ("wbc", "wbc"),
            ("platelet", "platelet"),
            ("hemoglobin", "hemoglobin"),
        ],
    ),
    (
        "coag",
        DATASET_DERIVED,
        "coagulation",
        "cg",
        [
            ("inr", "inr"),
            ("ptt", "ptt"),
        ],
    ),
    (
        "enzyme",
        DATASET_DERIVED,
        "enzyme",
        "enz",
        [
            ("bilirubin", "bilirubin_total"),
        ],
    ),
]

SOFA_COMPONENT_SPECS = [
    ("respiration", "respiration_24hours"),
    ("coagulation", "coagulation_24hours"),
    ("liver", "liver_24hours"),
    ("cardiovascular", "cardiovascular_24hours"),
    ("cns", "cns_24hours"),
    ("renal", "renal_24hours"),
]


def ensure_dirs() -> None:
    for path in [SQL_DIR, SRC_DIR, INTERIM_DIR, PROCESSED_DIR, REPORTS_DIR, OUTPUT_TABLE_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def format_bytes(num_bytes: float | None) -> str:
    if num_bytes is None:
        return "n/a"
    if num_bytes == 0:
        return "0 B"
    units = ["B", "KB", "MB", "GB", "TB"]
    size = float(num_bytes)
    idx = min(int(math.log(size, 1024)), len(units) - 1)
    scaled = size / (1024**idx)
    return f"{scaled:.2f} {units[idx]}"


def quote_sql(value: str) -> str:
    return value.replace("'", "\\'")


def last_value_expr(condition: str, time_expr: str, value_expr: str) -> str:
    return (
        f"(ARRAY_AGG(IF({condition}, STRUCT({time_expr} AS event_time, CAST({value_expr} AS FLOAT64) AS value), NULL) "
        f"IGNORE NULLS ORDER BY {time_expr} DESC LIMIT 1)[SAFE_OFFSET(0)]).value"
    )


def first_value_expr(condition: str, time_expr: str, value_expr: str) -> str:
    return (
        f"(ARRAY_AGG(IF({condition}, STRUCT({time_expr} AS event_time, CAST({value_expr} AS FLOAT64) AS value), NULL) "
        f"IGNORE NULLS ORDER BY {time_expr} ASC LIMIT 1)[SAFE_OFFSET(0)]).value"
    )


def build_cohort_cte() -> str:
    return f"""
WITH sepsis_first_icu AS (
    SELECT
        s.subject_id,
        i.hadm_id,
        i.stay_id AS index_stay_id,
        i.intime AS index_icu_intime,
        i.outtime AS index_icu_outtime,
        i.first_careunit,
        i.last_careunit,
        i.los AS index_icu_los_days,
        ROW_NUMBER() OVER (PARTITION BY i.hadm_id ORDER BY i.intime, i.stay_id) AS icu_seq_in_hadm,
        s.antibiotic_time,
        s.culture_time,
        s.suspected_infection_time,
        s.sofa_time,
        s.sofa_score,
        s.respiration,
        s.coagulation,
        s.liver,
        s.cardiovascular,
        s.cns,
        s.renal,
        s.sepsis3
    FROM `{DATASET_DERIVED}.sepsis3` AS s
    JOIN `{DATASET_ICU}.icustays` AS i
      ON s.stay_id = i.stay_id
    WHERE s.sepsis3 IS TRUE
),
cohort AS (
    SELECT
        sf.subject_id,
        sf.hadm_id,
        sf.index_stay_id AS stay_id,
        sf.index_stay_id,
        p.gender,
        p.anchor_age + EXTRACT(YEAR FROM a.admittime) - p.anchor_year AS age,
        a.admittime,
        a.dischtime,
        a.deathtime,
        a.hospital_expire_flag,
        a.race,
        a.admission_type,
        a.admission_location,
        a.discharge_location,
        sf.index_icu_intime AS icu_intime,
        sf.index_icu_outtime AS icu_outtime,
        sf.first_careunit,
        sf.last_careunit,
        sf.index_icu_los_days AS icu_los_days,
        ROUND(DATETIME_DIFF(sf.index_icu_outtime, sf.index_icu_intime, MINUTE) / 60.0, 2) AS icu_los_hours,
        sf.antibiotic_time,
        sf.culture_time,
        sf.suspected_infection_time,
        sf.sofa_time,
        sf.sofa_score AS sepsis3_sofa_score,
        sf.respiration AS sepsis3_respiration,
        sf.coagulation AS sepsis3_coagulation,
        sf.liver AS sepsis3_liver,
        sf.cardiovascular AS sepsis3_cardiovascular,
        sf.cns AS sepsis3_cns,
        sf.renal AS sepsis3_renal,
        CAST(sf.sepsis3 AS INT64) AS sepsis3_flag,
        1 AS first_icu_stay_in_hadm_flag,
        CASE
            WHEN a.deathtime IS NOT NULL
             AND a.deathtime >= sf.index_icu_intime
             AND a.deathtime <= sf.index_icu_outtime
            THEN 1 ELSE 0
        END AS icu_death_flag,
        CASE
            WHEN a.deathtime IS NOT NULL
             AND a.deathtime > sf.index_icu_outtime
             AND a.deathtime <= DATETIME_ADD(sf.index_icu_outtime, INTERVAL 72 HOUR)
            THEN 1 ELSE 0
        END AS death_within_72h_after_icu_flag
    FROM sepsis_first_icu AS sf
    JOIN `{DATASET_HOSP}.admissions` AS a
      ON sf.hadm_id = a.hadm_id
    JOIN `{DATASET_HOSP}.patients` AS p
      ON sf.subject_id = p.subject_id
    WHERE sf.icu_seq_in_hadm = 1
      AND sf.index_icu_outtime IS NOT NULL
      AND p.anchor_age + EXTRACT(YEAR FROM a.admittime) - p.anchor_year >= 18
)
""".strip()


def build_cohort_sql() -> str:
    return (
        build_cohort_cte()
        + """
SELECT
    subject_id,
    hadm_id,
    stay_id,
    index_stay_id,
    gender,
    age,
    admittime,
    dischtime,
    deathtime,
    hospital_expire_flag,
    race,
    admission_type,
    admission_location,
    discharge_location,
    icu_intime,
    icu_outtime,
    first_careunit,
    last_careunit,
    icu_los_days,
    icu_los_hours,
    antibiotic_time,
    culture_time,
    suspected_infection_time,
    sofa_time,
    sepsis3_sofa_score,
    sepsis3_respiration,
    sepsis3_coagulation,
    sepsis3_liver,
    sepsis3_cardiovascular,
    sepsis3_cns,
    sepsis3_renal,
    sepsis3_flag,
    first_icu_stay_in_hadm_flag,
    icu_death_flag,
    death_within_72h_after_icu_flag
FROM cohort
ORDER BY hadm_id, index_stay_id
"""
    ).strip()


def build_next_icu_candidates_cte() -> str:
    """Rank all later eligible stays, including non-sepsis returns in this admission.

    The historical query selected the admission's second ICU stay regardless of
    the index stay. This join also works when sepsis first occurs on a later stay.
    Overlapping stays are not new post-discharge readmissions. Ties use stay_id.
    """
    return f"""
next_icu_candidates AS (
    SELECT
        c.*,
        n.stay_id AS next_stay_id,
        n.intime AS next_icu_intime,
        ROW_NUMBER() OVER (
            PARTITION BY c.subject_id, c.hadm_id, c.index_stay_id
            ORDER BY n.intime, n.stay_id
        ) AS next_stay_rank
    FROM cohort AS c
    LEFT JOIN `{DATASET_ICU}.icustays` AS n
      ON c.hadm_id = n.hadm_id
     AND n.stay_id != c.index_stay_id
     AND n.intime >= c.icu_outtime
)
""".strip()


def build_label_sql() -> str:
    return (
        build_cohort_cte()
        + f"""
,
{build_next_icu_candidates_cte()},
next_icu AS (
    SELECT
        c.subject_id,
        c.hadm_id,
        c.index_stay_id,
        c.icu_intime AS index_icu_intime,
        c.icu_outtime AS index_icu_outtime,
        c.dischtime,
        c.deathtime,
        c.icu_death_flag,
        c.death_within_72h_after_icu_flag,
        c.next_stay_id,
        c.next_icu_intime,
        ROUND(DATETIME_DIFF(c.next_icu_intime, c.icu_outtime, MINUTE) / 60.0, 2) AS hours_to_next_icu
    FROM next_icu_candidates AS c
    WHERE c.next_stay_rank = 1
),
procedureevents_near_next AS (
    SELECT
        n.index_stay_id,
        1 AS procedureevents_near_next_flag
    FROM next_icu AS n
    JOIN `{DATASET_ICU}.procedureevents` AS pe
      ON n.hadm_id = pe.hadm_id
     AND n.next_icu_intime IS NOT NULL
     AND pe.starttime BETWEEN DATETIME_SUB(n.next_icu_intime, INTERVAL 6 HOUR)
                          AND DATETIME_ADD(n.next_icu_intime, INTERVAL 6 HOUR)
    GROUP BY n.index_stay_id
),
procedures_icd_near_next AS (
    SELECT
        n.index_stay_id,
        1 AS procedures_icd_near_next_flag
    FROM next_icu AS n
    JOIN `{DATASET_HOSP}.procedures_icd` AS pi
      ON n.hadm_id = pi.hadm_id
     AND n.next_icu_intime IS NOT NULL
     AND pi.chartdate BETWEEN DATE_SUB(DATE(n.next_icu_intime), INTERVAL 1 DAY)
                         AND DATE(n.next_icu_intime)
    GROUP BY n.index_stay_id
),
service_change_near_next AS (
    SELECT
        n.index_stay_id,
        1 AS service_change_near_next_flag
    FROM next_icu AS n
    JOIN `{DATASET_HOSP}.services` AS s
      ON n.hadm_id = s.hadm_id
     AND n.next_icu_intime IS NOT NULL
     AND s.transfertime BETWEEN DATETIME_SUB(n.next_icu_intime, INTERVAL 6 HOUR)
                            AND DATETIME_ADD(n.next_icu_intime, INTERVAL 6 HOUR)
    GROUP BY n.index_stay_id
)
SELECT
    n.subject_id,
    n.hadm_id,
    n.index_stay_id,
    'post_discharge_next_icu_v2' AS label_definition,
    n.index_icu_intime,
    n.index_icu_outtime,
    n.next_stay_id,
    n.next_icu_intime,
    n.hours_to_next_icu,
    CASE WHEN n.next_stay_id IS NOT NULL THEN 1 ELSE 0 END AS has_next_icu_stay,
    CASE
        WHEN n.icu_death_flag = 1 THEN NULL
        WHEN n.index_icu_intime IS NULL
          OR n.index_icu_outtime < n.index_icu_intime
          OR n.dischtime < n.index_icu_outtime
          OR n.deathtime <= n.index_icu_outtime THEN NULL
        WHEN n.next_icu_intime IS NOT NULL
         AND n.next_icu_intime >= n.index_icu_outtime
         AND n.next_icu_intime <= DATETIME_ADD(n.index_icu_outtime, INTERVAL 72 HOUR)
        THEN 1
        ELSE 0
    END AS readmission_72h,
    CASE
        WHEN n.dischtime IS NOT NULL
         AND n.dischtime <= DATETIME_ADD(n.index_icu_outtime, INTERVAL 72 HOUR)
        THEN 1 ELSE 0
    END AS discharged_within_72h_flag,
    n.death_within_72h_after_icu_flag,
    CASE
        WHEN n.next_icu_intime IS NOT NULL
         AND DATETIME_DIFF(n.next_icu_intime, n.index_icu_outtime, MINUTE) BETWEEN -360 AND 360
        THEN 1 ELSE 0
    END AS possible_transfer_continuation_flag,
    COALESCE(pen.procedureevents_near_next_flag, 0) AS procedureevents_near_next_flag,
    COALESCE(pin.procedures_icd_near_next_flag, 0) AS procedures_icd_near_next_flag,
    COALESCE(scn.service_change_near_next_flag, 0) AS service_change_near_next_flag,
    CASE
        WHEN n.next_icu_intime IS NOT NULL
         AND DATETIME_DIFF(n.next_icu_intime, n.index_icu_outtime, MINUTE) BETWEEN 0 AND 1440
         AND (
             COALESCE(pen.procedureevents_near_next_flag, 0) = 1
             OR COALESCE(pin.procedures_icd_near_next_flag, 0) = 1
             OR COALESCE(scn.service_change_near_next_flag, 0) = 1
         )
        THEN 1 ELSE 0
    END AS possible_planned_readmission_flag,
    CASE
        WHEN n.icu_death_flag = 1 THEN 1
        WHEN n.dischtime IS NOT NULL
         AND n.dischtime <= DATETIME_ADD(n.index_icu_outtime, INTERVAL 72 HOUR) THEN 1
        WHEN n.death_within_72h_after_icu_flag = 1 THEN 1
        WHEN n.next_icu_intime IS NOT NULL
         AND DATETIME_DIFF(n.next_icu_intime, n.index_icu_outtime, MINUTE) BETWEEN -360 AND 360 THEN 1
        ELSE 0
    END AS observation_issue_flag,
    CASE
        WHEN n.icu_death_flag = 1 THEN 'excluded_icu_death'
        WHEN n.next_icu_intime IS NOT NULL
         AND DATETIME_DIFF(n.next_icu_intime, n.index_icu_outtime, MINUTE) BETWEEN -360 AND 360
        THEN 'possible_transfer_continuation'
        WHEN n.next_icu_intime IS NOT NULL
         AND DATETIME_DIFF(n.next_icu_intime, n.index_icu_outtime, MINUTE) BETWEEN 0 AND 1440
         AND (
             COALESCE(pen.procedureevents_near_next_flag, 0) = 1
             OR COALESCE(pin.procedures_icd_near_next_flag, 0) = 1
             OR COALESCE(scn.service_change_near_next_flag, 0) = 1
         )
        THEN 'possible_planned_readmission'
        WHEN n.death_within_72h_after_icu_flag = 1 THEN 'death_within_72h_after_icu_discharge'
        WHEN n.dischtime IS NOT NULL
         AND n.dischtime <= DATETIME_ADD(n.index_icu_outtime, INTERVAL 72 HOUR)
        THEN 'hospital_discharge_within_72h'
        WHEN n.next_icu_intime IS NOT NULL
         AND n.next_icu_intime BETWEEN n.index_icu_outtime AND DATETIME_ADD(n.index_icu_outtime, INTERVAL 72 HOUR)
        THEN 'readmitted_within_72h'
        ELSE 'no_icu_readmission_within_72h'
    END AS label_note
FROM next_icu AS n
LEFT JOIN procedureevents_near_next AS pen
  ON n.index_stay_id = pen.index_stay_id
LEFT JOIN procedures_icd_near_next AS pin
  ON n.index_stay_id = pin.index_stay_id
LEFT JOIN service_change_near_next AS scn
  ON n.index_stay_id = scn.index_stay_id
ORDER BY n.hadm_id, n.index_stay_id
"""
    ).strip()


def build_vitals_sql(window_hours: int) -> str:
    suffix = f"{window_hours}h"
    cohort_cte = build_cohort_cte()
    select_lines = [
        "c.subject_id",
        "c.hadm_id",
        "c.index_stay_id",
        f"'{suffix}' AS feature_window_label",
        "c.window_start AS feature_window_start",
        "c.icu_outtime AS feature_window_end",
        f"COUNT(v.charttime) AS vitals_row_count_{suffix}",
        f"MAX(v.charttime) AS vitals_last_charttime_any_{suffix}",
    ]
    for alias, source in VITAL_SPECS:
        select_lines.extend(
            [
                f"ROUND(AVG(CAST(v.{source} AS FLOAT64)), 4) AS {alias}_mean_{suffix}",
                f"MIN(CAST(v.{source} AS FLOAT64)) AS {alias}_min_{suffix}",
                f"MAX(CAST(v.{source} AS FLOAT64)) AS {alias}_max_{suffix}",
                f"{last_value_expr(f'v.{source} IS NOT NULL', 'v.charttime', f'v.{source}')} AS {alias}_last_{suffix}",
                f"COUNTIF(v.{source} IS NOT NULL) AS {alias}_count_{suffix}",
            ]
        )

    select_sql = ",\n    ".join(select_lines)

    return (
        cohort_cte
        + f"""
,
cohort_windows AS (
    SELECT
        c.*,
        GREATEST(c.icu_intime, DATETIME_SUB(c.icu_outtime, INTERVAL {window_hours} HOUR)) AS window_start
    FROM cohort AS c
)
SELECT
    {select_sql}
FROM cohort_windows AS c
LEFT JOIN `{DATASET_DERIVED}.vitalsign` AS v
  ON c.index_stay_id = v.stay_id
 AND v.charttime >= c.window_start
 AND v.charttime <= c.icu_outtime
GROUP BY
    c.subject_id,
    c.hadm_id,
    c.index_stay_id,
    feature_window_label,
    feature_window_start,
    feature_window_end
ORDER BY c.hadm_id, c.index_stay_id
"""
    ).strip()


def build_labs_sql(window_hours: int) -> str:
    suffix = f"{window_hours}h"
    cohort_cte = build_cohort_cte()
    ctes: list[str] = []
    union_parts: list[str] = []
    all_aliases: list[str] = []

    for cte_name, dataset, table_name, table_alias, variables in LAB_SOURCE_SPECS:
        structs = ",\n            ".join(
            [
                f"STRUCT('{alias}' AS lab_name, CAST({table_alias}.{source} AS FLOAT64) AS lab_value)"
                for alias, source in variables
            ]
        )
        ctes.append(
            f"""
{cte_name}_long AS (
    SELECT
        c.subject_id,
        c.hadm_id,
        c.index_stay_id,
        {table_alias}.charttime,
        x.lab_name,
        x.lab_value
    FROM cohort_windows AS c
    JOIN `{dataset}.{table_name}` AS {table_alias}
      ON c.hadm_id = {table_alias}.hadm_id
     AND {table_alias}.charttime >= c.window_start
     AND {table_alias}.charttime <= c.icu_outtime
    CROSS JOIN UNNEST([
            {structs}
    ]) AS x
    WHERE x.lab_value IS NOT NULL
)""".strip()
        )
        union_parts.append(f"SELECT * FROM {cte_name}_long")
        all_aliases.extend([alias for alias, _ in variables])

    select_lines = [
        "c.subject_id",
        "c.hadm_id",
        "c.index_stay_id",
        f"'{suffix}' AS feature_window_label",
        "c.window_start AS feature_window_start",
        "c.icu_outtime AS feature_window_end",
        f"COUNT(l.charttime) AS lab_row_count_{suffix}",
        f"MAX(l.charttime) AS lab_last_charttime_any_{suffix}",
    ]
    for alias in all_aliases:
        last_condition = f"l.lab_name = '{alias}'"
        select_lines.extend(
            [
                f"ROUND(AVG(IF(l.lab_name = '{alias}', l.lab_value, NULL)), 4) AS {alias}_mean_{suffix}",
                f"MIN(IF(l.lab_name = '{alias}', l.lab_value, NULL)) AS {alias}_min_{suffix}",
                f"MAX(IF(l.lab_name = '{alias}', l.lab_value, NULL)) AS {alias}_max_{suffix}",
                f"{last_value_expr(last_condition, 'l.charttime', 'l.lab_value')} AS {alias}_last_{suffix}",
                f"COUNTIF(l.lab_name = '{alias}') AS {alias}_count_{suffix}",
                f"CASE WHEN COUNTIF(l.lab_name = '{alias}') = 0 THEN 1 ELSE 0 END AS {alias}_missing_flag_{suffix}",
            ]
        )
        if alias == "lactate":
            select_lines.append(
                f"CASE WHEN COUNTIF(l.lab_name = 'lactate') > 0 THEN 1 ELSE 0 END AS lactate_measured_flag_{suffix}"
            )

    ctes_sql = ",\n".join(ctes)
    select_sql = ",\n    ".join(select_lines)

    return (
        cohort_cte
        + f"""
,
cohort_windows AS (
    SELECT
        c.*,
        GREATEST(c.icu_intime, DATETIME_SUB(c.icu_outtime, INTERVAL {window_hours} HOUR)) AS window_start
    FROM cohort AS c
),
{ctes_sql},
labs_long AS (
    {" UNION ALL ".join(union_parts)}
)
SELECT
    {select_sql}
FROM cohort_windows AS c
LEFT JOIN labs_long AS l
  ON c.index_stay_id = l.index_stay_id
GROUP BY
    c.subject_id,
    c.hadm_id,
    c.index_stay_id,
    feature_window_label,
    feature_window_start,
    feature_window_end
ORDER BY c.hadm_id, c.index_stay_id
"""
    ).strip()


def build_sofa_sql() -> str:
    cohort_cte = build_cohort_cte()
    sofa_lines = [
        "c.subject_id",
        "c.hadm_id",
        "c.index_stay_id",
        "c.window_start_24h AS sofa_window_start_24h",
        "c.window_start_48h AS sofa_window_start_48h",
        "c.icu_outtime AS sofa_window_end",
        "COUNTIF(s.endtime >= c.window_start_24h) AS sofa_row_count_24h",
        "COUNTIF(s.endtime >= c.window_start_48h) AS sofa_row_count_48h",
        "MAX(IF(s.endtime >= c.window_start_24h, s.endtime, NULL)) AS sofa_last_endtime_24h",
        "MAX(IF(s.endtime >= c.window_start_48h, s.endtime, NULL)) AS sofa_last_endtime_48h",
        "ROUND(AVG(IF(s.endtime >= c.window_start_24h, CAST(s.sofa_24hours AS FLOAT64), NULL)), 4) AS sofa_total_mean_24h",
        "MAX(IF(s.endtime >= c.window_start_24h, CAST(s.sofa_24hours AS FLOAT64), NULL)) AS sofa_total_max_24h",
        f"{last_value_expr('s.endtime >= c.window_start_24h', 's.endtime', 's.sofa_24hours')} AS sofa_total_last_24h",
        f"{first_value_expr('s.endtime >= c.window_start_24h', 's.endtime', 's.sofa_24hours')} AS sofa_total_first_24h",
        "ROUND(AVG(IF(s.endtime >= c.window_start_48h, CAST(s.sofa_24hours AS FLOAT64), NULL)), 4) AS sofa_total_mean_48h",
        "MAX(IF(s.endtime >= c.window_start_48h, CAST(s.sofa_24hours AS FLOAT64), NULL)) AS sofa_total_max_48h",
        f"{last_value_expr('s.endtime >= c.window_start_48h', 's.endtime', 's.sofa_24hours')} AS sofa_total_last_48h",
        f"{first_value_expr('s.endtime >= c.window_start_48h', 's.endtime', 's.sofa_24hours')} AS sofa_total_first_48h",
    ]
    for alias, source in SOFA_COMPONENT_SPECS:
        sofa_lines.extend(
            [
                f"MAX(IF(s.endtime >= c.window_start_24h, CAST(s.{source} AS FLOAT64), NULL)) AS sofa_{alias}_max_24h",
                f"{last_value_expr(f's.endtime >= c.window_start_24h AND s.{source} IS NOT NULL', 's.endtime', f's.{source}')} AS sofa_{alias}_last_24h",
                f"MAX(IF(s.endtime >= c.window_start_48h, CAST(s.{source} AS FLOAT64), NULL)) AS sofa_{alias}_max_48h",
                f"{last_value_expr(f's.endtime >= c.window_start_48h AND s.{source} IS NOT NULL', 's.endtime', f's.{source}')} AS sofa_{alias}_last_48h",
            ]
        )
    gcs_lines = [
        "c.subject_id",
        "c.hadm_id",
        "c.index_stay_id",
        "COUNTIF(g.charttime >= c.window_start_24h) AS gcs_count_24h",
        "COUNTIF(g.charttime >= c.window_start_48h) AS gcs_count_48h",
        "ROUND(AVG(IF(g.charttime >= c.window_start_24h, CAST(g.gcs AS FLOAT64), NULL)), 4) AS gcs_mean_24h",
        "MIN(IF(g.charttime >= c.window_start_24h, CAST(g.gcs AS FLOAT64), NULL)) AS gcs_min_24h",
        f"{last_value_expr('g.charttime >= c.window_start_24h AND g.gcs IS NOT NULL', 'g.charttime', 'g.gcs')} AS gcs_last_24h",
        "ROUND(AVG(IF(g.charttime >= c.window_start_48h, CAST(g.gcs AS FLOAT64), NULL)), 4) AS gcs_mean_48h",
        "MIN(IF(g.charttime >= c.window_start_48h, CAST(g.gcs AS FLOAT64), NULL)) AS gcs_min_48h",
        f"{last_value_expr('g.charttime >= c.window_start_48h AND g.gcs IS NOT NULL', 'g.charttime', 'g.gcs')} AS gcs_last_48h",
    ]
    sofa_sql = ",\n        ".join(sofa_lines)
    gcs_sql = ",\n        ".join(gcs_lines)

    return (
        cohort_cte
        + f"""
,
cohort_windows AS (
    SELECT
        c.*,
        GREATEST(c.icu_intime, DATETIME_SUB(c.icu_outtime, INTERVAL 24 HOUR)) AS window_start_24h,
        GREATEST(c.icu_intime, DATETIME_SUB(c.icu_outtime, INTERVAL 48 HOUR)) AS window_start_48h
    FROM cohort AS c
),
sofa_agg AS (
    SELECT
        {sofa_sql}
    FROM cohort_windows AS c
    LEFT JOIN `{DATASET_DERIVED}.sofa` AS s
      ON c.index_stay_id = s.stay_id
     AND s.endtime >= c.window_start_48h
     AND s.endtime <= c.icu_outtime
    GROUP BY
        c.subject_id,
        c.hadm_id,
        c.index_stay_id,
        sofa_window_start_24h,
        sofa_window_start_48h,
        sofa_window_end
),
gcs_agg AS (
    SELECT
        {gcs_sql}
    FROM cohort_windows AS c
    LEFT JOIN `{DATASET_DERIVED}.gcs` AS g
      ON c.index_stay_id = g.stay_id
     AND g.charttime >= c.window_start_48h
     AND g.charttime <= c.icu_outtime
    GROUP BY
        c.subject_id,
        c.hadm_id,
        c.index_stay_id
)
SELECT
    s.*,
    CASE
        WHEN s.sofa_total_last_24h IS NOT NULL AND s.sofa_total_first_24h IS NOT NULL
        THEN ROUND(s.sofa_total_last_24h - s.sofa_total_first_24h, 4)
        ELSE NULL
    END AS sofa_total_delta_24h,
    CASE
        WHEN s.sofa_total_last_48h IS NOT NULL AND s.sofa_total_first_48h IS NOT NULL
        THEN ROUND(s.sofa_total_last_48h - s.sofa_total_first_48h, 4)
        ELSE NULL
    END AS sofa_total_delta_48h,
    g.gcs_count_24h,
    g.gcs_count_48h,
    g.gcs_mean_24h,
    g.gcs_min_24h,
    g.gcs_last_24h,
    g.gcs_mean_48h,
    g.gcs_min_48h,
    g.gcs_last_48h
FROM sofa_agg AS s
LEFT JOIN gcs_agg AS g
  ON s.index_stay_id = g.index_stay_id
ORDER BY s.hadm_id, s.index_stay_id
"""
    ).strip()


def build_treatment_sql() -> str:
    cohort_cte = build_cohort_cte()
    return (
        cohort_cte
        + f"""
,
cohort_windows AS (
    SELECT
        c.*,
        GREATEST(c.icu_intime, DATETIME_SUB(c.icu_outtime, INTERVAL 24 HOUR)) AS window_start_24h,
        GREATEST(c.icu_intime, DATETIME_SUB(c.icu_outtime, INTERVAL 48 HOUR)) AS window_start_48h
    FROM cohort AS c
),
antibiotic_raw AS (
    SELECT
        c.subject_id,
        c.hadm_id,
        c.index_stay_id,
        COALESCE(p.starttime, p.stoptime, c.icu_intime) AS rx_start,
        COALESCE(p.stoptime, p.starttime, c.icu_outtime) AS rx_end,
        c.icu_intime,
        c.icu_outtime,
        c.window_start_24h,
        c.window_start_48h
    FROM cohort_windows AS c
    JOIN `{DATASET_HOSP}.prescriptions` AS p
      ON c.hadm_id = p.hadm_id
    WHERE REGEXP_CONTAINS(LOWER(COALESCE(p.drug, '')), r'{quote_sql(ANTIBIOTIC_REGEX)}')
      AND NOT REGEXP_CONTAINS(LOWER(COALESCE(p.route, '')), r'{quote_sql(EXCLUDED_ABX_ROUTE_REGEX)}')
      AND COALESCE(p.starttime, p.stoptime, c.icu_intime) <= c.icu_outtime
      AND COALESCE(p.stoptime, p.starttime, c.icu_outtime) >= c.icu_intime
),
antibiotic_agg AS (
    SELECT
        subject_id,
        hadm_id,
        index_stay_id,
        COUNT(*) AS antibiotic_order_count_icu,
        COUNTIF(rx_start <= icu_outtime AND rx_end >= window_start_24h) AS antibiotic_order_count_24h,
        COUNTIF(rx_start <= icu_outtime AND rx_end >= window_start_48h) AS antibiotic_order_count_48h,
        MAX(1) AS antibiotic_ever_during_icu,
        MAX(CASE WHEN rx_start <= icu_outtime AND rx_end >= window_start_24h THEN 1 ELSE 0 END) AS antibiotic_any_24h,
        MAX(CASE WHEN rx_start <= icu_outtime AND rx_end >= window_start_48h THEN 1 ELSE 0 END) AS antibiotic_any_48h
    FROM antibiotic_raw
    GROUP BY subject_id, hadm_id, index_stay_id
),
fluid_raw AS (
    SELECT
        c.subject_id,
        c.hadm_id,
        c.index_stay_id,
        ie.starttime,
        COALESCE(ie.endtime, ie.starttime) AS endtime,
        c.icu_intime,
        c.icu_outtime,
        c.window_start_24h,
        c.window_start_48h,
        -- amount is the volume infused in this row; totalamount is the bag size and
        -- repeats on every rate change. Additives in non-volume units are excluded.
        CAST(ie.amount AS FLOAT64) * CASE LOWER(ie.amountuom) WHEN 'l' THEN 1000 ELSE 1 END AS infused_ml,
        GREATEST(DATETIME_DIFF(COALESCE(ie.endtime, ie.starttime), ie.starttime, SECOND), 0) AS event_seconds
    FROM cohort_windows AS c
    JOIN `{DATASET_ICU}.inputevents` AS ie
      ON c.index_stay_id = ie.stay_id
    LEFT JOIN `{DATASET_ICU}.d_items` AS di
      ON ie.itemid = di.itemid
    WHERE ie.starttime < c.icu_outtime
      AND COALESCE(ie.endtime, ie.starttime) >= c.icu_intime
      AND ie.ordercategoryname IN ('02-Fluids (Crystalloids)', '03-IV Fluid Bolus', '04-Fluids (Colloids)')
      AND COALESCE(ie.statusdescription, '') != 'Rewritten'
      AND ie.amount IS NOT NULL
      AND LOWER(ie.amountuom) IN ('ml', 'l')
      AND NOT REGEXP_CONTAINS(LOWER(COALESCE(di.label, '')), r'irrigant|lock')
),
fluid_agg AS (
    SELECT
        subject_id,
        hadm_id,
        index_stay_id,
        ROUND(SUM(
            CASE
                WHEN event_seconds > 0 THEN infused_ml * GREATEST(DATETIME_DIFF(LEAST(endtime, icu_outtime), GREATEST(starttime, icu_intime), SECOND), 0) / event_seconds
                WHEN starttime BETWEEN icu_intime AND icu_outtime THEN infused_ml
                ELSE 0
            END
        ), 2) AS fluid_input_total_icu,
        ROUND(SUM(
            CASE
                WHEN event_seconds > 0 THEN infused_ml * GREATEST(DATETIME_DIFF(LEAST(endtime, icu_outtime), GREATEST(starttime, window_start_24h), SECOND), 0) / event_seconds
                WHEN starttime BETWEEN window_start_24h AND icu_outtime THEN infused_ml
                ELSE 0
            END
        ), 2) AS fluid_input_total_24h,
        ROUND(SUM(
            CASE
                WHEN event_seconds > 0 THEN infused_ml * GREATEST(DATETIME_DIFF(LEAST(endtime, icu_outtime), GREATEST(starttime, window_start_48h), SECOND), 0) / event_seconds
                WHEN starttime BETWEEN window_start_48h AND icu_outtime THEN infused_ml
                ELSE 0
            END
        ), 2) AS fluid_input_total_48h,
        COUNT(*) AS fluid_event_count_icu,
        COUNTIF(
            CASE
                WHEN event_seconds > 0 THEN GREATEST(DATETIME_DIFF(LEAST(endtime, icu_outtime), GREATEST(starttime, window_start_24h), SECOND), 0) > 0
                ELSE starttime BETWEEN window_start_24h AND icu_outtime
            END
        ) AS fluid_event_count_24h,
        COUNTIF(
            CASE
                WHEN event_seconds > 0 THEN GREATEST(DATETIME_DIFF(LEAST(endtime, icu_outtime), GREATEST(starttime, window_start_48h), SECOND), 0) > 0
                ELSE starttime BETWEEN window_start_48h AND icu_outtime
            END
        ) AS fluid_event_count_48h
    FROM fluid_raw
    GROUP BY subject_id, hadm_id, index_stay_id
),
urine_agg AS (
    SELECT
        c.subject_id,
        c.hadm_id,
        c.index_stay_id,
        ROUND(SUM(IF(u.charttime BETWEEN c.icu_intime AND c.icu_outtime, CAST(u.urineoutput AS FLOAT64), NULL)), 2) AS urine_output_total_icu,
        ROUND(SUM(IF(u.charttime BETWEEN c.window_start_24h AND c.icu_outtime, CAST(u.urineoutput AS FLOAT64), NULL)), 2) AS urine_output_total_24h,
        ROUND(SUM(IF(u.charttime BETWEEN c.window_start_48h AND c.icu_outtime, CAST(u.urineoutput AS FLOAT64), NULL)), 2) AS urine_output_total_48h,
        COUNTIF(u.charttime BETWEEN c.icu_intime AND c.icu_outtime AND u.urineoutput IS NOT NULL) AS urine_output_count_icu,
        COUNTIF(u.charttime BETWEEN c.window_start_24h AND c.icu_outtime AND u.urineoutput IS NOT NULL) AS urine_output_count_24h,
        COUNTIF(u.charttime BETWEEN c.window_start_48h AND c.icu_outtime AND u.urineoutput IS NOT NULL) AS urine_output_count_48h,
        CASE WHEN COUNTIF(u.charttime BETWEEN c.window_start_24h AND c.icu_outtime AND u.urineoutput IS NOT NULL) > 0 THEN 1 ELSE 0 END AS urine_output_measured_flag_24h,
        CASE WHEN COUNTIF(u.charttime BETWEEN c.window_start_48h AND c.icu_outtime AND u.urineoutput IS NOT NULL) > 0 THEN 1 ELSE 0 END AS urine_output_measured_flag_48h,
        {last_value_expr("u.urineoutput IS NOT NULL", "u.charttime", "u.urineoutput")} AS urine_output_last_value,
        MAX(u.charttime) AS urine_output_last_charttime
    FROM cohort_windows AS c
    LEFT JOIN `{DATASET_DERIVED}.urine_output` AS u
      ON c.index_stay_id = u.stay_id
     AND u.charttime >= c.icu_intime
     AND u.charttime <= c.icu_outtime
    GROUP BY c.subject_id, c.hadm_id, c.index_stay_id
),
urine_rate_agg AS (
    SELECT
        c.subject_id,
        c.hadm_id,
        c.index_stay_id,
        {last_value_expr("r.charttime BETWEEN c.window_start_24h AND c.icu_outtime AND r.urineoutput_6hr IS NOT NULL", "r.charttime", "r.urineoutput_6hr")} AS urine_output_6hr_roll_last,
        {last_value_expr("r.charttime BETWEEN c.window_start_24h AND c.icu_outtime AND r.urineoutput_12hr IS NOT NULL", "r.charttime", "r.urineoutput_12hr")} AS urine_output_12hr_roll_last,
        {last_value_expr("r.charttime BETWEEN c.window_start_24h AND c.icu_outtime AND r.urineoutput_24hr IS NOT NULL", "r.charttime", "r.urineoutput_24hr")} AS urine_output_24hr_roll_last
    FROM cohort_windows AS c
    LEFT JOIN `{DATASET_DERIVED}.urine_output_rate` AS r
      ON c.index_stay_id = r.stay_id
     AND r.charttime >= c.window_start_48h
     AND r.charttime <= c.icu_outtime
    GROUP BY c.subject_id, c.hadm_id, c.index_stay_id
),
ventilation_raw AS (
    SELECT
        c.subject_id,
        c.hadm_id,
        c.index_stay_id,
        v.ventilation_status,
        v.starttime,
        COALESCE(v.endtime, v.starttime) AS endtime,
        c.icu_intime,
        c.icu_outtime,
        c.window_start_24h,
        c.window_start_48h
    FROM cohort_windows AS c
    JOIN `{DATASET_DERIVED}.ventilation` AS v
      ON c.index_stay_id = v.stay_id
     AND v.starttime < c.icu_outtime
     AND COALESCE(v.endtime, v.starttime) >= c.icu_intime
    WHERE v.ventilation_status IN ('InvasiveVent', 'Tracheostomy', 'NonInvasiveVent', 'HFNC')
),
ventilation_agg AS (
    SELECT
        subject_id,
        hadm_id,
        index_stay_id,
        MAX(CASE WHEN ventilation_status IN ('InvasiveVent', 'Tracheostomy') THEN 1 ELSE 0 END) AS invasive_vent_ever_during_icu,
        MAX(CASE WHEN ventilation_status IN ('InvasiveVent', 'Tracheostomy') AND endtime >= window_start_24h THEN 1 ELSE 0 END) AS invasive_vent_any_24h,
        MAX(CASE WHEN ventilation_status IN ('InvasiveVent', 'Tracheostomy') AND endtime >= window_start_48h THEN 1 ELSE 0 END) AS invasive_vent_any_48h,
        ROUND(SUM(CASE WHEN ventilation_status IN ('InvasiveVent', 'Tracheostomy') THEN GREATEST(DATETIME_DIFF(LEAST(endtime, icu_outtime), GREATEST(starttime, icu_intime), SECOND), 0) ELSE 0 END) / 3600.0, 2) AS invasive_vent_hours_icu,
        ROUND(SUM(CASE WHEN ventilation_status IN ('InvasiveVent', 'Tracheostomy') THEN GREATEST(DATETIME_DIFF(LEAST(endtime, icu_outtime), GREATEST(starttime, window_start_24h), SECOND), 0) ELSE 0 END) / 3600.0, 2) AS invasive_vent_hours_24h,
        ROUND(SUM(CASE WHEN ventilation_status IN ('InvasiveVent', 'Tracheostomy') THEN GREATEST(DATETIME_DIFF(LEAST(endtime, icu_outtime), GREATEST(starttime, window_start_48h), SECOND), 0) ELSE 0 END) / 3600.0, 2) AS invasive_vent_hours_48h,
        MAX(CASE WHEN ventilation_status IN ('NonInvasiveVent', 'HFNC') THEN 1 ELSE 0 END) AS noninvasive_support_ever_during_icu,
        MAX(CASE WHEN ventilation_status IN ('NonInvasiveVent', 'HFNC') AND endtime >= window_start_24h THEN 1 ELSE 0 END) AS noninvasive_support_any_24h,
        MAX(CASE WHEN ventilation_status IN ('NonInvasiveVent', 'HFNC') AND endtime >= window_start_48h THEN 1 ELSE 0 END) AS noninvasive_support_any_48h
    FROM ventilation_raw
    GROUP BY subject_id, hadm_id, index_stay_id
),
vaso_raw AS (
    SELECT
        c.subject_id,
        c.hadm_id,
        c.index_stay_id,
        v.starttime,
        COALESCE(v.endtime, v.starttime) AS endtime,
        c.icu_intime,
        c.icu_outtime,
        c.window_start_24h,
        c.window_start_48h
    FROM cohort_windows AS c
    JOIN `{DATASET_DERIVED}.vasoactive_agent` AS v
      ON c.index_stay_id = v.stay_id
     AND v.starttime < c.icu_outtime
     AND COALESCE(v.endtime, v.starttime) >= c.icu_intime
),
vaso_agg AS (
    SELECT
        subject_id,
        hadm_id,
        index_stay_id,
        1 AS vasopressor_ever_during_icu,
        MAX(CASE WHEN endtime >= window_start_24h THEN 1 ELSE 0 END) AS vasopressor_any_24h,
        MAX(CASE WHEN endtime >= window_start_48h THEN 1 ELSE 0 END) AS vasopressor_any_48h,
        ROUND(SUM(GREATEST(DATETIME_DIFF(LEAST(endtime, icu_outtime), GREATEST(starttime, icu_intime), SECOND), 0)) / 3600.0, 2) AS vasopressor_hours_icu,
        ROUND(SUM(GREATEST(DATETIME_DIFF(LEAST(endtime, icu_outtime), GREATEST(starttime, window_start_24h), SECOND), 0)) / 3600.0, 2) AS vasopressor_hours_24h,
        ROUND(SUM(GREATEST(DATETIME_DIFF(LEAST(endtime, icu_outtime), GREATEST(starttime, window_start_48h), SECOND), 0)) / 3600.0, 2) AS vasopressor_hours_48h
    FROM vaso_raw
    GROUP BY subject_id, hadm_id, index_stay_id
),
rrt_agg AS (
    SELECT
        c.subject_id,
        c.hadm_id,
        c.index_stay_id,
        MAX(CASE WHEN r.charttime BETWEEN c.icu_intime AND c.icu_outtime AND r.dialysis_present = 1 THEN 1 ELSE 0 END) AS rrt_present_ever_during_icu,
        MAX(CASE WHEN r.charttime BETWEEN c.window_start_24h AND c.icu_outtime AND r.dialysis_active = 1 THEN 1 ELSE 0 END) AS rrt_active_any_24h,
        MAX(CASE WHEN r.charttime BETWEEN c.window_start_48h AND c.icu_outtime AND r.dialysis_active = 1 THEN 1 ELSE 0 END) AS rrt_active_any_48h,
        {last_value_expr("r.charttime BETWEEN c.window_start_48h AND c.icu_outtime AND r.dialysis_present IS NOT NULL", "r.charttime", "r.dialysis_present")} AS rrt_present_last_48h_numeric
    FROM cohort_windows AS c
    LEFT JOIN `{DATASET_DERIVED}.rrt` AS r
      ON c.index_stay_id = r.stay_id
     AND r.charttime >= c.icu_intime
     AND r.charttime <= c.icu_outtime
    GROUP BY c.subject_id, c.hadm_id, c.index_stay_id
)
SELECT
    c.subject_id,
    c.hadm_id,
    c.index_stay_id,
    c.window_start_24h AS treatment_window_start_24h,
    c.window_start_48h AS treatment_window_start_48h,
    c.icu_outtime AS treatment_window_end,
    COALESCE(a.antibiotic_ever_during_icu, 0) AS antibiotic_ever_during_icu,
    COALESCE(a.antibiotic_any_24h, 0) AS antibiotic_any_24h,
    COALESCE(a.antibiotic_any_48h, 0) AS antibiotic_any_48h,
    COALESCE(a.antibiotic_order_count_icu, 0) AS antibiotic_order_count_icu,
    COALESCE(a.antibiotic_order_count_24h, 0) AS antibiotic_order_count_24h,
    COALESCE(a.antibiotic_order_count_48h, 0) AS antibiotic_order_count_48h,
    COALESCE(f.fluid_input_total_icu, 0) AS fluid_input_total_icu,
    COALESCE(f.fluid_input_total_24h, 0) AS fluid_input_total_24h,
    COALESCE(f.fluid_input_total_48h, 0) AS fluid_input_total_48h,
    COALESCE(f.fluid_event_count_icu, 0) AS fluid_event_count_icu,
    COALESCE(f.fluid_event_count_24h, 0) AS fluid_event_count_24h,
    COALESCE(f.fluid_event_count_48h, 0) AS fluid_event_count_48h,
    u.urine_output_total_icu,
    u.urine_output_total_24h,
    u.urine_output_total_48h,
    u.urine_output_count_icu,
    u.urine_output_count_24h,
    u.urine_output_count_48h,
    u.urine_output_measured_flag_24h,
    u.urine_output_measured_flag_48h,
    u.urine_output_last_value,
    u.urine_output_last_charttime,
    ur.urine_output_6hr_roll_last,
    ur.urine_output_12hr_roll_last,
    ur.urine_output_24hr_roll_last,
    COALESCE(v.invasive_vent_ever_during_icu, 0) AS invasive_vent_ever_during_icu,
    COALESCE(v.invasive_vent_any_24h, 0) AS invasive_vent_any_24h,
    COALESCE(v.invasive_vent_any_48h, 0) AS invasive_vent_any_48h,
    COALESCE(v.invasive_vent_hours_icu, 0) AS invasive_vent_hours_icu,
    COALESCE(v.invasive_vent_hours_24h, 0) AS invasive_vent_hours_24h,
    COALESCE(v.invasive_vent_hours_48h, 0) AS invasive_vent_hours_48h,
    COALESCE(v.noninvasive_support_ever_during_icu, 0) AS noninvasive_support_ever_during_icu,
    COALESCE(v.noninvasive_support_any_24h, 0) AS noninvasive_support_any_24h,
    COALESCE(v.noninvasive_support_any_48h, 0) AS noninvasive_support_any_48h,
    COALESCE(z.vasopressor_ever_during_icu, 0) AS vasopressor_ever_during_icu,
    COALESCE(z.vasopressor_any_24h, 0) AS vasopressor_any_24h,
    COALESCE(z.vasopressor_any_48h, 0) AS vasopressor_any_48h,
    COALESCE(z.vasopressor_hours_icu, 0) AS vasopressor_hours_icu,
    COALESCE(z.vasopressor_hours_24h, 0) AS vasopressor_hours_24h,
    COALESCE(z.vasopressor_hours_48h, 0) AS vasopressor_hours_48h,
    COALESCE(r.rrt_present_ever_during_icu, 0) AS rrt_present_ever_during_icu,
    COALESCE(r.rrt_active_any_24h, 0) AS rrt_active_any_24h,
    COALESCE(r.rrt_active_any_48h, 0) AS rrt_active_any_48h,
    r.rrt_present_last_48h_numeric
FROM cohort_windows AS c
LEFT JOIN antibiotic_agg AS a
  ON c.index_stay_id = a.index_stay_id
LEFT JOIN fluid_agg AS f
  ON c.index_stay_id = f.index_stay_id
LEFT JOIN urine_agg AS u
  ON c.index_stay_id = u.index_stay_id
LEFT JOIN urine_rate_agg AS ur
  ON c.index_stay_id = ur.index_stay_id
LEFT JOIN ventilation_agg AS v
  ON c.index_stay_id = v.index_stay_id
LEFT JOIN vaso_agg AS z
  ON c.index_stay_id = z.index_stay_id
LEFT JOIN rrt_agg AS r
  ON c.index_stay_id = r.index_stay_id
ORDER BY c.hadm_id, c.index_stay_id
"""
    ).strip()


def build_modeling_sql() -> str:
    return """
SELECT
    c.*,
    l.index_icu_intime,
    l.index_icu_outtime,
    l.next_stay_id,
    l.next_icu_intime,
    l.hours_to_next_icu,
    l.has_next_icu_stay,
    l.readmission_72h,
    l.label_definition,
    l.discharged_within_72h_flag,
    l.death_within_72h_after_icu_flag AS death_within_72h_after_icu_flag_label,
    l.observation_issue_flag,
    l.possible_transfer_continuation_flag,
    l.possible_planned_readmission_flag,
    l.procedureevents_near_next_flag,
    l.procedures_icd_near_next_flag,
    l.service_change_near_next_flag,
    l.label_note,
    v24.* EXCEPT(subject_id, hadm_id, index_stay_id),
    v48.* EXCEPT(subject_id, hadm_id, index_stay_id),
    lab24.* EXCEPT(subject_id, hadm_id, index_stay_id),
    lab48.* EXCEPT(subject_id, hadm_id, index_stay_id),
    s.* EXCEPT(subject_id, hadm_id, index_stay_id),
    t.* EXCEPT(subject_id, hadm_id, index_stay_id)
FROM cohort_base AS c
LEFT JOIN icu_readmission_label_72h AS l
  USING (subject_id, hadm_id, index_stay_id)
LEFT JOIN discharge_window_vitals_24h AS v24
  USING (subject_id, hadm_id, index_stay_id)
LEFT JOIN discharge_window_vitals_48h AS v48
  USING (subject_id, hadm_id, index_stay_id)
LEFT JOIN discharge_window_labs_24h AS lab24
  USING (subject_id, hadm_id, index_stay_id)
LEFT JOIN discharge_window_labs_48h AS lab48
  USING (subject_id, hadm_id, index_stay_id)
LEFT JOIN discharge_window_sofa AS s
  USING (subject_id, hadm_id, index_stay_id)
LEFT JOIN discharge_window_treatments AS t
  USING (subject_id, hadm_id, index_stay_id)
WHERE l.readmission_72h IS NOT NULL
ORDER BY hadm_id, index_stay_id
""".strip()


def write_sql_files() -> dict[str, str]:
    sql_map = {
        "cohort": build_cohort_sql(),
        "label": build_label_sql(),
        "vitals_24h": build_vitals_sql(24),
        "vitals_48h": build_vitals_sql(48),
        "labs_24h": build_labs_sql(24),
        "labs_48h": build_labs_sql(48),
        "sofa": build_sofa_sql(),
        "treatment": build_treatment_sql(),
        "modeling": build_modeling_sql(),
    }
    SQL_01.write_text(sql_map["cohort"], encoding="utf-8")
    SQL_02.write_text(sql_map["label"], encoding="utf-8")
    SQL_03.write_text(
        "-- 24h window query\n\n"
        + sql_map["vitals_24h"]
        + "\n\n-- 48h window query\n\n"
        + sql_map["vitals_48h"],
        encoding="utf-8",
    )
    SQL_04.write_text(
        "-- 24h window query\n\n"
        + sql_map["labs_24h"]
        + "\n\n-- 48h window query\n\n"
        + sql_map["labs_48h"],
        encoding="utf-8",
    )
    SQL_05.write_text(sql_map["sofa"], encoding="utf-8")
    SQL_06.write_text(sql_map["treatment"], encoding="utf-8")
    SQL_07.write_text(sql_map["modeling"], encoding="utf-8")
    return sql_map


def get_client() -> bigquery.Client:
    if not BILLING_PROJECT:
        raise RuntimeError(
            "Set MIMIC_BILLING_PROJECT to the Google Cloud billing project "
            "that has access to the PhysioNet MIMIC-IV BigQuery dataset."
        )
    return bigquery.Client(project=BILLING_PROJECT)


def run_dry_query(client: bigquery.Client, sql: str) -> int:
    job_config = bigquery.QueryJobConfig(dry_run=True, use_query_cache=False)
    job = client.query(sql, job_config=job_config)
    return int(job.total_bytes_processed or 0)


def run_query(client: bigquery.Client, sql: str) -> pd.DataFrame:
    return client.query(sql).to_dataframe()


def save_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")


def assert_unique_keys(df: pd.DataFrame, keys: list[str], name: str) -> None:
    duplicate_count = int(df.duplicated(subset=keys).sum())
    if duplicate_count:
        raise ValueError(f"{name}: duplicate key rows detected ({duplicate_count})")


def build_query_runs(sql_map: dict[str, str]) -> list[dict[str, object]]:
    return [
        {"name": "cohort_base", "sql": sql_map["cohort"], "csv": COHORT_CSV},
        {"name": "icu_readmission_label_72h", "sql": sql_map["label"], "csv": LABEL_CSV},
        {
            "name": "discharge_window_vitals_24h",
            "sql": sql_map["vitals_24h"],
            "csv": VITALS_24H_CSV,
        },
        {
            "name": "discharge_window_vitals_48h",
            "sql": sql_map["vitals_48h"],
            "csv": VITALS_48H_CSV,
        },
        {"name": "discharge_window_labs_24h", "sql": sql_map["labs_24h"], "csv": LABS_24H_CSV},
        {"name": "discharge_window_labs_48h", "sql": sql_map["labs_48h"], "csv": LABS_48H_CSV},
        {"name": "discharge_window_sofa", "sql": sql_map["sofa"], "csv": SOFA_CSV},
        {"name": "discharge_window_treatments", "sql": sql_map["treatment"], "csv": TREATMENT_CSV},
    ]


def merge_feature_tables(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    label_df = tables["icu_readmission_label_72h"].copy()
    cohort_df = tables["cohort_base"].copy()
    model_df = cohort_df.merge(
        label_df,
        on=KEY_COLS,
        how="left",
        suffixes=("", "_label"),
        validate="one_to_one",
    )
    model_df = model_df[model_df["readmission_72h"].notna()].copy()
    model_df["readmission_72h"] = model_df["readmission_72h"].astype(int)

    for key in [
        "discharge_window_vitals_24h",
        "discharge_window_vitals_48h",
        "discharge_window_labs_24h",
        "discharge_window_labs_48h",
        "discharge_window_sofa",
        "discharge_window_treatments",
    ]:
        feature_df = tables[key].copy()
        drop_cols = [
            col
            for col in ["feature_window_label", "feature_window_start", "feature_window_end"]
            if col in feature_df.columns
        ]
        if drop_cols:
            feature_df = feature_df.drop(columns=drop_cols)
        model_df = model_df.merge(
            feature_df,
            on=KEY_COLS,
            how="left",
            validate="one_to_one",
        )

    assert_unique_keys(model_df, KEY_COLS, "modeling_table")
    return model_df


def build_subset_tables(treatment_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    urine_cols = KEY_COLS + [col for col in treatment_df.columns if col.startswith("urine_output_")]
    urine_df = treatment_df[urine_cols].copy()

    vent_cols = KEY_COLS + [
        col
        for col in treatment_df.columns
        if col.startswith(("invasive_vent_", "noninvasive_support_", "vasopressor_", "rrt_"))
    ]
    vent_df = treatment_df[vent_cols].copy()
    return urine_df, vent_df


def build_schema_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in df.columns:
        rows.append(
            {
                "column_name": col,
                "dtype": str(df[col].dtype),
                "non_null_count": int(df[col].notna().sum()),
                "missing_count": int(df[col].isna().sum()),
                "missing_pct": round(float(df[col].isna().mean() * 100), 2),
                "n_unique": int(df[col].nunique(dropna=True)),
            }
        )
    return pd.DataFrame(rows)


def build_missingness_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in df.columns:
        rows.append(
            {
                "column_name": col,
                "missing_count": int(df[col].isna().sum()),
                "missing_pct": round(float(df[col].isna().mean() * 100), 2),
            }
        )
    return pd.DataFrame(rows).sort_values(["missing_pct", "column_name"], ascending=[False, True])


def build_label_distribution(df: pd.DataFrame) -> pd.DataFrame:
    total = len(df)
    counts = df["readmission_72h"].value_counts(dropna=False).sort_index()
    rows = []
    for label, count in counts.items():
        rows.append(
            {
                "readmission_72h": "NULL" if pd.isna(label) else int(label),
                "count": int(count),
                "pct": round((int(count) / total) * 100, 2) if total else 0.0,
            }
        )
    return pd.DataFrame(rows)


def build_extraction_log(records: list[dict[str, object]]) -> str:
    lines = [
        "# Extraction Log",
        "",
        f"- run at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- source datasets: `{DATASET_HOSP}`, `{DATASET_ICU}`, `{DATASET_DERIVED}`",
        "",
        "| query | output | dry run bytes | dry run size | rows | status |",
        "|---|---|---:|---:|---:|---|",
    ]
    for record in records:
        lines.append(
            "| {name} | `{output}` | {bytes} | {size} | {rows} | {status} |".format(
                name=record["name"],
                output=record["output"],
                bytes=record["dry_bytes"],
                size=record["dry_size"],
                rows=record.get("rows", ""),
                status=record.get("status", ""),
            )
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    ensure_dirs()
    sql_map = write_sql_files()
    client = get_client()

    validation_df = run_query(client, "SELECT 1 AS ok")
    if validation_df.empty or int(validation_df.iloc[0]["ok"]) != 1:
        raise RuntimeError("BigQuery access check failed")

    records: list[dict[str, object]] = []
    tables: dict[str, pd.DataFrame] = {}

    for query_spec in build_query_runs(sql_map):
        dry_bytes = run_dry_query(client, query_spec["sql"])
        df = run_query(client, query_spec["sql"])
        if query_spec["name"] != "cohort_base":
            assert_unique_keys(df, KEY_COLS, query_spec["name"])
        else:
            assert_unique_keys(df, KEY_COLS, "cohort_base")
        save_csv(df, query_spec["csv"])
        tables[query_spec["name"]] = df
        records.append(
            {
                "name": query_spec["name"],
                "output": str(Path(query_spec["csv"]).relative_to(ROOT)).replace("\\", "/"),
                "dry_bytes": dry_bytes,
                "dry_size": format_bytes(dry_bytes),
                "rows": len(df),
                "status": "executed",
            }
        )

    treatment_df = tables["discharge_window_treatments"]
    urine_df, vent_df = build_subset_tables(treatment_df)
    assert_unique_keys(urine_df, KEY_COLS, "urine_output_features")
    assert_unique_keys(vent_df, KEY_COLS, "ventilation_vasopressor_features")
    save_csv(urine_df, URINE_CSV)
    save_csv(vent_df, VENT_VASO_CSV)

    modeling_df = merge_feature_tables(tables)
    save_csv(modeling_df, MODELING_CSV)

    schema_df = build_schema_table(modeling_df)
    missingness_df = build_missingness_table(modeling_df)
    label_dist_df = build_label_distribution(modeling_df)

    save_csv(schema_df, SCHEMA_CSV)
    save_csv(missingness_df, MISSINGNESS_CSV)
    save_csv(label_dist_df, LABEL_DIST_CSV)

    EXTRACTION_LOG_MD.write_text(build_extraction_log(records), encoding="utf-8")


if __name__ == "__main__":
    main()
