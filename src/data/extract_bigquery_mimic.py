from __future__ import annotations

import math
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import pandas as pd
from google.cloud import bigquery


PROJECT_TITLE = "MIMIC-IV 기반 패혈증 ICU 환자의 72시간 이내 ICU 재입원과 퇴실 시점 잔존 위험 신호 분석"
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
EXTRACTION_SUMMARY_MD = REPORTS_DIR / "extraction_summary.md"
HANDOFF_MD = REPORTS_DIR / "handoff_step2B_extraction.md"
SLIDES_HTML = REPORTS_DIR / "slides_step2_data_extraction.html"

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


def format_bytes(num_bytes: int | float | None) -> str:
    if num_bytes is None:
        return "n/a"
    if num_bytes == 0:
        return "0 B"
    units = ["B", "KB", "MB", "GB", "TB"]
    size = float(num_bytes)
    idx = min(int(math.log(size, 1024)), len(units) - 1)
    scaled = size / (1024 ** idx)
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
        p.anchor_age AS age,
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
      AND p.anchor_age >= 18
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


def build_label_sql() -> str:
    return (
        build_cohort_cte()
        + f"""
,
all_icu AS (
    SELECT
        hadm_id,
        stay_id,
        intime,
        outtime,
        ROW_NUMBER() OVER (PARTITION BY hadm_id ORDER BY intime, stay_id) AS icu_seq_in_hadm
    FROM `{DATASET_ICU}.icustays`
),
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
        n.stay_id AS next_stay_id,
        n.intime AS next_icu_intime,
        ROUND(DATETIME_DIFF(n.intime, c.icu_outtime, MINUTE) / 60.0, 2) AS hours_to_next_icu
    FROM cohort AS c
    LEFT JOIN all_icu AS n
      ON c.hadm_id = n.hadm_id
     AND n.icu_seq_in_hadm = 2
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
    n.index_icu_intime,
    n.index_icu_outtime,
    n.next_stay_id,
    n.next_icu_intime,
    n.hours_to_next_icu,
    CASE WHEN n.next_stay_id IS NOT NULL THEN 1 ELSE 0 END AS has_next_icu_stay,
    CASE
        WHEN n.icu_death_flag = 1 THEN NULL
        WHEN n.next_icu_intime IS NOT NULL
         AND DATETIME_DIFF(n.next_icu_intime, n.index_icu_outtime, MINUTE) >= 0
         AND DATETIME_DIFF(n.next_icu_intime, n.index_icu_outtime, MINUTE) <= 4320
        THEN 1
        WHEN n.next_icu_intime IS NOT NULL
         AND DATETIME_DIFF(n.next_icu_intime, n.index_icu_outtime, MINUTE) < 0
        THEN NULL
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
         AND DATETIME_DIFF(n.next_icu_intime, n.index_icu_outtime, MINUTE) BETWEEN 0 AND 4320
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
    {",\n    ".join(select_lines)}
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
    ctes: List[str] = []
    union_parts: List[str] = []
    all_aliases: List[str] = []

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
{",\n".join(ctes)},
labs_long AS (
    {" UNION ALL ".join(union_parts)}
)
SELECT
    {",\n    ".join(select_lines)}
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
        {",\n        ".join(sofa_lines)}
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
        {",\n        ".join(gcs_lines)}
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
        COALESCE(CAST(ie.totalamount AS FLOAT64), CAST(ie.amount AS FLOAT64)) AS total_amount,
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
      AND COALESCE(CAST(ie.totalamount AS FLOAT64), CAST(ie.amount AS FLOAT64)) IS NOT NULL
      AND NOT REGEXP_CONTAINS(LOWER(COALESCE(di.label, '')), r'irrigant|lock')
),
fluid_agg AS (
    SELECT
        subject_id,
        hadm_id,
        index_stay_id,
        ROUND(SUM(
            CASE
                WHEN event_seconds > 0 THEN total_amount * GREATEST(DATETIME_DIFF(LEAST(endtime, icu_outtime), GREATEST(starttime, icu_intime), SECOND), 0) / event_seconds
                WHEN starttime BETWEEN icu_intime AND icu_outtime THEN total_amount
                ELSE 0
            END
        ), 2) AS fluid_input_total_icu,
        ROUND(SUM(
            CASE
                WHEN event_seconds > 0 THEN total_amount * GREATEST(DATETIME_DIFF(LEAST(endtime, icu_outtime), GREATEST(starttime, window_start_24h), SECOND), 0) / event_seconds
                WHEN starttime BETWEEN window_start_24h AND icu_outtime THEN total_amount
                ELSE 0
            END
        ), 2) AS fluid_input_total_24h,
        ROUND(SUM(
            CASE
                WHEN event_seconds > 0 THEN total_amount * GREATEST(DATETIME_DIFF(LEAST(endtime, icu_outtime), GREATEST(starttime, window_start_48h), SECOND), 0) / event_seconds
                WHEN starttime BETWEEN window_start_48h AND icu_outtime THEN total_amount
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
        {last_value_expr('u.urineoutput IS NOT NULL', 'u.charttime', 'u.urineoutput')} AS urine_output_last_value,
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
        {last_value_expr('r.charttime BETWEEN c.window_start_24h AND c.icu_outtime AND r.urineoutput_6hr IS NOT NULL', 'r.charttime', 'r.urineoutput_6hr')} AS urine_output_6hr_roll_last,
        {last_value_expr('r.charttime BETWEEN c.window_start_24h AND c.icu_outtime AND r.urineoutput_12hr IS NOT NULL', 'r.charttime', 'r.urineoutput_12hr')} AS urine_output_12hr_roll_last,
        {last_value_expr('r.charttime BETWEEN c.window_start_24h AND c.icu_outtime AND r.urineoutput_24hr IS NOT NULL', 'r.charttime', 'r.urineoutput_24hr')} AS urine_output_24hr_roll_last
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
        {last_value_expr('r.charttime BETWEEN c.window_start_48h AND c.icu_outtime AND r.dialysis_present IS NOT NULL', 'r.charttime', 'r.dialysis_present')} AS rrt_present_last_48h_numeric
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


def write_sql_files() -> Dict[str, str]:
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


def assert_unique_keys(df: pd.DataFrame, keys: List[str], name: str) -> None:
    duplicate_count = int(df.duplicated(subset=keys).sum())
    if duplicate_count:
        raise ValueError(f"{name}: duplicate key rows detected ({duplicate_count})")


def build_query_runs(sql_map: Dict[str, str]) -> List[Dict[str, object]]:
    return [
        {"name": "cohort_base", "sql": sql_map["cohort"], "csv": COHORT_CSV},
        {"name": "icu_readmission_label_72h", "sql": sql_map["label"], "csv": LABEL_CSV},
        {"name": "discharge_window_vitals_24h", "sql": sql_map["vitals_24h"], "csv": VITALS_24H_CSV},
        {"name": "discharge_window_vitals_48h", "sql": sql_map["vitals_48h"], "csv": VITALS_48H_CSV},
        {"name": "discharge_window_labs_24h", "sql": sql_map["labs_24h"], "csv": LABS_24H_CSV},
        {"name": "discharge_window_labs_48h", "sql": sql_map["labs_48h"], "csv": LABS_48H_CSV},
        {"name": "discharge_window_sofa", "sql": sql_map["sofa"], "csv": SOFA_CSV},
        {"name": "discharge_window_treatments", "sql": sql_map["treatment"], "csv": TREATMENT_CSV},
    ]


def merge_feature_tables(tables: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    label_df = tables["icu_readmission_label_72h"].copy()
    cohort_df = tables["cohort_base"].copy()
    model_df = cohort_df.merge(label_df, on=KEY_COLS, how="left", suffixes=("", "_label"))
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
        model_df = model_df.merge(feature_df, on=KEY_COLS, how="left")

    assert_unique_keys(model_df, KEY_COLS, "modeling_table")
    return model_df


def build_subset_tables(treatment_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    urine_cols = KEY_COLS + [
        col for col in treatment_df.columns if col.startswith("urine_output_")
    ]
    urine_df = treatment_df[urine_cols].copy()

    vent_cols = KEY_COLS + [
        col
        for col in treatment_df.columns
        if (
            col.startswith("invasive_vent_")
            or col.startswith("noninvasive_support_")
            or col.startswith("vasopressor_")
            or col.startswith("rrt_")
        )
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


def build_extraction_log(records: List[Dict[str, object]]) -> str:
    lines = [
        "# Extraction Log",
        "",
        f"- 실행 시각: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- billing project: `{BILLING_PROJECT}`",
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


def build_extraction_summary(
    tables: Dict[str, pd.DataFrame],
    modeling_df: pd.DataFrame,
    missingness_df: pd.DataFrame,
    records: List[Dict[str, object]],
) -> str:
    cohort_size = len(tables["cohort_base"])
    eligible_size = len(modeling_df)
    label_pos = int((modeling_df["readmission_72h"] == 1).sum())
    label_neg = int((modeling_df["readmission_72h"] == 0).sum())
    high_missing = missingness_df[missingness_df["missing_pct"] >= 30]["column_name"].tolist()[:20]

    lines = [
        "# Extraction Summary",
        "",
        "## 개요",
        f"- 프로젝트 제목: {PROJECT_TITLE}",
        "- primary outcome: ICU readmission",
        "- label definition: first ICU discharge followed by ICU readmission within 72 hours in the same `hadm_id`",
        "- feature window: `ICU outtime` 이전 24시간, 48시간, 그리고 전체 ICU stay 요약",
        "- index cohort: 같은 `hadm_id` 내 첫 ICU stay 자체가 `sepsis3-positive`인 성인 환자",
        "",
        "## 생성 파일",
        f"- `{COHORT_CSV.relative_to(ROOT)}`",
        f"- `{LABEL_CSV.relative_to(ROOT)}`",
        f"- `{VITALS_24H_CSV.relative_to(ROOT)}`",
        f"- `{VITALS_48H_CSV.relative_to(ROOT)}`",
        f"- `{LABS_24H_CSV.relative_to(ROOT)}`",
        f"- `{LABS_48H_CSV.relative_to(ROOT)}`",
        f"- `{SOFA_CSV.relative_to(ROOT)}`",
        f"- `{TREATMENT_CSV.relative_to(ROOT)}`",
        f"- `{URINE_CSV.relative_to(ROOT)}`",
        f"- `{VENT_VASO_CSV.relative_to(ROOT)}`",
        f"- `{MODELING_CSV.relative_to(ROOT)}`",
        "",
        "## 핵심 결과",
        f"- cohort_base row 수: `{cohort_size:,}`",
        f"- modeling table row 수(label non-null): `{eligible_size:,}`",
        f"- 72시간 ICU 재입원 양성 수: `{label_pos:,}`",
        f"- 72시간 ICU 재입원 음성 수: `{label_neg:,}`",
        f"- 양성 비율: `{(label_pos / eligible_size * 100):.2f}%`" if eligible_size else "- 양성 비율: `0.00%`",
        "",
        "## 임상적 근거 표",
        "| feature group | 왜 추출하는가 | 근거 상태 |",
        "|---|---|---|",
        "| vitals | 혈역학·호흡·체온 회복 부족 신호를 보기 위해 추출한다. 퇴실 직전 평균값보다 마지막 값과 극값, 측정 빈도도 함께 남긴다. | 근거 확인 필요 |",
        "| lactate / ABG | 조직 저관류, 산염기 상태, 산소화 이상을 시사할 수 있어 퇴실 시점 잔존 위험 신호 후보로 남긴다. 선택적 측정 편향 가능성을 함께 본다. | 근거 확인 필요 |",
        "| chemistry / CBC / coagulation / bilirubin | 신기능, 전해질, 응고계, 간기능, 염증 반응 회복 여부를 요약하기 위해 추출한다. | 근거 확인 필요 |",
        "| SOFA / GCS | 장기부전 잔존 정도와 신경학적 회복 상태를 퇴실 직전 창으로 요약하기 위해 사용한다. | 근거 확인 필요 |",
        "| antibiotics / fluid / vasopressor / ventilation / RRT / urine output | 치료 강도 자체가 적응증 편향을 가질 수 있지만, 퇴실 전에도 자원 의존성이 남아 있는지 보기 위해 marker로 보존한다. | 근거 확인 필요 |",
        "",
        "## 데이터 품질 이슈",
        "- `possible_planned_readmission_flag`는 procedure/service proximity heuristic이라 완전한 planned/unplanned 분리는 아니다.",
        "- `antibiotic_any_*`는 처방명 정규식과 route 제외 규칙 기반이다. 실제 투여와 완전히 동일하지 않다.",
        "- `fluid_input_total_*`는 `inputevents`의 fluid category를 사용했고, window 안 겹침 시간에 비례해 부분 배분했다.",
        "- `urine_output_*`는 absence를 자동으로 0으로 두지 않고 `measured_flag`를 같이 남겼다.",
        "- 고결측 후보 상위 컬럼: " + (", ".join(high_missing) if high_missing else "없음"),
        "",
        "## 검증",
        "- `cohort_base`, 각 feature table, final modeling table 모두 `subject_id + hadm_id + index_stay_id` 중복 여부를 확인했다.",
        "- feature query는 모두 `charttime/starttime/endtime <= index ICU outtime` 조건을 사용해 post-discharge leakage를 차단했다.",
        "- final modeling table은 `readmission_72h IS NOT NULL`인 index stay만 포함했다.",
        "",
        "## Query Cost",
        "| query | dry run size | rows |",
        "|---|---:|---:|",
    ]
    for record in records:
        lines.append(
            f"| {record['name']} | {record['dry_size']} | {record.get('rows', '')} |"
        )

    lines.extend(
        [
            "",
            "## handoff summary",
            "1. 이번 단계에서 한 일",
            "BigQuery 원본에서 sepsis ICU 첫 stay cohort, 72시간 ICU 재입원 label, 퇴실 전 vitals/labs/SOFA/treatment features, 최종 modeling table을 순차 추출했다.",
            "",
            "2. 생성/수정한 파일",
            f"`{COHORT_CSV.relative_to(ROOT)}`",
            f"`{LABEL_CSV.relative_to(ROOT)}`",
            f"`{VITALS_24H_CSV.relative_to(ROOT)}`",
            f"`{VITALS_48H_CSV.relative_to(ROOT)}`",
            f"`{LABS_24H_CSV.relative_to(ROOT)}`",
            f"`{LABS_48H_CSV.relative_to(ROOT)}`",
            f"`{SOFA_CSV.relative_to(ROOT)}`",
            f"`{TREATMENT_CSV.relative_to(ROOT)}`",
            f"`{URINE_CSV.relative_to(ROOT)}`",
            f"`{VENT_VASO_CSV.relative_to(ROOT)}`",
            f"`{MODELING_CSV.relative_to(ROOT)}`",
            f"`{SCHEMA_CSV.relative_to(ROOT)}`",
            f"`{MISSINGNESS_CSV.relative_to(ROOT)}`",
            f"`{LABEL_DIST_CSV.relative_to(ROOT)}`",
            f"`{EXTRACTION_LOG_MD.relative_to(ROOT)}`",
            f"`{EXTRACTION_SUMMARY_MD.relative_to(ROOT)}`",
            f"`{HANDOFF_MD.relative_to(ROOT)}`",
            f"`{SLIDES_HTML.relative_to(ROOT)}`",
            f"`{SQL_01.relative_to(ROOT)}`",
            f"`{SQL_02.relative_to(ROOT)}`",
            f"`{SQL_03.relative_to(ROOT)}`",
            f"`{SQL_04.relative_to(ROOT)}`",
            f"`{SQL_05.relative_to(ROOT)}`",
            f"`{SQL_06.relative_to(ROOT)}`",
            f"`{SQL_07.relative_to(ROOT)}`",
            "",
            "3. 핵심 결과",
            f"모델링 가능한 index ICU stay는 `{eligible_size:,}`건이며, 그중 72시간 이내 ICU 재입원 양성은 `{label_pos:,}`건, 음성은 `{label_neg:,}`건이다.",
            "",
            "4. 의학적 근거가 필요한 판단",
            "72시간 window의 최종 정당화, planned readmission heuristic의 임상적 수용 범위, 치료강도 변수를 risk factor가 아니라 marker로 해석하는 방식은 추가 근거 정리가 필요하다.",
            "",
            "5. 데이터 품질 이슈",
            "planned readmission 구분 불완전, antibiotic/fluid heuristic 사용, urine output 결측과 무측정 구분 필요, ABG/응고계/bilirubin 계열의 선택적 측정 편향 가능성이 남아 있다.",
            "",
            "6. 다음 단계에서 해야 할 일",
            "이 modeling table 기준으로 EDA를 진행하되, `possible_planned_readmission_flag`, `possible_transfer_continuation_flag`, `observation_issue_flag`를 sensitivity analysis 층으로 분리해 재입원군과 비재입원군을 비교해야 한다.",
        ]
    )
    return "\n".join(lines) + "\n"


def build_handoff_md(modeling_df: pd.DataFrame, tables: Dict[str, pd.DataFrame], missingness_df: pd.DataFrame) -> str:
    eligible_size = len(modeling_df)
    label_pos = int((modeling_df["readmission_72h"] == 1).sum())
    label_neg = int((modeling_df["readmission_72h"] == 0).sum())
    high_missing = missingness_df[missingness_df["missing_pct"] >= 30]["column_name"].tolist()[:12]
    extracted_files = [
        "data/interim/cohort_base.csv",
        "data/interim/icu_readmission_label_72h.csv",
        "data/interim/discharge_window_vitals_24h.csv",
        "data/interim/discharge_window_vitals_48h.csv",
        "data/interim/discharge_window_labs_24h.csv",
        "data/interim/discharge_window_labs_48h.csv",
        "data/interim/discharge_window_sofa.csv",
        "data/interim/discharge_window_treatments.csv",
        "data/interim/urine_output_features.csv",
        "data/interim/ventilation_vasopressor_features.csv",
        "data/processed/modeling_table_72h_readmission.csv",
    ]

    lines = [
        "# Step2B BigQuery Extraction Handoff",
        "",
        "PROJECT_STATE:",
        "- current_step: step2B_bigquery_data_extraction",
        f"- project_title: {PROJECT_TITLE}",
        "- primary_outcome: ICU readmission",
        "- label_definition: first ICU discharge followed by next ICU stay within 72 hours in the same hadm; ICU death excluded from usable label and planned return flagged heuristically",
        f"- extracted_files: {', '.join(extracted_files)}",
        f"- cohort_size: {len(tables['cohort_base'])}",
        f"- readmission_72h_positive_count: {label_pos}",
        f"- readmission_72h_negative_count: {label_neg}",
        f"- label_distribution: positive {label_pos}/{eligible_size} ({(label_pos / eligible_size * 100):.2f}%)" if eligible_size else "- label_distribution: n/a",
        "- feature_windows_created: vitals/labs 24h and 48h; SOFA/GCS 24h and 48h; treatments ICU-wide plus 24h/48h",
        "- major_features_created: vitals summary, labs summary, SOFA summary, GCS summary, antibiotics, fluid input, urine output, ventilation, vasopressor, RRT",
        f"- high_missingness_features: {', '.join(high_missing) if high_missing else 'none_above_30pct'}",
        "- timestamp_leakage_check_result: all extraction SQL explicitly restricts source timestamps to <= index ICU outtime; final table built only from those pre-discharge summaries",
        "- known_data_limitations: planned readmission heuristic only partial; antibiotics are prescription-based; fluid categories are heuristic; selective measurement bias remains for ABG/coagulation/bilirubin",
        "- files_created: reports/extraction_summary.md, reports/extraction_log.md, reports/handoff_step2B_extraction.md, reports/slides_step2_data_extraction.html, sql/01-07, outputs/tables/modeling_table_schema.csv, outputs/tables/modeling_table_missingness.csv, outputs/tables/label_distribution.csv",
        "- next_step_prompt_should_reflect: use the new 72h ICU readmission modeling table for EDA only; compare readmission vs non-readmission groups using pre-discharge features and keep planned/transfer-continuation flags as sensitivity strata",
        "",
        "## handoff summary",
        "1. 이번 단계에서 한 일",
        "BigQuery에서 실제 분석용 cohort, label, pre-discharge feature table, final modeling table을 추출했다.",
        "",
        "2. 생성/수정한 파일",
        "`data/interim/cohort_base.csv`",
        "`data/interim/icu_readmission_label_72h.csv`",
        "`data/interim/discharge_window_vitals_24h.csv`",
        "`data/interim/discharge_window_vitals_48h.csv`",
        "`data/interim/discharge_window_labs_24h.csv`",
        "`data/interim/discharge_window_labs_48h.csv`",
        "`data/interim/discharge_window_sofa.csv`",
        "`data/interim/discharge_window_treatments.csv`",
        "`data/interim/urine_output_features.csv`",
        "`data/interim/ventilation_vasopressor_features.csv`",
        "`data/processed/modeling_table_72h_readmission.csv`",
        "`outputs/tables/modeling_table_schema.csv`",
        "`outputs/tables/modeling_table_missingness.csv`",
        "`outputs/tables/label_distribution.csv`",
        "`reports/extraction_summary.md`",
        "`reports/handoff_step2B_extraction.md`",
        "`reports/extraction_log.md`",
        "`reports/slides_step2_data_extraction.html`",
        "",
        "3. 핵심 결과",
        f"label이 유효한 modeling row는 `{eligible_size:,}`건이며, 72시간 ICU 재입원 양성 `{label_pos:,}`건, 음성 `{label_neg:,}`건으로 정리됐다.",
        "",
        "4. 의학적 근거가 필요한 판단",
        "72시간 기준, 치료강도 변수 해석, planned readmission heuristic 사용 범위는 추가 근거 정리가 필요하다.",
        "",
        "5. 데이터 품질 이슈",
        "planned/unplanned 완전 분리 불가, medication/fluids heuristic, selective measurement bias, shortened follow-up cases 존재.",
        "",
        "6. 다음 단계에서 해야 할 일",
        "새 modeling table 기반 EDA를 진행하고, 관찰창 이슈와 planned/transfer continuation flag를 분리해 민감도 분석을 설계해야 한다.",
    ]
    return "\n".join(lines) + "\n"


def build_slides_html() -> str:
    return """<!DOCTYPE html>
<html lang="ko">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Step2 Data Extraction</title>
  <style>
    :root {
      --bg: #f5efe4;
      --paper: #fffaf0;
      --ink: #1d2a33;
      --accent: #8c3b2a;
      --accent-2: #365c62;
      --line: #d8c9af;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: "Pretendard", "Noto Sans KR", sans-serif;
      color: var(--ink);
      background:
        radial-gradient(circle at top left, rgba(140,59,42,0.12), transparent 30%),
        radial-gradient(circle at bottom right, rgba(54,92,98,0.12), transparent 28%),
        var(--bg);
    }
    .deck {
      width: min(1120px, 92vw);
      margin: 32px auto 48px;
      display: grid;
      gap: 22px;
    }
    .slide {
      background: linear-gradient(180deg, rgba(255,250,240,0.98), rgba(250,245,235,0.98));
      border: 1px solid var(--line);
      border-radius: 24px;
      padding: 34px 38px;
      box-shadow: 0 18px 40px rgba(42, 31, 20, 0.08);
      min-height: 360px;
    }
    h1 {
      margin: 0 0 10px;
      font-size: 2rem;
      letter-spacing: -0.04em;
    }
    h2 {
      margin: 0 0 18px;
      color: var(--accent);
      font-size: 1.18rem;
      font-weight: 700;
    }
    p, li {
      font-size: 1rem;
      line-height: 1.6;
    }
    ul {
      padding-left: 22px;
      margin: 0;
    }
    .visual {
      margin-top: 22px;
      padding: 18px 20px;
      border-radius: 18px;
      background: rgba(54, 92, 98, 0.08);
      border-left: 5px solid var(--accent-2);
      font-size: 0.96rem;
      line-height: 1.6;
    }
  </style>
</head>
<body>
  <main class="deck">
    <section class="slide">
      <h1>왜 기존 CSV로는 부족했는가</h1>
      <h2>기존 추출본은 현재 연구 질문의 label과 완전히 일치하지 않았다</h2>
      <ul>
        <li>기존 CSV는 hospital readmission 중심으로 만들어져 있어 ICU readmission 72시간 label과 다르다.</li>
        <li>cohort, timeseries, treatments 사이 버전 불일치와 정합성 이슈가 있었다.</li>
        <li>퇴실 전 24시간·48시간 창 기준 feature를 다시 정의하려면 원본 구조를 직접 다시 봐야 했다.</li>
      </ul>
      <div class="visual">핵심 전환: 기존 파일 재사용보다 BigQuery 원본을 기준으로 label과 feature window를 다시 고정하는 쪽이 leakage와 해석 오류를 줄인다.</div>
    </section>
    <section class="slide">
      <h1>왜 BigQuery 원본 구조를 다시 봐야 하는가</h1>
      <h2>index ICU stay, 다음 ICU stay, pre-discharge event를 같은 기준으로 묶어야 한다</h2>
      <ul>
        <li>`icustays`로 같은 `hadm_id` 안의 첫 ICU stay와 다음 ICU stay를 계산한다.</li>
        <li>`sepsis3`로 첫 ICU stay 자체가 sepsis-positive인지 고정한다.</li>
        <li>vitals, labs, SOFA, treatment는 모두 `index ICU outtime` 이전으로 잘라서 요약한다.</li>
      </ul>
      <div class="visual">원본 구조 확인 덕분에 `derived.coagulation`, `derived.enzyme`, `derived.urine_output` 같은 실제 사용 가능한 파생 테이블도 반영할 수 있었다.</div>
    </section>
    <section class="slide">
      <h1>우리가 새로 추출할 데이터 묶음</h1>
      <h2>한 번에 합치지 않고 주제별 중간 파일로 분리했다</h2>
      <ul>
        <li>cohort base: 기본 key, 시간, sepsis 정보, ICU 사망 flag</li>
        <li>label: 72시간 ICU 재입원 여부와 planned/transfer continuation heuristic flag</li>
        <li>vitals/labs/SOFA: 24h, 48h 요약</li>
        <li>treatments: antibiotics, fluid, urine output, ventilation, vasopressor, RRT</li>
        <li>final modeling table: index stay 1행 기준 wide table</li>
      </ul>
      <div class="visual">중간 파일 분리는 오류 위치를 빠르게 찾고, 나중에 특정 feature group만 다시 추출할 수 있게 해준다.</div>
    </section>
    <section class="slide">
      <h1>ICU 재입원 label 생성 흐름</h1>
      <h2>첫 ICU 퇴실 이후 같은 입원 안에서 다음 ICU stay를 찾는다</h2>
      <ul>
        <li>같은 `hadm_id` 내 첫 ICU stay를 index로 정의한다.</li>
        <li>같은 `hadm_id`의 두 번째 ICU stay `intime`과 index `outtime` 차이를 계산한다.</li>
        <li>72시간 이내면 양성, 아니면 음성으로 둔다.</li>
        <li>단, ICU death, 72시간 내 병원 퇴원, 매우 짧은 gap, 시술 인접 재입실은 flag로 별도 남긴다.</li>
      </ul>
      <div class="visual">이 label은 outcome 정의 자체보다 이후 EDA에서 어떤 환자를 sensitivity analysis로 따로 볼지 정하는 역할도 한다.</div>
    </section>
    <section class="slide">
      <h1>퇴실 전 feature window 구조</h1>
      <h2>핵심 원칙은 outtime 이전 정보만 사용한다는 점이다</h2>
      <ul>
        <li>24시간 창: 퇴실 직전 변화와 마지막 상태를 본다.</li>
        <li>48시간 창: 더 완만한 회복 흐름과 반복 이상을 본다.</li>
        <li>ICU 전체 stay 요약: 치료 의존성과 누적 자원 사용을 본다.</li>
        <li>short stay는 `icu_intime` 기준으로 창 시작을 잘라 leakage 없이 유지한다.</li>
      </ul>
      <div class="visual">모든 SQL은 `charttime/starttime/endtime <= index ICU outtime`를 강제해 post-discharge data 혼입을 막는다.</div>
    </section>
    <section class="slide">
      <h1>다음 단계에서 할 EDA</h1>
      <h2>이제는 추출 품질을 먼저 확인하고 그다음 군 비교로 넘어간다</h2>
      <ul>
        <li>72시간 readmission 양성/음성 분포와 cohort 제외 row를 먼저 점검한다.</li>
        <li>결측률과 측정 빈도가 높은 변수, 낮은 변수를 나눠 본다.</li>
        <li>planned/transfer continuation flag가 있는 양성 사례를 sensitivity layer로 분리한다.</li>
        <li>잔존 위험 신호 해석은 퇴실 전 feature만으로 진행한다.</li>
      </ul>
      <div class="visual">다음 EDA의 목적은 성능 실험이 아니라, 재입원군의 pre-discharge pattern이 어떤 변수 묶음에서 가장 먼저 드러나는지 확인하는 것이다.</div>
    </section>
  </main>
</body>
</html>
"""


def main() -> None:
    ensure_dirs()
    sql_map = write_sql_files()
    client = get_client()

    validation_df = run_query(client, "SELECT 1 AS ok")
    if validation_df.empty or int(validation_df.iloc[0]["ok"]) != 1:
        raise RuntimeError("BigQuery access check failed")

    records: List[Dict[str, object]] = []
    tables: Dict[str, pd.DataFrame] = {}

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
    EXTRACTION_SUMMARY_MD.write_text(
        build_extraction_summary(tables, modeling_df, missingness_df, records),
        encoding="utf-8",
    )
    HANDOFF_MD.write_text(build_handoff_md(modeling_df, tables, missingness_df), encoding="utf-8")
    SLIDES_HTML.write_text(build_slides_html(), encoding="utf-8")


if __name__ == "__main__":
    main()
