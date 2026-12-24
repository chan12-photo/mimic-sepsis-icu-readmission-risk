import re
import sqlite3
import unittest

import pandas as pd

from src.data.extract_bigquery_mimic import (
    DATASET_DERIVED,
    DATASET_HOSP,
    DATASET_ICU,
    build_cohort_sql,
    build_label_sql,
    build_labs_sql,
    build_next_icu_candidates_cte,
    build_query_runs,
    build_sofa_sql,
    build_treatment_sql,
    build_vitals_sql,
    merge_feature_tables,
)


class SqlGenerationTests(unittest.TestCase):
    def test_next_stay_selection_runs_on_synthetic_admissions(self) -> None:
        # Execute the actual ranking CTE with synthetic relative times. Only the
        # physical table name changes for SQLite; the join/window logic does not.
        with sqlite3.connect(":memory:") as db:
            db.executescript("""
                CREATE TABLE cohort (subject_id, hadm_id, index_stay_id, icu_outtime);
                CREATE TABLE icustays (hadm_id, stay_id, intime);
                INSERT INTO cohort VALUES (1, 10, 101, 20), (2, 20, 203, 40),
                    (3, 30, 301, 20), (4, 40, 401, 20), (5, 50, 501, 20);
                INSERT INTO icustays VALUES
                    (10, 101, 0), (10, 102, 21), (10, 103, 25),
                    (20, 201, 0), (20, 202, 10), (20, 203, 30), (20, 204, 41),
                    (31, 302, 21), (30, 301, 0),
                    (40, 401, 0), (40, 402, 19), (40, 404, 22), (40, 403, 22),
                    (50, 501, 20), (50, 502, 20);
            """)
            cte = build_next_icu_candidates_cte().replace(f"`{DATASET_ICU}.icustays`", "icustays")
            result = db.execute(
                f"WITH {cte} SELECT index_stay_id, next_stay_id "
                "FROM next_icu_candidates WHERE next_stay_rank = 1 ORDER BY index_stay_id"
            ).fetchall()
        self.assertEqual(result, [(101, 102), (203, 204), (301, None), (401, 403), (501, 502)])

    def test_label_boundary_and_invalid_discharge_anchors(self) -> None:
        sql = build_label_sql()
        end = sql.index("END AS readmission_72h") + len("END")
        start = sql.rfind("CASE", 0, end)
        expression = sql[start:end].replace(
            "DATETIME_ADD(n.index_icu_outtime, INTERVAL 72 HOUR)",
            "(n.index_icu_outtime + 72)",
        )
        # Relative hours preserve the interval comparison, including fractional
        # seconds. This does not claim to validate the BigQuery service itself.
        cases = [
            ((0, 24, 200, None, 0, 96), 1),
            ((0, 24, 200, None, 0, 96 + 1 / 3600), 0),
            ((0, 24, 200, None, 0, 24), 1),
            ((0, 24, 200, None, 0, None), 0),
            ((30, 24, 200, None, 0, None), None),
            ((0, 24, 20, None, 0, None), None),
            ((0, 24, 200, 24, 1, None), None),
            ((0, 24, 200, -1, 0, None), None),
        ]
        with sqlite3.connect(":memory:") as db:
            for values, expected in cases:
                with self.subTest(values=values):
                    query = f"""SELECT {expression} FROM (
                        SELECT ? AS index_icu_intime, ? AS index_icu_outtime,
                               ? AS dischtime, ? AS deathtime, ? AS icu_death_flag,
                               ? AS next_icu_intime
                    ) AS n"""
                    self.assertEqual(db.execute(query, values).fetchone()[0], expected)

    def test_age_is_computed_at_admission(self) -> None:
        # anchor_age is the age in anchor_year, not at each admission.
        sql = build_cohort_sql()
        for dataset, table in (
            (DATASET_DERIVED, "sepsis3"),
            (DATASET_ICU, "icustays"),
            (DATASET_HOSP, "admissions"),
            (DATASET_HOSP, "patients"),
        ):
            sql = sql.replace(f"`{dataset}.{table}`", table)
        sql = sql.replace(
            "EXTRACT(YEAR FROM a.admittime)", "CAST(strftime('%Y', a.admittime) AS INTEGER)"
        )
        sql = re.sub(
            r"DATETIME_ADD\(([\w.]+), INTERVAL 72 HOUR\)", r"datetime(\1, '+72 hours')", sql
        )
        sql = sql.replace(", MINUTE)", ")")
        with sqlite3.connect(":memory:") as db:
            db.create_function("DATETIME_DIFF", 2, lambda end, start: 0)
            db.executescript("""
                CREATE TABLE sepsis3 (subject_id, stay_id, antibiotic_time, culture_time,
                    suspected_infection_time, sofa_time, sofa_score, respiration, coagulation,
                    liver, cardiovascular, cns, renal, sepsis3);
                CREATE TABLE icustays (hadm_id, stay_id, intime, outtime, first_careunit,
                    last_careunit, los);
                CREATE TABLE admissions (hadm_id, admittime, dischtime, deathtime,
                    hospital_expire_flag, race, admission_type, admission_location,
                    discharge_location);
                CREATE TABLE patients (subject_id, gender, anchor_age, anchor_year);
            """)
            # subject, anchor_age, anchor_year, admission year
            for subject, age, anchor, year in [
                (1, 60, 2153, 2153),
                (2, 60, 2153, 2156),
                (3, 17, 2150, 2151),
                (4, 17, 2150, 2150),
            ]:
                day = f"{year}-03-0"
                db.execute("INSERT INTO patients VALUES (?, 'F', ?, ?)", (subject, age, anchor))
                db.execute(
                    "INSERT INTO sepsis3 (subject_id, stay_id, sepsis3) VALUES (?, ?, 1)",
                    (subject, subject),
                )
                db.execute(
                    "INSERT INTO icustays (hadm_id, stay_id, intime, outtime) VALUES (?, ?, ?, ?)",
                    (subject, subject, f"{day}1 00:00:00", f"{day}3 00:00:00"),
                )
                db.execute(
                    "INSERT INTO admissions (hadm_id, admittime) VALUES (?, ?)",
                    (subject, f"{day}1 00:00:00"),
                )
            result = db.execute(f"SELECT subject_id, age FROM ({sql}) ORDER BY 1").fetchall()
        self.assertEqual(result, [(1, 60), (2, 63), (3, 18)])

    def test_fluid_input_sums_infused_volume_not_bag_size(self) -> None:
        sql = build_treatment_sql()
        ctes = sql[sql.index("fluid_raw AS (") : sql.index("urine_agg AS (")].rstrip().rstrip(",")
        for table in ("inputevents", "d_items"):
            ctes = ctes.replace(f"`{DATASET_ICU}.{table}`", table)
        ctes = ctes.replace(", SECOND)", ")").replace(" r'", " '")

        class CountIf:
            def __init__(self) -> None:
                self.count = 0

            def step(self, value) -> None:
                self.count += bool(value)

            def finalize(self) -> int:
                return self.count

        hour = 3600
        # stay, start hour, end hour, amount, unit, bag total; discharge is at hour 24.
        events = [
            # One 1,000 mL bag with two rate changes: every row repeats the bag total.
            (1, 1, 2, 300, "ml", 1000),
            (1, 2, 3, 400, "ml", 1000),
            (1, 3, 4, 300, "ml", 1000),
            # Half of the infused volume runs after discharge; the bag was not finished.
            (2, 23, 25, 600, "ml", 1000),
            # Litres are converted; an additive in mEq is not a volume.
            (3, 1, 2, 0.5, "L", 500),
            (3, 1, 2, 20, "mEq", 500),
        ]
        with sqlite3.connect(":memory:") as db:
            db.create_function("GREATEST", 2, max)
            db.create_function("LEAST", 2, min)
            db.create_function("DATETIME_DIFF", 2, lambda end, start: end - start)
            db.create_function(
                "REGEXP_CONTAINS", 2, lambda text, pattern: bool(re.search(pattern, text))
            )
            db.create_aggregate("COUNTIF", 1, CountIf)
            db.executescript("""
                CREATE TABLE cohort_windows (subject_id, hadm_id, index_stay_id, icu_intime,
                    icu_outtime, window_start_24h, window_start_48h);
                CREATE TABLE inputevents (stay_id, itemid, starttime, endtime, amount, amountuom,
                    totalamount, ordercategoryname, statusdescription);
                CREATE TABLE d_items (itemid, label);
            """)
            db.executemany(
                "INSERT INTO cohort_windows VALUES (?, ?, ?, 0, ?, 0, 0)",
                [(stay, stay, stay, 24 * hour) for stay in (1, 2, 3)],
            )
            db.executemany(
                "INSERT INTO inputevents VALUES "
                "(?, 1, ?, ?, ?, ?, ?, '02-Fluids (Crystalloids)', 'FinishedRunning')",
                [(s, a * hour, b * hour, amt, uom, bag) for s, a, b, amt, uom, bag in events],
            )
            result = db.execute(
                f"WITH {ctes} SELECT index_stay_id, fluid_input_total_24h "
                "FROM fluid_agg ORDER BY index_stay_id"
            ).fetchall()
        self.assertEqual(result, [(1, 1000.0), (2, 300.0), (3, 500.0)])

    def test_all_public_query_builders_produce_complete_runs(self) -> None:
        sql_map = {
            "cohort": build_cohort_sql(),
            "label": build_label_sql(),
            "vitals_24h": build_vitals_sql(24),
            "vitals_48h": build_vitals_sql(48),
            "labs_24h": build_labs_sql(24),
            "labs_48h": build_labs_sql(48),
            "sofa": build_sofa_sql(),
            "treatment": build_treatment_sql(),
        }
        runs = build_query_runs(sql_map)

        self.assertEqual(len(runs), 8)
        self.assertEqual(
            [run["name"] for run in runs],
            [
                "cohort_base",
                "icu_readmission_label_72h",
                "discharge_window_vitals_24h",
                "discharge_window_vitals_48h",
                "discharge_window_labs_24h",
                "discharge_window_labs_48h",
                "discharge_window_sofa",
                "discharge_window_treatments",
            ],
        )
        for run in runs:
            sql = str(run["sql"])
            self.assertTrue(sql.strip())
            self.assertEqual(sql.upper().count("WITH SEPSIS_FIRST_ICU"), 1)
            self.assertNotIn("MIMIC_BILLING_PROJECT", sql)

    def test_modeling_merge_rejects_duplicate_feature_keys(self) -> None:
        keys = {"subject_id": [1], "hadm_id": [10], "index_stay_id": [100]}
        tables = {
            "cohort_base": pd.DataFrame(keys),
            "icu_readmission_label_72h": pd.DataFrame({**keys, "readmission_72h": [1]}),
            "discharge_window_vitals_24h": pd.DataFrame(
                {
                    "subject_id": [1, 1],
                    "hadm_id": [10, 10],
                    "index_stay_id": [100, 100],
                    "heart_rate_mean_24h": [80.0, 81.0],
                }
            ),
        }
        for key in (
            "discharge_window_vitals_48h",
            "discharge_window_labs_24h",
            "discharge_window_labs_48h",
            "discharge_window_sofa",
            "discharge_window_treatments",
        ):
            tables[key] = pd.DataFrame(keys)

        with self.assertRaises(pd.errors.MergeError):
            merge_feature_tables(tables)


if __name__ == "__main__":
    unittest.main()
