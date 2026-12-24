import sqlite3
import unittest

import pandas as pd

from src.data.extract_bigquery_mimic import (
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
