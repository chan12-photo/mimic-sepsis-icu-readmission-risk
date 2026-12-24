"""Fit the four real model pipelines using synthetic rows in a temporary directory."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd

from src.models import run_marker_aware as modeling


class PipelineSmokeTests(unittest.TestCase):
    def test_four_models_and_aggregate_outputs_without_private_files(self) -> None:
        rng = np.random.default_rng(20261011)
        n = 240
        names = modeling.CONSERVATIVE_BASELINE + [
            col for cols in modeling.MARKER_AWARE_ADDITIONS.values() for col in cols
        ]
        df = pd.DataFrame(rng.normal(size=(n, len(names))), columns=names)
        df.loc[::7, "lactate_last_24h"] = np.nan
        df["gender"] = np.where(np.arange(n) % 2, "M", "F")
        df["subject_id"] = np.repeat(np.arange(n // 2), 2)
        df["hadm_id"] = np.arange(n)
        df["index_stay_id"] = np.arange(n)
        df["readmission_72h"] = np.repeat(np.arange(n // 2) % 3 == 0, 2).astype(int)
        df["death_within_72h_after_icu_flag_label"] = 0
        df["label_definition"] = "synthetic_only"
        for flag in (
            "observation_issue_flag",
            "possible_planned_readmission_flag",
            "possible_transfer_continuation_flag",
        ):
            df[flag] = 0

        with tempfile.TemporaryDirectory(prefix="sepsis-synthetic-") as temp:
            root = Path(temp)
            df.to_csv(root / "synthetic.csv", index=False)
            pd.DataFrame({"synthetic": np.arange(n)}).to_csv(root / "cohort.csv", index=False)
            with (
                patch.multiple(
                    modeling,
                    MODELING_TABLE=root / "synthetic.csv",
                    COHORT_BASE=root / "cohort.csv",
                    TABLES_DIR=root / "tables",
                    FIG_DIR=root / "figures",
                    REPORTS_DIR=root / "reports",
                ),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                summary = modeling.main()

            self.assertEqual(summary["primary_model"], "Calibrated LR")
            self.assertEqual(summary["n_features_final"], 115)
            self.assertEqual(summary["label_definitions"], ["synthetic_only"])
            results = pd.read_csv(root / "tables/exp1_1_model_results.csv")
            self.assertEqual(len(results), 4)
            self.assertTrue(results[["auroc_mean", "auprc_mean", "brier_oof"]].notna().all().all())
            folds = pd.read_csv(root / "tables/exp1_1_fold_metrics.csv")
            self.assertEqual(len(folds), 20)
            self.assertTrue((folds.groupby("model_name")["validation_n"].sum() == n).all())
            sweep = pd.read_csv(root / "tables/exp1_1_threshold_sweep.csv")
            self.assertTrue((sweep[["tp", "fp", "fn", "tn"]].sum(axis=1) == n).all())
            deciles = pd.read_csv(root / "tables/exp1_1_risk_decile_table.csv")
            self.assertEqual(int(deciles["n"].sum()), n)
            self.assertEqual(len(list((root / "figures").glob("*.png"))), 10)
            for table in (root / "tables").glob("*.csv"):
                columns = set(pd.read_csv(table, nrows=0).columns)
                self.assertTrue(
                    columns.isdisjoint({"subject_id", "hadm_id", "index_stay_id", "oof_prob"})
                )

    def test_unknown_outcomes_are_not_filled_with_zero(self) -> None:
        df = pd.DataFrame(
            {
                "subject_id": [1],
                "hadm_id": [1],
                "index_stay_id": [1],
                "readmission_72h": [np.nan],
                "death_within_72h_after_icu_flag_label": [0],
            }
        )
        with patch.object(modeling.pd, "read_csv", return_value=df):
            with self.assertRaisesRegex(ValueError, "complete binary"):
                modeling.load_data()


if __name__ == "__main__":
    unittest.main()
