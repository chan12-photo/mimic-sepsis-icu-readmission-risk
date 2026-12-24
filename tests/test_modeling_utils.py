import unittest

import numpy as np
import pandas as pd

from src.models.run_marker_aware import (
    CONSERVATIVE_BASELINE,
    MARKER_AWARE_ADDITIONS,
    _make_cv_splits,
    _make_inner_calibration_cv,
    _top_k_metrics_from_order,
    build_marker_aware_feature_set,
    calibration_bins,
    compute_scale_pos_weight,
    cross_validate,
    threshold_sweep,
    top_k_metrics,
)


class _ProbabilityStub:
    def __init__(self, cv=None) -> None:
        self.cv = cv

    def fit(self, X, y):
        return self

    def predict_proba(self, X):
        probability = 1.0 / (1.0 + np.exp(-X.iloc[:, 0].to_numpy()))
        return np.column_stack([1.0 - probability, probability])


class ModelingUtilityTests(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(20261010)
        self.groups = pd.Series(np.repeat(np.arange(60), 2), name="subject_id")
        self.y = pd.Series(np.repeat(np.array([0, 1] * 30), 2), name="readmission_or_death_72h")
        self.X = pd.DataFrame(rng.normal(size=(len(self.y), 3)), columns=["a", "b", "c"])

    def test_inner_calibration_folds_keep_subjects_together(self) -> None:
        outer, strategy = _make_cv_splits(self.X, self.y, self.groups)
        self.assertEqual(strategy, "StratifiedGroupKFold(subject_id)")
        train, _ = outer[0]
        inner = _make_inner_calibration_cv(
            self.X.iloc[train], self.y.iloc[train], self.groups.iloc[train], fold=1
        )
        train_groups = self.groups.iloc[train]
        for inner_train, inner_valid in inner:
            self.assertTrue(
                set(train_groups.iloc[inner_train]).isdisjoint(set(train_groups.iloc[inner_valid]))
            )

    def test_calibration_builder_receives_explicit_inner_cv(self) -> None:
        calls = []

        def builder(cv=None):
            calls.append(cv)
            return _ProbabilityStub(cv=cv)

        result = cross_validate(
            self.X,
            self.y,
            builder,
            "stub",
            groups=self.groups,
            calibration=True,
        )
        self.assertEqual(len(calls), 5)
        self.assertTrue(all(isinstance(cv, list) and len(cv) == 3 for cv in calls))
        self.assertEqual(result["cv_strategy"], "StratifiedGroupKFold(subject_id)")

    def test_shared_top_k_order_matches_public_metric(self) -> None:
        score = self.X["a"].to_numpy()
        order = np.argsort(-score)
        for k in (0.05, 0.10, 0.15, 0.20):
            np.testing.assert_allclose(
                top_k_metrics(self.y.to_numpy(), score, k),
                _top_k_metrics_from_order(self.y.to_numpy(), order, k),
                equal_nan=True,
            )

    def test_xgb_weight_uses_training_fold_counts(self) -> None:
        self.assertAlmostEqual(compute_scale_pos_weight(pd.Series([0, 0, 0, 1])), 3.0)
        with self.assertRaisesRegex(ValueError, "both outcome classes"):
            compute_scale_pos_weight(pd.Series([0, 0, 0]))

    def test_marker_aware_feature_set_is_fixed_at_115_columns(self) -> None:
        names = CONSERVATIVE_BASELINE + [
            name for group in MARKER_AWARE_ADDITIONS.values() for name in group
        ]
        frame = pd.DataFrame({name: [0.0] for name in names})
        features, metadata = build_marker_aware_feature_set(frame)
        self.assertEqual(len(features), 115)
        self.assertEqual(int(metadata["included_in_model"].sum()), 115)

    def test_missing_features_do_not_silently_change_the_model(self) -> None:
        with self.assertRaisesRegex(ValueError, "Missing required model features"):
            build_marker_aware_feature_set(pd.DataFrame({"age": [50]}))

    def test_invalid_grouped_splits_fail_before_fitting(self) -> None:
        with self.assertRaisesRegex(ValueError, "subject ID"):
            cross_validate(self.X, self.y, _ProbabilityStub, "stub")
        folds, _ = _make_cv_splits(self.X, self.y, self.groups)
        with self.assertRaisesRegex(ValueError, "exactly one OOF"):
            cross_validate(self.X, self.y, _ProbabilityStub, "stub", self.groups, folds[:-1])
        with self.assertRaisesRegex(ValueError, "subject appears"):
            cross_validate(
                self.X,
                self.y,
                _ProbabilityStub,
                "stub",
                self.groups,
                [(np.arange(0, 120, 2), np.arange(1, 120, 2))],
            )

    def test_threshold_counts_and_ties(self) -> None:
        # Predictions exactly at the cutoff must be included without rounding.
        table = threshold_sweep([0, 1, 1, 0], [0.1, 0.2, 0.2, 0.8], [0, 0.2, 0.9])
        row = table.iloc[1]
        self.assertEqual(tuple(row[["tp", "fp", "fn", "tn"]]), (2, 1, 0, 1))
        self.assertAlmostEqual(row["precision"], 2 / 3)
        self.assertEqual(row["recall"], 1)
        self.assertEqual(row["alert_rate"], 0.75)
        self.assertTrue(np.isnan(table.iloc[2]["precision"]))
        self.assertEqual(table.iloc[2]["n_alert"], 0)

    def test_calibration_bins_keep_ties_and_endpoint_probabilities(self) -> None:
        bins = calibration_bins([0, 1, 0, 1], [0, 0.2, 0.2, 1])
        self.assertEqual(bins["bin"].tolist(), [0, 2, 9])
        self.assertEqual(bins["n"].tolist(), [1, 2, 1])
        self.assertAlmostEqual(float((bins["n"] * bins["absolute_gap"]).sum() / 4), 0.15)

    def test_invalid_labels_and_probabilities_are_rejected(self) -> None:
        for y, p in [
            ([0, 1], [0.1, np.nan]),
            ([0, 1], [0.1, 1.1]),
            ([0, np.nan], [0.1, 0.2]),
            ([0, 1], [0.1]),
            ([], []),
        ]:
            with self.subTest(y=y, p=p), self.assertRaises(ValueError):
                threshold_sweep(y, p)
        with self.assertRaises(ValueError):
            top_k_metrics(np.array([0, 1]), np.array([0.2, 0.8]), 1.1)


if __name__ == "__main__":
    unittest.main()
