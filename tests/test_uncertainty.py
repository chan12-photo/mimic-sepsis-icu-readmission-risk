import unittest

import numpy as np
from sklearn.metrics import roc_auc_score

from src.models.run_marker_aware import bootstrap_intervals


class BootstrapIntervalTests(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(7)
        self.y = (rng.random(600) < 0.2).astype(int)
        self.good = self.y + rng.normal(scale=1.0, size=600)
        self.noise = rng.normal(size=600)
        self.groups = np.arange(600)

    def table(self, groups=None, y=None, n_boot=300, **scores):
        scores = scores or {"good": self.good, "noise": self.noise}
        return bootstrap_intervals(
            self.y if y is None else y,
            scores,
            self.groups if groups is None else groups,
            reference="noise",
            n_boot=n_boot,
            seed=1,
        ).set_index(["model_name", "metric"])

    def test_estimate_is_the_plain_metric_and_lies_in_its_interval(self) -> None:
        row = self.table().loc[("good", "auroc")]
        self.assertAlmostEqual(row["estimate"], roc_auc_score(self.y, self.good))
        self.assertLess(row["lower_95"], row["estimate"])
        self.assertGreater(row["upper_95"], row["estimate"])

    def test_paired_difference_separates_signal_from_noise(self) -> None:
        table = self.table()
        self.assertGreater(table.loc[("good", "auroc"), "difference_lower_95"], 0)
        reference = table.loc[("noise", "auroc")]
        self.assertEqual(reference["difference_lower_95"], 0)
        self.assertEqual(reference["difference_upper_95"], 0)

    def test_repeated_stays_do_not_narrow_the_interval(self) -> None:
        # Copying every row adds no patients, so a row-level bootstrap would be too confident.
        single = self.table().loc[("good", "auroc")]
        four = lambda values: np.tile(values, 4)  # noqa: E731
        copied = self.table(
            groups=four(self.groups),
            y=four(self.y),
            good=four(self.good),
            noise=four(self.noise),
        ).loc[("good", "auroc")]
        self.assertAlmostEqual(copied["lower_95"], single["lower_95"])
        self.assertAlmostEqual(copied["upper_95"], single["upper_95"])
        self.assertEqual(copied["n_patients"], 600)

    def test_invalid_input_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "reference"):
            bootstrap_intervals(self.y, {"good": self.good}, self.groups, reference="noise")
        with self.assertRaisesRegex(ValueError, "same length"):
            self.table(groups=self.groups[:-1])
        with self.assertRaisesRegex(ValueError, "Both outcome"):
            self.table(y=np.zeros(600, dtype=int))


if __name__ == "__main__":
    unittest.main()
