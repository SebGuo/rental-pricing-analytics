import unittest

import pandas as pd
from build import ROOT


class PriceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.review = pd.read_csv(ROOT / "results/review.csv")
        cls.validation = pd.read_csv(ROOT / "results/validation.csv")

    def test_no_overlap(self):
        for (lens, t), rows in self.review.groupby(["lens", "threshold"]):
            self.assertEqual(rows.n.sum(), 4796)
            self.assertEqual(rows["flags"].sum(), {20: 2191, 30: 1372, 50: 572}[t])

    def test_queue(self):
        r = self.review
        self.assertTrue((r.above + r.below == r["flags"]).all())
        self.assertTrue((r["flags"] <= r.n).all())
        for _, xs in r.sort_values("threshold").groupby(["lens", "label"]):
            self.assertTrue(xs["flags"].is_monotonic_decreasing)

    def test_suppression(self):
        r = self.review
        self.assertTrue(r.loc[r.n < 50, "status"].eq("Small sample").all())
        self.assertFalse(r[r.label == "Other neighbourhoods"].status.eq("Review").any())

    def test_holdout(self):
        scores = self.validation.query("model=='XGBoost'").set_index("design")
        self.assertTrue(self.validation.observations.eq(4796).all())
        self.assertTrue(self.validation.folds.eq(5).all())
        self.assertGreater(
            scores.loc["Unseen neighbourhoods", "mean_fold_rmse"],
            scores.loc["Random listings", "mean_fold_rmse"],
        )
        self.assertEqual(pd.read_csv(ROOT / "results/test_summary.csv").rows.iloc[0], 1204)

    def test_export_is_aggregate(self):
        for folder in ["data", "results"]:
            for p in (ROOT / folder).glob("*.csv"):
                self.assertFalse(
                    set(pd.read_csv(p).columns)
                    & {"listing_id", "latitude", "longitude", "amenities"}
                )
        self.assertNotIn("listing_id", (ROOT / "index.html").read_text())
