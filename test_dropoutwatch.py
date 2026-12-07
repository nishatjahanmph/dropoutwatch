import math
import random
import unittest

import dropoutwatch as dw


def make_rows(n=1500, seed=7):
    rng = random.Random(seed)
    rows = []
    for _ in range(n):
        miles = rng.randint(1, 80)
        ride = rng.choice(["yes", "yes", "no"])
        z = -2.0 + 0.03 * miles + (1.0 if ride == "no" else 0.0)
        y = 1 if rng.random() < 1 / (1 + math.exp(-z)) else 0
        rows.append({"miles": str(miles), "ride": ride if rng.random() > 0.05 else "", "y": str(y)})
    return rows


class TestDropoutwatch(unittest.TestCase):
    def test_solver(self):
        x = dw._solve([[2.0, 1.0], [1.0, 3.0]], [3.0, 5.0])
        self.assertAlmostEqual(x[0], 0.8)
        self.assertAlmostEqual(x[1], 1.4)

    def test_auc_and_brier(self):
        self.assertEqual(dw.auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]), 1.0)
        self.assertEqual(dw.auc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]), 0.5)
        self.assertIsNone(dw.auc([1, 1], [0.2, 0.3]))
        self.assertAlmostEqual(dw.brier([1, 0], [0.8, 0.2]), 0.04)

    def test_recovers_known_effects(self):
        model = dw.fit(make_rows(), "y", l2=0.01)
        coef = dict(zip(model["features"], model["coefficients"]))
        miles = next(v for k, v in coef.items() if k.startswith("miles (per 1 SD"))
        sd = next(s for s in model["spec"] if s["name"] == "miles")["sd"]
        self.assertAlmostEqual(miles / sd, 0.03, delta=0.01)       # true slope per mile
        self.assertAlmostEqual(coef["ride = no (vs yes)"], 1.0, delta=0.35)
        h = model["holdout"]
        self.assertGreater(h["auc"], 0.65)
        self.assertLess(h["brier"], h["brier_base_rate"])
        self.assertAlmostEqual(h["mean_predicted"], h["outcome_rate"], delta=0.06)

    def test_missing_category_is_its_own_level(self):
        model = dw.fit(make_rows(), "y")
        self.assertIn("ride = (missing) (vs yes)", model["features"])

    def test_predict_and_reasons(self):
        model = dw.fit(make_rows(), "y")
        far = {"miles": "78", "ride": "no"}
        near = {"miles": "2", "ride": "yes"}
        self.assertGreater(dw.predict(model, far), dw.predict(model, near))
        why = dw.reasons(model, far)
        self.assertIn("ride = no", why)
        self.assertIn("miles is high (78)", why)
        self.assertEqual(dw.reasons(model, near), [])

    def test_too_few_outcomes(self):
        rows = [{"x": str(i), "y": "0"} for i in range(50)]
        with self.assertRaises(ValueError):
            dw.fit(rows, "y")

    def test_summary_text(self):
        text = dw.summary(dw.fit(make_rows(), "y"))
        self.assertIn("odds ratio", text)
        self.assertIn("Tested on the most recent", text)


if __name__ == "__main__":
    unittest.main()
