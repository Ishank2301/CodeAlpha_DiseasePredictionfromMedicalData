import unittest
import pandas as pd
from train import evaluate, make_split, ROOT


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = pd.read_csv(ROOT / "heart.csv")

    def test_no_overlap(self):
        train, test, _, _ = make_split(self.data)
        self.assertEqual(len(train) + len(test), len(self.data.drop_duplicates()))
        self.assertTrue(train.merge(test).empty)

    def test_counts(self):
        _, result = evaluate(self.data)
        prior = result["test"]
        for row in result["rows"]:
            self.assertEqual(sum(row[k] for k in ("tn", "fp", "fn", "tp")), result["test"])
            positives = row["tp"] + row["fp"]
            self.assertLessEqual(positives, prior)
            prior = positives

    def test_invalid_labels(self):
        with self.assertRaises(ValueError):
            make_split(self.data.assign(target=2))


if __name__ == "__main__":
    unittest.main()
