import unittest

import pandas as pd

from src.data_processing import FEATURES, TARGET, load_dataset
from src.evaluate import split_by_year
from src.model import predict_route_average


class DatasetTest(unittest.TestCase):
    def test_matches_the_dataset_shipped_with_the_app(self):
        shipped = pd.read_csv("data/processed/data_ml.csv").dropna().reset_index(drop=True)
        columns = ["liaison", *FEATURES, TARGET]
        pd.testing.assert_frame_equal(
            load_dataset()[columns], shipped[columns], check_dtype=False
        )


class SplitTest(unittest.TestCase):
    def test_never_trains_on_the_future(self):
        df = pd.DataFrame({"annee": [2022, 2025, 2023, 2024]})
        train, test = split_by_year(df, 2024)
        self.assertEqual(train["annee"].tolist(), [2022, 2023])
        self.assertEqual(test["annee"].tolist(), [2025, 2024])


class RouteAverageTest(unittest.TestCase):
    def test_uses_route_average_then_overall_average(self):
        train = pd.DataFrame({"liaison": ["A", "A", "B"], TARGET: [0.8, 1.0, 0.6]})
        test = pd.DataFrame({"liaison": ["A", "B", "new"]})
        predicted = predict_route_average(train, test)
        for got, expected in zip(predicted, [0.9, 0.6, 0.8]):
            self.assertAlmostEqual(got, expected)


if __name__ == "__main__":
    unittest.main()
