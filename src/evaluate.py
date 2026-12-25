"""Compare the model with a per-route average, on random and time-based splits.

Run from the repository root: python -m src.evaluate
"""
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

from src.data_processing import TARGET, load_dataset
from src.model import predict_forest, predict_route_average


def split_by_year(df, first_test_year):
    """Train on the years before first_test_year, test on the rest."""
    is_test = df["annee"] >= first_test_year
    return df[~is_test], df[is_test]


def report(name, train, test):
    print(f"\n{name} ({len(train)} train / {len(test)} test)")
    for label, predict in (
        ("Random Forest", predict_forest),
        ("Route average", predict_route_average),
    ):
        predicted = predict(train, test)
        mae = mean_absolute_error(test[TARGET], predicted) * 100
        r2 = r2_score(test[TARGET], predicted)
        print(f"  {label}: MAE {mae:.2f} points, R2 {r2:.2f}")


if __name__ == "__main__":
    data = load_dataset()
    report("Random split", *train_test_split(data, test_size=0.2, random_state=42))
    report("Train 2018-2023, test 2024-2025", *split_by_year(data, 2024))
