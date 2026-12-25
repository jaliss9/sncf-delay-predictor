"""Random Forest model and the per-route average it has to beat."""
from sklearn.ensemble import RandomForestRegressor

from src.data_processing import FEATURES, TARGET


def predict_forest(train, test):
    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(train[FEATURES], train[TARGET])
    return model.predict(test[FEATURES])


def predict_route_average(train, test):
    """Predict each route's past average, or the overall one for a new route."""
    averages = train.groupby("liaison")[TARGET].mean()
    return test["liaison"].map(averages).fillna(train[TARGET].mean()).to_numpy()
