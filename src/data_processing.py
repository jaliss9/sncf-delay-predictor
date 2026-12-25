"""Build the model dataset from the raw SNCF Open Data export."""
import pandas as pd

RAW_PATH = "data/raw/regularite-mensuelle-tgv-aqst.csv"
TARGET = "taux_regularite"
FEATURES = [
    "liaison_encoded",
    "service_encoded",
    "annee",
    "mois",
    "Durée moyenne du trajet",
    "Nombre de circulations prévues",
]


def load_dataset(path=RAW_PATH):
    """Return one row per route and month, with features and punctuality rate.

    Months without any scheduled train have no punctuality rate and are dropped.
    """
    raw = pd.read_csv(path, sep=";", encoding="utf-8-sig")
    date = pd.to_datetime(raw["Date"], format="%Y-%m")
    scheduled = raw["Nombre de circulations prévues"]

    df = pd.DataFrame({
        "liaison": raw["Gare de départ"] + " - " + raw["Gare d'arrivée"],
        "Service": raw["Service"],
        "annee": date.dt.year,
        "mois": date.dt.month,
        "Durée moyenne du trajet": raw["Durée moyenne du trajet"],
        "Nombre de circulations prévues": scheduled,
        TARGET: 1 - raw["Nombre de trains en retard à l'arrivée"] / scheduled,
    })
    # Alphabetical codes, identical to the LabelEncoders used by the app.
    df["liaison_encoded"] = df["liaison"].astype("category").cat.codes
    df["service_encoded"] = df["Service"].astype("category").cat.codes
    return df.dropna().reset_index(drop=True)
