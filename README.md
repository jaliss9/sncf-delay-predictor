# TGV Punctuality Predictor

Machine learning model predicting on-time performance of French high-speed trains.

**Live app:** https://j-sncf-delay-predictor.streamlit.app/

## Context

TGV (Train à Grande Vitesse) is France's high-speed rail network operated by SNCF. Trains reach 320 km/h connecting major French and European cities. This project predicts monthly punctuality rates for 130+ routes based on historical performance data.

## How it works

A Random Forest model trained on 7 years of SNCF open data (2018-2025) predicts the percentage of trains arriving on time for a given route, month, and service type.

**Model accuracy** (MAE in percentage points, lower is better):

| Evaluation | Random Forest | Per-route average |
|---|---|---|
| Random split | MAE 3.58, R² 0.52 | MAE 4.46, R² 0.28 |
| Train 2018-2023, test 2024-2025 | MAE 4.11, R² 0.14 | MAE 3.67, R² 0.33 |

The random split mixes past and future months, so it overstates how well the model forecasts. On later months it has never seen, the model is currently less accurate than each route's past average. Treat the app's predictions as indicative; beating that average is the next goal.

Reproduce these figures with `python -m src.evaluate`.

## Features

- Punctuality prediction by route, month, year
- Historical trend visualization
- Route performance comparison
- Bilingual interface (EN/FR)

## Tech stack

Python, Pandas, Scikit-learn, Plotly, Streamlit

## Run locally
```bash
git clone https://github.com/jaliss9/sncf-delay-predictor.git
cd sncf-delay-predictor
pip install -r requirements.txt
streamlit run app.py
```

Run the tests with `python -m unittest`.

## Data

Source: [SNCF Open Data](https://data.sncf.com/) - Régularité mensuelle TGV

## Author

Jaliss Ch.

## License MIT