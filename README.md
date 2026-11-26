# Dubai Traffic Prediction & Smart Analytics

A local Streamlit dashboard and notebook for exploring historical Dubai traffic-index observations. The dashboard supports Arabic (RTL) and English (LTR) and uses a midnight-navy, gold, and turquoise visual theme.

> **Data and prediction notice:** This project currently uses an archived, city-level traffic-index dataset. It does not provide live traffic, road-level measurements, vehicle speed, or traffic volume. The dashboard does not invent model predictions or performance metrics when a trained model is unavailable.

## Features

- Bilingual Arabic/English dashboard with RTL/LTR layout.
- Historical Dubai traffic overview and date filtering.
- Hourly, daily, weekly, monthly, and weekday/hour visualizations.
- City-level comparisons for cities available in the source dataset.
- Prediction and model-performance pages that require a trained model artifact; no dummy outputs are shown.
- A Jupyter notebook for data exploration and model experimentation.

## Project structure

```text
data/
  raw/tomtom.csv
  processed/
notebooks/
  traffic_analysis.ipynb
models/
dashboard/
  app.py
  components.py
  style.css
src/
tests/
requirements.txt
```

## Requirements

Python 3.10 or later is recommended. Dependencies are listed in `requirements.txt`.

## Install and run locally

From the project directory:

```bash
cd ~/Desktop/DXB
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
streamlit run dashboard/app.py
```

Streamlit opens the local dashboard at **http://localhost:8501**. If it does not open a browser automatically, paste that address into your browser.

## Open the notebook

With the virtual environment activated:

```bash
jupyter notebook notebooks/traffic_analysis.ipynb
```

You can also open `notebooks/traffic_analysis.ipynb` in VS Code and select the project's `.venv` Python kernel.

## Dataset source and attribution

The raw CSV is the **TomTom Traffic Report Dataset** shared by **Majed Al Hulayel** on Kaggle:

- Dataset page: <https://www.kaggle.com/datasets/majedalhulayel/tomtom>
- Listed license: **Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)**.
- Attribution: “TomTom Traffic Report Dataset” by Majed Al Hulayel, via Kaggle; dataset version 2. Dataset listing describes hourly traffic-index observations for Dubai, Riyadh, Doha, Kuwait, and Cairo from December 16, 2022 through January 4, 2023.
- License terms: <https://creativecommons.org/licenses/by-nc/4.0/>

The copy in `data/raw/tomtom.csv` contains 2,261 records across five cities, including 452 Dubai records. The license prohibits commercial use. Credit the dataset creator and source and review the license before redistribution or reuse.

The source provides timestamps, city, a live traffic-index field as recorded historically, jam count/delay/length, and a previous-week index. It does **not** contain road names, coordinates, weather, vehicle speeds, or road capacity. “Live” in the source column name does not make this downloaded historical snapshot real-time data.

## Model status and methodology

The included `models/traffic_model.pkl` bundle was trained from the historical Dubai subset using a chronological holdout. The notebook compared Linear Regression, Random Forest, and XGBoost and selected the model with the lowest measured test MAE:

| Model | Test MAE | Test RMSE | Test R² |
|---|---:|---:|---:|
| XGBoost (selected) | 6.684 | 10.457 | 0.526 |
| Random Forest | 7.483 | 11.270 | 0.449 |
| Linear Regression | 7.659 | 11.440 | 0.433 |

These are calculated scores for a small historical holdout, not a guarantee of future performance. The prediction target is `TrafficIndexLive`, treated as a historical congestion-index proxy—not vehicle volume or a congestion percentage. The model was trained through `2022-12-31 13:46:30`. Predictions for later dates are model estimates, not live traffic observations.

The intended modeling target is `TrafficIndexLive`, treated as a historical congestion-index proxy—not vehicle volume or a congestion percentage. Model evaluation should use a chronological holdout to avoid training on future observations.

## Publish as a web app

GitHub stores the project code; it does not run Streamlit apps by itself. To publish a browser-accessible app:

1. Push this project to a GitHub repository.
2. Sign in to <https://share.streamlit.io/> with GitHub.
3. Select the repository and branch.
4. Set the app file to `dashboard/app.py`.
5. Deploy. Streamlit Community Cloud will provide a hosted URL.

Do not commit virtual environments, credentials, or secrets. The repository `.gitignore` excludes local environments and generated model files other than the small `models/traffic_model.pkl` artifact required by the deployed prediction and model-performance pages.

## Limitations

- Historical data covers only about 20 days and is sampled at irregular intervals.
- Records are city-level, not specific Dubai roads or intersections.
- No real-time traffic API is connected.
- Model results may not generalize beyond this short historical window.
- The source license is non-commercial (CC BY-NC 4.0).
