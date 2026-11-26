import json
from pathlib import Path


sections = [
    (
        "Project introduction",
        "This notebook analyzes a verified historical TomTom traffic-index export. It uses Dubai records only and predicts `TrafficIndexLive`, a congestion-index proxy—not vehicle counts. The source covers about 20 days and does not provide road-level, speed, weather, capacity, or live traffic data.",
        "A short statement confirming the target and the dataset's limits.",
        '''print("Target: TrafficIndexLive (historical city-level congestion index proxy)")
print("Scope: Dubai records from the supplied TomTom/Kaggle export")
print("This notebook does not use or claim live traffic data.")''',
    ),
    (
        "Import libraries",
        "Import data, plotting, machine-learning, and model-persistence libraries. XGBoost is required for the requested three-model comparison; the error explains how to install project dependencies if it is missing.",
        "Library imports complete, or a clear installation message if a dependency is missing.",
        '''from pathlib import Path
import calendar
import json
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor

try:
    from xgboost import XGBRegressor
except ImportError as exc:
    raise ImportError(
        "XGBoost is required for this notebook. From the project folder run: "
        "python -m pip install -r requirements.txt"
    ) from exc

warnings.filterwarnings("ignore", category=FutureWarning)
pd.set_option("display.max_columns", 30)
sns.set_theme(style="whitegrid")

print("Imports loaded successfully.")''',
    ),
    (
        "Load dataset",
        "Find the CSV whether Jupyter was started from the project root, its `notebooks` folder, or the workspace root. Stop with a useful message if the source file is missing.",
        "The resolved source path and the raw table dimensions.",
        '''candidate_paths = [
    Path.cwd() / "data" / "raw" / "tomtom.csv",
    Path.cwd().parent / "data" / "raw" / "tomtom.csv",
    Path.cwd() / "dubai-traffic-prediction" / "data" / "raw" / "tomtom.csv",
]
DATA_PATH = next((path.resolve() for path in candidate_paths if path.is_file()), None)
if DATA_PATH is None:
    tried = "\\\\n".join(str(path) for path in candidate_paths)
    raise FileNotFoundError(
        "Could not find data/raw/tomtom.csv. Checked these locations:\\\\n" + tried
    )

raw_df = pd.read_csv(DATA_PATH)
required_columns = {
    "City", "Datetime", "TrafficIndexLive", "JamsCount",
    "JamsDelay", "JamsLength", "TrafficIndexWeekAgo",
}
missing_columns = required_columns.difference(raw_df.columns)
if missing_columns:
    raise ValueError(f"Dataset is missing required columns: {sorted(missing_columns)}")

print(f"Loaded {len(raw_df):,} rows from {DATA_PATH}")
print(f"Columns: {raw_df.columns.tolist()}")''',
    ),
    (
        "Dataset overview",
        "Review sample rows, types, and descriptive statistics. The original export contains five cities; the modeling subset is narrowed to Dubai after basic quality checks.",
        "The first records, a type summary, and descriptive statistics for available fields.",
        '''display(raw_df.head())
raw_df.info()
display(raw_df.describe(include="all").T)''',
    ),
    (
        "Missing value analysis",
        "Count missing values before cleaning so any exclusions are visible. Do not silently fill missing target or timestamp values.",
        "A per-column missing-value count. The verified Dubai subset is expected to have no missing fields.",
        '''missing_summary = raw_df.isna().sum().sort_values(ascending=False)
display(missing_summary.to_frame("missing_count"))''',
    ),
    (
        "Duplicate analysis",
        "Check full-row duplicates and duplicate city/timestamp observations. Duplicate timestamps could distort time-series evaluation.",
        "Counts for exact duplicates and repeated city/timestamp pairs.",
        '''duplicate_rows = int(raw_df.duplicated().sum())
duplicate_city_timestamps = int(raw_df.duplicated(subset=["City", "Datetime"]).sum())
print(f"Exact duplicate rows: {duplicate_rows}")
print(f"Duplicate city/timestamp pairs: {duplicate_city_timestamps}")''',
    ),
    (
        "Data cleaning",
        "Parse dates and numeric fields explicitly, discard records missing essential modeling values, remove duplicate city/timestamp rows, and then select Dubai. No values are fabricated or imputed.",
        "Clean row counts, Dubai row count, date range, and remaining missing values.",
        '''clean_df = raw_df.copy()
clean_df["Datetime"] = pd.to_datetime(clean_df["Datetime"], errors="coerce")
numeric_columns = [
    "TrafficIndexLive", "JamsCount", "JamsDelay",
    "JamsLength", "TrafficIndexWeekAgo",
]
for column in numeric_columns:
    clean_df[column] = pd.to_numeric(clean_df[column], errors="coerce")

clean_df["City"] = clean_df["City"].astype("string").str.strip()
clean_df = clean_df.dropna(subset=["City", "Datetime", "TrafficIndexLive"])
clean_df = clean_df.drop_duplicates(subset=["City", "Datetime"])
clean_df = clean_df.sort_values(["Datetime", "City"]).reset_index(drop=True)
df = clean_df.loc[clean_df["City"].str.casefold().eq("dubai")].copy()
if df.empty:
    raise ValueError("No Dubai rows remain after data cleaning.")
if df["TrafficIndexLive"].lt(0).any():
    raise ValueError("TrafficIndexLive contains negative values; review the source before modeling.")

print(f"Clean rows across all cities: {len(clean_df):,}")
print(f"Dubai rows: {len(df):,}")
print(f"Dubai date range: {df['Datetime'].min()} to {df['Datetime'].max()}")
display(df.isna().sum().to_frame("missing_after_cleaning"))''',
    ),
    (
        "Exploratory data analysis",
        "Summarize the clean source and the Dubai subset. City comparisons are descriptive only; the prediction model later uses Dubai records alone.",
        "A city-level record count and Dubai traffic-index summary.",
        '''display(clean_df.groupby("City").agg(
    records=("TrafficIndexLive", "size"),
    mean_index=("TrafficIndexLive", "mean"),
    median_index=("TrafficIndexLive", "median"),
).sort_values("records", ascending=False))
display(df[["TrafficIndexLive", "TrafficIndexWeekAgo", "JamsCount", "JamsDelay", "JamsLength"]].describe().T)''',
    ),
    (
        "Traffic distribution analysis",
        "Plot the distribution of Dubai's observed traffic index. The index is not a vehicle count or a directly measured congestion percentage.",
        "A histogram and density curve for `TrafficIndexLive`.",
        '''fig, ax = plt.subplots(figsize=(9, 4))
sns.histplot(df["TrafficIndexLive"], bins=18, kde=True, ax=ax, color="#20a89e")
ax.set(title="Dubai historical traffic-index distribution", xlabel="TrafficIndexLive", ylabel="Observations")
plt.tight_layout()
plt.show()''',
    ),
    (
        "Hourly traffic analysis",
        "Compare mean observed index by hour of day. The source samples are approximately hourly but have irregular gaps.",
        "A bar chart of mean traffic index for the observed hours.",
        '''df["hour"] = df["Datetime"].dt.hour
hourly_traffic = df.groupby("hour", as_index=False)["TrafficIndexLive"].mean()
fig = px.bar(hourly_traffic, x="hour", y="TrafficIndexLive",
             title="Mean Dubai traffic index by hour",
             labels={"hour": "Hour of day", "TrafficIndexLive": "Mean traffic index"})
fig.show()''',
    ),
    (
        "Weekly traffic analysis",
        "Compare observed mean index by weekday, ordered Monday through Sunday. This is a descriptive summary of a short historical window.",
        "A weekday chart with the weekday order shown explicitly.",
        '''weekday_order = list(calendar.day_name)
df["weekday"] = df["Datetime"].dt.day_name()
weekly_traffic = (
    df.groupby("weekday")["TrafficIndexLive"].mean()
    .reindex(weekday_order)
    .dropna()
    .rename_axis("weekday")
    .reset_index()
)
fig = px.bar(weekly_traffic, x="weekday", y="TrafficIndexLive",
             category_orders={"weekday": weekday_order},
             title="Mean Dubai traffic index by weekday",
             labels={"weekday": "Day of week", "TrafficIndexLive": "Mean traffic index"})
fig.show()''',
    ),
    (
        "Monthly traffic analysis",
        "Aggregate the index by calendar month. The export only spans part of December 2022 and part of January 2023, so these are partial-month summaries.",
        "A monthly chart whose x-axis identifies the observed year and month.",
        '''df["month_label"] = df["Datetime"].dt.to_period("M").astype(str)
monthly_traffic = (
    df.groupby("month_label", as_index=False)["TrafficIndexLive"].mean()
    .sort_values("month_label")
)
fig = px.line(monthly_traffic, x="month_label", y="TrafficIndexLive", markers=True,
              title="Mean Dubai traffic index by month (partial months)",
              labels={"month_label": "Month", "TrafficIndexLive": "Mean traffic index"})
fig.show()''',
    ),
    (
        "Peak-hour identification",
        "Find the hour with the highest average observed Dubai index, using the observed sample rather than claiming a permanent citywide rush-hour pattern.",
        "The observed peak hour and its mean index value.",
        '''if hourly_traffic.empty:
    raise ValueError("Cannot identify a peak hour because hourly traffic is empty.")
peak_row = hourly_traffic.loc[hourly_traffic["TrafficIndexLive"].idxmax()]
print(f"Observed peak hour: {int(peak_row['hour']):02d}:00")
print(f"Mean index at observed peak hour: {peak_row['TrafficIndexLive']:.2f}")''',
    ),
    (
        "Traffic visualization",
        "Plot the Dubai index over time and the weekday/hour pattern as a heatmap. These visualizations use recorded historical values only.",
        "An interactive time-series chart and a weekday-by-hour heatmap.",
        '''fig = px.line(df.sort_values("Datetime"), x="Datetime", y="TrafficIndexLive",
              title="Dubai historical traffic-index observations",
              labels={"Datetime": "Timestamp", "TrafficIndexLive": "Traffic index"})
fig.show()

heatmap_data = df.pivot_table(
    index="weekday", columns="hour", values="TrafficIndexLive", aggfunc="mean"
).reindex(weekday_order)
plt.figure(figsize=(12, 4))
sns.heatmap(heatmap_data, cmap="mako", annot=False)
plt.title("Mean traffic index by weekday and hour")
plt.xlabel("Hour of day")
plt.ylabel("Weekday")
plt.tight_layout()
plt.show()''',
    ),
    (
        "Feature engineering",
        "Create cyclical hour, weekday, and month features so neighboring times remain numerically close. Use `TrafficIndexWeekAgo` as the available historical predictor; exclude current jam metrics because they are contemporaneous with the target.",
        "The modeling table preview and the exact predictor and target names.",
        '''model_df = df.copy()
model_df["hour"] = model_df["Datetime"].dt.hour
model_df["day_of_week"] = model_df["Datetime"].dt.dayofweek
model_df["month"] = model_df["Datetime"].dt.month
model_df["hour_sin"] = np.sin(2 * np.pi * model_df["hour"] / 24)
model_df["hour_cos"] = np.cos(2 * np.pi * model_df["hour"] / 24)
model_df["weekday_sin"] = np.sin(2 * np.pi * model_df["day_of_week"] / 7)
model_df["weekday_cos"] = np.cos(2 * np.pi * model_df["day_of_week"] / 7)
model_df["month_sin"] = np.sin(2 * np.pi * (model_df["month"] - 1) / 12)
model_df["month_cos"] = np.cos(2 * np.pi * (model_df["month"] - 1) / 12)

feature_columns = [
    "TrafficIndexWeekAgo", "hour_sin", "hour_cos",
    "weekday_sin", "weekday_cos", "month_sin", "month_cos",
]
target_column = "TrafficIndexLive"
model_df = model_df.dropna(subset=feature_columns + [target_column]).copy()
if len(model_df) < 20:
    raise ValueError(f"Too few valid observations for a chronological model split: {len(model_df)}")
display(model_df[["Datetime", *feature_columns, target_column]].head())
print(f"Predictors: {feature_columns}")
print(f"Target: {target_column}")''',
    ),
    (
        "Encoding categorical variables",
        "Demonstrate one-hot encoding for the categorical city field in the source data. The model uses Dubai-only rows, where `City` is constant and contains no useful variation, so it is intentionally excluded from model predictors.",
        "The encoded source city columns and confirmation that the Dubai model has no varying categorical feature.",
        '''city_encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
encoded_cities = city_encoder.fit_transform(clean_df[["City"]])
encoded_city_names = city_encoder.get_feature_names_out(["City"])
encoded_city_preview = pd.DataFrame(encoded_cities, columns=encoded_city_names).head()
display(encoded_city_preview)
print("Dubai model categorical predictors: none (City is constant after filtering).")''',
    ),
    (
        "Chronological train-test split",
        "Hold out the latest 20% of unique timestamps. Earlier observations are used for training, and later observations for testing, preventing future timestamps from entering the training set.",
        "Train/test sizes, the cutoff timestamp, and the time ranges on each side.",
        '''ordered_timestamps = np.sort(model_df["Datetime"].unique())
if len(ordered_timestamps) < 2:
    raise ValueError("At least two distinct timestamps are required for a chronological split.")
cutoff_position = int(len(ordered_timestamps) * 0.8)
cutoff_position = min(max(cutoff_position, 1), len(ordered_timestamps) - 1)
split_timestamp = pd.Timestamp(ordered_timestamps[cutoff_position])
train_df = model_df.loc[model_df["Datetime"] < split_timestamp].copy()
test_df = model_df.loc[model_df["Datetime"] >= split_timestamp].copy()
if train_df.empty or test_df.empty:
    raise ValueError("Chronological split produced an empty train or test set.")

X_train = train_df[feature_columns]
y_train = train_df[target_column]
X_test = test_df[feature_columns]
y_test = test_df[target_column]
print(f"Cutoff timestamp: {split_timestamp}")
print(f"Train: {len(train_df)} rows, {train_df['Datetime'].min()} to {train_df['Datetime'].max()}")
print(f"Test:  {len(test_df)} rows, {test_df['Datetime'].min()} to {test_df['Datetime'].max()}")''',
    ),
    (
        "Feature scaling",
        "Linear Regression benefits from standardized numeric features. The tree models do not require scaling. This helper keeps preprocessing inside each model pipeline to avoid fitting transforms on test data.",
        "A reusable pipeline factory; it scales features only when requested.",
        '''def make_model_pipeline(estimator, scale_numeric=False):
    numeric_transformer = StandardScaler() if scale_numeric else "passthrough"
    preprocessor = ColumnTransformer(
        transformers=[("numeric", numeric_transformer, feature_columns)],
        remainder="drop",
    )
    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", estimator),
    ])

print("Preprocessing pipeline is ready; scaling is enabled only for Linear Regression.")''',
    ),
    (
        "Train Linear Regression baseline",
        "Fit a standardized Linear Regression baseline using the chronological training set only.",
        "A fitted linear regression pipeline and the number of training rows used.",
        '''models = {}
models["Linear Regression"] = make_model_pipeline(
    LinearRegression(), scale_numeric=True
)
models["Linear Regression"].fit(X_train, y_train)
print(f"Fitted Linear Regression on {len(X_train)} training rows.")''',
    ),
    (
        "Train Random Forest Regressor",
        "Fit a Random Forest model. Scaling is not applied because decision trees are not sensitive to feature scale.",
        "A fitted Random Forest pipeline.",
        '''models["Random Forest"] = make_model_pipeline(
    RandomForestRegressor(
        n_estimators=300,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    ),
    scale_numeric=False,
)
models["Random Forest"].fit(X_train, y_train)
print(f"Fitted Random Forest on {len(X_train)} training rows.")''',
    ),
    (
        "Train XGBoost Regressor",
        "Fit XGBoost with a fixed seed for reproducibility. If the import failed earlier, install the declared requirements and restart the notebook kernel.",
        "A fitted XGBoost pipeline.",
        '''models["XGBoost"] = make_model_pipeline(
    XGBRegressor(
        n_estimators=300,
        max_depth=3,
        learning_rate=0.05,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=-1,
    ),
    scale_numeric=False,
)
models["XGBoost"].fit(X_train, y_train)
print(f"Fitted XGBoost on {len(X_train)} training rows.")''',
    ),
    (
        "Compare model performance",
        "Generate predictions for the same held-out chronological period for each model. The reported comparison is computed from these actual predictions, not supplied in advance.",
        "A table ranking models by test MAE, RMSE, and R-squared.",
        '''predictions = {
    name: model.predict(X_test)
    for name, model in models.items()
}
comparison_rows = []
for name, predicted in predictions.items():
    comparison_rows.append({
        "model": name,
        "MAE": mean_absolute_error(y_test, predicted),
        "RMSE": np.sqrt(mean_squared_error(y_test, predicted)),
        "R2": r2_score(y_test, predicted),
    })
comparison_df = pd.DataFrame(comparison_rows).sort_values("MAE").reset_index(drop=True)
display(comparison_df)''',
    ),
    (
        "MAE, RMSE, and R-squared evaluation",
        "Review the three standard regression metrics for every fitted model. MAE and RMSE are in traffic-index points; R-squared may be negative on a difficult time-ordered holdout.",
        "The metrics table and the best model selected by lowest test MAE.",
        '''if comparison_df.empty or not np.isfinite(comparison_df["MAE"]).any():
    raise ValueError("Model evaluation did not produce valid MAE scores.")
best_model_name = str(comparison_df.loc[comparison_df["MAE"].idxmin(), "model"])
best_model = models[best_model_name]
best_metrics = comparison_df.loc[comparison_df["model"] == best_model_name].iloc[0].to_dict()
print(f"Selected model (lowest test MAE): {best_model_name}")
print(f"Test MAE:  {best_metrics['MAE']:.4f}")
print(f"Test RMSE: {best_metrics['RMSE']:.4f}")
print(f"Test R2:   {best_metrics['R2']:.4f}")''',
    ),
    (
        "Actual vs predicted visualization",
        "Compare actual holdout values with predictions from the model selected by test MAE. This chart reflects only the chronological test period.",
        "An interactive actual-versus-predicted timeline.",
        '''best_predictions = predictions[best_model_name]
actual_vs_predicted = pd.DataFrame({
    "Datetime": test_df["Datetime"].to_numpy(),
    "Actual": y_test.to_numpy(),
    "Predicted": best_predictions,
}).sort_values("Datetime")
fig = px.line(actual_vs_predicted, x="Datetime", y=["Actual", "Predicted"],
              title=f"Actual vs predicted Dubai index — {best_model_name}",
              labels={"value": "Traffic index", "Datetime": "Timestamp", "variable": "Series"})
fig.show()''',
    ),
    (
        "Feature importance analysis",
        "Use permutation importance on the held-out data for a model-agnostic comparison. Importance measures the change in test MAE when a feature is shuffled; it is descriptive, not causal.",
        "A ranked table and chart of test-set permutation importance.",
        '''importance = permutation_importance(
    best_model,
    X_test,
    y_test,
    scoring="neg_mean_absolute_error",
    n_repeats=10,
    random_state=42,
    n_jobs=-1,
)
importance_df = pd.DataFrame({
    "feature": feature_columns,
    "importance_mean": importance.importances_mean,
    "importance_std": importance.importances_std,
}).sort_values("importance_mean", ascending=False)
display(importance_df)
fig = px.bar(importance_df.sort_values("importance_mean"),
             x="importance_mean", y="feature", orientation="h",
             error_x="importance_std",
             title="Permutation importance on chronological test data",
             labels={"importance_mean": "Increase in test MAE when shuffled", "feature": "Feature"})
fig.show()''',
    ),
    (
        "Save best model using Joblib",
        "Persist the selected fitted pipeline together with its feature schema, metrics, and source notes. The saved model predicts the traffic-index proxy and must not be interpreted as a live feed.",
        "A saved `models/traffic_model.pkl` path and bundle keys.",
        '''project_root = DATA_PATH.parents[2]
model_directory = project_root / "models"
model_directory.mkdir(parents=True, exist_ok=True)
model_path = model_directory / "traffic_model.pkl"
model_bundle = {
    "model": best_model,
    "model_name": best_model_name,
    "feature_columns": feature_columns,
    "target_column": target_column,
    "metrics": {key: float(value) if isinstance(value, (np.floating, float)) else value
                for key, value in best_metrics.items()},
    "training_data": "Kaggle TomTom Traffic Report Dataset, version 2; Dubai rows",
    "license": "CC BY-NC 4.0; attribution required; non-commercial use only",
    "trained_through": str(train_df["Datetime"].max()),
    "prediction_scope": "Historical city-level TrafficIndexLive proxy; not live traffic or vehicle volume",
}
joblib.dump(model_bundle, model_path)
print(f"Saved model bundle to: {model_path}")
print(f"Bundle keys: {list(model_bundle)}")''',
    ),
    (
        "Test a new prediction",
        "Make one prediction from an actual held-out feature row to demonstrate the saved model interface. This is an offline example—not a new real-time reading. The date is printed only as context and is not passed as an unsupported feature.",
        "The selected held-out row's timestamp, supported feature values, and predicted index.",
        '''example_features = X_test.iloc[[0]].copy()
example_timestamp = test_df.iloc[0]["Datetime"]
example_prediction = float(model_bundle["model"].predict(example_features)[0])
print(f"Example held-out timestamp: {example_timestamp}")
print("Input features:")
display(example_features)
print(f"Predicted TrafficIndexLive proxy: {example_prediction:.2f}")
print("This is an offline model output, not live traffic information.")''',
    ),
]


def markdown_cell(number, title, explanation, expected):
    text = (
        f"## {number}. {title}\n\n"
        f"{explanation}\n\n"
        f"**Expected output:** {expected}"
    )
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": text.splitlines(keepends=True),
    }


def code_cell(code):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": code.splitlines(keepends=True),
    }


cells = []
for number, (title, explanation, expected, code) in enumerate(sections, start=1):
    cells.append(markdown_cell(number, title, explanation, expected))
    cells.append(code_cell(code))

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3",
            "file_extension": ".py",
            "mimetype": "text/x-python",
            "nbconvert_exporter": "python",
            "pygments_lexer": "ipython3",
            "codemirror_mode": {"name": "ipython", "version": 3},
        },
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

output_path = Path(__file__).with_name("traffic_analysis.ipynb")
output_path.write_text(json.dumps(notebook, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(f"Wrote {len(cells)} cells to {output_path}")
