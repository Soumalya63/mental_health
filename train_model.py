"""Train and export the Student Mental Health Impact model and dashboard artifacts.

Preserves the exact preprocessing and modeling logic from mentl_helth.ipynb:
- Drop duplicate rows (2 duplicates -> 4,998 rows)
- Clip Physical_Activity_Hours lower bound to 0
- Group Country into top 10 countries (else 'Other')
- 70/30 train_test_split with random_state=42
- ColumnTransformer:
    * Study_Hours -> log1p + StandardScaler
    * Other numeric -> StandardScaler
    * Stress_Level -> OrdinalEncoder(['Low', 'Medium', 'High', 'Very High'])
    * Nominal cols -> OneHotEncoder(handle_unknown='ignore')
- Compare Linear Regression, Random Forest (default), and Random Forest (tuned)
- Save the best model (default Random Forest pipeline) to Mental_Health_Model.pkl
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
)

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
LOCAL_CSV = DATA_DIR / "Student Social Media And Mental Health Impact.csv"
DOWNLOADS_CSV = Path(
    r"C:\Users\KIIT\Downloads\Student Social Media And Mental Health Impact.csv"
)
MODEL_PATH = PROJECT_DIR / "Mental_Health_Model.pkl"
ARTIFACTS_PATH = PROJECT_DIR / "model_artifacts.json"

SKEWED_COL = ["Study_Hours"]
OTHER_NUMERIC_COLS = [
    "Age",
    "Avg_Daily_Usage_Hours",
    "Daily_Unlocks",
    "Physical_Activity_Hours",
    "Sleep_Hours_Per_Night",
]
ORDINAL_COL = ["Stress_Level"]
NOMINAL_COL = [
    "Gender",
    "Academic_Level",
    "Most_Used_Platform",
    "Purpose_Of_Use",
    "Grouped_country",
]
FEATURE_COLS = SKEWED_COL + OTHER_NUMERIC_COLS + ORDINAL_COL + NOMINAL_COL
STRESS_ORDER = ["Low", "Medium", "High", "Very High"]


def ensure_dataset() -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if LOCAL_CSV.exists():
        return LOCAL_CSV
    if DOWNLOADS_CSV.exists():
        shutil.copy2(DOWNLOADS_CSV, LOCAL_CSV)
        return LOCAL_CSV
    raise FileNotFoundError(
        f"Dataset not found at {LOCAL_CSV} or {DOWNLOADS_CSV}."
    )


def load_and_clean_data(csv_path: Path) -> tuple[pd.DataFrame, list[str], dict]:
    raw_df = pd.read_csv(csv_path)
    raw_rows = int(len(raw_df))
    duplicates_removed = int(raw_df.duplicated().sum())
    neg_activity_fixed = int((raw_df["Physical_Activity_Hours"] < 0).sum())

    df = raw_df.drop_duplicates().copy()
    df["Physical_Activity_Hours"] = df["Physical_Activity_Hours"].clip(lower=0)

    top_countries = df["Country"].value_counts().index[:10].tolist()
    df["Grouped_country"] = df["Country"].apply(
        lambda c: c if c in top_countries else "Other"
    )

    quality_info = {
        "raw_rows": raw_rows,
        "clean_rows": int(len(df)),
        "duplicates_removed": duplicates_removed,
        "negative_activity_clipped": neg_activity_fixed,
        "missing_values": int(raw_df.isnull().sum().sum()),
        "total_unique_countries": int(raw_df["Country"].nunique()),
        "top_countries": top_countries,
    }
    return df, top_countries, quality_info


def build_preprocessor() -> ColumnTransformer:
    skew_pipeline = Pipeline(
        steps=[
            ("log_transform", FunctionTransformer(np.log1p)),
            ("scale", StandardScaler()),
        ]
    )
    plain_numeric_pipeline = Pipeline(steps=[("scale", StandardScaler())])
    ordinal_pipeline = Pipeline(
        steps=[("encode", OrdinalEncoder(categories=[STRESS_ORDER]))]
    )
    nominal_pipeline = Pipeline(
        steps=[("encode", OneHotEncoder(handle_unknown="ignore"))]
    )
    return ColumnTransformer(
        transformers=[
            ("Skewed_Pipeline", skew_pipeline, SKEWED_COL),
            ("Plain_Numeric", plain_numeric_pipeline, OTHER_NUMERIC_COLS),
            ("Ordinal", ordinal_pipeline, ORDINAL_COL),
            ("Normal", nominal_pipeline, NOMINAL_COL),
        ]
    )


def extract_feature_importances(rf_pipeline: Pipeline) -> tuple[list[dict], list[dict]]:
    preprocessor: ColumnTransformer = rf_pipeline.named_steps["preprocessor"]
    rf_model: RandomForestRegressor = rf_pipeline.named_steps["random forest"]
    importances = rf_model.feature_importances_

    nominal_encoder: OneHotEncoder = preprocessor.named_transformers_[
        "Normal"
    ].named_steps["encode"]
    nominal_names = nominal_encoder.get_feature_names_out(NOMINAL_COL).tolist()

    raw_names = SKEWED_COL + OTHER_NUMERIC_COLS + ORDINAL_COL + nominal_names
    raw_items = [
        {"feature": name, "importance": float(imp)}
        for name, imp in zip(raw_names, importances)
    ]
    raw_items.sort(key=lambda x: x["importance"], reverse=True)

    grouped: dict[str, float] = {}
    for name, imp in zip(raw_names, importances):
        group = name
        for col in NOMINAL_COL:
            prefix = f"{col}_"
            if name.startswith(prefix):
                group = col
                break
        grouped[group] = grouped.get(group, 0.0) + float(imp)

    grouped_items = [
        {"feature": k, "importance": v} for k, v in grouped.items()
    ]
    grouped_items.sort(key=lambda x: x["importance"], reverse=True)
    return grouped_items, raw_items[:20]


def main() -> None:
    csv_path = ensure_dataset()
    print(f"Using dataset: {csv_path}")

    df, top_countries, quality_info = load_and_clean_data(csv_path)
    X = df[FEATURE_COLS]
    y = df["Mental_Health_Score"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, random_state=42
    )

    preprocessor = build_preprocessor()

    # 1. Linear Regression
    lr_pipeline = Pipeline(
        steps=[("preprocessor", preprocessor), ("regressor", LinearRegression())]
    )
    lr_pipeline.fit(X_train, y_train)
    lr_preds = lr_pipeline.predict(X_test)
    lr_train_preds = lr_pipeline.predict(X_train)

    # 2. Random Forest (default)
    rf_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("random forest", RandomForestRegressor(random_state=42)),
        ]
    )
    rf_pipeline.fit(X_train, y_train)
    rf_preds = rf_pipeline.predict(X_test)
    rf_train_preds = rf_pipeline.predict(X_train)

    # 3. Random Forest (tuned)
    param_grid = {
        "random forest__n_estimators": [100, 200, 300],
        "random forest__max_depth": [5, 10, 15],
        "random forest__min_samples_split": [2, 5, 10],
        "random forest__min_samples_leaf": [1, 2, 4],
    }
    random_search = RandomizedSearchCV(
        estimator=rf_pipeline,
        param_distributions=param_grid,
        n_iter=15,
        cv=5,
        scoring="r2",
        random_state=42,
        n_jobs=-1,
    )
    random_search.fit(X_train, y_train)
    rf_best_pipeline = random_search.best_estimator_
    rf_tuned_preds = rf_best_pipeline.predict(X_test)
    rf_tuned_train_preds = rf_best_pipeline.predict(X_train)

    metrics = [
        {
            "Model": "Linear Regression",
            "Test_R2": float(r2_score(y_test, lr_preds)),
            "Train_R2": float(r2_score(y_train, lr_train_preds)),
            "MAE": float(mean_absolute_error(y_test, lr_preds)),
            "RMSE": float(np.sqrt(mean_squared_error(y_test, lr_preds))),
        },
        {
            "Model": "Random Forest (default)",
            "Test_R2": float(r2_score(y_test, rf_preds)),
            "Train_R2": float(r2_score(y_train, rf_train_preds)),
            "MAE": float(mean_absolute_error(y_test, rf_preds)),
            "RMSE": float(np.sqrt(mean_squared_error(y_test, rf_preds))),
        },
        {
            "Model": "Random Forest (tuned)",
            "Test_R2": float(r2_score(y_test, rf_tuned_preds)),
            "Train_R2": float(r2_score(y_train, rf_tuned_train_preds)),
            "MAE": float(mean_absolute_error(y_test, rf_tuned_preds)),
            "RMSE": float(np.sqrt(mean_squared_error(y_test, rf_tuned_preds))),
        },
    ]

    # Match notebook Cell 31: save default Random Forest pipeline (highest test R2)
    joblib.dump(rf_pipeline, MODEL_PATH)

    grouped_imp, raw_imp = extract_feature_importances(rf_pipeline)

    # Downsample actual vs predicted for crisp interactive plotting
    rng = np.random.default_rng(42)
    n_test = len(y_test)
    sample_idx = rng.choice(n_test, size=min(450, n_test), replace=False)
    y_test_arr = y_test.to_numpy()
    residuals_arr = y_test_arr - rf_preds

    actual_vs_pred = [
        {
            "actual": round(float(y_test_arr[i]), 2),
            "predicted": round(float(rf_preds[i]), 2),
            "residual": round(float(residuals_arr[i]), 3),
        }
        for i in sample_idx
    ]

    all_residuals = [round(float(r), 3) for r in residuals_arr]

    # Score distribution & medians for UI insights
    score_values = df["Mental_Health_Score"].to_numpy()
    numeric_cols_all = [
        "Age",
        "Avg_Daily_Usage_Hours",
        "Daily_Unlocks",
        "Study_Hours",
        "Physical_Activity_Hours",
        "Sleep_Hours_Per_Night",
        "Mental_Health_Score",
    ]
    numeric_stats = {
        col: {
            "min": float(df[col].min()),
            "p25": float(df[col].quantile(0.25)),
            "median": float(df[col].median()),
            "mean": float(df[col].mean()),
            "p75": float(df[col].quantile(0.75)),
            "max": float(df[col].max()),
        }
        for col in numeric_cols_all
    }

    artifacts = {
        "selected_model": "Random Forest (default)",
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "best_tuned_params": random_search.best_params_,
        "metrics": metrics,
        "quality_info": quality_info,
        "top_countries": top_countries,
        "feature_cols": FEATURE_COLS,
        "stress_order": STRESS_ORDER,
        "grouped_feature_importance": grouped_imp,
        "raw_feature_importance": raw_imp,
        "actual_vs_predicted_sample": actual_vs_pred,
        "test_residuals": all_residuals,
        "numeric_stats": numeric_stats,
        "categories": {
            "Gender": sorted(df["Gender"].unique().tolist()),
            "Academic_Level": ["High School", "Undergraduate", "Graduate"],
            "Most_Used_Platform": df["Most_Used_Platform"]
            .value_counts()
            .index.tolist(),
            "Purpose_Of_Use": df["Purpose_Of_Use"].value_counts().index.tolist(),
            "Grouped_country": top_countries,
        },
        "score_percentiles": {
            str(p): float(np.percentile(score_values, p)) for p in range(0, 101, 5)
        },
    }

    ARTIFACTS_PATH.write_text(json.dumps(artifacts, indent=2), encoding="utf-8")

    print("\nModel Comparison:")
    print(pd.DataFrame(metrics).to_string(index=False))
    print(f"\nSaved model to: {MODEL_PATH}")
    print(f"Saved artifacts to: {ARTIFACTS_PATH}")


if __name__ == "__main__":
    main()
