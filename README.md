# MindPulse — Student Social Media & Mental Health Impact Studio

An end-to-end machine learning project and interactive **Streamlit** dashboard built from `mentl_helth.ipynb` that predicts student **Mental Health Score** (scale ~3.6–9.4) based on social media habits, lifestyle balance, demographics, and stress level.

## Project Structure

```text
mentl_helth/
├── .streamlit/config.toml     # Custom teal & slate theme
├── data/                      # Local copy of the cleaned source dataset
├── mentl_helth.ipynb          # Original exploration & training notebook (preserved)
├── train_model.py             # Reproducible training & artifact export script
├── Mental_Health_Model.pkl    # Trained Random Forest scikit-learn pipeline
├── model_artifacts.json       # Metrics, feature importances & evaluation samples
├── server.py                  # Zero-dependency web server (python server.py)
├── web/index.html             # Interactive SPA frontend with live SVG charts
├── app.py                     # Optional Streamlit dashboard
├── charts.py                  # Zero-dependency interactive SVG chart module
├── requirements.txt           # Python dependencies
└── README.md
```

## Model Summary (from `mentl_helth.ipynb` pipeline)

- **Data cleaning:** Dropped 2 duplicate rows (5,000 → 4,998), clipped negative `Physical_Activity_Hours` to `0`, and grouped `Country` into top 10 countries + `Other`.
- **Preprocessing (`ColumnTransformer`):**
  - `Study_Hours` → `log1p` + `StandardScaler`
  - `Age`, `Avg_Daily_Usage_Hours`, `Daily_Unlocks`, `Physical_Activity_Hours`, `Sleep_Hours_Per_Night` → `StandardScaler`
  - `Stress_Level` → `OrdinalEncoder(['Low', 'Medium', 'High', 'Very High'])`
  - `Gender`, `Academic_Level`, `Most_Used_Platform`, `Purpose_Of_Use`, `Grouped_country` → `OneHotEncoder(handle_unknown='ignore')`
- **Selected model:** `Random Forest (default)` — highest test `R²`, lowest `MAE` & `RMSE`.

## How to Run

### Option 1 — Instant Web UI (recommended, no extra packages needed)
```bash
python server.py
```
This opens **MindPulse Studio** at `http://127.0.0.1:8501` using only Python's standard library plus the already-installed `pandas`, `numpy`, `scikit-learn`, and `joblib`.

### Option 2 — Streamlit UI
```bash
# Install Streamlit dependencies (if missing in your environment)
pip install -r requirements.txt

# Launch Streamlit app
python -m streamlit run app.py
```

### Re-train the model (optional)
```bash
python train_model.py
```

## Features

1. **Predict & Simulate** — Live prediction with SVG gauge meter, persona presets, wellness tier badge, percentile ranking, personalized tips, and a **What-If Habit Simulator** powered by the real model.
2. **Explore Data** — Cross-filtered EDA dashboard with interactive Altair charts (score distribution, stress boxplot, screen time & sleep scatter plots, platform comparison, correlation heatmap) and CSV export.
3. **Model Insights** — Linear Regression vs Random Forest comparison, Actual vs Predicted & residual plots, grouped/encoded feature importances, and pipeline breakdown.
4. **Batch Predict** — Upload a CSV of students to generate bulk predictions, tier breakdowns, and download the scored CSV.
