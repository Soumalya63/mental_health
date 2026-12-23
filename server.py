"""MindPulse — Zero-dependency interactive web server for the Mental Health model.

Uses only Python stdlib + pandas/numpy/scikit-learn/joblib (already installed).
Serves the interactive SPA in web/index.html and exposes JSON API endpoints
backed by the real Mental_Health_Model.pkl pipeline.

Run:
    python server.py
Then open http://127.0.0.1:8501
"""

from __future__ import annotations

import csv
import io
import json
import mimetypes
import os
import sys
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import joblib
import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent
WEB_DIR = PROJECT_DIR / "web"
MODEL_PATH = PROJECT_DIR / "Mental_Health_Model.pkl"
ARTIFACTS_PATH = PROJECT_DIR / "model_artifacts.json"
LOCAL_CSV = PROJECT_DIR / "data" / "Student Social Media And Mental Health Impact.csv"
DOWNLOADS_CSV = Path(
    r"C:\Users\KIIT\Downloads\Student Social Media And Mental Health Impact.csv"
)

STRESS_ORDER = ["Low", "Medium", "High", "Very High"]


def score_to_tier(score: float) -> str:
    if score >= 7.5:
        return "Thriving"
    if score >= 6.2:
        return "Balanced"
    if score >= 5.0:
        return "Moderate Strain"
    return "High Concern"


def load_resources() -> tuple[Any, dict[str, Any], pd.DataFrame]:
    if not MODEL_PATH.exists() or not ARTIFACTS_PATH.exists():
        raise FileNotFoundError(
            "Model or artifacts missing. Run `python train_model.py` first."
        )
    model = joblib.load(MODEL_PATH)
    artifacts = json.loads(ARTIFACTS_PATH.read_text(encoding="utf-8"))
    csv_path = LOCAL_CSV if LOCAL_CSV.exists() else DOWNLOADS_CSV
    df = pd.read_csv(csv_path).drop_duplicates().copy()
    df["Physical_Activity_Hours"] = df["Physical_Activity_Hours"].clip(lower=0)
    top_countries = artifacts["top_countries"]
    df["Grouped_country"] = df["Country"].apply(
        lambda c: c if c in top_countries else "Other"
    )
    df["Tier"] = df["Mental_Health_Score"].apply(score_to_tier)
    return model, artifacts, df


MODEL, ARTIFACTS, DF = load_resources()
TOP_COUNTRIES: list[str] = ARTIFACTS["top_countries"]
DATASET_MEAN = float(DF["Mental_Health_Score"].mean())
ALL_SCORES = DF["Mental_Health_Score"].to_numpy()
FEATURE_COLS: list[str] = ARTIFACTS["feature_cols"]


def build_feature_row(payload: dict[str, Any]) -> pd.DataFrame:
    country = str(payload.get("Country", payload.get("Grouped_country", "Other")))
    grouped = country if country in TOP_COUNTRIES else "Other"
    return pd.DataFrame(
        [
            {
                "Study_Hours": float(payload["Study_Hours"]),
                "Age": int(payload["Age"]),
                "Avg_Daily_Usage_Hours": float(payload["Avg_Daily_Usage_Hours"]),
                "Daily_Unlocks": int(payload["Daily_Unlocks"]),
                "Physical_Activity_Hours": max(
                    0.0, float(payload["Physical_Activity_Hours"])
                ),
                "Sleep_Hours_Per_Night": float(payload["Sleep_Hours_Per_Night"]),
                "Stress_Level": str(payload["Stress_Level"]),
                "Gender": str(payload["Gender"]),
                "Academic_Level": str(payload["Academic_Level"]),
                "Most_Used_Platform": str(payload["Most_Used_Platform"]),
                "Purpose_Of_Use": str(payload["Purpose_Of_Use"]),
                "Grouped_country": grouped,
            }
        ]
    )


def get_recommendations(profile: dict[str, Any]) -> list[dict[str, str]]:
    tips: list[dict[str, str]] = []
    sleep = float(profile["Sleep_Hours_Per_Night"])
    usage = float(profile["Avg_Daily_Usage_Hours"])
    unlocks = int(profile["Daily_Unlocks"])
    act = float(profile["Physical_Activity_Hours"])
    stress = str(profile["Stress_Level"])

    if sleep < 6.5:
        tips.append(
            {
                "icon": "🌙",
                "title": "Protect Your Sleep Window",
                "body": f"Averaging {sleep:.1f} hrs/night. Moving toward 7.5+ hrs is one of the strongest levers for mood recovery and focus.",
            }
        )
    if usage > 5.0:
        tips.append(
            {
                "icon": "📵",
                "title": "Trim Passive Scroll Time",
                "body": f"{usage:.1f} hrs/day on social media is elevated. Try app timers or replacing 1 hour with offline rest.",
            }
        )
    if unlocks > 175:
        tips.append(
            {
                "icon": "🔔",
                "title": "Reduce Checking Loops",
                "body": f"{unlocks} unlocks/day fragments attention. Batching notifications twice daily helps lower mental fatigue.",
            }
        )
    if act < 1.0:
        tips.append(
            {
                "icon": "🏃",
                "title": "Add Short Movement Blocks",
                "body": f"At {act:.1f} hrs/day of physical activity, even a 30-minute walk can noticeably improve mood and sleep.",
            }
        )
    if stress in ("High", "Very High"):
        tips.append(
            {
                "icon": "🧘",
                "title": "Decompress High Stress",
                "body": f"Stress is '{stress}'. Short breathing breaks, Pomodoro intervals, or connecting offline can help reset.",
            }
        )
    if not tips:
        tips.append(
            {
                "icon": "✨",
                "title": "Strong Daily Rhythm",
                "body": "Your habits look well balanced! Keep safeguarding consistent sleep, movement, and intentional screen boundaries.",
            }
        )
    return tips[:4]


def compute_what_if(profile: dict[str, Any], base_pred: float) -> list[dict[str, Any]]:
    candidates: list[tuple[str, dict[str, Any]]] = [
        (
            "Sleep +1.0 hr",
            {"Sleep_Hours_Per_Night": min(9.9, round(float(profile["Sleep_Hours_Per_Night"]) + 1.0, 1))},
        ),
        (
            "Sleep +1.5 hrs",
            {"Sleep_Hours_Per_Night": min(9.9, round(float(profile["Sleep_Hours_Per_Night"]) + 1.5, 1))},
        ),
        (
            "Screen time −1.5 hrs",
            {"Avg_Daily_Usage_Hours": max(1.0, round(float(profile["Avg_Daily_Usage_Hours"]) - 1.5, 1))},
        ),
        (
            "Unlocks −40/day",
            {"Daily_Unlocks": max(62, int(profile["Daily_Unlocks"]) - 40)},
        ),
        (
            "Exercise +0.7 hr",
            {"Physical_Activity_Hours": min(4.1, round(float(profile["Physical_Activity_Hours"]) + 0.7, 1))},
        ),
    ]
    idx = STRESS_ORDER.index(str(profile["Stress_Level"]))
    if idx > 0:
        candidates.append(("Stress −1 level", {"Stress_Level": STRESS_ORDER[idx - 1]}))
    if idx < len(STRESS_ORDER) - 1:
        candidates.append(("Stress +1 level", {"Stress_Level": STRESS_ORDER[idx + 1]}))
    candidates.extend(
        [
            (
                "Screen time +1.5 hrs",
                {"Avg_Daily_Usage_Hours": min(8.8, round(float(profile["Avg_Daily_Usage_Hours"]) + 1.5, 1))},
            ),
            (
                "Sleep −1.0 hr",
                {"Sleep_Hours_Per_Night": max(3.6, round(float(profile["Sleep_Hours_Per_Night"]) - 1.0, 1))},
            ),
        ]
    )

    rows = []
    batch = []
    labels = []
    for label, updates in candidates:
        mod = dict(profile)
        changed = False
        for k, v in updates.items():
            if mod[k] != v:
                mod[k] = v
                changed = True
        if not changed:
            continue
        batch.append(build_feature_row(mod))
        labels.append(label)

    if not batch:
        return []

    batch_df = pd.concat(batch, ignore_index=True)
    preds = MODEL.predict(batch_df)
    for label, p in zip(labels, preds):
        pf = float(p)
        rows.append(
            {
                "scenario": label,
                "predicted": round(pf, 2),
                "delta": round(pf - base_pred, 3),
            }
        )
    rows.sort(key=lambda r: r["delta"], reverse=True)
    return rows


def compute_eda(params: dict[str, list[str]]) -> dict[str, Any]:
    sub = DF
    stress_vals = [v for v in params.get("stress", []) if v]
    if stress_vals:
        sub = sub[sub["Stress_Level"].isin(stress_vals)]
    acad_vals = [v for v in params.get("academic", []) if v]
    if acad_vals:
        sub = sub[sub["Academic_Level"].isin(acad_vals)]
    plat = params.get("platform", [""])[0]
    if plat and plat != "All":
        sub = sub[sub["Most_Used_Platform"] == plat]
    age_min = int(params.get("age_min", ["18"])[0])
    age_max = int(params.get("age_max", ["24"])[0])
    sub = sub[sub["Age"].between(age_min, age_max)]

    if sub.empty:
        return {"count": 0}

    # Histogram
    counts, edges = np.histogram(sub["Mental_Health_Score"].to_numpy(), bins=20)
    histogram = [
        {"low": round(float(edges[i]), 2), "high": round(float(edges[i + 1]), 2), "count": int(counts[i])}
        for i in range(len(counts))
    ]

    # Boxplot by stress
    boxplots = []
    for st_lvl in STRESS_ORDER:
        s = sub.loc[sub["Stress_Level"] == st_lvl, "Mental_Health_Score"]
        if s.empty:
            continue
        boxplots.append(
            {
                "label": st_lvl,
                "n": int(len(s)),
                "min": round(float(s.min()), 2),
                "q1": round(float(s.quantile(0.25)), 2),
                "median": round(float(s.median()), 2),
                "q3": round(float(s.quantile(0.75)), 2),
                "max": round(float(s.max()), 2),
            }
        )

    # Sample scatter points for smooth SVG rendering
    sample = sub.sample(min(360, len(sub)), random_state=42)
    usage_scatter = [
        {
            "x": round(float(r.Avg_Daily_Usage_Hours), 2),
            "y": round(float(r.Mental_Health_Score), 2),
            "stress": r.Stress_Level,
            "platform": r.Most_Used_Platform,
        }
        for r in sample.itertuples()
    ]
    sleep_scatter = [
        {
            "x": round(float(r.Sleep_Hours_Per_Night), 2),
            "y": round(float(r.Mental_Health_Score), 2),
            "stress": r.Stress_Level,
            "academic": r.Academic_Level,
        }
        for r in sample.itertuples()
    ]

    # Linear trends
    def trend(x_col: str) -> dict[str, float]:
        xs = sub[x_col].to_numpy(dtype=float)
        ys = sub["Mental_Health_Score"].to_numpy(dtype=float)
        if len(xs) < 2 or np.isclose(np.std(xs), 0):
            return {"slope": 0.0, "intercept": float(np.mean(ys)), "min_x": float(xs.min()), "max_x": float(xs.max())}
        slope, intercept = np.polyfit(xs, ys, 1)
        return {
            "slope": float(slope),
            "intercept": float(intercept),
            "min_x": float(xs.min()),
            "max_x": float(xs.max()),
        }

    # Platform aggregates
    plat_agg = (
        sub.groupby("Most_Used_Platform", as_index=False)
        .agg(
            students=("Mental_Health_Score", "count"),
            avg_score=("Mental_Health_Score", "mean"),
            avg_usage=("Avg_Daily_Usage_Hours", "mean"),
        )
        .sort_values("avg_score", ascending=False)
    )
    platforms = [
        {
            "platform": r.Most_Used_Platform,
            "students": int(r.students),
            "avg_score": round(float(r.avg_score), 2),
            "avg_usage": round(float(r.avg_usage), 2),
        }
        for r in plat_agg.itertuples()
    ]

    # Correlation matrix
    corr_cols = [
        "Age",
        "Avg_Daily_Usage_Hours",
        "Daily_Unlocks",
        "Study_Hours",
        "Physical_Activity_Hours",
        "Sleep_Hours_Per_Night",
        "Mental_Health_Score",
    ]
    corr_labels = ["Age", "Usage", "Unlocks", "Study", "Activity", "Sleep", "Mental Health"]
    corr_mat = sub[corr_cols].corr().fillna(0.0).to_numpy()
    corr_rows = [[round(float(v), 2) for v in row] for row in corr_mat]

    # Table preview
    preview_cols = [
        "Age", "Gender", "Country", "Academic_Level", "Most_Used_Platform",
        "Avg_Daily_Usage_Hours", "Daily_Unlocks", "Study_Hours",
        "Physical_Activity_Hours", "Sleep_Hours_Per_Night", "Stress_Level", "Mental_Health_Score",
    ]
    preview = sub[preview_cols].head(20).to_dict(orient="records")

    return {
        "count": int(len(sub)),
        "total": int(len(DF)),
        "kpis": {
            "avg_score": round(float(sub["Mental_Health_Score"].mean()), 2),
            "median_score": round(float(sub["Mental_Health_Score"].median()), 2),
            "avg_usage": round(float(sub["Avg_Daily_Usage_Hours"].mean()), 2),
            "avg_unlocks": int(round(float(sub["Daily_Unlocks"].mean()))),
            "avg_sleep": round(float(sub["Sleep_Hours_Per_Night"].mean()), 2),
            "avg_study": round(float(sub["Study_Hours"].mean()), 2),
            "avg_activity": round(float(sub["Physical_Activity_Hours"].mean()), 2),
        },
        "histogram": histogram,
        "boxplots": boxplots,
        "usage_scatter": usage_scatter,
        "usage_trend": trend("Avg_Daily_Usage_Hours"),
        "sleep_scatter": sleep_scatter,
        "sleep_trend": trend("Sleep_Hours_Per_Night"),
        "platforms": platforms,
        "corr_labels": corr_labels,
        "corr_matrix": corr_rows,
        "preview": preview,
    }


def filter_df_csv(params: dict[str, list[str]]) -> str:
    sub = DF
    stress_vals = [v for v in params.get("stress", []) if v]
    if stress_vals:
        sub = sub[sub["Stress_Level"].isin(stress_vals)]
    acad_vals = [v for v in params.get("academic", []) if v]
    if acad_vals:
        sub = sub[sub["Academic_Level"].isin(acad_vals)]
    plat = params.get("platform", [""])[0]
    if plat and plat != "All":
        sub = sub[sub["Most_Used_Platform"] == plat]
    age_min = int(params.get("age_min", ["18"])[0])
    age_max = int(params.get("age_max", ["24"])[0])
    sub = sub[sub["Age"].between(age_min, age_max)]
    return sub.to_csv(index=False)


class MindPulseHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return  # Keep console clean

    def _send_json(self, data: Any, status: int = 200) -> None:
        raw = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _send_csv(self, text: str, filename: str) -> None:
        raw = text.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/csv; charset=utf-8")
        self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        params = parse_qs(parsed.query)

        if path == "/api/meta":
            res_arr = np.asarray(ARTIFACTS["test_residuals"], dtype=float)
            rc, re = np.histogram(res_arr, bins=24)
            res_hist = [
                {"low": round(float(re[i]), 3), "high": round(float(re[i + 1]), 3), "count": int(rc[i])}
                for i in range(len(rc))
            ]
            self._send_json(
                {
                    "selected_model": ARTIFACTS["selected_model"],
                    "metrics": ARTIFACTS["metrics"],
                    "quality_info": ARTIFACTS["quality_info"],
                    "categories": ARTIFACTS["categories"],
                    "stress_order": STRESS_ORDER,
                    "dataset_mean": round(DATASET_MEAN, 3),
                    "grouped_feature_importance": ARTIFACTS["grouped_feature_importance"],
                    "raw_feature_importance": ARTIFACTS["raw_feature_importance"],
                    "actual_vs_predicted_sample": ARTIFACTS["actual_vs_predicted_sample"],
                    "residual_histogram": res_hist,
                    "test_size": ARTIFACTS["test_size"],
                    "train_size": ARTIFACTS["train_size"],
                }
            )
            return

        if path == "/api/eda":
            self._send_json(compute_eda(params))
            return

        if path == "/api/eda/csv":
            self._send_csv(filter_df_csv(params), "filtered_student_mental_health.csv")
            return

        if path == "/api/health":
            self._send_json({"ok": True})
            return

        # Serve static assets
        rel = "index.html" if path in ("/", "") else path.lstrip("/")
        file_path = (WEB_DIR / rel).resolve()
        if not str(file_path).startswith(str(WEB_DIR.resolve())) or not file_path.is_file():
            self.send_error(HTTPStatus.NOT_FOUND, "Not found")
            return

        mime, _ = mimetypes.guess_type(str(file_path))
        content = file_path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", f"{mime or 'application/octet-stream'}; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length) if length > 0 else b"{}"

        try:
            payload = json.loads(body.decode("utf-8"))
        except Exception:
            self._send_json({"error": "Invalid JSON payload"}, status=400)
            return

        if parsed.path == "/api/predict":
            try:
                feat_df = build_feature_row(payload)
                score = float(MODEL.predict(feat_df)[0])
                pct = float((ALL_SCORES <= score).mean() * 100.0)
                what_if = compute_what_if(payload, score)
                self._send_json(
                    {
                        "score": round(score, 2),
                        "tier": score_to_tier(score),
                        "dataset_mean": round(DATASET_MEAN, 2),
                        "delta_vs_avg": round(score - DATASET_MEAN, 2),
                        "top_percent": max(1, int(round(100.0 - pct))),
                        "recommendations": get_recommendations(payload),
                        "what_if": what_if,
                    }
                )
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=400)
            return

        if parsed.path == "/api/batch":
            csv_text = payload.get("csv", "")
            if not csv_text.strip():
                self._send_json({"error": "Empty CSV content"}, status=400)
                return
            try:
                raw_df = pd.read_csv(io.StringIO(csv_text))
                work_df = raw_df.copy()
                if "Grouped_country" not in work_df.columns:
                    if "Country" in work_df.columns:
                        work_df["Grouped_country"] = work_df["Country"].apply(
                            lambda c: c if c in TOP_COUNTRIES else "Other"
                        )
                    else:
                        work_df["Grouped_country"] = "Other"

                missing = [c for c in FEATURE_COLS if c not in work_df.columns]
                if missing:
                    self._send_json(
                        {"error": f"Missing required columns: {', '.join(missing)}"},
                        status=400,
                    )
                    return

                work_df["Physical_Activity_Hours"] = (
                    pd.to_numeric(work_df["Physical_Activity_Hours"], errors="coerce")
                    .fillna(0.0)
                    .clip(lower=0.0)
                )
                preds = MODEL.predict(work_df[FEATURE_COLS])
                out_df = raw_df.copy()
                out_df["Predicted_Mental_Health_Score"] = np.round(preds, 2)
                out_df["Wellness_Tier"] = [score_to_tier(float(p)) for p in preds]

                tiers = ["Thriving", "Balanced", "Moderate Strain", "High Concern"]
                tier_counts = [
                    {"tier": t, "count": int((out_df["Wellness_Tier"] == t).sum())}
                    for t in tiers
                ]
                self._send_json(
                    {
                        "count": int(len(out_df)),
                        "avg_score": round(float(np.mean(preds)), 2),
                        "max_score": round(float(np.max(preds)), 2),
                        "min_score": round(float(np.min(preds)), 2),
                        "tier_counts": tier_counts,
                        "columns": out_df.columns.tolist(),
                        "rows": out_df.head(40).fillna("").to_dict(orient="records"),
                        "csv": out_df.to_csv(index=False),
                    }
                )
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=400)
            return

        self._send_json({"error": "Endpoint not found"}, status=404)


def main() -> None:
    port = int(os.environ.get("PORT", "8501"))
    host = "0.0.0.0" if os.environ.get("PORT") else "127.0.0.1"
    open_browser = "--no-browser" not in sys.argv and not os.environ.get("PORT")
    server = ThreadingHTTPServer((host, port), MindPulseHandler)
    url = f"http://{host}:{port}"
    print(f"MindPulse Studio running at {url}")
    print("Press Ctrl+C to stop.")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
        server.server_close()


if __name__ == "__main__":
    main()
