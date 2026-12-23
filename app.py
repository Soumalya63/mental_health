"""MindPulse — Interactive Student Mental Health Impact Studio."""

from __future__ import annotations

import html
import importlib.util
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import charts
MODEL_PATH = PROJECT_DIR / "Mental_Health_Model.pkl"
ARTIFACTS_PATH = PROJECT_DIR / "model_artifacts.json"
LOCAL_CSV = PROJECT_DIR / "data" / "Student Social Media And Mental Health Impact.csv"
DOWNLOADS_CSV = Path(
    r"C:\Users\KIIT\Downloads\Student Social Media And Mental Health Impact.csv"
)

STRESS_ORDER = ["Low", "Medium", "High", "Very High"]
STRESS_COLORS = {
    "Low": "#10B981",
    "Medium": "#0D9488",
    "High": "#F59E0B",
    "Very High": "#EF4444",
}
TIER_META = {
    "Thriving": ("#059669", "#ECFDF5", "#A7F3D0", "Strong emotional balance and healthy digital rhythm."),
    "Balanced": ("#0D9488", "#F0FDFA", "#99F6E4", "Generally steady well-being with room to optimize habits."),
    "Moderate Strain": ("#D97706", "#FFFBEB", "#FDE68A", "Noticeable load from screen time, sleep, or stress."),
    "High Concern": ("#DC2626", "#FEF2F2", "#FECACA", "Elevated risk factors detected. Prioritizing rest and breaks can help."),
}

HAS_PYARROW = importlib.util.find_spec("pyarrow") is not None

st.set_page_config(
    page_title="MindPulse · Student Mental Health Studio",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------------
# Custom Styling
# ---------------------------------------------------------------------------
CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
        max-width: 1320px;
    }

    /* Hero Banner */
    .hero-banner {
        background: linear-gradient(135deg, #0F172A 0%, #115E59 55%, #0D9488 100%);
        border-radius: 20px;
        padding: 1.8rem 2.1rem;
        color: #FFFFFF;
        margin-bottom: 1.3rem;
        box-shadow: 0 12px 30px rgba(15, 23, 42, 0.14);
        position: relative;
        overflow: hidden;
    }
    .hero-banner::after {
        content: "";
        position: absolute;
        top: -40px;
        right: -40px;
        width: 240px;
        height: 240px;
        background: radial-gradient(circle, rgba(94, 234, 212, 0.22) 0%, rgba(94, 234, 212, 0) 70%);
        pointer-events: none;
    }
    .hero-title {
        font-size: 2rem;
        font-weight: 800;
        letter-spacing: -0.025em;
        margin: 0 0 0.35rem 0;
        color: #FFFFFF;
        line-height: 1.15;
    }
    .hero-sub {
        font-size: 1rem;
        color: #CCFBF1;
        margin: 0 0 1rem 0;
        max-width: 780px;
        line-height: 1.45;
    }
    .badge-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.55rem;
    }
    .hero-badge {
        background: rgba(255, 255, 255, 0.14);
        border: 1px solid rgba(255, 255, 255, 0.24);
        color: #F0FDFA;
        padding: 0.3rem 0.78rem;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 600;
        backdrop-filter: blur(4px);
    }

    /* Section & Surface Cards */
    [data-testid="stVerticalBlockBorderWrapper"] {
        background: #FFFFFF;
        border: 1px solid #E2E8F0 !important;
        border-radius: 16px !important;
        padding: 1.05rem 1.2rem !important;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
        margin-bottom: 0.7rem;
    }
    .surface-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 16px;
        padding: 1.25rem 1.35rem;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
        margin-bottom: 1rem;
    }
    .card-eyebrow {
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.07em;
        text-transform: uppercase;
        color: #0D9488;
        margin-bottom: 0.25rem;
    }
    .card-heading {
        font-size: 1.12rem;
        font-weight: 700;
        color: #0F172A;
        margin: 0 0 0.65rem 0;
    }

    /* KPI Strip */
    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
        gap: 0.85rem;
        margin: 0.65rem 0 1.2rem 0;
    }
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 0.95rem 1.1rem;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.03);
    }
    .kpi-label {
        font-size: 0.76rem;
        font-weight: 600;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 0.28rem;
    }
    .kpi-value {
        font-size: 1.55rem;
        font-weight: 800;
        color: #0F172A;
        line-height: 1.1;
    }
    .kpi-sub {
        font-size: 0.8rem;
        color: #64748B;
        margin-top: 0.22rem;
    }

    /* Habit Pills */
    .habit-grid {
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 0.6rem;
        margin-top: 0.8rem;
    }
    .habit-pill {
        border-radius: 12px;
        padding: 0.65rem 0.8rem;
        border: 1px solid #E2E8F0;
        background: #F8FAFC;
    }
    .habit-pill-label {
        font-size: 0.72rem;
        font-weight: 700;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    .habit-pill-val {
        font-size: 1.08rem;
        font-weight: 700;
        color: #0F172A;
        margin-top: 0.1rem;
    }
    .habit-pill-tag {
        font-size: 0.76rem;
        font-weight: 600;
        margin-top: 0.1rem;
    }

    /* Recommendation Cards */
    .tip-card {
        display: flex;
        gap: 0.75rem;
        align-items: flex-start;
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-left: 4px solid #0D9488;
        border-radius: 12px;
        padding: 0.75rem 0.9rem;
        margin-bottom: 0.55rem;
    }
    .tip-icon {
        font-size: 1.18rem;
        line-height: 1.3;
    }
    .tip-title {
        font-size: 0.9rem;
        font-weight: 700;
        color: #0F172A;
        margin-bottom: 0.12rem;
    }
    .tip-body {
        font-size: 0.84rem;
        color: #475569;
        line-height: 1.4;
    }

    /* Best Change Highlight */
    .best-change {
        background: linear-gradient(135deg, #ECFDF5 0%, #F0FDFA 100%);
        border: 1px solid #6EE7B7;
        border-radius: 14px;
        padding: 0.9rem 1.1rem;
        margin-bottom: 0.9rem;
    }
    .best-change-title {
        font-size: 0.78rem;
        font-weight: 700;
        color: #047857;
        text-transform: uppercase;
        letter-spacing: 0.06em;
    }
    .best-change-main {
        font-size: 1.08rem;
        font-weight: 700;
        color: #064E3B;
        margin-top: 0.18rem;
    }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.45rem;
        background: #E2E8F0;
        padding: 0.35rem;
        border-radius: 14px;
        margin-bottom: 1.1rem;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 10px;
        padding: 0.55rem 1.15rem;
        font-weight: 600;
        color: #334155;
        background: transparent;
        border: none;
    }
    .stTabs [aria-selected="true"] {
        background: #FFFFFF !important;
        color: #0F766E !important;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.08);
    }

    /* Styled HTML Table (works without pyarrow too!) */
    .styled-table-wrap {
        width: 100%;
        overflow-x: auto;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        background: #FFFFFF;
    }
    .styled-table {
        width: 100%;
        border-collapse: collapse;
        font-size: 0.84rem;
    }
    .styled-table th {
        background: #F1F5F9;
        color: #334155;
        font-weight: 700;
        text-align: left;
        padding: 0.62rem 0.78rem;
        border-bottom: 1px solid #CBD5E1;
        white-space: nowrap;
    }
    .styled-table td {
        padding: 0.54rem 0.78rem;
        border-bottom: 1px solid #F1F5F9;
        color: #0F172A;
        white-space: nowrap;
    }
    .styled-table tbody tr:hover {
        background: #F0FDFA;
    }
    .styled-table tbody tr:last-child td {
        border-bottom: none;
    }

    /* Compact Streamlit buttons */
    .stButton > button {
        border-radius: 10px;
        font-weight: 600;
        border: 1px solid #CBD5E1;
        transition: all 0.15s ease;
    }
    .stButton > button:hover {
        border-color: #0D9488;
        color: #0F766E;
        background: #F0FDFA;
    }
    .disclaimer {
        font-size: 0.78rem;
        color: #64748B;
        text-align: center;
        margin-top: 1.6rem;
        padding-top: 0.9rem;
        border-top: 1px solid #E2E8F0;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Cached Loaders
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_model():
    if not MODEL_PATH.exists():
        st.error(
            f"Model file `{MODEL_PATH.name}` not found. Run `python train_model.py` first."
        )
        st.stop()
    return joblib.load(MODEL_PATH)


@st.cache_data(show_spinner=False)
def load_artifacts() -> dict:
    if not ARTIFACTS_PATH.exists():
        st.error(
            f"Artifacts file `{ARTIFACTS_PATH.name}` not found. Run `python train_model.py` first."
        )
        st.stop()
    return json.loads(ARTIFACTS_PATH.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_dataset(top_countries: tuple[str, ...]) -> pd.DataFrame:
    csv_path = LOCAL_CSV if LOCAL_CSV.exists() else DOWNLOADS_CSV
    df = pd.read_csv(csv_path)
    df = df.drop_duplicates().copy()
    df["Physical_Activity_Hours"] = df["Physical_Activity_Hours"].clip(lower=0)
    df["Grouped_country"] = df["Country"].apply(
        lambda c: c if c in top_countries else "Other"
    )
    df["Tier"] = df["Mental_Health_Score"].apply(score_to_tier)
    return df


def score_to_tier(score: float) -> str:
    if score >= 7.5:
        return "Thriving"
    if score >= 6.2:
        return "Balanced"
    if score >= 5.0:
        return "Moderate Strain"
    return "High Concern"


def build_feature_row(data: dict, top_countries: list[str]) -> pd.DataFrame:
    country = data.get("Country", data.get("Grouped_country", "Other"))
    grouped = country if country in top_countries else "Other"
    return pd.DataFrame(
        [
            {
                "Study_Hours": float(data["Study_Hours"]),
                "Age": int(data["Age"]),
                "Avg_Daily_Usage_Hours": float(data["Avg_Daily_Usage_Hours"]),
                "Daily_Unlocks": int(data["Daily_Unlocks"]),
                "Physical_Activity_Hours": max(0.0, float(data["Physical_Activity_Hours"])),
                "Sleep_Hours_Per_Night": float(data["Sleep_Hours_Per_Night"]),
                "Stress_Level": str(data["Stress_Level"]),
                "Gender": str(data["Gender"]),
                "Academic_Level": str(data["Academic_Level"]),
                "Most_Used_Platform": str(data["Most_Used_Platform"]),
                "Purpose_Of_Use": str(data["Purpose_Of_Use"]),
                "Grouped_country": grouped,
            }
        ]
    )


def render_table(df: pd.DataFrame, max_rows: int = 30) -> None:
    view_df = df.head(max_rows).copy()
    if HAS_PYARROW:
        st.dataframe(view_df, use_container_width=True, hide_index=True)
        return

    headers = "".join(f"<th>{html.escape(str(c))}</th>" for c in view_df.columns)
    rows_html = []
    for _, row in view_df.iterrows():
        cells = []
        for val in row.values:
            if isinstance(val, (float, np.floating)):
                text = f"{val:.3f}".rstrip("0").rstrip(".")
            else:
                text = str(val)
            cells.append(f"<td>{html.escape(text)}</td>")
        rows_html.append(f"<tr>{''.join(cells)}</tr>")

    table_html = (
        '<div class="styled-table-wrap">'
        '<table class="styled-table">'
        f"<thead><tr>{headers}</tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody>"
        "</table></div>"
    )
    st.markdown(table_html, unsafe_allow_html=True)
    if len(df) > max_rows:
        st.caption(f"Showing first {max_rows} of {len(df):,} rows. Download CSV to view all rows.")


def build_gauge_svg(score: float, tier_color: str) -> str:
    min_s, max_s = 3.5, 9.5
    pct = max(0.0, min(1.0, (score - min_s) / (max_s - min_s)))
    radius = 82
    cx, cy = 120, 100
    arc_len = np.pi * radius
    dash_offset = arc_len * (1.0 - pct)

    angle = np.pi * (1.0 - pct)
    nx = cx + (radius - 13) * np.cos(angle)
    ny = cy - (radius - 13) * np.sin(angle)

    return f"""
    <svg viewBox="0 0 240 162" style="width:100%;max-width:270px;display:block;margin:0 auto;">
      <defs>
        <linearGradient id="gaugeGrad" x1="0%" y1="0%" x2="100%" y2="0%">
          <stop offset="0%" stop-color="#EF4444" />
          <stop offset="40%" stop-color="#F59E0B" />
          <stop offset="72%" stop-color="#0D9488" />
          <stop offset="100%" stop-color="#10B981" />
        </linearGradient>
      </defs>
      <path d="M {cx - radius} {cy} A {radius} {radius} 0 0 1 {cx + radius} {cy}"
            fill="none" stroke="#E2E8F0" stroke-width="18" stroke-linecap="round" />
      <path d="M {cx - radius} {cy} A {radius} {radius} 0 0 1 {cx + radius} {cy}"
            fill="none" stroke="url(#gaugeGrad)" stroke-width="18" stroke-linecap="round"
            stroke-dasharray="{arc_len:.2f}" stroke-dashoffset="{dash_offset:.2f}" />
      <line x1="{cx}" y1="{cy}" x2="{nx:.1f}" y2="{ny:.1f}"
            stroke="#0F172A" stroke-width="3.2" stroke-linecap="round" />
      <circle cx="{cx}" cy="{cy}" r="6.5" fill="#0F172A" />
      <circle cx="{cx}" cy="{cy}" r="2.6" fill="#FFFFFF" />
      <text x="{cx - radius}" y="{cy + 18}" text-anchor="middle" font-size="10" fill="#94A3B8" font-weight="600">3.5</text>
      <text x="{cx}" y="{cy - radius - 8}" text-anchor="middle" font-size="10" fill="#94A3B8" font-weight="600">6.5</text>
      <text x="{cx + radius}" y="{cy + 18}" text-anchor="middle" font-size="10" fill="#94A3B8" font-weight="600">9.5</text>
      <text x="{cx}" y="138" text-anchor="middle" font-size="33" font-weight="800" fill="{tier_color}">{score:.2f}</text>
      <text x="{cx}" y="155" text-anchor="middle" font-size="10.8" font-weight="600" fill="#64748B">out of 10</text>
    </svg>
    """


def get_recommendations(profile: dict) -> list[tuple[str, str, str]]:
    tips: list[tuple[str, str, str]] = []
    if profile["Sleep_Hours_Per_Night"] < 6.5:
        tips.append(
            (
                "🌙",
                "Protect Your Sleep Window",
                f"You're averaging {profile['Sleep_Hours_Per_Night']:.1f} hrs/night. Aiming for 7.5+ hrs is one of the strongest levers for mood recovery and focus.",
            )
        )
    if profile["Avg_Daily_Usage_Hours"] > 5.0:
        tips.append(
            (
                "📵",
                "Trim Passive Scroll Time",
                f"{profile['Avg_Daily_Usage_Hours']:.1f} hrs/day on social media is above the healthy midpoint. Try app timers or replacing 1 hour with offline downtime.",
            )
        )
    if profile["Daily_Unlocks"] > 175:
        tips.append(
            (
                "🔔",
                "Reduce Phone Checking Loops",
                f"{profile['Daily_Unlocks']} unlocks/day fragments attention. Batching notifications twice a day can noticeably lower cognitive fatigue.",
            )
        )
    if profile["Physical_Activity_Hours"] < 1.0:
        tips.append(
            (
                "🏃",
                "Add Short Movement Blocks",
                f"At {profile['Physical_Activity_Hours']:.1f} hrs/day of activity, even a brisk 30-minute walk can boost endorphins and offset study stress.",
            )
        )
    if profile["Stress_Level"] in ("High", "Very High"):
        tips.append(
            (
                "🧘",
                "Decompress High Stress",
                f"Stress is currently '{profile['Stress_Level']}'. Short breathing breaks, Pomodoro study intervals, or talking with a friend can help reset.",
            )
        )
    if not tips:
        tips.append(
            (
                "✨",
                "Strong Daily Rhythm",
                "Your core habits look balanced! Keep safeguarding consistent sleep, regular movement, and intentional screen boundaries.",
            )
        )
    return tips[:4]


def run_what_if(model, base_profile: dict, top_countries: list[str], base_pred: float) -> pd.DataFrame:
    scenarios = []

    def add_scenario(label: str, updates: dict, category: str) -> None:
        mod = dict(base_profile)
        changed = False
        for k, v in updates.items():
            if mod[k] != v:
                mod[k] = v
                changed = True
        if not changed:
            return
        pred = float(model.predict(build_feature_row(mod, top_countries))[0])
        scenarios.append(
            {
                "Scenario": label,
                "Category": category,
                "Predicted": round(pred, 2),
                "Delta": round(pred - base_pred, 3),
            }
        )

    add_scenario(
        "Sleep +1.0 hr",
        {"Sleep_Hours_Per_Night": min(9.9, round(base_profile["Sleep_Hours_Per_Night"] + 1.0, 1))},
        "Positive",
    )
    add_scenario(
        "Sleep +1.5 hrs",
        {"Sleep_Hours_Per_Night": min(9.9, round(base_profile["Sleep_Hours_Per_Night"] + 1.5, 1))},
        "Positive",
    )
    add_scenario(
        "Screen time -1.5 hrs",
        {"Avg_Daily_Usage_Hours": max(1.0, round(base_profile["Avg_Daily_Usage_Hours"] - 1.5, 1))},
        "Positive",
    )
    add_scenario(
        "Unlocks -40/day",
        {"Daily_Unlocks": max(62, int(base_profile["Daily_Unlocks"] - 40))},
        "Positive",
    )
    add_scenario(
        "Exercise +0.7 hr",
        {"Physical_Activity_Hours": min(4.1, round(base_profile["Physical_Activity_Hours"] + 0.7, 1))},
        "Positive",
    )
    idx = STRESS_ORDER.index(base_profile["Stress_Level"])
    if idx > 0:
        add_scenario("Stress -1 level", {"Stress_Level": STRESS_ORDER[idx - 1]}, "Positive")
    if idx < len(STRESS_ORDER) - 1:
        add_scenario("Stress +1 level", {"Stress_Level": STRESS_ORDER[idx + 1]}, "Risk")
    add_scenario(
        "Screen time +1.5 hrs",
        {"Avg_Daily_Usage_Hours": min(8.8, round(base_profile["Avg_Daily_Usage_Hours"] + 1.5, 1))},
        "Risk",
    )
    add_scenario(
        "Sleep -1.0 hr",
        {"Sleep_Hours_Per_Night": max(3.6, round(base_profile["Sleep_Hours_Per_Night"] - 1.0, 1))},
        "Risk",
    )

    sim_df = pd.DataFrame(scenarios)
    if not sim_df.empty:
        sim_df = sim_df.sort_values("Delta", ascending=False).reset_index(drop=True)
    return sim_df


# ---------------------------------------------------------------------------
# Load Assets & Presets
# ---------------------------------------------------------------------------
model = load_model()
artifacts = load_artifacts()
top_countries = artifacts["top_countries"]
df_full = load_dataset(tuple(top_countries))

metrics_df = pd.DataFrame(artifacts["metrics"])
best_row = metrics_df.loc[metrics_df["Model"] == artifacts["selected_model"]].iloc[0]

PRESETS = {
    "Balanced Scholar": {
        "Age": 21,
        "Gender": "Female",
        "Country": "India",
        "Academic_Level": "Undergraduate",
        "Most_Used_Platform": "LinkedIn",
        "Purpose_Of_Use": "Education",
        "Avg_Daily_Usage_Hours": 2.4,
        "Daily_Unlocks": 88,
        "Study_Hours": 5.5,
        "Physical_Activity_Hours": 2.3,
        "Sleep_Hours_Per_Night": 8.0,
        "Stress_Level": "Low",
    },
    "Heavy Scroller": {
        "Age": 19,
        "Gender": "Male",
        "Country": "USA",
        "Academic_Level": "Undergraduate",
        "Most_Used_Platform": "TikTok",
        "Purpose_Of_Use": "Entertainment",
        "Avg_Daily_Usage_Hours": 7.6,
        "Daily_Unlocks": 240,
        "Study_Hours": 1.0,
        "Physical_Activity_Hours": 0.9,
        "Sleep_Hours_Per_Night": 4.9,
        "Stress_Level": "Very High",
    },
    "Exam Crammer": {
        "Age": 22,
        "Gender": "Female",
        "Country": "UK",
        "Academic_Level": "Graduate",
        "Most_Used_Platform": "Instagram",
        "Purpose_Of_Use": "Networking",
        "Avg_Daily_Usage_Hours": 4.2,
        "Daily_Unlocks": 162,
        "Study_Hours": 6.4,
        "Physical_Activity_Hours": 1.1,
        "Sleep_Hours_Per_Night": 5.4,
        "Stress_Level": "High",
    },
    "Dataset Average": {
        "Age": 21,
        "Gender": "Male",
        "Country": "Other",
        "Academic_Level": "Undergraduate",
        "Most_Used_Platform": "Instagram",
        "Purpose_Of_Use": "Entertainment",
        "Avg_Daily_Usage_Hours": 5.0,
        "Daily_Unlocks": 171,
        "Study_Hours": 2.8,
        "Physical_Activity_Hours": 1.7,
        "Sleep_Hours_Per_Night": 6.6,
        "Stress_Level": "Medium",
    },
}

DEFAULT_INPUT = PRESETS["Dataset Average"]
for key, val in DEFAULT_INPUT.items():
    sk = f"inp_{key}"
    if sk not in st.session_state:
        st.session_state[sk] = val


def apply_preset(name: str) -> None:
    for key, val in PRESETS[name].items():
        st.session_state[f"inp_{key}"] = val


# ---------------------------------------------------------------------------
# Hero Header
# ---------------------------------------------------------------------------
st.markdown(
    f"""
    <div class="hero-banner">
        <div class="hero-title">🧠 MindPulse Studio</div>
        <div class="hero-sub">
            Interactive Student Social Media &amp; Mental Health Impact Explorer — predict well-being scores,
            simulate habit changes live, and explore patterns across {artifacts['quality_info']['clean_rows']:,} students.
        </div>
        <div class="badge-row">
            <span class="hero-badge">📊 {artifacts['quality_info']['clean_rows']:,} Clean Records</span>
            <span class="hero-badge">🌲 {artifacts['selected_model']}</span>
            <span class="hero-badge">🎯 Test R² {best_row['Test_R2']:.3f}</span>
            <span class="hero-badge">📏 MAE ±{best_row['MAE']:.2f}</span>
            <span class="hero-badge">📉 RMSE {best_row['RMSE']:.2f}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Interactive charts powered by charts.py (zero PyArrow/CDN dependency)

# ---------------------------------------------------------------------------
# Main Navigation Tabs
# ---------------------------------------------------------------------------
tab_predict, tab_eda, tab_model, tab_batch = st.tabs(
    [
        "🔮 Predict & Simulate",
        "📊 Explore Data",
        "🤖 Model Insights",
        "📂 Batch Predict",
    ]
)

# ===========================================================================
# TAB 1: PREDICT & SIMULATE
# ===========================================================================
with tab_predict:
    st.markdown(
        '<div class="card-eyebrow">Quick Profiles</div>'
        '<div style="font-size:0.88rem;color:#475569;margin-bottom:0.45rem;">'
        'Try a student preset to see the score, gauge, and What-If impacts update instantly:</div>',
        unsafe_allow_html=True,
    )
    pcols = st.columns(len(PRESETS))
    preset_icons = {
        "Balanced Scholar": "🌿",
        "Heavy Scroller": "📱",
        "Exam Crammer": "📚",
        "Dataset Average": "⚖️",
    }
    for col, pname in zip(pcols, PRESETS.keys()):
        with col:
            st.button(
                f"{preset_icons[pname]} {pname}",
                key=f"preset_{pname}",
                use_container_width=True,
                on_click=apply_preset,
                args=(pname,),
            )

    st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)

    left_col, right_col = st.columns([1.22, 1.0], gap="large")

    with left_col:
        with st.container(border=True):
            st.markdown(
                '<div class="card-eyebrow">Student Profile</div>'
                '<div class="card-heading">Configure Habits &amp; Demographics</div>',
                unsafe_allow_html=True,
            )
            c1, c2, c3 = st.columns(3)
            with c1:
                age = st.slider("Age", 18, 24, key="inp_Age")
            with c2:
                gender = st.selectbox(
                    "Gender", artifacts["categories"]["Gender"], key="inp_Gender"
                )
            with c3:
                country = st.selectbox(
                    "Country",
                    artifacts["categories"]["Grouped_country"],
                    key="inp_Country",
                    help="Top 10 countries kept individually; all others map to 'Other'.",
                )

            c4, c5, c6 = st.columns(3)
            with c4:
                academic_level = st.selectbox(
                    "Academic Level",
                    artifacts["categories"]["Academic_Level"],
                    key="inp_Academic_Level",
                )
            with c5:
                platform = st.selectbox(
                    "Most Used Platform",
                    artifacts["categories"]["Most_Used_Platform"],
                    key="inp_Most_Used_Platform",
                )
            with c6:
                purpose = st.selectbox(
                    "Purpose of Use",
                    artifacts["categories"]["Purpose_Of_Use"],
                    key="inp_Purpose_Of_Use",
                )

            st.markdown("<hr style='margin:0.7rem 0;border-color:#F1F5F9'>", unsafe_allow_html=True)
            st.markdown(
                '<div class="card-eyebrow">Digital Habits</div>',
                unsafe_allow_html=True,
            )
            d1, d2 = st.columns(2)
            with d1:
                daily_usage = st.slider(
                    "Daily Social Media Usage (hrs)",
                    min_value=1.0,
                    max_value=8.8,
                    step=0.1,
                    key="inp_Avg_Daily_Usage_Hours",
                )
            with d2:
                daily_unlocks = st.slider(
                    "Daily Phone Unlocks",
                    min_value=62,
                    max_value=273,
                    step=1,
                    key="inp_Daily_Unlocks",
                )

            st.markdown("<hr style='margin:0.7rem 0;border-color:#F1F5F9'>", unsafe_allow_html=True)
            st.markdown(
                '<div class="card-eyebrow">Daily Balance &amp; Stress</div>',
                unsafe_allow_html=True,
            )
            b1, b2, b3 = st.columns(3)
            with b1:
                study_hours = st.slider(
                    "Study Hours / Day",
                    min_value=0.3,
                    max_value=8.3,
                    step=0.1,
                    key="inp_Study_Hours",
                )
            with b2:
                activity_hours = st.slider(
                    "Physical Activity (hrs)",
                    min_value=0.0,
                    max_value=4.1,
                    step=0.1,
                    key="inp_Physical_Activity_Hours",
                )
            with b3:
                sleep_hours = st.slider(
                    "Sleep Hours / Night",
                    min_value=3.6,
                    max_value=9.9,
                    step=0.1,
                    key="inp_Sleep_Hours_Per_Night",
                )

            stress_level = st.select_slider(
                "Stress Level",
                options=STRESS_ORDER,
                key="inp_Stress_Level",
            )

    current_profile = {
        "Age": age,
        "Gender": gender,
        "Country": country,
        "Academic_Level": academic_level,
        "Most_Used_Platform": platform,
        "Purpose_Of_Use": purpose,
        "Avg_Daily_Usage_Hours": daily_usage,
        "Daily_Unlocks": daily_unlocks,
        "Study_Hours": study_hours,
        "Physical_Activity_Hours": activity_hours,
        "Sleep_Hours_Per_Night": sleep_hours,
        "Stress_Level": stress_level,
    }

    input_df = build_feature_row(current_profile, top_countries)
    pred_score = float(model.predict(input_df)[0])
    tier = score_to_tier(pred_score)
    tier_color, tier_bg, tier_border, tier_desc = TIER_META[tier]

    dataset_mean = float(df_full["Mental_Health_Score"].mean())
    delta_vs_avg = pred_score - dataset_mean
    percentile = float((df_full["Mental_Health_Score"] <= pred_score).mean() * 100.0)

    with right_col:
        delta_sign = "+" if delta_vs_avg >= 0 else ""
        delta_color = "#059669" if delta_vs_avg >= 0 else "#DC2626"
        gauge_svg = build_gauge_svg(pred_score, tier_color)

        sleep_tag = ("Optimal", "#059669") if sleep_hours >= 7.0 else (("Borderline", "#D97706") if sleep_hours >= 6.0 else ("Low", "#DC2626"))
        screen_tag = ("Healthy", "#059669") if daily_usage <= 3.5 else (("Moderate", "#D97706") if daily_usage <= 5.5 else ("High", "#DC2626"))
        act_tag = ("Active", "#059669") if activity_hours >= 1.5 else (("Light", "#D97706") if activity_hours >= 0.8 else ("Low", "#DC2626"))
        unlock_tag = ("Low", "#059669") if daily_unlocks <= 130 else (("Moderate", "#D97706") if daily_unlocks <= 185 else ("Frequent", "#DC2626"))

        st.markdown(
            f"""
            <div class="surface-card" style="text-align:center;">
                <div class="card-eyebrow">Predicted Mental Health Score</div>
                {gauge_svg}
                <div style="display:inline-block;background:{tier_bg};border:1px solid {tier_border};color:{tier_color};
                            padding:0.28rem 0.9rem;border-radius:999px;font-weight:700;font-size:0.9rem;margin-top:0.2rem;">
                    {tier}
                </div>
                <div style="font-size:0.86rem;color:#475569;margin-top:0.45rem;">{tier_desc}</div>
                <div style="display:flex;justify-content:center;gap:1.3rem;margin-top:0.8rem;padding-top:0.75rem;border-top:1px solid #F1F5F9;">
                    <div>
                        <div style="font-size:0.72rem;font-weight:700;color:#64748B;text-transform:uppercase;">vs Avg ({dataset_mean:.2f})</div>
                        <div style="font-size:1.12rem;font-weight:800;color:{delta_color};">{delta_sign}{delta_vs_avg:.2f}</div>
                    </div>
                    <div style="border-left:1px solid #E2E8F0;padding-left:1.3rem;">
                        <div style="font-size:0.72rem;font-weight:700;color:#64748B;text-transform:uppercase;">Percentile</div>
                        <div style="font-size:1.12rem;font-weight:800;color:#0F172A;">Top {max(1, round(100 - percentile))}%</div>
                    </div>
                    <div style="border-left:1px solid #E2E8F0;padding-left:1.3rem;">
                        <div style="font-size:0.72rem;font-weight:700;color:#64748B;text-transform:uppercase;">Expected Error</div>
                        <div style="font-size:1.12rem;font-weight:800;color:#0F172A;">±{best_row['MAE']:.2f}</div>
                    </div>
                </div>
                <div class="habit-grid" style="text-align:left;">
                    <div class="habit-pill">
                        <div class="habit-pill-label">🌙 Sleep</div>
                        <div class="habit-pill-val">{sleep_hours:.1f} hrs</div>
                        <div class="habit-pill-tag" style="color:{sleep_tag[1]};">{sleep_tag[0]}</div>
                    </div>
                    <div class="habit-pill">
                        <div class="habit-pill-label">📱 Screen Time</div>
                        <div class="habit-pill-val">{daily_usage:.1f} hrs</div>
                        <div class="habit-pill-tag" style="color:{screen_tag[1]};">{screen_tag[0]}</div>
                    </div>
                    <div class="habit-pill">
                        <div class="habit-pill-label">🏃 Activity</div>
                        <div class="habit-pill-val">{activity_hours:.1f} hrs</div>
                        <div class="habit-pill-tag" style="color:{act_tag[1]};">{act_tag[0]}</div>
                    </div>
                    <div class="habit-pill">
                        <div class="habit-pill-label">🔔 Unlocks</div>
                        <div class="habit-pill-val">{daily_unlocks}/day</div>
                        <div class="habit-pill-tag" style="color:{unlock_tag[1]};">{unlock_tag[0]}</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Personalized Recommendations
        tips_html = "".join(
            f"""
            <div class="tip-card">
                <div class="tip-icon">{icon}</div>
                <div>
                    <div class="tip-title">{html.escape(title)}</div>
                    <div class="tip-body">{html.escape(body)}</div>
                </div>
            </div>
            """
            for icon, title, body in get_recommendations(current_profile)
        )
        st.markdown(
            '<div class="surface-card">'
            '<div class="card-eyebrow">Tailored Guidance</div>'
            '<div class="card-heading">Actionable Focus Areas</div>'
            f"{tips_html}</div>",
            unsafe_allow_html=True,
        )

    # Full-width What-If Simulator
    with st.container(border=True):
        st.markdown(
            '<div class="card-eyebrow">Live Model Counterfactuals</div>'
            '<div class="card-heading">⚡ What-If Habit Simulator</div>'
            '<div style="font-size:0.88rem;color:#475569;margin-bottom:0.8rem;">'
            'Each bar re-runs the trained Random Forest pipeline on your exact profile with a single habit change.</div>',
            unsafe_allow_html=True,
        )
        sim_df = run_what_if(model, current_profile, top_countries, pred_score)
        if not sim_df.empty:
            positive_sim = sim_df[
                (sim_df["Category"] == "Positive") & (sim_df["Delta"] > 0.005)
            ]
            if not positive_sim.empty:
                best_change = positive_sim.iloc[0]
                st.markdown(
                    f"""
                    <div class="best-change">
                        <div class="best-change-title">Top Recommended Habit Change</div>
                        <div class="best-change-main">
                            {html.escape(best_change['Scenario'])} →
                            {best_change['Predicted']:.2f} / 10
                            (+{best_change['Delta']:.2f} points)
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            charts.diverging_bar_chart(
                sim_df,
                label_col="Scenario",
                value_col="Delta",
                pred_col="Predicted",
                height=290,
            )

# ===========================================================================
# TAB 2: EXPLORE DATA (EDA)
# ===========================================================================
with tab_eda:
    with st.container(border=True):
        st.markdown(
            '<div class="card-eyebrow">Interactive Filters</div>'
            '<div class="card-heading">Slice the Student Dataset</div>',
            unsafe_allow_html=True,
        )
        f1, f2, f3, f4 = st.columns([1.1, 1.1, 1.4, 1.0])
        with f1:
            sel_stress = st.multiselect(
                "Stress Level", STRESS_ORDER, default=STRESS_ORDER
            )
        with f2:
            acad_opts = artifacts["categories"]["Academic_Level"]
            sel_acad = st.multiselect(
                "Academic Level", acad_opts, default=acad_opts
            )
        with f3:
            plat_opts = artifacts["categories"]["Most_Used_Platform"]
            sel_plat = st.multiselect(
                "Platforms", plat_opts, default=plat_opts
            )
        with f4:
            age_range = st.slider("Age Range", 18, 24, (18, 24))

    filtered = df_full[
        df_full["Stress_Level"].isin(sel_stress)
        & df_full["Academic_Level"].isin(sel_acad)
        & df_full["Most_Used_Platform"].isin(sel_plat)
        & df_full["Age"].between(age_range[0], age_range[1])
    ].copy()

    if filtered.empty:
        st.warning("No students match your current filters. Broaden at least one filter above.")
    else:
        st.markdown(
            f"""
            <div class="kpi-grid">
                <div class="kpi-card">
                    <div class="kpi-label">Students</div>
                    <div class="kpi-value">{len(filtered):,}</div>
                    <div class="kpi-sub">{len(filtered) / len(df_full) * 100:.1f}% of dataset</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-label">Avg Mental Health</div>
                    <div class="kpi-value" style="color:#0D9488;">{filtered['Mental_Health_Score'].mean():.2f}</div>
                    <div class="kpi-sub">Median {filtered['Mental_Health_Score'].median():.2f}</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-label">Avg Screen Time</div>
                    <div class="kpi-value">{filtered['Avg_Daily_Usage_Hours'].mean():.2f} h</div>
                    <div class="kpi-sub">Avg {filtered['Daily_Unlocks'].mean():.0f} unlocks/day</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-label">Avg Sleep</div>
                    <div class="kpi-value">{filtered['Sleep_Hours_Per_Night'].mean():.2f} h</div>
                    <div class="kpi-sub">Study {filtered['Study_Hours'].mean():.2f} h/day</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-label">Avg Activity</div>
                    <div class="kpi-value">{filtered['Physical_Activity_Hours'].mean():.2f} h</div>
                    <div class="kpi-sub">Clipped min ≥ 0</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Row 1: Score Distribution & Stress Boxplot
        g1, g2 = st.columns(2, gap="medium")
        with g1:
            with st.container(border=True):
                st.markdown('<div class="card-heading">Mental Health Score Distribution</div>', unsafe_allow_html=True)
                mean_val = float(filtered["Mental_Health_Score"].mean())
                charts.histogram_chart(
                    filtered["Mental_Health_Score"].to_numpy(),
                    bins=22,
                    color="#0D9488",
                    ref_line=mean_val,
                    ref_label="Mean",
                    x_label="Mental Health Score",
                    height=265,
                )

        with g2:
            with st.container(border=True):
                st.markdown('<div class="card-heading">Mental Health Score by Stress Level</div>', unsafe_allow_html=True)
                charts.boxplot_chart(
                    filtered,
                    cat_col="Stress_Level",
                    val_col="Mental_Health_Score",
                    order=STRESS_ORDER,
                    colors=STRESS_COLORS,
                    height=265,
                )

        # Row 2: Screen Time vs Score & Sleep vs Score
        g3, g4 = st.columns(2, gap="medium")
        with g3:
            with st.container(border=True):
                st.markdown('<div class="card-heading">Daily Social Media Usage vs Mental Health</div>', unsafe_allow_html=True)
                charts.scatter_trend_chart(
                    filtered,
                    x_col="Avg_Daily_Usage_Hours",
                    y_col="Mental_Health_Score",
                    color_col="Stress_Level",
                    color_map=STRESS_COLORS,
                    x_label="Daily Usage (hrs)",
                    y_label="Mental Health Score",
                    show_trend=True,
                    height=285,
                )

        with g4:
            with st.container(border=True):
                st.markdown('<div class="card-heading">Sleep Hours vs Mental Health</div>', unsafe_allow_html=True)
                charts.scatter_trend_chart(
                    filtered,
                    x_col="Sleep_Hours_Per_Night",
                    y_col="Mental_Health_Score",
                    color_col="Stress_Level",
                    color_map=STRESS_COLORS,
                    x_label="Sleep Hours / Night",
                    y_label="Mental Health Score",
                    show_trend=True,
                    height=285,
                )

        # Row 3: Platform Comparison & Correlation Heatmap
        g5, g6 = st.columns(2, gap="medium")
        with g5:
            with st.container(border=True):
                st.markdown('<div class="card-heading">Platform Comparison</div>', unsafe_allow_html=True)
                plat_metric = st.radio(
                    "View by",
                    ["Avg Mental Health Score", "Student Count", "Avg Daily Usage (hrs)"],
                    horizontal=True,
                    label_visibility="collapsed",
                )
                plat_agg = (
                    filtered.groupby("Most_Used_Platform", as_index=False)
                    .agg(
                        Students=("Mental_Health_Score", "count"),
                        Avg_Score=("Mental_Health_Score", "mean"),
                        Avg_Usage=("Avg_Daily_Usage_Hours", "mean"),
                    )
                )
                metric_map = {
                    "Avg Mental Health Score": ("Avg_Score", ".2f", "#0D9488"),
                    "Student Count": ("Students", ".0f", "#0284C7"),
                    "Avg Daily Usage (hrs)": ("Avg_Usage", ".2f", "#F59E0B"),
                }
                col_name, fmt, bar_color = metric_map[plat_metric]
                plat_agg = plat_agg.sort_values(col_name, ascending=False).reset_index(drop=True)
                tips = [
                    f"<b>{r.Most_Used_Platform}</b><br/>Students: {int(r.Students):,}<br/>"
                    f"Avg Score: {r.Avg_Score:.2f}<br/>Avg Usage: {r.Avg_Usage:.2f} hrs"
                    for r in plat_agg.itertuples()
                ]
                charts.horizontal_bar_chart(
                    labels=plat_agg["Most_Used_Platform"].tolist(),
                    values=plat_agg[col_name].astype(float).tolist(),
                    tooltips=tips,
                    color=bar_color,
                    value_fmt=fmt,
                    height=300,
                )

        with g6:
            with st.container(border=True):
                st.markdown('<div class="card-heading">Numeric Correlation Heatmap</div>', unsafe_allow_html=True)
                corr_cols = [
                    "Age",
                    "Avg_Daily_Usage_Hours",
                    "Daily_Unlocks",
                    "Study_Hours",
                    "Physical_Activity_Hours",
                    "Sleep_Hours_Per_Night",
                    "Mental_Health_Score",
                ]
                short_labels = [
                    "Age",
                    "Usage",
                    "Unlocks",
                    "Study",
                    "Activity",
                    "Sleep",
                    "Mental Health",
                ]
                corr_mat = filtered[corr_cols].corr()
                charts.heatmap_chart(corr_mat, short_labels, height=325)

        # Data Table & Export
        with st.container(border=True):
            st.markdown('<div class="card-heading">Filtered Student Records</div>', unsafe_allow_html=True)
            csv_bytes = filtered.to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇️ Download Filtered Data (CSV)",
                data=csv_bytes,
                file_name="filtered_student_mental_health.csv",
                mime="text/csv",
            )
            render_table(filtered, max_rows=20)

# ===========================================================================
# TAB 3: MODEL INSIGHTS
# ===========================================================================
with tab_model:
    st.markdown(
        f"""
        <div class="kpi-grid">
            <div class="kpi-card">
                <div class="kpi-label">Selected Model</div>
                <div class="kpi-value" style="font-size:1.15rem;color:#0F766E;">{artifacts['selected_model']}</div>
                <div class="kpi-sub">Matches mentl_helth.ipynb</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Test R²</div>
                <div class="kpi-value" style="color:#0D9488;">{best_row['Test_R2']:.4f}</div>
                <div class="kpi-sub">Train R² {best_row['Train_R2']:.4f}</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Mean Abs Error</div>
                <div class="kpi-value">{best_row['MAE']:.4f}</div>
                <div class="kpi-sub">On 3.6–9.4 score scale</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">RMSE</div>
                <div class="kpi-value">{best_row['RMSE']:.4f}</div>
                <div class="kpi-sub">{artifacts['test_size']:,} test records</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    m1, m2 = st.columns([1.05, 1.0], gap="medium")
    with m1:
        with st.container(border=True):
            st.markdown('<div class="card-heading">Model Benchmark Comparison</div>', unsafe_allow_html=True)
            display_metrics = metrics_df.rename(
                columns={"Test_R2": "Test R²", "Train_R2": "Train R²"}
            )
            render_table(display_metrics, max_rows=10)
            st.caption(
                "Default Random Forest outperforms both Linear Regression and the randomized-search tuned variant on test R², MAE, and RMSE."
            )

    with m2:
        with st.container(border=True):
            st.markdown('<div class="card-heading">Train vs Test R² by Model</div>', unsafe_allow_html=True)
            charts.grouped_bar_chart(
                categories=metrics_df["Model"].tolist(),
                series={
                    "Training R²": (metrics_df["Train_R2"].tolist(), "#94A3B8"),
                    "Testing R²": (metrics_df["Test_R2"].tolist(), "#0D9488"),
                },
                y_min=0.65,
                y_max=1.04,
                height=235,
            )

    # Actual vs Predicted + Residuals
    r1, r2 = st.columns(2, gap="medium")
    avp_df = pd.DataFrame(artifacts["actual_vs_predicted_sample"])
    with r1:
        with st.container(border=True):
            st.markdown('<div class="card-heading">Actual vs Predicted (Test Sample)</div>', unsafe_allow_html=True)
            charts.scatter_trend_chart(
                avp_df,
                x_col="actual",
                y_col="predicted",
                x_label="Actual Score",
                y_label="Predicted Score",
                diag_line=True,
                show_trend=False,
                height=280,
            )

    with r2:
        with st.container(border=True):
            st.markdown('<div class="card-heading">Test Error (Residual) Distribution</div>', unsafe_allow_html=True)
            charts.histogram_chart(
                artifacts["test_residuals"],
                bins=26,
                color="#0284C7",
                ref_line=0.0,
                ref_label="Zero",
                x_label="Actual − Predicted",
                height=280,
            )

    # Feature Importances
    with st.container(border=True):
        st.markdown('<div class="card-heading">What Drives the Predictions? (Feature Importance)</div>', unsafe_allow_html=True)
        imp_mode = st.radio(
            "Importance view",
            ["Grouped by Original Feature", "Top 20 Encoded Features"],
            horizontal=True,
            label_visibility="collapsed",
        )
        imp_source = (
            artifacts["grouped_feature_importance"]
            if imp_mode == "Grouped by Original Feature"
            else artifacts["raw_feature_importance"]
        )
        imp_df = pd.DataFrame(imp_source)
        imp_df["pct"] = imp_df["importance"] * 100.0
        imp_tips = [
            f"<b>{r.feature}</b><br/>Importance: <b>{r.pct:.2f}%</b>"
            for r in imp_df.itertuples()
        ]
        charts.horizontal_bar_chart(
            labels=imp_df["feature"].tolist(),
            values=imp_df["pct"].tolist(),
            tooltips=imp_tips,
            color="#0D9488",
            value_fmt=".2f",
            height=330 if imp_mode == "Grouped by Original Feature" else 440,
        )

    # Data Quality & Pipeline Summary
    q = artifacts["quality_info"]
    st.markdown(
        f"""
        <div class="surface-card">
            <div class="card-eyebrow">Reproducibility Summary</div>
            <div class="card-heading">Preprocessing &amp; Data Quality Steps</div>
            <div class="kpi-grid" style="margin-bottom:0.2rem;">
                <div class="kpi-card">
                    <div class="kpi-label">Raw → Clean Rows</div>
                    <div class="kpi-value" style="font-size:1.28rem;">{q['raw_rows']:,} → {q['clean_rows']:,}</div>
                    <div class="kpi-sub">{q['duplicates_removed']} duplicates dropped</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-label">Missing Values</div>
                    <div class="kpi-value" style="font-size:1.28rem;">{q['missing_values']}</div>
                    <div class="kpi-sub">Zero nulls across 13 cols</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-label">Outlier Cleanup</div>
                    <div class="kpi-value" style="font-size:1.28rem;">{q['negative_activity_clipped']} fixed</div>
                    <div class="kpi-sub">Negative activity clipped to 0</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-label">Country Grouping</div>
                    <div class="kpi-value" style="font-size:1.28rem;">{q['total_unique_countries']} → 10</div>
                    <div class="kpi-sub">Top 9 + 'Other'</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ===========================================================================
# TAB 4: BATCH PREDICT
# ===========================================================================
with tab_batch:
    with st.container(border=True):
        st.markdown(
            '<div class="card-eyebrow">Bulk Scoring</div>'
            '<div class="card-heading">Predict Mental Health Scores from CSV</div>'
            '<div style="font-size:0.9rem;color:#475569;margin-bottom:0.8rem;">'
            'Upload a CSV containing student habit records. Both <code>Country</code> and <code>Grouped_country</code> columns are accepted automatically.</div>',
            unsafe_allow_html=True,
        )

        sample_template = pd.DataFrame(
            [PRESETS["Balanced Scholar"], PRESETS["Heavy Scroller"], PRESETS["Exam Crammer"]]
        )
        st.download_button(
            "⬇️ Download Sample CSV Template",
            data=sample_template.to_csv(index=False).encode("utf-8"),
            file_name="student_mental_health_template.csv",
            mime="text/csv",
        )

        uploaded = st.file_uploader("Upload student CSV", type=["csv"])
        if uploaded is not None:
            try:
                batch_raw = pd.read_csv(uploaded)
                batch_df = batch_raw.copy()
                if "Grouped_country" not in batch_df.columns:
                    if "Country" in batch_df.columns:
                        batch_df["Grouped_country"] = batch_df["Country"].apply(
                            lambda c: c if c in top_countries else "Other"
                        )
                    else:
                        batch_df["Grouped_country"] = "Other"

                required_cols = artifacts["feature_cols"]
                missing = [c for c in required_cols if c not in batch_df.columns]
                if missing:
                    st.error(f"Missing required columns: {', '.join(missing)}")
                else:
                    batch_df["Physical_Activity_Hours"] = (
                        pd.to_numeric(batch_df["Physical_Activity_Hours"], errors="coerce")
                        .fillna(0.0)
                        .clip(lower=0.0)
                    )
                    preds = model.predict(batch_df[required_cols])
                    result_df = batch_raw.copy()
                    result_df["Predicted_Mental_Health_Score"] = np.round(preds, 2)
                    result_df["Wellness_Tier"] = [score_to_tier(p) for p in preds]

                    st.markdown(
                        f"""
                        <div class="kpi-grid">
                            <div class="kpi-card">
                                <div class="kpi-label">Records Scored</div>
                                <div class="kpi-value">{len(result_df):,}</div>
                            </div>
                            <div class="kpi-card">
                                <div class="kpi-label">Avg Predicted</div>
                                <div class="kpi-value" style="color:#0D9488;">{np.mean(preds):.2f}</div>
                            </div>
                            <div class="kpi-card">
                                <div class="kpi-label">Highest Score</div>
                                <div class="kpi-value" style="color:#059669;">{np.max(preds):.2f}</div>
                            </div>
                            <div class="kpi-card">
                                <div class="kpi-label">Lowest Score</div>
                                <div class="kpi-value" style="color:#DC2626;">{np.min(preds):.2f}</div>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    tier_counts = (
                        result_df["Wellness_Tier"]
                        .value_counts()
                        .reindex(list(TIER_META.keys()), fill_value=0)
                    )
                    charts.vertical_bar_chart(
                        labels=tier_counts.index.tolist(),
                        values=[int(v) for v in tier_counts.values],
                        colors=[TIER_META[t][0] for t in tier_counts.index.tolist()],
                        height=215,
                    )

                    st.download_button(
                        "⬇️ Download Scored Predictions (CSV)",
                        data=result_df.to_csv(index=False).encode("utf-8"),
                        file_name="mental_health_predictions.csv",
                        mime="text/csv",
                    )
                    render_table(result_df, max_rows=30)
            except Exception as exc:
                st.error(f"Could not process uploaded CSV: {exc}")

# Footer
st.markdown(
    """
    <div class="disclaimer">
        Educational ML project based on <code>mentl_helth.ipynb</code> and the Student Social Media &amp; Mental Health Impact dataset.
        Predictions are statistical estimates and are not a substitute for professional mental health advice.
    </div>
    """,
    unsafe_allow_html=True,
)
