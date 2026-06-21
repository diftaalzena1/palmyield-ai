"""
PalmYield AI — Agronomic Decision Support System
Model: XGBoost | Features: density, umur, intensitas_hujan

Refactored: production-ready, no orphan HTML, DRY, secure.
"""

import io
import os
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# PAGE CONFIG
st.set_page_config(
    page_title="PalmYield AI",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

# CSS
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

:root {
    --forest:    #0e2010;
    --canopy:    #163a1a;
    --fern:      #1e5228;
    --leaf:      #2d7a3a;
    --sage:      #3d8b4a;
    --mist:      #c5ddc8;
    --foam:      #ecf5ed;
    --canvas:    #f4faf5;
    --gold:      #c9952a;
    --amber:     #d49c2c;
    --ivory:     #fdf9f0;
    --chalk:     #ffffff;
    --ink:       #0d1f0e;
    --ash:       #5a7360;
    --r-sm:      8px;
    --r-md:      14px;
    --r-lg:      22px;
    --shadow-sm: 0 1px 4px rgba(14,32,16,0.07);
    --shadow-md: 0 4px 18px rgba(14,32,16,0.11);
    --shadow-lg: 0 12px 44px rgba(14,32,16,0.16);
    --t:         all 0.24s cubic-bezier(0.25,0.8,0.25,1);
}

html, body, .stApp {
    font-family: 'Inter', sans-serif !important;
    background: var(--canvas) !important;
    color: var(--ink) !important;
}

[data-testid="stDecoration"],
header[data-testid="stHeader"] { display: none !important; }

.block-container {
    padding-top: 0.75rem !important;
    padding-left: 2rem !important;
    padding-right: 2rem !important;
    max-width: 1400px !important;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: linear-gradient(175deg, var(--forest) 0%, #0a1a0b 60%, #0d2010 100%) !important;
    border-right: 1px solid rgba(255,255,255,0.04) !important;
    box-shadow: 3px 0 28px rgba(0,0,0,0.22) !important;
}
[data-testid="stSidebar"] * { color: #b8d4bb !important; }
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    font-family: 'Inter', sans-serif !important;
    color: var(--amber) !important;
}
[data-testid="stSidebar"] .stRadio label {
    font-size: 0.88rem !important;
    font-weight: 500 !important;
    padding: 0.55rem 0.8rem !important;
    border-radius: var(--r-sm) !important;
    transition: var(--t) !important;
    cursor: pointer !important;
    color: #c0d8c2 !important;
}
[data-testid="stSidebar"] .stRadio label:hover {
    background: rgba(255,255,255,0.07) !important;
}
[data-testid="stSidebar"] hr { border-color: rgba(255,255,255,0.08) !important; }

.logo-title {
    font-size: 2rem;
    font-weight: 700;
    color: #fdf9f0 !important;
    display: inline-block;
    text-shadow: 0 2px 12px rgba(255,255,255,0.08);
}
.logo-subtitle {
    font-size: 0.7rem;
    font-weight: 600;
    background: linear-gradient(135deg, var(--gold), var(--amber));
    -webkit-background-clip: text;
    background-clip: text;
    color: transparent !important;
    letter-spacing: 1px;
    text-transform: uppercase;
    margin: 0.2rem 0 0;
    display: inline-block;
}

/* ── Typography ── */
h1, h2, h3 { font-family: 'Inter', sans-serif !important; font-weight: 600 !important; }
h1 { font-size: 2rem !important;   color: var(--forest) !important; }
h2 { font-size: 1.4rem !important; color: var(--canopy) !important; }
h3 { font-size: 1rem !important;   color: var(--fern) !important; }

/* ── Hero band ── */
.hero-band {
    background: linear-gradient(112deg, var(--forest) 0%, #163a1a 48%, var(--fern) 100%);
    border-radius: var(--r-lg);
    padding: 2rem 2.5rem 1.8rem;
    margin-bottom: 1.8rem;
    box-shadow: var(--shadow-lg);
    position: relative;
    overflow: hidden;
}
.hero-band::after {
    content: '';
    position: absolute;
    right: -20px; top: -20px;
    width: 260px; height: 260px;
    background: radial-gradient(circle, rgba(201,149,42,0.12) 0%, transparent 70%);
    pointer-events: none;
}
.hero-pill {
    display: inline-block;
    background: rgba(201,149,42,0.18);
    border: 1px solid rgba(201,149,42,0.4);
    color: var(--amber) !important;
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 1px;
    text-transform: uppercase;
    padding: 0.25rem 0.85rem;
    border-radius: 50px;
    margin-bottom: 0.8rem;
}
.hero-band h1 { color: var(--ivory) !important; font-size: 1.9rem !important; margin: 0 0 0.3rem !important; }
.hero-band p  { color: #8db89a; font-size: 0.85rem; margin: 0; }

/* ── Cards ── */
.card {
    background: var(--chalk);
    border: 1px solid #d8ead9;
    border-radius: var(--r-md);
    padding: 1.2rem 1.5rem;
    box-shadow: var(--shadow-sm);
    transition: box-shadow 0.22s ease;
    margin-bottom: 1.2rem;
}
.card:hover { box-shadow: var(--shadow-md); border-color: #b8d4bb; }
.card-header {
    display: flex;
    align-items: center;
    gap: 0.6rem;
    margin-bottom: 1rem;
    padding-bottom: 0.6rem;
    border-bottom: 1px solid var(--foam);
}
.card-icon {
    width: 32px; height: 32px;
    background: linear-gradient(135deg, var(--fern), var(--sage));
    border-radius: 8px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 0.9rem;
    color: white;
    font-weight: bold;
}
.card-title {
    font-weight: 600;
    font-size: 0.75rem;
    text-transform: uppercase;
    letter-spacing: 0.7px;
    color: var(--fern) !important;
}

/* ── Metrics ── */
[data-testid="stMetric"] {
    background: var(--chalk) !important;
    border: 1px solid #d8ead9 !important;
    border-radius: var(--r-md) !important;
    padding: 0.8rem 1rem !important;
    box-shadow: var(--shadow-sm) !important;
    transition: var(--t) !important;
}
[data-testid="stMetric"]:hover { transform: translateY(-2px) !important; box-shadow: var(--shadow-md) !important; }
[data-testid="stMetricLabel"] {
    font-size: 0.7rem !important;
    font-weight: 600 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.7px !important;
    color: var(--ash) !important;
}
[data-testid="stMetricValue"] {
    font-family: 'Inter', sans-serif !important;
    font-size: 1.5rem !important;
    font-weight: 700 !important;
    color: var(--forest) !important;
}

/* ── Result panel ── */
.result-panel {
    background: linear-gradient(112deg, #0b1c0c 0%, var(--canopy) 50%, var(--fern) 100%);
    border-radius: var(--r-lg);
    padding: 1.5rem 2rem;
    margin: 1.2rem 0;
    box-shadow: var(--shadow-lg);
}
.result-grid {
    display: grid;
    gap: 1.8rem;
    text-align: center;
}
.result-label { font-size: 0.7rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.8px; color: #78a880; margin-bottom: 0.2rem; }
.result-value { font-family: 'Inter', sans-serif; font-size: 2.6rem; font-weight: 700; color: var(--ivory); line-height: 1; }
.result-unit  { font-size: 0.8rem; color: var(--amber); margin-top: 0.2rem; font-weight: 500; }

/* ── Badges ── */
.badge         { display: inline-block; padding: 0.25rem 0.8rem; border-radius: 50px; font-size: 0.7rem; font-weight: 600; letter-spacing: 0.3px; }
.badge-green   { background: #e6f4e8; color: #1b5e2a; border: 1px solid #a8d8ad; }
.badge-amber   { background: #fef6e4; color: #7a5000; border: 1px solid #f0c84a; }
.badge-red     { background: #fdecea; color: #9a2a2a; border: 1px solid #f0a0a0; }

/* ── Buttons ── */
.stButton > button {
    background: linear-gradient(135deg, var(--fern) 0%, var(--forest) 100%) !important;
    color: var(--ivory) !important;
    border-radius: 50px !important;
    padding: 0.6rem 1.4rem !important;
    font-family: 'Inter', sans-serif !important;
    font-weight: 600 !important;
    font-size: 0.85rem !important;
    letter-spacing: 0.3px !important;
    border: none !important;
    box-shadow: 0 2px 8px rgba(14,32,16,0.2) !important;
    transition: var(--t) !important;
    width: 100% !important;
}
.stButton > button:hover {
    background: linear-gradient(135deg, var(--leaf) 0%, var(--canopy) 100%) !important;
    transform: translateY(-2px) !important;
    box-shadow: 0 6px 16px rgba(14,32,16,0.28) !important;
}
[data-testid="stDownloadButton"] > button {
    background: transparent !important;
    border: 2px solid var(--leaf) !important;
    color: var(--fern) !important;
    border-radius: 50px !important;
    width: auto !important;
    box-shadow: none !important;
    font-weight: 600 !important;
}
[data-testid="stDownloadButton"] > button:hover { background: var(--leaf) !important; color: white !important; }

/* ── Inputs ── */
.stNumberInput label, .stSelectbox label, .stTextInput label, .stFileUploader label {
    font-weight: 600 !important;
    font-size: 0.75rem !important;
    text-transform: uppercase !important;
    letter-spacing: 0.5px !important;
    color: var(--fern) !important;
}
.stNumberInput input, .stTextInput input {
    border-radius: var(--r-sm) !important;
    border: 1.5px solid #cde0ce !important;
    background: var(--foam) !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 0.9rem !important;
    padding: 0.5rem !important;
}
.stNumberInput input:focus, .stTextInput input:focus {
    border-color: var(--leaf) !important;
    background: white !important;
    box-shadow: 0 0 0 3px rgba(45,122,58,0.12) !important;
}

/* ── Expander ── */
.streamlit-expanderHeader {
    background: var(--foam) !important;
    border-radius: var(--r-sm) !important;
    border: 1px solid #cde0ce !important;
    font-weight: 600 !important;
    font-size: 0.85rem !important;
    color: var(--fern) !important;
}
.streamlit-expanderContent {
    border: 1px solid #cde0ce !important;
    border-top: none !important;
    background: white !important;
}

/* ── Dataframe & Charts ── */
.stDataFrame {
    border-radius: var(--r-md) !important;
    border: 1px solid #cde0ce !important;
    overflow: hidden !important;
    box-shadow: var(--shadow-sm) !important;
}
.stDataFrame table, .stDataFrame th, .stDataFrame td { text-align: center !important; }
[data-testid="stPlotlyChart"] {
    border-radius: var(--r-md) !important;
    border: 1px solid #cde0ce !important;
    overflow: hidden !important;
    box-shadow: var(--shadow-sm) !important;
}

/* ── Info strip ── */
.info-strip {
    display: flex;
    align-items: center;
    gap: 0.6rem;
    background: linear-gradient(90deg, #eaf5eb, #f0f7f1);
    border: 1px solid #c0dcc3;
    border-left: 3px solid var(--leaf);
    border-radius: var(--r-sm);
    padding: 0.6rem 1rem;
    font-size: 0.8rem;
    color: var(--fern);
    margin: 0.5rem 0;
}

/* ── Alerts ── */
div[data-testid="stAlert"] {
    background-color: var(--ivory) !important;
    background-image: linear-gradient(90deg, var(--foam), var(--foam)) !important;
    border-left: 5px solid var(--forest) !important;
    border-radius: var(--r-sm) !important;
    box-shadow: var(--shadow-sm);
    border-top: none !important;
    border-right: none !important;
    border-bottom: none !important;
}
div[data-testid="stAlert"] > div { background-color: transparent !important; }
div[data-testid="stAlert"] [data-testid="stMarkdownContainer"] p {
    color: var(--forest) !important;
    font-weight: 500 !important;
}
div[data-testid="stAlert"] svg { fill: var(--amber) !important; color: var(--amber) !important; }

/* ── Footer ── */
.palm-footer {
    text-align: center;
    font-size: 0.7rem;
    color: var(--ash);
    padding: 1.5rem 0 0.5rem;
    border-top: 1px solid #d5e8d6;
    letter-spacing: 0.3px;
}
</style>
""",
    unsafe_allow_html=True,
)

# CONSTANTS & CONFIG
MODEL_PATH = "models/model_kde.pkl"
FITUR_PATH = "models/fitur_model_kde.pkl"

PLOTLY_THEME = dict(
    template="plotly_white",
    font=dict(family="Inter, sans-serif", size=12),
    paper_bgcolor="white",
    plot_bgcolor="#f4faf5",
    colorway=["#2d7a3a", "#c9952a", "#3d8b4a", "#163a1a"],
)

DEFAULTS: dict = dict(
    umur=10,
    luas=0.0,
    jumlah_pokok=0,
    total_mm=0.0,
    total_hh=0,
    pred_done=False,
    last_pred=None,
)

for k, v in DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v

# MODEL LOADING
@st.cache_resource(show_spinner=False)
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None, None, "File model tidak ditemukan"
    if not os.path.exists(FITUR_PATH):
        return None, None, "File fitur tidak ditemukan"
    try:
        m = joblib.load(MODEL_PATH)
        f = joblib.load(FITUR_PATH)
        return m, f, None
    except Exception as exc:
        return None, None, str(exc)


model, fitur, load_err = load_model()

# CORE FUNCTIONS
def predict_yield(umur: float, density: float, intensitas: float) -> float:
    row = pd.DataFrame([{"density": density, "umur": umur, "intensitas_hujan": intensitas}])
    row = row.reindex(columns=fitur, fill_value=0)
    return float(model.predict(row)[0])


def get_density_status(density: float) -> tuple[str, str]:
    """
    Klasifikasi kerapatan tanam (Woittiez et al., 2017).
    < 120 → Rendah | 120–150 → Optimal | > 150 → Tinggi
    """
    if density < 120:
        return "Rendah", "red"
    elif density <= 150:
        return "Optimal", "green"
    return "Tinggi", "red"


def run_density_optimization(
    umur: float, intensitas: float, density_min: int = 120, density_max: int = 150, step: int = 2
) -> pd.DataFrame:
    densities = np.arange(density_min, density_max + 1, step)
    yields = [predict_yield(umur, d, intensitas) for d in densities]
    return pd.DataFrame({"density": densities, "yield": yields})


def build_response_curve_chart(
    df_opt: pd.DataFrame, current_density: float, current_yield: float
) -> go.Figure:
    best_idx = df_opt["yield"].idxmax()
    best_d = df_opt.loc[best_idx, "density"]
    best_y = df_opt.loc[best_idx, "yield"]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df_opt["density"], y=df_opt["yield"],
            mode="lines", name="Kurva Respons Hasil",
            line=dict(color="#2d7a3a", width=2.5, shape="spline"),
            fill="tozeroy", fillcolor="rgba(45,122,58,0.07)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[best_d], y=[best_y],
            mode="markers+text", name="Optimum",
            marker=dict(size=12, color="#c9952a", line=dict(width=2, color="white"), symbol="star"),
            text=[f"Optimum<br>{best_d:.0f} pokok/ha<br>{best_y:.2f} T/Ha"],
            textfont=dict(size=10, color="#7a5000"),
            textposition="top center",
        )
    )
    if current_density > 0:
        fig.add_trace(
            go.Scatter(
                x=[current_density], y=[current_yield],
                mode="markers+text", name="Kondisi Saat Ini",
                marker=dict(size=10, color="#3d8b4a", line=dict(width=2, color="white"), symbol="circle"),
                text=[f"Saat Ini<br>{current_density:.0f} pokok/ha"],
                textfont=dict(size=9, color="#1e5228"),
                textposition="top center",
            )
        )
        fig.add_vline(x=current_density, line_dash="dot", line_color="rgba(61,139,74,0.5)", line_width=1.5)
    fig.add_vline(x=best_d, line_dash="dash", line_color="rgba(201,149,42,0.6)", line_width=1.5)

    fig.update_layout(
        **PLOTLY_THEME,
        title=dict(text="Kurva Respons Kerapatan vs Hasil", font=dict(size=13, color="#163a1a")),
        xaxis=dict(title="Kerapatan Tanam (pokok/ha)", gridcolor="#e4ede4"),
        yaxis=dict(title="Estimasi Hasil (T/Ha/Tahun)", gridcolor="#e4ede4"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, bgcolor="rgba(255,255,255,0.6)"),
        height=380, margin=dict(t=50, b=40, l=50, r=30),
    )
    return fig


def export_excel(data: dict, sheet_name: str = "Hasil Analisis") -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        pd.DataFrame([data]).to_excel(writer, sheet_name=sheet_name, index=False)
    return buf.getvalue()


def validate_upload(file, max_mb: int = 10) -> tuple[bool, str]:
    if file is None:
        return False, "Tidak ada file."
    if not file.name.lower().endswith((".xlsx", ".xls")):
        return False, "Hanya file .xlsx atau .xls yang diizinkan."
    if file.size > max_mb * 1024 * 1024:
        return False, f"Ukuran maksimal {max_mb} MB."
    return True, "OK"


# Batch helpers
_REQUIRED_BATCH_COLS = ["Umur", "Luas (ha)", "Jumlah Pokok", "Curah Hujan (mm/tahun)", "Hari Hujan"]


def validate_batch_row(row) -> tuple[bool, str]:
    errors: list[str] = []
    if pd.isna(row.get("Luas (ha)", 0)) or row.get("Luas (ha)", 0) <= 0:
        errors.append("Luas (ha) harus > 0")
    if pd.isna(row.get("Jumlah Pokok", 0)) or row.get("Jumlah Pokok", 0) <= 0:
        errors.append("Jumlah Pokok harus > 0")
    if pd.isna(row.get("Hari Hujan", 0)) or row.get("Hari Hujan", 0) <= 0:
        errors.append("Hari Hujan harus > 0")
    if pd.isna(row.get("Curah Hujan (mm/tahun)", 0)) or row.get("Curah Hujan (mm/tahun)", 0) <= 0:
        errors.append("Curah Hujan (mm/tahun) harus > 0")
    if pd.isna(row.get("Umur", 0)) or row.get("Umur", 0) < 3:
        errors.append("Umur minimal 3 tahun")
    return (len(errors) == 0, "; ".join(errors))


def process_batch_row(row: pd.Series, do_optimize: bool) -> dict | None:
    try:
        luas = float(row["Luas (ha)"])
        jml_pokok = float(row["Jumlah Pokok"])
        density = jml_pokok / luas
        intensitas = row["Curah Hujan (mm/tahun)"] / row["Hari Hujan"]
        pred = predict_yield(row["Umur"], density, intensitas)
        total_prod = pred * luas

        result = {
            "Prediksi Hasil (T/Ha/Tahun)": pred,
            "Total Produksi (Ton/Tahun)": total_prod,
            "density": density,
            "intensitas_hujan": intensitas,
        }
        if do_optimize:
            df_opt = run_density_optimization(row["Umur"], intensitas)
            best_idx = df_opt["yield"].idxmax()
            best_density = df_opt.loc[best_idx, "density"]
            best_yield = df_opt.loc[best_idx, "yield"]
            improvement = ((best_yield - pred) / pred * 100) if pred > 0 else 0
            result.update(
                {
                    "Kerapatan Optimal (pokok/ha)": best_density,
                    "Hasil Optimal (T/Ha/Tahun)": best_yield,
                    "Total Produksi Optimal (Ton)": best_yield * luas,
                    "Potensi Peningkatan (%)": improvement,
                }
            )
        return result
    except Exception as exc:
        return {"_error": str(exc)}


def create_batch_template() -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        pd.DataFrame(
            {
                "Nama Blok": ["A11", "A12"],
                "Umur": [10, 12],
                "Luas (ha)": [25.0, 18.5],
                "Jumlah Pokok": [3400, 2500],
                "Curah Hujan (mm/tahun)": [2000, 2000],
                "Hari Hujan": [150, 150],
            }
        ).to_excel(writer, sheet_name="Data", index=False)
        pd.DataFrame(
            {
                "Kolom": ["Nama Blok", "Umur", "Luas (ha)", "Jumlah Pokok", "Curah Hujan (mm/tahun)", "Hari Hujan"],
                "Satuan / Rentang": ["(opsional) teks", "tahun, min 3, max 25", "hektar, >0", "jumlah pohon produktif, >0", "mm/tahun, 1000-3000", "hari/tahun, 80-250"],
                "Keterangan": ["Nama identitas blok", "Umur tanaman (tahun)", "Luas areal blok", "Total pokok yang dipanen", "Total curah hujan setahun", "Jumlah hari hujan setahun"],
            }
        ).to_excel(writer, sheet_name="Petunjuk", index=False)
    return buf.getvalue()


def create_stab_template() -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        pd.DataFrame({"Tahun": [2020, 2021, 2022, 2023], "Produksi": [18.5, 20.1, 19.3, 21.0]}).to_excel(
            writer, sheet_name="Data", index=False
        )
        pd.DataFrame(
            {
                "Kolom": ["Tahun", "Produksi"],
                "Satuan / Rentang": ["Tahun (opsional)", "Ton TBS/Ha/Tahun, >0"],
                "Keterangan": ["Tahun panen (opsional)", "Produktivitas tahunan blok dalam Ton per Hektar per Tahun"],
            }
        ).to_excel(writer, sheet_name="Petunjuk", index=False)
    return buf.getvalue()


# ── Result panel HTML helper (eliminates copy-paste) ───────
def _result_item(label: str, value: str, unit: str) -> str:
    return (
        f"<div>"
        f"<div class='result-label'>{label}</div>"
        f"<div class='result-value'>{value}</div>"
        f"<div class='result-unit'>{unit}</div>"
        f"</div>"
    )


def render_result_panel(items: list[tuple[str, str, str]], cols: int = 0) -> None:
    """Render a dark result panel with N metrics. items = [(label, value, unit), ...]"""
    n = cols if cols > 0 else len(items)
    inner = "".join(_result_item(l, v, u) for l, v, u in items)
    st.markdown(
        f"<div class='result-panel'>"
        f"<div class='result-grid' style='grid-template-columns:repeat({n},1fr);'>"
        f"{inner}"
        f"</div></div>",
        unsafe_allow_html=True,
    )


# ── Batch results renderer
def render_batch_results(result_df: pd.DataFrame, meta: dict) -> None:
    items = [
        ("Total Blok", str(meta["total_blok"]), "blok"),
        ("Total Luas", f"{meta['total_luas']:.1f}", "ha"),
        ("Rata-rata Hasil", f"{meta['rata_hasil']:.2f}", "T/Ha/Tahun"),
        ("Total Produksi Kebun", f"{meta['total_produksi']:.1f}", "Ton/Tahun"),
    ]
    if meta.get("do_optimize") and "Potensi Peningkatan (%)" in result_df.columns:
        avg_imp = result_df["Potensi Peningkatan (%)"].mean()
        items.append(("Rata-rata Potensi Peningkatan", f"{avg_imp:.1f}", "%"))
    render_result_panel(items)

    st.markdown("---")
    st.subheader("Visualisasi Hasil Batch")
    col_v1, col_v2 = st.columns(2)
    with col_v1:
        fig_hist = px.histogram(
            result_df,
            x="Prediksi Hasil (T/Ha/Tahun)",
            nbins=20,
            title="Distribusi Produktivitas Blok",
            labels={"Prediksi Hasil (T/Ha/Tahun)": "Produktivitas (T/Ha/Tahun)"},
            color_discrete_sequence=["#2d7a3a"],
        )
        fig_hist.update_layout(**PLOTLY_THEME, height=300)
        st.plotly_chart(fig_hist, use_container_width=True)
    with col_v2:
        scatter_kwargs = dict(
            x="Umur",
            y="Prediksi Hasil (T/Ha/Tahun)",
            size="Luas (ha)",
            title="Umur vs Produktivitas",
            labels={"Umur": "Umur (tahun)", "Prediksi Hasil (T/Ha/Tahun)": "Hasil (T/Ha)"},
        )
        if "density" in result_df.columns:
            scatter_kwargs["color"] = "density"
            scatter_kwargs["color_continuous_scale"] = "Greens"
        fig_scatter = px.scatter(result_df, **scatter_kwargs)
        fig_scatter.update_layout(**PLOTLY_THEME, height=300)
        st.plotly_chart(fig_scatter, use_container_width=True)

    st.subheader("Data Hasil Batch")
    display_cols = ["Nama Blok", "Umur", "Luas (ha)", "Prediksi Hasil (T/Ha/Tahun)", "Total Produksi (Ton/Tahun)"]
    if meta.get("do_optimize"):
        display_cols += ["Potensi Peningkatan (%)", "Kerapatan Optimal (pokok/ha)", "Hasil Optimal (T/Ha/Tahun)"]
    display_cols = [c for c in display_cols if c in result_df.columns]
    st.dataframe(result_df[display_cols].round(3), use_container_width=True, hide_index=True)

    if meta.get("do_optimize") and "Potensi Peningkatan (%)" in result_df.columns and len(result_df) > 1:
        st.subheader("10 Blok dengan Potensi Peningkatan Tertinggi")
        top10 = result_df.nlargest(10, "Potensi Peningkatan (%)")[
            ["Nama Blok", "Potensi Peningkatan (%)", "Prediksi Hasil (T/Ha/Tahun)", "Hasil Optimal (T/Ha/Tahun)"]
        ]
        st.dataframe(top10.round(1), use_container_width=True, hide_index=True)

    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        result_df.to_excel(writer, sheet_name="Hasil Batch", index=False)
    st.download_button(
        "Unduh Hasil Batch (Excel)",
        buf.getvalue(),
        f"batch_palmyield_{datetime.now().strftime('%Y%m%d_%H%M')}.xlsx",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
    st.caption(f"Terakhir diproses: {meta['waktu_proses']}")


# ── Stability results renderer
def render_stab_results(df: pd.DataFrame, meta: dict) -> None:
    render_result_panel(
        [
            ("Rata-rata Produksi", f"{meta['mean']:.2f}", "Ton/Ha/Tahun"),
            ("Standar Deviasi",    f"{meta['std']:.2f}",  "Ton/Ha/Tahun"),
            ("CV",                 f"{meta['cv']:.1f}",   "%"),
        ]
    )
    st.markdown("---")
    st.markdown(
        f"<div class='card' style='margin-top:0.8rem; margin-bottom:0.8rem;'>"
        f"<p style='margin:0;'>Status: <span class='badge {meta['s_class']}'>{meta['stability']}</span>"
        f"&nbsp;|&nbsp; CV = {meta['cv']:.1f}%"
        f"&nbsp;|&nbsp; <strong>Kemungkinan faktor:</strong> {'; '.join(meta['causes'])}</p>"
        f"</div>",
        unsafe_allow_html=True,
    )

    st.markdown("<h3 style='margin-top:1rem; margin-bottom:0.5rem;'>Visualisasi Stabilitas</h3>", unsafe_allow_html=True)

    prod = df[meta["col_yield"]].dropna()
    if meta["has_yr"]:
        df_plot = df.dropna(subset=[meta["col_year"], meta["col_yield"]]).copy()
        x_vals = df_plot[meta["col_year"]].tolist()
        fig_stab = go.Figure()
        fig_stab.add_trace(
            go.Scatter(
                x=x_vals, y=df_plot[meta["col_yield"]],
                mode="lines+markers", name="Produksi Aktual",
                line=dict(color="#2d7a3a", width=2.5),
                marker=dict(size=8, color="#2d7a3a", line=dict(width=2, color="white")),
            )
        )
        fig_stab.add_hline(y=meta["mean"], line_dash="dash", line_color="#c9952a", line_width=1.8,
                           annotation_text=f"Rata-rata {meta['mean']:.1f}", annotation_font_color="#7a5000")
        fig_stab.add_trace(
            go.Scatter(
                x=x_vals + x_vals[::-1],
                y=[meta["mean"] + meta["std"]] * len(x_vals) + [meta["mean"] - meta["std"]] * len(x_vals),
                fill="toself", fillcolor="rgba(45,122,58,0.09)",
                line=dict(color="rgba(45,122,58,0)"), name="±1 Std Dev",
            )
        )
        fig_stab.update_layout(
            **PLOTLY_THEME,
            title="Produksi Historis",
            xaxis=dict(title="Tahun", gridcolor="#e4ede4"),
            yaxis=dict(title="Produksi (Ton/Ha/Tahun)", gridcolor="#e4ede4"),
            height=400, margin=dict(t=50, b=40, l=50, r=30),
        )
        st.plotly_chart(fig_stab, use_container_width=True)
    else:
        fig_box = px.box(
            prod, y=meta["col_yield"],
            title="Distribusi Produksi (Tanpa Data Tahun)",
            labels={meta["col_yield"]: "Ton/Ha/Tahun"},
            color_discrete_sequence=["#2d7a3a"],
        )
        fig_box.update_layout(**PLOTLY_THEME, height=350)
        st.plotly_chart(fig_box, use_container_width=True)

        df_seq = prod.reset_index(drop=True).reset_index()
        df_seq.columns = ["Urutan", "Produksi"]
        fig_seq = px.bar(df_seq, x="Urutan", y="Produksi",
                         title="Produksi Berdasarkan Urutan Data",
                         labels={"Urutan": "Tahun ke-", "Produksi": "Ton/Ha"},
                         color_discrete_sequence=["#3d8b4a"])
        fig_seq.update_layout(**PLOTLY_THEME, height=350)
        st.plotly_chart(fig_seq, use_container_width=True)
        st.info("Kolom 'Tahun' tidak ditemukan. Grafik mengasumsikan urutan data mencerminkan urutan waktu.")

    with st.expander("Lihat Data Historis"):
        st.dataframe(df, use_container_width=True, hide_index=True)

    export_data = {
        "Jumlah Tahun": meta["n_years"],
        "Rata-rata Produksi (Ton/Ha/Tahun)": round(meta["mean"], 3),
        "Standar Deviasi": round(meta["std"], 3),
        "CV (%)": round(meta["cv"], 2),
        "Status Stabilitas": meta["stability"],
        "Kemungkinan Faktor": "; ".join(meta["causes"]),
        "Waktu Analisis": meta["waktu_proses"],
    }
    col_dl1, _ = st.columns([1, 3])
    with col_dl1:
        st.download_button(
            "Unduh Hasil Analisis (Excel)",
            export_excel(export_data, "Stabilitas Blok"),
            f"stabilitas_blok_{datetime.now().strftime('%Y%m%d')}.xlsx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )
    st.caption(f"Terakhir diproses: {meta['waktu_proses']}")


# ── Prediction results renderer
def render_prediction_results(r: dict) -> None:
    render_result_panel(
        [
            ("Produktivitas yang Diprediksi", f"{r['pred']:.2f}", "Ton TBS / Ha / Tahun"),
            ("Total Produksi Blok", f"{r['total_prod']:.1f}", "Ton / Tahun"),
            ("Kerapatan Saat Ini", f"{r['density']:.0f}", "pokok / ha"),
        ]
    )

    st.markdown("---")
    st.markdown("#### Analisis Kerapatan Tanam Optimal")
    with st.container(border=True):
        st.markdown(
            "<div class='info-strip'>"
            "<strong>Metodologi:</strong> Pencarian grid deterministik pada rentang kerapatan agronomi ideal "
            "(120–150 pokok/ha) (Woittiez et al., 2017). "
            "<a href='https://doi.org/10.1016/j.eja.2016.11.002' target='_blank' rel='noopener noreferrer'>"
            "https://doi.org/10.1016/j.eja.2016.11.002</a>"
            "</div>",
            unsafe_allow_html=True,
        )
        fig_curve = build_response_curve_chart(r["df_opt"], r["density"], r["pred"])
        st.plotly_chart(fig_curve, use_container_width=True)

        col_o1, col_o2, col_o3, col_o4 = st.columns(4)
        col_o1.metric("Kerapatan Optimal", f"{r['best_density']:.0f} pokok/ha",
                      delta=f"{r['best_density'] - r['density']:+.0f} dari saat ini")
        col_o2.metric("Potensi Hasil Maksimal", f"{r['best_yield']:.2f} T/Ha")
        col_o3.metric("Potensi Peningkatan", f"{r['improvement']:.1f}%")
        col_o4.metric("Total Produksi Optimal", f"{r['best_total']:.1f} Ton/Tahun")

    st.markdown("---")
    export_data = {
        "Umur (tahun)": r["umur"],
        "Luas (ha)": r["luas"],
        "Jumlah Pokok": int(r["density"] * r["luas"]),
        "Kerapatan (pokok/ha)": round(r["density"], 2),
        "Total Curah Hujan (mm)": r["total_mm"],
        "Hari Hujan": r["total_hh"],
        "Intensitas Hujan (mm/hari hujan)": round(r["intensitas"], 2),
        "Prediksi Hasil (T/Ha/Tahun)": round(r["pred"], 3),
        "Prediksi Total Produksi (Ton)": round(r["total_prod"], 2),
        "Kerapatan Optimal (pokok/ha)": int(r["best_density"]),
        "Hasil Optimal (T/Ha/Tahun)": round(r["best_yield"], 3),
        "Total Produksi Optimal (Ton)": round(r["best_total"], 2),
        "Potensi Peningkatan (%)": round(r["improvement"], 2),
        "Waktu Analisis": r.get("waktu_proses", datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
    }
    col_dl1, _ = st.columns([1, 3])
    with col_dl1:
        st.download_button(
            "Unduh Hasil (Excel)",
            data=export_excel(export_data, "Hasil Analisis Blok"),
            file_name=f"palmyield_blok_{datetime.now().strftime('%Y%m%d_%H%M')}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )
    st.caption(f"Terakhir diproses: {r['waktu_proses']}")

# SIDEBAR
with st.sidebar:
    st.markdown(
        "<div style='padding:0.8rem 0 0.4rem; text-align:center;'>"
        "<div style='font-size:2.8rem; line-height:1; margin-bottom:0.8rem;'>🌿</div>"
        "<div class='logo-title'>PalmYield AI</div>"
        "<div class='logo-subtitle'>Agronomic Decision Support</div>"
        "</div>",
        unsafe_allow_html=True,
    )
    st.divider()
    menu = st.radio(
        "Navigasi",
        ["Beranda", "Prediksi & Optimasi Blok", "Perencanaan Batch", "Stabilitas Blok"],
        label_visibility="collapsed",
    )
    st.divider()
    if st.button("Reset Semua Input", use_container_width=True):
        for k, v in DEFAULTS.items():
            st.session_state[k] = v
        st.rerun()

# MODEL GUARD
if load_err:
    st.error(f"**Gagal memuat model:** {load_err}\n\nPastikan file model berada di folder `models/`.")
    st.stop()

# PAGE: BERANDA
if "Beranda" in menu:
    st.markdown(
        "<div class='hero-band'>"
        "<div class='hero-pill'>Agronomic Decision Support</div>"
        "<h1>PalmYield AI</h1>"
        "<p>Estimasi produktivitas berbasis machine learning, optimasi kerapatan tanam, dan perencanaan produksi.</p>"
        "</div>",
        unsafe_allow_html=True,
    )

    # ── 3 Feature Cards
    col1, col2, col3 = st.columns(3)
    cards = [
        ("🎯", "Prediksi & Optimasi Blok",
         "Prediksi produktivitas blok berdasarkan kondisi agronomi, dilengkapi simulasi respons hasil dan optimasi kerapatan tanam."),
        ("📊", "Perencanaan Batch",
         "Analisis multi-blok melalui unggahan file Excel untuk prediksi, rekomendasi kerapatan optimal, dan estimasi total produksi kebun."),
        ("📈", "Stabilitas Blok",
         "Evaluasi konsistensi produktivitas historis menggunakan Koefisien Variasi (CV) dan visualisasi tren produksi dari waktu ke waktu."),
    ]
    for col, (icon, title, desc) in zip([col1, col2, col3], cards):
        with col:
            st.markdown(
                f"<div class='card'>"
                f"<div class='card-header'><div class='card-icon'>{icon}</div><div class='card-title'>{title}</div></div>"
                f"<p style='font-size:0.85rem; color:#4a7360; line-height:1.6;'>{desc}</p>"
                f"</div>",
                unsafe_allow_html=True,
            )

# ── Performa Model — FULL WIDTH
    with st.container(border=True):
        st.markdown(
            "<div class='card-header' style='margin-bottom:1rem;'>"
            "<div class='card-icon'>🧠</div>"
            "<div class='card-title'>Performa Model</div>"
            "</div>",
            unsafe_allow_html=True,
        )

        # Metric row
        c1, c2, c3 = st.columns(3)
        c1.metric("R² Test", "0.81")
        c2.metric("MAE", "2.10 t/ha")
        c3.metric("RMSE", "2.64 t/ha")

        # Interpretasi strips — horizontal, masing-masing 50%
        st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)
        ci1, ci2 = st.columns(2)
        with ci1:
            st.markdown(
                "<div class='info-strip'>"
                "<div>"
                "<strong>Interpretasi Metrik:</strong>"
                "<ul style='margin:0.35rem 0 0 1.1rem; padding:0; font-size:0.8rem; line-height:1.7;'>"
                "<li><strong>R² = 0,81</strong> → model menjelaskan ~81% variasi produktivitas antar blok.</li>"
                "<li><strong>MAE = 2,10 t/ha</strong> → rata-rata selisih antara prediksi dan nilai aktual.</li>"
                "<li><strong>RMSE = 2,64 t/ha</strong> → menekankan bobot kesalahan prediksi yang lebih besar.</li>"
                "</ul>"
                "</div>"
                "</div>",
                unsafe_allow_html=True,
            )
        with ci2:
            st.markdown(
                "<div class='info-strip'>"
                "<div>"
                "<strong>Catatan Penggunaan:</strong>"
                "<ul style='margin:0.35rem 0 0 1.1rem; padding:0; font-size:0.8rem; line-height:1.7;'>"
                "<li>Akurasi baik dalam konteks agronomi perkebunan kelapa sawit.</li>"
                "<li>Variasi residual dipengaruhi faktor yang belum dimodelkan: tanah, pemupukan, hama.</li>"
                "<li>Gunakan hasil prediksi sebagai <em>pendukung keputusan</em>, bukan angka mutlak.</li>"
                "</ul>"
                "</div>"
                "</div>",
                unsafe_allow_html=True,
            )
        st.markdown("<div style='margin-bottom: 5px;'></div>", unsafe_allow_html=True)

# ── Ruang Lingkup & Keterbatasan
    st.markdown(
        """
        <div class='card'>
            <div class='card-header' style='margin-bottom:1rem;'>
                <div class='card-icon'>ℹ️</div>
                <div class='card-title'>Ruang Lingkup &amp; Keterbatasan</div>
            </div>
            <div style='display: flex; gap: 2.5rem; flex-wrap: wrap;'>
                <div style='flex: 1; min-width: 280px;'>
                    <ul style='font-size:0.82rem; color:#4a7360; line-height:1.8; padding-left:1.2rem; margin:0;'>
                        <li>Dirancang untuk estimasi produktivitas tahunan dan evaluasi skenario agronomi.</li>
                        <li>Bukan model peramalan deret waktu (<em>time-series forecasting</em>).</li>
                        <li>Dikembangkan menggunakan data historis Kebun KDE, PT SSM (Tahun Tanam: 2005–2010 ekskl. 2008; Periode Produksi: 2015–2025 ekskl. 2023).</li>
                        <li>Akurasi terbaik pada kebun dengan kondisi agroekologi dan praktik budidaya serupa.</li>
                        <li>Hasil bersifat pendukung keputusan (<em>decision support</em>) dan tetap memerlukan verifikasi agronomis lapangan.</li>
                    </ul>
                </div>
                <div style='flex: 1; min-width: 280px;'>
                    <ul style='font-size:0.82rem; color:#4a7360; line-height:1.8; padding-left:1.2rem; margin:0;'>
                        <li><strong>Rentang data latih utama (Akurasi Terbaik):</strong>
                            <ul style='margin-top:0.3rem; margin-bottom:0.4rem; padding-left:1.1rem; list-style-type: circle; line-height: 1.7;'>
                                <li>Umur tanaman: 5 – 20 tahun</li>
                                <li>Luas areal blok: 2.3 – 37.8 ha</li>
                                <li>Jumlah pokok produktif: 88 – 5.606 pokok</li>
                                <li>Curah hujan tahunan: 1.020 – 2.886 mm</li>
                                <li>Jumlah hari hujan tahunan: 107 – 185 hari</li>
                            </ul>
                        </li>
                        <li>Prediksi di luar rentang data pelatihan di atas memiliki tingkat ketidakpastian yang lebih tinggi.</li>
                    </ul>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    
# PAGE: PREDIKSI & OPTIMASI BLOK
elif "Prediksi" in menu:
    st.markdown(
        "<div class='hero-band'>"
        "<div class='hero-pill'>Block Intelligence</div>"
        "<h1>Prediksi & Optimasi Blok</h1>"
        "<p>Estimasi produktivitas blok secara detail dengan simulasi respons hasil dan optimasi kerapatan.</p>"
        "</div>",
        unsafe_allow_html=True,
    )

    # ── Input: Tanaman & Lahan ─────────────────────────────
    with st.container(border=True):
        st.markdown("#### Kondisi Tanaman & Lahan")
        col_a, col_b, col_c = st.columns([2, 2, 1])
        with col_a:
            umur = st.number_input(
                "Umur Tanaman (tahun)", min_value=3, max_value=25,
                value=st.session_state.umur, step=1, key="umur",
                help="Usia tanaman sejak tanam. (Rentang data latih: 5 – 20 tahun. Akurasi terbaik berada pada rentang ini)."
            )
        with col_b:
            luas = st.number_input(
                "Luas Blok (ha)", min_value=0.0, max_value=100.0,
                value=st.session_state.luas, step=0.5, key="luas",
                help="Luas areal blok (ha). (Rentang data latih: 2.3 – 37.8 ha)."
            )
        with col_c:
            # Menggunakan singkatan agar teks tooltip tidak terlalu panjang di kolom kecil
            jumlah_pokok = st.number_input(
                "Jumlah Pokok Produktif", min_value=0, max_value=15000,
                value=st.session_state.jumlah_pokok, step=50, key="jumlah_pokok",
                help="Total pokok produktif di blok ini. (Rentang data latih: 88 – 5.606 pokok)."
            )

        if luas > 0 and jumlah_pokok > 0:
            density = jumlah_pokok / luas
            d_status, d_color = get_density_status(density)
            st.metric("Kerapatan Tanam Saat Ini", f"{density:.1f} pokok/ha",
                      delta=d_status, delta_color="normal" if d_color == "green" else "inverse")
        else:
            st.info("Masukkan luas dan jumlah pokok produktif untuk menghitung kerapatan.")
            density = 0.0

    # ── Input: Curah Hujan
    with st.container(border=True):
        st.markdown("#### Data Curah Hujan (Tahunan)")
        col_r1, col_r2 = st.columns(2)
        with col_r1:
            total_mm = st.number_input(
                "Curah Hujan Tahunan (mm)", min_value=0.0, max_value=5000.0,
                step=50.0, key="total_mm",
                help="Akumulasi curah hujan satu tahun. (Rentang data latih: 1.020 – 2.886 mm/tahun)."
            )
        with col_r2:
            total_hh = st.number_input(
                "Jumlah Hari Hujan Tahunan (hari)", min_value=0, max_value=365,
                step=1, key="total_hh", format="%d",
                help="Jumlah hari hujan dalam setahun. (Rentang data latih: 107 – 185 hari)."
            )
        if total_mm > 0 and total_hh > 0:
            intensitas = total_mm / total_hh
            st.metric("Intensitas Hujan", f"{intensitas:.1f} mm/hari hujan")
        else:
            st.info("Masukkan curah hujan tahunan dan jumlah hari hujan tahunan untuk menghitung intensitas hujan.")
            intensitas = 0.0

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Tombol Prediksi
    if st.button("Hitung Prediksi", use_container_width=True):
        st.session_state.pred_done = False
        st.session_state.last_pred = None

        errors: list[str] = []
        if umur < 3:
            errors.append("Umur tanaman minimal 3 tahun.")
        if luas <= 0:
            errors.append("Luas blok harus lebih besar dari 0 ha.")
        if jumlah_pokok <= 0:
            errors.append("Jumlah pokok produktif harus lebih besar dari 0.")
        if total_mm <= 0:
            errors.append("Curah hujan tahunan harus lebih besar dari 0 mm.")
        if total_hh <= 0:
            errors.append("Jumlah hari hujan tahunan harus lebih besar dari 0 hari.")

        if errors:
            for err in errors:
                st.warning(err)
        else:
            with st.spinner("Menghitung prediksi dan kurva respons..."):
                pred = predict_yield(umur, density, intensitas)
                total_prod = pred * luas
                df_opt = run_density_optimization(umur, intensitas)
                best_idx = df_opt["yield"].idxmax()
                best_density = df_opt.loc[best_idx, "density"]
                best_yield = df_opt.loc[best_idx, "yield"]
                improvement = ((best_yield - pred) / pred * 100) if pred > 0 else 0.0

                st.session_state.pred_done = True
                st.session_state.last_pred = dict(
                    pred=pred, total_prod=total_prod, density=density, intensitas=intensitas,
                    best_density=best_density, best_yield=best_yield, best_total=best_yield * luas,
                    improvement=improvement, df_opt=df_opt, umur=umur, luas=luas,
                    total_mm=total_mm, total_hh=total_hh,
                    waktu_proses=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                )

    # ── Tampilkan hasil tersimpan atau form ─────────────────
    if st.session_state.pred_done and st.session_state.last_pred is not None:
        st.success(f"Menampilkan hasil prediksi sebelumnya ({st.session_state.last_pred['waktu_proses']})")
        render_prediction_results(st.session_state.last_pred)

        st.markdown("---")
        col_hapus1, _ = st.columns([1, 3])
        with col_hapus1:
            if st.button("Hapus hasil prediksi yang tersimpan", use_container_width=True):
                st.session_state.pred_done = False
                st.session_state.last_pred = None
                st.rerun()
    else:
        st.info("Isi semua kolom input yang diperlukan dan klik **Hitung Prediksi**.")

# PAGE: PERENCANAAN BATCH
elif "Batch" in menu:
    st.markdown(
        "<div class='hero-band'>"
        "<div class='hero-pill'>Multi-Block Analysis</div>"
        "<h1>Perencanaan Batch</h1>"
        "<p>Prediksi dan optimasi kerapatan untuk banyak blok sekaligus. Unggah Excel, dapatkan analisis lengkap.</p>"
        "</div>",
        unsafe_allow_html=True,
    )

    # ── Template preview
    with st.container(border=True):
        st.markdown("**Template & Format File**")
        st.dataframe(
            pd.DataFrame(
                {"Nama Blok": ["A11", "A12"], "Umur": [10, 12], "Luas (ha)": [25.0, 18.5],
                 "Jumlah Pokok": [3400, 2500], "Curah Hujan (mm/tahun)": [2000, 2000], "Hari Hujan": [150, 150]}
            ),
            use_container_width=True, hide_index=True,
        )
        st.download_button("Unduh Template Excel", create_batch_template(),
                           "template_batch_palmyield.xlsx",
                           "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

    do_optimize = st.checkbox(
        "Jalankan optimasi kerapatan untuk setiap blok",
        help="⚠️ Optimasi bersifat teoritis per blok. Gunakan sebagai acuan prioritas intervensi.",
    )

    # ── Session state for batch 
    if "batch_result_df" not in st.session_state:
        st.session_state.batch_result_df = None
    if "batch_metadata" not in st.session_state:
        st.session_state.batch_metadata = None

    uploaded = st.file_uploader("Unggah File Excel", type=["xlsx", "xls"])

    if uploaded:
        ok, msg = validate_upload(uploaded)
        if not ok:
            st.error(msg)
        else:
            try:
                with st.spinner("Memvalidasi dan memproses data..."):
                    df_in = pd.read_excel(uploaded)
                    missing_cols = [c for c in _REQUIRED_BATCH_COLS if c not in df_in.columns]
                    if missing_cols:
                        st.error(f"Kolom yang diperlukan tidak ditemukan: {missing_cols}")
                        st.stop()

                    if "Nama Blok" not in df_in.columns:
                        df_in["Nama Blok"] = [f"Blok_{i + 1}" for i in range(len(df_in))]

                    df_in["_valid"], df_in["_error_msg"] = zip(
                        *df_in.apply(validate_batch_row, axis=1)
                    )
                    invalid_rows = df_in[~df_in["_valid"]]
                    valid_df = df_in[df_in["_valid"]].copy()

                    if not invalid_rows.empty:
                        st.warning(f"⚠️ {len(invalid_rows)} baris tidak valid dan akan dilewati.")
                        with st.expander("Lihat baris yang bermasalah"):
                            st.dataframe(invalid_rows[["Nama Blok", "_error_msg"]], use_container_width=True)

                    if valid_df.empty:
                        st.error("Tidak ada baris yang valid. Periksa data Anda.")
                        st.stop()

                    results: list[pd.Series] = []
                    progress_text = st.empty()
                    progress_bar = st.progress(0)
                    total = len(valid_df)

                    for idx, (_, row) in enumerate(valid_df.iterrows()):
                        progress_text.text(f"Memproses blok {idx + 1}/{total}: {row.get('Nama Blok', 'Unnamed')}")
                        res = process_batch_row(row, do_optimize)
                        if res:
                            for k, v in res.items():
                                row[k] = v
                        results.append(row)
                        progress_bar.progress((idx + 1) / total)

                    progress_text.empty()
                    progress_bar.empty()

                    result_df = pd.DataFrame(results)
                    result_df["Waktu"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

                    st.session_state.batch_result_df = result_df
                    st.session_state.batch_metadata = {
                        "total_blok": len(result_df),
                        "total_luas": result_df["Luas (ha)"].sum() if "Luas (ha)" in result_df else 0,
                        "rata_hasil": result_df["Prediksi Hasil (T/Ha/Tahun)"].mean(),
                        "total_produksi": result_df["Total Produksi (Ton/Tahun)"].sum(),
                        "do_optimize": do_optimize,
                        "waktu_proses": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    }

                st.success(f"✓ {len(result_df)} blok berhasil diproses.")
                render_batch_results(result_df, st.session_state.batch_metadata)

            except Exception as exc:
                st.error(f"Kesalahan pemrosesan: {exc}")

    else:
        if st.session_state.batch_result_df is not None:
            st.success(f"Menampilkan hasil batch sebelumnya ({st.session_state.batch_metadata['waktu_proses']})")
            render_batch_results(st.session_state.batch_result_df, st.session_state.batch_metadata)

            st.markdown("---")
            col_hapus1, _ = st.columns([1, 3])
            with col_hapus1:
                if st.button("Hapus hasil batch yang tersimpan", use_container_width=True):
                    st.session_state.batch_result_df = None
                    st.session_state.batch_metadata = None
                    st.rerun()
        else:
            st.info("Belum ada hasil batch. Silakan unggah file Excel untuk memulai analisis.")

# PAGE: STABILITAS BLOK
elif "Stabilitas" in menu:
    st.markdown(
        "<div class='hero-band'>"
        "<div class='hero-pill'>Temporal Stability Analysis</div>"
        "<h1>Analisis Stabilitas Blok</h1>"
        "<p>Evaluasi konsistensi produktivitas dari waktu ke waktu menggunakan Koefisien Variasi (CV).</p>"
        "</div>",
        unsafe_allow_html=True,
    )

    st.markdown(
        "<div class='info-strip'>"
        "<strong>Referensi CV:</strong> CV ≤ 35% = Stabil | 35–45% = Cukup Stabil | &gt;45% = Tidak Stabil. "
        "Diadaptasi dari Anuar et al. (2008). "
        "<a href='https://doi.org/10.3844/ajassp.2008.1376.1383' target='_blank' rel='noopener noreferrer'>"
        "https://doi.org/10.3844/ajassp.2008.1376.1383</a>"
        "</div>",
        unsafe_allow_html=True,
    )

    # ── Template preview
    with st.container(border=True):
        st.markdown("**Template & Format File**")
        st.dataframe(
            pd.DataFrame({"Tahun": [2020, 2021, 2022, 2023], "Produksi": [18.5, 20.1, 19.3, 21.0]}),
            use_container_width=True, hide_index=True,
        )
        col_t1, _ = st.columns([1, 3])
        with col_t1:
            st.download_button("Unduh Template Excel", create_stab_template(),
                               "template_stabilitas_palmyield.xlsx",
                               "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

    # ── Session state for stability
    if "stab_result_df" not in st.session_state:
        st.session_state.stab_result_df = None
    if "stab_metadata" not in st.session_state:
        st.session_state.stab_metadata = None

    file_stab = st.file_uploader(
        "Unggah Data Historis (Excel)", type=["xlsx", "xls"],
        help="Kolom wajib: 'Produksi' (Ton TBS/Ha/Tahun). 'Tahun' opsional.",
    )

    if file_stab:
        ok, msg = validate_upload(file_stab)
        if not ok:
            st.error(msg)
        else:
            try:
                with st.spinner("Menganalisis data stabilitas..."):
                    df_stab = pd.read_excel(file_stab)

                    # Detect yield column
                    if "Produksi" in df_stab.columns:
                        col_yield = "Produksi"
                    elif "Yield" in df_stab.columns:
                        col_yield = "Yield"
                        st.info("Kolom 'Yield' terdeteksi. Gunakan 'Produksi' untuk konsistensi.")
                    else:
                        st.error("Kolom 'Produksi' tidak ditemukan.")
                        st.stop()

                    # Detect year column
                    if "Tahun" in df_stab.columns:
                        col_year, has_yr = "Tahun", True
                    elif "Year" in df_stab.columns:
                        col_year, has_yr = "Year", True
                        st.info("Kolom 'Year' terdeteksi. Gunakan 'Tahun' untuk konsistensi.")
                    else:
                        col_year, has_yr = None, False

                    prod = df_stab[col_yield].dropna()
                    if len(prod) < 2:
                        st.error("Minimal 2 titik data diperlukan untuk analisis stabilitas.")
                        st.stop()

                    mean_p = prod.mean()
                    std_p = prod.std()
                    cv = (std_p / mean_p * 100) if mean_p > 0 else 0

                    if cv <= 35:
                        stability, s_class = "Stabil", "badge-green"
                    elif cv <= 45:
                        stability, s_class = "Cukup Stabil", "badge-amber"
                    else:
                        stability, s_class = "Tidak Stabil", "badge-red"

                    causes: list[str] = []
                    if cv > 45:
                        causes.append("Variabilitas manajemen (pemupukan, pemanenan)")
                    if std_p > 3:
                        causes.append("Variabilitas air / defisit curah hujan periodik")
                    if not causes:
                        causes.append("Kondisi produksi yang relatif terkendali")

                    st.session_state.stab_result_df = df_stab.copy()
                    st.session_state.stab_metadata = {
                        "mean": mean_p, "std": std_p, "cv": cv,
                        "has_yr": has_yr, "col_year": col_year, "col_yield": col_yield,
                        "stability": stability, "s_class": s_class,
                        "causes": causes, "n_years": len(prod),
                        "waktu_proses": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    }

                st.success("Analisis stabilitas selesai.")
                render_stab_results(st.session_state.stab_result_df, st.session_state.stab_metadata)

            except Exception as exc:
                st.error(f"Kesalahan pemrosesan: {exc}")

    else:
        if st.session_state.stab_result_df is not None:
            st.info(f"Menampilkan hasil analisis stabilitas sebelumnya ({st.session_state.stab_metadata['waktu_proses']})")
            render_stab_results(st.session_state.stab_result_df, st.session_state.stab_metadata)

            st.markdown("---")
            col_hapus1, _ = st.columns([1, 3])
            with col_hapus1:
                if st.button("Hapus hasil stabilitas yang tersimpan", use_container_width=True):
                    st.session_state.stab_result_df = None
                    st.session_state.stab_metadata = None
                    st.rerun()
        else:
            st.info("Belum ada analisis. Unggah file Excel berisi kolom 'Produksi' (wajib) dan 'Tahun' (opsional).")

# FOOTER
st.markdown(
    "<div class='palm-footer'>PalmYield AI &nbsp;·&nbsp; Agronomic Decision Support &nbsp;·&nbsp; 2026</div>",
    unsafe_allow_html=True,
)