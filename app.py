import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import skfuzzy as fuzz
from skfuzzy import control as ctrl


# ---------------------------------------------------------------------------
# Fuzzy Mamdani Engine (Logika & aturan tetap sesuai model klinis)
# ---------------------------------------------------------------------------
def klasifikasi_anemia(hb_val, mcv_val, mchc_val):
    try:
        hb = ctrl.Antecedent(np.arange(5, 21, 0.1), 'hemoglobin')
        mcv = ctrl.Antecedent(np.arange(50, 121, 0.1), 'mcv')
        mchc = ctrl.Antecedent(np.arange(25, 41, 0.1), 'mchc')
        jenis = ctrl.Consequent(np.arange(0, 11, 0.1), 'jenis_anemia')
        tingkat = ctrl.Consequent(np.arange(0, 11, 0.1), 'tingkat_keparahan')
    except Exception as e:
        st.error(f"Kesalahan inisialisasi variabel fuzzy: {str(e)}")
        return None, None, None

    # Membership functions Hemoglobin (WHO, wanita non-hamil)
    hb['berat'] = fuzz.trapmf(hb.universe, [5, 5, 8, 8.2])
    hb['sedang'] = fuzz.trimf(hb.universe, [7.9, 9.5, 11.0])
    hb['ringan'] = fuzz.trimf(hb.universe, [10.8, 11.45, 12.0])
    hb['normal'] = fuzz.trapmf(hb.universe, [11.9, 12.0, 20, 20])

    # Membership functions MCV
    mcv['rendah'] = fuzz.trapmf(mcv.universe, [50, 50, 79, 80])
    mcv['normal'] = fuzz.trimf(mcv.universe, [79, 88, 96])
    mcv['tinggi'] = fuzz.trapmf(mcv.universe, [96, 97, 120, 120])

    # Membership functions MCHC
    mchc['rendah'] = fuzz.trapmf(mchc.universe, [25, 25, 31.9, 32])
    mchc['normal'] = fuzz.trimf(mchc.universe, [31.9, 34, 36])
    mchc['tinggi'] = fuzz.trapmf(mchc.universe, [36, 36.1, 40, 40])

    # Output membership functions jenis anemia
    jenis['mikrositik_hipokromik'] = fuzz.trimf(jenis.universe, [0, 2, 4])
    jenis['mikrositik_normokromik'] = fuzz.trimf(jenis.universe, [3, 4, 5])
    jenis['normositik_normokromik'] = fuzz.trimf(jenis.universe, [4, 5, 6])
    jenis['makrositik'] = fuzz.trimf(jenis.universe, [5, 7.5, 10])

    # Output membership functions tingkat keparahan
    tingkat['normal'] = fuzz.trimf(tingkat.universe, [0, 1, 2])
    tingkat['ringan'] = fuzz.trimf(tingkat.universe, [1.5, 3.5, 5.5])
    tingkat['sedang'] = fuzz.trimf(tingkat.universe, [4, 6, 8])
    tingkat['berat'] = fuzz.trimf(tingkat.universe, [7, 8.5, 10])

    try:
        rule1 = ctrl.Rule(mcv['rendah'] & mchc['rendah'], jenis['mikrositik_hipokromik'])
        rule2 = ctrl.Rule(mcv['rendah'] & mchc['normal'], jenis['mikrositik_normokromik'])
        rule3 = ctrl.Rule(mcv['normal'] & mchc['normal'], jenis['normositik_normokromik'])
        rule4 = ctrl.Rule(mcv['tinggi'], jenis['makrositik'])

        rule5 = ctrl.Rule(hb['normal'], tingkat['normal'])
        rule6 = ctrl.Rule(hb['ringan'], tingkat['ringan'])
        rule7 = ctrl.Rule(hb['sedang'], tingkat['sedang'])
        rule8 = ctrl.Rule(hb['berat'], tingkat['berat'])

        jenis_ctrl = ctrl.ControlSystem([rule1, rule2, rule3, rule4])
        tingkat_ctrl = ctrl.ControlSystem([rule5, rule6, rule7, rule8])

        jenis_simulator = ctrl.ControlSystemSimulation(jenis_ctrl)
        tingkat_simulator = ctrl.ControlSystemSimulation(tingkat_ctrl)
    except Exception as e:
        st.error(f"Kesalahan konfigurasi aturan fuzzy: {str(e)}")
        return None, None, None

    try:
        hb_val_bounded = max(5.1, min(19.9, hb_val))
        mcv_val_bounded = max(50.1, min(119.9, mcv_val))
        mchc_val_bounded = max(25.1, min(39.9, mchc_val))

        # Hitung jenis anemia (fallback jika mchc tinggi + mcv tidak tinggi)
        jenis_simulator.input['mcv'] = mcv_val_bounded
        jenis_simulator.input['mchc'] = min(mchc_val_bounded, 35.9) if mcv_val_bounded <= 96 else mchc_val_bounded
        jenis_simulator.compute()
        jenis_val = jenis_simulator.output['jenis_anemia']

        if jenis_val <= 3.5:
            jenis_label = "Mikrositik Hipokromik"
        elif jenis_val <= 4.5:
            jenis_label = "Mikrositik Normokromik"
        elif jenis_val <= 5.5:
            jenis_label = "Normositik Normokromik"
        else:
            jenis_label = "Makrositik"

        tingkat_simulator.input['hemoglobin'] = hb_val_bounded
        tingkat_simulator.compute()
        tingkat_val = tingkat_simulator.output['tingkat_keparahan']

        if tingkat_val <= 1.75:
            tingkat_label = "Normal"
        elif tingkat_val <= 4.5:
            tingkat_label = "Ringan"
        elif tingkat_val <= 7:
            tingkat_label = "Sedang"
        else:
            tingkat_label = "Berat"

        membership_data = {
            'hb': hb, 'mcv': mcv, 'mchc': mchc, 'jenis': jenis, 'tingkat': tingkat,
            'hb_val': hb_val_bounded, 'mcv_val': mcv_val_bounded, 'mchc_val': mchc_val_bounded,
            'jenis_val': jenis_val, 'tingkat_val': tingkat_val,
        }
        return jenis_label, tingkat_label, membership_data
    except Exception as e:
        st.error(f"Kesalahan saat melakukan klasifikasi: {str(e)}")
        return None, None, None


# ---------------------------------------------------------------------------
# Plotly Helpers (Dark Navy + Cyan Clinical Theme — Zero-Overlap Layout)
# ---------------------------------------------------------------------------
GRID_COLOR = "rgba(148,163,184,0.14)"


def create_membership_plot(membership_var, var_name, current_val):
    fig = go.Figure()
    palette = ['#f43f5e', '#f59e0b', '#38bdf8', '#22d3ee', '#a78bfa']

    for i, (label, mf) in enumerate(membership_var.terms.items()):
        y_vals = fuzz.interp_membership(membership_var.universe, mf.mf, membership_var.universe)
        color = palette[i % len(palette)]
        fig.add_trace(go.Scatter(
            x=membership_var.universe,
            y=y_vals,
            mode='lines',
            name=label.replace('_', ' ').title(),
            line=dict(color=color, width=2.2),
            fill='tozeroy',
            fillcolor=f"rgba({int(color[1:3],16)},{int(color[3:5],16)},{int(color[5:7],16)},0.12)",
        ))

    if current_val is not None:
        u_min, u_max = float(membership_var.universe.min()), float(membership_var.universe.max())
        pos = "top left" if current_val > (u_min + (u_max - u_min) * 0.72) else "top right"
        fig.add_vline(
            x=current_val,
            line_dash="dash",
            line_color="#22d3ee",
            line_width=2,
            annotation_text=f" {current_val:.1f} ",
            annotation_position=pos,
            annotation_font=dict(color="#a5f3fc", size=11),
            annotation_bgcolor="rgba(8,51,68,0.9)",
        )

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.55)",
        font=dict(family="Plus Jakarta Sans, Inter, sans-serif", color="#cbd5e1", size=12),
        margin=dict(l=52, r=20, t=22, b=86),
        xaxis=dict(title=dict(text=var_name, standoff=10), gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR),
        yaxis=dict(title=dict(text="Derajat", standoff=8), range=[0, 1.15], gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.26,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=11, color="#cbd5e1"),
        ),
        height=340,
    )
    return fig


def create_result_radar_chart(hb_val, mcv_val, mchc_val):
    hb_pct = min(115, max(5, ((hb_val - 5.0) / (16.0 - 5.0)) * 100))
    mcv_pct = min(115, max(5, ((mcv_val - 50.0) / (96.0 - 50.0)) * 100))
    mchc_pct = min(115, max(5, ((mchc_val - 25.0) / (36.0 - 25.0)) * 100))

    norm_hb_min = ((12.0 - 5.0) / (16.0 - 5.0)) * 100
    norm_mcv_min = ((80.0 - 50.0) / (96.0 - 50.0)) * 100
    norm_mchc_min = ((32.0 - 25.0) / (36.0 - 25.0)) * 100

    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=[100, 100, 100, 100],
        theta=['Hemoglobin', 'MCV', 'MCHC', 'Hemoglobin'],
        fill='toself',
        name='Batas Atas Normal',
        line=dict(color='rgba(148,163,184,0.45)', dash='dot', width=1.5),
        fillcolor='rgba(148,163,184,0.06)',
    ))
    fig.add_trace(go.Scatterpolar(
        r=[norm_hb_min, norm_mcv_min, norm_mchc_min, norm_hb_min],
        theta=['Hemoglobin', 'MCV', 'MCHC', 'Hemoglobin'],
        fill='none',
        name='Batas Bawah Normal',
        line=dict(color='#38bdf8', dash='dash', width=1.5),
    ))
    fig.add_trace(go.Scatterpolar(
        r=[hb_pct, mcv_pct, mchc_pct, hb_pct],
        theta=['Hemoglobin', 'MCV', 'MCHC', 'Hemoglobin'],
        fill='toself',
        name='Nilai Pasien',
        line=dict(color='#22d3ee', width=2.5),
        fillcolor='rgba(34,211,238,0.22)',
    ))

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Plus Jakarta Sans, Inter, sans-serif", color="#cbd5e1", size=12),
        margin=dict(l=40, r=40, t=42, b=32),
        polar=dict(
            bgcolor="rgba(15,23,42,0.45)",
            radialaxis=dict(visible=True, range=[0, 120], gridcolor=GRID_COLOR, tickfont=dict(size=10, color="#64748b")),
            angularaxis=dict(gridcolor=GRID_COLOR, linecolor=GRID_COLOR, tickfont=dict(size=12, color="#e2e8f0")),
        ),
        legend=dict(orientation="h", yanchor="bottom", y=-0.16, xanchor="center", x=0.5, font=dict(size=11)),
        height=340,
    )
    return fig


def create_classification_distribution():
    np.random.seed(42)
    n_per = 25
    df = pd.DataFrame({
        'Hemoglobin': np.concatenate([
            np.random.normal(9.5, 1.4, n_per),
            np.random.normal(10.0, 0.9, n_per),
            np.random.normal(10.5, 0.9, n_per),
            np.random.normal(9.0, 1.1, n_per),
        ]),
        'MCV': np.concatenate([
            np.random.normal(70, 4.5, n_per),
            np.random.normal(75, 3.5, n_per),
            np.random.normal(88, 3.8, n_per),
            np.random.normal(105, 7.0, n_per),
        ]),
        'Jenis': (
            ['Mikrositik Hipokromik'] * n_per
            + ['Mikrositik Normokromik'] * n_per
            + ['Normositik Normokromik'] * n_per
            + ['Makrositik'] * n_per
        ),
    })
    return df


def create_scatter_plot_with_patient(df, patient_hb, patient_mcv, patient_type):
    fig = px.scatter(
        df,
        x='MCV',
        y='Hemoglobin',
        color='Jenis',
        color_discrete_map={
            'Mikrositik Hipokromik': '#f43f5e',
            'Mikrositik Normokromik': '#f59e0b',
            'Normositik Normokromik': '#38bdf8',
            'Makrositik': '#a78bfa',
        },
        opacity=0.82,
    )
    fig.update_traces(marker=dict(size=8))
    fig.add_scatter(
        x=[patient_mcv],
        y=[patient_hb],
        mode='markers',
        marker=dict(size=15, color='#22d3ee', symbol='diamond', line=dict(width=2, color='#ffffff')),
        name=f'Pasien ({patient_type})',
    )
    fig.add_hline(
        y=12.0,
        line_dash="dash",
        line_color="#22d3ee",
        line_width=1.4,
        annotation_text="Batas Normal Hb (12 g/dL)",
        annotation_position="top right",
        annotation_font=dict(color="#a5f3fc", size=11),
    )
    fig.add_vline(
        x=80,
        line_dash="dot",
        line_color="rgba(148,163,184,0.5)",
        annotation_text="MCV 80",
        annotation_position="bottom left",
        annotation_font=dict(color="#94a3b8", size=10),
    )
    fig.add_vline(
        x=96,
        line_dash="dot",
        line_color="rgba(148,163,184,0.5)",
        annotation_text="MCV 96",
        annotation_position="bottom right",
        annotation_font=dict(color="#94a3b8", size=10),
    )

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.55)",
        font=dict(family="Plus Jakarta Sans, Inter, sans-serif", color="#cbd5e1", size=12),
        margin=dict(l=54, r=24, t=24, b=96),
        xaxis=dict(title=dict(text="MCV (fL)", standoff=10), gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR),
        yaxis=dict(title=dict(text="Hemoglobin (g/dL)", standoff=10), gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR),
        legend=dict(
            title=dict(text=""),
            orientation="h",
            yanchor="top",
            y=-0.22,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=11, color="#cbd5e1"),
        ),
        height=470,
    )
    return fig


# ---------------------------------------------------------------------------
# Page Setup & Refined CSS
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Klasifikasi Anemia — Fuzzy Mamdani",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

      html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
      }

      .stApp {
        background:
          radial-gradient(ellipse 70% 45% at 50% -10%, rgba(34, 211, 238, 0.12), transparent 65%),
          #060d1f;
      }

      .block-container {
        padding-top: 4.2rem;
        padding-bottom: 3rem;
        max-width: 1120px;
      }

      [data-testid="stSidebar"] {
        background-color: #091224;
        border-right: 1px solid rgba(30, 41, 59, 0.9);
      }

      [data-testid="stHeader"] {
        background: rgba(6, 13, 31, 0.72);
        backdrop-filter: blur(12px);
      }

      .eyebrow {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: #22d3ee;
        margin-bottom: 0.35rem;
      }

      .hero-title {
        font-size: 2rem;
        font-weight: 700;
        letter-spacing: -0.025em;
        color: #f8fafc;
        margin: 0 0 0.4rem 0;
        line-height: 1.2;
      }

      .hero-sub {
        color: #94a3b8;
        font-size: 0.96rem;
        margin: 0 0 1.4rem 0;
        max-width: 680px;
      }

      .clinical-card {
        background: rgba(15, 23, 42, 0.68);
        border: 1px solid rgba(30, 41, 59, 0.95);
        border-radius: 14px;
        padding: 1.25rem 1.4rem;
        height: 100%;
      }

      .card-label {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.7rem;
        letter-spacing: 0.09em;
        text-transform: uppercase;
        color: #64748b;
        margin-bottom: 0.45rem;
      }

      .card-value {
        font-size: 1.45rem;
        font-weight: 700;
        color: #f8fafc;
        margin: 0;
        line-height: 1.25;
      }

      .card-meta {
        font-size: 0.82rem;
        color: #94a3b8;
        margin-top: 0.4rem;
      }

      .badge {
        display: inline-block;
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.02em;
        margin-top: 0.5rem;
      }

      .badge-normal { background: rgba(34, 211, 238, 0.14); color: #67e8f9; border: 1px solid rgba(34, 211, 238, 0.35); }
      .badge-ringan { background: rgba(245, 158, 11, 0.14); color: #fcd34d; border: 1px solid rgba(245, 158, 11, 0.35); }
      .badge-sedang { background: rgba(249, 115, 22, 0.14); color: #fdba74; border: 1px solid rgba(249, 115, 22, 0.35); }
      .badge-berat  { background: rgba(244, 63, 94, 0.15);  color: #fda4af; border: 1px solid rgba(244, 63, 94, 0.4); }

      .info-box {
        background: rgba(15, 23, 42, 0.58);
        border: 1px solid rgba(30, 41, 59, 0.95);
        border-radius: 14px;
        padding: 1.3rem 1.45rem;
      }

      .info-row-title {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #22d3ee;
        margin: 0 0 0.3rem 0;
      }

      .info-row-body {
        color: #cbd5e1;
        font-size: 0.9rem;
        line-height: 1.6;
        margin: 0 0 1rem 0;
      }

      .disclaimer-note {
        border-left: 3px solid #22d3ee;
        background: rgba(15, 23, 42, 0.55);
        padding: 0.85rem 1.1rem;
        border-radius: 0 10px 10px 0;
        color: #94a3b8;
        font-size: 0.82rem;
        line-height: 1.55;
        margin-top: 2rem;
      }

      /* Primary button styling */
      .stButton > button[kind="primary"] {
        background-color: #22d3ee;
        color: #020617;
        border: none;
        font-weight: 600;
        border-radius: 10px;
        padding: 0.55rem 1rem;
      }
      .stButton > button[kind="primary"]:hover {
        background-color: #67e8f9;
        color: #020617;
      }
      .stButton > button[kind="secondary"] {
        background-color: rgba(15, 23, 42, 0.8);
        color: #cbd5e1;
        border: 1px solid rgba(51, 65, 85, 0.9);
        border-radius: 10px;
        font-size: 0.8rem;
      }
      .stButton > button[kind="secondary"]:hover {
        border-color: rgba(34, 211, 238, 0.55);
        color: #a5f3fc;
      }

      /* Sidebar navigation buttons */
      [data-testid="stSidebar"] .stButton {
        margin-bottom: -0.35rem;
      }
      [data-testid="stSidebar"] .stButton > button {
        justify-content: flex-start;
        text-align: left;
        padding: 0.62rem 0.9rem;
        border-radius: 10px;
        font-size: 0.875rem;
        font-weight: 500;
        transition: all 0.18s ease;
      }
      [data-testid="stSidebar"] .stButton > button[kind="secondary"] {
        background: transparent;
        border: 1px solid transparent;
        color: #94a3b8;
      }
      [data-testid="stSidebar"] .stButton > button[kind="secondary"]:hover {
        background: rgba(30, 41, 59, 0.65);
        border-color: rgba(51, 65, 85, 0.7);
        color: #f1f5f9;
      }
      [data-testid="stSidebar"] .stButton > button[kind="primary"] {
        background: rgba(34, 211, 238, 0.14);
        border: 1px solid rgba(34, 211, 238, 0.38);
        color: #67e8f9;
        font-weight: 600;
        box-shadow: inset 3px 0 0 #22d3ee;
      }
      [data-testid="stSidebar"] .stButton > button[kind="primary"]:hover {
        background: rgba(34, 211, 238, 0.2);
        color: #a5f3fc;
      }

      .who-ref-card {
        background: rgba(15, 23, 42, 0.7);
        border: 1px solid rgba(30, 41, 59, 0.95);
        border-radius: 12px;
        padding: 0.9rem 1rem;
        font-size: 0.78rem;
      }
      .who-ref-row {
        display: flex;
        justify-content: space-between;
        padding: 0.28rem 0;
        color: #94a3b8;
        border-bottom: 1px solid rgba(30, 41, 59, 0.65);
      }
      .who-ref-row:last-child { border-bottom: none; padding-bottom: 0; }
      .who-ref-val {
        font-family: 'JetBrains Mono', monospace;
        color: #e2e8f0;
        font-size: 0.75rem;
      }

      .section-heading {
        font-size: 1.15rem;
        font-weight: 600;
        color: #f8fafc;
        margin: 0.25rem 0 0.2rem 0;
        letter-spacing: -0.015em;
      }
      .section-desc {
        font-size: 0.85rem;
        color: #94a3b8;
        margin: 0 0 0.85rem 0;
      }
      .chart-header {
        margin: 0.6rem 0 0.15rem 0;
      }
      .chart-title {
        font-size: 0.96rem;
        font-weight: 600;
        color: #f1f5f9;
        margin: 0;
      }
      .chart-sub {
        font-size: 0.78rem;
        color: #64748b;
        margin: 0.15rem 0 0 0;
      }
      .param-strip {
        display: flex;
        flex-wrap: wrap;
        gap: 0.6rem;
        margin: 0.25rem 0 1rem 0;
      }
      .param-pill {
        background: rgba(15, 23, 42, 0.75);
        border: 1px solid rgba(30, 41, 59, 0.95);
        border-radius: 999px;
        padding: 0.3rem 0.85rem;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.76rem;
        color: #cbd5e1;
      }
      .param-pill strong { color: #22d3ee; }
      .deg-row {
        margin-bottom: 0.75rem;
      }
      .deg-top {
        display: flex;
        justify-content: space-between;
        font-size: 0.82rem;
        color: #cbd5e1;
        margin-bottom: 0.28rem;
      }
      .deg-val {
        font-family: 'JetBrains Mono', monospace;
        color: #67e8f9;
      }
      .deg-track {
        height: 6px;
        border-radius: 999px;
        background: rgba(30, 41, 59, 0.9);
        overflow: hidden;
      }
      .deg-fill {
        height: 100%;
        border-radius: 999px;
        background: linear-gradient(90deg, #06b6d4, #22d3ee);
      }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Session defaults & Presets
# ---------------------------------------------------------------------------
PRESETS = {
    "Normal": (13.4, 88.0, 34.0),
    "Mikrositik Ringan": (11.2, 74.0, 30.2),
    "Normositik Sedang": (9.4, 86.0, 33.5),
    "Makrositik Berat": (7.4, 106.0, 34.5),
}

if 'hb_input' not in st.session_state:
    st.session_state.hb_input = 11.2
    st.session_state.mcv_input = 74.0
    st.session_state.mchc_input = 30.2

if 'active_section' not in st.session_state:
    st.session_state.active_section = "Input & Klasifikasi"


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
NAV_ITEMS = [
    ("Input & Klasifikasi", "01"),
    ("Visualisasi Fuzzy", "02"),
    ("Analisis Distribusi", "03"),
    ("Referensi Medis", "04"),
]

with st.sidebar:
    st.markdown('<div class="eyebrow">Hematologi · DSS</div>', unsafe_allow_html=True)
    st.markdown("### Klasifikasi Anemia")
    st.caption("Inferensi Fuzzy Mamdani berbasis parameter Hb, MCV, dan MCHC.")
    st.divider()

    st.markdown('<div class="card-label" style="margin-bottom:0.6rem;">Navigasi</div>', unsafe_allow_html=True)
    for label, num in NAV_ITEMS:
        is_active = st.session_state.active_section == label
        if st.button(
            f"{num}  ·  {label}",
            key=f"nav_{label}",
            type="primary" if is_active else "secondary",
            use_container_width=True,
        ):
            st.session_state.active_section = label
            st.rerun()

    section = st.session_state.active_section

    st.divider()
    st.markdown(
        """
        <div class="who-ref-card">
            <div class="card-label" style="margin-bottom:0.5rem;">Rentang Rujukan WHO</div>
            <div class="who-ref-row"><span>Hemoglobin</span><span class="who-ref-val">12.0 – 16.0 g/dL</span></div>
            <div class="who-ref-row"><span>MCV</span><span class="who-ref-val">80 – 96 fL</span></div>
            <div class="who-ref-row"><span>MCHC</span><span class="who-ref-val">32 – 36 g/dL</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown('<div class="eyebrow">Sistem Pendukung Keputusan · Logika Fuzzy Mamdani</div>', unsafe_allow_html=True)
st.markdown('<h1 class="hero-title">Klasifikasi Jenis &amp; Keparahan Anemia</h1>', unsafe_allow_html=True)
st.markdown(
    '<p class="hero-sub">Analisis morfologi sel darah merah dan derajat keparahan anemia secara interaktif berdasarkan nilai Hemoglobin (Hb), MCV, dan MCHC.</p>',
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Section 1: Input & Klasifikasi
# ---------------------------------------------------------------------------
if section == "Input & Klasifikasi":
    st.markdown('<div class="card-label">Contoh Kasus Cepat</div>', unsafe_allow_html=True)
    pcols = st.columns(len(PRESETS))
    for col, (label, vals) in zip(pcols, PRESETS.items()):
        if col.button(label, use_container_width=True):
            st.session_state.hb_input, st.session_state.mcv_input, st.session_state.mchc_input = vals
            st.rerun()

    st.markdown("")
    col1, col2, col3 = st.columns(3)
    with col1:
        hb = st.number_input("Hemoglobin (g/dL)", min_value=5.0, max_value=20.0, step=0.1, key="hb_input")
    with col2:
        mcv = st.number_input("MCV (fL)", min_value=50.0, max_value=120.0, step=0.1, key="mcv_input")
    with col3:
        mchc = st.number_input("MCHC (g/dL)", min_value=25.0, max_value=40.0, step=0.1, key="mchc_input")

    # Hitung otomatis agar tampilan langsung informatif tanpa halaman kosong
    result = klasifikasi_anemia(hb, mcv, mchc)
    if result[0] and result[1]:
        jenis_anemia, tingkat_keparahan, membership_data = result
        st.session_state['results'] = result
        st.session_state['input_values'] = (hb, mcv, mchc)

        badge_cls = {
            "Normal": "badge-normal",
            "Ringan": "badge-ringan",
            "Sedang": "badge-sedang",
            "Berat": "badge-berat",
        }.get(tingkat_keparahan, "badge-normal")

        status_text = "Tidak Terindikasi Anemia" if tingkat_keparahan == "Normal" else f"Anemia {tingkat_keparahan}"
        delta_hb = hb - 12.0
        delta_desc = "di atas batas normal (12.0 g/dL)" if delta_hb >= 0 else "di bawah batas normal (12.0 g/dL)"

        st.markdown("")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(
                f"""
                <div class="clinical-card">
                    <div class="card-label">Tingkat Keparahan</div>
                    <p class="card-value">{status_text}</p>
                    <span class="badge {badge_cls}">Skor Fuzzy: {membership_data['tingkat_val']:.2f} / 10</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                f"""
                <div class="clinical-card">
                    <div class="card-label">Klasifikasi Morfologi</div>
                    <p class="card-value">{jenis_anemia}</p>
                    <div class="card-meta">MCV {mcv:.1f} fL · MCHC {mchc:.1f} g/dL</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c3:
            st.markdown(
                f"""
                <div class="clinical-card">
                    <div class="card-label">Kadar Hemoglobin</div>
                    <p class="card-value">{hb:.1f} <span style="font-size:0.95rem; font-weight:500; color:#94a3b8;">g/dL</span></p>
                    <div class="card-meta">{delta_hb:+.1f} g/dL {delta_desc}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("")
        left, right = st.columns([1.15, 1])

        with left:
            st.markdown("#### Profil Parameter terhadap Batas Normal")
            radar_fig = create_result_radar_chart(hb, mcv, mchc)
            st.plotly_chart(radar_fig, use_container_width=True)

        with right:
            st.markdown("#### Interpretasi Klinis")
            interpretasi = {
                "Mikrositik Hipokromik": {
                    "deskripsi": "Eritrosit berukuran kecil dengan kadar hemoglobin rendah (MCV < 80 fL, MCHC < 32 g/dL).",
                    "penyebab": "Defisiensi zat besi, talasemia, atau anemia sideroblastik.",
                    "tindakan": "Feritin serum, besi serum, TIBC, dan saturasi transferin.",
                },
                "Mikrositik Normokromik": {
                    "deskripsi": "Eritrosit berukuran kecil dengan warna/konsentrasi Hb normal (MCV < 80 fL, MCHC normal).",
                    "penyebab": "Anemia penyakit kronis stadium awal atau talasemia minor.",
                    "tindakan": "Feritin serum, CRP, dan laju endap darah (LED).",
                },
                "Normositik Normokromik": {
                    "deskripsi": "Ukuran dan konsentrasi hemoglobin eritrosit berada dalam rentang normal (MCV 80–96 fL, MCHC 32–36 g/dL).",
                    "penyebab": "Anemia penyakit kronis, perdarahan akut, atau gangguan sumsum tulang.",
                    "tindakan": "Hitung retikulosit, fungsi ginjal, LED, dan evaluasi sumber perdarahan.",
                },
                "Makrositik": {
                    "deskripsi": "Eritrosit berukuran lebih besar dari normal (MCV > 96 fL).",
                    "penyebab": "Defisiensi vitamin B12, defisiensi asam folat, hipotiroidisme, atau gangguan hati.",
                    "tindakan": "Kadar vitamin B12, asam folat, TSH, dan tes fungsi hati.",
                },
            }

            if tingkat_keparahan == "Normal":
                st.markdown(
                    """
                    <div class="info-box">
                        <div class="info-row-title">Status Hematologi</div>
                        <p class="info-row-body">Nilai Hemoglobin berada dalam batas normal (≥ 12.0 g/dL). Pola morfologi sel darah merah tercatat sebagai <strong>{}</strong>.</p>
                        <div class="info-row-title">Saran Umum</div>
                        <p class="info-row-body" style="margin-bottom:0;">Pertahankan pola makan seimbang dengan asupan zat besi, vitamin B12, dan asam folat yang cukup serta pemeriksaan berkala bila muncul keluhan.</p>
                    </div>
                    """.format(jenis_anemia),
                    unsafe_allow_html=True,
                )
            else:
                info = interpretasi[jenis_anemia]
                rekomendasi = {
                    "Ringan": "Pemantauan berkala dan evaluasi asupan nutrisi bersama tenaga kesehatan.",
                    "Sedang": "Evaluasi klinis lanjutan oleh dokter untuk menentukan terapi penyebab dasar.",
                    "Berat": "Disarankan segera berkonsultasi ke dokter atau spesialis hematologi.",
                }.get(tingkat_keparahan, "Konsultasi dengan tenaga medis.")

                st.markdown(
                    f"""
                    <div class="info-box">
                        <div class="info-row-title">Karakteristik Morfologi</div>
                        <p class="info-row-body">{info['deskripsi']}</p>
                        <div class="info-row-title">Kemungkinan Penyebab</div>
                        <p class="info-row-body">{info['penyebab']}</p>
                        <div class="info-row-title">Pemeriksaan Penunjang</div>
                        <p class="info-row-body">{info['tindakan']}</p>
                        <div class="info-row-title">Rekomendasi Tindak Lanjut</div>
                        <p class="info-row-body" style="margin-bottom:0;">{rekomendasi}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


# ---------------------------------------------------------------------------
# Section 2: Visualisasi Fuzzy
# ---------------------------------------------------------------------------
elif section == "Visualisasi Fuzzy":
    hb, mcv, mchc = st.session_state.get('input_values', (st.session_state.hb_input, st.session_state.mcv_input, st.session_state.mchc_input))
    if 'results' not in st.session_state:
        st.session_state['results'] = klasifikasi_anemia(hb, mcv, mchc)
        st.session_state['input_values'] = (hb, mcv, mchc)

    jenis_anemia, tingkat_keparahan, membership_data = st.session_state['results']

    st.markdown('<h2 class="section-heading">Visualisasi Fungsi Keanggotaan Fuzzy</h2>', unsafe_allow_html=True)
    st.markdown(
        f"""
        <div class="param-strip">
            <span class="param-pill">Hb: <strong>{hb:.1f} g/dL</strong></span>
            <span class="param-pill">MCV: <strong>{mcv:.1f} fL</strong></span>
            <span class="param-pill">MCHC: <strong>{mchc:.1f} g/dL</strong></span>
            <span class="param-pill">Hasil: <strong>{jenis_anemia} ({tingkat_keparahan})</strong></span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab1, tab2, tab3 = st.tabs(["Variabel Input", "Variabel Output", "Derajat Aktivasi"])

    with tab1:
        st.markdown(
            '<div class="chart-header"><p class="chart-title">Fungsi Keanggotaan — Hemoglobin (g/dL)</p><p class="chart-sub">Menentukan derajat keparahan anemia (Berat, Sedang, Ringan, Normal)</p></div>',
            unsafe_allow_html=True,
        )
        st.plotly_chart(create_membership_plot(membership_data['hb'], "Hemoglobin (g/dL)", hb), use_container_width=True)

        c1, c2 = st.columns(2, gap="large")
        with c1:
            st.markdown(
                '<div class="chart-header"><p class="chart-title">Fungsi Keanggotaan — MCV (fL)</p><p class="chart-sub">Klasifikasi ukuran eritrosit (Rendah, Normal, Tinggi)</p></div>',
                unsafe_allow_html=True,
            )
            st.plotly_chart(create_membership_plot(membership_data['mcv'], "MCV (fL)", mcv), use_container_width=True)
        with c2:
            st.markdown(
                '<div class="chart-header"><p class="chart-title">Fungsi Keanggotaan — MCHC (g/dL)</p><p class="chart-sub">Konsentrasi hemoglobin eritrosit (Rendah, Normal, Tinggi)</p></div>',
                unsafe_allow_html=True,
            )
            st.plotly_chart(create_membership_plot(membership_data['mchc'], "MCHC (g/dL)", mchc), use_container_width=True)

    with tab2:
        c1, c2 = st.columns(2, gap="large")
        with c1:
            st.markdown(
                f'<div class="chart-header"><p class="chart-title">Output — Jenis Anemia</p><p class="chart-sub">Nilai defuzzifikasi: {membership_data["jenis_val"]:.2f} ({jenis_anemia})</p></div>',
                unsafe_allow_html=True,
            )
            st.plotly_chart(create_membership_plot(membership_data['jenis'], "Skor Jenis Anemia", membership_data['jenis_val']), use_container_width=True)
        with c2:
            st.markdown(
                f'<div class="chart-header"><p class="chart-title">Output — Tingkat Keparahan</p><p class="chart-sub">Nilai defuzzifikasi: {membership_data["tingkat_val"]:.2f} ({tingkat_keparahan})</p></div>',
                unsafe_allow_html=True,
            )
            st.plotly_chart(create_membership_plot(membership_data['tingkat'], "Skor Keparahan", membership_data['tingkat_val']), use_container_width=True)

    with tab3:
        st.markdown('<p class="section-desc">Nilai derajat keanggotaan (0.000 – 1.000) untuk masing-masing himpunan fuzzy berdasarkan input saat ini.</p>', unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3, gap="medium")

        def render_degree_card(col, title, var_obj, current):
            rows_html = ""
            for label, mf in var_obj.terms.items():
                deg = float(fuzz.interp_membership(var_obj.universe, mf.mf, current))
                pct = max(0, min(100, deg * 100))
                rows_html += (
                    f'<div class="deg-row">'
                    f'<div class="deg-top"><span>{label.capitalize()}</span><span class="deg-val">{deg:.3f}</span></div>'
                    f'<div class="deg-track"><div class="deg-fill" style="width:{pct:.1f}%"></div></div>'
                    f'</div>'
                )
            with col:
                st.markdown(
                    f'<div class="clinical-card"><div class="card-label" style="margin-bottom:0.9rem;">{title}</div>{rows_html}</div>',
                    unsafe_allow_html=True,
                )

        render_degree_card(c1, f"Hemoglobin ({hb:.1f} g/dL)", membership_data['hb'], hb)
        render_degree_card(c2, f"MCV ({mcv:.1f} fL)", membership_data['mcv'], mcv)
        render_degree_card(c3, f"MCHC ({mchc:.1f} g/dL)", membership_data['mchc'], mchc)


# ---------------------------------------------------------------------------
# Section 3: Analisis Distribusi
# ---------------------------------------------------------------------------
elif section == "Analisis Distribusi":
    hb, mcv, mchc = st.session_state.get('input_values', (st.session_state.hb_input, st.session_state.mcv_input, st.session_state.mchc_input))
    if 'results' not in st.session_state:
        st.session_state['results'] = klasifikasi_anemia(hb, mcv, mchc)
        st.session_state['input_values'] = (hb, mcv, mchc)

    jenis_anemia, tingkat_keparahan, _ = st.session_state['results']
    df_sample = create_classification_distribution()

    st.markdown('<h2 class="section-heading">Analisis Distribusi Pola Anemia</h2>', unsafe_allow_html=True)
    st.markdown(
        '<p class="section-desc">Perbandingan posisi nilai Hb dan MCV pasien (penanda berlian cyan) terhadap 100 sampel simulasi empat kategori anemia.</p>',
        unsafe_allow_html=True,
    )

    st.plotly_chart(create_scatter_plot_with_patient(df_sample, hb, mcv, jenis_anemia), use_container_width=True)

    st.markdown("")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown(
            '<div class="chart-header"><p class="chart-title">Ringkasan Statistik Simulasi</p><p class="chart-sub">Rata-rata dan standar deviasi per kategori morfologi</p></div>',
            unsafe_allow_html=True,
        )
        stats_df = df_sample.groupby('Jenis').agg(
            **{
                'Rata-rata Hb': ('Hemoglobin', 'mean'),
                'SD Hb': ('Hemoglobin', 'std'),
                'Rata-rata MCV': ('MCV', 'mean'),
                'SD MCV': ('MCV', 'std'),
            }
        ).round(2)
        st.dataframe(stats_df, use_container_width=True)

    with c2:
        st.markdown(
            '<div class="chart-header"><p class="chart-title">Status Parameter Pasien</p><p class="chart-sub">Evaluasi terhadap rentang normal WHO</p></div>',
            unsafe_allow_html=True,
        )
        patient_df = pd.DataFrame({
            'Parameter': ['Hemoglobin (g/dL)', 'MCV (fL)', 'MCHC (g/dL)'],
            'Nilai': [hb, mcv, mchc],
            'Rentang Normal': ['12.0 – 16.0', '80.0 – 96.0', '32.0 – 36.0'],
            'Status': [
                'Normal' if 12.0 <= hb <= 16.0 else ('Rendah' if hb < 12.0 else 'Tinggi'),
                'Normal' if 80 <= mcv <= 96 else ('Rendah' if mcv < 80 else 'Tinggi'),
                'Normal' if 32 <= mchc <= 36 else ('Rendah' if mchc < 32 else 'Tinggi'),
            ],
        })
        st.dataframe(patient_df, use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# Section 4: Referensi Medis
# ---------------------------------------------------------------------------
elif section == "Referensi Medis":
    tab1, tab2, tab3, tab4 = st.tabs(["Nilai Normal", "Jenis Anemia", "Pendekatan Klinis", "Tentang Sistem"])

    with tab1:
        st.markdown(
            """
            #### Nilai Referensi Normal (Dewasa, Non-Hamil)

            | Parameter | Rentang Normal | Satuan |
            |---|---|---|
            | **Hemoglobin (Hb)** | 12.0 – 16.0 | g/dL |
            | **MCV** | 80 – 96 | fL |
            | **MCHC** | 32 – 36 | g/dL |

            #### Klasifikasi Keparahan WHO
            | Tingkat Keparahan | Kadar Hemoglobin (g/dL) |
            |---|---|
            | **Normal** | ≥ 12.0 |
            | **Ringan** | 11.0 – 11.9 |
            | **Sedang** | 8.0 – 10.9 |
            | **Berat** | < 8.0 |
            """
        )

    with tab2:
        st.markdown(
            """
            #### Klasifikasi Morfologis Berdasarkan MCV & MCHC

            1. **Mikrositik Hipokromik** *(MCV < 80 fL, MCHC < 32 g/dL)* — umum pada defisiensi zat besi, talasemia, dan anemia sideroblastik.
            2. **Mikrositik Normokromik** *(MCV < 80 fL, MCHC normal)* — dapat ditemukan pada anemia penyakit kronis stadium awal atau talasemia minor.
            3. **Normositik Normokromik** *(MCV 80–96 fL, MCHC 32–36 g/dL)* — umum pada penyakit kronis, perdarahan akut, hemolisis, atau gangguan sumsum tulang.
            4. **Makrositik** *(MCV > 96 fL)* — berkaitan dengan defisiensi vitamin B12, asam folat, gangguan hati, atau hipotiroidisme.
            """
        )

    with tab3:
        st.markdown(
            """
            #### Pemeriksaan Penunjang Lanjutan

            | Jenis Anemia | Pemeriksaan yang Umum Dilakukan |
            |---|---|
            | **Mikrositik Hipokromik** | Feritin, TIBC, saturasi transferin, elektroforesis Hb |
            | **Mikrositik Normokromik** | Feritin, CRP, laju endap darah (LED) |
            | **Normositik Normokromik** | Retikulosit, LDH, bilirubin, fungsi ginjal, tes Coombs |
            | **Makrositik** | Vitamin B12, asam folat, TSH, fungsi hati |
            """
        )

    with tab4:
        st.markdown(
            """
            #### Metodologi Sistem

            - **Metode**: Fuzzy Inference System Mamdani (`scikit-fuzzy`)
            - **Variabel Input**: Hemoglobin (Hb), MCV, dan MCHC
            - **Variabel Output**: Klasifikasi morfologi jenis anemia dan tingkat keparahan
            - **Basis Pengetahuan**: 8 aturan inferensi fuzzy mengacu pada pedoman WHO dan literatur hematologi

            *Dikembangkan oleh Muhammad Arief Prasmari, S.Kom. — [prasmari.my.id](https://prasmari.my.id)*
            """
        )


# ---------------------------------------------------------------------------
# Subtle Disclaimer Footer
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="disclaimer-note">
        <strong>Catatan Edukatif:</strong> Aplikasi ini dibuat untuk simulasi dan pembelajaran metode Fuzzy Mamdani, bukan pengganti diagnosis medis profesional. Konsultasikan hasil pemeriksaan laboratorium Anda dengan dokter atau tenaga kesehatan berwenang.
    </div>
    """,
    unsafe_allow_html=True,
)
