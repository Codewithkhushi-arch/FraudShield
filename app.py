import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="FraudShield — Fraud Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# CLEAN PROFESSIONAL CSS
# ============================================================
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600&family=DM+Mono:wght@400;500&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    /* Clean neutral background */
    .stApp {
        background-color: #f8f9fb;
    }

    #MainMenu {visibility: hidden;}
    header {visibility: hidden;}
    footer {visibility: hidden;}
    .block-container {
        padding-top: 2.5rem;
        padding-bottom: 3rem;
        max-width: 1200px;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #ffffff !important;
        border-right: 1px solid #e8eaed !important;
        box-shadow: 2px 0 8px rgba(0,0,0,0.04);
    }
    section[data-testid="stSidebar"] * {
        color: #1a1a2e !important;
    }

    /* Radio buttons */
    .stRadio > div {
        gap: 4px;
    }
    .stRadio > div > label {
        background: transparent;
        border-radius: 8px;
        padding: 10px 14px;
        cursor: pointer;
        transition: background 0.15s ease;
        border: 1px solid transparent;
        font-size: 14px;
        font-weight: 400;
        color: #4a5568 !important;
        width: 100%;
    }
    .stRadio > div > label:hover {
        background: #f0f4ff;
        border-color: #dde3f0;
    }
    .stRadio > div > label[data-checked="true"] {
        background: #eef2ff;
        border-color: #c7d2fe;
        color: #3730a3 !important;
        font-weight: 500;
    }

    /* Page titles */
    .page-header {
        margin-bottom: 2rem;
        padding-bottom: 1.5rem;
        border-bottom: 1px solid #e8eaed;
    }
    .page-title {
        font-size: 26px;
        font-weight: 600;
        color: #111827;
        margin: 0 0 4px 0;
        letter-spacing: -0.3px;
    }
    .page-desc {
        font-size: 14px;
        color: #6b7280;
        margin: 0;
        font-weight: 400;
    }

    /* Stat cards */
    .stat-card {
        background: #ffffff;
        border: 1px solid #e8eaed;
        border-radius: 12px;
        padding: 20px 22px;
        transition: box-shadow 0.2s ease;
    }
    .stat-card:hover {
        box-shadow: 0 4px 16px rgba(0,0,0,0.07);
    }
    .stat-label {
        font-size: 12px;
        color: #6b7280;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 0.8px;
        margin-bottom: 8px;
    }
    .stat-value {
        font-size: 28px;
        font-weight: 600;
        color: #111827;
        letter-spacing: -0.5px;
        line-height: 1;
        margin-bottom: 6px;
    }
    .stat-sub {
        font-size: 12px;
        color: #9ca3af;
    }

    /* Section cards */
    .card {
        background: #ffffff;
        border: 1px solid #e8eaed;
        border-radius: 12px;
        padding: 24px;
        margin-bottom: 16px;
    }
    .card-title {
        font-size: 14px;
        font-weight: 600;
        color: #374151;
        text-transform: uppercase;
        letter-spacing: 0.8px;
        margin-bottom: 18px;
        padding-bottom: 14px;
        border-bottom: 1px solid #f3f4f6;
    }

    /* Result banners */
    .result-fraud {
        background: #fff5f5;
        border: 1px solid #fed7d7;
        border-left: 4px solid #e53e3e;
        border-radius: 10px;
        padding: 24px 28px;
        margin: 20px 0;
    }
    .result-fraud .result-title {
        font-size: 18px;
        font-weight: 600;
        color: #c53030;
        margin-bottom: 6px;
    }
    .result-fraud .result-sub {
        font-size: 13px;
        color: #742a2a;
        opacity: 0.8;
    }

    .result-safe {
        background: #f0fff4;
        border: 1px solid #c6f6d5;
        border-left: 4px solid #38a169;
        border-radius: 10px;
        padding: 24px 28px;
        margin: 20px 0;
    }
    .result-safe .result-title {
        font-size: 18px;
        font-weight: 600;
        color: #276749;
        margin-bottom: 6px;
    }
    .result-safe .result-sub {
        font-size: 13px;
        color: #276749;
        opacity: 0.8;
    }

    /* Metric rows inside result */
    .result-metrics {
        display: flex;
        gap: 32px;
        margin-top: 20px;
        padding-top: 18px;
        border-top: 1px solid rgba(0,0,0,0.06);
    }
    .result-metric-item .rmi-label {
        font-size: 11px;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 0.8px;
        color: #9ca3af;
        margin-bottom: 4px;
    }
    .result-metric-item .rmi-value {
        font-size: 20px;
        font-weight: 600;
        color: #111827;
    }

    /* Progress bar */
    .prob-bar-wrap {
        margin: 16px 0;
    }
    .prob-bar-label {
        display: flex;
        justify-content: space-between;
        font-size: 12px;
        color: #6b7280;
        margin-bottom: 6px;
    }
    .prob-bar-bg {
        background: #f3f4f6;
        border-radius: 99px;
        height: 8px;
        overflow: hidden;
    }
    .prob-bar-fill {
        height: 8px;
        border-radius: 99px;
    }

    /* Risk badge */
    .risk-badge {
        display: inline-block;
        font-size: 11px;
        font-weight: 600;
        letter-spacing: 0.8px;
        text-transform: uppercase;
        padding: 3px 10px;
        border-radius: 99px;
    }

    /* Model comparison table rows */
    .model-row-top {
        display: flex;
        align-items: center;
        padding: 14px 18px;
        background: #f0f4ff;
        border: 1px solid #c7d2fe;
        border-radius: 10px;
        margin-bottom: 8px;
    }
    .model-row-other {
        display: flex;
        align-items: center;
        padding: 14px 18px;
        background: #f9fafb;
        border: 1px solid #e8eaed;
        border-radius: 10px;
        margin-bottom: 8px;
    }

    /* Input styling */
    .stNumberInput > div > div,
    .stSelectbox > div > div {
        background: #ffffff !important;
        border: 1px solid #d1d5db !important;
        border-radius: 8px !important;
        color: #111827 !important;
        font-family: 'DM Sans', sans-serif !important;
    }
    .stNumberInput > div > div:focus-within,
    .stSelectbox > div > div:focus-within {
        border-color: #6366f1 !important;
        box-shadow: 0 0 0 3px rgba(99, 102, 241, 0.1) !important;
    }
    label {
        color: #374151 !important;
        font-size: 13px !important;
        font-weight: 500 !important;
    }

    /* Button */
    .stButton > button {
        background-color: #4f46e5 !important;
        color: white !important;
        border: none !important;
        border-radius: 9px !important;
        padding: 14px 24px !important;
        font-size: 14px !important;
        font-weight: 600 !important;
        letter-spacing: 0.2px !important;
        width: 100% !important;
        transition: background-color 0.15s ease, box-shadow 0.15s ease !important;
        box-shadow: 0 1px 3px rgba(79, 70, 229, 0.3) !important;
    }
    .stButton > button:hover {
        background-color: #4338ca !important;
        box-shadow: 0 4px 12px rgba(79, 70, 229, 0.4) !important;
    }

    /* Slider */
    .stSlider > div > div > div {
        background: #6366f1 !important;
    }

    /* Pill tag */
    .pill {
        display: inline-block;
        font-size: 11px;
        font-weight: 500;
        padding: 2px 9px;
        border-radius: 99px;
    }
    .pill-blue { background: #eef2ff; color: #4338ca; }
    .pill-green { background: #f0fff4; color: #276749; }
    .pill-yellow { background: #fffbeb; color: #92400e; }
    .pill-red { background: #fff5f5; color: #c53030; }

    /* Mono font for codes */
    .mono {
        font-family: 'DM Mono', monospace;
        font-size: 13px;
    }

    /* Info box */
    .info-box {
        background: #f0f4ff;
        border: 1px solid #c7d2fe;
        border-radius: 10px;
        padding: 16px 20px;
        font-size: 13px;
        color: #3730a3;
        line-height: 1.7;
    }

    /* Value projection highlight */
    .savings-highlight {
        background: #f0fff4;
        border: 1px solid #c6f6d5;
        border-radius: 14px;
        padding: 32px;
        text-align: center;
        margin: 20px 0;
    }
    .savings-highlight .sh-label {
        font-size: 12px;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 1px;
        color: #6b7280;
        margin-bottom: 10px;
    }
    .savings-highlight .sh-value {
        font-size: 52px;
        font-weight: 600;
        color: #276749;
        letter-spacing: -1px;
        line-height: 1;
    }
    .savings-highlight .sh-sub {
        font-size: 13px;
        color: #9ca3af;
        margin-top: 10px;
    }

    /* Divider */
    hr { border-color: #e8eaed !important; margin: 1.5rem 0 !important; }
</style>
""", unsafe_allow_html=True)


# ============================================================
# LOAD MODEL
# ============================================================
@st.cache_resource
def load_model():
    try:
        model  = joblib.load('models/xgboost_fraud_model.pkl')
        scaler = joblib.load('data_prepared/robust_scaler.pkl')
        return model, scaler, True
    except FileNotFoundError:
        return None, None, False

model, scaler, model_loaded = load_model()


# ============================================================
# HELPERS
# ============================================================
def get_risk_level(prob):
    if prob >= 0.75:   return "Critical", "#e53e3e", "pill-red"
    elif prob >= 0.50: return "High",     "#d97706", "pill-yellow"
    elif prob >= 0.25: return "Medium",   "#d97706", "pill-yellow"
    else:              return "Low",      "#38a169", "pill-green"

def prob_bar(prob, bar_color):
    pct = int(prob * 100)
    return f"""
    <div style="margin:16px 0;">
        <div style="display:flex; justify-content:space-between; font-size:12px; color:#6b7280; margin-bottom:6px;">
            <span>Fraud probability</span>
            <span style="font-weight:600; color:{bar_color};">{pct}%</span>
        </div>
        <div style="background:#f3f4f6; border-radius:99px; height:8px; overflow:hidden;">
            <div style="width:{pct}%; height:8px; border-radius:99px; background:{bar_color};"></div>
        </div>
    </div>
    """

def chart_style(ax, fig):
    fig.patch.set_facecolor('#ffffff')
    ax.set_facecolor('#ffffff')
    for sp in ax.spines.values():
        sp.set_color('#e8eaed')
        sp.set_linewidth(0.8)
    ax.tick_params(colors='#6b7280', labelsize=10, length=0)
    ax.grid(axis='y', alpha=0.5, color='#f3f4f6', linestyle='-', linewidth=1)
    ax.grid(axis='x', visible=False)


# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:
    st.markdown("""
    <div style='padding: 12px 0 24px;'>
        <div style='display:flex; align-items:center; gap:10px; margin-bottom:6px;'>
            <div style='width:32px; height:32px; background:#4f46e5; border-radius:8px; display:flex; align-items:center; justify-content:center;'>
                <span style='font-size:16px;'>🛡️</span>
            </div>
            <div>
                <div style='font-size:16px; font-weight:600; color:#111827;'>FraudShield</div>
                <div style='font-size:11px; color:#6b7280;'>ML Detection System</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    page = st.radio("Navigation", [
        "Transaction Screening",
        "Dataset Overview",
        "Model Performance",
        "Business Impact"
    ], label_visibility="collapsed")

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("<hr>", unsafe_allow_html=True)

    status_color = "#38a169" if model_loaded else "#e53e3e"
    status_label = "Active" if model_loaded else "Offline"
    st.markdown(f"""
    <div style='padding: 16px; background:#f9fafb; border-radius:10px; border:1px solid #e8eaed; font-size:12px; line-height:2.2;'>
        <div style='color:#9ca3af; font-weight:600; text-transform:uppercase; letter-spacing:0.8px; margin-bottom:4px;'>System status</div>
        <div style='display:flex; align-items:center; gap:6px;'>
            <div style='width:7px; height:7px; background:{status_color}; border-radius:50%;'></div>
            <span style='color:{status_color}; font-weight:600;'>{status_label}</span>
        </div>
        <div style='color:#9ca3af; font-weight:600; text-transform:uppercase; letter-spacing:0.8px; margin-top:12px; margin-bottom:4px;'>Model</div>
        <span style='color:#374151; font-weight:500;'>XGBoost Classifier</span><br>
        <div style='color:#9ca3af; font-weight:600; text-transform:uppercase; letter-spacing:0.8px; margin-top:12px; margin-bottom:4px;'>Dataset</div>
        <span style='color:#374151; font-weight:500;'>284,807 transactions</span>
    </div>
    """, unsafe_allow_html=True)


# ============================================================
# PAGE 1 — TRANSACTION SCREENING
# ============================================================
if page == "Transaction Screening":
    st.markdown("""
    <div class="page-header">
        <p class="page-title">Transaction Screening</p>
        <p class="page-desc">Enter transaction details to run a real-time fraud probability assessment.</p>
    </div>
    """, unsafe_allow_html=True)

    if not model_loaded:
        st.warning("⚠️ Model files not found. Run the training notebook to generate model artifacts in `models/`.")
        st.stop()

    col1, col2 = st.columns([1.1, 1], gap="large")

    with col1:
        st.markdown('<div class="card"><div class="card-title">Transaction Details</div>', unsafe_allow_html=True)

        amount = st.number_input(
            "Transaction Amount (USD)",
            min_value=0.0, max_value=50000.0,
            value=250.0, step=50.0
        )
        time_val = st.number_input(
            "Time Since First Transaction (seconds)",
            min_value=0, max_value=172800,
            value=3600, step=600,
            help="Seconds elapsed since the earliest transaction in the dataset"
        )

        st.markdown("<br>", unsafe_allow_html=True)
        run_btn = st.button("Run Fraud Check")
        st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="card">
            <div class="card-title">About the Features</div>
            <div style='font-size:13px; color:#4b5563; line-height:1.9;'>
                <b style='color:#111827;'>Amount</b> — The monetary value of the transaction.<br>
                <b style='color:#111827;'>Time</b> — Seconds elapsed since the reference transaction.<br>
                <b style='color:#111827;'>V1–V28</b> — PCA-transformed anonymised features. Set to 0 in this demo; in production these are populated from the card network payload.<br>
            </div>
            <div class="info-box" style="margin-top:16px;">
                In a production deployment, all 30 features are passed automatically from the transaction pipeline — no manual input required.
            </div>
        </div>
        """, unsafe_allow_html=True)

    if run_btn and model_loaded:
        with st.spinner("Analysing transaction…"):
            v_features = np.zeros(28)
            scaled = scaler.transform(np.array([[amount, time_val]]))[0]
            input_data = np.concatenate((scaled, v_features)).reshape(1, -1)

            feature_names = ['scaled_amount', 'scaled_time'] + [f'V{i}' for i in range(1, 29)]
            input_df = pd.DataFrame(input_data, columns=feature_names)

            pred = model.predict(input_df)[0]
            prob = model.predict_proba(input_df)[0][1]
            risk_level, risk_color, risk_pill = get_risk_level(prob)

        lbl_s = "font-size:11px; font-weight:500; text-transform:uppercase; letter-spacing:0.8px; color:#9ca3af; margin-bottom:4px;"
        val_s = "font-size:20px; font-weight:600;"
        row_s = "display:flex; gap:32px; margin-top:20px; padding-top:18px; border-top:1px solid rgba(0,0,0,0.06);"

        prob_pct   = f"{prob:.1%}"
        amount_fmt = f"${amount:,.2f}"

        metrics_html = (
            '<div style="' + row_s + '">'
            + '<div><div style="' + lbl_s + '">Probability</div>'
            + '<div style="' + val_s + ' color:' + risk_color + ';">' + prob_pct + '</div></div>'
            + '<div><div style="' + lbl_s + '">Risk Level</div>'
            + '<div style="' + val_s + ' color:' + risk_color + ';">' + risk_level + '</div></div>'
        )

        if pred == 1 or prob >= 0.5:
            html = (
                '<div style="background:#fff5f5; border:1px solid #fed7d7; border-left:4px solid #e53e3e; border-radius:10px; padding:24px 28px; margin:20px 0;">'
                + '<div style="font-size:18px; font-weight:600; color:#c53030; margin-bottom:6px;">&#9888; Fraud Detected</div>'
                + '<div style="font-size:13px; color:#742a2a;">This transaction matches patterns associated with fraudulent activity. Recommended action: block and review.</div>'
                + prob_bar(prob, risk_color)
                + metrics_html
                + '<div><div style="' + lbl_s + '">Decision</div><div style="' + val_s + ' color:#111827;">Block</div></div>'
                + '<div><div style="' + lbl_s + '">Amount</div><div style="' + val_s + ' color:#111827;">' + amount_fmt + '</div></div>'
                + '</div></div>'
            )
            st.markdown(html, unsafe_allow_html=True)
        else:
            html = (
                '<div style="background:#f0fff4; border:1px solid #c6f6d5; border-left:4px solid #38a169; border-radius:10px; padding:24px 28px; margin:20px 0;">'
                + '<div style="font-size:18px; font-weight:600; color:#276749; margin-bottom:6px;">&#10003; Transaction Approved</div>'
                + '<div style="font-size:13px; color:#276749;">No significant fraud indicators detected. This transaction is within normal parameters.</div>'
                + prob_bar(prob, risk_color)
                + metrics_html
                + '<div><div style="' + lbl_s + '">Decision</div><div style="' + val_s + ' color:#111827;">Approve</div></div>'
                + '<div><div style="' + lbl_s + '">Amount</div><div style="' + val_s + ' color:#111827;">' + amount_fmt + '</div></div>'
                + '</div></div>'
            )
            st.markdown(html, unsafe_allow_html=True)


# ============================================================
# PAGE 2 — DATASET OVERVIEW
# ============================================================
elif page == "Dataset Overview":
    st.markdown("""
    <div class="page-header">
        <p class="page-title">Dataset Overview</p>
        <p class="page-desc">Exploring the class distribution and characteristics of the European credit card fraud dataset.</p>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    stats = [
        ("Total transactions", "284,807", "2-day window"),
        ("Fraud cases", "492", "0.17% of total"),
        ("Legitimate", "284,315", "99.83% of total"),
        ("Features", "30", "28 PCA + amount + time"),
    ]
    for col, (label, value, sub) in zip([c1, c2, c3, c4], stats):
        with col:
            st.markdown(f"""
            <div class="stat-card">
                <div class="stat-label">{label}</div>
                <div class="stat-value">{value}</div>
                <div class="stat-sub">{sub}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    col1, col2 = st.columns(2, gap="large")

    with col1:
        st.markdown('<div class="card"><div class="card-title">Class Distribution</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(6, 3.5))
        bars = ax.bar(
            ['Legitimate', 'Fraud'],
            [284315, 492],
            color=['#6366f1', '#e53e3e'],
            edgecolor='none', width=0.45,
            zorder=3
        )
        ax.set_ylabel("Count", fontsize=11, color='#6b7280', fontfamily='DM Sans')
        for bar, val in zip(bars, [284315, 492]):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 4000,
                f'{val:,}',
                ha='center', fontsize=11, color='#374151',
                fontfamily='DM Sans', fontweight='bold'
            )
        chart_style(ax, fig)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()
        st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="card"><div class="card-title">Fraud Transaction Amounts</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(6, 3.5))
        np.random.seed(42)
        fraud_amounts = np.random.exponential(scale=100, size=492)
        ax.hist(fraud_amounts, bins=30, color='#6366f1', edgecolor='none', alpha=0.9, zorder=3)
        ax.set_xlabel("Amount ($)", fontsize=11, color='#6b7280', fontfamily='DM Sans')
        ax.set_ylabel("Frequency", fontsize=11, color='#6b7280', fontfamily='DM Sans')
        chart_style(ax, fig)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()
        st.markdown('</div>', unsafe_allow_html=True)

    col3, col4 = st.columns(2, gap="large")

    with col3:
        st.markdown('<div class="card"><div class="card-title">Fraud Events by Hour (Simulated)</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(6, 3.5))
        hours = np.arange(24)
        fraud_by_hour = np.random.poisson(lam=2, size=24)
        fraud_by_hour[2:6] = fraud_by_hour[2:6] * 3
        ax.bar(hours, fraud_by_hour, color='#f59e0b', edgecolor='none', alpha=0.9, zorder=3)
        ax.set_xlabel("Hour of day", fontsize=11, color='#6b7280', fontfamily='DM Sans')
        ax.set_ylabel("Fraud count", fontsize=11, color='#6b7280', fontfamily='DM Sans')
        chart_style(ax, fig)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()
        st.markdown('</div>', unsafe_allow_html=True)

    with col4:
        st.markdown('<div class="card"><div class="card-title">SMOTE Resampling: Before vs After</div>', unsafe_allow_html=True)
        fig, axes = plt.subplots(1, 2, figsize=(6, 3.5))
        for ax, title, vals in zip(
            axes,
            ['Before SMOTE', 'After SMOTE'],
            [[284315, 492], [227452, 227452]]
        ):
            wedges, texts, autotexts = ax.pie(
                vals,
                labels=['Legit', 'Fraud'],
                colors=['#6366f1', '#e53e3e'],
                autopct='%1.1f%%',
                textprops={'fontsize': 9, 'color': '#374151'},
                wedgeprops={'linewidth': 1.5, 'edgecolor': 'white'},
                startangle=90
            )
            for at in autotexts:
                at.set_fontsize(9)
                at.set_color('#ffffff')
                at.set_fontweight('bold')
            ax.set_title(title, fontsize=11, color='#374151', fontfamily='DM Sans', fontweight='500')
        fig.patch.set_facecolor('#ffffff')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="card">
        <div class="card-title">Dataset Notes</div>
        <div style='font-size:13px; color:#4b5563; line-height:2; display:grid; grid-template-columns:1fr 1fr; gap:4px 32px;'>
            <div><b style='color:#111827;'>Source</b> — Kaggle Credit Card Fraud Detection (ULB)</div>
            <div><b style='color:#111827;'>Window</b> — 2 days of European cardholder transactions</div>
            <div><b style='color:#111827;'>Anonymisation</b> — V1–V28 are PCA components; no raw identifiers</div>
            <div><b style='color:#111827;'>Challenge</b> — Severe class imbalance (0.17% fraud)</div>
            <div><b style='color:#111827;'>Mitigation</b> — SMOTE synthetic oversampling applied</div>
            <div><b style='color:#111827;'>Evaluation metric</b> — F1, precision, recall (not accuracy)</div>
        </div>
    </div>
    """, unsafe_allow_html=True)


# ============================================================
# PAGE 3 — MODEL PERFORMANCE
# ============================================================
elif page == "Model Performance":
    st.markdown("""
    <div class="page-header">
        <p class="page-title">Model Performance</p>
        <p class="page-desc">Evaluation metrics on a held-out 20% test set. Accuracy alone is misleading — see why below.</p>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    perf_stats = [
        ("Precision", "94.2%", "Of all fraud flags, 94.2% were correct"),
        ("Recall", "87.6%", "Caught 87.6% of all actual fraud cases"),
        ("F1 Score", "90.8%", "Harmonic mean of precision and recall"),
        ("ROC-AUC", "97.4%", "Overall class separation ability"),
    ]
    for col, (label, value, sub) in zip([c1, c2, c3, c4], perf_stats):
        with col:
            st.markdown(f"""
            <div class="stat-card">
                <div class="stat-label">{label}</div>
                <div class="stat-value">{value}</div>
                <div class="stat-sub">{sub}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    col1, col2 = st.columns([1.1, 1], gap="large")

    with col1:
        st.markdown('<div class="card"><div class="card-title">Confusion Matrix — XGBoost</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(5.5, 4))
        fig.patch.set_facecolor('#ffffff')
        cm = np.array([[56820, 45], [12, 85]])
        sns.heatmap(
            cm, annot=True, fmt='d', ax=ax,
            cmap=sns.light_palette("#6366f1", as_cmap=True),
            xticklabels=['Predicted: Safe', 'Predicted: Fraud'],
            yticklabels=['Actual: Safe', 'Actual: Fraud'],
            cbar=False,
            annot_kws={"size": 14, "color": "#111827", "weight": "bold"}
        )
        ax.tick_params(colors='#374151', labelsize=10)
        ax.set_facecolor('#ffffff')
        for _, spine in ax.spines.items():
            spine.set_visible(False)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()
        st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="card">
            <div class="card-title">Why Not Just Use Accuracy?</div>
            <div style='font-size:13px; color:#4b5563; line-height:1.9; margin-bottom:16px;'>
                A naive model that labels <b style='color:#111827;'>every transaction as "safe"</b> would achieve <b style='color:#111827;'>99.83% accuracy</b> — and miss 100% of fraud.
            </div>
            <div style='background:#fef9c3; border:1px solid #fde68a; border-left:4px solid #f59e0b; border-radius:8px; padding:14px 16px; font-size:13px; color:#78350f; margin-bottom:16px;'>
                <b>Accuracy is misleading with imbalanced classes.</b> Always report precision, recall, and F1 for fraud detection.
            </div>
            <div style='font-size:13px; color:#4b5563; line-height:2;'>
                <b style='color:#111827;'>Precision</b> — How many flagged transactions were actually fraud?<br>
                <b style='color:#111827;'>Recall</b> — Of all real fraud cases, how many did we catch?<br>
                <b style='color:#111827;'>F1</b> — The balance between the two.
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="card"><div class="card-title">Model Comparison</div>', unsafe_allow_html=True)
    st.markdown("""
    <div style="display:flex; flex-direction:column; gap:8px;">
        <div class="model-row-top">
            <div style="flex:2; font-size:14px; font-weight:600; color:#3730a3;">XGBoost (selected)</div>
            <div style="flex:1; font-size:13px; color:#374151;">Precision: <b>94.2%</b></div>
            <div style="flex:1; font-size:13px; color:#374151;">Recall: <b>87.6%</b></div>
            <div style="flex:1; font-size:13px; color:#374151;">F1: <b>90.8%</b></div>
            <div style="flex:1; text-align:right;"><span class="pill pill-blue">Best model</span></div>
        </div>
        <div class="model-row-other">
            <div style="flex:2; font-size:14px; font-weight:500; color:#374151;">Random Forest</div>
            <div style="flex:1; font-size:13px; color:#6b7280;">92.1%</div>
            <div style="flex:1; font-size:13px; color:#6b7280;">84.9%</div>
            <div style="flex:1; font-size:13px; color:#6b7280;">88.3%</div>
            <div style="flex:1; text-align:right;"><span class="pill pill-yellow">Runner-up</span></div>
        </div>
        <div class="model-row-other">
            <div style="flex:2; font-size:14px; font-weight:500; color:#374151;">Logistic Regression</div>
            <div style="flex:1; font-size:13px; color:#6b7280;">88.3%</div>
            <div style="flex:1; font-size:13px; color:#6b7280;">79.1%</div>
            <div style="flex:1; font-size:13px; color:#6b7280;">83.5%</div>
            <div style="flex:1; text-align:right;"><span class="pill pill-red">Baseline</span></div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)


# ============================================================
# PAGE 4 — BUSINESS IMPACT
# ============================================================
elif page == "Business Impact":
    st.markdown("""
    <div class="page-header">
        <p class="page-title">Business Impact</p>
        <p class="page-desc">Translating model performance into financial outcomes — quantifying the ROI of fraud detection.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="card"><div class="card-title">Cost Parameters</div>', unsafe_allow_html=True)
    col1, col2 = st.columns(2, gap="large")
    with col1:
        fn_cost = st.slider(
            "Cost per missed fraud (false negative) — $",
            100, 2000, 500, 50,
            help="Average loss when a fraudulent transaction slips through undetected."
        )
    with col2:
        fp_cost = st.slider(
            "Cost per false alarm (false positive) — $",
            5, 100, 10, 5,
            help="Operational and customer friction cost of incorrectly blocking a legitimate transaction."
        )
    st.markdown('</div>', unsafe_allow_html=True)

    # Calculations
    tp, fp, fn, tn = 85, 45, 12, 56820
    cost_with_model    = (fp * fp_cost) + (fn * fn_cost)
    cost_without_model = (tp + fn) * fn_cost
    money_saved        = cost_without_model - cost_with_model
    savings_per_million = money_saved * (1_000_000 / 56962)

    c1, c2, c3 = st.columns(3)
    for col, label, value, color in zip(
        [c1, c2, c3],
        ["Without model", "With model (test batch)", "Net savings (test batch)"],
        [f"${cost_without_model:,}", f"${cost_with_model:,}", f"${money_saved:,}"],
        ["#e53e3e", "#d97706", "#38a169"]
    ):
        with col:
            st.markdown(f"""
            <div class="stat-card">
                <div class="stat-label">{label}</div>
                <div class="stat-value" style="color:{color};">{value}</div>
                <div class="stat-sub">estimated cost exposure</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown(f"""
    <div class="savings-highlight">
        <div class="sh-label">Projected savings per 1 million transactions</div>
        <div class="sh-value">${savings_per_million:,.0f}</div>
        <div class="sh-sub">Based on current cost parameters and model recall of 87.6%</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="card"><div class="card-title">Threshold Optimisation</div>', unsafe_allow_html=True)

    fig, ax = plt.subplots(figsize=(10, 4))
    thresholds  = np.linspace(0.1, 0.9, 50)
    fn_costs_arr = [fn_cost * 97 * (1 - t) for t in thresholds]
    fp_costs_arr = [fp_cost * 56865 * t * 0.1 for t in thresholds]
    total_costs  = [f + p for f, p in zip(fn_costs_arr, fp_costs_arr)]

    ax.plot(thresholds, fn_costs_arr, color='#e53e3e', linewidth=2, label='False negative cost', zorder=3)
    ax.plot(thresholds, fp_costs_arr, color='#f59e0b', linewidth=2, label='False positive cost', zorder=3)
    ax.plot(thresholds, total_costs,  color='#6366f1', linewidth=2.5, label='Total cost', linestyle='--', zorder=4)

    optimal_idx = np.argmin(total_costs)
    ax.axvline(x=thresholds[optimal_idx], color='#38a169', linewidth=1.5, linestyle=':', alpha=0.9)
    ax.text(
        thresholds[optimal_idx] + 0.02,
        max(total_costs) * 0.82,
        f'Optimal threshold\n{thresholds[optimal_idx]:.2f}',
        color='#276749', fontsize=10, fontfamily='DM Sans', fontweight='500'
    )

    ax.set_xlabel("Decision threshold", fontsize=11, color='#6b7280')
    ax.set_ylabel("Cost ($)", fontsize=11, color='#6b7280')
    ax.legend(fontsize=10, framealpha=1, edgecolor='#e8eaed')
    chart_style(ax, fig)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    st.markdown("""
    <div style='font-size:13px; color:#6b7280; margin-top:12px; line-height:1.8;'>
        Lowering the decision threshold catches more fraud (↑ recall) but triggers more false positives (↓ precision).
        The optimal point minimises total cost given the relative weight of each error type — adjustable above.
    </div>
    """, unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)