import json
import html
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.predict import predict_new_customer

try:
    from src.explainability import explain_dataset, explain_single_customer
    SHAP_AVAILABLE = True
    SHAP_IMPORT_ERROR = ""
except Exception as shap_import_error:
    SHAP_AVAILABLE = False
    SHAP_IMPORT_ERROR = str(shap_import_error)

UI_BUILD = "CUSTOMER CHURN • BUILD 4.1"


# ==========================================================
# PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="Customer Churn",
    page_icon="📉",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ==========================================================
# PROJECT PATHS
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent
REPORTS_DIR = PROJECT_ROOT / "reports"
CHARTS_DIR = REPORTS_DIR / "charts"

MAIN_FILE_PATH = PROJECT_ROOT / "main.py"
MODEL_REPORT_PATH = REPORTS_DIR / "model_comparison.csv"
PROJECT_SUMMARY_PATH = REPORTS_DIR / "project_summary.json"
PIPELINE_LOG_PATH = REPORTS_DIR / "pipeline_output.txt"
DATA_DIR = PROJECT_ROOT / "data"
TRAINING_FILE_CANDIDATES = [
    DATA_DIR / "customer_churn_dataset-training-master.csv",
    DATA_DIR / "customer_churn_dataset_training_master.csv",
    PROJECT_ROOT / "customer_churn_dataset-training-master.csv",
]


# ==========================================================
# CUSTOM CSS
# ==========================================================

st.markdown(
    """
    <style>
        :root {
            --bg: #030d1c;
            --surface: rgba(9, 26, 47, 0.88);
            --surface-strong: #0b213b;
            --border: rgba(114, 151, 190, 0.25);
            --text: #f3f7ff;
            --muted: #9aaec7;
            --primary: #2478ff;
            --primary-bright: #36a3ff;
            --secondary: #8057e9;
            --accent: #10bfb3;
            --success: #10b981;
            --warning: #f59e0b;
            --danger: #ff4458;
        }

        html, body, [class*="css"] {
            font-family: Inter, ui-sans-serif, system-ui, -apple-system,
                         BlinkMacSystemFont, "Segoe UI", sans-serif;
        }

        .stApp {
            background:
                radial-gradient(circle at 18% 2%, rgba(36,120,255,.13), transparent 31%),
                radial-gradient(circle at 92% 0%, rgba(128,87,233,.12), transparent 27%),
                linear-gradient(145deg, #020a17 0%, #061426 48%, #030d1c 100%);
            color: var(--text);
        }

        .block-container {
            max-width: 1450px;
            padding-top: 1.35rem;
            padding-bottom: 2.5rem;
        }

        section[data-testid="stSidebar"] {
            background:
                radial-gradient(circle at 45% 100%, rgba(36,120,255,.11), transparent 34%),
                linear-gradient(180deg, #020b19 0%, #06172b 100%);
            border-right: 1px solid var(--border);
        }

        section[data-testid="stSidebar"] .block-container {
            padding-top: 1rem;
        }

        .brand {
            padding: 1.2rem 1rem;
            margin-bottom: 1rem;
            border: 1px solid var(--border);
            border-radius: 16px;
            background: linear-gradient(135deg, rgba(36,120,255,.16), rgba(16,191,179,.07));
            box-shadow: 0 18px 45px rgba(0,0,0,.25);
        }

        .brand-title {
            font-size: 1.34rem;
            font-weight: 850;
            letter-spacing: -.02em;
            background: linear-gradient(90deg, #ffffff 22%, #55b7ff 72%, #29d4c8);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }

        .brand-subtitle {
            margin-top: .25rem;
            color: var(--muted);
            font-size: .82rem;
        }

        .build-badge {
            display: inline-flex;
            align-items: center;
            gap: .4rem;
            margin-top: .8rem;
            padding: .34rem .62rem;
            border: 1px solid rgba(54, 163, 255, .42);
            border-radius: 999px;
            background: rgba(36, 120, 255, .14);
            color: #8ed0ff;
            font-size: .68rem;
            font-weight: 800;
            letter-spacing: .08em;
            text-transform: uppercase;
        }

        .build-badge::before {
            content: "";
            width: .48rem;
            height: .48rem;
            border-radius: 999px;
            background: #10bfb3;
            box-shadow: 0 0 12px rgba(16, 191, 179, .85);
        }

        .hero {
            position: relative;
            overflow: hidden;
            padding: 2.25rem 2rem;
            margin-bottom: 1.35rem;
            border: 1px solid var(--border);
            border-radius: 18px;
            background:
                radial-gradient(circle at 79% 50%, rgba(36,120,255,.19), transparent 24%),
                linear-gradient(115deg, rgba(8,27,52,.98), rgba(20,32,75,.92) 72%, rgba(67,35,152,.74)),
                rgba(9,26,47,.92);
            box-shadow: 0 24px 70px rgba(0,0,0,.28);
            backdrop-filter: blur(16px);
        }

        .hero:after {
            content: "";
            position: absolute;
            width: 260px;
            height: 260px;
            right: -90px;
            top: -100px;
            border-radius: 999px;
            background: rgba(36,120,255,.16);
            filter: blur(4px);
        }

        .eyebrow {
            display: inline-flex;
            align-items: center;
            gap: .45rem;
            padding: .38rem .72rem;
            margin-bottom: .9rem;
            border-radius: 999px;
            color: #9fd5ff;
            border: 1px solid rgba(54,163,255,.34);
            background: rgba(36,120,255,.12);
            font-size: .77rem;
            font-weight: 750;
            letter-spacing: .08em;
            text-transform: uppercase;
        }

        .hero-title {
            position: relative;
            z-index: 2;
            max-width: 900px;
            margin: 0;
            font-size: clamp(2.1rem, 4vw, 4rem);
            line-height: 1.03;
            font-weight: 900;
            letter-spacing: -.055em;
            background: linear-gradient(90deg, #ffffff, #b9dcff 55%, #a88cff);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }

        .hero-subtitle {
            position: relative;
            z-index: 2;
            max-width: 760px;
            margin-top: .9rem;
            color: #b2c2d6;
            font-size: 1.05rem;
            line-height: 1.7;
        }

        .page-title {
            margin: .25rem 0 .2rem 0;
            font-size: clamp(1.8rem, 3vw, 2.65rem);
            font-weight: 880;
            letter-spacing: -.045em;
        }

        .page-subtitle {
            color: var(--muted);
            margin-bottom: 1.2rem;
            line-height: 1.6;
        }

        .section-card, div[data-testid="stMetric"],
        div[data-testid="stDataFrame"], div[data-testid="stFileUploader"] {
            border: 1px solid var(--border);
            border-radius: 14px;
            background: linear-gradient(145deg, rgba(12,31,55,.94), rgba(6,21,40,.92));
            box-shadow: 0 14px 40px rgba(0,0,0,.20);
            backdrop-filter: blur(12px);
        }

        .section-card {
            padding: 1.15rem 1.2rem;
            margin-bottom: 1rem;
        }

        div[data-testid="stMetric"] {
            padding: 1rem 1rem .85rem 1rem;
            transition: transform .2s ease, border-color .2s ease;
        }

        div[data-testid="stMetric"]:hover {
            transform: translateY(-3px);
            border-color: rgba(54,163,255,.52);
        }

        div[data-testid="stMetricLabel"] {
            color: #94a8c2;
            font-weight: 650;
        }

        div[data-testid="stMetricValue"] {
            color: #f8fafc;
            font-weight: 850;
            letter-spacing: -.035em;
        }

        .status-pill {
            display: inline-flex;
            align-items: center;
            gap: .4rem;
            padding: .42rem .72rem;
            border-radius: 999px;
            font-size: .82rem;
            font-weight: 760;
            border: 1px solid rgba(34,197,94,.28);
            color: #bbf7d0;
            background: rgba(34,197,94,.10);
        }

        .risk-box {
            padding: 1.15rem;
            border-radius: 18px;
            border: 1px solid var(--border);
            background: rgba(15,31,52,.78);
            margin: .5rem 0 1rem 0;
        }

        .risk-title {font-size: .78rem; color: var(--muted); text-transform: uppercase; letter-spacing: .08em;}
        .risk-value {font-size: 1.65rem; font-weight: 850; margin-top: .2rem;}

        .stButton > button, .stDownloadButton > button {
            border: 1px solid rgba(54,163,255,.42) !important;
            border-radius: 9px !important;
            font-weight: 760 !important;
            min-height: 2.85rem;
            transition: transform .2s ease, box-shadow .2s ease !important;
        }

        .stButton > button:hover, .stDownloadButton > button:hover {
            transform: translateY(-2px);
            box-shadow: 0 10px 28px rgba(36,120,255,.24);
        }

        button[kind="primary"] {
            background: linear-gradient(90deg, #135ee8, #2478ff) !important;
            border: none !important;
            color: white !important;
        }

        div[data-baseweb="select"] > div,
        div[data-baseweb="input"] > div,
        div[data-testid="stNumberInput"] input,
        textarea {
            background: rgba(15,31,52,.78) !important;
            border-color: var(--border) !important;
            border-radius: 11px !important;
        }

        .stTabs [data-baseweb="tab-list"] {
            gap: .45rem;
            padding: .35rem;
            border-radius: 14px;
            background: rgba(15,31,52,.66);
            border: 1px solid var(--border);
        }

        .stTabs [data-baseweb="tab"] {
            border-radius: 10px;
            padding: .65rem 1rem;
        }

        .stTabs [aria-selected="true"] {
            color: #ffffff !important;
            background: linear-gradient(90deg, rgba(19,94,232,.86), rgba(36,120,255,.72));
        }

        section[data-testid="stSidebar"] div[role="radiogroup"] {
            gap: .34rem;
        }

        section[data-testid="stSidebar"] div[role="radiogroup"] label {
            border: 1px solid transparent;
            border-radius: 9px;
            padding: .35rem .55rem;
            transition: background .2s ease, border-color .2s ease, transform .2s ease;
        }

        section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
            border-color: rgba(54,163,255,.25);
            background: rgba(36,120,255,.08);
            transform: translateX(2px);
        }

        section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
            color: #ffffff;
            border-color: rgba(54,163,255,.62);
            background: linear-gradient(90deg, rgba(19,94,232,.92), rgba(36,120,255,.68));
            box-shadow: 0 8px 24px rgba(19,94,232,.22);
        }

        hr {
            border-color: rgba(148,163,184,.14) !important;
            margin: 1.5rem 0 !important;
        }

        .footer {
            text-align: center;
            color: #71859f;
            font-size: .88rem;
            padding: 1.2rem 0 .4rem 0;
        }

        @media (max-width: 780px) {
            .block-container {padding-left: 1rem; padding-right: 1rem;}
            .hero {padding: 1.6rem 1.25rem; border-radius: 22px;}
            .hero-title {font-size: 2.15rem;}
        }

        @keyframes pageFade {
            from { opacity: 0; transform: translateY(14px); }
            to { opacity: 1; transform: translateY(0); }
        }
        @keyframes floatGlow {
            0%, 100% { transform: translate3d(0,0,0) scale(1); opacity:.62; }
            50% { transform: translate3d(0,-14px,0) scale(1.06); opacity:.92; }
        }
        @keyframes pulseRing {
            0% { box-shadow: 0 0 0 0 rgba(45,212,191,.42); }
            70% { box-shadow: 0 0 0 13px rgba(45,212,191,0); }
            100% { box-shadow: 0 0 0 0 rgba(45,212,191,0); }
        }
        @keyframes shimmer {
            0% { background-position: -220% 0; }
            100% { background-position: 220% 0; }
        }
        .main .block-container { animation: pageFade .55s ease both; }
        .hero:before {
            content:""; position:absolute; width:230px; height:230px; left:-85px; bottom:-115px;
            border-radius:50%; background:rgba(128,87,233,.16); filter:blur(2px);
            animation:floatGlow 7s ease-in-out infinite;
        }
        div[data-testid="stMetric"] {
            transition: transform .25s ease, border-color .25s ease, box-shadow .25s ease;
            animation: pageFade .55s ease both;
        }
        div[data-testid="stMetric"]:hover {
            transform: translateY(-6px); border-color: rgba(54,163,255,.48);
            box-shadow: 0 18px 46px rgba(0,0,0,.28), 0 0 24px rgba(36,120,255,.12);
        }
        .stButton > button {
            background-size: 180% auto !important;
            background-image: linear-gradient(100deg,#135ee8,#2478ff,#4966e8) !important;
            animation: shimmer 8s linear infinite;
            transition: transform .2s ease, box-shadow .2s ease !important;
        }
        .stButton > button:hover { transform: translateY(-2px) scale(1.01); box-shadow:0 14px 30px rgba(36,120,255,.32); }
        div[data-testid="stPlotlyChart"] {
            border:1px solid var(--border); border-radius:14px; padding:.45rem;
            background:linear-gradient(145deg,rgba(12,31,55,.88),rgba(6,21,40,.86)); box-shadow:0 16px 42px rgba(0,0,0,.18);
            transition:transform .25s ease, box-shadow .25s ease; animation:pageFade .65s ease both;
        }
        div[data-testid="stPlotlyChart"]:hover { transform:translateY(-4px); box-shadow:0 22px 55px rgba(0,0,0,.30); }
        .status-card {padding:.8rem 1rem;border:1px solid rgba(16,191,179,.30);border-radius:12px;background:rgba(16,191,179,.10);color:#8ff3eb;margin:.6rem 0;}
        .status-dot { display:inline-block; width:10px; height:10px; border-radius:50%; background:#10bfb3; margin-right:.45rem; animation:pulseRing 1.8s infinite; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==========================================================
# REFERENCE-MATCHED UI OVERRIDES
# ==========================================================

st.markdown(
    """
    <style>
        :root {
            --cg-bg: #020b18;
            --cg-bg-2: #07172a;
            --cg-panel: #0a1a2e;
            --cg-panel-2: #0d2038;
            --cg-border: #29425f;
            --cg-text: #f7f9ff;
            --cg-muted: #a9b7ca;
            --cg-blue: #1976ff;
            --cg-cyan: #13c4bb;
            --cg-purple: #8b5cf6;
            --cg-red: #ff3f4f;
            --cg-amber: #ffab24;
        }

        html, body, [class*="css"] {
            font-family: Inter, "Segoe UI", sans-serif !important;
        }

        .stApp {
            background:
                radial-gradient(circle at 76% -12%, rgba(34, 94, 190, .11), transparent 29%),
                linear-gradient(135deg, #020914 0%, #061426 48%, #07182b 100%) !important;
        }

        header[data-testid="stHeader"] {
            height: 0 !important;
            background: transparent !important;
        }

        [data-testid="stToolbar"],
        [data-testid="stDecoration"],
        footer {
            display: none !important;
        }

        .block-container {
            max-width: none !important;
            padding: 1.15rem 1.7rem 2rem !important;
        }

        section[data-testid="stSidebar"] {
            width: 278px !important;
            min-width: 278px !important;
            background:
                radial-gradient(circle at 30% 100%, rgba(24, 104, 255, .13), transparent 30%),
                linear-gradient(180deg, #020b19 0%, #06182c 100%) !important;
            border-right: 1px solid #233b56 !important;
        }

        section[data-testid="stSidebar"] > div {
            width: 278px !important;
        }

        section[data-testid="stSidebar"] .block-container {
            padding: 1rem .82rem 1rem !important;
        }

        .brand {
            min-height: 78px;
            display: flex;
            align-items: center;
            gap: .75rem;
            padding: .45rem .35rem 1rem !important;
            margin: 0 0 .5rem !important;
            border: 0 !important;
            border-radius: 0 !important;
            background: transparent !important;
            box-shadow: none !important;
        }

        .brand-mark {
            position: relative;
            width: 50px;
            height: 50px;
            display: grid;
            place-items: center;
            flex: 0 0 auto;
            overflow: hidden;
            color: #ffffff;
            border: 1px solid rgba(76, 174, 255, .72);
            border-radius: 15px;
            background:
                radial-gradient(circle at 28% 20%, rgba(70, 211, 255, .38), transparent 42%),
                linear-gradient(145deg, #0b66dd, #6246d9);
            box-shadow:
                inset 0 1px 0 rgba(255,255,255,.22),
                0 10px 28px rgba(21,112,255,.26);
        }

        .brand-mark::after {
            content: "";
            position: absolute;
            width: 34px;
            height: 34px;
            right: -14px;
            bottom: -16px;
            border: 7px solid rgba(255,255,255,.16);
            border-radius: 50%;
        }

        .brand-mark span {
            position: relative;
            z-index: 2;
            font-size: .92rem;
            font-weight: 900;
            letter-spacing: -.08em;
        }

        .brand-copy {
            min-width: 0;
        }

        .brand-title {
            font-size: 1.26rem !important;
            font-weight: 820 !important;
            line-height: 1.12;
            letter-spacing: -.025em !important;
            background: none !important;
            -webkit-text-fill-color: initial !important;
            color: #f8fafc !important;
            white-space: nowrap;
        }

        .brand-subtitle {
            margin-top: .3rem !important;
            color: #7f94ad !important;
            font-size: .69rem !important;
            letter-spacing: .03em;
        }

        .build-badge {
            display: none !important;
        }

        section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] {
            display: none !important;
        }

        section[data-testid="stSidebar"] div[role="radiogroup"] {
            gap: .38rem !important;
        }

        section[data-testid="stSidebar"] div[role="radiogroup"] label {
            min-height: 51px;
            display: flex !important;
            align-items: center !important;
            padding: .65rem .78rem !important;
            margin: 0 !important;
            border: 1px solid transparent !important;
            border-radius: 8px !important;
            color: #b9c4d4 !important;
            background: transparent !important;
            font-size: .91rem !important;
            font-weight: 520 !important;
            box-shadow: none !important;
        }

        section[data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child {
            display: none !important;
        }

        section[data-testid="stSidebar"] div[role="radiogroup"] label p {
            font-size: .91rem !important;
            line-height: 1.25 !important;
        }

        section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
            color: #ffffff !important;
            border-color: rgba(57,137,255,.28) !important;
            background: rgba(25,118,255,.10) !important;
            transform: none !important;
        }

        section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
            position: relative;
            color: #ffffff !important;
            border-color: #287ce8 !important;
            background: linear-gradient(90deg, #0d4fbb 0%, #1976ff 100%) !important;
            box-shadow: 0 8px 24px rgba(9,83,202,.27) !important;
            font-weight: 730 !important;
        }

        section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked)::before {
            content: "";
            position: absolute;
            left: -1px;
            top: 9px;
            bottom: 9px;
            width: 4px;
            border-radius: 0 4px 4px 0;
            background: #39a7ff;
        }

        section[data-testid="stSidebar"] hr {
            border-color: rgba(101, 132, 167, .2) !important;
            margin: 1rem .35rem !important;
        }

        .sidebar-foot {
            margin: .85rem .25rem 0;
            padding: .8rem .9rem;
            border: 1px solid #29425f;
            border-radius: 11px;
            background: rgba(8, 27, 49, .72);
            color: #98abc1;
            font-size: .75rem;
            line-height: 1.55;
        }

        .page-title {
            margin: 0 !important;
            color: #f8fafc !important;
            font-size: clamp(1.72rem, 2.7vw, 2.2rem) !important;
            font-weight: 820 !important;
            letter-spacing: -.035em !important;
            line-height: 1.12;
        }

        .page-subtitle {
            margin: .36rem 0 1.15rem !important;
            color: #a6b5c9 !important;
            font-size: .94rem;
            line-height: 1.45 !important;
        }

        .cg-hero {
            position: relative;
            overflow: hidden;
            min-height: 264px;
            display: flex;
            align-items: center;
            padding: 2rem 2.25rem;
            border: 1px solid #2b4665;
            border-radius: 10px;
            background:
                linear-gradient(90deg, rgba(7,24,45,.98) 0%, rgba(7,27,55,.92) 53%, rgba(42,22,113,.72) 100%),
                #07172b;
            box-shadow: inset 0 1px rgba(255,255,255,.02);
        }

        .cg-hero::before {
            content: "";
            position: absolute;
            width: 390px;
            height: 390px;
            right: 4%;
            top: -65px;
            border: 2px solid rgba(25,139,255,.66);
            border-radius: 44% 44% 52% 52%;
            transform: rotate(45deg) scale(.58);
            box-shadow:
                0 0 0 28px rgba(25,118,255,.055),
                0 0 75px rgba(25,118,255,.28);
        }

        .cg-hero::after {
            content: "CC";
            position: absolute;
            right: 11.5%;
            top: 88px;
            color: rgba(107,188,255,.78);
            font-size: 4.9rem;
            font-weight: 900;
            letter-spacing: -.12em;
            text-shadow: 0 0 38px rgba(37,129,255,.58);
        }

        .cg-hero-copy {
            position: relative;
            z-index: 2;
            width: 63%;
        }

        .cg-hero h1 {
            margin: 0;
            color: #f8fafc;
            font-size: clamp(2rem, 3.2vw, 3rem);
            line-height: 1.04;
            font-weight: 850;
            letter-spacing: -.045em;
        }

        .cg-hero h2 {
            margin: .55rem 0 .65rem;
            color: #20d6ca;
            font-size: 1.15rem;
            font-weight: 760;
        }

        .cg-hero p {
            max-width: 700px;
            margin: 0;
            color: #b8c5d6;
            font-size: .94rem;
            line-height: 1.55;
        }

        .cg-section-title {
            display: flex;
            align-items: center;
            gap: .55rem;
            margin: 0 0 .75rem;
            color: #f4f7fc;
            font-size: 1.02rem;
            font-weight: 760;
        }

        .cg-section-title .icon {
            color: #2d8cff;
            font-size: 1.15rem;
        }

        .cg-card {
            height: 100%;
            padding: 1rem 1.08rem;
            border: 1px solid #29425f;
            border-radius: 10px;
            background: linear-gradient(145deg, rgba(13,32,56,.96), rgba(7,23,42,.96));
            box-shadow: inset 0 1px rgba(255,255,255,.018);
        }

        .cg-kpi-grid {
            display: grid;
            grid-template-columns: repeat(12, minmax(0, 1fr));
            gap: 1rem;
            margin: 1rem 0 1.15rem;
        }

        .cg-kpi-grid--4 > .cg-kpi {
            grid-column: span 3;
        }

        .cg-kpi-grid--5 > .cg-kpi:nth-child(-n+3) {
            grid-column: span 4;
        }

        .cg-kpi-grid--5 > .cg-kpi:nth-child(n+4) {
            grid-column: span 6;
        }

        .cg-kpi {
            min-height: 108px;
            display: flex;
            align-items: center;
            gap: .85rem;
            padding: 1rem;
            border: 1px solid #2a4360;
            border-radius: 9px;
            background: linear-gradient(145deg, rgba(14,31,53,.94), rgba(8,23,42,.94));
        }

        .cg-kpi-icon {
            width: 54px;
            height: 54px;
            display: grid;
            place-items: center;
            flex: 0 0 auto;
            border-radius: 50%;
            color: #ffffff;
            font-size: 1.55rem;
            background: var(--card-accent, #1976ff);
            box-shadow: inset 0 0 0 7px rgba(0,0,0,.17), 0 0 24px color-mix(in srgb, var(--card-accent, #1976ff) 32%, transparent);
        }

        .cg-kpi-label {
            color: #a8b5c8;
            font-size: .78rem;
            line-height: 1.2;
        }

        .cg-kpi-value {
            margin-top: .32rem;
            color: #f8fafc;
            font-size: 1.48rem;
            line-height: 1.06;
            font-weight: 810;
            letter-spacing: -.025em;
        }

        .cg-kpi-note {
            margin-top: .35rem;
            color: var(--card-accent, #38a7ff);
            font-size: .72rem;
        }

        div[data-testid="stVerticalBlockBorderWrapper"] {
            border: 1px solid #29425f !important;
            border-radius: 10px !important;
            background: linear-gradient(145deg, rgba(13,32,56,.96), rgba(7,23,42,.96)) !important;
            box-shadow: none !important;
        }

        div[data-testid="stVerticalBlockBorderWrapper"] > div {
            padding: .95rem 1rem !important;
        }

        div[data-testid="stMetric"] {
            min-height: 106px;
            padding: 1rem !important;
            border: 1px solid #29425f !important;
            border-radius: 9px !important;
            background: linear-gradient(145deg, rgba(13,32,56,.96), rgba(7,23,42,.96)) !important;
            box-shadow: none !important;
        }

        div[data-testid="stMetric"]:hover {
            transform: none !important;
            border-color: #3a5d82 !important;
            box-shadow: none !important;
        }

        div[data-testid="stMetricLabel"] p {
            color: #a8b5c8 !important;
            font-size: .77rem !important;
            font-weight: 520 !important;
        }

        div[data-testid="stMetricValue"] {
            color: #f8fafc !important;
            font-size: 1.55rem !important;
            font-weight: 820 !important;
        }

        .stButton > button,
        .stDownloadButton > button {
            min-height: 45px !important;
            border: 1px solid #2886ff !important;
            border-radius: 6px !important;
            color: #ffffff !important;
            background: linear-gradient(90deg, #0961dd, #1478ff) !important;
            background-size: 100% 100% !important;
            box-shadow: 0 8px 22px rgba(10,90,220,.19) !important;
            animation: none !important;
            font-weight: 730 !important;
        }

        .stButton > button:hover,
        .stDownloadButton > button:hover {
            transform: none !important;
            filter: brightness(1.08);
            box-shadow: 0 8px 25px rgba(10,90,220,.28) !important;
        }

        div[data-baseweb="select"] > div,
        div[data-baseweb="input"] > div,
        div[data-testid="stNumberInput"] input,
        textarea {
            min-height: 43px !important;
            border: 1px solid #3a526e !important;
            border-radius: 6px !important;
            color: #f4f7fb !important;
            background: #0a1a2e !important;
        }

        div[data-testid="stSlider"] [role="slider"] {
            background: #176ef2 !important;
            border-color: #ffffff !important;
            box-shadow: 0 0 0 2px #176ef2 !important;
        }

        div[data-testid="stSlider"] [data-testid="stThumbValue"] {
            color: #f8fafc !important;
        }

        div[data-testid="stFileUploader"] {
            padding: .7rem !important;
            border: 1px solid #29425f !important;
            border-radius: 10px !important;
            background: linear-gradient(145deg, rgba(13,32,56,.96), rgba(7,23,42,.96)) !important;
            box-shadow: none !important;
        }

        div[data-testid="stFileUploaderDropzone"] {
            min-height: 102px;
            border: 1px dashed #2787fa !important;
            border-radius: 7px !important;
            background: rgba(13,35,61,.72) !important;
        }

        div[data-testid="stDataFrame"] {
            overflow: hidden;
            border: 1px solid #29425f !important;
            border-radius: 8px !important;
            background: #07172a !important;
            box-shadow: none !important;
        }

        div[data-testid="stPlotlyChart"] {
            overflow: hidden;
            padding: .25rem !important;
            border: 1px solid #29425f !important;
            border-radius: 10px !important;
            background: linear-gradient(145deg, rgba(13,32,56,.96), rgba(7,23,42,.96)) !important;
            box-shadow: none !important;
            animation: none !important;
        }

        div[data-testid="stPlotlyChart"]:hover {
            transform: none !important;
            box-shadow: none !important;
        }

        .stTabs [data-baseweb="tab-list"] {
            gap: .2rem !important;
            padding: .22rem !important;
            border: 1px solid #29425f !important;
            border-radius: 7px !important;
            background: #07172a !important;
        }

        .stTabs [data-baseweb="tab"] {
            min-height: 42px;
            border-radius: 5px !important;
            color: #9eafc3 !important;
        }

        .stTabs [aria-selected="true"] {
            color: #ffffff !important;
            background: #125fcf !important;
        }

        .cg-result {
            min-height: 420px;
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            text-align: center;
        }

        .cg-risk-ring {
            --risk-color: #ff3f4f;
            width: 218px;
            height: 218px;
            display: grid;
            place-items: center;
            border-radius: 50%;
            background:
                radial-gradient(circle, #0b1d33 0 58%, transparent 59%),
                conic-gradient(var(--risk-color) calc(var(--risk-value) * 1%), #25364b 0);
            box-shadow: 0 0 28px color-mix(in srgb, var(--risk-color) 22%, transparent);
        }

        .cg-risk-ring span {
            color: var(--risk-color);
            font-size: 3.5rem;
            font-weight: 860;
            letter-spacing: -.055em;
        }

        .cg-risk-badge {
            margin-top: 1rem;
            padding: .3rem .7rem;
            border: 1px solid currentColor;
            border-radius: 7px;
            color: var(--risk-color, #ff3f4f);
            background: color-mix(in srgb, var(--risk-color, #ff3f4f) 12%, transparent);
            font-size: .92rem;
            font-weight: 780;
        }

        .cg-result-label {
            margin-top: .55rem;
            color: #f8fafc;
            font-size: 1.42rem;
            font-weight: 810;
        }

        .cg-actions {
            width: 100%;
            margin-top: 1rem;
            padding: .9rem 1rem;
            border: 1px solid rgba(19,196,187,.58);
            border-radius: 8px;
            color: #b6c8d8;
            background: rgba(19,196,187,.08);
            text-align: left;
            font-size: .82rem;
            line-height: 1.7;
        }

        .cg-actions strong {
            color: #22d4ca;
            font-size: .95rem;
        }

        .cg-feature-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: .85rem;
            margin-top: 1rem;
        }

        .cg-feature {
            min-height: 90px;
            display: flex;
            align-items: center;
            gap: .65rem;
            padding: .7rem;
            border: 1px solid #29425f;
            border-radius: 9px;
            background: linear-gradient(145deg, rgba(13,32,56,.94), rgba(7,23,42,.94));
        }

        .cg-feature-icon {
            width: 40px;
            height: 40px;
            display: grid;
            place-items: center;
            flex: 0 0 auto;
            border: 1px solid var(--feature-accent, #2787fa);
            border-radius: 50%;
            color: var(--feature-accent, #2787fa);
            font-size: 1.05rem;
        }

        .cg-feature small {
            display: block;
            color: #8ea2ba;
            font-size: .65rem;
        }

        .cg-feature b {
            display: block;
            margin-top: .18rem;
            color: #f8fafc;
            font-size: 1.2rem;
        }

        .cg-feature em {
            display: block;
            color: #9caec2;
            font-size: .64rem;
            font-style: normal;
        }

        .cg-summary-box {
            margin-bottom: .65rem;
            padding: .9rem 1rem;
            border: 1px solid var(--summary-accent, #2787fa);
            border-left-width: 4px;
            border-radius: 8px;
            background: color-mix(in srgb, var(--summary-accent, #2787fa) 8%, #0a1a2e);
        }

        .cg-summary-box h4 {
            margin: 0 0 .35rem;
            color: var(--summary-accent, #2787fa);
            font-size: 1rem;
        }

        .cg-summary-box p {
            margin: 0;
            color: #d3dce8;
            font-size: .84rem;
            line-height: 1.48;
        }

        .footer {
            color: #6f8299 !important;
        }

        html {
            scroll-behavior: smooth;
        }

        .main .block-container {
            animation: cgPageIn .48s cubic-bezier(.22, .8, .32, 1) both !important;
        }

        .cg-hero,
        .cg-kpi,
        .cg-card,
        .cg-feature,
        .cg-summary-box,
        .sidebar-foot,
        div[data-testid="stVerticalBlockBorderWrapper"],
        div[data-testid="stMetric"],
        div[data-testid="stPlotlyChart"],
        div[data-testid="stFileUploader"],
        div[data-testid="stDataFrame"] {
            transition:
                transform .24s cubic-bezier(.22, .8, .32, 1),
                border-color .24s ease,
                box-shadow .24s ease,
                background-color .24s ease !important;
        }

        .cg-kpi:hover,
        .cg-card:hover,
        .cg-feature:hover,
        .cg-summary-box:hover,
        div[data-testid="stVerticalBlockBorderWrapper"]:hover,
        div[data-testid="stMetric"]:hover,
        div[data-testid="stPlotlyChart"]:hover {
            transform: translateY(-3px) !important;
            border-color: rgba(66, 151, 255, .68) !important;
            box-shadow: 0 16px 38px rgba(0,0,0,.24) !important;
        }

        .cg-kpi:nth-child(2),
        .cg-feature:nth-child(2) {
            animation-delay: .04s;
        }

        .cg-kpi:nth-child(3),
        .cg-feature:nth-child(3) {
            animation-delay: .08s;
        }

        .cg-kpi:nth-child(4),
        .cg-feature:nth-child(4) {
            animation-delay: .12s;
        }

        .cg-kpi:nth-child(5),
        .cg-feature:nth-child(5) {
            animation-delay: .16s;
        }

        .cg-feature:nth-child(6) {
            animation-delay: .20s;
        }

        .cg-kpi,
        .cg-feature {
            animation: cgCardIn .42s cubic-bezier(.22, .8, .32, 1) both;
        }

        .stButton > button,
        .stDownloadButton > button {
            transition:
                transform .2s ease,
                box-shadow .2s ease,
                filter .2s ease !important;
        }

        .stButton > button:hover,
        .stDownloadButton > button:hover {
            transform: translateY(-2px) !important;
            box-shadow: 0 12px 28px rgba(10,90,220,.32) !important;
        }

        div[data-baseweb="select"] > div:focus-within,
        div[data-baseweb="input"] > div:focus-within,
        div[data-testid="stNumberInput"]:focus-within {
            border-color: #2f8dff !important;
            box-shadow: 0 0 0 3px rgba(47,141,255,.13) !important;
        }

        @keyframes cgPageIn {
            from { opacity: 0; transform: translateY(10px); }
            to { opacity: 1; transform: translateY(0); }
        }

        @keyframes cgCardIn {
            from { opacity: 0; transform: translateY(8px); }
            to { opacity: 1; transform: translateY(0); }
        }

        @media (max-width: 1100px) {
            .cg-kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
            .cg-kpi-grid > .cg-kpi { grid-column: auto !important; }
            .cg-kpi-grid--5 > .cg-kpi:last-child { grid-column: 1 / -1 !important; }
            .cg-feature-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
            .cg-hero-copy { width: 72%; }
        }

        @media (max-width: 760px) {
            .block-container { padding: .9rem .8rem 1.6rem !important; }
            .cg-kpi-grid, .cg-feature-grid { grid-template-columns: 1fr; }
            .cg-hero { min-height: 300px; padding: 1.3rem; }
            .cg-hero-copy { width: 100%; }
            .cg-hero::before, .cg-hero::after { opacity: .18; }
        }

        @media (prefers-reduced-motion: reduce) {
            html { scroll-behavior: auto; }
            *, *::before, *::after {
                animation-duration: .01ms !important;
                animation-iteration-count: 1 !important;
                transition-duration: .01ms !important;
            }
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==========================================================
# DATA LOADING HELPERS
# ==========================================================

@st.cache_data(show_spinner=False)
def load_model_report() -> Optional[pd.DataFrame]:
    if not MODEL_REPORT_PATH.exists():
        return None

    try:
        return pd.read_csv(MODEL_REPORT_PATH)
    except Exception:
        return None


@st.cache_data(show_spinner=False)
def load_project_summary() -> Optional[dict]:
    if not PROJECT_SUMMARY_PATH.exists():
        return None

    try:
        with PROJECT_SUMMARY_PATH.open("r", encoding="utf-8") as file:
            return json.load(file)
    except Exception:
        return None


def load_pipeline_log() -> str:
    if not PIPELINE_LOG_PATH.exists():
        return ""

    try:
        return PIPELINE_LOG_PATH.read_text(
            encoding="utf-8",
            errors="replace",
        )
    except Exception as error:
        return f"Unable to read pipeline log:\n{error}"


def get_saved_chart_paths() -> list[Path]:
    if not CHARTS_DIR.exists():
        return []

    return sorted(
        path
        for path in CHARTS_DIR.glob("*.png")
        if path.is_file()
    )


def clear_cached_reports() -> None:
    load_model_report.clear()
    load_project_summary.clear()


# ==========================================================
# LIVE DATA AND CHART HELPERS
# ==========================================================

@st.cache_data(show_spinner=False)
def load_training_data() -> Optional[pd.DataFrame]:
    for path in TRAINING_FILE_CANDIDATES:
        if path.exists():
            try:
                return pd.read_csv(path)
            except Exception:
                continue
    if DATA_DIR.exists():
        for path in DATA_DIR.glob("*.csv"):
            if "train" in path.name.lower():
                try:
                    return pd.read_csv(path)
                except Exception:
                    continue
    return None

def style_figure(fig: go.Figure, height: int = 420) -> go.Figure:
    fig.update_layout(
        template="plotly_dark", height=height,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#dbeafe", family="Inter, Segoe UI, sans-serif"),
        margin=dict(l=35, r=25, t=70, b=40),
        legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hoverlabel=dict(bgcolor="#0b213b", font_color="#f8fafc", bordercolor="#36a3ff"),
        transition=dict(duration=650, easing="cubic-in-out"),
        colorway=["#2478ff", "#10bfb3", "#8057e9", "#ff4458", "#f59e0b", "#36a3ff"],
    )
    fig.update_xaxes(showgrid=True, gridcolor="rgba(148,163,184,.10)", zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="rgba(148,163,184,.10)", zeroline=False)
    return fig

def plot_chart(fig: go.Figure, key: str) -> None:
    st.plotly_chart(
        style_figure(fig), use_container_width=True, key=key,
        config={"displaylogo": False, "responsive": True, "scrollZoom": True, "modeBarButtonsToRemove": ["lasso2d"]},
    )

def churn_column(df: pd.DataFrame) -> Optional[str]:
    return next((c for c in df.columns if c.strip().lower() == "churn"), None)

# ==========================================================
# PIPELINE EXECUTION
# ==========================================================

def run_main_pipeline() -> Optional[subprocess.CompletedProcess]:
    if not MAIN_FILE_PATH.exists():
        st.error(f"main.py was not found at:\n{MAIN_FILE_PATH}")
        return None

    environment = os.environ.copy()
    environment["PYTHONIOENCODING"] = "utf-8"
    environment["PYTHONUTF8"] = "1"
    environment["LIVE_CHARTS"] = "0"

    try:
        return subprocess.run(
            [sys.executable, str(MAIN_FILE_PATH)],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=environment,
            check=False,
        )
    except Exception as error:
        st.error(f"Unable to run main.py: {error}")
        return None


def show_pipeline_output(result: Optional[subprocess.CompletedProcess]) -> None:
    if result is None:
        st.error("The pipeline did not return an execution result.")
        return

    return_code = getattr(result, "returncode", None)
    stdout_text = (getattr(result, "stdout", None) or "").strip()
    stderr_text = (getattr(result, "stderr", None) or "").strip()
    saved_log_text = load_pipeline_log().strip()

    if return_code == 0:
        st.success("Machine-learning pipeline completed successfully.")
    else:
        st.error(
            f"Pipeline execution failed with exit code {return_code}."
        )

    output_text = stdout_text or saved_log_text

    if output_text:
        with st.expander("View pipeline output", expanded=False):
            st.code(output_text, language="text")
    else:
        st.info("The pipeline did not generate standard output.")

    if stderr_text:
        with st.expander("View error details", expanded=True):
            st.code(stderr_text, language="text")


# ==========================================================
# DISPLAY HELPERS
# ==========================================================

def _is_missing(value: object) -> bool:
    """Return True for None, NaN, empty strings, and other missing values."""

    if value is None:
        return True

    if isinstance(value, str):
        return not value.strip() or value.strip().lower() in {
            "none",
            "null",
            "nan",
        }

    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def safe_text(value: object, default: str = "N/A") -> str:
    if _is_missing(value):
        return default
    return str(value)


def safe_int(value: object, default: int = 0) -> int:
    if _is_missing(value):
        return default

    try:
        return int(float(value))
    except (TypeError, ValueError, OverflowError):
        return default


def safe_float(value: object) -> Optional[float]:
    if _is_missing(value):
        return None

    try:
        return float(value)
    except (TypeError, ValueError, OverflowError):
        return None


def format_score(value: object, digits: int = 4) -> str:
    numeric_value = safe_float(value)
    if numeric_value is None:
        return "N/A"
    return f"{numeric_value:.{digits}f}"


def format_seconds(value: object) -> str:
    numeric_value = safe_float(value)
    if numeric_value is None:
        return "N/A"
    return f"{numeric_value:.2f} sec"


def format_memory(value: object) -> str:
    numeric_value = safe_float(value)
    if numeric_value is None:
        return "N/A"
    return f"{numeric_value:.2f} MB"


def format_percent_value(value: object) -> str:
    numeric_value = safe_float(value)
    if numeric_value is None:
        return "N/A"
    return f"{numeric_value:.2f}%"


def _has_any_metric(summary: dict, keys: list[str]) -> bool:
    return any(not _is_missing(summary.get(key)) for key in keys)


def display_summary_metrics(summary: dict) -> None:
    """Display every supported field from reports/project_summary.json."""

    if not isinstance(summary, dict) or not summary:
        st.info("No project summary is available. Run the ML pipeline first.")
        return

    status = safe_text(summary.get("status"), "unknown").lower()

    if status != "success":
        st.info(
            "The project summary exists, but the pipeline has not completed "
            "successfully yet. Pending values are displayed as N/A."
        )

    st.markdown("### Core model metrics")
    core = st.columns(5)
    core[0].metric(
        "Best Model",
        safe_text(summary.get("best_model"), "Not trained"),
    )
    core[1].metric(
        "Accuracy",
        format_score(summary.get("accuracy")),
    )
    core[2].metric(
        "Balanced Accuracy",
        format_score(summary.get("balanced_accuracy")),
    )
    core[3].metric(
        "F1 Score",
        format_score(summary.get("f1_score")),
    )
    core[4].metric(
        "ROC-AUC",
        format_score(summary.get("roc_auc")),
    )

    classification = st.columns(5)
    classification[0].metric(
        "Precision",
        format_score(summary.get("precision")),
    )
    classification[1].metric(
        "Recall",
        format_score(summary.get("recall")),
    )
    classification[2].metric(
        "Specificity",
        format_score(summary.get("specificity")),
    )
    classification[3].metric(
        "PR-AUC",
        format_score(summary.get("pr_auc")),
    )
    classification[4].metric(
        "Best Threshold",
        format_score(summary.get("best_threshold"), digits=3),
    )

    advanced_keys = [
        "f2_score",
        "mcc",
        "false_positive_rate",
        "log_loss",
        "brier_score",
    ]

    if _has_any_metric(summary, advanced_keys):
        st.markdown("### Advanced evaluation")
        advanced = st.columns(5)
        advanced[0].metric(
            "F2 Score",
            format_score(summary.get("f2_score")),
        )
        advanced[1].metric(
            "MCC",
            format_score(summary.get("mcc")),
        )
        advanced[2].metric(
            "False Positive Rate",
            format_score(summary.get("false_positive_rate")),
        )
        advanced[3].metric(
            "Log Loss",
            format_score(summary.get("log_loss")),
        )
        advanced[4].metric(
            "Brier Score",
            format_score(summary.get("brier_score")),
        )

    cv_keys = [
        "cv_balanced_accuracy_mean",
        "cv_f1_mean",
        "cv_roc_auc_mean",
    ]

    if _has_any_metric(summary, cv_keys):
        st.markdown("### Cross-validation")
        cv_metrics = st.columns(3)
        cv_metrics[0].metric(
            "CV Balanced Accuracy",
            format_score(summary.get("cv_balanced_accuracy_mean")),
        )
        cv_metrics[1].metric(
            "CV F1 Mean",
            format_score(summary.get("cv_f1_mean")),
        )
        cv_metrics[2].metric(
            "CV ROC-AUC Mean",
            format_score(summary.get("cv_roc_auc_mean")),
        )

    st.markdown("### Dataset and pipeline")
    dataset = st.columns(5)
    dataset[0].metric(
        "Training Rows",
        f"{safe_int(summary.get('training_rows')):,}",
    )
    dataset[1].metric(
        "Testing Rows",
        f"{safe_int(summary.get('testing_rows')):,}",
    )
    dataset[2].metric(
        "Training Columns",
        f"{safe_int(summary.get('training_columns')):,}",
    )
    dataset[3].metric(
        "Testing Columns",
        f"{safe_int(summary.get('testing_columns')):,}",
    )
    dataset[4].metric(
        "Charts Generated",
        f"{safe_int(summary.get('chart_count')):,}",
    )

    resources = st.columns(4)
    resources[0].metric(
        "Execution Time",
        format_seconds(summary.get("execution_time_seconds")),
    )
    resources[1].metric(
        "Process Memory",
        format_memory(summary.get("process_memory_mb")),
    )
    resources[2].metric(
        "System Memory",
        format_percent_value(summary.get("system_memory_percent")),
    )
    resources[3].metric(
        "Live Charts",
        "Enabled" if bool(summary.get("live_charts_enabled")) else "Disabled",
    )

    explainability = summary.get("explainable_ai")

    if isinstance(explainability, dict):
        st.markdown("### Explainable AI artifacts")
        explainability_metrics = st.columns(4)
        explainability_metrics[0].metric(
            "SHAP Status",
            safe_text(explainability.get("status"), "not_generated")
            .replace("_", " ")
            .title(),
        )
        explainability_metrics[1].metric(
            "Rows Explained",
            f"{safe_int(explainability.get('sampled_rows')):,}",
        )
        explainability_metrics[2].metric(
            "Importance Report",
            "Available"
            if not _is_missing(explainability.get("importance_report_path"))
            else "Not generated",
        )
        explainability_metrics[3].metric(
            "SHAP Charts",
            str(
                sum(
                    not _is_missing(explainability.get(key))
                    for key in [
                        "global_chart_path",
                        "beeswarm_chart_path",
                    ]
                )
            ),
        )

        if explainability.get("error"):
            st.warning(
                "SHAP generation reported an error: "
                f"{safe_text(explainability.get('error'))}"
            )

    with st.expander("Artifact locations", expanded=False):
        st.code(
            "\n".join(
                [
                    f"Model report: {safe_text(summary.get('model_report_path'))}",
                    f"Pipeline log: {safe_text(summary.get('pipeline_log_path'))}",
                    f"Charts directory: {safe_text(summary.get('charts_directory'))}",
                ]
            ),
            language="text",
        )


def display_saved_charts(limit: Optional[int] = None) -> None:
    chart_paths = get_saved_chart_paths()

    if limit is not None:
        chart_paths = chart_paths[:limit]

    if not chart_paths:
        st.info("No saved charts were found. Run the ML pipeline first.")
        return

    columns = st.columns(2)

    for index, chart_path in enumerate(chart_paths):
        title = chart_path.stem.replace("_", " ").title()

        with columns[index % 2]:
            st.subheader(title)
            st.image(str(chart_path), use_container_width=True)


def build_probability_gauge(probability: float) -> go.Figure:
    figure = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=probability,
            number={"suffix": "%"},
            title={"text": "Churn Probability"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"thickness": 0.3, "color": "#38bdf8"},
                "bgcolor": "rgba(0,0,0,0)",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 30], "color": "rgba(34,197,94,.28)"},
                    {"range": [30, 60], "color": "rgba(245,158,11,.26)"},
                    {"range": [60, 80], "color": "rgba(249,115,22,.28)"},
                    {"range": [80, 100], "color": "rgba(239,68,68,.30)"},
                ],
            },
        )
    )

    figure.update_layout(
        height=330,
        margin=dict(l=30, r=30, t=60, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#dbeafe"),
    )

    return figure


def risk_recommendation(prediction: str, risk: str) -> str:
    prediction_text = str(prediction).strip().lower()
    risk_text = str(risk).strip().lower()

    if prediction_text == "churn" or risk_text in {"high", "critical"}:
        return (
            "Assign priority support, investigate recent complaints, "
            "offer a retention incentive, and contact the customer directly."
        )

    if risk_text == "medium":
        return (
            "Monitor the account, send a satisfaction survey, and provide "
            "a targeted loyalty or engagement offer."
        )

    return (
        "Continue regular engagement and loyalty activities. "
        "No urgent retention action is currently required."
    )


def page_header(title: str, subtitle: str, eyebrow: str = "Customer Intelligence") -> None:
    st.markdown(
        f"""
        <div class="hero">
            <div class="eyebrow">✦ {eyebrow}</div>
            <div class="hero-title">{title}</div>
            <div class="hero-subtitle">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def compact_header(title: str, subtitle: str) -> None:
    st.markdown(
        f"<div class='page-title'>{title}</div>"
        f"<div class='page-subtitle'>{subtitle}</div>",
        unsafe_allow_html=True,
    )


def _safe_text(value: object) -> str:
    """Escape dynamic values before placing them in UI-only HTML."""

    return html.escape(str(value))


def render_kpi_grid(cards: list[dict]) -> None:
    """Render the compact KPI cards used throughout the reference screens."""

    card_markup = []
    grid_class = f"cg-kpi-grid--{len(cards)}"

    for card in cards:
        accent = _safe_text(card.get("accent", "#1976ff"))
        card_markup.append(
            f'<div class="cg-kpi" style="--card-accent:{accent}">'
            f'<div class="cg-kpi-icon">'
            f'{_safe_text(card.get("icon", "●"))}'
            f"</div>"
            f"<div>"
            f'<div class="cg-kpi-label">'
            f'{_safe_text(card.get("label", ""))}'
            f"</div>"
            f'<div class="cg-kpi-value">'
            f'{_safe_text(card.get("value", "—"))}'
            f"</div>"
            f'<div class="cg-kpi-note">'
            f'{_safe_text(card.get("note", ""))}'
            f"</div>"
            f"</div>"
            f"</div>"
        )

    st.markdown(
        f'<div class="cg-kpi-grid {grid_class}">'
        + "".join(card_markup)
        + "</div>",
        unsafe_allow_html=True,
    )


def render_single_result(
    prediction: str,
    probability: float,
    risk: str,
    recommendation: str,
) -> None:
    """Render the reference circular result panel without changing prediction logic."""

    probability = max(0.0, min(100.0, float(probability)))
    risk_text = str(risk).strip().lower()
    risk_color = (
        "#ff3f4f"
        if risk_text in {"high", "critical"}
        else "#ffab24"
        if risk_text == "medium"
        else "#13c4bb"
    )
    outcome = (
        "Likely to Churn"
        if str(prediction).strip().lower() == "churn"
        else "Likely to Stay"
    )

    st.markdown(
        f"""
        <div class="cg-result">
            <div class="cg-risk-ring"
                 style="--risk-value:{probability:.2f};--risk-color:{risk_color}">
                <span>{probability:.0f}%</span>
            </div>
            <div class="cg-risk-badge" style="--risk-color:{risk_color}">
                {_safe_text(risk)} Risk
            </div>
            <div class="cg-result-label">{_safe_text(outcome)}</div>
            <div class="cg-actions">
                <strong>♢ Recommended Actions</strong><br>
                {_safe_text(recommendation)}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_feature_strip(customer: dict) -> None:
    """Render the six profile cards shown below the single-prediction panel."""

    feature_cards = [
        ("A", "Age", customer.get("Age", "—"), "years", "#2787fa"),
        ("T", "Tenure", customer.get("Tenure", "—"), "months", "#2787fa"),
        ("U", "Usage Frequency", customer.get("Usage Frequency", "—"), "per month", "#2787fa"),
        ("S", "Support Calls", customer.get("Support Calls", "—"), "last 6 months", "#9b5cff"),
        ("P", "Payment Delay", customer.get("Payment Delay", "—"), "days", "#ffab24"),
        ("I", "Last Interaction", customer.get("Last Interaction", "—"), "days ago", "#13c4bb"),
    ]

    markup = []
    for icon, label, value, unit, accent in feature_cards:
        markup.append(
            f'<div class="cg-feature" style="--feature-accent:{accent}">'
            f'<div class="cg-feature-icon">{icon}</div>'
            f"<div>"
            f"<small>{_safe_text(label)}</small>"
            f"<b>{_safe_text(value)}</b>"
            f"<em>{_safe_text(unit)}</em>"
            f"</div>"
            f"</div>"
        )

    st.markdown(
        '<div class="cg-feature-grid">'
        + "".join(markup)
        + "</div>",
        unsafe_allow_html=True,
    )


def build_home_model_chart(report: Optional[pd.DataFrame]) -> Optional[go.Figure]:
    """Create the three-model accuracy chart used in the Home reference."""

    if (
        report is None
        or report.empty
        or "Model" not in report.columns
        or "Accuracy" not in report.columns
    ):
        return None

    chart_data = report[["Model", "Accuracy"]].copy()
    chart_data["Accuracy"] = pd.to_numeric(
        chart_data["Accuracy"],
        errors="coerce",
    )
    chart_data = chart_data.dropna(subset=["Accuracy"])

    if chart_data.empty:
        return None

    if float(chart_data["Accuracy"].max()) <= 1.0:
        chart_data["Accuracy"] *= 100.0

    colors = ["#1976ff", "#13b8ae", "#8b5cf6"]
    figure = go.Figure(
        go.Bar(
            x=chart_data["Model"],
            y=chart_data["Accuracy"],
            text=[f"{value:.2f}%" for value in chart_data["Accuracy"]],
            textposition="outside",
            marker_color=colors[: len(chart_data)],
            hovertemplate="%{x}: %{y:.2f}%<extra></extra>",
        )
    )
    figure.update_layout(
        title="Model Performance",
        yaxis_title="Accuracy (%)",
        xaxis_title="",
        yaxis_range=[0, max(100, float(chart_data["Accuracy"].max()) + 8)],
        showlegend=False,
    )
    return style_plotly(figure, height=390)


def build_home_risk_chart(data: Optional[pd.DataFrame]) -> Optional[go.Figure]:
    """Create the retained-versus-churned donut used in the Home reference."""

    if data is None or data.empty:
        return None

    target = churn_column(data)
    if target is None:
        return None

    target_values = data[target]
    if pd.api.types.is_numeric_dtype(target_values):
        churned = int(pd.to_numeric(target_values, errors="coerce").fillna(0).gt(0).sum())
    else:
        churned = int(
            target_values.astype(str).str.strip().str.lower().isin(
                {"1", "yes", "true", "churn", "churned"}
            ).sum()
        )

    retained = max(0, int(len(data)) - churned)
    figure = go.Figure(
        go.Pie(
            labels=["High Risk", "Low Risk"],
            values=[churned, retained],
            hole=.58,
            marker_colors=["#ff3f4f", "#13b8ae"],
            textinfo="percent",
            hovertemplate="%{label}: %{value:,}<extra></extra>",
        )
    )
    figure.add_annotation(
        text=f"<b>{len(data):,}</b><br><span style='font-size:11px'>Customers</span>",
        x=.5,
        y=.5,
        showarrow=False,
        font=dict(color="#f8fafc", size=18),
    )
    figure.update_layout(
        title="Risk Overview",
        showlegend=True,
        legend=dict(orientation="v", x=1.02, y=.75),
    )
    return style_plotly(figure, height=390)


def _binary_churn_series(data: pd.DataFrame) -> Optional[pd.Series]:
    """Return the existing churn target as a zero/one series for UI charts."""

    target = churn_column(data)
    if target is None:
        return None

    values = data[target]
    if pd.api.types.is_numeric_dtype(values):
        return (
            pd.to_numeric(values, errors="coerce")
            .fillna(0)
            .gt(0)
            .astype(int)
        )

    return (
        values.astype(str)
        .str.strip()
        .str.lower()
        .isin({"1", "yes", "true", "churn", "churned"})
        .astype(int)
    )


def build_contract_analysis(data: pd.DataFrame) -> Optional[go.Figure]:
    """Build the reference churn/retention comparison by contract length."""

    if "Contract Length" not in data.columns:
        return None
    churn = _binary_churn_series(data)
    if churn is None:
        return None

    chart_data = data[["Contract Length"]].copy()
    chart_data["Churn Rate (%)"] = churn * 100
    chart_data = (
        chart_data.groupby("Contract Length", dropna=False)["Churn Rate (%)"]
        .mean()
        .reset_index()
    )
    chart_data["Retention Rate (%)"] = 100 - chart_data["Churn Rate (%)"]
    melted = chart_data.melt(
        id_vars="Contract Length",
        value_vars=["Churn Rate (%)", "Retention Rate (%)"],
        var_name="Metric",
        value_name="Rate",
    )
    figure = px.bar(
        melted,
        x="Contract Length",
        y="Rate",
        color="Metric",
        barmode="group",
        text_auto=".1f",
        title="Contract Length Analysis",
        color_discrete_map={
            "Churn Rate (%)": "#ff3f4f",
            "Retention Rate (%)": "#2787fa",
        },
    )
    figure.update_layout(yaxis_range=[0, 108], yaxis_title="")
    return style_plotly(figure, height=330)


def build_subscription_analysis(data: pd.DataFrame) -> Optional[go.Figure]:
    """Build the reference horizontal subscription churn-rate chart."""

    if "Subscription Type" not in data.columns:
        return None
    churn = _binary_churn_series(data)
    if churn is None:
        return None

    chart_data = data[["Subscription Type"]].copy()
    chart_data["Churn Rate (%)"] = churn * 100
    chart_data = (
        chart_data.groupby("Subscription Type", dropna=False)["Churn Rate (%)"]
        .mean()
        .sort_values()
        .reset_index()
    )
    figure = px.bar(
        chart_data,
        x="Churn Rate (%)",
        y="Subscription Type",
        orientation="h",
        text_auto=".1f",
        title="Subscription Type Analysis",
        color_discrete_sequence=["#ff3f4f"],
    )
    figure.update_traces(texttemplate="%{x:.1f}%", textposition="outside")
    return style_plotly(figure, height=330)


def build_tenure_distribution(data: pd.DataFrame) -> Optional[go.Figure]:
    """Build the compact blue tenure distribution shown in the reference."""

    if "Tenure" not in data.columns:
        return None
    tenure = pd.to_numeric(data["Tenure"], errors="coerce").dropna()
    if tenure.empty:
        return None

    figure = go.Figure(
        go.Histogram(
            x=tenure,
            nbinsx=22,
            marker_color="#2787fa",
            opacity=.78,
            hovertemplate="Tenure: %{x}<br>Customers: %{y}<extra></extra>",
        )
    )
    figure.update_layout(
        title="Customer Tenure Distribution",
        xaxis_title="Tenure (Months)",
        yaxis_title="Customers",
    )
    return style_plotly(figure, height=330)


def navigate_to(page_name: str) -> None:
    """Switch the existing sidebar navigation from a reference-style CTA."""

    st.session_state["main_navigation"] = page_name



def build_shap_executive_summary(
    importance_table: pd.DataFrame,
    top_n: int = 5,
) -> list[str]:
    """Translate global SHAP importance into plain business language."""

    if importance_table is None or importance_table.empty:
        return []

    ordered_table = importance_table.copy()

    if "Mean Absolute SHAP Value" in ordered_table.columns:
        ordered_table = ordered_table.sort_values(
            "Mean Absolute SHAP Value",
            ascending=False,
        )

    top_features = ordered_table.head(top_n)
    insights = [
        (
            "This global SHAP analysis shows which inputs the model relied on "
            "most across the explained customers. A larger importance means "
            "more influence on predictions, not that the feature causes churn."
        )
    ]

    for position, (_, row) in enumerate(
        top_features.iterrows(),
        start=1,
    ):
        feature = humanize_shap_feature(
            row.get("Feature", "Unknown feature")
        )
        importance = float(row.get("Importance (%)", 0.0))

        if position == 1:
            insights.append(
                f"**{feature}** received the most attention from the model, "
                f"accounting for about **{importance:.1f}%** of the total "
                "measured SHAP influence."
            )
        else:
            insights.append(
                f"**{feature}** is the #{position} most influential input at "
                f"about **{importance:.1f}%** of total measured influence."
            )

    return insights


SHAP_FEATURE_LABELS = {
    "Age": "customer age",
    "Gender": "gender category",
    "Tenure": "length of the customer relationship",
    "Usage Frequency": "product usage frequency",
    "Support Calls": "number of support calls",
    "Payment Delay": "payment-delay behaviour",
    "Subscription Type": "subscription plan",
    "Contract Length": "contract commitment",
    "Total Spend": "total customer spend",
    "Last Interaction": "time since the last interaction",
}


SHAP_ACTIONS = {
    "Support Calls": (
        "review unresolved support cases and start service-recovery outreach"
    ),
    "Payment Delay": (
        "offer payment assistance or a suitable reminder plan"
    ),
    "Usage Frequency": (
        "review product adoption and provide targeted engagement support"
    ),
    "Last Interaction": (
        "contact the customer and re-establish active engagement"
    ),
    "Tenure": (
        "use lifecycle-appropriate onboarding or loyalty engagement"
    ),
    "Contract Length": (
        "review contract fit and present an appropriate commitment option"
    ),
    "Subscription Type": (
        "review whether the current plan still matches the customer's needs"
    ),
    "Total Spend": (
        "provide a value-based offer appropriate to the customer's account"
    ),
    "Age": (
        "base outreach on behavioural factors rather than age"
    ),
    "Gender": (
        "base outreach on behavioural factors rather than gender"
    ),
}


def match_original_feature(feature_name: object) -> Optional[str]:
    """Match a transformed model feature to its original customer field."""

    normalized_name = (
        str(feature_name)
        .replace("__", " ")
        .replace("_", " ")
        .lower()
    )

    matches = [
        original_name
        for original_name in SHAP_FEATURE_LABELS
        if original_name.lower() in normalized_name
    ]

    if not matches:
        return None

    return max(
        matches,
        key=len,
    )


def humanize_shap_feature(feature_name: object) -> str:
    """Convert transformed pipeline feature names into readable labels."""

    raw_name = str(feature_name)
    original_name = match_original_feature(raw_name)

    cleaned_name = raw_name

    for prefix in [
        "numeric__",
        "categorical__",
        "remainder__",
        "num__",
        "cat__",
    ]:
        cleaned_name = cleaned_name.replace(
            prefix,
            "",
        )

    cleaned_name = cleaned_name.replace(
        "__",
        " - ",
    ).replace(
        "_",
        " ",
    )
    cleaned_name = " ".join(
        cleaned_name.split()
    )

    if original_name is None:
        return cleaned_name

    category_suffix = cleaned_name

    if category_suffix.lower().startswith(
        original_name.lower()
    ):
        category_suffix = category_suffix[
            len(original_name):
        ].strip(" -=")

    if category_suffix:
        return (
            f"{original_name} = "
            f"{category_suffix}"
        )

    return original_name


def _format_customer_value(value: object) -> str:
    """Format a raw customer value without exposing scaled model values."""

    if value is None or (
        isinstance(value, float)
        and np.isnan(value)
    ):
        return ""

    if isinstance(value, (float, np.floating)):
        if float(value).is_integer():
            return f"{int(value):,}"
        return f"{float(value):,.2f}"

    return str(value)


def _shap_impact_strength(
    absolute_contribution: float,
    maximum_contribution: float,
) -> str:
    """Describe a contribution relative to the strongest local driver."""

    if maximum_contribution <= 0:
        return "minimal"

    relative_strength = (
        absolute_contribution
        / maximum_contribution
    )

    if relative_strength >= 0.75:
        return "very strong"
    if relative_strength >= 0.45:
        return "strong"
    if relative_strength >= 0.20:
        return "moderate"
    return "small"


def _shap_driver_sentence(
    row: pd.Series,
    customer_features: Optional[dict],
    maximum_contribution: float,
    increases_risk: bool,
) -> str:
    """Create one evidence-based sentence for a local SHAP driver."""

    raw_feature = row.get(
        "Feature",
        "Unknown feature",
    )
    readable_feature = humanize_shap_feature(
        raw_feature
    )
    original_feature = match_original_feature(
        raw_feature
    )
    contribution = float(
        row.get(
            "SHAP Contribution",
            0.0,
        )
    )
    strength = _shap_impact_strength(
        abs(contribution),
        maximum_contribution,
    )

    value_text = ""

    if (
        original_feature
        and customer_features
        and original_feature in customer_features
    ):
        formatted_value = _format_customer_value(
            customer_features[
                original_feature
            ]
        )

        if formatted_value:
            value_text = (
                f" The customer's recorded value is "
                f"**{formatted_value}**."
            )

    direction_text = (
        "pushed the prediction toward churn"
        if increases_risk
        else "pushed the prediction toward retention"
    )

    return (
        f"**{readable_feature}** {direction_text} and had a "
        f"**{strength}** effect for this customer "
        f"(SHAP {contribution:+.4f}).{value_text}"
    )


def build_human_readable_shap_summary(
    prediction: object,
    probability: float,
    risk: object,
    contribution_table: pd.DataFrame,
    customer_features: Optional[dict] = None,
    maximum_drivers: int = 3,
) -> str:
    """Build a local, human-readable narrative using only SHAP evidence."""

    if (
        contribution_table is None
        or contribution_table.empty
        or "SHAP Contribution"
        not in contribution_table.columns
    ):
        return (
            "A SHAP explanation is not available for this prediction, so a "
            "human-readable driver summary cannot be generated."
        )

    analysis_table = contribution_table.copy()
    analysis_table["SHAP Contribution"] = pd.to_numeric(
        analysis_table["SHAP Contribution"],
        errors="coerce",
    ).fillna(0.0)
    analysis_table["Absolute Contribution"] = (
        analysis_table["SHAP Contribution"].abs()
    )
    analysis_table = analysis_table.sort_values(
        "Absolute Contribution",
        ascending=False,
    )

    maximum_contribution = float(
        analysis_table[
            "Absolute Contribution"
        ].max()
    )

    risk_drivers = (
        analysis_table[
            analysis_table[
                "SHAP Contribution"
            ] > 0
        ]
        .head(maximum_drivers)
    )
    protective_factors = (
        analysis_table[
            analysis_table[
                "SHAP Contribution"
            ] < 0
        ]
        .head(maximum_drivers)
    )

    lines = [
        "#### What the model concluded",
        (
            f"The model classified this customer as **{prediction}**, with a "
            f"**{float(probability):.1f}%** estimated churn probability and a "
            f"**{risk}** risk level. SHAP was then used to explain which inputs "
            "moved this specific prediction."
        ),
        "",
        "#### Factors that increased churn risk",
    ]

    if risk_drivers.empty:
        lines.append(
            "- No customer input made a meaningful positive push toward churn."
        )
    else:
        for _, row in risk_drivers.iterrows():
            lines.append(
                "- "
                + _shap_driver_sentence(
                    row,
                    customer_features,
                    maximum_contribution,
                    increases_risk=True,
                )
            )

    lines.extend(
        [
            "",
            "#### Factors that reduced churn risk",
        ]
    )

    if protective_factors.empty:
        lines.append(
            "- No customer input made a meaningful negative push toward retention."
        )
    else:
        for _, row in protective_factors.iterrows():
            lines.append(
                "- "
                + _shap_driver_sentence(
                    row,
                    customer_features,
                    maximum_contribution,
                    increases_risk=False,
                )
            )

    positive_force = float(
        analysis_table.loc[
            analysis_table[
                "SHAP Contribution"
            ] > 0,
            "SHAP Contribution",
        ].sum()
    )
    protective_force = abs(
        float(
            analysis_table.loc[
                analysis_table[
                    "SHAP Contribution"
                ] < 0,
                "SHAP Contribution",
            ].sum()
        )
    )

    if positive_force > protective_force:
        balance_text = (
            "The combined risk-increasing signals were stronger than the "
            "protective signals."
        )
    elif protective_force > positive_force:
        balance_text = (
            "The combined protective signals were stronger than the "
            "risk-increasing signals."
        )
    else:
        balance_text = (
            "The risk-increasing and protective signals were closely balanced."
        )

    lines.extend(
        [
            "",
            "#### Overall SHAP reading",
            balance_text,
        ]
    )

    if not risk_drivers.empty:
        leading_feature = match_original_feature(
            risk_drivers.iloc[0].get(
                "Feature",
                "",
            )
        )
        action = SHAP_ACTIONS.get(
            leading_feature,
            (
                "review the strongest behavioural risk signal and contact the "
                "customer with a targeted retention response"
            ),
        )
        lines.extend(
            [
                "",
                "#### SHAP-guided next step",
                (
                    "Start with the strongest risk driver: "
                    f"**{humanize_shap_feature(risk_drivers.iloc[0]['Feature'])}**. "
                    f"A practical next step is to {action}."
                ),
            ]
        )

    lines.extend(
        [
            "",
            (
                "> SHAP explains how this model produced the prediction. It "
                "shows model influence, not proof that any feature caused churn."
            ),
        ]
    )

    return "\n".join(lines)


def build_interactive_shap_bar(
    importance_table: pd.DataFrame,
    maximum_features: int = 15,
) -> go.Figure:
    """Build an interactive horizontal SHAP importance chart."""

    chart_data = (
        importance_table.head(maximum_features)
        .sort_values("Mean Absolute SHAP Value", ascending=True)
        .copy()
    )

    figure = px.bar(
        chart_data,
        x="Mean Absolute SHAP Value",
        y="Feature",
        orientation="h",
        color="Importance (%)",
        text="Importance (%)",
        title="Interactive Global Feature Importance",
        labels={
            "Mean Absolute SHAP Value": "Mean |SHAP value|",
            "Feature": "",
            "Importance (%)": "Importance (%)",
        },
        color_continuous_scale="Turbo",
        hover_data={
            "Rank": True,
            "Mean Absolute SHAP Value": ":.6f",
            "Importance (%)": ":.2f",
        },
    )

    figure.update_traces(
        texttemplate="%{text:.1f}%",
        textposition="outside",
        cliponaxis=False,
    )

    figure.update_layout(
        coloraxis_showscale=False,
        yaxis=dict(categoryorder="total ascending"),
        margin=dict(l=30, r=70, t=70, b=35),
    )

    return style_plotly(figure, height=520)


def build_customer_contribution_chart(
    contribution_table: pd.DataFrame,
    maximum_features: int = 12,
) -> go.Figure:
    """Build an interactive customer-level SHAP contribution chart."""

    chart_data = (
        contribution_table.head(maximum_features)
        .sort_values("SHAP Contribution", ascending=True)
        .copy()
    )

    chart_data["Direction"] = np.where(
        chart_data["SHAP Contribution"] > 0,
        "Increases churn risk",
        np.where(
            chart_data["SHAP Contribution"] < 0,
            "Decreases churn risk",
            "Neutral",
        ),
    )

    figure = px.bar(
        chart_data,
        x="SHAP Contribution",
        y="Feature",
        orientation="h",
        color="Direction",
        text="SHAP Contribution",
        title="Strongest Customer-Level Drivers",
        color_discrete_map={
            "Increases churn risk": "#ef4444",
            "Decreases churn risk": "#22c55e",
            "Neutral": "#94a3b8",
        },
        hover_data={
            "Feature Value": ":.4f",
            "Absolute Contribution": ":.6f",
        },
    )

    figure.update_traces(
        texttemplate="%{text:+.3f}",
        textposition="outside",
        cliponaxis=False,
    )

    figure.add_vline(
        x=0,
        line_width=1,
        line_dash="dash",
        line_color="rgba(226,232,240,.55)",
    )

    figure.update_layout(
        legend_title_text="Effect",
        margin=dict(l=30, r=70, t=70, b=35),
    )

    return style_plotly(figure, height=500)


def style_plotly(figure: go.Figure, height: Optional[int] = None) -> go.Figure:
    figure.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e7f0fc", family="Inter, Segoe UI, sans-serif"),
        title_font=dict(size=20),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(
            bgcolor="#0b213b",
            font_color="#f8fafc",
            bordercolor="#36a3ff",
        ),
        colorway=[
            "#2478ff",
            "#10bfb3",
            "#8057e9",
            "#ff4458",
            "#f59e0b",
            "#36a3ff",
        ],
        transition=dict(
            duration=450,
            easing="cubic-in-out",
        ),
        margin=dict(l=30, r=25, t=65, b=35),
    )
    figure.update_xaxes(
        gridcolor="rgba(114,151,190,.12)",
        zerolinecolor="rgba(114,151,190,.20)",
    )
    figure.update_yaxes(
        gridcolor="rgba(114,151,190,.12)",
        zerolinecolor="rgba(114,151,190,.20)",
    )
    if height is not None:
        figure.update_layout(height=height)
    return figure



def build_prediction_donut(
    probability: float,
) -> go.Figure:
    """Build a churn-versus-retention probability donut."""

    safe_probability = max(
        0.0,
        min(100.0, float(probability)),
    )

    figure = go.Figure(
        data=[
            go.Pie(
                labels=[
                    "Churn Probability",
                    "Retention Probability",
                ],
                values=[
                    safe_probability,
                    100.0 - safe_probability,
                ],
                hole=0.68,
                textinfo="label+percent",
                hovertemplate=(
                    "%{label}: %{value:.2f}%"
                    "<extra></extra>"
                ),
            )
        ]
    )

    figure.add_annotation(
        text=f"{safe_probability:.1f}%",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(
            size=28,
            color="#f8fafc",
        ),
    )

    figure.update_layout(
        title="Churn vs Retention Probability",
        showlegend=True,
    )

    return style_plotly(
        figure,
        height=390,
    )


def build_customer_profile_radar(
    customer: dict,
) -> go.Figure:
    """Create a normalized customer-profile radar chart."""

    profile_config = {
        "Age": (18.0, 80.0),
        "Tenure": (1.0, 72.0),
        "Usage Frequency": (1.0, 30.0),
        "Support Calls": (0.0, 15.0),
        "Payment Delay": (0.0, 60.0),
        "Total Spend": (0.0, 10000.0),
        "Last Interaction": (1.0, 60.0),
    }

    labels = []
    normalized_values = []

    for feature, (minimum, maximum) in profile_config.items():
        value = float(customer.get(feature, minimum))
        normalized = (
            (value - minimum)
            / (maximum - minimum)
            * 100.0
        )
        labels.append(feature)
        normalized_values.append(
            max(0.0, min(100.0, normalized))
        )

    labels.append(labels[0])
    normalized_values.append(normalized_values[0])

    figure = go.Figure(
        data=[
            go.Scatterpolar(
                r=normalized_values,
                theta=labels,
                fill="toself",
                name="Customer profile",
                hovertemplate=(
                    "%{theta}: %{r:.1f}/100"
                    "<extra></extra>"
                ),
            )
        ]
    )

    figure.update_layout(
        title="Normalized Customer Profile",
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 100],
            )
        ),
        showlegend=False,
    )

    return style_plotly(
        figure,
        height=440,
    )


def build_customer_feature_bar(
    customer: dict,
) -> go.Figure:
    """Build a normalized bar chart for numerical customer inputs."""

    feature_limits = {
        "Age": 80.0,
        "Tenure": 72.0,
        "Usage Frequency": 30.0,
        "Support Calls": 15.0,
        "Payment Delay": 60.0,
        "Total Spend": 10000.0,
        "Last Interaction": 60.0,
    }

    rows = []

    for feature, maximum in feature_limits.items():
        raw_value = float(customer.get(feature, 0.0))
        rows.append(
            {
                "Feature": feature,
                "Normalized Value (%)": max(
                    0.0,
                    min(
                        100.0,
                        raw_value / maximum * 100.0,
                    ),
                ),
                "Actual Value": raw_value,
            }
        )

    chart_data = (
        pd.DataFrame(rows)
        .sort_values(
            "Normalized Value (%)",
            ascending=True,
        )
    )

    figure = px.bar(
        chart_data,
        x="Normalized Value (%)",
        y="Feature",
        orientation="h",
        text="Actual Value",
        title="Customer Input Profile",
        hover_data={
            "Actual Value": True,
            "Normalized Value (%)": ":.1f",
        },
    )

    figure.update_traces(
        textposition="outside",
    )

    figure.update_layout(
        xaxis_range=[0, 110],
        xaxis_title="Normalized feature level (%)",
        yaxis_title="",
    )

    return style_plotly(
        figure,
        height=440,
    )


def build_batch_risk_distribution(
    output: pd.DataFrame,
) -> Optional[go.Figure]:
    """Build the risk-level distribution chart."""

    if "Risk Level" not in output.columns:
        return None

    risk_counts = (
        output["Risk Level"]
        .fillna("Unknown")
        .astype(str)
        .value_counts()
        .rename_axis("Risk Level")
        .reset_index(name="Customers")
    )

    figure = px.bar(
        risk_counts,
        x="Risk Level",
        y="Customers",
        text="Customers",
        title="Customers by Risk Level",
    )

    figure.update_traces(
        textposition="outside",
    )

    return style_plotly(
        figure,
        height=420,
    )


def build_batch_probability_histogram(
    output: pd.DataFrame,
) -> Optional[go.Figure]:
    """Build the batch churn-probability histogram."""

    probability_column = "Churn Probability (%)"

    if probability_column not in output.columns:
        return None

    probability_data = output.copy()
    probability_data[probability_column] = pd.to_numeric(
        probability_data[probability_column],
        errors="coerce",
    )

    figure = px.histogram(
        probability_data,
        x=probability_column,
        color=(
            "Prediction"
            if "Prediction" in probability_data.columns
            else None
        ),
        nbins=20,
        opacity=0.82,
        barmode="overlay",
        title="Churn Probability Distribution",
    )

    figure.update_layout(
        xaxis_title="Churn Probability (%)",
        yaxis_title="Customers",
    )

    return style_plotly(
        figure,
        height=420,
    )


def build_batch_segment_chart(
    output: pd.DataFrame,
    segment_column: str,
) -> Optional[go.Figure]:
    """Compare predicted churn rate across a customer segment."""

    if (
        segment_column not in output.columns
        or "Prediction" not in output.columns
    ):
        return None

    segment_data = output[
        [
            segment_column,
            "Prediction",
        ]
    ].copy()

    segment_data[segment_column] = (
        segment_data[segment_column]
        .fillna("Missing")
        .astype(str)
    )

    segment_data["Predicted Churn"] = (
        segment_data["Prediction"]
        .astype(str)
        .str.strip()
        .str.lower()
        .eq("churn")
        .astype(int)
    )

    segment_summary = (
        segment_data.groupby(
            segment_column,
            dropna=False,
        )["Predicted Churn"]
        .agg(
            Predicted_Churn_Rate="mean",
            Customers="count",
        )
        .reset_index()
    )

    segment_summary["Predicted Churn Rate (%)"] = (
        segment_summary["Predicted_Churn_Rate"]
        * 100.0
    )

    figure = px.bar(
        segment_summary,
        x=segment_column,
        y="Predicted Churn Rate (%)",
        text="Predicted Churn Rate (%)",
        title=f"Predicted Churn Rate by {segment_column}",
        hover_data={
            "Customers": True,
            "Predicted_Churn_Rate": False,
        },
    )

    figure.update_traces(
        texttemplate="%{text:.1f}%",
        textposition="outside",
    )

    figure.update_layout(
        yaxis_range=[0, 105],
    )

    return style_plotly(
        figure,
        height=420,
    )


def remove_shap_columns(
    dataframe: pd.DataFrame,
) -> pd.DataFrame:
    """Keep SHAP-specific fields out of batch results and downloads."""

    shap_columns = [
        column
        for column in dataframe.columns
        if re.search(
            r"(^|[^a-z0-9])shap([^a-z0-9]|$)",
            str(column),
            flags=re.IGNORECASE,
        )
    ]

    return dataframe.drop(
        columns=shap_columns,
        errors="ignore",
    )


def display_shap_summary(
    summary_text: str,
    heading: str = "Human-Readable AI Summary",
) -> None:
    """Render the local SHAP narrative as readable Markdown."""

    st.markdown(
        f'<div class="cg-section-title"><span class="icon">✦</span>{_safe_text(heading)}</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div class="cg-summary-box" style="--summary-accent:#2787fa">
            <h4>Prediction Overview</h4>
            <p style="white-space:pre-line">{_safe_text(summary_text)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ==========================================================
# SIDEBAR
# ==========================================================

st.sidebar.markdown(
    f"""
    <div class="brand">
        <div class="brand-mark"><span>CC</span></div>
        <div class="brand-copy">
            <div class="brand-title">Customer Churn</div>
            <div class="brand-subtitle">PREDICT · ANALYZE · RETAIN</div>
            <div class="build-badge">{UI_BUILD}</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

page = st.sidebar.radio(
    "Navigation",
    [
        "🏠 Home",
        "👤 Single Prediction",
        "📂 Batch Prediction",
        "📊 Analytics Dashboard",
        "🤖 Model Performance",
        "🧠 Explainable AI",
        "🖼 EDA Charts",
        "ℹ About",
    ],
    key="main_navigation",
)

st.sidebar.markdown("---")

sidebar_summary = load_project_summary()

if sidebar_summary and sidebar_summary.get("status") == "success":
    st.sidebar.markdown(
        f"""
        <div class="sidebar-foot">
            <b style="color:#f3f7ff">◉ Model Status</b><br>
            <span style="color:#20d6ca">● Pipeline Ready</span><br>
            Best model: {_safe_text(safe_text(sidebar_summary.get("best_model"), "N/A"))}
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    st.sidebar.markdown(
        """
        <div class="sidebar-foot">
            <b style="color:#f3f7ff">◉ Model Status</b><br>
            <span style="color:#ffab24">● Awaiting pipeline artifacts</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.sidebar.markdown(
    """
    <div class="sidebar-foot">
        <b style="color:#f3f7ff">CC Customer Intelligence</b><br>
        Clearer risk. Smarter retention.
    </div>
    """,
    unsafe_allow_html=True,
)


# ==========================================================
# HOME PAGE
# ==========================================================

if page == "🏠 Home":
    summary = load_project_summary()
    report_df = load_model_report()
    training_data = load_training_data()

    st.markdown(
        """
        <div class="cg-hero">
            <div class="cg-hero-copy">
                <h1>Customer Churn Intelligence</h1>
                <h2>Predict churn before it happens</h2>
                <p>
                    Leverage advanced machine learning to identify at-risk
                    customers, understand key drivers, and take proactive
                    retention actions.
                </p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    cta_left, cta_right = st.columns([.22, .78])
    with cta_left:
        st.button(
            "🚀 Start Prediction",
            type="primary",
            use_container_width=True,
            on_click=navigate_to,
            args=("👤 Single Prediction",),
        )

    best_model = (
        summary.get("best_model", "N/A")
        if summary and summary.get("status") == "success"
        else "Not trained"
    )

    rows_analyzed = (
        len(training_data)
        if training_data is not None
        else int(
            (summary or {}).get("training_rows", 0)
            + (summary or {}).get("testing_rows", 0)
        )
    )

    churn_rate = 0.0
    if training_data is not None and not training_data.empty:
        target = churn_column(training_data)
        if target is not None:
            values = training_data[target]
            if pd.api.types.is_numeric_dtype(values):
                churn_rate = (
                    pd.to_numeric(values, errors="coerce")
                    .fillna(0)
                    .gt(0)
                    .mean()
                    * 100.0
                )
            else:
                churn_rate = (
                    values.astype(str)
                    .str.strip()
                    .str.lower()
                    .isin({"1", "yes", "true", "churn", "churned"})
                    .mean()
                    * 100.0
                )

    raw_accuracy = (summary or {}).get("accuracy", 0)
    try:
        accuracy_value = float(raw_accuracy)
        if accuracy_value <= 1:
            accuracy_value *= 100
    except (TypeError, ValueError):
        accuracy_value = 0.0

    render_kpi_grid(
        [
            {
                "icon": "M",
                "label": "Best Model",
                "value": best_model,
                "note": "Automatic selection",
                "accent": "#1976ff",
            },
            {
                "icon": "C",
                "label": "Customers Analyzed",
                "value": f"{rows_analyzed:,}",
                "note": "Training dataset",
                "accent": "#13b8ae",
            },
            {
                "icon": "↗",
                "label": "Churn Rate",
                "value": f"{churn_rate:.2f}%",
                "note": "Observed customers",
                "accent": "#ff3f4f",
            },
            {
                "icon": "%",
                "label": "Model Accuracy",
                "value": f"{accuracy_value:.2f}%",
                "note": "Selected model",
                "accent": "#8b5cf6",
            },
        ]
    )

    model_chart = build_home_model_chart(report_df)
    risk_chart = build_home_risk_chart(training_data)
    chart_left, chart_right = st.columns([1.08, 1])

    with chart_left:
        if model_chart is not None:
            st.plotly_chart(
                model_chart,
                use_container_width=True,
                key="home_reference_model_chart",
                config={"displayModeBar": False, "displaylogo": False},
            )
        else:
            with st.container(border=True):
                st.markdown(
                    '<div class="cg-section-title"><span class="icon">M</span>Model Performance</div>',
                    unsafe_allow_html=True,
                )
                st.info("Run the ML pipeline to display model accuracy.")

    with chart_right:
        if risk_chart is not None:
            st.plotly_chart(
                risk_chart,
                use_container_width=True,
                key="home_reference_risk_chart",
                config={"displayModeBar": False, "displaylogo": False},
            )
        else:
            with st.container(border=True):
                st.markdown(
                    '<div class="cg-section-title"><span class="icon">↗</span>Risk Overview</div>',
                    unsafe_allow_html=True,
                )
                st.info("Training data is required for the risk overview.")

    with st.expander("Pipeline controls", expanded=False):
        if st.button(
            "▶ Run Complete Pipeline",
            type="primary",
            use_container_width=True,
        ):
            with st.spinner("Running the machine-learning pipeline..."):
                pipeline_result = run_main_pipeline()

            show_pipeline_output(pipeline_result)

            if pipeline_result is not None and pipeline_result.returncode == 0:
                clear_cached_reports()
                st.rerun()


# ==========================================================
# SINGLE PREDICTION PAGE
# ==========================================================

elif page == "👤 Single Prediction":
    compact_header(
        "Single Customer Prediction",
        "Enter customer information to estimate churn risk",
    )

    form_column, result_column = st.columns([1.22, .9], gap="medium")

    with form_column:
        with st.container(border=True):
            st.markdown(
                '<div class="cg-section-title"><span class="icon">C</span>Customer Information</div>',
                unsafe_allow_html=True,
            )

            form_left, form_right = st.columns(2, gap="medium")

            with form_left:
                age = st.number_input(
                    "Age",
                    min_value=18,
                    max_value=80,
                    value=35,
                    step=1,
                )
                tenure = st.slider(
                    "Tenure (months)",
                    1,
                    72,
                    24,
                )
                support = st.slider(
                    "Support Calls (last 6 months)",
                    0,
                    15,
                    2,
                )
                subscription = st.selectbox(
                    "Subscription Type",
                    ["Basic", "Standard", "Premium"],
                )
                spend = st.number_input(
                    "Total Spend",
                    min_value=0.0,
                    max_value=10000.0,
                    value=500.0,
                    step=50.0,
                )

            with form_right:
                gender = st.selectbox(
                    "Gender",
                    ["Male", "Female"],
                )
                usage = st.slider(
                    "Usage Frequency (per month)",
                    1,
                    30,
                    15,
                )
                delay = st.slider(
                    "Payment Delay (days)",
                    0,
                    60,
                    5,
                )
                contract = st.selectbox(
                    "Contract Length",
                    ["Monthly", "Quarterly", "Annual"],
                )
                interaction = st.number_input(
                    "Last Interaction (days ago)",
                    min_value=1,
                    max_value=60,
                    value=10,
                    step=1,
                )

            if st.button(
                "⌁  Predict Churn Risk",
                type="primary",
                use_container_width=True,
            ):
                customer = {
                    "Age": age,
                    "Gender": gender,
                    "Tenure": tenure,
                    "Usage Frequency": usage,
                    "Support Calls": support,
                    "Payment Delay": delay,
                    "Subscription Type": subscription,
                    "Contract Length": contract,
                    "Total Spend": spend,
                    "Last Interaction": interaction,
                }

                try:
                    with st.spinner("Generating prediction..."):
                        result = predict_new_customer(customer)
                        if result is None or result.empty:
                            raise ValueError("Prediction returned no result.")

                    st.session_state["single_prediction_customer"] = customer
                    st.session_state["single_prediction_result"] = result
                    st.rerun()

                except Exception as error:
                    st.error(f"Prediction failed: {error}")

    customer = st.session_state.get("single_prediction_customer")
    result = st.session_state.get("single_prediction_result")

    with result_column:
        with st.container(border=True):
            st.markdown(
                '<div class="cg-section-title"><span class="icon">%</span>Prediction Result</div>',
                unsafe_allow_html=True,
            )

            if customer is None or result is None or result.empty:
                st.markdown(
                    """
                    <div class="cg-result">
                        <div class="cg-risk-ring"
                             style="--risk-value:0;--risk-color:#2787fa">
                            <span>—</span>
                        </div>
                        <div class="cg-risk-badge"
                             style="--risk-color:#2787fa">Awaiting Input</div>
                        <div class="cg-result-label">Run a Prediction</div>
                        <div class="cg-actions">
                            <strong>♢ Recommended Actions</strong><br>
                            Customer-specific retention actions will appear here.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                prediction = result["Prediction"].iloc[0]
                probability = float(
                    result["Churn Probability (%)"].iloc[0]
                )
                risk = result["Risk Level"].iloc[0]
                recommendation = risk_recommendation(prediction, risk)
                render_single_result(
                    prediction,
                    probability,
                    risk,
                    recommendation,
                )

    profile_customer = customer or {
        "Age": age,
        "Tenure": tenure,
        "Usage Frequency": usage,
        "Support Calls": support,
        "Payment Delay": delay,
        "Last Interaction": interaction,
    }
    render_feature_strip(profile_customer)

    if result is not None and not result.empty:
        with st.expander("Prediction details", expanded=False):
            st.dataframe(
                result,
                use_container_width=True,
                hide_index=True,
            )


# ==========================================================
# BATCH PREDICTION PAGE
# ==========================================================

elif page == "📂 Batch Prediction":
    for state_key in [
        key
        for key in st.session_state
        if "batch" in str(key).lower()
        and "shap" in str(key).lower()
    ]:
        del st.session_state[
            state_key
        ]

    compact_header(
        "Batch Churn Prediction",
        "Upload a CSV file to score multiple customers at once",
    )

    uploaded_file = st.file_uploader(
        "Upload customer CSV",
        type=[
            "csv",
        ],
    )

    if uploaded_file is not None:
        try:
            uploaded_df = pd.read_csv(
                uploaded_file
            )

            cleaned_df = uploaded_df.replace(
                r"^\s*$",
                pd.NA,
                regex=True,
            )

            empty_row_mask = (
                cleaned_df.isna().all(
                    axis=1
                )
            )

            removed_row_numbers = (
                cleaned_df.index[
                    empty_row_mask
                ]
                + 2
            ).tolist()

            prediction_df = cleaned_df.loc[
                ~empty_row_mask
            ].copy()

            prediction_df.insert(
                0,
                "Source Row",
                prediction_df.index + 2,
            )

            preview_columns = st.columns(4)

            preview_columns[0].metric(
                "Uploaded Rows",
                f"{uploaded_df.shape[0]:,}",
            )
            preview_columns[1].metric(
                "Usable Rows",
                f"{prediction_df.shape[0]:,}",
            )
            preview_columns[2].metric(
                "Removed Empty Rows",
                f"{len(removed_row_numbers):,}",
            )
            preview_columns[3].metric(
                "Missing Values",
                int(
                    prediction_df.drop(
                        columns=[
                            "Source Row",
                        ]
                    )
                    .isna()
                    .sum()
                    .sum()
                ),
            )

            if removed_row_numbers:
                row_preview = ", ".join(
                    map(
                        str,
                        removed_row_numbers[:20],
                    )
                )

                suffix = (
                    " ..."
                    if len(
                        removed_row_numbers
                    ) > 20
                    else ""
                )

                st.warning(
                    "Removed fully empty or whitespace-only CSV rows: "
                    f"{row_preview}{suffix}"
                )

            with st.expander(
                "Preview cleaned upload",
                expanded=False,
            ):
                st.dataframe(
                    prediction_df.head(
                        20
                    ),
                    use_container_width=True,
                    hide_index=True,
                )

            if prediction_df.empty:
                st.error(
                    "The uploaded CSV does not contain any usable customer rows."
                )

            elif st.button(
                "▶ Run Batch Prediction",
                type="primary",
                use_container_width=True,
            ):
                feature_df = (
                    prediction_df.drop(
                        columns=[
                            "Source Row",
                        ]
                    )
                )

                with st.spinner(
                    "Scoring customer portfolio..."
                ):
                    output = (
                        predict_new_customer(
                            feature_df
                        )
                    )

                if (
                    output is None
                    or output.empty
                ):
                    raise ValueError(
                        "Prediction returned no rows."
                    )

                output = output.reset_index(
                    drop=True
                )

                output = remove_shap_columns(
                    output
                )

                output.insert(
                    0,
                    "Source Row",
                    prediction_df[
                        "Source Row"
                    ].to_numpy(),
                )

                # Preserve original customer attributes for segmentation charts.
                feature_output = feature_df.reset_index(
                    drop=True
                )

                for column in feature_output.columns:
                    if column not in output.columns:
                        output.insert(
                            len(output.columns),
                            column,
                            feature_output[
                                column
                            ].to_numpy(),
                        )

                st.session_state[
                    "batch_prediction_output"
                ] = output

                st.success(
                    "Batch prediction completed successfully."
                )

        except Exception as error:
            st.error(
                f"Unable to process the uploaded file: {error}"
            )

    output = st.session_state.get(
        "batch_prediction_output"
    )

    if (
        isinstance(
            output,
            pd.DataFrame,
        )
        and not output.empty
    ):
        output = remove_shap_columns(
            output
        )

        st.session_state[
            "batch_prediction_output"
        ] = output

        prediction_text = (
            output["Prediction"]
            .astype(str)
            .str.strip()
            .str.lower()
            if "Prediction" in output.columns
            else pd.Series(
                index=output.index,
                dtype=str,
            )
        )

        churn_count = int(
            prediction_text.eq(
                "churn"
            ).sum()
        )

        retained_count = int(
            len(output)
            - churn_count
        )

        probability_series = pd.to_numeric(
            output.get(
                "Churn Probability (%)",
                pd.Series(
                    index=output.index,
                    dtype=float,
                ),
            ),
            errors="coerce",
        )

        average_probability = (
            float(
                probability_series.mean()
            )
            if probability_series.notna().any()
            else 0.0
        )

        high_risk_count = int(
            (
                probability_series >= 60
            ).sum()
        )

        critical_risk_count = int(
            (
                probability_series >= 80
            ).sum()
        )

        kpi_columns = st.columns(4)

        kpi_columns[0].metric(
            "Total Customers",
            f"{len(output):,}",
        )
        kpi_columns[1].metric(
            "Predicted Churn",
            f"{churn_count:,}",
        )
        kpi_columns[2].metric(
            "High Risk",
            f"{high_risk_count:,}",
        )
        kpi_columns[3].metric(
            "Average Churn Probability",
            f"{average_probability / 100:.3f}",
        )

        st.markdown("### Prediction Results")
        st.dataframe(
            output.head(100),
            use_container_width=True,
            hide_index=True,
        )

        st.download_button(
            "⇩  Download Results",
            data=output.to_csv(index=False).encode("utf-8"),
            file_name="churn_predictions.csv",
            mime="text/csv",
            use_container_width=True,
            key="batch_reference_download",
        )

        if "Prediction" in output.columns:
            prediction_counts = (
                output["Prediction"]
                .value_counts()
                .rename_axis(
                    "Prediction"
                )
                .reset_index(
                    name="Customers"
                )
            )

            churn_pie = px.pie(
                prediction_counts,
                names="Prediction",
                values="Customers",
                hole=0.58,
                title="Batch Prediction Distribution",
            )

            churn_pie.update_traces(
                textinfo="label+percent",
            )
        else:
            churn_pie = None

        risk_chart = (
            build_batch_risk_distribution(
                output
            )
        )

        probability_chart = (
            build_batch_probability_histogram(
                output
            )
        )

        chart_left, chart_right = st.columns(
            2
        )

        with chart_left:
            if churn_pie is not None:
                st.plotly_chart(
                    style_plotly(
                        churn_pie,
                        height=420,
                    ),
                    use_container_width=True,
                    key="batch_prediction_pie",
                )

        with chart_right:
            if risk_chart is not None:
                st.plotly_chart(
                    risk_chart,
                    use_container_width=True,
                    key="batch_risk_distribution",
                )

        if probability_chart is not None:
            st.plotly_chart(
                probability_chart,
                use_container_width=True,
                key="batch_probability_histogram",
            )

        segment_columns = [
            column
            for column in [
                "Subscription Type",
                "Contract Length",
                "Gender",
            ]
            if column in output.columns
        ]

        if segment_columns:
            st.markdown(
                "### Segment Risk Analysis"
            )

            segment_tabs = st.tabs(
                [
                    f"📌 {column}"
                    for column in segment_columns
                ]
            )

            for tab, column in zip(
                segment_tabs,
                segment_columns,
            ):
                with tab:
                    segment_figure = (
                        build_batch_segment_chart(
                            output,
                            column,
                        )
                    )

                    if segment_figure is not None:
                        st.plotly_chart(
                            segment_figure,
                            use_container_width=True,
                            key=(
                                "batch_segment_"
                                + column
                                .lower()
                                .replace(
                                    " ",
                                    "_",
                                )
                            ),
                        )

        st.markdown(
            "### High-Risk Customer Queue"
        )

        high_risk_output = output.copy()

        if (
            "Churn Probability (%)"
            in high_risk_output.columns
        ):
            high_risk_output[
                "Churn Probability (%)"
            ] = pd.to_numeric(
                high_risk_output[
                    "Churn Probability (%)"
                ],
                errors="coerce",
            )

            high_risk_output = (
                high_risk_output.sort_values(
                    "Churn Probability (%)",
                    ascending=False,
                )
            )

            high_risk_output = (
                high_risk_output[
                    high_risk_output[
                        "Churn Probability (%)"
                    ] >= 60
                ]
            )

        st.dataframe(
            (
                high_risk_output.head(
                    50
                )
                if not high_risk_output.empty
                else output.head(
                    50
                )
            ),
            use_container_width=True,
            hide_index=True,
        )

        st.markdown(
            "### Complete Prediction Results"
        )

        st.dataframe(
            output,
            use_container_width=True,
            hide_index=True,
        )

        csv_data = output.to_csv(
            index=False
        ).encode(
            "utf-8"
        )

        st.download_button(
            "⬇ Download Prediction Results",
            data=csv_data,
            file_name="churn_predictions.csv",
            mime="text/csv",
            use_container_width=True,
        )


# ==========================================================
# ANALYTICS DASHBOARD
# ==========================================================

elif page == "📊 Analytics Dashboard":
    compact_header(
        "Analytics Dashboard",
        "Customer behavior, churn patterns, and model performance",
    )

    summary = load_project_summary()
    report_df = load_model_report()
    data = load_training_data()

    total_customers = int(len(data)) if data is not None else 0
    churn_binary = (
        _binary_churn_series(data)
        if data is not None and not data.empty
        else None
    )
    churned = int(churn_binary.sum()) if churn_binary is not None else 0
    retained = max(0, total_customers - churned)
    churn_rate = (
        churned / total_customers * 100.0
        if total_customers
        else 0.0
    )
    high_risk = churned
    best_model = (
        (summary or {}).get("best_model", "N/A")
        if summary
        else "N/A"
    )

    render_kpi_grid(
        [
            {
                "icon": "C",
                "label": "Total Customers",
                "value": f"{total_customers:,}",
                "note": "Training dataset",
                "accent": "#2787fa",
            },
            {
                "icon": "↗",
                "label": "Churn Rate",
                "value": f"{churn_rate:.2f}%",
                "note": "Observed churn",
                "accent": "#ff3f4f",
            },
            {
                "icon": "R",
                "label": "Retained Customers",
                "value": f"{retained:,}",
                "note": "Active customers",
                "accent": "#13b8ae",
            },
            {
                "icon": "!",
                "label": "High-Risk Customers",
                "value": f"{high_risk:,}",
                "note": "Needs attention",
                "accent": "#ffab24",
            },
            {
                "icon": "M",
                "label": "Best Model",
                "value": best_model,
                "note": "Automatic selection",
                "accent": "#8b5cf6",
            },
        ]
    )

    if summary:
        with st.expander("Complete pipeline summary", expanded=False):
            display_summary_metrics(summary)

    if data is None or data.empty:
        st.warning(
            "Training data was not found. Run the pipeline to populate the analytics dashboard."
        )
    else:
        distribution_chart = build_home_risk_chart(data)
        contract_chart = build_contract_analysis(data)
        subscription_chart = build_subscription_analysis(data)
        tenure_chart = build_tenure_distribution(data)

        first_chart_row = st.columns(2, gap="medium")
        second_chart_row = st.columns(2, gap="medium")
        chart_columns = [*first_chart_row, *second_chart_row]
        chart_items = [
            (distribution_chart, "analytics_distribution"),
            (contract_chart, "analytics_contract"),
            (subscription_chart, "analytics_subscription"),
            (tenure_chart, "analytics_tenure"),
        ]

        for column, (figure, chart_key) in zip(
            chart_columns,
            chart_items,
        ):
            with column:
                if figure is not None:
                    st.plotly_chart(
                        figure,
                        use_container_width=True,
                        key=chart_key,
                        config={"displayModeBar": False, "displaylogo": False},
                    )

    if report_df is None or report_df.empty:
        st.info("Run the pipeline to display the model performance comparison.")
    elif "Model" not in report_df.columns:
        st.error("The model report does not contain a 'Model' column.")
    else:
        comparison_left, comparison_right = st.columns([1.08, 1])

        with comparison_left:
            with st.container(border=True):
                st.markdown(
                    '<div class="cg-section-title">Model Performance Comparison</div>',
                    unsafe_allow_html=True,
                )
                st.dataframe(
                    report_df,
                    use_container_width=True,
                    hide_index=True,
                )

        with comparison_right:
            metric_columns = [
                column
                for column in [
                    "Accuracy",
                    "Balanced Accuracy",
                    "Precision",
                    "Recall",
                    "Specificity",
                    "F1 Score",
                    "ROC AUC",
                    "PR AUC",
                ]
                if column in report_df.columns
            ]
            if metric_columns:
                melted = report_df.melt(
                    id_vars="Model",
                    value_vars=metric_columns,
                    var_name="Metric",
                    value_name="Score",
                )
                grouped_bar = px.bar(
                    melted,
                    x="Metric",
                    y="Score",
                    color="Model",
                    barmode="group",
                    title="Model Metrics",
                    color_discrete_sequence=[
                        "#2787fa",
                        "#13b8ae",
                        "#8b5cf6",
                    ],
                )
                grouped_bar.update_layout(yaxis_range=[0, 1.08])
                st.plotly_chart(
                    style_plotly(grouped_bar, height=330),
                    use_container_width=True,
                    key="analytics_model_metrics",
                    config={"displayModeBar": False, "displaylogo": False},
                )

    with st.expander("Pipeline controls", expanded=False):
        controls = st.columns(3)
        run_pipeline = controls[0].button(
            "▶ Run ML Pipeline",
            type="primary",
            use_container_width=True,
        )
        refresh_dashboard = controls[1].button(
            "↻ Refresh Dashboard",
            use_container_width=True,
        )
        show_log = controls[2].button(
            "▤ Show Pipeline Log",
            use_container_width=True,
        )

        if run_pipeline:
            with st.spinner("Training and evaluating models..."):
                pipeline_result = run_main_pipeline()
            show_pipeline_output(pipeline_result)
            if pipeline_result is not None and pipeline_result.returncode == 0:
                clear_cached_reports()

        if refresh_dashboard:
            clear_cached_reports()
            st.rerun()

        if show_log:
            log_text = load_pipeline_log()
            if log_text.strip():
                st.code(log_text, language="text")
            else:
                st.info("No pipeline log was found.")


# ==========================================================
# MODEL PERFORMANCE PAGE
# ==========================================================

elif page == "🤖 Model Performance":
    compact_header(
        "Model Performance",
        "Review core, threshold, cross-validation, error, and resource metrics for the trained models.",
    )

    summary = load_project_summary()
    report_df = load_model_report()

    if summary:
        display_summary_metrics(summary)
        st.markdown("---")

    if report_df is None or report_df.empty:
        st.warning("No model report was found.")

        if st.button(
            "▶ Generate Model Report",
            type="primary",
            use_container_width=True,
        ):
            with st.spinner("Generating model report..."):
                pipeline_result = run_main_pipeline()

            show_pipeline_output(pipeline_result)

            if pipeline_result is not None and pipeline_result.returncode == 0:
                clear_cached_reports()
                st.rerun()

    elif "Model" not in report_df.columns:
        st.error("The model report must contain a 'Model' column.")

    else:
        st.markdown("### Complete model comparison")
        st.dataframe(
            report_df,
            use_container_width=True,
            hide_index=True,
        )

        supported_metrics = [
            "Accuracy",
            "Balanced Accuracy",
            "Precision",
            "Recall",
            "Specificity",
            "F1 Score",
            "F2 Score",
            "ROC AUC",
            "PR AUC",
            "MCC",
            "Log Loss",
            "Brier Score",
            "False Positive Rate",
            "CV Balanced Accuracy Mean",
            "CV F1 Mean",
            "CV ROC AUC Mean",
            "Best Threshold",
        ]

        metric_columns = [
            column
            for column in supported_metrics
            if column in report_df.columns
        ]

        if metric_columns:
            selected_metric = st.selectbox(
                "Select evaluation metric",
                metric_columns,
            )

            chart_report = report_df[["Model", selected_metric]].copy()
            chart_report[selected_metric] = pd.to_numeric(
                chart_report[selected_metric],
                errors="coerce",
            )
            chart_report = chart_report.dropna(subset=[selected_metric])

            lower_is_better = selected_metric in {
                "Log Loss",
                "Brier Score",
                "False Positive Rate",
            }

            sorted_report = chart_report.sort_values(
                selected_metric,
                ascending=lower_is_better,
            )

            if sorted_report.empty:
                st.info(
                    f"The '{selected_metric}' column does not contain numeric values."
                )
            else:
                best_row = sorted_report.iloc[0]

                metric_cards = st.columns(4)
                metric_cards[0].metric(
                    "Top Model",
                    safe_text(best_row["Model"]),
                )
                metric_cards[1].metric(
                    f"Best {selected_metric}",
                    format_score(best_row[selected_metric]),
                )
                metric_cards[2].metric(
                    "Direction",
                    "Lower is better" if lower_is_better else "Higher is better",
                )
                metric_cards[3].metric(
                    "Models Evaluated",
                    len(sorted_report),
                )

                figure = px.bar(
                    sorted_report,
                    x="Model",
                    y=selected_metric,
                    text_auto=".4f",
                    title=f"{selected_metric} by Model",
                )

                if selected_metric == "MCC":
                    figure.add_hline(
                        y=0,
                        line_dash="dash",
                        line_color="rgba(226,232,240,.55)",
                    )

                st.plotly_chart(
                    style_plotly(figure),
                    use_container_width=True,
                    key="model_performance_metric_chart",
                    config={"displaylogo": False, "responsive": True},
                )
        else:
            st.info(
                "No supported numeric evaluation metric was found in the model report."
            )

        st.markdown("---")

        if st.button(
            "▶ Retrain Models",
            type="primary",
            use_container_width=True,
        ):
            with st.spinner("Retraining machine-learning models..."):
                pipeline_result = run_main_pipeline()

            show_pipeline_output(pipeline_result)

            if pipeline_result is not None and pipeline_result.returncode == 0:
                clear_cached_reports()
                st.rerun()


# ==========================================================
# EXPLAINABLE AI PAGE
# ==========================================================

elif page == "🧠 Explainable AI":
    compact_header(
        "Explainable AI",
        "Understand why the model made this prediction",
    )

    pipeline_summary = load_project_summary() or {}
    saved_explainability = pipeline_summary.get("explainable_ai") or {}

    if isinstance(saved_explainability, dict) and saved_explainability:
        saved_metrics = st.columns(3)
        saved_metrics[0].metric(
            "Pipeline SHAP Status",
            safe_text(saved_explainability.get("status"), "not_generated")
            .replace("_", " ")
            .title(),
        )
        saved_metrics[1].metric(
            "Saved Rows Explained",
            f"{safe_int(saved_explainability.get('sampled_rows')):,}",
        )
        saved_metrics[2].metric(
            "Saved SHAP Charts",
            str(
                sum(
                    not _is_missing(saved_explainability.get(key))
                    for key in ["global_chart_path", "beeswarm_chart_path"]
                )
            ),
        )

        if saved_explainability.get("error"):
            st.warning(
                "The pipeline could not generate SHAP artifacts: "
                f"{safe_text(saved_explainability.get('error'))}"
            )

        saved_chart_paths = [
            saved_explainability.get("global_chart_path"),
            saved_explainability.get("beeswarm_chart_path"),
        ]
        existing_saved_charts = [
            Path(path)
            for path in saved_chart_paths
            if not _is_missing(path) and Path(path).exists()
        ]

        if existing_saved_charts:
            with st.expander("Saved pipeline SHAP charts", expanded=False):
                saved_columns = st.columns(2)
                for index, chart_path in enumerate(existing_saved_charts):
                    with saved_columns[index % 2]:
                        st.image(
                            str(chart_path),
                            caption=chart_path.stem.replace("_", " ").title(),
                            use_container_width=True,
                        )

    if not SHAP_AVAILABLE:
        st.error(
            "SHAP explainability is not available. Install the dependency with "
            "`pip install shap` and ensure `src/explainability.py` exists."
        )

        if SHAP_IMPORT_ERROR:
            with st.expander("Technical details"):
                st.code(
                    SHAP_IMPORT_ERROR,
                    language="text",
                )

    else:
        customer_tab, global_tab = st.tabs(
            [
                "Customer Explanation",
                "Global Model Analysis",
            ]
        )

        with global_tab:
            st.markdown("### Global feature influence")
            st.write(
                "Measure which transformed features have the greatest average "
                "influence on churn predictions across a representative sample."
            )

            training_data = load_training_data()

            if training_data is None or training_data.empty:
                st.warning(
                    "Training data was not found. Place the training CSV in the "
                    "data folder or run the ML pipeline first."
                )

            else:
                maximum_sample = min(
                    5000,
                    len(training_data),
                )
                minimum_sample = min(
                    100,
                    maximum_sample,
                )
                default_sample = min(
                    1000,
                    maximum_sample,
                )
                step_size = (
                    100
                    if maximum_sample >= 100
                    else 1
                )

                controls = st.columns([2.2, 1])

                with controls[0]:
                    sample_limit = st.slider(
                        "SHAP sample size",
                        min_value=minimum_sample,
                        max_value=maximum_sample,
                        value=default_sample,
                        step=step_size,
                    )

                with controls[1]:
                    st.markdown(
                        "<div style='height:28px'></div>",
                        unsafe_allow_html=True,
                    )

                    generate_global = st.button(
                        "Generate Global SHAP Analysis",
                        type="primary",
                        use_container_width=True,
                    )

                if generate_global:
                    try:
                        with st.spinner(
                            "Calculating global SHAP explanations..."
                        ):
                            shap_results = explain_dataset(
                                dataframe=training_data,
                                sample_size=sample_limit,
                            )

                        st.session_state[
                            "global_shap_results"
                        ] = shap_results

                        st.success(
                            f"SHAP analysis completed for "
                            f"{shap_results['sampled_rows']:,} rows."
                        )

                    except Exception as error:
                        st.error(
                            f"Unable to generate SHAP analysis: {error}"
                        )

                shap_results = st.session_state.get(
                    "global_shap_results"
                )

                if shap_results:
                    importance_table = shap_results[
                        "importance_table"
                    ]

                    summary = load_project_summary() or {}

                    model_type = shap_results.get(
                        "model_type",
                        summary.get(
                            "best_model",
                            "Unknown",
                        ),
                    )

                    explainer_type = shap_results.get(
                        "explainer_type",
                        "SHAP Explainer",
                    )

                    metrics = st.columns(4)

                    metrics[0].metric(
                        "Best Model",
                        model_type,
                    )

                    metrics[1].metric(
                        "Explainer",
                        explainer_type,
                    )

                    metrics[2].metric(
                        "Transformed Features",
                        f"{len(importance_table):,}",
                    )

                    metrics[3].metric(
                        "Rows Explained",
                        f"{int(shap_results['sampled_rows']):,}",
                    )

                    executive_insights = (
                        build_shap_executive_summary(
                            importance_table
                        )
                    )

                    if executive_insights:
                        if isinstance(
                            executive_insights,
                            str,
                        ):
                            global_summary_text = (
                                executive_insights
                            )
                        else:
                            global_summary_text = "\n".join(
                                f"- {insight}"
                                for insight
                                in executive_insights
                            )

                        display_shap_summary(
                            global_summary_text,
                            heading=(
                                "Global AI SHAP Summary"
                            ),
                        )

                    st.markdown(
                        "### Interactive importance analysis"
                    )

                    st.plotly_chart(
                        build_interactive_shap_bar(
                            importance_table
                        ),
                        use_container_width=True,
                        key="interactive_global_shap_bar",
                    )

                    static_left, static_right = st.columns(2)

                    with static_left:
                        st.markdown(
                            "#### Global importance"
                        )

                        st.image(
                            str(
                                shap_results[
                                    "global_chart"
                                ]
                            ),
                            use_container_width=True,
                        )

                    with static_right:
                        st.markdown(
                            "#### Feature impact distribution"
                        )

                        st.image(
                            str(
                                shap_results[
                                    "beeswarm_chart"
                                ]
                            ),
                            use_container_width=True,
                        )

                    st.markdown(
                        "### Feature importance ranking"
                    )

                    st.dataframe(
                        importance_table.style.format(
                            {
                                "Mean Absolute SHAP Value":
                                    "{:.6f}",
                                "Importance (%)":
                                    "{:.2f}%",
                            }
                        ).background_gradient(
                            subset=[
                                "Importance (%)"
                            ],
                            cmap="RdYlGn_r",
                        ),
                        use_container_width=True,
                        hide_index=True,
                    )

                    dependence_features = (
                        importance_table[
                            "Feature"
                        ].tolist()
                    )

                    explanation = shap_results.get(
                        "explanation"
                    )

                    if (
                        dependence_features
                        and explanation is not None
                    ):
                        st.markdown(
                            "### Feature dependence explorer"
                        )

                        selected_feature = st.selectbox(
                            "Select a transformed feature",
                            dependence_features,
                            key="shap_dependence_feature",
                        )

                        selected_index = (
                            dependence_features.index(
                                selected_feature
                            )
                        )

                        feature_values = np.asarray(
                            explanation.data
                        )[:, selected_index]

                        feature_shap = np.asarray(
                            explanation.values
                        )[:, selected_index]

                        dependence_df = pd.DataFrame(
                            {
                                "Feature Value":
                                    feature_values,
                                "SHAP Contribution":
                                    feature_shap,
                            }
                        )

                        dependence_figure = px.scatter(
                            dependence_df,
                            x="Feature Value",
                            y="SHAP Contribution",
                            color="SHAP Contribution",
                            color_continuous_scale=(
                                "RdYlGn_r"
                            ),
                            opacity=0.72,
                            title=(
                                f"How {selected_feature} "
                                "changes the model output"
                            ),
                        )

                        dependence_figure.add_hline(
                            y=0,
                            line_dash="dash",
                            line_color=(
                                "rgba(226,232,240,.55)"
                            ),
                        )

                        st.plotly_chart(
                            style_plotly(
                                dependence_figure,
                                height=430,
                            ),
                            use_container_width=True,
                            key="shap_dependence_chart",
                        )

                    download_left, download_right = (
                        st.columns(2)
                    )

                    with download_left:
                        st.download_button(
                            "⬇ Download SHAP Importance CSV",
                            data=importance_table.to_csv(
                                index=False
                            ).encode("utf-8"),
                            file_name=(
                                "shap_feature_importance.csv"
                            ),
                            mime="text/csv",
                            use_container_width=True,
                        )

                    with download_right:
                        global_chart_path = Path(
                            shap_results[
                                "global_chart"
                            ]
                        )

                        if global_chart_path.exists():
                            st.download_button(
                                (
                                    "⬇ Download Global "
                                    "Importance PNG"
                                ),
                                data=(
                                    global_chart_path
                                    .read_bytes()
                                ),
                                file_name=(
                                    global_chart_path.name
                                ),
                                mime="image/png",
                                use_container_width=True,
                            )

        with customer_tab:
            st.markdown("### Explain one customer")
            st.write(
                "Generate a prediction and identify which customer attributes "
                "increase or decrease the estimated churn risk."
            )

            left, right = st.columns(2)

            with left:
                explain_age = st.slider(
                    "Age",
                    18,
                    80,
                    35,
                    key="shap_age",
                )

                explain_gender = st.selectbox(
                    "Gender",
                    ["Male", "Female"],
                    key="shap_gender",
                )

                explain_tenure = st.slider(
                    "Tenure (Months)",
                    1,
                    72,
                    24,
                    key="shap_tenure",
                )

                explain_usage = st.slider(
                    "Usage Frequency",
                    1,
                    30,
                    15,
                    key="shap_usage",
                )

                explain_support = st.slider(
                    "Support Calls",
                    0,
                    15,
                    2,
                    key="shap_support",
                )

            with right:
                explain_delay = st.slider(
                    "Payment Delay",
                    0,
                    60,
                    5,
                    key="shap_delay",
                )

                explain_subscription = st.selectbox(
                    "Subscription Type",
                    [
                        "Basic",
                        "Standard",
                        "Premium",
                    ],
                    key="shap_subscription",
                )

                explain_contract = st.selectbox(
                    "Contract Length",
                    [
                        "Monthly",
                        "Quarterly",
                        "Annual",
                    ],
                    key="shap_contract",
                )

                explain_spend = st.number_input(
                    "Total Spend",
                    min_value=0.0,
                    max_value=10000.0,
                    value=500.0,
                    step=50.0,
                    key="shap_spend",
                )

                explain_interaction = st.slider(
                    "Last Interaction",
                    1,
                    60,
                    10,
                    key="shap_interaction",
                )

            if st.button(
                "Explain Customer Prediction",
                type="primary",
                use_container_width=True,
            ):
                customer_df = pd.DataFrame(
                    [
                        {
                            "Age": explain_age,
                            "Gender": explain_gender,
                            "Tenure": explain_tenure,
                            "Usage Frequency":
                                explain_usage,
                            "Support Calls":
                                explain_support,
                            "Payment Delay":
                                explain_delay,
                            "Subscription Type":
                                explain_subscription,
                            "Contract Length":
                                explain_contract,
                            "Total Spend":
                                explain_spend,
                            "Last Interaction":
                                explain_interaction,
                        }
                    ]
                )

                try:
                    with st.spinner(
                        "Explaining customer prediction..."
                    ):
                        prediction_result = (
                            predict_new_customer(
                                customer_df
                            )
                        )

                        explanation_result = (
                            explain_single_customer(
                                customer_df
                            )
                        )

                    st.session_state[
                        "single_shap_prediction"
                    ] = prediction_result

                    st.session_state[
                        "single_shap_result"
                    ] = explanation_result
                    st.session_state[
                        "single_shap_customer"
                    ] = customer_df.iloc[
                        0
                    ].to_dict()

                except Exception as error:
                    st.error(
                        f"Unable to explain prediction: {error}"
                    )

            prediction_result = st.session_state.get(
                "single_shap_prediction"
            )

            explanation_result = st.session_state.get(
                "single_shap_result"
            )
            explained_customer = st.session_state.get(
                "single_shap_customer",
                {},
            )

            if (
                prediction_result is not None
                and explanation_result is not None
                and not prediction_result.empty
            ):
                prediction = prediction_result[
                    "Prediction"
                ].iloc[0]

                probability = float(
                    prediction_result[
                        "Churn Probability (%)"
                    ].iloc[0]
                )

                risk = prediction_result[
                    "Risk Level"
                ].iloc[0]

                health_score = max(
                    0.0,
                    min(
                        100.0,
                        100.0 - probability,
                    ),
                )

                prediction_metrics = st.columns(4)

                prediction_metrics[0].metric(
                    "Prediction",
                    prediction,
                )

                prediction_metrics[1].metric(
                    "Churn Probability",
                    f"{probability:.2f}%",
                )

                prediction_metrics[2].metric(
                    "Risk Level",
                    risk,
                )

                prediction_metrics[3].metric(
                    "Customer Health",
                    f"{health_score:.1f}/100",
                )

                contribution_table = (
                    explanation_result[
                        "contribution_table"
                    ].copy()
                )

                display_shap_summary(
                    build_human_readable_shap_summary(
                        prediction=prediction,
                        probability=probability,
                        risk=risk,
                        contribution_table=contribution_table,
                        customer_features=explained_customer,
                    )
                )

                positive_drivers = contribution_table[
                    contribution_table[
                        "SHAP Contribution"
                    ] > 0
                ].head(3)

                negative_drivers = contribution_table[
                    contribution_table[
                        "SHAP Contribution"
                    ] < 0
                ].head(3)

                driver_left, driver_right = st.columns(2)

                with driver_left:
                    st.markdown(
                        "#### 🔴 Main churn-risk drivers"
                    )

                    if positive_drivers.empty:
                        st.success(
                            "No strong positive churn "
                            "drivers were detected."
                        )
                    else:
                        for _, row in (
                            positive_drivers.iterrows()
                        ):
                            st.markdown(
                                f"**{row['Feature']}** — "
                                f"{row['SHAP Contribution']:+.4f}"
                            )

                with driver_right:
                    st.markdown(
                        "#### 🟢 Protective factors"
                    )

                    if negative_drivers.empty:
                        st.info(
                            "No strong protective factors "
                            "were detected."
                        )
                    else:
                        for _, row in (
                            negative_drivers.iterrows()
                        ):
                            st.markdown(
                                f"**{row['Feature']}** — "
                                f"{row['SHAP Contribution']:+.4f}"
                            )

                st.plotly_chart(
                    build_customer_contribution_chart(
                        contribution_table
                    ),
                    use_container_width=True,
                    key="customer_contribution_chart",
                )

                chart_column, table_column = st.columns(
                    [1, 1.15]
                )

                with chart_column:
                    st.markdown(
                        "### Waterfall explanation"
                    )

                    st.image(
                        str(
                            explanation_result[
                                "waterfall_chart"
                            ]
                        ),
                        use_container_width=True,
                    )

                with table_column:
                    st.markdown(
                        "### Detailed feature contributions"
                    )

                    format_columns = {
                        "Feature Value": "{:.4f}",
                        "SHAP Contribution": "{:+.6f}",
                        "Absolute Contribution": "{:.6f}",
                    }

                    available_formats = {
                        key: value
                        for key, value
                        in format_columns.items()
                        if key
                        in contribution_table.columns
                    }

                    styled_table = (
                        contribution_table
                        .head(15)
                        .style
                        .format(available_formats)
                    )

                    if "Effect" in contribution_table.columns:
                        styled_table = styled_table.map(
                            lambda value: (
                                (
                                    "color: #ef4444; "
                                    "font-weight: 700;"
                                )
                                if value
                                == "Increases churn risk"
                                else (
                                    "color: #22c55e; "
                                    "font-weight: 700;"
                                )
                                if value
                                == "Decreases churn risk"
                                else ""
                            ),
                            subset=["Effect"],
                        )

                    st.dataframe(
                        styled_table,
                        use_container_width=True,
                        hide_index=True,
                    )

                recommendation = risk_recommendation(
                    prediction,
                    risk,
                )

                if (
                    str(prediction)
                    .strip()
                    .lower()
                    == "churn"
                ):
                    st.error(
                        "Recommended retention action: "
                        f"{recommendation}"
                    )
                else:
                    st.success(
                        "Recommended action: "
                        f"{recommendation}"
                    )

                waterfall_path = Path(
                    explanation_result[
                        "waterfall_chart"
                    ]
                )

                if waterfall_path.exists():
                    st.download_button(
                        (
                            "⬇ Download Customer "
                            "Waterfall Explanation"
                        ),
                        data=waterfall_path.read_bytes(),
                        file_name=waterfall_path.name,
                        mime="image/png",
                        use_container_width=True,
                    )

                st.info(
                    "Positive SHAP values push the model toward churn; "
                    "negative values push it toward non-churn. For Logistic "
                    "Regression, contributions are represented in the model's "
                    "linear output space."
                )


# ==========================================================
# EDA CHARTS PAGE
# ==========================================================

elif page == "🖼 EDA Charts":
    compact_header(
        "🖼 Exploratory Data Analysis",
        "Interactive charts for dataset quality, target balance, feature distributions, segment churn rates, and correlations.",
    )

    data = load_training_data()

    if (
        data is None
        or data.empty
    ):
        st.warning(
            "Training data was not found. Place the training CSV in the data folder or run the ML pipeline first."
        )

    else:
        target = churn_column(
            data
        )

        identifier_columns = [
            column
            for column in data.columns
            if column.strip().lower()
            in {
                "customerid",
                "customer_id",
                "customer id",
                "id",
            }
        ]

        numeric_columns = [
            column
            for column in (
                data.select_dtypes(
                    include=np.number
                )
                .columns
                .tolist()
            )
            if column != target
            and column not in identifier_columns
        ]

        categorical_columns = [
            column
            for column in data.columns
            if column != target
            and column not in identifier_columns
            and column not in numeric_columns
        ]

        target_numeric = None
        target_labels = None
        churn_rate = None

        if target:
            raw_target = data[
                target
            ]

            target_numeric = pd.to_numeric(
                raw_target,
                errors="coerce",
            )

            if not target_numeric.notna().any():
                normalized_target = (
                    raw_target
                    .astype(str)
                    .str.strip()
                    .str.lower()
                )

                target_numeric = (
                    normalized_target.map(
                        {
                            "yes": 1,
                            "churn": 1,
                            "churned": 1,
                            "true": 1,
                            "1": 1,
                            "no": 0,
                            "not churn": 0,
                            "no churn": 0,
                            "retained": 0,
                            "false": 0,
                            "0": 0,
                        }
                    )
                )

            target_labels = (
                target_numeric.map(
                    {
                        1: "Churn",
                        0: "No Churn",
                    }
                )
                .fillna(
                    raw_target.astype(
                        str
                    )
                )
            )

            if target_numeric.notna().any():
                churn_rate = float(
                    target_numeric.mean()
                    * 100.0
                )

        overview_columns = st.columns(
            5
        )

        overview_columns[0].metric(
            "Total Customers",
            f"{len(data):,}",
        )
        overview_columns[1].metric(
            "Input Features",
            len(
                [
                    column
                    for column in data.columns
                    if column != target
                ]
            ),
        )
        overview_columns[2].metric(
            "Missing Values",
            f"{int(data.isna().sum().sum()):,}",
        )
        overview_columns[3].metric(
            "Duplicate Rows",
            f"{int(data.duplicated().sum()):,}",
        )
        overview_columns[4].metric(
            "Churn Rate",
            (
                f"{churn_rate:.1f}%"
                if churn_rate is not None
                else "N/A"
            ),
        )

        st.markdown("---")
        st.markdown(
            "### Target Distribution"
        )

        if (
            target
            and target_labels is not None
        ):
            target_counts = (
                target_labels
                .value_counts(
                    dropna=False
                )
                .rename_axis(
                    "Customer Status"
                )
                .reset_index(
                    name="Customers"
                )
            )

            target_left, target_right = (
                st.columns(
                    2
                )
            )

            with target_left:
                target_pie = px.pie(
                    target_counts,
                    names="Customer Status",
                    values="Customers",
                    hole=0.58,
                    title="Customer Churn Proportion",
                )

                target_pie.update_traces(
                    textinfo="label+percent",
                )

                plot_chart(
                    target_pie,
                    "eda_target_pie",
                )

            with target_right:
                target_bar = px.bar(
                    target_counts,
                    x="Customer Status",
                    y="Customers",
                    text="Customers",
                    title="Customer Count by Churn Status",
                )

                target_bar.update_traces(
                    textposition="outside",
                )

                plot_chart(
                    target_bar,
                    "eda_target_bar",
                )

        st.markdown("---")
        st.markdown(
            "### Numerical Feature Analysis"
        )

        if numeric_columns:
            selected_numeric = (
                st.selectbox(
                    "Numerical feature",
                    numeric_columns,
                    key="eda_numeric_feature",
                )
            )

            numeric_data = pd.DataFrame(
                {
                    selected_numeric:
                        pd.to_numeric(
                            data[
                                selected_numeric
                            ],
                            errors="coerce",
                        )
                }
            )

            if target_labels is not None:
                numeric_data[
                    "Customer Status"
                ] = target_labels

            numeric_metrics = st.columns(
                4
            )

            numeric_series = (
                numeric_data[
                    selected_numeric
                ].dropna()
            )

            numeric_metrics[0].metric(
                "Mean",
                f"{numeric_series.mean():,.2f}",
            )
            numeric_metrics[1].metric(
                "Median",
                f"{numeric_series.median():,.2f}",
            )
            numeric_metrics[2].metric(
                "Minimum",
                f"{numeric_series.min():,.2f}",
            )
            numeric_metrics[3].metric(
                "Maximum",
                f"{numeric_series.max():,.2f}",
            )

            numeric_left, numeric_right = (
                st.columns(
                    2
                )
            )

            with numeric_left:
                histogram = px.histogram(
                    numeric_data,
                    x=selected_numeric,
                    color=(
                        "Customer Status"
                        if "Customer Status"
                        in numeric_data.columns
                        else None
                    ),
                    nbins=30,
                    barmode="overlay",
                    opacity=0.78,
                    title=(
                        f"Distribution of "
                        f"{selected_numeric}"
                    ),
                )

                plot_chart(
                    histogram,
                    "eda_numeric_histogram",
                )

            with numeric_right:
                box_plot = px.box(
                    numeric_data,
                    x=(
                        "Customer Status"
                        if "Customer Status"
                        in numeric_data.columns
                        else None
                    ),
                    y=selected_numeric,
                    points="outliers",
                    title=(
                        f"{selected_numeric} "
                        "Spread and Outliers"
                    ),
                )

                plot_chart(
                    box_plot,
                    "eda_numeric_boxplot",
                )

        st.markdown("---")
        st.markdown(
            "### Categorical Feature Analysis"
        )

        if categorical_columns:
            selected_category = (
                st.selectbox(
                    "Categorical feature",
                    categorical_columns,
                    key="eda_category_feature",
                )
            )

            category_values = (
                data[
                    selected_category
                ]
                .fillna(
                    "Missing"
                )
                .astype(
                    str
                )
            )

            category_counts = (
                category_values
                .value_counts(
                    dropna=False
                )
                .rename_axis(
                    selected_category
                )
                .reset_index(
                    name="Customers"
                )
            )

            category_left, category_right = (
                st.columns(
                    2
                )
            )

            with category_left:
                count_figure = px.bar(
                    category_counts,
                    x=selected_category,
                    y="Customers",
                    text="Customers",
                    title=(
                        "Customer Count by "
                        f"{selected_category}"
                    ),
                )

                count_figure.update_traces(
                    textposition="outside",
                )

                plot_chart(
                    count_figure,
                    "eda_category_count",
                )

            with category_right:
                if target_numeric is not None:
                    category_analysis = (
                        pd.DataFrame(
                            {
                                selected_category:
                                    category_values,
                                "Churn":
                                    target_numeric,
                            }
                        )
                        .dropna(
                            subset=[
                                "Churn",
                            ]
                        )
                    )

                    category_churn = (
                        category_analysis
                        .groupby(
                            selected_category,
                            dropna=False,
                        )["Churn"]
                        .agg(
                            Churn_Rate="mean",
                            Customers="count",
                        )
                        .reset_index()
                    )

                    category_churn[
                        "Churn Rate (%)"
                    ] = (
                        category_churn[
                            "Churn_Rate"
                        ]
                        * 100.0
                    )

                    churn_figure = px.bar(
                        category_churn,
                        x=selected_category,
                        y="Churn Rate (%)",
                        text="Churn Rate (%)",
                        title=(
                            "Churn Rate by "
                            f"{selected_category}"
                        ),
                        hover_data={
                            "Customers": True,
                            "Churn_Rate": False,
                        },
                    )

                    churn_figure.update_traces(
                        texttemplate=(
                            "%{text:.1f}%"
                        ),
                        textposition="outside",
                    )

                    churn_figure.update_layout(
                        yaxis_range=[
                            0,
                            105,
                        ]
                    )

                    plot_chart(
                        churn_figure,
                        "eda_category_churn",
                    )

        st.markdown("---")
        st.markdown(
            "### Correlation Heatmap"
        )

        correlation_data = (
            data[
                numeric_columns
            ]
            .apply(
                pd.to_numeric,
                errors="coerce",
            )
            .copy()
        )

        if target_numeric is not None:
            correlation_data[
                "Churn"
            ] = target_numeric

        if correlation_data.shape[
            1
        ] >= 2:
            correlation_matrix = (
                correlation_data.corr(
                    numeric_only=True
                )
            )

            correlation_figure = px.imshow(
                correlation_matrix,
                text_auto=".2f",
                aspect="auto",
                title=(
                    "Numerical Feature "
                    "Correlation Heatmap"
                ),
            )

            plot_chart(
                correlation_figure,
                "eda_correlation_heatmap",
            )


# ==========================================================
# ABOUT PAGE
# ==========================================================

elif page == "ℹ About":
    compact_header(
        "About Customer Churn",
        "A complete machine-learning and business-analytics capstone for proactive customer retention.",
    )

    st.markdown(
        """
        ## Customer Churn Prediction System

        This project predicts customers who may stop using a service and helps
        businesses take proactive retention actions.

        ### Models

        - Logistic Regression
        - Decision Tree
        - Random Forest
        - Automatic best-model selection

        ### Technologies

        - Python
        - Pandas
        - NumPy
        - Scikit-Learn
        - Streamlit
        - Plotly
        - Matplotlib
        - Seaborn
        - Joblib
        - Psutil

        ### Features

        - Single-customer prediction
        - Batch CSV prediction
        - Churn probability
        - Risk classification
        - Customer health score
        - Model comparison
        - Interactive analytics
        - Saved EDA charts
        - Automatic pipeline execution
        - Downloadable reports
        """
    )


# ==========================================================
# FOOTER
# ==========================================================

st.markdown("---")

st.markdown(
    """
    <div class="footer">
        Customer Churn · Master's Capstone Project ·
        Machine Learning + Business Analytics
    </div>
    """,
    unsafe_allow_html=True,
)