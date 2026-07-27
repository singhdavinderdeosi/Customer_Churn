from pathlib import Path


# ==========================================================
# Project Root
# ==========================================================

BASE_DIR = Path(
    __file__
).resolve().parent.parent


# ==========================================================
# Directories
# ==========================================================

DATA_DIR = BASE_DIR / "data"

MODEL_DIR = BASE_DIR / "models"

REPORT_DIR = BASE_DIR / "reports"

OUTPUT_DIR = BASE_DIR / "output"

CHART_DIR = REPORT_DIR / "charts"


# ==========================================================
# Create Required Directories
# ==========================================================

for directory in (
    DATA_DIR,
    MODEL_DIR,
    REPORT_DIR,
    OUTPUT_DIR,
    CHART_DIR
):

    directory.mkdir(
        parents=True,
        exist_ok=True
    )


# ==========================================================
# Dataset Files
# ==========================================================

TRAIN_FILE = (
    DATA_DIR
    / "customer_churn_dataset-training-master.csv"
)

TEST_FILE = (
    DATA_DIR
    / "customer_churn_dataset-testing-master.csv"
)

# Optional dataset for future prediction.

NEW_CUSTOMER_FILE = (
    DATA_DIR
    / "new_customers.csv"
)


# ==========================================================
# Saved Models
# ==========================================================

BEST_MODEL = (
    MODEL_DIR
    / "best_model.pkl"
)

PREPROCESSOR = (
    MODEL_DIR
    / "preprocessor.pkl"
)

BEST_THRESHOLD = (
    MODEL_DIR
    / "best_threshold.joblib"
)

MODEL_METADATA = (
    REPORT_DIR
    / "best_model_metadata.json"
)


# ==========================================================
# Model Reports
# ==========================================================

MODEL_REPORT = (
    REPORT_DIR
    / "model_comparison.csv"
)

THRESHOLD_REPORT = (
    REPORT_DIR
    / "threshold_analysis.csv"
)

CONFUSION_MATRIX_REPORT = (
    REPORT_DIR
    / "confusion_matrices.csv"
)

CLASSIFICATION_REPORT = (
    REPORT_DIR
    / "classification_reports.txt"
)

FEATURE_IMPORTANCE = (
    REPORT_DIR
    / "feature_importance.csv"
)


# ==========================================================
# Evaluation Charts
# ==========================================================

CONFUSION_MATRIX = (
    REPORT_DIR
    / "confusion_matrix.png"
)

ROC_CURVE = (
    REPORT_DIR
    / "roc_curve.png"
)

PRECISION_RECALL_CURVE = (
    REPORT_DIR
    / "precision_recall_curve.png"
)

THRESHOLD_TRADEOFF = (
    REPORT_DIR
    / "threshold_tradeoff.png"
)


# ==========================================================
# EDA Reports and Charts
# ==========================================================

CORRELATION_HEATMAP = (
    REPORT_DIR
    / "correlation_heatmap.png"
)

CHURN_DISTRIBUTION = (
    REPORT_DIR
    / "churn_distribution.png"
)

HISTOGRAMS = (
    REPORT_DIR
    / "histograms.png"
)


# ==========================================================
# Pipeline Reports
# ==========================================================

PROJECT_SUMMARY = (
    REPORT_DIR
    / "project_summary.json"
)

PIPELINE_LOG = (
    REPORT_DIR
    / "pipeline_output.txt"
)


# ==========================================================
# Prediction Output
# ==========================================================

PREDICTION_FILE = (
    OUTPUT_DIR
    / "customer_predictions.csv"
)

BATCH_PREDICTION_FILE = (
    OUTPUT_DIR
    / "batch_customer_predictions.csv"
)


# ==========================================================
# Machine Learning Parameters
# ==========================================================

RANDOM_STATE = 42

TEST_SIZE = 0.20

MAX_ITER = 1000

N_ESTIMATORS = 200

MAX_DEPTH = 10

CLASS_WEIGHT = "balanced"

N_JOBS = -1


# ==========================================================
# Cross-Validation Parameters
# ==========================================================

CV_FOLDS = 3

CV_SHUFFLE = True


# ==========================================================
# Threshold Optimisation Parameters
# ==========================================================

DEFAULT_THRESHOLD = 0.50

THRESHOLD_START = 0.05

THRESHOLD_END = 0.95

THRESHOLD_STEP = 0.01

THRESHOLD_SELECTION_METRIC = (
    "Balanced Accuracy"
)

THRESHOLD_TIE_BREAKER = (
    "F1 Score"
)


# ==========================================================
# Best Model Selection
# ==========================================================

MODEL_SELECTION_METRIC = (
    "Balanced Accuracy"
)

MODEL_SELECTION_TIE_BREAKER = (
    "ROC AUC"
)


# ==========================================================
# Business Risk Thresholds
# ==========================================================

VERY_HIGH_RISK_THRESHOLD = 80

HIGH_RISK_THRESHOLD = 60

MEDIUM_RISK_THRESHOLD = 40

LOW_RISK_THRESHOLD = 20


# ==========================================================
# Streamlit
# ==========================================================

APP_TITLE = (
    "Customer Churn Prediction System"
)

APP_ICON = "📊"

APP_LAYOUT = "wide"


# ==========================================================
# Logging
# ==========================================================

LOG_FILE = (
    OUTPUT_DIR
    / "training.log"
)

LOG_ENCODING = "utf-8"


# ==========================================================
# Version
# ==========================================================

PROJECT_NAME = (
    "Customer Churn Prediction"
)

VERSION = "1.1.0"

AUTHOR = "Davinder Singh Deosi"