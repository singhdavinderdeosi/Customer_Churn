import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import (
    MODEL_REPORT,
    REPORT_DIR,
    BEST_MODEL
)


# ==========================================================
# Model Comparison Dashboard
# ==========================================================

def show_dashboard():

    print("=" * 70)
    print("MODEL PERFORMANCE DASHBOARD")
    print("=" * 70)

    # ---------------------------------------
    # Load Comparison Report
    # ---------------------------------------

    df = pd.read_csv(MODEL_REPORT)

    print(df)

    # ---------------------------------------
    # Accuracy Comparison
    # ---------------------------------------

    plt.figure(figsize=(8,5))

    sns.barplot(
        data=df,
        x="Model",
        y="Accuracy"
    )

    plt.title("Accuracy Comparison")

    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "accuracy_comparison.png"
    )

    plt.close()

    # ---------------------------------------
    # F1 Score Comparison
    # ---------------------------------------

    plt.figure(figsize=(8,5))

    sns.barplot(
        data=df,
        x="Model",
        y="F1 Score"
    )

    plt.title("F1 Score Comparison")

    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "f1_score_comparison.png"
    )

    plt.close()

    # ---------------------------------------
    # ROC-AUC Comparison
    # ---------------------------------------

    if "ROC AUC" in df.columns:

        plt.figure(figsize=(8,5))

        sns.barplot(
            data=df,
            x="Model",
            y="ROC AUC"
        )

        plt.title("ROC-AUC Comparison")

        plt.tight_layout()

        plt.savefig(
            REPORT_DIR / "roc_auc_comparison.png"
        )

        plt.close()

    print("\nDashboard Reports Generated Successfully.")

    print(REPORT_DIR)


# ==========================================================
# Load Best Model
# ==========================================================

def load_best_model():

    model = joblib.load(BEST_MODEL)

    print("\nBest Model Loaded Successfully")

    print(type(model))


if __name__ == "__main__":

    show_dashboard()

    load_best_model()