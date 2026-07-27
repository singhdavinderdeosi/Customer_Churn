import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    confusion_matrix,
    RocCurveDisplay,
    PrecisionRecallDisplay,
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    roc_auc_score,
    average_precision_score,
    matthews_corrcoef,
    log_loss,
    brier_score_loss
)

from src.config import (
    REPORT_DIR,
    BEST_MODEL
)


# ==========================================================
# PHASE 1 CONFIGURATION
# ==========================================================

DEFAULT_THRESHOLD = 0.50

BEST_THRESHOLD_FILE = os.path.join(
    os.path.dirname(BEST_MODEL),
    "best_threshold.joblib"
)

THRESHOLD_START = 0.05
THRESHOLD_END = 0.95
THRESHOLD_STEP = 0.01


# ==========================================================
# SAFE DIVISION
# ==========================================================

def safe_divide(
    numerator,
    denominator
):
    """
    Safely divide two values.

    Returns 0.0 when the denominator is zero.
    """

    if denominator == 0:

        return 0.0

    return numerator / denominator


# ==========================================================
# SAFE FILE NAME
# ==========================================================

def create_safe_filename(
    value
):
    """
    Convert a model name into a filesystem-safe filename.
    """

    safe_name = str(
        value
    ).strip().lower()

    safe_name = safe_name.replace(
        " ",
        "_"
    )

    safe_name = safe_name.replace(
        "-",
        "_"
    )

    safe_name = safe_name.replace(
        "/",
        "_"
    )

    safe_name = safe_name.replace(
        "\\",
        "_"
    )

    return safe_name


# ==========================================================
# LOAD OPTIMIZED THRESHOLD
# ==========================================================

def load_prediction_threshold():
    """
    Load the optimized threshold saved during model training.

    The default threshold of 0.50 is returned when the threshold
    file does not exist or contains an invalid value.
    """

    if not os.path.exists(
        BEST_THRESHOLD_FILE
    ):

        print(
            "\nOptimized threshold file not found."
        )

        print(
            f"Using default threshold: {DEFAULT_THRESHOLD:.2f}"
        )

        return DEFAULT_THRESHOLD

    try:

        threshold = joblib.load(
            BEST_THRESHOLD_FILE
        )

        threshold = float(
            threshold
        )

        if not 0.0 < threshold < 1.0:

            raise ValueError(
                "Threshold must be between 0 and 1."
            )

        return threshold

    except Exception as error:

        print(
            "\nOptimized threshold could not be loaded."
        )

        print(
            f"Reason: {error}"
        )

        print(
            f"Using default threshold: {DEFAULT_THRESHOLD:.2f}"
        )

        return DEFAULT_THRESHOLD


# ==========================================================
# GET PREDICTION PROBABILITIES
# ==========================================================

def get_prediction_probabilities(
    model,
    X_test
):
    """
    Return positive-class probabilities.

    predict_proba is preferred. If it is unavailable,
    decision_function is converted using the sigmoid function.

    Returns None when neither method is available.
    """

    if hasattr(
        model,
        "predict_proba"
    ):

        probabilities = model.predict_proba(
            X_test
        )

        probabilities = np.asarray(
            probabilities
        )

        if (
            probabilities.ndim == 2
            and probabilities.shape[1] >= 2
        ):

            return probabilities[:, 1]

    if hasattr(
        model,
        "decision_function"
    ):

        decision_scores = model.decision_function(
            X_test
        )

        decision_scores = np.asarray(
            decision_scores,
            dtype=float
        )

        decision_scores = np.clip(
            decision_scores,
            -500,
            500
        )

        probabilities = 1 / (
            1 + np.exp(
                -decision_scores
            )
        )

        return probabilities

    return None


# ==========================================================
# CREATE THRESHOLD ANALYSIS
# ==========================================================

def create_threshold_analysis(
    y_test,
    probabilities
):
    """
    Evaluate model performance at multiple classification
    thresholds.

    Returns a DataFrame containing threshold-level metrics.
    """

    thresholds = np.arange(
        THRESHOLD_START,
        THRESHOLD_END + THRESHOLD_STEP,
        THRESHOLD_STEP
    )

    analysis = []

    for threshold in thresholds:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        matrix = confusion_matrix(
            y_test,
            predictions,
            labels=[0, 1]
        )

        tn, fp, fn, tp = matrix.ravel()

        analysis.append({

            "Threshold":
            round(
                float(threshold),
                4
            ),

            "Accuracy":
            accuracy_score(
                y_test,
                predictions
            ),

            "Balanced Accuracy":
            balanced_accuracy_score(
                y_test,
                predictions
            ),

            "Precision":
            precision_score(
                y_test,
                predictions,
                zero_division=0
            ),

            "Recall":
            recall_score(
                y_test,
                predictions,
                zero_division=0
            ),

            "Specificity":
            safe_divide(
                tn,
                tn + fp
            ),

            "False Positive Rate":
            safe_divide(
                fp,
                fp + tn
            ),

            "F1 Score":
            f1_score(
                y_test,
                predictions,
                zero_division=0
            ),

            "F2 Score":
            fbeta_score(
                y_test,
                predictions,
                beta=2,
                zero_division=0
            ),

            "True Negatives":
            int(tn),

            "False Positives":
            int(fp),

            "False Negatives":
            int(fn),

            "True Positives":
            int(tp)

        })

    return pd.DataFrame(
        analysis
    )


# ==========================================================
# SAVE THRESHOLD TRADE-OFF CHART
# ==========================================================

def save_threshold_tradeoff_chart(
    threshold_df,
    selected_threshold,
    model_name,
    safe_model_name
):
    """
    Save a threshold trade-off chart.

    The graph compares balanced accuracy, precision, recall,
    specificity and F1 score across thresholds.
    """

    plt.figure(
        figsize=(11, 7)
    )

    plt.plot(
        threshold_df["Threshold"],
        threshold_df["Balanced Accuracy"],
        label="Balanced Accuracy"
    )

    plt.plot(
        threshold_df["Threshold"],
        threshold_df["Precision"],
        label="Precision"
    )

    plt.plot(
        threshold_df["Threshold"],
        threshold_df["Recall"],
        label="Recall"
    )

    plt.plot(
        threshold_df["Threshold"],
        threshold_df["Specificity"],
        label="Specificity"
    )

    plt.plot(
        threshold_df["Threshold"],
        threshold_df["F1 Score"],
        label="F1 Score"
    )

    plt.axvline(
        x=selected_threshold,
        linestyle="--",
        label=(
            "Selected Threshold "
            f"({selected_threshold:.2f})"
        )
    )

    plt.title(
        f"{model_name} - Threshold Trade-Off"
    )

    plt.xlabel(
        "Classification Threshold"
    )

    plt.ylabel(
        "Metric Score"
    )

    plt.ylim(
        0,
        1.05
    )

    plt.grid(
        alpha=0.3
    )

    plt.legend()

    plt.tight_layout()

    output_path = os.path.join(
        REPORT_DIR,
        (
            f"{safe_model_name}_"
            "threshold_tradeoff.png"
        )
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    return output_path


# ==========================================================
# EVALUATE MODEL
# ==========================================================

def evaluate_model(
    model,
    X_test,
    y_test,
    model_name="Model",
    threshold=None
):
    """
    Evaluate a trained model and save evaluation reports.

    Parameters
    ----------
    model:
        Trained classification model.

    X_test:
        Preprocessed testing features.

    y_test:
        True testing labels.

    model_name:
        Name used in console output and report filenames.

    threshold:
        Optional custom classification threshold between 0 and 1.
        When omitted, the saved optimized threshold is used.

    Returns
    -------
    dict
        Dictionary containing all evaluation metrics.
    """

    os.makedirs(
        REPORT_DIR,
        exist_ok=True
    )

    safe_model_name = create_safe_filename(
        model_name
    )

    print(
        "\n"
        + "=" * 70
    )

    print(
        f"EVALUATING {model_name.upper()}"
    )

    print(
        "=" * 70
    )

    # ======================================================
    # Resolve Threshold
    # ======================================================

    if threshold is None:

        selected_threshold = (
            load_prediction_threshold()
        )

    else:

        try:

            selected_threshold = float(
                threshold
            )

        except (
            TypeError,
            ValueError
        ) as error:

            raise ValueError(
                "Threshold must be a numeric value "
                "between 0 and 1."
            ) from error

        if not 0.0 < selected_threshold < 1.0:

            raise ValueError(
                "Threshold must be greater than 0 "
                "and less than 1."
            )

    # ======================================================
    # Predictions and Probabilities
    # ======================================================

    y_prob = get_prediction_probabilities(
        model,
        X_test
    )

    if y_prob is not None:

        y_prob = np.asarray(
            y_prob,
            dtype=float
        )

        y_prob = np.clip(
            y_prob,
            1e-15,
            1 - 1e-15
        )

        y_pred = (
            y_prob >= selected_threshold
        ).astype(int)

    else:

        print(
            "\nWarning: Probability predictions are unavailable."
        )

        print(
            "Using model.predict() for final classification."
        )

        y_pred = model.predict(
            X_test
        )

    # ======================================================
    # Confusion Matrix Values
    # ======================================================

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    # ======================================================
    # Classification Metrics
    # ======================================================

    accuracy = accuracy_score(
        y_test,
        y_pred
    )

    balanced_accuracy = (
        balanced_accuracy_score(
            y_test,
            y_pred
        )
    )

    precision = precision_score(
        y_test,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        zero_division=0
    )

    specificity = safe_divide(
        tn,
        tn + fp
    )

    false_positive_rate = safe_divide(
        fp,
        fp + tn
    )

    f1 = f1_score(
        y_test,
        y_pred,
        zero_division=0
    )

    f2 = fbeta_score(
        y_test,
        y_pred,
        beta=2,
        zero_division=0
    )

    mcc = matthews_corrcoef(
        y_test,
        y_pred
    )

    roc_auc = None
    pr_auc = None
    model_log_loss = None
    brier_score = None

    unique_classes = np.unique(
        y_test
    )

    if (
        y_prob is not None
        and len(unique_classes) == 2
    ):

        roc_auc = roc_auc_score(
            y_test,
            y_prob
        )

        pr_auc = average_precision_score(
            y_test,
            y_prob
        )

        model_log_loss = log_loss(
            y_test,
            y_prob,
            labels=[0, 1]
        )

        brier_score = brier_score_loss(
            y_test,
            y_prob
        )

    metrics = {

        "Model":
        model_name,

        "Threshold":
        selected_threshold,

        "Accuracy":
        accuracy,

        "Balanced Accuracy":
        balanced_accuracy,

        "Precision":
        precision,

        "Recall":
        recall,

        "Specificity":
        specificity,

        "False Positive Rate":
        false_positive_rate,

        "F1 Score":
        f1,

        "F2 Score":
        f2,

        "ROC AUC":
        roc_auc,

        "PR AUC":
        pr_auc,

        "MCC":
        mcc,

        "Log Loss":
        model_log_loss,

        "Brier Score":
        brier_score,

        "True Negatives":
        int(tn),

        "False Positives":
        int(fp),

        "False Negatives":
        int(fn),

        "True Positives":
        int(tp)

    }

    # ======================================================
    # Print Metrics
    # ======================================================

    print(
        f"Threshold           : "
        f"{selected_threshold:.4f}"
    )

    print(
        f"Accuracy            : "
        f"{accuracy:.4f}"
    )

    print(
        f"Balanced Accuracy   : "
        f"{balanced_accuracy:.4f}"
    )

    print(
        f"Precision           : "
        f"{precision:.4f}"
    )

    print(
        f"Recall              : "
        f"{recall:.4f}"
    )

    print(
        f"Specificity         : "
        f"{specificity:.4f}"
    )

    print(
        f"False Positive Rate : "
        f"{false_positive_rate:.4f}"
    )

    print(
        f"F1 Score            : "
        f"{f1:.4f}"
    )

    print(
        f"F2 Score            : "
        f"{f2:.4f}"
    )

    print(
        f"MCC                 : "
        f"{mcc:.4f}"
    )

    if roc_auc is not None:

        print(
            f"ROC AUC             : "
            f"{roc_auc:.4f}"
        )

    if pr_auc is not None:

        print(
            f"PR AUC              : "
            f"{pr_auc:.4f}"
        )

    if model_log_loss is not None:

        print(
            f"Log Loss            : "
            f"{model_log_loss:.4f}"
        )

    if brier_score is not None:

        print(
            f"Brier Score         : "
            f"{brier_score:.4f}"
        )

    print(
        "\nConfusion Matrix"
    )

    print(
        cm
    )

    # ======================================================
    # Save Metrics CSV
    # ======================================================

    metrics_df = pd.DataFrame(
        [metrics]
    )

    metrics_path = os.path.join(
        REPORT_DIR,
        f"{safe_model_name}_evaluation_metrics.csv"
    )

    metrics_df.to_csv(
        metrics_path,
        index=False
    )

    # ======================================================
    # Save Confusion Matrix Data
    # ======================================================

    confusion_data = pd.DataFrame({

        "Actual Class":
        [
            "No Churn",
            "No Churn",
            "Churn",
            "Churn"
        ],

        "Predicted Class":
        [
            "No Churn",
            "Churn",
            "No Churn",
            "Churn"
        ],

        "Count":
        [
            int(tn),
            int(fp),
            int(fn),
            int(tp)
        ]

    })

    confusion_data_path = os.path.join(
        REPORT_DIR,
        f"{safe_model_name}_confusion_matrix.csv"
    )

    confusion_data.to_csv(
        confusion_data_path,
        index=False
    )

    # ======================================================
    # Confusion Matrix Plot
    # ======================================================

    plt.figure(
        figsize=(7, 6)
    )

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=[
            "No Churn",
            "Churn"
        ],
        yticklabels=[
            "No Churn",
            "Churn"
        ]
    )

    plt.title(
        (
            f"{model_name} - Confusion Matrix\n"
            f"Threshold = {selected_threshold:.2f}"
        )
    )

    plt.xlabel(
        "Predicted Class"
    )

    plt.ylabel(
        "Actual Class"
    )

    plt.tight_layout()

    confusion_plot_path = os.path.join(
        REPORT_DIR,
        f"{safe_model_name}_confusion_matrix.png"
    )

    plt.savefig(
        confusion_plot_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # ======================================================
    # ROC Curve
    # ======================================================

    roc_curve_path = None

    if (
        y_prob is not None
        and len(unique_classes) == 2
    ):

        RocCurveDisplay.from_predictions(
            y_test,
            y_prob,
            name=model_name
        )

        plt.title(
            f"{model_name} - ROC Curve"
        )

        plt.tight_layout()

        roc_curve_path = os.path.join(
            REPORT_DIR,
            f"{safe_model_name}_roc_curve.png"
        )

        plt.savefig(
            roc_curve_path,
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()

    # ======================================================
    # Precision-Recall Curve
    # ======================================================

    precision_recall_path = None

    if (
        y_prob is not None
        and len(unique_classes) == 2
    ):

        PrecisionRecallDisplay.from_predictions(
            y_test,
            y_prob,
            name=model_name
        )

        plt.title(
            (
                f"{model_name} - "
                "Precision-Recall Curve"
            )
        )

        plt.tight_layout()

        precision_recall_path = os.path.join(
            REPORT_DIR,
            (
                f"{safe_model_name}_"
                "precision_recall_curve.png"
            )
        )

        plt.savefig(
            precision_recall_path,
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()

    # ======================================================
    # Threshold Analysis
    # ======================================================

    threshold_analysis_path = None
    threshold_plot_path = None

    if y_prob is not None:

        threshold_df = create_threshold_analysis(
            y_test,
            y_prob
        )

        threshold_analysis_path = os.path.join(
            REPORT_DIR,
            (
                f"{safe_model_name}_"
                "threshold_analysis.csv"
            )
        )

        threshold_df.to_csv(
            threshold_analysis_path,
            index=False
        )

        threshold_plot_path = (
            save_threshold_tradeoff_chart(
                threshold_df,
                selected_threshold,
                model_name,
                safe_model_name
            )
        )

    # ======================================================
    # Feature Importance
    # ======================================================

    feature_importance_path = None

    if hasattr(
        model,
        "feature_importances_"
    ):

        importance = np.asarray(
            model.feature_importances_,
            dtype=float
        )

        feature_importance_df = pd.DataFrame({

            "Feature Index":
            np.arange(
                len(importance)
            ),

            "Importance":
            importance

        })

        feature_importance_df = (
            feature_importance_df
            .sort_values(
                by="Importance",
                ascending=False
            )
            .reset_index(drop=True)
        )

        feature_importance_csv_path = os.path.join(
            REPORT_DIR,
            (
                f"{safe_model_name}_"
                "feature_importance.csv"
            )
        )

        feature_importance_df.to_csv(
            feature_importance_csv_path,
            index=False
        )

        plt.figure(
            figsize=(12, 7)
        )

        plt.bar(
            feature_importance_df[
                "Feature Index"
            ].astype(str),
            feature_importance_df[
                "Importance"
            ]
        )

        plt.title(
            f"{model_name} - Feature Importance"
        )

        plt.xlabel(
            "Feature Index"
        )

        plt.ylabel(
            "Importance"
        )

        plt.xticks(
            rotation=90
        )

        plt.tight_layout()

        feature_importance_path = os.path.join(
            REPORT_DIR,
            (
                f"{safe_model_name}_"
                "feature_importance.png"
            )
        )

        plt.savefig(
            feature_importance_path,
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()

    # ======================================================
    # Final Summary
    # ======================================================

    print(
        "\nEvaluation reports saved successfully."
    )

    print(
        f"Location: {REPORT_DIR}"
    )

    print(
        f"Metrics CSV: {metrics_path}"
    )

    print(
        f"Confusion Matrix CSV: {confusion_data_path}"
    )

    print(
        f"Confusion Matrix Plot: {confusion_plot_path}"
    )

    if roc_curve_path is not None:

        print(
            f"ROC Curve: {roc_curve_path}"
        )

    if precision_recall_path is not None:

        print(
            "Precision-Recall Curve: "
            f"{precision_recall_path}"
        )

    if threshold_analysis_path is not None:

        print(
            "Threshold Analysis CSV: "
            f"{threshold_analysis_path}"
        )

    if threshold_plot_path is not None:

        print(
            "Threshold Trade-Off Plot: "
            f"{threshold_plot_path}"
        )

    if feature_importance_path is not None:

        print(
            "Feature Importance Plot: "
            f"{feature_importance_path}"
        )

    return metrics