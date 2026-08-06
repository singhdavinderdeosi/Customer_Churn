import os
import json
import time
import joblib
import pandas as pd
import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    roc_auc_score,
    average_precision_score,
    balanced_accuracy_score,
    matthews_corrcoef,
    confusion_matrix,
    classification_report,
    log_loss,
    brier_score_loss
)

from src.config import (
    BEST_MODEL,
    MODEL_REPORT,
    REPORT_DIR,
    RANDOM_STATE,
    MAX_ITER,
    N_ESTIMATORS
)


# ==========================================================
# Phase 1 Configuration
# ==========================================================

CV_FOLDS = 3

THRESHOLD_START = 0.05
THRESHOLD_END = 0.95
THRESHOLD_STEP = 0.01

DEFAULT_THRESHOLD = 0.50

BEST_THRESHOLD_FILE = os.path.join(
    os.path.dirname(BEST_MODEL),
    "best_threshold.joblib"
)

MODEL_METADATA_FILE = os.path.join(
    REPORT_DIR,
    "best_model_metadata.json"
)

THRESHOLD_REPORT = os.path.join(
    REPORT_DIR,
    "threshold_analysis.csv"
)

CONFUSION_MATRIX_REPORT = os.path.join(
    REPORT_DIR,
    "confusion_matrices.csv"
)

CLASSIFICATION_REPORT_FILE = os.path.join(
    REPORT_DIR,
    "classification_reports.txt"
)


# ==========================================================
# Safe Metric Helper
# ==========================================================

def safe_divide(numerator, denominator):
    """
    Safely divide two values.

    Returns 0.0 when the denominator is zero.
    """

    if denominator == 0:
        return 0.0

    return numerator / denominator


# ==========================================================
# Get Prediction Probabilities
# ==========================================================

def get_prediction_probabilities(model, X_test):
    """
    Return positive-class probabilities from the model.

    If predict_proba is unavailable, decision_function is used
    and converted into probabilities using the sigmoid function.

    Returns None if neither method is supported.
    """

    if hasattr(model, "predict_proba"):

        probabilities = model.predict_proba(X_test)

        if probabilities.ndim == 2 and probabilities.shape[1] >= 2:
            return probabilities[:, 1]

    if hasattr(model, "decision_function"):

        decision_scores = model.decision_function(X_test)

        decision_scores = np.clip(
            decision_scores,
            -500,
            500
        )

        probabilities = 1 / (
            1 + np.exp(-decision_scores)
        )

        return probabilities

    return None


# ==========================================================
# Threshold Optimisation
# ==========================================================

def optimise_threshold(
    y_true,
    probabilities,
    model_name
):
    """
    Find the best classification threshold.

    The primary optimisation metric is balanced accuracy.
    F1 score is used as a tie-breaker.

    Returns:
        best_threshold
        threshold_results_dataframe
    """

    thresholds = np.arange(
        THRESHOLD_START,
        THRESHOLD_END + THRESHOLD_STEP,
        THRESHOLD_STEP
    )

    threshold_results = []

    best_threshold = DEFAULT_THRESHOLD
    best_balanced_accuracy = -1.0
    best_f1 = -1.0

    for threshold in thresholds:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        matrix = confusion_matrix(
            y_true,
            predictions,
            labels=[0, 1]
        )

        tn, fp, fn, tp = matrix.ravel()

        accuracy = accuracy_score(
            y_true,
            predictions
        )

        precision = precision_score(
            y_true,
            predictions,
            zero_division=0
        )

        recall = recall_score(
            y_true,
            predictions,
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
            y_true,
            predictions,
            zero_division=0
        )

        balanced_accuracy = balanced_accuracy_score(
            y_true,
            predictions
        )

        threshold_results.append({

            "Model": model_name,

            "Threshold":
            round(float(threshold), 4),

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

            "True Negatives":
            int(tn),

            "False Positives":
            int(fp),

            "False Negatives":
            int(fn),

            "True Positives":
            int(tp)

        })

        better_balanced_accuracy = (
            balanced_accuracy >
            best_balanced_accuracy
        )

        same_balanced_accuracy = np.isclose(
            balanced_accuracy,
            best_balanced_accuracy
        )

        better_f1 = f1 > best_f1

        if (
            better_balanced_accuracy
            or (
                same_balanced_accuracy
                and better_f1
            )
        ):

            best_balanced_accuracy = (
                balanced_accuracy
            )

            best_f1 = f1

            best_threshold = float(
                threshold
            )

    threshold_results_df = pd.DataFrame(
        threshold_results
    )

    return (
        best_threshold,
        threshold_results_df
    )


# ==========================================================
# Cross Validation
# ==========================================================

def perform_cross_validation(
    model,
    X_train,
    y_train
):
    """
    Perform stratified cross-validation.

    Balanced accuracy, F1 and ROC AUC are calculated.

    Three folds are used by default because the churn dataset
    is large and five-fold validation can significantly increase
    model-training time.
    """

    class_counts = pd.Series(
        y_train
    ).value_counts()

    if len(class_counts) < 2:

        print(
            "Cross-validation skipped: "
            "training data contains only one class."
        )

        return {
            "CV Balanced Accuracy Mean": None,
            "CV Balanced Accuracy Std": None,
            "CV F1 Mean": None,
            "CV F1 Std": None,
            "CV ROC AUC Mean": None,
            "CV ROC AUC Std": None
        }

    minimum_class_count = int(
        class_counts.min()
    )

    folds = min(
        CV_FOLDS,
        minimum_class_count
    )

    if folds < 2:

        print(
            "Cross-validation skipped: "
            "insufficient observations in one class."
        )

        return {
            "CV Balanced Accuracy Mean": None,
            "CV Balanced Accuracy Std": None,
            "CV F1 Mean": None,
            "CV F1 Std": None,
            "CV ROC AUC Mean": None,
            "CV ROC AUC Std": None
        }

    cross_validator = StratifiedKFold(
        n_splits=folds,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    scoring = {
        "balanced_accuracy":
        "balanced_accuracy",

        "f1":
        "f1",

        "roc_auc":
        "roc_auc"
    }

    print(
        f"\nRunning {folds}-fold "
        "stratified cross-validation..."
    )

    cv_results = cross_validate(
        model,
        X_train,
        y_train,
        cv=cross_validator,
        scoring=scoring,
        n_jobs=1,
        return_train_score=False,
        error_score=np.nan
    )

    return {

        "CV Balanced Accuracy Mean":
        float(
            np.nanmean(
                cv_results[
                    "test_balanced_accuracy"
                ]
            )
        ),

        "CV Balanced Accuracy Std":
        float(
            np.nanstd(
                cv_results[
                    "test_balanced_accuracy"
                ]
            )
        ),

        "CV F1 Mean":
        float(
            np.nanmean(
                cv_results["test_f1"]
            )
        ),

        "CV F1 Std":
        float(
            np.nanstd(
                cv_results["test_f1"]
            )
        ),

        "CV ROC AUC Mean":
        float(
            np.nanmean(
                cv_results["test_roc_auc"]
            )
        ),

        "CV ROC AUC Std":
        float(
            np.nanstd(
                cv_results["test_roc_auc"]
            )
        )
    }


# ==========================================================
# Select Threshold (on the VALIDATION set only)
# ==========================================================

def select_threshold(
    model,
    X_val,
    y_val,
    model_name
):
    """
    Choose the classification threshold using the validation set.

    This is the only place threshold search happens. The test set
    is never used to choose a threshold — it is only used, once,
    to report the metrics that result from the threshold already
    chosen here. This keeps the final test numbers honest.

    Returns:
        best_threshold
        threshold_results_dataframe (scored on validation data)
    """

    probabilities = get_prediction_probabilities(
        model,
        X_val
    )

    if probabilities is None:

        print(
            "\nWarning: The model does not support "
            "probability predictions."
        )

        print(
            "A default threshold of 0.50 will be used."
        )

        return DEFAULT_THRESHOLD, pd.DataFrame()

    probabilities = np.clip(
        np.asarray(probabilities, dtype=float),
        1e-15,
        1 - 1e-15
    )

    best_threshold, threshold_results_df = optimise_threshold(
        y_val,
        probabilities,
        model_name
    )

    return best_threshold, threshold_results_df


# ==========================================================
# Evaluate Model
# ==========================================================

def evaluate_model(
    model,
    X_test,
    y_test,
    model_name,
    threshold
):
    """
    Evaluate a trained model on the test set using a threshold
    that was already chosen on the validation set (see
    `select_threshold`). No threshold search happens here.

    Returns:
        metrics
        classification_report_text
        confusion_matrix_values
    """

    probabilities = get_prediction_probabilities(
        model,
        X_test
    )

    best_threshold = threshold

    if probabilities is not None:

        probabilities = np.asarray(
            probabilities,
            dtype=float
        )

        probabilities = np.clip(
            probabilities,
            1e-15,
            1 - 1e-15
        )

        predictions = (
            probabilities >= best_threshold
        ).astype(int)

    else:

        print(
            "\nWarning: The model does not support "
            "probability predictions."
        )

        print(
            "The default model predictions will be used."
        )

        predictions = model.predict(
            X_test
        )

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    tn, fp, fn, tp = matrix.ravel()

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    balanced_accuracy = (
        balanced_accuracy_score(
            y_test,
            predictions
        )
    )

    precision = precision_score(
        y_test,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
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
        predictions,
        zero_division=0
    )

    f2 = fbeta_score(
        y_test,
        predictions,
        beta=2,
        zero_division=0
    )

    mcc = matthews_corrcoef(
        y_test,
        predictions
    )

    roc_auc = None
    pr_auc = None
    model_log_loss = None
    brier_score = None

    unique_classes = np.unique(
        y_test
    )

    if (
        probabilities is not None
        and len(unique_classes) == 2
    ):

        roc_auc = roc_auc_score(
            y_test,
            probabilities
        )

        pr_auc = average_precision_score(
            y_test,
            probabilities
        )

        model_log_loss = log_loss(
            y_test,
            probabilities,
            labels=[0, 1]
        )

        brier_score = brier_score_loss(
            y_test,
            probabilities
        )

    report_text = classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=[
            "No Churn",
            "Churn"
        ],
        zero_division=0
    )

    metrics = {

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

        "Best Threshold":
        best_threshold,

        "True Negatives":
        int(tn),

        "False Positives":
        int(fp),

        "False Negatives":
        int(fn),

        "True Positives":
        int(tp)
    }

    print("\nConfusion Matrix")
    print(matrix)

    print("\nClassification Report")
    print(report_text)

    return (
        metrics,
        report_text,
        matrix
    )


# ==========================================================
# Save Feature Importance
# ==========================================================

def save_feature_importance(
    model,
    model_name,
    feature_names=None
):
    """
    Save tree-based feature importance.

    Each model receives a separate report so that reports are
    not overwritten when multiple tree models are trained.

    `feature_names` should be the real, post-encoding column
    names (e.g. from `preprocessor.get_feature_names_out()`),
    so the report is actually readable instead of listing raw
    column indices.
    """

    if not hasattr(
        model,
        "feature_importances_"
    ):
        return

    os.makedirs(
        REPORT_DIR,
        exist_ok=True
    )

    n_features = len(model.feature_importances_)

    if feature_names is None or len(feature_names) != n_features:
        names = [f"Feature {i}" for i in range(n_features)]
    else:
        names = list(feature_names)

    importance = pd.DataFrame({

        "Feature":
        names,

        "Importance":
        model.feature_importances_

    })

    importance = importance.sort_values(
        by="Importance",
        ascending=False
    ).reset_index(drop=True)

    safe_model_name = (
        model_name
        .lower()
        .replace(" ", "_")
        .replace("-", "_")
    )

    output_path = os.path.join(
        REPORT_DIR,
        (
            f"feature_importance_"
            f"{safe_model_name}.csv"
        )
    )

    importance.to_csv(
        output_path,
        index=False
    )

    print("\nTop 10 Important Features")
    print(importance.head(10))

    print(
        "\nFeature importance saved:"
    )

    print(output_path)


# ==========================================================
# Save Logistic Regression Coefficients
# ==========================================================

def save_logistic_coefficients(
    model,
    model_name,
    feature_names=None
):
    """
    Save Logistic Regression coefficients.

    Positive coefficients increase predicted churn probability,
    while negative coefficients reduce predicted churn probability.

    `feature_names` should be the real, post-encoding column
    names (e.g. from `preprocessor.get_feature_names_out()`).
    """

    if not hasattr(model, "coef_"):
        return

    coefficients = np.asarray(
        model.coef_
    )

    if coefficients.ndim != 2:
        return

    if coefficients.shape[0] != 1:
        return

    coefficient_values = (
        coefficients[0]
    )

    n_features = len(coefficient_values)

    if feature_names is None or len(feature_names) != n_features:
        names = [f"Feature {i}" for i in range(n_features)]
    else:
        names = list(feature_names)

    coefficient_df = pd.DataFrame({

        "Feature":
        names,

        "Coefficient":
        coefficient_values,

        "Absolute Coefficient":
        np.abs(
            coefficient_values
        )

    })

    coefficient_df = (
        coefficient_df
        .sort_values(
            by="Absolute Coefficient",
            ascending=False
        )
        .reset_index(drop=True)
    )

    safe_model_name = (
        model_name
        .lower()
        .replace(" ", "_")
        .replace("-", "_")
    )

    output_path = os.path.join(
        REPORT_DIR,
        (
            f"coefficients_"
            f"{safe_model_name}.csv"
        )
    )

    coefficient_df.to_csv(
        output_path,
        index=False
    )

    print(
        "\nTop 10 Logistic Regression "
        "Coefficients"
    )

    print(
        coefficient_df.head(10)
    )

    print(
        "\nCoefficient report saved:"
    )

    print(output_path)


# ==========================================================
# Format Optional Metric
# ==========================================================

def format_metric(value):
    """
    Format a metric for console output.
    """

    if value is None:
        return "Not available"

    if pd.isna(value):
        return "Not available"

    return f"{value:.4f}"


# ==========================================================
# Make JSON-Compatible Value
# ==========================================================

def make_json_compatible(value):
    """
    Convert NumPy and pandas values into JSON-compatible values.
    """

    if value is None:
        return None

    if isinstance(
        value,
        (
            np.integer,
            np.int8,
            np.int16,
            np.int32,
            np.int64
        )
    ):
        return int(value)

    if isinstance(
        value,
        (
            np.floating,
            np.float16,
            np.float32,
            np.float64
        )
    ):

        if np.isnan(value):
            return None

        return float(value)

    if pd.isna(value):
        return None

    return value


# ==========================================================
# Train Models
# ==========================================================

def train_models(
    X_train,
    y_train,
    X_val,
    y_val,
    X_test,
    y_test,
    feature_names=None
):
    """
    Train, validate and compare churn-classification models.

    Best-model selection uses balanced accuracy as the primary
    metric and ROC AUC as the tie-breaker.

    The validation set (X_val, y_val) is used only to pick each
    model's classification threshold. The test set (X_test,
    y_test) is touched exactly once per model, purely to report
    final metrics at the threshold already chosen on validation.
    """

    os.makedirs(
        REPORT_DIR,
        exist_ok=True
    )

    model_directory = os.path.dirname(
        BEST_MODEL
    )

    if model_directory:

        os.makedirs(
            model_directory,
            exist_ok=True
        )

    models = {

        "Logistic Regression":

        LogisticRegression(
            max_iter=MAX_ITER,
            random_state=RANDOM_STATE,
            class_weight="balanced"
        ),

        "Decision Tree":

        DecisionTreeClassifier(
            max_depth=8,
            random_state=RANDOM_STATE,
            class_weight="balanced"
        ),

        "Random Forest":

        RandomForestClassifier(
            n_estimators=N_ESTIMATORS,
            max_depth=10,
            random_state=RANDOM_STATE,
            class_weight="balanced",
            n_jobs=-1
        )
    }

    results = []

    all_threshold_results = []
    all_confusion_matrices = []
    all_classification_reports = []

    best_model = None
    best_model_name = ""
    best_threshold = DEFAULT_THRESHOLD
    best_metrics = None

    best_balanced_accuracy = -1.0
    best_roc_auc = -1.0

    print("\n" + "=" * 70)
    print("MODEL TRAINING")
    print("=" * 70)

    for name, model in models.items():

        print(f"\nTraining {name}")
        print("-" * 70)

        # --------------------------------------------------
        # Cross Validation
        # --------------------------------------------------

        cv_metrics = perform_cross_validation(
            model,
            X_train,
            y_train
        )

        # --------------------------------------------------
        # Final Model Training
        # --------------------------------------------------

        start = time.time()

        model.fit(
            X_train,
            y_train
        )

        training_time = (
            time.time() - start
        )

        # --------------------------------------------------
        # Threshold Selection (validation set only)
        # --------------------------------------------------

        (
            chosen_threshold,
            threshold_results_df
        ) = select_threshold(
            model,
            X_val,
            y_val,
            name
        )

        if not threshold_results_df.empty:

            all_threshold_results.append(
                threshold_results_df
            )

        # --------------------------------------------------
        # Test-Set Evaluation (threshold fixed beforehand)
        # --------------------------------------------------

        (
            metrics,
            classification_report_text,
            matrix
        ) = evaluate_model(
            model,
            X_test,
            y_test,
            name,
            chosen_threshold
        )

        all_classification_reports.append(
            "\n".join([
                "=" * 70,
                name,
                "=" * 70,
                classification_report_text
            ])
        )

        tn, fp, fn, tp = (
            matrix.ravel()
        )

        all_confusion_matrices.append({

            "Model": name,

            "Threshold":
            metrics["Best Threshold"],

            "True Negatives":
            int(tn),

            "False Positives":
            int(fp),

            "False Negatives":
            int(fn),

            "True Positives":
            int(tp)

        })

        result = {

            "Model":
            name,

            "Accuracy":
            round(
                metrics["Accuracy"],
                4
            ),

            "Balanced Accuracy":
            round(
                metrics[
                    "Balanced Accuracy"
                ],
                4
            ),

            "Precision":
            round(
                metrics["Precision"],
                4
            ),

            "Recall":
            round(
                metrics["Recall"],
                4
            ),

            "Specificity":
            round(
                metrics["Specificity"],
                4
            ),

            "False Positive Rate":
            round(
                metrics[
                    "False Positive Rate"
                ],
                4
            ),

            "F1 Score":
            round(
                metrics["F1 Score"],
                4
            ),

            "F2 Score":
            round(
                metrics["F2 Score"],
                4
            ),

            "ROC AUC":
            (
                round(
                    metrics["ROC AUC"],
                    4
                )
                if metrics["ROC AUC"]
                is not None
                else None
            ),

            "PR AUC":
            (
                round(
                    metrics["PR AUC"],
                    4
                )
                if metrics["PR AUC"]
                is not None
                else None
            ),

            "MCC":
            round(
                metrics["MCC"],
                4
            ),

            "Log Loss":
            (
                round(
                    metrics["Log Loss"],
                    4
                )
                if metrics["Log Loss"]
                is not None
                else None
            ),

            "Brier Score":
            (
                round(
                    metrics["Brier Score"],
                    4
                )
                if metrics["Brier Score"]
                is not None
                else None
            ),

            "Best Threshold":
            round(
                metrics["Best Threshold"],
                4
            ),

            "CV Balanced Accuracy Mean":
            (
                round(
                    cv_metrics[
                        "CV Balanced Accuracy Mean"
                    ],
                    4
                )
                if cv_metrics[
                    "CV Balanced Accuracy Mean"
                ] is not None
                else None
            ),

            "CV Balanced Accuracy Std":
            (
                round(
                    cv_metrics[
                        "CV Balanced Accuracy Std"
                    ],
                    4
                )
                if cv_metrics[
                    "CV Balanced Accuracy Std"
                ] is not None
                else None
            ),

            "CV F1 Mean":
            (
                round(
                    cv_metrics["CV F1 Mean"],
                    4
                )
                if cv_metrics[
                    "CV F1 Mean"
                ] is not None
                else None
            ),

            "CV F1 Std":
            (
                round(
                    cv_metrics["CV F1 Std"],
                    4
                )
                if cv_metrics[
                    "CV F1 Std"
                ] is not None
                else None
            ),

            "CV ROC AUC Mean":
            (
                round(
                    cv_metrics[
                        "CV ROC AUC Mean"
                    ],
                    4
                )
                if cv_metrics[
                    "CV ROC AUC Mean"
                ] is not None
                else None
            ),

            "CV ROC AUC Std":
            (
                round(
                    cv_metrics[
                        "CV ROC AUC Std"
                    ],
                    4
                )
                if cv_metrics[
                    "CV ROC AUC Std"
                ] is not None
                else None
            ),

            "True Negatives":
            metrics["True Negatives"],

            "False Positives":
            metrics["False Positives"],

            "False Negatives":
            metrics["False Negatives"],

            "True Positives":
            metrics["True Positives"],

            "Training Time (sec)":
            round(
                training_time,
                2
            )
        }

        results.append(result)

        # --------------------------------------------------
        # Console Results
        # --------------------------------------------------

        print("\nEvaluation Metrics")
        print("-" * 70)

        print(
            "Accuracy             : "
            f"{metrics['Accuracy']:.4f}"
        )

        print(
            "Balanced Accuracy    : "
            f"{metrics['Balanced Accuracy']:.4f}"
        )

        print(
            "Precision            : "
            f"{metrics['Precision']:.4f}"
        )

        print(
            "Recall               : "
            f"{metrics['Recall']:.4f}"
        )

        print(
            "Specificity          : "
            f"{metrics['Specificity']:.4f}"
        )

        print(
            "False Positive Rate  : "
            f"{metrics['False Positive Rate']:.4f}"
        )

        print(
            "F1 Score             : "
            f"{metrics['F1 Score']:.4f}"
        )

        print(
            "F2 Score             : "
            f"{metrics['F2 Score']:.4f}"
        )

        print(
            "ROC AUC              : "
            f"{format_metric(metrics['ROC AUC'])}"
        )

        print(
            "PR AUC               : "
            f"{format_metric(metrics['PR AUC'])}"
        )

        print(
            "MCC                  : "
            f"{metrics['MCC']:.4f}"
        )

        print(
            "Log Loss             : "
            f"{format_metric(metrics['Log Loss'])}"
        )

        print(
            "Brier Score          : "
            f"{format_metric(metrics['Brier Score'])}"
        )

        print(
            "Best Threshold       : "
            f"{metrics['Best Threshold']:.2f}"
        )

        print(
            "CV Balanced Accuracy : "
            f"{format_metric(cv_metrics['CV Balanced Accuracy Mean'])}"
            " +/- "
            f"{format_metric(cv_metrics['CV Balanced Accuracy Std'])}"
        )

        print(
            "CV F1 Score          : "
            f"{format_metric(cv_metrics['CV F1 Mean'])}"
            " +/- "
            f"{format_metric(cv_metrics['CV F1 Std'])}"
        )

        print(
            "CV ROC AUC           : "
            f"{format_metric(cv_metrics['CV ROC AUC Mean'])}"
            " +/- "
            f"{format_metric(cv_metrics['CV ROC AUC Std'])}"
        )

        print(
            "Training Time        : "
            f"{training_time:.2f} sec"
        )

        # --------------------------------------------------
        # Feature Reports
        # --------------------------------------------------

        save_feature_importance(
            model,
            name,
            feature_names
        )

        save_logistic_coefficients(
            model,
            name,
            feature_names
        )

        # --------------------------------------------------
        # Select Best Model
        # --------------------------------------------------

        current_balanced_accuracy = (
            metrics["Balanced Accuracy"]
        )

        current_roc_auc = (
            metrics["ROC AUC"]
            if metrics["ROC AUC"] is not None
            else -1.0
        )

        better_balanced_accuracy = (
            current_balanced_accuracy
            >
            best_balanced_accuracy
        )

        same_balanced_accuracy = np.isclose(
            current_balanced_accuracy,
            best_balanced_accuracy
        )

        better_roc_auc = (
            current_roc_auc >
            best_roc_auc
        )

        if (
            better_balanced_accuracy
            or (
                same_balanced_accuracy
                and better_roc_auc
            )
        ):

            best_balanced_accuracy = (
                current_balanced_accuracy
            )

            best_roc_auc = (
                current_roc_auc
            )

            best_model = model
            best_model_name = name

            best_threshold = metrics[
                "Best Threshold"
            ]

            best_metrics = metrics

    # ======================================================
    # Validate Best Model
    # ======================================================

    if best_model is None:

        raise RuntimeError(
            "Model training completed, but no best model "
            "was selected."
        )

    # ======================================================
    # Save Best Model
    # ======================================================

    joblib.dump(
        best_model,
        BEST_MODEL
    )

    # Keep the threshold separate so the existing model-loading
    # process remains compatible.
    joblib.dump(
        float(best_threshold),
        BEST_THRESHOLD_FILE
    )

    # ======================================================
    # Save Main Model Comparison
    # ======================================================

    results_df = pd.DataFrame(
        results
    )

    results_df = results_df.sort_values(
        by=[
            "Balanced Accuracy",
            "ROC AUC",
            "F1 Score"
        ],
        ascending=[
            False,
            False,
            False
        ],
        na_position="last"
    ).reset_index(drop=True)

    results_df.to_csv(
        MODEL_REPORT,
        index=False
    )

    # ======================================================
    # Save Threshold Analysis
    # ======================================================

    if all_threshold_results:

        threshold_report_df = pd.concat(
            all_threshold_results,
            ignore_index=True
        )

        threshold_report_df.to_csv(
            THRESHOLD_REPORT,
            index=False
        )

    # ======================================================
    # Save Confusion Matrices
    # ======================================================

    confusion_matrix_df = pd.DataFrame(
        all_confusion_matrices
    )

    confusion_matrix_df.to_csv(
        CONFUSION_MATRIX_REPORT,
        index=False
    )

    # ======================================================
    # Save Classification Reports
    # ======================================================

    with open(
        CLASSIFICATION_REPORT_FILE,
        "w",
        encoding="utf-8"
    ) as report_file:

        report_file.write(
            "\n\n".join(
                all_classification_reports
            )
        )

    # ======================================================
    # Save Best Model Metadata
    # ======================================================

    metadata = {

        "best_model_name":
        best_model_name,

        "selection_metric":
        "Balanced Accuracy",

        "selection_tie_breaker":
        "ROC AUC",

        "best_threshold":
        float(best_threshold),

        "random_state":
        RANDOM_STATE,

        "cross_validation_folds":
        CV_FOLDS,

        "threshold_range": {
            "start": THRESHOLD_START,
            "end": THRESHOLD_END,
            "step": THRESHOLD_STEP
        },

        "model_path":
        str(BEST_MODEL),

        "threshold_path":
        str(BEST_THRESHOLD_FILE),

        "model_report_path":
        str(MODEL_REPORT),

        "threshold_report_path":
        str(THRESHOLD_REPORT),

        "metrics": {
            key: make_json_compatible(value)
            for key, value
            in best_metrics.items()
        }
    }

    with open(
        MODEL_METADATA_FILE,
        "w",
        encoding="utf-8"
    ) as metadata_file:

        json.dump(
            metadata,
            metadata_file,
            indent=4
        )

    # ======================================================
    # Final Summary
    # ======================================================

    print("\n" + "=" * 70)
    print("MODEL COMPARISON")
    print("=" * 70)

    print(
        results_df.to_string(
            index=False
        )
    )

    print("\n" + "=" * 70)
    print("BEST MODEL")
    print("=" * 70)

    print(
        f"Best Model              : "
        f"{best_model_name}"
    )

    print(
        f"Best Balanced Accuracy  : "
        f"{best_balanced_accuracy:.4f}"
    )

    print(
        f"Best ROC AUC            : "
        f"{format_metric(best_metrics['ROC AUC'])}"
    )

    print(
        f"Optimised Threshold     : "
        f"{best_threshold:.2f}"
    )

    print("\nSaved Best Model:")
    print(BEST_MODEL)

    print("\nSaved Best Threshold:")
    print(BEST_THRESHOLD_FILE)

    print("\nSaved Model Comparison:")
    print(MODEL_REPORT)

    print("\nSaved Threshold Analysis:")
    print(THRESHOLD_REPORT)

    print("\nSaved Confusion Matrices:")
    print(CONFUSION_MATRIX_REPORT)

    print("\nSaved Classification Reports:")
    print(CLASSIFICATION_REPORT_FILE)

    print("\nSaved Model Metadata:")
    print(MODEL_METADATA_FILE)

    return results_df