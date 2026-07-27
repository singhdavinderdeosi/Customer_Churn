from pathlib import Path
from typing import Any, Optional

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from src.config import MODEL_DIR, REPORT_DIR


EXPLAINABILITY_DIR = Path(REPORT_DIR) / "explainability"
EXPLAINABILITY_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================================
# MODEL AND PREPROCESSOR LOADING
# ==========================================================

def load_model_and_preprocessor():
    """
    Load the trained best model and fitted preprocessor.

    Returns
    -------
    tuple
        (model, preprocessor)
    """

    model_candidates = [
        Path(MODEL_DIR) / "best_model.pkl",
        Path(MODEL_DIR) / "best_model.joblib",
    ]

    preprocessor_candidates = [
        Path(MODEL_DIR) / "preprocessor.pkl",
        Path(MODEL_DIR) / "preprocessor.joblib",
    ]

    model_path = next(
        (path for path in model_candidates if path.exists()),
        None,
    )

    preprocessor_path = next(
        (path for path in preprocessor_candidates if path.exists()),
        None,
    )

    if model_path is None:
        raise FileNotFoundError(
            "The trained best model was not found in the models folder."
        )

    if preprocessor_path is None:
        raise FileNotFoundError(
            "The fitted preprocessor was not found in the models folder."
        )

    model = joblib.load(model_path)
    preprocessor = joblib.load(preprocessor_path)

    return model, preprocessor


# ==========================================================
# FEATURE PREPARATION
# ==========================================================

def clean_feature_names(feature_names: list[str]) -> list[str]:
    """
    Remove transformer prefixes and improve display names.

    Examples
    --------
    numeric__Age -> Age
    categorical__Contract_Length_Monthly
        -> Contract Length Monthly
    """

    cleaned_names = []

    for feature_name in feature_names:
        cleaned_name = str(feature_name)

        if "__" in cleaned_name:
            cleaned_name = cleaned_name.split("__", 1)[1]

        cleaned_name = (
            cleaned_name
            .replace("_", " ")
            .strip()
        )

        cleaned_names.append(cleaned_name)

    return cleaned_names


def prepare_feature_data(
    dataframe: pd.DataFrame,
    preprocessor: Any,
) -> tuple[np.ndarray, list[str]]:
    """
    Apply the fitted preprocessor and return transformed data
    with readable feature names.
    """

    if dataframe is None or dataframe.empty:
        raise ValueError("Feature data cannot be empty.")

    feature_data = dataframe.copy()

    removable_columns = [
        column
        for column in [
            "CustomerID",
            "Customer ID",
            "customer_id",
            "customerid",
            "Churn",
        ]
        if column in feature_data.columns
    ]

    if removable_columns:
        feature_data = feature_data.drop(
            columns=removable_columns,
            errors="ignore",
        )

    transformed_data = preprocessor.transform(feature_data)

    if hasattr(transformed_data, "toarray"):
        transformed_data = transformed_data.toarray()

    transformed_data = np.asarray(
        transformed_data,
        dtype=float,
    )

    if transformed_data.ndim != 2:
        raise ValueError(
            "The fitted preprocessor returned an unsupported "
            f"feature shape: {transformed_data.shape}"
        )

    try:
        feature_names = list(
            preprocessor.get_feature_names_out()
        )
    except Exception:
        feature_names = [
            f"Feature {index + 1}"
            for index in range(transformed_data.shape[1])
        ]

    feature_names = clean_feature_names(feature_names)

    if transformed_data.shape[1] != len(feature_names):
        feature_names = [
            f"Feature {index + 1}"
            for index in range(transformed_data.shape[1])
        ]

    return transformed_data, feature_names


# ==========================================================
# SHAP OUTPUT NORMALISATION
# ==========================================================

def get_positive_class_shap_values(
    shap_values: Any,
) -> np.ndarray:
    """
    Return SHAP values for the positive churn class.

    Supported formats:
    - list of class arrays
    - 1D arrays
    - 2D arrays
    - 3D arrays shaped rows x features x classes
    - shap.Explanation objects
    """

    if isinstance(shap_values, shap.Explanation):
        shap_array = np.asarray(shap_values.values)

    elif isinstance(shap_values, list):
        if not shap_values:
            raise ValueError("SHAP returned an empty value list.")

        selected_values = (
            shap_values[1]
            if len(shap_values) > 1
            else shap_values[0]
        )

        return np.asarray(
            selected_values,
            dtype=float,
        )

    else:
        shap_array = np.asarray(shap_values)

    if shap_array.ndim == 3:
        return np.asarray(
            shap_array[:, :, -1],
            dtype=float,
        )

    if shap_array.ndim == 2:
        return np.asarray(
            shap_array,
            dtype=float,
        )

    if shap_array.ndim == 1:
        return np.asarray(
            shap_array.reshape(1, -1),
            dtype=float,
        )

    raise ValueError(
        f"Unsupported SHAP value shape: {shap_array.shape}"
    )


def get_positive_class_base_value(
    explainer: Any,
    row_count: int,
    raw_explanation: Optional[Any] = None,
) -> np.ndarray:
    """
    Return one base value per explained row.
    """

    if isinstance(raw_explanation, shap.Explanation):
        raw_base_values = np.asarray(
            raw_explanation.base_values
        )

        if raw_base_values.ndim == 0:
            return np.repeat(
                float(raw_base_values),
                row_count,
            )

        if raw_base_values.ndim == 1:
            if len(raw_base_values) == row_count:
                return raw_base_values.astype(float)

            return np.repeat(
                float(raw_base_values.reshape(-1)[-1]),
                row_count,
            )

        if raw_base_values.ndim >= 2:
            selected_values = np.asarray(
                raw_base_values[..., -1]
            ).reshape(-1)

            if selected_values.size == 1:
                return np.repeat(
                    float(selected_values[0]),
                    row_count,
                )

            return selected_values[:row_count].astype(float)

    expected_value = getattr(
        explainer,
        "expected_value",
        0.0,
    )

    expected_array = np.asarray(expected_value)

    if expected_array.ndim == 0:
        return np.repeat(
            float(expected_array),
            row_count,
        )

    return np.repeat(
        float(expected_array.reshape(-1)[-1]),
        row_count,
    )


# ==========================================================
# EXPLAINER SELECTION
# ==========================================================

def get_explainer_name(model: Any) -> str:
    """
    Return the user-facing SHAP explainer name.
    """

    if isinstance(model, LogisticRegression) or hasattr(model, "coef_"):
        return "LinearExplainer"

    if isinstance(
        model,
        (
            DecisionTreeClassifier,
            RandomForestClassifier,
        ),
    ):
        return "TreeExplainer"

    return "PermutationExplainer"


def create_model_explainer(
    model: Any,
    transformed_data: np.ndarray,
):
    """
    Select a SHAP explainer compatible with the estimator.
    """

    if transformed_data is None or transformed_data.size == 0:
        raise ValueError(
            "Transformed feature data cannot be empty."
        )

    background_size = min(
        200,
        len(transformed_data),
    )

    background_data = shap.sample(
        transformed_data,
        background_size,
        random_state=42,
    )

    if isinstance(model, LogisticRegression) or hasattr(model, "coef_"):
        return shap.LinearExplainer(
            model,
            background_data,
        )

    if isinstance(
        model,
        (
            DecisionTreeClassifier,
            RandomForestClassifier,
        ),
    ):
        return shap.TreeExplainer(model)

    if hasattr(model, "predict_proba"):
        return shap.Explainer(
            model.predict_proba,
            background_data,
            algorithm="permutation",
        )

    if hasattr(model, "predict"):
        return shap.Explainer(
            model.predict,
            background_data,
            algorithm="permutation",
        )

    raise TypeError(
        "The loaded model does not provide predict or predict_proba."
    )


def calculate_shap_values(
    model: Any,
    transformed_data: np.ndarray,
):
    """
    Calculate SHAP values using a model-compatible explainer.
    """

    if transformed_data is None or transformed_data.size == 0:
        raise ValueError(
            "Transformed feature data cannot be empty."
        )

    explainer = create_model_explainer(
        model,
        transformed_data,
    )

    raw_explanation = None

    try:
        raw_explanation = explainer(
            transformed_data
        )

        positive_shap_values = (
            get_positive_class_shap_values(
                raw_explanation
            )
        )

    except Exception:
        if not hasattr(explainer, "shap_values"):
            raise

        raw_shap_values = explainer.shap_values(
            transformed_data
        )

        positive_shap_values = (
            get_positive_class_shap_values(
                raw_shap_values
            )
        )

    expected_rows = transformed_data.shape[0]
    expected_features = transformed_data.shape[1]

    if positive_shap_values.shape[0] != expected_rows:
        raise ValueError(
            "SHAP returned an unexpected number of rows: "
            f"{positive_shap_values.shape[0]} instead of "
            f"{expected_rows}."
        )

    if positive_shap_values.shape[1] != expected_features:
        raise ValueError(
            "SHAP returned an unexpected number of features: "
            f"{positive_shap_values.shape[1]} instead of "
            f"{expected_features}."
        )

    base_values = get_positive_class_base_value(
        explainer=explainer,
        row_count=expected_rows,
        raw_explanation=raw_explanation,
    )

    return explainer, positive_shap_values, base_values


# ==========================================================
# SHAP EXPLANATION OBJECT
# ==========================================================

def build_explanation(
    transformed_data: np.ndarray,
    feature_names: list[str],
    shap_values: np.ndarray,
    base_values: np.ndarray,
) -> shap.Explanation:
    """
    Build a standard SHAP Explanation object.
    """

    return shap.Explanation(
        values=shap_values,
        base_values=base_values,
        data=transformed_data,
        feature_names=feature_names,
    )


# ==========================================================
# CHART GENERATION
# ==========================================================

def save_global_feature_importance(
    explanation: shap.Explanation,
    filename: str = "01_shap_global_importance.png",
    max_display: int = 15,
) -> Path:
    """
    Save a global SHAP feature-importance bar chart.
    """

    output_path = EXPLAINABILITY_DIR / filename

    plt.close("all")

    shap.plots.bar(
        explanation,
        max_display=max_display,
        show=False,
    )

    plt.tight_layout()
    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )
    plt.close("all")

    return output_path


def save_beeswarm_plot(
    explanation: shap.Explanation,
    filename: str = "02_shap_beeswarm.png",
    max_display: int = 15,
) -> Path:
    """
    Save a global SHAP beeswarm chart.
    """

    output_path = EXPLAINABILITY_DIR / filename

    plt.close("all")

    shap.plots.beeswarm(
        explanation,
        max_display=max_display,
        show=False,
    )

    plt.tight_layout()
    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )
    plt.close("all")

    return output_path


def save_waterfall_plot(
    explanation: shap.Explanation,
    row_index: int = 0,
    filename: Optional[str] = None,
    max_display: int = 12,
) -> Path:
    """
    Save a waterfall explanation for one customer.
    """

    if row_index < 0 or row_index >= len(explanation):
        raise IndexError(
            f"Customer row index {row_index} is outside the valid range."
        )

    if filename is None:
        filename = (
            f"customer_{row_index + 1}_shap_waterfall.png"
        )

    output_path = EXPLAINABILITY_DIR / filename

    plt.close("all")

    shap.plots.waterfall(
        explanation[row_index],
        max_display=max_display,
        show=False,
    )

    plt.tight_layout()
    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )
    plt.close("all")

    return output_path


# ==========================================================
# REPORT TABLES AND BUSINESS INSIGHTS
# ==========================================================

def create_feature_importance_table(
    explanation: shap.Explanation,
) -> pd.DataFrame:
    """
    Create a ranked table based on mean absolute SHAP values.
    """

    importance_values = np.abs(
        explanation.values
    ).mean(axis=0)

    importance_df = pd.DataFrame(
        {
            "Feature": explanation.feature_names,
            "Mean Absolute SHAP Value": importance_values,
        }
    )

    importance_df = importance_df.sort_values(
        "Mean Absolute SHAP Value",
        ascending=False,
    ).reset_index(drop=True)

    importance_df["Rank"] = (
        importance_df.index + 1
    )

    total_importance = importance_df[
        "Mean Absolute SHAP Value"
    ].sum()

    if total_importance > 0:
        importance_df["Importance (%)"] = (
            importance_df["Mean Absolute SHAP Value"]
            / total_importance
            * 100
        )
    else:
        importance_df["Importance (%)"] = 0.0

    return importance_df[
        [
            "Rank",
            "Feature",
            "Mean Absolute SHAP Value",
            "Importance (%)",
        ]
    ]


def create_global_insights(
    importance_table: pd.DataFrame,
    maximum_insights: int = 5,
) -> list[str]:
    """
    Create short business-readable global insights.
    """

    if importance_table is None or importance_table.empty:
        return []

    insights = []

    top_features = importance_table.head(
        maximum_insights
    )

    for position, (_, row) in enumerate(
        top_features.iterrows(),
        start=1,
    ):
        feature = str(row["Feature"])
        importance = float(row["Importance (%)"])

        if position == 1:
            insights.append(
                f"{feature} is the strongest global churn driver "
                f"and represents approximately {importance:.1f}% "
                "of total model influence."
            )
        else:
            insights.append(
                f"{feature} is ranked #{position} with approximately "
                f"{importance:.1f}% of total influence."
            )

    return insights


def create_customer_summary(
    contribution_table: pd.DataFrame,
    maximum_factors: int = 3,
) -> dict:
    """
    Create customer-level positive and protective factor summaries.
    """

    if contribution_table is None or contribution_table.empty:
        return {
            "risk_drivers": [],
            "protective_factors": [],
        }

    risk_drivers = (
        contribution_table[
            contribution_table["SHAP Contribution"] > 0
        ]
        .head(maximum_factors)
        .to_dict("records")
    )

    protective_factors = (
        contribution_table[
            contribution_table["SHAP Contribution"] < 0
        ]
        .head(maximum_factors)
        .to_dict("records")
    )

    return {
        "risk_drivers": risk_drivers,
        "protective_factors": protective_factors,
    }


def get_model_probability(
    model: Any,
    transformed_data: np.ndarray,
) -> Optional[float]:
    """
    Return positive-class probability for one transformed row.
    """

    if len(transformed_data) != 1:
        return None

    if not hasattr(model, "predict_proba"):
        return None

    probabilities = np.asarray(
        model.predict_proba(transformed_data)
    )

    if probabilities.ndim != 2:
        return None

    if probabilities.shape[1] == 1:
        return float(probabilities[0, 0])

    return float(probabilities[0, -1])


# ==========================================================
# GLOBAL DATASET EXPLANATION
# ==========================================================

def explain_dataset(
    dataframe: pd.DataFrame,
    sample_size: int = 1000,
    random_state: int = 42,
):
    """
    Generate global SHAP explanations for a dataset.
    """

    if dataframe is None or dataframe.empty:
        raise ValueError(
            "The dataset used for SHAP explanation cannot be empty."
        )

    if sample_size < 1:
        raise ValueError(
            "sample_size must be at least 1."
        )

    model, preprocessor = load_model_and_preprocessor()

    working_data = dataframe.copy()

    if len(working_data) > sample_size:
        working_data = working_data.sample(
            n=sample_size,
            random_state=random_state,
        )

    transformed_data, feature_names = prepare_feature_data(
        working_data,
        preprocessor,
    )

    _, shap_values, base_values = calculate_shap_values(
        model,
        transformed_data,
    )

    explanation = build_explanation(
        transformed_data=transformed_data,
        feature_names=feature_names,
        shap_values=shap_values,
        base_values=base_values,
    )

    importance_table = create_feature_importance_table(
        explanation
    )

    global_chart = save_global_feature_importance(
        explanation
    )

    beeswarm_chart = save_beeswarm_plot(
        explanation
    )

    global_insights = create_global_insights(
        importance_table
    )

    importance_report_path = (
        EXPLAINABILITY_DIR
        / "shap_feature_importance.csv"
    )

    importance_table.to_csv(
        importance_report_path,
        index=False,
        encoding="utf-8",
    )

    return {
        "explanation": explanation,
        "importance_table": importance_table,
        "global_chart": global_chart,
        "beeswarm_chart": beeswarm_chart,
        "importance_report": importance_report_path,
        "global_insights": global_insights,
        "sampled_rows": len(working_data),
        "feature_count": len(feature_names),
        "model_type": type(model).__name__,
        "explainer_type": get_explainer_name(model),
    }


# ==========================================================
# SINGLE CUSTOMER EXPLANATION
# ==========================================================

def explain_single_customer(
    customer_data: pd.DataFrame,
):
    """
    Explain the model output for one customer.
    """

    if customer_data is None or customer_data.empty:
        raise ValueError("Customer data cannot be empty.")

    if len(customer_data) != 1:
        raise ValueError(
            "Single-customer explanation requires exactly one row."
        )

    model, preprocessor = load_model_and_preprocessor()

    transformed_data, feature_names = prepare_feature_data(
        customer_data,
        preprocessor,
    )

    _, shap_values, base_values = calculate_shap_values(
        model,
        transformed_data,
    )

    explanation = build_explanation(
        transformed_data=transformed_data,
        feature_names=feature_names,
        shap_values=shap_values,
        base_values=base_values,
    )

    waterfall_path = save_waterfall_plot(
        explanation,
        row_index=0,
    )

    contribution_table = pd.DataFrame(
        {
            "Feature": feature_names,
            "Feature Value": transformed_data[0],
            "SHAP Contribution": shap_values[0],
        }
    )

    contribution_table["Absolute Contribution"] = (
        contribution_table["SHAP Contribution"].abs()
    )

    contribution_table["Effect"] = np.select(
        [
            contribution_table["SHAP Contribution"] > 0,
            contribution_table["SHAP Contribution"] < 0,
        ],
        [
            "Increases churn risk",
            "Decreases churn risk",
        ],
        default="Neutral contribution",
    )

    contribution_table = contribution_table.sort_values(
        "Absolute Contribution",
        ascending=False,
    ).reset_index(drop=True)

    customer_summary = create_customer_summary(
        contribution_table
    )

    churn_probability = get_model_probability(
        model,
        transformed_data,
    )

    contribution_report_path = (
        EXPLAINABILITY_DIR
        / "customer_shap_contributions.csv"
    )

    contribution_table.to_csv(
        contribution_report_path,
        index=False,
        encoding="utf-8",
    )

    return {
        "explanation": explanation,
        "waterfall_chart": waterfall_path,
        "contribution_table": contribution_table,
        "contribution_report": contribution_report_path,
        "risk_drivers": customer_summary["risk_drivers"],
        "protective_factors": customer_summary["protective_factors"],
        "churn_probability": churn_probability,
        "model_type": type(model).__name__,
        "explainer_type": get_explainer_name(model),
        "feature_count": len(feature_names),
    }