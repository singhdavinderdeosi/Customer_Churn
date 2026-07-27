import os
from datetime import datetime

import joblib
import numpy as np
import pandas as pd

from src.config import (
    BEST_MODEL,
    PREPROCESSOR
)


# ==========================================================
# PHASE 1 CONFIGURATION
# ==========================================================

DEFAULT_THRESHOLD = 0.50

BEST_THRESHOLD_FILE = os.path.join(
    os.path.dirname(BEST_MODEL),
    "best_threshold.joblib"
)


# ==========================================================
# LOAD MODEL, PREPROCESSOR AND THRESHOLD
# ==========================================================

try:

    model = joblib.load(
        BEST_MODEL
    )

    preprocessor = joblib.load(
        PREPROCESSOR
    )

except Exception as error:

    raise RuntimeError(
        f"""
Model loading failed.

Check:
- The training pipeline completed successfully
- The model file exists
- The preprocessor file exists
- The paths in src/config.py are correct

Model path:
{BEST_MODEL}

Preprocessor path:
{PREPROCESSOR}

Original error:
{error}
"""
    ) from error


# ==========================================================
# LOAD OPTIMIZED THRESHOLD
# ==========================================================

def load_prediction_threshold():
    """
    Load the optimized classification threshold saved during
    model training.

    If the threshold file does not exist or contains an invalid
    value, the default threshold of 0.50 is used.
    """

    if not os.path.exists(
        BEST_THRESHOLD_FILE
    ):

        print(
            "\nWarning: Optimized threshold file was not found."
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
            "\nWarning: Optimized threshold could not be loaded."
        )

        print(
            f"Reason: {error}"
        )

        print(
            f"Using default threshold: {DEFAULT_THRESHOLD:.2f}"
        )

        return DEFAULT_THRESHOLD


PREDICTION_THRESHOLD = load_prediction_threshold()


# ==========================================================
# REQUIRED FEATURES
# ==========================================================

REQUIRED_COLUMNS = [

    "Age",
    "Gender",
    "Tenure",
    "Usage Frequency",
    "Support Calls",
    "Payment Delay",
    "Subscription Type",
    "Contract Length",
    "Total Spend",
    "Last Interaction"

]


NUMERIC_COLUMNS = [

    "Age",
    "Tenure",
    "Usage Frequency",
    "Support Calls",
    "Payment Delay",
    "Total Spend",
    "Last Interaction"

]


CATEGORICAL_COLUMNS = [

    "Gender",
    "Subscription Type",
    "Contract Length"

]


# ==========================================================
# INPUT CONVERSION
# ==========================================================

def convert_input_to_dataframe(new_data):
    """
    Convert supported input types into a pandas DataFrame.

    Supported:
    - Single customer dictionary
    - Multiple customer DataFrame
    """

    if isinstance(
        new_data,
        dict
    ):

        return pd.DataFrame(
            [new_data]
        )

    if isinstance(
        new_data,
        pd.DataFrame
    ):

        return new_data.copy()

    raise TypeError(
        "Input must be a dictionary or pandas DataFrame."
    )


# ==========================================================
# REMOVE UNWANTED COLUMNS
# ==========================================================

def remove_unwanted_columns(data):
    """
    Remove identifier and target columns that should not be sent
    to the preprocessor.
    """

    drop_columns = [

        "CustomerID",
        "Customer_ID",
        "Customer Id",
        "customer_id",
        "Churn",
        "Prediction",
        "Prediction Date",
        "Churn Probability (%)",
        "Retention Probability (%)",
        "Risk Level",
        "Confidence Level",
        "Recommendation",
        "Threshold Used"

    ]

    return data.drop(
        columns=drop_columns,
        errors="ignore"
    )


# ==========================================================
# VALIDATE REQUIRED FEATURES
# ==========================================================

def validate_required_columns(data):
    """
    Check that all features required by the trained preprocessor
    are present.
    """

    missing_columns = [

        column
        for column in REQUIRED_COLUMNS
        if column not in data.columns

    ]

    if missing_columns:

        raise ValueError(
            f"""
Missing required columns:

{missing_columns}

Required columns:

{REQUIRED_COLUMNS}
"""
        )


# ==========================================================
# VALIDATE EMPTY VALUES
# ==========================================================

def validate_missing_values(data):
    """
    Detect fully missing columns or rows.

    The saved preprocessor may handle some missing values, but
    completely empty customer records should be rejected.
    """

    empty_rows = data[
        REQUIRED_COLUMNS
    ].isna().all(axis=1)

    if empty_rows.any():

        row_numbers = (
            np.where(
                empty_rows.to_numpy()
            )[0]
            + 1
        ).tolist()

        raise ValueError(
            f"""
One or more customer rows contain no usable feature values.

Invalid row numbers:
{row_numbers}
"""
        )


# ==========================================================
# PREPARE DATA TYPES
# ==========================================================

def prepare_data_types(data):
    """
    Convert numeric columns to numeric values and clean
    categorical text values.
    """

    prepared_data = data.copy()

    for column in NUMERIC_COLUMNS:

        prepared_data[column] = pd.to_numeric(
            prepared_data[column],
            errors="coerce"
        )

    for column in CATEGORICAL_COLUMNS:

        prepared_data[column] = (
            prepared_data[column]
            .astype("string")
            .str.strip()
        )

        prepared_data[column] = (
            prepared_data[column]
            .replace(
                {
                    "": pd.NA,
                    "nan": pd.NA,
                    "None": pd.NA,
                    "<NA>": pd.NA
                }
            )
        )

    return prepared_data


# ==========================================================
# BASIC VALUE VALIDATION
# ==========================================================

def validate_feature_values(data):
    """
    Perform basic logical validation before preprocessing.
    """

    validation_errors = []

    non_negative_columns = [

        "Age",
        "Tenure",
        "Usage Frequency",
        "Support Calls",
        "Payment Delay",
        "Total Spend",
        "Last Interaction"

    ]

    for column in non_negative_columns:

        invalid_mask = (
            data[column].notna()
            & (
                data[column] < 0
            )
        )

        if invalid_mask.any():

            invalid_rows = (
                np.where(
                    invalid_mask.to_numpy()
                )[0]
                + 1
            ).tolist()

            validation_errors.append(
                f"{column} contains negative values "
                f"in rows {invalid_rows}."
            )

    age_invalid = (
        data["Age"].notna()
        & (
            data["Age"] > 120
        )
    )

    if age_invalid.any():

        invalid_rows = (
            np.where(
                age_invalid.to_numpy()
            )[0]
            + 1
        ).tolist()

        validation_errors.append(
            "Age contains values greater than 120 "
            f"in rows {invalid_rows}."
        )

    if validation_errors:

        raise ValueError(
            "\n".join(
                validation_errors
            )
        )


# ==========================================================
# GET PREDICTION PROBABILITIES
# ==========================================================

def get_prediction_probabilities(
    trained_model,
    transformed_data
):
    """
    Return positive-class probabilities.

    predict_proba is preferred. If unavailable,
    decision_function is converted using the sigmoid function.

    Returns None when neither method is available.
    """

    if hasattr(
        trained_model,
        "predict_proba"
    ):

        probabilities = trained_model.predict_proba(
            transformed_data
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
        trained_model,
        "decision_function"
    ):

        decision_scores = trained_model.decision_function(
            transformed_data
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

        return 1 / (
            1 + np.exp(
                -decision_scores
            )
        )

    return None


# ==========================================================
# CONFIDENCE CLASSIFICATION
# ==========================================================

def get_confidence_level(
    churn_probability,
    threshold
):
    """
    Estimate prediction confidence based on the distance between
    churn probability and the classification threshold.

    Both values must be expressed as decimals between 0 and 1.
    """

    distance = abs(
        churn_probability
        - threshold
    )

    if distance >= 0.30:

        return "Very High"

    if distance >= 0.20:

        return "High"

    if distance >= 0.10:

        return "Medium"

    return "Low"


# ==========================================================
# MAIN PREDICTION FUNCTION
# ==========================================================

def predict_new_customer(
    new_data,
    threshold=None
):
    """
    Predict customer churn.

    Supports:
    - Single customer dictionary
    - Multiple customer DataFrame

    Parameters
    ----------
    new_data:
        Customer dictionary or pandas DataFrame.

    threshold:
        Optional custom classification threshold between 0 and 1.
        When omitted, the optimized threshold saved during training
        is used.

    Returns
    -------
    pandas.DataFrame
        Original customer features plus predictions, probabilities,
        risk classification and business recommendations.
    """

    # ------------------------------------------------------
    # Resolve Threshold
    # ------------------------------------------------------

    if threshold is None:

        selected_threshold = (
            PREDICTION_THRESHOLD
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

    # ------------------------------------------------------
    # Convert Input
    # ------------------------------------------------------

    prepared_data = convert_input_to_dataframe(
        new_data
    )

    # ------------------------------------------------------
    # Remove Unwanted Columns
    # ------------------------------------------------------

    prepared_data = remove_unwanted_columns(
        prepared_data
    )

    # ------------------------------------------------------
    # Validate Features
    # ------------------------------------------------------

    validate_required_columns(
        prepared_data
    )

    # Keep only required features in the trained order.

    prepared_data = prepared_data[
        REQUIRED_COLUMNS
    ].copy()

    # ------------------------------------------------------
    # Prepare and Validate Data
    # ------------------------------------------------------

    prepared_data = prepare_data_types(
        prepared_data
    )

    validate_missing_values(
        prepared_data
    )

    validate_feature_values(
        prepared_data
    )

    # ------------------------------------------------------
    # Preprocessing
    # ------------------------------------------------------

    try:

        transformed_data = preprocessor.transform(
            prepared_data
        )

    except Exception as error:

        raise RuntimeError(
            f"""
Customer preprocessing failed.

Check:
- Categorical values match the training data
- Numeric columns contain valid values
- The saved preprocessor is compatible with the model

Original error:
{error}
"""
        ) from error

    # ------------------------------------------------------
    # Probability Prediction
    # ------------------------------------------------------

    probabilities = get_prediction_probabilities(
        model,
        transformed_data
    )

    # ------------------------------------------------------
    # Final Classification
    # ------------------------------------------------------

    if probabilities is not None:

        probabilities = np.asarray(
            probabilities,
            dtype=float
        )

        probabilities = np.clip(
            probabilities,
            0.0,
            1.0
        )

        predictions = (
            probabilities
            >= selected_threshold
        ).astype(int)

    else:

        predictions = model.predict(
            transformed_data
        )

        probabilities = None

    # ------------------------------------------------------
    # Build Result DataFrame
    # ------------------------------------------------------

    results = prepared_data.copy()

    results["Prediction Code"] = predictions

    results["Prediction"] = results[
        "Prediction Code"
    ].map(
        {
            0: "No Churn",
            1: "Churn"
        }
    )

    results = results.drop(
        columns=[
            "Prediction Code"
        ]
    )

    # ------------------------------------------------------
    # Add Probability-Based Information
    # ------------------------------------------------------

    if probabilities is not None:

        churn_probability_percentage = (
            probabilities
            * 100
        )

        retention_probability_percentage = (
            100
            - churn_probability_percentage
        )

        results[
            "Churn Probability (%)"
        ] = np.round(
            churn_probability_percentage,
            2
        )

        results[
            "Retention Probability (%)"
        ] = np.round(
            retention_probability_percentage,
            2
        )

        results[
            "Risk Level"
        ] = results[
            "Churn Probability (%)"
        ].apply(
            get_risk_level
        )

        results[
            "Confidence Level"
        ] = [
            get_confidence_level(
                churn_probability=float(
                    probability
                ),
                threshold=selected_threshold
            )
            for probability in probabilities
        ]

        results[
            "Recommendation"
        ] = results[
            "Risk Level"
        ].apply(
            get_recommendation
        )

        results[
            "Threshold Used"
        ] = round(
            selected_threshold,
            4
        )

    else:

        results[
            "Risk Level"
        ] = results[
            "Prediction"
        ].map(
            {
                "Churn": "High",
                "No Churn": "Low"
            }
        )

        results[
            "Confidence Level"
        ] = "Unavailable"

        results[
            "Recommendation"
        ] = results[
            "Risk Level"
        ].apply(
            get_recommendation
        )

        results[
            "Threshold Used"
        ] = "Model Default"

    # ------------------------------------------------------
    # Prediction Timestamp
    # ------------------------------------------------------

    results[
        "Prediction Date"
    ] = datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    return results


# ==========================================================
# RISK CLASSIFICATION
# ==========================================================

def get_risk_level(
    probability
):
    """
    Convert churn probability percentage into a business risk
    category.
    """

    if pd.isna(
        probability
    ):

        return "Unknown"

    if probability >= 80:

        return "Very High"

    if probability >= 60:

        return "High"

    if probability >= 40:

        return "Medium"

    if probability >= 20:

        return "Low"

    return "Very Low"


# ==========================================================
# BUSINESS RECOMMENDATION
# ==========================================================

def get_recommendation(
    risk
):
    """
    Return a retention recommendation for a risk category.
    """

    recommendations = {

        "Very High":
        "Immediate retention call and special offer",

        "High":
        "Provide a targeted discount and priority support",

        "Medium":
        "Monitor customer activity and send an engagement offer",

        "Low":
        "Maintain regular engagement and service quality",

        "Very Low":
        "No immediate action required",

        "Unknown":
        "Review customer data before taking action"

    }

    return recommendations.get(
        risk,
        "Monitor customer activity"
    )


# ==========================================================
# MODEL INFORMATION
# ==========================================================

def get_prediction_configuration():
    """
    Return information about the loaded production model and
    classification threshold.

    This helper can be displayed in the Streamlit application.
    """

    return {

        "Model Class":
        model.__class__.__name__,

        "Model Path":
        BEST_MODEL,

        "Preprocessor Path":
        PREPROCESSOR,

        "Threshold File":
        BEST_THRESHOLD_FILE,

        "Prediction Threshold":
        PREDICTION_THRESHOLD,

        "Threshold Source":
        (
            "Optimized training threshold"
            if os.path.exists(
                BEST_THRESHOLD_FILE
            )
            else "Default threshold"
        )

    }


# ==========================================================
# TESTING
# ==========================================================

if __name__ == "__main__":

    customer = {

        "Age": 40,

        "Gender": "Male",

        "Tenure": 24,

        "Usage Frequency": 18,

        "Support Calls": 2,

        "Payment Delay": 5,

        "Subscription Type": "Premium",

        "Contract Length": "Annual",

        "Total Spend": 720,

        "Last Interaction": 10

    }

    print(
        "\nMODEL CONFIGURATION"
    )

    print(
        "=" * 70
    )

    configuration = get_prediction_configuration()

    for key, value in configuration.items():

        print(
            f"{key}: {value}"
        )

    result = predict_new_customer(
        customer
    )

    print(
        "\nCUSTOMER CHURN RESULT"
    )

    print(
        "=" * 70
    )

    print(
        result.to_string(
            index=False
        )
    )

    print(
        "\nPrediction completed successfully."
    )