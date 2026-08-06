import os
import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

from src.config import MODEL_DIR


def preprocess_data(train_df, val_df, test_df):
    """
    Preprocess training, validation, and testing datasets.

    The validation set exists so threshold selection never touches
    the test set: the preprocessor and models are fit on train,
    tuned on validation, and reported once on test.

    Steps:
    1. Remove empty & duplicate rows
    2. Validate required columns
    3. Split features & target
    4. Apply preprocessing pipeline
    5. Save fitted preprocessor
    """

    # ======================================================
    # Remove empty rows & duplicates
    # ======================================================
    train_df = train_df.dropna(how="all").drop_duplicates()
    val_df = val_df.dropna(how="all").drop_duplicates()
    test_df = test_df.dropna(how="all").drop_duplicates()

    # ======================================================
    # Required Columns
    # ======================================================
    required_columns = [
        "CustomerID",
        "Age",
        "Gender",
        "Tenure",
        "Usage Frequency",
        "Support Calls",
        "Payment Delay",
        "Subscription Type",
        "Contract Length",
        "Total Spend",
        "Last Interaction",
        "Churn"
    ]

    for name, df in (
        ("training", train_df),
        ("validation", val_df),
        ("testing", test_df),
    ):
        for col in required_columns:
            if col not in df.columns:
                raise ValueError(f"Missing column in {name} data: {col}")

    # ======================================================
    # Remove rows with missing target
    # ======================================================
    train_df = train_df.dropna(subset=["Churn"])
    val_df = val_df.dropna(subset=["Churn"])
    test_df = test_df.dropna(subset=["Churn"])

    # ======================================================
    # Remove CustomerID
    # ======================================================
    train_df = train_df.drop(columns=["CustomerID"])
    val_df = val_df.drop(columns=["CustomerID"])
    test_df = test_df.drop(columns=["CustomerID"])

    # ======================================================
    # Features & Target
    # ======================================================
    X_train = train_df.drop(columns=["Churn"])
    y_train = train_df["Churn"].astype(int)

    X_val = val_df.drop(columns=["Churn"])
    y_val = val_df["Churn"].astype(int)

    X_test = test_df.drop(columns=["Churn"])
    y_test = test_df["Churn"].astype(int)

    # ======================================================
    # Feature Lists
    # ======================================================
    numerical_features = [
        "Age",
        "Tenure",
        "Usage Frequency",
        "Support Calls",
        "Payment Delay",
        "Total Spend",
        "Last Interaction"
    ]

    categorical_features = [
        "Gender",
        "Subscription Type",
        "Contract Length"
    ]

    # ======================================================
    # Numerical Pipeline
    # ======================================================
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]
    )

    # ======================================================
    # Categorical Pipeline
    # ======================================================
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=True
                )
            )
        ]
    )

    # ======================================================
    # Column Transformer
    # ======================================================
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numerical",
                numeric_pipeline,
                numerical_features
            ),
            (
                "categorical",
                categorical_pipeline,
                categorical_features
            )
        ]
    )

    # ======================================================
    # Fit & Transform
    # ======================================================
    X_train = preprocessor.fit_transform(X_train)
    X_val = preprocessor.transform(X_val)
    X_test = preprocessor.transform(X_test)

    # ======================================================
    # Real Feature Names (for interpretable importance/
    # coefficient reports, instead of raw column indices)
    # ======================================================
    # ColumnTransformer prefixes names with "numerical__" /
    # "categorical__"; strip that for a cleaner report while
    # keeping the underlying names unambiguous.
    feature_names = [
        name.split("__", 1)[-1]
        for name in preprocessor.get_feature_names_out()
    ]

    # ======================================================
    # Save Preprocessor
    # ======================================================
    os.makedirs(MODEL_DIR, exist_ok=True)

    joblib.dump(
        preprocessor,
        os.path.join(MODEL_DIR, "preprocessor.pkl")
    )

    # ======================================================
    # Display Information
    # ======================================================
    print("\n" + "=" * 60)
    print("PREPROCESSING COMPLETED")
    print("=" * 60)

    print(f"Training Samples   : {len(y_train):,}")
    print(f"Validation Samples : {len(y_val):,}")
    print(f"Testing Samples    : {len(y_test):,}")

    print(f"Training Shape     : {X_train.shape}")
    print(f"Validation Shape   : {X_val.shape}")
    print(f"Testing Shape      : {X_test.shape}")

    print(f"Numeric Features : {len(numerical_features)}")
    print(f"Categorical Features : {len(categorical_features)}")

    print("\nPreprocessor saved successfully!")

    return (
        X_train, X_val, X_test,
        y_train, y_val, y_test,
        feature_names,
    )