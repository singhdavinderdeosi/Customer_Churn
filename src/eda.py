import os
import re

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from src.config import REPORT_DIR


def safe_filename(value: str) -> str:
    """
    Convert a column name into a safe filename.

    Example:
        "Subscription Type" -> "subscription_type"
    """
    filename = re.sub(
        r"[^a-zA-Z0-9_-]+",
        "_",
        str(value).strip(),
    )
    return filename.strip("_").lower()


def save_current_figure(filename: str) -> None:
    """
    Save the active Matplotlib figure and close it.
    """
    output_path = os.path.join(REPORT_DIR, filename)

    plt.tight_layout()
    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()


def perform_eda(df):
    """
    Perform Exploratory Data Analysis and save all plots
    inside the configured reports directory.

    Parameters
    ----------
    df : pandas.DataFrame
        Customer churn dataset.
    """

    if df is None or df.empty:
        raise ValueError(
            "EDA cannot be performed on an empty dataset."
        )

    if "Churn" not in df.columns:
        raise ValueError(
            "The dataset must contain a 'Churn' column."
        )

    os.makedirs(REPORT_DIR, exist_ok=True)

    sns.set_theme(
        style="whitegrid",
        context="notebook",
    )

    print("=" * 70)
    print("DATASET INFORMATION")
    print("=" * 70)

    print("\nShape")
    print(df.shape)

    print("\nColumns")
    print(df.columns.tolist())

    print("\nData Types")
    print(df.dtypes)

    print("\nMissing Values")
    print(df.isnull().sum())

    print("\nDuplicate Rows")
    print(df.duplicated().sum())

    print("\nStatistical Summary")

    try:
        print(df.describe(include="all"))
    except Exception as error:
        print(
            "Unable to generate the complete statistical "
            f"summary: {error}"
        )

        numeric_summary = df.describe()

        if not numeric_summary.empty:
            print(numeric_summary)

    # ==========================================================
    # Column Groups
    # ==========================================================
    numeric_cols = (
        df.select_dtypes(
            include=["number"],
        )
        .columns
        .tolist()
    )

    categorical_cols = (
        df.select_dtypes(
            include=["object", "string", "category"],
        )
        .columns
        .tolist()
    )

    # Remove identifier columns from numerical analysis.
    ignored_numeric_columns = {
        "CustomerID",
        "Customer ID",
        "customer_id",
        "customerid",
    }

    numeric_features = [
        column
        for column in numeric_cols
        if column not in ignored_numeric_columns
    ]

    # Avoid plotting target as a normal categorical input.
    categorical_features = [
        column
        for column in categorical_cols
        if column != "Churn"
    ]

    # ==========================================================
    # Churn Distribution
    # ==========================================================
    churn_data = df.dropna(subset=["Churn"]).copy()

    if not churn_data.empty:
        plt.figure(figsize=(7, 5))

        churn_order = (
            churn_data["Churn"]
            .value_counts()
            .index
            .tolist()
        )

        axis = sns.countplot(
            data=churn_data,
            x="Churn",
            hue="Churn",
            order=churn_order,
            palette="Set2",
            legend=False,
        )

        axis.set_title(
            "Customer Churn Distribution",
            fontsize=14,
            fontweight="bold",
        )
        axis.set_xlabel("Churn")
        axis.set_ylabel("Customer Count")

        for container in axis.containers:
            axis.bar_label(
                container,
                padding=3,
                fmt="%d",
            )

        save_current_figure(
            "01_churn_distribution.png"
        )

    # ==========================================================
    # Churn Percentage
    # ==========================================================
    churn_counts = df["Churn"].value_counts(
        dropna=True
    )

    if not churn_counts.empty:
        plt.figure(figsize=(7, 7))

        churn_counts.plot(
            kind="pie",
            autopct="%1.1f%%",
            startangle=90,
            counterclock=False,
        )

        plt.ylabel("")
        plt.title(
            "Customer Churn Percentage",
            fontsize=14,
            fontweight="bold",
        )

        save_current_figure(
            "02_churn_percentage.png"
        )

    # ==========================================================
    # Correlation Heatmap
    # ==========================================================
    if numeric_features:
        numeric_df = df[
            numeric_features
        ].copy()

        correlation_matrix = numeric_df.corr(
            numeric_only=True
        )

        if not correlation_matrix.empty:
            feature_count = len(
                correlation_matrix.columns
            )

            plt.figure(
                figsize=(
                    max(10, feature_count * 1.1),
                    max(7, feature_count * 0.8),
                )
            )

            sns.heatmap(
                correlation_matrix,
                annot=True,
                cmap="coolwarm",
                center=0,
                fmt=".2f",
                linewidths=0.5,
                square=False,
                cbar_kws={
                    "shrink": 0.85,
                },
            )

            plt.title(
                "Correlation Heatmap",
                fontsize=14,
                fontweight="bold",
            )

            save_current_figure(
                "03_correlation_heatmap.png"
            )

    # ==========================================================
    # Histograms
    # ==========================================================
    if numeric_features:
        numeric_df = df[
            numeric_features
        ].copy()

        numeric_df = numeric_df.dropna(
            axis=1,
            how="all",
        )

        if not numeric_df.empty:
            axes = numeric_df.hist(
                figsize=(16, 12),
                bins=25,
                edgecolor="black",
                alpha=0.8,
            )

            plt.suptitle(
                "Numerical Feature Distributions",
                fontsize=16,
                fontweight="bold",
                y=1.02,
            )

            # Works whether pandas returns one axis,
            # a one-dimensional array, or a 2D array.
            for axis in np.asarray(
                axes,
                dtype=object,
            ).reshape(-1):
                if axis is not None:
                    axis.set_ylabel("Frequency")

            save_current_figure(
                "04_histograms.png"
            )

    # ==========================================================
    # Individual Numerical Histograms
    # ==========================================================
    for column in numeric_features:
        values = df[column].dropna()

        if values.empty:
            continue

        plt.figure(figsize=(8, 5))

        sns.histplot(
            data=values,
            bins=25,
            kde=True,
        )

        plt.title(
            f"{column} Distribution",
            fontsize=13,
            fontweight="bold",
        )
        plt.xlabel(column)
        plt.ylabel("Frequency")

        save_current_figure(
            f"histogram_{safe_filename(column)}.png"
        )

    # ==========================================================
    # Boxplots
    # ==========================================================
    for column in numeric_features:
        non_null_values = df[column].dropna()

        if non_null_values.empty:
            continue

        plt.figure(figsize=(8, 4.5))

        sns.boxplot(
            x=non_null_values,
            color="skyblue",
        )

        plt.title(
            f"Boxplot - {column}",
            fontsize=13,
            fontweight="bold",
        )
        plt.xlabel(column)

        save_current_figure(
            f"boxplot_{safe_filename(column)}.png"
        )

    # ==========================================================
    # Numerical Features by Churn
    # ==========================================================
    for column in numeric_features:
        if column == "Churn":
            continue

        plot_data = df.dropna(
            subset=[column, "Churn"],
        ).copy()

        if plot_data.empty:
            continue

        plt.figure(figsize=(8, 5))

        sns.boxplot(
            data=plot_data,
            x="Churn",
            y=column,
            hue="Churn",
            palette="Set2",
            legend=False,
        )

        plt.title(
            f"{column} by Churn",
            fontsize=13,
            fontweight="bold",
        )
        plt.xlabel("Churn")
        plt.ylabel(column)

        save_current_figure(
            f"{safe_filename(column)}_by_churn.png"
        )

    # ==========================================================
    # Categorical Feature Distributions
    # ==========================================================
    for column in categorical_features:
        non_null_data = df.dropna(
            subset=[column],
        ).copy()

        if non_null_data.empty:
            continue

        # Convert categories to strings to avoid mixed-type issues.
        non_null_data[column] = (
            non_null_data[column]
            .astype(str)
        )

        category_order = (
            non_null_data[column]
            .value_counts()
            .index
            .tolist()
        )

        plt.figure(figsize=(9, 5.5))

        axis = sns.countplot(
            data=non_null_data,
            x=column,
            hue=column,
            order=category_order,
            palette="viridis",
            legend=False,
        )

        axis.set_title(
            f"{column} Distribution",
            fontsize=14,
            fontweight="bold",
        )
        axis.set_xlabel(column)
        axis.set_ylabel("Customer Count")

        plt.xticks(
            rotation=30,
            ha="right",
        )

        for container in axis.containers:
            axis.bar_label(
                container,
                padding=2,
                fontsize=8,
                fmt="%d",
            )

        save_current_figure(
            f"{safe_filename(column)}_distribution.png"
        )

    # ==========================================================
    # Churn vs Categorical Features
    # ==========================================================
    for column in categorical_features:
        plot_data = df.dropna(
            subset=[column, "Churn"],
        ).copy()

        if plot_data.empty:
            continue

        plot_data[column] = (
            plot_data[column]
            .astype(str)
        )

        category_order = (
            plot_data[column]
            .value_counts()
            .index
            .tolist()
        )

        plt.figure(figsize=(9, 5.5))

        axis = sns.countplot(
            data=plot_data,
            x=column,
            hue="Churn",
            order=category_order,
            palette="Set1",
        )

        axis.set_title(
            f"Churn by {column}",
            fontsize=14,
            fontweight="bold",
        )
        axis.set_xlabel(column)
        axis.set_ylabel("Customer Count")

        plt.xticks(
            rotation=30,
            ha="right",
        )

        axis.legend(
            title="Churn",
            loc="best",
        )

        save_current_figure(
            f"churn_vs_{safe_filename(column)}.png"
        )

    print("\n" + "=" * 70)
    print("EDA COMPLETED SUCCESSFULLY")
    print("=" * 70)
    print(f"Reports saved in: {REPORT_DIR}")