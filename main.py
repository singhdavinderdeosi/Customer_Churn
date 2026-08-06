import json
import os
import sys
import time
import traceback
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import psutil
import seaborn as sns

from src.data_loader import load_data
from src.eda import perform_eda
from src.preprocessing import preprocess_data
from src.train import train_models

try:
    from src.explainability import explain_dataset
except ImportError:
    explain_dataset = None


# ==========================================================
# CONSOLE ENCODING
# ==========================================================

def configure_console_encoding():
    """
    Configure stdout and stderr to support UTF-8 output.

    This prevents UnicodeEncodeError on Windows when printing
    symbols such as ✅, ℹ️ and ❌.
    """

    os.environ.setdefault(
        "PYTHONIOENCODING",
        "utf-8"
    )

    os.environ.setdefault(
        "PYTHONUTF8",
        "1"
    )

    for stream_name in ("stdout", "stderr"):
        stream = getattr(
            sys,
            stream_name,
            None
        )

        if (
            stream is not None
            and hasattr(stream, "reconfigure")
        ):
            try:
                stream.reconfigure(
                    encoding="utf-8",
                    errors="replace"
                )

            except (
                AttributeError,
                ValueError,
                OSError
            ):
                pass


configure_console_encoding()


# ==========================================================
# PROJECT PATHS
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent

REPORTS_DIR = PROJECT_ROOT / "reports"
CHARTS_DIR = REPORTS_DIR / "charts"

MODEL_REPORT_PATH = (
    REPORTS_DIR
    / "model_comparison.csv"
)

PROJECT_SUMMARY_PATH = (
    REPORTS_DIR
    / "project_summary.json"
)

PIPELINE_LOG_PATH = (
    REPORTS_DIR
    / "pipeline_output.txt"
)

EXPLAINABILITY_DIR = (
    REPORTS_DIR
    / "explainability"
)

SHAP_IMPORTANCE_PATH = (
    EXPLAINABILITY_DIR
    / "shap_feature_importance.csv"
)


# ==========================================================
# CHART SETTINGS
# ==========================================================

# Use LIVE_CHARTS=1 to display charts while main.py runs.
#
# PowerShell:
# $env:LIVE_CHARTS="1"
# python main.py
#
# Keep this disabled when main.py runs through Streamlit,
# because Streamlit should display the saved PNG files instead.

LIVE_CHARTS = (
    os.getenv(
        "LIVE_CHARTS",
        "0"
    ).strip() == "1"
)

CHART_DPI = 160

sns.set_theme(
    style="whitegrid",
    context="notebook"
)


if LIVE_CHARTS:
    plt.ion()


# ==========================================================
# HELPER FUNCTIONS
# ==========================================================

def safe_console_print(message=""):
    """
    Print text without allowing a console encoding problem
    to crash the machine-learning pipeline.
    """

    text = str(message)

    try:
        print(
            text,
            flush=True
        )

    except UnicodeEncodeError:
        safe_text = (
            text
            .encode(
                "ascii",
                errors="replace"
            )
            .decode("ascii")
        )

        print(
            safe_text,
            flush=True
        )


def log_message(message=""):
    """
    Print a message and save it to the pipeline log file.
    """

    text = str(message)

    safe_console_print(text)

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    with PIPELINE_LOG_PATH.open(
        mode="a",
        encoding="utf-8",
        errors="replace"
    ) as log_file:
        log_file.write(
            f"{text}\n"
        )


def print_section(title):
    """
    Print a formatted section heading.
    """

    separator = "=" * 80

    log_message()
    log_message(separator)
    log_message(
        str(title).center(80)
    )
    log_message(separator)


def print_success(message):
    """
    Print a success message.
    """

    log_message(
        f"✅ {message}"
    )


def print_info(message):
    """
    Print an informational message.
    """

    log_message(
        f"ℹ️  {message}"
    )


def print_warning(message):
    """
    Print a warning message.
    """

    log_message(
        f"⚠️  {message}"
    )


def print_error(message):
    """
    Print an error message.
    """

    log_message(
        f"❌ {message}"
    )


def print_runtime(start_time):
    """
    Print the execution time of a pipeline step.
    """

    elapsed_time = (
        time.time()
        - start_time
    )

    log_message(
        f"Completed in {elapsed_time:.2f} seconds."
    )


def save_project_summary(summary):
    """
    Save the project summary as JSON.
    """

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    with PROJECT_SUMMARY_PATH.open(
        mode="w",
        encoding="utf-8"
    ) as summary_file:
        json.dump(
            summary,
            summary_file,
            indent=4,
            default=str,
            ensure_ascii=False
        )


def dataframe_to_log(
    dataframe,
    index=True
):
    """
    Convert a DataFrame to text and write it to the log.
    """

    log_message(
        dataframe.to_string(
            index=index
        )
    )


def save_and_display_figure(
    figure,
    output_path,
    live_pause_seconds=1.0
):
    """
    Save a Matplotlib figure and optionally display it live.

    Parameters
    ----------
    figure : matplotlib.figure.Figure
        Figure to save.

    output_path : pathlib.Path
        PNG output path.

    live_pause_seconds : float
        Number of seconds to keep the interactive chart active.
    """

    CHARTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    figure.tight_layout()

    figure.savefig(
        output_path,
        dpi=CHART_DPI,
        bbox_inches="tight"
    )

    if LIVE_CHARTS:
        figure.show()
        plt.pause(
            live_pause_seconds
        )
    else:
        plt.close(
            figure
        )


def normalise_churn_column(dataframe):
    """
    Return a copy of the dataset with a numeric Churn column.

    Supports common values such as:
    0, 1, Yes, No, True and False.
    """

    dataframe_copy = dataframe.copy()

    churn_series = (
        dataframe_copy["Churn"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    mapping = {
        "0": 0,
        "1": 1,
        "no": 0,
        "yes": 1,
        "false": 0,
        "true": 1,
        "not churned": 0,
        "churned": 1
    }

    converted_series = (
        churn_series
        .map(mapping)
    )

    if converted_series.notna().all():
        dataframe_copy["Churn"] = (
            converted_series.astype(int)
        )

    return dataframe_copy


# ==========================================================
# CHART FUNCTIONS
# ==========================================================

def create_target_distribution_chart(
    train_df,
    test_df
):
    """
    Generate train and test churn-distribution bar charts.
    """

    train_counts = (
        train_df["Churn"]
        .value_counts()
        .sort_index()
        .rename_axis("Churn")
        .reset_index(name="Customers")
    )

    train_counts["Dataset"] = "Training"

    test_counts = (
        test_df["Churn"]
        .value_counts()
        .sort_index()
        .rename_axis("Churn")
        .reset_index(name="Customers")
    )

    test_counts["Dataset"] = "Testing"

    target_data = pd.concat(
        [
            train_counts,
            test_counts
        ],
        ignore_index=True
    )

    target_data["Churn"] = (
        target_data["Churn"]
        .astype(str)
    )

    figure, axis = plt.subplots(
        figsize=(10, 6)
    )

    sns.barplot(
        data=target_data,
        x="Churn",
        y="Customers",
        hue="Dataset",
        ax=axis
    )

    axis.set_title(
        "Customer Churn Distribution"
    )

    axis.set_xlabel(
        "Churn Class"
    )

    axis.set_ylabel(
        "Number of Customers"
    )

    axis.legend(
        title="Dataset"
    )

    for container in axis.containers:
        axis.bar_label(
            container,
            fmt="%.0f",
            padding=3
        )

    output_path = (
        CHARTS_DIR
        / "target_distribution.png"
    )

    save_and_display_figure(
        figure,
        output_path
    )

    return output_path


def create_churn_percentage_chart(
    train_df,
    test_df
):
    """
    Generate percentage-based churn comparison.
    """

    records = []

    for dataset_name, dataframe in (
        ("Training", train_df),
        ("Testing", test_df)
    ):
        percentages = (
            dataframe["Churn"]
            .value_counts(normalize=True)
            .mul(100)
            .sort_index()
        )

        for churn_class, percentage in percentages.items():
            records.append(
                {
                    "Dataset": dataset_name,
                    "Churn": str(churn_class),
                    "Percentage": percentage
                }
            )

    percentage_df = pd.DataFrame(
        records
    )

    figure, axis = plt.subplots(
        figsize=(10, 6)
    )

    sns.barplot(
        data=percentage_df,
        x="Churn",
        y="Percentage",
        hue="Dataset",
        ax=axis
    )

    axis.set_title(
        "Customer Churn Percentage"
    )

    axis.set_xlabel(
        "Churn Class"
    )

    axis.set_ylabel(
        "Percentage of Customers"
    )

    axis.set_ylim(
        0,
        max(
            percentage_df["Percentage"].max() * 1.18,
            10
        )
    )

    for container in axis.containers:
        axis.bar_label(
            container,
            fmt="%.2f%%",
            padding=3
        )

    output_path = (
        CHARTS_DIR
        / "churn_percentage.png"
    )

    save_and_display_figure(
        figure,
        output_path
    )

    return output_path


def create_numeric_distribution_charts(
    dataframe,
    maximum_features=6
):
    """
    Generate histograms for important numeric features.

    A maximum number is used to prevent an excessive number
    of charts from being generated.
    """

    numeric_columns = (
        dataframe
        .select_dtypes(
            include="number"
        )
        .columns
        .tolist()
    )

    excluded_columns = {
        "CustomerID",
        "Churn"
    }

    numeric_columns = [
        column
        for column in numeric_columns
        if column not in excluded_columns
    ]

    preferred_columns = [
        "Age",
        "Tenure",
        "Usage Frequency",
        "Support Calls",
        "Payment Delay",
        "Total Spend",
        "Last Interaction"
    ]

    ordered_columns = [
        column
        for column in preferred_columns
        if column in numeric_columns
    ]

    remaining_columns = [
        column
        for column in numeric_columns
        if column not in ordered_columns
    ]

    selected_columns = (
        ordered_columns
        + remaining_columns
    )[:maximum_features]

    generated_paths = []

    for column in selected_columns:
        figure, axis = plt.subplots(
            figsize=(10, 6)
        )

        chart_kwargs = {
            "data": dataframe,
            "x": column,
            "kde": True,
            "bins": 30,
            "ax": axis
        }

        if "Churn" in dataframe.columns:
            chart_kwargs["hue"] = "Churn"
            chart_kwargs["element"] = "step"
            chart_kwargs["stat"] = "density"
            chart_kwargs["common_norm"] = False

        sns.histplot(
            **chart_kwargs
        )

        axis.set_title(
            f"Distribution of {column}"
        )

        axis.set_xlabel(
            column
        )

        axis.set_ylabel(
            "Density"
            if "Churn" in dataframe.columns
            else "Frequency"
        )

        safe_filename = (
            column
            .strip()
            .lower()
            .replace(" ", "_")
            .replace("/", "_")
        )

        output_path = (
            CHARTS_DIR
            / f"distribution_{safe_filename}.png"
        )

        save_and_display_figure(
            figure,
            output_path,
            live_pause_seconds=0.6
        )

        generated_paths.append(
            output_path
        )

    return generated_paths


def create_correlation_heatmap(
    dataframe
):
    """
    Generate a correlation heatmap for numeric features.
    """

    numeric_df = (
        dataframe
        .select_dtypes(
            include="number"
        )
        .copy()
    )

    if "CustomerID" in numeric_df.columns:
        numeric_df = numeric_df.drop(
            columns=["CustomerID"]
        )

    if numeric_df.shape[1] < 2:
        print_warning(
            "Correlation heatmap skipped because fewer than "
            "two numeric columns were found."
        )

        return None

    correlation_matrix = (
        numeric_df.corr()
    )

    figure_width = max(
        10,
        correlation_matrix.shape[1] * 1.1
    )

    figure_height = max(
        7,
        correlation_matrix.shape[0] * 0.85
    )

    figure, axis = plt.subplots(
        figsize=(
            figure_width,
            figure_height
        )
    )

    sns.heatmap(
        correlation_matrix,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        linewidths=0.5,
        square=False,
        ax=axis
    )

    axis.set_title(
        "Feature Correlation Heatmap"
    )

    output_path = (
        CHARTS_DIR
        / "correlation_heatmap.png"
    )

    save_and_display_figure(
        figure,
        output_path
    )

    return output_path


def create_categorical_churn_charts(
    dataframe,
    maximum_features=4
):
    """
    Generate churn-rate bar charts for categorical features.
    """

    if "Churn" not in dataframe.columns:
        return []

    working_df = normalise_churn_column(
        dataframe
    )

    if not pd.api.types.is_numeric_dtype(
        working_df["Churn"]
    ):
        print_warning(
            "Categorical churn charts skipped because Churn "
            "could not be converted to numeric values."
        )

        return []

    categorical_columns = (
        working_df
        .select_dtypes(
            include=["object", "string", "category"]
        )
        .columns
        .tolist()
    )

    preferred_columns = [
        "Gender",
        "Subscription Type",
        "Contract Length"
    ]

    ordered_columns = [
        column
        for column in preferred_columns
        if column in categorical_columns
    ]

    remaining_columns = [
        column
        for column in categorical_columns
        if column not in ordered_columns
    ]

    selected_columns = (
        ordered_columns
        + remaining_columns
    )[:maximum_features]

    generated_paths = []

    for column in selected_columns:
        unique_values = (
            working_df[column]
            .nunique(
                dropna=True
            )
        )

        if unique_values < 2:
            continue

        if unique_values > 20:
            print_warning(
                f"Skipped '{column}' because it contains "
                f"{unique_values} categories."
            )

            continue

        churn_rate = (
            working_df
            .groupby(
                column,
                dropna=False
            )["Churn"]
            .mean()
            .mul(100)
            .sort_values(
                ascending=False
            )
            .reset_index(
                name="Churn Rate"
            )
        )

        churn_rate[column] = (
            churn_rate[column]
            .astype(str)
        )

        figure, axis = plt.subplots(
            figsize=(10, 6)
        )

        sns.barplot(
            data=churn_rate,
            x=column,
            y="Churn Rate",
            ax=axis
        )

        axis.set_title(
            f"Churn Rate by {column}"
        )

        axis.set_xlabel(
            column
        )

        axis.set_ylabel(
            "Churn Rate (%)"
        )

        axis.tick_params(
            axis="x",
            rotation=25
        )

        axis.set_ylim(
            0,
            max(
                churn_rate["Churn Rate"].max() * 1.18,
                10
            )
        )

        for container in axis.containers:
            axis.bar_label(
                container,
                fmt="%.2f%%",
                padding=3
            )

        safe_filename = (
            column
            .strip()
            .lower()
            .replace(" ", "_")
            .replace("/", "_")
        )

        output_path = (
            CHARTS_DIR
            / f"churn_rate_by_{safe_filename}.png"
        )

        save_and_display_figure(
            figure,
            output_path
        )

        generated_paths.append(
            output_path
        )

    return generated_paths


def create_model_comparison_chart(
    results
):
    """
    Generate a grouped bar chart comparing the most important
    classification metrics produced during Phase 1.
    """

    preferred_metrics = [
        "Accuracy",
        "Balanced Accuracy",
        "Precision",
        "Recall",
        "Specificity",
        "F1 Score",
        "ROC AUC",
        "PR AUC"
    ]

    metrics = [
        metric
        for metric in preferred_metrics
        if metric in results.columns
    ]

    if not metrics:
        print_warning(
            "Model comparison chart skipped because no "
            "supported metric columns were found."
        )
        return None

    comparison_data = (
        results[
            ["Model"] + metrics
        ]
        .melt(
            id_vars="Model",
            var_name="Metric",
            value_name="Score"
        )
        .dropna(
            subset=["Score"]
        )
    )

    figure, axis = plt.subplots(
        figsize=(15, 8)
    )

    sns.barplot(
        data=comparison_data,
        x="Model",
        y="Score",
        hue="Metric",
        ax=axis
    )

    axis.set_title(
        "Machine-Learning Model Comparison"
    )

    axis.set_xlabel(
        "Model"
    )

    axis.set_ylabel(
        "Score"
    )

    axis.set_ylim(
        0,
        1.08
    )

    axis.tick_params(
        axis="x",
        rotation=15
    )

    axis.legend(
        title="Evaluation Metric",
        bbox_to_anchor=(1.02, 1),
        loc="upper left"
    )

    for container in axis.containers:
        axis.bar_label(
            container,
            fmt="%.3f",
            padding=2,
            fontsize=7
        )

    output_path = (
        CHARTS_DIR
        / "model_comparison.png"
    )

    save_and_display_figure(
        figure,
        output_path
    )

    return output_path


def create_best_model_chart(
    best_model
):
    """
    Generate an individual metric chart for the best model.

    Phase 1 metrics are included when available.
    """

    preferred_metrics = [
        "Accuracy",
        "Balanced Accuracy",
        "Precision",
        "Recall",
        "Specificity",
        "F1 Score",
        "F2 Score",
        "ROC AUC",
        "PR AUC"
    ]

    metric_names = [
        metric
        for metric in preferred_metrics
        if (
            metric in best_model.index
            and pd.notna(best_model[metric])
        )
    ]

    if not metric_names:
        print_warning(
            "Best-model chart skipped because no supported "
            "metric values were found."
        )
        return None

    metric_values = [
        float(best_model[metric])
        for metric in metric_names
    ]

    best_model_metrics = pd.DataFrame(
        {
            "Metric": metric_names,
            "Score": metric_values
        }
    )

    figure, axis = plt.subplots(
        figsize=(13, 7)
    )

    sns.barplot(
        data=best_model_metrics,
        x="Metric",
        y="Score",
        ax=axis
    )

    model_name = str(
        best_model["Model"]
    )

    threshold_text = ""

    if (
        "Best Threshold" in best_model.index
        and pd.notna(
            best_model["Best Threshold"]
        )
    ):
        threshold_text = (
            "\nOptimised Threshold: "
            f"{float(best_model['Best Threshold']):.2f}"
        )

    axis.set_title(
        f"Best Model Performance: {model_name}"
        f"{threshold_text}"
    )

    axis.set_xlabel(
        "Evaluation Metric"
    )

    axis.set_ylabel(
        "Score"
    )

    axis.set_ylim(
        0,
        1.08
    )

    axis.tick_params(
        axis="x",
        rotation=20
    )

    for container in axis.containers:
        axis.bar_label(
            container,
            fmt="%.4f",
            padding=3,
            fontsize=8
        )

    output_path = (
        CHARTS_DIR
        / "best_model_performance.png"
    )

    save_and_display_figure(
        figure,
        output_path
    )

    return output_path


def generate_analytics_charts(
    train_df,
    test_df
):
    """
    Generate and save all dataset-level charts.
    """

    generated_charts = []

    chart_functions = [
        (
            "Target distribution chart",
            lambda: create_target_distribution_chart(
                train_df,
                test_df
            )
        ),
        (
            "Churn percentage chart",
            lambda: create_churn_percentage_chart(
                train_df,
                test_df
            )
        ),
        (
            "Numeric distribution charts",
            lambda: create_numeric_distribution_charts(
                train_df
            )
        ),
        (
            "Correlation heatmap",
            lambda: create_correlation_heatmap(
                train_df
            )
        ),
        (
            "Categorical churn charts",
            lambda: create_categorical_churn_charts(
                train_df
            )
        )
    ]

    for chart_name, chart_function in chart_functions:
        try:
            chart_result = (
                chart_function()
            )

            if chart_result is None:
                continue

            if isinstance(
                chart_result,
                list
            ):
                generated_charts.extend(
                    chart_result
                )
            else:
                generated_charts.append(
                    chart_result
                )

            print_success(
                f"{chart_name} generated"
            )

        except Exception as chart_error:
            print_warning(
                f"{chart_name} could not be generated: "
                f"{chart_error}"
            )

    return generated_charts


# ==========================================================
# MAIN PIPELINE
# ==========================================================

def main():
    """
    Execute the complete customer churn machine-learning
    pipeline.

    Returns
    -------
    dict
        Pipeline execution status, results and summary.
    """

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    CHARTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    EXPLAINABILITY_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    PIPELINE_LOG_PATH.write_text(
        "",
        encoding="utf-8"
    )

    total_start_time = (
        time.time()
    )

    generated_chart_paths = []
    shap_summary = {
        "status": "not_generated",
        "sampled_rows": 0,
        "importance_report_path": None,
        "global_chart_path": None,
        "beeswarm_chart_path": None
    }

    print_section(
        "CUSTOMER CHURN PREDICTION SYSTEM"
    )

    try:

        # ======================================================
        # STEP 1: LOAD DATA
        # ======================================================

        step_start_time = (
            time.time()
        )

        print_section(
            "STEP 1: LOADING DATASETS"
        )

        train_df, val_df, test_df = (
            load_data()
        )

        if (
            train_df is None
            or val_df is None
            or test_df is None
        ):
            raise ValueError(
                "Training, validation, or testing dataset "
                "could not be loaded."
            )

        if train_df.empty:
            raise ValueError(
                "Training dataset is empty."
            )

        if val_df.empty:
            raise ValueError(
                "Validation dataset is empty."
            )

        if test_df.empty:
            raise ValueError(
                "Testing dataset is empty."
            )

        print_info(
            f"Training Dataset Shape   : "
            f"{train_df.shape}"
        )

        print_info(
            f"Validation Dataset Shape : "
            f"{val_df.shape}"
        )

        print_info(
            f"Testing Dataset Shape    : "
            f"{test_df.shape}"
        )

        print_success(
            "Datasets Loaded Successfully"
        )

        print_runtime(
            step_start_time
        )

        # ======================================================
        # STEP 2: DATA PREVIEW
        # ======================================================

        step_start_time = (
            time.time()
        )

        print_section(
            "STEP 2: DATA PREVIEW"
        )

        log_message()
        log_message(
            "Training Dataset"
        )

        dataframe_to_log(
            train_df.head()
        )

        log_message()
        log_message(
            "Testing Dataset"
        )

        dataframe_to_log(
            test_df.head()
        )

        print_success(
            "Dataset Preview Generated"
        )

        print_runtime(
            step_start_time
        )

        # ======================================================
        # STEP 3: TARGET DISTRIBUTION
        # ======================================================

        step_start_time = (
            time.time()
        )

        print_section(
            "STEP 3: TARGET DISTRIBUTION"
        )

        if "Churn" not in train_df.columns:
            raise KeyError(
                "The training dataset does not "
                "contain the 'Churn' column."
            )

        if "Churn" not in test_df.columns:
            raise KeyError(
                "The testing dataset does not "
                "contain the 'Churn' column."
            )

        train_target_count = (
            train_df["Churn"]
            .value_counts()
        )

        train_target_percentage = (
            train_df["Churn"]
            .value_counts(
                normalize=True
            )
            .mul(100)
            .round(2)
        )

        test_target_count = (
            test_df["Churn"]
            .value_counts()
        )

        test_target_percentage = (
            test_df["Churn"]
            .value_counts(
                normalize=True
            )
            .mul(100)
            .round(2)
        )

        log_message()
        log_message(
            "Training Dataset"
        )
        log_message(
            train_target_count.to_string()
        )

        log_message()
        log_message(
            "Training Percentage"
        )
        log_message(
            train_target_percentage.to_string()
        )

        log_message()
        log_message(
            "Testing Dataset"
        )
        log_message(
            test_target_count.to_string()
        )

        log_message()
        log_message(
            "Testing Percentage"
        )
        log_message(
            test_target_percentage.to_string()
        )

        print_success(
            "Target Distribution Generated"
        )

        print_runtime(
            step_start_time
        )

        # ======================================================
        # STEP 4: EXPLORATORY DATA ANALYSIS
        # ======================================================

        step_start_time = (
            time.time()
        )

        print_section(
            "STEP 4: EXPLORATORY DATA ANALYSIS"
        )

        perform_eda(
            train_df
        )

        print_success(
            "Existing EDA Reports Generated"
        )

        print_runtime(
            step_start_time
        )

        # ======================================================
        # STEP 5: ANALYTICS CHARTS
        # ======================================================

        step_start_time = (
            time.time()
        )

        print_section(
            "STEP 5: GENERATING ANALYTICS CHARTS"
        )

        dataset_chart_paths = (
            generate_analytics_charts(
                train_df,
                test_df
            )
        )

        generated_chart_paths.extend(
            dataset_chart_paths
        )

        print_info(
            f"Charts Generated: "
            f"{len(dataset_chart_paths)}"
        )

        print_info(
            f"Charts Directory: "
            f"{CHARTS_DIR}"
        )

        print_runtime(
            step_start_time
        )

        # ======================================================
        # STEP 6: DATA PREPROCESSING
        # ======================================================

        step_start_time = (
            time.time()
        )

        print_section(
            "STEP 6: DATA PREPROCESSING"
        )

        (
            X_train,
            X_val,
            X_test,
            y_train,
            y_val,
            y_test,
            feature_names,
        ) = preprocess_data(
            train_df,
            val_df,
            test_df
        )

        print_info(
            f"Training Features   : "
            f"{X_train.shape}"
        )

        print_info(
            f"Validation Features : "
            f"{X_val.shape}"
        )

        print_info(
            f"Testing Features    : "
            f"{X_test.shape}"
        )

        print_info(
            f"Training Labels     : "
            f"{y_train.shape}"
        )

        print_info(
            f"Validation Labels   : "
            f"{y_val.shape}"
        )

        print_info(
            f"Testing Labels      : "
            f"{y_test.shape}"
        )

        print_success(
            "Data Preprocessing Completed"
        )

        print_runtime(
            step_start_time
        )

        # ======================================================
        # STEP 7: MODEL TRAINING
        # ======================================================

        step_start_time = (
            time.time()
        )

        print_section(
            "STEP 7: MODEL TRAINING AND EVALUATION"
        )

        results = train_models(
            X_train,
            y_train,
            X_val,
            y_val,
            X_test,
            y_test,
            feature_names
        )

        if results is None:
            raise ValueError(
                "Model training did not return "
                "evaluation results."
            )

        if results.empty:
            raise ValueError(
                "The model evaluation results are empty."
            )

        required_columns = [
            "Model",
            "Accuracy",
            "Balanced Accuracy",
            "Precision",
            "Recall",
            "Specificity",
            "F1 Score",
            "Best Threshold"
        ]

        missing_columns = [
            column
            for column in required_columns
            if column not in results.columns
        ]

        if missing_columns:
            raise KeyError(
                "Missing model result columns: "
                + ", ".join(
                    missing_columns
                )
            )

        sort_columns = [
            column
            for column in [
                "Balanced Accuracy",
                "ROC AUC",
                "F1 Score"
            ]
            if column in results.columns
        ]

        results = (
            results
            .sort_values(
                by=sort_columns,
                ascending=[False] * len(
                    sort_columns
                ),
                na_position="last"
            )
            .reset_index(
                drop=True
            )
        )

        results.to_csv(
            MODEL_REPORT_PATH,
            index=False,
            encoding="utf-8"
        )

        print_success(
            "Model Training Completed"
        )

        print_runtime(
            step_start_time
        )

        # ======================================================
        # STEP 8: MODEL COMPARISON
        # ======================================================

        step_start_time = (
            time.time()
        )

        print_section(
            "STEP 8: MODEL COMPARISON"
        )

        dataframe_to_log(
            results,
            index=False
        )

        model_chart_path = (
            create_model_comparison_chart(
                results
            )
        )

        if model_chart_path is not None:
            generated_chart_paths.append(
                model_chart_path
            )

        print_success(
            "Model Comparison Report Generated"
        )

        print_success(
            "Model Comparison Chart Generated"
        )

        print_runtime(
            step_start_time
        )

        # ======================================================
        # STEP 9: BEST MODEL
        # ======================================================

        step_start_time = (
            time.time()
        )

        print_section(
            "STEP 9: BEST MODEL"
        )

        best_model = (
            results.iloc[0]
        )

        log_message(
            best_model.to_string()
        )

        best_model_chart_path = (
            create_best_model_chart(
                best_model
            )
        )

        if best_model_chart_path is not None:
            generated_chart_paths.append(
                best_model_chart_path
            )

        print_success(
            f"Best Model Selected: "
            f"{best_model['Model']}"
        )

        print_success(
            "Best Model Performance Chart Generated"
        )

        print_runtime(
            step_start_time
        )

        # ======================================================
        # STEP 10: EXPLAINABLE AI WITH SHAP
        # ======================================================

        step_start_time = (
            time.time()
        )

        print_section(
            "STEP 10: EXPLAINABLE AI WITH SHAP"
        )

        if explain_dataset is None:
            print_warning(
                "SHAP analysis was skipped because "
                "src.explainability could not be imported."
            )
        else:
            try:
                shap_results = explain_dataset(
                    dataframe=train_df,
                    sample_size=min(1000, len(train_df))
                )

                importance_table = shap_results.get("importance_table")
                if importance_table is not None and not importance_table.empty:
                    importance_table.to_csv(
                        SHAP_IMPORTANCE_PATH,
                        index=False,
                        encoding="utf-8"
                    )

                global_chart_path = shap_results.get("global_chart")
                beeswarm_chart_path = shap_results.get("beeswarm_chart")

                for shap_chart_path in (global_chart_path, beeswarm_chart_path):
                    if shap_chart_path is not None:
                        generated_chart_paths.append(Path(shap_chart_path))

                shap_summary = {
                    "status": "success",
                    "sampled_rows": int(shap_results.get("sampled_rows", 0)),
                    "importance_report_path": str(SHAP_IMPORTANCE_PATH)
                    if SHAP_IMPORTANCE_PATH.exists() else None,
                    "global_chart_path": str(global_chart_path)
                    if global_chart_path is not None else None,
                    "beeswarm_chart_path": str(beeswarm_chart_path)
                    if beeswarm_chart_path is not None else None
                }

                print_success("SHAP explainability analysis generated")
                print_info(f"SHAP rows analysed: {shap_summary['sampled_rows']}")

            except Exception as shap_error:
                shap_summary = {
                    "status": "failed",
                    "sampled_rows": 0,
                    "importance_report_path": None,
                    "global_chart_path": None,
                    "beeswarm_chart_path": None,
                    "error": str(shap_error)
                }
                print_warning(
                    "SHAP analysis could not be generated: "
                    f"{shap_error}"
                )

        print_runtime(step_start_time)

        # ======================================================
        # STEP 11: PROJECT SUMMARY
        # ======================================================

        total_execution_time = (
            time.time()
            - total_start_time
        )

        process = (
            psutil.Process()
        )

        process_memory_mb = (
            process
            .memory_info()
            .rss
            / (1024 ** 2)
        )

        system_memory = (
            psutil.virtual_memory()
        )

        summary = {
            "status": "success",

            "training_rows": int(
                train_df.shape[0]
            ),

            "training_columns": int(
                train_df.shape[1]
            ),

            "testing_rows": int(
                test_df.shape[0]
            ),

            "testing_columns": int(
                test_df.shape[1]
            ),

            "best_model": str(
                best_model["Model"]
            ),

            "accuracy": float(
                best_model["Accuracy"]
            ),

            "precision": float(
                best_model["Precision"]
            ),

            "recall": float(
                best_model["Recall"]
            ),

            "f1_score": float(
                best_model["F1 Score"]
            ),

            "balanced_accuracy": float(
                best_model["Balanced Accuracy"]
            ),

            "specificity": float(
                best_model["Specificity"]
            ),

            "best_threshold": float(
                best_model["Best Threshold"]
            ),

            "execution_time_seconds": round(
                total_execution_time,
                2
            ),

            "process_memory_mb": round(
                process_memory_mb,
                2
            ),

            "system_memory_percent": float(
                system_memory.percent
            ),

            "model_report_path": str(
                MODEL_REPORT_PATH
            ),

            "pipeline_log_path": str(
                PIPELINE_LOG_PATH
            ),

            "charts_directory": str(
                CHARTS_DIR
            ),

            "chart_count": len(
                generated_chart_paths
            ),

            "chart_paths": [
                str(path)
                for path in generated_chart_paths
            ],

            "live_charts_enabled": (
                LIVE_CHARTS
            ),

            "explainable_ai": shap_summary
        }

        optional_summary_metrics = {
            "roc_auc": "ROC AUC",
            "pr_auc": "PR AUC",
            "f2_score": "F2 Score",
            "mcc": "MCC",
            "log_loss": "Log Loss",
            "brier_score": "Brier Score",
            "false_positive_rate": "False Positive Rate",
            "cv_balanced_accuracy_mean":
                "CV Balanced Accuracy Mean",
            "cv_f1_mean": "CV F1 Mean",
            "cv_roc_auc_mean": "CV ROC AUC Mean"
        }

        for summary_key, result_column in (
            optional_summary_metrics.items()
        ):
            if (
                result_column in results.columns
                and pd.notna(
                    best_model[result_column]
                )
            ):
                summary[summary_key] = float(
                    best_model[result_column]
                )

        save_project_summary(
            summary
        )

        print_section(
            "PROJECT SUMMARY"
        )

        log_message(
            f"Dataset Size (Train) : "
            f"{train_df.shape}"
        )

        log_message(
            f"Dataset Size (Test)  : "
            f"{test_df.shape}"
        )

        log_message()
        log_message(
            f"Best Model           : "
            f"{best_model['Model']}"
        )

        log_message(
            f"Accuracy             : "
            f"{best_model['Accuracy']:.4f}"
        )

        log_message(
            f"Balanced Accuracy    : "
            f"{best_model['Balanced Accuracy']:.4f}"
        )

        log_message(
            f"Specificity          : "
            f"{best_model['Specificity']:.4f}"
        )

        log_message(
            f"Optimised Threshold  : "
            f"{best_model['Best Threshold']:.4f}"
        )

        log_message(
            f"Precision            : "
            f"{best_model['Precision']:.4f}"
        )

        log_message(
            f"Recall               : "
            f"{best_model['Recall']:.4f}"
        )

        log_message(
            f"F1 Score             : "
            f"{best_model['F1 Score']:.4f}"
        )

        optional_log_metrics = [
            ("ROC AUC", "ROC AUC"),
            ("PR AUC", "PR AUC"),
            ("F2 Score", "F2 Score"),
            ("MCC", "MCC"),
            ("Log Loss", "Log Loss"),
            ("Brier Score", "Brier Score"),
            (
                "False Positive Rate",
                "False Positive Rate"
            ),
            (
                "CV Balanced Accuracy",
                "CV Balanced Accuracy Mean"
            ),
            ("CV F1 Score", "CV F1 Mean"),
            ("CV ROC AUC", "CV ROC AUC Mean")
        ]

        for label, column in optional_log_metrics:
            if (
                column in results.columns
                and pd.notna(
                    best_model[column]
                )
            ):
                log_message(
                    f"{label:<21}: "
                    f"{float(best_model[column]):.4f}"
                )

        log_message()
        log_message(
            f"Total Execution Time : "
            f"{total_execution_time:.2f} seconds"
        )

        log_message(
            f"Process Memory Usage : "
            f"{process_memory_mb:.2f} MB"
        )

        log_message(
            f"System Memory Usage  : "
            f"{system_memory.percent}%"
        )

        log_message(
            f"Charts Generated     : "
            f"{len(generated_chart_paths)}"
        )

        log_message(
            f"Charts Directory     : "
            f"{CHARTS_DIR}"
        )

        log_message()
        print_success(
            "Best Model Saved"
        )

        print_success(
            "Model Comparison Report Saved"
        )

        print_success(
            "Project Summary Saved"
        )

        print_success(
            "EDA Reports Generated"
        )

        print_success(
            "Analytics Charts Generated"
        )

        if shap_summary.get("status") == "success":
            print_success("SHAP Explainability Reports Generated")
        elif shap_summary.get("status") == "failed":
            print_warning("Project completed, but SHAP generation failed.")
        else:
            print_warning("Project completed without SHAP reports.")

        print_success(
            "Project Completed Successfully"
        )

        print_section(
            "THANK YOU"
        )

        return {
            "status": "success",
            "results": results,
            "summary": summary
        }

    except Exception as error:

        total_execution_time = (
            time.time()
            - total_start_time
        )

        error_traceback = (
            traceback.format_exc()
        )

        try:
            print_section(
                "PROJECT FAILED"
            )

            print_error(
                str(error)
            )

            log_message()
            log_message(
                "Detailed Traceback:"
            )

            log_message(
                error_traceback
            )

        except Exception:
            safe_console_print(
                "PROJECT FAILED"
            )

            safe_console_print(
                f"Error: {error}"
            )

            safe_console_print(
                error_traceback
            )

        failure_summary = {
            "status": "failed",

            "error": str(
                error
            ),

            "execution_time_seconds": round(
                total_execution_time,
                2
            ),

            "pipeline_log_path": str(
                PIPELINE_LOG_PATH
            ),

            "charts_directory": str(
                CHARTS_DIR
            ),

            "generated_chart_paths": [
                str(path)
                for path in generated_chart_paths
            ]
        }

        try:
            save_project_summary(
                failure_summary
            )

        except Exception as summary_error:
            safe_console_print(
                "Could not save failure summary: "
                f"{summary_error}"
            )

        return {
            "status": "failed",
            "error": str(error),
            "traceback": error_traceback,
            "summary": failure_summary
        }

    finally:
        if LIVE_CHARTS:
            plt.ioff()


# ==========================================================
# ENTRY POINT
# ==========================================================

if __name__ == "__main__":

    pipeline_result = (
        main()
    )

    if (
        pipeline_result["status"]
        == "failed"
    ):
        raise SystemExit(1)