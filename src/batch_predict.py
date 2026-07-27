import pandas as pd
from src.predict import predict_new_customer


def predict_csv(input_csv, output_csv=None):
    """
    Predict churn for all customers in a CSV file.

    Parameters
    ----------
    input_csv : str
        Path to input CSV.

    output_csv : str, optional
        Path to save prediction results.

    Returns
    -------
    pandas.DataFrame
    """

    data = pd.read_csv(input_csv)

    predictions = predict_new_customer(data)

    if output_csv:
        predictions.to_csv(output_csv, index=False)
        print(f"\nPredictions saved to: {output_csv}")

    return predictions


if __name__ == "__main__":

    result = predict_csv(
        "data/new_customers.csv",
        "reports/predictions.csv"
    )

    print(result.head())