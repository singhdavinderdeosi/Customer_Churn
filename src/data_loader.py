import os
import pandas as pd
from src.config import TRAIN_FILE, TEST_FILE


def load_data():
    """
    Load training and testing datasets.
    """

    # Check if files exist
    if not os.path.exists(TRAIN_FILE):
        raise FileNotFoundError(f"Training dataset not found:\n{TRAIN_FILE}")

    if not os.path.exists(TEST_FILE):
        raise FileNotFoundError(f"Testing dataset not found:\n{TEST_FILE}")

    # Load datasets
    train_df = pd.read_csv(TRAIN_FILE)
    test_df = pd.read_csv(TEST_FILE)

    print("\nDatasets loaded successfully!")
    print(f"Training Dataset Shape : {train_df.shape}")
    print(f"Testing Dataset Shape  : {test_df.shape}")

    return train_df, test_df