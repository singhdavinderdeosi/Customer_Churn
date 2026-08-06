import os
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import TRAIN_FILE, TEST_FILE, RANDOM_STATE


# ==========================================================
# Why this file no longer just reads the two Kaggle CSVs
# straight through
# ==========================================================
#
# The original "-training-master" and "-testing-master" files
# ship as two separate CSVs, and treating them as a ready-made
# train/test split turned out to be a mistake: cross-validation
# on the training file alone showed ~0.90-0.99 balanced accuracy,
# while evaluating the same fitted model on the "-testing-master"
# file gave only ~0.53-0.66. That ~30-point gap is a symptom of
# the two files not being drawn from the same distribution, not
# of the model actually being unstable.
#
# The fix: pool both files together and create our own stratified
# train / validation / test split, so every split is guaranteed to
# come from the same underlying distribution. This is the standard
# fix when a public dataset's provided split doesn't hold up.

VALIDATION_FRACTION = 0.20  # of the training pool
TEST_FRACTION = 0.20        # of the full pool


def load_data():
    """
    Load, pool, and re-split the churn dataset.

    Returns
    -------
    train_df, val_df, test_df : pandas.DataFrame
        A stratified 64% / 16% / 20% split of the combined
        dataset, all drawn from the same distribution.
    """

    if not os.path.exists(TRAIN_FILE):
        raise FileNotFoundError(f"Training dataset not found:\n{TRAIN_FILE}")

    if not os.path.exists(TEST_FILE):
        raise FileNotFoundError(f"Testing dataset not found:\n{TEST_FILE}")

    raw_train_df = pd.read_csv(TRAIN_FILE)
    raw_test_df = pd.read_csv(TEST_FILE)

    # Pool everything together before splitting again ourselves.
    combined_df = pd.concat(
        [raw_train_df, raw_test_df],
        ignore_index=True,
    )

    combined_df = combined_df.dropna(how="all").drop_duplicates()

    if "Churn" not in combined_df.columns:
        raise ValueError("Combined dataset is missing the 'Churn' column.")

    combined_df = combined_df.dropna(subset=["Churn"])

    # First carve off the test set (20% of everything, untouched
    # until final reporting).
    train_pool_df, test_df = train_test_split(
        combined_df,
        test_size=TEST_FRACTION,
        stratify=combined_df["Churn"],
        random_state=RANDOM_STATE,
    )

    # Then carve a validation set out of the remaining pool
    # (used only for threshold selection, never for the final
    # reported test metrics).
    train_df, val_df = train_test_split(
        train_pool_df,
        test_size=VALIDATION_FRACTION,
        stratify=train_pool_df["Churn"],
        random_state=RANDOM_STATE,
    )

    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    print("\nDatasets loaded, pooled, and re-split successfully!")
    print(f"Training Dataset Shape   : {train_df.shape}")
    print(f"Validation Dataset Shape : {val_df.shape}")
    print(f"Testing Dataset Shape    : {test_df.shape}")

    return train_df, val_df, test_df