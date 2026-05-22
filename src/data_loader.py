"""Data loading and train/test splitting."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import pandas as pd
from sklearn.model_selection import train_test_split

from .config import (
    DATA_PATH,
    FEATURE_COLS,
    ID_COL,
    RANDOM_SEED,
    TARGET_COL,
    TEST_SIZE,
)


def load_data(path: Path | str = DATA_PATH) -> pd.DataFrame:
    """Load the credit-card-fraud CSV and drop the row id."""
    df = pd.read_csv(path)
    if ID_COL in df.columns:
        df = df.drop(columns=[ID_COL])
    return df


def split_features_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Return (X, y) using FEATURE_COLS and TARGET_COL."""
    return df[FEATURE_COLS].copy(), df[TARGET_COL].copy()


def stratified_split(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = TEST_SIZE,
    seed: int = RANDOM_SEED,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """80/20 stratified split on the target."""
    return train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed
    )


def describe(df: pd.DataFrame) -> dict:
    """Return a small dict of dataset diagnostics for the notebook."""
    return {
        "shape": df.shape,
        "missing_total": int(df.isnull().sum().sum()),
        "duplicates": int(df.duplicated().sum()),
        "class_distribution": df[TARGET_COL].value_counts().to_dict(),
    }
