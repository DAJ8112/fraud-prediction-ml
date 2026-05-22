"""Preprocessing: scaling Amount, optional imputation."""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler

from .config import AMOUNT_COL, V_COLS


def build_preprocessor() -> ColumnTransformer:
    """ColumnTransformer that scales Amount, passes V1-V28 through.

    V1-V28 are already mean-0 / std-1 PCA components so they need no scaling.
    Amount lives on a totally different scale (~$0-$24k) and must be
    standardised before being fed to distance-based / gradient-based models.
    """
    return ColumnTransformer(
        transformers=[
            ("amount", StandardScaler(), [AMOUNT_COL]),
            ("passthrough", "passthrough", V_COLS),
        ]
    )


def check_missing(df: pd.DataFrame) -> pd.Series:
    """Return per-column null counts. Kept for completeness / documentation."""
    return df.isnull().sum()


def impute_if_needed(df: pd.DataFrame) -> pd.DataFrame:
    """Median-impute any numeric column with NaNs.

    This dataset has none, but the function lives here so the workflow is
    self-documenting.
    """
    nulls = df.isnull().sum()
    if nulls.sum() == 0:
        return df
    return df.fillna(df.median(numeric_only=True))
