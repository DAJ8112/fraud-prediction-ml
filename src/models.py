"""Model factories: Logistic Regression, Random Forest, XGBoost, PyTorch MLP."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .config import MLP, RANDOM_SEED, XGB_PARAMS
from .preprocess import build_preprocessor


def make_logreg_pipeline() -> Pipeline:
    """Standard-scaled Amount + Logistic Regression."""
    return Pipeline(
        steps=[
            ("preprocess", build_preprocessor()),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    solver="lbfgs",
                    class_weight="balanced",
                    random_state=RANDOM_SEED,
                ),
            ),
        ]
    )


def make_random_forest_pipeline() -> Pipeline:
    """Pipeline with a Random Forest classifier."""
    return Pipeline(
        steps=[
            ("preprocess", build_preprocessor()),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=200,
                    n_jobs=-1,
                    random_state=RANDOM_SEED,
                ),
            ),
        ]
    )


def make_xgboost_pipeline():
    """Optional XGBoost baseline — typically the strongest tabular learner."""
    from xgboost import XGBClassifier

    return Pipeline(
        steps=[
            ("preprocess", build_preprocessor()),
            (
                "classifier",
                XGBClassifier(
                    random_state=RANDOM_SEED,
                    n_jobs=-1,
                    **XGB_PARAMS,
                ),
            ),
        ]
    )


class FraudMLP(nn.Module):
    """Multi-Layer Perceptron for binary fraud classification."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: Sequence[int] = MLP["hidden_dims"],
        dropout: Sequence[float] = MLP["dropout"],
    ) -> None:
        super().__init__()
        if len(hidden_dims) != len(dropout):
            raise ValueError("hidden_dims and dropout must have equal length")

        layers: list[nn.Module] = []
        prev_dim = input_dim
        for dim, p in zip(hidden_dims, dropout):
            layers.append(nn.Linear(prev_dim, dim))
            layers.append(nn.BatchNorm1d(dim))
            layers.append(nn.ReLU(inplace=True))
            if p > 0:
                layers.append(nn.Dropout(p))
            prev_dim = dim
        layers.append(nn.Linear(prev_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def get_device() -> torch.device:
    """Pick CUDA if available, else CPU. Apple-Silicon MPS optional."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
