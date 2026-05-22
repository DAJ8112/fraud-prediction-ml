"""Evaluation metrics, comparison table, and diagnostic plots."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Mapping

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    auc,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


@dataclass
class ModelMetrics:
    """Single-row evaluation record."""

    model: str
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float
    pr_auc: float
    train_seconds: float | None = None

    def as_dict(self) -> dict:
        return asdict(self)


def compute_metrics(
    name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    train_seconds: float | None = None,
) -> ModelMetrics:
    """Compute the full scoring suite for a single model."""
    return ModelMetrics(
        model=name,
        accuracy=float(accuracy_score(y_true, y_pred)),
        precision=float(precision_score(y_true, y_pred)),
        recall=float(recall_score(y_true, y_pred)),
        f1=float(f1_score(y_true, y_pred)),
        roc_auc=float(roc_auc_score(y_true, y_prob)),
        pr_auc=float(average_precision_score(y_true, y_prob)),
        train_seconds=train_seconds,
    )


def metrics_table(records: list[ModelMetrics]) -> pd.DataFrame:
    """Convert a list of ModelMetrics to a tidy comparison DataFrame."""
    return pd.DataFrame([r.as_dict() for r in records]).sort_values(
        by="f1", ascending=False
    ).reset_index(drop=True)


def print_classification_report(
    name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> None:
    """Pretty-print sklearn's classification report."""
    print(f"\n--- {name} ---")
    print(classification_report(y_true, y_pred, digits=4))


def plot_confusion_matrix(
    name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> plt.Figure:
    """Return a confusion-matrix figure for a single model."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay(cm, display_labels=["legit", "fraud"]).plot(
        ax=ax, colorbar=False, cmap="Blues"
    )
    ax.set_title(f"Confusion matrix — {name}")
    fig.tight_layout()
    return fig


def plot_roc_overlay(predictions: Mapping[str, tuple]) -> plt.Figure:
    """Overlay ROC curves for multiple models.

    predictions: {model_name: (y_true, y_prob)}
    """
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for name, (y_true, y_prob) in predictions.items():
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        ax.plot(fpr, tpr, label=f"{name} (AUC = {auc(fpr, tpr):.4f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4, label="chance")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves")
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig


def plot_pr_overlay(predictions: Mapping[str, tuple]) -> plt.Figure:
    """Overlay precision-recall curves for multiple models."""
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for name, (y_true, y_prob) in predictions.items():
        precision, recall, _ = precision_recall_curve(y_true, y_prob)
        ap = average_precision_score(y_true, y_prob)
        ax.plot(recall, precision, label=f"{name} (AP = {ap:.4f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall curves")
    ax.legend(loc="lower left")
    fig.tight_layout()
    return fig
