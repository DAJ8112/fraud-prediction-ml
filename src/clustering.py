"""Customer (transaction) segmentation via KMeans.

Includes the K-selection sweep (inertia / silhouette / Davies-Bouldin),
visualisation helpers, and cluster profiling.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import davies_bouldin_score, silhouette_score

from .config import CLUSTERING, RANDOM_SEED


@dataclass
class KSelectionResult:
    """Container for the K-selection sweep."""

    k_values: list[int]
    inertia: list[float]
    silhouette: list[float]
    davies_bouldin: list[float]

    def as_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "k": self.k_values,
                "inertia": self.inertia,
                "silhouette": self.silhouette,
                "davies_bouldin": self.davies_bouldin,
            }
        )

    def best_k(self) -> int:
        """Best K = highest silhouette score. Tie-break on lower Davies-Bouldin."""
        df = self.as_dataframe().sort_values(
            by=["silhouette", "davies_bouldin"], ascending=[False, True]
        )
        return int(df.iloc[0]["k"])


def _fit_kmeans(X: np.ndarray, k: int, seed: int = RANDOM_SEED) -> KMeans:
    return KMeans(
        n_clusters=k,
        n_init=CLUSTERING["n_init"],
        max_iter=CLUSTERING["max_iter"],
        random_state=seed,
    ).fit(X)


def sweep_k(
    X: np.ndarray,
    k_values: Sequence[int] | None = None,
    silhouette_sample: int | None = None,
    seed: int = RANDOM_SEED,
) -> KSelectionResult:
    """Fit KMeans for each k and collect three quality metrics."""
    k_values = list(k_values or CLUSTERING["k_range"])
    silhouette_sample = silhouette_sample or CLUSTERING["silhouette_sample_size"]

    inertia: list[float] = []
    sil: list[float] = []
    db: list[float] = []

    rng = np.random.default_rng(seed)
    sil_idx = (
        rng.choice(X.shape[0], size=min(silhouette_sample, X.shape[0]), replace=False)
        if X.shape[0] > silhouette_sample
        else np.arange(X.shape[0])
    )

    for k in k_values:
        model = _fit_kmeans(X, k, seed=seed)
        labels = model.labels_
        inertia.append(float(model.inertia_))
        sil.append(float(silhouette_score(X[sil_idx], labels[sil_idx])))
        db.append(float(davies_bouldin_score(X, labels)))
        print(
            f"  k={k:>2}  inertia={inertia[-1]:.2e}  "
            f"silhouette={sil[-1]:.4f}  davies_bouldin={db[-1]:.4f}"
        )

    return KSelectionResult(k_values, inertia, sil, db)


def fit_final_kmeans(X: np.ndarray, k: int, seed: int = RANDOM_SEED) -> KMeans:
    """Fit KMeans on the full data with the chosen K."""
    return _fit_kmeans(X, k, seed=seed)


def plot_k_selection(result: KSelectionResult) -> plt.Figure:
    """Three-panel figure: elbow, silhouette, Davies-Bouldin."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].plot(result.k_values, result.inertia, marker="o")
    axes[0].set_title("Elbow (inertia)")
    axes[0].set_xlabel("k")
    axes[0].set_ylabel("Inertia")

    axes[1].plot(result.k_values, result.silhouette, marker="o", color="green")
    axes[1].set_title("Silhouette (higher = better)")
    axes[1].set_xlabel("k")
    axes[1].set_ylabel("Silhouette score")

    axes[2].plot(result.k_values, result.davies_bouldin, marker="o", color="firebrick")
    axes[2].set_title("Davies-Bouldin (lower = better)")
    axes[2].set_xlabel("k")
    axes[2].set_ylabel("DB index")

    fig.tight_layout()
    return fig


def plot_clusters_2d(
    X: np.ndarray,
    labels: np.ndarray,
    sample_size: int = 10_000,
    seed: int = RANDOM_SEED,
) -> plt.Figure:
    """Project to 2D via PCA and scatter-plot cluster assignments."""
    rng = np.random.default_rng(seed)
    if X.shape[0] > sample_size:
        idx = rng.choice(X.shape[0], size=sample_size, replace=False)
        X, labels = X[idx], labels[idx]

    coords = PCA(n_components=2, random_state=seed).fit_transform(X)
    fig, ax = plt.subplots(figsize=(7, 6))
    scatter = ax.scatter(
        coords[:, 0], coords[:, 1], c=labels, cmap="tab10", s=6, alpha=0.6
    )
    legend = ax.legend(*scatter.legend_elements(), title="cluster", loc="best")
    ax.add_artist(legend)
    ax.set_title("Cluster assignments (PCA 2D projection)")
    ax.set_xlabel("PC 1")
    ax.set_ylabel("PC 2")
    fig.tight_layout()
    return fig


def profile_clusters(
    df: pd.DataFrame,
    labels: np.ndarray,
    feature_cols: Sequence[str],
    top_features: int = 5,
) -> pd.DataFrame:
    """Per-cluster summary: size, mean Amount, and top discriminating features."""
    profiled = df[list(feature_cols)].copy()
    profiled["cluster"] = labels

    summary = profiled.groupby("cluster").agg(
        size=("Amount", "size"),
        amount_mean=("Amount", "mean"),
        amount_median=("Amount", "median"),
    )

    means = profiled.groupby("cluster")[list(feature_cols)].mean()
    global_mean = profiled[list(feature_cols)].mean()
    deviation = (means - global_mean).abs()

    summary["top_features"] = [
        ", ".join(deviation.loc[c].sort_values(ascending=False).head(top_features).index)
        for c in summary.index
    ]
    return summary
