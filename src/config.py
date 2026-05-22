"""Central configuration for the segmentation and fraud-detection pipeline.

All paths, seeds, and model hyper-parameters live here so the rest of the code
can stay declarative.
"""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
DATA_PATH: Path = PROJECT_ROOT / "data" / "creditcard_2023.csv"
FIGURES_DIR: Path = PROJECT_ROOT / "outputs" / "figures"
MODELS_DIR: Path = PROJECT_ROOT / "outputs" / "models"

for _d in (FIGURES_DIR, MODELS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

RANDOM_SEED: int = 42
TEST_SIZE: float = 0.20

TARGET_COL: str = "Class"
ID_COL: str = "id"
AMOUNT_COL: str = "Amount"
V_COLS: list[str] = [f"V{i}" for i in range(1, 29)]
FEATURE_COLS: list[str] = V_COLS + [AMOUNT_COL]

CLUSTERING = {
    "k_range": range(2, 11),
    "kselect_sample_size": 50_000,
    "silhouette_sample_size": 10_000,
    "n_init": 10,
    "max_iter": 300,
}

LOGREG_GRID = {
    "classifier__C": [0.01, 0.1, 1.0, 10.0],
}

RF_PARAM_DIST = {
    "classifier__n_estimators": [100, 200, 300],
    "classifier__max_depth": [None, 10, 20, 30],
    "classifier__min_samples_leaf": [1, 2, 5],
    "classifier__max_features": ["sqrt", "log2"],
}

XGB_PARAMS = {
    "n_estimators": 400,
    "max_depth": 6,
    "learning_rate": 0.1,
    "subsample": 0.9,
    "colsample_bytree": 0.9,
    "tree_method": "hist",
    "eval_metric": "logloss",
}

MLP = {
    "hidden_dims": (128, 64, 32),
    "dropout": (0.3, 0.2, 0.0),
    "lr": 1e-3,
    "weight_decay": 1e-5,
    "batch_size": 1024,
    "max_epochs": 30,
    "patience": 5,
    "val_size": 0.1,
}

CV_SPLITS: int = 5
RANDOMSEARCH_N_ITER: int = 12
