"""Training loops: sklearn fit-wrappers + PyTorch trainer with early stopping."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from torch.utils.data import DataLoader, TensorDataset

from .config import (
    CV_SPLITS,
    MLP,
    RANDOMSEARCH_N_ITER,
    RANDOM_SEED,
)
from .models import FraudMLP, get_device


def fit_with_random_search(
    pipeline: Pipeline,
    param_distributions: dict,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_iter: int = RANDOMSEARCH_N_ITER,
    scoring: str = "f1",
    cv: int = CV_SPLITS,
    seed: int = RANDOM_SEED,
) -> RandomizedSearchCV:
    """Hyper-parameter search with stratified CV. Returns the fitted search object."""
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=seed)
    search = RandomizedSearchCV(
        pipeline,
        param_distributions=param_distributions,
        n_iter=n_iter,
        scoring=scoring,
        cv=skf,
        n_jobs=-1,
        random_state=seed,
        refit=True,
        verbose=1,
    )
    search.fit(X_train, y_train)
    return search


@dataclass
class MLPTrainingHistory:
    """Per-epoch training history for plotting / debugging."""

    train_loss: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    val_f1: list[float] = field(default_factory=list)
    best_epoch: int = -1
    best_val_f1: float = -1.0


def _make_loader(
    X: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    ds = TensorDataset(
        torch.tensor(X, dtype=torch.float32),
        torch.tensor(y, dtype=torch.float32),
    )
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )


@torch.no_grad()
def _evaluate_mlp(
    model: nn.Module,
    loader: Iterable,
    loss_fn: nn.Module,
    device: torch.device,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Return (avg_loss, y_true, y_pred_prob)."""
    model.eval()
    losses, ys, probs = [], [], []
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        loss = loss_fn(logits, yb)
        losses.append(loss.item() * xb.size(0))
        ys.append(yb.cpu().numpy())
        probs.append(torch.sigmoid(logits).cpu().numpy())
    n = sum(len(y) for y in ys)
    return (
        float(np.sum(losses) / n),
        np.concatenate(ys),
        np.concatenate(probs),
    )


def train_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    input_dim: int,
    seed: int = RANDOM_SEED,
) -> tuple[FraudMLP, MLPTrainingHistory]:
    """Train the FraudMLP with early stopping on validation F1.

    A small (10%) validation slice is held out from the training data for
    early-stopping; the final test set is never touched here.
    """
    from sklearn.metrics import f1_score

    device = get_device()
    print(f"  device: {device}")

    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train,
        y_train,
        test_size=MLP["val_size"],
        stratify=y_train,
        random_state=seed,
    )

    train_loader = _make_loader(X_tr, y_tr, MLP["batch_size"], shuffle=True)
    val_loader = _make_loader(X_val, y_val, MLP["batch_size"], shuffle=False)

    model = FraudMLP(input_dim=input_dim).to(device)
    optim = torch.optim.Adam(
        model.parameters(), lr=MLP["lr"], weight_decay=MLP["weight_decay"]
    )
    loss_fn = nn.BCEWithLogitsLoss()

    history = MLPTrainingHistory()
    best_state: dict | None = None
    stale = 0

    for epoch in range(1, MLP["max_epochs"] + 1):
        model.train()
        running, seen = 0.0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optim.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            optim.step()
            running += loss.item() * xb.size(0)
            seen += xb.size(0)
        train_loss = running / seen

        val_loss, y_true, y_prob = _evaluate_mlp(model, val_loader, loss_fn, device)
        val_pred = (y_prob >= 0.5).astype(int)
        val_f1 = f1_score(y_true, val_pred)

        history.train_loss.append(train_loss)
        history.val_loss.append(val_loss)
        history.val_f1.append(val_f1)

        improved = val_f1 > history.best_val_f1
        if improved:
            history.best_val_f1 = val_f1
            history.best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1

        print(
            f"  epoch {epoch:>2}  "
            f"train_loss={train_loss:.4f}  "
            f"val_loss={val_loss:.4f}  "
            f"val_f1={val_f1:.4f}"
            f"{'  *' if improved else ''}"
        )

        if stale >= MLP["patience"]:
            print(f"  early-stopping after epoch {epoch} (no improvement for {stale})")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


@torch.no_grad()
def predict_mlp(
    model: FraudMLP,
    X: np.ndarray,
    batch_size: int = MLP["batch_size"],
) -> np.ndarray:
    """Return predicted probabilities."""
    device = get_device()
    model.to(device).eval()
    loader = DataLoader(
        TensorDataset(torch.tensor(X, dtype=torch.float32)),
        batch_size=batch_size,
        shuffle=False,
    )
    probs = []
    for (xb,) in loader:
        probs.append(torch.sigmoid(model(xb.to(device))).cpu().numpy())
    return np.concatenate(probs)
