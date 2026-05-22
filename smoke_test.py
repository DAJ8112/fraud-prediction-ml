"""Quick end-to-end smoke test on a 20K subsample.

Verifies every module wires up correctly and that all four models clear the
≥90% accuracy bar even on a small sample. Full-data training is for Colab.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src import config
from src.clustering import fit_final_kmeans, sweep_k
from src.data_loader import describe, load_data, split_features_target, stratified_split
from src.evaluate import compute_metrics, metrics_table, print_classification_report
from src.models import make_logreg_pipeline, make_random_forest_pipeline, make_xgboost_pipeline
from src.train import predict_mlp, train_mlp
from src.utils import set_seed, timed


def main(sample_n: int = 20_000) -> None:
    set_seed(config.RANDOM_SEED)

    print("=" * 60)
    print(f"SMOKE TEST  (n={sample_n})")
    print("=" * 60)

    df = load_data()
    print("describe:", describe(df))

    df = df.sample(n=sample_n, random_state=config.RANDOM_SEED).reset_index(drop=True)
    X, y = split_features_target(df)
    X_train, X_test, y_train, y_test = stratified_split(X, y)
    print(f"train {X_train.shape}  test {X_test.shape}")

    # --- clustering --------------------------------------------------------
    print("\n[clustering]")
    legit = X_train[y_train == 0].copy()
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(legit[["Amount"]])
    legit_scaled = legit.copy()
    legit_scaled["Amount"] = scaler.transform(legit[["Amount"]])

    with timed("K sweep"):
        sweep = sweep_k(legit_scaled.to_numpy(), k_values=range(2, 6))
    k = sweep.best_k()
    print(f"chosen K = {k}")
    km = fit_final_kmeans(legit_scaled.to_numpy(), k)

    def assign(df_features):
        scaled = df_features.copy()
        scaled["Amount"] = scaler.transform(df_features[["Amount"]])
        return km.predict(scaled.to_numpy())

    train_clusters = assign(X_train)
    test_clusters = assign(X_test)
    cdt = pd.get_dummies(
        pd.Series(train_clusters, index=X_train.index, name="cluster"),
        prefix="cluster",
        dtype=float,
    )
    cds = pd.get_dummies(
        pd.Series(test_clusters, index=X_test.index, name="cluster"),
        prefix="cluster",
        dtype=float,
    ).reindex(columns=cdt.columns, fill_value=0.0)
    X_train_aug = pd.concat([X_train, cdt], axis=1)
    X_test_aug = pd.concat([X_test, cds], axis=1)
    print(f"augmented shape: {X_train_aug.shape}")

    records = []

    # --- logreg ------------------------------------------------------------
    print("\n[LogReg]")
    with timed("LogReg fit") as t:
        lr = make_logreg_pipeline()
        lr.fit(X_train_aug, y_train)
    lr_prob = lr.predict_proba(X_test_aug)[:, 1]
    lr_pred = (lr_prob >= 0.5).astype(int)
    records.append(
        compute_metrics("LogReg", y_test.values, lr_pred, lr_prob, t["seconds"])
    )
    print_classification_report("LogReg", y_test.values, lr_pred)

    # --- random forest -----------------------------------------------------
    print("\n[RandomForest]")
    with timed("RF fit") as t:
        rf = make_random_forest_pipeline()
        rf.fit(X_train_aug, y_train)
    rf_prob = rf.predict_proba(X_test_aug)[:, 1]
    rf_pred = (rf_prob >= 0.5).astype(int)
    records.append(
        compute_metrics("RandomForest", y_test.values, rf_pred, rf_prob, t["seconds"])
    )
    print_classification_report("RF", y_test.values, rf_pred)

    # --- MLP ---------------------------------------------------------------
    print("\n[MLP]")
    from sklearn.preprocessing import StandardScaler as SS

    scaler_mlp = SS().fit(X_train_aug[["Amount"]])
    Xtm = X_train_aug.copy()
    Xtsm = X_test_aug.copy()
    Xtm["Amount"] = scaler_mlp.transform(X_train_aug[["Amount"]])
    Xtsm["Amount"] = scaler_mlp.transform(X_test_aug[["Amount"]])
    Xtm_np = Xtm.to_numpy(dtype=np.float32)
    Xtsm_np = Xtsm.to_numpy(dtype=np.float32)
    with timed("MLP train") as t:
        mlp, _ = train_mlp(Xtm_np, y_train.values.astype(np.float32), input_dim=Xtm_np.shape[1])
    mlp_prob = predict_mlp(mlp, Xtsm_np)
    mlp_pred = (mlp_prob >= 0.5).astype(int)
    records.append(
        compute_metrics("MLP", y_test.values, mlp_pred, mlp_prob, t["seconds"])
    )
    print_classification_report("MLP", y_test.values, mlp_pred)

    # --- xgboost -----------------------------------------------------------
    print("\n[XGBoost]")
    with timed("XGB fit") as t:
        xgb = make_xgboost_pipeline()
        xgb.fit(X_train_aug, y_train)
    xgb_prob = xgb.predict_proba(X_test_aug)[:, 1]
    xgb_pred = (xgb_prob >= 0.5).astype(int)
    records.append(
        compute_metrics("XGBoost", y_test.values, xgb_pred, xgb_prob, t["seconds"])
    )
    print_classification_report("XGB", y_test.values, xgb_pred)

    # --- table -------------------------------------------------------------
    table = metrics_table(records)
    print("\n=== SUMMARY ===")
    print(table.to_string(index=False))

    failures = [r.model for r in records if r.accuracy < 0.90]
    if failures:
        raise SystemExit(f"FAIL: models below 90% accuracy: {failures}")
    print("\nALL MODELS ABOVE 90% ACCURACY  -- OK")


if __name__ == "__main__":
    main()
