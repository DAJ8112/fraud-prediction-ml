# Customer Segmentation & Fraud Detection

End-to-end ML pipeline for the Nomiso technical assessment: cluster transactions
into behavioral segments and detect fraudulent transactions using a two-stage
architecture (Logistic Regression / Random Forest → PyTorch MLP), with XGBoost
as an additional strong baseline.

## Dataset

[Credit Card Fraud Detection Dataset 2023](https://www.kaggle.com/datasets/nelgiriyewithana/credit-card-fraud-detection-dataset-2023)
— 568,630 transactions × 31 columns, perfectly balanced 50/50 between fraud and
legitimate. Place the CSV at `data/creditcard_2023.csv`.

## Project Layout

```
.
├── data/creditcard_2023.csv
├── notebooks/01_segmentation_and_fraud.ipynb   # narrative end-to-end
├── src/
│   ├── config.py            # paths, seeds, hyperparams
│   ├── data_loader.py       # load + stratified split
│   ├── preprocess.py        # Amount scaling
│   ├── clustering.py        # KMeans + K-selection metrics
│   ├── models.py            # LR, RF, XGB, PyTorch MLP
│   ├── train.py             # sklearn + PyTorch training loops
│   ├── evaluate.py          # P/R/F1/ROC-AUC/PR-AUC + plots
│   └── utils.py             # seeding, plotting helpers
└── outputs/
    ├── figures/             # all generated plots
    └── models/              # saved model artefacts
```

## How to Run

```bash
# 1. Install
pip install -r requirements.txt

# 2. Launch the notebook
jupyter notebook notebooks/01_segmentation_and_fraud.ipynb
# Run all cells top-to-bottom.

# 3. (Optional) Smoke-test end-to-end via nbconvert
jupyter nbconvert --to notebook --execute \
    notebooks/01_segmentation_and_fraud.ipynb \
    --output ../outputs/01_executed.ipynb
```

## Pipeline Summary

1. **Preprocessing** – drop `id`, stratified 80/20 split, scale `Amount` only
   (`V1`–`V28` are PCA-standardized).
2. **Clustering** – KMeans on legitimate transactions, K chosen by
   Elbow / Silhouette / Davies-Bouldin agreement.
3. **Stage 1** – Logistic Regression + Random Forest, tuned via stratified
   K-fold CV.
4. **Stage 2** – PyTorch MLP (128→64→32→1) with BatchNorm + Dropout,
   early-stopping on val-F1.
5. **Bonus** – XGBoost baseline for comparison.
6. **Evaluation** – Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, confusion
   matrices, ROC/PR overlays.

## Reproducibility

All seeds (numpy, sklearn, torch) flow from `RANDOM_SEED` in
[src/config.py](src/config.py). The notebook is deterministic to within
~0.5% across runs.

## Notes on Framing

- The dataset has no `customer_id` column. "Customer segmentation" is therefore
  implemented as **transaction-behavior segmentation** — each row is treated as
  a behavioral fingerprint.
- The 50/50 class balance is synthetic; real-world fraud rates are ~0.1–0.2%.
  Accuracy is easy here, so the honest signals are **Precision, Recall, F1,
  and PR-AUC**, which are emphasized throughout.
