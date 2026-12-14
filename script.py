"""
ITCE481 (Applied Machine Learning, University of Bahrain) course project:
Bitcoin ransomware detection.

Authors:
    Mohammed Rabeea
    Mohamed Fadhel

Final model: soft-voting blend of two XGBoost pipelines (one algorithm).
    Model A (campaign):  TargetEncoder on the exact amount + 26 base features -> XGBoost
    Model B (roundness): 33 rich amount-roundness features                    -> XGBoost

The blend is wrapped in TunedThresholdClassifierCV, which picks the decision
threshold with the best class-1 F1 (inner 5-fold CV). GridSearchCV tunes Model A's
max_depth and learning_rate and the blend weights (outer 5-fold CV, class-1 F1).
All tuning uses the 80% training set only. The 20% test set is used once at the end.

Run (with bitcoinheist_20k_sample.csv in the same folder; see README.md):
    pip install -r requirements.txt
    python script.py

Outputs: printed results, plus confusion_matrix.png and threshold_curve.png.
"""

import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save figures to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, average_precision_score,
                             classification_report, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold, TunedThresholdClassifierCV,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import TargetEncoder
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent  # folder that contains this script
start_time = time.time()


# =============================================================================
# 1. Load the dataset
# =============================================================================
df = pd.read_csv(HERE / "bitcoinheist_20k_sample.csv")
print("Shape:", df.shape)
print(df["label"].value_counts().to_string(), "\n")

X = df.drop(columns="label").copy()  # the 8 original features
y = df["label"].astype(int)


# =============================================================================
# 2. Feature engineering (row by row only, so it cannot leak test information)
# =============================================================================
# ---- calendar and round-amount features
btc = X["income"] / 1e8  # satoshi to BTC
X["day_sin"] = np.sin(2 * np.pi * X["day"] / 365.25)
X["day_cos"] = np.cos(2 * np.pi * X["day"] / 365.25)
X["year_day"] = X["year"] * 366 + X["day"]

X["round_btc_001"] = (np.abs(btc / 0.01 - np.round(btc / 0.01)) < 1e-7).astype("int8")
X["round_btc_01"] = (np.abs(btc / 0.1 - np.round(btc / 0.1)) < 1e-7).astype("int8")
X["round_btc_1"] = (np.abs(btc / 1.0 - np.round(btc / 1.0)) < 1e-7).astype("int8")
X["round_btc_10"] = (np.abs(btc / 10.0 - np.round(btc / 10.0)) < 1e-7).astype("int8")

# ---- trailing zeros of the amount in satoshi
amount_text = X["income"].round().astype("int64").astype(str)
X["trailing_zeros"] = (amount_text.str.len() - amount_text.str.rstrip("0").str.len()).astype("int8")

# ---- graph ratios
X["loop_ratio"] = X["looped"] / (X["count"] + 1.0)
X["nonloop_count"] = X["count"] - X["looped"]
X["income_per_count"] = X["income"] / (X["count"] + 1.0)
X["income_per_neighbor"] = X["income"] / (X["neighbors"] + 1.0)
X["count_per_neighbor"] = X["count"] / (X["neighbors"] + 1.0)
X["loop_per_neighbor"] = X["looped"] / (X["neighbors"] + 1.0)
X["is_looped"] = (X["looped"] > 0).astype("int8")

# ---- weekday features
dates = pd.to_datetime(X["year"].astype(str) + "-01-01") + pd.to_timedelta(X["day"] - 1, unit="D")
X["weekday"] = dates.dt.day_of_week.values
X["is_weekend"] = (X["weekday"] >= 5).astype("int8")
X["days_since_genesis"] = (dates - pd.Timestamp("2009-01-03")).dt.days.values

base_columns = list(X.columns)
print("Base features:", len(base_columns))

# ---- rich roundness features (Model B only)
amount = X["income"].round().astype("int64")
n_digits = amount_text.str.len()

X["sig_digits"] = n_digits - X["trailing_zeros"]
X["tz_frac"] = X["trailing_zeros"] / n_digits
X["lead2"] = amount_text.str[:2].astype(int)
X["mantissa"] = amount / 10.0 ** (n_digits - 1)
X["near_round_2"] = np.log10(np.abs(amount - np.round(amount / 10.0 ** (n_digits - 2)) * 10.0 ** (n_digits - 2)) / amount + 1e-9)
X["near_round_3"] = np.log10(np.abs(amount - np.round(amount / 10.0 ** (n_digits - 3)) * 10.0 ** (n_digits - 3)) / amount + 1e-9)
X["near_round_4"] = np.log10(np.abs(amount - np.round(amount / 10.0 ** (n_digits - 4)) * 10.0 ** (n_digits - 4)) / amount + 1e-9)

rich_columns = list(X.columns)
print("Rich features:", len(rich_columns))

# ---- the exact amount as a category, encoded inside Model A's pipeline
X["amount_key"] = amount_text


# =============================================================================
# 3. Train/test split (80/20, stratified)
# =============================================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print("\nTraining samples:", len(X_train), "  ransomware:", int(y_train.sum()))
print("Testing samples: ", len(X_test), "  ransomware:", int(y_test.sum()), "\n")


# =============================================================================
# 4. The two XGBoost pipelines
# =============================================================================
# Starting values from an earlier RandomizedSearchCV (class-1 F1, training CV only).
# Model A's max_depth and learning_rate are tuned again by GridSearchCV below.
xgb_params = {
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "tree_method": "hist",
    "n_estimators": 494,
    "learning_rate": 0.03,
    "max_depth": 6,
    "min_child_weight": 4.981420411397356,
    "subsample": 0.6336061374329539,
    "colsample_bytree": 0.8995864885920386,
    "gamma": 0.5,
    "reg_alpha": 1.0,
    "reg_lambda": 1.0,
    "scale_pos_weight": 1.5,
    "max_bin": 512,
    "random_state": 42,
    "n_jobs": 1,  # single thread: with subsampling, results depend on the thread count
}

# Model A: TargetEncoder (built-in cross-fitting) on the exact amount + 26 base features
model_a = Pipeline([
    ("campaign", ColumnTransformer([
        ("target_encoder", TargetEncoder(target_type="binary", cv=5, shuffle=True, random_state=0), ["amount_key"]),
        ("keep", "passthrough", base_columns),
    ])),
    ("clf", XGBClassifier(**xgb_params)),
])

# Model B: the 33 rich roundness features (amount_key is dropped)
model_b = Pipeline([
    ("select", ColumnTransformer([
        ("keep", "passthrough", rich_columns),
    ])),
    ("clf", XGBClassifier(**xgb_params)),
])


# =============================================================================
# 5. Soft-voting blend: p = w * A + (1 - w) * B
# =============================================================================
blend = VotingClassifier(
    estimators=[("model_a", model_a), ("model_b", model_b)],
    voting="soft",
    weights=[0.7, 0.3],
)


# =============================================================================
# 6. GridSearchCV (outer 5-fold) with the threshold tuned inside (inner 5-fold)
# =============================================================================
threshold_model = TunedThresholdClassifierCV(
    estimator=blend,
    scoring="f1",
    cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
    store_cv_results=True,
)

param_grid = {
    "estimator__model_a__clf__max_depth": [3, 4, 5, 6, 12, 14],
    "estimator__model_a__clf__learning_rate": [0.01, 0.02, 0.03, 0.04, 0.05],
    "estimator__weights": [[0.7, 0.3], [0.5, 0.5]],
}

grid = GridSearchCV(
    estimator=threshold_model,
    param_grid=param_grid,
    scoring="f1",
    cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
    n_jobs=4,  # 4 candidates in parallel (fits in 8 GB of RAM)
    refit=True,
)

print("GridSearchCV: 60 candidates x 5 outer folds (each with 5-fold threshold tuning) ...")
grid.fit(X_train, y_train)

print("Best parameters:", grid.best_params_)
print("Best cross-validated F1 (train):", round(grid.best_score_, 4))

cv_table = pd.DataFrame(grid.cv_results_).sort_values("rank_test_score")
print("\nTop 3 candidates (mean / std of outer 5-fold class-1 F1):")
for _, row in cv_table.head(3).iterrows():
    print(f"  #{row['rank_test_score']}: {row['mean_test_score']:.4f} +/- {row['std_test_score']:.4f}  {row['params']}")

final_model = grid.best_estimator_
print("\nChosen threshold:             ", round(final_model.best_threshold_, 4))
print("Inner-CV F1 at that threshold:", round(final_model.best_score_, 4))

# F1 against threshold (training cross-validation of the final model)
plt.figure(figsize=(7, 4))
plt.plot(final_model.cv_results_["thresholds"], final_model.cv_results_["scores"],
         label="CV F1 (class 1)", color="red")
plt.axvline(final_model.best_threshold_, color="black", linestyle="--",
            label=f"Chosen threshold = {final_model.best_threshold_:.3f}")
plt.xlabel("Threshold")
plt.ylabel("F1-score")
plt.title("Training cross-validation F1 vs threshold")
plt.grid()
plt.legend()
plt.tight_layout()
plt.savefig(HERE / "threshold_curve.png", dpi=150)
plt.close()


# =============================================================================
# 7. Evaluation on the test set (used once)
# =============================================================================
y_pred = final_model.predict(X_test)
y_proba = final_model.predict_proba(X_test)[:, 1]

print("\n" + "=" * 60)
print("FINAL RESULTS ON THE HELD-OUT 20% TEST SET")
print("=" * 60)
print("Classification Report:\n", classification_report(y_test, y_pred, digits=4))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print(f"Accuracy:            {accuracy_score(y_test, y_pred):.4f}")
print(f"Precision (class 1): {precision_score(y_test, y_pred):.4f}")
print(f"Recall (class 1):    {recall_score(y_test, y_pred):.4f}")
print(f"F1-score (class 1):  {f1_score(y_test, y_pred):.4f}")
print(f"Average precision:   {average_precision_score(y_test, y_proba):.4f}")

ConfusionMatrixDisplay.from_predictions(y_test, y_pred, cmap="Blues",
                                        display_labels=["non-ransomware (0)", "ransomware (1)"])
plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig(HERE / "confusion_matrix.png", dpi=150)
plt.close()

print("\nSaved confusion_matrix.png and threshold_curve.png")
print(f"Total runtime: {(time.time() - start_time) / 60:.1f} minutes")