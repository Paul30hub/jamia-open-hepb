"""
Binary classification pipeline: inactive_carrier
Models: TabPFNv2 and TabICLv2
Python equivalent of the R (tidymodels) pipeline.
"""

# ─────────────────────────────────────────────
# 0. IMPORTS
# ─────────────────────────────────────────────

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings("ignore")

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    f1_score, average_precision_score
)
from sklearn.base import clone

from scipy.stats import qmc

import tabpfn

from tabpfn import TabPFNClassifier
from tabpfn.model_loading import resolve_model_path

print(tabpfn.__version__)                        # 2.2.1
path, model_dir, name, which = resolve_model_path(None, "classifier", "v2")
print(path)                                      # Full checkpoint path
print(path.exists())                             # True

from importlib.metadata import version
from tabicl import TabICLClassifier

print(version("tabicl"))  #2.2.1
print(TabICLClassifier().get_params()["checkpoint_version"]) #tabicl-classifier-v2-20260212.ckpt

import shap
import pyreadr
import joblib


# ─────────────────────────────────────────────
# 1. DATA LOADING
# ─────────────────────────────────────────────

df = pd.read_excel(
    "C:/Users/Paul/Documents/Dossier_hepaviralgo/df_final_porteur_inactif.xlsx"
)

train_ids = pyreadr.read_r(
    "C:/Users/Paul/Documents/Dossier_hepaviralgo/MAJ_codes/num_enq_train_sain.rds"
)[None]

test_ids = pyreadr.read_r(
    "C:/Users/Paul/Documents/Dossier_hepaviralgo/MAJ_codes/num_enq_test_sain.rds"
)[None]

TARGET = "porteur_inactif"


# ─────────────────────────────────────────────
# 2. TRAIN/TEST SPLIT
# ─────────────────────────────────────────────

train_df = df.merge(
    train_ids, on="NUM_ENQ", how="inner"
).drop(columns=["NUM_ENQ"])

# Convert outcome to integer (equivalent to factor levels/labels)
train_df["porteur_inactif"] = train_df["porteur_inactif"].astype(int)

# Categorical variables
train_df["sexe_homme"] = train_df["sexe_homme"].astype("category")

# Clean column names (equivalent to make.names)
train_df.columns = (
    train_df.columns
    .str.replace(r"[^\w]", "_", regex=True)
)


test_df = df.merge(
    test_ids, on="NUM_ENQ", how="inner"
).drop(columns=["NUM_ENQ"])

test_df["porteur_inactif"] = test_df["porteur_inactif"].astype(int)
test_df["sexe_homme"] = test_df["sexe_homme"].astype("category")

test_df.columns = (
    test_df.columns
    .str.replace(r"[^\w]", "_", regex=True)
)


# ─────────────────────────────────────────────
# 3. MINIMAL PREPROCESSING
#    (adapted to TabPFN / TabICL — no normalization
#    or feature filtering)
# ─────────────────────────────────────────────

def preprocess(train_df, test_df, target=TARGET):
    """
    Minimal preprocessing:
      1. Separate predictors (X) and outcome (y).
      2. Retain all original predictor variables without feature filtering,
         normalization, centering, or scaling.
    """

    X_train = train_df.drop(columns=[target]).copy()
    X_test  = test_df.drop(columns=[target]).copy()

    y_train = train_df[target].values
    y_test  = test_df[target].values

    feature_names = X_train.columns.tolist()

    print(f"  → All original features retained: {len(feature_names)}")
    print(f"  → Shape X_train={X_train.shape}, X_test={X_test.shape}")

    return X_train.values, X_test.values, y_train, y_test, feature_names


print("\n=== Preprocessing ===")

X_train, X_test, y_train, y_test, feature_names = preprocess(
    train_df, test_df
)


# Class imbalance ratio (for reference and naive Brier score)
n0 = np.sum(y_train == 0)
n1 = np.sum(y_train == 1)

print(
    f"\nClass imbalance: n0={n0}, n1={n1}, "
    f"ratio n0/n1={n0/n1:.2f}"
)


# ─────────────────────────────────────────────
# 4. CROSS-VALIDATION — 5 FOLDS × 3 REPETITIONS
#    Equivalent to vfold_cv(v=5, repeats=3, strata=porteur_inactif)
# ─────────────────────────────────────────────

CV_FOLDS = 5
CV_REPEATS = 3
N_TRIALS = 30  # Optuna trials per model


def make_cv_splits(
    X, y,
    n_splits=CV_FOLDS,
    n_repeats=CV_REPEATS,
    random_state=123
):
    splits = []

    for rep in range(n_repeats):

        skf = StratifiedKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=random_state + rep
        )

        for train_idx, val_idx in skf.split(X, y):
            splits.append((train_idx, val_idx))

    return splits


cv_splits = make_cv_splits(X_train, y_train)

print(
    f"\nCV: {len(cv_splits)} splits "
    f"({CV_FOLDS} folds × {CV_REPEATS} repetitions)"
)


def cv_prauc(model, X, y, splits):
    """Compute mean PR-AUC (average precision) across CV splits."""

    scores = []

    for train_idx, val_idx in splits:

        m = clone(model)

        m.fit(X[train_idx], y[train_idx])

        probs = m.predict_proba(X[val_idx])[:, 1]

        scores.append(
            average_precision_score(y[val_idx], probs)
        )

    return np.mean(scores)


# ─────────────────────────────────────────────
# 5. SHARED LATIN HYPERCUBE SAMPLING — TABPFN / TABICL
# ─────────────────────────────────────────────

# Generate 30 shared hyperparameter configurations using LHS

lhs_sampler = qmc.LatinHypercube(d=2, seed=123)

lhs_samples = lhs_sampler.random(n=N_TRIALS)

lhs_configs = []

for sample in lhs_samples:

    params = {
        "n_estimators": min(int(sample[0] * 16) + 1, 16),
        "softmax_temperature": 0.5 + sample[1] * 1.5
    }

    lhs_configs.append(params)


# ─────────────────────────────────────────────
# 6. HYPERPARAMETER TUNING — TABPFN
# ─────────────────────────────────────────────

print("\n=== TabPFN tuning (Latin Hypercube Sampling) ===")

results_tabpfn = []

for i, params in enumerate(lhs_configs):

    model = TabPFNClassifier(
        **params,
        device="cuda",
        ignore_pretraining_limits=True
    )

    score = cv_prauc(
        model, X_train, y_train, cv_splits
    )

    results_tabpfn.append({
        **params,
        "mean_cv_prauc": score
    })

    print(f"Trial {i+1}/{N_TRIALS} - PR-AUC: {score:.4f}")


best_result_tabpfn = max(
    results_tabpfn,
    key=lambda x: x["mean_cv_prauc"]
)

best_params_tabpfn = {
    "n_estimators": best_result_tabpfn["n_estimators"],
    "softmax_temperature": best_result_tabpfn["softmax_temperature"]
}

print(f"Best TabPFN parameters: {best_params_tabpfn}")

print(
    f"Best CV PR-AUC: "
    f"{best_result_tabpfn['mean_cv_prauc']:.4f}"
)


# ─────────────────────────────────────────────
# 7. HYPERPARAMETER TUNING — TABICL
# ─────────────────────────────────────────────

print("\n=== TabICL tuning (Latin Hypercube Sampling) ===")

results_tabicl = []

for i, params in enumerate(lhs_configs):

    model = TabICLClassifier(
        **params,
        device="cuda"
    )

    score = cv_prauc(
        model, X_train, y_train, cv_splits
    )

    results_tabicl.append({
        **params,
        "mean_cv_prauc": score
    })

    print(f"Trial {i+1}/{N_TRIALS} - PR-AUC: {score:.4f}")


best_result_tabicl = max(
    results_tabicl,
    key=lambda x: x["mean_cv_prauc"]
)

best_params_tabicl = {
    "n_estimators": best_result_tabicl["n_estimators"],
    "softmax_temperature": best_result_tabicl["softmax_temperature"]
}

print(f"Best TabICL parameters: {best_params_tabicl}")

print(
    f"Best CV PR-AUC: "
    f"{best_result_tabicl['mean_cv_prauc']:.4f}"
)


# ─────────────────────────────────────────────
# 8. FINAL MODEL FITTING ON THE FULL TRAINING SET
#    Equivalent to finalize_workflow() %>% fit()
# ─────────────────────────────────────────────

print("\n=== Final model fitting on the full training set ===")

final_tabpfn = TabPFNClassifier(
    **best_params_tabpfn,
    device="cuda",
    ignore_pretraining_limits=True
)

final_tabpfn.fit(X_train, y_train)

print("TabPFN fitted.")


final_tabicl = TabICLClassifier(
    **best_params_tabicl,
    device="cuda"
)

final_tabicl.fit(X_train, y_train)

print("TabICL fitted.")


# ─────────────────────────────────────────────
# 9. PROBABILITY THRESHOLD OPTIMIZATION
#    Based on out-of-fold (OOF) predictions on the training set
#    Equivalent to threshold_perf() in R
# ─────────────────────────────────────────────

print("\n=== Probability threshold optimization (OOF) ===")


def get_oof_probs(model_class, params, X, y, splits):
    """Generate out-of-fold predictions on the training set."""

    oof_probs = np.zeros(len(y))

    for train_idx, val_idx in splits:

        m = model_class(**params)

        m.fit(X[train_idx], y[train_idx])

        oof_probs[val_idx] = m.predict_proba(X[val_idx])[:, 1]

    return oof_probs


def find_best_threshold(
    probs,
    truths,
    thresholds=np.arange(0.01, 0.99, 0.01)
):
    """
    Find the probability threshold maximizing the F1-score.
    Equivalent to threshold_perf() followed by arrange(desc(.estimate)).
    """

    results = []

    for t in thresholds:

        preds = (probs >= t).astype(int)

        f1 = f1_score(
            truths,
            preds,
            pos_label=1,
            zero_division=0
        )

        results.append((t, f1))

    results_df = pd.DataFrame(
        results,
        columns=["threshold", "f1"]
    ).sort_values("f1", ascending=False)

    best = results_df.iloc[0]

    return best["threshold"], best["f1"], results_df


print("Computing OOF probabilities — TabPFN...")

oof_probs_tabpfn = get_oof_probs(
    TabPFNClassifier,
    {**best_params_tabpfn, "device": "cuda"},
    X_train,
    y_train,
    cv_splits
)

seuil_tabpfn, f1_oof_tabpfn, thresh_df_tabpfn = find_best_threshold(
    oof_probs_tabpfn,
    y_train
)

print(
    f"  Optimal TabPFN threshold: {seuil_tabpfn:.2f} "
    f"(OOF F1 = {f1_oof_tabpfn:.4f})"
)


print("Computing OOF probabilities — TabICL...")

oof_probs_tabicl = get_oof_probs(
    TabICLClassifier,
    {**best_params_tabicl, "device": "cuda"},
    X_train,
    y_train,
    cv_splits
)

seuil_tabicl, f1_oof_tabicl, thresh_df_tabicl = find_best_threshold(
    oof_probs_tabicl,
    y_train
)

print(
    f"  Optimal TabICL threshold: {seuil_tabicl:.2f} "
    f"(OOF F1 = {f1_oof_tabicl:.4f})"
)


# Optimal thresholds: TabPFN = 0.32 ; TabICL = 0.35

# joblib.dump(
#     final_tabpfn,
#     "C:/Users/Paul/Documents/Dossier_hepaviralgo/final_tabpfn_porteur_inactif.pkl"
# )

# joblib.dump(
#     final_tabicl,
#     "C:/Users/Paul/Documents/Dossier_hepaviralgo/final_tabicl_porteur_inactif.pkl"
# )


final_tabpfn = joblib.load(
    "C:/Users/Paul/Documents/Dossier_hepaviralgo/final_tabpfn_porteur_inactif.pkl"
)

final_tabicl = joblib.load(
    "C:/Users/Paul/Documents/Dossier_hepaviralgo/final_tabicl_porteur_inactif.pkl"
)


# ─────────────────────────────────────────────
# FINAL PREDICTIONS ON THE COMPLETE TEST SET
# ─────────────────────────────────────────────

prob_tabpfn = final_tabpfn.predict_proba(X_test)[:, 1]

prob_tabicl = final_tabicl.predict_proba(X_test)[:, 1]


# ─────────────────────────────────────────────
# EXPORT PREDICTED PROBABILITIES FOR R
# ─────────────────────────────────────────────

# Retrieve true test set labels

y_test_series = pd.Series(
    y_test,
    name="porteur_inactif"
)


# Export predicted probabilities and true labels to CSV

pd.DataFrame({
    "porteur_inactif": y_test,  # 0/1
    ".pred_yes_tabpfn": prob_tabpfn,
    ".pred_yes_tabicl": prob_tabicl
}).to_csv(
    "C:/Users/Paul/Documents/Dossier_hepaviralgo/pred_test_python_models_porteur_inactif.csv",
    index=False
)


# ─────────────────────────────────────────────
# 10. SHAP VALUES
# ─────────────────────────────────────────────

def shap_permutation_analysis(
    model,
    X,
    feature_names,
    model_name="Model",
    n_background=50,
    n_explain=100,
    max_evals=2000,
    seed=123,
    n_display=10
):

    print(f"\n=== SHAP PermutationExplainer: {model_name} ===")

    X = np.array(X)

    rng = np.random.default_rng(seed)


    # Convert data to DataFrame

    X_df = pd.DataFrame(
        X,
        columns=feature_names
    )


    # Background dataset (reference distribution)

    idx_bg = rng.choice(
        len(X_df),
        size=min(n_background, len(X_df)),
        replace=False
    )

    X_background = X_df.iloc[idx_bg]


    # Explanation dataset (random subset for computational efficiency)

    idx_explain = rng.choice(
        len(X_df),
        size=min(n_explain, len(X_df)),
        replace=False
    )

    X_explain = X_df.iloc[idx_explain]


    # Prediction function

    def predict_fn(x):
        return model.predict_proba(x)[:, 1]


    # SHAP explainer

    explainer = shap.PermutationExplainer(
        predict_fn,
        X_background
    )


    # Compute SHAP values

    shap_values = explainer(
        X_explain,
        max_evals=max_evals,
        show_progress=True
    ).values


    # Generate SHAP summary plot

    shap.summary_plot(
        shap_values,
        X_explain,
        max_display=n_display,
        show=False
    )

    plt.title(f"Permutation SHAP — {model_name}")

    plt.tight_layout()

    plt.show()


    # Compute mean absolute SHAP values

    mean_abs = np.abs(shap_values).mean(axis=0)


    # Generate feature importance table

    importance_df = (
        pd.DataFrame({
            "variable": feature_names,
            "shap_mean_abs": mean_abs
        })
        .sort_values("shap_mean_abs", ascending=False)
        .head(n_display)
        .reset_index(drop=True)
    )

    importance_df["rank"] = importance_df.index + 1

    importance_df["impact_prob"] = importance_df["shap_mean_abs"].apply(
        lambda x: f"±{round(x * 100, 2)} pts"
    )

    importance_df["importance_pct"] = (
        importance_df["shap_mean_abs"] /
        importance_df["shap_mean_abs"].sum() * 100
    ).round(1)

    importance_df["shap_mean_abs"] = (
        importance_df["shap_mean_abs"].round(4)
    )

    importance_df = importance_df[
        ["rank", "variable", "shap_mean_abs", "impact_prob", "importance_pct"]
    ]

    print(importance_df.to_string(index=False))


    return {
        "shap_values": shap_values,
        "importance": importance_df,
        "X_explain": X_explain
    }


# SHAP analysis — TabPFN

results_shap_tabpfn = shap_permutation_analysis(
    model=final_tabpfn,
    X=X_test,
    feature_names=feature_names,
    model_name="TabPFN",
    n_background=30,
    n_explain=100,
    max_evals=500
)


# SHAP analysis — TabICL

results_shap_tabicl = shap_permutation_analysis(
    model=final_tabicl,
    X=X_test,
    feature_names=feature_names,
    model_name="TabICL",
    n_background=30,
    n_explain=100,
    max_evals=500
)


# ─────────────────────────────────────────────
# EXPORT SHAP RESULTS FOR R
# ─────────────────────────────────────────────

# Export SHAP values and corresponding feature values
# for combined plots with all models in R


# SHAP values — TabPFN

pd.DataFrame(
    results_shap_tabpfn["shap_values"],
    columns=feature_names
).to_csv(
    "C:/Users/Paul/Documents/Dossier_hepaviralgo/shap_tabpfn_porteur_inactif.csv",
    index=False
)


# SHAP values — TabICL

pd.DataFrame(
    results_shap_tabicl["shap_values"],
    columns=feature_names
).to_csv(
    "C:/Users/Paul/Documents/Dossier_hepaviralgo/shap_tabicl_porteur_inactif.csv",
    index=False
)


# Corresponding feature values — TabPFN

results_shap_tabpfn["X_explain"].to_csv(
    "C:/Users/Paul/Documents/Dossier_hepaviralgo/X_shap_tabpfn_porteur_inactif.csv",
    index=False
)


# Corresponding feature values — TabICL

results_shap_tabicl["X_explain"].to_csv(
    "C:/Users/Paul/Documents/Dossier_hepaviralgo/X_shap_tabicl_porteur_inactif.csv",
    index=False
)
