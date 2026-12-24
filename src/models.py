"""
src/models.py
-------------
Logistic Regression (3 tiers) and XGBoost training with 5-fold GroupKFold CV
for the NHANES undiagnosed-hypertension study.

Maps to: Req 6.1–6.3, Req 7.1–7.2, Req 8.2–8.3, Tasks 6.1–6.4, 7.1–7.3
"""

from __future__ import annotations

import logging
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedGroupKFold
from xgboost import XGBClassifier

# ---------------------------------------------------------------------------
# Path setup — allow `from preprocess import ...` when run as a script
# ---------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).resolve().parent))

from preprocess import (  # noqa: E402  (import after sys.path mutation)
    get_feature_names_out,
    get_tier_features,
    prepare_tier,
    temporal_split,
)

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Project root
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent


# ===========================================================================
# Logistic Regression — training
# ===========================================================================


def train_logistic_tier(
    X_train: np.ndarray,
    y_train: np.ndarray,
    feature_names: list[str],
    tier: int,
    random_state: int = 42,
) -> LogisticRegression:
    """Fit a balanced, regularised Logistic Regression for one feature tier.

    Parameters
    ----------
    X_train:
        Pre-processed training feature matrix (output of ColumnTransformer).
    y_train:
        Binary outcome vector (0 / 1).
    feature_names:
        Names of the columns in *X_train*, after any one-hot encoding.
    tier:
        Tier number (1, 2, or 3) — used only for logging.
    random_state:
        RNG seed forwarded to LogisticRegression.

    Returns
    -------
    LogisticRegression
        The fitted estimator.

    Raises
    ------
    ValueError
        If *feature_names* is empty (would leave nothing to fit on).
    """
    if not feature_names:
        raise ValueError(
            f"LR Tier {tier}: feature_names is empty after leakage filtering. "
            "Cannot fit a model with zero features."
        )

    model = LogisticRegression(
        C=1.0,
        max_iter=1000,
        solver="lbfgs",
        random_state=random_state,
        class_weight="balanced",
    )
    model.fit(X_train, y_train)

    logger.info(
        "LR Tier %d: fitted on %d samples, %d features",
        tier,
        X_train.shape[0],
        X_train.shape[1],
    )
    return model


# ===========================================================================
# Logistic Regression — odds-ratio export
# ===========================================================================


def compute_logistic_ors(
    X_train_raw: pd.DataFrame,
    y_train: np.ndarray,
    numeric_features: list[str],
) -> pd.DataFrame:
    """Compute multivariate odds ratios via statsmodels Logit.

    Fits a single multivariate ``sm.Logit`` on the numeric features listed in
    *numeric_features* (restricting to those actually present in
    *X_train_raw*), then extracts OR and 95 % CI from the MLE result.

    Parameters
    ----------
    X_train_raw:
        Raw (pre-OHE) training DataFrame.
    y_train:
        Binary outcome vector (0 / 1).
    numeric_features:
        Numeric column names to include in the multivariate model.
        Categorical (OHE) features are excluded to avoid reference-category
        complications.

    Returns
    -------
    pd.DataFrame
        Columns: ``feature``, ``OR``, ``OR_lower_95``, ``OR_upper_95``.
        Returns an empty DataFrame with the same columns on convergence
        failure.
    """
    empty_df = pd.DataFrame(columns=["feature", "OR", "OR_lower_95", "OR_upper_95"])

    # Keep only features that are present in the raw DataFrame
    available = [f for f in numeric_features if f in X_train_raw.columns]
    if not available:
        logger.warning(
            "compute_logistic_ors: none of the requested numeric features are "
            "present in X_train_raw. Returning empty DataFrame."
        )
        return empty_df

    X_subset = X_train_raw[available].copy()

    # Align outcome length and drop rows with any NaN in X or y
    y_series = pd.Series(y_train, index=X_subset.index)
    combined = X_subset.join(y_series.rename("__y__"), how="left")
    combined = combined.dropna()

    X_clean = combined[available]
    y_clean = combined["__y__"].values

    if len(y_clean) == 0:
        logger.warning(
            "compute_logistic_ors: no complete cases after dropping NaN rows. "
            "Returning empty DataFrame."
        )
        return empty_df

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # surface convergence warnings as errors
            X_const = sm.add_constant(X_clean, has_constant="add")
            result = sm.Logit(y_clean, X_const).fit(disp=False)

    except Exception as exc:  # convergence failure, singular matrix, etc.
        logger.warning(
            "compute_logistic_ors: statsmodels Logit failed (%s). "
            "Returning empty DataFrame.",
            exc,
        )
        return empty_df

    params = result.params
    conf = result.conf_int()  # 95 % CI by default

    rows: list[dict[str, Any]] = []
    for feat in available:
        if feat not in params.index:
            continue
        or_val = float(np.exp(params[feat]))
        or_lo = float(np.exp(conf.loc[feat, 0]))
        or_hi = float(np.exp(conf.loc[feat, 1]))
        rows.append(
            {
                "feature": feat,
                "OR": or_val,
                "OR_lower_95": or_lo,
                "OR_upper_95": or_hi,
            }
        )

    return pd.DataFrame(rows, columns=["feature", "OR", "OR_lower_95", "OR_upper_95"])


# ===========================================================================
# Cross-validation helpers
# ===========================================================================


def cross_val_auc(
    model: Any,
    X_train: np.ndarray,
    y_train: np.ndarray,
    groups: np.ndarray,
    cv_folds: int = 5,
) -> dict[str, Any]:
    """Run StratifiedGroupKFold cross-validation and collect OOF predictions.

    Parameters
    ----------
    model:
        Unfitted (or already-fitted) sklearn-compatible estimator that
        exposes ``fit`` and ``predict_proba``.
    X_train:
        Pre-processed training feature matrix.
    y_train:
        Binary outcome vector (0 / 1).
    groups:
        Group labels (e.g. ``SEQN``) used to prevent the same participant
        appearing in both a fold's train and validation splits.
    cv_folds:
        Number of CV folds.

    Returns
    -------
    dict with keys:
        * ``roc_auc``  — overall OOF ROC-AUC
        * ``pr_auc``   — overall OOF PR-AUC (average precision)
        * ``oof_proba``— 1-D array of positive-class probabilities, same
                         length as *y_train*, ordered by sample index
        * ``oof_true`` — 1-D array of true labels, same ordering
    """
    cv = StratifiedGroupKFold(n_splits=cv_folds)

    oof_proba = np.empty(len(y_train), dtype=float)
    oof_true = np.empty(len(y_train), dtype=int)

    for fold_idx, (train_idx, val_idx) in enumerate(
        cv.split(X_train, y_train, groups=groups)
    ):
        X_fold_train = X_train[train_idx]
        y_fold_train = y_train[train_idx]
        X_fold_val = X_train[val_idx]
        y_fold_val = y_train[val_idx]

        # Clone-like behaviour: re-fit a fresh copy each fold using set_params
        import sklearn.base as _skbase

        fold_model = _skbase.clone(model)
        fold_model.fit(X_fold_train, y_fold_train)

        fold_proba = fold_model.predict_proba(X_fold_val)[:, 1]
        fold_auc = roc_auc_score(y_fold_val, fold_proba)
        logger.info("CV fold %d ROC-AUC: %.4f", fold_idx + 1, fold_auc)

        oof_proba[val_idx] = fold_proba
        oof_true[val_idx] = y_fold_val

    roc_auc = float(roc_auc_score(oof_true, oof_proba))
    pr_auc = float(average_precision_score(oof_true, oof_proba))

    return {
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "oof_proba": oof_proba,
        "oof_true": oof_true,
    }


# ===========================================================================
# Threshold selection
# ===========================================================================


def select_threshold(
    oof_proba: np.ndarray,
    oof_true: np.ndarray,
) -> float:
    """Select the probability threshold that maximises Youden's J statistic.

    Evaluates Youden's J = sensitivity + specificity − 1 across 199 evenly
    spaced candidate thresholds in [0.01, 0.99] and returns the threshold
    with the highest J.

    Parameters
    ----------
    oof_proba:
        Out-of-fold predicted positive-class probabilities.
    oof_true:
        Corresponding true binary labels.

    Returns
    -------
    float
        Optimal decision threshold.
    """
    thresholds = np.linspace(0.01, 0.99, 199)
    best_threshold = thresholds[0]
    best_j = -np.inf

    y_true = np.asarray(oof_true)
    n_pos = y_true.sum()
    n_neg = len(y_true) - n_pos

    for thr in thresholds:
        y_pred = (oof_proba >= thr).astype(int)
        tp = float(((y_pred == 1) & (y_true == 1)).sum())
        tn = float(((y_pred == 0) & (y_true == 0)).sum())
        sensitivity = tp / n_pos if n_pos > 0 else 0.0
        specificity = tn / n_neg if n_neg > 0 else 0.0
        j = sensitivity + specificity - 1.0
        if j > best_j:
            best_j = j
            best_threshold = thr

    logger.info(
        "select_threshold: chosen threshold=%.4f  Youden J=%.4f",
        best_threshold,
        best_j,
    )
    return float(best_threshold)


# ===========================================================================
# XGBoost training
# ===========================================================================


def train_xgboost(
    X_train: np.ndarray,
    y_train: np.ndarray,
    groups: np.ndarray,
    cfg: dict[str, Any],
) -> tuple[XGBClassifier, dict[str, Any]]:
    """Tune and fit an XGBClassifier using RandomizedSearchCV.

    Hyperparameter search is conducted with ``StratifiedGroupKFold`` CV so
    no participant leaks across folds.  The best estimator is then refitted
    on the full training set, evaluated via OOF cross-validation, and an
    optimal decision threshold is selected via Youden's J.

    Parameters
    ----------
    X_train:
        Pre-processed training feature matrix (Tier 3).
    y_train:
        Binary outcome vector (0 / 1).
    groups:
        Group labels (``SEQN`` values) preventing participant leakage.
    cfg:
        Parsed ``config/features.yaml`` dict; must contain ``random_state``.

    Returns
    -------
    tuple of (XGBClassifier, dict)
        The refitted best model and a results dict with keys:
        ``best_params``, ``cv_roc_auc``, ``cv_pr_auc``, ``threshold``,
        ``oof_proba``, ``oof_true``.
    """
    random_state: int = cfg.get("random_state", 42)

    param_grid: dict[str, list[Any]] = {
        "max_depth": [3, 5, 7],
        "learning_rate": [0.05, 0.1, 0.2],
        "n_estimators": [100, 300],
        "subsample": [0.8, 1.0],
        "colsample_bytree": [0.8, 1.0],
        "min_child_weight": [1, 5],
    }

    base_xgb = XGBClassifier(
        random_state=random_state,
        eval_metric="logloss",
        use_label_encoder=False,
        verbosity=0,
    )

    cv_splitter = StratifiedGroupKFold(n_splits=5)

    search = RandomizedSearchCV(
        estimator=base_xgb,
        param_distributions=param_grid,
        n_iter=30,
        scoring="roc_auc",
        cv=cv_splitter,
        random_state=random_state,
        n_jobs=-1,
        refit=False,  # we refit manually below on full data
    )
    search.fit(X_train, y_train, groups=groups)

    best_params: dict[str, Any] = search.best_params_
    logger.info("XGBoost best params: %s", best_params)
    logger.info("XGBoost RandomizedSearch best CV ROC-AUC: %.4f", search.best_score_)

    # Refit on full training data with best hyperparameters
    best_model = XGBClassifier(
        **best_params,
        random_state=random_state,
        eval_metric="logloss",
        use_label_encoder=False,
        verbosity=0,
    )
    best_model.fit(X_train, y_train)

    # OOF CV for unbiased performance estimates
    cv_results = cross_val_auc(best_model, X_train, y_train, groups)
    threshold = select_threshold(cv_results["oof_proba"], cv_results["oof_true"])

    logger.info(
        "XGBoost OOF — ROC-AUC: %.4f  PR-AUC: %.4f  threshold: %.4f",
        cv_results["roc_auc"],
        cv_results["pr_auc"],
        threshold,
    )

    results: dict[str, Any] = {
        "best_params": best_params,
        "cv_roc_auc": cv_results["roc_auc"],
        "cv_pr_auc": cv_results["pr_auc"],
        "threshold": threshold,
        "oof_proba": cv_results["oof_proba"],
        "oof_true": cv_results["oof_true"],
    }
    return best_model, results


# ===========================================================================
# Persistence helpers
# ===========================================================================


def export_logistic_ors(ors_df: pd.DataFrame, out_dir: Path) -> None:
    """Save the odds-ratio DataFrame to *out_dir*/logistic_regression_ors.csv.

    Parameters
    ----------
    ors_df:
        DataFrame produced by :func:`compute_logistic_ors`.
    out_dir:
        Directory where the CSV will be written.  Created if absent.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "logistic_regression_ors.csv"
    ors_df.to_csv(out_path, index=False)
    logger.info("Saved logistic OR table to %s", out_path)


# ===========================================================================
# __main__ — end-to-end demo / smoke run
# ===========================================================================

if __name__ == "__main__":
    # 1. Load configuration
    config_path = PROJECT_ROOT / "config" / "features.yaml"
    logger.info("Loading config from %s", config_path)
    with config_path.open("r", encoding="utf-8") as fh:
        cfg: dict[str, Any] = yaml.safe_load(fh)

    # 2. Load analytic cohort
    cohort_path = PROJECT_ROOT / "data" / "processed" / "cohort_analytic.parquet"
    logger.info("Loading cohort from %s", cohort_path)
    df = pd.read_parquet(cohort_path)

    # 3. Temporal split
    df_train, df_test = temporal_split(df)
    logger.info(
        "Split: train n=%d  test n=%d", len(df_train), len(df_test)
    )

    # 4. Outcome and group vectors
    y_train: np.ndarray = df_train["target_130_80"].values.astype(int)
    y_test: np.ndarray = df_test["target_130_80"].values.astype(int)
    groups_train: np.ndarray = df_train["SEQN"].values

    # 5. Train Logistic Regression for each tier
    lr_models: dict[int, LogisticRegression] = {}
    tier_data_all: dict[int, dict[str, Any]] = {}

    for tier in [1, 2, 3]:
        logger.info("--- Tier %d ---", tier)
        tier_data = prepare_tier(df_train, df_test, cfg, tier)
        tier_data_all[tier] = tier_data

        lr = train_logistic_tier(
            tier_data["X_train"],
            y_train,
            tier_data["feature_names_out"],
            tier,
            random_state=cfg.get("random_state", 42),
        )
        lr_models[tier] = lr

        cv_res = cross_val_auc(lr, tier_data["X_train"], y_train, groups_train)
        logger.info(
            "LR Tier %d CV — ROC-AUC: %.4f  PR-AUC: %.4f",
            tier,
            cv_res["roc_auc"],
            cv_res["pr_auc"],
        )

    # 6. Odds ratios for Tier 3 LR
    tier3_data = tier_data_all[3]
    ors_df = compute_logistic_ors(
        tier3_data["X_train_raw"],
        y_train,
        tier3_data["numeric_features"],
    )
    export_logistic_ors(ors_df, PROJECT_ROOT / "outputs" / "tables")

    # 7. Train XGBoost on Tier 3
    logger.info("--- XGBoost (Tier 3) ---")
    xgb_model, xgb_results = train_xgboost(
        tier3_data["X_train"],
        y_train,
        groups_train,
        cfg,
    )
    logger.info(
        "XGBoost best params: %s", xgb_results["best_params"]
    )
    logger.info(
        "XGBoost CV — ROC-AUC: %.4f  PR-AUC: %.4f  threshold: %.4f",
        xgb_results["cv_roc_auc"],
        xgb_results["cv_pr_auc"],
        xgb_results["threshold"],
    )

    logger.info("models.py complete.")
