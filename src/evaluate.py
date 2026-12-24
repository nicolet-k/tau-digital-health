"""
Out-of-time evaluation, feature-tier comparison, SHAP analysis, and subgroup
fairness audit for the NHANES undiagnosed-hypertension study.

Maps to: Req 2.4, Req 7.3–7.4, Req 8.3, Req 9.1–9.4 (Tasks 8.1–8.5)
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import numpy as np
import pandas as pd
import shap
import yaml
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    recall_score,
    roc_auc_score,
    roc_curve,
)

# ---------------------------------------------------------------------------
# Path setup — allow `from preprocess import ...` / `from models import ...`
# when this module is run as a script from any working directory.
# ---------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).resolve().parent))

from models import (  # noqa: E402
    cross_val_auc,
    export_logistic_ors,
    compute_logistic_ors,
    select_threshold,
    train_logistic_tier,
    train_xgboost,
)
from preprocess import (  # noqa: E402
    get_feature_names_out,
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
# Core evaluation
# ===========================================================================


def evaluate_model(
    model: Any,
    X: np.ndarray,
    y: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    """Compute a full set of binary classification metrics.

    Parameters
    ----------
    model:
        Fitted sklearn-compatible estimator exposing ``predict_proba``.
    X:
        Feature matrix (pre-processed).
    y:
        True binary labels (0 / 1).
    threshold:
        Decision threshold applied to positive-class probability.

    Returns
    -------
    dict with keys: ``roc_auc``, ``pr_auc``, ``f1``, ``sensitivity``,
    ``specificity``, ``brier``.
    """
    proba = model.predict_proba(X)[:, 1]
    y_pred = (proba >= threshold).astype(int)

    roc_auc = float(roc_auc_score(y, proba))
    pr_auc = float(average_precision_score(y, proba))
    f1 = float(f1_score(y, y_pred, zero_division=0))
    sensitivity = float(recall_score(y, y_pred, zero_division=0))
    brier = float(brier_score_loss(y, proba))

    cm = confusion_matrix(y, y_pred)
    tn, fp = int(cm[0, 0]), int(cm[0, 1])
    specificity = tn / (tn + fp) if (tn + fp) > 0 else float("nan")

    return {
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "f1": f1,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "brier": brier,
    }


# ===========================================================================
# Feature-tier comparison table
# ===========================================================================


def feature_tier_comparison(
    tier_results: dict[str, dict[str, Any]],
    out_dir: Path,
) -> pd.DataFrame:
    """Build a tidy comparison table across model / split combinations.

    Parameters
    ----------
    tier_results:
        Keyed by model label (e.g. ``"LR-T1"``, ``"XGB-T3"``).  Each value
        must have sub-keys ``"cv"`` and ``"test"``, each holding a metrics
        dict returned by :func:`evaluate_model`.
    out_dir:
        Directory where ``feature_tier_comparison.csv`` is saved.

    Returns
    -------
    pd.DataFrame
        Columns: ``model``, ``split``, ``roc_auc``, ``pr_auc``, ``f1``,
        ``sensitivity``, ``specificity``, ``brier``.
    """
    metric_cols = ["roc_auc", "pr_auc", "f1", "sensitivity", "specificity", "brier"]
    rows: list[dict[str, Any]] = []

    for model_label, splits in tier_results.items():
        for split_name in ("cv", "test"):
            if split_name not in splits:
                continue
            metrics = splits[split_name]
            row: dict[str, Any] = {"model": model_label, "split": split_name}
            for col in metric_cols:
                row[col] = metrics.get(col, float("nan"))
            rows.append(row)

    df = pd.DataFrame(rows, columns=["model", "split"] + metric_cols)

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "feature_tier_comparison.csv"
    df.to_csv(csv_path, index=False)
    logger.info("Saved feature tier comparison to %s", csv_path)
    return df


# ===========================================================================
# ROC / PR curve plots
# ===========================================================================


def plot_roc_pr_curves(
    tier_results: dict[str, dict[str, Any]],
    out_dir: Path,
) -> None:
    """Overlay ROC and PR curves for all models and save to *out_dir*.

    Each entry in *tier_results* must have ``"test_proba"`` (1-D array of
    positive-class probabilities) and ``"test_true"`` (1-D array of true
    binary labels) in addition to the ``"cv"`` / ``"test"`` metric dicts.

    Parameters
    ----------
    tier_results:
        See :func:`feature_tier_comparison`.
    out_dir:
        Directory where ``roc_curves.png`` and ``pr_curves.png`` are saved.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- ROC ---
    fig_roc, ax_roc = plt.subplots(figsize=(7, 6))
    ax_roc.plot([0, 1], [0, 1], "k--", linewidth=0.8, label="Random (AUC = 0.50)")

    for label, entry in tier_results.items():
        y_true = np.asarray(entry["test_true"])
        proba = np.asarray(entry["test_proba"])
        auc = float(roc_auc_score(y_true, proba))
        fpr, tpr, _ = roc_curve(y_true, proba)
        ax_roc.plot(fpr, tpr, linewidth=1.5, label=f"{label} (AUC={auc:.3f})")

    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.set_title("ROC Curves — All Models (Test Cycle 2021–2023)")
    ax_roc.legend(fontsize=8)
    ax_roc.set_xlim([0.0, 1.0])
    ax_roc.set_ylim([0.0, 1.0])

    roc_path = out_dir / "roc_curves.png"
    fig_roc.savefig(roc_path, bbox_inches="tight", dpi=150)
    plt.close(fig_roc)
    logger.info("Saved ROC curves to %s", roc_path)

    # --- Precision-Recall ---
    fig_pr, ax_pr = plt.subplots(figsize=(7, 6))

    for label, entry in tier_results.items():
        y_true = np.asarray(entry["test_true"])
        proba = np.asarray(entry["test_proba"])
        ap = float(average_precision_score(y_true, proba))
        precision, recall, _ = precision_recall_curve(y_true, proba)
        ax_pr.plot(recall, precision, linewidth=1.5, label=f"{label} (AP={ap:.3f})")

    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.set_title("Precision-Recall Curves — All Models (Test Cycle 2021–2023)")
    ax_pr.legend(fontsize=8)
    ax_pr.set_xlim([0.0, 1.0])
    ax_pr.set_ylim([0.0, 1.0])

    pr_path = out_dir / "pr_curves.png"
    fig_pr.savefig(pr_path, bbox_inches="tight", dpi=150)
    plt.close(fig_pr)
    logger.info("Saved PR curves to %s", pr_path)


# ===========================================================================
# Calibration plot
# ===========================================================================


def plot_calibration(
    tier_results: dict[str, dict[str, Any]],
    out_dir: Path,
) -> None:
    """Overlay calibration curves for all models and save to *out_dir*.

    Parameters
    ----------
    tier_results:
        Each entry must contain ``"test_proba"`` and ``"test_true"``.
    out_dir:
        Directory where ``calibration_curves.png`` is saved.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8, label="Perfect calibration")

    for label, entry in tier_results.items():
        y_true = np.asarray(entry["test_true"])
        proba = np.asarray(entry["test_proba"])
        fraction_of_positives, mean_predicted_value = calibration_curve(
            y_true, proba, n_bins=10
        )
        ax.plot(
            mean_predicted_value,
            fraction_of_positives,
            marker="o",
            markersize=4,
            linewidth=1.5,
            label=label,
        )

    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Fraction of Positives")
    ax.set_title("Calibration Curves — All Models (Test Cycle 2021–2023)")
    ax.legend(fontsize=8)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.0])

    cal_path = out_dir / "calibration_curves.png"
    fig.savefig(cal_path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    logger.info("Saved calibration curves to %s", cal_path)


# ===========================================================================
# SHAP analysis
# ===========================================================================


def shap_analysis(
    xgb_model: Any,
    X_test: np.ndarray,
    feature_names_out: list[str],
    features_cfg: dict[str, Any],
    out_dir: Path,
) -> None:
    """Compute SHAP values and save global + individual explanation plots.

    Produces three figures:
    - ``shap_beeswarm.png`` — global beeswarm plot (top-20 features).
    - ``shap_bar.png``       — global bar chart (top-20 features).
    - ``shap_waterfall_sample0.png`` — individual waterfall for the first
      test sample.

    Parameters
    ----------
    xgb_model:
        Fitted ``XGBClassifier``.
    X_test:
        Transformed test feature matrix (NumPy array).
    feature_names_out:
        Post-OHE feature names matching the columns of *X_test*.
    features_cfg:
        Parsed ``config/features.yaml`` dict (not currently used for plot
        grouping but kept for future tier-colour annotations).
    out_dir:
        Directory where SHAP figures are written.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Computing SHAP TreeExplainer values on %d test samples …", len(X_test))
    explainer = shap.TreeExplainer(xgb_model)
    raw_explanation = explainer(X_test)

    # Build a named Explanation so plots show human-readable feature names.
    shap_explanation = shap.Explanation(
        values=raw_explanation.values,
        base_values=raw_explanation.base_values,
        data=X_test,
        feature_names=feature_names_out,
    )

    # --- Beeswarm ---
    shap.plots.beeswarm(shap_explanation, max_display=20, show=False)
    fig_bee = plt.gcf()
    bee_path = out_dir / "shap_beeswarm.png"
    fig_bee.savefig(bee_path, bbox_inches="tight", dpi=150)
    plt.close(fig_bee)
    logger.info("Saved SHAP beeswarm plot to %s", bee_path)

    # --- Bar ---
    shap.plots.bar(shap_explanation, max_display=20, show=False)
    fig_bar = plt.gcf()
    bar_path = out_dir / "shap_bar.png"
    fig_bar.savefig(bar_path, bbox_inches="tight", dpi=150)
    plt.close(fig_bar)
    logger.info("Saved SHAP bar plot to %s", bar_path)

    # --- Waterfall for sample 0 ---
    shap.plots.waterfall(shap_explanation[0], show=False)
    fig_wf = plt.gcf()
    wf_path = out_dir / "shap_waterfall_sample0.png"
    fig_wf.savefig(wf_path, bbox_inches="tight", dpi=150)
    plt.close(fig_wf)
    logger.info("Saved SHAP waterfall (sample 0) to %s", wf_path)


# ===========================================================================
# Subgroup fairness audit
# ===========================================================================


def subgroup_fairness_audit(
    model: Any,
    X_test: np.ndarray,
    y_test: np.ndarray,
    df_test: pd.DataFrame,
    threshold: float,
    out_dir: Path,
) -> pd.DataFrame:
    """Compute sensitivity, FNR, and PPR for pre-defined demographic subgroups.

    Subgroup dimensions
    -------------------
    - **age_group**: RIDAGEYR < 40 → "20-39", < 60 → "40-59", else "60+"
    - **sex**: RIAGENDR == 1.0 → "Male", else "Female"
    - **race_ethnicity**: RIDRETH3 mapped to named categories

    Stability criterion: ``n >= 50`` and ``n_positive >= 10``.  Unstable
    subgroups receive NaN metrics and a WARNING is logged.

    Parameters
    ----------
    model:
        Fitted estimator exposing ``predict_proba``.
    X_test:
        Transformed test feature matrix aligned with *df_test* rows.
    y_test:
        True binary labels (1-D array).
    df_test:
        Raw test DataFrame (must contain ``RIDAGEYR``, ``RIAGENDR``,
        ``RIDRETH3``).
    threshold:
        Decision threshold.
    out_dir:
        Directory where ``subgroup_fairness.csv`` is saved.

    Returns
    -------
    pd.DataFrame
        Columns: ``subgroup_dimension``, ``subgroup_value``, ``n``,
        ``n_positive``, ``stable``, ``sensitivity``, ``fnr``, ``ppr``.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    proba = model.predict_proba(X_test)[:, 1]
    y_pred = (proba >= threshold).astype(int)
    y_true = np.asarray(y_test, dtype=int)

    # Reset index so positional alignment with X_test is safe.
    df_reset = df_test.reset_index(drop=True)

    # --- Age group labelling ---
    age_series = df_reset["RIDAGEYR"]
    age_groups: pd.Series = pd.cut(
        age_series,
        bins=[0, 39, 59, np.inf],
        labels=["20-39", "40-59", "60+"],
        right=True,
    ).astype(str)

    # --- Sex labelling ---
    sex_series = df_reset["RIAGENDR"].map({1.0: "Male", 2.0: "Female"}).fillna("Female")

    # --- Race/ethnicity labelling ---
    race_map: dict[float, str] = {
        1.0: "Mexican American",
        2.0: "Other Hispanic",
        3.0: "Non-Hispanic White",
        4.0: "Non-Hispanic Black",
        6.0: "Non-Hispanic Asian",
        7.0: "Other/Multi",
    }
    race_series = df_reset["RIDRETH3"].map(race_map).fillna("Unknown")

    dimensions: dict[str, pd.Series] = {
        "age_group": age_groups,
        "sex": sex_series,
        "race_ethnicity": race_series,
    }

    rows: list[dict[str, Any]] = []

    for dim_name, label_series in dimensions.items():
        for subgroup_val in sorted(label_series.unique()):
            mask = (label_series == subgroup_val).values

            n = int(mask.sum())
            n_positive = int(y_true[mask].sum())
            stable = bool(n >= 50 and n_positive >= 10)

            if stable:
                sensitivity = float(recall_score(y_true[mask], y_pred[mask], zero_division=0))
                fnr = 1.0 - sensitivity
                ppr = float(y_pred[mask].mean())
            else:
                sensitivity = float("nan")
                fnr = float("nan")
                ppr = float("nan")
                logger.warning(
                    "Subgroup '%s / %s' is unstable (n=%d, n_pos=%d) — "
                    "metrics set to NaN.",
                    dim_name,
                    subgroup_val,
                    n,
                    n_positive,
                )

            rows.append(
                {
                    "subgroup_dimension": dim_name,
                    "subgroup_value": subgroup_val,
                    "n": n,
                    "n_positive": n_positive,
                    "stable": stable,
                    "sensitivity": sensitivity,
                    "fnr": fnr,
                    "ppr": ppr,
                }
            )

    df_audit = pd.DataFrame(
        rows,
        columns=[
            "subgroup_dimension",
            "subgroup_value",
            "n",
            "n_positive",
            "stable",
            "sensitivity",
            "fnr",
            "ppr",
        ],
    )

    # --- FNR disparity log between youngest and oldest age groups ---
    age_rows = df_audit[df_audit["subgroup_dimension"] == "age_group"]
    fnr_young = age_rows.loc[age_rows["subgroup_value"] == "20-39", "fnr"]
    fnr_old = age_rows.loc[age_rows["subgroup_value"] == "60+", "fnr"]

    fnr_young_val = fnr_young.iloc[0] if not fnr_young.empty else float("nan")
    fnr_old_val = fnr_old.iloc[0] if not fnr_old.empty else float("nan")

    if not (np.isnan(fnr_young_val) or np.isnan(fnr_old_val)):
        logger.warning(
            "FNR disparity — age 20–39: %.3f vs age 60+: %.3f (Δ=%.3f). "
            "Inspect for under-prediction of younger adults (cf. Ihenetu et al.).",
            fnr_young_val,
            fnr_old_val,
            fnr_young_val - fnr_old_val,
        )
    else:
        logger.warning(
            "FNR comparison between age groups 20-39 and 60+ could not be computed "
            "(one or both subgroups are unstable or absent)."
        )

    csv_path = out_dir / "subgroup_fairness.csv"
    df_audit.to_csv(csv_path, index=False)
    logger.info("Saved subgroup fairness audit to %s", csv_path)
    return df_audit


# ===========================================================================
# Sensitivity analysis — 140/90 mmHg threshold
# ===========================================================================


def sensitivity_analysis_140_90(
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
    features_cfg: dict[str, Any],
    groups_train: np.ndarray,
    out_dir: Path,
) -> pd.DataFrame:
    """Re-run Tier-3 LR and XGBoost models using the 140/90 outcome label.

    Parameters
    ----------
    df_train:
        Training partition (2017–2020).
    df_test:
        Test partition (2021–2023).
    features_cfg:
        Parsed ``config/features.yaml``.
    groups_train:
        SEQN array for the training partition (used in GroupKFold CV).
    out_dir:
        Directory where ``sensitivity_140_90.csv`` is saved.

    Returns
    -------
    pd.DataFrame
        Columns: ``model``, ``roc_auc``, ``pr_auc``, ``f1``, ``sensitivity``,
        ``specificity``, ``brier``.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    y_train_140 = df_train["target_140_90"].values.astype(int)
    y_test_140 = df_test["target_140_90"].values.astype(int)

    tier_data = prepare_tier(df_train, df_test, features_cfg, 3)
    X_train = tier_data["X_train"]
    X_test = tier_data["X_test"]
    feature_names = tier_data["feature_names_out"]

    random_state: int = int(features_cfg.get("random_state", 42))

    # --- Logistic Regression Tier 3 ---
    lr_model = train_logistic_tier(
        X_train,
        y_train_140,
        feature_names,
        tier=3,
        random_state=random_state,
    )
    lr_metrics = evaluate_model(lr_model, X_test, y_test_140, threshold=0.5)
    logger.info(
        "Sensitivity 140/90 — LR-T3 test ROC-AUC: %.4f", lr_metrics["roc_auc"]
    )

    # --- XGBoost ---
    xgb_model, xgb_info = train_xgboost(X_train, y_train_140, groups_train, features_cfg)
    xgb_threshold = xgb_info["threshold"]
    xgb_metrics = evaluate_model(xgb_model, X_test, y_test_140, xgb_threshold)
    logger.info(
        "Sensitivity 140/90 — XGB-T3 test ROC-AUC: %.4f", xgb_metrics["roc_auc"]
    )

    metric_cols = ["roc_auc", "pr_auc", "f1", "sensitivity", "specificity", "brier"]
    rows = []
    for label, metrics in [("LR-T3", lr_metrics), ("XGB-T3", xgb_metrics)]:
        row: dict[str, Any] = {"model": label}
        for col in metric_cols:
            row[col] = metrics.get(col, float("nan"))
        rows.append(row)

    df_sens = pd.DataFrame(rows, columns=["model"] + metric_cols)
    csv_path = out_dir / "sensitivity_140_90.csv"
    df_sens.to_csv(csv_path, index=False)
    logger.info("Saved sensitivity-analysis results to %s", csv_path)
    return df_sens


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _specificity_from_arrays(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Return TN / (TN + FP), or NaN if the denominator is zero."""
    cm = confusion_matrix(y_true, y_pred)
    tn, fp = int(cm[0, 0]), int(cm[0, 1])
    return tn / (tn + fp) if (tn + fp) > 0 else float("nan")


# ===========================================================================
# __main__ — end-to-end evaluation pipeline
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

    # 4. Outcome and group vectors
    y_train_130: np.ndarray = df_train["target_130_80"].values.astype(int)
    y_test_130: np.ndarray = df_test["target_130_80"].values.astype(int)
    groups_train: np.ndarray = df_train["SEQN"].values

    # 5. Output directories
    tables_dir = PROJECT_ROOT / "outputs" / "tables"
    figures_dir = PROJECT_ROOT / "outputs" / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 6. Train LR for each tier and collect metrics
    tier_results: dict[str, dict[str, Any]] = {}

    for tier in [1, 2, 3]:
        logger.info("--- LR Tier %d ---", tier)
        tier_data = prepare_tier(df_train, df_test, cfg, tier)

        lr_model = train_logistic_tier(
            tier_data["X_train"],
            y_train_130,
            tier_data["feature_names_out"],
            tier=tier,
            random_state=int(cfg.get("random_state", 42)),
        )

        # Cross-validated metrics (OOF at threshold 0.5)
        cv_res = cross_val_auc(lr_model, tier_data["X_train"], y_train_130, groups_train)
        # Build a temporary constant-threshold model proxy for cv metrics via
        # evaluate_model using OOF probas directly.
        cv_metrics: dict[str, float] = {
            "roc_auc": cv_res["roc_auc"],
            "pr_auc": cv_res["pr_auc"],
            # Threshold-dependent metrics on OOF predictions at 0.5
            "f1": float(f1_score(cv_res["oof_true"], (cv_res["oof_proba"] >= 0.5).astype(int), zero_division=0)),
            "sensitivity": float(recall_score(cv_res["oof_true"], (cv_res["oof_proba"] >= 0.5).astype(int), zero_division=0)),
            "brier": float(brier_score_loss(cv_res["oof_true"], cv_res["oof_proba"])),
            "specificity": _specificity_from_arrays(cv_res["oof_true"], (cv_res["oof_proba"] >= 0.5).astype(int)),
        }

        # Test metrics at threshold 0.5
        test_metrics = evaluate_model(lr_model, tier_data["X_test"], y_test_130, threshold=0.5)
        test_proba = lr_model.predict_proba(tier_data["X_test"])[:, 1]

        label = f"LR-T{tier}"
        tier_results[label] = {
            "cv": cv_metrics,
            "test": test_metrics,
            "test_proba": test_proba,
            "test_true": y_test_130,
        }
        logger.info(
            "%s — CV ROC-AUC: %.4f  |  Test ROC-AUC: %.4f",
            label,
            cv_metrics["roc_auc"],
            test_metrics["roc_auc"],
        )

    # 7. Train XGBoost on Tier 3
    logger.info("--- XGBoost (Tier 3) ---")
    tier3_data = prepare_tier(df_train, df_test, cfg, 3)
    xgb_model, xgb_info = train_xgboost(
        tier3_data["X_train"], y_train_130, groups_train, cfg
    )
    xgb_threshold: float = xgb_info["threshold"]

    xgb_cv_metrics: dict[str, float] = {
        "roc_auc": xgb_info["cv_roc_auc"],
        "pr_auc": xgb_info["cv_pr_auc"],
        "f1": float(f1_score(xgb_info["oof_true"], (xgb_info["oof_proba"] >= xgb_threshold).astype(int), zero_division=0)),
        "sensitivity": float(recall_score(xgb_info["oof_true"], (xgb_info["oof_proba"] >= xgb_threshold).astype(int), zero_division=0)),
        "brier": float(brier_score_loss(xgb_info["oof_true"], xgb_info["oof_proba"])),
        "specificity": _specificity_from_arrays(xgb_info["oof_true"], (xgb_info["oof_proba"] >= xgb_threshold).astype(int)),
    }

    xgb_test_metrics = evaluate_model(
        xgb_model, tier3_data["X_test"], y_test_130, xgb_threshold
    )
    xgb_test_proba = xgb_model.predict_proba(tier3_data["X_test"])[:, 1]

    tier_results["XGB-T3"] = {
        "cv": xgb_cv_metrics,
        "test": xgb_test_metrics,
        "test_proba": xgb_test_proba,
        "test_true": y_test_130,
    }
    logger.info(
        "XGB-T3 — CV ROC-AUC: %.4f  |  Test ROC-AUC: %.4f",
        xgb_cv_metrics["roc_auc"],
        xgb_test_metrics["roc_auc"],
    )

    # 8. Feature-tier comparison table
    feature_tier_comparison(tier_results, tables_dir)

    # 9. ROC / PR curves
    plot_roc_pr_curves(tier_results, figures_dir)

    # 10. Calibration curves
    plot_calibration(tier_results, figures_dir)

    # 11. SHAP analysis
    shap_analysis(
        xgb_model,
        tier3_data["X_test"],
        tier3_data["feature_names_out"],
        cfg,
        figures_dir,
    )

    # 12. Subgroup fairness audit
    subgroup_fairness_audit(
        xgb_model,
        tier3_data["X_test"],
        y_test_130,
        df_test,
        xgb_threshold,
        tables_dir,
    )

    # 13. Sensitivity analysis — 140/90 mmHg threshold
    sensitivity_analysis_140_90(df_train, df_test, cfg, groups_train, tables_dir)

    logger.info("Evaluation complete.")
