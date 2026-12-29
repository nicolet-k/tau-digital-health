"""
Out-of-time evaluation, feature-tier comparison, SHAP analysis, and subgroup
fairness audit for the NHANES undiagnosed-hypertension study.

All models use the same decision-threshold rule (Youden's J on out-of-fold
training predictions). Metrics are reported with 95% percentile bootstrap
confidence intervals (participants resampled with replacement).

Maps to: Req 2.4, Req 7.3-7.4, Req 8.3, Req 9.1-9.4 (Tasks 8.1-8.5)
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

sys.path.insert(0, str(Path(__file__).resolve().parent))

from models import (  # noqa: E402
    cross_val_auc,
    select_threshold,
    train_logistic_tier,
    train_xgboost,
)
from preprocess import prepare_tier, temporal_split  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

METRICS = ["roc_auc", "pr_auc", "f1", "sensitivity", "specificity", "brier"]
CI_COLS = [f"{m}_{s}" for m in METRICS for s in ("lo", "hi")]
N_BOOT = 1000
SEED = 42
DPI = 300


# ===========================================================================
# Metrics and bootstrap confidence intervals
# ===========================================================================


def _specificity_from_arrays(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Return TN / (TN + FP), or NaN if the denominator is zero."""
    tn, fp, _, _ = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return float(tn / (tn + fp)) if (tn + fp) > 0 else float("nan")


def metrics_from_proba(y: np.ndarray, proba: np.ndarray, threshold: float) -> dict[str, float]:
    """All binary classification metrics from predicted probabilities."""
    y_pred = (proba >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y, proba)),
        "pr_auc": float(average_precision_score(y, proba)),
        "f1": float(f1_score(y, y_pred, zero_division=0)),
        "sensitivity": float(recall_score(y, y_pred, zero_division=0)),
        "specificity": _specificity_from_arrays(y, y_pred),
        "brier": float(brier_score_loss(y, proba)),
    }


def _bootstrap_indices(y: np.ndarray):
    """Yield N_BOOT resamples (with replacement) that contain both classes."""
    rng = np.random.default_rng(SEED)
    done = 0
    while done < N_BOOT:
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        done += 1
        yield idx


def metrics_with_ci(y: np.ndarray, proba: np.ndarray, threshold: float) -> dict[str, float]:
    """Point estimates plus ``<metric>_lo`` / ``<metric>_hi`` (95% CI).

    The threshold is held fixed: it was chosen on training data.
    """
    y, proba = np.asarray(y), np.asarray(proba)
    out = metrics_from_proba(y, proba, threshold)
    samples = [metrics_from_proba(y[i], proba[i], threshold) for i in _bootstrap_indices(y)]
    for m in METRICS:
        lo, hi = np.percentile([s[m] for s in samples], [2.5, 97.5])
        out[f"{m}_lo"], out[f"{m}_hi"] = float(lo), float(hi)
    out["threshold"] = float(threshold)
    return out


def evaluate_model(model: Any, X: np.ndarray, y: np.ndarray, threshold: float) -> dict[str, float]:
    """Metrics (without CIs) for a fitted estimator at *threshold*."""
    return metrics_from_proba(np.asarray(y), model.predict_proba(X)[:, 1], threshold)


def auc_differences(tier_results: dict[str, dict[str, Any]], out_dir: Path) -> pd.DataFrame:
    """Paired bootstrap CI for test-set differences in ROC-AUC and PR-AUC."""
    pairs = [("LR-T2", "LR-T1"), ("LR-T3", "LR-T2"), ("LR-T3", "LR-T1"), ("XGB-T3", "LR-T3")]
    rows = []
    for a, b in pairs:
        y = np.asarray(tier_results[a]["test_true"])
        pa, pb = tier_results[a]["test_proba"], tier_results[b]["test_proba"]
        for name, fn in (("roc_auc", roc_auc_score), ("pr_auc", average_precision_score)):
            diffs = [fn(y[i], pa[i]) - fn(y[i], pb[i]) for i in _bootstrap_indices(y)]
            lo, hi = np.percentile(diffs, [2.5, 97.5])
            rows.append({"comparison": f"{a} minus {b}", "metric": name,
                         "difference": fn(y, pa) - fn(y, pb), "lo": lo, "hi": hi})
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "auc_differences.csv", index=False)
    logger.info("AUC differences:\n%s", df.to_string(index=False))
    return df


# ===========================================================================
# Feature-tier comparison table
# ===========================================================================


def feature_tier_comparison(tier_results: dict[str, dict[str, Any]], out_dir: Path) -> pd.DataFrame:
    """Save one row per model and split, with metrics, CIs and threshold."""
    cols = ["model", "split", "threshold"] + METRICS + CI_COLS
    rows = []
    for label, splits in tier_results.items():
        for split in ("cv", "test"):
            if split in splits:
                rows.append({"model": label, "split": split, **splits[split]})
    df = pd.DataFrame(rows).reindex(columns=cols)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "feature_tier_comparison.csv", index=False)
    logger.info("Feature tier comparison:\n%s", df.round(3).to_string(index=False))
    return df


# ===========================================================================
# Plots
# ===========================================================================


def plot_roc_pr_curves(tier_results: dict[str, dict[str, Any]], out_dir: Path) -> None:
    """Overlay test-set ROC and PR curves for all models."""
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8, label="Random (AUC = 0.50)")
    for label, e in tier_results.items():
        fpr, tpr, _ = roc_curve(e["test_true"], e["test_proba"])
        auc = roc_auc_score(e["test_true"], e["test_proba"])
        ax.plot(fpr, tpr, linewidth=1.5, label=f"{label} (AUC={auc:.3f})")
    ax.set(xlabel="False Positive Rate", ylabel="True Positive Rate",
           title="ROC Curves — All Models (Test Cycle 2021–2023)", xlim=(0, 1), ylim=(0, 1))
    ax.legend(fontsize=8)
    fig.savefig(out_dir / "roc_curves.png", bbox_inches="tight", dpi=DPI)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 6))
    for label, e in tier_results.items():
        precision, recall, _ = precision_recall_curve(e["test_true"], e["test_proba"])
        ap = average_precision_score(e["test_true"], e["test_proba"])
        ax.plot(recall, precision, linewidth=1.5, label=f"{label} (AP={ap:.3f})")
    ax.set(xlabel="Recall", ylabel="Precision",
           title="Precision-Recall Curves — All Models (Test Cycle 2021–2023)",
           xlim=(0, 1), ylim=(0, 1))
    ax.legend(fontsize=8)
    fig.savefig(out_dir / "pr_curves.png", bbox_inches="tight", dpi=DPI)
    plt.close(fig)


def plot_calibration(tier_results: dict[str, dict[str, Any]], out_dir: Path) -> None:
    """Overlay test-set calibration curves for all models."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8, label="Perfect calibration")
    for label, e in tier_results.items():
        frac, mean_pred = calibration_curve(e["test_true"], e["test_proba"], n_bins=10)
        ax.plot(mean_pred, frac, marker="o", markersize=4, linewidth=1.5, label=label)
    ax.set(xlabel="Mean Predicted Probability", ylabel="Fraction of Positives",
           title="Calibration Curves — All Models (Test Cycle 2021–2023)",
           xlim=(0, 1), ylim=(0, 1))
    ax.legend(fontsize=8)
    fig.savefig(out_dir / "calibration_curves.png", bbox_inches="tight", dpi=DPI)
    plt.close(fig)


def shap_analysis(
    xgb_model: Any,
    X_test: np.ndarray,
    feature_names_out: list[str],
    features_cfg: dict[str, Any],
    out_dir: Path,
) -> None:
    """Save SHAP beeswarm, bar and one individual waterfall plot."""
    out_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Computing SHAP values on %d test samples", len(X_test))
    raw = shap.TreeExplainer(xgb_model)(X_test)
    expl = shap.Explanation(
        values=raw.values,
        base_values=raw.base_values,
        data=X_test,
        feature_names=feature_names_out,
    )
    plots = [
        ("shap_beeswarm.png", lambda: shap.plots.beeswarm(expl, max_display=20, show=False)),
        ("shap_bar.png", lambda: shap.plots.bar(expl, max_display=20, show=False)),
        ("shap_waterfall_sample0.png", lambda: shap.plots.waterfall(expl[0], show=False)),
    ]
    for name, draw in plots:
        draw()
        fig = plt.gcf()
        fig.savefig(out_dir / name, bbox_inches="tight", dpi=DPI)
        plt.close(fig)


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
    """Sensitivity, specificity (with 95% CIs), FNR and PPR by subgroup.

    A subgroup is stable if n >= 50 with at least 10 positives and 10
    negatives; otherwise its metrics are NaN.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    y_true = np.asarray(y_test, dtype=int)
    y_pred = (model.predict_proba(X_test)[:, 1] >= threshold).astype(int)
    df = df_test.reset_index(drop=True)

    race_map = {
        1.0: "Mexican American",
        2.0: "Other Hispanic",
        3.0: "Non-Hispanic White",
        4.0: "Non-Hispanic Black",
        6.0: "Non-Hispanic Asian",
        7.0: "Other/Multi",
    }
    dimensions = {
        "age_group": pd.cut(df["RIDAGEYR"], bins=[0, 39, 59, np.inf],
                            labels=["20-39", "40-59", "60+"]).astype(str),
        "sex": df["RIAGENDR"].map({1.0: "Male", 2.0: "Female"}).fillna("Female"),
        "race_ethnicity": df["RIDRETH3"].map(race_map).fillna("Unknown"),
    }

    rows = []
    for dim, labels in dimensions.items():
        for value in sorted(labels.unique()):
            mask = (labels == value).values
            yt, yp = y_true[mask], y_pred[mask]
            n, n_pos = int(mask.sum()), int(yt.sum())
            stable = n >= 50 and n_pos >= 10 and (n - n_pos) >= 10
            row: dict[str, Any] = {
                "subgroup_dimension": dim, "subgroup_value": value,
                "n": n, "n_positive": n_pos, "stable": stable,
            }
            if stable:
                sens = float(yp[yt == 1].mean())
                spec = float(1 - yp[yt == 0].mean())
                row.update(sensitivity=sens, specificity=spec, fnr=1 - sens, ppr=float(yp.mean()))
                boot = []
                for i in _bootstrap_indices(yt):
                    boot.append((yp[i][yt[i] == 1].mean(), 1 - yp[i][yt[i] == 0].mean()))
                lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
                row.update(sensitivity_lo=lo[0], sensitivity_hi=hi[0],
                           specificity_lo=lo[1], specificity_hi=hi[1])
            else:
                logger.warning("Subgroup %s / %s is unstable (n=%d, n_pos=%d)", dim, value, n, n_pos)
            rows.append(row)

    cols = ["subgroup_dimension", "subgroup_value", "n", "n_positive", "stable",
            "sensitivity", "sensitivity_lo", "sensitivity_hi",
            "specificity", "specificity_lo", "specificity_hi", "fnr", "ppr"]
    audit = pd.DataFrame(rows).reindex(columns=cols)
    audit.to_csv(out_dir / "subgroup_fairness.csv", index=False)
    logger.info("Subgroup audit:\n%s", audit.round(3).to_string(index=False))
    return audit


# ===========================================================================
# Training + evaluation of one model
# ===========================================================================


def _fit_and_score(
    kind: str,
    tier_data: dict[str, Any],
    y_train: np.ndarray,
    y_test: np.ndarray,
    groups: np.ndarray,
    cfg: dict[str, Any],
    tier: int,
) -> tuple[Any, dict[str, Any]]:
    """Fit LR or XGBoost; pick the threshold on training OOF predictions."""
    if kind == "lr":
        model = train_logistic_tier(
            tier_data["X_train"], y_train, tier_data["feature_names_out"],
            tier=tier, random_state=int(cfg.get("random_state", SEED)),
        )
        cv = cross_val_auc(model, tier_data["X_train"], y_train, groups)
        oof_true, oof_proba = cv["oof_true"], cv["oof_proba"]
        threshold = select_threshold(oof_proba, oof_true)
    else:
        model, info = train_xgboost(tier_data["X_train"], y_train, groups, cfg)
        oof_true, oof_proba = info["oof_true"], info["oof_proba"]
        threshold = info["threshold"]

    test_proba = model.predict_proba(tier_data["X_test"])[:, 1]
    return model, {
        "cv": metrics_with_ci(oof_true, oof_proba, threshold),
        "test": metrics_with_ci(y_test, test_proba, threshold),
        "test_proba": test_proba,
        "test_true": np.asarray(y_test),
    }


def sensitivity_analysis_140_90(
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
    features_cfg: dict[str, Any],
    groups_train: np.ndarray,
    out_dir: Path,
) -> pd.DataFrame:
    """Re-run Tier-3 LR and XGBoost with the 140/90 outcome label."""
    out_dir.mkdir(parents=True, exist_ok=True)
    y_train = df_train["target_140_90"].values.astype(int)
    y_test = df_test["target_140_90"].values.astype(int)
    tier_data = prepare_tier(df_train, df_test, features_cfg, 3)

    rows = []
    for label, kind in (("LR-T3", "lr"), ("XGB-T3", "xgb")):
        _, res = _fit_and_score(kind, tier_data, y_train, y_test, groups_train, features_cfg, 3)
        rows.append({"model": label, **res["test"]})

    df = pd.DataFrame(rows).reindex(columns=["model", "threshold"] + METRICS + CI_COLS)
    df.to_csv(out_dir / "sensitivity_140_90.csv", index=False)
    logger.info("140/90 results:\n%s", df.round(3).to_string(index=False))
    return df


# ===========================================================================
# __main__
# ===========================================================================

if __name__ == "__main__":
    with (PROJECT_ROOT / "config" / "features.yaml").open("r", encoding="utf-8") as fh:
        cfg: dict[str, Any] = yaml.safe_load(fh)

    df = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "cohort_analytic.parquet")
    df_train, df_test = temporal_split(df)
    y_train = df_train["target_130_80"].values.astype(int)
    y_test = df_test["target_130_80"].values.astype(int)
    groups_train = df_train["SEQN"].values

    tables_dir = PROJECT_ROOT / "outputs" / "tables"
    figures_dir = PROJECT_ROOT / "outputs" / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    tier_results: dict[str, dict[str, Any]] = {}
    for tier in (1, 2, 3):
        tier_data = prepare_tier(df_train, df_test, cfg, tier)
        _, tier_results[f"LR-T{tier}"] = _fit_and_score(
            "lr", tier_data, y_train, y_test, groups_train, cfg, tier
        )

    tier3 = prepare_tier(df_train, df_test, cfg, 3)
    xgb_model, tier_results["XGB-T3"] = _fit_and_score(
        "xgb", tier3, y_train, y_test, groups_train, cfg, 3
    )

    feature_tier_comparison(tier_results, tables_dir)
    auc_differences(tier_results, tables_dir)
    plot_roc_pr_curves(tier_results, figures_dir)
    plot_calibration(tier_results, figures_dir)
    shap_analysis(xgb_model, tier3["X_test"], tier3["feature_names_out"], cfg, figures_dir)
    subgroup_fairness_audit(
        xgb_model, tier3["X_test"], y_test, df_test,
        tier_results["XGB-T3"]["test"]["threshold"], tables_dir,
    )
    sensitivity_analysis_140_90(df_train, df_test, cfg, groups_train, tables_dir)
    logger.info("Evaluation complete.")
