"""
Exploratory data analysis: missingness summary and Table 1 for the NHANES undiagnosed-hypertension cohort.

Maps to: Req 4.1, Req 4.3–4.4, Req 5.1–5.3
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _weighted_mean(series: pd.Series, weights: pd.Series) -> float:
    """Weighted mean, ignoring NaNs in *series* (and aligning weights)."""
    mask = series.notna()
    return float(np.average(series[mask], weights=weights[mask]))


def _weighted_prev(binary_series: pd.Series, weights: pd.Series) -> float:
    """Weighted proportion of 1s (or the modal value) in *binary_series*."""
    mask = binary_series.notna()
    return float(np.average(binary_series[mask], weights=weights[mask]))


# ---------------------------------------------------------------------------
# Missingness summary
# ---------------------------------------------------------------------------

def missingness_summary(
    df: pd.DataFrame,
    candidate_features: list[str],
    threshold: float,
    out_dir: Path,
) -> pd.DataFrame:
    """
    Compute per-feature missingness overall and per survey cycle, flag features
    that exceed *threshold*, save to *out_dir/missingness_summary.csv*, and
    return the result as a DataFrame.

    Parameters
    ----------
    df:
        The analytic cohort (must contain a ``SURVEY_CYCLE`` column).
    candidate_features:
        Features to audit.
    threshold:
        Missingness fraction (0–100) above which a feature is flagged.
    out_dir:
        Directory where ``missingness_summary.csv`` is written.

    Returns
    -------
    pd.DataFrame with columns:
        feature, missing_pct_overall, missing_pct_2017_2020,
        missing_pct_2021_2023, exceeds_threshold
    """
    n_total = len(df)
    mask_2017 = df["SURVEY_CYCLE"] == "2017-2020"
    mask_2021 = df["SURVEY_CYCLE"] == "2021-2023"
    n_2017 = mask_2017.sum()
    n_2021 = mask_2021.sum()

    rows: list[dict] = []
    for feat in candidate_features:
        pct_overall = df[feat].isna().sum() / n_total * 100

        pct_2017 = (
            df.loc[mask_2017, feat].isna().sum() / n_2017 * 100
            if n_2017 > 0
            else float("nan")
        )
        pct_2021 = (
            df.loc[mask_2021, feat].isna().sum() / n_2021 * 100
            if n_2021 > 0
            else float("nan")
        )

        exceeds = bool(pct_overall > threshold * 100)

        if exceeds:
            logger.warning(
                "Feature '%s' has %.1f%% missing overall (threshold %.0f%%).",
                feat,
                pct_overall,
                threshold * 100,
            )

        rows.append(
            {
                "feature": feat,
                "missing_pct_overall": round(pct_overall, 2),
                "missing_pct_2017_2020": round(pct_2017, 2),
                "missing_pct_2021_2023": round(pct_2021, 2),
                "exceeds_threshold": exceeds,
            }
        )

    result = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(out_dir / "missingness_summary.csv", index=False)
    logger.info("Missingness summary saved to %s", out_dir / "missingness_summary.csv")
    return result


# ---------------------------------------------------------------------------
# Table 1
# ---------------------------------------------------------------------------

def _is_categorical(series: pd.Series) -> bool:
    """
    Classify a feature series as categorical or continuous.

    Categorical if:
      - Feature name ends in a digit AND has ≤ 10 unique non-null values, OR
      - nunique() ≤ 5
    """
    name = str(series.name)
    n_unique = series.nunique(dropna=True)
    ends_in_digit = name[-1].isdigit() if name else False
    return (ends_in_digit and n_unique <= 10) or (n_unique <= 5)


def build_table1(
    df: pd.DataFrame,
    candidate_features: list[str],
    features_cfg: dict,
    out_dir: Path,
) -> pd.DataFrame:
    """
    Build Table 1 comparing undiagnosed hypertensive vs normotensive adults.

    Uses ``target_130_80`` as the grouping variable and survey-weighted
    statistics based on ``SURVEY_CYCLE`` (WTMECPRP for 2017–2020 rows;
    WTMEC2YR for 2021–2023 rows).

    Parameters
    ----------
    df:
        Analytic cohort.
    candidate_features:
        Ordered list of features to include.
    features_cfg:
        Parsed contents of ``config/features.yaml`` (unused directly here
        but kept for future extension, e.g. variable labels).
    out_dir:
        Directory where ``table1.csv`` is written.

    Returns
    -------
    pd.DataFrame with columns:
        feature, hypertensive_unweighted, normotensive_unweighted,
        hypertensive_weighted, normotensive_weighted
    """
    # Build a combined weight column aligned with survey cycle
    df = df.copy()
    df["_weight"] = df.apply(
        lambda r: r["WTMECPRP"] if r["SURVEY_CYCLE"] == "2017-2020" else r["WTMEC2YR"],
        axis=1,
    )

    htn = df[df["target_130_80"] == 1]
    norm = df[df["target_130_80"] == 0]

    rows: list[dict] = []

    # --- Overall n row -------------------------------------------------------
    rows.append(
        {
            "feature": "n",
            "hypertensive_unweighted": str(len(htn)),
            "normotensive_unweighted": str(len(norm)),
            "hypertensive_weighted": "",
            "normotensive_weighted": "",
        }
    )

    # --- Per-feature rows ----------------------------------------------------
    for feat in candidate_features:
        series_htn = htn[feat]
        series_norm = norm[feat]
        weights_htn = htn["_weight"]
        weights_norm = norm["_weight"]

        if _is_categorical(df[feat]):
            # Unweighted: % of the most common non-null value
            mode_htn = series_htn.mode(dropna=True)
            mode_norm = series_norm.mode(dropna=True)

            if len(mode_htn) > 0:
                top_htn = mode_htn.iloc[0]
                pct_htn_uw = (series_htn == top_htn).sum() / series_htn.notna().sum() * 100
                htn_uw_str = f"{top_htn}: {pct_htn_uw:.1f}%"
            else:
                htn_uw_str = "NA"

            if len(mode_norm) > 0:
                top_norm = mode_norm.iloc[0]
                pct_norm_uw = (series_norm == top_norm).sum() / series_norm.notna().sum() * 100
                norm_uw_str = f"{top_norm}: {pct_norm_uw:.1f}%"
            else:
                norm_uw_str = "NA"

            # Weighted: proportion of the modal value (treat as binary indicator)
            try:
                indicator_htn = (series_htn == top_htn).astype(float) if len(mode_htn) > 0 else pd.Series(dtype=float)
                indicator_norm = (series_norm == top_norm).astype(float) if len(mode_norm) > 0 else pd.Series(dtype=float)

                valid_htn = indicator_htn.notna() & weights_htn.notna()
                valid_norm = indicator_norm.notna() & weights_norm.notna()

                htn_w_str = (
                    f"{top_htn}: {_weighted_prev(indicator_htn[valid_htn], weights_htn[valid_htn]) * 100:.1f}%"
                    if valid_htn.any()
                    else "NA"
                )
                norm_w_str = (
                    f"{top_norm}: {_weighted_prev(indicator_norm[valid_norm], weights_norm[valid_norm]) * 100:.1f}%"
                    if valid_norm.any()
                    else "NA"
                )
            except Exception:
                htn_w_str = "NA"
                norm_w_str = "NA"

        else:
            # Continuous — unweighted mean ± sd
            htn_uw_str = (
                f"{series_htn.mean():.2f} ({series_htn.std():.2f})"
                if series_htn.notna().any()
                else "NA"
            )
            norm_uw_str = (
                f"{series_norm.mean():.2f} ({series_norm.std():.2f})"
                if series_norm.notna().any()
                else "NA"
            )

            # Weighted mean (no sd)
            valid_htn = series_htn.notna() & weights_htn.notna()
            valid_norm = series_norm.notna() & weights_norm.notna()

            htn_w_str = (
                f"{_weighted_mean(series_htn[valid_htn], weights_htn[valid_htn]):.2f}"
                if valid_htn.any()
                else "NA"
            )
            norm_w_str = (
                f"{_weighted_mean(series_norm[valid_norm], weights_norm[valid_norm]):.2f}"
                if valid_norm.any()
                else "NA"
            )

        rows.append(
            {
                "feature": feat,
                "hypertensive_unweighted": htn_uw_str,
                "normotensive_unweighted": norm_uw_str,
                "hypertensive_weighted": htn_w_str,
                "normotensive_weighted": norm_w_str,
            }
        )

    result = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(out_dir / "table1.csv", index=False)
    logger.info("Table 1 saved to %s", out_dir / "table1.csv")
    return result


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # 1. Load config
    config_path = PROJECT_ROOT / "config" / "features.yaml"
    with config_path.open() as fh:
        features_cfg: dict = yaml.safe_load(fh)

    threshold: float = features_cfg["missingness_threshold"]  # e.g. 0.30

    # 2. Load analytic cohort
    cohort_path = PROJECT_ROOT / "data" / "processed" / "cohort_analytic.parquet"
    df = pd.read_parquet(cohort_path)
    logger.info("Loaded cohort: %d rows, %d columns.", *df.shape)

    # 3. Collect all candidate features across all tiers, present in df
    all_candidates: list[str] = []
    for tier_name, feat_list in features_cfg["feature_tiers"].items():
        for feat in feat_list:
            if feat in all_candidates:
                continue
            if feat not in df.columns:
                logger.warning(
                    "Feature '%s' (from %s) not found in cohort — skipping. "
                    "If this is 'sodium_to_potassium_ratio', it is an engineered "
                    "feature computed in preprocess.py and may not yet be present.",
                    feat,
                    tier_name,
                )
            else:
                all_candidates.append(feat)

    logger.info(
        "Using %d candidate features (out of %d configured).",
        len(all_candidates),
        sum(len(v) for v in features_cfg["feature_tiers"].values()),
    )

    # 4. Missingness summary
    out_dir = PROJECT_ROOT / "outputs" / "tables"
    missingness_summary(df, all_candidates, threshold, out_dir)

    # 5. Table 1
    build_table1(df, all_candidates, features_cfg, out_dir)

    logger.info("EDA complete. Outputs saved to %s", out_dir)
