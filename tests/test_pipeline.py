"""Automated pytest suite for the NHANES undiagnosed-hypertension pipeline.

Maps to: Req 10.1–10.2 (tasks 9.1–9.6)
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

COHORT_PATH = PROJECT_ROOT / "data" / "processed" / "cohort_analytic.parquet"
CONFIG_PATH = PROJECT_ROOT / "config" / "features.yaml"
FAIRNESS_PATH = PROJECT_ROOT / "outputs" / "tables" / "subgroup_fairness.csv"

from preprocess import check_no_leakage, get_tier_features, prepare_tier, temporal_split  # noqa: E402


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def cohort() -> pd.DataFrame:
    if not COHORT_PATH.exists():
        pytest.skip(f"Analytic cohort not found at {COHORT_PATH}")
    return pd.read_parquet(COHORT_PATH)


@pytest.fixture(scope="module")
def features_cfg() -> dict:
    with open(CONFIG_PATH) as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Task 9.1 — Temporal split integrity: zero SEQN overlap
# ---------------------------------------------------------------------------


def test_no_seqn_overlap(cohort: pd.DataFrame) -> None:
    """Train and test cycles must share no participants (Req 8.1, 10.1)."""
    train = cohort[cohort["SURVEY_CYCLE"] == "2017-2020"]
    test = cohort[cohort["SURVEY_CYCLE"] == "2021-2023"]

    assert len(train) > 0, "Training split (2017–2020) is empty"
    assert len(test) > 0, "Test split (2021–2023) is empty"
    assert set(train["SEQN"]).isdisjoint(
        set(test["SEQN"])
    ), "SEQN values overlap between train and test — data leakage detected"


# ---------------------------------------------------------------------------
# Task 9.2 — Feature leakage: no BP or target-derived columns in any tier
# ---------------------------------------------------------------------------


def test_no_bp_leakage(cohort: pd.DataFrame, features_cfg: dict) -> None:
    """No feature in any tier may start with a forbidden prefix (Req 3.2, 10.1)."""
    forbidden_prefixes: list[str] = features_cfg["forbidden_prefixes"]

    for tier in (1, 2, 3):
        tier_features = get_tier_features(features_cfg, tier)

        # Manual prefix check
        leaking = [
            f
            for f in tier_features
            if any(f.startswith(p) for p in forbidden_prefixes)
        ]
        assert leaking == [], (
            f"Tier {tier} contains features with forbidden prefixes: {leaking}"
        )

        # check_no_leakage must not raise
        check_no_leakage(tier_features, forbidden_prefixes)

    # check_no_leakage must raise when given an explicitly leaking column
    with pytest.raises(ValueError):
        check_no_leakage(["BPXOSY1"], ["BPXO"])


# ---------------------------------------------------------------------------
# Task 9.3 — Cohort inclusion criteria and expected counts
# ---------------------------------------------------------------------------


def test_cohort_criteria_and_counts(cohort: pd.DataFrame) -> None:
    """Inclusion filters and approximate cohort sizes (Req 1.2–1.4, 10.1)."""
    # All participants must be adults aged ≥20
    assert (cohort["RIDAGEYR"] >= 20).all(), "Some participants are younger than 20"

    # BPQ020 == 2.0 encodes "No" (not previously diagnosed with high BP)
    assert (cohort["BPQ020"] == 2.0).all(), "Some participants have BPQ020 ≠ 2.0 (prior BP diagnosis)"

    # Blood pressure columns must be fully populated in the analytic cohort
    assert cohort["MEAN_SYS_BP"].notna().all(), "MEAN_SYS_BP contains null values"
    assert cohort["MEAN_DIA_BP"].notna().all(), "MEAN_DIA_BP contains null values"

    # Total cohort: 8,299 ± 50
    n_total = len(cohort)
    assert 8249 <= n_total <= 8349, (
        f"Total cohort size {n_total} is outside the expected range [8249, 8349]"
    )

    # Cycle-level counts
    n_train = (cohort["SURVEY_CYCLE"] == "2017-2020").sum()
    n_test = (cohort["SURVEY_CYCLE"] == "2021-2023").sum()

    assert 4621 <= n_train <= 4721, (
        f"2017–2020 split has {n_train} rows; expected 4621–4721"
    )
    assert 3578 <= n_test <= 3678, (
        f"2021–2023 split has {n_test} rows; expected 3578–3678"
    )


# ---------------------------------------------------------------------------
# Task 9.3 (continued) — Binary target integrity
# ---------------------------------------------------------------------------


def test_binary_target_integrity(cohort: pd.DataFrame) -> None:
    """Outcome labels are binary, non-null, and prevalence is clinically plausible (Req 2.2–2.3)."""
    for col in ("target_130_80", "target_140_90"):
        assert cohort[col].notna().all(), f"{col} contains null values"
        assert set(cohort[col].unique()).issubset(
            {0, 1}
        ), f"{col} contains values other than 0 and 1"

    # The ≥130/80 threshold must capture at least as many cases as ≥140/90
    n_130 = int(cohort["target_130_80"].sum())
    n_140 = int(cohort["target_140_90"].sum())
    assert n_130 >= n_140, (
        f"target_130_80 ({n_130} positives) should be ≥ target_140_90 ({n_140} positives)"
    )

    # Expected prevalence ~32.3%; allow [0.25, 0.40]
    prevalence = cohort["target_130_80"].mean()
    assert 0.25 <= prevalence <= 0.40, (
        f"target_130_80 prevalence is {prevalence:.3f}; expected 0.25–0.40 (~32.3%)"
    )


# ---------------------------------------------------------------------------
# Task 9.4 — Physiological plausibility checks
# ---------------------------------------------------------------------------


def test_plausible_ranges(cohort: pd.DataFrame) -> None:
    """Key variables must fall within physiologically credible bounds (Req 10.1)."""
    checks = {
        "RIDAGEYR":   (20,  120),
        "BMXBMI":     (10,  100),
        "MEAN_SYS_BP":(60,  260),
        "MEAN_DIA_BP":(30,  160),
        "LBXGH":      (2.0,    20.0),
    }

    for col, (lo, hi) in checks.items():
        if col not in cohort.columns:
            pytest.skip(f"Column {col!r} not present in analytic cohort")

        valid = cohort[col].dropna()
        out_of_range = valid[(valid < lo) | (valid > hi)]
        assert len(out_of_range) == 0, (
            f"{col}: {len(out_of_range)} values outside [{lo}, {hi}]; "
            f"min={valid.min():.2f}, max={valid.max():.2f}"
        )


# ---------------------------------------------------------------------------
# Task 9.4 (continued) — Post-preprocessing: no NaN or Inf in feature matrices
# ---------------------------------------------------------------------------


def test_missing_data_handling(cohort: pd.DataFrame, features_cfg: dict) -> None:
    """Preprocessed Tier 3 feature matrices must contain no NaN or Inf (Req 4.2, 10.1)."""
    result = prepare_tier(
        cohort[cohort["SURVEY_CYCLE"] == "2017-2020"].copy(),
        cohort[cohort["SURVEY_CYCLE"] == "2021-2023"].copy(),
        features_cfg,
        tier=3,
    )

    X_train = result["X_train"]
    X_test = result["X_test"]

    assert not np.isnan(X_train).any(), "X_train contains NaN values after preprocessing"
    assert not np.isnan(X_test).any(),  "X_test contains NaN values after preprocessing"
    assert not np.isinf(X_train).any(), "X_train contains Inf values after preprocessing"
    assert not np.isinf(X_test).any(),  "X_test contains Inf values after preprocessing"


# ---------------------------------------------------------------------------
# Task 9.5 — Feature tier ablation: cumulative containment
# ---------------------------------------------------------------------------


def test_feature_tier_ablation(features_cfg: dict) -> None:
    """Tier 1 ⊂ Tier 2 ⊂ Tier 3 and each higher tier is strictly larger (Req 3.1–3.3)."""
    tier_cfg = features_cfg["feature_tiers"]

    t1_raw = tier_cfg["tier1_sociodemographics"]
    t2_adds = tier_cfg["tier2_adds_dietary"]
    t3_adds = tier_cfg["tier3_adds_metabolic"]

    # Exclude the engineered column (not a raw YAML column)
    t2_adds_raw = [f for f in t2_adds if f != "sodium_to_potassium_ratio"]

    t1 = set(t1_raw)
    t2 = set(t1_raw + t2_adds_raw)
    t3 = set(t1_raw + t2_adds_raw + t3_adds)

    assert t1.issubset(t2), "Tier 1 is not a subset of Tier 2"
    assert t2.issubset(t3), "Tier 2 is not a subset of Tier 3"
    assert len(t3) > len(t2), "Tier 3 must have strictly more features than Tier 2"
    assert len(t2) > len(t1), "Tier 2 must have strictly more features than Tier 1"


# ---------------------------------------------------------------------------
# Task 9.6 — Fairness output completeness
# ---------------------------------------------------------------------------


def test_fairness_metrics_complete() -> None:
    """subgroup_fairness.csv must cover all required subgroups with no missing metrics (Req 9.3–9.4)."""
    if not FAIRNESS_PATH.exists():
        pytest.skip("subgroup_fairness.csv not yet generated")

    df = pd.read_csv(FAIRNESS_PATH)

    # Required columns
    required_cols = {
        "subgroup_dimension",
        "subgroup_value",
        "sensitivity",
        "fnr",
        "ppr",
        "n",
        "n_positive",
    }
    missing_cols = required_cols - set(df.columns)
    assert not missing_cols, f"subgroup_fairness.csv is missing columns: {missing_cols}"

    # Stable subgroups (n ≥ 50) must have no missing metrics
    stable = df[df["n"] >= 50]
    for metric in ("sensitivity", "fnr", "ppr"):
        nan_rows = stable[stable[metric].isna()]
        assert len(nan_rows) == 0, (
            f"{metric} is NaN for {len(nan_rows)} stable subgroup(s) (n ≥ 50)"
        )

    # Age-group coverage: all three bands must be present
    age_rows = df[df["subgroup_dimension"] == "age_group"]
    assert len(age_rows) > 0, "No rows found for subgroup_dimension == 'age_group'"
    age_values = set(age_rows["subgroup_value"].astype(str))
    for band in ("20-39", "40-59", "60+"):
        assert band in age_values, (
            f"Age band {band!r} missing from subgroup_fairness.csv"
        )

    # Sex and race/ethnicity coverage
    assert (df["subgroup_dimension"] == "sex").any(), (
        "No rows found for subgroup_dimension == 'sex'"
    )
    assert (df["subgroup_dimension"] == "race_ethnicity").any(), (
        "No rows found for subgroup_dimension == 'race_ethnicity'"
    )
