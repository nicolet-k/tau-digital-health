"""
Anti-leakage preprocessing pipeline for the NHANES undiagnosed-hypertension study.
All sklearn transformers are fitted exclusively on the 2017–2020 training cycle.
"""

import logging
import pathlib
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---------------------------------------------------------------------------
# Module-level setup
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Public functions
# ---------------------------------------------------------------------------


def temporal_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split cohort into training (2017–2020) and test (2021–2023) partitions.

    Parameters
    ----------
    df:
        Full analytic cohort; must contain a ``SURVEY_CYCLE`` column.

    Returns
    -------
    df_train, df_test:
        Rows where ``SURVEY_CYCLE == "2017-2020"`` and ``"2021-2023"``,
        respectively.

    Raises
    ------
    ValueError
        If either partition contains no rows.
    """
    df_train = df[df["SURVEY_CYCLE"] == "2017-2020"].copy()
    df_test = df[df["SURVEY_CYCLE"] == "2021-2023"].copy()

    if df_train.empty:
        raise ValueError("Training split (SURVEY_CYCLE == '2017-2020') is empty.")
    if df_test.empty:
        raise ValueError("Test split (SURVEY_CYCLE == '2021-2023') is empty.")

    logger.info(
        "Temporal split — train: %s  |  test: %s",
        df_train.shape,
        df_test.shape,
    )
    return df_train, df_test


def get_tier_features(features_cfg: dict[str, Any], tier: int) -> list[str]:
    """Return the cumulative feature list for *tier* (1, 2, or 3).

    Tier 1 → sociodemographic columns only.
    Tier 2 → Tier 1 + dietary columns (including ``sodium_to_potassium_ratio``).
    Tier 3 → Tier 2 + metabolic columns.

    Parameters
    ----------
    features_cfg:
        Parsed contents of ``config/features.yaml``.
    tier:
        Integer in {1, 2, 3}.

    Raises
    ------
    ValueError
        For any tier value outside {1, 2, 3}.
    """
    if tier not in {1, 2, 3}:
        raise ValueError(f"tier must be 1, 2, or 3; got {tier!r}.")

    tiers_cfg: dict[str, list[str]] = features_cfg["feature_tiers"]
    t1 = list(tiers_cfg["tier1_sociodemographics"])
    t2 = list(tiers_cfg["tier2_adds_dietary"])
    t3 = list(tiers_cfg["tier3_adds_metabolic"])

    if tier == 1:
        return t1
    if tier == 2:
        return t1 + t2
    return t1 + t2 + t3


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add ``sodium_to_potassium_ratio`` to *df* without modifying it in place.

    The ratio is ``DR1TSODI / DR1TPOTA``.  Where ``DR1TPOTA`` is zero or NaN,
    the ratio is set to NaN to avoid division-by-zero artifacts.

    Parameters
    ----------
    df:
        Input DataFrame; must contain ``DR1TSODI`` and ``DR1TPOTA`` columns
        for the ratio to be computed.  If either column is absent the ratio
        column is added as all-NaN.

    Returns
    -------
    pd.DataFrame
        Copy of *df* with the new ``sodium_to_potassium_ratio`` column.
    """
    df = df.copy()

    if "DR1TSODI" not in df.columns or "DR1TPOTA" not in df.columns:
        logger.warning(
            "DR1TSODI or DR1TPOTA not found — sodium_to_potassium_ratio set to NaN."
        )
        df["sodium_to_potassium_ratio"] = np.nan
        return df

    sodium = df["DR1TSODI"]
    potassium = df["DR1TPOTA"]

    # Build a safe denominator: treat 0 and NaN as NaN to get NaN ratio.
    safe_potassium = potassium.where((potassium != 0) & potassium.notna(), other=np.nan)
    df["sodium_to_potassium_ratio"] = sodium / safe_potassium

    n_valid = int(df["sodium_to_potassium_ratio"].notna().sum())
    logger.info(
        "engineer_features: %d non-null sodium_to_potassium_ratio values computed "
        "(out of %d rows).",
        n_valid,
        len(df),
    )
    return df


def check_no_leakage(
    feature_names: list[str], forbidden_prefixes: list[str]
) -> None:
    """Raise ``ValueError`` if any name in *feature_names* starts with a forbidden prefix.

    Parameters
    ----------
    feature_names:
        Feature names to audit.
    forbidden_prefixes:
        Prefixes that must not appear (case-sensitive).

    Raises
    ------
    ValueError
        Lists every offending column name.
    """
    offending = [
        name
        for name in feature_names
        if any(name.startswith(prefix) for prefix in forbidden_prefixes)
    ]
    if offending:
        raise ValueError(
            f"Leakage check failed — the following columns match forbidden prefixes "
            f"{forbidden_prefixes}: {offending}"
        )
    logger.debug("Leakage check passed for %d features.", len(feature_names))


def build_preprocessor(
    numeric_features: list[str],
    categorical_features: list[str],
) -> ColumnTransformer:
    """Construct (unfitted) sklearn ``ColumnTransformer`` for the feature matrix.

    Numeric pipeline: ``SimpleImputer(strategy='median')`` → ``StandardScaler()``.
    Categorical pipeline: ``SimpleImputer(strategy='most_frequent')``
    → ``OneHotEncoder(handle_unknown='ignore', sparse_output=False)``.

    Parameters
    ----------
    numeric_features:
        Column names to pass through the numeric pipeline.
    categorical_features:
        Column names to pass through the categorical pipeline.

    Returns
    -------
    ColumnTransformer
        Unfitted transformer; call :func:`fit_transform_train` to fit it.
    """
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipe, numeric_features),
            ("cat", cat_pipe, categorical_features),
        ],
        remainder="drop",
    )
    return preprocessor


def classify_features(
    df: pd.DataFrame,
    feature_names: list[str],
) -> tuple[list[str], list[str]]:
    """Partition *feature_names* into numeric and categorical lists.

    A feature is treated as categorical when it has ≤ 10 unique non-null
    values in *df*; otherwise it is numeric.

    Parameters
    ----------
    df:
        DataFrame from which uniqueness is assessed (training subset).
    feature_names:
        Ordered list of feature names to classify.

    Returns
    -------
    numeric_features, categorical_features
    """
    numeric_features: list[str] = []
    categorical_features: list[str] = []

    for name in feature_names:
        if name not in df.columns:
            # Column absent; default to numeric so it surfaces naturally as NaN.
            numeric_features.append(name)
            continue
        n_unique = int(df[name].nunique(dropna=True))
        if n_unique <= 10:
            categorical_features.append(name)
        else:
            numeric_features.append(name)

    return numeric_features, categorical_features


def fit_transform_train(
    preprocessor: ColumnTransformer,
    X_train: pd.DataFrame,
) -> np.ndarray:
    """Fit *preprocessor* on *X_train* and return the transformed array.

    Parameters
    ----------
    preprocessor:
        Unfitted ``ColumnTransformer``.
    X_train:
        Training feature DataFrame.

    Returns
    -------
    np.ndarray
        Transformed training data.
    """
    logger.info(
        "Preprocessor fitted on training data: shape %s.", X_train.shape
    )
    return preprocessor.fit_transform(X_train)


def transform_test(
    preprocessor: ColumnTransformer,
    X_test: pd.DataFrame,
) -> np.ndarray:
    """Apply a *fitted* preprocessor to *X_test*.

    sklearn raises ``NotFittedError`` automatically if *preprocessor* has not
    been fitted; this function does not suppress that error.

    Parameters
    ----------
    preprocessor:
        Already-fitted ``ColumnTransformer``.
    X_test:
        Test feature DataFrame.

    Returns
    -------
    np.ndarray
        Transformed test data.
    """
    logger.info("Test data transformed: shape %s.", X_test.shape)
    return preprocessor.transform(X_test)


def get_feature_names_out(preprocessor: ColumnTransformer) -> list[str]:
    """Return post-OHE feature names as a plain list.

    Used downstream to map transformed column indices back to names for SHAP.

    Parameters
    ----------
    preprocessor:
        Fitted ``ColumnTransformer``.

    Returns
    -------
    list[str]
    """
    return preprocessor.get_feature_names_out().tolist()


def prepare_tier(
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
    features_cfg: dict[str, Any],
    tier: int,
) -> dict[str, Any]:
    """Full preprocessing pipeline for one feature tier.

    Steps
    -----
    1. Engineer ``sodium_to_potassium_ratio`` on both splits.
    2. Retrieve the cumulative feature list for *tier*.
    3. Keep only columns that exist in ``df_train``; warn on missing ones.
    4. Leakage check against ``forbidden_prefixes``.
    5. Classify features as numeric or categorical (using train data).
    6. Build the ``ColumnTransformer``.
    7. Fit-transform on train; transform-only on test.
    8. Retrieve post-OHE feature names.

    Parameters
    ----------
    df_train:
        Training partition (``SURVEY_CYCLE == "2017-2020"``).
    df_test:
        Test partition (``SURVEY_CYCLE == "2021-2023"``).
    features_cfg:
        Parsed contents of ``config/features.yaml``.
    tier:
        Integer in {1, 2, 3}.

    Returns
    -------
    dict with keys:

    - ``"X_train_raw"``       — raw train DataFrame (tier features only)
    - ``"X_test_raw"``        — raw test DataFrame (tier features only)
    - ``"X_train"``           — transformed training ``np.ndarray``
    - ``"X_test"``            — transformed test ``np.ndarray``
    - ``"feature_names_out"`` — list[str] of post-OHE column names
    - ``"preprocessor"``      — fitted ``ColumnTransformer``
    - ``"numeric_features"``  — list[str]
    - ``"categorical_features"`` — list[str]
    - ``"tier_features"``     — list[str] of raw input feature names
    """
    # 1. Engineer derived features.
    df_train = engineer_features(df_train)
    df_test = engineer_features(df_test)

    # 2. Determine the cumulative feature list for this tier.
    all_tier_features: list[str] = get_tier_features(features_cfg, tier)

    # 3. Keep only columns present in the training data.
    present: list[str] = []
    for feat in all_tier_features:
        if feat in df_train.columns:
            present.append(feat)
        else:
            logger.warning(
                "Tier %d: feature '%s' not found in DataFrame — skipping.", tier, feat
            )
    tier_features = present

    # 4. Anti-leakage gate.
    check_no_leakage(tier_features, features_cfg["forbidden_prefixes"])

    # 5. Classify features.
    numeric_features, categorical_features = classify_features(df_train, tier_features)

    # 6. Build preprocessor.
    preprocessor = build_preprocessor(numeric_features, categorical_features)

    # 7a. Subset raw DataFrames.
    X_train_raw = df_train[tier_features]
    X_test_raw = df_test[tier_features]

    # 7b. Fit-transform train; transform-only test.
    X_train_arr = fit_transform_train(preprocessor, X_train_raw)
    X_test_arr = transform_test(preprocessor, X_test_raw)

    # 8. Post-OHE feature names.
    feature_names_out = get_feature_names_out(preprocessor)

    return {
        "X_train_raw": X_train_raw,
        "X_test_raw": X_test_raw,
        "X_train": X_train_arr,
        "X_test": X_test_arr,
        "feature_names_out": feature_names_out,
        "preprocessor": preprocessor,
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "tier_features": tier_features,
    }


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # 1. Load feature configuration.
    config_path = PROJECT_ROOT / "config" / "features.yaml"
    with config_path.open("r", encoding="utf-8") as fh:
        features_cfg: dict[str, Any] = yaml.safe_load(fh)

    # 2. Load analytic cohort.
    cohort_path = PROJECT_ROOT / "data" / "processed" / "cohort_analytic.parquet"
    logger.info("Loading cohort from %s …", cohort_path)
    df = pd.read_parquet(cohort_path)
    logger.info("Cohort loaded: %s rows × %s columns.", *df.shape)

    # 3. Temporal split.
    df_train, df_test = temporal_split(df)

    # 4. Prepare each tier.
    for tier in (1, 2, 3):
        result = prepare_tier(df_train, df_test, features_cfg, tier)
        logger.info(
            "Tier %d — X_train: %s  |  X_test: %s  |  features_out: %d",
            tier,
            result["X_train"].shape,
            result["X_test"].shape,
            len(result["feature_names_out"]),
        )

    logger.info("Preprocessing complete.")
