"""
src/cohort.py
-------------
Cohort filtering, outcome labeling, and inclusion/exclusion flow logging
for the NHANES undiagnosed-hypertension study.

Maps to: Req 1.2–1.4, Req 2.1–2.4
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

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
# Expected cohort counts (Req 1.4)
# ---------------------------------------------------------------------------
EXPECTED_TOTAL: int = 8_299
EXPECTED_COUNTS: dict[str, int] = {
    "2017-2020": 4_671,
    "2021-2023": 3_628,
}


# ---------------------------------------------------------------------------
# Public functions
# ---------------------------------------------------------------------------


def log_flow(df: pd.DataFrame, step: str, logger: logging.Logger) -> None:
    """Log the current row count at a named pipeline step.

    Parameters
    ----------
    df:
        DataFrame at the current step.
    step:
        Human-readable label for the step.
    logger:
        Logger instance to write to.
    """
    logger.info("[COHORT FLOW] %s: n=%s", step, f"{len(df):,}")


def compute_mean_bp(df: pd.DataFrame) -> pd.DataFrame:
    """Add mean systolic and diastolic BP columns to *df*.

    Computes ``MEAN_SYS_BP`` as the row-wise mean of whichever of
    ``BPXOSY1``, ``BPXOSY2``, ``BPXOSY3`` are present in *df*.
    Computes ``MEAN_DIA_BP`` as the row-wise mean of whichever of
    ``BPXODI1``, ``BPXODI2``, ``BPXODI3`` are present.

    Uses ``skipna=True`` so a participant with only one valid reading still
    receives a non-null mean.

    Parameters
    ----------
    df:
        DataFrame containing BPXO blood pressure columns.

    Returns
    -------
    pd.DataFrame
        The same DataFrame with ``MEAN_SYS_BP`` and ``MEAN_DIA_BP`` appended.
    """
    sys_cols = [c for c in ["BPXOSY1", "BPXOSY2", "BPXOSY3"] if c in df.columns]
    dia_cols = [c for c in ["BPXODI1", "BPXODI2", "BPXODI3"] if c in df.columns]

    if sys_cols:
        df["MEAN_SYS_BP"] = df[sys_cols].mean(axis=1, skipna=True)
    else:
        logger.warning(
            "No systolic BP columns found (%s). MEAN_SYS_BP will be all NaN.",
            ["BPXOSY1", "BPXOSY2", "BPXOSY3"],
        )
        df["MEAN_SYS_BP"] = float("nan")

    if dia_cols:
        df["MEAN_DIA_BP"] = df[dia_cols].mean(axis=1, skipna=True)
    else:
        logger.warning(
            "No diastolic BP columns found (%s). MEAN_DIA_BP will be all NaN.",
            ["BPXODI1", "BPXODI2", "BPXODI3"],
        )
        df["MEAN_DIA_BP"] = float("nan")

    return df


def build_cohort(df: pd.DataFrame) -> pd.DataFrame:
    """Apply sequential inclusion/exclusion filters and label hypertension outcomes.

    Steps
    -----
    1. Add mean BP columns via :func:`compute_mean_bp`.
    2. Log the starting row count.
    3. Keep participants aged ≥ 20 years.
    4. Keep participants who reported no prior hypertension diagnosis
       (``BPQ020 == 2``, i.e. "No" in NHANES coding).
    5. Keep participants with valid (non-null) mean systolic *and* diastolic BP.
    6. Log final count and per-cycle breakdown; warn if counts differ from
       expected values.
    7. Add ``target_130_80``: 1 if MEAN_SYS_BP ≥ 130 or MEAN_DIA_BP ≥ 80.
    8. Add ``target_140_90``: 1 if MEAN_SYS_BP ≥ 140 or MEAN_DIA_BP ≥ 90.
    9. Log prevalence of each target.

    Parameters
    ----------
    df:
        Combined raw DataFrame from both NHANES cycles, as produced by
        ``src/data_load.py``.

    Returns
    -------
    pd.DataFrame
        Filtered DataFrame with both target columns added.
    """
    # Step 1 — compute mean BP values
    df = compute_mean_bp(df.copy())

    # Step 2 — log starting count
    log_flow(df, "Start", logger)

    # Step 3 — adults ≥ 20
    df = df[df["RIDAGEYR"] >= 20].copy()
    log_flow(df, "Adults ≥20", logger)

    # Step 4 — no prior hypertension diagnosis (BPQ020 == 2)
    # BPQ020 is stored as float in XPT files; compare as 2.0.
    df = df[df["BPQ020"] == 2.0].copy()
    log_flow(df, "No prior hypertension diagnosis (BPQ020==2)", logger)

    # Step 5 — valid mean BP
    df = df[df["MEAN_SYS_BP"].notna() & df["MEAN_DIA_BP"].notna()].copy()
    log_flow(df, "Valid mean BP", logger)

    # Step 6 — final cohort: log total and per-cycle, then check expected counts
    log_flow(df, "Final analytic cohort", logger)

    if "SURVEY_CYCLE" in df.columns:
        cycle_counts = df["SURVEY_CYCLE"].value_counts().to_dict()
        for cycle, n in sorted(cycle_counts.items()):
            logger.info("[COHORT FLOW]   Cycle %s: n=%s", cycle, f"{n:,}")
    else:
        logger.warning("Column 'SURVEY_CYCLE' not found; skipping per-cycle counts.")
        cycle_counts = {}

    # Warn on total count mismatch
    if len(df) != EXPECTED_TOTAL:
        logger.warning(
            "[COHORT FLOW] Total cohort size is %s; expected %s. "
            "Check source data or inclusion criteria.",
            f"{len(df):,}",
            f"{EXPECTED_TOTAL:,}",
        )

    # Warn on per-cycle count mismatches
    for cycle, expected_n in EXPECTED_COUNTS.items():
        actual_n = cycle_counts.get(cycle)
        if actual_n is None:
            logger.warning(
                "[COHORT FLOW] Cycle '%s' not found in data; expected n=%s.",
                cycle,
                f"{expected_n:,}",
            )
        elif actual_n != expected_n:
            logger.warning(
                "[COHORT FLOW] Cycle '%s' has n=%s; expected n=%s. "
                "Check source data or inclusion criteria.",
                cycle,
                f"{actual_n:,}",
                f"{expected_n:,}",
            )

    # Step 7 — primary outcome: ≥ 130/80 mmHg threshold (Req 2.2)
    df["target_130_80"] = (
        (df["MEAN_SYS_BP"] >= 130) | (df["MEAN_DIA_BP"] >= 80)
    ).astype(int)

    # Step 8 — sensitivity outcome: ≥ 140/90 mmHg threshold (Req 2.4)
    df["target_140_90"] = (
        (df["MEAN_SYS_BP"] >= 140) | (df["MEAN_DIA_BP"] >= 90)
    ).astype(int)

    # Step 9 — log prevalence of each target (Req 2.3)
    n_total = len(df)
    for col in ("target_130_80", "target_140_90"):
        n_pos = int(df[col].sum())
        pct = n_pos / n_total * 100 if n_total > 0 else float("nan")
        logger.info(
            "[COHORT FLOW] Prevalence %s: %s / %s (%.1f%%)",
            col,
            f"{n_pos:,}",
            f"{n_total:,}",
            pct,
        )

    return df


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

    input_path = PROJECT_ROOT / "data" / "processed" / "cohort_raw.parquet"
    output_path = PROJECT_ROOT / "data" / "processed" / "cohort_analytic.parquet"

    logger.info("Reading raw cohort from %s", input_path)
    df_raw = pd.read_parquet(input_path)

    df_analytic = build_cohort(df_raw)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_analytic.to_parquet(output_path, index=False)
    logger.info("Saved analytic cohort to %s", output_path)
