"""
src/data_load.py
----------------
Download, cache, and merge the 11 NHANES XPT modules for the 2017-2020
and 2021-2023 survey cycles into a single combined DataFrame.

Responsibilities
  - download_nhanes_modules  : fetch XPT files from CDC if not already cached
  - merge_cycle              : left-join all 11 modules on SEQN per cycle
  - flag_cycle_specific_features : warn about candidate features present in
                                   only one of the two merged DataFrames
  - __main__                 : orchestrate the full load, merge, save, and
                               flag pass, writing data/processed/cohort_raw.parquet

Maps to: Req 1.1, Req 4.4, Req 11.1
"""

from __future__ import annotations

import logging
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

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
# Constants
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

# CDC base URLs per cycle (filenames on the server use uppercase .XPT)
CDC_BASE_URLS: dict[str, str] = {
    "2017-2020": "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/{filename}",
    "2021-2023": "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/{filename}",
}

# Module → local filename mapping (lowercase .xpt, as stored on disk)
CYCLE_FILES: dict[str, dict[str, str]] = {
    "2017-2020": {
        "DEMO":   "P_DEMO.xpt",
        "BPXO":   "P_BPXO.xpt",
        "BPQ":    "P_BPQ.xpt",
        "DR1TOT": "P_DR1TOT.xpt",
        "HIQ":    "P_HIQ.xpt",
        "DIQ":    "P_DIQ.xpt",
        "BMX":    "P_BMX.xpt",
        "BIOPRO": "P_BIOPRO.xpt",
        "GHB":    "P_GHB.xpt",
        "HDL":    "P_HDL.xpt",
        "TCHOL":  "P_TCHOL.xpt",
    },
    "2021-2023": {
        "DEMO":   "DEMO_L.xpt",
        "BPXO":   "BPXO_L.xpt",
        "BPQ":    "BPQ_L.xpt",
        "DR1TOT": "DR1TOT_L.xpt",
        "HIQ":    "HIQ_L.xpt",
        "DIQ":    "DIQ_L.xpt",
        "BMX":    "BMX_L.xpt",
        "BIOPRO": "BIOPRO_L.xpt",
        "GHB":    "GHB_L.xpt",
        "HDL":    "HDL_L.xpt",
        "TCHOL":  "TCHOL_L.xpt",
    },
}


# ---------------------------------------------------------------------------
# Public functions
# ---------------------------------------------------------------------------

def download_nhanes_modules(
    cycles: dict[str, list[tuple[str, str]]],
    output_dir: Path,
) -> None:
    """Download NHANES XPT files from the CDC, skipping files already on disk.

    Parameters
    ----------
    cycles:
        Mapping of cycle name to a list of (local_filename, url) tuples.
        Example::

            {
                "2017-2020": [
                    ("P_DEMO.xpt", "https://wwwn.cdc.gov/...P_DEMO.XPT"),
                    ...
                ],
            }
    output_dir:
        Directory where downloaded files are written.

    Raises
    ------
    RuntimeError
        If an HTTP error is returned for any URL.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    for cycle_name, file_list in cycles.items():
        for local_name, url in file_list:
            dest = output_dir / local_name
            if dest.exists():
                logger.info("Cache hit — skipping %s (%s)", local_name, cycle_name)
                continue

            logger.info("Downloading %s from %s", local_name, url)
            try:
                urllib.request.urlretrieve(url, dest)  # noqa: S310
            except urllib.error.HTTPError as exc:
                raise RuntimeError(
                    f"HTTP {exc.code} fetching {url}"
                ) from exc
            except urllib.error.URLError as exc:
                raise RuntimeError(
                    f"URL error fetching {url}: {exc.reason}"
                ) from exc

            logger.info("Saved %s", dest)


def merge_cycle(cycle_name: str, raw_dir: Path) -> pd.DataFrame:
    """Read and left-join all 11 XPT modules for one NHANES cycle on SEQN.

    Modules are joined in the order defined in ``CYCLE_FILES``.  When the
    same column name appears in more than one module (other than ``SEQN``),
    the first occurrence is kept and later duplicates are dropped so that the
    result has no duplicate columns.

    Parameters
    ----------
    cycle_name:
        One of ``"2017-2020"`` or ``"2021-2023"``.
    raw_dir:
        Directory that contains the downloaded ``.xpt`` files.

    Returns
    -------
    pd.DataFrame
        Merged DataFrame with a ``SURVEY_CYCLE`` column appended.

    Raises
    ------
    KeyError
        If *cycle_name* is not in ``CYCLE_FILES``.
    FileNotFoundError
        If any expected ``.xpt`` file is absent from *raw_dir*.
    """
    if cycle_name not in CYCLE_FILES:
        raise KeyError(
            f"Unknown cycle '{cycle_name}'. "
            f"Valid choices: {list(CYCLE_FILES.keys())}"
        )

    module_map = CYCLE_FILES[cycle_name]
    seen_columns: set[str] = set()
    merged: pd.DataFrame | None = None

    for module_name, filename in module_map.items():
        filepath = raw_dir / filename
        if not filepath.exists():
            raise FileNotFoundError(
                f"Expected XPT file not found: {filepath}"
            )

        logger.info("Reading %s (%s — %s)", filename, cycle_name, module_name)
        df_module = pd.read_sas(filepath, format="xport")

        if merged is None:
            # First module (DEMO) becomes the base; track all its columns.
            merged = df_module.copy()
            seen_columns.update(merged.columns.tolist())
        else:
            # Identify duplicate non-key columns and drop them before joining.
            new_cols = [c for c in df_module.columns if c != "SEQN"]
            duplicate_cols = [c for c in new_cols if c in seen_columns]
            if duplicate_cols:
                logger.debug(
                    "Dropping %d duplicate column(s) from %s: %s",
                    len(duplicate_cols),
                    module_name,
                    duplicate_cols,
                )
                df_module = df_module.drop(columns=duplicate_cols)

            merged = merged.merge(df_module, on="SEQN", how="left")
            seen_columns.update(df_module.columns.tolist())

    assert merged is not None  # loop always has at least one iteration

    merged["SURVEY_CYCLE"] = cycle_name

    logger.info(
        "Cycle %s — %d participants, %d columns after merge",
        cycle_name,
        len(merged),
        merged.shape[1],
    )
    return merged


def flag_cycle_specific_features(
    df_2017: pd.DataFrame,
    df_2021: pd.DataFrame,
    features_cfg: dict[str, Any],
) -> list[str]:
    """Identify candidate features present in only one of the two cycle DataFrames.

    Collects all feature names declared in ``features_cfg["feature_tiers"]``
    (all three tiers, flattened), then checks membership in each DataFrame's
    columns.  A WARNING is logged for every feature that is missing from one
    cycle.

    Parameters
    ----------
    df_2017:
        Merged DataFrame for the 2017-2020 cycle.
    df_2021:
        Merged DataFrame for the 2021-2023 cycle.
    features_cfg:
        Parsed contents of ``config/features.yaml``.

    Returns
    -------
    list[str]
        Feature names that appear in exactly one of the two DataFrames.
        Features missing from *both* DataFrames are also included and warned
        about individually.
    """
    # Flatten all tiers into a single list of candidate feature names.
    candidate_features: list[str] = []
    for tier_features in features_cfg.get("feature_tiers", {}).values():
        if isinstance(tier_features, list):
            candidate_features.extend(tier_features)

    cols_2017 = set(df_2017.columns)
    cols_2021 = set(df_2021.columns)

    cycle_specific: list[str] = []

    for feature in candidate_features:
        in_2017 = feature in cols_2017
        in_2021 = feature in cols_2021

        if in_2017 and in_2021:
            continue  # Present in both — no action needed.

        cycle_specific.append(feature)

        if in_2017 and not in_2021:
            logger.warning(
                "Candidate feature '%s' is present in 2017-2020 but MISSING "
                "from 2021-2023.",
                feature,
            )
        elif in_2021 and not in_2017:
            logger.warning(
                "Candidate feature '%s' is present in 2021-2023 but MISSING "
                "from 2017-2020.",
                feature,
            )
        else:
            logger.warning(
                "Candidate feature '%s' is MISSING from BOTH cycles.",
                feature,
            )

    return cycle_specific


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def _build_download_spec() -> dict[str, list[tuple[str, str]]]:
    """Build the cycles dict expected by download_nhanes_modules."""
    spec: dict[str, list[tuple[str, str]]] = {}
    for cycle_name, module_map in CYCLE_FILES.items():
        base_url = CDC_BASE_URLS[cycle_name]
        file_list: list[tuple[str, str]] = []
        for local_name in module_map.values():
            # CDC stores files with uppercase .XPT extension.
            remote_name = local_name.upper().replace(".XPT", ".XPT")
            url = base_url.format(filename=remote_name)
            file_list.append((local_name, url))
        spec[cycle_name] = file_list
    return spec


if __name__ == "__main__":
    raw_dir = PROJECT_ROOT / "data" / "raw"
    processed_dir = PROJECT_ROOT / "data" / "processed"
    config_path = PROJECT_ROOT / "config" / "features.yaml"

    # 1. Load feature configuration.
    logger.info("Loading feature configuration from %s", config_path)
    with config_path.open("r", encoding="utf-8") as fh:
        features_cfg: dict[str, Any] = yaml.safe_load(fh)

    # 2. Download (or skip cached) XPT files.
    download_spec = _build_download_spec()
    download_nhanes_modules(download_spec, raw_dir)

    # 3. Merge each cycle.
    df_2017 = merge_cycle("2017-2020", raw_dir)
    df_2021 = merge_cycle("2021-2023", raw_dir)

    # 4. Concatenate both cycles.
    df_combined = pd.concat([df_2017, df_2021], ignore_index=True)

    logger.info(
        "Combined DataFrame — %d total rows, %d columns",
        len(df_combined),
        df_combined.shape[1],
    )

    # 5. Save to parquet.
    processed_dir.mkdir(parents=True, exist_ok=True)
    output_path = processed_dir / "cohort_raw.parquet"
    df_combined.to_parquet(output_path, index=False)
    logger.info("Saved combined DataFrame to %s", output_path)

    # 6. Flag cycle-specific candidate features.
    cycle_specific = flag_cycle_specific_features(df_2017, df_2021, features_cfg)
    if cycle_specific:
        logger.warning(
            "%d candidate feature(s) are cycle-specific: %s",
            len(cycle_specific),
            cycle_specific,
        )
    else:
        logger.info("All candidate features are present in both cycles.")
