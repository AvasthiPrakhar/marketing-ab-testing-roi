"""
Phase 1: Schema-enforced ingestion, integrity validation, and Parquet staging
for the Marketing A/B Testing dataset using modern Pandas 3.x + PyArrow.
"""

import logging
import sys
from pathlib import Path

import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("phase1_ingest")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_CSV_PATH = PROJECT_ROOT / "data" / "raw" / "marketing_AB.csv"
PROCESSED_PARQUET_PATH = PROJECT_ROOT / "data" / "processed" / "cleaned_experiment.parquet"

EXPECTED_RAW_COLUMNS = [
    "user id",
    "test group",
    "converted",
    "total ads",
    "most ads day",
    "most ads hour",
]

VALID_GROUPS = {"ad", "psa"}
VALID_DAYS = {
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
}


def ingest_and_validate() -> None:
    """Validate raw CSV, enforce strict types, run integrity checks, and write Parquet."""
    if not RAW_CSV_PATH.is_file():
        raise FileNotFoundError(
            f"Dataset not found at {RAW_CSV_PATH}. Download marketing_AB.csv from Kaggle first."
        )

    logger.info("Reading raw CSV with Pandas %s: %s", pd.__version__, RAW_CSV_PATH)

    # usecols drops the unnamed CSV index cleanly; explicit dtypes prevent silent type bugs
    df = pd.read_csv(
        RAW_CSV_PATH,
        usecols=EXPECTED_RAW_COLUMNS,
        dtype={
            "user id": "int64",
            "test group": "string",
            "converted": "string",
            "total ads": "int64",
            "most ads day": "string",
            "most ads hour": "int8",
        },
    )

    df = df.rename(
        columns={
            "user id": "user_id",
            "test group": "test_group",
            "converted": "converted_raw",
            "total ads": "total_ads",
            "most ads day": "most_ads_day",
            "most ads hour": "most_ads_hour",
        }
    )

    df["test_group"] = df["test_group"].str.strip().str.lower()
    df["most_ads_day"] = df["most_ads_day"].str.strip()
    conv_clean = df["converted_raw"].str.strip().str.lower()

    # Explicitly check boolean strings before converting so typos never silently become False
    if conv_clean.isna().any():
        raise ValueError("NULL values found in `converted` column.")
    invalid_conv = set(conv_clean.unique()) - {"true", "false"}
    if invalid_conv:
        raise ValueError(f"Unexpected values in `converted`: {invalid_conv}")

    df["converted"] = (conv_clean == "true").astype("bool")
    df = df.drop(columns=["converted_raw"]).sort_values("user_id", ignore_index=True)

    # --- Strict Data Integrity Assertions ---
    row_count = len(df)
    logger.info("Loaded %s rows and %d columns.", f"{row_count:,}", df.shape[1])

    null_counts = df.isna().sum()
    if (null_counts > 0).any():
        raise ValueError(f"Unexpected NULL values found:\n{null_counts[null_counts > 0]}")

    unique_users = df["user_id"].nunique()
    if unique_users != row_count:
        raise ValueError(
            f"Duplicate user_ids detected! Rows={row_count:,}, Unique={unique_users:,}"
        )

    observed_groups = set(df["test_group"].unique())
    if observed_groups != VALID_GROUPS:
        raise ValueError(f"Unexpected test_group values: {observed_groups}")

    observed_days = set(df["most_ads_day"].unique())
    if not observed_days.issubset(VALID_DAYS):
        raise ValueError(f"Unexpected most_ads_day values: {observed_days - VALID_DAYS}")

    min_hour, max_hour = int(df["most_ads_hour"].min()), int(df["most_ads_hour"].max())
    if min_hour < 0 or max_hour > 23:
        raise ValueError(f"most_ads_hour out of range [0, 23]: [{min_hour}, {max_hour}]")

    min_ads = int(df["total_ads"].min())
    if min_ads < 1:
        raise ValueError(f"Unexpected non-positive total_ads found: min={min_ads}")

    logger.info(
        "All integrity checks PASSED | Unique users: %s | Nulls: 0 | Groups: %s | Hours: %d..%d | Min ads: %d",
        f"{unique_users:,}",
        sorted(observed_groups),
        min_hour,
        max_hour,
        min_ads,
    )

    PROCESSED_PARQUET_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(PROCESSED_PARQUET_PATH, index=False, compression="zstd", engine="pyarrow")
    size_mb = PROCESSED_PARQUET_PATH.stat().st_size / (1024 * 1024)
    logger.info("Saved cleaned Parquet -> %s (%.2f MB)", PROCESSED_PARQUET_PATH, size_mb)


if __name__ == "__main__":
    try:
        ingest_and_validate()
    except Exception as exc:
        logger.error("Phase 1 failed: %s", exc)
        sys.exit(1)