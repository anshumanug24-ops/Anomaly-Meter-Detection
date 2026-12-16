"""
feature_engineering.py
-----------------------
Builds daily theft-detection features from your 3 tables:

  1. household_metadata.csv
       Region, Household type, household_id, Deployment type, deployment_id
  2. daily_consumption.csv
       Region, Household type, household_id, Deployment type, deployment_id,
       Date, Daily consumption (kWh)
  3. block_load.csv
       deployment_id, block, date, Load (kW)
       -> 96 blocks/day, each block = 15 minutes (block 1 = 00:00-00:15, ...
          block 96 = 23:45-24:00). If your blocks start at 0 instead of 1,
          change BLOCK_START below to 0.

OUTPUT:
    ../data/daily_features.csv - one row per (deployment_id, date) with
    engineered features, ready for the Isolation Forest.
"""

from pathlib import Path

import pandas as pd
import numpy as np

# ---- CONFIG ----
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
METADATA_PATH = DATA_DIR / "Household-Deployment basic info.xlsx"
DAILY_PATH = DATA_DIR / "eMAR daily consumption.csv"
BLOCK_PATH = DATA_DIR / "eMARC load blocks.csv"
OUTPUT_PATH = DATA_DIR / "daily_features.csv"

BLOCKS_PER_DAY = 96
BLOCK_MINUTES = 15
BLOCK_START = 1  # set to 0 if your 'block' column starts counting at 0

NIGHT_START_HOUR = 23
NIGHT_END_HOUR = 5  # exclusive


def block_to_hour(block: int) -> int:
    idx = block - BLOCK_START
    minutes_from_midnight = idx * BLOCK_MINUTES
    hour = (minutes_from_midnight // 60) % 24
    return hour


def load_tables():
    metadata_path = METADATA_PATH if METADATA_PATH.is_file() else DATA_DIR / "household_metadata.csv"
    daily_path = DAILY_PATH if DAILY_PATH.is_file() else DATA_DIR / "daily_consumption.csv"
    block_path = BLOCK_PATH if BLOCK_PATH.is_file() else DATA_DIR / "block_load.csv"

    missing = [str(path) for path in (metadata_path, daily_path, block_path) if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Required input CSV file(s) not found: " + ", ".join(missing)
            + ". Add the three source tables under the project's data/ folder."
        )
    metadata = (
        pd.read_excel(metadata_path)
        if metadata_path.suffix.lower() in {".xlsx", ".xls"}
        else pd.read_csv(metadata_path, encoding="latin1")
    )
    daily = pd.read_csv(daily_path)
    blocks = pd.read_csv(block_path)
    required = {
        "household_metadata.csv": (metadata, {"deployment_id"}),
        "daily_consumption.csv": (daily, {"deployment_id", "Date", "Daily consumption (kWh)"}),
        "block_load.csv": (blocks, {"deployment_id", "date", "block", "Load (kW)"}),
    }
    for filename, (frame, columns) in required.items():
        absent = columns.difference(frame.columns)
        if absent:
            raise ValueError(f"{filename} is missing required column(s): {', '.join(sorted(absent))}")
    return metadata, daily, blocks


def build_block_features(blocks: pd.DataFrame) -> pd.DataFrame:
    blocks = blocks.copy()
    blocks["hour"] = blocks["block"].apply(block_to_hour)
    blocks["is_night"] = (blocks["hour"] >= NIGHT_START_HOUR) | (blocks["hour"] < NIGHT_END_HOUR)
    blocks["block_kwh"] = blocks["Load (kW)"] * (BLOCK_MINUTES / 60)

    grouped = blocks.groupby(["deployment_id", "date"])

    features = grouped.apply(
        lambda g: pd.Series({
            "zero_hours": (g["Load (kW)"] < 0.01).sum() * (BLOCK_MINUTES / 60),
            "night_kwh": g.loc[g["is_night"], "block_kwh"].sum(),
            "block_total_kwh": g["block_kwh"].sum(),
        })
    ).reset_index()

    return features


def merge_all(metadata, daily, block_features) -> pd.DataFrame:
    daily = daily.rename(columns={"Date": "date", "Daily consumption (kWh)": "total_kwh"})
    daily["date"] = pd.to_datetime(daily["date"], format="mixed", dayfirst=True).dt.date
    block_features["date"] = pd.to_datetime(block_features["date"], format="mixed", dayfirst=True).dt.date

    df = daily.merge(block_features, on=["deployment_id", "date"], how="inner")
    df["night_ratio"] = np.where(df["total_kwh"] > 0, df["night_kwh"] / df["total_kwh"], 0)

    meta_cols = [c for c in metadata.columns if c not in df.columns] + ["deployment_id"]
    metadata_unique = metadata[meta_cols].drop_duplicates(subset="deployment_id")
    df = df.merge(metadata_unique, on="deployment_id", how="left")

    return df


def add_baseline_deviation(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["deployment_id", "date"])
    df["rolling_avg_7obs"] = (
        df.groupby("deployment_id")["total_kwh"]
        .transform(lambda x: x.shift(1).rolling(window=7, min_periods=3).mean())
    )
    df["baseline_dev"] = np.where(
        df["rolling_avg_7obs"] > 0,
        (df["total_kwh"] - df["rolling_avg_7obs"]) / df["rolling_avg_7obs"],
        0,
    )
    df = df.dropna(subset=["rolling_avg_7obs"])
    return df


def main():
    print("Loading tables...")
    metadata, daily, blocks = load_tables()

    print("Computing block-level features (zero_hours, night usage)...")
    block_features = build_block_features(blocks)

    print("Merging daily consumption + block features + metadata...")
    df = merge_all(metadata, daily, block_features)

    print("Adding baseline deviation from the preceding seven observations...")
    df = add_baseline_deviation(df)

    final_cols = [
        "deployment_id", "household_id", "Region", "Household type", "Deployment type",
        "date", "total_kwh", "zero_hours", "night_ratio", "baseline_dev",
    ]
    final_cols = [c for c in final_cols if c in df.columns]
    df = df[final_cols]

    if df.empty:
        raise ValueError("No meter-days remain after joining the input tables and building rolling baselines.")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Done. Saved {len(df)} deployment-day rows to {OUTPUT_PATH}")
    print(df.head())


if __name__ == "__main__":
    main()
