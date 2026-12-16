"""
train_model.py
----------------
Trains the Isolation Forest model on the engineered features and flags
the riskiest meter-days.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import IsolationForest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "models"
INPUT_PATH = DATA_DIR / "daily_features.csv"
MODEL_OUTPUT_PATH = MODEL_DIR / "isolation_forest.pkl"
RESULTS_OUTPUT_PATH = DATA_DIR / "flagged_meters.csv"

FEATURE_COLS = ["total_kwh", "zero_hours", "night_ratio", "baseline_dev"]
CONTAMINATION = 0.08  # flag the riskiest ~8% of meter-days


def train(df: pd.DataFrame) -> IsolationForest:
    missing = set(FEATURE_COLS).difference(df.columns)
    if missing:
        raise ValueError(f"Feature file is missing required column(s): {', '.join(sorted(missing))}")
    if df.empty:
        raise ValueError("Feature file is empty; run feature_engineering.py with valid input data first.")
    if not np.isfinite(df[FEATURE_COLS].to_numpy(dtype=float)).all():
        raise ValueError("Feature data contains missing or non-finite values; clean or rebuild it before training.")
    model = IsolationForest(
        n_estimators=200,
        contamination=CONTAMINATION,
        random_state=42,
    )
    model.fit(df[FEATURE_COLS])
    return model


def score_and_flag(df: pd.DataFrame, model: IsolationForest) -> pd.DataFrame:
    df = df.copy()
    df["anomaly_score"] = -model.decision_function(df[FEATURE_COLS])
    df["is_flagged"] = model.predict(df[FEATURE_COLS]) == -1
    return df.sort_values("anomaly_score", ascending=False)


def main():
    if not INPUT_PATH.is_file():
        raise FileNotFoundError(
            f"Feature file not found: {INPUT_PATH}. Run src/feature_engineering.py first."
        )
    print("Loading engineered features...")
    df = pd.read_csv(INPUT_PATH, parse_dates=["date"])

    print(f"Training Isolation Forest on {len(df)} meter-days...")
    model = train(df)

    print("Scoring and flagging...")
    results = score_and_flag(df, model)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_OUTPUT_PATH)
    results.to_csv(RESULTS_OUTPUT_PATH, index=False)

    n_flagged = results["is_flagged"].sum()
    print(f"Done. {n_flagged} of {len(results)} meter-days flagged ({n_flagged/len(results):.1%}).")
    print(f"Model saved to {MODEL_OUTPUT_PATH}")
    print(f"Results saved to {RESULTS_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
