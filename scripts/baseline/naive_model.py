import json
from pathlib import Path
import numpy as np
import pandas as pd

import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))

from src.data_utils import create_sequences

PROJECT_ROOT = Path(__file__).resolve().parents[2]

def main():
    processed_dir = PROJECT_ROOT / "data" / "processed"
    meta = json.loads((processed_dir / "meta.json").read_text(encoding="utf-8"))

    feature_cols = meta["feature_cols"]
    target_cols  = meta["target_cols"]
    horizons     = meta["horizons"]

    df_test = pd.read_csv(processed_dir / "test.csv")

    INPUT_WIDTH = 128
    X_test, y_test = create_sequences(
        df_test,
        input_width=INPUT_WIDTH,
        horizons=horizons,
        feature_cols=feature_cols,
        target_cols=target_cols
    )

    print(f"X_test shape: {X_test.shape} (should be N, {INPUT_WIDTH}, F)")
    print(f"y_test shape: {y_test.shape} (should be N, {len(horizons)})")

    # Naive prediction: all zeros (zero cumulative return)
    y_pred = np.zeros_like(y_test)

    print("\n[Naive (Zero) on PROCESSED TEST]")
    print("=" * 70)

    for i, H in enumerate(horizons):
        y_true = y_test[:, i]
        rmse = np.sqrt(np.mean((y_true - 0.0) ** 2))
        mae  = np.mean(np.abs(y_true - 0.0))

        # Optional: mean/std diagnostic
        mu  = float(np.mean(y_true))
        std = float(np.std(y_true))
        # RMSE^2 = std^2 + mean^2
        implied = np.sqrt(max(0.0, rmse**2 - std**2))

        print(f"H={H:5d} | MAE={mae:.5f} | RMSE={rmse:.5f} | mean={mu:.5f} | std={std:.5f} | |mean|~{implied:.5f}")

    print("=" * 70)

if __name__ == "__main__":
    main()
