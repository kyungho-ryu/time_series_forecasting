import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

def create_sequences(
    df: pd.DataFrame,
    input_width: int = 128,
    horizons: list[int] = [48, 2016, 8640],
    feature_cols: list[str] | None = None,
    target_cols: list[str] | None = None,
):
    """
    Create sequences X and targets y.

    NEW (recommended):
      - If target_cols is provided, y is taken directly from df[target_cols] at the base time index.
      - This matches your new processed dataset that already contains target_48/2016/8640.

    BACKWARD COMPAT:
      - If target_cols is None, y is computed from log_price differences (old behavior).

    Returns:
      X: (N, input_width, F)
      y: (N, len(horizons))  where y[:,i] corresponds to horizon horizons[i]
    """
    df = df.copy()

    # Default feature columns
    if feature_cols is None:
        feature_cols = ["open", "high", "low", "close", "volume"]

    # Basic length check
    if len(df) < input_width:
        return np.array([]), np.array([])

    # Features matrix
    features = df[feature_cols].to_numpy(dtype=float)  # (N, F)

    # Sliding windows for X
    # windows shape: (N - W + 1, W, F)
    windows = sliding_window_view(features, window_shape=input_width, axis=0)
    n_samples = windows.shape[0]

    # Base indices: last index of each window
    # window 0 covers [0..W-1] -> base idx = W-1
    base_indices = np.arange(input_width - 1, input_width - 1 + n_samples)

    X_out = windows  # (n_samples, W, F)

    # --------------------------
    # NEW: y from target columns
    # --------------------------
    if target_cols is not None:
        y_mat = df[target_cols].to_numpy(dtype=float)  # (N, K)
        y_out = y_mat[base_indices]                    # (n_samples, K)
        return X_out, y_out

    # --------------------------
    # OLD: y from log_price diffs
    # --------------------------
    if "log_price" not in df.columns:
        df["log_price"] = np.log(df["close"].astype(float))

    prices = df["log_price"].to_numpy(dtype=float)  # (N,)

    # We must ensure future indices exist: base_idx + max(h) < N
    max_h = max(horizons)
    valid_mask = base_indices + max_h < len(df)
    if not np.any(valid_mask):
        return np.array([]), np.array([])

    X_out = X_out[valid_mask]
    base_indices = base_indices[valid_mask]
    base_prices = prices[base_indices]

    y_list = []
    for h in horizons:
        target_prices = prices[base_indices + h]
        y_list.append(target_prices - base_prices)

    y_out = np.stack(y_list, axis=1)  # (n_samples, len(horizons))
    return X_out, y_out

