import argparse
from pathlib import Path
import json

import numpy as np
import pandas as pd


# ----------------------------
# Utils
# ----------------------------
def sin_cos_time_features(dt_index: pd.DatetimeIndex) -> pd.DataFrame:
    """Known-future time features (no leakage)."""
    # hour of day [0..23]
    hour = dt_index.hour.values
    hour_rad = 2 * np.pi * hour / 24.0
    hour_sin = np.sin(hour_rad)
    hour_cos = np.cos(hour_rad)

    # day of week [0..6] (Mon=0)
    dow = dt_index.dayofweek.values
    dow_rad = 2 * np.pi * dow / 7.0
    dow_sin = np.sin(dow_rad)
    dow_cos = np.cos(dow_rad)

    return pd.DataFrame(
        {
            "hour_sin": hour_sin,
            "hour_cos": hour_cos,
            "dow_sin": dow_sin,
            "dow_cos": dow_cos,
        },
        index=dt_index,
    )


def ensure_sorted_unique(df: pd.DataFrame, time_col: str) -> pd.DataFrame:
    df = df.copy()
    df[time_col] = pd.to_datetime(df[time_col], utc=True, errors="coerce")
    df = df.dropna(subset=[time_col])
    df = df.sort_values(time_col)
    # 중복 타임스탬프 제거(마지막 값 유지)
    df = df.drop_duplicates(subset=[time_col], keep="last")
    return df


def build_base_features(df: pd.DataFrame, prefix: str = "") -> pd.DataFrame:
    """
    Build observed-past features from OHLCV for one asset.
    Returns DataFrame indexed by dttm with prefixed column names.
    """
    out = df.copy()
    # Basic transforms
    out["log_close"] = np.log(out["close"].astype(float))
    out["log_volume"] = np.log1p(out["volume"].astype(float))

    # 1-step log return
    out["r_1"] = out["log_close"].diff()

    # Volume change (log-volume diff)
    out["v_chg"] = out["log_volume"].diff()

    # High-low range normalized by close
    out["hl_range"] = (out["high"].astype(float) - out["low"].astype(float)) / out["close"].astype(float)

    # Realized volatility proxy for 4h (48 * 5min = 240min)
    out["rv_4h"] = out["r_1"].rolling(window=48, min_periods=48).std()

    # Create selected lags of return (you can expand this list later)
    lag_list = [1, 2, 3, 6, 12, 48]
    for k in lag_list:
        out[f"r_lag_{k}"] = out["r_1"].shift(k)

    # Keep only feature columns we want (before shifting)
    keep_cols = [
        "r_1",
        "rv_4h",
        "v_chg",
        "hl_range",
    ] + [f"r_lag_{k}" for k in lag_list]

    out = out[keep_cols]

    # Prefix columns (for A exogenous)
    if prefix:
        out = out.add_prefix(prefix)

    return out


def build_targets_from_close(df_b: pd.DataFrame, horizons: list[int]) -> pd.DataFrame:
    """
    Target: cumulative log return over horizon H:
    target_H = log(close[t+H]) - log(close[t])
    """
    close = df_b["close"].astype(float)
    log_close = np.log(close)

    targets = {}
    for H in horizons:
        targets[f"target_{H}"] = (log_close.shift(-H) - log_close)

    return pd.DataFrame(targets, index=df_b.index)


def safe_shift_features(df_feat: pd.DataFrame, exclude_cols: list[str]) -> pd.DataFrame:
    """
    Shift observed features by 1 step to avoid using information at time t for predicting t+H.
    Known-future and static cols are excluded.
    """
    df_out = df_feat.copy()
    shift_cols = [c for c in df_out.columns if c not in exclude_cols]
    df_out[shift_cols] = df_out[shift_cols].shift(1)
    return df_out


# ----------------------------
# Main pipeline
# ----------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project_root", type=str, default="C:/kyungho/project/time_series_forecasting")
    parser.add_argument("--raw_a", type=str, default="data/A/stock-A.csv")
    parser.add_argument("--raw_b", type=str, default="data/A/stock-B.csv")
    parser.add_argument("--time_col", type=str, default="dttm")
    parser.add_argument("--out_dir", type=str, default="data/processed")
    parser.add_argument("--split_ratio", type=float, default=0.8)
    parser.add_argument("--dropna", action="store_true", default=True)
    parser.add_argument("--no_exogenous_a", action="store_true", help="If set, do NOT include A exogenous features.")
    args = parser.parse_args()

    project_root = Path(args.project_root)
    raw_a_path = project_root / args.raw_a
    raw_b_path = project_root / args.raw_b
    out_dir = project_root / args.out_dir

    out_dir.mkdir(parents=True, exist_ok=True)

    # Horizons for 5-min bars: 4h=48, 1w=2016, 1m=8640
    horizons = [48, 2016, 8640]

    print(f"[1] Loading raw data")
    print(f" - A: {raw_a_path}")
    print(f" - B: {raw_b_path}")

    df_a = pd.read_csv(raw_a_path)
    df_b = pd.read_csv(raw_b_path)

    # Basic cleanup
    df_a = ensure_sorted_unique(df_a, args.time_col)
    df_b = ensure_sorted_unique(df_b, args.time_col)

    # Set index
    df_a = df_a.set_index(args.time_col)
    df_b = df_b.set_index(args.time_col)

    # Keep only needed OHLCV
    need_cols = ["open", "high", "low", "close", "volume"]
    df_a = df_a[need_cols].copy()
    df_b = df_b[need_cols].copy()

    # Align timestamps (inner join to ensure both have values at same timestamps)
    # If you want to allow missing A, you can later switch to left join + ffill, but inner is safest.
    idx = df_a.index.intersection(df_b.index)
    df_a = df_a.loc[idx].copy()
    df_b = df_b.loc[idx].copy()

    print(f"[2] After alignment: n={len(idx):,} rows")

    # Build features
    feat_b = build_base_features(df_b, prefix="")  # B's observed past
    time_feat = sin_cos_time_features(df_b.index)  # Known future (safe)
    targets = build_targets_from_close(df_b, horizons=horizons)

    # Optional: add A exogenous features (Rule 6)
    if args.no_exogenous_a:
        feat_a = None
        print("[3] Exogenous A features: OFF")
    else:
        feat_a = build_base_features(df_a, prefix="a_")  # A's observed past
        # simple spread features (past-based)
        # r_spread = r_B - r_A (both are past-based after shifting)
        # We'll add after shifting to keep it consistent.
        print("[3] Exogenous A features: ON")

    # Assemble full frame (before shifting)
    df_all = pd.concat([feat_b, time_feat], axis=1)

    # Static feature (for TFT concept; here constant because dataset is for B prediction)
    df_all["asset_id"] = 1

    if feat_a is not None:
        df_all = pd.concat([df_all, feat_a], axis=1)

    # Shift observed features by 1 to avoid leakage
    # Exclude known-future + static
    exclude_from_shift = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "asset_id"]
    df_all = safe_shift_features(df_all, exclude_cols=exclude_from_shift)

    # Add spread AFTER shift (ensures no leakage via alignment)
    if feat_a is not None:
        if "r_1" in df_all.columns and "a_r_1" in df_all.columns:
            df_all["r_spread"] = df_all["r_1"] - df_all["a_r_1"]

    # Add targets (no shift)
    df_all = pd.concat([df_all, targets], axis=1)

    # Drop NaNs (from rolling, shifting, targets near the end)
    if args.dropna:
        before = len(df_all)
        df_all = df_all.dropna()
        after = len(df_all)
        print(f"[4] dropna: {before:,} -> {after:,} rows")

    # Train/Test split (time-based)
    n = len(df_all)
    split = int(n * args.split_ratio)
    df_train = df_all.iloc[:split].copy()
    df_test = df_all.iloc[split:].copy()

    train_path = out_dir / "train.csv"
    test_path = out_dir / "test.csv"
    df_train.to_csv(train_path, index=True)
    df_test.to_csv(test_path, index=True)

    # Save meta
    feature_cols = [c for c in df_all.columns if not c.startswith("target_")]
    meta = {
        "horizons": horizons,
        "split_ratio": args.split_ratio,
        "n_total": n,
        "n_train": len(df_train),
        "n_test": len(df_test),
        "feature_cols": feature_cols,
        "target_cols": [f"target_{h}" for h in horizons],
        "known_future_cols": ["hour_sin", "hour_cos", "dow_sin", "dow_cos"],
        "static_cols": ["asset_id"],
        "exogenous_a": (not args.no_exogenous_a),
    }
    meta_path = out_dir / "meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("[DONE] Saved:")
    print(f" - {train_path}")
    print(f" - {test_path}")
    print(f" - {meta_path}")
    print("\n[INFO] feature_cols (for training):")
    print(feature_cols)


if __name__ == "__main__":
    main()
