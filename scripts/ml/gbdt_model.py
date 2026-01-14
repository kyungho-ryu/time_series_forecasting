import sys
print("Script started...", flush=True)
import argparse
from pathlib import Path
from datetime import datetime
import json
import random

import numpy as np
import pandas as pd

from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
import joblib

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))


def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def ensure_time_sorted(df: pd.DataFrame) -> pd.DataFrame:
    if "dttm" in df.columns:
        return df.sort_values("dttm").reset_index(drop=True)
    return df.reset_index(drop=True)


def apply_recent_window(df_train: pd.DataFrame, window_pct: float) -> pd.DataFrame:
    """Keep only most recent window_pct rows from time-sorted df_train."""
    if window_pct is None or window_pct >= 1.0:
        return df_train
    if window_pct <= 0:
        raise ValueError("window_pct must be in (0, 1].")
    n = len(df_train)
    start = int(np.floor((1.0 - window_pct) * n))
    return df_train.iloc[start:].reset_index(drop=True)


def split_train_val_time(df_train: pd.DataFrame, val_pct: float):
    """Time-based split: last val_pct chunk is validation."""
    if val_pct <= 0.0:
        return df_train, df_train.iloc[0:0].copy()
    n = len(df_train)
    cut = int(np.floor((1.0 - val_pct) * n))
    df_tr = df_train.iloc[:cut].reset_index(drop=True)
    df_va = df_train.iloc[cut:].reset_index(drop=True)
    return df_tr, df_va


def eval_and_print(name: str, y_true: np.ndarray, y_pred: np.ndarray, horizons: list[int]):
    print(f"\n[{name}]")
    print("=" * 78)
    for i, H in enumerate(horizons):
        mae = float(mean_absolute_error(y_true[:, i], y_pred[:, i]))
        r = float(np.sqrt(mean_squared_error(y_true[:, i], y_pred[:, i])))
        m = float(np.mean(y_true[:, i]))
        s = float(np.std(y_true[:, i]))
        print(f"H={H:5d} | MAE={mae:.5f} | RMSE={r:.5f} | y_mean={m:.5f} | y_std={s:.5f}")
    print("=" * 78)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--processed_dir", type=str, default=str(PROJECT_ROOT / "data" / "processed"))
    parser.add_argument("--runs_dir", type=str, default=str(PROJECT_ROOT / "runs" / "gbdt_phaseB"))

    # Rolling window (Phase B)
    parser.add_argument("--window_pct", type=float, default=0.4, help="Use only most recent pct of train (e.g., 0.2,0.3,0.4).")
    parser.add_argument("--val_pct", type=float, default=0.1, help="Time-split val from train tail (LightGBM early stopping).")
    parser.add_argument("--bias_correct", action="store_true", help="Apply bias correction using validation set mean shift.")
    
    # Ablation Study
    parser.add_argument("--ablation", type=str, default="no_vol", choices=["full", "no_a", "no_vol"],
                        help="Feature set ablation: 'full', 'no_a' (remove A/spread), 'no_vol' (remove rv/hl).")

    # LightGBM (if installed)
    parser.add_argument("--n_estimators", type=int, default=3000)
    parser.add_argument("--learning_rate", type=float, default=0.03)
    parser.add_argument("--num_leaves", type=int, default=63)
    parser.add_argument("--max_depth", type=int, default=-1)
    parser.add_argument("--subsample", type=float, default=0.8)
    parser.add_argument("--colsample_bytree", type=float, default=0.8)
    parser.add_argument("--reg_lambda", type=float, default=1.0)

    args = parser.parse_args()

    processed_dir = Path(args.processed_dir)
    train_path = processed_dir / "train.csv"
    test_path = processed_dir / "test.csv"
    meta_path = processed_dir / "meta.json"

    if not train_path.exists() or not test_path.exists() or not meta_path.exists():
        print(f"[Error] Missing files in {processed_dir}. Need train.csv, test.csv, meta.json")
        return

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    feature_cols = metaf["feature_cols"]
    target_cols = meta["target_cols"]
    horizons = meta["horizons"]
    static_cols = meta.get("static_cols", [])

    df_train = ensure_time_sorted(pd.read_csv(train_path))
    df_test = ensure_time_sorted(pd.read_csv(test_path))

    # Phase B: recent window
    df_train_win = apply_recent_window(df_train, args.window_pct)
    df_tr, df_va = split_train_val_time(df_train_win, args.val_pct)

    # ---------------------------------------------------------
    # Feature Ablation Logic
    # ---------------------------------------------------------
    if args.ablation == "no_a":
        # Remove A-related (a_*, r_spread)
        original_len = len(feature_cols)
        feature_cols = [c for c in feature_cols if not (c.startswith("a_") or c == "r_spread")]
        print(f"\n[Ablation] 'no_a' applied. Removed {original_len - len(feature_cols)} features.")
        
    elif args.ablation == "no_vol":
        # Remove Volatility-related (rv_*, hl_range, maybe v_chg?)
        # User defined: rv_4h, a_rv_4h. Also hl_range is a vol proxy.
        original_len = len(feature_cols)
        feature_cols = [c for c in feature_cols if "rv_" not in c and "hl_range" not in c]
        print(f"\n[Ablation] 'no_vol' applied. Removed {original_len - len(feature_cols)} features.")

    print(f"[Info] n_total={meta.get('n_total')} n_train={len(df_train)} n_test={len(df_test)}")
    print(f"[Split] train(full)={len(df_train)} | train(window)={len(df_train_win)} | train_used={len(df_tr)} | val_used={len(df_va)} | test={len(df_test)}")
    print(f"[Info] Features({len(feature_cols)}): {feature_cols}")
    print(f"[Info] Targets: {target_cols} | Horizons: {horizons}")

    # Build arrays
    X_tr_df = df_tr[feature_cols].copy()
    y_tr = df_tr[target_cols].to_numpy(dtype=float)

    X_te_df = df_test[feature_cols].copy()
    y_te = df_test[target_cols].to_numpy(dtype=float)

    use_val = len(df_va) > 0
    if use_val:
        X_va_df = df_va[feature_cols].copy()
        y_va = df_va[target_cols].to_numpy(dtype=float)

    # Naive baseline
    y_pred_naive = np.zeros_like(y_te, dtype=float)
    eval_and_print("Naive (Zero) on TEST", y_te, y_pred_naive, horizons)

    # Handle categorical/static cols (asset_id)
    # If asset_id exists and has small unique count -> treat as categorical
    cat_cols = [c for c in static_cols if c in feature_cols]
    for c in cat_cols:
        # safer: category dtype
        X_tr_df[c] = X_tr_df[c].astype("category")
        X_te_df[c] = X_te_df[c].astype("category")
        if use_val:
            X_va_df[c] = X_va_df[c].astype("category")

    run_name = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.runs_dir) / f"{run_name}_win{args.window_pct}_val{args.val_pct}_{args.ablation}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Train horizon-wise models (most stable)
    models = {}
    y_pred_test = np.zeros_like(y_te, dtype=float)
    y_pred_val = np.zeros_like(y_va, dtype=float) if use_val else None

    # Try LightGBM first
    backend = None
    try:
        import lightgbm as lgb
        backend = "lgbm"
    except Exception as e:
        print(f"[Warn] LightGBM not available ({e}). Falling back to sklearn.")
        backend = "sklearn"

    if backend == "lgbm":
        print("\n[Train] Using LightGBM (robust MAE objective).")
        # Robust objective: regression_l1 (MAE)
        base_params = dict(
            objective="regression_l1",
            n_estimators=args.n_estimators,
            learning_rate=args.learning_rate,
            num_leaves=args.num_leaves,
            max_depth=args.max_depth,
            subsample=args.subsample,
            colsample_bytree=args.colsample_bytree,
            reg_lambda=args.reg_lambda,
            random_state=SEED,
            n_jobs=-1,
        )

        for i, H in enumerate(horizons):
            print(f"  - Fit H={H} ({target_cols[i]})")
            model = lgb.LGBMRegressor(**base_params)

            if use_val:
                callbacks = [
                    lgb.early_stopping(stopping_rounds=300, verbose=False),
                    lgb.log_evaluation(period=0)
                ]
                model.fit(
                    X_tr_df, y_tr[:, i],
                    eval_set=[(X_va_df, y_va[:, i])],
                    eval_metric="l1",
                    categorical_feature=cat_cols if len(cat_cols) > 0 else "auto",
                    callbacks=callbacks
                )
            else:
                model.fit(
                    X_tr_df, y_tr[:, i],
                    categorical_feature=cat_cols if len(cat_cols) > 0 else "auto",
                )

            models[H] = model
            y_pred_test[:, i] = model.predict(X_te_df)
            if use_val:
                y_pred_val[:, i] = model.predict(X_va_df)

    else:
        print("\n[Train] Using sklearn fallback (HGB + OneHot for categorical).")
        from sklearn.compose import ColumnTransformer
        from sklearn.preprocessing import OneHotEncoder
        from sklearn.impute import SimpleImputer
        from sklearn.pipeline import Pipeline
        from sklearn.ensemble import HistGradientBoostingRegressor

        num_cols = [c for c in feature_cols if c not in cat_cols]
        pre = ColumnTransformer(
            transformers=[
                ("num", Pipeline([("imp", SimpleImputer(strategy="median"))]), num_cols),
                ("cat", Pipeline([
                    ("imp", SimpleImputer(strategy="most_frequent")),
                    ("oh", OneHotEncoder(handle_unknown="ignore")),
                ]), cat_cols),
            ],
            remainder="drop",
        )

        for i, H in enumerate(horizons):
            print(f"  - Fit H={H} ({target_cols[i]})")
            reg = HistGradientBoostingRegressor(
                loss="absolute_error",
                learning_rate=0.05,
                max_depth=6,
                max_iter=800,
                random_state=SEED,
            )
            pipe = Pipeline([("pre", pre), ("reg", reg)])
            pipe.fit(X_tr_df, y_tr[:, i])
            models[H] = pipe
            y_pred_test[:, i] = pipe.predict(X_te_df)
            if use_val:
                y_pred_val[:, i] = pipe.predict(X_va_df)

    # ---------------------------------------------------------
    # Bias Correction
    # ---------------------------------------------------------
    y_pred_test_raw = y_pred_test.copy()
    
    if args.bias_correct and use_val:
        # bias_H = mean(y_val - pred_val)
        bias = np.mean(y_va - y_pred_val, axis=0)  # shape: (3,)
        print("\n[Bias Correction] Using VAL mean(y - pred)")
        for i, H in enumerate(horizons):
            print(f"  H={H:5d} | bias={bias[i]:+.6f}")
        
        # Apply correction
        y_pred_test = y_pred_test + bias.reshape(1, -1)
        
        eval_and_print("GBDT on TEST (raw, before BC)", y_te, y_pred_test_raw, horizons)
        eval_and_print("GBDT on TEST (Bias-Corrected)", y_te, y_pred_test, horizons)
    else:
        print("\n[Bias Correction] Skipped (not requested or no val split).")
        eval_and_print("GBDT on TEST (Raw)", y_te, y_pred_test, horizons)

    # Improvement vs Naive
    print("\n[Improvement vs Naive (RMSE)]")
    for i, H in enumerate(horizons):
        rmse_na = rmse(y_te[:, i], y_pred_naive[:, i])
        rmse_gb = rmse(y_te[:, i], y_pred_test[:, i])
        diff = rmse_na - rmse_gb
        pct = diff / max(1e-12, rmse_na) * 100.0
        print(f"H={H:5d} | naive={rmse_na:.5f} -> gbdt={rmse_gb:.5f} | Δ={diff:.5f} ({pct:+.2f}%)")

    # Save artifacts
    meta_out = dict(
        run_name=run_name,
        backend=backend,
        window_pct=args.window_pct,
        val_pct=args.val_pct,
        ablation=args.ablation,
        feature_cols=feature_cols,
        target_cols=target_cols,
        horizons=horizons,
        cat_cols=cat_cols,
    )
    (out_dir / "run_meta.json").write_text(json.dumps(meta_out, indent=2), encoding="utf-8")
    joblib.dump(models, out_dir / "models.joblib")

    pred_df_raw = pd.DataFrame(y_pred_test_raw, columns=[f"pred_raw_{c}" for c in target_cols])
    pred_df_bc = pd.DataFrame(y_pred_test, columns=[f"pred_bc_{c}" for c in target_cols])
    true_df = pd.DataFrame(y_te, columns=[f"true_{c}" for c in target_cols])
    
    pd.concat([pred_df_raw, pred_df_bc, true_df], axis=1).to_csv(out_dir / "test_predictions.csv", index=False)

    print(f"\n[Saved] {out_dir}")
    print("  - models.joblib")
    print("  - run_meta.json")
    print("  - test_predictions.csv")


if __name__ == "__main__":
    main()
