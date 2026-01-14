from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd

from src.io_utils import load_ohlcv_csv


def integrity_report(df: pd.DataFrame, name: str, expected_freq: str = "5min") -> pd.Series:
    # df: index = dttm (UTC), sorted, duplicates removed (load_ohlcv_csv에서 처리)
    idx = df.index

    # 1) basic counts
    n = len(df)

    # 2) time diffs
    dt = idx.to_series().diff().dropna()
    expected = pd.Timedelta(expected_freq)

    n_dt = len(dt)
    n_expected = int((dt == expected).sum())
    n_smaller = int((dt < expected).sum())   # 매우 드문 케이스(중복/잘못된 시간)
    n_larger = int((dt > expected).sum())    # 결측 캔들, 휴장, 갭 등

    # 가장 큰 갭
    max_gap = dt.max() if n_dt > 0 else pd.Timedelta(0)

    # 3) invalid values
    close_nonpos = int((df["close"] <= 0).sum())
    vol_neg = int((df["volume"] < 0).sum())

    # 4) missing values
    nan_close = int(df["close"].isna().sum())
    nan_any = int(df.isna().any(axis=1).sum())

    out = {
        "series": name,
        "n_rows": n,
        "time_start": idx.min(),
        "time_end": idx.max(),
        "n_diffs": n_dt,
        "expected_freq": expected_freq,
        "n_dt_eq_expected": n_expected,
        "ratio_dt_eq_expected": (n_expected / n_dt) if n_dt > 0 else float("nan"),
        "n_dt_gt_expected": n_larger,
        "n_dt_lt_expected": n_smaller,
        "max_gap": max_gap,
        "close_nonpositive": close_nonpos,
        "volume_negative": vol_neg,
        "nan_close": nan_close,
        "nan_rows_any": nan_any,
    }
    return pd.Series(out)


def main():
    parser = argparse.ArgumentParser(description="Time-series data integrity checks (ordering, gaps, invalid values).")
    parser.add_argument("--data_dir", type=str, default="data/A")
    parser.add_argument("--a_name", type=str, default="A")
    parser.add_argument("--b_name", type=str, default="B")
    parser.add_argument("--a_file", type=str, default="stock-A.csv")
    parser.add_argument("--b_file", type=str, default="stock-B.csv")
    parser.add_argument("--expected_freq", type=str, default="5min")
    parser.add_argument("--out_dir", type=str, default="outputs/tables")
    args = parser.parse_args()

    PROJECT_ROOT = Path(__file__).resolve().parents[2]

    data_dir = Path(args.data_dir)
    if not data_dir.is_absolute():
        data_dir = (PROJECT_ROOT / data_dir).resolve()

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = (PROJECT_ROOT / out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    a = load_ohlcv_csv(data_dir / args.a_file, name=args.a_name)
    b = load_ohlcv_csv(data_dir / args.b_file, name=args.b_name)

    rep_a = integrity_report(a.df, args.a_name, expected_freq=args.expected_freq)
    rep_b = integrity_report(b.df, args.b_name, expected_freq=args.expected_freq)

    report_df = pd.DataFrame([rep_a, rep_b]).set_index("series")
    save_path = out_dir / "integrity_report.csv"
    report_df.to_csv(save_path, encoding="utf-8-sig")

    print("\n=== Integrity Report ===")
    cols = [
        "n_rows", "time_start", "time_end",
        "ratio_dt_eq_expected", "n_dt_gt_expected", "max_gap",
        "close_nonpositive", "volume_negative", "nan_close"
    ]
    print(report_df[cols])
    print(f"\nSaved: {save_path.as_posix()}")


if __name__ == "__main__":
    main()
