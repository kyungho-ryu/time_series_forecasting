from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import pandas as pd


REQUIRED_COLUMNS = {"dttm", "open", "high", "low", "close", "volume"}


@dataclass(frozen=True)
class LoadedSeries:
    name: str
    df: pd.DataFrame


def load_ohlcv_csv(csv_path: str | Path, name: str) -> LoadedSeries:
    """
    Load OHLCV CSV with columns:
      dttm, open, high, low, close, volume

    - Parses dttm to pandas datetime
    - Sorts by time
    - Drops duplicate timestamps (keeps last)
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)

    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in {csv_path.name}: {sorted(missing)}")

    df["dttm"] = pd.to_datetime(df["dttm"], utc=True, errors="coerce")
    df = df.dropna(subset=["dttm"]).sort_values("dttm")

    # 동일 시각 캔들이 있을 경우 마지막 값 사용
    df = df.drop_duplicates(subset=["dttm"], keep="last")

    # 분석 편의상 index로 사용
    df = df.set_index("dttm")

    # 숫자형 보장
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["close"])  # 수익률 계산에 close 필요

    return LoadedSeries(name=name, df=df)
