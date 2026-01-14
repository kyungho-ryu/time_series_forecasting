import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

# =========================================================
# Path 설정: scripts/ 아래에서 실행해도 프로젝트 루트 잡히게
# =========================================================
ROOT = Path(__file__).resolve().parents[2]   # project_root/scripts/*.py 라고 가정
DATA_DIR = ROOT / "data"

def load_close(csv_path: Path) -> pd.Series:
    df = pd.read_csv(csv_path)
    # 컬럼명이 다를 수 있으니 필요하면 여기만 수정
    # 예: "Close", "close", "Adj Close" 등
    close_col = None
    for c in ["Close", "close", "Adj Close", "adj_close"]:
        if c in df.columns:
            close_col = c
            break
    if close_col is None:
        raise ValueError(f"Close column not found in {csv_path.name}. columns={list(df.columns)}")

    # 시간 컬럼도 프로젝트에 맞게 조정 가능
    if "Datetime" in df.columns:
        df["Datetime"] = pd.to_datetime(df["Datetime"], utc=True, errors="coerce")
        df = df.sort_values("Datetime").set_index("Datetime")
    elif "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"], utc=True, errors="coerce")
        df = df.sort_values("Date").set_index("Date")

    s = df[close_col].astype(float).dropna()
    return s

def log_return(close: pd.Series) -> pd.Series:
    return np.log(close).diff().dropna()

def plot_series_acf_pacf(series: pd.Series, title_prefix: str, lags: int = 60, out_dir: Path | None = None):
    fig = plt.figure(figsize=(12, 8))

    ax1 = fig.add_subplot(3, 1, 1)
    series.plot(ax=ax1)
    ax1.set_title(f"{title_prefix} | Time series")

    ax2 = fig.add_subplot(3, 1, 2)
    plot_acf(series, lags=lags, ax=ax2)
    ax2.set_title(f"{title_prefix} | ACF (lags={lags})")

    ax3 = fig.add_subplot(3, 1, 3)
    plot_pacf(series, lags=lags, ax=ax3, method="ywm")
    ax3.set_title(f"{title_prefix} | PACF (lags={lags})")

    plt.tight_layout()

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        fname = title_prefix.replace(" ", "_").replace("|", "").replace("/", "_")
        fig.savefig(out_dir / f"{fname}_acf_pacf.png", dpi=200)

    plt.show()

def main():
    out_dir = ROOT / "outputs" / "acf_pacf"

    for sym in ["A", "B"]:
        csv_path = DATA_DIR / "A" / f"stock-{sym}.csv"   # 너 구조에 맞게 필요하면 수정
        close = load_close(csv_path)

        # 1) 로그 가격(level)
        log_price = np.log(close).dropna()
        plot_series_acf_pacf(log_price, f"{sym} | log price", lags=60, out_dir=out_dir)

        # 2) 로그 수익률(return)
        lr = log_return(close)
        plot_series_acf_pacf(lr, f"{sym} | log return", lags=60, out_dir=out_dir)

if __name__ == "__main__":
    main()
