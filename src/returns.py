from __future__ import annotations

import numpy as np
import pandas as pd


def compute_log_returns(df: pd.DataFrame, price_col: str = "close") -> pd.Series:
    """
    r_t = log(P_t / P_{t-1}) = log(P_t) - log(P_{t-1})

    Returns:
      pd.Series indexed by datetime, name='log_return'
    """
    if price_col not in df.columns:
        raise ValueError(f"price_col '{price_col}' not in DataFrame columns")

    price = df[price_col].astype(float)

    # 0 이하 가격이 있으면 로그가 깨지므로 제거
    price = price.where(price > 0)

    logp = np.log(price)
    r = logp.diff()

    r.name = "log_return"
    return r.dropna()
