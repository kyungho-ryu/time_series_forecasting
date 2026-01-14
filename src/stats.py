from __future__ import annotations

import pandas as pd


def skew_kurtosis_summary(r: pd.Series) -> pd.Series:
    """
    pandas 기준:
      - skew(): 왜도
      - kurt(): Fisher's definition(= excess kurtosis, 정규분포면 0)

    따라서,
      kurt_excess = r.kurt()
      kurt_pearson = kurt_excess + 3  (정규분포면 3)
    """
    r = r.dropna().astype(float)

    out = {
        "n": int(r.shape[0]),
        "mean": float(r.mean()),
        "std": float(r.std(ddof=1)),
        "skewness": float(r.skew()),
        "kurtosis_excess": float(r.kurt()),
        "kurtosis_pearson": float(r.kurt() + 3.0),
        "min": float(r.min()),
        "max": float(r.max()),
    }
    return pd.Series(out)
