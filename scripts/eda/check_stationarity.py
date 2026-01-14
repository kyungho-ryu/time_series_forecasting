# scripts/2.check_stationarity_adf.py
from pathlib import Path
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller

def adf_report(x: pd.Series, name: str, regression: str = "c"):
    """
    regression:
      - "c"  : constant (드리프트)
      - "ct" : constant + trend (추세까지)
    """
    x = x.dropna().astype(float)
    stat, pvalue, usedlag, nobs, crit, icbest = adfuller(x, regression=regression, autolag="AIC")
    return {
        "series": name,
        "regression": regression,
        "adf_stat": stat,
        "pvalue": pvalue,
        "usedlag": usedlag,
        "nobs": nobs,
        "crit_1%": crit["1%"],
        "crit_5%": crit["5%"],
        "crit_10%": crit["10%"],
    }

def load_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["dttm"] = pd.to_datetime(df["dttm"], utc=True)
    df = df.sort_values("dttm").set_index("dttm")
    return df

if __name__ == "__main__":
    # scripts 폴더에서 실행한다고 가정 → 상위로 올라가서 data 접근
    project_root = Path(__file__).resolve().parents[2]
    data_dir = project_root / "data" / "A"

    paths = {
        "A": data_dir / "stock-A.csv",
        "B": data_dir / "stock-B.csv",
    }

    rows = []
    for k, p in paths.items():
        df = load_csv(p)
        logp = np.log(df["close"])
        r = logp.diff()

        # 로그가격: 추세가 있을 수 있어 ct도 같이 보는 경우가 많음
        rows.append(adf_report(logp, f"{k}_log_price", regression="ct"))
        rows.append(adf_report(logp, f"{k}_log_price", regression="c"))

        # 로그수익률: 보통 평균(드리프트)만 두고 "c"
        rows.append(adf_report(r, f"{k}_log_return", regression="c"))

    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
