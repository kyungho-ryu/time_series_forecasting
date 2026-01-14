"""
EDA Script 2: Cross-Correlation & Causality (Stock A vs Stock B)

1. Cross-Correlation Function (CCF): Check if A leads B.
2. Granger Causality: Statistical test for "A helps predict B".
3. Cointegration: Check for long-term equilibrium (random walk sharing trend).
"""
import sys
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.stattools import ccf, grangercausalitytests, coint

import warnings

warnings.filterwarnings("ignore")

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))

from src.io_utils import load_ohlcv_csv

sns.set_theme(style="whitegrid")
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False


def plot_ccf(df, lag_max=60, out_dir=None):
    """
    Plot Cross-Correlation Function between Stock A (Lead?) and Stock B (Lag?).
    Calculate correlation between r_B(t) and r_A(t-k).
    """
    # Prepare Returns
    r_A = df["log_return_A"]
    r_B = df["log_return_B"]
    
    # Calculate CCF
    # ccf(x, y) returns correlation between x_t and y_{t+k} ???
    # To check "A leads B", we want Corr(B_t, A_{t-k})
    # If using statsmodels ccf(x, y):
    # It computes correlation of x_t and y_t, then x_t and y_{t+1}... 
    # Let's do it manually or carefully interpret.
    
    # We want to see correlation(B(t), A(t-lag)) for lag in positive range.
    # Logic: If A happens first, then A(t-lag) correlates with B(t).
    
    lags = np.arange(-lag_max, lag_max + 1)
    corrs = []
    
    # r_A shifted by 'lag'
    # If lag > 0, we look at r_A(t-lag) vs r_B(t). Positive peak => A leads B.
    # If lag < 0, we look at r_A(t+|lag|) vs r_B(t) => B leads A?
    
    for lag in lags:
        if lag > 0:
            # A is shifted forward (delayed) => accessing past A
            # A_shifted = r_A.shift(lag) # shift(1) moves t to t+1. So value at t is NaN, value at t+1 is old t.
            # We want Corr(B_t, A_{t-lag}).
            series_A = r_A.shift(lag)
            series_B = r_B
        elif lag < 0:
            series_A = r_A.shift(lag) # shift(-1) moves t to t-1. Future came to present.
            series_B = r_B
        else:
            series_A = r_A
            series_B = r_B
            
        # Compute correlation
        valid_idx = series_A.notna() & series_B.notna()
        if valid_idx.sum() < 2:
            corrs.append(0)
        else:
            c = np.corrcoef(series_A[valid_idx], series_B[valid_idx])[0, 1]
            corrs.append(c)
            
    # Plot
    plt.figure(figsize=(12, 6))
    plt.stem(lags, corrs, basefmt=" ")
    plt.axhline(0, color='black', linewidth=0.5)
    
    # Confidence Interval 95% ~ 1.96 / sqrt(N)
    n = len(r_A)
    conf_level = 1.96 / np.sqrt(n)
    plt.axhline(conf_level, color='red', linestyle='--', alpha=0.5)
    plt.axhline(-conf_level, color='red', linestyle='--', alpha=0.5)
    
    # Find max correlation (absolute)
    abs_corrs = [abs(x) for x in corrs]
    max_idx = np.argmax(abs_corrs)
    best_lag = lags[max_idx]
    best_corr = corrs[max_idx]
    
    plt.title(f"Cross-Correlation: Stock A vs Stock B\nLag > 0 means A leads B (A past links to B current)")
    plt.xlabel("Lag (A shifted)")
    plt.ylabel("Correlation")
    
    # Annotate max
    plt.annotate(f"Max Corr: {best_corr:.3f} @ Lag {best_lag}", 
                 xy=(best_lag, best_corr), 
                 xytext=(best_lag, best_corr + (0.05 if best_corr>0 else -0.05)),
                 arrowprops=dict(facecolor='black', shrink=0.05),
                 horizontalalignment='center')
    
    plt.tight_layout()
    if out_dir:
        plt.savefig(out_dir / "EDA_CrossCorrelation.png")
    plt.close()
    
    print(f"\n[Cross-Correlation Summary]")
    print(f"  Max Correlation: {best_corr:.4f} at Lag {best_lag}")
    print(f"  Interpretation: If Lag > 0 ({best_lag}), A's past movements influence B.")


def run_granger_causality(df, max_lag=30):
    """
    Granger Causality Test
    H0: The second column (X2) does NOT Granger cause the first column (X1).
    We want to test if A causes B.
    statsmodels: grangercausalitytests(data, maxlag)
    data should be [y, x] -> does x cause y? in statsmodels doc:
    "check if the time series in the second column Granger causes the time series in the first column."
    So we put [B, A] to test if A causes B.
    """
    print("\n[Granger Causality Test]")
    print(f"  Testing if Stock A Granger-causes Stock B (Lags 1 ~ {max_lag})...")
    
    # Data: [Target(B), Predictor(A)]
    data = df[["log_return_B", "log_return_A"]].dropna()
    
    # Suppress verbose output, just get dictionary
    # verbose=False is available in recent versions? If not, capture stdout.
    try:
        gc_res = grangercausalitytests(data, maxlag=max_lag, verbose=False)
    except:
        # Fallback if verbose param not supported or other issue
        gc_res = grangercausalitytests(data, maxlag=max_lag)

    # Summarize meaningful lags (p-value < 0.05)
    print("  Significant Lags (p < 0.05):")
    min_p_value = 1.0
    best_lag_g = -1
    
    for lag, values in gc_res.items():
        # values[0] contains various test stats (ssr_ftest, ssr_chi2test, etc.)
        # Let's look at SSR F-test (index 0) 'p-value' (index 1)
        test_stats = values[0]
        p_val = test_stats['ssr_ftest'][1]
        
        if p_val < min_p_value:
            min_p_value = p_val
            best_lag_g = lag
            
        if p_val < 0.05:
            # Print only selected lags to avoid clutter (e.g. multiples of 5 or very strong ones)
            if lag <= 5 or lag % 5 == 0 or p_val < 0.001:
                print(f"    Lag {lag}: F-test p-value = {p_val:.6f}")

    print(f"  >> Minimum p-value: {min_p_value:.6f} at Lag {best_lag_g}")
    if min_p_value < 0.05:
        print("  => Conclusion: Reject H0. Stock A likely Granger-causes Stock B.")
    else:
        print("  => Conclusion: Fail to reject H0. No significant causality found.")


def run_cointegration_test(df):
    """
    Engle-Granger Cointegration Test
    H0: No cointegration.
    We test on Log Prices (likely I(1)).
    """
    print("\n[Cointegration Test (Engle-Granger)]")
    
    series_A = df["log_price_A"]
    series_B = df["log_price_B"]
    
    # Use clean data
    data = pd.concat([series_A, series_B], axis=1).dropna()
    cleaned_A = data["log_price_A"]
    cleaned_B = data["log_price_B"]
    
    # coint(y, x) -> Regression of y on x
    score, p_value, crit_values = coint(cleaned_B, cleaned_A)
    
    print(f"  t-statistic: {score:.4f}")
    print(f"  p-value: {p_value:.4f}")
    print("  Critical Values:", crit_values)
    
    if p_value < 0.05:
        print("  => Reject H0 (Cointegration exists). Long-term relationship detected.")
    else:
        print("  => Fail to reject H0 (No Cointegration). They drift apart.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--out_dir", type=str, default="outputs/eda")
    args = parser.parse_args()
    
    out_dir = PROJECT_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Load Data
    data_dir = PROJECT_ROOT / args.data_dir
    path_A = data_dir / "A" / "stock-A.csv"
    path_B = data_dir / "A" / "stock-B.csv" # Assuming same subfolder for now, checking path structure
    
    # Re-verify paths based on previous tools or context
    # Previous ls showed data/A/stock-A.csv and data/A/stock-B.csv
    
    print(f"Loading Stock A: {path_A}")
    print(f"Loading Stock B: {path_B}")
    
    try:
        data_A = load_ohlcv_csv(path_A, name="A").df
        data_B = load_ohlcv_csv(path_B, name="B").df
    except Exception as e:
        print(f"Error loading data: {e}")
        return

    # 2. Preprocessing & Alignment
    # Log Price & Return for A
    data_A["log_price_A"] = np.log(data_A["close"])
    data_A["log_return_A"] = data_A["log_price_A"].diff()
    
    # Log Price & Return for B
    data_B["log_price_B"] = np.log(data_B["close"])
    data_B["log_return_B"] = data_B["log_price_B"].diff()
    
    # Join on index (datetime)
    df_merged = data_A[["log_price_A", "log_return_A"]].join(
        data_B[["log_price_B", "log_return_B"]], 
        how="inner"
    )
    
    print(f"Merged Data Shape: {df_merged.shape}")
    print(f"Range: {df_merged.index.min()} ~ {df_merged.index.max()}")
    
    df_clean = df_merged.dropna()
    
    # 3. Analyses
    if len(df_clean) < 100:
        print("Not enough data for meaningful analysis.")
        return

    # (1) Cross-Correlation
    plot_ccf(df_clean, lag_max=60, out_dir=out_dir)
    
    # (2) Granger Causality
    run_granger_causality(df_clean, max_lag=30)
    
    # (3) Cointegration
    run_cointegration_test(df_clean)

if __name__ == "__main__":
    main()
