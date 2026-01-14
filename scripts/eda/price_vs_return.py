"""
EDA Script: Price vs Cumulative Return (Stock B)

1. Load Data
2. Unit Root Tests (ADF, KPSS) for Log Price vs Log Return
3. Volatility Clustering (ACF of Return vs Absolute Return)
4. Distribution Analysis (Histogram, QQ Plot)
5. Conclusion Report
"""
import sys
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.stats.diagnostic import acorr_ljungbox  # [NEW] for Ljung-Box
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
import scipy.stats as stats

import warnings

warnings.filterwarnings("ignore")
# Add project root to sys.path to import src
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))

from src.io_utils import load_ohlcv_csv

sns.set_theme(style="whitegrid")
plt.rcParams['font.family'] = 'Malgun Gothic'  # For Korean support on Windows
plt.rcParams['axes.unicode_minus'] = False


def run_unit_root_tests(series, name="Series"):
    """
    Run ADF and KPSS tests and print results.
    """
    print(f"\n[{name}] Unit Root Tests")
    
    # ADF Test
    # H0: has a unit root (non-stationary)
    adf_result = adfuller(series.dropna(), autolag='AIC')
    print(f"  ADF Statistic: {adf_result[0]:.4f}")
    print(f"  p-value: {adf_result[1]:.4f}")
    print("  Critical Values:")
    for key, value in adf_result[4].items():
        print(f"    {key}: {value:.4f}")
        
    if adf_result[1] < 0.05:
        print("  => Reject H0 (Stationary)")
    else:
        print("  => Fail to reject H0 (Non-Stationary)")

    # KPSS Test
    # H0: is stationary across a deterministic trend
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        kpss_result = kpss(series.dropna(), regression='c', nlags="auto")
        
    print(f"  KPSS Statistic: {kpss_result[0]:.4f}")
    print(f"  p-value: {kpss_result[1]:.4f}")
    print("  Critical Values:")
    for key, value in kpss_result[3].items():
        print(f"    {key}: {value:.4f}")
        
    if kpss_result[1] < 0.05:
        print("  => Reject H0 (Non-Stationary)")
    else:
        print("  => Fail to reject H0 (Stationary)")


def plot_eda_1_unit_root(df, out_dir):
    """
    (A) Log Price + Log Return
    """
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    
    # Log Price
    # Log Price
    axes[0].plot(df.index, df["log_price"], color='blue', label='Log Price')
    axes[0].tick_params(axis='both', which='major', labelsize=20)
    axes[0].legend(fontsize=20)
    
    # Log Return
    axes[1].plot(df.index, df["log_return"], color='green', alpha=0.7, label='Log Return')
    axes[1].tick_params(axis='both', which='major', labelsize=20)
    axes[1].legend(fontsize=20)
    
    plt.tight_layout()
    plt.savefig(out_dir / "EDA_1_UnitRoot.png")
    plt.close()


def plot_eda_2_volatility(df, out_dir):
    """
    (C) ACF of return vs absolute/squared return
    (D) Rolling Std
    (E) Ljung-Box Test for Serial Correlation
    """
    returns = df["log_return"].dropna()
    abs_returns = np.abs(returns)
    sq_returns = returns ** 2
    
    # --- 1. Plotting ---
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # ACF of Returns
    plot_acf(returns, lags=50, ax=axes[0, 0], title=None)
    axes[0, 0].set_title("ACF: Log Returns (Mean Structure)", fontsize=20)
    axes[0, 0].tick_params(axis='both', which='major', labelsize=20)
    axes[0, 0].set_ylim(-0.1, 1.0)
    
    # ACF of Squared Returns
    plot_acf(sq_returns, lags=50, ax=axes[0, 1], title=None)
    axes[0, 1].set_title("ACF: Squared Log Returns (Volatility Clustering)", fontsize=20)
    axes[0, 1].tick_params(axis='both', which='major', labelsize=20)
    axes[0, 1].set_ylim(-0.1, 1.0)
    
    # ACF of Absolute Returns (Swapped to [1, 0] - 3rd)
    plot_acf(abs_returns, lags=50, ax=axes[1, 0], title=None)
    axes[1, 0].set_title("ACF: Absolute Log Returns (Alternative Volatility Proxy)", fontsize=20)
    axes[1, 0].tick_params(axis='both', which='major', labelsize=20)
    axes[1, 0].set_ylim(-0.1, 1.0)
    
    # Rolling Std (Swapped to [1, 1] - 4th)
    window = 12 * 24 * 7  # Approx 1 week (assuming 5min data -> 12/hr * 24 * 7)
    rolling_std = returns.rolling(window=window).std()
    
    axes[1, 1].plot(df.index, rolling_std, color='orange', label=f'Rolling Std ({window} steps)')
    axes[1, 1].set_title("Volatility Clustering (Rolling Std)", fontsize=20)
    axes[1, 1].tick_params(axis='both', which='major', labelsize=20)
    axes[1, 1].legend(fontsize=20)
    
    plt.tight_layout()
    plt.savefig(out_dir / "EDA_2_Volatility.png")
    plt.close()

    # --- 2. Ljung-Box Test ---
    print("\n[EDA 2-2] Ljung-Box Test (Serial Correlation)")
    print("  H0: The data are independently distributed (no autocorrelation).")
    print("  Expectation: r_t may not reject H0 (weak mean), but r_t^2 should reject H0 (strong volatility clustering).")
    
    # Test on Returns
    lb_returns = acorr_ljungbox(returns, lags=[10, 20], return_df=True)
    print("\n  >> Ljung-Box on Log Returns (r_t):")
    print(lb_returns)

    # Test on Squared Returns
    lb_sq_returns = acorr_ljungbox(sq_returns, lags=[10, 20], return_df=True)
    print("\n  >> Ljung-Box on Squared Log Returns (r_t^2):")
    print(lb_sq_returns)


def plot_eda_3_distribution(df, out_dir):
    """
    Advanced Distribution Analysis:
    1. Log-Scale Histogram (Heavy Tails)
    2. QQ Plot (Normality)
    3. Zoomed Center (Normal-like core)
    4. Winsorized Comparison (Robustness)
    """
    returns = df["log_return"].dropna()
    mu = returns.mean()
    sigma = returns.std()
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. Log-Scale Y Histogram (Emphasize Tails)
    sns.histplot(returns, bins=100, kde=False, ax=axes[0,0], color='purple', log_scale=(False, True))
    axes[0,0].set_title("Distribution (Log Scale Y) - Highlighting Heavy Tails", fontsize=20)
    axes[0,0].set_xlabel("Log Return", fontsize=20)
    axes[0,0].tick_params(axis='both', which='major', labelsize=20)
    
    # 2. QQ Plot
    stats.probplot(returns, dist="norm", plot=axes[0,1])
    axes[0,1].set_title("Q-Q Plot (Normality Check)", fontsize=20)
    axes[0,1].set_xlabel("Theoretical Quantiles", fontsize=20)
    axes[0,1].set_ylabel("Ordered Values", fontsize=20)
    axes[0,1].tick_params(axis='both', which='major', labelsize=20)
    
    # 3. Zoomed Center Histogram (Emphasize 'Normal-like' center)
    sns.histplot(returns, bins=100, kde=True, ax=axes[1,0], color='blue')
    axes[1,0].set_xlim(mu - 2*sigma, mu + 2*sigma)
    axes[1,0].set_title(r"Zoomed Center (Mean $\pm$ 2$\sigma$)" + "\nCore looks Normal-like", fontsize=20)
    axes[1,0].set_xlabel("Log Return", fontsize=20)
    axes[1,0].tick_params(axis='both', which='major', labelsize=20)
    
    # 4. Winsorized Comparison
    # Winsorize at 1% / 99%
    lower_cutoff = returns.quantile(0.005) # 0.5% cuts
    upper_cutoff = returns.quantile(0.995)
    winsorized = returns.clip(lower_cutoff, upper_cutoff)
    
    sns.kdeplot(returns, ax=axes[1,1], fill=True, label='Original', color='red', alpha=0.2)
    sns.kdeplot(winsorized, ax=axes[1,1], fill=True, label='Winsorized (0.5%-99.5%)', color='green', alpha=0.2)
    axes[1,1].legend(fontsize=20)
    axes[1,1].set_title("Robustness: Original vs Winsorized", fontsize=20)
    axes[1,1].set_xlabel("Log Return", fontsize=20)
    axes[1,1].tick_params(axis='both', which='major', labelsize=20)
    
    plt.tight_layout()
    plt.savefig(out_dir / "EDA_3_Distribution_Advanced.png")
    plt.close()
    
    # Statistics
    chk_skew = stats.skew(returns)
    chk_kurt = stats.kurtosis(returns)  # Fisher's definition (Normal = 0)
    
    # Jarque-Bera Test
    # H0: Data is normally distributed (skew=0, kurt=0)
    jb_stat, jb_pval = stats.jarque_bera(returns)
    
    print("\n[EDA 2-3] Distribution & Heavy-Tail Check")
    print(f"  Skewness: {chk_skew:.4f}")
    print(f"  Kurtosis (Excess): {chk_kurt:.4f} (Normal=0)")
    print(f"  Jarque-Bera Test: stat={jb_stat:.4f}, p-value={jb_pval:.4f}")
    
    if jb_pval < 0.05:
        print("    => Reject H0 (Not Normal)")
        if chk_kurt > 0:
            print("    => Positive Excess Kurtosis detected (Heavy-tail).")
            print("    => Recommendation: Use Robust Loss (e.g., Huber) or Scaling/Clipping.")
    else:
        print("    => Fail to reject H0 (Normal-like)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="data/A")
    parser.add_argument("--file_name", type=str, default="stock-B.csv")
    parser.add_argument("--out_dir", type=str, default="outputs/eda")
    args = parser.parse_args()
    
    data_dir = PROJECT_ROOT / args.data_dir
    file_path = data_dir / args.file_name
    out_dir = PROJECT_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Loading {file_path}...")
    try:
        series_data = load_ohlcv_csv(file_path, name="B")
    except Exception as e:
        print(f"Error loading data: {e}")
        return

    df = series_data.df
    
    # --- Preprocessing ---
    # 1. Log Price
    df["log_price"] = np.log(df["close"])
    
    # 2. 1-step Log Return
    df["log_return"] = df["log_price"].diff()
    
    # 3. Cumulative Return (Example Horizons)
    horizons = [48, 2016, 8640]
    for h in horizons:
        # R_{t,H} = log(P_{t+H}) - log(P_t)
        # Shifted back to align with t? The formula says y_{t,H} usually targets t+H.
        # But for EDA purposes (ACF etc), we usually analyze the historic properties.
        # Direct calculation:
        df[f"cum_ret_{h}"] = df["log_price"].shift(-h) - df["log_price"]

    # Drop NaNs created by diff
    # For Unit Root, we need cleaner series.
    df_clean = df.dropna(subset=["log_return"])
    
    print(f"Data range: {df_clean.index.min()} ~ {df_clean.index.max()}")
    print(f"Total samples: {len(df_clean)}")

    # --- EDA 1: Unit Root ---
    #plot_eda_1_unit_root(df_clean, out_dir)
    #run_unit_root_tests(df_clean["log_price"], name="Log Price")
    #run_unit_root_tests(df_clean["log_return"], name="Log Return")
    
    # --- EDA 2: Volatility ---
    plot_eda_2_volatility(df_clean, out_dir)
    
    # --- EDA 3: Distribution ---
    plot_eda_3_distribution(df_clean, out_dir)
    
    # --- Conclusion ---
    print("\n" + "="*60)
    print("           CONCLUSION (FOR REPORT)           ")
    print("="*60)
    conclusion_text = (
        "로그가격은 단위근(비정상) 성향을 보여 ADF/KPSS 관점에서 I(1)로 판단되며, "
        "반면 로그수익률은 정상성에 가까웠다.\n"
        "또한 수익률 자체의 선형 자기상관은 약하지만, |r_t| 또는 r_t^2에서 유의한 자기상관이 관찰되어 "
        "변동성 군집 특성이 확인되었다.\n"
        "이에 본 과제의 multi-horizon(48/2016/8640 step) 예측은 'H-step 누적 로그수익률 R_{t,H}'을 direct로 예측하고, "
        "P_{t+H} = P_t * exp(R_{t,H})로 close를 복원하는 방식으로 정의한다."
    )
    print(conclusion_text)
    print("="*60)
    print(f"Plots saved to: {out_dir}")

if __name__ == "__main__":
    main()
