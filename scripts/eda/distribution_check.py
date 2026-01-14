
import sys
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))

from src.io_utils import load_ohlcv_csv
from src.data_utils import create_sequences

def check_distribution_drift(X_train, X_test, y_train, y_test, feature_names):
    """
    Train/Test 데이터의 분포 차이를 시각화하고 통계적으로 검정합니다.
    """
    print("\n[Diagnostic] Checking for Distribution Drift...")
    
    # 1. Target (수익률) 분포 비교
    # y shape: (N, 3). Index 2 is 1 month.
    target_idx = 2 
    
    plt.figure(figsize=(12, 5))
    sns.kdeplot(y_train[:, target_idx], label='Train Target (1m)', fill=True, alpha=0.3)
    sns.kdeplot(y_test[:, target_idx], label='Test Target (1m)', fill=True, alpha=0.3)
    
    # KS Test
    ks_stat, p_val = stats.ks_2samp(y_train[:, target_idx], y_test[:, target_idx])
    
    # plt.title(f"Target Distribution (1m Return)\nKS-Test p-value: {p_val:.5f} (Diff if < 0.05)", fontsize=20)
    plt.xlabel("Log Return (1m)", fontsize=20)
    plt.ylabel("Density", fontsize=20)
    plt.legend(fontsize=20)
    plt.tick_params(axis='both', which='major', labelsize=20)
    plt.grid(True, alpha=0.3)
    
    # Save plot instead of showing it (headless environment)
    plot_path = "target_distribution_check.png"
    plt.savefig(plot_path)
    print(f"  -> Saved plot to {plot_path}")
    
    print(f"  [Target Check] KS Stat: {ks_stat:.4f}, P-value: {p_val:.5f}")
    if p_val < 0.05:
        print("  [WARNING] Train and Test Target distributions are statistically DIFFERENT! (Regime Change)")
    else:
        print("  [OK] Train and Test Target distributions are similar.")

    # 2. Key Feature (GARCH Volatility) 비교
    # Feature Index finding
    try:
        vol_idx = feature_names.index('garch_vol')
    except ValueError:
        print("  Warning: 'garch_vol' not found in features. Skipping feature check.")
        return

    # X_train_mean: (N, F) - Average over time dimension
    X_train_mean = X_train.mean(axis=1) 
    X_test_mean = X_test.mean(axis=1)
    
    plt.figure(figsize=(12, 5))
    sns.kdeplot(X_train_mean[:, vol_idx], label='Train Volatility (GARCH)', fill=True, alpha=0.3)
    sns.kdeplot(X_test_mean[:, vol_idx], label='Test Volatility (GARCH)', fill=True, alpha=0.3)
    
    ks_stat_v, p_val_v = stats.ks_2samp(X_train_mean[:, vol_idx], X_test_mean[:, vol_idx])
    
    # plt.title(f"Feature Distribution (Volatility)\nKS-Test p-value: {p_val_v:.5f}", fontsize=20)
    plt.xlabel("GARCH Volatility", fontsize=20)
    plt.ylabel("Density", fontsize=20)
    plt.legend(fontsize=20)
    plt.tick_params(axis='both', which='major', labelsize=20)
    plt.grid(True, alpha=0.3)
    
    # Save plot
    feat_plot_path = "feature_distribution_check.png"
    plt.savefig(feat_plot_path)
    print(f"  -> Saved plot to {feat_plot_path}")
    
    print(f"  [Feature Check - GARCH] KS Stat: {ks_stat_v:.4f}, P-value: {p_val_v:.5f}")
    if p_val_v < 0.05:
        print("  [WARNING] Volatility distribution has CHANGED significantly!")
    else:
        print("  [OK] Volatility distribution is stable.")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir_a", type=str, default="data/A")
    parser.add_argument("--data_dir_b", type=str, default="data/A") 
    parser.add_argument("--file_a", type=str, default="stock-A.csv")
    parser.add_argument("--file_b", type=str, default="stock-B.csv")
    args = parser.parse_args()

    # 1. Load Data
    print("1. Loading Data...")
    path_a = PROJECT_ROOT / args.data_dir_a / args.file_a
    path_b = PROJECT_ROOT / args.data_dir_b / args.file_b
    
    try:
        data_a = load_ohlcv_csv(path_a, name="A").df
        data_b = load_ohlcv_csv(path_b, name="B").df
    except Exception as e:
        print(f"Error loading data: {e}")
        return

    # Merge
    data_a = data_a.rename(columns={
        "open": "a_open", "high": "a_high", "low": "a_low", 
        "close": "a_close", "volume": "a_volume"
    })
    df = data_b.join(data_a, how="inner", lsuffix="", rsuffix="_a")
    
    # Feature Engineering (IDENTICAL TO 4-3_tft_model.py)
    df["log_price"] = np.log(df["close"])
    df["log_return"] = df["log_price"].diff()
    df["volatility"] = np.log(df["high"]) - np.log(df["low"])
    df["volume_change"] = np.log(df["volume"].replace(0, 1)).diff()
    df["a_log_price"] = np.log(df["a_close"])
    df["a_log_return"] = df["a_log_price"].diff()
    
    print("  Computing GARCH(1,1) Volatility...")
    from arch import arch_model
    am = arch_model(df['log_return'].dropna() * 100, vol='Garch', p=1, o=0, q=1, dist='Normal')
    res = am.fit(disp='off')
    df.loc[df['log_return'].notna(), 'garch_vol'] = res.conditional_volatility / 100.0
    
    df['neg_return'] = df['log_return'].apply(lambda x: x if x < 0 else 0)
    
    df['a_ma_4h'] = df['a_close'].rolling(window=48).mean()
    df['a_trend'] = (df['a_close'] - df['a_ma_4h']) / df['a_ma_4h']
    
    print("  Computing Long-term Trends (MA)...")
    df['ma_24h'] = df['close'].rolling(window=288).mean()
    df['trend_24h'] = (df['close'] - df['ma_24h']) / df['ma_24h']
    
    df['ma_1w'] = df['close'].rolling(window=2016).mean()
    df['trend_1w'] = (df['close'] - df['ma_1w']) / df['ma_1w']
    
    df = df.dropna()
    
    feature_cols = [
        "log_return", "volatility", "volume_change", 
        "a_log_return", "garch_vol", "neg_return", "a_trend",
        "trend_24h", "trend_1w"
    ]
    print(f"  Using features: {feature_cols}")

    # Create Sequences
    HORIZONS = [48, 2016, 8640]
    INPUT_WIDTH = 128
    
    X, y = create_sequences(df, input_width=INPUT_WIDTH, horizons=HORIZONS, feature_cols=feature_cols)
    print(f"  X shape: {X.shape}, y shape: {y.shape}")
    
    # Split
    test_size = int(len(X) * 0.2)
    X_train = X[:-test_size]
    y_train = y[:-test_size]
    X_test = X[-test_size:]
    y_test = y[-test_size:]
    
    # RUN DIAGNOSIS
    check_distribution_drift(X_train, X_test, y_train, y_test, feature_cols)

if __name__ == "__main__":
    main()
