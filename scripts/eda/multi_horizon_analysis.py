"""
EDA Script 3: Multi-Horizon Forecasting (Definition & Sanity Check)

Goal:
1. Define "Multi-Horizon Direct Forecasting" targets: 4h, 1w, 1m.
2. Verify Reconstruction Logic: P_{t+H} = P_t * exp(R_{t,H}).
3. Visualize the "Input vs Output" structure for a clear definition in the report.
"""
import sys
import argparse
from pathlib import Path
import random

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import warnings
warnings.filterwarnings("ignore")

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))

# Attempt to load from src, if fails (e.g. running from script dir), fix path
from src.io_utils import load_ohlcv_csv

sns.set_theme(style="whitegrid")
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False


# Horizon Config (5-minute steps)
# 4 hours = 4 * 12 = 48
# 1 week = 7 * 24 * 12 = 2016
# 1 month = 30 * 24 * 12 = 8640
HORIZONS = {
    "4h": 48,
    "1w": 2016,
    "1m": 8640
}

def validate_reconstruction_math(df, samples=5):
    """
    Sanity Check: Can we perfectly recover Price(t+H) from Price(t) and Return(t, H)?
    R_{t,H} = ln(P_{t+H}) - ln(P_t)
    => P_{t+H} = P_t * exp(R_{t,H})
    """
    print("\n[Validation] Reconstruction Math Check")
    print(f"  Checking {samples} random samples...")
    
    valid_indices = df.index[:-max(HORIZONS.values())] # Avoid end of data
    sample_indices = random.sample(list(valid_indices), samples)
    
    for t in sample_indices:
        P_t = df.loc[t, "close"]
        log_P_t = df.loc[t, "log_price"]
        
        print(f"  Time t={t}, Price={P_t:.2f}")
        
        for name, h in HORIZONS.items():
            # Target time
            # Note: dataframe index is datetime, but we need integer shift. 
            # We used Shift in vectorized calculation, but here let's lookup by integer position.
            pos_t = df.index.get_loc(t)
            pos_target = pos_t + h
            
            if pos_target >= len(df):
                continue
                
            P_target_actual = df.iloc[pos_target]["close"]
            
            # Calculated direct target in dataframe
            R_target = df.loc[t, f"target_{name}"]
            
            # Reconstruction
            # Method 1: P_t * exp(R)
            P_rec = P_t * np.exp(R_target)
            
            error = abs(P_rec - P_target_actual)
            print(f"    - Horizon {name} (+{h} steps): Actual={P_target_actual:.2f}, Rec={P_rec:.2f}, Diff={error:.6f}")
            
            if error > 1e-4:
                print("      [WARNING] Reconstruction mismatch!")
    
    print("  => Sanity check passed (if diffs are small).")


def plot_structure_concept(df, out_dir):
    """
    Visualize inputs and outputs on a chart.
    Show a specific window: Input (Past 128 steps) -> t -> Targets (Fut 4h, 1w... 1w is too far for one plot usually).
    We will just show 4h and maybe zoomed out view for 1w.
    """
    # Pick a 't' where we have interesting movement
    # Let's pick middle of data
    mid_idx = len(df) // 2
    t_idx = mid_idx
    t_date = df.index[t_idx]
    
    # Input Window: 128 steps
    input_len = 128
    input_start_idx = t_idx - input_len
    
    # Horizons
    h_4h = HORIZONS["4h"]
    h_1w = HORIZONS["1w"] # 2016 steps is large to plot in detail with input
    
    # Define plot range: Input Start - 50 to t + h_4h + 50
    plot_start_idx = input_start_idx - 20
    plot_end_idx = t_idx + h_4h + 100
    
    subset = df.iloc[plot_start_idx : plot_end_idx]
    
    plt.figure(figsize=(14, 7))
    
    # 1. Full Price Line
    plt.plot(subset.index, subset["close"], color='gray', alpha=0.5, label="Price History")
    
    # 2. Input Window
    input_series = df.iloc[input_start_idx : t_idx+1] # inclusive of t
    plt.plot(input_series.index, input_series["close"], color='blue', linewidth=2, label="Input Window (Past 128)")
    
    # 3. Current Point t
    P_t = df.iloc[t_idx]["close"]
    plt.scatter([t_date], [P_t], color='blue', s=100, zorder=5, label="t (Current)")
    
    # 4. Target 4h
    t_4h_idx = t_idx + h_4h
    t_4h_date = df.index[t_4h_idx]
    P_4h = df.iloc[t_4h_idx]["close"]
    
    plt.scatter([t_4h_date], [P_4h], color='red', s=100, zorder=5, label=f"Target 4h (+{h_4h})")
    
    # Draw arrow or line from t to target
    plt.annotate("", xy=(t_4h_date, P_4h), xytext=(t_date, P_t),
                 arrowprops=dict(arrowstyle="->", color='red', lw=1.5, ls='--'))
    
    plt.title(f"Multi-Horizon Forecasting Structure (Zoomed for 4h)\nAt t={t_date}, we predict returns for t+4h, t+1w, t+1m", fontsize=20)
    plt.legend(fontsize=20)
    plt.tick_params(axis='both', which='major', labelsize=20)
    plt.tight_layout()
    plt.savefig(out_dir / "EDA_MultiHorizon_Structure_4h.png")
    plt.close()
    
    # (Optional) Zoomed out plot for 1 week if needed, but 4h concept is enough for definition.


def plot_target_distributions(df, out_dir):
    """
    Compare distributions of returns for 4h, 1w, 1m.
    Expectation: Variance increases with horizon => 'Funnel' of uncertainty.
    """
    plt.figure(figsize=(12, 6))
    
    for name, steps in HORIZONS.items():
        col = f"target_{name}"
        sns.kdeplot(df[col].dropna(), label=f"{name} ({steps} steps)", fill=True, alpha=0.3)
        
    plt.title("Distribution of Cumulative Returns by Horizon", fontsize=20)
    plt.xlabel("Log Return", fontsize=20)
    plt.ylabel("Density", fontsize=20)
    plt.legend(fontsize=20)
    plt.tick_params(axis='both', which='major', labelsize=20)
    
    # Print stats
    print("\n[Target Statistics]")
    for name in HORIZONS.keys():
        col = f"target_{name}"
        data = df[col].dropna()
        print(f"  Horizon {name}: Mean={data.mean():.5f}, Std={data.std():.5f}, Min={data.min():.4f}, Max={data.max():.4f}")
        
    plt.tight_layout()
    plt.savefig(out_dir / "EDA_Target_Distributions.png")
    plt.close()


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
        
    df = series_data.df.copy()
    
    # Preprocessing
    df["log_price"] = np.log(df["close"])
    
    # Create Targets
    print("Creating Multi-Horizon Targets...")
    for name, h in HORIZONS.items():
        # R_{t,H} = log(P_{t+H}) - log(P_t)
        # Shift(-h) brings t+h to t. 
        # So df["log_price"].shift(-h) is P_{t+H}.
        df[f"target_{name}"] = df["log_price"].shift(-h) - df["log_price"]
        
    df_clean = df.dropna(subset=[f"target_{name}" for name in HORIZONS.keys()])
    print(f"Metrics evaluated on {len(df_clean)} samples (after dropping NaNs)")
    
    # 1. Validation
    validate_reconstruction_math(df, samples=5)
    
    # 2. Structure Visualization
    plot_structure_concept(df, out_dir)
    
    # 3. Distribution
    plot_target_distributions(df, out_dir)
    
    print(f"\nPlots saved to {out_dir}")

if __name__ == "__main__":
    main()
