import sys
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 프로젝트 루트 설정
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))

# 데이터 경로 (Dissimilar 폴더)
DATA_DIR = PROJECT_ROOT / "data" / "processed" / "dissimilar"

def plot_three_way_split():
    print(f"Plotting 3-way split from {DATA_DIR}...\n")
    
    # 1. 데이터 로드
    if not (DATA_DIR / "train.csv").exists():
        print("Error: train.csv not found.")
        return

    df_full_train = pd.read_csv(DATA_DIR / "train.csv")
    df_test = pd.read_csv(DATA_DIR / "test.csv")
    
    # 2. Train 내부 분할 (80:20)
    split_idx = int(len(df_full_train) * 0.8)
    
    # 데이터 나누기
    train_part = df_full_train.iloc[:split_idx]['target_1m']
    val_part = df_full_train.iloc[split_idx:]['target_1m'] # 이게 궁금한 것!
    test_part = df_test['target_1m']
    
    print(f"Data Sizes -> Train: {len(train_part)}, Val: {len(val_part)}, Test: {len(test_part)}")

    # 3. 시각화
    plt.figure(figsize=(12, 6))
    
    # (1) Real Train (파란색)
    sns.kdeplot(
        train_part, 
        label='Train Part (First 80%)', 
        fill=True, color='blue', alpha=0.1, linewidth=2
    )
    
    # (2) Internal Validation (초록색 - 이게 파란색이랑 겹쳐야 함!)
    sns.kdeplot(
        val_part, 
        label='Validation Part (Last 20% of Train)', 
        fill=True, color='green', alpha=0.2, linewidth=2, linestyle='--'
    )
    
    # (3) External Test (빨간색 - 이건 멀리 떨어져 있어야 함)
    sns.kdeplot(
        test_part, 
        label='External Test (Future)', 
        fill=True, color='red', alpha=0.2, linewidth=2
    )
    
    plt.title("Distribution Check: Is Validation really similar to Train?", fontsize=14)
    plt.xlabel("1-Month Cumulative Return", fontsize=12)
    plt.ylabel("Density", fontsize=12)
    plt.axvline(0, color='black', linestyle=':', alpha=0.5)
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    save_path = DATA_DIR / "internal_split_check.png"
    plt.savefig(save_path)
    print(f"-> Saved plot to: {save_path}")
    plt.close()

if __name__ == "__main__":
    plot_three_way_split()