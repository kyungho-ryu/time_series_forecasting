import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import wasserstein_distance, ks_2samp

# 프로젝트 루트 설정
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))

# 데이터 경로 (Dissimilar 폴더에 있는 파일 사용)
DATA_DIR = PROJECT_ROOT / "data" / "processed" / "dissimilar"

def verify_internal_split():
    print(f"Checking Internal Split Similarity in {DATA_DIR}...\n")
    
    # 1. 데이터 로드
    if not (DATA_DIR / "train.csv").exists():
        print("Error: train.csv not found.")
        return

    df_full_train = pd.read_csv(DATA_DIR / "train.csv")
    df_test = pd.read_csv(DATA_DIR / "test.csv") # 비교군 (Real Test)
    
    # 2. Train 내부 분할 (80:20)
    split_idx = int(len(df_full_train) * 0.8)
    
    # New Train (앞 80%)
    train_part = df_full_train.iloc[:split_idx]['target_1m'].values
    # Validation (뒤 20%) - 우리가 궁금한 것!
    val_part = df_full_train.iloc[split_idx:]['target_1m'].values
    # Real Test - 비교 대상
    test_part = df_test['target_1m'].values
    
    print(f"Data Shapes:")
    print(f" - Train (80%): {len(train_part)}")
    print(f" - Val   (20%): {len(val_part)}")
    print(f" - Test  (Ext): {len(test_part)}\n")

    # 3. 정량적 지표 계산 (EMD & Mean Diff)
    # Case A: Train vs Validation (Internal)
    emd_val = wasserstein_distance(train_part, val_part)
    mean_diff_val = np.abs(np.mean(train_part) - np.mean(val_part))
    ks_stat_val, p_val_val = ks_2samp(train_part, val_part)
    
    # Case B: Train vs Real Test (External)
    emd_test = wasserstein_distance(train_part, test_part)
    mean_diff_test = np.abs(np.mean(train_part) - np.mean(test_part))
    
    # 4. 리포트 출력
    print("="*60)
    print("📊 [검증 리포트] Train(80%) 기준 분포 차이 비교")
    print("="*60)
    
    print(f"1. Train vs Validation (In-Sample, Similar 기대)")
    print(f"   - EMD Distance : {emd_val:.5f}")
    print(f"   - Mean Diff    : {mean_diff_val:.5f}")
    print(f"   - P-value      : {p_val_val:.5f}")
    
    print(f"\n2. Train vs Real Test (Out-of-Sample, Dissimilar 확정)")
    print(f"   - EMD Distance : {emd_test:.5f}")
    print(f"   - Mean Diff    : {mean_diff_test:.5f}")
    
    print("-" * 60)
    
    # 5. 결론 도출
    ratio = emd_test / emd_val if emd_val > 0 else 999
    print(f"💡 결론: Test 데이터가 Validation보다 '{ratio:.1f}배' 더 이질적입니다.")
    
    if emd_val < emd_test:
        print("✅ 검증 성공: Validation 셋은 Train과 상대적으로 유사합니다. (유효한 기초 검증 셋)")
    else:
        print("⚠️ 검증 경고: Validation 셋조차도 분포 차이가 큽니다. (학습 데이터 자체가 불안정함)")

    # 6. 시각화 (CDF Plot)
    plot_comparison(train_part, val_part, test_part)

def plot_comparison(train, val, test):
    plt.figure(figsize=(10, 6))
    
    # Train (기준)
    sns.ecdfplot(data=train, label='Train (80%)', color='blue', linewidth=2)
    # Validation (우리가 Similar하길 바라는 것)
    sns.ecdfplot(data=val, label='Validation (20%)', color='green', linestyle='--', linewidth=2)
    # Test (이미 다르다고 판명난 것)
    sns.ecdfplot(data=test, label='Real Test (External)', color='red', linestyle=':', linewidth=2)
    
    plt.title("Distribution Comparison: Train vs Val vs Test", fontsize=14)
    plt.xlabel("Target Value (1m Return)")
    plt.ylabel("Cumulative Probability")
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    save_path = DATA_DIR / "internal_split_check.png"
    plt.savefig(save_path)
    print(f"\n📈 그래프 저장 완료: {save_path}")
    plt.close()

if __name__ == "__main__":
    verify_internal_split()