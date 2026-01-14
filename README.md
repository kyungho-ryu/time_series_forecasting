# Time Series Forecasting Project

Stock A와 Stock B의 시계열 데이터를 분석하고 예측하는 프로젝트입니다.
Preprocessing, EDA, Baseline Model, 그리고 Advanced ML/DL 모델까지 포함하고 있습니다.

## 📂 Directory Structure

```
c:/kyungho/project/time_series_forecasting/
├── data/                  # 원본 및 처리된 데이터 (git ignored)
├── scripts/               # 실행 스크립트 모음
│   ├── preprocessing/     # 데이터 전처리 및 무결성 검사
│   ├── eda/               # 탐색적 데이터 분석 (시각화, 통계 검정)
│   ├── baseline/          # 베이스라인 모델 (Naive, Ridge 등)
│   └── ml/                # 머신러닝/딥러닝 모델 (LGBM, TFT 등)
├── src/                   # 공통 유틸리티 모듈
└── requirements.txt       # 의존성 패키지 목록
```

## 🚀 Setup

이 프로젝트는 **Python 3.8+** 환경을 권장합니다.

```bash
# 의존성 설치
pip install -r requirements.txt
```

## 🛠️ Usage

### 1. Data Preprocessing
원본 데이터를 학습 가능한 형태로 가공합니다.
```bash
python scripts/preprocessing/prepare_data.py
```
- **Output**: `data/processed/train.csv`, `test.csv`, `meta.json`

### 2. EDA (Exploratory Data Analysis)
데이터의 특성을 파악하기 위한 다양한 분석 스크립트를 제공합니다.
```bash
# 가격 및 수익률 시각화
python scripts/eda/price_vs_return.py

# 상관관계 분석
python scripts/eda/cross_correlation.py

# 정상성 검정 (ADF Test)
python scripts/eda/check_stationarity.py

# 분포 확인
python scripts/eda/plot_distribution.py
```

### 3. Baseline Models
간단한 모델을 통해 성능의 기준점을 확인합니다.
```bash
# Naive Model (Zero Return Prediction)
python scripts/baseline/naive_model.py

# Robust Ridge Regression
python scripts/baseline/robust_ridge_model.py
```

### 4. Advanced Models (ML/DL)
고성능 예측 모델을 학습하고 평가합니다.

**LightGBM (Feature Ablation 지원)**
```bash
# 기본 실행
python scripts/ml/gbdt_model.py

# Feature Ablation 예시 (변동성 변수 제외)
python scripts/ml/gbdt_model.py --ablation no_vol
```

**Temporal Fusion Transformer (TFT)**
```bash
python scripts/ml/tft_model.py --epochs 50 --batch_size 64
```
- **Logging**: 학습 로그는 `runs/` 디렉토리에 저장되며 TensorBoard로 확인할 수 있습니다.
```bash
tensorboard --logdir runs
```
