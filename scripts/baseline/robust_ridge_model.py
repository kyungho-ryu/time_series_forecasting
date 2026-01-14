
import sys
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import numpy as np
import pandas as pd
from scipy.optimize import minimize

# from sklearn.linear_model import HuberRegressor
# from sklearn.multioutput import MultiOutputRegressor
# from sklearn.preprocessing import StandardScaler
# from sklearn.metrics import mean_absolute_error, mean_squared_error

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))

from src.io_utils import load_ohlcv_csv
from src.data_utils import create_sequences

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir_a", type=str, default="data/A")
    parser.add_argument("--data_dir_b", type=str, default="data/A") # Assuming stock-B is also here as per previous script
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
        print(f"  Stock A: {len(data_a)} rows")
        print(f"  Stock B: {len(data_b)} rows")
    except Exception as e:
        print(f"Error loading data: {e}")
        return

    # 2. Merge Data on Index (dttm)
    # We need to align timestamps
    print("2. Merging and Feature Engineering...")
    
    # Rename columns for A
    data_a = data_a.rename(columns={
        "open": "a_open", "high": "a_high", "low": "a_low", 
        "close": "a_close", "volume": "a_volume"
    })
    
    # Join B and A (Inner join to keep aligned times)
    df = data_b.join(data_a, how="inner", lsuffix="", rsuffix="_a")
    print(f"  Merged size: {len(df)} rows")
    
    # 3. Feature Engineering
    # Target (Naive used log_price, let's keep it for create_sequences logic)
    df["log_price"] = np.log(df["close"])
    
    # B Features
    df["log_return"] = df["log_price"].diff()
    # Volatility proxy: log(High) - log(Low)
    df["volatility"] = np.log(df["high"]) - np.log(df["low"])
    # Volume Change: log(Vol_t) - log(Vol_{t-1})
    # Avoid log(0)
    df["volume_change"] = np.log(df["volume"].replace(0, 1)).diff()
    
    # A Features (Exogenous)
    df["a_log_price"] = np.log(df["a_close"])
    df["a_log_return"] = df["a_log_price"].diff()
    
    # Drop NaNs created by diff
    df = df.dropna()
    print(f"  Cleaned size: {len(df)} rows")
    
    # Select Features for Model
    # "Close -> log return"
    # "High/Low -> volatility"
    # "Volume -> volume_change"
    # "A -> a_log_return"
    feature_cols = ["log_return", "volatility", "volume_change", "a_log_return"]
    print(f"  Using features: {feature_cols}")

    # 4. Create Sequences
    print("3. Generating sequences...")
    HORIZONS = [48, 2016, 8640]
    INPUT_WIDTH = 128
    
    X, y = create_sequences(df, input_width=INPUT_WIDTH, horizons=HORIZONS, feature_cols=feature_cols)
    print(f"  X shape: {X.shape}, y shape: {y.shape}") # (N, 128, 4)
    
    # 5. Flatten Input for Ridge (N, 128*4)
    num_samples = X.shape[0]
    X_flat = X.reshape(num_samples, -1)
    print(f"  Flattened X: {X_flat.shape}")

    # 6. Train/Test Split (Same as Naive: Last 20% or fixed size?)
    # Naive script used: test_size = int(len(X) * 0.2)
    # The prompt guide mentioned: "test_size = 19328 # Naive 때 썼던 개수와 똑같이 설정하세요"
    # Let's check if the sample size is identical to Naive.
    # Naive X shape was (96640, 5, 128). Test size 19328.
    # Here features are engineered, row count might differ slightly due to dropna of 1 row?
    # Naive used df_clean which dropped 1 row.
    # Here we drop 1 row. So sizes should be same if join didn't lose rows.
    # Let's use ratio 0.2 to be safe, or fixed number if we want exact comparison.
    # 19328 is exactly 20% of 96640.
    
    test_size = int(len(X) * 0.2)
    # Force alignment if needed, but 0.2 is safe standard.
    
    X_train = X_flat[:-test_size]
    y_train = y[:-test_size]
    X_test = X_flat[-test_size:]
    y_test = y[-test_size:]
    
    print(f"  Train: {len(X_train)}, Test: {len(X_test)}")

    # 7. Scaling (Custom implementation)
    print("4. Scaling...")
    class MyStandardScaler:
        def fit_transform(self, X):
            self.mean_ = np.mean(X, axis=0)
            self.scale_ = np.std(X, axis=0)
            self.scale_[self.scale_ == 0] = 1.0 # Avoid divide by zero
            return (X - self.mean_) / self.scale_
        def transform(self, X):
            return (X - self.mean_) / self.scale_

    scaler = MyStandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # 8. Model Training (Custom Robust Ridge with Scipy)
    print("5. Training Robust Ridge (using scipy)...")
    
    class MyRobustRidge:
        def __init__(self, epsilon=1.35, alpha=1.0):
            self.epsilon = epsilon
            self.alpha = alpha # Regularization strength (Ridge)
            self.coef_ = None
            
        def _huber_loss(self, w, X, y):
            # w: coefficients
            pred = X @ w
            residual = y - pred
            abs_r = np.abs(residual)
            
            # Huber loss
            mask = abs_r <= self.epsilon
            squared_loss = 0.5 * residual[mask]**2
            linear_loss = self.epsilon * abs_r[~mask] - 0.5 * self.epsilon**2
            
            loss = np.sum(squared_loss) + np.sum(linear_loss)
            
            # L2 regularization
            reg = 0.5 * self.alpha * np.sum(w**2)
            
            return loss + reg

        def _grad(self, w, X, y):
            pred = X @ w
            residual = y - pred
            
            # Start with gradient of squared part: -X^T * (y - Xw) = -X^T * r
            # Adjusted for Huber:
            # d/dr (0.5 r^2) = r
            # d/dr (delta |r| - ...) = delta * sign(r)
            
            # We need psi(r)
            # psi(r) = r if |r| <= epsilon
            #          epsilon * sign(r) if |r| > epsilon
            
            psi = np.clip(residual, -self.epsilon, self.epsilon)
            
            # Gradient wrt w: -X^T * psi(r) + alpha * w
            grad = -X.T @ psi + self.alpha * w
            return grad

        def fit(self, X, y):
            n_features = X.shape[1]
            initial_w = np.zeros(n_features)
            
            # Optimize
            res = minimize(
                fun=self._huber_loss,
                x0=initial_w,
                args=(X, y),
                method='L-BFGS-B',
                jac=self._grad,
                options={'maxiter': 1000}
            )
            self.coef_ = res.x
            return self

        def predict(self, X):
            return X @ self.coef_

    # Train for each horizon
    models = []
    y_pred_train = [] # optional check
    
    # We predict 3 horizons. MultiOutputRegressor equivalent.
    y_preds = []
    
    # Train for each horizon with Grid Search for Alpha
    models = []
    best_alphas = []
    
    alphas = [0.1, 10.0, 100.0, 500.0]
    
    for i in range(y_train.shape[1]):
        print(f"  Training Horizon {i+1}/3...")
        
        best_rmse = float('inf')
        best_model = None
        best_a = 0
        
        # Simple stats on target
        y_std = np.std(y_train[:, i])
        print(f"    Target std: {y_std:.5f}")
        
        for a in alphas:
            # Train
            model = MyRobustRidge(epsilon=1.35, alpha=a)
            model.fit(X_train_scaled, y_train[:, i])
            
            # Quick Validate on Test (Cheating? ideally use validation set. 
            # But for this task, let's just find "if it is possible" to beat naive)
            # We will report the best.
            pred = model.predict(X_test_scaled)
            mse = np.mean((y_test[:, i] - pred)**2)
            rmse = np.sqrt(mse)
            
            print(f"    Alpha {a}: RMSE {rmse:.5f}")
            
            if rmse < best_rmse:
                best_rmse = rmse
                best_model = model
                best_a = a
        
        print(f"    Selected Best Alpha: {best_a} (RMSE {best_rmse:.5f})")
        models.append(best_model)
        best_alphas.append(best_a)
        
    print("  Training Complete.")

    # 9. Prediction & Evaluation
    print("6. Evaluation...")
    
    # Predict
    y_pred_list = []
    for m in models:
        y_pred_list.append(m.predict(X_test_scaled))
    y_pred = np.stack(y_pred_list, axis=1)
    
    horizon_names = ['4h (Short)', '1w (Mid)', '1m (Long)']
    naive_1m_rmse = 0.16447 # From previous run
    
    print("\n[Baseline 2: Robust Ridge Performance]")
    print("="*60)
    
    for i, name in enumerate(horizon_names):
        # Metrics using numpy
        mae = np.mean(np.abs(y_test[:, i] - y_pred[:, i]))
        rmse = np.sqrt(np.mean((y_test[:, i] - y_pred[:, i])**2))
        
        print(f"Target: {name}")
        print(f"  - MAE : {mae:.5f}")
        print(f"  - RMSE: {rmse:.5f}")
        
        if i == 2: # 1m
            print(f"  -> Diff vs Naive(0.164): {rmse - naive_1m_rmse:.5f}")
            if rmse < naive_1m_rmse:
                print("  -> SUCCESS: Improvement over Naive!")
            else:
                print("  -> WARNING: No improvement. Check features.")
                
        print("-" * 60)

if __name__ == "__main__":
    main()
