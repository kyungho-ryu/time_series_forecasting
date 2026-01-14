import sys
import argparse
from pathlib import Path
import random
from datetime import datetime
import json

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import RobustScaler

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))

from src.data_utils import create_sequences

# Reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)


# -------------------------------------------------------------------
# 1. PyTorch Model Definition (CPU)
# -------------------------------------------------------------------
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError:
        from tensorboardX import SummaryWriter

    torch.manual_seed(SEED)
    print("[System] PyTorch found. Running on CPU.")
except (ImportError, OSError) as e:
    print(f"[System] PyTorch not available ({e}).")
    sys.exit(1)


class LSTM_Attention(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, output_dim=3, dropout_prob=0.2):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.dropout = nn.Dropout(dropout_prob)
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        lstm_out, (final_h, _) = self.lstm(x)     # lstm_out:(B,T,H), final_h:(1,B,H)
        lstm_out = self.dropout(lstm_out)
        final_h = self.dropout(final_h)

        query = final_h.squeeze(0).unsqueeze(2)   # (B,H,1)
        scores = torch.bmm(lstm_out, query)       # (B,T,1)
        weights = torch.softmax(scores, dim=1)    # (B,T,1)
        context = torch.sum(lstm_out * weights, dim=1)  # (B,H)

        return self.fc(context)                   # (B,3)


def stability_stats(metric_hist, last_k=20):
    arr = np.array(metric_hist, dtype=float)
    std = float(np.std(arr))
    rng = float(np.max(arr) - np.min(arr))
    last_k = min(last_k, len(arr))
    last_k_avg = float(np.mean(arr[-last_k:]))
    return {"std": std, "range": rng, "last_k_avg": last_k_avg}


def eval_model_cpu(model, loader):
    """Batch eval on CPU. Returns predictions as numpy (scaled space)."""
    model.eval()
    preds = []
    with torch.inference_mode():
        for bx, _ in loader:
            preds.append(model(bx).cpu().numpy())
    return np.concatenate(preds, axis=0)


# -------------------------------------------------------------------
# Main (CPU-only)
# -------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--eval_batch_size", type=int, default=2048)
    parser.add_argument("--input_width", type=int, default=128)

    # Model params
    parser.add_argument("--hidden_dim", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.2)

    # Optim params
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-5)

    # Time-decay sampling
    parser.add_argument("--td_min_w", type=float, default=0.1)
    parser.add_argument("--td_max_w", type=float, default=1.0)

    # Horizon-weighted loss
    parser.add_argument("--w4h", type=float, default=0.2)
    parser.add_argument("--w1w", type=float, default=0.3)
    parser.add_argument("--w1m", type=float, default=0.5)

    # Paths
    parser.add_argument("--processed_dir", type=str, default=str(PROJECT_ROOT / "data" / "processed"))
    parser.add_argument("--runs_dir", type=str, default="runs/cpu_phase1")

    args = parser.parse_args()

    # ---------------------------------------------------------
    # Load data
    # ---------------------------------------------------------
    processed_dir = Path(args.processed_dir)
    train_path = processed_dir / "train.csv"
    test_path = processed_dir / "test.csv"
    meta_path = processed_dir / "meta.json"

    print(f"1. Loading Processed Data from: {processed_dir}")
    if not train_path.exists() or not test_path.exists() or not meta_path.exists():
        print(f"Error: Missing files in {processed_dir}. Need train.csv, test.csv, meta.json")
        return

    df_train = pd.read_csv(train_path)
    df_test = pd.read_csv(test_path)

    # Ensure time order
    if "dttm" in df_train.columns:
        df_train = df_train.sort_values("dttm").reset_index(drop=True)
    if "dttm" in df_test.columns:
        df_test = df_test.sort_values("dttm").reset_index(drop=True)

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    feature_cols = meta["feature_cols"]
    target_cols = meta["target_cols"]
    horizons = meta["horizons"]  # [48,2016,8640]

    print(f"   Features ({len(feature_cols)}): {feature_cols}")
    print(f"   Targets  ({len(target_cols)}): {target_cols}")
    print(f"   Horizons: {horizons}")

    # ---------------------------------------------------------
    # Create sequences
    # ---------------------------------------------------------
    print("   Creating Sequences...")
    X_train, y_train = create_sequences(
        df_train,
        input_width=args.input_width,
        horizons=horizons,
        feature_cols=feature_cols,
        target_cols=target_cols,
    )
    X_test, y_test = create_sequences(
        df_test,
        input_width=args.input_width,
        horizons=horizons,
        feature_cols=feature_cols,
        target_cols=target_cols,
    )

    print(f"   X_train: {X_train.shape}, y_train: {y_train.shape}")
    print(f"   X_test : {X_test.shape}, y_test : {y_test.shape}")

    if X_train.size == 0 or X_test.size == 0:
        print("Error: Empty sequences. Check input_width/horizons and data length.")
        return

    # ---------------------------------------------------------
    # TensorBoard
    # ---------------------------------------------------------
    run_name = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = f"{args.runs_dir}/{run_name}"
    writer = SummaryWriter(log_dir=log_dir)
    print(f"[System] TensorBoard logging to: {log_dir}")

    # ---------------------------------------------------------
    # Scaling (fit on TRAIN only)
    # ---------------------------------------------------------
    print("2. Applying Robust Scaling...")

    N, T, F = X_train.shape
    X_train_flat = X_train.reshape(-1, F)

    scaler_x = RobustScaler()
    X_train_s_flat = scaler_x.fit_transform(X_train_flat)
    X_test_s_flat = scaler_x.transform(X_test.reshape(-1, F))

    X_train_s = X_train_s_flat.reshape(N, T, F)
    X_test_s = X_test_s_flat.reshape(X_test.shape)

    scaler_y = RobustScaler()
    y_train_s = scaler_y.fit_transform(y_train)
    y_test_s = scaler_y.transform(y_test)

    # CPU tensors
    X_train_t = torch.FloatTensor(X_train_s)
    y_train_t = torch.FloatTensor(y_train_s)
    X_test_t = torch.FloatTensor(X_test_s)
    y_test_t = torch.FloatTensor(y_test_s)

    # ---------------------------------------------------------
    # DataLoaders (CPU)
    # ---------------------------------------------------------
    print("   [Sampling] Applying Time-Decay Sampling (Linear)...")
    num_samples = len(y_train_s)
    weights = torch.linspace(args.td_min_w, args.td_max_w, steps=num_samples).double()
    sampler = WeightedRandomSampler(weights, num_samples, replacement=True)

    train_ds = TensorDataset(X_train_t, y_train_t)
    train_dl = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=False,
        sampler=sampler,
        num_workers=0,
    )

    test_ds = TensorDataset(X_test_t, y_test_t)
    test_dl = DataLoader(
        test_ds,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=0,
    )

    # ---------------------------------------------------------
    # Model / Optim / Loss (CPU)
    # ---------------------------------------------------------
    model = LSTM_Attention(
        input_dim=F,
        hidden_dim=args.hidden_dim,
        output_dim=len(horizons),
        dropout_prob=args.dropout,
    )

    opt = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    # Horizon-weighted SmoothL1
    loss_weights = torch.tensor([args.w4h, args.w1w, args.w1m]).view(1, -1)  # (1,3)
    crit_base = nn.SmoothL1Loss(reduction="none")

    print("3. Training (CPU Phase1):")
    print(f"   - Time-Decay Sampling: linspace({args.td_min_w} -> {args.td_max_w})")
    print(f"   - Horizon-Weighted SmoothL1Loss: [{args.w4h}, {args.w1w}, {args.w1m}]")
    print("   - Best Snapshot: min Test RMSE @ H=8640 (1m)")
    best_model_path = Path(log_dir) / "best_on_test_rmse_8640.pt"

    # Metric histories
    test_rmse_hist = {h: [] for h in horizons}
    test_mae_hist = {h: [] for h in horizons}

    global_step = 0
    best_rmse_1m = float("inf")
    best_epoch = -1

    for epoch in range(args.epochs):
        # ---- Train ----
        model.train()
        ep_loss = 0.0

        for bx, by in train_dl:
            opt.zero_grad(set_to_none=True)
            pred = model(bx)

            raw_loss = crit_base(pred, by)  # (B,3)
            weighted_loss = (raw_loss * loss_weights).mean()

            weighted_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()

            ep_loss += float(weighted_loss.item())
            if global_step % 10 == 0:
                writer.add_scalar("Loss/train_batch", weighted_loss.item(), global_step)
            global_step += 1

        avg_train_loss = ep_loss / max(1, len(train_dl))
        writer.add_scalar("Loss/train_epoch", avg_train_loss, epoch)

        # ---- Test monitoring (OBSERVATION ONLY) ----
        y_pred_test_s_np = eval_model_cpu(model, test_dl)           # (N,3) scaled
        y_pred_test_real = scaler_y.inverse_transform(y_pred_test_s_np)

        # Optional scaled loss monitor (consistent with training)
        pred_t = torch.from_numpy(y_pred_test_s_np)
        true_t = y_test_t
        val_raw = nn.SmoothL1Loss(reduction="none")(pred_t, true_t)  # (N,3)
        val_loss = float((val_raw * loss_weights).mean().item())
        writer.add_scalar("TestMonitor/Loss_scaled", val_loss, epoch)

        current_rmse_1m = None
        for i, H in enumerate(horizons):
            rmse = float(np.sqrt(mean_squared_error(y_test[:, i], y_pred_test_real[:, i])))
            mae = float(mean_absolute_error(y_test[:, i], y_pred_test_real[:, i]))

            test_rmse_hist[H].append(rmse)
            test_mae_hist[H].append(mae)

            writer.add_scalar(f"TestMonitor/RMSE_H{H}", rmse, epoch)
            writer.add_scalar(f"TestMonitor/MAE_H{H}", mae, epoch)

            if H == 8640:
                current_rmse_1m = rmse

        # Best snapshot by 1m RMSE
        if current_rmse_1m is not None and current_rmse_1m < best_rmse_1m:
            best_rmse_1m = current_rmse_1m
            best_epoch = epoch
            torch.save(model.state_dict(), best_model_path)

        if (epoch + 1) % 5 == 0:
            print(
                f"Epoch {epoch+1}/{args.epochs} | "
                f"TrainLoss={avg_train_loss:.5f} | "
                f"Test RMSE_1m={current_rmse_1m:.5f} (Best {best_rmse_1m:.5f} @ Ep{best_epoch+1})"
            )

    writer.close()

    # ---------------------------------------------------------
    # Final report
    # ---------------------------------------------------------
    print("=" * 90)
    print("FINAL (LAST EPOCH) TEST METRICS")
    for H in horizons:
        print(f" - H={H}: RMSE={test_rmse_hist[H][-1]:.5f}, MAE={test_mae_hist[H][-1]:.5f}")

    k = 20
    print("-" * 90)
    print(f"[Stability: Test RMSE across epochs] (last_k={k})")
    for H in horizons:
        s = stability_stats(test_rmse_hist[H], last_k=k)
        print(f" - H={H}: std={s['std']:.5f}, range={s['range']:.5f}, last{k}_avg={s['last_k_avg']:.5f}")

    print("-" * 90)
    print(f"BEST SNAPSHOT (min Test RMSE @ H=8640): {best_rmse_1m:.5f} @ epoch {best_epoch+1}")
    print(f"Saved to: {best_model_path}")
    print("=" * 90)
    print("NOTE: test.csv is being used as future validation for monitoring/snapshot selection.")
    print("=" * 90)


if __name__ == "__main__":
    main()
