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

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))

from src.data_utils import create_sequences

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    from torch.utils.tensorboard import SummaryWriter
except ImportError:
    from tensorboardX import SummaryWriter
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset

torch.manual_seed(SEED)


class LSTM_Attention(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, output_dim=3, dropout_prob=0.2):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.dropout = nn.Dropout(dropout_prob)
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        lstm_out, (final_h, _) = self.lstm(x)
        lstm_out = self.dropout(lstm_out)
        final_h = self.dropout(final_h)

        query = final_h.squeeze(0).unsqueeze(2)   # (B,H,1)
        scores = torch.bmm(lstm_out, query)       # (B,T,1)
        weights = torch.softmax(scores, dim=1)
        context = torch.sum(lstm_out * weights, dim=1)
        return self.fc(context)


def stability_stats(metric_hist, last_k=20):
    arr = np.array(metric_hist, dtype=float)
    std = float(np.std(arr))
    rng = float(np.max(arr) - np.min(arr))
    last_k = min(last_k, len(arr))
    last_k_avg = float(np.mean(arr[-last_k:]))
    best = float(np.min(arr))
    return {"std": std, "range": rng, "last_k_avg": last_k_avg, "best": best}


def eval_model_cpu(model, loader):
    model.eval()
    preds = []
    with torch.inference_mode():
        for bx, _ in loader:
            preds.append(model(bx).cpu().numpy())
    return np.concatenate(preds, axis=0)


def train_one_setting(
    df_train_sub: pd.DataFrame,
    df_test: pd.DataFrame,
    feature_cols,
    target_cols,
    horizons,
    input_width: int,
    epochs: int,
    batch_size: int,
    eval_batch_size: int,
    hidden_dim: int,
    dropout: float,
    lr: float,
    weight_decay: float,
    run_tag: str,
    runs_dir: Path
):
    # Create sequences
    X_train, y_train = create_sequences(
        df_train_sub,
        input_width=input_width,
        horizons=horizons,
        feature_cols=feature_cols,
        target_cols=target_cols,
    )
    X_test, y_test = create_sequences(
        df_test,
        input_width=input_width,
        horizons=horizons,
        feature_cols=feature_cols,
        target_cols=target_cols,
    )

    if X_train.size == 0 or X_test.size == 0:
        return None

    # Scaling (fit on this train subset only)
    N, T, F = X_train.shape
    scaler_x = RobustScaler()
    X_train_s = scaler_x.fit_transform(X_train.reshape(-1, F)).reshape(N, T, F)
    X_test_s = scaler_x.transform(X_test.reshape(-1, F)).reshape(X_test.shape)

    scaler_y = RobustScaler()
    y_train_s = scaler_y.fit_transform(y_train)
    y_test_s = scaler_y.transform(y_test)

    # Tensors on CPU
    X_train_t = torch.FloatTensor(X_train_s)
    y_train_t = torch.FloatTensor(y_train_s)
    X_test_t = torch.FloatTensor(X_test_s)
    y_test_t = torch.FloatTensor(y_test_s)

    train_ds = TensorDataset(X_train_t, y_train_t)
    test_ds = TensorDataset(X_test_t, y_test_t)

    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    test_dl = DataLoader(test_ds, batch_size=eval_batch_size, shuffle=False, num_workers=0)

    model = LSTM_Attention(input_dim=F, hidden_dim=hidden_dim, output_dim=len(horizons), dropout_prob=dropout)
    opt = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    # Horizon-weighted SmoothL1
    loss_weights = torch.tensor([0.2, 0.3, 0.5]).view(1, -1)  # (1,3)
    crit_base = nn.SmoothL1Loss(reduction="none")

    # TensorBoard
    run_name = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = runs_dir / f"{run_tag}_{run_name}"
    log_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(log_dir))

    # Histories
    test_rmse_hist = {h: [] for h in horizons}
    test_mae_hist = {h: [] for h in horizons}

    best_rmse_1m = float("inf")
    best_epoch = -1

    for epoch in range(epochs):
        # ---- Train
        model.train()
        ep_loss = 0.0

        for bx, by in train_dl:
            opt.zero_grad(set_to_none=True)
            pred = model(bx)
            raw_loss = crit_base(pred, by)             # (B,3)
            loss = (raw_loss * loss_weights).mean()    # scalar
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
            ep_loss += float(loss.item())

        avg_train_loss = ep_loss / max(1, len(train_dl))
        writer.add_scalar("Loss/train_epoch", avg_train_loss, epoch)

        # ---- Test monitor
        y_pred_test_s_np = eval_model_cpu(model, test_dl)                # scaled
        y_pred_test_real = scaler_y.inverse_transform(y_pred_test_s_np)  # real

        # Per-horizon metrics
        rmse_1m = None
        for i, H in enumerate(horizons):
            rmse = float(np.sqrt(mean_squared_error(y_test[:, i], y_pred_test_real[:, i])))
            mae = float(mean_absolute_error(y_test[:, i], y_pred_test_real[:, i]))
            test_rmse_hist[H].append(rmse)
            test_mae_hist[H].append(mae)
            writer.add_scalar(f"Test/RMSE_H{H}", rmse, epoch)
            writer.add_scalar(f"Test/MAE_H{H}", mae, epoch)
            if H == 8640:
                rmse_1m = rmse

        if rmse_1m is not None and rmse_1m < best_rmse_1m:
            best_rmse_1m = rmse_1m
            best_epoch = epoch

        if (epoch + 1) % 10 == 0:
            print(f"[{run_tag}] epoch {epoch+1}/{epochs} | train_loss={avg_train_loss:.5f} | test_rmse_1m={rmse_1m:.5f}")

    writer.close()

    # Final metrics (last epoch) + stability
    out = {
        "run_tag": run_tag,
        "n_train_rows": len(df_train_sub),
        "n_train_seq": len(X_train),
        "n_test_seq": len(X_test),
        "rmse_4h_last": test_rmse_hist[horizons[0]][-1],
        "rmse_1w_last": test_rmse_hist[horizons[1]][-1],
        "rmse_1m_last": test_rmse_hist[horizons[2]][-1],
        "mae_4h_last": test_mae_hist[horizons[0]][-1],
        "mae_1w_last": test_mae_hist[horizons[1]][-1],
        "mae_1m_last": test_mae_hist[horizons[2]][-1],
        "rmse_1m_best": best_rmse_1m,
        "rmse_1m_best_epoch": best_epoch + 1,
        "stability_1m_std": stability_stats(test_rmse_hist[horizons[2]], last_k=20)["std"],
        "stability_1m_range": stability_stats(test_rmse_hist[horizons[2]], last_k=20)["range"],
        "stability_1m_last20avg": stability_stats(test_rmse_hist[horizons[2]], last_k=20)["last_k_avg"],
        "tb_log_dir": str(log_dir),
    }
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed_dir", type=str, default=str(PROJECT_ROOT / "data" / "processed"))
    parser.add_argument("--runs_dir", type=str, default="runs/rolling_windows")

    parser.add_argument("--ratios", type=str, default="0.2,0.3,0.4")  # recent ratios within train.csv
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--eval_batch_size", type=int, default=2048)
    parser.add_argument("--input_width", type=int, default=128)

    parser.add_argument("--hidden_dim", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-5)

    args = parser.parse_args()

    processed_dir = Path(args.processed_dir)
    runs_dir = PROJECT_ROOT / args.runs_dir
    runs_dir.mkdir(parents=True, exist_ok=True)

    train_path = processed_dir / "train.csv"
    test_path = processed_dir / "test.csv"
    meta_path = processed_dir / "meta.json"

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
    horizons = meta["horizons"]

    ratios = [float(x.strip()) for x in args.ratios.split(",")]

    print("=" * 90)
    print("[Rolling Window Experiment]")
    print(f"Ratios (recent within train.csv): {ratios}")
    print(f"Epochs={args.epochs}, batch={args.batch_size}, eval_batch={args.eval_batch_size}, input_width={args.input_width}")
    print("=" * 90)

    results = []
    for r in ratios:
        # take last r% of train.csv rows
        start = int(len(df_train) * (1.0 - r))
        df_sub = df_train.iloc[start:].copy()

        run_tag = f"recent_{int(r*100)}pct"
        print(f"\n--- Running: {run_tag} | train_rows={len(df_sub)} (from idx {start}) ---")

        # Safety check: need enough rows for windows + horizon
        min_rows = args.input_width + max(horizons) + 5
        if len(df_sub) < min_rows:
            print(f"Skip {run_tag}: not enough rows. Need >= {min_rows}, got {len(df_sub)}")
            continue

        out = train_one_setting(
            df_train_sub=df_sub,
            df_test=df_test,
            feature_cols=feature_cols,
            target_cols=target_cols,
            horizons=horizons,
            input_width=args.input_width,
            epochs=args.epochs,
            batch_size=args.batch_size,
            eval_batch_size=args.eval_batch_size,
            hidden_dim=args.hidden_dim,
            dropout=args.dropout,
            lr=args.lr,
            weight_decay=args.weight_decay,
            run_tag=run_tag,
            runs_dir=runs_dir,
        )
        if out is None:
            print(f"Skip {run_tag}: empty sequences returned.")
            continue

        results.append(out)

    if not results:
        print("No successful runs. Check data length / horizons / input_width.")
        return

    df_res = pd.DataFrame(results).sort_values("n_train_rows").reset_index(drop=True)

    print("\n" + "=" * 90)
    print("[RESULT TABLE] (compare RMSE as window changes)")
    print("=" * 90)
    cols = [
        "run_tag", "n_train_rows", "n_train_seq",
        "rmse_4h_last", "rmse_1w_last", "rmse_1m_last",
        "rmse_1m_best", "rmse_1m_best_epoch",
        "stability_1m_std", "stability_1m_range", "stability_1m_last20avg",
        "tb_log_dir"
    ]
    with pd.option_context("display.max_colwidth", 60, "display.width", 180):
        print(df_res[cols].to_string(index=False))

    # Save csv
    out_csv = runs_dir / f"rolling_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    df_res.to_csv(out_csv, index=False)
    print(f"\nSaved: {out_csv}")


if __name__ == "__main__":
    main()
