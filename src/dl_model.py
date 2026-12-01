# src/dl_model.py
import json
import logging
import os
from datetime import datetime, timezone
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, mean_absolute_error, mean_squared_error, r2_score
from torch.utils.data import DataLoader, TensorDataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("flowcast.dl")

SEQ_LEN = 12          # 12 x 30-min = 6 hours of lookback
BATCH_SIZE = 256
MAX_EPOCHS = 25
PATIENCE = 5
LR = 1e-3

class MultiTaskSequenceGRU(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 96, num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.vol_head = nn.Linear(hidden_dim, 1)
        self.cong_head = nn.Linear(hidden_dim, 4)

    def forward(self, x):
        out, _ = self.gru(x)
        h = self.dropout(out[:, -1, :])
        return self.vol_head(h).squeeze(-1), self.cong_head(h)

def _build_sequences(df: pd.DataFrame, X_scaled: np.ndarray, seq_len: int):
    """Build per-road sliding windows without crossing road boundaries."""
    df = df.reset_index(drop=True)
    X_seqs, y_vols, y_congs, ts_list = [], [], [], []

    for _, grp in df.groupby("road_id", sort=False):
        idx = grp.index.values
        if len(idx) <= seq_len:
            continue
        road_X = X_scaled[idx]
        road_vol = grp["traffic_volume"].values
        road_cong = grp["congestion_target"].values
        road_ts = grp["timestamp"].values

        for i in range(seq_len - 1, len(idx)):
            X_seqs.append(road_X[i - seq_len + 1 : i + 1])
            y_vols.append(road_vol[i])
            y_congs.append(road_cong[i])
            ts_list.append(road_ts[i])

    return (
        np.array(X_seqs, dtype=np.float32),
        np.array(y_vols, dtype=np.float32),
        np.array(y_congs, dtype=np.int64),
        np.array(ts_list),
    )

def _mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mask = y_true > 1.0
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100.0)

def train_dl_model(data_path: str = "data/processed/features_v1.parquet"):
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Training MultiTaskSequenceGRU on device: {device}")

    df = pd.read_parquet(data_path).sort_values(["road_id", "timestamp"]).reset_index(drop=True)
    bundle = joblib.load("models/scaler_bundle.joblib")
    preprocessor, feature_cols = bundle["preprocessor"], bundle["feature_cols"]

    # Same chronological cutoffs as ml_models.py
    unique_ts = np.sort(df["timestamp"].unique())
    t_train = unique_ts[int(len(unique_ts) * 0.70)]
    t_val = unique_ts[int(len(unique_ts) * 0.85)]

    X_scaled = preprocessor.transform(df[feature_cols]).astype(np.float32)
    logger.info(f"Building sliding-window sequences (seq_len={SEQ_LEN})...")
    X_seq, y_vol, y_cong, seq_ts = _build_sequences(df, X_scaled, SEQ_LEN)

    # Target scaling for stable GRU gradients (fit on train only)
    tr_mask = seq_ts <= t_train
    va_mask = (seq_ts > t_train) & (seq_ts <= t_val)
    te_mask = seq_ts > t_val

    vol_mean = float(y_vol[tr_mask].mean())
    vol_std = float(y_vol[tr_mask].std())

    def make_loader(mask, shuffle=False):
        ds = TensorDataset(
            torch.from_numpy(X_seq[mask]),
            torch.from_numpy((y_vol[mask] - vol_mean) / vol_std),
            torch.from_numpy(y_cong[mask]),
        )
        return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle)

    train_loader = make_loader(tr_mask, shuffle=True)
    val_loader = make_loader(va_mask, shuffle=False)
    test_loader = make_loader(te_mask, shuffle=False)

    model = MultiTaskSequenceGRU(input_dim=len(feature_cols)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
    mse = nn.MSELoss()
    ce = nn.CrossEntropyLoss()

    best_val_loss = float("inf")
    best_state = None
    no_improve = 0
    history = []

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        tr_loss = 0.0
        for bx, bv, bc in train_loader:
            bx, bv, bc = bx.to(device), bv.to(device), bc.to(device)
            optimizer.zero_grad()
            pv, pc = model(bx)
            loss = mse(pv, bv) + 0.3 * ce(pc, bc)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tr_loss += loss.item() * len(bx)
        tr_loss /= tr_mask.sum()

        model.eval()
        va_loss = 0.0
        with torch.no_grad():
            for bx, bv, bc in val_loader:
                bx, bv, bc = bx.to(device), bv.to(device), bc.to(device)
                pv, pc = model(bx)
                va_loss += (mse(pv, bv) + 0.3 * ce(pc, bc)).item() * len(bx)
        va_loss /= va_mask.sum()

        scheduler.step(va_loss)
        history.append({"epoch": epoch, "train_loss": round(tr_loss, 5), "val_loss": round(va_loss, 5)})
        logger.info(f"Epoch {epoch:02d}/{MAX_EPOCHS} | train_loss={tr_loss:.4f} | val_loss={va_loss:.4f}")

        if va_loss < best_val_loss:
            best_val_loss = va_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                logger.info(f"Early stopping triggered at epoch {epoch}.")
                break

    model.load_state_dict(best_state)
    torch.save(
        {"state_dict": best_state, "input_dim": len(feature_cols), "seq_len": SEQ_LEN, "vol_mean": vol_mean, "vol_std": vol_std},
        "models/multitask_gru.pt",
    )

    # Evaluate on held-out test window
    model.eval()
    preds_vol, preds_cong = [], []
    with torch.no_grad():
        for bx, _, _ in test_loader:
            pv, pc = model(bx.to(device))
            preds_vol.append(pv.cpu().numpy() * vol_std + vol_mean)
            preds_cong.append(torch.argmax(pc, dim=-1).cpu().numpy())

    y_pred_vol = np.concatenate(preds_vol)
    y_pred_cong = np.concatenate(preds_cong)
    y_true_vol = y_vol[te_mask]
    y_true_cong = y_cong[te_mask]

    dl_rmse = round(float(np.sqrt(mean_squared_error(y_true_vol, y_pred_vol))), 3)
    dl_mae = round(float(mean_absolute_error(y_true_vol, y_pred_vol)), 3)
    dl_mape = round(_mape(y_true_vol, y_pred_vol), 2)
    dl_r2 = round(float(r2_score(y_true_vol, y_pred_vol)), 4)
    dl_f1 = round(float(f1_score(y_true_cong, y_pred_cong, average="macro")), 4)

    # Head-to-head benchmark vs Classical ML
    sb = pd.read_csv("reports/classical_scoreboard.csv")
    dl_rows = pd.DataFrame([
        {"Target": "traffic_volume", "Model": "PyTorch_MultiTask_GRU", "RMSE": dl_rmse, "MAE": dl_mae, "MAPE_%": dl_mape, "R2": dl_r2},
        {"Target": "congestion_level", "Model": "PyTorch_MultiTask_GRU", "Macro_F1": dl_f1},
    ])
    combined = pd.concat([sb, dl_rows], ignore_index=True)
    combined.to_csv("reports/dl_vs_ml_benchmark.csv", index=False)

    with open("models/dl_model_card.json", "w", encoding="utf-8") as f:
        json.dump({
            "version": "1.0",
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "seq_len": SEQ_LEN,
            "metrics": {"RMSE": dl_rmse, "MAE": dl_mae, "MAPE_%": dl_mape, "R2": dl_r2, "Macro_F1": dl_f1},
            "loss_history": history,
        }, f, indent=2)

    logger.info(f"DL Evaluation Complete | Volume RMSE={dl_rmse} | MAPE={dl_mape}% | Congestion Macro-F1={dl_f1}")

if __name__ == "__main__":
    train_dl_model()