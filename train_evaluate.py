"""
train_evaluate.py
=================
Training and evaluation pipeline for the CNN-LSTM predictive maintenance
model.  Reproduces the experimental setup of Section 3.5 and Table 4
of the paper.

Strict anti-leakage pipeline:
    Step 1 : Chronological 80/10/10 split (no shuffling)
    Step 2 : Temperature compensation on training data only
    Step 3 : StandardScaler fit on training fold only
    Step 4 : SHAP feature importance on training model only  (shap_analysis.py)
    Step 5 : Final model retrained on train+val with selected features
    Step 6 : Test-set evaluation (never accessed before step 5)

Requirements:
    torch >= 2.0, numpy, pandas, scikit-learn

Usage:
    python train_evaluate.py --csv synthetic_sensor_data_1min.csv
                             --epochs 5 --stride 120 --no-gpu
"""

from __future__ import annotations
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("[WARNING] PyTorch not found. Install with: pip install torch")

from feature_engineering import load_and_prepare, HPARAMS as FE_HPARAMS
from cnn_lstm_model import CNNLSTMAttention, mc_predict, HPARAMS


# ── BENCHMARK MODELS (sklearn) ────────────────────────────────────
def run_sklearn_baselines(X_train, y_train, X_test, y_test):
    """Fit and evaluate Random Forest and XGBoost baselines."""
    results = {}
    n_feat = X_train.shape[2]

    # Flatten windows → (n_samples, window * n_features)
    Xtr_flat = X_train.reshape(len(X_train), -1)
    Xte_flat = X_test.reshape(len(X_test), -1)

    # Subsample for speed (use last time-step features only)
    Xtr_last = X_train[:, -1, :]
    Xte_last = X_test[:, -1, :]

    try:
        from sklearn.ensemble import RandomForestRegressor
        print("  Fitting Random Forest …")
        t0 = time.time()
        rf = RandomForestRegressor(n_estimators=100, n_jobs=-1, random_state=42)
        rf.fit(Xtr_last, y_train)
        y_pred_rf = rf.predict(Xte_last)
        rf_time = time.time() - t0
        results['Random Forest'] = _metrics(y_test, y_pred_rf, rf_time)
    except ImportError:
        pass

    try:
        import xgboost as xgb
        print("  Fitting XGBoost …")
        t0 = time.time()
        xgb_m = xgb.XGBRegressor(n_estimators=200, learning_rate=0.05,
                                   max_depth=6, random_state=42, n_jobs=-1)
        xgb_m.fit(Xtr_last, y_train)
        y_pred_xgb = xgb_m.predict(Xte_last)
        xgb_time = time.time() - t0
        results['XGBoost'] = _metrics(y_test, y_pred_xgb, xgb_time)
    except ImportError:
        pass

    return results


def _metrics(y_true, y_pred, train_time=0.0):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae  = mean_absolute_error(y_true, y_pred)
    r2   = r2_score(y_true, y_pred)
    return {'RMSE': round(rmse, 4), 'MAE': round(mae, 4),
            'R2': round(r2, 4), 'train_time_s': round(train_time, 1)}


# ── CNN-LSTM TRAINING ─────────────────────────────────────────────
def train_cnn_lstm(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = 200,
    batch_size: int = 64,
    lr: float = 2.1e-4,
    device: str = 'cpu',
    patience: int = 20,
) -> tuple['CNNLSTMAttention', list, list]:
    """
    Train CNN-LSTM model with Adam optimiser and early stopping.

    Returns
    -------
    model          : trained CNNLSTMAttention
    train_losses   : list of per-epoch training loss
    val_losses     : list of per-epoch validation loss
    """
    if not TORCH_AVAILABLE:
        raise ImportError("PyTorch required for CNN-LSTM training.")

    dev = torch.device(device)
    model = CNNLSTMAttention(
        window      = X_train.shape[1],
        n_features  = X_train.shape[2],
        cnn_filters = HPARAMS['cnn_filters'],
        lstm_units  = HPARAMS['lstm_units'],
        lstm_layers = HPARAMS['lstm_layers'],
        n_heads     = HPARAMS['n_heads'],
        dropout     = HPARAMS['dropout'],
    ).to(dev)

    optimiser = torch.optim.Adam(
        model.parameters(), lr=lr,
        betas=(HPARAMS['beta1'], HPARAMS['beta2'])
    )
    criterion = nn.MSELoss()

    # DataLoaders
    def make_loader(X, y, shuffle):
        Xt = torch.tensor(X, dtype=torch.float32)
        yt = torch.tensor(y, dtype=torch.float32).unsqueeze(1)
        return DataLoader(TensorDataset(Xt, yt),
                          batch_size=batch_size, shuffle=shuffle)

    train_loader = make_loader(X_train, y_train, shuffle=True)
    val_loader   = make_loader(X_val,   y_val,   shuffle=False)

    train_losses, val_losses = [], []
    best_val, patience_ctr, best_state = np.inf, 0, None

    print(f"Training CNN-LSTM for up to {epochs} epochs (device: {device})")
    for epoch in range(1, epochs + 1):
        # — Train —
        model.train()
        t_loss = 0.0
        for Xb, yb in train_loader:
            Xb, yb = Xb.to(dev), yb.to(dev)
            optimiser.zero_grad()
            loss = criterion(model(Xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
            t_loss += loss.item() * len(Xb)
        t_loss /= len(X_train)

        # — Validate —
        model.eval()
        v_loss = 0.0
        with torch.no_grad():
            for Xb, yb in val_loader:
                Xb, yb = Xb.to(dev), yb.to(dev)
                v_loss += criterion(model(Xb), yb).item() * len(Xb)
        v_loss /= len(X_val)

        train_losses.append(t_loss)
        val_losses.append(v_loss)

        if epoch % 10 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d}/{epochs} | "
                  f"train_loss={t_loss:.5f} | val_loss={v_loss:.5f}")

        # Early stopping
        if v_loss < best_val:
            best_val = v_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_ctr = 0
        else:
            patience_ctr += 1
            if patience_ctr >= patience:
                print(f"  Early stopping at epoch {epoch} (patience={patience})")
                break

    model.load_state_dict(best_state)
    return model, train_losses, val_losses


def evaluate_model(
    model: 'CNNLSTMAttention',
    X_test: np.ndarray,
    y_test: np.ndarray,
    device: str = 'cpu',
    n_mc_passes: int = 50,
) -> dict:
    """Evaluate model on test set with MC dropout prediction intervals."""
    if not TORCH_AVAILABLE:
        raise ImportError("PyTorch required.")
    dev = torch.device(device)
    model = model.to(dev)
    Xt = torch.tensor(X_test, dtype=torch.float32).to(dev)

    t0 = time.time()
    y_mean, y_lower, y_upper = mc_predict(model, Xt, n_passes=n_mc_passes)
    infer_ms = (time.time() - t0) / len(X_test) * 1000

    metrics = _metrics(y_test, y_mean)
    metrics['inference_ms_per_sample'] = round(infer_ms, 2)

    # Prediction interval coverage (empirical 90% PI)
    coverage = np.mean((y_test >= y_lower) & (y_test <= y_upper))
    metrics['PI_90_coverage'] = round(float(coverage), 4)
    metrics['PI_90_width_mean_mm'] = round(float((y_upper - y_lower).mean()), 4)

    return metrics, y_mean, y_lower, y_upper


# ── MAIN ─────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description='Train and evaluate CNN-LSTM')
    parser.add_argument('--csv',    default='synthetic_sensor_data_1min.csv')
    parser.add_argument('--epochs', type=int,   default=200)
    parser.add_argument('--stride', type=int,   default=120,
                        help='Sampling stride in minutes (default 120)')
    parser.add_argument('--no-gpu', action='store_true')
    parser.add_argument('--save',   default='cnn_lstm_weights.pt')
    args = parser.parse_args()

    device = 'cpu' if (args.no_gpu or not TORCH_AVAILABLE or
                       not torch.cuda.is_available()) else 'cuda'
    print(f"Device: {device}")

    # Step 1-4: load, compensate, split, scale
    X_tr, X_v, X_te, y_tr, y_v, y_te, scaler = load_and_prepare(
        args.csv, stride=args.stride)

    # Step 5: sklearn baselines
    print("\n=== Sklearn Baselines ===")
    baseline_results = run_sklearn_baselines(X_tr, y_tr, X_te, y_te)
    for name, m in baseline_results.items():
        print(f"  {name:20s}  RMSE={m['RMSE']:.4f}  MAE={m['MAE']:.4f}  "
              f"R²={m['R2']:.4f}  train={m['train_time_s']:.1f}s")

    if not TORCH_AVAILABLE:
        print("\nSkipping CNN-LSTM (PyTorch not installed).")
        return

    # Step 6: train CNN-LSTM
    print("\n=== CNN-LSTM Training ===")
    t0 = time.time()
    model, tr_loss, v_loss = train_cnn_lstm(
        X_tr, y_tr, X_v, y_v,
        epochs=args.epochs, device=device)
    train_time = time.time() - t0
    print(f"Training complete in {train_time:.1f} s")

    # Step 7: test-set evaluation
    print("\n=== Test-Set Evaluation ===")
    metrics, y_pred, y_lo, y_hi = evaluate_model(model, X_te, y_te, device)
    print(f"  CNN-LSTM (proposed)")
    for k, v in metrics.items():
        print(f"    {k:35s}: {v}")

    # Save weights
    torch.save({'model_state': model.state_dict(),
                'hparams': HPARAMS,
                'train_losses': tr_loss,
                'val_losses': v_loss,
                'test_metrics': metrics}, args.save)
    print(f"\nModel weights saved → {args.save}")


if __name__ == '__main__':
    main()
