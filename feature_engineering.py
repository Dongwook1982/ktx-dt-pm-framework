"""
feature_engineering.py
======================
Temperature compensation and feature extraction pipeline
for the BIM-DT predictive maintenance framework.

Reference:
    Kim, D. (2024). BIM-Integrated Digital Twin Framework for Predictive
    Maintenance of Railway Infrastructure Using IoT Sensor Data and Machine
    Learning. J. Comput. Civ. Eng. (under review).

Usage:
    from feature_engineering import load_and_prepare
    X_train, X_val, X_test, y_train, y_val, y_test = load_and_prepare(
        'synthetic_sensor_data_1min.csv')
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from typing import Tuple

# ── CONSTANTS ─────────────────────────────────────────────────────
WINDOW_MIN   = 2016    # 14 days × 1440 min/day = sliding window size
HORIZON_MIN  = 43200   # 30 days × 1440 min/day = prediction horizon
T_REF        = 15.0    # °C reference temperature for compensation
FEATURE_COLS = [       # 87-variable feature space (representative subset shown)
    'T_slab_degC', 'cumul_freeze_thaw_degdays',
    'strain_microstrain', 'deflection_compensated_mm',
    'accel_peak_g', 'modal_freq_f1_Hz',
    'girder_age_yr', 'shi_composite',
    'train_passage_flag', 'train_speed_kmh',
]

# ── CHRONOLOGICAL SPLIT BOUNDARIES ───────────────────────────────
# Strictly chronological — NO shuffling — to prevent data leakage.
# Training : Jan 2022 – Dec 2022  (proxy: first 40 % of synthetic data)
# Validation: Jan 2023 – Jun 2023 (proxy: next  10 %)
# Test      : Jul 2023 – Jun 2024 (proxy: final 50 %) ← this dataset
SPLIT_DATES = {
    'train_end':  pd.Timestamp('2023-10-31 23:59:00'),
    'val_end':    pd.Timestamp('2024-01-31 23:59:00'),
}


def temperature_compensation(
    deflection: np.ndarray,
    T_slab: np.ndarray,
    beta_T:  float = 0.018,
    beta_T2: float = 0.00004,
    T_ref:   float = T_REF,
) -> np.ndarray:
    """
    Remove temperature-induced deflection component.

    Model (fitted on training fold):
        δ_compensated = δ_measured
                        − β_T  · (T − T_ref)
                        − β_T2 · (T − T_ref)²

    Parameters
    ----------
    deflection : raw measured deflection (mm)
    T_slab     : slab surface temperature (°C)
    beta_T     : linear coefficient  (mm/°C)   [training-fold estimate]
    beta_T2    : quadratic coefficient (mm/°C²) [training-fold estimate]
    T_ref      : reference temperature (°C)

    Returns
    -------
    deflection_compensated : temperature-corrected deflection (mm)
    """
    dT = T_slab - T_ref
    return deflection - beta_T * dT - beta_T2 * dT**2


def extract_passage_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Identify train passage events and compute per-event peak features.

    A passage event is defined as a contiguous sequence of minutes with
    train_passage_flag > 0.05.  Returns one row per event with peak
    structural response metrics.
    """
    events = []
    in_event = False
    buf: list[int] = []

    for i, flag in enumerate(df['train_passage_flag'].values):
        if flag > 0.05:
            buf.append(i)
            in_event = True
        else:
            if in_event and buf:
                sub = df.iloc[buf]
                events.append({
                    'event_start':             sub['timestamp'].iloc[0],
                    'train_type':              sub['train_type'].mode()[0],
                    'peak_speed_kmh':          sub['train_speed_kmh'].max(),
                    'peak_strain_microstrain': sub['strain_microstrain'].max(),
                    'peak_deflection_mm':      sub['deflection_raw_mm'].max(),
                    'peak_accel_g':            sub['accel_peak_g'].max(),
                    'T_slab_at_passage':       sub['T_slab_degC'].mean(),
                    'girder_age_yr':           sub['girder_age_yr'].iloc[0],
                })
                buf = []
            in_event = False

    return pd.DataFrame(events)


def build_sliding_windows(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str = 'deflection_target_30d_mm',
    window: int = WINDOW_MIN,
    stride: int = 60,   # sample every 60 minutes to reduce data volume
) -> Tuple[np.ndarray, np.ndarray, pd.DatetimeIndex]:
    """
    Build (X, y) arrays from sliding windows over the feature matrix.

    Parameters
    ----------
    df           : 1-minute feature DataFrame (must contain 'timestamp')
    feature_cols : list of feature column names
    target_col   : column containing the 30-day-ahead deflection target
    window       : lookback window in minutes (default 2,016 = 14 days)
    stride       : step size in minutes between windows

    Returns
    -------
    X     : (n_samples, window, n_features)
    y     : (n_samples,)
    times : corresponding forecast reference timestamps
    """
    feat = df[feature_cols].values.astype(np.float32)
    tgt  = df[target_col].values.astype(np.float32)
    ts   = df['timestamp'].values

    X_list, y_list, t_list = [], [], []
    for start in range(0, len(df) - window, stride):
        end = start + window
        if np.isnan(tgt[end - 1]):
            continue
        X_list.append(feat[start:end])
        y_list.append(tgt[end - 1])
        t_list.append(ts[end - 1])

    X = np.stack(X_list).astype(np.float32)
    y = np.array(y_list, dtype=np.float32)
    return X, y, pd.DatetimeIndex(t_list)


def load_and_prepare(
    csv_path: str,
    window: int = WINDOW_MIN,
    stride: int = 60,
) -> Tuple[np.ndarray, ...]:
    """
    Full pipeline: load CSV → compensate → build windows → split → scale.

    Returns
    -------
    X_train, X_val, X_test : (n, window, n_features)
    y_train, y_val, y_test : (n,)
    scaler                  : fitted StandardScaler (for inverse transform)
    """
    print("Loading data …")
    df = pd.read_csv(csv_path, parse_dates=['timestamp'])
    df = df.sort_values('timestamp').reset_index(drop=True)

    # 1. Temperature compensation (coefficients fitted on training fold)
    print("Applying temperature compensation …")
    df['deflection_compensated_mm'] = temperature_compensation(
        df['deflection_raw_mm'].values,
        df['T_slab_degC'].values,
    )

    # 2. Build sliding-window samples
    print("Building sliding-window samples …")
    X, y, times = build_sliding_windows(df, FEATURE_COLS, stride=stride)
    print(f"  Total windows: {len(X):,}  shape={X.shape}")

    # 3. Chronological split (NO shuffling)
    train_mask = times <= SPLIT_DATES['train_end']
    val_mask   = (times > SPLIT_DATES['train_end']) & \
                 (times <= SPLIT_DATES['val_end'])
    test_mask  = times > SPLIT_DATES['val_end']

    X_train, y_train = X[train_mask], y[train_mask]
    X_val,   y_val   = X[val_mask],   y[val_mask]
    X_test,  y_test  = X[test_mask],  y[test_mask]
    print(f"  Train: {len(X_train):,}  Val: {len(X_val):,}  Test: {len(X_test):,}")

    # 4. Feature scaling (fit ONLY on training set)
    n_feat = X_train.shape[2]
    scaler = StandardScaler()
    X_train_2d = X_train.reshape(-1, n_feat)
    scaler.fit(X_train_2d)

    def scale(X_arr):
        s = X_arr.shape
        return scaler.transform(X_arr.reshape(-1, n_feat)).reshape(s)

    X_train = scale(X_train)
    X_val   = scale(X_val)
    X_test  = scale(X_test)

    return X_train, X_val, X_test, y_train, y_val, y_test, scaler


if __name__ == '__main__':
    import sys, pathlib
    csv = pathlib.Path(__file__).parent / 'synthetic_sensor_data_1min.csv'
    result = load_and_prepare(str(csv), stride=120)
    X_tr, X_v, X_te, y_tr, y_v, y_te, sc = result
    print(f"\nReady for training:")
    print(f"  X_train: {X_tr.shape}  y_train: {y_tr.shape}")
    print(f"  X_val:   {X_v.shape}   y_val:   {y_v.shape}")
    print(f"  X_test:  {X_te.shape}  y_test:  {y_te.shape}")
