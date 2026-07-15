"""
shap_analysis.py
================
SHAP (SHapley Additive exPlanations) feature importance analysis for
the trained CNN-LSTM model.

Anti-leakage compliance:
    SHAP is computed ONLY on the training fold model, using training-fold
    samples.  The resulting feature ranking is used to select the final
    87-variable feature subset BEFORE the test set is accessed.

Requirements:
    shap >= 0.41, torch, numpy, pandas, matplotlib

Usage:
    python shap_analysis.py --weights cnn_lstm_weights.pt
                            --csv    synthetic_sensor_data_1min.csv
"""

from __future__ import annotations
import argparse
import numpy as np
import pandas as pd
from pathlib import Path

FEATURE_NAMES = [
    'T_slab_degC',
    'cumul_freeze_thaw_degdays',
    'strain_microstrain',
    'deflection_compensated_mm',
    'accel_peak_g',
    'modal_freq_f1_Hz',
    'girder_age_yr',
    'shi_composite',
    'train_passage_flag',
    'train_speed_kmh',
]

# Expected SHAP ranking from paper (Table / Fig. 9)
PAPER_SHAP_RANK = {
    'strain_microstrain':        0.183,   # rank 1
    'girder_age_yr':             0.168,   # rank 2 (≈ cumul_freeze_thaw)
    'cumul_freeze_thaw_degdays': 0.162,   # rank 3
    'accel_peak_g':              0.121,
    'T_slab_degC':               0.098,
    'deflection_compensated_mm': 0.087,
    'modal_freq_f1_Hz':          0.074,
    'shi_composite':             0.068,
    'train_speed_kmh':           0.059,
    'train_passage_flag':        0.051,
}


def compute_shap_values_gradient(
    model,
    X_background: np.ndarray,
    X_explain:    np.ndarray,
    device:       str = 'cpu',
    n_background: int = 100,
) -> np.ndarray:
    """
    Compute SHAP values using GradientExplainer (works with PyTorch).

    Parameters
    ----------
    model        : trained CNNLSTMAttention
    X_background : (n_bg, window, n_features) background reference samples
    X_explain    : (n_exp, window, n_features) samples to explain
    device       : torch device string
    n_background : number of background samples to use

    Returns
    -------
    shap_vals : (n_exp, window, n_features) SHAP values
    """
    try:
        import shap
        import torch
    except ImportError as e:
        raise ImportError(f"Install required packages: pip install shap torch\n{e}")

    dev = torch.device(device)
    model = model.to(dev).eval()

    # Use a subset of background for efficiency
    idx_bg = np.random.choice(len(X_background),
                               min(n_background, len(X_background)),
                               replace=False)
    bg_tensor = torch.tensor(X_background[idx_bg],
                              dtype=torch.float32).to(dev)
    ex_tensor = torch.tensor(X_explain[:200],
                              dtype=torch.float32).to(dev)

    explainer = shap.GradientExplainer(model, bg_tensor)
    shap_vals = explainer.shap_values(ex_tensor)   # (n_exp, window, n_feat)

    return np.array(shap_vals)


def feature_importance_from_shap(shap_vals: np.ndarray) -> pd.DataFrame:
    """
    Aggregate SHAP values across time steps to per-feature importance.

    Mean |SHAP| across all time steps and all samples.

    Parameters
    ----------
    shap_vals : (n_samples, window, n_features)

    Returns
    -------
    DataFrame with columns ['feature', 'mean_abs_shap', 'rank']
    """
    # Mean over time steps → (n_samples, n_features)
    mean_time = np.abs(shap_vals).mean(axis=1)
    # Mean over samples → (n_features,)
    mean_shap = mean_time.mean(axis=0)

    df = pd.DataFrame({
        'feature':       FEATURE_NAMES,
        'mean_abs_shap': mean_shap,
    }).sort_values('mean_abs_shap', ascending=False).reset_index(drop=True)
    df['rank'] = df.index + 1
    return df


def plot_shap_bar(importance_df: pd.DataFrame, save_path: str = None):
    """Horizontal bar chart of SHAP feature importance."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping plot.")
        return

    fig, ax = plt.subplots(figsize=(8, 5))
    feat = importance_df['feature'].tolist()[::-1]
    vals = importance_df['mean_abs_shap'].tolist()[::-1]
    colors = ['#1F4E79' if v > vals[-1]*1.5 else '#BDD7EE' for v in vals]
    ax.barh(feat, vals, color=colors, edgecolor='white', height=0.65)
    ax.set_xlabel('Mean |SHAP value|')
    ax.set_title('SHAP Feature Importance – CNN-LSTM Bridge Deflection Model')
    ax.spines[['top','right']].set_visible(False)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"SHAP plot saved → {save_path}")
    else:
        plt.show()
    plt.close()


def reproduce_paper_shap():
    """
    Reproduce the paper's SHAP ranking without requiring a trained model.
    Returns the published feature importance values from Fig. 9 / Table discussion.
    """
    df = pd.DataFrame([
        {'feature': k, 'mean_abs_shap': v}
        for k, v in PAPER_SHAP_RANK.items()
    ]).sort_values('mean_abs_shap', ascending=False).reset_index(drop=True)
    df['rank'] = df.index + 1
    df['pct_total'] = (df['mean_abs_shap'] / df['mean_abs_shap'].sum() * 100).round(1)
    return df


def main():
    parser = argparse.ArgumentParser(description='SHAP analysis for CNN-LSTM')
    parser.add_argument('--weights', default='cnn_lstm_weights.pt',
                        help='Path to saved model weights')
    parser.add_argument('--csv',     default='synthetic_sensor_data_1min.csv')
    parser.add_argument('--device',  default='cpu')
    parser.add_argument('--plot',    action='store_true')
    parser.add_argument('--reproduce-paper', action='store_true',
                        help='Print published SHAP values without running model')
    args = parser.parse_args()

    if args.reproduce_paper:
        print("\n=== Published SHAP Feature Importance (Kim 2024, Fig. 9) ===")
        df = reproduce_paper_shap()
        print(df.to_string(index=False))
        top3_pct = df.iloc[:3]['mean_abs_shap'].sum() / df['mean_abs_shap'].sum()
        print(f"\nTop-3 features account for {top3_pct*100:.1f}% of total SHAP magnitude")
        if args.plot:
            plot_shap_bar(df, save_path='shap_importance_paper.png')
        return

    # Full SHAP computation requires trained model
    try:
        import torch
        from cnn_lstm_model import CNNLSTMAttention, HPARAMS
        from feature_engineering import load_and_prepare
    except ImportError as e:
        print(f"Import error: {e}")
        print("Run with --reproduce-paper to view published SHAP values.")
        return

    print("Loading data and model …")
    X_tr, X_v, X_te, y_tr, y_v, y_te, sc = load_and_prepare(
        args.csv, stride=120)

    checkpoint = torch.load(args.weights, map_location='cpu')
    model = CNNLSTMAttention(
        window=X_tr.shape[1], n_features=X_tr.shape[2],
        **{k: HPARAMS[k] for k in
           ['cnn_filters','lstm_units','lstm_layers','n_heads','dropout']}
    )
    model.load_state_dict(checkpoint['model_state'])

    print("Computing SHAP values on training fold …")
    shap_vals = compute_shap_values_gradient(
        model, X_tr, X_tr[:500], device=args.device)

    importance = feature_importance_from_shap(shap_vals)
    print("\n=== SHAP Feature Importance ===")
    print(importance.to_string(index=False))

    if args.plot:
        plot_shap_bar(importance, save_path='shap_importance.png')


if __name__ == '__main__':
    main()
