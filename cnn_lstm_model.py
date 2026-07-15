"""
cnn_lstm_model.py
=================
Hybrid CNN-LSTM model with multi-head self-attention for structural
deflection prediction in the BIM-DT predictive maintenance framework.

Architecture (Section 3.5 of the paper):
    Input   : (batch, 2016, 10)  — 14-day 1-min windows, 10 features
    Stage 1 : 1D CNN — three conv layers (64/128/64 filters, kernel=3, ReLU, MaxPool)
    Stage 2 : Bi-directional LSTM (2 layers, 256 units/direction)
    Stage 3 : Multi-head self-attention (8 heads)
    Output  : Dense regression head → predicted deflection (mm)
    Uncertainty: Monte Carlo dropout (50 forward passes at inference)

Requirements:
    torch >= 2.0
    numpy

Reference:
    Kim, D. (2024). BIM-Integrated Digital Twin Framework for Predictive
    Maintenance of Railway Infrastructure Using IoT Sensor Data and Machine
    Learning. J. Comput. Civ. Eng. (under review).
"""

from __future__ import annotations
import numpy as np

try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("[WARNING] PyTorch not found. CNN_LSTM class is defined but cannot run.")
    # Provide stubs so the rest of the module is importable
    class nn:
        class Module: pass
        class Sequential: pass


# ── HYPERPARAMETERS (optimal from Bayesian HPO, 200 trials) ──────
HPARAMS = {
    'window':        2016,    # input time steps (14 days at 1-min)
    'n_features':      10,    # number of input features
    'cnn_filters':   [64, 128, 64],   # conv layer filter counts
    'cnn_kernel':       3,
    'pool_stride':      2,
    'lstm_units':     256,    # hidden units per direction
    'lstm_layers':      2,
    'n_heads':          8,    # attention heads
    'dropout':       0.22,
    'lr':          2.1e-4,
    'beta1':         0.9,
    'beta2':         0.999,
    'batch_size':      64,
    'epochs':         200,
    'loss':          'mse',
    'total_params': '~4.7M',
}


class CNNLSTMAttention(nn.Module if TORCH_AVAILABLE else object):
    """
    Hybrid CNN-LSTM with multi-head self-attention for time-series regression.

    Parameters
    ----------
    window      : int   number of input time steps
    n_features  : int   number of input features per step
    cnn_filters : list  filter counts for each 1D conv layer
    cnn_kernel  : int   convolution kernel size
    pool_stride : int   max-pooling stride
    lstm_units  : int   LSTM hidden units per direction
    lstm_layers : int   stacked LSTM layers
    n_heads     : int   multi-head attention heads
    dropout     : float dropout probability
    """

    def __init__(
        self,
        window:      int   = HPARAMS['window'],
        n_features:  int   = HPARAMS['n_features'],
        cnn_filters: list  = HPARAMS['cnn_filters'],
        cnn_kernel:  int   = HPARAMS['cnn_kernel'],
        pool_stride: int   = HPARAMS['pool_stride'],
        lstm_units:  int   = HPARAMS['lstm_units'],
        lstm_layers: int   = HPARAMS['lstm_layers'],
        n_heads:     int   = HPARAMS['n_heads'],
        dropout:     float = HPARAMS['dropout'],
    ):
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch is required to instantiate CNNLSTMAttention.")
        super().__init__()

        # ── Stage 1: 1D CNN feature extractor ────────────────────
        cnn_layers = []
        in_ch = n_features
        for out_ch in cnn_filters:
            cnn_layers += [
                nn.Conv1d(in_ch, out_ch, kernel_size=cnn_kernel, padding=cnn_kernel//2),
                nn.ReLU(),
                nn.MaxPool1d(kernel_size=2, stride=pool_stride),
                nn.Dropout(dropout),
            ]
            in_ch = out_ch
        self.cnn = nn.Sequential(*cnn_layers)

        # Compute CNN output length
        cnn_out_len = window
        for _ in cnn_filters:
            cnn_out_len = (cnn_out_len + pool_stride - 1) // pool_stride

        # ── Stage 2: Bi-directional LSTM ─────────────────────────
        lstm_in = cnn_filters[-1]
        self.lstm = nn.LSTM(
            input_size=lstm_in,
            hidden_size=lstm_units,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )
        lstm_out_dim = lstm_units * 2   # bidirectional

        # ── Stage 3: Multi-head self-attention ───────────────────
        self.attention = nn.MultiheadAttention(
            embed_dim=lstm_out_dim,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.attn_norm = nn.LayerNorm(lstm_out_dim)

        # ── Output: dense regression head ────────────────────────
        self.dropout_out = nn.Dropout(dropout)
        self.fc = nn.Linear(lstm_out_dim, 1)

    def forward(
        self,
        x: 'torch.Tensor',
        mc_dropout: bool = False,
    ) -> 'torch.Tensor':
        """
        Forward pass.

        Parameters
        ----------
        x          : (batch, window, n_features)
        mc_dropout : if True, keep dropout active (Monte Carlo inference)

        Returns
        -------
        out : (batch, 1)  predicted deflection in normalised units
        """
        if mc_dropout:
            self.train()   # keep dropout layers active

        # CNN expects (batch, channels, length)
        x = x.permute(0, 2, 1)          # → (B, F, T)
        x = self.cnn(x)                  # → (B, cnn_filters[-1], T')
        x = x.permute(0, 2, 1)          # → (B, T', cnn_filters[-1])

        # LSTM
        x, _ = self.lstm(x)              # → (B, T', lstm_units*2)

        # Multi-head self-attention
        attn_out, _ = self.attention(x, x, x)
        x = self.attn_norm(x + attn_out)  # residual + layer norm

        # Global average pooling over time
        x = x.mean(dim=1)               # → (B, lstm_units*2)

        x = self.dropout_out(x)
        out = self.fc(x)                 # → (B, 1)
        return out


def mc_predict(
    model: 'CNNLSTMAttention',
    X: 'torch.Tensor',
    n_passes: int = 50,
) -> tuple['np.ndarray', 'np.ndarray', 'np.ndarray']:
    """
    Monte Carlo dropout inference for prediction intervals.

    Parameters
    ----------
    model    : trained CNNLSTMAttention
    X        : (n_samples, window, n_features) tensor
    n_passes : number of stochastic forward passes

    Returns
    -------
    y_mean  : (n_samples,)  posterior mean prediction
    y_lower : (n_samples,)  5th percentile  (90% PI lower)
    y_upper : (n_samples,)  95th percentile (90% PI upper)
    """
    if not TORCH_AVAILABLE:
        raise ImportError("PyTorch required for mc_predict.")
    preds = []
    with torch.no_grad():
        for _ in range(n_passes):
            out = model(X, mc_dropout=True).squeeze(-1).cpu().numpy()
            preds.append(out)
    preds = np.stack(preds, axis=0)   # (n_passes, n_samples)
    y_mean  = preds.mean(axis=0)
    y_lower = np.percentile(preds,  5, axis=0)
    y_upper = np.percentile(preds, 95, axis=0)
    return y_mean, y_lower, y_upper


def count_parameters(model) -> int:
    """Return total trainable parameter count."""
    if not TORCH_AVAILABLE:
        return 0
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == '__main__':
    if not TORCH_AVAILABLE:
        print("Install PyTorch to run this example: pip install torch")
    else:
        import torch
        model = CNNLSTMAttention()
        n_params = count_parameters(model)
        print(f"CNNLSTMAttention  — trainable parameters: {n_params:,}")
        # Dummy forward pass
        batch = torch.randn(4, HPARAMS['window'], HPARAMS['n_features'])
        out   = model(batch)
        print(f"Input shape : {batch.shape}")
        print(f"Output shape: {out.shape}")
        # MC dropout
        y_m, y_lo, y_hi = mc_predict(model, batch, n_passes=10)
        print(f"MC mean shape: {y_m.shape}  PI width (mean): {(y_hi-y_lo).mean():.4f}")
