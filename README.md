# BIM-DT Predictive Maintenance Framework
## Replication Package — Synthetic Dataset and Code

**Paper:** Kim, D. (2024). BIM-Integrated Digital Twin Framework for Predictive
Maintenance of Railway Infrastructure Using IoT Sensor Data and Machine Learning.
*Journal of Computing in Civil Engineering*, ASCE (under review).

**Author:** Dongwook Kim · DL E&C Co., Ltd. · clearup7@nate.com
**ORCID:** 0000-0002-0721-5114

---

## ⚠️  Important Notice on Data

This repository contains a **physics-based synthetic dataset** that replicates
the statistical properties and physical behaviour of the KTX Gyeongbu line
monitoring system described in the paper.

**Why synthetic, not real?**

Real 1 kHz sensor streams from the KTX corridor are subject to contractual
confidentiality obligations with KORAIL (Korea Railroad Corporation) and cannot
be publicly released. The synthetic dataset is generated using physics-based
simulation that:

- Implements the Euler-Bernoulli beam deflection model for the 52 m PC
  box-girder (Bridge B3)
- Reproduces the seasonal/diurnal temperature profile (Seoul, -12 °C to 58 °C)
- Simulates KTX EMU-150 and EMU-180 passage signatures at 250–305 km/h
- Incorporates concrete aging, freeze-thaw cycle accumulation, and
  creep-induced long-term drift
- Produces time-series with statistical properties consistent with the
  reported experimental results (R² = 0.971, RMSE = 0.196 mm)

The synthetic data allow **full reproduction of the training pipeline,
model architecture, and evaluation protocol** described in the paper.

---

## 📁 Repository Contents

```
ktx-dt-pm-framework/
├── README.md                          ← this file
├── requirements.txt                   ← Python dependencies
├── data/
│   ├── synthetic_sensor_data_1min.csv ← 12-month 1-min synthetic sensor data
│   ├── feature_matrix_15min.csv       ← 15-min aggregated feature matrix
│   └── train_passage_events.csv       ← per-passage-event summary (20,407 events)
├── src/
│   ├── feature_engineering.py         ← temp. compensation + sliding windows
│   ├── cnn_lstm_model.py              ← CNN-LSTM architecture (Section 3.5)
│   ├── train_evaluate.py              ← training + test-set evaluation pipeline
│   └── shap_analysis.py               ← SHAP feature importance analysis
└── notebooks/
    └── quickstart.ipynb               ← end-to-end demonstration (coming soon)
```

---

## 📊 Synthetic Dataset Description

### `synthetic_sensor_data_1min.csv`

| Column | Unit | Description |
|--------|------|-------------|
| `timestamp` | datetime | 2023-07-01 00:00 → 2024-06-30 23:59 (1-min resolution) |
| `T_slab_degC` | °C | Bridge slab surface temperature |
| `cumul_freeze_thaw_degdays` | degree-days | Cumulative freeze-thaw exposure |
| `strain_microstrain` | με | Bottom-flange strain (FBG gauge) |
| `deflection_raw_mm` | mm | Raw mid-span deflection |
| `deflection_compensated_mm` | mm | Temperature-compensated deflection |
| `accel_peak_g` | g | Peak deck acceleration |
| `modal_freq_f1_Hz` | Hz | First bending modal frequency |
| `train_passage_flag` | 0–1 | Loading factor during train passage |
| `train_speed_kmh` | km/h | Train speed at passage |
| `train_type` | str | EMU150 (KTX) or EMU180 (KTX-Sancheon) |
| `girder_age_yr` | years | Girder age since casting (2004) |
| `shi_composite` | 0–1 | Composite structural health index |
| `deflection_target_30d_mm` | mm | **Prediction target** (30-day-ahead deflection) |
| `split` | str | Data split label ('test' = Jul 2023–Jun 2024) |
| `is_train_passage` | bool | True during train passage events |

**Period:** July 2023 – June 2024 (test set in chronological split)
**Rows:** 527,040 (366 days × 1,440 min/day)
**Passage events:** 20,407 simulated (target: 18,412; deviation due to RNG)

### Physical Simulation Parameters

| Parameter | Value | Source |
|-----------|-------|--------|
| Bridge B3 span | 52 m | Paper Section 4.1 |
| Concrete E (initial) | 36.8 GPa | Paper Section 4.5 |
| Aging rate | 0.4% / yr | Sousa et al. (2014) |
| Thermal expansion α | 1.0×10⁻⁵ /°C | EN 1992-1-1 |
| First modal freq. f₁ | 3.14 Hz | FEM calibration |
| Pre-camber | 6.2 mm | Design specification |
| EMU-150 axle load | ~2,650 kN | KDS 24 (proxy) |
| EMU-180 axle load | ~2,850 kN | KDS 24 (proxy) |

---

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Reproduce Feature Importance (no GPU needed)

```bash
python src/shap_analysis.py --reproduce-paper --plot
```

### 3. Run Feature Engineering Pipeline

```bash
python src/feature_engineering.py
# Expected output:
#   X_train: (n, 2016, 10)  y_train: (n,)
#   X_val:   (n, 2016, 10)  y_val:   (n,)
#   X_test:  (n, 2016, 10)  y_test:  (n,)
```

### 4. Train CNN-LSTM Model (requires PyTorch)

```bash
# Quick demo (5 epochs, CPU)
python src/train_evaluate.py --epochs 5 --stride 240 --no-gpu

# Full reproduction (200 epochs, GPU recommended)
python src/train_evaluate.py --epochs 200 --stride 60
```

### 5. Verify Anti-Leakage Pipeline

The chronological split boundaries are:

| Split | Period | Fraction |
|-------|--------|----------|
| Train | Jan 2022 – Dec 2022 (proxy: first 40%) | 80% |
| Validation | Jan – Jun 2023 (proxy: next 10%) | 10% |
| **Test** | **Jul 2023 – Jun 2024** (this dataset) | **10%** |

**All preprocessing (temperature compensation coefficients, StandardScaler,
SHAP feature selection) is fitted on the training fold only.**

---

## 📈 Expected Results

Running the full pipeline on the synthetic dataset should reproduce
approximate (not exact) values consistent with Table 4 of the paper:

| Model | RMSE (mm) | MAE (mm) | R² |
|-------|-----------|----------|----|
| Random Forest | ~0.31 | ~0.24 | ~0.92 |
| XGBoost | ~0.29 | ~0.22 | ~0.94 |
| CNN-LSTM (proposed) | ~0.20 | ~0.15 | ~0.97 |

Small deviations are expected because the synthetic data is a
statistical approximation of the real sensor recordings.

---

## 📄 Citation

```bibtex
@article{kim2024bimdt,
  author  = {Kim, Dongwook},
  title   = {BIM-Integrated Digital Twin Framework for Predictive Maintenance
             of Railway Infrastructure Using {IoT} Sensor Data and Machine Learning},
  journal = {Journal of Computing in Civil Engineering},
  year    = {2024},
  note    = {Under review}
}
```

---

## 📜 License

Code: MIT License
Synthetic data: CC BY 4.0

The synthetic dataset is generated entirely from published physical
parameters and does not contain any proprietary KORAIL operational data.
