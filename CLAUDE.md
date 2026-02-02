# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Single-Channel RF Signal Separation challenge for Phantom Program Cohort 16. The goal is to build ML models that separate a Signal of Interest (SOI) from interference in mixed RF signals.

**Two tasks:**
1. **Separation (sep):** Output the separated SOI waveform (metric: MSE)
2. **Demodulation (demod):** Output transmitted bits directly (metric: BER)

## Commands

```bash
# Use Python 3.10 - Python 3.14 has compatibility issues
python3.10 -m pip install sigmf scikit-commpy==0.6.0 numpy matplotlib tqdm tensorflow

# Download dataset (~4GB) - required before running any code
wget -O rfc_dataset.zip "https://www.dropbox.com/s/clh4xq7u3my3nx6/rfc_dataset.zip?dl=1"
unzip rfc_dataset.zip -d dataset/

# Run notebooks
jupyter notebook notebook/QuickStart.ipynb

# Run example scripts (must be run from project root)
python3.10 example/sep_lmmse/lmmse_emisignal1_sep.py
python3.10 example/demod_bitregression/train_regression.py
```

## Architecture

### Core Library: `rfcutils/`
All functions are exported via `rfcutils/__init__.py` using `from .module import *`.

- **dataset_helper_fn.py**: Data loading functions
  - `load_dataset_sample(idx, dataset_type, sig_type)` - Load single sample
  - `load_dataset_sample_components(idx, dataset_type, sig_type)` - Load SOI and interference separately
  - `demod_check_ber(bit_est, idx, dataset_type, sig_type)` - Evaluate BER against ground truth

- **mixture_helper_fn.py**: Training data generation
  - `create_sep_mixture(sig_type, target_sinr_db)` - Generate separation training samples
  - `create_demod_mixture(sig_type, target_sinr_db)` - Generate demod training samples with bits
  - Window length is fixed at 40960 samples

- **qpsk_helper_fn.py**: QPSK modulation/demodulation
  - `generate_qpsk_signal(n_sym)` - Generate random QPSK signal with bits
  - `matched_filter_demod(signal)` - Baseline demodulation

- **eval_utils_fn.py**: Evaluation metrics
  - `eval_ber(bit_est, bit_true)` - Bit Error Rate
  - `eval_logloss(bit_prob, bit_true)` - Log loss for soft decisions

### Example Methods: `example/`
- **sep_lmmse/**: LMMSE separation baseline - uses pre-computed covariance matrices in `stats/`
- **demod_lmmse/**: LMMSE + demodulation pipeline
- **demod_matched_filtering/**: Direct matched filter demodulation
- **demod_bitregression/**: Neural network bit prediction (TensorFlow)

### Dataset Structure
```
dataset/
├── train_frame/{signal_type}/     # Individual signal frames for training
├── sep_val/{signal_type}/         # Separation validation mixtures
├── demod_val/{signal_type}/       # Demodulation validation mixtures
└── */Components/{sig_type}/       # Ground truth SOI and interference
```

Signal types: `EMISignal1`, `CommSignal2`, `CommSignal3`, `QPSK`

## Key Technical Details

- All signals are complex-valued (`np.complex64`)
- SINR range: +3dB to -12dB (negative = interference stronger than SOI)
- Separation SOI is always CommSignal2; Demod SOI is always QPSK
- Oversample factor for QPSK: 16 (40960 samples = 2560 symbols = 5120 bits)
- Data format: SigMF (Signal Metadata Format)

## Evaluation

```python
# Separation MSE
mse = np.mean(np.abs(estimated_soi - true_soi)**2)

# Demodulation BER
ber = np.sum(np.abs(bit_est - bit_true)) / len(bit_true)
```

## Resources
- [RF Challenge GitHub](https://github.com/RFChallenge)
- [Challenge Leaderboard](https://rfchallenge.mit.edu)
