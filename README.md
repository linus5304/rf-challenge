# RF Challenge - Single-Channel Signal Separation

## Goal
Build an ML model to separate RF signals from interference for the Phantom Program Cohort 16 application.

## Challenge
Given a mixed RF signal containing both a signal of interest (SOI) and interference, reconstruct the original SOI as accurately as possible.

## Alignment with FADE Research Track
This project demonstrates skills in:
- Edge-deployable signal processing
- ML for RF/communications systems
- Real-time signal separation techniques

## Timeline (7-10 days)

| Day | Task | Status |
|-----|------|--------|
| 1 | Setup environment, download data | In Progress |
| 2 | Run Demo.ipynb, understand data format | |
| 3-4 | Run Reference_Methods.ipynb, understand baselines | |
| 5-6 | Implement/modify model, train | |
| 7 | Submit to leaderboard | |
| 8+ | Document for application | |

## Quick Start

### 1. Install Dependencies
```bash
pip install git+https://github.com/gnuradio/SigMF.git
pip install scikit-commpy==0.6.0
pip install numpy matplotlib tqdm
```

### 2. Download Dataset (~4GB)
```bash
wget -O rfc_dataset.zip "https://www.dropbox.com/s/clh4xq7u3my3nx6/rfc_dataset.zip?dl=0"
unzip rfc_dataset.zip
```

### 3. Run Notebooks
Start with `notebook/QuickStart.ipynb` to verify setup.

## Key Files
- `notebook/QuickStart.ipynb` - Setup verification
- `notebook/Demo.ipynb` - Data loading examples
- `notebook/Reference_Methods.ipynb` - Baseline models

## Resources
- [RF Challenge GitHub](https://github.com/RFChallenge)
- [Challenge Leaderboard](https://rfchallenge.mit.edu)

## Notes
- Dataset is ~4GB, ensure sufficient disk space
- GPU recommended for training but not required for initial exploration
