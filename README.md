# LABEEB | لبيب

### Adaptive Tiny Deep Learning for Smart Water Desalination

**Intelligence That Adapts. Efficiency That Matters.**

CS4085 Deep Learning · Effat University · Fall 2026 · Instructor: Dr. Naila Marir
Team: Dana Al Mounayer, Jwdee Alamam

## Overview

LABEEB predicts **permeate flow** (fresh-water output, L/min) of a reverse-osmosis desalination system.
A small distilled LSTM (TinyDL) makes routine predictions, and a larger LSTM is called only when the
small model is uncertain (MC Dropout). A rule-based scheduler (simulated) chooses where to run each model.

| Model | Description |
|---|---|
| M0 | LSTM baseline, single prediction |
| M1 | Same LSTM + MC Dropout (prediction + uncertainty) |
| M2 | Small student LSTM distilled from M1, keeps MC Dropout |
| LABEEB | Run M2; if uncertainty > threshold, call M1 |

## Repository structure

```
data/README.md                 how to download the dataset (data is NOT in the repo)
scripts/explore_data.py        Step 3: dataset statistics, leakage checks, figures
scripts/make_splits.py         Step 4: train/val/test split by whole file (seed 42)
splits/splits.json             exact file lists for each split
results/data_check/            tables (CSV) and figures from the data check
notebooks/                     Colab notebooks
docs/                          milestone reports (PDF)
```

## How to run

**Colab (easiest):** open `notebooks/01_data_check_and_split.ipynb`
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JudyAlimam/LABEEB/blob/main/notebooks/01_data_check_and_split.ipynb)

**Locally:**
```bash
pip install -r requirements.txt
# download and unzip the data into data/raw/ (see data/README.md)
python scripts/explore_data.py --data data/raw --out results/data_check
python scripts/make_splits.py  --data data/raw --out splits --seed 42
```

## Dataset

NREL, *Experimental Wave Desalination Data with Variable Feed and Pressure Input* (2025), CC BY 4.0.
30 CSV files, 240,041 readings (one every 0.25 s). Removed inputs: Water Flux and Reject Flowrate
(they leak the target), Backpressure Valve (constant), index/time and experiment-label columns.

| Split | Files | Rows |
|---|---|---|
| Train | 18 (1 steady-state, 4 ramp, 13 sine) | 194,393 |
| Validation | 5 sine | 4,250 |
| Test | 7 (5 sine, 2 WEC-Sim) | 41,398 |

## Evaluation

- Accuracy: RMSE, MAE (mean ± std over 3 seeds)
- Cost: parameters, model size (MB), CPU latency (ms), estimated energy
- LABEEB vs always using M1: how often M1 is called, accuracy, latency

## Project status

- [x] Proposal (Item 1)
- [x] Milestone 1: literature, research gap, data check, data split
- [ ] Milestone 2: M0 baseline, architecture, experiment plan
