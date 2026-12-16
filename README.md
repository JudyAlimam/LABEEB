# LABEEB | لبيب

### Adaptive Tiny Deep Learning for Smart Water Desalination

**Intelligence That Adapts. Efficiency That Matters.**

Effat College of Engineering, Effat University · Supervisor: Dr. Naila Marir
Team: Dana Al Mounayer, Jwdee Alamam

**Paper (IEEE format):** [docs/paper/main.pdf](docs/paper/main.pdf) · **Poster:** [docs/final/Final_Poster.pdf](docs/final/Final_Poster.pdf) · **AI Day poster:** [docs/final/AI_Day_Poster.pdf](docs/final/AI_Day_Poster.pdf) ·
**Video demo (1.5 min):** [watch on Google Drive](https://drive.google.com/file/d/1kyU2Q0AlvGZ_MA1FH_ZmztErjzXZWGg5/view) · [video/LABEEB_Demo.mp4](video/LABEEB_Demo.mp4)

## Overview

Off-grid desalination plants run on intermittent renewable energy, so their AI must be accurate yet frugal.
LABEEB is an AI system that acts as a **virtual flow sensor**: it estimates the current fresh-water (permeate) flow
of a reverse-osmosis unit from 7 other sensors, as a backup and check for the real flow meter. A tiny distilled LSTM (M2)
answers every request and estimates its own uncertainty with MC Dropout; only when it is unsure is the larger model (M1) called.
A resource- and energy-aware scheduler is part of the long-term design but has not been evaluated yet.

| Model | Description |
|---|---|
| M0 | Baseline LSTM, deterministic (91k parameters) |
| M1 | Same LSTM + MC Dropout, 10 passes (estimate + uncertainty) |
| M2 | Tiny LSTM (5.8k parameters) distilled from M1, keeps MC Dropout |
| LABEEB | Run M2; if its uncertainty > threshold, call M1 |

## Main results (grouped 5-fold cross-validation, all 30 files, 3 seeds = 15 runs)

| Model (test folds) | RMSE (L/min) | Mean latency, 1 CPU core |
|---|---|---|
| M0 (baseline) | **0.142 ± 0.016** | **0.94 ms** |
| M1 (always the large model) | 0.163 ± 0.020 | 3.58 ms |
| M2 (tiny model alone) | 0.168 ± 0.024 | 1.50 ms |
| **LABEEB** (M2 → M1, ~20% escalated) | 0.164 ± 0.021 | 1.60 ms |
| M2, dropout off | 0.155 ± 0.021 | 0.63 ms |
| Ridge / LightGBM (10 s window) | 0.163 / 0.167 | 0.02 / 0.08 ms |

- **LABEEB vs always M1:** same accuracy (0.164 vs 0.163) with **55% lower latency** (1.60 vs 3.58 ms).
- **Uncertainty vs random routing:** at the same escalation rate, LABEEB's uncertainty routing beats random routing on 21–27 of 30 files (paired Wilcoxon p < 0.001); the gain is small, and a simple low-feed-pressure rule does about as well.
- **Where it works / fails:** the uncertainty catches 52% of the largest errors on familiar sine data but only 24% on unseen ocean-wave data (random = 20%); a threshold set on validation sent 3–45% of test windows to M1.
- **Honest check:** the plain baseline M0 is still more accurate and faster than LABEEB.
- Hypotheses: H1 partly supported (uncertainty works on sine data, not on ocean waves; M1 is 14.5% less accurate than M0); H2 mostly supported (15.8× fewer parameters, LABEEB within 1% of M1, 55% less time; escalation 21% on average instead of ≤ 20%).

All numbers: [`results/cv_summary/`](results/cv_summary). Paper: [`docs/paper/main.pdf`](docs/paper/main.pdf).

## Repository structure

```
LABEEB/
├── README.md, requirements.txt, .gitignore   (data and model weights are NOT stored in the repo)
├── data/README.md                            how to download the NREL dataset
├── notebooks/
│   └── LABEEB_cross_validation.ipynb         runs everything on Colab (T4 GPU, about 2-3 h)
├── scripts/
│   ├── dataset.py, models.py, train.py       data windows, M0/M1/M2, training (early stopping, MC Dropout, distillation)
│   ├── cv_folds.py                           5 folds grouped by file (the two ocean-wave files in different folds)
│   ├── cv_train.py                           trains M0, M1, M2, ridge and LightGBM on every fold and seed
│   ├── latency_all.py                        latency of every method (mean, median, p95) on one CPU core
│   ├── cv_analyze.py                         all result tables: per file, per data type, routing tests, paired tests
│   └── plot_paper_figures.py                 paper figures
├── splits/cv_folds.json                      the 5 cross-validation folds
├── results/cv_summary/                       all results: tables, routing tests, latency
├── video/LABEEB_Demo.mp4                     video demo (1.5 min)
└── docs/
    ├── paper/                                IEEE paper: main.pdf + LaTeX source
    └── final/                                Final_Poster.pdf, AI_Day_Poster.pdf
```

## How to run

**Colab (easiest):** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JudyAlimam/LABEEB/blob/main/notebooks/LABEEB_cross_validation.ipynb)
(choose a T4 GPU runtime, then Run all; finished runs are skipped if the session restarts)

**Locally:**
```bash
pip install -r requirements.txt
# download and unzip the data into data/raw/ (see data/README.md)
python scripts/cv_folds.py --data data/raw --out splits/cv_folds.json
python scripts/cv_train.py --data data/raw --folds 0 1 2 3 4 --seeds 42 43 44 --save-weights
python scripts/latency_all.py --data data/raw --results results/cv --out results/cv_summary
python scripts/cv_analyze.py --results results/cv --out results/cv_summary
python scripts/plot_paper_figures.py --summary results/cv_summary --out docs/paper/figures
```

## Dataset

NREL, *Experimental Wave Desalination Data with Variable Feed and Pressure Input* (2025), CC BY 4.0.
30 CSV files, 240,041 readings (one every 0.25 s): steady state (1), ramp (4), sine (23), WEC-Sim ocean waves (2).
Removed inputs: Water Flux and Reject Flowrate (they leak the target), Backpressure Valve (constant), index/time and label columns.
Each input is a 10 s window (40 readings × 7 sensors) inside one file.

**Main evaluation:** grouped 5-fold cross-validation by file. Every file is tested exactly once; the two WEC-Sim files are in
different folds; for test fold k, fold k+1 is the validation fold (early stopping and thresholds); 3 seeds per fold.

## Evaluation

- Accuracy: RMSE and MAE in L/min (regression, so no accuracy/F1); per file, per data type, per flow group, and on non-overlapping windows
- Uncertainty: Spearman correlation with the error, and the share of the 10% largest errors among the 20% most uncertain windows (random = 20%)
- Routing: uncertainty vs low feed pressure vs random at the same escalation rate (10/20/30%), 1000 random draws, paired Wilcoxon test over the 30 files
- Cost: measured latency of every method (batch 1, one CPU core, 1000 test windows; mean, median, p95)
