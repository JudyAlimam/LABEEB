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
LABEEB/
├── README.md                                 project overview and how to run
├── requirements.txt                          Python packages needed
├── .gitignore                                keeps data and model weights out of the repo
├── data/
│   └── README.md                             how to download the dataset (data is NOT in the repo)
├── scripts/
│   ├── explore_data.py                       M1 Step 3: dataset statistics, leakage checks, figures
│   ├── make_splits.py                        M1 Step 4: train/val/test split by whole file (seed 42)
│   ├── model_cost.py                         M2 Steps 1+3: parameters and MACs of M0, M1, M2 (by formula)
│   ├── draw_m0.py                            M2 Step 1: draws the M0 architecture diagram
│   ├── dataset.py                            shared: loads splits, scales with train stats, 10 s windows
│   ├── models.py                             shared: LSTM model, M0/M1/M2 settings, batched MC Dropout
│   ├── baselines.py                          M2 Step 2: mean predictor and linear regression
│   ├── train.py                              training for M0 and M1: overfit-one-batch test, early stopping, metrics,
│   │                                         M1 uncertainty quality (H1) and MC-runs ablation (E1b)
│   ├── profile_models.py                     MACs with ptflops + CPU latency of M0, M1, M2 (same machine)
│   ├── plot_m0.py                            M2 Step 2: mean +/- std over seeds, loss curves
│   └── plot_m1.py                            Item 3 Step 1: M1 summary, M0 vs M1 table, ablation figure
├── splits/
│   ├── splits.json                           exact file list for train, validation and test
│   ├── split_files.csv                       each file, its split, rows and pressure range
│   └── split_summary.csv                     files and rows per split
├── results/
│   ├── data_check/
│   │   ├── table1_dataset_stats.csv          Table 1: dataset statistics per experiment type
│   │   ├── quality_checks.csv                missing values, duplicates, leakage checks
│   │   ├── target_balance.csv                spread of permeate flow values
│   │   ├── fig_target_distribution.png       Figure 1: permeate flow per experiment type
│   │   └── fig_example_signals.png           Figure 2: example pressure and permeate flow signals
│   ├── model_cost/
│   │   ├── model_costs.json                  M0, M1, M2 parameters and MACs per block (formula)
│   │   ├── profile.json                      M0, M1, M2 MACs (ptflops) and CPU latency
│   │   └── fig_m0_architecture.png           M0 architecture diagram
│   └── m0/
│       ├── baselines_val.json                validation results of the simple reference models
│       ├── summary.json                      M0 mean +/- std over 3 seeds (validation), cost, setup
│       ├── fig_m0_loss_curves.png            training and validation loss per seed
│       ├── fig_m0_overfit_one_batch.png      overfit-one-batch test curve
│       └── seed42/ seed43/ seed44/           metrics.json, history.json, overfit_curve.json per run
├── notebooks/
│   ├── 01_data_check_and_split.ipynb         Colab: runs the data check and split
│   ├── 02_train_m0.ipynb                     Colab: trains M0 with 3 seeds and makes the curves
│   ├── 03_profile_models.ipynb               Colab: profiles M0, M1, M2 (MACs and CPU latency)
│   └── 04_train_m1.ipynb                     Colab: Item 3 Step 1, trains M1 with 3 seeds and compares with M0
└── docs/
    ├── LABEEB__Item1_Proposal.pdf            Item 1: project proposal
    ├── LABEEB_Item2_Milestone1.pdf           Item 2, Milestone 1: literature, gap, data check, split
    ├── LABEEB_Item2_Milestone1_Report.pdf    Item 2, Milestone 1: Introduction, Related Work, Dataset (ACL format)
    ├── LABEEB_Item2_Milestone2_Report.pdf    Item 2, Milestone 2: report with Methodology and M0 results
    ├── M1_M2_design.md                       Milestone 2 Step 3: what M1 and M2 change and why
    └── experiment_plan.md                    Milestone 2 Step 4: experiments E1-E6, fairness rules, metrics
```

## How to run

**Colab (easiest):**
- Data check and split: [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JudyAlimam/LABEEB/blob/main/notebooks/01_data_check_and_split.ipynb)
- Train M0 (choose a T4 GPU runtime): [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JudyAlimam/LABEEB/blob/main/notebooks/02_train_m0.ipynb)
- Train M1 (Item 3, choose a T4 GPU runtime): [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JudyAlimam/LABEEB/blob/main/notebooks/04_train_m1.ipynb)

**Locally:**
```bash
pip install -r requirements.txt
# download and unzip the data into data/raw/ (see data/README.md)
python scripts/explore_data.py --data data/raw --out results/data_check
python scripts/make_splits.py  --data data/raw --out splits --seed 42
python scripts/baselines.py    --data data/raw
for s in 42 43 44; do python scripts/train.py --model m0 --seed $s --data data/raw; done
python scripts/plot_m0.py      --results results
for s in 42 43 44; do python scripts/train.py --model m1 --seed $s --data data/raw --save-weights; done
python scripts/plot_m1.py      --results results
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
- [x] Milestone 2: M0 baseline, architecture, experiment plan
  - [x] M0 architecture diagram, parameters and MACs
  - [x] M1 and M2 designed (docs/M1_M2_design.md)
  - [x] Experiment plan (docs/experiment_plan.md)
  - [x] M0 trained (3 seeds): validation RMSE 0.199 ± 0.001 L/min vs 0.396 for linear regression
  - [x] Methodology section written
- [ ] Item 3: preliminary results
  - [ ] Step 1: M1 (MC Dropout) trained with 3 seeds and compared with M0 (code ready: notebooks/04_train_m1.ipynb)
  - [ ] Step 2: M2 (distillation from M1)
  - [ ] Steps 3-6: evaluation, ablation, results table and figures, Results section
