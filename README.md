# LABEEB | لبيب

### Adaptive Tiny Deep Learning for Smart Water Desalination

**Intelligence That Adapts. Efficiency That Matters.**

CS4085 Deep Learning · Effat University · Fall 2026 · Supervisor: Dr. Naila Marir
Team: Dana Al Mounayer, Jwdee Alamam

**Paper (IEEE format):** [docs/paper/main.pdf](docs/paper/main.pdf) · **Poster:** [docs/final/Final_Poster.pdf](docs/final/Final_Poster.pdf) ·
**Video demo (1.5 min):** [Google Drive](https://drive.google.com/file/d/14Kmmq1lRtkXpZm8enIC4NkdDJgfezRdd/view) (also in [video/LABEEB_Demo.mp4](video/LABEEB_Demo.mp4))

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
├── scripts/
│   ├── dataset.py, models.py, train.py       shared: data windows, M0/M1/M2, training (early stopping, MC Dropout)
│   ├── cv_folds.py                           5 folds grouped by file (the two ocean-wave files in different folds)
│   ├── cv_train.py                           trains M0, M1, M2, ridge and LightGBM on every fold and seed
│   ├── latency_all.py                        latency of every method (mean, median, p95) on one CPU core
│   ├── cv_analyze.py                         all paper tables: per file, per data type, routing tests, paired tests
│   ├── plot_paper_figures.py                 paper figures
│   └── (course scripts) explore_data, make_splits, baselines, model_cost, draw_m0, profile_models,
│                       plot_m0/m1/m2, evaluate, evaluate_test, plot_report_figures
├── splits/
│   ├── cv_folds.json                         the 5 cross-validation folds
│   └── splits.json, split_files.csv, split_summary.csv   the single course split (train/val/test)
├── results/
│   ├── cv_summary/                           MAIN RESULTS: cross-validation tables, routing tests, latency
│   └── data_check/, model_cost/, m0/, m1/, m2/, m2_no_kd/, final/, rerun/, test/   course results (single split)
├── notebooks/
│   ├── 08_imacs_cross_validation.ipynb       MAIN: runs the whole cross-validation on Colab (T4 GPU)
│   ├── 01-06                                 course notebooks (data check, M0, profiling, M1, M2, evaluation)
│   ├── 07_test_and_error_analysis.ipynb      course test set: re-trains M0/M1/M2, then tests once
│   └── runs/                                 notebooks 04-06 as run on Colab (with outputs)
├── video/LABEEB_Demo.mp4                     video demo (1.5 min)
└── docs/
    ├── paper/                                IEEE paper: main.pdf + LaTeX source
    ├── final/                                Final_Poster.pdf + poster_source/ (HTML)
    └── course_record/                        CS4085 submissions: Item 1, Item 2, Item 3, course final report, planning
```

## How to run

**Main results (cross-validation, about 2-3 h on a T4 GPU):** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JudyAlimam/LABEEB/blob/main/notebooks/08_imacs_cross_validation.ipynb)

**Course notebooks (single split):**
- Data check and split: [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JudyAlimam/LABEEB/blob/main/notebooks/01_data_check_and_split.ipynb)
- Train M0 (choose a T4 GPU runtime): [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JudyAlimam/LABEEB/blob/main/notebooks/02_train_m0.ipynb)
- Item 3, Step 1, train M1 (T4 GPU): [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JudyAlimam/LABEEB/blob/main/notebooks/04_train_m1.ipynb) → downloads `m1_results.zip` (keep it: it has M1's weights)
- Item 3, Step 2, train M2 (T4 GPU, upload `m1_results.zip`): [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JudyAlimam/LABEEB/blob/main/notebooks/05_train_m2.ipynb) → downloads `m2_results.zip`
- Profile M0, M1, M2 (CPU is enough): [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JudyAlimam/LABEEB/blob/main/notebooks/03_profile_models.ipynb)
- Item 3, Step 3, evaluate everything (upload both zips): [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JudyAlimam/LABEEB/blob/main/notebooks/06_evaluate.ipynb) → downloads `final_results.zip`
- Course test set and error analysis (re-trains M0, M1, M2 itself, no uploads needed): [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JudyAlimam/LABEEB/blob/main/notebooks/07_test_and_error_analysis.ipynb)

Model weights are not stored in the repository (course rule); they are inside the zips that the notebooks download.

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
for s in 42 43 44; do python scripts/train.py --model m2 --seed $s --data data/raw --save-weights; done
for s in 42 43 44; do python scripts/train.py --model m2 --alpha 0 --seed $s --data data/raw --save-weights; done
(cd scripts && python plot_m2.py --results ../results)
python scripts/evaluate.py     --data data/raw --results results
python scripts/evaluate_test.py --data data/raw --results results   # final only: test set, used once
python scripts/plot_report_figures.py --results results
# main results (cross-validation)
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

## Course record (single split, CS4085 Items 2-3)

The results below come from the earlier single train/validation/test split used in the course.
They are kept as a record; the main results above replace them.

### Validation set (Item 3, 3 seeds)

All costs measured on one CPU (Intel Xeon @ 2.00 GHz, Colab) in one session. These Item 3 results use the validation set only; the test-set results are in the next section.

| Model | RMSE (L/min) | MAE (L/min) | Params | Size (MB) | MACs (M) | Latency ms, median (IQR) | Peak mem (MB) | Largest errors caught |
|---|---|---|---|---|---|---|---|---|
| M0 baseline | **0.199 ± 0.001** | **0.110 ± 0.003** | 91,425 | 0.353 | 3.7 | **0.99** (0.08) | 0.38 | n/a |
| M1 MC Dropout (T=10) | 0.221 ± 0.002 | 0.137 ± 0.004 | 91,425 | 0.353 | 37.0 | 3.23 (0.36) | 0.98 | 46% ± 9 |
| M2 distilled (T=10) | 0.244 ± 0.005 | 0.153 ± 0.004 | **5,793** | **0.025** | **2.2** | 1.05 (0.09) | **0.20** | 46% ± 1 |
| LABEEB (tau = 80th pct) | 0.231 ± 0.003 | 0.144 ± 0.004 | both | 0.378 | 9.6 | 1.70 mean, 1.10 median (0.22) | 1.0 | sends 20% to M1 |

- **LABEEB vs always M1:** RMSE +4.4% (target ≤ 5%), 20% of inputs sent to M1 (target ≤ 20%), 47% less time and 74% fewer MACs (target ≥ 30%).
- **Uncertainty matters:** sending the same share to M1 at random is worse at all three levels (0.240 vs 0.231 at 20%), for every seed.
- **Ablations:** M1's extra error comes from MC averaging, not from training with dropout (dropout off: 0.202). Distillation did not improve M2 (0.244 with teacher vs 0.240 without).
- **H1:** uncertainty part met (46% ≥ 40%); accuracy part just missed (+10.9% vs ≤ 10%). **H2:** size met (15.8×); M2 accuracy missed (+10.3% vs M1, +22% vs M0); LABEEB targets met.
- M0 is still the most accurate and fastest; LABEEB pays about 0.7 ms extra to know when a prediction may be wrong.

### Test set (used once, 3 seeds)

The test set is 88% unseen ocean-wave (WEC-Sim) data. tau is kept from validation.

| Model | Test RMSE | Sine | WEC-Sim | < 1 L/min | ≥ 4 L/min | Sent to M1 | Largest errors caught |
|---|---|---|---|---|---|---|---|
| M0 | **0.196 ± 0.016** | **0.180** | **0.198** | **0.147** | **0.368** | – | – |
| M1 | 0.201 ± 0.018 | 0.200 | 0.201 | 0.220 | 0.380 | 100% | 13% |
| M2 | 0.205 ± 0.013 | 0.218 | 0.204 | 0.255 | 0.389 | 0% | 15% |
| LABEEB | 0.204 ± 0.013 | 0.207 | 0.204 | 0.228 | 0.389 | 2.2% | – |

- All models are close on the test set; the differences are within the seed spread.
- The uncertainty helps at low flow (LABEEB sends 64% of these to M1: 0.255 → 0.228; low-flow numbers updated after including zero-flow windows) but misses the largest errors on ocean-wave data (13–15% caught, below random 20%), so the validation threshold sends only 2.2% of test inputs to M1.

Course documents: [course final report](docs/course_record/final_report/Final_Report_course.pdf), [Item 3 report](docs/course_record/item3/LABEEB_Item3_Report.pdf).
