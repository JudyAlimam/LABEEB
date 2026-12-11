# LABEEB | لبيب

### Adaptive Tiny Deep Learning for Smart Water Desalination

**Intelligence That Adapts. Efficiency That Matters.**

CS4085 Deep Learning · Effat University · Fall 2026 · Instructor: Dr. Naila Marir
Team: Dana Al Mounayer, Jwdee Alamam

**Video demo (1.5 min):** [video/LABEEB_Demo.mp4](video/LABEEB_Demo.mp4)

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
│   ├── plot_m1.py                            Item 3 Step 1: M1 summary, M0 vs M1 table, MC-runs ablation figure
│   ├── plot_m2.py                            Item 3 Step 2: M2 summary, M0/M1/M2 table, distillation ablation figure
│   ├── evaluate.py                           Item 3 Step 3: same-CPU profiling, LABEEB routing, final table and figure
│   ├── evaluate_test.py                      Final: test set (used once) and error analysis
│   └── plot_report_figures.py                Final report: M2/LABEEB architecture figure, loss curves of all models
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
│   ├── m0/
│   │   ├── baselines_val.json                validation results of the simple reference models
│   │   ├── summary.json                      M0 mean +/- std over 3 seeds (validation), cost, setup
│   │   ├── fig_m0_loss_curves.png            training and validation loss per seed
│   │   ├── fig_m0_overfit_one_batch.png      overfit-one-batch test curve
│   │   └── seed42/ seed43/ seed44/           metrics.json, history.json, overfit_curve.json per run
│   ├── m1/                                   Item 3 Step 1: M1 (MC Dropout), 3 seeds
│   │   ├── summary.json                      accuracy, uncertainty quality (H1 check), cost
│   │   ├── compare_m0_m1.csv                 E1: M0 vs M1
│   │   ├── ablation_e1b.csv                  E1b: dropout off vs 1, 3, 5, 10, 20 MC runs
│   │   ├── fig_m1_loss_curves.png, fig_m1_ablation_mc_runs.png
│   │   └── seed42/ seed43/ seed44/           metrics.json, history.json, overfit_curve.json
│   ├── m2/                                   Item 3 Step 2: M2 (distilled from M1), 3 seeds
│   │   ├── summary.json, summary_no_kd.json  accuracy, uncertainty quality, H2 check
│   │   ├── compare_m0_m1_m2.csv              E2/E3: M0 vs M1 vs M2
│   │   ├── ablation_e4.csv                   E4: M2 with vs without the teacher
│   │   ├── fig_m2_loss_curves.png, fig_m2_ablation_kd.png
│   │   └── seed42/ seed43/ seed44/
│   ├── m2_no_kd/seed42/ seed43/ seed44/      E4: the same M2 trained without the teacher
│   ├── final/                                Item 3 Step 3: everything on ONE CPU in ONE session
│       ├── main_table.csv                    M0, M1, M2, LABEEB: RMSE, MAE, params, MB, MACs, latency (median, IQR), memory
│       ├── labeeb.csv                        E5: LABEEB at tau 70/80/90, random routing, faster M2
│       ├── profile.json, summary.json        all raw measurements and per-seed results
│   │   ├── fig_accuracy_vs_latency.png       accuracy vs latency figure
│   │   └── fig_m2_labeeb_architecture.png, fig_loss_curves_all.png   final report figures
│   ├── rerun/m0/seed42/ seed43/ seed44/      M0 re-trained (same settings) so its weights exist for the test set
│   └── test/                                 final test set (used once) and error analysis
│       ├── test_table.csv, error_analysis.csv, summary.json
│       └── fig_error_analysis.png
├── notebooks/
│   ├── 01_data_check_and_split.ipynb         Colab: runs the data check and split
│   ├── 02_train_m0.ipynb                     Colab: trains M0 with 3 seeds and makes the curves
│   ├── 03_profile_models.ipynb               Colab: profiles M0, M1, M2 (MACs and CPU latency)
│   ├── 04_train_m1.ipynb                     Colab: Item 3 Step 1, trains M1 with 3 seeds and compares with M0
│   ├── 05_train_m2.ipynb                     Colab: Item 3 Step 2, trains M2 with and without the teacher
│   ├── 06_evaluate.ipynb                     Colab: Item 3 Step 3, profiles all models and runs LABEEB
│   ├── 07_test_and_error_analysis.ipynb      Colab: final test-set evaluation (once) and error analysis
│   └── runs/                                 the notebooks as we ran them on Colab (with their outputs)
├── video/
│   ├── LABEEB_Demo.mp4                       video demo (1.5 min), end card shows our real results
│   └── tools/update_end_card.py              script that replaced the target numbers with the results
└── docs/
    ├── LABEEB__Item1_Proposal.pdf            Item 1: project proposal
    ├── LABEEB_Item2_Milestone1.pdf           Item 2, Milestone 1: literature, gap, data check, split
    ├── LABEEB_Item2_Milestone1_Report.pdf    Item 2, Milestone 1: Introduction, Related Work, Dataset (ACL format)
    ├── LABEEB_Item2_Milestone2_Report.pdf    Item 2, Milestone 2: report with Methodology and M0 results
    ├── LABEEB_Item3_Report.pdf               Item 3: report with the preliminary Results section (ACL format)
    ├── LABEEB_Final_Report.pdf               Final report (ACL format, follows the course Report Guideline)
    ├── report_latex/                         LaTeX source of both reports (for Overleaf)
    ├── M1_M2_design.md                       Milestone 2 Step 3: what M1 and M2 change and why
    └── experiment_plan.md                    Milestone 2 Step 4: experiments E1-E6, fairness rules, metrics
```

## How to run

**Colab (easiest):**
- Data check and split: [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JudyAlimam/LABEEB/blob/main/notebooks/01_data_check_and_split.ipynb)
- Train M0 (choose a T4 GPU runtime): [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JudyAlimam/LABEEB/blob/main/notebooks/02_train_m0.ipynb)
- Item 3, Step 1, train M1 (T4 GPU): [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JudyAlimam/LABEEB/blob/main/notebooks/04_train_m1.ipynb) → downloads `m1_results.zip` (keep it: it has M1's weights)
- Item 3, Step 2, train M2 (T4 GPU, upload `m1_results.zip`): [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JudyAlimam/LABEEB/blob/main/notebooks/05_train_m2.ipynb) → downloads `m2_results.zip`
- Item 3, Step 3, evaluate everything (upload both zips): [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JudyAlimam/LABEEB/blob/main/notebooks/06_evaluate.ipynb) → downloads `final_results.zip`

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

- Accuracy: RMSE, MAE in L/min (mean ± std over 3 seeds). This is regression, so RMSE/MAE replace accuracy/F1.
- Uncertainty quality: share of the 10% largest errors found in the 20% most uncertain predictions (random = 20%)
- Cost: parameters, size (MB), MACs (ptflops), CPU latency (batch 1, 1 thread, median and IQR of 300 runs), peak memory
- LABEEB: share of inputs sent to M1, accuracy, measured end-to-end latency

## Preliminary results (Item 3, validation set, 3 seeds)

All costs measured on one CPU (Intel Xeon @ 2.00 GHz, Colab) in one session. The test set has not been used yet.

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

## Final results on the test set (used once, 3 seeds)

The test set is 88% unseen ocean-wave (WEC-Sim) data. tau is kept from validation.

| Model | Test RMSE | Sine | WEC-Sim | < 1 L/min | ≥ 4 L/min | Sent to M1 | Largest errors caught |
|---|---|---|---|---|---|---|---|
| M0 | **0.196 ± 0.016** | **0.180** | **0.198** | **0.141** | **0.368** | – | – |
| M1 | 0.201 ± 0.018 | 0.200 | 0.201 | 0.212 | 0.380 | 100% | 13% |
| M2 | 0.205 ± 0.013 | 0.218 | 0.204 | 0.247 | 0.389 | 0% | 15% |
| LABEEB | 0.204 ± 0.013 | 0.207 | 0.204 | 0.222 | 0.389 | 2.2% | – |

- All models are close on the test set; the differences are within the seed spread.
- The uncertainty helps at low flow (LABEEB sends 62% of these to M1: 0.247 → 0.222) but misses the largest errors on ocean-wave data (13–15% caught, below random 20%), so the validation threshold sends only 2.2% of test inputs to M1.

Full details: `docs/LABEEB_Final_Report.pdf` (final report) and `docs/LABEEB_Item3_Report.pdf` (Item 3).

## Project status

- [x] Proposal (Item 1)
- [x] Milestone 1: literature, research gap, data check, data split
- [x] Milestone 2: M0 baseline, architecture, experiment plan
  - [x] M0 architecture diagram, parameters and MACs
  - [x] M1 and M2 designed (docs/M1_M2_design.md)
  - [x] Experiment plan (docs/experiment_plan.md)
  - [x] M0 trained (3 seeds): validation RMSE 0.199 ± 0.001 L/min vs 0.396 for linear regression
  - [x] Methodology section written
- [x] Item 3: preliminary results
  - [x] Step 1: M1 (MC Dropout) trained with 3 seeds, compared with M0 (E1)
  - [x] Step 2: M2 distilled from M1, 3 seeds (E2, E3)
  - [x] Step 3: all models measured on the same CPU; LABEEB evaluated (E5)
  - [x] Step 4: ablations E1b (MC runs, dropout off) and E4 (with vs without teacher)
  - [x] Step 5: results table and figures (accuracy vs latency, ablations)
  - [x] Step 6: Results section (docs/LABEEB_Item3_Report.pdf)
- [x] Final project: test-set evaluation (once) and error analysis, final report, video demo
- [ ] Final project: poster, scheduler simulation (E6, future work)
