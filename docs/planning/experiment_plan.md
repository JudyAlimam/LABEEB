# Experiment plan (Milestone 2, Step 4)

## Experiments

| ID | Comparison | Question | Main measures |
|---|---|---|---|
| E1 | M1 vs M0 | Does MC Dropout give useful uncertainty without hurting accuracy much? (H1) | RMSE, MAE; share of the top-10% largest errors found in the 20% most uncertain predictions |
| E1b | Ablation: M1 with 1 run (dropout off) vs M1 with 10 runs | Is any change in M1 caused by training with dropout or by the 10 MC runs? | RMSE, MAE |
| E2 | M2 vs M1 | How much cost is saved, and how much accuracy is lost? (H2) | params, size, MACs, CPU latency; RMSE, MAE |
| E3 | M2 vs M0 | Does the small model stay close to the baseline? | RMSE, MAE, params, latency |
| E4 | Ablation: M2 with vs without distillation | Does learning from M1 (the teacher) help the small model? | RMSE, MAE, uncertainty quality |
| E5 | LABEEB vs always using M1, and vs M0 | Does calling M1 only when M2 is unsure save cost and keep accuracy? (H2, instructor feedback) Is it worth its extra cost over M0? | RMSE, MAE, % of predictions sent to M1, average latency, estimated energy; tau at the 70th, 80th and 90th percentile |
| E6 | Scheduler vs fixed node (simulated) | Does rule-based node choice save resources? | task completion, processing time, estimated resource use |

## Fairness rules

- Same data split (splits/splits.json), same 10 s windows, same 7 input sensors, same scaling (training data only).
- Same training setup: Adam, learning rate 0.001, batch 256, up to 30 epochs, early stopping (patience 5) on validation RMSE.
- Same 3 seeds (42, 43, 44); results reported as mean +/- std.
- MC Dropout runs are always done as ONE batch (the input copied 10 times), the same way for every model.
- Settings (dropout, number of MC runs, threshold tau) chosen on the validation set only.
- The validation set is small (4,055 windows, only sine files; both WEC-Sim files are kept for testing). This is reported as a limitation.
- Test set used only once, for the final results of all models.
- Training on a Colab Tesla T4 GPU. Latency measured on CPU (Intel Xeon @ 2.20 GHz on Colab), one input, single thread,
  median of 300 runs, all models in the same session (scripts/profile_models.py). MACs checked with ptflops. Energy estimated as CPU time x average CPU power.

## Metrics

- Accuracy: RMSE and MAE in L/min.
- Uncertainty quality: share of the largest errors found among the most uncertain predictions.
- Cost: parameters, model size (KB), MACs per prediction, CPU latency (ms), estimated energy.
- LABEEB: % of predictions sent to M1.
