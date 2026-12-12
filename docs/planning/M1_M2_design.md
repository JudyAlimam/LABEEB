# M1 and M2 design (Milestone 2, Step 3)

All three models use the same input (last 10 s = 40 readings of 7 sensors), the same data split,
the same training setup (Adam, lr 0.001, batch 256, early stopping on validation) and the same 3 seeds.

## M1: deep learning change (MC Dropout)

| | |
|---|---|
| What changes | M0 + dropout (p = 0.2) after each LSTM layer and in the dense head. At prediction time dropout stays ON and the model runs T = 10 times. |
| Output | Prediction = mean of the 10 runs. Uncertainty = standard deviation of the 10 runs. |
| Why | LABEEB needs to know when a prediction may be wrong. M0 gives one number and no confidence. MC Dropout gives an uncertainty estimate without changing the architecture (Gal and Ghahramani, 2016), and it has been used with LSTMs for forecasting (Zhu and Laptev, 2017). |
| Measured cost | Same size as M0 (91,425 params), 10 runs: 37.0 M MACs (ptflops) and 5.66 ms on CPU vs 1.02 ms for M0. The 10 runs are done as one batch. |
| Possible downside | Dropout may slightly raise the error; 10 runs make each prediction slower. Fallback: T = 3 or 5. |
| Hypothesis H1 | M1's RMSE is at most 10% higher than M0's, and the 20% most uncertain M1 predictions contain at least 40% of the largest errors (top 10%). |

## M2: efficiency change (knowledge distillation)

| | |
|---|---|
| What changes | A much smaller student: 1 LSTM layer with 32 units, Dense 16 + ReLU, output 1. Keeps dropout (p = 0.2) and MC Dropout (T = 10). |
| How it learns | Loss = 0.5 x MSE(student, true value) + 0.5 x MSE(student, M1's mean prediction) (Hinton et al., 2015). |
| Why it is cheaper | 5,793 params vs 91,425 (15.8x fewer), 22.6 KB vs 357 KB, 2.2 M MACs vs 37.0 M for M1 (ptflops), 1.44 ms vs 5.66 ms on CPU. |
| Possible downside | A small model may be less accurate, and its uncertainty may be less reliable. Fallback: a larger student (2-3x smaller instead). |
| Hypothesis H2 | M2 has at least 4x fewer params than M1 with RMSE within 10% of M0 and M1. LABEEB keeps RMSE within 5% of always-M1, calls M1 for at most 20% of predictions, and cuts average inference time and estimated energy by at least 30%. |

## LABEEB: how M1 and M2 work together

1. M2 predicts (10 MC runs) and gives its uncertainty u.
2. If u <= tau, use M2's prediction. Otherwise call M1 and use its prediction.
3. tau = 80th percentile of M2's uncertainty on the validation set (so M1 is called for about 20%).
   Also test the 70th and 90th percentiles.

Expected cost with 20% escalation (measured, results/model_cost/profile.json):
2.2 M + 0.2 x 37.0 M = about 9.6 M MACs and 1.44 + 0.2 x 5.66 = about 2.6 ms per prediction,
about 74% fewer MACs and 55% less time than always using M1.

Note: LABEEB is NOT cheaper than M0 (1.02 ms), because M0 gives no uncertainty. M2 needs 17x fewer MACs
than M1 but is only 4x faster, so fewer MACs do not mean the same saving in time. We will also test
fewer MC runs for M2 (T = 3 or 5).
