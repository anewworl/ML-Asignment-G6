# Experimental protocol, search spaces and run log

## Protocol (assignment §4.2)

* **Splits** (chronological, no shuffling), identical for every model:
  `train | tune (7 days) | calib (14 days) | test (7 days)`.
  * Electricity: train 2014-01-01 → 2014-08-11, tune → 2014-08-18, calib → 2014-09-01, test 2014-09-01 01:00 → 2014-09-08.
  * Traffic: train 2008-01-01 → 2008-05-25, tune → 2008-06-01, calib → 2008-06-15, test 2008-06-15 17:00 → 2008-06-22.
  * The test period is the one used in the DeepAR paper (7 rolling 24-hour-ahead forecasts).
* **Forecasts**: every model issues, at each daily origin, 19 quantiles (τ = 0.05, …, 0.95) for the next 24 hours of every series, conditioning on the observed history only (no re-fitting at test time).
* **Seeds**: 3 seeds (0, 1, 2) for every stochastic model. Seasonal naive is deterministic (1 run).
* **Metrics**: ρ0.5, ρ0.9 (DeepAR's ρ-risk), CRPS (19-level quantile approximation; DeepAR also exact sample CRPS), PICP and normalised width at 80% and 90%, ND, NRMSE. Definitions in `src/t6/metrics.py`.
* **Hardware**: NVIDIA GeForce RTX 3050 Ti Laptop GPU (4 GB), Windows 11, Python 3.12, PyTorch 2.6 + CUDA 12.4. Training time and parameter counts are in each run's JSON.

## Hyperparameter search space (comparable, small budget for every model)

| Model | Searched on the tune split | Fixed |
|---|---|---|
| Seasonal naive | season m ∈ {24, 168} (24 chosen on both datasets) | residual quantiles per series from the training split |
| Linear QR | none (convex model) | Adam, lr 0.01, 15 epochs, batch 8192, ≤ 1M training rows, one-hot hour/dow/horizon |
| LightGBM QR | number of trees by early stopping (≤ 400, patience 30) per quantile | lr 0.05, 63 leaves, min_child_samples 100, bagging 0.8, colsample 0.8, ≤ 400k rows |
| DeepAR | number of epochs by early stopping on the tune NLL (≤ 200, patience 15) | LSTM 3 × 40, embedding 20, dropout 0.1, Adam lr 1e-3 (halved on plateau), batch 128, 100 batches / epoch, 200 sample paths |

Ablations (DeepAR, 3 seeds each): likelihood ∈ {Gaussian, Student-t, negative binomial (Electricity only)}, context length ∈ {24 h, 168 h}, window sampling ∈ {proportional to scale (paper), uniform}. Conformal: calibration window ∈ {1, 3, 7, 14} days.

## Run log

* **First DeepAR run (60-epoch cap, patience 8)** — logs kept in `results/logs/deepar_main_60ep.log`. Most runs were still improving at epoch 60 (best epoch 51–59), so the cap was raised to 200 epochs with patience 15 and every DeepAR experiment was rerun. With 60 epochs: Electricity ρ0.5 0.063 ± 0.001, ρ0.9 0.032 ± 0.001; Traffic ρ0.5 0.154 ± 0.006, ρ0.9 0.132 ± 0.006. One negative-binomial seed diverged at the start of training and stopped early (ρ0.5 = 0.37), which motivated the larger patience.
* Final numbers: `results/tables/*.md`, produced by `scripts/summarize.py`.
