# Results and discussion (steps 5 and 6)

Full tables: [results/tables/main_results.md](../results/tables/main_results.md),
[conformal.md](../results/tables/conformal.md), [shift.md](../results/tables/shift.md).
Figures: [figures/](../figures/). All numbers are on the 7-day test period, mean ± std over 3 seeds.

## 1. DeepAR reproduction (Salinas et al., 2020, https://doi.org/10.1016/j.ijforecast.2019.07.001)

| Dataset | Model | ρ0.5 | ρ0.9 | CRPS | PICP90 |
|---|---|---|---|---|---|
| Electricity | DeepAR, paper Table 2 | 0.07 | 0.03 | – | – |
| Electricity | DeepAR ours (Gaussian) | 0.062 ± 0.002 | 0.032 ± 0.001 | 0.048 ± 0.001 | 0.909 |
| Electricity | LightGBM QR | **0.058 ± 0.001** | **0.030 ± 0.001** | **0.046 ± 0.001** | 0.888 |
| Traffic | DeepAR, paper Table 2 | 0.17 | 0.07 | – | – |
| Traffic | DeepAR ours (Gaussian) | 0.152 ± 0.005 | 0.128 ± 0.003 | 0.132 ± 0.003 | 0.968 |
| Traffic | DeepAR ours (Student-t) | **0.115 ± 0.002** | **0.088 ± 0.000** | **0.093 ± 0.001** | 0.930 |
| Traffic | LightGBM QR | 0.138 ± 0.001 | 0.100 ± 0.002 | 0.109 ± 0.001 | 0.951 |

* **Electricity: reproduced.** ρ0.5 is slightly better than published and ρ0.9 matches within 0.002.
  DeepAR's 90% interval has 90.9% coverage with the narrowest width of all models (0.285).
* **Traffic: ρ0.5 reproduced, ρ0.9 not with the Gaussian likelihood.** The Gaussian model is far too
  wide (96.8% coverage at 90%, see `figures/fan_traffic.png`). Traffic occupancy is bounded in [0, 1]
  and has sharp rush-hour spikes; a Gaussian fitted by maximum likelihood inflates σ everywhere to
  explain the spikes. A heavy-tailed Student-t likelihood removes most of the gap (ρ0.9 0.088) and is
  the best model on Traffic overall. Remaining gap explanations: (i) we hold out 21 days (tune + calib)
  that the paper used for training; (ii) the paper's exact likelihood and training budget for Traffic
  are not fully specified, and GluonTS defaults differ from the paper; (iii) we use the mean-|z| scale
  instead of 1 + mean(z) (see `src/t6/deepar.py`).
* **Gradient boosting is a very strong baseline.** On Electricity LightGBM QR beats DeepAR on every
  quantile metric, at the cost of 19 separate models (one per quantile) with ~900k tree nodes versus
  45k LSTM parameters and no joint sample paths.

### Ablation (`configs/deepar_ablation.yaml`)

| Factor | Electricity ρ0.5 / ρ0.9 | Traffic ρ0.5 / ρ0.9 |
|---|---|---|
| Main: Gaussian, context 168 h, scale-weighted sampling | 0.062 / 0.032 | 0.152 / 0.128 |
| Student-t likelihood | 0.061 / 0.032 | **0.115 / 0.088** |
| Negative binomial likelihood | 0.167 ± 0.179 / 0.093 (1 of 3 seeds diverged; other two 0.065, 0.062) | not applicable (rates in [0, 1]) |
| Context 24 h | 0.060 / 0.031 | 0.168 / 0.141 |
| Uniform window sampling | 0.068 / 0.035 | 0.152 / 0.129 |

* **Weighted sampling** (paper Sec. 3.4) is a real contributor on Electricity, where scales differ by
  orders of magnitude (ρ0.5 0.062 → 0.068 without it); it does nothing on Traffic, where all series
  share the [0, 1] range. This matches the paper's motivation.
* **Context length** matters on Traffic (7 days of context is clearly better) but not on Electricity,
  where the lag-168 input already gives weekly information.
* **Likelihood** is the most important choice: Student-t for heavy-tailed data, while the negative
  binomial is unstable on real-valued electricity loads (one seed collapsed in the first epoch).

## 2. Conformal prediction (Angelopoulos & Bates, 2021, https://arxiv.org/abs/2107.07511)

Calibration on the 14-day calib split, nominal 90%:

| Dataset | Base | raw coverage / width | split conformal | CQR |
|---|---|---|---|---|
| Electricity | DeepAR | 0.909 / 0.285 | 0.888 / 0.350 | 0.896 / 0.272 |
| Electricity | LightGBM QR | 0.888 / 0.305 | 0.887 / 0.273 | 0.888 / 0.305 |
| Traffic | DeepAR | 0.968 / 1.132 | 0.909 / 0.676 | 0.898 / 1.001 |
| Traffic | LightGBM QR | 0.951 / 0.825 | 0.906 / 0.615 | 0.895 / 0.749 |

* Conformal calibration brings every model to 89–91% coverage. Where the base model over-covers
  (Traffic) it shrinks the intervals substantially: split conformal cuts DeepAR's width by 40%.
* Coverage ends slightly *below* nominal (0.888–0.898) although the method guarantees ≥ 90% under
  exchangeability: the test week is later than the calibration weeks, so the data are not
  exchangeable. This is the motivation for the extension.
* **Calibration window** (`figures/conformal_calib_size.png`): on Traffic, 1–3 days of calibration
  under-cover badly (0.79–0.83) because they miss the weekend; 7 days (one full weekly cycle) is the
  minimum. On Electricity the window size matters little.

## 3. Extension: distribution shift (ACI, https://arxiv.org/abs/2106.00170; EnbPI, https://arxiv.org/abs/2010.09107)

21-day online stream, models frozen, 30% of series get a +30% level shift plus noise from day 8
(`scripts/run_shift.py`). Coverage of the 90% interval on the *affected* series after the shift
(Electricity; `figures/shift_electricity.png`):

| Method | DeepAR | Linear QR |
|---|---|---|
| Model's own interval | 0.661 | 0.688 |
| Static CQR | 0.666 | 0.714 |
| ACI, γ = 0.05 | 0.791 | 0.802 |
| EnbPI-style 7-day residual window | 0.866 | 0.858 |
| Window + ACI, γ = 0.1 | **0.894** | **0.888** |

* Static conformal fails under shift: the guarantee does not hold, and coverage of the affected series
  falls to 67%. Unaffected series stay at nominal coverage, so the *average* coverage (0.83) hides
  how badly the affected customers are served.
* The sliding residual window recovers fastest, within 3 days, and ACI then corrects the remaining
  miscoverage; combining them is best. With daily feedback ACI alone needs about a week.
* Caveat: plain ACI can drive α_t below 0, which asks for an infinite interval. We substitute the
  largest calibration score; for DeepAR on Electricity that happened for 0.5% of series-days but
  inflated the mean width enormously (see `results/tables/shift.md`). A windowed score set avoids this.
* On Traffic, DeepAR is barely affected (it re-scales from the shifted context, and its Gaussian
  intervals were already too wide), while for linear QR the affected series drop to 0.82 with static
  CQR and recover to 0.89 with window + ACI.
* **Energy-planning implication**: a utility that calibrates once and stops will under-reserve for the
  customers whose consumption changed, at the moment it matters. An online recalibration (window + ACI)
  costs almost nothing and keeps per-customer coverage near the target.

## Limitations
One test week per dataset; synthetic shift; EnbPI without the bootstrap ensemble; hyperparameters
mostly fixed to paper / library defaults with only early stopping tuned, for every model alike.
