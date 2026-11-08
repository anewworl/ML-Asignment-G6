# Progress report (step 4) – baseline results

Topic 6 · Probabilistic forecasting and uncertainty quantification
Phan Văn Nguyên Khánh (2470883, leader) · Nguyễn Nhật Tân (2470892)

## What is done
* **Data pipeline.** Electricity (370 customers, UCI https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014)
  and Traffic (963 sensors, UCI PEMS-SF https://archive.ics.uci.edu/dataset/204/pems+sf), hourly, in the
  GluonTS versions used by DeepAR (https://github.com/awslabs/gluonts). Chronological split
  `train | tune 7 d | calib 14 d | test 7 d`; the test week is the DeepAR paper's (Electricity from
  2014-09-01, Traffic from 2008-06-15), evaluated with 7 rolling 24-hour-ahead forecasts.
* **Baselines** (global models over all series, 19 quantiles each):
  seasonal naive with empirical residual quantiles (FPP3, https://otexts.com/fpp3/),
  linear quantile regression (Koenker & Bassett, 1978, https://doi.org/10.2307/1913643) and
  LightGBM quantile regression (Ke et al., 2017, https://papers.nips.cc/paper/6907), on 34 features:
  the last 24 hours, the same hour 1, 2, 7 and 14 days before, the weekly mean and std, hour,
  day of week, horizon and the series' log scale.
* **Evaluation code**: ρ0.5 / ρ0.9 (the DeepAR paper's metric), CRPS, coverage and width of the 80% and
  90% intervals, ND, NRMSE.

## Baseline results (test week, mean ± std over 3 seeds; seasonal naive is deterministic)

| Dataset | Model | ρ0.5 | ρ0.9 | CRPS | PICP90 | width90 | train time |
|---|---|---|---|---|---|---|---|
| Electricity | Seasonal naive (m = 24) | 0.069 | 0.038 | 0.056 | 0.890 | 0.298 | < 1 s |
| Electricity | Linear QR | 0.064 ± 0.000 | 0.038 ± 0.000 | 0.052 ± 0.000 | 0.908 | 0.397 | 5 s |
| Electricity | LightGBM QR | 0.058 ± 0.001 | 0.030 ± 0.001 | 0.046 ± 0.001 | 0.888 | 0.305 | 4 min |
| Traffic | Seasonal naive (m = 24) | 0.221 | 0.174 | 0.197 | 0.918 | 1.236 | < 1 s |
| Traffic | Linear QR | 0.147 ± 0.000 | 0.115 ± 0.000 | 0.126 ± 0.000 | 0.937 | 0.929 | 4 s |
| Traffic | LightGBM QR | 0.138 ± 0.001 | 0.100 ± 0.002 | 0.109 ± 0.001 | 0.951 | 0.825 | 3 min |

For reference, the DeepAR paper reports ρ0.5 / ρ0.9 = 0.07 / 0.03 on Electricity and 0.17 / 0.07 on
Traffic (Salinas et al., 2020, Table 2, https://doi.org/10.1016/j.ijforecast.2019.07.001).

## Observations
* The pipeline is sound: the seasonal naive baseline is already close to the published numbers on
  Electricity, as expected for a strongly daily-periodic series.
* Quantile regression is well calibrated at 90% on Electricity but over-covers on Traffic
  (95% for LightGBM): intervals are wider than needed, which conformal calibration should fix.
* LightGBM is the strongest non-deep baseline on both datasets, so it is the bar DeepAR has to beat.

## Next steps
DeepAR reproduction over 3 seeds with ablations (likelihood, context length, window sampling),
split conformal and CQR on top of every model, and the distribution-shift extension (ACI, EnbPI).
