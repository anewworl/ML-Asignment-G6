# Group 6 · Topic 6 — presentation transcript

Recorded video, 10:00 in total: Khánh 5:16 on 14 slides, Tân 4:44 on 13 slides. Generated from the speaker notes of `Slides/G6_Final_with_Tan.pptx` by `Slides/build_tan_slides.py`; edit the notes or the script, not this file. (CLICK) marks the next animation step. Khánh's times are suggested cuts of his draft scripts so that the whole talk fits in 10 minutes.

| # | Slide | Speaker | Time |
|---|---|---|---|
| 1 | Title slide | Khánh | 0:00–0:13 |
| 2 | Forecasts must carry their uncertainty | Khánh | 0:13–0:39 |
| 3 | Four families of methods, and why DeepAR | Khánh | 0:39–1:05 |
| 4 | One shared pipeline for every model | Khánh | 1:05–1:29 |
| 5 | What the data look like | Tân | 1:29–1:47 |
| 6 | Two cycles: one day and one week | Tân | 1:47–2:10 |
| 7 | Series sizes differ by orders of magnitude | Tân | 2:10–2:30 |
| 8 | Pinball loss: how a model learns a quantile | Tân | 2:30–2:53 |
| 9 | Three quantile baselines, one global model | Tân | 2:53–3:13 |
| 10 | Scoring a probabilistic forecast | Tân | 3:13–3:36 |
| 11 | DeepAR: one autoregressive network for all series | Khánh | 3:36–4:05 |
| 12 | Conformal prediction: coverage from held-out errors | Khánh | 4:05–4:29 |
| 13 | Reproducing the DeepAR paper | Khánh | 4:29–4:55 |
| 14 | Why the Gaussian fails on Traffic | Khánh | 4:55–5:19 |
| 15 | Conformal brings every model to 89–91% | Khánh | 5:19–5:43 |
| 16 | Error follows the clock, not the horizon | Tân | 5:43–6:07 |
| 17 | Deep vs non-deep: who wins, and why | Tân | 6:07–6:30 |
| 18 | Calibration beyond 90% coverage | Tân | 6:30–6:53 |
| 19 | Averaging the quantiles of several models | Tân | 6:53–7:14 |
| 20 | Newer models and four test weeks | Khánh | 7:14–7:38 |
| 21 | Extension: a synthetic level shift | Khánh | 7:38–8:04 |
| 22 | Real shift and per-series coverage | Khánh | 8:04–8:28 |
| 23 | What this means for energy planning | Tân | 8:28–8:50 |
| 24 | The code: one pipeline, one command per step | Tân | 8:50–9:12 |
| 25 | How we checked the code | Tân | 9:12–9:34 |
| 26 | Conclusions | Khánh | 9:34–9:55 |
| 27 | References | Khánh | 9:55–10:00 |

## 01 · Title slide

**Khánh** · 0:00–0:13 · 0:13

Hello, we are Group 6: I am Phan Văn Nguyên Khánh, and this is Nguyễn Nhật Tân. Our topic is probabilistic forecasting. We reproduce DeepAR on the Electricity and Traffic benchmarks, compare it with quantile-regression baselines, and add conformal calibration, including under distribution shift. Let me start with the problem.

## 02 · Forecasts must carry their uncertainty

**Khánh** · 0:13–0:39 · 0:26

A decision such as how much energy to buy for tomorrow needs the forecast's uncertainty, not a single number. So for every series we predict the full distribution of the next 24 hours: here, a median with 80 and 90 percent bands.

(CLICK) A good forecast is calibrated, so a 90 percent interval contains about 90 percent of outcomes, and sharp: as narrow as possible while staying calibrated.

(CLICK) We use two benchmarks: Electricity, the hourly load of 370 customers in Portugal in 2014,

(CLICK) and Traffic, the occupancy of 963 San Francisco freeway sensors in 2008, a rate between 0 and 1. Both are the GluonTS versions used in the DeepAR paper.

## 03 · Four families of methods, and why DeepAR

**Khánh** · 0:39–1:05 · 0:26

Methods fall into four families. Classical models such as seasonal naive and ETS are simple and strong on seasonal data, but fit each series separately with Gaussian residual intervals. Quantile regression, linear or LightGBM, fits each quantile directly with no distributional assumption, but gives no joint distribution. Deep global models such as DeepAR train one network across all series and produce sample paths, but assume a likelihood. Conformal methods wrap any model with a coverage guarantee, but need exchangeable data.

(CLICK) We chose DeepAR because our data are its setting: many related series on very different scales. It has published numbers on both benchmarks, and it gives sample paths.

(CLICK) Its intervals come from the assumed likelihood, so we add a conformal layer.

## 04 · One shared pipeline for every model

**Khánh** · 1:05–1:29 · 0:24

All models share one pipeline. Each dataset is split in time: training data, a 7-day tune week for early stopping, 14 calibration days for conformal prediction, and finally the paper's test week.

(CLICK) From each daily origin, every model outputs 19 quantiles for each of the next 24 hours, using only the past.

(CLICK) Optionally, conformal prediction recalibrates these intervals on the calibration days.

(CLICK) We then evaluate on the test week with the paper's rho-risk at 0.5 and 0.9, the CRPS, coverage and width. Everything runs with three seeds and the same small tuning budget for every model, on a 4 GB laptop GPU. Tân will now show what the data look like, and how we score the forecasts.

## 05 · What the data look like

**Tân** · 1:29–1:47 · 0:18

Thanks, Khánh. Before modelling, we looked at the data: the last two weeks of training for a small, a median and a large Electricity customer.

(CLICK) Traffic sensors look similar. Every series repeats each day, weekends are quieter, but levels and shapes differ a lot between series.

## 06 · Two cycles: one day and one week

**Tân** · 1:47–2:10 · 0:23

Averaged over all series, the autocorrelation peaks at 24 hours and again at 168 hours, one week.

(CLICK) On Electricity it is 0.86 and 0.84, on Traffic 0.72 and 0.71.

(CLICK) So every model gets these lags: the baselines see the same hour one, two, seven and fourteen days back, and DeepAR the values 24 and 168 hours back.

## 07 · Series sizes differ by orders of magnitude

**Tân** · 2:10–2:30 · 0:20

Sizes are the second challenge.

(CLICK) On Electricity, the 90th-percentile customer uses 32 times more than the 10th; on Traffic, only twice as much. Five percent of customers also start late.

(CLICK) So every model divides each series by its own scale, and DeepAR samples training windows in proportion to it.

## 08 · Pinball loss: how a model learns a quantile

**Tân** · 2:30–2:53 · 0:23

How does a model learn a quantile? With the pinball loss: a forecast that is too low costs tau per unit, one that is too high costs one minus tau.

(CLICK) Averaged over many outcomes, the loss is smallest exactly at the tau-quantile, the dots on the right. So training with it gives quantiles directly, with no assumed distribution.

## 09 · Three quantile baselines, one global model

**Tân** · 2:53–3:13 · 0:20

Our three baselines use this loss. Each is one global model for all series, with 34 features known at the forecast origin, divided by the series scale.

(CLICK) Seasonal naive copies yesterday; linear and LightGBM quantile regression learn all 19 quantiles.

(CLICK) LightGBM is the strongest baseline: the bar DeepAR has to beat.

## 10 · Scoring a probabilistic forecast

**Tân** · 3:13–3:36 · 0:23

We score forecasts four ways. The rho-risk, the paper's metric, is a normalised pinball loss at one level; the CRPS averages it over all levels, so it scores the whole distribution.

(CLICK) Coverage measures calibration, and width measures sharpness.

(CLICK) Our tests check these against known answers, such as the exact CRPS of a Gaussian. Khánh will now explain DeepAR.

## 11 · DeepAR: one autoregressive network for all series

**Khánh** · 3:36–4:05 · 0:29

Thanks, Tân. DeepAR writes the distribution of the future as a product of one-step likelihoods, whose parameters come from an LSTM state. In the conditioning range the network reads the observed values, and training maximises the likelihood of every step.

(CLICK) To forecast, it samples a value from the likelihood, feeds it back as the next input, and repeats for 24 hours. We draw 200 such paths and read off the quantiles and the CRPS.

(CLICK) One LSTM, three layers of 40 cells, is shared by all series, and we compare three likelihoods: Gaussian, Student-t and negative binomial.

(CLICK) Because scales differ by orders of magnitude, each window is divided by its own scale nu, and training windows are sampled in proportion to the series scale, as in the paper.

## 12 · Conformal prediction: coverage from held-out errors

**Khánh** · 4:05–4:29 · 0:24

Conformal prediction turns held-out errors into a guarantee: if the calibration scores are exchangeable with the test score, the interval contains the truth with probability at least one minus alpha. We divide the scores by the series scale and use one quantile per horizon.

(CLICK) Split conformal puts a band around the median; CQR widens or narrows the model's own interval. Both are calibrated once.

(CLICK) But time series are not exchangeable, so for our extension we add two online variants: ACI adjusts alpha every day from the observed misses, and a sliding window keeps only each series' last seven days of residuals.

## 13 · Reproducing the DeepAR paper

**Khánh** · 4:29–4:55 · 0:26

These are the test-week results: rho-risk at the median and at the 90 percent quantile, and coverage of the 90 percent interval, averaged over three seeds.

(CLICK) On Electricity, DeepAR reaches 0.062 and 0.032, against the paper's 0.07 and 0.03, so the result is reproduced. LightGBM is even slightly better here.

(CLICK) On Traffic the Gaussian DeepAR matches the median, but its rho 0.9 is 0.128 instead of 0.07, because its 90 percent intervals cover almost 97 percent of outcomes: they are far too wide.

(CLICK) With a Student-t likelihood, rho 0.9 falls to 0.088, the best Traffic result of all our models.

## 14 · Why the Gaussian fails on Traffic

**Khánh** · 4:55–5:19 · 0:24

Why does the Gaussian fail? On this Traffic sensor, LightGBM's bands follow the data, while the Gaussian DeepAR's bands are much wider. Occupancy is bounded between 0 and 1 and has short, sharp rush-hour peaks; a Gaussian fitted by maximum likelihood can only explain those peaks by inflating sigma everywhere.

(CLICK) A heavy-tailed Student-t absorbs the peaks and cuts the interval width by 57 percent.

(CLICK) The ablations agree: the likelihood matters most; scale-weighted sampling helps only on Electricity, where rho 0.5 rises from 0.062 to 0.068 without it; and more epochs, cells or data change rho 0.9 by at most 0.002. Next, conformal calibration.

## 15 · Conformal brings every model to 89–91%

**Khánh** · 5:19–5:43 · 0:24

This plot shows Traffic coverage against interval width. Blue points are the raw models, orange after split conformal, green after CQR. The raw models over-cover, DeepAR most of all. After calibration every model sits near 90 percent; on both datasets the range is 89 to 91.

(CLICK) For DeepAR on Traffic, coverage goes from 0.968 to 0.909, with intervals 40 percent narrower.

(CLICK) How much calibration data do we need? With one or three days, coverage drops to about 0.8, because the window misses the weekend. Seven days, one full weekly cycle, is the minimum; fourteen changes little. Tân will now take a closer look at these results.

## 16 · Error follows the clock, not the horizon

**Tân** · 5:43–6:07 · 0:24

Thanks, Khánh. Let's look closer. Every forecast starts at the same hour, so the hour ahead is also the hour of the day.

(CLICK) The error follows the daily cycle: on Traffic, the night and the morning rush are hardest.

(CLICK) The Student-t DeepAR is best at almost every Traffic hour, most clearly at rush hour, where its heavy tail absorbs the peaks.

## 17 · Deep vs non-deep: who wins, and why

**Tân** · 6:07–6:30 · 0:23

Why is LightGBM so strong? It sees the key lags explicitly, and it is trained on the pinball loss, the metric itself.

(CLICK) DeepAR wins on Traffic with Student-t, uses one small network instead of 19 models, and gives joint sample paths.

(CLICK) Its training is stable across seeds and takes two to five minutes on a laptop GPU.

## 18 · Calibration beyond 90% coverage

**Tân** · 6:30–6:53 · 0:23

Ninety percent coverage is just one level. This plot checks all 19: the observed share below each quantile, minus the level; zero is perfect.

(CLICK) The Gaussian DeepAR curves up and down: its quantiles are too spread, with an error of 0.031.

(CLICK) LightGBM, which fits each quantile directly, stays close to zero on both datasets: 0.013 and 0.014.

## 19 · Averaging the quantiles of several models

**Tân** · 6:53–7:14 · 0:21

Can averaging do better? We averaged the quantiles of several models, level by level. DeepAR plus LightGBM lowers the Electricity CRPS to 0.044, and four models to 0.042.

(CLICK) It also halves the share of customers below 80 percent coverage.

(CLICK) On Traffic, though, the average is too wide. Khánh continues with newer models.

## 20 · Newer models and four test weeks

**Khánh** · 7:14–7:38 · 0:24

Thanks, Tân. We also added newer models and repeated the evaluation over four test weeks: the paper's week and the three before it, retraining every model each time. The chart shows the mean CRPS. On Traffic, PatchTST is the best model trained on our data, with DeepAR Student-t close behind; on Electricity, PatchTST, LightGBM and DeepAR are within 0.003 of each other.

(CLICK) The pretrained Chronos-2 is best on average, but it saw these benchmarks during pretraining, so it is only a reference.

(CLICK) Across all four weeks, CQR keeps every model's coverage between 0.895 and 0.924. Now our extension.

## 21 · Extension: a synthetic level shift

**Khánh** · 7:38–8:04 · 0:26

In our extension we break exchangeability on purpose. We run a 21-day online stream with frozen models; from day 8, a random 30 percent of customers get 30 percent more load. The plot shows daily coverage on those customers.

(CLICK) Static CQR, calibrated before the shift, falls to 0.67 on them, and the overall average of 0.83 hides how badly they are served.

(CLICK) ACI alone recovers slowly, to 0.79, because it needs about a week of daily feedback.

(CLICK) Combining the 7-day residual window with ACI reaches 0.89 on the shifted customers, while the others stay at 0.89.

## 22 · Real shift and per-series coverage

**Khánh** · 8:04–8:28 · 0:24

Marginal coverage also hides individual series. On Traffic, with global CQR, 6 to 14 percent of sensors fall below 80 percent coverage; calibrating each series separately roughly halves that share for every model.

(CLICK) Finally, a real shift: models frozen for six weeks. Model ageing is fixed online: static CQR drifts to 0.86 to 0.88, while the window and ACI stay at 0.90.

(CLICK) But no online method can anticipate a holiday: on Memorial Day coverage falls to 0.66 to 0.71, and on every Monday to 0.73 to 0.79, because the lag-24 input is a Sunday.

(CLICK) The fix belongs in the model: a holiday feature. Tân will now discuss what this means in practice, and how we built and checked the code.

## 23 · What this means for energy planning

**Tân** · 8:28–8:50 · 0:22

Thanks, Khánh. What does this mean for an energy company?

(CLICK) It can reserve up to the 90 percent quantile and expect a shortfall in only one hour in ten, if the forecast stays calibrated.

(CLICK) Calibrating once is not enough: customers whose load rose kept 67 percent coverage, against 89 with online recalibration, which needs no retraining.

## 24 · The code: one pipeline, one command per step

**Tân** · 8:50–9:12 · 0:22

All of this runs from one small codebase: seven modules, from data loading and splits, through the models and conformal methods, to the metrics.

(CLICK) Each experiment has one config file and one command. Every run saves its metrics, training time, parameter count and hardware, and one script rebuilds all the tables and figures in the report.

## 25 · How we checked the code

**Tân** · 9:12–9:34 · 0:22

How do we know the code is right? Forty automatic tests.

(CLICK) They check that no feature looks into the future, catching even a one-hour leak; that the splits are chronological, with the scale from training data only; and that the metrics match known answers.

(CLICK) GitHub Actions runs them on every push. Khánh will conclude.

## 26 · Conclusions

**Khánh** · 9:34–9:55 · 0:21

Thanks, Tân. To conclude: DeepAR's Electricity results are reproduced, and on Traffic the likelihood is the key choice, with Student-t fixing the over-wide Gaussian intervals.

(CLICK) Conformal prediction reliably brings every model to about 90 percent coverage, and under shift a residual window plus ACI works best.

(CLICK) Our limitations: one seed for the extra test weeks, one holiday per dataset, and a pretrained model that saw the benchmarks. All code and results are in our repository, and our use of AI tools is declared in the report.

## 27 · References

**Khánh** · 9:55–10:00 · 0:05

These are our main references, each with a link. Thank you for watching.
