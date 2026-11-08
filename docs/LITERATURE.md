# Step 3 – Literature review and core mathematics

Topic 6 · Probabilistic forecasting and uncertainty quantification
Team: Phan Văn Nguyên Khánh (2470883, leader), Nguyễn Nhật Tân (2470892)

## 1. The problem

Given N related series $z_{i,1:T}$ (here 370 electricity customers or 963 traffic sensors, hourly),
we want the conditional distribution of the next $H = 24$ values,
$p(z_{i,T+1:T+H} \mid z_{i,1:T}, x_{i,1:T+H})$, not just a point forecast. A good probabilistic
forecast is **calibrated** (a nominal 90% interval contains ~90% of outcomes) and **sharp**
(intervals as narrow as possible subject to calibration) — Gneiting, Balabdaoui & Raftery (2007),
*Probabilistic forecasts, calibration and sharpness*, https://doi.org/10.1111/j.1467-9868.2007.00587.x .

## 2. Main families of approaches

| Family | Representative methods | Pros | Cons |
|---|---|---|---|
| Classical statistical | Seasonal naive, ETS, ARIMA with Gaussian errors (Hyndman & Athanasopoulos, FPP3, https://otexts.com/fpp3/) | Simple, interpretable, fast; strong reference on seasonal data | One model per series, cannot share information; intervals rely on Gaussian/iid residual assumptions |
| Quantile regression | Linear QR (Koenker & Bassett, 1978, https://doi.org/10.2307/1913643); gradient-boosted QR, e.g. LightGBM (Ke et al., 2017, https://papers.nips.cc/paper/6907) | Distribution-free, directly targets the quantiles we need, global models are easy | One model (or head) per quantile, quantiles can cross, no joint distribution over the horizon, no coverage guarantee |
| Deep autoregressive / global | **DeepAR** (Salinas et al., 2020, https://arxiv.org/abs/1704.04110); MQ-RNN (Wen et al., 2017, https://arxiv.org/abs/1711.11053); Deep State Space (Rangapuram et al., 2018, https://papers.nips.cc/paper/8004); TFT (Lim et al., 2021, https://arxiv.org/abs/1912.09363) | One model learns across thousands of series, handles scale differences and cold start, full joint predictive distribution by sampling | Needs a parametric likelihood, more compute, intervals are only as good as the likelihood choice; no finite-sample guarantee |
| Conformal prediction | Split conformal (Lei et al., 2018, https://doi.org/10.1080/01621459.2017.1307116), CQR (Romano et al., 2019, https://arxiv.org/abs/1905.03222); for time series ACI (Gibbs & Candès, 2021, https://arxiv.org/abs/2106.00170), EnbPI (Xu & Xie, 2021, https://arxiv.org/abs/2010.09107) | Wraps any model; marginal coverage guarantee in finite samples under exchangeability | Exchangeability fails for time series; guarantee is marginal (not per series); needs held-out calibration data |

**Why we chose DeepAR as the main method.** Our data are large collections of related series with
very different scales, exactly the setting DeepAR was designed for; it was evaluated on the same two
benchmarks, so we can compare with published numbers; and it produces full sample paths, from which
any quantile and CRPS can be computed. Conformal prediction is added on top because DeepAR's
intervals come from an assumed likelihood and have no coverage guarantee.

## 3. Core mathematics

### 3.1 Quantile regression and the pinball loss
For level $\tau \in (0,1)$ the pinball (check) loss is
$$\rho_\tau(u) = \max(\tau u, (\tau-1)u), \qquad u = y - \hat q .$$
Its expected value is minimised by the true $\tau$-quantile of $y \mid x$ (Koenker & Bassett, 1978).
Linear QR solves $\min_\beta \sum_n \rho_\tau(y_n - x_n^\top\beta)$, a linear program; we fit all 19
levels jointly with Adam on the same convex objective. LightGBM QR fits gradient-boosted trees to the
same loss (gradient $-\tau$ or $1-\tau$). Crossing quantiles are removed by sorting (monotone
rearrangement, Chernozhukov et al., 2010, https://doi.org/10.3982/ECTA7880).

### 3.2 DeepAR (Salinas et al., 2020)
The model factorises the joint distribution autoregressively:
$$p(z_{i,t_0:T} \mid z_{i,1:t_0-1}, x_{i,1:T}) = \prod_{t=t_0}^{T} \ell\big(z_{i,t} \mid \theta(h_{i,t})\big),
\qquad h_{i,t} = \text{LSTM}\big(h_{i,t-1}, z_{i,t-1}/\nu_i, x_{i,t}\big)$$
(LSTM: Hochreiter & Schmidhuber, 1997, https://doi.org/10.1162/neco.1997.9.8.1735). One network with
shared weights is used for all series; $x_{i,t}$ contains hour-of-day, day-of-week, lagged values and a
learned series embedding.

*Likelihoods.* Gaussian: $\mu = w_\mu^\top h + b_\mu$, $\sigma = \log(1+\exp(w_\sigma^\top h + b_\sigma))$.
Negative binomial for counts: $\ell(z\mid\mu,\alpha) = \frac{\Gamma(z+1/\alpha)}{\Gamma(z+1)\Gamma(1/\alpha)}
\left(\frac{1}{1+\alpha\mu}\right)^{1/\alpha}\left(\frac{\alpha\mu}{1+\alpha\mu}\right)^{z}$, with
$\mu = \nu\,\text{softplus}(\cdot)$ and $\alpha = \text{softplus}(\cdot)/\sqrt{\nu}$. We also test Student-t.

*Scale handling.* Inputs are divided by a per-window scale $\nu_i$ and the outputs are rescaled
($\mu \leftarrow \nu\mu$, $\sigma \leftarrow \nu\sigma$), so one network serves series whose magnitudes
differ by orders of magnitude. Training windows are sampled with probability proportional to $\nu_i$.

*Training objective.* Maximise $\mathcal L = \sum_{i}\sum_{t=t_0-C}^{t_0+H-1} \log \ell(z_{i,t}\mid\theta(h_{i,t}))$
over random windows (context length $C$ plus horizon $H$), with Adam (Kingma & Ba, 2015,
https://arxiv.org/abs/1412.6980) and back-propagation through time.

*Prediction.* Run the LSTM over the observed context, then repeatedly sample
$\tilde z_{i,t} \sim \ell(\cdot\mid\theta(h_{i,t}))$ and feed it back as the next input (ancestral
sampling). 200 sample paths give the quantiles and the sample CRPS.

### 3.3 Conformal prediction
Given a calibration set of scores $s_1,\dots,s_n$, exchangeable with the test score, the interval built
from $\hat q = s_{(\lceil (n+1)(1-\alpha)\rceil)}$ satisfies $P(y \in C(x)) \ge 1-\alpha$ (Vovk et al., 2005,
https://doi.org/10.1007/b106715; Angelopoulos & Bates, 2021, https://arxiv.org/abs/2107.07511).
* Split conformal: $s = |y-\hat y|/s_i$, $C(x) = \hat y \pm \hat q s_i$ (constant relative width).
* CQR: $s = \max(\hat q_{\alpha/2}(x) - y,\; y - \hat q_{1-\alpha/2}(x))/s_i$,
  $C(x) = [\hat q_{\alpha/2} - \hat q s_i,\; \hat q_{1-\alpha/2} + \hat q s_i]$ (adaptive width).
* ACI: online update $\alpha_{t+1} = \alpha_t + \gamma(\alpha - \text{err}_t)$; Gibbs & Candès prove the
  long-run miscoverage converges to $\alpha$ for any data sequence.
* EnbPI: replace the calibration set by a sliding window of recent (leave-one-out ensemble) residuals,
  which tracks slowly changing error distributions.

### 3.4 Evaluation
* $\rho$-risk (DeepAR's metric): $R_\tau = 2\sum_{i,t}\rho_\tau(z_{i,t}-\hat q_{\tau,i,t}) / \sum_{i,t}|z_{i,t}|$.
* CRPS: $\text{CRPS}(F,y) = \int_0^1 2\rho_\tau(y - F^{-1}(\tau))\,d\tau = E|X-y| - \tfrac12E|X-X'|$
  (Gneiting & Raftery, 2007, https://doi.org/10.1198/016214506000001437), approximated on the
  19-level grid and normalised by $\sum|z|$.
* PICP (empirical coverage), normalised width, ND and NRMSE for point accuracy.
