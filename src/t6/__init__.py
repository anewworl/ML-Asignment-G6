"""Topic 6: probabilistic forecasting and uncertainty quantification (DeepAR, QR baselines, conformal)."""

# Quantile grid shared by every model. Intervals: 80% = (0.10, 0.90), 90% = (0.05, 0.95).
LEVELS = [round(0.05 * k, 2) for k in range(1, 20)]  # 0.05, 0.10, ..., 0.95
HORIZON = 24  # 24-hour-ahead forecasts, as in DeepAR (Salinas et al., 2020)
