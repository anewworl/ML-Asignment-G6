# Data exploration (training split unless noted)

| Dataset | series | hours | period | missing | zeros (train) | all-zero series | scale q10 / median / q90 | q90/q10 | ACF lag 24 | ACF lag 168 |
|---|---|---|---|---|---|---|---|---|---|---|
| electricity | 370 | 6001 | 2014-01-01 – 2014-09-08 | 0.72% | 1.07% | 1 | 28.7 / 127 / 909 | 32x | 0.86 | 0.84 |
| traffic | 963 | 4169 | 2008-01-01 – 2008-06-22 | 0.00% | 0.01% | 0 | 0.0414 / 0.052 / 0.0648 | 2x | 0.72 | 0.71 |
