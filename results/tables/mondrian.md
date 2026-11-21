# Group-conditional (Mondrian) CQR, nominal 90%

coverage / width = marginal; p10 = 10th percentile of per-series coverage; <80% = share of series below 0.80; worst = lowest per-series coverage. Mean over seeds.


### Electricity

| Base | method | coverage | width | p10 series | <80% | worst |
|---|---|---|---|---|---|---|
| LightGBM QR | raw | 0.888 | 0.305 | 0.804 | 0.095 | 0.595 |
| LightGBM QR | global | 0.888 | 0.305 | 0.803 | 0.096 | 0.563 |
| LightGBM QR | group5 | 0.888 | 0.308 | 0.808 | 0.081 | 0.050 |
| LightGBM QR | scale5 | 0.889 | 0.302 | 0.800 | 0.098 | 0.601 |
| LightGBM QR | series | 0.890 | 0.310 | 0.815 | 0.076 | 0.615 |
| DeepAR Gaussian | raw | 0.909 | 0.284 | 0.801 | 0.095 | 0.103 |
| DeepAR Gaussian | global | 0.896 | 0.271 | 0.781 | 0.116 | 0.087 |
| DeepAR Gaussian | group5 | 0.892 | 0.280 | 0.798 | 0.105 | 0.121 |
| DeepAR Gaussian | scale5 | 0.895 | 0.263 | 0.785 | 0.118 | 0.093 |
| DeepAR Gaussian | series | 0.894 | 0.303 | 0.821 | 0.077 | 0.335 |
| DeepAR Student-t | raw | 0.892 | 0.278 | 0.764 | 0.133 | 0.000 |
| DeepAR Student-t | global | 0.894 | 0.281 | 0.770 | 0.128 | 0.000 |
| DeepAR Student-t | group5 | 0.892 | 0.296 | 0.791 | 0.115 | 0.000 |
| DeepAR Student-t | scale5 | 0.892 | 0.263 | 0.767 | 0.140 | 0.000 |
| DeepAR Student-t | series | 0.893 | 0.290 | 0.823 | 0.072 | 0.353 |
| PatchTST | raw | 0.875 | 0.270 | 0.784 | 0.133 | 0.623 |
| PatchTST | global | 0.890 | 0.282 | 0.805 | 0.095 | 0.627 |
| PatchTST | group5 | 0.891 | 0.281 | 0.811 | 0.087 | 0.651 |
| PatchTST | scale5 | 0.889 | 0.268 | 0.805 | 0.097 | 0.649 |
| PatchTST | series | 0.890 | 0.274 | 0.815 | 0.080 | 0.599 |
| Chronos-2 | raw | 0.887 | 0.229 | 0.821 | 0.057 | 0.679 |
| Chronos-2 | global | 0.892 | 0.230 | 0.833 | 0.049 | 0.679 |
| Chronos-2 | scale5 | 0.892 | 0.230 | 0.827 | 0.043 | 0.679 |
| Chronos-2 | series | 0.895 | 0.237 | 0.827 | 0.054 | 0.679 |

### Traffic

| Base | method | coverage | width | p10 series | <80% | worst |
|---|---|---|---|---|---|---|
| LightGBM QR | raw | 0.951 | 0.825 | 0.909 | 0.011 | 0.667 |
| LightGBM QR | global | 0.895 | 0.749 | 0.818 | 0.067 | 0.542 |
| LightGBM QR | group5 | 0.897 | 0.781 | 0.812 | 0.073 | 0.637 |
| LightGBM QR | scale5 | 0.897 | 0.781 | 0.817 | 0.070 | 0.629 |
| LightGBM QR | series | 0.904 | 0.781 | 0.863 | 0.015 | 0.603 |
| DeepAR Gaussian | raw | 0.966 | 1.107 | 0.925 | 0.002 | 0.720 |
| DeepAR Gaussian | global | 0.899 | 0.986 | 0.766 | 0.136 | 0.232 |
| DeepAR Gaussian | group5 | 0.899 | 1.012 | 0.772 | 0.138 | 0.278 |
| DeepAR Gaussian | scale5 | 0.900 | 1.026 | 0.764 | 0.146 | 0.341 |
| DeepAR Gaussian | series | 0.895 | 0.961 | 0.831 | 0.055 | 0.502 |
| DeepAR Student-t | raw | 0.931 | 0.484 | 0.881 | 0.018 | 0.617 |
| DeepAR Student-t | global | 0.904 | 0.460 | 0.834 | 0.058 | 0.573 |
| DeepAR Student-t | group5 | 0.906 | 0.468 | 0.841 | 0.047 | 0.607 |
| DeepAR Student-t | scale5 | 0.906 | 0.468 | 0.837 | 0.054 | 0.595 |
| DeepAR Student-t | series | 0.909 | 0.496 | 0.858 | 0.019 | 0.581 |
| PatchTST | raw | 0.942 | 0.552 | 0.890 | 0.019 | 0.635 |
| PatchTST | global | 0.896 | 0.502 | 0.806 | 0.091 | 0.308 |
| PatchTST | group5 | 0.894 | 0.503 | 0.812 | 0.087 | 0.381 |
| PatchTST | scale5 | 0.895 | 0.504 | 0.804 | 0.093 | 0.262 |
| PatchTST | series | 0.895 | 0.514 | 0.839 | 0.037 | 0.619 |
| Chronos-2 | raw | 0.920 | 0.428 | 0.869 | 0.008 | 0.714 |
| Chronos-2 | global | 0.910 | 0.428 | 0.857 | 0.012 | 0.667 |
| Chronos-2 | scale5 | 0.912 | 0.422 | 0.863 | 0.012 | 0.708 |
| Chronos-2 | series | 0.911 | 0.433 | 0.857 | 0.020 | 0.661 |
