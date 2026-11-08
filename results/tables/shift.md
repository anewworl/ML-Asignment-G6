# Distribution shift (extension)

### Electricity: online stream of 21 days, nominal 90% (mean over seeds)

| Scenario | Base | Method | coverage | cov. after day 7 | affected | unaffected | width (sum width / sum abs y) | share alpha_t <= 0 |
|---|---|---|---|---|---|---|---|---|
| natural | deepar | none | 0.914 | 0.911 | – | 0.911 | 0.287 | 0.000 |
| natural | deepar | cqr | 0.917 | 0.915 | – | 0.915 | 0.298 | 0.000 |
| natural | deepar | aci_g0.01 | 0.918 | 0.915 | – | 0.915 | 0.296 | 0.001 |
| natural | deepar | aci_g0.05 | 0.920 | 0.916 | – | 0.916 | 14.786 | 0.005 |
| natural | deepar | aci_g0.1 | 0.917 | 0.912 | – | 0.912 | 61.322 | 0.010 |
| natural | deepar | enbpi_w7 | 0.905 | 0.898 | – | 0.898 | 0.301 | 0.000 |
| natural | deepar | enbpi_w7+aci_g0.01 | 0.903 | 0.895 | – | 0.895 | 0.299 | 0.000 |
| natural | deepar | enbpi_w7+aci_g0.05 | 0.902 | 0.894 | – | 0.894 | 0.302 | 0.000 |
| natural | deepar | enbpi_w7+aci_g0.1 | 0.901 | 0.894 | – | 0.894 | 0.310 | 0.000 |
| natural | linear_qr | none | 0.913 | 0.912 | – | 0.912 | 0.398 | 0.000 |
| natural | linear_qr | cqr | 0.930 | 0.929 | – | 0.929 | 0.427 | 0.000 |
| natural | linear_qr | aci_g0.01 | 0.931 | 0.930 | – | 0.930 | 0.422 | 0.000 |
| natural | linear_qr | aci_g0.05 | 0.931 | 0.928 | – | 0.928 | 0.413 | 0.004 |
| natural | linear_qr | aci_g0.1 | 0.927 | 0.922 | – | 0.922 | 0.406 | 0.008 |
| natural | linear_qr | enbpi_w7 | 0.905 | 0.896 | – | 0.896 | 0.369 | 0.000 |
| natural | linear_qr | enbpi_w7+aci_g0.01 | 0.902 | 0.893 | – | 0.893 | 0.368 | 0.000 |
| natural | linear_qr | enbpi_w7+aci_g0.05 | 0.900 | 0.890 | – | 0.890 | 0.371 | 0.000 |
| natural | linear_qr | enbpi_w7+aci_g0.1 | 0.899 | 0.890 | – | 0.890 | 0.380 | 0.000 |
| shift | deepar | none | 0.858 | 0.827 | 0.661 | 0.911 | 0.292 | 0.000 |
| shift | deepar | cqr | 0.862 | 0.832 | 0.666 | 0.916 | 0.302 | 0.000 |
| shift | deepar | aci_g0.01 | 0.868 | 0.841 | 0.692 | 0.916 | 0.306 | 0.001 |
| shift | deepar | aci_g0.05 | 0.892 | 0.875 | 0.791 | 0.916 | 55.171 | 0.006 |
| shift | deepar | aci_g0.1 | 0.901 | 0.887 | 0.837 | 0.912 | 542.045 | 0.018 |
| shift | deepar | enbpi_w7 | 0.898 | 0.887 | 0.866 | 0.898 | 0.359 | 0.000 |
| shift | deepar | enbpi_w7+aci_g0.01 | 0.897 | 0.886 | 0.869 | 0.895 | 0.359 | 0.000 |
| shift | deepar | enbpi_w7+aci_g0.05 | 0.899 | 0.891 | 0.884 | 0.894 | 0.373 | 0.000 |
| shift | deepar | enbpi_w7+aci_g0.1 | 0.901 | 0.893 | 0.894 | 0.893 | 0.390 | 0.001 |
| shift | linear_qr | none | 0.862 | 0.836 | 0.688 | 0.910 | 0.401 | 0.000 |
| shift | linear_qr | cqr | 0.881 | 0.856 | 0.714 | 0.927 | 0.428 | 0.000 |
| shift | linear_qr | aci_g0.01 | 0.885 | 0.862 | 0.731 | 0.928 | 0.427 | 0.000 |
| shift | linear_qr | aci_g0.05 | 0.902 | 0.885 | 0.802 | 0.927 | 0.439 | 0.005 |
| shift | linear_qr | aci_g0.1 | 0.908 | 0.893 | 0.839 | 0.921 | 0.456 | 0.015 |
| shift | linear_qr | enbpi_w7 | 0.897 | 0.884 | 0.858 | 0.897 | 0.420 | 0.000 |
| shift | linear_qr | enbpi_w7+aci_g0.01 | 0.895 | 0.882 | 0.860 | 0.893 | 0.419 | 0.000 |
| shift | linear_qr | enbpi_w7+aci_g0.05 | 0.897 | 0.886 | 0.876 | 0.891 | 0.430 | 0.000 |
| shift | linear_qr | enbpi_w7+aci_g0.1 | 0.898 | 0.889 | 0.888 | 0.890 | 0.444 | 0.001 |

### Traffic: online stream of 21 days, nominal 90% (mean over seeds)

| Scenario | Base | Method | coverage | cov. after day 7 | affected | unaffected | width (sum width / sum abs y) | share alpha_t <= 0 |
|---|---|---|---|---|---|---|---|---|
| natural | deepar | none | 0.967 | 0.968 | – | 0.968 | 1.171 | 0.000 |
| natural | deepar | cqr | 0.931 | 0.932 | – | 0.932 | 1.161 | 0.000 |
| natural | deepar | aci_g0.01 | 0.935 | 0.937 | – | 0.937 | 1.154 | 0.000 |
| natural | deepar | aci_g0.05 | 0.938 | 0.939 | – | 0.939 | 1.128 | 0.000 |
| natural | deepar | aci_g0.1 | 0.935 | 0.933 | – | 0.933 | 1.107 | 0.000 |
| natural | deepar | enbpi_w7 | 0.911 | 0.901 | – | 0.901 | 1.042 | 0.000 |
| natural | deepar | enbpi_w7+aci_g0.01 | 0.907 | 0.897 | – | 0.897 | 1.037 | 0.000 |
| natural | deepar | enbpi_w7+aci_g0.05 | 0.904 | 0.894 | – | 0.894 | 1.036 | 0.000 |
| natural | deepar | enbpi_w7+aci_g0.1 | 0.902 | 0.892 | – | 0.892 | 1.038 | 0.000 |
| natural | linear_qr | none | 0.935 | 0.937 | – | 0.937 | 0.934 | 0.000 |
| natural | linear_qr | cqr | 0.939 | 0.939 | – | 0.939 | 0.974 | 0.000 |
| natural | linear_qr | aci_g0.01 | 0.940 | 0.941 | – | 0.941 | 0.965 | 0.000 |
| natural | linear_qr | aci_g0.05 | 0.937 | 0.936 | – | 0.936 | 0.950 | 0.000 |
| natural | linear_qr | aci_g0.1 | 0.930 | 0.926 | – | 0.926 | 0.947 | 0.001 |
| natural | linear_qr | enbpi_w7 | 0.910 | 0.902 | – | 0.902 | 0.905 | 0.000 |
| natural | linear_qr | enbpi_w7+aci_g0.01 | 0.907 | 0.898 | – | 0.898 | 0.899 | 0.000 |
| natural | linear_qr | enbpi_w7+aci_g0.05 | 0.904 | 0.894 | – | 0.894 | 0.902 | 0.000 |
| natural | linear_qr | enbpi_w7+aci_g0.1 | 0.902 | 0.892 | – | 0.892 | 0.911 | 0.000 |
| shift | deepar | none | 0.962 | 0.960 | 0.942 | 0.967 | 1.329 | 0.000 |
| shift | deepar | cqr | 0.931 | 0.931 | 0.936 | 0.929 | 1.321 | 0.000 |
| shift | deepar | aci_g0.01 | 0.934 | 0.936 | 0.936 | 0.935 | 1.314 | 0.000 |
| shift | deepar | aci_g0.05 | 0.937 | 0.937 | 0.937 | 0.938 | 1.292 | 0.000 |
| shift | deepar | aci_g0.1 | 0.935 | 0.933 | 0.937 | 0.932 | 1.278 | 0.001 |
| shift | deepar | enbpi_w7 | 0.912 | 0.904 | 0.911 | 0.901 | 1.197 | 0.000 |
| shift | deepar | enbpi_w7+aci_g0.01 | 0.909 | 0.900 | 0.909 | 0.897 | 1.191 | 0.000 |
| shift | deepar | enbpi_w7+aci_g0.05 | 0.906 | 0.897 | 0.905 | 0.893 | 1.188 | 0.000 |
| shift | deepar | enbpi_w7+aci_g0.1 | 0.904 | 0.895 | 0.902 | 0.892 | 1.189 | 0.000 |
| shift | linear_qr | none | 0.912 | 0.902 | 0.814 | 0.937 | 0.918 | 0.000 |
| shift | linear_qr | cqr | 0.915 | 0.904 | 0.816 | 0.940 | 0.956 | 0.000 |
| shift | linear_qr | aci_g0.01 | 0.917 | 0.907 | 0.821 | 0.942 | 0.951 | 0.000 |
| shift | linear_qr | aci_g0.05 | 0.918 | 0.908 | 0.839 | 0.936 | 0.958 | 0.000 |
| shift | linear_qr | aci_g0.1 | 0.916 | 0.905 | 0.854 | 0.926 | 0.983 | 0.001 |
| shift | linear_qr | enbpi_w7 | 0.904 | 0.893 | 0.871 | 0.902 | 0.927 | 0.000 |
| shift | linear_qr | enbpi_w7+aci_g0.01 | 0.902 | 0.890 | 0.871 | 0.898 | 0.923 | 0.000 |
| shift | linear_qr | enbpi_w7+aci_g0.05 | 0.901 | 0.890 | 0.879 | 0.894 | 0.931 | 0.000 |
| shift | linear_qr | enbpi_w7+aci_g0.1 | 0.901 | 0.891 | 0.886 | 0.893 | 0.944 | 0.000 |