# Final campaign tables (results/final.jsonl.gz; 5090 records)

Mean log-likelihood per row, nats. Differences are method minus alternative, paired by seed: mean ± standard error. An asterisk marks a paired t-test with p < 0.05 (Holm-adjusted within the dataset's headline family where the comparison belongs to it). Passes to reach a reference: per-seed smallest T in 1, 2, 3, 5, 10, 15, 20 (median; all seeds), and the interval criterion of protocol.md (one-sided 95% lower bound above -0.01). Pass saving: the median over seeds of EM's passes divided by the method's passes to reach it in the same seed, on held-out rows (the paper's table uses the training subsample for the three datasets with one-hot columns).


## Passes to reach exact EM: held-out datasets (held-out rows; training rows in brackets)

| Dataset | K | n | Seeds (method / EM) | EM passes at the conventional stop | Method: passes to reach it, per-seed median | per seed | by the interval criterion | Pass saving | To reach EM at its end (EM passes) |
|---|---|---|---|---|---|---|---|---|---|
| GloVe-100 | 1024 | 1,133,514 | 10 / 10 | 80 | 3 (3) | 3/5/3/3/3/3/3/3/3/3 | 3 (3) | 26x | 5 (310) |
| GloVe-100 | 256 | 1,133,514 | 10 / 10 | 58 | 2 (2) | 2/2/2/2/2/2/2/2/2/2 | 2 (2) | 29x | 2 (303) |
| DEEP 1M | 1024 | 950,000 | 10 / 10 | 94 | 2 (2) | 2/2/2/2/2/2/2/2/2/2 | 2 (2) | 46x | 2 (310) |
| DEEP 1M | 256 | 950,000 | 10 / 10 | 84 | 2 (2) | 2/2/2/2/2/2/2/2/2/2 | 2 (2) | 42x | 2 (310) |
| DEEP 1M | 4096 | 950,000 | 3 / 3 | 110 | 5 (5) | 5/5/5 | 5 (10) | 22x | 5 (110) |
| DEEP 10M | 1024 | 9,950,000 | 3 / 3 | 87 | 2 (2) | 2/2/2 | 2 (2) | 44x | 2 (110) |
| MNIST, PCA-50 | 100 | 50,000 | 10 / 10 | 61 | 2 (2) | 2/2/2/2/2/2/2/2/2/2 | 2 (2) | 30x | 2 (198) |
| MSD, PCA-25 | 50 | 495,129 | 10 / 10 | 50 | 2 (2) | 2/2/5/2/2/2/2/2/2/2 | 2 (2) | 22x | >20 (259) |
| HIGGS (98k) | 150 | 78,024 | 10 / 10 | 85 | 5 (5) | 5/5/5/5/5/10/10/5/15/10 | 10 (10) | 14x | 10 (303) |
| SensIT | 100 | 78,500 | 10 / 10 | 110 | 2 (2) | 2/2/2/2/2/2/2/2/2/2 | 2 (2) | 55x | 2 (310) |
| Household power | 256 | 1,886,698 | 10 / 10 | 100 | 2 (2) | 2/2/2/2/2/2/2/2/2/2 | 2 (2) | 50x | 2 (224) |

## Method minus EM at the conventional stop: held-out datasets (held-out rows)

| Dataset | K | T=1 | T=2 | T=3 | T=5 | T=10 | T=15 | T=20 |
|---|---|---|---|---|---|---|---|---|
| GloVe-100 | 1024 | -0.811 ± 0.014* | -0.150 ± 0.007* | +0.035 ± 0.007* | +0.099 ± 0.005* | +0.155 ± 0.002* | +0.173 ± 0.004* | +0.151 ± 0.004* |
| GloVe-100 | 256 | -0.187 ± 0.008* | +0.090 ± 0.007* | +0.109 ± 0.008* | +0.121 ± 0.006* | +0.121 ± 0.007* | +0.132 ± 0.006* | +0.135 ± 0.007* |
| DEEP 1M | 1024 | -0.497 ± 0.011* | +0.095 ± 0.011* | +0.187 ± 0.009* | +0.218 ± 0.012* | +0.214 ± 0.010* | +0.255 ± 0.010* | +0.273 ± 0.010* |
| DEEP 1M | 256 | -0.359 ± 0.018* | +0.083 ± 0.007* | +0.083 ± 0.012* | +0.075 ± 0.009* | +0.127 ± 0.009* | +0.119 ± 0.010* | +0.136 ± 0.009* |
| DEEP 1M | 4096 |  | -0.390 ± 0.031* |  | +0.115 ± 0.014* | +0.226 ± 0.011* |  |  |
| DEEP 10M | 1024 | -0.089 ± 0.021 | +0.172 ± 0.011* | +0.227 ± 0.019* | +0.208 ± 0.011* | +0.226 ± 0.009* |  |  |
| MNIST, PCA-50 | 100 | -0.426 ± 0.024* | +0.183 ± 0.029* | +0.253 ± 0.030* | +0.257 ± 0.025* | +0.320 ± 0.024* | +0.269 ± 0.028* | +0.284 ± 0.027* |
| MSD, PCA-25 | 50 | -0.076 ± 0.007* | +0.021 ± 0.006* | +0.013 ± 0.007 | +0.029 ± 0.006* | +0.025 ± 0.006* | +0.019 ± 0.005* | +0.027 ± 0.005* |
| HIGGS (98k) | 150 | -12.3 ± 0.3* | -2.12 ± 0.31* | -1.28 ± 0.21* | +0.064 ± 0.274 | +0.662 ± 0.307 | +0.632 ± 0.277* | +1.56 ± 0.18* |
| SensIT | 100 | -5.75 ± 0.25* | +1.13 ± 0.12* | +1.39 ± 0.11* | +1.63 ± 0.11* | +1.80 ± 0.07* | +2.02 ± 0.10* | +1.80 ± 0.13* |
| Household power | 256 | -4.52 ± 0.12* | +0.715 ± 0.094* | +0.775 ± 0.109* | +0.829 ± 0.127* | +0.909 ± 0.082* | +1.13 ± 0.07* | +1.19 ± 0.11* |

## Method minus alternative at equal passes: held-out datasets (held-out rows)

| Dataset | K | Alternative | T=2 | T=5 | T=10 |
|---|---|---|---|---|---|
| GloVe-100 | 1024 | A: e-means (2 passes) + EM steps | +0.170 ± 0.007* | +0.290 ± 0.008* |  |
| GloVe-100 | 1024 | Online EM, best development setting | +0.426 ± 0.008* | +0.522 ± 0.012* | +0.501 ± 0.010* |
| GloVe-100 | 1024 | Online EM, published setting | +0.821 ± 0.010* | +0.820 ± 0.016* | +0.805 ± 0.013* |
| GloVe-100 | 1024 | Incremental EM | +0.701 ± 0.012* | +0.579 ± 0.019* |  |
| GloVe-100 | 1024 | Ours with the size rule | +0.111 ± 0.006* | +0.208 ± 0.006* | +0.165 ± 0.006* |
| GloVe-100 | 1024 | Ours without revival | +0.826 ± 0.011* | +1.07 ± 0.01* | +0.444 ± 0.017* |
| GloVe-100 | 1024 | Ours without the closing step | -0.125 ± 0.005* | +0.005 ± 0.001* | +0.001 ± 0.000* |
| GloVe-100 | 1024 | Control: online EM + size rule | +0.241 ± 0.009* | +0.320 ± 0.006* | +0.323 ± 0.006* |
| GloVe-100 | 256 | A: e-means (2 passes) + EM steps | +0.263 ± 0.006* | +0.195 ± 0.005* |  |
| GloVe-100 | 256 | Online EM, best development setting | +0.385 ± 0.006* | +0.287 ± 0.003* | +0.226 ± 0.006* |
| GloVe-100 | 256 | Online EM, published setting | +1.11 ± 0.02* | +1.00 ± 0.02* | +1.13 ± 0.03* |
| GloVe-100 | 256 | Incremental EM | +0.711 ± 0.019* | +0.404 ± 0.016* |  |
| GloVe-100 | 256 | Ours with the size rule | +0.162 ± 0.010* | +0.133 ± 0.006* | +0.129 ± 0.006* |
| GloVe-100 | 256 | Ours without revival | +0.340 ± 0.027* | +0.140 ± 0.012* | +0.122 ± 0.009* |
| GloVe-100 | 256 | Ours without the closing step | +0.002 ± 0.003 | +0.002 ± 0.000* | +0.001 ± 0.000* |
| GloVe-100 | 256 | Control: online EM + size rule | +0.505 ± 0.030* | +0.371 ± 0.016* | +0.256 ± 0.015* |
| DEEP 1M | 1024 | A: e-means (2 passes) + EM steps | +0.692 ± 0.010* | +0.540 ± 0.012* |  |
| DEEP 1M | 1024 | Online EM, best development setting | +0.767 ± 0.013* | +0.693 ± 0.015* | +0.593 ± 0.009* |
| DEEP 1M | 1024 | Online EM, published setting | +1.02 ± 0.04* | +0.784 ± 0.022* | +0.628 ± 0.013* |
| DEEP 1M | 1024 | Incremental EM | +1.11 ± 0.03* | +0.753 ± 0.016* |  |
| DEEP 1M | 1024 | Ours with the size rule | +0.296 ± 0.009* | +0.263 ± 0.009* | +0.264 ± 0.013* |
| DEEP 1M | 1024 | Ours without revival | +0.874 ± 0.021* | +0.595 ± 0.028* | +0.303 ± 0.024* |
| DEEP 1M | 1024 | Ours without the closing step | -0.001 ± 0.002 | +0.000 ± 0.002 | +0.001 ± 0.001 |
| DEEP 1M | 1024 | Control: online EM + size rule | +0.340 ± 0.026* | +0.291 ± 0.021* | +0.233 ± 0.023* |
| DEEP 1M | 256 | A: e-means (2 passes) + EM steps | +0.609 ± 0.016* | +0.319 ± 0.015* |  |
| DEEP 1M | 256 | Online EM, best development setting | +0.663 ± 0.043* | +0.408 ± 0.020* | +0.352 ± 0.015* |
| DEEP 1M | 256 | Online EM, published setting | +1.18 ± 0.05* | +0.766 ± 0.059* | +0.600 ± 0.049* |
| DEEP 1M | 256 | Incremental EM | +1.20 ± 0.05* | +0.668 ± 0.055* |  |
| DEEP 1M | 256 | Ours with the size rule | +0.154 ± 0.010* | +0.149 ± 0.009* | +0.121 ± 0.011* |
| DEEP 1M | 256 | Ours without revival | +0.220 ± 0.032* | +0.138 ± 0.017* | +0.086 ± 0.007* |
| DEEP 1M | 256 | Ours without the closing step | +0.004 ± 0.005 | -0.001 ± 0.003 | +0.002 ± 0.000* |
| DEEP 1M | 256 | Control: online EM + size rule | +0.398 ± 0.028* | +0.230 ± 0.018* | +0.206 ± 0.018* |
| DEEP 1M | 4096 | A: e-means (2 passes) + EM steps | +0.257 ± 0.018* | +0.441 ± 0.015* |  |
| DEEP 1M | 4096 | Ours with the size rule | -0.082 ± 0.029 | +0.217 ± 0.005* | +0.190 ± 0.014* |
| DEEP 10M | 1024 | A: e-means (2 passes) + EM steps | +0.622 ± 0.011* | +0.406 ± 0.006* |  |
| DEEP 10M | 1024 | Online EM, best development setting | +0.690 ± 0.016* | +0.510 ± 0.006* | +0.428 ± 0.011* |
| DEEP 10M | 1024 | Ours with the size rule | +0.241 ± 0.012* | +0.252 ± 0.006* | +0.268 ± 0.005* |
| MNIST, PCA-50 | 100 | A: e-means (2 passes) + EM steps | +0.938 ± 0.036* | +0.594 ± 0.036* |  |
| MNIST, PCA-50 | 100 | Online EM, best development setting | +0.912 ± 0.044* | +0.812 ± 0.028* | +0.799 ± 0.029* |
| MNIST, PCA-50 | 100 | Online EM, published setting | +0.897 ± 0.061* | +0.735 ± 0.067* | +0.698 ± 0.060* |
| MNIST, PCA-50 | 100 | Incremental EM | +1.18 ± 0.09* | +0.863 ± 0.092* |  |
| MNIST, PCA-50 | 100 | Ours with the size rule | +0.356 ± 0.026* | +0.291 ± 0.032* | +0.202 ± 0.032* |
| MNIST, PCA-50 | 100 | Ours without revival | +0.906 ± 0.083* | +0.824 ± 0.104* | +1.02 ± 0.09* |
| MNIST, PCA-50 | 100 | Ours without the closing step | +0.000 ± 0.004 | +0.004 ± 0.001* | +0.004 ± 0.002 |
| MNIST, PCA-50 | 100 | Control: online EM + size rule | +0.315 ± 0.029* | +0.231 ± 0.042* | +0.248 ± 0.046* |
| MSD, PCA-25 | 50 | A: e-means (2 passes) + EM steps | +0.504 ± 0.013* | +0.193 ± 0.007* |  |
| MSD, PCA-25 | 50 | Online EM, best development setting | +0.305 ± 0.011* | +0.186 ± 0.003* | +0.122 ± 0.007* |
| MSD, PCA-25 | 50 | Online EM, published setting | +0.310 ± 0.017* | +0.198 ± 0.009* | +0.137 ± 0.010* |
| MSD, PCA-25 | 50 | Incremental EM | +0.320 ± 0.015* | +0.160 ± 0.007* |  |
| MSD, PCA-25 | 50 | Ours with the size rule | +0.001 ± 0.004 | +0.002 ± 0.001 | -0.004 ± 0.005 |
| MSD, PCA-25 | 50 | Ours without revival | +0.019 ± 0.005* | +0.012 ± 0.006 | -0.004 ± 0.007 |
| MSD, PCA-25 | 50 | Ours without the closing step | -0.001 ± 0.001 | +0.000 ± 0.000 | +0.000 ± 0.000 |
| MSD, PCA-25 | 50 | Control: online EM + size rule | +0.092 ± 0.006* | +0.053 ± 0.004* | +0.029 ± 0.011 |
| HIGGS (98k) | 150 | A: e-means (2 passes) + EM steps | +16.7 ± 0.2* | +9.51 ± 0.22* |  |
| HIGGS (98k) | 150 | Online EM, best development setting | +4.86 ± 0.16* | +4.58 ± 0.18* | +4.16 ± 0.33* |
| HIGGS (98k) | 150 | Online EM, published setting | +11.4 ± 0.4* | +8.83 ± 0.12* | +6.45 ± 0.21* |
| HIGGS (98k) | 150 | Incremental EM | +5.70 ± 0.29* | +4.02 ± 0.24* |  |
| HIGGS (98k) | 150 | Ours with the size rule | -0.525 ± 0.137* | -1.43 ± 0.20* | -1.19 ± 0.27* |
| HIGGS (98k) | 150 | Ours without revival | +2.06 ± 0.31* | +3.48 ± 0.35* | +3.42 ± 0.26* |
| HIGGS (98k) | 150 | Ours without the closing step | -0.334 ± 0.075* | +0.077 ± 0.016* | +0.194 ± 0.041* |
| HIGGS (98k) | 150 | Control: online EM + size rule | -0.179 ± 0.332 | -0.103 ± 0.105 | -0.515 ± 0.234 |
| SensIT | 100 | A: e-means (2 passes) + EM steps | +71.2 ± 0.3* | +20.5 ± 0.2* |  |
| SensIT | 100 | Online EM, best development setting | +9.98 ± 0.44* | +8.13 ± 0.43* | +7.38 ± 0.43* |
| SensIT | 100 | Online EM, published setting | +15.1 ± 0.4* | +10.0 ± 0.5* | +7.84 ± 0.56* |
| SensIT | 100 | Incremental EM | +14.4 ± 0.5* | +9.21 ± 0.46* |  |
| SensIT | 100 | Ours with the size rule | +1.30 ± 0.10* | +0.704 ± 0.127* | +0.586 ± 0.064* |
| SensIT | 100 | Ours without revival | +7.47 ± 0.53* | +7.44 ± 0.62* | +5.50 ± 0.57* |
| SensIT | 100 | Ours without the closing step | +0.001 ± 0.019 | +0.031 ± 0.003* | +0.006 ± 0.002* |
| SensIT | 100 | Control: online EM + size rule | +1.81 ± 0.31* | +1.55 ± 0.24* | +1.37 ± 0.21* |
| Household power | 256 | A: e-means (2 passes) + EM steps | +12.8 ± 0.1* | +8.26 ± 0.08* |  |
| Household power | 256 | Online EM, best development setting | +6.86 ± 0.10* | +5.47 ± 0.18* | +4.79 ± 0.22* |
| Household power | 256 | Online EM, published setting | +8.59 ± 0.13* | +7.43 ± 0.16* | +6.16 ± 0.29* |
| Household power | 256 | Incremental EM | +7.80 ± 0.13* | +5.62 ± 0.29* |  |
| Household power | 256 | Ours with the size rule | +0.358 ± 0.091* | +0.299 ± 0.080* | +0.200 ± 0.119 |
| Household power | 256 | Ours without revival | +3.46 ± 0.14* | +3.73 ± 0.18* | +2.86 ± 0.18* |
| Household power | 256 | Ours without the closing step | -0.029 ± 0.020 | -0.001 ± 0.002 | +0.001 ± 0.000* |
| Household power | 256 | Control: online EM + size rule | +5.01 ± 0.24* | +2.97 ± 0.24* | +1.66 ± 0.19* |

## EM started from k-means++: held-out datasets (held-out rows)

| Dataset | K | EM, random rows: stop value (passes) | EM, k-means++: stop value (passes) | k-means++ minus random rows, stop | at the end | Method minus EM k-means++ at its stop: T=2 | T=5 | T=10 | Method passes to reach it (per-seed median; criterion) |
|---|---|---|---|---|---|---|---|---|---|
| GloVe-100 | 1024 | -132.00 (80) | -131.93 (72) | +0.078 ± 0.004 | +0.068 ± 0.006 | -0.227 ± 0.006 | +0.021 ± 0.006 | +0.077 ± 0.004 | 5 (5) |
| GloVe-100 | 256 | -134.14 (58) | -134.08 (65) | +0.060 ± 0.008 | +0.048 ± 0.011 | +0.030 ± 0.007 | +0.062 ± 0.007 | +0.061 ± 0.008 | 2 (2) |
| DEEP 1M | 1024 | -106.08 (94) | -106.06 (93) | +0.023 ± 0.011 | +0.017 ± 0.020 | +0.072 ± 0.012 | +0.195 ± 0.012 | +0.191 ± 0.014 | 2 (2) |
| DEEP 1M | 256 | -111.19 (84) | -111.15 (88) | +0.045 ± 0.010 | +0.007 ± 0.007 | +0.038 ± 0.010 | +0.029 ± 0.010 | +0.081 ± 0.011 | 2 (2) |
| DEEP 10M | 1024 | -105.88 (87) | -105.86 (87) | +0.018 ± 0.020 | +0.026 ± 0.018 | +0.154 ± 0.010 | +0.191 ± 0.009 | +0.208 ± 0.013 | 2 (2) |
| MNIST, PCA-50 | 100 | -47.710 (61) | -47.821 (72) | -0.111 ± 0.026 | -0.042 ± 0.049 | +0.294 ± 0.028 | +0.368 ± 0.022 | +0.431 ± 0.020 | 2 (2) |
| MSD, PCA-25 | 50 | -25.798 (50) | -25.800 (63) | -0.002 ± 0.007 | -0.007 ± 0.004 | +0.023 ± 0.004 | +0.031 ± 0.003 | +0.027 ± 0.006 | 2 (2) |
| HIGGS (98k) | 150 | -9.582 (85) | -9.039 (108) | +0.542 ± 0.214 | +0.191 ± 0.175 | -2.66 ± 0.24 | -0.478 ± 0.267 | +0.120 ± 0.217 | 15 (20) |
| SensIT | 100 | 12.885 (110) | 13.074 (116) | +0.189 ± 0.145 | +0.075 ± 0.171 | +0.936 ± 0.108 | +1.44 ± 0.15 | +1.61 ± 0.12 | 2 (2) |
| Household power | 256 | 13.992 (100) | 12.954 (100) | -1.04 ± 0.08 | -0.962 ± 0.196 | +1.75 ± 0.08 | +1.87 ± 0.12 | +1.95 ± 0.09 | 2 (2) |

## Passes to reach exact EM: development datasets (held-out rows; training rows in brackets)

| Dataset | K | n | Seeds (method / EM) | EM passes at the conventional stop | Method: passes to reach it, per-seed median | per seed | by the interval criterion | Pass saving | To reach EM at its end (EM passes) |
|---|---|---|---|---|---|---|---|---|---|
| SIFT 1M | 1024 | 950,000 | 10 / 10 | 110 | 20 (15) | 20/20/20/20/>20/10/20/15/15/15 | 20 (15) | 6x | >20 (310) |
| SIFT 1M | 256 | 950,000 | 10 / 10 | 110 | 10 (20) | >20/10/10/10/>20/10/10/10/>20/10 | 10 (10) | 11x | >20 (310) |
| SIFT 1M | 4096 | 950,000 | 3 / 3 | 110 | 5 (10) | 5/5/5 | 5 (10) | 22x | 5 (110) |
| SIFT, PCA-16 | 1024 | 950,000 | 10 / 10 | 50 | 3 (5) | 3/5/3/3/3/5/5/3/3/3 | 3 (3) | 16x | 15 (310) |
| MSD | 256 | 495,129 | 10 / 10 | 100 | 20 (15) | 5/10/>20/5/>20/15/>20/>20/20/3 | >20 (15) | 5x | >20 (310) |
| Corel | 64 | 47,836 | 10 / 10 | 61 | 5 (10) | >20/2/5/15/5/15/2/>20/3/5 | 10 (5) | 9x | 10 (295) |
| Covertype | 256 | 561,012 | 10 / 10 | 59 | 2 (2) | 2/2/2/2/2/2/2/2/2/2 | 2 (2) | 30x | 2 (201) |
| KDD Cup 99 | 256 | 1,054,974 | 10 / 10 | 52 | 1 (2) | 1/1/1/1/1/1/1/1/1/1 | 1 (2) | 52x | 1 (130) |
| US Census 1990 | 256 | 1,978,492 | 10 / 10 | 42 | 2 (2) | 2/2/2/2/2/2/2/2/2/2 | 2 (2) | 20x | 2 (60) |
| Shuttle | 64 | 38,000 | 10 / 10 | 58 | 2 (2) | 20/2/2/2/2/2/2/2/3/2 | 2 (2) | 27x | 2 (123) |
| Synthetic uneven | 256 | 500,000 | 10 / 10 | 28 | 1 (1) | 1/1/1/1/1/1/1/1/1/1 | 1 (1) | 28x | 1 (262) |
| Synthetic uneven, overlapping | 256 | 500,000 | 10 / 10 | 28 | 2 (2) | 2/2/2/1/1/2/1/2/2/1 | 2 (2) | 16x | 2 (265) |

## Method minus EM at the conventional stop: development datasets (held-out rows)

| Dataset | K | T=1 | T=2 | T=3 | T=5 | T=10 | T=15 | T=20 |
|---|---|---|---|---|---|---|---|---|
| SIFT 1M | 1024 | -4.23 ± 0.04* | -0.795 ± 0.027* | -0.464 ± 0.021* | -0.219 ± 0.019* | -0.076 ± 0.019* | -0.029 ± 0.022 | +0.074 ± 0.022* |
| SIFT 1M | 256 | -5.13 ± 0.04* | -0.472 ± 0.017* | -0.308 ± 0.016* | -0.161 ± 0.027* | +0.046 ± 0.025 | -0.017 ± 0.025 | +0.052 ± 0.029 |
| SIFT 1M | 4096 |  | -0.374 ± 0.037* |  | +0.303 ± 0.021* | +0.570 ± 0.088* |  |  |
| SIFT, PCA-16 | 1024 | -0.109 ± 0.006* | -0.019 ± 0.002* | +0.002 ± 0.002 | +0.016 ± 0.001* | +0.029 ± 0.001* | +0.035 ± 0.001* | +0.038 ± 0.001* |
| MSD | 256 | -0.442 ± 0.015* | -0.085 ± 0.015* | -0.047 ± 0.014* | -0.017 ± 0.016 | -0.033 ± 0.017 | -0.012 ± 0.017 | +0.008 ± 0.013 |
| Corel | 64 | -0.145 ± 0.013* | -0.031 ± 0.012 | -0.021 ± 0.010 | +0.002 ± 0.010 | +0.016 ± 0.013 | +0.027 ± 0.011* | +0.031 ± 0.011* |
| Covertype | 256 | -12.7 ± 0.6* | +0.548 ± 0.067* | +0.567 ± 0.057* | +0.588 ± 0.057* | +0.559 ± 0.057* | +0.578 ± 0.055* | +0.587 ± 0.059* |
| KDD Cup 99 | 256 | +12366.7 ± 6273.5 | +12422.9 ± 6273.3 | +12414.7 ± 6275.2 | +9530.1 ± 7189.9 | +12424.6 ± 6273.2 | +11027.0 ± 5690.5 | +12414.8 ± 6268.7 |
| US Census 1990 | 256 | -50.5 ± 0.5* | +21.2 ± 0.4* | +19.6 ± 0.4* | +5.06 ± 15.54 | +19.5 ± 0.4* | +19.0 ± 0.4* | +19.0 ± 0.4* |
| Shuttle | 64 | -3.14 ± 0.12* | +0.321 ± 0.162 | +0.553 ± 0.166* | +0.846 ± 0.179* | +0.910 ± 0.142* | +0.982 ± 0.154* | +1.04 ± 0.12* |
| Synthetic uneven | 256 | +0.758 ± 0.035* | +1.09 ± 0.08* | +1.40 ± 0.12* | +2.03 ± 0.04* | +2.06 ± 0.04* | +2.06 ± 0.04* | +2.06 ± 0.04* |
| Synthetic uneven, overlapping | 256 | +0.005 ± 0.009 | +0.067 ± 0.009* | +0.098 ± 0.010* | +0.260 ± 0.012* | +0.420 ± 0.020* | +0.399 ± 0.016* | +0.397 ± 0.017* |

## Method minus alternative at equal passes: development datasets (held-out rows)

| Dataset | K | Alternative | T=2 | T=5 | T=10 |
|---|---|---|---|---|---|
| SIFT 1M | 1024 | A: e-means (2 passes) + EM steps | +17.8 ± 0.0* | +6.50 ± 0.02* |  |
| SIFT 1M | 1024 | Online EM, best development setting | +1.66 ± 0.03* | +1.20 ± 0.04* | +0.908 ± 0.036* |
| SIFT 1M | 1024 | Online EM, published setting | +4.37 ± 0.07* | +2.82 ± 0.05* | +1.91 ± 0.02* |
| SIFT 1M | 1024 | Incremental EM | +4.16 ± 0.09* | +2.07 ± 0.06* |  |
| SIFT 1M | 1024 | Ours with the size rule | +0.335 ± 0.022* | +0.235 ± 0.023* | +0.015 ± 0.013 |
| SIFT 1M | 1024 | Ours without revival | +1.87 ± 0.04* | +2.59 ± 0.04* | +0.223 ± 0.030* |
| SIFT 1M | 1024 | Ours without the closing step | -0.097 ± 0.007* | +0.005 ± 0.001* | +0.007 ± 0.000* |
| SIFT 1M | 1024 | Control: online EM + size rule | +0.159 ± 0.039* | +0.201 ± 0.027* | +0.134 ± 0.021* |
| SIFT 1M | 256 | A: e-means (2 passes) + EM steps | +15.9 ± 0.0* | +6.33 ± 0.04* |  |
| SIFT 1M | 256 | Online EM, best development setting | +2.56 ± 0.04* | +1.55 ± 0.03* | +1.12 ± 0.02* |
| SIFT 1M | 256 | Online EM, published setting | +5.40 ± 0.04* | +3.38 ± 0.02* | +2.42 ± 0.03* |
| SIFT 1M | 256 | Incremental EM | +5.27 ± 0.03* | +2.43 ± 0.03* |  |
| SIFT 1M | 256 | Ours with the size rule | +0.170 ± 0.023* | +0.067 ± 0.009* | +0.038 ± 0.013* |
| SIFT 1M | 256 | Ours without revival | +1.03 ± 0.04* | +0.073 ± 0.011* | +0.067 ± 0.017* |
| SIFT 1M | 256 | Ours without the closing step | -0.043 ± 0.008* | +0.002 ± 0.001 | +0.005 ± 0.001* |
| SIFT 1M | 256 | Control: online EM + size rule | +0.798 ± 0.027* | +0.409 ± 0.047* | +0.372 ± 0.047* |
| SIFT 1M | 4096 | A: e-means (2 passes) + EM steps | +18.3 ± 0.0* | +6.14 ± 0.02* |  |
| SIFT 1M | 4096 | Ours with the size rule | +0.705 ± 0.060* | +0.412 ± 0.014* | +0.371 ± 0.034* |
| SIFT, PCA-16 | 1024 | A: e-means (2 passes) + EM steps | +0.222 ± 0.002* | +0.104 ± 0.001* |  |
| SIFT, PCA-16 | 1024 | Online EM, best development setting | +0.102 ± 0.002* | +0.087 ± 0.002* | +0.074 ± 0.001* |
| SIFT, PCA-16 | 1024 | Online EM, published setting | +0.200 ± 0.003* | +0.149 ± 0.004* | +0.122 ± 0.004* |
| SIFT, PCA-16 | 1024 | Incremental EM | +0.210 ± 0.003* | +0.128 ± 0.004* |  |
| SIFT, PCA-16 | 1024 | Ours with the size rule | +0.005 ± 0.001* | +0.005 ± 0.001* | +0.004 ± 0.001* |
| SIFT, PCA-16 | 1024 | Ours without revival | +0.009 ± 0.002* | +0.005 ± 0.001* | +0.008 ± 0.000* |
| SIFT, PCA-16 | 1024 | Ours without the closing step | -0.006 ± 0.001* | +0.000 ± 0.000 | +0.001 ± 0.000* |
| SIFT, PCA-16 | 1024 | Control: online EM + size rule | +0.044 ± 0.002* | +0.043 ± 0.002* | +0.041 ± 0.001* |
| MSD | 256 | A: e-means (2 passes) + EM steps | +2.47 ± 0.02* | +0.766 ± 0.019* |  |
| MSD | 256 | Online EM, best development setting | +1.03 ± 0.02* | +1.02 ± 0.02* | +0.857 ± 0.025* |
| MSD | 256 | Online EM, published setting | +0.757 ± 0.025* | +0.560 ± 0.011* | +0.408 ± 0.032* |
| MSD | 256 | Incremental EM | +0.813 ± 0.016* | +0.526 ± 0.006* |  |
| MSD | 256 | Ours with the size rule | -0.004 ± 0.013 | +0.020 ± 0.012 | +0.015 ± 0.014 |
| MSD | 256 | Ours without revival | +0.653 ± 0.022* | +0.316 ± 0.018* | +0.125 ± 0.022* |
| MSD | 256 | Ours without the closing step | +0.008 ± 0.002* | +0.001 ± 0.001 | +0.000 ± 0.000 |
| MSD | 256 | Control: online EM + size rule | +0.319 ± 0.019* | +0.202 ± 0.017* | +0.083 ± 0.019* |
| Corel | 64 | A: e-means (2 passes) + EM steps | +1.37 ± 0.02* | +0.404 ± 0.016* |  |
| Corel | 64 | Online EM, best development setting | +0.174 ± 0.010* | +0.127 ± 0.012* | +0.107 ± 0.011* |
| Corel | 64 | Online EM, published setting | +0.298 ± 0.020* | +0.207 ± 0.019* | +0.157 ± 0.013* |
| Corel | 64 | Incremental EM | +0.353 ± 0.021* | +0.188 ± 0.025* |  |
| Corel | 64 | Ours with the size rule | +0.047 ± 0.011* | +0.024 ± 0.008 | +0.024 ± 0.009 |
| Corel | 64 | Ours without revival | +0.107 ± 0.021* | +0.059 ± 0.014* | +0.025 ± 0.018 |
| Corel | 64 | Ours without the closing step | +0.005 ± 0.001* | +0.002 ± 0.001 | +0.003 ± 0.000* |
| Corel | 64 | Control: online EM + size rule | +0.128 ± 0.017* | +0.100 ± 0.012* | +0.080 ± 0.011* |
| Covertype | 256 | A: e-means (2 passes) + EM steps | +2.59 ± 0.09* | +1.13 ± 0.06* |  |
| Covertype | 256 | Online EM, best development setting | +6.27 ± 0.35* | +4.51 ± 0.28* | +4.08 ± 0.23* |
| Covertype | 256 | Online EM, published setting | +12.6 ± 0.5* | +7.67 ± 0.62* | +5.63 ± 0.63* |
| Covertype | 256 | Incremental EM | +2.38 ± 0.07* | +1.37 ± 0.07* |  |
| Covertype | 256 | Ours with the size rule | +123.6 ± 122.8 | +0.773 ± 0.080* | +0.786 ± 0.057* |
| Covertype | 256 | Ours without revival | +3.16 ± 0.23* | +1.95 ± 0.12* | +1.86 ± 0.12* |
| Covertype | 256 | Ours without the closing step | -0.029 ± 0.009* | -0.008 ± 0.004 | -0.002 ± 0.003 |
| Covertype | 256 | Control: online EM + size rule | +1.09 ± 0.05* | +0.698 ± 0.023* | +0.580 ± 0.028* |
| KDD Cup 99 | 256 | A: e-means (2 passes) + EM steps | +12196.5 ± 5450.0 | +19122.8 ± 6071.8 |  |
| KDD Cup 99 | 256 | Online EM, best development setting | +4273.2 ± 4230.0 | +1491.8 ± 5002.0 | +4236.0 ± 4073.2 |
| KDD Cup 99 | 256 | Online EM, published setting | +67.7 ± 4.9* | -5655.8 ± 3997.9 | +2597.5 ± 2272.9 |
| KDD Cup 99 | 256 | Incremental EM | +7180.1 ± 7166.5 | +935.8 ± 8956.9 |  |
| KDD Cup 99 | 256 | Ours with the size rule | +3.88 ± 0.29* | -2890.4 ± 2102.0 | +3.50 ± 0.16* |
| KDD Cup 99 | 256 | Ours without revival | +18908.6 ± 9637.6 | +4763.8 ± 10854.7 | +14065.4 ± 9047.6 |
| KDD Cup 99 | 256 | Ours without the closing step | -0.268 ± 0.103 | -1661.9 ± 1664.3 | +0.002 ± 0.008 |
| KDD Cup 99 | 256 | Control: online EM + size rule | +6.45 ± 0.40* | -5783.2 ± 3961.8 | +4.75 ± 0.33* |
| US Census 1990 | 256 | A: e-means (2 passes) + EM steps | +110.7 ± 0.6* | +19.8 ± 15.4 |  |
| US Census 1990 | 256 | Online EM, best development setting | +40.0 ± 0.5* | +14.9 ± 15.3 | +26.4 ± 0.6* |
| US Census 1990 | 256 | Online EM, published setting | +66.3 ± 0.7* | +42.1 ± 1.8* | +31.2 ± 1.5* |
| US Census 1990 | 256 | Incremental EM | +25.5 ± 0.5* | +15.6 ± 0.8* |  |
| US Census 1990 | 256 | Ours with the size rule | +3.44 ± 0.21* | -10.9 ± 15.5 | +4.86 ± 0.22* |
| US Census 1990 | 256 | Ours without revival | +87.9 ± 75.9 | +10.8 ± 1.0* | +100.8 ± 90.0 |
| US Census 1990 | 256 | Ours without the closing step | +1.52 ± 1.67 | -0.025 ± 0.009 | +0.031 ± 0.009* |
| US Census 1990 | 256 | Control: online EM + size rule | +11.2 ± 0.4* | +5.70 ± 0.45* | +4.04 ± 0.23* |
| Shuttle | 64 | A: e-means (2 passes) + EM steps | +5.35 ± 0.09* | +3.69 ± 0.16* |  |
| Shuttle | 64 | Online EM, best development setting | +3.08 ± 0.06* | +2.09 ± 0.12* | +1.54 ± 0.09* |
| Shuttle | 64 | Online EM, published setting | +5.16 ± 0.12* | +4.28 ± 0.21* | +3.06 ± 0.16* |
| Shuttle | 64 | Incremental EM | +4.40 ± 0.12* | +2.27 ± 0.11* |  |
| Shuttle | 64 | Ours with the size rule | +0.062 ± 0.110 | -0.051 ± 0.113 | -0.068 ± 0.142 |
| Shuttle | 64 | Ours without revival | +0.698 ± 0.272 | +0.216 ± 0.207 | +0.217 ± 0.147 |
| Shuttle | 64 | Ours without the closing step | -0.049 ± 0.004* | +0.008 ± 0.001* | -0.002 ± 0.009 |
| Shuttle | 64 | Control: online EM + size rule | +0.968 ± 0.211* | +0.687 ± 0.080* | +0.382 ± 0.101* |
| Synthetic uneven | 256 | A: e-means (2 passes) + EM steps | +1.38 ± 0.09* | +2.10 ± 0.04* |  |
| Synthetic uneven | 256 | Online EM, best development setting | +1.34 ± 0.09* | +2.26 ± 0.05* | +2.27 ± 0.05* |
| Synthetic uneven | 256 | Online EM, published setting | +1.32 ± 0.12* | +2.26 ± 0.08* | +2.27 ± 0.09* |
| Synthetic uneven | 256 | Incremental EM | +1.40 ± 0.13* | +2.32 ± 0.10* |  |
| Synthetic uneven | 256 | Ours with the size rule | +1.19 ± 0.10* | +2.13 ± 0.05* | +2.13 ± 0.05* |
| Synthetic uneven | 256 | Ours without revival | +1.26 ± 0.13* | +2.18 ± 0.08* | +2.20 ± 0.11* |
| Synthetic uneven | 256 | Ours without the closing step | -0.145 ± 0.058 | -0.019 ± 0.016 | -0.001 ± 0.001 |
| Synthetic uneven | 256 | Control: online EM + size rule | +1.31 ± 0.11* | +2.28 ± 0.08* | +2.31 ± 0.08* |
| Synthetic uneven, overlapping | 256 | A: e-means (2 passes) + EM steps | +0.229 ± 0.011* | +0.261 ± 0.009* |  |
| Synthetic uneven, overlapping | 256 | Online EM, best development setting | +0.126 ± 0.010* | +0.292 ± 0.010* | +0.439 ± 0.015* |
| Synthetic uneven, overlapping | 256 | Online EM, published setting | +0.180 ± 0.017* | +0.326 ± 0.024* | +0.487 ± 0.025* |
| Synthetic uneven, overlapping | 256 | Incremental EM | +0.204 ± 0.014* | +0.334 ± 0.027* |  |
| Synthetic uneven, overlapping | 256 | Ours with the size rule | +0.143 ± 0.006* | +0.287 ± 0.009* | +0.438 ± 0.021* |
| Synthetic uneven, overlapping | 256 | Ours without revival | +0.173 ± 0.010* | +0.286 ± 0.014* | +0.458 ± 0.027* |
| Synthetic uneven, overlapping | 256 | Ours without the closing step | -0.029 ± 0.004* | -0.006 ± 0.004 | -0.001 ± 0.001 |
| Synthetic uneven, overlapping | 256 | Control: online EM + size rule | +0.185 ± 0.012* | +0.366 ± 0.014* | +0.533 ± 0.019* |

## EM started from k-means++: development datasets (held-out rows)

| Dataset | K | EM, random rows: stop value (passes) | EM, k-means++: stop value (passes) | k-means++ minus random rows, stop | at the end | Method minus EM k-means++ at its stop: T=2 | T=5 | T=10 | Method passes to reach it (per-seed median; criterion) |
|---|---|---|---|---|---|---|---|---|---|
| SIFT 1M | 1024 | -91.854 (110) | -91.875 (118) | -0.022 ± 0.025 | -0.051 ± 0.023 | -0.773 ± 0.025 | -0.197 ± 0.025 | -0.055 ± 0.021 | 15 (20) |
| SIFT 1M | 256 | -105.31 (110) | -105.27 (117) | +0.041 ± 0.024 | +0.030 ± 0.028 | -0.513 ± 0.024 | -0.201 ± 0.037 | +0.006 ± 0.034 | >20 (>20) |
| SIFT, PCA-16 | 1024 | -17.902 (50) | -17.899 (58) | +0.003 ± 0.001 | +0.001 ± 0.001 | -0.022 ± 0.002 | +0.013 ± 0.001 | +0.026 ± 0.002 | 5 (3) |
| MSD | 256 | -85.551 (100) | -85.561 (117) | -0.010 ± 0.017 | +0.001 ± 0.023 | -0.075 ± 0.012 | -0.007 ± 0.011 | -0.023 ± 0.009 | 15 (20) |
| Corel | 64 | 0.608 (61) | 0.574 (68) | -0.034 ± 0.010 | +0.006 ± 0.008 | +0.004 ± 0.015 | +0.036 ± 0.014 | +0.051 ± 0.016 | 5 (5) |
| Covertype | 256 | 251.83 (59) | 252.28 (60) | +0.457 ± 0.060 | +0.392 ± 0.064 | +0.091 ± 0.022 | +0.132 ± 0.019 | +0.102 ± 0.011 | 2 (2) |
| KDD Cup 99 | 256 | -11737 (52) | -39249 (52) | -27512.1 ± 6273.2 | -23404.2 ± 10058.9 | +39935.0 ± 0.7 | +37042.2 ± 2102.3 | +39936.7 ± 0.8 | 1 (1) |
| US Census 1990 | 256 | 200.73 (42) | 165.77 (49) | -35.0 ± 35.1 | +0.209 ± 0.800 | +56.2 ± 35.1 | +40.0 ± 39.9 | +54.5 ± 35.1 | 2 (>20) |
| Shuttle | 64 | 10.965 (58) | 8.679 (64) | -2.29 ± 0.18 | -2.18 ± 0.26 | +2.61 ± 0.11 | +3.13 ± 0.21 | +3.20 ± 0.15 | 2 (2) |
| Synthetic uneven | 256 | -20.017 (28) | -18.648 (28) | +1.37 ± 0.04 | +1.40 ± 0.08 | -0.279 ± 0.075 | +0.664 ± 0.027 | +0.687 ± 0.017 | 3 (5) |
| Synthetic uneven, overlapping | 256 | -35.429 (28) | -35.329 (37) | +0.099 ± 0.015 | +0.113 ± 0.025 | -0.032 ± 0.017 | +0.161 ± 0.016 | +0.321 ± 0.020 | 5 (5) |
