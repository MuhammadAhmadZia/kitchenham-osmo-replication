# Results Summary: Vendor Estimates Versus Machine Learning in Offshore Software Maintenance Outsourcing

Data: Kitchenham et al. (2002) CSC dataset, 145 projects, SHA-256 `0832342b248418cca324cebe77d86d2f90ae223c1119af9360783bdbad0b2ac0`. Seed 42; repeats use seeds 42, 43, 44, 45, 46. Library versions are in `environment.json`.

Metrics: MdMRE is the median magnitude of relative error; Pred(25) is the share of projects within 25% of actual effort; SA is standardized accuracy against random guessing (Shepperd and MacDonell 2012). Log error is log(predicted / actual).

## RQ1. Vendor Accuracy

| Group | n | MdMRE (95% CI) | Pred(25) % (95% CI) | Median log bias | % underestimated |
|---|---|---|---|---|---|
| All projects | 145 | 0.167 (0.115 to 0.223) | 62.1 (54.5 to 69.7) | +0.027 | 33.8 |
| Type D | 52 | 0.128 (0.072 to 0.257) | 61.5 (48.1 to 75.0) | +0.006 | 34.6 |
| Type P | 75 | 0.185 (0.132 to 0.246) | 61.3 (50.7 to 72.0) | +0.034 | 32.0 |
| Type Other | 18 | 0.172 (0.045 to 0.310) | 66.7 (44.4 to 88.9) | +0.030 | 38.9 |
| Method EO | 105 | 0.140 (0.072 to 0.222) | 65.7 (56.2 to 75.2) | +0.025 | 34.3 |
| Method A | 34 | 0.233 (0.129 to 0.319) | 50.0 (32.4 to 67.6) | +0.029 | 35.3 |
| Method Other | 6 | 0.182 (0.006 to 0.509) | 66.7 (33.3 to 100.0) | +0.061 | 16.7 |
| Client 2 | 116 | 0.160 (0.113 to 0.225) | 62.9 (54.3 to 71.6) | +0.009 | 37.1 |
| Client others | 29 | 0.167 (0.037 to 0.368) | 58.6 (41.4 to 75.9) | +0.058 | 20.7 |
| Year 1994 | 12 | 0.061 (0.005 to 0.224) | 75.0 (50.0 to 100.0) | +0.003 | 33.3 |
| Year 1995 | 36 | 0.141 (0.051 to 0.248) | 66.7 (52.8 to 80.6) | +0.006 | 36.1 |
| Year 1996 | 39 | 0.215 (0.087 to 0.266) | 56.4 (41.0 to 71.8) | +0.010 | 38.5 |
| Year 1997 | 48 | 0.194 (0.113 to 0.271) | 62.5 (47.9 to 77.1) | +0.095 | 27.1 |
| Year 1998 | 10 | 0.216 (0.049 to 0.463) | 50.0 (20.0 to 80.0) | +0.146 | 40.0 |

Correlation of log first estimate with log effort: 0.932.

- Kruskal-Wallis |log ratio| by type (D,P,Other): statistic 0.447, p = 0.800
- Kruskal-Wallis |log ratio| by method (EO,A,Other): statistic 2.975, p = 0.226
- Spearman |log ratio| vs start date: statistic 0.073, p = 0.384

**Answer.** The vendor's first estimate has MdMRE 0.167 and Pred(25) 62.1% with almost no bias (median log bias +0.027). Differences by type, method and year are not statistically significant (all p > 0.2).

## RQ2. Machine Learning Versus the Vendor (Time-Ordered, 108 Test Projects)

| Model [feature set] | MdMRE | Pred(25) % | Mean abs log error | SA % | Holm p vs vendor | Rank-biserial (paired) | MdMRE difference vs vendor (95% CI) |
|---|---|---|---|---|---|---|---|
| Vendor | 0.178 | 61.1 | 0.244 | 79.9 |  |  |  |
| Vendor bias-corrected | 0.191 | 62.0 | 0.242 | 79.8 | 0.588 | -0.116 (small) | +0.013 (-0.017 to +0.020) |
| Median productivity | 0.361 | 38.9 | 0.557 | 56.8 | 3.33e-07 | +0.612 (large) | +0.183 (+0.066 to +0.291) |
| OLS [S] | 0.411 | 31.5 | 0.598 | 56.5 | 2.99e-07 | +0.619 (large) | +0.234 (+0.150 to +0.303) |
| Huber [S] | 0.374 | 34.3 | 0.564 | 59.3 | 6.98e-07 | +0.591 (large) | +0.196 (+0.104 to +0.268) |
| kNN1 [S] | 0.518 | 31.5 | 0.755 | 42.6 | 1.08e-09 | +0.730 (large) | +0.340 (+0.231 to +0.435) |
| kNN3 [S] | 0.469 | 27.8 | 0.653 | 52.4 | 5e-09 | +0.703 (large) | +0.291 (+0.143 to +0.408) |
| kNN5 [S] | 0.445 | 34.3 | 0.615 | 52.4 | 8.6e-08 | +0.650 (large) | +0.267 (+0.152 to +0.373) |
| CART [S] | 0.388 | 36.1 | 0.556 | 59.1 | 2.14e-07 | +0.627 (large) | +0.210 (+0.101 to +0.328) |
| RF [S] | 0.376 | 31.5 | 0.514 | 60.4 | 2.99e-07 | +0.619 (large) | +0.198 (+0.080 to +0.297) |
| LightGBM [S] | 0.401 | 30.6 | 0.574 | 58.0 | 1.62e-07 | +0.635 (large) | +0.223 (+0.136 to +0.310) |
| OLS [S+D] | 0.391 | 32.4 | 0.535 | 60.2 | 2.99e-07 | +0.618 (large) | +0.214 (+0.100 to +0.285) |
| Huber [S+D] | 0.370 | 38.0 | 0.521 | 62.5 | 6.85e-07 | +0.594 (large) | +0.192 (+0.100 to +0.271) |
| kNN1 [S+D] | 0.532 | 25.0 | 0.716 | 47.9 | 1.6e-11 | +0.798 (large) | +0.355 (+0.273 to +0.454) |
| kNN3 [S+D] | 0.462 | 27.8 | 0.650 | 51.9 | 1.69e-09 | +0.722 (large) | +0.284 (+0.171 to +0.387) |
| kNN5 [S+D] | 0.448 | 26.9 | 0.602 | 53.5 | 7.02e-09 | +0.696 (large) | +0.270 (+0.135 to +0.346) |
| CART [S+D] | 0.445 | 33.3 | 0.557 | 57.3 | 6.81e-09 | +0.697 (large) | +0.267 (+0.134 to +0.343) |
| RF [S+D] | 0.325 | 34.3 | 0.488 | 62.1 | 1.46e-07 | +0.638 (large) | +0.147 (+0.068 to +0.257) |
| LightGBM [S+D] | 0.413 | 25.0 | 0.569 | 58.0 | 1.03e-09 | +0.732 (large) | +0.235 (+0.162 to +0.303) |
| OLS [H] | 0.212 | 56.5 | 0.285 | 77.2 | 0.269 | +0.203 (small) | +0.034 (-0.045 to +0.093) |
| Huber [H] | 0.187 | 63.9 | 0.251 | 79.5 | 0.823 | +0.025 (negligible) | +0.009 (-0.064 to +0.056) |
| kNN1 [H] | 0.407 | 36.1 | 0.561 | 56.1 | 1.09e-07 | +0.645 (large) | +0.229 (+0.100 to +0.355) |
| kNN3 [H] | 0.392 | 33.3 | 0.514 | 61.5 | 1.88e-07 | +0.631 (large) | +0.214 (+0.109 to +0.294) |
| kNN5 [H] | 0.395 | 31.5 | 0.491 | 61.3 | 3.33e-07 | +0.612 (large) | +0.217 (+0.105 to +0.270) |
| CART [H] | 0.214 | 56.5 | 0.296 | 73.2 | 0.0624 | +0.277 (small) | +0.036 (-0.036 to +0.102) |
| RF [H] | 0.201 | 64.8 | 0.253 | 78.3 | 0.465 | +0.158 (small) | +0.023 (-0.041 to +0.065) |
| LightGBM [H] | 0.242 | 51.9 | 0.299 | 75.2 | 0.0259 | +0.316 (medium) | +0.064 (-0.019 to +0.135) |

Holm correction covers all 26 comparisons with the vendor in this table. Positive rank-biserial means the model's absolute log errors are larger than the vendor's on the same projects. SA uses the exact expected MAE of random guessing from past projects; its effect size uses 1,000 Monte Carlo runs. Cliff's delta (unpaired) is kept in T3 for reference.

Hyperparameter sensitivity (best configuration per family, chosen with hindsight on the test set, so optimistic):

- Huber [H]: 4 configurations, MdMRE 0.162 to 0.199; best {"epsilon": 1.1}: MdMRE 0.162, Wilcoxon p vs vendor 0.773, rank-biserial +0.032, MdMRE difference CI -0.072 to +0.033
- Huber [S+D]: 4 configurations, MdMRE 0.358 to 0.409; best {"epsilon": 1.75}: MdMRE 0.358, Wilcoxon p vs vendor 5.79e-08, rank-biserial +0.601, MdMRE difference CI +0.101 to +0.268
- LightGBM [H]: 9 configurations, MdMRE 0.202 to 0.273; best {"num_leaves": 3, "learning_rate": 0.05}: MdMRE 0.202, Wilcoxon p vs vendor 0.0833, rank-biserial +0.192, MdMRE difference CI -0.038 to +0.079
- LightGBM [S+D]: 9 configurations, MdMRE 0.383 to 0.464; best {"num_leaves": 7, "learning_rate": 0.03}: MdMRE 0.383, Wilcoxon p vs vendor 4.98e-11, rank-biserial +0.729, MdMRE difference CI +0.135 to +0.289
- RF [H]: 6 configurations, MdMRE 0.193 to 0.232; best {"min_samples_leaf": 1, "max_features": 0.33}: MdMRE 0.193, Wilcoxon p vs vendor 0.00739, rank-biserial +0.297, MdMRE difference CI -0.046 to +0.078
- RF [S+D]: 6 configurations, MdMRE 0.325 to 0.419; best {"min_samples_leaf": 3, "max_features": 1.0}: MdMRE 0.325, Wilcoxon p vs vendor 8.6e-09, rank-biserial +0.638, MdMRE difference CI +0.068 to +0.257

Seed spread (5 seeds):

- LightGBM [H]: MdMRE 0.242 (SD 0.000, range 0.242 to 0.242); Pred(25) 51.9 to 51.9%
- LightGBM [S+D]: MdMRE 0.413 (SD 0.000, range 0.413 to 0.413); Pred(25) 25.0 to 25.0%
- RF [H]: MdMRE 0.194 (SD 0.007, range 0.183 to 0.201); Pred(25) 62.0 to 64.8%
- RF [S+D]: MdMRE 0.324 (SD 0.004, range 0.318 to 0.328); Pred(25) 34.3 to 37.0%

Random 10-fold CV (5 repeats, all 145 projects) versus time-ordered:

| Model [set] | Random CV MdMRE (SD) | Time-ordered MdMRE | Gap |
|---|---|---|---|
| OLS [S+D] | 0.386 (0.004) | 0.391 | +0.006 |
| Huber [S+D] | 0.370 (0.012) | 0.370 | +0.001 |
| kNN1 [S+D] | 0.501 (0.019) | 0.532 | +0.031 |
| kNN3 [S+D] | 0.394 (0.012) | 0.462 | +0.068 |
| kNN5 [S+D] | 0.348 (0.019) | 0.448 | +0.100 |
| CART [S+D] | 0.411 (0.034) | 0.445 | +0.033 |
| RF [S+D] | 0.334 (0.010) | 0.325 | -0.009 |
| LightGBM [S+D] | 0.363 (0.032) | 0.413 | +0.049 |
| OLS [H] | 0.164 (0.005) | 0.212 | +0.048 |
| Huber [H] | 0.166 (0.005) | 0.187 | +0.021 |
| kNN1 [H] | 0.340 (0.007) | 0.407 | +0.067 |
| kNN3 [H] | 0.269 (0.011) | 0.392 | +0.123 |
| kNN5 [H] | 0.258 (0.012) | 0.395 | +0.136 |
| CART [H] | 0.241 (0.025) | 0.214 | -0.027 |
| RF [H] | 0.202 (0.008) | 0.201 | -0.002 |
| LightGBM [H] | 0.224 (0.022) | 0.242 | +0.018 |
| Vendor [baseline] | 0.167 (0.000) | 0.178 | +0.011 |

Sensitivity checks (MdMRE; Wilcoxon p vs vendor, unadjusted):

| Scenario | Vendor | Bias-corrected vendor | RF [S+D] | Huber [H] | RF [H] |
|---|---|---|---|---|---|
| moving window last 20 (n 108) | 0.178 | 0.172 (p 0.55) | 0.378 (p 5.4e-10) | 0.201 (p 0.12) | 0.229 (p 0.0013) |
| moving window last 30 (n 108) | 0.178 | 0.179 (p 0.92) | 0.363 (p 1.1e-09) | 0.196 (p 0.27) | 0.228 (p 0.01) |
| moving window last 40 (n 108) | 0.178 | 0.185 (p 0.56) | 0.365 (p 1e-10) | 0.185 (p 0.51) | 0.196 (p 0.069) |
| excluding largest project (n 108) | 0.178 | 0.188 (p 0.25) | 0.326 (p 1.2e-08) | 0.192 (p 0.75) | 0.197 (p 0.24) |
| client 2 only (n 81) | 0.203 | 0.196 (p 0.91) | 0.285 (p 8.9e-05) | 0.173 (p 0.73) | 0.179 (p 0.92) |

**Answer.** No model beats the vendor: the best size-based model (RF [S+D], MdMRE 0.325) is significantly worse than the vendor (0.178), and the best hybrid (Huber [H], 0.187) shows no detectable difference (Holm p 0.82; MdMRE difference CI -0.064 to +0.056). No detectable difference is not equivalence: see the margin check below.
 On all 145 projects random CV gives the OLS hybrid 0.164 against the vendor's 0.167, but scored on the same 108 test projects it gives 0.180 against 0.178, so the apparent win came mostly from the different set of projects scored. Time-ordered, the OLS hybrid reaches 0.212.

Random CV and time order on the same 108 test projects (T10). Size-matched: random training sets of the same size as the time-ordered ones, drawn from past and future projects (mean of 5 repeats, SD in brackets).

| Model [set] | Random CV, all 145 | Random CV, same 108 | Size-matched random, 108 | Time-ordered, 108 |
|---|---|---|---|---|
| Vendor [baseline] | 0.167 | 0.178 |  | 0.178 |
| OLS [S+D] | 0.386 | 0.378 | 0.396 (0.026) | 0.391 |
| Huber [S+D] | 0.370 | 0.357 | 0.404 (0.023) | 0.370 |
| kNN1 [S+D] | 0.501 | 0.482 | 0.513 (0.043) | 0.532 |
| kNN3 [S+D] | 0.394 | 0.378 | 0.417 (0.036) | 0.462 |
| kNN5 [S+D] | 0.348 | 0.331 | 0.398 (0.021) | 0.448 |
| CART [S+D] | 0.411 | 0.390 | 0.419 (0.013) | 0.445 |
| RF [S+D] | 0.334 | 0.331 | 0.381 (0.024) | 0.325 |
| LightGBM [S+D] | 0.363 | 0.352 | 0.427 (0.050) | 0.413 |
| OLS [H] | 0.164 | 0.180 | 0.178 (0.015) | 0.212 |
| Huber [H] | 0.166 | 0.181 | 0.189 (0.023) | 0.187 |
| kNN1 [H] | 0.340 | 0.345 | 0.427 (0.030) | 0.407 |
| kNN3 [H] | 0.269 | 0.264 | 0.298 (0.042) | 0.392 |
| kNN5 [H] | 0.258 | 0.268 | 0.298 (0.014) | 0.395 |
| CART [H] | 0.241 | 0.243 | 0.231 (0.011) | 0.214 |
| RF [H] | 0.202 | 0.196 | 0.196 (0.009) | 0.201 |
| LightGBM [H] | 0.224 | 0.218 | 0.245 (0.015) | 0.242 |

Robust 90% and 95% intervals for the MdMRE difference against the vendor (T11): independent, moving-block (block 10, in start order) and client-stratified bootstrap. A predictor counts as practically equivalent only if all three 90% intervals lie within plus or minus 0.05.

| Predictor | MdMRE difference | iid 95% | block 95% | client 95% | Within ±0.05 (all 90% CIs) | Clearly worse |
|---|---|---|---|---|---|---|
| Vendor bias-corrected | +0.013 | -0.017 to +0.020 | -0.016 to +0.020 | -0.017 to +0.020 | yes | no |
| OLS [H] | +0.034 | -0.038 to +0.095 | -0.041 to +0.107 | -0.040 to +0.094 | no | no |
| Huber [H] | +0.009 | -0.062 to +0.056 | -0.058 to +0.061 | -0.060 to +0.055 | no | no |
| RF [H] | +0.023 | -0.040 to +0.066 | -0.049 to +0.074 | -0.035 to +0.064 | no | no |
| LightGBM [H] | +0.064 | -0.016 to +0.128 | -0.009 to +0.148 | -0.015 to +0.135 | no | no |
| RF [S+D] | +0.147 | +0.064 to +0.255 | +0.074 to +0.258 | +0.069 to +0.253 | no | yes |
| Huber [S+D] | +0.192 | +0.102 to +0.280 | +0.117 to +0.275 | +0.108 to +0.273 | no | yes |
| Huber [H0] | +0.004 | -0.071 to +0.048 | -0.064 to +0.043 | -0.065 to +0.047 | no | no |
| RF [H0] | +0.016 | -0.034 to +0.062 | -0.041 to +0.065 | -0.034 to +0.058 | no | no |

Feature sets that leave out the estimated duration (T9; F flags only, S size, E estimate plus flags, H0 S plus estimate). Wilcoxon p against the vendor is unadjusted.

| Set | Model | MdMRE | Pred(25) % | Rank-biserial | p | MdMRE difference (95% CI) |
|---|---|---|---|---|---|---|
| F (flags only) | OLS | 0.669 | 18.5 | +0.809 | 2.92e-13 | +0.491 (+0.314 to +0.565) |
| F (flags only) | Huber | 0.693 | 16.7 | +0.839 | 3.71e-14 | +0.515 (+0.355 to +0.582) |
| F (flags only) | RF | 0.563 | 23.1 | +0.772 | 3.31e-12 | +0.385 (+0.251 to +0.524) |
| F (flags only) | LightGBM | 0.587 | 19.4 | +0.796 | 7.04e-13 | +0.410 (+0.248 to +0.531) |
| S (size, no duration) | OLS | 0.411 | 31.5 | +0.619 | 2.3e-08 | +0.234 (+0.143 to +0.300) |
| S (size, no duration) | Huber | 0.374 | 34.3 | +0.591 | 9.97e-08 | +0.196 (+0.105 to +0.268) |
| S (size, no duration) | RF | 0.376 | 31.5 | +0.619 | 2.34e-08 | +0.198 (+0.083 to +0.296) |
| S (size, no duration) | LightGBM | 0.401 | 30.6 | +0.635 | 1.01e-08 | +0.223 (+0.136 to +0.311) |
| E (estimate + flags) | OLS | 0.223 | 53.7 | +0.300 | 0.00686 | +0.045 (-0.018 to +0.102) |
| E (estimate + flags) | Huber | 0.204 | 61.1 | +0.147 | 0.184 | +0.026 (-0.047 to +0.067) |
| E (estimate + flags) | RF | 0.178 | 62.0 | +0.194 | 0.0801 | -0.000 (-0.060 to +0.046) |
| E (estimate + flags) | LightGBM | 0.228 | 51.9 | +0.374 | 0.000731 | +0.050 (-0.019 to +0.126) |
| H0 (hybrid, no duration) | OLS | 0.219 | 54.6 | +0.163 | 0.141 | +0.041 (-0.042 to +0.103) |
| H0 (hybrid, no duration) | Huber | 0.182 | 68.5 | -0.061 | 0.581 | +0.004 (-0.068 to +0.047) |
| H0 (hybrid, no duration) | RF | 0.194 | 63.9 | +0.224 | 0.0434 | +0.016 (-0.036 to +0.062) |
| H0 (hybrid, no duration) | LightGBM | 0.252 | 50.0 | +0.268 | 0.0155 | +0.074 (-0.029 to +0.146) |

## RQ3. Overrun Warning

| Threshold | Base rate all / test | Model | AUC (95% CI) | Average precision | Brier | Brier skill vs base rate |
|---|---|---|---|---|---|---|
| >1.10x first estimate | 22.8% / 23.1% (25) | Base rate | 0.378 (0.252 to 0.500) | 0.192 | 0.186 | +0.000 |
| >1.10x first estimate | 22.8% / 23.1% (25) | LogReg L2 | 0.669 (0.525 to 0.802) | 0.431 | 0.175 | +0.059 |
| >1.10x first estimate | 22.8% / 23.1% (25) | RF | 0.607 (0.482 to 0.725) | 0.319 | 0.181 | +0.027 |
| >1.25x first estimate | 13.8% / 13.0% (14) | Base rate | 0.297 (0.164 to 0.448) | 0.095 | 0.120 | +0.000 |
| >1.25x first estimate | 13.8% / 13.0% (14) | LogReg L2 | 0.571 (0.371 to 0.749) | 0.258 | 0.114 | +0.045 |
| >1.25x first estimate | 13.8% / 13.0% (14) | RF | 0.545 (0.396 to 0.701) | 0.221 | 0.116 | +0.027 |
| >1.50x first estimate | 6.9% / 6.5% (7) | Base rate | 0.335 (0.133 to 0.583) | 0.054 | 0.062 | +0.000 |
| >1.50x first estimate | 6.9% / 6.5% (7) | LogReg L2 | 0.542 (0.209 to 0.887) | 0.259 | 0.056 | +0.095 |
| >1.50x first estimate | 6.9% / 6.5% (7) | RF | 0.663 (0.406 to 0.861) | 0.135 | 0.060 | +0.034 |

**Answer.** No useful discrimination of overruns above 25% was found at project start in this sample: AUC 0.57 (95% CI 0.37 to 0.75) for logistic regression and 0.54 for RF, both CIs include 0.5. Only small overruns (above 10%) show a weak, uncorrected signal (logistic AUC 0.67, CI 0.52 to 0.80).

Average precision against its no-skill value (the share of overruns) and the historical base-rate predictor (T6b):

| Threshold | Positives | No-skill AP | Base-rate AP | Base-rate AUC | LogReg AP | RF AP |
|---|---|---|---|---|---|---|
| >1.10x first estimate | 25 | 0.231 | 0.192 | 0.378 | 0.431 | 0.319 |
| >1.25x first estimate | 14 | 0.130 | 0.095 | 0.297 | 0.258 | 0.221 |
| >1.50x first estimate | 7 | 0.065 | 0.054 | 0.335 | 0.259 | 0.135 |

## RQ4. Calibrated Buffers (Time-Ordered Prediction Ranges)

Main method: split conformal with the vendor's first estimate as a fixed predictor, score |log(actual / estimate)| over all past finished projects, range [E exp(-q), E exp(q)], geometrically centered on the original estimate. RF ranges use jackknife+-after-bootstrap. Coverage CIs are Wilson 95% intervals.

| Method | Level | Coverage % (95% CI) | Median width ratio (high / low) | Median width (hours) |
|---|---|---|---|---|
| Vendor estimate, split conformal | 80% | 79.6 (71.1 to 86.1) | 2.20 | 1,532 |
| Vendor estimate, Mondrian by type | 80% | 79.6 (71.1 to 86.1) | 2.33 | 1,683 |
| Vendor estimate, bias-adjusted split | 80% | 82.4 (74.2 to 88.4) | 2.30 | 1,607 |
| Vendor estimate, in-sample median (historical residual) | 80% | 78.7 (70.1 to 85.4) | 2.14 | 1,460 |
| RF size-based, jackknife+-after-bootstrap | 80% | 80.6 (72.1 to 86.9) | 5.10 | 2,989 |
| RF hybrid, jackknife+-after-bootstrap | 80% | 87.0 (79.4 to 92.1) | 2.43 | 1,663 |
| Vendor estimate, split conformal | 90% | 91.7 (84.9 to 95.6) | 3.21 | 2,350 |
| Vendor estimate, Mondrian by type | 90% | 91.7 (84.9 to 95.6) | 3.80 | 2,811 |
| Vendor estimate, bias-adjusted split | 90% | 90.7 (83.8 to 94.9) | 3.52 | 2,309 |
| Vendor estimate, in-sample median (historical residual) | 90% | 90.7 (83.8 to 94.9) | 2.98 | 2,213 |
| RF size-based, jackknife+-after-bootstrap | 90% | 90.7 (83.8 to 94.9) | 10.00 | 4,451 |
| RF hybrid, jackknife+-after-bootstrap | 90% | 96.3 (90.9 to 98.6) | 3.51 | 2,529 |

Coverage by type at the 80% level:

- Vendor estimate, split conformal: P 83.9% (72.8 to 91.0, n 62); Other 76.9% (49.7 to 91.8, n 13); D 72.7% (55.8 to 84.9, n 33)
- Vendor estimate, Mondrian by type: P 87.1% (76.6 to 93.3, n 62); Other 76.9% (49.7 to 91.8, n 13); D 66.7% (49.6 to 80.2, n 33)
- Vendor estimate, bias-adjusted split: P 85.5% (74.7 to 92.2, n 62); Other 84.6% (57.8 to 95.7, n 13); D 75.8% (59.0 to 87.2, n 33)
- Vendor estimate, in-sample median (historical residual): P 83.9% (72.8 to 91.0, n 62); Other 76.9% (49.7 to 91.8, n 13); D 69.7% (52.7 to 82.6, n 33)
- RF size-based, jackknife+-after-bootstrap: P 88.7% (78.5 to 94.4, n 62); Other 84.6% (57.8 to 95.7, n 13); D 63.6% (46.6 to 77.8, n 33)
- RF hybrid, jackknife+-after-bootstrap: P 91.9% (82.5 to 96.5, n 62); Other 92.3% (66.7 to 98.6, n 13); D 75.8% (59.0 to 87.2, n 33)

**Answer.** Yes: split-conformal ranges around the original vendor estimate cover 79.6% at the 80% level and 91.7% at 90%, with median width ratios 2.20 and 3.21, about 2.3 and 3.1 times narrower than RF ranges (5.10, 10.00) at similar coverage. Coverage is lower for type D (72.7%, CI 55.8 to 84.9) and calibrating within type does not fix it (66.7%).

Misses below and above each range, and widths (T12):

| Method | Level | Covered of n | Missed below | Missed above | Median width ratio | Median width (hours) |
|---|---|---|---|---|---|---|
| Vendor estimate, split conformal | 80% | 86 of 108 (79.6%) | 15 | 7 | 2.20 | 1,532 |
| Vendor estimate, Mondrian by type | 80% | 86 of 108 (79.6%) | 14 | 8 | 2.33 | 1,683 |
| Vendor estimate, bias-adjusted split | 80% | 89 of 108 (82.4%) | 13 | 6 | 2.30 | 1,607 |
| Vendor estimate, in-sample median (historical residual) | 80% | 85 of 108 (78.7%) | 15 | 8 | 2.14 | 1,460 |
| RF size-based, jackknife+-after-bootstrap | 80% | 87 of 108 (80.6%) | 10 | 11 | 5.10 | 2,989 |
| RF hybrid, jackknife+-after-bootstrap | 80% | 94 of 108 (87.0%) | 11 | 3 | 2.43 | 1,663 |
| Vendor estimate, split conformal | 90% | 99 of 108 (91.7%) | 6 | 3 | 3.21 | 2,350 |
| Vendor estimate, Mondrian by type | 90% | 99 of 108 (91.7%) | 5 | 4 | 3.80 | 2,811 |
| Vendor estimate, bias-adjusted split | 90% | 98 of 108 (90.7%) | 7 | 3 | 3.52 | 2,309 |
| Vendor estimate, in-sample median (historical residual) | 90% | 98 of 108 (90.7%) | 7 | 3 | 2.98 | 2,213 |
| RF size-based, jackknife+-after-bootstrap | 90% | 98 of 108 (90.7%) | 8 | 2 | 10.00 | 4,451 |
| RF hybrid, jackknife+-after-bootstrap | 90% | 104 of 108 (96.3%) | 3 | 1 | 3.51 | 2,529 |
| RF hybrid without duration (H0), jackknife+-after-bootstrap | 80% | 93 of 108 (86.1%) | 11 | 4 | 2.34 | 1,526 |
| RF hybrid without duration (H0), jackknife+-after-bootstrap | 90% | 103 of 108 (95.4%) | 3 | 2 | 3.42 | 2,402 |
| RF size-based without duration (S), jackknife+-after-bootstrap | 80% | 89 of 108 (82.4%) | 8 | 11 | 5.37 | 3,170 |
| RF size-based without duration (S), jackknife+-after-bootstrap | 90% | 97 of 108 (89.8%) | 5 | 6 | 11.70 | 4,757 |

Ranges built on the estimate, whether centered on it or from the hybrid random forest, are about half as wide in hours as size-based ranges. The hybrid range over-covers and has fewer misses above; the vendor-centered range is narrower in hours and closer to the nominal level.

## Leakage Audit

For 108 test projects, every attribute unknown at the project's start (its own effort and duration, and all attributes of unfinished projects) was corrupted and 76 outputs were recomputed. 8208 of 8208 were identical; the deliberately leaky control changed in 108 of 108 cases.

## Files

- Tables: T0 data summary; T0b preprocessing; T1 and T1b vendor accuracy and tests (RQ1); T2, T2b, T2c, T3 time-ordered comparison, seed spread, hyperparameter sensitivity and tests (RQ2); T4 random CV versus time-ordered (RQ2); T5 sensitivity (RQ2); T6 overrun warning (RQ3); T7 and T7b prediction ranges (RQ4); T8 leakage audit; T6b overrun average precision and base rate (RQ3); T9 feature sets without estimated duration; T10 random CV on the same 108 projects; T11 robust bootstrap intervals and margin check; T12 range misses below and above (RQ4); T13 coverage by type and year.
- Per-project predictions: `preds/chrono_predictions.csv`, `preds/conformal_intervals.csv`, `preds/availability_predictions.csv`, `preds/ranges_new_sets.csv`.
- Figures: F1 vendor error by year and type; F2 absolute log error box plot; F3 conformal ranges; Fig1 study overview; Fig2 methodology.
