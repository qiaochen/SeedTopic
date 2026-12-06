# TNiche follow-up of the v3 seedtopic calls (xenium_pf)

Sites: TILD 11 patients, VUILD 15 patients.

## 1. Reproduction with a fresh canonical fit

| component | tests | calls_refit | calls_v3 | calls_both | t_correlation |
|---|---|---|---|---|---|
| C | 848 | 13 | 13 | 13 | 1.000 |
| C_nc | 848 | 0 | 0 | 0 | 1.000 |

Refit calls:

| niche_name | sender | receiver | program | n_units | effect | t | q |
|---|---|---|---|---|---|---|---|
| T12 | Capillary | Capillary | CCL | 21 | 0.020 | 5.097 | 0.006 |
| T12 | Capillary | Capillary | CXCL | 21 | 0.055 | 6.970 | 0.001 |
| T12 | Capillary | Venous | CCL | 24 | 0.030 | 5.594 | 0.002 |
| T12 | Capillary | Venous | CXCL | 24 | 0.061 | 5.095 | 0.004 |
| T12 | SMCs/Pericytes | Venous | COLLAGEN | 18 | -0.052 | -5.131 | 0.008 |
| T12 | SMCs/Pericytes | Venous | CCL | 18 | 0.041 | 4.994 | 0.009 |
| T12 | SMCs/Pericytes | Venous | CXCL | 18 | 0.079 | 4.705 | 0.014 |
| T12 | SMCs/Pericytes | Venous | CD86 | 18 | 0.018 | 5.976 | 0.003 |
| T12 | Venous | Capillary | CXCL | 23 | 0.053 | 4.731 | 0.009 |
| T12 | Venous | Venous | CCL | 20 | 0.023 | 5.945 | 0.002 |
| T12 | Venous | Venous | CXCL | 20 | 0.063 | 6.612 | 0.001 |
| T3 | AT2 | AT2 | CEACAM | 25 | 0.043 | 5.132 | 0.004 |
| T3 | AT2 | Transitional AT2 | CEACAM | 18 | 0.033 | 4.367 | 0.027 |

## 2-3. The 13 v3 calls: robustness and site replication

Replicates (pooled sign, one-sided p < 0.05 in each site): 13 of 13.

| niche | sender | receiver | program | n | mean_delta | t | p | share_same_sign | loo_min_abs_t | loo_sign_kept | C_nc_t | model_free_t | TILD_n | TILD_mean | TILD_t | TILD_p_one_sided | TILD_ok | VUILD_n | VUILD_mean | VUILD_t | VUILD_p_one_sided | VUILD_ok | replicates |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T12 | Capillary | Capillary | CCL | 21 | 0.020 | 5.097 | 0.000 | 0.857 | 4.755 | True | -0.549 | -0.161 | 9 | 0.017 | 2.510 | 0.018 | True | 12 | 0.022 | 4.689 | 0.000 | True | True |
| T12 | Capillary | Capillary | CXCL | 21 | 0.055 | 6.970 | 0.000 | 0.905 | 6.561 | True | -0.587 | -0.312 | 9 | 0.057 | 5.098 | 0.000 | True | 12 | 0.053 | 4.700 | 0.000 | True | True |
| T12 | Capillary | Venous | CCL | 24 | 0.030 | 5.594 | 0.000 | 1.000 | 5.270 | True | 1.124 | 1.543 | 10 | 0.036 | 3.698 | 0.002 | True | 14 | 0.025 | 4.273 | 0.000 | True | True |
| T12 | Capillary | Venous | CXCL | 24 | 0.061 | 5.095 | 0.000 | 0.917 | 4.784 | True | 0.732 | 2.189 | 10 | 0.076 | 4.409 | 0.001 | True | 14 | 0.050 | 3.080 | 0.004 | True | True |
| T12 | SMCs/Pericytes | Venous | COLLAGEN | 18 | -0.052 | -5.131 | 0.000 | 0.889 | 4.746 | True | -2.676 | -0.273 | 9 | -0.068 | -4.294 | 0.001 | True | 9 | -0.036 | -3.270 | 0.006 | True | True |
| T12 | SMCs/Pericytes | Venous | CCL | 18 | 0.041 | 4.994 | 0.000 | 0.889 | 4.613 | True | 3.371 | 2.492 | 9 | 0.042 | 3.332 | 0.005 | True | 9 | 0.040 | 3.536 | 0.004 | True | True |
| T12 | SMCs/Pericytes | Venous | CXCL | 18 | 0.079 | 4.705 | 0.000 | 0.833 | 4.335 | True | 3.505 | 0.525 | 9 | 0.094 | 3.315 | 0.005 | True | 9 | 0.064 | 3.510 | 0.004 | True | True |
| T12 | SMCs/Pericytes | Venous | CD86 | 18 | 0.018 | 5.976 | 0.000 | 0.944 | 5.555 | True | 2.127 | 1.000 | 9 | 0.018 | 3.811 | 0.003 | True | 9 | 0.017 | 4.616 | 0.001 | True | True |
| T12 | Venous | Capillary | CXCL | 23 | 0.053 | 4.731 | 0.000 | 0.783 | 4.418 | True | 0.579 | 0.376 | 9 | 0.063 | 2.752 | 0.012 | True | 14 | 0.046 | 4.101 | 0.001 | True | True |
| T12 | Venous | Venous | CCL | 20 | 0.023 | 5.945 | 0.000 | 0.900 | 5.561 | True | -0.446 | 0.757 | 8 | 0.020 | 2.486 | 0.021 | True | 12 | 0.025 | 6.508 | 0.000 | True | True |
| T12 | Venous | Venous | CXCL | 20 | 0.063 | 6.612 | 0.000 | 1.000 | 6.202 | True | -0.254 | -0.053 | 8 | 0.076 | 4.772 | 0.001 | True | 12 | 0.055 | 4.648 | 0.000 | True | True |
| T3 | AT2 | AT2 | CEACAM | 25 | 0.043 | 5.132 | 0.000 | 0.880 | 4.828 | True | 1.821 | 0.282 | 10 | 0.043 | 2.394 | 0.020 | True | 15 | 0.043 | 5.378 | 0.000 | True | True |
| T3 | AT2 | Transitional AT2 | CEACAM | 18 | 0.033 | 4.367 | 0.000 | 0.833 | 4.010 | True | 2.244 | 1.874 | 8 | 0.044 | 10.406 | 0.000 | True | 10 | 0.024 | 1.890 | 0.046 | True | True |

## 4. Cross-site discovery and replication

- seedtopic C: discovery TILD -> 1 calls of 264 tests; replicated in VUILD: 1
- seedtopic C_nc: discovery TILD -> 0 calls of 264 tests; replicated in VUILD: 0
- seedtopic C: discovery VUILD -> 2 calls of 592 tests; replicated in TILD: 2
- seedtopic C_nc: discovery VUILD -> 0 calls of 592 tests; replicated in TILD: 0
- model_free C: discovery TILD -> 0 calls of 255 tests; replicated in VUILD: 0
- model_free C_nc: discovery TILD -> 0 calls of 255 tests; replicated in VUILD: 0
- model_free C: discovery VUILD -> 0 calls of 568 tests; replicated in TILD: 0
- model_free C_nc: discovery VUILD -> 0 calls of 571 tests; replicated in TILD: 0

| estimator | component | discovery | replication | niche | sender | receiver | program | t_disc | q_disc | t_test | n_test | p_test | replicated |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| seedtopic | C | TILD | VUILD | T3 | AT2 | Transitional AT2 | CEACAM | 10.406 | 0.004 | 1.890 | 10 | 0.046 | True |
| seedtopic | C | VUILD | TILD | T12 | Venous | Venous | CCL | 6.508 | 0.026 | 2.486 | 8 | 0.021 | True |
| seedtopic | C | VUILD | TILD | T3 | AT2 | AT2 | CEACAM | 5.378 | 0.029 | 2.394 | 10 | 0.020 | True |

## 5. Receiver-side drivers (top 5 receptor units by |t| per call, plus library)

### T12 / Capillary / Capillary / CCL

| feature | in_program | n | mean_G | t | p |
|---|---|---|---|---|---|
| ACKR1 | True | 21 | 0.377 | 5.250 | 0.000 |
| FAS | False | 21 | -0.276 | -2.153 | 0.044 |
| CD28 | False | 21 | -0.445 | -1.864 | 0.077 |
| KLRB1 | False | 21 | -0.553 | -1.705 | 0.104 |
| ITGA3_ITGB1 | False | 21 | -0.112 | -1.676 | 0.109 |
| library | False | 21 | 0.009 | 0.805 | 0.430 |

### T12 / Capillary / Capillary / CXCL

| feature | in_program | n | mean_G | t | p |
|---|---|---|---|---|---|
| ACKR1 | True | 21 | 0.377 | 5.250 | 0.000 |
| FAS | False | 21 | -0.276 | -2.153 | 0.044 |
| CD28 | False | 21 | -0.445 | -1.864 | 0.077 |
| KLRB1 | False | 21 | -0.553 | -1.705 | 0.104 |
| ITGA3_ITGB1 | False | 21 | -0.112 | -1.676 | 0.109 |
| library | False | 21 | 0.009 | 0.805 | 0.430 |

### T12 / Capillary / Venous / CCL

| feature | in_program | n | mean_G | t | p |
|---|---|---|---|---|---|
| ACKR1 | True | 24 | 0.147 | 4.167 | 0.000 |
| CTLA4 | False | 24 | -0.621 | -1.687 | 0.105 |
| MARCO | False | 24 | -0.469 | -1.386 | 0.179 |
| EGFR | False | 24 | -0.181 | -1.361 | 0.187 |
| KLRB1 | False | 24 | -0.400 | -1.337 | 0.194 |
| library | False | 24 | 0.059 | 3.591 | 0.002 |

### T12 / Capillary / Venous / CXCL

| feature | in_program | n | mean_G | t | p |
|---|---|---|---|---|---|
| ACKR1 | True | 24 | 0.147 | 4.167 | 0.000 |
| CTLA4 | False | 24 | -0.621 | -1.687 | 0.105 |
| MARCO | False | 24 | -0.469 | -1.386 | 0.179 |
| EGFR | False | 24 | -0.181 | -1.361 | 0.187 |
| KLRB1 | False | 24 | -0.400 | -1.337 | 0.194 |
| library | False | 24 | 0.059 | 3.591 | 0.002 |

### T12 / SMCs/Pericytes / Venous / COLLAGEN

| feature | in_program | n | mean_G | t | p |
|---|---|---|---|---|---|
| ACKR1 | False | 18 | 0.203 | 4.425 | 0.000 |
| KDR | False | 18 | -0.108 | -1.879 | 0.077 |
| KLRB1 | False | 18 | 0.465 | 1.407 | 0.177 |
| ITGAV_ITGB6 | False | 18 | 0.656 | 1.179 | 0.255 |
| MRC1 | False | 18 | 0.256 | 1.028 | 0.318 |
| library | False | 18 | 0.067 | 3.837 | 0.001 |

### T12 / SMCs/Pericytes / Venous / CCL

| feature | in_program | n | mean_G | t | p |
|---|---|---|---|---|---|
| ACKR1 | True | 18 | 0.203 | 4.425 | 0.000 |
| KDR | False | 18 | -0.108 | -1.879 | 0.077 |
| KLRB1 | False | 18 | 0.465 | 1.407 | 0.177 |
| ITGAV_ITGB6 | False | 18 | 0.656 | 1.179 | 0.255 |
| MRC1 | False | 18 | 0.256 | 1.028 | 0.318 |
| library | False | 18 | 0.067 | 3.837 | 0.001 |

### T12 / SMCs/Pericytes / Venous / CXCL

| feature | in_program | n | mean_G | t | p |
|---|---|---|---|---|---|
| ACKR1 | True | 18 | 0.203 | 4.425 | 0.000 |
| KDR | False | 18 | -0.108 | -1.879 | 0.077 |
| KLRB1 | False | 18 | 0.465 | 1.407 | 0.177 |
| ITGAV_ITGB6 | False | 18 | 0.656 | 1.179 | 0.255 |
| MRC1 | False | 18 | 0.256 | 1.028 | 0.318 |
| library | False | 18 | 0.067 | 3.837 | 0.001 |

### T12 / SMCs/Pericytes / Venous / CD86

| feature | in_program | n | mean_G | t | p |
|---|---|---|---|---|---|
| ACKR1 | False | 18 | 0.203 | 4.425 | 0.000 |
| KDR | False | 18 | -0.108 | -1.879 | 0.077 |
| KLRB1 | False | 18 | 0.465 | 1.407 | 0.177 |
| ITGAV_ITGB6 | False | 18 | 0.656 | 1.179 | 0.255 |
| MRC1 | False | 18 | 0.256 | 1.028 | 0.318 |
| library | False | 18 | 0.067 | 3.837 | 0.001 |

### T12 / Venous / Capillary / CXCL

| feature | in_program | n | mean_G | t | p |
|---|---|---|---|---|---|
| ACKR1 | True | 23 | 0.185 | 2.972 | 0.007 |
| MARCO | False | 23 | -0.646 | -2.330 | 0.029 |
| CEACAM5 | False | 23 | 0.645 | 1.947 | 0.064 |
| EGFR | False | 23 | -0.122 | -1.260 | 0.221 |
| KLRB1 | False | 23 | 0.308 | 1.227 | 0.233 |
| library | False | 23 | -0.001 | -0.038 | 0.970 |

### T12 / Venous / Venous / CCL

| feature | in_program | n | mean_G | t | p |
|---|---|---|---|---|---|
| ACKR1 | True | 20 | 0.204 | 5.323 | 0.000 |
| KLRB1 | False | 20 | 0.444 | 1.604 | 0.125 |
| EGFR | False | 20 | 0.198 | 1.461 | 0.160 |
| ITGA3_ITGB1 | False | 20 | -0.132 | -1.432 | 0.168 |
| CD4 | False | 20 | -0.112 | -0.997 | 0.331 |
| library | False | 20 | 0.019 | 1.177 | 0.254 |

### T12 / Venous / Venous / CXCL

| feature | in_program | n | mean_G | t | p |
|---|---|---|---|---|---|
| ACKR1 | True | 20 | 0.204 | 5.323 | 0.000 |
| KLRB1 | False | 20 | 0.444 | 1.604 | 0.125 |
| EGFR | False | 20 | 0.198 | 1.461 | 0.160 |
| ITGA3_ITGB1 | False | 20 | -0.132 | -1.432 | 0.168 |
| CD4 | False | 20 | -0.112 | -0.997 | 0.331 |
| library | False | 20 | 0.019 | 1.177 | 0.254 |

### T3 / AT2 / AT2 / CEACAM

| feature | in_program | n | mean_G | t | p |
|---|---|---|---|---|---|
| CEACAM6 | True | 25 | 0.150 | 5.082 | 0.000 |
| MRC1 | False | 25 | 0.329 | 2.948 | 0.007 |
| CEACAM5 | True | 25 | 0.137 | 2.713 | 0.012 |
| ITGA3_ITGB1 | False | 25 | 0.109 | 2.230 | 0.035 |
| CCR7 | False | 25 | -0.237 | -1.566 | 0.131 |
| library | False | 25 | 0.010 | 0.909 | 0.372 |

### T3 / AT2 / Transitional AT2 / CEACAM

| feature | in_program | n | mean_G | t | p |
|---|---|---|---|---|---|
| CEACAM5 | True | 18 | 0.111 | 4.009 | 0.001 |
| CEACAM6 | True | 18 | 0.064 | 3.806 | 0.001 |
| CCR7 | False | 18 | -0.774 | -3.011 | 0.008 |
| EGFR | False | 18 | -0.085 | -2.131 | 0.048 |
| CD28 | False | 18 | -0.498 | -1.786 | 0.092 |
| library | False | 18 | -0.002 | -0.140 | 0.891 |
