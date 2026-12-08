# SeedTopic Cell-Pair Topics + Harmonics Communication Niches (xenium_pf: Disease_vs_Control)

git 54a3f9b6abddcb5632b40c00809d92e201da440e, 1110995 cells, 6665970 edges, 9 Control vs 26 Disease patients

## 1. Pathway-level differential communication (unpaired EB moderated t across patients)

| estimator | contrast | program | n_case | n_ctrl | logFC | se | t_raw | t_mod | p | q | call | lopo_worst_p | lopo_holds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| model_free | Disease_vs_Control | CCL | 26 | 9 | 1.718 | 0.2393 | 7.177 | 7.384 | 6.989e-09 | 5.592e-08 | True | 1.534e-07 | True |
| model_free | Disease_vs_Control | MHC-II | 26 | 9 | 0.9417 | 0.1297 | 7.26 | 6.761 | 4.896e-08 | 1.959e-07 | True | 1.707e-07 | True |
| model_free | Disease_vs_Control | CD86 | 26 | 9 | 1.314 | 0.2307 | 5.695 | 5.838 | 9.12e-07 | 2.432e-06 | True | 1.22e-05 | True |
| model_free | Disease_vs_Control | COLLAGEN | 26 | 9 | 0.7415 | 0.1423 | 5.21 | 4.961 | 1.463e-05 | 2.927e-05 | True | 5.814e-05 | True |
| model_free | Disease_vs_Control | CXCL | 26 | 9 | 0.9977 | 0.2552 | 3.909 | 4.044 | 0.0002446 | 0.0003914 | True | 0.001861 | True |
| model_free | Disease_vs_Control | SPP1 | 26 | 9 | 0.736 | 0.2643 | 2.785 | 2.889 | 0.006322 | 0.00843 | True | 0.03267 | True |
| model_free | Disease_vs_Control | FN1 | 26 | 9 | 0.1819 | 0.1317 | 1.381 | 1.291 | 0.2044 | 0.2335 | False | 0.3247 | False |
| model_free | Disease_vs_Control | CEACAM | 26 | 9 | 0.1418 | 0.3195 | 0.4437 | 0.4659 | 0.6439 | 0.6439 | False | 0.9503 | False |
| seedtopic_prop | Disease_vs_Control | SPP1 | 26 | 9 | -0.1493 | 0.027 | -5.529 | -5.352 | 4.644e-06 | 3.715e-05 | True | 1.937e-05 | True |
| seedtopic_prop | Disease_vs_Control | COLLAGEN | 26 | 9 | 0.321 | 0.07461 | 4.302 | 4.512 | 6.222e-05 | 0.0002163 | True | 0.0005228 | True |
| seedtopic_prop | Disease_vs_Control | FN1 | 26 | 9 | -0.1603 | 0.03651 | -4.391 | -4.425 | 8.111e-05 | 0.0002163 | True | 0.0004946 | True |
| seedtopic_prop | Disease_vs_Control | CEACAM | 26 | 9 | -0.1399 | 0.04252 | -3.29 | -3.36 | 0.001809 | 0.003617 | True | 0.009499 | True |
| seedtopic_prop | Disease_vs_Control | CD86 | 26 | 9 | -0.09478 | 0.02921 | -3.245 | -3.181 | 0.002958 | 0.004733 | True | 0.007349 | True |
| seedtopic_prop | Disease_vs_Control | MHC-II | 26 | 9 | 0.1404 | 0.06371 | 2.204 | 2.3 | 0.02712 | 0.03616 | True | 0.08109 | False |
| seedtopic_prop | Disease_vs_Control | CXCL | 26 | 9 | -0.03915 | 0.02937 | -1.333 | -1.308 | 0.199 | 0.2275 | False | 0.3189 | False |
| seedtopic_prop | Disease_vs_Control | CCL | 26 | 9 | -0.02037 | 0.02544 | -0.8006 | -0.7667 | 0.4481 | 0.4481 | False | 0.6233 | False |
| seedtopic_rate | Disease_vs_Control | CCL | 26 | 9 | 0.2654 | 0.03975 | 6.679 | 6.618 | 1.014e-07 | 8.115e-07 | True | 8.644e-07 | True |
| seedtopic_rate | Disease_vs_Control | COLLAGEN | 26 | 9 | 0.6674 | 0.116 | 5.753 | 5.988 | 7.03e-07 | 1.875e-06 | True | 1.038e-05 | True |
| seedtopic_rate | Disease_vs_Control | CXCL | 26 | 9 | 0.2343 | 0.03796 | 6.173 | 6.086 | 5.205e-07 | 1.875e-06 | True | 3.463e-06 | True |
| seedtopic_rate | Disease_vs_Control | MHC-II | 26 | 9 | 0.4403 | 0.08304 | 5.302 | 5.482 | 3.354e-06 | 6.708e-06 | True | 4.005e-05 | True |
| seedtopic_rate | Disease_vs_Control | CD86 | 26 | 9 | 0.18 | 0.03438 | 5.237 | 5.099 | 1.091e-05 | 1.746e-05 | True | 5.064e-05 | True |
| seedtopic_rate | Disease_vs_Control | SPP1 | 26 | 9 | 0.1051 | 0.03139 | 3.348 | 3.216 | 0.002733 | 0.003644 | True | 0.00709 | True |
| seedtopic_rate | Disease_vs_Control | CEACAM | 26 | 9 | 0.1147 | 0.04185 | 2.741 | 2.731 | 0.009701 | 0.01109 | True | 0.0302 | True |
| seedtopic_rate | Disease_vs_Control | FN1 | 26 | 9 | 0.06252 | 0.069 | 0.906 | 0.9314 | 0.3578 | 0.3578 | False | 0.5853 | False |

## 2. Sender -> Receiver x Pathway differential communication summary (BH q < 0.05 & LOPO)

| estimator | contrast | tests | bh_calls | lopo_total | lopo_pos | lopo_neg |
|---|---|---|---|---|---|---|
| model_free | Disease_vs_Control | 1692 | 392 | 386 | 355 | 31 |
| seedtopic_prop | Disease_vs_Control | 1720 | 856 | 792 | 193 | 599 |
| seedtopic_rate | Disease_vs_Control | 1720 | 767 | 726 | 710 | 16 |

### Top 25 positive LOPO-validated seedtopic_rate sender -> receiver calls

| sender | receiver | program | n_case | n_ctrl | logFC | t_mod | q | lopo_worst_p |
|---|---|---|---|---|---|---|---|---|
| Monocytes/MDMs | Interstitial Macrophages | MHC-II | 26 | 8 | 0.9836 | 9.351 | 5.023e-08 | 2.766e-09 |
| Monocytes/MDMs | CD4+ T-cells | MHC-II | 23 | 8 | 0.9442 | 9.294 | 5.023e-08 | 7.88e-09 |
| Monocytes/MDMs | Alveolar FBs | MHC-II | 26 | 9 | 1.006 | 9.048 | 5.023e-08 | 4.112e-09 |
| SPP1+ Macrophages | Monocytes/MDMs | CXCL | 14 | 7 | 0.4207 | 8.103 | 4.026e-06 | 2.865e-07 |
| Monocytes/MDMs | AT2 | MHC-II | 19 | 8 | 1.098 | 8.081 | 1.424e-06 | 3.83e-07 |
| Monocytes/MDMs | Capillary | MHC-II | 21 | 9 | 0.9098 | 8.058 | 1.058e-06 | 1.494e-07 |
| Capillary | Venous | CCL | 26 | 9 | 0.3667 | 7.808 | 9.797e-07 | 2.384e-08 |
| Proliferating Myeloid | Alveolar FBs | MHC-II | 17 | 7 | 0.8613 | 7.775 | 3.893e-06 | 1.587e-06 |
| Venous | SMCs/Pericytes | SPP1 | 26 | 9 | 0.3647 | 7.64 | 1.086e-06 | 4.025e-08 |
| Monocytes/MDMs | SPP1+ Macrophages | MHC-II | 13 | 7 | 0.8637 | 7.598 | 1.005e-05 | 6.24e-06 |
| Capillary | Venous | CD86 | 26 | 9 | 0.2663 | 7.456 | 1.424e-06 | 1.257e-08 |
| SPP1+ Macrophages | Monocytes/MDMs | CD86 | 14 | 7 | 0.4076 | 7.42 | 1.024e-05 | 1.351e-06 |
| Monocytes/MDMs | NK/NKT | MHC-II | 16 | 8 | 0.8845 | 7.418 | 6.403e-06 | 2.849e-06 |
| Interstitial Macrophages | Mast | MHC-II | 26 | 9 | 0.7686 | 7.411 | 1.453e-06 | 2.878e-07 |
| Alveolar FBs | Alveolar FBs | COLLAGEN | 26 | 9 | 0.787 | 7.252 | 2.127e-06 | 4.542e-07 |
| Monocytes/MDMs | Inflammatory FBs | MHC-II | 12 | 5 | 0.9065 | 7.201 | 2.789e-05 | 5.307e-05 |
| Monocytes/MDMs | SMCs/Pericytes | MHC-II | 23 | 8 | 0.9323 | 7.079 | 4.504e-06 | 1.666e-06 |
| Capillary | Venous | CXCL | 26 | 9 | 0.3751 | 7.068 | 3.403e-06 | 2.772e-07 |
| SPP1+ Macrophages | Monocytes/MDMs | CEACAM | 14 | 7 | 0.396 | 6.93 | 2.18e-05 | 4.191e-06 |
| Capillary | Venous | SPP1 | 26 | 9 | 0.2621 | 6.882 | 4.504e-06 | 1.046e-07 |
| Neutrophils | Venous | CXCL | 24 | 8 | 0.4676 | 6.842 | 6.403e-06 | 1.384e-06 |
| Interstitial Macrophages | AT1 | MHC-II | 19 | 9 | 0.5952 | 6.835 | 1.015e-05 | 2.984e-06 |
| Alveolar FBs | AT2 | COLLAGEN | 25 | 9 | 0.7363 | 6.79 | 6.328e-06 | 1.755e-06 |
| Interstitial Macrophages | Inflammatory FBs | MHC-II | 21 | 7 | 0.631 | 6.733 | 1.133e-05 | 6.038e-06 |
| SPP1+ Macrophages | Monocytes/MDMs | FN1 | 14 | 7 | 0.84 | 6.675 | 2.789e-05 | 2.767e-05 |

## 3. Harmonics Condition-Specific Communication Niches

| mode | threshold | n_basic | n_csn | n_ctrl_slices | n_case_slices | runtime_s |
|---|---|---|---|---|---|---|
| seedtopic_rate_thr0025 | 0.025 | 2 | 1 | 10 | 35 | 263.7 |
| seedtopic_rate_sharp3 | 0.1 | 2 | 1 | 10 | 35 | 282.5 |
| model_free_thr0025 | 0.025 | 10 | 5 | 10 | 35 | 241.9 |
| model_free_sharp3 | 0.1 | 2 | 1 | 10 | 35 | 259.5 |
| celltype_only | 0.1 | 5 | 3 | 10 | 35 | 238.1 |

### Discovered Condition-Specific Niches (CSNs)

| mode | csn | n_cells | case_share | patients_ge1pct | min_pat_share | max_pat_share | top_seedtopic_programs | top_cell_types | top_prog_nichenet_t | top_prog_nichenet_p |
|---|---|---|---|---|---|---|---|---|---|---|
| seedtopic_rate_thr0025 | R0 | 303881 | 0.3285 | 26/26 | 0.0543 | 0.6413 | COLLAGEN (+0.212), CCL (-0.016), CD86 (-0.017) | Alveolar FBs (21%), Activated Fibrotic FBs (9%), Interstitial Macrophages (8%) | NA | NA |
| seedtopic_rate_sharp3 | R0 | 404392 | 0.4371 | 26/26 | 0.1499 | 0.7477 | COLLAGEN (+0.192), CCL (-0.012), CD86 (-0.014) | Alveolar FBs (20%), Interstitial Macrophages (8%), SMCs/Pericytes (8%) | NA | NA |
| model_free_thr0025 | R0 | 13643 | 0.01475 | 6/26 | 0 | 0.3591 | CEACAM (+0.031), CXCL (+0.031), CD86 (+0.028) | Multiciliated (16%), Interstitial Macrophages (10%), Alveolar FBs (9%) | NA | NA |
| model_free_thr0025 | R1 | 4737 | 0.005121 | 5/26 | 0 | 0.0171 | MHC-II (+0.099), SPP1 (+0.098), CCL (+0.017) | SPP1+ Macrophages (48%), Interstitial Macrophages (15%), Neutrophils (8%) | NA | NA |
| model_free_thr0025 | R2 | 15716 | 0.01699 | 9/26 | 0 | 0.0779 | CEACAM (+0.164), SPP1 (+0.027), CD86 (+0.003) | RASC (28%), Basal (21%), Transitional AT2 (11%) | NA | NA |
| model_free_thr0025 | R3 | 87501 | 0.09459 | 26/26 | 0.0106 | 0.2521 | CXCL (+0.029), CCL (+0.023), CD86 (+0.005) | Venous (22%), Alveolar FBs (17%), SMCs/Pericytes (9%) | NA | NA |
| model_free_thr0025 | R4 | 10551 | 0.01141 | 10/26 | 0 | 0.0449 | MHC-II (+0.158), FN1 (+0.074), CCL (+0.006) | Alveolar Macrophages (38%), SPP1+ Macrophages (27%), Interstitial Macrophages (15%) | NA | NA |
| model_free_sharp3 | R0 | 85952 | 0.09291 | 22/26 | 0.0001 | 0.2876 | MHC-II (+0.117), CEACAM (+0.036), CXCL (+0.012) | Multiciliated (29%), Goblet (9%), CD4+ T-cells (8%) | NA | NA |
| celltype_only | R0 | 111913 | 0.121 | 26/26 | 0.0217 | 0.2713 | COLLAGEN (+0.082), CEACAM (+0.017), SPP1 (-0.001) | Alveolar FBs (15%), Activated Fibrotic FBs (13%), AT2 (11%) | NA | NA |
| celltype_only | R1 | 206655 | 0.2234 | 26/26 | 0.0163 | 0.5897 | MHC-II (+0.045), CXCL (+0.008), CD86 (+0.006) | CD4+ T-cells (16%), Plasma (13%), B cells (13%) | NA | NA |
| celltype_only | R2 | 50071 | 0.05413 | 26/26 | 0.011 | 0.1757 | MHC-II (+0.107), FN1 (+0.024), SPP1 (+0.019) | SPP1+ Macrophages (27%), Alveolar Macrophages (20%), Interstitial Macrophages (16%) | NA | NA |
