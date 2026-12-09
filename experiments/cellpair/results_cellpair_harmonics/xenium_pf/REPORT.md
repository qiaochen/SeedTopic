# SeedTopic Cell-Pair Topics + Harmonics Communication Niches (xenium_pf: Disease_vs_Control)

git 9065782c25a0fe5a9615669e5f938d9c7e3e0c58, 1110995 cells, 6665970 edges, 9 Control vs 26 Disease patients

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
| seedtopic_mclr | Disease_vs_Control | COLLAGEN | 26 | 9 | 0.4344 | 0.09512 | 4.566 | 4.683 | 4.2e-05 | 0.000336 | True | 0.0002664 | True |
| seedtopic_mclr | Disease_vs_Control | CCL | 26 | 9 | 0.09302 | 0.02169 | 4.289 | 4.262 | 0.0001464 | 0.0005857 | True | 0.0005842 | True |
| seedtopic_mclr | Disease_vs_Control | MHC-II | 26 | 9 | 0.2538 | 0.07652 | 3.317 | 3.399 | 0.001711 | 0.004561 | True | 0.00704 | True |
| seedtopic_mclr | Disease_vs_Control | CXCL | 26 | 9 | 0.07424 | 0.02493 | 2.978 | 2.982 | 0.005194 | 0.01039 | True | 0.01541 | True |
| seedtopic_mclr | Disease_vs_Control | SPP1 | 26 | 9 | -0.03589 | 0.01232 | -2.913 | -2.715 | 0.01023 | 0.01637 | True | 0.02323 | True |
| seedtopic_mclr | Disease_vs_Control | FN1 | 26 | 9 | -0.04692 | 0.04732 | -0.9917 | -1.012 | 0.3187 | 0.3643 | False | 0.6004 | False |
| seedtopic_mclr | Disease_vs_Control | CEACAM | 26 | 9 | -0.02651 | 0.02436 | -1.088 | -1.089 | 0.2837 | 0.3643 | False | 0.5857 | False |
| seedtopic_mclr | Disease_vs_Control | CD86 | 26 | 9 | 0.0186 | 0.0238 | 0.7815 | 0.7808 | 0.4402 | 0.4402 | False | 0.715 | False |
| seedtopic_prop | Disease_vs_Control | SPP1 | 26 | 9 | -0.1493 | 0.027 | -5.529 | -5.352 | 4.644e-06 | 3.715e-05 | True | 1.937e-05 | True |
| seedtopic_prop | Disease_vs_Control | COLLAGEN | 26 | 9 | 0.321 | 0.0746 | 4.302 | 4.512 | 6.222e-05 | 0.0002163 | True | 0.0005228 | True |
| seedtopic_prop | Disease_vs_Control | FN1 | 26 | 9 | -0.1603 | 0.03651 | -4.391 | -4.425 | 8.111e-05 | 0.0002163 | True | 0.0004947 | True |
| seedtopic_prop | Disease_vs_Control | CEACAM | 26 | 9 | -0.1399 | 0.04252 | -3.29 | -3.36 | 0.00181 | 0.003619 | True | 0.009503 | True |
| seedtopic_prop | Disease_vs_Control | CD86 | 26 | 9 | -0.09478 | 0.02921 | -3.245 | -3.181 | 0.002958 | 0.004733 | True | 0.007349 | True |
| seedtopic_prop | Disease_vs_Control | MHC-II | 26 | 9 | 0.1404 | 0.06371 | 2.204 | 2.3 | 0.02712 | 0.03616 | True | 0.08109 | False |
| seedtopic_prop | Disease_vs_Control | CXCL | 26 | 9 | -0.03915 | 0.02937 | -1.333 | -1.307 | 0.1991 | 0.2275 | False | 0.3189 | False |
| seedtopic_prop | Disease_vs_Control | CCL | 26 | 9 | -0.02036 | 0.02544 | -0.8005 | -0.7666 | 0.4481 | 0.4481 | False | 0.6233 | False |
| seedtopic_rate | Disease_vs_Control | CCL | 26 | 9 | 0.2654 | 0.03975 | 6.679 | 6.618 | 1.014e-07 | 8.116e-07 | True | 8.644e-07 | True |
| seedtopic_rate | Disease_vs_Control | COLLAGEN | 26 | 9 | 0.6674 | 0.116 | 5.753 | 5.988 | 7.03e-07 | 1.875e-06 | True | 1.038e-05 | True |
| seedtopic_rate | Disease_vs_Control | CXCL | 26 | 9 | 0.2343 | 0.03796 | 6.173 | 6.086 | 5.204e-07 | 1.875e-06 | True | 3.462e-06 | True |
| seedtopic_rate | Disease_vs_Control | MHC-II | 26 | 9 | 0.4403 | 0.08304 | 5.302 | 5.482 | 3.354e-06 | 6.708e-06 | True | 4.005e-05 | True |
| seedtopic_rate | Disease_vs_Control | CD86 | 26 | 9 | 0.18 | 0.03438 | 5.237 | 5.099 | 1.091e-05 | 1.746e-05 | True | 5.064e-05 | True |
| seedtopic_rate | Disease_vs_Control | SPP1 | 26 | 9 | 0.1051 | 0.03139 | 3.348 | 3.216 | 0.002733 | 0.003643 | True | 0.007089 | True |
| seedtopic_rate | Disease_vs_Control | CEACAM | 26 | 9 | 0.1147 | 0.04185 | 2.741 | 2.731 | 0.0097 | 0.01109 | True | 0.03019 | True |
| seedtopic_rate | Disease_vs_Control | FN1 | 26 | 9 | 0.06252 | 0.069 | 0.906 | 0.9314 | 0.3578 | 0.3578 | False | 0.5853 | False |

## 2. Sender -> Receiver x Pathway differential communication summary (BH q < 0.05 & LOPO)

| estimator | contrast | tests | bh_calls | lopo_total | lopo_pos | lopo_neg |
|---|---|---|---|---|---|---|
| model_free | Disease_vs_Control | 1692 | 392 | 386 | 355 | 31 |
| seedtopic_mclr | Disease_vs_Control | 1720 | 623 | 600 | 279 | 321 |
| seedtopic_prop | Disease_vs_Control | 1720 | 856 | 792 | 193 | 599 |
| seedtopic_rate | Disease_vs_Control | 1720 | 767 | 726 | 710 | 16 |

### Top 25 positive LOPO-validated seedtopic_mclr sender -> receiver calls

| sender | receiver | program | n_case | n_ctrl | logFC | t_mod | q | lopo_worst_p |
|---|---|---|---|---|---|---|---|---|
| Neutrophils | AT1 | FN1 | 10 | 9 | 0.2732 | 8.45 | 1.546e-05 | 7.58e-07 |
| Monocytes/MDMs | Alveolar FBs | MHC-II | 26 | 9 | 0.916 | 7.738 | 4.679e-06 | 7.849e-08 |
| Monocytes/MDMs | CD4+ T-cells | MHC-II | 23 | 8 | 0.8849 | 7.652 | 5.672e-06 | 2.445e-07 |
| Neutrophils | AT1 | SPP1 | 10 | 9 | 0.2253 | 7.616 | 3.731e-05 | 2.561e-06 |
| Monocytes/MDMs | Interstitial Macrophages | MHC-II | 26 | 8 | 0.8674 | 7.605 | 4.679e-06 | 1.68e-07 |
| Monocytes/MDMs | Capillary | MHC-II | 21 | 9 | 0.7746 | 7.136 | 1.546e-05 | 8.207e-07 |
| Alveolar FBs | Alveolar Macrophages | COLLAGEN | 16 | 9 | 0.6312 | 7.002 | 2.771e-05 | 2.756e-06 |
| Venous | AT1 | SPP1 | 11 | 9 | 0.2859 | 7.001 | 5.652e-05 | 7.412e-06 |
| Neutrophils | Venous | CCL | 24 | 8 | 0.2183 | 6.85 | 1.546e-05 | 8.883e-07 |
| Neutrophils | Venous | CXCL | 24 | 8 | 0.4495 | 6.76 | 1.829e-05 | 1.66e-06 |
| Alveolar FBs | Alveolar FBs | COLLAGEN | 26 | 9 | 0.6626 | 6.555 | 1.978e-05 | 1.907e-06 |
| Monocytes/MDMs | AT2 | MHC-II | 19 | 8 | 0.928 | 6.35 | 5.619e-05 | 1.023e-05 |
| Monocytes/MDMs | SMCs/Pericytes | MHC-II | 23 | 8 | 0.8285 | 6.288 | 4.452e-05 | 7.647e-06 |
| Monocytes/MDMs | NK/NKT | MHC-II | 16 | 8 | 0.7419 | 6.247 | 8.613e-05 | 1.993e-05 |
| SMCs/Pericytes | Neutrophils | COLLAGEN | 21 | 9 | 0.6063 | 6.2 | 5.479e-05 | 8.287e-06 |
| Alveolar FBs | Interstitial Macrophages | COLLAGEN | 26 | 9 | 0.5743 | 6.039 | 5.058e-05 | 8.256e-06 |
| Alveolar FBs | AT1 | COLLAGEN | 18 | 9 | 0.5641 | 5.89 | 0.0001171 | 2.507e-05 |
| Alveolar Macrophages | Capillary | FN1 | 17 | 9 | 0.6959 | 5.881 | 0.0001322 | 2.769e-05 |
| SMCs/Pericytes | Inflammatory FBs | CCL | 21 | 5 | 0.07346 | 5.806 | 0.000151 | 1.88e-06 |
| SMCs/Pericytes | NK/NKT | COLLAGEN | 21 | 9 | 0.5691 | 5.764 | 0.0001168 | 2.461e-05 |
| SMCs/Pericytes | AT1 | SPP1 | 14 | 9 | 0.138 | 5.708 | 0.0002854 | 3.451e-05 |
| Venous | AT1 | COLLAGEN | 11 | 9 | 0.237 | 5.67 | 0.000376 | 8.64e-05 |
| Proliferating FBs | Alveolar FBs | COLLAGEN | 23 | 6 | 0.7545 | 5.648 | 0.0001519 | 8.392e-05 |
| SMCs/Pericytes | AT1 | COLLAGEN | 14 | 9 | 0.6108 | 5.634 | 0.0003136 | 7.414e-05 |
| Monocytes/MDMs | SPP1+ Macrophages | MHC-II | 13 | 7 | 0.6709 | 5.602 | 0.0003962 | 0.0001688 |

## 3. Harmonics Condition-Specific Communication Niches

| mode | threshold | n_basic | n_csn | n_ctrl_slices | n_case_slices | runtime_s |
|---|---|---|---|---|---|---|
| seedtopic_rate_thr0025 | 0.025 | 2 | 1 | 10 | 35 | 352.2 |
| seedtopic_rate_sharp3 | 0.1 | 2 | 1 | 10 | 35 | 458.6 |
| model_free_thr0025 | 0.025 | 10 | 5 | 10 | 35 | 330.6 |
| model_free_sharp3 | 0.1 | 2 | 1 | 10 | 35 | 351.8 |
| celltype_only | 0.1 | 5 | 3 | 10 | 35 | 327.7 |

### Discovered Condition-Specific Niches (CSNs)

| mode | csn | n_cells | case_share | patients_ge1pct | min_pat_share | max_pat_share | top_seedtopic_programs | top_cell_types | top_prog_nichenet_t | top_prog_nichenet_p |
|---|---|---|---|---|---|---|---|---|---|---|
| seedtopic_rate_thr0025 | R0 | 303880 | 0.3285 | 26/26 | 0.0543 | 0.6413 | COLLAGEN (+0.212), CCL (-0.016), CD86 (-0.017) | Alveolar FBs (21%), Activated Fibrotic FBs (9%), Interstitial Macrophages (8%) | NA | NA |
| seedtopic_rate_sharp3 | R0 | 404383 | 0.4371 | 26/26 | 0.1499 | 0.7477 | COLLAGEN (+0.192), CCL (-0.012), CD86 (-0.014) | Alveolar FBs (20%), Interstitial Macrophages (8%), SMCs/Pericytes (8%) | NA | NA |
| model_free_thr0025 | R0 | 13643 | 0.01475 | 6/26 | 0 | 0.3591 | CEACAM (+0.031), CXCL (+0.031), CD86 (+0.028) | Multiciliated (16%), Interstitial Macrophages (10%), Alveolar FBs (9%) | NA | NA |
| model_free_thr0025 | R1 | 4737 | 0.005121 | 5/26 | 0 | 0.0171 | MHC-II (+0.099), SPP1 (+0.098), CCL (+0.017) | SPP1+ Macrophages (48%), Interstitial Macrophages (15%), Neutrophils (8%) | NA | NA |
| model_free_thr0025 | R2 | 15716 | 0.01699 | 9/26 | 0 | 0.0779 | CEACAM (+0.164), SPP1 (+0.027), CD86 (+0.003) | RASC (28%), Basal (21%), Transitional AT2 (11%) | NA | NA |
| model_free_thr0025 | R3 | 87501 | 0.09459 | 26/26 | 0.0106 | 0.2521 | CXCL (+0.029), CCL (+0.023), CD86 (+0.005) | Venous (22%), Alveolar FBs (17%), SMCs/Pericytes (9%) | NA | NA |
| model_free_thr0025 | R4 | 10551 | 0.01141 | 10/26 | 0 | 0.0449 | MHC-II (+0.158), FN1 (+0.074), CCL (+0.006) | Alveolar Macrophages (38%), SPP1+ Macrophages (27%), Interstitial Macrophages (15%) | NA | NA |
| model_free_sharp3 | R0 | 85952 | 0.09291 | 22/26 | 0.0001 | 0.2876 | MHC-II (+0.117), CEACAM (+0.036), CXCL (+0.012) | Multiciliated (29%), Goblet (9%), CD4+ T-cells (8%) | NA | NA |
| celltype_only | R0 | 111913 | 0.121 | 26/26 | 0.0217 | 0.2713 | COLLAGEN (+0.082), CEACAM (+0.017), SPP1 (-0.001) | Alveolar FBs (15%), Activated Fibrotic FBs (13%), AT2 (11%) | NA | NA |
| celltype_only | R1 | 206655 | 0.2234 | 26/26 | 0.0163 | 0.5897 | MHC-II (+0.045), CXCL (+0.008), CD86 (+0.006) | CD4+ T-cells (16%), Plasma (13%), B cells (13%) | NA | NA |
| celltype_only | R2 | 50071 | 0.05413 | 26/26 | 0.011 | 0.1757 | MHC-II (+0.107), FN1 (+0.024), SPP1 (+0.019) | SPP1+ Macrophages (27%), Alveolar Macrophages (20%), Interstitial Macrophages (16%) | NA | NA |
