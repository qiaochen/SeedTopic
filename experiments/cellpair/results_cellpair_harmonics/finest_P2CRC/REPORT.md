# FineST Visium HD (P2CRC) Cell-Pair Communication Benchmark

shared pathways (13): ADGRE, COLLAGEN, EGF, EPHA, EPHB, FN1, LAMININ, MIF, MK, NOTCH, SEMA4, TENASCIN, THBS

## 1. Sender -> Receiver x Pathway matrix recovery vs measured 8um ground truth

| input | estimator | n_ct_pairs | n_entries | pearson | spearman |
|---|---|---|---|---|---|
| finest_P2_016um | seedtopic_rate | 146 | 1898 | 0.7526 | 0.4825 |
| finest_P2_016um | seedtopic_prop | 146 | 1898 | 0.6874 | 0.4913 |
| finest_P2_016um | model_free | 146 | 1898 | 0.8273 | 0.8197 |
| finest_P2_imputed | seedtopic_rate | 146 | 1898 | 0.8448 | 0.6311 |
| finest_P2_imputed | seedtopic_prop | 146 | 1898 | 0.9192 | 0.7633 |
| finest_P2_imputed | model_free | 146 | 1898 | 0.7693 | 0.7435 |

## 2. Spatial communication map recovery vs measured 8um ground truth (mean across 13 shared pathways)

| input | estimator | pearson | spearman |
|---|---|---|---|
| finest_P2_016um | model_free | 0.3451 | 0.4239 |
| finest_P2_016um | seedtopic_prop | 0.4544 | 0.4473 |
| finest_P2_016um | seedtopic_rate | 0.3005 | 0.1982 |
| finest_P2_imputed | model_free | 0.02034 | 0.105 |
| finest_P2_imputed | seedtopic_prop | 0.4436 | 0.3356 |
| finest_P2_imputed | seedtopic_rate | 0.1776 | 0.1603 |

### Per-pathway spatial recovery (Spearman)

| program | finest_P2_016um_seedtopic_rate | finest_P2_016um_seedtopic_prop | finest_P2_016um_model_free | finest_P2_imputed_seedtopic_rate | finest_P2_imputed_seedtopic_prop | finest_P2_imputed_model_free |
|---|---|---|---|---|---|---|
| ADGRE | 0.2068 | 0.436 | 0.3772 | 0.1073 | 0.1309 | 0.0397 |
| COLLAGEN | 0.8302 | 0.8315 | 0.5415 | 0.7364 | 0.8147 | 0.1561 |
| EGF | 0.3311 | 0.5504 | 0.5066 | 0.2198 | 0.5776 | 0.1854 |
| EPHA | 0.05029 | 0.3441 | 0.3584 | 0.07644 | 0.3607 | 0.1116 |
| EPHB | 0.09098 | 0.4214 | 0.4161 | 0.07278 | 0.3584 | 0.09148 |
| FN1 | 0.142 | 0.2978 | 0.497 | 0.1384 | 0.1984 | 0.1533 |
| LAMININ | 0.0416 | 0.4303 | 0.4322 | 0.05275 | 0.2611 | 0.1244 |
| MIF | 0.3522 | 0.6605 | 0.3334 | 0.1123 | 0.4026 | 0.03782 |
| MK | 0.06103 | 0.3352 | 0.4755 | 0.07411 | 0.3235 | 0.1275 |
| NOTCH | 0.07565 | 0.4347 | 0.3731 | 0.05594 | 0.2746 | 0.07091 |
| SEMA4 | 0.08277 | 0.4265 | 0.3744 | 0.07364 | 0.3413 | 0.08546 |
| TENASCIN | 0.1313 | 0.3522 | 0.3378 | 0.1615 | 0.2152 | 0.05908 |
| THBS | 0.1808 | 0.2939 | 0.4877 | 0.203 | 0.1033 | 0.1227 |

## 3. Spatial autocorrelation (Moran's I, mean across 13 shared pathways)

| dataset | estimator | morans_i |
|---|---|---|
| finest_P2_008um | model_free | 0.2486 |
| finest_P2_008um | seedtopic_prop | 0.6924 |
| finest_P2_008um | seedtopic_rate | 0.5669 |
| finest_P2_016um | model_free | 0.3695 |
| finest_P2_016um | seedtopic_prop | 0.7875 |
| finest_P2_016um | seedtopic_rate | 0.7304 |
| finest_P2_imputed | model_free | 0.2073 |
| finest_P2_imputed | seedtopic_prop | 0.6043 |
| finest_P2_imputed | seedtopic_rate | 0.4093 |

## 4. Tumor vs CAF pathway separation (Cohen's d; >0 Tumor-enriched, <0 CAF-enriched)

| program | finest_P2_016um_seedtopic_rate | finest_P2_016um_seedtopic_prop | finest_P2_016um_model_free | finest_P2_imputed_seedtopic_rate | finest_P2_imputed_seedtopic_prop | finest_P2_imputed_model_free | finest_P2_008um_seedtopic_rate | finest_P2_008um_seedtopic_prop | finest_P2_008um_model_free |
|---|---|---|---|---|---|---|---|---|---|
| ADGRE | -1.162 | -0.9025 | 0.00922 | -0.9718 | -0.6448 | -0.009815 | -0.4873 | 0.4647 | -0.004489 |
| COLLAGEN | -2.433 | -2.427 | -0.994 | -2.166 | -2.428 | -0.367 | -2.142 | -2.245 | -0.4316 |
| EGF | 1.532 | 1.722 | 1.101 | 0.5172 | 1.254 | 0.3175 | 1.478 | 2.159 | 0.334 |
| EPHA | 0.2375 | 0.5516 | 0.6086 | -0.2788 | 0.387 | 0.3082 | 0.5996 | 1.916 | 0.1923 |
| EPHB | -0.07558 | 0.254 | 1.037 | -0.2601 | 0.3844 | 0.2223 | 0.4573 | 1.848 | 0.2789 |
| FN1 | -0.414 | -0.1504 | 0.5468 | -0.4098 | 0.05054 | 0.2565 | 0.2667 | 1.07 | 0.3142 |
| LAMININ | -0.2433 | 0.05856 | 1.173 | -0.5913 | -0.07 | 0.2927 | 0.1761 | 1.488 | 0.3565 |
| MIF | 1.298 | 1.397 | 0.4485 | 0.1668 | 0.7331 | 0.1247 | 0.9523 | 1.864 | 0.1641 |
| MK | 0.169 | 0.3907 | 0.9497 | -0.1952 | 0.4096 | 0.2256 | 0.58 | 1.914 | 0.4159 |
| NOTCH | -0.4416 | -0.1653 | 0.1166 | -0.658 | -0.1794 | 0.06456 | 0.09316 | 1.372 | 0.06708 |
| SEMA4 | 0.3026 | 0.5563 | 0.3482 | -0.2408 | 0.3997 | 0.2831 | 0.4916 | 1.8 | 0.3034 |
| TENASCIN | -0.9985 | -0.8808 | -0.3543 | -0.9226 | -0.5817 | -0.09667 | -0.5812 | 0.2921 | -0.1471 |
| THBS | -1.048 | -0.8386 | 0.2914 | -1.027 | -0.7566 | 0.03436 | -0.6136 | 0.4719 | 0.1461 |
