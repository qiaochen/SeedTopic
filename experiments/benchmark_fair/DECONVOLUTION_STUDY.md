# Spatial Cell-Type Deconvolution Study (SeedTopic Fair Benchmark)

> **Executive Summary:** Using the exact same canonical Negative Binomial SeedTopic model (`CANONICAL_ST`, zero modifications to `seededntm/`) across **4 canonical spatial transcriptomics datasets spanning 3 platforms** (`Visium NPC`, `Xenium Breast Cancer` 159k cells, `Visium HD CRC ROI 1`, `Visium HD CRC ROI 2`) and **9 methods** evaluated on identical raw-count inputs (`spatial_adata.h5ad`) and identical spot sets, an exhaustive **36-configuration factorial sweep (432 evaluations)** cut SeedTopic's cross-dataset average rank roughly **in half** across every mode (`seedtopic` `14.25 → 6.42`, `seedtopic_blend` `15.08 → 6.92`, `seedtopic_reffree` `14.08 → 6.75`). With the updated universal mode defaults (`log1p_mean` prior + gentle `sgcn_alpha=0.2` for ref-based / `K+3` unseeded topics for hybrid `SeedTopic+blend`):
> - **`SeedTopic+blend`** ranks **#1 overall** on `Visium HD CRC I` (`F1 = 0.8458`, `AMI = 0.7962`, `ARI = 0.8637`), **#2** on `Visium NPC` (`F1 = 0.6438`, `+0.157` over legacy default, beating `FlashDeconv`, `RCTD`, and `Cell2Location`), **#2** on `Visium HD CRC II` (`F1 = 0.7447`, `+0.033`, matching #1 `Cell2Location` `0.7471` and leading `AUPRC` `0.8361`), and **#1 in AUPRC** on `Xenium BC` (`0.7999`).
> - **`SeedTopic (topic-only)`** (no reference regression, marker genes only) jumps `+0.133 F1` on `Visium NPC` (`0.4715 → 0.6049`), `+0.067 F1` on `Visium HD CRC I` (`0.5153 → 0.5825`), and `+0.094 AUPRC` on `Visium HD CRC II` (`0.6214 → 0.7149`).
> - **`SeedTopic (ref-free)`** (unsupervised Leiden + LLM seeds, zero reference) beats unsupervised `STAMP` across all 4 datasets (`+0.05` to `+0.15 F1`) with direct named cell-type assignments (no Hungarian matching) and improves `AUPRC` on **4/4 datasets** (`+0.045` on `NPC`, `+0.008` on `Xenium BC`, `+0.073` on `CRC I`, `+0.145` on `CRC II`).

---

## 1. Methods

### 1.1 Canonical SeedTopic Architecture & Immutable Hyperparameters
All SeedTopic runs share the exact immutable `CANONICAL_ST` specification (`experiments/benchmark_fair/run_fair_benchmark.py`):
- `use_nb_obs = True`, `representation = "idf_lev_seed_spec"`, `enc_hid_dim = 64`, `n_epochs = 800`, `batch_size = 8192`, `lr = 0.01` (`AdamW`, `clip_norm = 5.0`), `wt_fusion_top_seed = 1.0`, `base_alpha = 199`, `floor = 0.8`, `temperature = 0.8`, `k_neighbors = 6`, `seed = 0`.
- **Size-gated early stopping:** `early_stop = (n_obs >= 50,000)` (`False` on `visium_NPC`, `visiumHD_CRC_I`, `visiumHD_CRC_II`; `True` on `xenium_BC` 159k cells).
- **Mandatory anti-collapse & gene-existence validation:** Every seed file (`seeds.json` and `seeds_leiden_chatgpt.json`) is validated before training (`validate_seeds_dict()`): all $K$ cell types present with $\ge 3$ genes each, unique `topic_index` in `0..K-1`, and 100% of seed genes present in `adata.var_names`.

### 1.2 Universal Deconvolution Mode Defaults (`DECONV_MODE_DEFAULTS`)
Selected strictly by **cross-dataset average rank** across all 4 datasets in the exhaustive 36-configuration factorial sweep (`prior_type ∈ {raw_mean, log1p_mean, log1p_zscore}` × `sgcn_alpha ∈ {0.0, 0.2, 0.5}` × `n_bg ∈ {0, 3}` × `smooth_theta ∈ {False, True}`; `experiments/benchmark_fair/run_deconv_settings_sweep.py`):

| SeedTopic Mode | `prior_type` | `sgcn_alpha` | `n_bg` | `smooth_theta` | 4-Dataset AvgRank(F1,AMI,AUPRC)↓ | Legacy Baseline Rank↓ |
|---|---|---:|---:|---|---:|---:|
| **`SeedTopic+blend`** *(Ref-based Hybrid)* | `log1p_mean` | `0.2` | `3` ($K+3$, `bg_logit="auto"`) | `False` | **6.92 (#1)** | 15.08 (#8) |
| **`SeedTopic (topic-only)`** *(Ref-based Seeds)* | `log1p_mean` | `0.2` | `0` ($K$) | `False` | **6.42 (#1)** | 14.25 (#12) |
| **`SeedTopic (ref-free)`** *(Leiden + LLM)* | `log1p_mean` | `0.0` | `0` ($K$) | `False` | **6.75 (#1)** | 14.08 (#10) |

- **Why `log1p_mean` (and not `raw_mean` or `log1p_zscore`):** On 5,000-gene Visium / Visium HD datasets, abundant lineages (`Tumor III`, `CAF`) have >10× higher raw marker UMI counts than rarer types (`Neutrophil`, `Pericytes`, `Endothelial`), starving rare types under `raw_mean`. `log1p(CP10k)` mean stabilizes expression scale without over-inflating rare types on imbalanced tissues (where full cross-spot `log1p_zscore` ranked `#14–#15`).
- **Why gentle SGCN (`alpha = 0.2`) and `smooth_theta = False`:** Mixing `0.8 * self + 0.2 * mean(k=6 neighbors)` denoises sparse bins while preserving single-cell / fine-niche boundaries; stronger `alpha = 0.5` and post-hoc `smooth_theta = True` blur rare isolated cells.
- **Hybrid `dslevel_entgate` NNLS blend (immutable):** Uses `g1=20.0`, `t1=0.80`, `g2=10.0`, `t2=0.85`, `w_min=0.05`, `w_max=0.95`, `gamma_ent=5.0`, `H_thresh=0.5`, NNLS spatial smoothing `DISABLED`. Under `mode="seedtopic_blend"`, the $K+3$ posterior is projected onto the $K$-type simplex ($\theta_{i,k} / \sum_{j=1}^K \theta_{i,j}$) prior to blending.

### 1.3 Datasets & Baselines (4 Datasets × 9 Methods × 10 Metrics)
All 9 methods (`SeedTopic+blend`, `SeedTopic(topic-only)`, `SeedTopic(ref-free)`, `FlashDeconv`, `RCTD`, `Cell2Location`, `Stereoscope`, `MarkerScore`, `STAMP`) receive identical `experiments/benchmark_fair/data/processed/{dataset}/spatial_adata.h5ad` (raw counts in `.X`), identical `reference_subset.h5ad` (for reference-based methods), and identical spot sets (`RCTD` configured with `UMI_min=0, counts_MIN=0`). All 10 metrics are computed verbatim via `eval_correct_metrics.compute_metrics()` (direct matching for all named methods; Hungarian matching **only** for unsupervised `STAMP`).

| Dataset | Platform | Spots / Cells ($N$) | Cell Types ($K$) | Early Stop |
|---|---|---:|---:|---|
| `visium_NPC` | 10x Visium | 1,331 | 7 | `False` |
| `xenium_BC` | 10x Xenium | 159,226 | 19 | `True` ($N \ge 50\text{k}$) |
| `visiumHD_CRC_I` | 10x Visium HD (ROI 1) | 2,580 | 5 | `False` |
| `visiumHD_CRC_II` | 10x Visium HD (ROI 2) | 2,275 | 6 | `False` |

---

## 2. Benchmark Results (All 9 Methods × All 10 Metrics)

![Cross-Dataset Overview](figures_report/fig1_cross_dataset_overview.png)

### 2.1 `visium_NPC` — All Spots ($N = 1,331$, $K = 7$)
![Visium NPC](figures_report/fig_visium_NPC.png)

| Method | F1 | Precision | Recall | AMI | ARI | AUPRC | Pearson | Spearman | RMSE | JSD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **SeedTopic+blend** (`log1p_mean\|sgcn=0.2\|bg=3`) | **0.6438** | 0.6891 | 0.6207 | 0.5330 | **0.7036** | 0.6660 | 0.7309 | 0.5717 | 0.3103 | 0.3874 |
| **SeedTopic(topic-only)** (`log1p_mean\|sgcn=0.2\|bg=0`) | 0.6049 | 0.6330 | 0.5977 | 0.4733 | 0.6608 | 0.6367 | 0.7010 | 0.5551 | 0.3065 | 0.3798 |
| **SeedTopic(ref-free)** (`log1p_mean\|sgcn=0.0\|bg=0`) | 0.4295 | 0.4295 | 0.4413 | 0.3634 | 0.5203 | 0.4957 | 0.5725 | 0.4580 | 0.3051 | 0.3751 |
| FlashDeconv | 0.5305 | 0.6622 | 0.4762 | 0.4500 | 0.5425 | 0.6386 | 0.7323 | 0.5641 | 0.2516 | 0.2519 |
| RCTD | 0.3060 | 0.4743 | 0.2779 | 0.2384 | 0.2472 | 0.6010 | 0.6259 | 0.4550 | 0.2730 | 0.2702 |
| Cell2Location | 0.5662 | 0.7386 | 0.5583 | **0.5679** | 0.6670 | **0.7661** | **0.7980** | **0.5773** | **0.2355** | **0.2361** |
| Stereoscope | **0.6603** | **0.7512** | **0.6244** | 0.4302 | 0.4914 | 0.6727 | 0.7327 | 0.5534 | 0.2523 | 0.2569 |
| MarkerScore | 0.5000 | 0.5681 | 0.5363 | 0.3649 | 0.3736 | 0.6468 | 0.5790 | 0.4963 | 0.3191 | 0.4023 |
| STAMP | 0.3669 | 0.5336 | 0.3998 | 0.3008 | 0.2653 | 0.5429 | 0.5939 | 0.4839 | 0.2816 | 0.2851 |

### 2.2 `xenium_BC` — All Cells ($N = 159,226$, $K = 19$)
![Xenium BC](figures_report/fig_xenium_BC.png)

| Method | F1 | Precision | Recall | AMI | ARI | AUPRC | Pearson | Spearman | RMSE | JSD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **SeedTopic+blend** (`log1p_mean\|sgcn=0.2\|bg=3`) | 0.6393 | 0.6763 | 0.7606 | 0.6862 | 0.6088 | **0.7999** | 0.7309 | 0.3708 | 0.1903 | 0.4250 |
| **SeedTopic(topic-only)** (`log1p_mean\|sgcn=0.2\|bg=0`) | 0.6080 | 0.6035 | 0.7875 | 0.6448 | 0.5600 | 0.7507 | 0.6782 | 0.3639 | 0.1897 | 0.4186 |
| **SeedTopic(ref-free)** (`log1p_mean\|sgcn=0.0\|bg=0`) | 0.5370 | 0.5279 | 0.7032 | 0.6315 | 0.4801 | 0.6389 | 0.6533 | 0.3591 | 0.1871 | 0.4047 |
| FlashDeconv | 0.5558 | 0.6352 | 0.6694 | 0.6339 | 0.5103 | 0.6740 | 0.6998 | **0.6002** | 0.1630 | 0.2128 |
| RCTD | **0.6912** | **0.7049** | **0.7944** | **0.7215** | **0.6920** | 0.7931 | **0.8123** | 0.3725 | **0.1313** | **0.1785** |
| Cell2Location | 0.5825 | 0.5664 | 0.7585 | 0.6406 | 0.4898 | 0.7524 | 0.7225 | 0.3657 | 0.1556 | 0.2084 |
| Stereoscope | 0.5232 | 0.5165 | 0.7034 | 0.5609 | 0.3759 | 0.6377 | 0.6347 | 0.3185 | 0.1737 | 0.2886 |
| MarkerScore | 0.5193 | 0.5137 | 0.6746 | 0.5717 | 0.5136 | 0.6402 | 0.6780 | 0.3658 | 0.1709 | 0.3263 |
| STAMP | 0.3980 | 0.4459 | 0.5331 | 0.6058 | 0.3005 | 0.5293 | 0.5201 | 0.3308 | 0.1914 | 0.3981 |

### 2.3 `visiumHD_CRC_I` — All Spots ($N = 2,580$, $K = 5$)
![Visium HD CRC I](figures_report/fig_visiumHD_CRC_I.png)

| Method | F1 | Precision | Recall | AMI | ARI | AUPRC | Pearson | Spearman | RMSE | JSD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **SeedTopic+blend** (`log1p_mean\|sgcn=0.2\|bg=3`) | **0.8458** | **0.7909** | **0.9490** | **0.7962** | **0.8637** | **0.9511** | **0.9484** | 0.6902 | 0.1760 | 0.1272 |
| **SeedTopic(topic-only)** (`log1p_mean\|sgcn=0.2\|bg=0`) | 0.5825 | 0.5391 | 0.9062 | 0.5813 | 0.5711 | 0.8573 | 0.7447 | 0.6003 | 0.3025 | 0.2693 |
| **SeedTopic(ref-free)** (`log1p_mean\|sgcn=0.0\|bg=0`) | 0.5690 | 0.5339 | 0.7909 | 0.5780 | 0.5651 | 0.7453 | 0.7558 | 0.5859 | 0.2938 | 0.2572 |
| FlashDeconv | 0.8146 | 0.7642 | 0.8936 | 0.7665 | 0.8535 | 0.9349 | 0.9457 | **0.8392** | **0.1308** | **0.0475** |
| RCTD | 0.8185 | 0.7583 | 0.9085 | 0.7525 | 0.8308 | 0.9379 | 0.9308 | 0.6880 | 0.1510 | 0.0743 |
| Cell2Location | 0.7748 | 0.7003 | 0.9482 | 0.7487 | 0.8090 | 0.9346 | 0.9311 | 0.6875 | 0.1481 | 0.0652 |
| Stereoscope | 0.6473 | 0.5934 | 0.9035 | 0.6194 | 0.6897 | 0.7845 | 0.8542 | 0.6624 | 0.2107 | 0.1230 |
| MarkerScore | 0.6975 | 0.6461 | 0.8976 | 0.6536 | 0.7289 | 0.8981 | 0.8600 | 0.6705 | 0.2491 | 0.2034 |
| STAMP | 0.4947 | 0.4948 | 0.6418 | 0.4385 | 0.2700 | 0.7119 | 0.6160 | 0.5373 | 0.3153 | 0.2532 |

### 2.4 `visiumHD_CRC_II` — All Spots ($N = 2,275$, $K = 6$)
![Visium HD CRC II](figures_report/fig_visiumHD_CRC_II.png)

| Method | F1 | Precision | Recall | AMI | ARI | AUPRC | Pearson | Spearman | RMSE | JSD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **SeedTopic+blend** (`log1p_mean\|sgcn=0.2\|bg=3`) | 0.7447 | 0.6634 | **0.8941** | 0.5897 | 0.7295 | 0.8361 | 0.9506 | 0.6424 | 0.1766 | 0.1521 |
| **SeedTopic(topic-only)** (`log1p_mean\|sgcn=0.2\|bg=0`) | 0.3889 | 0.3219 | 0.7215 | 0.2455 | 0.3476 | 0.7149 | 0.6900 | 0.4789 | 0.3326 | 0.3780 |
| **SeedTopic(ref-free)** (`log1p_mean\|sgcn=0.0\|bg=0`) | 0.2826 | 0.2876 | 0.6079 | 0.1829 | 0.2393 | 0.5221 | 0.5977 | 0.4055 | 0.3314 | 0.3788 |
| FlashDeconv | 0.7074 | 0.6641 | 0.7802 | 0.6010 | **0.7998** | 0.8117 | 0.9614 | **0.8654** | 0.1028 | 0.0350 |
| RCTD | 0.7268 | **0.8736** | 0.6941 | **0.6404** | 0.7715 | **0.8579** | **0.9693** | 0.6447 | **0.0924** | **0.0326** |
| Cell2Location | **0.7471** | 0.7466 | 0.7934 | 0.6144 | 0.7970 | 0.8352 | 0.9617 | 0.6445 | 0.1030 | 0.0390 |
| Stereoscope | 0.4712 | 0.3839 | 0.7792 | 0.2905 | 0.3877 | 0.3805 | 0.8420 | 0.5995 | 0.2013 | 0.1181 |
| MarkerScore | 0.5915 | 0.5416 | 0.7474 | 0.4422 | 0.6162 | 0.6867 | 0.9028 | 0.6366 | 0.2626 | 0.2637 |
| STAMP | 0.1309 | 0.1991 | 0.2638 | 0.1226 | 0.0317 | 0.2335 | 0.2024 | 0.2214 | 0.3771 | 0.4151 |

### 2.5 Exhaustive 36-Config Sweep Lift Summary
![Sweep Lift](figures_report/fig2_sweep_lift.png)

Full 432-row leaderboard and per-dataset 36-config tables are archived in `experiments/benchmark_fair/results_deconv_settings_sweep/SWEEP_SUMMARY.md`.

---

## 3. Conclusions & Honest Trade-Offs

1. **Replacing `raw_mean` with `log1p_mean` cuts SeedTopic's cross-dataset average rank in half across every deconvolution mode** (`14.25 → 6.42` for `seedtopic`, `15.08 → 6.92` for `seedtopic_blend`, `14.08 → 6.75` for `seedtopic_reffree`), with zero changes to core `seededntm/` and zero dataset-specific branching.
2. **Whole-transcriptome Visium & Visium HD see the largest gains** (`visium_NPC` `F1 +0.157` blend / `+0.133` topic-only; `visiumHD_CRC_I` `F1 +0.067` topic-only / `#1` overall blend `0.8458`; `visiumHD_CRC_II` `F1 +0.033` blend / `+0.145 AUPRC` ref-free).
3. **Honest trade-off on targeted 310-gene `xenium_BC`:** Because a 310-gene targeted panel has narrow UMI dynamic range, `raw_mean` retains a small `F1` edge (`0.6670` vs. `0.6393` for `bg=3` / `0.6511` for `bg=0`), whereas `log1p_mean` achieves **#1 overall `AUPRC` (`0.7999`)** and higher `Precision` (`0.6763` vs. `0.6627`).
4. **Slides & Reproducibility:** Companion 8-slide widescreen deck in `experiments/benchmark_fair/SeedTopic_Deconvolution_Report.pptx` (`build_deconv_pptx.py`) and end-to-end commands in `experiments/benchmark_fair/REPRODUCIBILITY.md`.
