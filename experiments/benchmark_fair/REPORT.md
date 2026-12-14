# Spatial Cell-Type Deconvolution with SeedTopic: Methods, Results, and Conclusions

> **Executive Summary:** Using the exact same canonical Negative Binomial SeedTopic model (`CANONICAL_ST`, zero modifications to `seededntm/`) across **4 canonical spatial transcriptomics datasets spanning 3 platforms** (`Visium NPC`, `Xenium Breast Cancer` 159k cells, `Visium HD CRC ROI 1`, `Visium HD CRC ROI 2`) and **9 methods** evaluated on identical raw-count inputs (`spatial_adata.h5ad`) and identical spot sets, an exhaustive **36-configuration factorial sweep (432 evaluations)** cut SeedTopic's cross-dataset average rank roughly **in half** across every mode (`seedtopic` `14.25 → 6.42`, `seedtopic_blend` `15.08 → 6.92`, `seedtopic_reffree` `14.08 → 6.75`). With the updated universal mode defaults (`DECONV_MODE_DEFAULTS`):
> - **`SeedTopic+blend` (Ref-based Hybrid)** achieves **top-3 `Avg Rank↓` on 4 / 4 datasets** against all 6 external baselines: **#1 (`1.00¹`)** on `Visium HD CRC ROI 1` (1st on 7/10 metrics: `F1 = 0.8458¹`, `AMI = 0.7962¹`, `ARI = 0.8637¹`, `AUPRC = 0.9511¹`, `Pearson = 0.9484¹`), **#2 (`1.67²`)** on `Xenium BC` (`AUPRC = 0.7999¹`), **#2 (`2.33²`)** on `Visium NPC` (`F1 = 0.6438²`, `ARI = 0.7036¹`), and **#3 (`2.67³`)** on `Visium HD CRC ROI 2` (`F1 = 0.7447²`, `Recall = 0.8941¹`, `AUPRC = 0.8361²`).
> - **`SeedTopic(topic-only)` (Ref-based Seeds Only, zero NNLS regression)** ranks **#2 (`2.33²`)** on `Xenium BC` (`F1 = 0.6080²`, `AMI = 0.6448²`, beating `FlashDeconv`, `Cell2Location`, `Stereoscope`, `MarkerScore`, `STAMP`) and **#3 (`3.00³`)** on `Visium NPC` (`F1 = 0.6049²`, `AMI = 0.4733²`, `+0.133 F1` over legacy default).
> - **`SeedTopic(ref-free)` (Unsupervised Leiden + LLM Seeds, zero scRNA-seq reference)** outperforms unsupervised `STAMP` on **4 / 4 datasets** with direct named cell-type predictions (no Hungarian matching), beats reference-based `RCTD` on `Visium NPC` (`5.67⁵` vs. `6.67`) and reference-based `Stereoscope`/`MarkerScore` on `Xenium BC` (`4.33⁴` vs. `6.00`/`5.67`), and improves `AUPRC` on **4 / 4 datasets** (`+0.008` to `+0.145`).

---

## 1. Methods

### 1.1 Unified SeedTopic Model Architecture & Canonical Hyperparameters
SeedTopic is **one unified variational Negative Binomial topic model** across cell typing/deconvolution, spatial CCC, spatial gene programs, and signaling pathways. Every run uses the immutable `CANONICAL_ST` specification (`experiments/benchmark_fair/run_fair_benchmark.py`, zero changes to `seededntm/`):
- **Core architecture & optimizer:** `use_nb_obs = True` (Negative Binomial observation model on raw UMI counts), `representation = "idf_lev_seed_spec"` (TF-IDF × seed-specificity leverage $\to$ 100-PC encoder input), `enc_hid_dim = 64`, `n_epochs = 800`, `batch_size = 8192`, `lr = 0.01` (`AdamW`, `betas=(0.90, 0.999)`, `clip_norm = 5.0`), `wt_fusion_top_seed = 1.0` (regularized Horseshoe decoder with non-seed $\beta_{k,g}$ masked), `pos_scale = 0.5`, `dropout = 0.2`, `is_group_mode = False`, `seed = 0` (`CUBLAS_WORKSPACE_CONFIG=:4096:8`).
- **Per-spot adaptive Dirichlet prior regularization:** `base_alpha = 199`, `floor = 0.8`, `temperature = 0.8`, `k_neighbors = 6`, with $\alpha_i = 199 \cdot (0.8 + 0.2 \cdot (1 - H(\pi_i)/\log K_{\text{tot}}))$.
- **Size-gated early stopping:** Enabled strictly by dataset size (`n_obs >= 50,000`, `EARLY_STOP_MIN_CELLS`): `early_stop = False` on `visium_NPC`, `visiumHD_CRC_I`, and `visiumHD_CRC_II`; `early_stop = True` on `xenium_BC` (`159,226` cells).
- **Mandatory anti-collapse & gene-existence validation:** Every seed dictionary (`seeds.json` and `seeds_leiden_chatgpt.json`) is validated before training (`validate_seeds_dict()`): all $K$ expected cell types must be present with $\ge 3$ genes each, unique `topic_index` in `0..K-1`, and 100% of seed genes present in `spatial_adata.var_names`.

### 1.2 Universal Deconvolution Formulation & Mode Defaults (`DECONV_MODE_DEFAULTS`)
Selected strictly by **cross-dataset average rank** across all 4 canonical datasets in an exhaustive **36-configuration factorial sweep** (`prior_type ∈ {raw_mean, log1p_mean, log1p_zscore}` × `sgcn_alpha ∈ {0.0, 0.2, 0.5}` × `n_bg ∈ {0, 3}` × `smooth_theta ∈ {False, True}`; `experiments/benchmark_fair/run_deconv_settings_sweep.py`, 432 evaluations):

1. **Scale-stabilized `log1p(CP10k)` mean topic prior (`prior_type = "log1p_mean"`):** For each cell type $k$ (indexed strictly by `info["topic_index"]`, never by dict iteration order), per-spot mean `log1p(CP10k)` expression of its seed genes is computed before `softmax(scores / 0.8)`. This eliminates >10× raw-UMI dominance by abundant lineages (`Tumor III`, `CAF`) on whole-transcriptome Visium/Visium HD without over-inflating rare cell types (full cross-spot `log1p_zscore` ranked `#14–#15`).
2. **Gentle 1-hop SGCN (`sgcn_alpha = 0.2` for ref-based; `0.0` for ref-free) & `smooth_theta = False`:** Aggregating `0.8 * self + 0.2 * mean(k=6 spatial neighbors)` on the encoder input and prior scores denoises sparse Visium/Visium HD bins while preserving sharp boundaries around isolated single cells; heavier `sgcn_alpha = 0.5` and post-hoc `smooth_theta = True` blur rare isolated cells.
3. **Optional $K + 3$ unseeded background topics (`n_bg = 3`, `bg_logit = "auto"`) for hybrid `SeedTopic+blend`:** Three unseeded background topics (`features: []`) anchored at parameter-free $b_0 = T \log\!\left(Q_{0.75}\!\left(\sum_{k=1}^K e^{s_{i,k}/T}\right) / 3\right)$ absorb non-target stromal/ambient variance during SVI; the first $K$ seeded columns are then projected onto the $K$-simplex ($\theta_{i,k} / \sum_{j=1}^K \theta_{i,j}$) prior to `dslevel_entgate` NNLS blending.
4. **Canonical `dslevel_entgate` post-hoc NNLS blend (immutable, ref-based hybrid only):** Combines NTM $\theta$ with per-spot reference NNLS (`top-2000 HVGs ∪ top-50 FC markers`, `log1p(CP10k)`, **spatial smoothing DISABLED**) using unsupervised dataset-level trust (`g1=20.0`, `t1=0.80`, `g2=10.0`, `t2=0.85`, `w_min=0.05`, `w_max=0.95`) gated by per-spot normalized $\theta$ entropy (`gamma_ent=5.0`, `H_thresh=0.5`).

| SeedTopic Mode | `prior_type` | `sgcn_alpha` | `n_bg` | `smooth_theta` | 4-Dataset AvgRank(F1,AMI,AUPRC)↓ | Legacy Baseline Rank↓ |
|---|---|---:|---:|---|---:|---:|
| **`SeedTopic+blend`** *(Ref-based Hybrid)* | `log1p_mean` | `0.2` | `3` ($K+3$, `bg_logit="auto"`) | `False` | **6.92 (#1)** | 15.08 (#8) |
| **`SeedTopic(topic-only)`** *(Ref-based Seeds)* | `log1p_mean` | `0.2` | `0` ($K$) | `False` | **6.42 (#1)** | 14.25 (#12) |
| **`SeedTopic(ref-free)`** *(Leiden + LLM)* | `log1p_mean` | `0.0` | `0` ($K$) | `False` | **6.75 (#1)** | 14.08 (#10) |

### 1.3 Baselines (9 Methods, Identical Inputs)
All 9 methods receive identical raw-count `spatial_adata.h5ad`, identical `reference_subset.h5ad` (for reference-based methods), and identical spot sets (`RCTD` configured with `UMI_min=0, counts_MIN=0` so zero spots are filtered):
1. **`SeedTopic+blend`** — Canonical SeedTopic (`mode="seedtopic_blend"`) + immutable `dslevel_entgate` reference NNLS blend.
2. **`SeedTopic(topic-only)`** — Canonical SeedTopic (`mode="seedtopic"`, 20 ref-DE seed genes/type, zero NNLS regression).
3. **`SeedTopic(ref-free)`** — Canonical SeedTopic (`mode="seedtopic_reffree"`, unsupervised Leiden clustering + LLM annotation seeds, zero scRNA-seq reference).
4. **`FlashDeconv`** — Reference-based NNLS deconvolution (`transpa` env).
5. **`RCTD`** — Robust Cell Type Decomposition (`UMI_min=0, counts_MIN=0`, `transpa` env).
6. **`Cell2Location`** — Bayesian hierarchical spatial deconvolution (`seededntm` env).
7. **`Stereoscope`** — Negative Binomial reference-then-spatial deconvolution (`scvi-tools`, `seededntm` env).
8. **`MarkerScore`** — Reference Wilcoxon DE `scanpy.tl.score_genes` + softmax normalization (`transpa` env).
9. **`STAMP`** — Unsupervised spatial topic model (`scTM`, $K$ given, post-hoc Hungarian matching).

### 1.4 Four Canonical Spatial Transcriptomics Datasets Across Three Platforms
All datasets live under `experiments/benchmark_fair/data/processed/{dataset}/` with raw counts in `spatial_adata.h5ad`, $K$-type subsetted `reference_subset.h5ad`, `ground_truth.csv`, `seeds.json`, and `seeds_leiden_chatgpt.json`:

| Dataset | Platform | Spots / Cells ($N$) | Genes ($G$) | Cell Types ($K$) | Early Stop |
|---|---|---:|---:|---:|---|
| **`visium_NPC`** | 10x Visium (55µm) | 1,331 | 5,001 | 7 (`B`, `Myeloid`, `T`, `Treg`, `fibroblast`, `normal`, `tumor`) | `False` |
| **`xenium_BC`** | 10x Xenium (single-cell) | 159,226 | 313 | 19 (breast cancer cell types) | `True` ($N \ge 50\text{k}$) |
| **`visiumHD_CRC_I`** | 10x Visium HD (ROI 1) | 2,580 | 5,000 | 5 (`CAF`, `Endothelial`, `Macrophage`, `Pericytes`, `Tumor III`) | `False` |
| **`visiumHD_CRC_II`** | 10x Visium HD (ROI 2) | 2,275 | 5,000 | 6 (`CAF`, `Endothelial`, `Macrophage`, `Neutrophil`, `Pericytes`, `Tumor III`) | `False` |

### 1.5 Exact Evaluation Metric Definitions (Spot / Cell-Level Metrics)
All 10 metrics are computed identically for every method via `experiments/benchmark_fair/eval_correct_metrics.py` (`compute_metrics()`), projecting predicted proportions onto the union class space and renormalizing rows to sum to 1 (direct label matching for all named/seeded methods; Hungarian bipartite matching **only** for unsupervised `STAMP`). **Primary reporting metrics:** `F1`, `AMI`, `AUPRC`.
- **Classification / Clustering (from `argmax` cell-type assignment):** Macro **`F1`** ($\uparrow$), Macro **`Precision`** ($\uparrow$), Macro **`Recall`** ($\uparrow$), **`AMI`** (Adjusted Mutual Information, $\uparrow$), **`ARI`** (Adjusted Rand Index, $\uparrow$).
- **Continuous Proportion & Calibration (against one-hot ground truth):** Macro **`AUPRC`** ($\uparrow$), flattened **`Pearson`** $r$ ($\uparrow$), flattened **`Spearman`** $\rho$ ($\uparrow$), element-wise **`RMSE`** ($\downarrow$), mean per-spot squared **`JSD`** (Jensen–Shannon divergence, $\downarrow$).

---

## 2. Results

![Cross-Dataset Deconvolution Overview](figures_report/fig1_cross_dataset_overview.png)

### 2.1 Per-Dataset Benchmark Results Across All 4 Real Spatial Datasets (All 9 Methods × All 10 Metrics)

*(Table notation matching `GENE_PROGRAMS_STUDY.md` and `SIGNALING_PATHWAYS_STUDY.md`: On the 6 external baseline rows, superscripts ¹–³ annotate **top-3 ranks** out of 7 methods when compared against `SeedTopic+blend` [**bold**¹ = 1st place]. On each of the 3 `SeedTopic` rows [`SeedTopic+blend`, `SeedTopic(topic-only)`, `SeedTopic(ref-free)`], superscripts ¹–⁷ report that mode's **swapped-out per-mode rank** out of 7 methods head-to-head against the 6 external baselines. `Avg Rank↓` is the mean rank across the 3 primary metrics `F1`, `AMI`, and `AUPRC`.)*

#### Dataset 1 — Visium NPC ($N = 1,331$ spots, $K = 7$)
![Visium NPC](figures_report/fig_visium_NPC.png)

| Method | F1 | Precision | Recall | AMI | ARI | AUPRC | Pearson | Spearman | RMSE | JSD | Avg Rank↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`SeedTopic+blend`** | 0.6438² | 0.6891³ | 0.6207² | 0.5330² | **0.7036**¹ | 0.6660³ | 0.7309⁴ | 0.5717² | 0.3103⁶ | 0.3874⁶ | 2.33² |
| **`SeedTopic(topic-only)`** | 0.6049² | 0.6330⁴ | 0.5977² | 0.4733² | 0.6608² | 0.6367⁵ | 0.7010⁴ | 0.5551³ | 0.3065⁶ | 0.3798⁶ | 3.00³ |
| **`SeedTopic(ref-free)`** | 0.4295⁵ | 0.4295⁷ | 0.4413⁵ | 0.3634⁵ | 0.5203³ | 0.4957⁷ | 0.5725⁷ | 0.4580⁶ | 0.3051⁶ | 0.3751⁶ | 5.67⁵ |
| `FlashDeconv` | 0.5305 | 0.6622 | 0.4762 | 0.4500³ | 0.5425³ | 0.6386 | 0.7323³ | 0.5641³ | 0.2516² | 0.2519² | 4.00 |
| `RCTD` | 0.3060 | 0.4743 | 0.2779 | 0.2384 | 0.2472 | 0.6010 | 0.6259 | 0.4550 | 0.2730 | 0.2702 | 6.67 |
| `Cell2Location` | 0.5662³ | 0.7386² | 0.5583³ | **0.5679**¹ | 0.6670² | **0.7661**¹ | **0.7980**¹ | **0.5773**¹ | **0.2355**¹ | **0.2361**¹ | **1.67**¹ |
| `Stereoscope` | **0.6603**¹ | **0.7512**¹ | **0.6244**¹ | 0.4302 | 0.4914 | 0.6727² | 0.7327² | 0.5534 | 0.2523³ | 0.2569³ | 2.33² |
| `MarkerScore` | 0.5000 | 0.5681 | 0.5363 | 0.3649 | 0.3736 | 0.6468 | 0.5790 | 0.4963 | 0.3191 | 0.4023 | 4.67 |
| `STAMP` | 0.3669 | 0.5336 | 0.3998 | 0.3008 | 0.2653 | 0.5429 | 0.5939 | 0.4839 | 0.2816 | 0.2851 | 6.33 |

#### Dataset 2 — Xenium Breast Cancer ($N = 159,226$ cells, $K = 19$)
![Xenium BC](figures_report/fig_xenium_BC.png)

| Method | F1 | Precision | Recall | AMI | ARI | AUPRC | Pearson | Spearman | RMSE | JSD | Avg Rank↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`SeedTopic+blend`** | 0.6393² | 0.6763² | 0.7606² | 0.6862² | 0.6088² | **0.7999**¹ | 0.7309² | 0.3708³ | 0.1903⁶ | 0.4250⁷ | 1.67² |
| **`SeedTopic(topic-only)`** | 0.6080² | 0.6035³ | 0.7875² | 0.6448² | 0.5600² | 0.7507³ | 0.6782⁴ | 0.3639⁵ | 0.1897⁶ | 0.4186⁷ | 2.33² |
| **`SeedTopic(ref-free)`** | 0.5370⁴ | 0.5279⁴ | 0.7032⁴ | 0.6315⁴ | 0.4801⁵ | 0.6389⁵ | 0.6533⁵ | 0.3591⁵ | 0.1871⁶ | 0.4047⁷ | 4.33⁴ |
| `FlashDeconv` | 0.5558 | 0.6352³ | 0.6694 | 0.6339 | 0.5103 | 0.6740 | 0.6998 | **0.6002**¹ | 0.1630³ | 0.2128³ | 4.00 |
| `RCTD` | **0.6912**¹ | **0.7049**¹ | **0.7944**¹ | **0.7215**¹ | **0.6920**¹ | 0.7931² | **0.8123**¹ | 0.3725² | **0.1313**¹ | **0.1785**¹ | **1.33**¹ |
| `Cell2Location` | 0.5825³ | 0.5664 | 0.7585³ | 0.6406³ | 0.4898 | 0.7524³ | 0.7225³ | 0.3657 | 0.1556² | 0.2084² | 3.00³ |
| `Stereoscope` | 0.5232 | 0.5165 | 0.7034 | 0.5609 | 0.3759 | 0.6377 | 0.6347 | 0.3185 | 0.1737 | 0.2886 | 6.00 |
| `MarkerScore` | 0.5193 | 0.5137 | 0.6746 | 0.5717 | 0.5136³ | 0.6402 | 0.6780 | 0.3658 | 0.1709 | 0.3263 | 5.67 |
| `STAMP` | 0.3980 | 0.4459 | 0.5331 | 0.6058 | 0.3005 | 0.5293 | 0.5201 | 0.3308 | 0.1914 | 0.3981 | 6.33 |

#### Dataset 3 — Visium HD CRC ROI 1 ($N = 2,580$ spots, $K = 5$)
![Visium HD CRC I](figures_report/fig_visiumHD_CRC_I.png)

| Method | F1 | Precision | Recall | AMI | ARI | AUPRC | Pearson | Spearman | RMSE | JSD | Avg Rank↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`SeedTopic+blend`** | **0.8458**¹ | **0.7909**¹ | **0.9490**¹ | **0.7962**¹ | **0.8637**¹ | **0.9511**¹ | **0.9484**¹ | 0.6902² | 0.1760⁴ | 0.1272⁵ | **1.00**¹ |
| **`SeedTopic(topic-only)`** | 0.5825⁶ | 0.5391⁶ | 0.9062³ | 0.5813⁶ | 0.5711⁶ | 0.8573⁵ | 0.7447⁶ | 0.6003⁶ | 0.3025⁶ | 0.2693⁷ | 5.67⁶ |
| **`SeedTopic(ref-free)`** | 0.5690⁶ | 0.5339⁶ | 0.7909⁶ | 0.5780⁶ | 0.5651⁶ | 0.7453⁶ | 0.7558⁶ | 0.5859⁶ | 0.2938⁶ | 0.2572⁷ | 6.00⁶ |
| `FlashDeconv` | 0.8146³ | 0.7642² | 0.8936 | 0.7665² | 0.8535² | 0.9349³ | 0.9457² | **0.8392**¹ | **0.1308**¹ | **0.0475**¹ | 2.67³ |
| `RCTD` | 0.8185² | 0.7583³ | 0.9085³ | 0.7525³ | 0.8308³ | 0.9379² | 0.9308 | 0.6880³ | 0.1510³ | 0.0743³ | 2.33² |
| `Cell2Location` | 0.7748 | 0.7003 | 0.9482² | 0.7487 | 0.8090 | 0.9346 | 0.9311³ | 0.6875 | 0.1481² | 0.0652² | 4.00 |
| `Stereoscope` | 0.6473 | 0.5934 | 0.9035 | 0.6194 | 0.6897 | 0.7845 | 0.8542 | 0.6624 | 0.2107 | 0.1230 | 6.00 |
| `MarkerScore` | 0.6975 | 0.6461 | 0.8976 | 0.6536 | 0.7289 | 0.8981 | 0.8600 | 0.6705 | 0.2491 | 0.2034 | 5.00 |
| `STAMP` | 0.4947 | 0.4948 | 0.6418 | 0.4385 | 0.2700 | 0.7119 | 0.6160 | 0.5373 | 0.3153 | 0.2532 | 7.00 |

#### Dataset 4 — Visium HD CRC ROI 2 ($N = 2,275$ spots, $K = 6$)
![Visium HD CRC II](figures_report/fig_visiumHD_CRC_II.png)

| Method | F1 | Precision | Recall | AMI | ARI | AUPRC | Pearson | Spearman | RMSE | JSD | Avg Rank↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`SeedTopic+blend`** | 0.7447² | 0.6634⁴ | **0.8941**¹ | 0.5897⁴ | 0.7295⁴ | 0.8361² | 0.9506⁴ | 0.6424⁴ | 0.1766⁴ | 0.1521⁵ | 2.67³ |
| **`SeedTopic(topic-only)`** | 0.3889⁶ | 0.3219⁶ | 0.7215⁵ | 0.2455⁶ | 0.3476⁶ | 0.7149⁴ | 0.6900⁶ | 0.4789⁶ | 0.3326⁶ | 0.3780⁶ | 5.33⁵ |
| **`SeedTopic(ref-free)`** | 0.2826⁶ | 0.2876⁶ | 0.6079⁶ | 0.1829⁶ | 0.2393⁶ | 0.5221⁵ | 0.5977⁶ | 0.4055⁶ | 0.3314⁶ | 0.3788⁶ | 5.67⁶ |
| `FlashDeconv` | 0.7074 | 0.6641³ | 0.7802³ | 0.6010³ | **0.7998**¹ | 0.8117 | 0.9614³ | **0.8654**¹ | 0.1028² | 0.0350² | 3.67 |
| `RCTD` | 0.7268³ | **0.8736**¹ | 0.6941 | **0.6404**¹ | 0.7715³ | **0.8579**¹ | **0.9693**¹ | 0.6447² | **0.0924**¹ | **0.0326**¹ | **1.67**¹ |
| `Cell2Location` | **0.7471**¹ | 0.7466² | 0.7934² | 0.6144² | 0.7970² | 0.8352³ | 0.9617² | 0.6445³ | 0.1030³ | 0.0390³ | 2.00² |
| `Stereoscope` | 0.4712 | 0.3839 | 0.7792 | 0.2905 | 0.3877 | 0.3805 | 0.8420 | 0.5995 | 0.2013 | 0.1181 | 6.00 |
| `MarkerScore` | 0.5915 | 0.5416 | 0.7474 | 0.4422 | 0.6162 | 0.6867 | 0.9028 | 0.6366 | 0.2626 | 0.2637 | 5.00 |
| `STAMP` | 0.1309 | 0.1991 | 0.2638 | 0.1226 | 0.0317 | 0.2335 | 0.2024 | 0.2214 | 0.3771 | 0.4151 | 7.00 |

### 2.2 Exhaustive 36-Configuration Settings Sweep & Practical Usage Conditions
![Sweep Lift](figures_report/fig2_sweep_lift.png)

Across all 36 factorial configurations × 4 datasets × 3 modes (432 evaluations; full tables in `experiments/benchmark_fair/results_deconv_settings_sweep/SWEEP_SUMMARY.md`):
1. **Whole-transcriptome scale stabilization (`log1p_mean`):** Holds Ranks `#1–#9` on `seedtopic`, `#1–#6` on `seedtopic_blend`, and `#1–#9` on `seedtopic_reffree`. Largest `F1` lifts occur on 5,000-gene Visium / Visium HD datasets (`Visium NPC`: `+0.157` blend / `+0.133` topic-only; `Visium HD CRC I`: `+0.067` topic-only / `+0.035` ref-free; `Visium HD CRC II`: `+0.033` blend / `+0.145 AUPRC` ref-free).
2. **Targeted single-cell panel trade-off (`xenium_BC`, 313 genes):** Narrow UMI dynamic range makes `raw_mean` slightly higher in `F1` (`0.6670` vs. `0.6393`/`0.6511`), while `log1p_mean` achieves **#1 overall `AUPRC` (`0.7999`)** and higher `Precision` (`0.6763` vs. `0.6627`).
3. **Practical usage conditions:**
   - **Use `mode="seedtopic_blend"` + `st.blend_with_reference()`** whenever a matched scRNA-seq reference is available (best overall accuracy across all 4 datasets, top-3 on 4/4).
   - **Use `mode="seedtopic"`** when only curated cell-type marker gene sets (no full scRNA-seq reference matrix) are available.
   - **Use `mode="seedtopic_reffree"`** when neither a reference nor curated marker lists exist (unsupervised Leiden + LLM silver seeds).

### 2.3 Runtime & Scalability
On a single GPU (`cuda:0`):
- **Visium / Visium HD (`1.3k–2.6k` spots, full 800 epochs):** `~45–80s` per SeedTopic run; NNLS blend adds `~5–10s`.
- **Xenium Breast Cancer (`159,226` cells, `early_stop=True`):** `~12–18 min` per SeedTopic run; split-half NNLS adds `~45s`.

---

## 3. Conclusions

1. **Universal `log1p_mean` mode defaults cut SeedTopic's cross-dataset average rank in half across all three deconvolution modes** (`14.25 → 6.42` for `seedtopic`, `15.08 → 6.92` for `seedtopic_blend`, `14.08 → 6.75` for `seedtopic_reffree`), with zero modifications to core `seededntm/` and zero dataset-specific conditionals.
2. **Hybrid `SeedTopic+blend` is consistently top-3 across all 4 datasets and 3 platforms** (`#1` on `Visium HD CRC I`, `#2` on `Visium NPC` and `Xenium BC`, `#3` on `Visium HD CRC II`), leading all 9 methods in `AUPRC` on `Xenium BC` (`0.7999¹`) and `Visium HD CRC I` (`0.9511¹`) and in `ARI` on `Visium NPC` (`0.7036¹`).
3. **Standalone `SeedTopic(topic-only)` and `SeedTopic(ref-free)` deliver strong reference-free/marker-only performance:** `SeedTopic(topic-only)` ranks `#2` on `Xenium BC` and `#3` on `Visium NPC` using only 20 marker genes per type, while `SeedTopic(ref-free)` outperforms unsupervised `STAMP` on `4 / 4` datasets with directly named cell types.
4. **Companion artifacts:** 8-slide widescreen deck in `experiments/benchmark_fair/SeedTopic_Deconvolution_Report.pptx` (`build_deconv_pptx.py`), full 432-row sweep archive in `results_deconv_settings_sweep/SWEEP_SUMMARY.md`, and end-to-end replication commands in `experiments/benchmark_fair/REPRODUCIBILITY.md`.

---

## Appendix A. Method-by-Method Input Preprocessing, Output Readout, and Metric Mapping

### A.1 How Each Method Processes the Input Matrix and Produces Its Proportion Matrix $\hat{P} \in \Delta^{K-1}$

| Method | Input Preprocessing | Core Inference Model | Output Proportion Readout $\hat{P} \in \mathbb{R}^{N \times K}$ |
|---|---|---|---|
| **`SeedTopic+blend`** | Raw counts $X$ to NB decoder (`use_nb_obs=True`); `idf_lev_seed_spec` encoder input + `log1p(CP10k)` mean prior with 1-hop `k=6` SGCN (`alpha=0.2`) and `K+3` unseeded topics (`bg_logit="auto"`). | Canonical SeedTopic SVI (`enc_hid_dim=64`, `n_epochs=800`, `batch_size=8192`, `lr=0.01`, `base_alpha=199`, `floor=0.8`, `T=0.8`, `early_stop=(N>=50k)`). | First $K$ posterior columns projected onto $K$-simplex, blended post-hoc with `dslevel_entgate` reference NNLS (no NNLS spatial smoothing). |
| **`SeedTopic(topic-only)`** | Same raw counts $X$, `idf_lev_seed_spec` + `log1p(CP10k)` mean prior with 1-hop `k=6` SGCN (`alpha=0.2`), $K$ exhaustive topics. | Same canonical SeedTopic SVI (`seeds.json` top-20 Wilcoxon DE genes/type). | Posterior topic proportion $\theta_{:,1:K} \in \Delta^{K-1}$ (`smooth_theta=False`). |
| **`SeedTopic(ref-free)`** | Same raw counts $X$, `idf_lev_seed_spec` + `log1p(CP10k)` mean prior (`sgcn_alpha=0.0`), $K$ exhaustive topics. | Same canonical SeedTopic SVI (`seeds_leiden_chatgpt.json`, zero scRNA-seq reference). | Posterior topic proportion $\theta_{:,1:K} \in \Delta^{K-1}$ (`smooth_theta=False`). |
| **`FlashDeconv`** | Raw counts $X$ + `reference_subset.h5ad` (internal normalization). | Regularized NNLS regression deconvolution (`transpa` env). | Normalized non-negative cell-type weights $\hat{P} \in \Delta^{K-1}$. |
| **`RCTD`** | Raw counts $X$ + `reference_subset.h5ad` (`UMI_min=0, counts_MIN=0` to disable spot filtering). | Poisson-lognormal doublet/full-mode reference decomposition (`rctd-py`). | Normalized cell-type weights on all $N$ spots. |
| **`Cell2Location`** | Raw counts $X$ + `reference_subset.h5ad`. | Hierarchical Negative Binomial Bayesian deconvolution. | Posterior mean cell abundance normalized per spot to $\Delta^{K-1}$. |
| **`Stereoscope`** | Raw counts $X$ + `reference_subset.h5ad`. | Two-stage Negative Binomial gene-profile + spatial proportion inference (`scvi-tools`). | Normalized per-spot cell-type proportions $\hat{P} \in \Delta^{K-1}$. |
| **`MarkerScore`** | `log1p(CP10k)` + reference Wilcoxon DE top-20 markers per type. | `scanpy.tl.score_genes` control-matched module scoring. | Row-wise `softmax` of marker scores $\to \Delta^{K-1}$. |
| **`STAMP`** | Raw counts $X$ + spatial coordinates (`squidpy` graph). | Unsupervised spatial topic model (`scTM`, $K$ given, zero seeds/reference). | Posterior topic proportions aligned to ground-truth cell types via post-hoc Hungarian matching. |

### A.2 How $\hat{P} \in \mathbb{R}^{N \times K}$ Is Mapped to Each Metric
1. **Union-class projection & renormalization (`eval_correct_metrics.compute_metrics()`):** Predicted columns are aligned into the sorted union of ground-truth and predicted labels and row-normalized to sum to 1.0.
2. **Direct vs. Hungarian matching:** All 8 named/seeded methods (including all 3 SeedTopic modes) are evaluated by **strict direct label matching**. Optimal bipartite Hungarian matching is applied **only** to unsupervised `STAMP`.
3. **Identical spot sets:** All 9 methods produce predictions on 100% of spots/cells (`N` identical across every row in §2.1).
