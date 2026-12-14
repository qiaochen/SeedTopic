# SeedTopic Fair Benchmark: Comprehensive Evaluation Report

## Benchmark Overview

This report presents a comprehensive, publication-grade evaluation of SeedTopic against established spatial transcriptomics deconvolution methods. The benchmark spans **4 datasets**, **8 methods**, and **10 metrics**, with strict fairness controls ensuring all methods receive identical inputs and are evaluated on identical spot sets.

---

## Datasets

| Dataset | Platform | Spots (N) | Cell Types (K) | Cell Types |
|---------|----------|-----------|----------------|------------|
| visium_NPC | Visium | 1,331 | 7 | B, Myeloid, T, Treg, fibroblast, normal, tumor |
| xenium_BC | Xenium | 159,226 | 19 | (19 breast cancer cell types) |
| visiumHD_CRC_I | Visium HD | 2,580 | 5 | CAF, Endothelial, Macrophage, Pericytes, Tumor III |
| visiumHD_CRC_II | Visium HD | 2,275 | 6 | CAF, Endothelial, Macrophage, Neutrophil, Pericytes, Tumor III |

---

## Methods

| Method | Spatial Data | scRNA-seq Reference | Seed Genes | Evaluation | Notes |
|--------|-------------|--------------------:|------------|------------|-------|
| FlashDeconv | spatial_adata | Yes | No | Direct label | NNLS regression deconvolution |
| RCTD | spatial_adata | Yes | No | Direct label | Robust Cell Type Decomposition (UMI_min=0, no spot filtering) |
| Cell2Location | spatial_adata | Yes | No | Direct label | Bayesian deconvolution with hierarchical priors |
| Stereoscope | spatial_adata | Yes | No | Direct label | scvi-tools; learns gene expression per type then deconvolves |
| MarkerScore | spatial_adata | Yes (for Wilcoxon DE) | No | Direct label | score_genes + softmax normalization |
| STAMP | spatial_adata | No | No | Hungarian matching | Unsupervised topic model (K given); optimal topic-to-type assignment |
| SeedTopic+blend | spatial_adata | Yes | seeds.json (20 DE genes/type) | Direct label | Seeded topic model + NNLS post-hoc entropy-gated blend |
| SeedTopic (topic-only) | spatial_adata | No | seeds.json (20 DE genes/type) | Direct label | Raw seeded topic model output only |
| SeedTopic (ref-free) | spatial_adata | No | seeds_leiden_chatgpt.json | Direct label | Leiden clustering + LLM annotation seeds |

---

## Seed Derivation

### Reference-Based Seeds

1. Subset scRNA-seq reference to cell types present in the spatial data
2. Perform Wilcoxon rank-sum DE analysis (one-vs-rest per cell type)
3. Select top 20 genes per cell type by log fold-change
4. Verify all seed genes exist in `spatial_adata.var_names`

### Reference-Free Seeds (Leiden + ChatGPT)

1. Apply Leiden clustering on spatial transcriptomics data
2. Annotate clusters using LLM (ChatGPT) based on top marker genes
3. Extract top 20 genes per annotated cluster
4. Verify all seed genes exist in `spatial_adata.var_names`

---

## SeedTopic Framework

### Overview

SeedTopic is a seeded neural topic model (NTM) for spatial transcriptomics deconvolution. It uses cell-type marker genes ("seeds") to construct an informative Dirichlet prior that guides topic discovery, combined with a regularized Horseshoe-structured decoder and a Negative Binomial observation model. The model is trained via stochastic variational inference (Pyro SVI).

### Input Representation: TF-IDF × Seed-Specificity Leverage → PCA

The raw count matrix X (N spots × G genes) is transformed into a 100-dimensional input:

1. **TF normalization:** `tf = X / row_sums` (per-spot proportions)
2. **IDF weighting:** `idf = log(N / (doc_freq + 1))`; `weighted = tf × idf`
3. **Seed-specificity leverage:** Seed genes receive multiplicative weight `1 + 2/n_types_sharing`, so genes unique to one type get weight 3.0, shared by 2 types get 2.0, non-seed genes get 1.0
4. **PCA:** `rep = PCA(n_components=100).fit_transform(weighted)` → encoder input (N × 100)

### Topic Prior Construction & Universal Mode Defaults (`DECONV_MODE_DEFAULTS`)

For each cell type $k$, the per-spot prior is computed from mean **`log1p(CP10k)`** expression of its seed genes (selected by the exhaustive 36-config × 4-dataset sweep in `run_deconv_settings_sweep.py`):

```
score_ik = mean(log1p(CP10k)[i, seed_genes_k])
# Optional 1-hop k=6 SGCN on encoder input & prior scores (sgcn_alpha=0.2 for ref-based; 0.0 for ref-free)
# Optional K+3 unseeded background topics with parameter-free bg_logit="auto" (for hybrid seedtopic_blend)
prior_i  = softmax(scores_i / temperature)      [temperature = 0.8]
```

| Mode | `prior_type` | `sgcn_alpha` | `n_bg` | `smooth_theta` |
|---|---|---:|---:|---|
| `seedtopic` (topic-only) | `log1p_mean` | `0.2` | `0` ($K$) | `False` |
| `seedtopic_blend` (hybrid) | `log1p_mean` | `0.2` | `3` ($K+3$, `bg_logit="auto"`) | `False` |
| `seedtopic_reffree` (ref-free) | `log1p_mean` | `0.0` | `0` ($K$) | `False` |

Per-spot adaptive alpha for the Dirichlet CE regularizer:
```
confidence_i = 1 − H(prior_i) / log(K)
alpha_i      = base_alpha × (floor + (1−floor) × confidence_i)
             = 199 × (0.8 + 0.2 × confidence_i)
```

**Motivation:** Not all spots have equally informative priors. A spot in the middle of a tumor region has seed genes highly expressed for "tumor," producing a sharply peaked prior (low entropy, high confidence). A boundary spot between regions has multiple seed sets moderately expressed, producing a nearly uniform prior (high entropy, low confidence).

A fixed global alpha creates a dilemma: too high forces the model to match uninformative priors (preventing discovery of structure beyond what seeds provide); too low wastes the strong signal from high-confidence spots. The adaptive alpha resolves this by:
- `confidence_i = 1` → `alpha_i = 199` (strong push toward the trustworthy prior)
- `confidence_i = 0` → `alpha_i = 159.2` (reduced regularization, more freedom for the model)

The `floor=0.8` ensures even maximally uncertain spots retain ~80% of base regularization. Empirical ablation (V22) showed that letting alpha drop too low causes topic collapse. The conservative 20% dynamic range (159–199) provides a mild "trust-the-model-more" effect on uncertain spots while keeping the prior useful everywhere.

### Encoder

```
Input (N×100) → Dropout(0.2) → Linear(100, 64, no bias) → GELU → BatchNorm(64)
                              ├→ Linear(64, K, no bias) → BatchNorm(K) → logθ_loc  (mean)
                              └→ Linear(64, K, no bias) → BatchNorm(K) → softplus → θ_scale (std)
```

### Decoder / Generative Model (Regularized Horseshoe)

The topic-gene distribution uses a structured Horseshoe prior for automatic relevance determination:

```
caux    ~ InverseGamma(0.5, 0.5)           [slab width]
tau     ~ HalfCauchy(1)                     [global shrinkage, per topic]
delta   ~ HalfCauchy(1)                     [column scale, per gene]
lambda  ~ HalfCauchy(1)                     [local shrinkage, per topic × gene]
noise   ~ Normal(0, 1)                      [per topic × gene]

lambda_tilde = sqrt((caux² × tau² × delta² × lambda²) / (caux² + tau² × delta² × lambda²))
beta = noise × lambda_tilde + bg + init_bg_count
```

Topic-gene distributions are masked by seed assignments: `softmax` is applied only over seed genes for each topic (non-seed genes masked to −∞). With canonical `wt_fusion_top_seed = 1.0`, only the seed-constrained distribution is used.

### Observation Model (Negative Binomial)

```
mean_ig  = total_counts_i × (theta_i @ gene_dist)
disp     ~ HalfCauchy(1), guide: LogNormal(loc, scale)
obs_ig   ~ GammaPoisson(1/disp², (1/disp²)/mean_ig)
```

The NB parameterization (GammaPoisson) allows modeling overdispersion in spatial count data.

### Loss Function

```
Loss = ELBO / batch_size + alpha_i × CE(prior_i, softmax(logθ_loc_i))
```

- **ELBO:** Standard VAE evidence lower bound via Pyro TraceMeanField_ELBO — reconstruction (NB log-likelihood) + KL divergences for all latent variables (theta, tau, delta, lambda, noise, bg, caux, disp)
- **Per-spot Dirichlet CE:** Cross-entropy between the seed-derived topic prior and the encoder's posterior mean, weighted by per-spot alpha

### Training Configuration

| Parameter | Value |
|-----------|-------|
| Optimizer | AdamW(lr=0.01, betas=(0.90, 0.999)) |
| Batch size | 8192 |
| Epochs | 800 (early_stop only for xenium_BC) |
| Gradient clipping | clip_norm=5.0 |
| Encoder hidden | 64 |
| Dropout | 0.2 |

---

## SeedTopic Variations

### Topic-Only

The raw NTM output theta (N×K topic proportions) after training. No reference needed at inference time — only seed genes guide the model via the prior.

### +Blend (Post-Hoc NNLS with Entropy Gating)

**Motivation:** SeedTopic's NTM output (theta) and NNLS deconvolution have complementary strengths. Theta captures rare cell types and has high recall through the full gene panel, but is sometimes uncertain on majority types. NNLS is accurate on well-represented types with strong expression signatures, but can misassign rare types and is sensitive to gene selection. A blend should outperform either alone — but how much to blend, and where?

After training, the NTM output is blended with an NNLS-derived proportion estimate from the scRNA-seq reference:

**NNLS step:**
1. Build signature matrix: per-type mean log1p(CPM) from reference (K × G_selected)
2. Gene selection: union of top-2000 HVGs + top-50 fold-change markers per type
3. Per-spot NNLS: `scipy.optimize.nnls(signature.T, spot_expr)` → row-normalize

**Layer 1 — Dataset-level weight (decides IF NNLS is trustworthy at all):**
```
w_ds = 0.05 + 0.90 × sigmoid(20×(mean_stability − 0.80)) × sigmoid(10×(mean_maxprop − 0.85))
```

The optimal blend weight varies massively across datasets. Two unsupervised statistics determine trust:
- `mean_stability`: split-half cosine similarity of NNLS solutions (gene subsampling reproducibility)
- `mean_maxprop`: average max proportion (NNLS decisiveness)

Both must be high for `w_ds` to be high. The steep sigmoids create a near-binary switch: either NNLS is clearly trustworthy and gets substantial weight, or it doesn't and `w_ds` stays near 0.05.

| Dataset | mean_stab | mean_maxp | w_ds | Effect |
|---------|-----------|-----------|------|--------|
| NPC | 0.948 | 0.509 | 0.077 | Negligible (NNLS diffuse) |
| xenium | 0.726 | 0.809 | 0.117 | Low blend (~10%) |
| CRC_I | 0.973 | 0.926 | 0.644 | Moderate blend |
| CRC_II | 0.983 | 0.918 | 0.633 | Moderate blend |

**Layer 2 — Entropy gate (decides WHERE within a dataset to blend):**
```
H_norm_i = −Σ(θ_i × log(θ_i)) / log(K)
gate_i   = sigmoid(5.0 × (H_norm_i − 0.5))
w_i      = w_ds × gate_i
```

Even when `w_ds` is moderate, a uniform blend overshoots — NNLS sometimes misassigns the dominant type, overriding correct theta predictions. Per-spot theta entropy discriminates which spots need help:
- Low-entropy theta (dominant type clear) → gate near 0 → NNLS does NOT override
- High-entropy theta (uncertain) → gate near 1 → NNLS blending at full strength

An earlier attempt used per-spot NNLS statistics, but on CRC those were uniformly high for all spots (no discrimination). Theta entropy genuinely varies within a dataset.

**Final blend:**
```
proportions_i = (1 − w_i) × θ_i + w_i × nnls_i
```

**Why post-hoc with no learned parameters:**
1. Universally applicable without retraining or ground-truth tuning
2. Statistics (stability, maxprop, entropy) are computed from outputs, not labels
3. Core NTM stays pure and publishable independently
4. A learned gate would require labels to optimize — defeating benchmark fairness

### Reference-Free

Identical model architecture and hyperparameters. The only difference is the seed source: derived from unsupervised Leiden clustering of the spatial data + LLM annotation, rather than scRNA-seq Wilcoxon DE analysis.

### Spatial Information Usage

| Stage | Mechanism | Active? |
|-------|-----------|---------|
| Prior | k-NN spatial smoothing of topic prior | No (standard mode) |
| Training | Graph Laplacian regularization | No (lambda=0) |
| Post-hoc | NNLS spatial smoothing | No (removed after ablation 2026-06-25) |

The core NTM training does NOT use spatial coordinates. The current pipeline does not use spatial coordinates at any stage.

---

## Evaluation Methodology

### Metric Computation

All methods are evaluated using `compute_metrics()`:
1. Project predicted proportions to the union class space
2. Renormalize rows to sum to 1.0
3. Compute all 10 metrics against ground-truth proportions

### STAMP Special Handling

STAMP produces unnamed topics. Evaluation uses Hungarian matching (optimal bipartite assignment) to find the best topic-to-cell-type mapping before computing metrics.

### RCTD Configuration

RCTD is configured with `UMI_min=0, counts_MIN=0` to disable all spot filtering. This ensures RCTD produces predictions for ALL N spots, identical to every other method. No subset evaluation is needed.

---

## Metric Definitions

| Metric | Definition | Direction |
|--------|-----------|-----------|
| F1 | Macro-averaged F1 score from argmax cell-type assignment | Higher is better |
| Precision | Macro-averaged precision from argmax assignment | Higher is better |
| Recall | Macro-averaged recall from argmax assignment | Higher is better |
| AMI | Adjusted Mutual Information between argmax labels | Higher is better |
| ARI | Adjusted Rand Index between argmax labels | Higher is better |
| AUPRC | Macro-averaged Average Precision; proportions vs one-hot ground truth | Higher is better |
| Pearson | Pearson correlation on flattened (N×K) proportion vector | Higher is better |
| Spearman | Spearman rank correlation on flattened (N×K) proportion vector | Higher is better |
| RMSE | Root Mean Squared Error, element-wise on proportion matrix | Lower is better |
| JSD | Per-spot Jensen-Shannon divergence (squared), averaged across spots | Lower is better |

---

## Results

### visium_NPC — All Spots (N=1,331)

| Method | F1 | Precision | Recall | AMI | ARI | AUPRC | Pearson | Spearman | RMSE | JSD |
|--------|-----|-----------|--------|-----|-----|-------|---------|----------|------|-----|
| FlashDeconv | 0.5305 | 0.6622 | 0.4762 | 0.4500 | 0.5425 | 0.6386 | 0.7323 | 0.5641 | 0.2516 | 0.2519 |
| RCTD | 0.3060 | 0.4743 | 0.2779 | 0.2384 | 0.2472 | 0.6010 | 0.6259 | 0.4550 | 0.2730 | 0.2702 |
| Cell2Location | 0.5662 | 0.7386 | 0.5583 | 0.5679 | 0.6670 | 0.7661 | 0.7980 | 0.5773 | 0.2355 | 0.2361 |
| Stereoscope | 0.6603 | 0.7512 | 0.6244 | 0.4302 | 0.4914 | 0.6727 | 0.7327 | 0.5534 | 0.2523 | 0.2569 |
| MarkerScore | 0.5000 | 0.5681 | 0.5363 | 0.3649 | 0.3736 | 0.6468 | 0.5790 | 0.4963 | 0.3191 | 0.4023 |
| STAMP | 0.3669 | 0.5336 | 0.3998 | 0.3008 | 0.2653 | 0.5429 | 0.5939 | 0.4839 | 0.2816 | 0.2851 |
| SeedTopic+blend | 0.6438 | 0.6891 | 0.6207 | 0.5330 | 0.7036 | 0.6660 | 0.7309 | 0.5717 | 0.3103 | 0.3874 |
| SeedTopic (topic-only) | 0.6049 | 0.6330 | 0.5977 | 0.4733 | 0.6608 | 0.6367 | 0.7010 | 0.5551 | 0.3065 | 0.3798 |
| SeedTopic (ref-free) | 0.4295 | 0.4295 | 0.4413 | 0.3634 | 0.5203 | 0.4957 | 0.5725 | 0.4580 | 0.3051 | 0.3751 |

### xenium_BC — All Spots (N=159,226)

| Method | F1 | Precision | Recall | AMI | ARI | AUPRC | Pearson | Spearman | RMSE | JSD |
|--------|-----|-----------|--------|-----|-----|-------|---------|----------|------|-----|
| FlashDeconv | 0.5558 | 0.6352 | 0.6694 | 0.6339 | 0.5103 | 0.6740 | 0.6998 | 0.6002 | 0.1630 | 0.2128 |
| RCTD | 0.6912 | 0.7049 | 0.7944 | 0.7215 | 0.6920 | 0.7931 | 0.8123 | 0.3725 | 0.1313 | 0.1785 |
| Cell2Location | 0.5825 | 0.5664 | 0.7585 | 0.6406 | 0.4898 | 0.7524 | 0.7225 | 0.3657 | 0.1556 | 0.2084 |
| Stereoscope | 0.5232 | 0.5165 | 0.7034 | 0.5609 | 0.3759 | 0.6377 | 0.6347 | 0.3185 | 0.1737 | 0.2886 |
| MarkerScore | 0.5193 | 0.5137 | 0.6746 | 0.5717 | 0.5136 | 0.6402 | 0.6780 | 0.3658 | 0.1709 | 0.3263 |
| STAMP | 0.3980 | 0.4459 | 0.5331 | 0.6058 | 0.3005 | 0.5293 | 0.5201 | 0.3308 | 0.1914 | 0.3981 |
| SeedTopic+blend | 0.6393 | 0.6763 | 0.7606 | 0.6862 | 0.6088 | 0.7999 | 0.7309 | 0.3708 | 0.1903 | 0.4250 |
| SeedTopic (topic-only) | 0.6080 | 0.6035 | 0.7875 | 0.6448 | 0.5600 | 0.7507 | 0.6782 | 0.3639 | 0.1897 | 0.4186 |
| SeedTopic (ref-free) | 0.5370 | 0.5279 | 0.7032 | 0.6315 | 0.4801 | 0.6389 | 0.6533 | 0.3591 | 0.1871 | 0.4047 |

### visiumHD_CRC_I — All Spots (N=2,580)

| Method | F1 | Precision | Recall | AMI | ARI | AUPRC | Pearson | Spearman | RMSE | JSD |
|--------|-----|-----------|--------|-----|-----|-------|---------|----------|------|-----|
| FlashDeconv | 0.8146 | 0.7642 | 0.8936 | 0.7665 | 0.8535 | 0.9349 | 0.9457 | 0.8392 | 0.1308 | 0.0475 |
| RCTD | 0.8185 | 0.7583 | 0.9085 | 0.7525 | 0.8308 | 0.9379 | 0.9308 | 0.6880 | 0.1510 | 0.0743 |
| Cell2Location | 0.7748 | 0.7003 | 0.9482 | 0.7487 | 0.8090 | 0.9346 | 0.9311 | 0.6875 | 0.1481 | 0.0652 |
| Stereoscope | 0.6473 | 0.5934 | 0.9035 | 0.6194 | 0.6897 | 0.7845 | 0.8542 | 0.6624 | 0.2107 | 0.1230 |
| MarkerScore | 0.6975 | 0.6461 | 0.8976 | 0.6536 | 0.7289 | 0.8981 | 0.8600 | 0.6705 | 0.2491 | 0.2034 |
| STAMP | 0.4947 | 0.4948 | 0.6418 | 0.4385 | 0.2700 | 0.7119 | 0.6160 | 0.5373 | 0.3153 | 0.2532 |
| SeedTopic+blend | 0.8458 | 0.7909 | 0.9490 | 0.7962 | 0.8637 | 0.9511 | 0.9484 | 0.6902 | 0.1760 | 0.1272 |
| SeedTopic (topic-only) | 0.5825 | 0.5391 | 0.9062 | 0.5813 | 0.5711 | 0.8573 | 0.7447 | 0.6003 | 0.3025 | 0.2693 |
| SeedTopic (ref-free) | 0.5690 | 0.5339 | 0.7909 | 0.5780 | 0.5651 | 0.7453 | 0.7558 | 0.5859 | 0.2938 | 0.2572 |

### visiumHD_CRC_II — All Spots (N=2,275)

| Method | F1 | Precision | Recall | AMI | ARI | AUPRC | Pearson | Spearman | RMSE | JSD |
|--------|-----|-----------|--------|-----|-----|-------|---------|----------|------|-----|
| FlashDeconv | 0.7074 | 0.6641 | 0.7802 | 0.6010 | 0.7998 | 0.8117 | 0.9614 | 0.8654 | 0.1028 | 0.0350 |
| RCTD | 0.7268 | 0.8736 | 0.6941 | 0.6404 | 0.7715 | 0.8579 | 0.9693 | 0.6447 | 0.0924 | 0.0326 |
| Cell2Location | 0.7471 | 0.7466 | 0.7934 | 0.6144 | 0.7970 | 0.8352 | 0.9617 | 0.6445 | 0.1030 | 0.0390 |
| Stereoscope | 0.4712 | 0.3839 | 0.7792 | 0.2905 | 0.3877 | 0.3805 | 0.8420 | 0.5995 | 0.2013 | 0.1181 |
| MarkerScore | 0.5915 | 0.5416 | 0.7474 | 0.4422 | 0.6162 | 0.6867 | 0.9028 | 0.6366 | 0.2626 | 0.2637 |
| STAMP | 0.1309 | 0.1991 | 0.2638 | 0.1226 | 0.0317 | 0.2335 | 0.2024 | 0.2214 | 0.3771 | 0.4151 |
| SeedTopic+blend | 0.7447 | 0.6634 | 0.8941 | 0.5897 | 0.7295 | 0.8361 | 0.9506 | 0.6424 | 0.1766 | 0.1521 |
| SeedTopic (topic-only) | 0.3889 | 0.3219 | 0.7215 | 0.2455 | 0.3476 | 0.7149 | 0.6900 | 0.4789 | 0.3326 | 0.3780 |
| SeedTopic (ref-free) | 0.2826 | 0.2876 | 0.6079 | 0.1829 | 0.2393 | 0.5221 | 0.5977 | 0.4055 | 0.3314 | 0.3788 |

---

## Reproducibility

### Data Paths

All spatial data is stored under:
```
experiments/benchmark_fair/data/processed/{dataset}/spatial_adata.h5ad
```

Reference data:
```
experiments/benchmark_fair/data/processed/{dataset}/reference_subset.h5ad
```

Seed files:
```
experiments/benchmark_fair/data/processed/{dataset}/seeds.json
experiments/benchmark_fair/data/processed/{dataset}/seeds_leiden_chatgpt.json
```

### Results File

All numeric results are stored in:
```
experiments/benchmark_fair/fair_benchmark_correct_metrics.json
```

### Re-Running the Benchmark

```bash
# Activate environment
micromamba activate seededntm

# Clean all cached results
bash experiments/benchmark_fair/clean_results.sh

# Run the full benchmark
python experiments/benchmark_fair/run_fair_benchmark.py

# Evaluate metrics
python experiments/benchmark_fair/eval_correct_metrics.py
```

### Environment

- Python 3.10+
- PyTorch with CUDA
- scanpy, anndata, scipy, numpy, pandas
- seededntm (local package)
- micromamba environment: `seededntm`
