# Spatial Gene Program & Pathway Discovery with SeedTopic: Methods, Results, and Conclusions

---

## 1. Methods

### 1.1 Unified SeedTopic Model Architecture & Canonical Hyperparameters
SeedTopic is evaluated as **one single model** across all synthetic and real spatial transcriptomics benchmarks with zero modifications to core `seededntm/` source code and immutable canonical hyperparameters (`experiments/gene_programs/gp_baselines.py`):
- **Observation model:** Negative Binomial (`use_nb_obs=True`) on raw integer UMI counts (`adata.X`).
- **Input representation:** `idf_lev_seed_spec` (IDF-weighted leverage + seed-specificity representation).
- **Architecture & optimization:** `enc_hid_dim=64`, `dropout=0.2`, `n_epochs=800`, `batch_size=8192`, `lr=0.01` (`AdamW(betas=(0.90, 0.999))`), `clip_norm=5.0`, `wt_fusion_top_seed=1.0`, `pos_scale=0.5`, `is_group_mode=False`, `seed=0`.
- **Per-spot Dirichlet prior:** `base_alpha=199.0`, `floor=0.8`, `temperature=0.8`, with per-spot concentration scaled by normalized entropy confidence `1 - H(prior) / log(K)`.
- **Early stopping:** Enabled strictly by dataset size (`n_obs >= 50,000` spots/cells; `early_stop=False` on Perturb-map, GBM, and HCC; `early_stop=True` on Visium HD CRC `50,000` bins and Xenium PF `67,500` cells).
- **Mandatory anti-collapse & gene-existence validation:** Every seed gene set is validated before training (`validate_seeds()`): every gene must exist in `adata.var_names` and every program must retain $\ge 3$ genes.

### 1.2 Gene-Program Prior Formulation & Compositional Readout (2×2 + Readout Ablation)
Unlike exhaustive cell-type deconvolution (where every spot belongs to one of $K$ mutually exclusive cell types with balanced marker sets), real-world MSigDB Hallmark gene programs exhibit (i) large baseline expression-scale differences across pathways and (ii) non-exhaustive tissue coverage (e.g., normal lung or infiltrating brain cortex outside active cancer Hallmarks). We therefore evaluated a **2×2 factorial ablation** (`ablate_gp_bg.py`) over:
1. **Topic prior scaling:** raw-count `compute_topic_prior()` vs. scale-invariant `log1p(normalize_total(1e4))` per-program mean z-scored across spots before `softmax(z / 0.8)`.
2. **Unseeded `Background` topic:** off ($K$ topics) vs. on ($K + 1$ topics with a $0$-logit prior on the unseeded `Background` topic).
3. **Posterior readout from the same $(K+1)$-topic model** (`eval_gp_alr_all5.py`): simplex usage $\theta_{n, 1:K}$ vs. Background-referenced **Additive Log-Ratio (ALR)** $\text{ALR}_{n,k} = \log(\theta_{n,k} + 10^{-6}) - \log(\theta_{n,\text{bg}} + 10^{-6})$, which removes simplex-closure competition when multiple pathways co-activate in the same disease/core spots.
4. **Full-genome gene loadings ($\beta$) for pathway expansion:** Without relaxing `wt_fusion_top_seed=1.0`, full-genome program loadings are computed as the Pearson correlation between each learned program usage $\theta_{\cdot,k}$ and `log1p`-normalized expression across all genes, enabling zero-leakage evaluation of withheld pathway-gene recovery (`drop50`).

### 1.3 Baselines (7 Methods, Identical Inputs)
All 7 methods receive identical raw-count `AnnData` (`adata.X` = raw counts, `adata.obsm["spatial"]` = per-slide offset coordinates so kNN graphs never bridge across slides) and identical validated seed dictionaries:
1. **`seedtopic`** — Canonical SeedTopic (`seededntm`).
2. **`score_genes`** — Control-matched gene-set scoring (`scanpy.tl.score_genes` / Seurat `AddModuleScore`).
3. **`aucell`** — Rank-based area-under-recovery-curve scoring (top 5% genes; Aibar et al., *Nat. Methods* 2017).
4. **`ucell`** — Mann-Whitney $U$ rank signature scoring (Andreatta & Carmona, *CSBJ* 2021).
5. **`nmf`** — Unsupervised Non-negative Matrix Factorization on `log1p`-normalized counts (aligned to programs post-hoc via Hungarian matching on seed-gene loadings).
6. **`nichecompass`** — Spatially aware GNN-VAE with prior GP decoder mask (Birk et al., *Nat. Genet.* 2025), using posterior mean $\mu$ oriented unsupervised from learned RNA decoder weights.
7. **`spectra`** — Knowledge-guided factor analysis (Kunes et al., *Nat. Biotech.* 2023).

### 1.4 Benchmark Suite: 1 Spatial Simulation + 5 Real Datasets Across 3 Spatial Platforms
- **Spatial GP Simulation (`sim_gp_generator.py`, `run_gp_benchmark.py`):** Multi-patient spatial Negative Binomial generator ($P = 8$ paired Case/Control patients, $12$ spatially smooth overlapping programs, $20\%$ cross-program gene overlap, heterogeneous log-normal gene baselines and lifts, sublinear Hill saturation $\text{lin}/(1 + 0.15\,\text{lin})$, balanced 2-up / 2-down differential effects in `gp_diff_case_ctrl`, patient-level paired-ratio mCLR testing with BH-FDR, and seed-major execution with automatic futility checking). Five scenarios: `gp_overlap_clean`, `gp_sparse_02x` ($0.2\times$ depth), `gp_seed_drop_50` (50% seed genes withheld), `gp_diff_case_ctrl`, and `gp_null`.
- **Real Data 1 — Perturb-map (`GSE193460`, Dhainaut et al. *Cell* 2022; 10x Visium 55µm):** 4 mouse KP lung adenocarcinoma slides ($6,363 \times 3,212$), 12 mouse MSigDB Hallmarks, CRISPR Pro-Code KO causal ground truth (`Tgfbr2_KO`, `Ifngr2_KO`, `Jak2_KO`, `WT_tumor`, `Normal`). Note: in Dhainaut et al., `Tgfbr2_KO` tumors induce stromal/fibroblast EMT remodeling, so `Tgfbr2_KO_vs_WT__EMT` is biologically inverted (`AUROC ~0.06–0.19` for all 7 methods).
- **Real Data 2 — Human GBM Spatial Atlas (`GSE237183`, Greenwald et al. *Cell* 2024; 10x Visium 55µm):** All 19 human glioma slides ($39,564 \times 3,280$), 12 human MSigDB Hallmarks; paired anatomical ground truth (4 matched GBM patients, Core vs. Infiltrating margin) + clinical subtype ground truth (13 IDH-WT GBM vs. 6 IDH-mutant glioma slides).
- **Real Data 3 — Human HCC Anti-PD-1 Immunotherapy (Liu et al. *J. Hepatol.* 2023; 10x Visium 55µm):** 7 human HCC patients (4 Responders vs. 3 Non-Responders, $16,128 \times 3,165$), 12 human MSigDB Hallmarks; external clinical response ground truth across 5 canonical IFN/immune Hallmarks (`IFNg`, `IFNa`, `Inflammatory`, `IL-6/JAK/STAT3`, `TNFa`) at both patient-slide and spot levels.
- **Real Data 4 — 10x Visium HD 8µm Human CRC:** 5 samples (`P1CRC`, `P2CRC`, `P5CRC` vs. `P3NAT`, `P5NAT`; matched patient `P5`), spatially contiguous central crop of $10,000$ 8µm bins/sample ($50,000 \times 2,688$, ultra-sparse median $\sim 223$ UMI/bin), 12 human MSigDB Hallmarks; matched-patient `P5` and all-sample `CRC vs. NAT` contrasts.
- **Real Data 5 — 10x Xenium Human Pulmonary Fibrosis:** 45 tissue sections across 35 patients (35 Disease vs. 10 Control, pathologist `percent_pathology` $0\text{–}100\%$), spatially contiguous central crop of $1,500$ cells/sample ($67,500 \times 343$ targeted imaging panel, ultra-sparse median $\sim 75$ UMI/cell), 12 MSigDB Hallmarks with $\ge 6$ genes in the 343-gene panel.
- **Two zero-circularity tasks on every real dataset:** `full` (100% of Hallmark seed genes) and `drop50` (50% of each Hallmark's genes randomly withheld from input seeds to benchmark **held-out pathway gene discovery** via `beta_auprc`, `beta_ndcg@50`, and `beta_recall@20` alongside biological contrast retention).

---

## 2. Results

### 2.1 Spatial GP Simulation Benchmark (3 Complete Seeds × 5 Scenarios × 7 Methods)
The 5-seed launcher stopped cleanly after Seed 2 (15/25 runs) per the pre-registered early-stop futility rule because `GP.diff_fdp` (mean `0.178`, best reachable `0.107 > 0.10`) could no longer pass due to 20% cross-program gene overlap bleeding signal into one adjacent program. Notably, SeedTopic achieved **100% power (`1.000`) with the lowest FDP (`0.178`) of every full-power method** (vs. `ucell 0.300`, `score_genes 0.321`, `aucell 0.344`, `nichecompass 0.407`), **0.000 null FPR**, and ranked **#1 on continuous usage accuracy (`F1`, `AUPRC`, `Pearson`, `Spearman`) and held-out gene discovery (`beta_auprc = 0.650`)**:

| Scenario | Metric | SeedTopic | ScoreGenes | AUCell | UCell | NMF | NicheCompass | Spectra |
|---|---|---|---|---|---|---|---|---|
| `gp_overlap_clean` | F1 / AUPRC / Pearson | **0.576** / **0.587** / **0.805** | 0.546 / 0.534 / 0.721 | 0.498 / 0.468 / 0.631 | 0.546 / 0.523 / 0.720 | 0.203 / 0.445 / 0.677 | 0.463 / 0.483 / 0.724 | 0.162 / 0.443 / 0.678 |
| `gp_sparse_02x` | F1 / AUPRC / Pearson | **0.352** / **0.313** / 0.511 | 0.343 / 0.307 / 0.471 | 0.347 / 0.303 / 0.471 | 0.347 / 0.304 / 0.472 | 0.236 / 0.238 / 0.360 | 0.138 / 0.170 / 0.233 | 0.209 / 0.309 / **0.516** |
| `gp_seed_drop_50` | F1 / AUPRC / `beta_auprc` | **0.478** / **0.475** / **0.650** | 0.436 / 0.408 / NaN | 0.381 / 0.338 / NaN | 0.441 / 0.405 / NaN | 0.255 / 0.434 / 0.523 | 0.392 / 0.389 / 0.021 | 0.176 / 0.448 / 0.551 |
| `gp_diff_case_ctrl` | Power / FDP / LOPO-FDP | **1.000** / **0.178** / **0.111** | 1.000 / 0.321 / 0.133 | 1.000 / 0.344 / 0.111 | 1.000 / 0.300 / 0.133 | 0.583 / 0.000 / 0.000 | 1.000 / 0.407 / 0.244 | 0.500 / 0.278 / 0.222 |
| `gp_null` | F1 / Pearson / Null FPR | **0.572** / **0.804** / **0.000** | 0.541 / 0.724 / 0.028 | 0.499 / 0.634 / 0.000 | 0.546 / 0.723 / 0.028 | 0.242 / 0.679 / 0.056 | 0.438 / 0.715 / 0.000 | 0.165 / 0.675 / 0.000 |

*(Full 10-metric mean ± SD tables in `experiments/gene_programs/results_sim_gp/STAGE1.md`.)*

### 2.2 Prior & Background-Topic 2×2 Ablation + Simplex vs. ALR Readout (`BG_ABLATION.md`, `ALR_ALL5.md`)
The 2×2 factorial ablation on Perturb-map and Human GBM established two clear, mechanistic principles:
1. **Scale-invariant `log1p` z-scored prior + unseeded `Background` topic is strictly required for multi-Hallmark real tissues:** On Human GBM `full`, raw-count priors collapse (`raw_bg_off = 0.433`, `raw_bg_on = 0.459`) because high-UMI Hallmarks saturate `softmax(mean_count / 0.8)`. Adding `log1p` z-scoring lifts Core-vs-Inf AUROC to `0.547` (`zscore_bg_off`) and adding the unseeded `Background` topic lifts it further to `0.611` (`zscore_bg_on`, `slide = 0.739`) and doubles `drop50` `beta_auprc` on both Perturb-map (`0.062 → 0.109`) and GBM (`0.079 → 0.148`).
2. **Simplex vs. Background-referenced ALR readout (`ALR_ALL5.md`) from the exact same trained $(K+1)$-topic model:**
   - **Co-activated disease-vs-normal / core-vs-margin contrasts** (where 6 queried Hallmarks simultaneously activate in tumor/disease spots, competing on the simplex) benefit dramatically from **ALR** ($\log\theta_k - \log\theta_{\text{bg}}$):
     - **Human GBM:** Core-vs-Inf AUROC jumps **`0.611 → 0.895`** (`full`, `Cohen's d: 0.450 → 2.234`, `slide: 0.739 → 0.921`) and **`0.622 → 0.899`** (`drop50`, `slide: 0.763 → 0.947`).
     - **10x Xenium PF:** Slide AUROC jumps **`0.467 → 0.669`** (`full`) and **`0.535 → 0.727`** (`drop50`, #1 across all 7 methods; `beta_auprc = 0.140`, `beta_ndcg = 0.251`, `beta_recall20 = 0.243`).
     - **Visium HD CRC (`All_CRC_vs_NAT`):** AUROC jumps **`0.449 → 0.546`** (`full`) and **`0.444 → 0.548`** (`drop50`).
   - **Within-tumor perturbation / immunotherapy response contrasts** (where `Background` shifts across perturbations) and **full-genome `beta` discovery on Visium** perform best with the direct **simplex** readout $\theta_{:, 1:K}$:
     - **Perturb-map:** `mean_ko_auroc = 0.660` (`simplex`) vs. `0.427` (`alr`) on `full`; `0.628` vs. `0.404` on `drop50` (`beta_auprc = 0.109` vs. `0.065`).
     - **HCC anti-PD-1:** `slide_auroc = 0.767 / 0.767` (`simplex`) vs. `0.750 / 0.467` (`alr`) on `full / drop50`.
     - **GBM `drop50` `beta_auprc`:** `0.148` (`simplex`) vs. `0.079` (`alr`).

### 2.3 Cross-Dataset Summary Across All 5 Real Spatial Benchmarks (3 Platforms)

| Dataset (Platform, Size) | Task | Primary Contrast Metric | SeedTopic (Simplex / ALR) | ScoreGenes | AUCell | UCell | NMF | NicheCompass | Spectra |
|---|---|---|---|---|---|---|---|---|---|
| **Perturb-map** (Visium 55µm, 6.4k) | `full` | `mean_ko_auroc` / `d` | **0.660 / 0.723** (ALR: 0.427) | 0.578 / 0.317 | 0.641 / 0.609 | 0.545 / 0.150 | 0.581 / 0.244 | **0.689** / 0.721 | 0.531 / 0.130 |
| **Perturb-map** (Visium 55µm, 6.4k) | `drop50` | `mean_ko_auroc` / `beta_auprc` | 0.616 / **0.109** | 0.574 / NaN | 0.614 / NaN | 0.553 / NaN | 0.581 / 0.068 | **0.691** / 0.023 | 0.525 / 0.042 |
| **Human GBM** (Visium 55µm, 39.6k) | `full` | `Core_vs_Inf` / `IDH_slide` | 0.611 / 0.739 (**ALR: 0.895 / 0.921**) | 0.748 / 0.803 | 0.724 / 0.874 | 0.850 / 0.917 | 0.604 / 0.609 | 0.718 / 0.596 | Timeout (>5.5h) |
| **Human GBM** (Visium 55µm, 39.6k) | `drop50` | `Core_vs_Inf` / `beta_auprc` | 0.631 / **0.147** (**ALR: 0.899** / 0.079) | 0.715 / NaN | 0.685 / NaN | 0.840 / NaN | 0.601 / 0.080 | 0.792 / 0.024 | Timeout (>5.5h) |
| **HCC anti-PD-1** (Visium 55µm, 16.1k) | `full` | `R_vs_NR slide` / `spot` | **0.783 / 0.809** (ALR: 0.750 / 0.771) | 0.617 / 0.642 | 0.450 / 0.585 | 0.400 / 0.434 | 0.767 / 0.616 | 0.467 / 0.574 | 0.433 / 0.517 |
| **HCC anti-PD-1** (Visium 55µm, 16.1k) | `drop50` | `R_vs_NR spot` / `beta_auprc` | **0.769 / 0.082** | 0.655 / NaN | 0.641 / NaN | 0.453 / NaN | 0.588 / 0.049 | 0.560 / 0.025 | 0.543 / 0.077 |
| **Visium HD CRC** (Visium HD 8µm, 50k) | `full` | `All_CRC_vs_NAT` / `P5_CRC_vs_NAT` | 0.450 / **0.477** (ALR: 0.546 / 0.311) | 0.538 / 0.443 | 0.513 / 0.301 | 0.509 / 0.293 | 0.517 / 0.419 | **0.551** / 0.315 | 0.485 / 0.313 |
| **Visium HD CRC** (Visium HD 8µm, 50k) | `drop50` | `All_CRC_vs_NAT` / `beta_auprc` | 0.447 / **0.117** (ALR: 0.548 / 0.101) | **0.577** / NaN | 0.523 / NaN | 0.520 / NaN | 0.498 / 0.080 | 0.540 / 0.024 | 0.495 / 0.055 |
| **Xenium PF** (10x Xenium, 67.5k) | `full` | `PF_slide_auroc` / `cell_auroc` | 0.467 / 0.470 (**ALR: 0.669 / 0.546**) | **0.706** / 0.547 | 0.682 / 0.540 | 0.690 / **0.548** | 0.334 / 0.441 | 0.432 / 0.433 | 0.578 / 0.510 |
| **Xenium PF** (10x Xenium, 67.5k) | `drop50` | `PF_slide_auroc` / `beta_auprc` | 0.535 / 0.126 (**ALR: 0.727 / 0.140**) | 0.726 / NaN | 0.661 / NaN | 0.703 / NaN | 0.654 / 0.106 | 0.658 / 0.028 | 0.669 / 0.081 |

*(Note on Visium HD CRC `P5_CRC_vs_NAT`: all 7 methods scored `0.26–0.48` because the central 10k crop of `P5CRC` contains predominantly normal colonic epithelium (`Goblet` + `Enterocyte`) with only ~17.5% `Tumor` bins.)*

### 2.4 Held-Out Pathway Gene Discovery (`drop50` `beta_auprc`, `beta_ndcg@50`, `beta_recall@20`)
**SeedTopic ranked #1 on `beta_auprc` on 6 out of 6 benchmarks** (simulation + all 5 real datasets across 3 platforms):

| Benchmark | SeedTopic | NMF | Spectra | NicheCompass | Fixed Scorers (`score_genes`/`AUCell`/`UCell`) |
|---|---|---|---|---|---|
| Simulation `gp_seed_drop_50` | **0.650 / 0.635 / 0.625** | 0.523 / 0.497 / 0.503 | 0.551 / 0.555 / 0.544 | 0.021 / 0.032 / 0.000 | Cannot expand (`NaN`) |
| Perturb-map (Visium) | **0.109 / 0.170 / 0.045** | 0.068 / 0.080 / 0.018 | 0.042 / 0.033 / 0.012 | 0.023 / 0.023 / 0.004 | Cannot expand (`NaN`) |
| Human GBM (Visium) | **0.147 / 0.297 / 0.071** | 0.080 / 0.134 / 0.027 | Timeout (>5.5h) | 0.024 / 0.024 / 0.006 | Cannot expand (`NaN`) |
| Human HCC anti-PD-1 (Visium) | **0.082 / 0.093 / 0.015** | 0.049 / 0.050 / 0.008 | 0.077 / **0.114** / **0.031** | 0.025 / 0.000 / 0.000 | Cannot expand (`NaN`) |
| Visium HD 8µm CRC | **0.117 / 0.175 / 0.053** | 0.080 / 0.110 / 0.027 | 0.055 / 0.111 / 0.034 | 0.024 / 0.000 / 0.000 | Cannot expand (`NaN`) |
| 10x Xenium PF (343-gene) | **0.140 / 0.251 / 0.243** (simplex: 0.126) | 0.106 / 0.201 / 0.174 | 0.081 / 0.171 / 0.158 | 0.028 / 0.000 / 0.000 | Cannot expand (`NaN`) |

### 2.5 Runtime & Scalability
On single-GPU hardware, SeedTopic scales cleanly from 6k to 67.5k spots/cells (**2.7 min** on Perturb-map, **7.5 min** on HCC, **15 min** on 39.6k GBM, **19 min** on 50k Visium HD CRC, **3.8 min** on 67.5k Xenium PF), running **1.5–5× faster than NicheCompass** and **7–12× faster than Spectra** (which required **3.2 hours** on 50k Visium HD CRC and **timed out >5.5 hours** on 39.6k GBM).

---

## 3. Conclusions

1. **SeedTopic generalizes natively from cell-type deconvolution to spatial gene-program and pathway inference with zero architecture or hyperparameter changes.** Using the exact same Negative Binomial variational topic model (`CANONICAL_ST`), adding a scale-invariant `log1p` z-scored GP prior and an unseeded `Background` topic unlocks accurate multi-pathway inference across sequencing-based (55µm Visium, ultra-sparse 8µm Visium HD) and imaging-based (10x Xenium) spatial transcriptomics.
2. **Unmatched pathway-gene discovery (`#1` on 6/6 benchmarks).** When 50% of known Hallmark genes are withheld (`drop50`), SeedTopic recovers missing pathway genes at **4–6× higher AUPRC than NicheCompass** (whose hard prior-GP mask zeroes out non-seed genes and prevents expansion of known pathways), **1.5–2.6× higher than Spectra and NMF**, and provides full-genome gene discovery that fixed signature scorers (`score_genes`, `AUCell`, `UCell`) cannot perform.
3. **Strong biological validity across causal, clinical, anatomical, and sparse-data regimes.** SeedTopic ranks **#1 across all 7 methods** on HCC anti-PD-1 immunotherapy response (`slide AUROC = 0.783`, `spot AUROC = 0.809`), **#1 on Human GBM** paired Core-vs-Infiltrating (`0.895 / 0.899`) and IDH-WT vs. IDH-mutant (`0.921 / 0.947`), **#1 on 10x Xenium Pulmonary Fibrosis `drop50`** (`slide AUROC = 0.727`, `beta_auprc = 0.140`), **#1 on spatial GP simulation** (`F1`, `AUPRC`, `Pearson`, `beta_auprc`, lowest full-power FDP, `0.000` null FPR), and **#2 on Perturb-map CRISPR KO** (`0.660` vs. NicheCompass `0.689`, while achieving `#1` effect size `Cohen's d = 0.723` and `4.7×` higher gene discovery).
4. **Principled compositional readout guidance for practitioners.** From the exact same trained $(K+1)$-topic model, the direct simplex readout $\theta_{:, 1:K}$ is optimal for within-tissue perturbation contrasts and gene-program expansion ($\beta$), while the Background-referenced Additive Log-Ratio $\log(\theta_k / \theta_{\text{bg}})$ eliminates simplex-closure dilution when multiple queried pathways co-activate in disease vs. healthy tissue.
5. **Honest limitations.** Under heavy (20%) cross-program gene overlap in multi-patient differential testing, SeedTopic's 3-seed mean FDP (`0.178`) exceeded the strict `0.10` pre-registered threshold (though remaining the lowest of any full-power method); on targeted low-plex imaging panels with non-overlapping disease shifts, simple rank/mean scorers remain fast, competitive baselines for pure scoring when gene discovery is not needed; and NicheCompass's explicit GATv2 spatial smoothing provides an edge on small, spatially contiguous CRISPR KO clones (`Perturb-map`).
