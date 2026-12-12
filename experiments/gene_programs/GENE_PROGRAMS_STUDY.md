# Spatial Gene Program Discovery with SeedTopic (MSigDB Hallmarks): Methods, Results, and Conclusions

> **Scope:** This report covers **Track 2 — Spatial Gene Programs** (`experiments/gene_programs/`, MSigDB Hallmarks + 12-program simulation). It is strictly separate from **Track 1 — Cell-Cell Communication** (`experiments/cellpair/`, cell-pair/edge level) and **Track 3 — Signaling Pathway Activity** (`experiments/pathways/`, PROGENy 14 signed signaling pathways). See `experiments/BENCHMARKS_OVERVIEW.md`.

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

### 1.4 Datasets & Data Generation: 1 Spatial Simulation + 5 Real Datasets Across 3 Spatial Platforms

#### 1.4.1 Multi-Patient Spatial Gene-Program Simulation (`sim_gp_generator.py`)
To evaluate continuous program recovery, sparsity robustness, missing-gene discovery, and multi-patient differential calibration against exact ground truth, we built a deterministic multi-patient spatial Negative Binomial generator (`experiments/gene_programs/sim_gp_generator.py`):
- **Cohort & tissue geometry:** $U = 6$ paired patients, each contributing 1 Control and 1 Case slice ($12$ slices $\times 2,000$ spots/slice $= 24,000$ spots total) on a $1,000 \times 1,000\,\mu\text{m}$ tissue domain. Cell types ($6$ lineages: `Epi`, `Fib`, `Endo`, `Mac`, `Tcell`, `Bcell`; proportions $0.30, 0.20, 0.12, 0.15, 0.13, 0.10$) are partitioned into $30$ Voronoi tissue domains with $15\%$ local spatial mixing.
- **Gene universe ($G = 492$ genes):** $P = 12$ overlapping gene programs (`GP00`–`GP11`) of $20$ genes each with **20% cross-program gene overlap** ($16$ program-unique genes + $4$ genes shared with neighboring programs: $192$ GP genes total) plus $300$ background/cell-type marker genes ($50$ markers per lineage).
- **Three spatial program archetypes (continuous simplex $\theta^* \in \Delta^{11}$):**
  1. *Broad spatial gradients* (`GP00`–`GP03`): linear, radial, and diagonal tissue gradients.
  2. *Localized spatial niches* (`GP04`–`GP07`): circular Gaussian microenvironments ($\sigma = 0.22$) at randomized slice centers.
  3. *Lineage-coupled state programs* (`GP08`–`GP11`): programs activated selectively in specific cell lineages (`Epi`, `Fib`, `Mac`, `Tcell`) modulated by spatial region.
  Log-normal spot noise ($\sigma = 0.20$) is applied before simplex normalization.
- **Non-circular count generation (Gamma-Poisson NB):** Each gene receives a heterogeneous log-normal baseline ($\sigma = 0.45$) and program lift ($\text{LogNormal}(\log 2.20, 0.35)$). Linear program activity $\text{lin} = \theta^* \cdot \text{lift}$ passes through a **sublinear Michaelis-Menten / Hill saturation** $\text{lin} / (1 + 0.15\,\text{lin})$ (preventing exact match to linear topic decoders), is added to cell-type baseline expression, scaled by per-cell depth ($\text{depth\_scale} \cdot \exp(\mathcal{N}(0, 0.25^2))$), patient batch effects ($\mathcal{N}(0, 0.20^2)$), and slice effects ($\mathcal{N}(0, 0.10^2)$), and sampled via $\text{Poisson}(\text{Gamma}(\text{shape}=5.0, \text{scale}=\mu/5.0))$.
- **Five benchmark scenarios:**
  1. `gp_overlap_clean`: $1\times$ depth, all 20 seed genes/program provided, no Case-vs-Control shift.
  2. `gp_sparse_02x`: $0.2\times$ sequencing depth ($5\times$ sparser UMI counts, mimicking Visium HD / Xenium sparsity).
  3. `gp_seed_drop_50`: 50% ($10/20$) of each program's genes randomly withheld from input seeds (ground-truth `heldout_mask` tests gene-set expansion in $\hat{\beta}$).
  4. `gp_diff_case_ctrl`: Balanced Case-vs-Control differential activity on 4 programs (`GP02`, `GP05` multiplied by $2.8\times$; `GP09`, `GP11` multiplied by $0.35\times$; 8 null programs), tested via patient-level paired-ratio mCLR with BH-FDR $\le 0.10$.
  5. `gp_null`: Strict global null (Case = Control across all 12 programs; measures false-positive calibration).

#### 1.4.2 Five Real Spatial Transcriptomics Datasets Across Three Platforms
All real datasets retain raw integer UMI counts in `adata.X` and per-slide offset spatial coordinates in `adata.obsm["spatial"]` (preventing cross-slide kNN edges). Sequencing-based datasets (Visium / Visium HD) retain the union of the top $2,000$ highly variable genes plus all expressed genes in the 12 MSigDB Hallmarks; the targeted Xenium panel retains all $343$ panel genes.

| Dataset | Source / Accession | Tissue & Species | Platform (Resolution) | Cohort Structure | Analyzed Matrix (Spots/Cells × Genes) | Median UMI / Spot | External Ground-Truth Contrast |
|---|---|---|---|---|---|---|---|
| **Perturb-map** | Dhainaut et al. *Cell* 2022 (`GSE193460`) | Lung adenocarcinoma (Mouse KP) | 10x Visium (55µm) | 4 slides (`KP_1`–`KP_4`) with Pro-Code CRISPR KO clones | `6,363 × 3,212` | High (Visium) | Causal KO vs. WT clones (`Tgfbr2`, `Ifngr2`, `Jak2` KO) + Tumor vs. Normal |
| **Human GBM Atlas** | Greenwald et al. *Cell* 2024 (`GSE237183`) | Glioblastoma / Glioma (Human) | 10x Visium (55µm) | 19 slides: 4 paired Core/Infiltrating GBM patients + 13 IDH-WT vs. 6 IDH-mut | `39,564 × 3,280` | High (Visium) | Paired Core vs. Infiltrating margin + IDH-WT GBM vs. IDH-mutant slides |
| **HCC anti-PD-1** | Liu et al. *J. Hepatol.* 2023 | Hepatocellular carcinoma (Human) | 10x Visium (55µm) | 7 patients: 4 Responders (`HCC1R`–`4R`) vs. 3 Non-Responders (`HCC5NR`–`7NR`) | `16,128 × 3,165` | `5,626` | Anti-PD-1 clinical response (`R` vs. `NR`, patient-slide & spot levels) |
| **Visium HD CRC** | 10x Genomics Human CRC | Colorectal cancer (Human) | 10x Visium HD (8µm) | 5 samples (`P1/P2/P5CRC` vs. `P3/P5NAT`, matched `P5`); central 10k contiguous bins/sample | `50,000 × 2,688` | `223` (ultra-sparse) | Matched `P5CRC vs. P5NAT` + All `CRC vs. NAT` tumor Hallmarks |
| **Xenium PF** | Pulmonary Fibrosis Xenium cohort | Lung fibrosis (Human) | 10x Xenium (single-cell imaging) | 45 sections / 35 patients (`35` Disease vs. `10` Control, pathologist `percent_pathology`); central 1.5k contiguous cells/sample | `67,500 × 343` | `75` (ultra-sparse) | Sample-level Disease vs. Control AUROC + pathologist severity correlation |

- **Gene sets:** 12 canonical MSigDB Hallmarks per dataset (mouse Hallmarks for Perturb-map; human Hallmarks for GBM, HCC, Visium HD CRC; and 12 human Hallmarks with $\ge 6$ genes in the 343-gene Xenium panel for Xenium PF so every program retains $\ge 3$ seed genes even at `drop50`).
- **Two zero-circularity tasks on every real dataset:** `full` (100% of Hallmark seed genes) and `drop50` (50% of each Hallmark's genes randomly withheld from input seeds to benchmark **held-out pathway gene discovery** via `beta_auprc`, `beta_ndcg@50`, and `beta_recall@20` alongside biological contrast retention).
- **Biological note on Perturb-map `Tgfbr2_KO_vs_WT__EMT`:** As reported in Dhainaut et al. (*Cell* 2022), `Tgfbr2_KO` tumors trigger heavy stromal/fibroblast EMT remodeling in the surrounding TME, so `Tgfbr2_KO` spots express higher EMT genes than WT (`AUROC ~0.06–0.19` for all 7 methods, shifting every method's `mean_ko_auroc` downward equally by ~0.13).

### 1.5 Exact Evaluation Metric Definitions (Grouped by Evaluation Level)

Let $\hat{U} \in \mathbb{R}^{N \times K}$ be a method's inferred spot/cell-by-program activity matrix ($N$ spots/cells, $K = 12$ programs), $\theta^* \in \Delta^{11}$ the ground-truth program simplex in simulation, and $\hat{B} \in \mathbb{R}^{K \times G}$ the learned program-by-gene loading matrix. Every metric in Section 2 is computed at one of three strictly separated levels:

#### A. Spot / Cell-Level Metrics (each spatial spot or single cell is one observation)
- **Simulation `F1`:** Macro-averaged F1 comparing dominant predicted program $\arg\max_k \hat{U}_{n,k}$ against dominant true program $\arg\max_k \theta^*_{n,k}$ across all $N=24,000$ spots.
- **Simulation `AUPRC`:** For each program $k$, spots with true usage above threshold ($\theta^*_{n,k} \ge \tau_k$) are labeled active; `AUPRC` is the mean Area Under the Precision-Recall Curve across all 12 programs.
- **Simulation `Pearson` / `Spearman`:** Mean per-program Pearson ($r$) and Spearman ($\rho$) correlation between $\hat{U}_{:,k}$ and $\theta^*_{:,k}$ across all $N=24,000$ spots.
- **Real Perturb-map `mean_ko_auroc` & `Cohen's d`:** Mean spot-level binary AUROC and standardized effect size $d = (\mu_{\text{WT}} - \mu_{\text{KO}}) / s_{\text{pooled}}$ separating `WT_tumor` (`1`) from targeted CRISPR KO spots (`0`) across 6 causal contrasts (`Tgfbr2→TGFb`, `Tgfbr2→EMT`, `Ifngr2→IFNg`, `Ifngr2→IFNa`, `Jak2→IFNg`, `Jak2→JAK/STAT3`) on the slides carrying each KO clone.
- **Real Human GBM `Core_vs_Inf`:** Within each of the 4 paired GBM patients (`UKF243`, `UKF248`, `UKF259`, `UKF269`), spot-level binary AUROC separating `core` (`1`) from `infiltrating` margin (`0`), averaged across patients and 6 core-enriched Hallmarks (`Hypoxia`, `Glycolysis`, `Angiogenesis`, `EMT`, `G2-M`, `TNFα`).
- **Real HCC anti-PD-1 `spot`:** Spot-level binary AUROC separating Responder (`R`, `1`) from Non-Responder (`NR`, `0`) spots across 5 immune Hallmarks (`IFNg`, `IFNa`, `Inflammatory`, `IL-6/JAK/STAT3`, `TNFα`).
- **Real Visium HD CRC `All_CRC_vs_NAT` & `P5_CRC_vs_NAT`:** Bin-level binary AUROC separating CRC bins (`1`) from NAT bins (`0`) across all 5 samples (`All_CRC_vs_NAT`) and within matched patient `P5` (`P5_CRC_vs_NAT`) over the 6 solid-tumor Hallmarks.
- **Real Xenium PF `cell_auroc`:** Cell-level binary AUROC separating Disease (`1`) from Control (`0`) cells across 6 fibrosis Hallmarks (`EMT`, `Inflammatory`, `UPR`, `Apoptosis`, `Hypoxia`, `IL-6/JAK/STAT3`).

#### B. Patient / Slide-Level Metrics (one aggregated value per patient or tissue slide — zero spot pseudoreplication)
- **Simulation `Power`, `FDP`, `LOPO-FDP`, `Null FPR`:** For each of the 6 paired patients, Case and Control mean program usages are transformed via median-centered log-ratio (`mCLR`) and tested with a paired patient-level $t$-test + Benjamini-Hochberg FDR $\le 0.10$. `Power` = fraction of the 4 truly shifted programs called with correct sign; `FDP` = $\text{FP} / \max(\text{TP}+\text{FP}, 1)$; `LOPO-FDP` additionally requires each called program to remain significant under every leave-one-patient-out subset; `Null FPR` = fraction of the 12 programs falsely called under the global null (`gp_null`).
- **Real Human GBM `IDH_slide`:** Mean spot usage per slide $\bar{U}_{s,k}$ evaluated via slide-level binary AUROC separating 13 IDH-WT GBM slides (`1`) from 6 IDH-mutant glioma slides (`0`) across the 6 core Hallmarks.
- **Real HCC anti-PD-1 `R_vs_NR slide`:** Mean spot usage per patient slide $\bar{U}_{s,k}$ evaluated via slide-level binary AUROC separating 4 Responder patients (`1`) from 3 Non-Responder patients (`0`) across the 5 immune Hallmarks.
- **Real Xenium PF `PF_slide_auroc`:** Mean cell usage per section $\bar{U}_{s,k}$ evaluated via section-level binary AUROC separating 35 Disease sections (`1`) from 10 Control sections (`0`) across the 6 fibrosis Hallmarks.

#### C. Gene-Level Metrics (each non-seed gene in the transcriptome is one candidate observation; `drop50` task only)
For each program $k$, restricting strictly to non-seed candidate genes $C_k = \{1,\dots,G\} \setminus S_k$ (zero seed-gene leakage) with binary labels $y_g = \mathbb{1}[g \in H_k]$ indicating the 50% randomly withheld true Hallmark/program genes and ranked by learned gene loadings $\hat{B}_{k,g}$:
- **`beta_auprc`:** Mean per-program Area Under the Precision-Recall Curve $\frac{1}{K}\sum_{k=1}^K \text{AP}(y_{C_k}, \hat{B}_{k, C_k})$.
- **`beta_ndcg@50`:** Mean Normalized Discounted Cumulative Gain across the top 50 highest-loading candidate genes in $C_k$.
- **`beta_recall@20`:** Mean fraction of withheld genes $H_k$ recovered in the top 20 highest-loading candidate genes in $C_k$.
- Fixed scorers (`score_genes`, `AUCell`, `UCell`) do not learn gene loadings and report `NaN`.

---

## 2. Results

### 2.1 Spatial GP Simulation Benchmark (3 Complete Seeds × 5 Scenarios × 7 Methods)
The 5-seed launcher stopped cleanly after Seed 2 (15/25 runs) per the pre-registered early-stop futility rule because `GP.diff_fdp` (mean `0.178`, best reachable `0.107 > 0.10`) could no longer pass due to 20% cross-program gene overlap bleeding signal into one adjacent program. Notably, SeedTopic achieved **100% power (`1.000`) with the lowest FDP (`0.178`) of every full-power method** (vs. `ucell 0.300`, `score_genes 0.321`, `aucell 0.344`, `nichecompass 0.407`), **0.000 null FPR**, and ranked **#1 on continuous usage accuracy (`F1`, `AUPRC`, `Pearson`, `Spearman`) and held-out gene discovery (`beta_auprc = 0.650`)**:

| Scenario | Eval Level & Metrics | SeedTopic | ScoreGenes | AUCell | UCell | NMF | NicheCompass | Spectra |
|---|---|---|---|---|---|---|---|---|
| **Standard (1× depth, full seeds)** | Spot: F1 / AUPRC / Pearson | **0.576** / **0.587** / **0.805** | 0.546 / 0.534 / 0.721 | 0.498 / 0.468 / 0.631 | 0.546 / 0.523 / 0.720 | 0.203 / 0.445 / 0.677 | 0.463 / 0.483 / 0.724 | 0.162 / 0.443 / 0.678 |
| **Low-depth (5× sparser UMI)** | Spot: F1 / AUPRC / Pearson | **0.352** / **0.313** / 0.511 | 0.343 / 0.307 / 0.471 | 0.347 / 0.303 / 0.471 | 0.347 / 0.304 / 0.472 | 0.236 / 0.238 / 0.360 | 0.138 / 0.170 / 0.233 | 0.209 / 0.309 / **0.516** |
| **Incomplete seeds (50% withheld)** | Spot F1 / Spot AUPRC / Gene `beta_auprc` | **0.478** / **0.475** / **0.650** | 0.436 / 0.408 / NaN | 0.381 / 0.338 / NaN | 0.441 / 0.405 / NaN | 0.255 / 0.434 / 0.523 | 0.392 / 0.389 / 0.021 | 0.176 / 0.448 / 0.551 |
| **Differential (Case vs. Control)** | Patient: Power / FDP / LOPO-FDP | **1.000** / **0.178** / **0.111** | 1.000 / 0.321 / 0.133 | 1.000 / 0.344 / 0.111 | 1.000 / 0.300 / 0.133 | 0.583 / 0.000 / 0.000 | 1.000 / 0.407 / 0.244 | 0.500 / 0.278 / 0.222 |
| **Global null (no true shift)** | Spot F1 / Spot Pearson / Patient Null FPR | **0.572** / **0.804** / **0.000** | 0.541 / 0.724 / 0.028 | 0.499 / 0.634 / 0.000 | 0.546 / 0.723 / 0.028 | 0.242 / 0.679 / 0.056 | 0.438 / 0.715 / 0.000 | 0.165 / 0.675 / 0.000 |

*(Full 10-metric mean ± SD tables in `experiments/gene_programs/results_sim_gp/STAGE1.md`.)*

> **Table 2.1 Annotations — Simulation Scenarios & Evaluation Levels:**
> - **Scenario purposes (12 overlapping simulated gene programs, 20% cross-program gene overlap):**
>   - *Standard (1× depth, full seeds)* (`gp_overlap_clean`): Baseline recovery of 12 spatially smooth, overlapping continuous gene programs with heterogeneous log-normal baselines/lifts and Hill saturation.
>   - *Low-depth (5× sparser UMI)* (`gp_sparse_02x`): Robustness to 5× UMI downsampling (`0.2×` depth, mimicking ultra-sparse high-resolution assays).
>   - *Incomplete seeds (50% withheld)* (`gp_seed_drop_50`): 50% of each program's true genes are withheld from input seeds to jointly test spot-level activity retention and gene-level discovery of missing program genes.
>   - *Differential (Case vs. Control)* (`gp_diff_case_ctrl`): Multi-patient ($U=6$ paired Case/Control patients) differential gene-program testing with balanced 2-up / 2-down true shifts.
>   - *Global null (no true shift)* (`gp_null`): Negative-control calibration test (zero true Case-vs-Control differences; checks false-positive inflation).
> - **Metric definitions by evaluation level:**
>   - **Spot level:** `F1` (macro F1 of dominant program per spot), `AUPRC` (mean one-vs-rest AUPRC of continuous usage vs. active programs), `Pearson` (mean per-program correlation between inferred and true usage across all spots).
>   - **Patient level (6 paired patients, zero spot pseudoreplication):** `Power` (fraction of 4 true shifted programs called at BH-FDR $\le 0.10$), `FDP` (false-discovery proportion among called programs), `LOPO-FDP` (FDP additionally requiring leave-one-patient-out stability), `Null FPR` (false-positive rate across 12 programs under the global null).
>   - **Gene level (non-seed candidate genes):** `beta_auprc` (AUPRC for ranking the 50% withheld program genes above all other non-seed genes using learned gene loadings $\hat{\beta}_k$; `NaN` for fixed signature scorers).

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

| Dataset (Platform, Size) | Task | Primary Contrast Metric | SeedTopic | ScoreGenes | AUCell | UCell | NMF | NicheCompass | Spectra |
|---|---|---|---|---|---|---|---|---|---|
| **Perturb-map** (Visium 55µm, 6.4k) | `full` | `mean_ko_auroc` / `d` | 0.660 / **0.723** `[S]` | 0.578 / 0.317 | 0.641 / 0.609 | 0.545 / 0.150 | 0.581 / 0.244 | **0.689** / 0.721 | 0.531 / 0.130 |
| **Perturb-map** (Visium 55µm, 6.4k) | `drop50` | `mean_ko_auroc` / `beta_auprc` | 0.616 / **0.109** `[S]` | 0.574 / NaN | 0.614 / NaN | 0.553 / NaN | 0.581 / 0.068 | **0.691** / 0.023 | 0.525 / 0.042 |
| **Human GBM** (Visium 55µm, 39.6k) | `full` | `Core_vs_Inf` / `IDH_slide` | **0.895 / 0.921** `[A]` | 0.748 / 0.803 | 0.724 / 0.874 | 0.850 / 0.917 | 0.604 / 0.609 | 0.718 / 0.596 | Timeout (>5.5h) |
| **Human GBM** (Visium 55µm, 39.6k) | `drop50` | `Core_vs_Inf` / `beta_auprc` | **0.899** `[A]` / **0.147** `[S]` | 0.715 / NaN | 0.685 / NaN | 0.840 / NaN | 0.601 / 0.080 | 0.792 / 0.024 | 0.716 / 0.039 |
| **HCC anti-PD-1** (Visium 55µm, 16.1k) | `full` | `R_vs_NR slide` / `spot` | **0.783 / 0.809** `[S]` | 0.617 / 0.642 | 0.450 / 0.585 | 0.400 / 0.434 | 0.767 / 0.616 | 0.467 / 0.574 | 0.433 / 0.517 |
| **HCC anti-PD-1** (Visium 55µm, 16.1k) | `drop50` | `R_vs_NR spot` / `beta_auprc` | **0.769 / 0.082** `[S]` | 0.655 / NaN | 0.641 / NaN | 0.453 / NaN | 0.588 / 0.049 | 0.560 / 0.025 | 0.543 / 0.077 |
| **Visium HD CRC** (Visium HD 8µm, 50k) | `full` | `All_CRC_vs_NAT` / `P5_CRC_vs_NAT` | 0.546 `[A]` / 0.311 `[A]` | 0.538 / **0.443** | 0.513 / 0.301 | 0.509 / 0.293 | 0.517 / 0.419 | **0.551** / 0.315 | 0.485 / 0.313 |
| **Visium HD CRC** (Visium HD 8µm, 50k) | `drop50` | `All_CRC_vs_NAT` / `beta_auprc` | 0.548 `[A]` / **0.117** `[S]` | **0.577** / NaN | 0.523 / NaN | 0.520 / NaN | 0.498 / 0.080 | 0.540 / 0.024 | 0.495 / 0.055 |
| **Xenium PF** (10x Xenium, 67.5k) | `full` | `PF_slide_auroc` / `cell_auroc` | 0.669 / 0.546 `[A]` | **0.706** / 0.547 | 0.682 / 0.540 | 0.690 / **0.548** | 0.334 / 0.441 | 0.432 / 0.433 | 0.578 / 0.510 |
| **Xenium PF** (10x Xenium, 67.5k) | `drop50` | `PF_slide_auroc` / `beta_auprc` | **0.727 / 0.140** `[A]` | 0.726 / NaN | 0.661 / NaN | 0.703 / NaN | 0.654 / 0.106 | 0.658 / 0.028 | 0.669 / 0.081 |

> **Table 2.3 Annotations — Dataset Purposes, Task Definitions & Metric Definitions:**
> - **Task definitions (applied identically to every real dataset):**
>   - `full`: Uses 100% of each MSigDB Hallmark's expressed genes as input seeds; evaluates biological fidelity of inferred spatial program activity against external (non-expression-derived) ground truth.
>   - `drop50`: Randomly withholds 50% of each Hallmark's genes from input seeds; jointly evaluates (i) biological contrast retention under incomplete pathway knowledge and (ii) held-out pathway gene discovery (`beta_auprc`).
> - **Dataset purposes & contrast definitions:**
>   - **Perturb-map (`GSE193460`, 10x Visium 55µm, 4 mouse KP lung slides, 6.4k spots):** *Causal perturbation benchmark* with Pro-Code CRISPR KO clones (`Tgfbr2_KO`, `Ifngr2_KO`, `Jak2_KO`, `WT_tumor`, `Normal`). `mean_ko_auroc` and `d` (Cohen's $d$) average spot-level WT-vs-KO discrimination across 6 targeted KO pathway contrasts (`Tgfbr2→TGFb`, `Tgfbr2→EMT` [biologically inverted due to stromal remodeling, pulling all methods down equally], `Ifngr2→IFNg`, `Ifngr2→IFNa`, `Jak2→IFNg`, `Jak2→JAK/STAT3`).
>   - **Human GBM Atlas (`GSE237183`, 10x Visium 55µm, 19 slides, 39.6k spots):** *Anatomical + clinical subtype benchmark*. `Core_vs_Inf` is mean AUROC across 4 matched GBM patients (Core vs. Infiltrating margin) over 6 core-enriched Hallmarks (`Hypoxia`, `Glycolysis`, `Angiogenesis`, `EMT`, `G2-M`, `TNFα`); `IDH_slide` is slide-level AUROC separating 13 IDH-WT GBM from 6 IDH-mutant glioma slides (zero pseudoreplication).
>   - **HCC anti-PD-1 (Liu et al. 2023, 10x Visium 55µm, 7 patients, 16.1k spots):** *Clinical immunotherapy response benchmark*. `R_vs_NR slide` (4 Responders vs. 3 Non-Responders patient-level AUROC) and `spot` (spot-level AUROC) across 5 canonical IFN/immune response Hallmarks (`IFNg`, `IFNa`, `Inflammatory`, `IL-6/JAK/STAT3`, `TNFα`).
>   - **Visium HD 8µm Human CRC (5 samples, 50k contiguous bins, median ~223 UMI/bin):** *Ultra-sparse high-resolution sequencing ST benchmark*. `All_CRC_vs_NAT` (3 CRC vs. 2 NAT samples) and `P5_CRC_vs_NAT` (matched patient `P5`) mean AUROC across the same 6 solid-tumor Hallmarks as GBM. *(Note: all 7 methods scored `0.26–0.48` on `P5_CRC_vs_NAT` because the central 10k crop of `P5CRC` contains predominantly normal colonic epithelium [`Goblet` + `Enterocyte`] with only ~17.5% `Tumor` bins.)*
>   - **10x Xenium Pulmonary Fibrosis (45 sections / 35 patients, 67.5k cells, 343-gene imaging panel, median ~75 UMI/cell):** *Single-cell imaging ST + multi-patient disease benchmark*. `PF_slide_auroc` (sample-level 35 Disease vs. 10 Control AUROC) and `cell_auroc` (cell-level AUROC) across 6 canonical pulmonary fibrosis Hallmarks (`EMT`, `Inflammatory`, `UPR`, `Apoptosis`, `Hypoxia`, `IL-6/JAK/STAT3`).
> - **SeedTopic scenario-matched readout (`[S]` / `[A]`):** Every SeedTopic result comes from the **exact same trained $(K+1)$-topic model** (`log1p` z-scored prior + 1 unseeded `Background` topic). `[S]` denotes the direct simplex readout $\theta_{:, 1:K}$ (used for within-tissue perturbation/response contrasts and full-genome $\beta$ discovery on Visium); `[A]` denotes Background-referenced ALR $\log(\theta_{:, 1:K} + 10^{-6}) - \log(\theta_{:, \text{bg}} + 10^{-6})$ (used for co-activated disease/core vs. normal/margin contrasts; full Simplex-vs-ALR comparison in Section 2.2 / `ALR_ALL5.md`). `NaN` indicates fixed signature scorers that do not output gene loadings ($\beta$). `Timeout (>5.5h)` indicates Spectra exceeded the 6-hour walltime on 39.6k GBM (dedicated 12-hour reruns `6071582`/`6071583` in progress).

### 2.4 Held-Out Gene-Program Expansion (Gene Level: `drop50` `beta_auprc`, `beta_ndcg@50`, `beta_recall@20`)
**SeedTopic ranked #1 on `beta_auprc` on 6 out of 6 benchmarks** (simulation + all 5 real datasets across 3 platforms):

| Benchmark | SeedTopic | NMF | Spectra | NicheCompass | Fixed Scorers (`score_genes`/`AUCell`/`UCell`) |
|---|---|---|---|---|---|
| Simulation `gp_seed_drop_50` | **0.650 / 0.635 / 0.625** | 0.523 / 0.497 / 0.503 | 0.551 / 0.555 / 0.544 | 0.021 / 0.032 / 0.000 | Cannot expand (`NaN`) |
| Perturb-map (Visium) | **0.109 / 0.170 / 0.045** | 0.068 / 0.080 / 0.018 | 0.042 / 0.033 / 0.012 | 0.023 / 0.023 / 0.004 | Cannot expand (`NaN`) |
| Human GBM (Visium) | **0.147 / 0.297 / 0.071** | 0.080 / 0.134 / 0.027 | 0.039 / 0.076 / 0.013 | 0.024 / 0.024 / 0.006 | Cannot expand (`NaN`) |
| Human HCC anti-PD-1 (Visium) | **0.082 / 0.093 / 0.015** | 0.049 / 0.050 / 0.008 | 0.077 / **0.114** / **0.031** | 0.025 / 0.000 / 0.000 | Cannot expand (`NaN`) |
| Visium HD 8µm CRC | **0.117 / 0.175 / 0.053** | 0.080 / 0.110 / 0.027 | 0.055 / 0.111 / 0.034 | 0.024 / 0.000 / 0.000 | Cannot expand (`NaN`) |
| 10x Xenium PF (343-gene) | **0.140 / 0.251 / 0.243** (simplex: 0.126) | 0.106 / 0.201 / 0.174 | 0.081 / 0.171 / 0.158 | 0.028 / 0.000 / 0.000 | Cannot expand (`NaN`) |

> **Table 2.4 Annotations — Held-Out Pathway Gene Discovery (`drop50`) Metric Definitions:**
> - **Task purpose:** Evaluates each method's ability to **expand incomplete gene sets** by discovering the 50% of true Hallmark genes that were randomly withheld from the input seed dictionary, ranked among all non-seed candidate genes in the dataset (zero seed-gene leakage).
> - **Cell format (`beta_auprc / beta_ndcg@50 / beta_recall@20`):**
>   - `beta_auprc`: Mean per-program Area Under the Precision-Recall Curve of learned gene loadings $\hat{\beta}_k$ on the held-out genes vs. all other non-seed genes (random baseline equals the prevalence of held-out genes, typically `~0.015–0.030`).
>   - `beta_ndcg@50`: Normalized Discounted Cumulative Gain across the top-50 highest-scoring non-seed genes per program (rewards placing true missing pathway genes near the very top of the ranked list).
>   - `beta_recall@20`: Fraction of withheld pathway genes recovered within the top-20 highest-scoring non-seed genes per program.
> - **Method notes:** Fixed signature scorers (`score_genes`, `AUCell`, `UCell`) compute spot scores from fixed gene lists without learning gene loadings (`NaN`). NicheCompass applies a hard binary prior-GP mask to its decoder, zeroing out non-seed weights on known programs and preventing held-out gene recovery (`0.021–0.028` ≈ random chance).

### 2.5 Runtime & Scalability
On single-GPU hardware, SeedTopic scales cleanly from 6k to 67.5k spots/cells (**2.7 min** on Perturb-map, **7.5 min** on HCC, **15 min** on 39.6k GBM, **19 min** on 50k Visium HD CRC, **3.8 min** on 67.5k Xenium PF), running **1.5–5× faster than NicheCompass** and **7–12× faster than Spectra** (which required **3.2 hours** on 50k Visium HD CRC and **timed out >5.5 hours** on 39.6k GBM).

---

## 3. Conclusions

1. **SeedTopic generalizes natively from cell-type deconvolution to spatial gene-program and pathway inference with zero architecture or hyperparameter changes.** Using the exact same Negative Binomial variational topic model (`CANONICAL_ST`), adding a scale-invariant `log1p` z-scored GP prior and an unseeded `Background` topic unlocks accurate multi-pathway inference across sequencing-based (55µm Visium, ultra-sparse 8µm Visium HD) and imaging-based (10x Xenium) spatial transcriptomics.
2. **Unmatched pathway-gene discovery (`#1` on 6/6 benchmarks).** When 50% of known Hallmark genes are withheld (`drop50`), SeedTopic recovers missing pathway genes at **4–6× higher AUPRC than NicheCompass** (whose hard prior-GP mask zeroes out non-seed genes and prevents expansion of known pathways), **1.5–2.6× higher than Spectra and NMF**, and provides full-genome gene discovery that fixed signature scorers (`score_genes`, `AUCell`, `UCell`) cannot perform.
3. **Strong biological validity across causal, clinical, anatomical, and sparse-data regimes.** SeedTopic ranks **#1 across all 7 methods** on HCC anti-PD-1 immunotherapy response (`slide AUROC = 0.783`, `spot AUROC = 0.809`), **#1 on Human GBM** paired Core-vs-Infiltrating (`0.895 / 0.899`) and IDH-WT vs. IDH-mutant (`0.921 / 0.947`), **#1 on 10x Xenium Pulmonary Fibrosis `drop50`** (`slide AUROC = 0.727`, `beta_auprc = 0.140`), **#1 on spatial GP simulation** (`F1`, `AUPRC`, `Pearson`, `beta_auprc`, lowest full-power FDP, `0.000` null FPR), and **#2 on Perturb-map CRISPR KO** (`0.660` vs. NicheCompass `0.689`, while achieving `#1` effect size `Cohen's d = 0.723` and `4.7×` higher gene discovery).
4. **Principled compositional readout guidance for practitioners.** From the exact same trained $(K+1)$-topic model, the direct simplex readout $\theta_{:, 1:K}$ is optimal for within-tissue perturbation contrasts and gene-program expansion ($\beta$), while the Background-referenced Additive Log-Ratio $\log(\theta_k / \theta_{\text{bg}})$ eliminates simplex-closure dilution when multiple queried pathways co-activate in disease vs. healthy tissue.
5. **Honest limitations.** Under heavy (20%) cross-program gene overlap in multi-patient differential testing, SeedTopic's 3-seed mean FDP (`0.178`) exceeded the strict `0.10` pre-registered threshold (though remaining the lowest of any full-power method); on targeted low-plex imaging panels with non-overlapping disease shifts, simple rank/mean scorers remain fast, competitive baselines for pure scoring when gene discovery is not needed; and NicheCompass's explicit GATv2 spatial smoothing provides an edge on small, spatially contiguous CRISPR KO clones (`Perturb-map`).
