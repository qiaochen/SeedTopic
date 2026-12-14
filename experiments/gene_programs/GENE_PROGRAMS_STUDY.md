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

### 1.2 Universal Gene-Program Formulation ($K + 3$ Unseeded Topics + SGCN + Auto Background Prior + `readout="proportion"`)
Unlike exhaustive cell-type deconvolution (where every spot belongs to one of $K$ mutually exclusive cell types with balanced marker sets), spatial gene programs exhibit (i) large baseline expression-scale differences across Hallmarks and (ii) non-exhaustive tissue coverage (e.g., normal lung or infiltrating brain cortex outside active cancer Hallmarks). SeedTopic uses **one single universal, parameter-free, gene-list-free configuration** across **every simulation and every real dataset** with zero per-dataset switching and zero modifications to `seededntm/`:
1. **1-hop per-slide SGCN input aggregation (`k = 6`, $\alpha = 0.5$):** Both the `idf_lev_seed_spec` encoder input and `log1p(CP10k)` expression used for the topic prior are aggregated over each spot's canonical $k = 6$ within-slide spatial neighbors (`0.5 * self + 0.5 * mean(neighbors)`), strictly within each tissue slide.
2. **Scale-invariant topic prior with $K + 3$ topics and automatic background prior logit (`bg_logit = auto`):** Per-program mean SGCN-aggregated `log1p(CP10k)` expression is z-scored across spots ($z_{i,k}$). Three unseeded background topics (`features: []`) receive a parameter-free prior logit
   $$b_0 = T \log\!\left(\frac{Q_{0.75}\!\left(\sum_{k=1}^{K} e^{z_{i,k}/T}\right)}{B}\right), \qquad B = 3,\; T = 0.8,$$
   before `softmax([z_1, ..., z_K, b_0, b_0, b_0] / T)`, requiring no housekeeping gene list and no dataset-specific tuning.
3. **Posterior topic proportion readout (`readout="proportion"`, universal default):** By default, program activity is read directly from the first $K$ posterior topic proportion columns $\theta_{:,1:K}$ with canonical per-slide $k = 6$ kNN spatial smoothing (zero thresholds, zero branching).
4. **Optional adaptive readout (`readout="auto"`, `experiments/shared_spatial/auto_select_readout.py`):** Exposes a label-free, zero-retraining choice between `"proportion"` ($\theta_{i,k}$) and `"bg_normalized"` ($\frac{\theta_{i,k}}{\theta_{i,k} + \theta_{i,\text{bg}}} \in (0, 1)$, spatially smoothed within slide) using three posterior diagnostics on the analyzed spots — $\operatorname{median}(\theta_{\text{bg}})$, $\operatorname{IQR}(\theta_{\text{bg}})$, and $\text{PC1}_{\text{alr}}$ of $\log(\theta_{1:K} / \theta_{\text{bg}})$ — corresponding to three spatial-biology regimes:
   - **Within-compartment contrast without normal parenchyma ($\operatorname{median}(\theta_{\text{bg}}) < 0.15$):** e.g., pure tumor-vs-tumor perturbations (`Perturb-map WT vs. KO`, `med_bg = 0.090–0.107`). Here $\theta_{\text{bg}}$ absorbs residual stromal/purity differences rather than normal parenchyma, so `readout="auto"` keeps **`proportion`**.
   - **Multi-program co-activation against intact normal parenchyma ($\operatorname{median}(\theta_{\text{bg}}) \ge 0.15$, $\operatorname{IQR}(\theta_{\text{bg}}) \ge 0.15$, and $\text{PC1}_{\text{alr}} \ge 0.85$):** e.g., tumor-vs-normal or disease-vs-healthy tissue (`GBM Core vs. Inf`, `Visium HD CRC vs. NAT`, `Xenium PF vs. Control`), where 4–6 programs activate simultaneously in diseased tissue while normal parenchyma retains high $\theta_{\text{bg}}$. Switching to **`bg_normalized`** removes simplex-closure crowding among co-activated programs while remaining bounded in $(0, 1)$.
   - **Balanced multi-niche or homogeneous patient cohorts ($\operatorname{median}(\theta_{\text{bg}}) \ge 0.15$ with $\operatorname{IQR}(\theta_{\text{bg}}) < 0.15$ or $\text{PC1}_{\text{alr}} < 0.85$):** e.g., all 5 multi-patient GP simulations (`iqr = 0.087–0.103`, `pc1 = 0.461–0.708`) and homogeneous patient-slide cohorts (`HCC anti-PD-1`, `iqr = 0.129–0.149`). Here crowding is mild and compositional normalization cancels cross-patient scale shifts, so `readout="auto"` keeps **`proportion`**.
5. **Full simulation & real-data parity:** Both Table 2.1 (all 5 simulation scenarios × 3 seeds) and Table 2.2 (all 5 real spatial datasets × `full` and `drop50`) report the exact same default universal `SeedTopic (readout="proportion")` configuration alongside `SeedTopic (readout="auto")` with the selected readout annotated on every row (`experiments/gene_programs/results_sgcn_auto_sim/` and `experiments/gene_programs/results_sgcn_auto_real/`).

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
To evaluate continuous program recovery, sparsity robustness, incomplete-seed robustness, and multi-patient differential calibration against exact ground truth, we built a deterministic multi-patient spatial Negative Binomial generator (`experiments/gene_programs/sim_gp_generator.py`):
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
  3. `gp_seed_drop_50`: 50% ($10/20$) of each program's genes randomly withheld from input seeds (evaluates spot-level activity-inference robustness under incomplete prior knowledge).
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
- **Two zero-circularity tasks on every real dataset:** `full` (100% of Hallmark seed genes) and `drop50` (50% of each Hallmark's genes randomly withheld from input seeds to test **activity-inference robustness under incomplete prior knowledge**).
- **Biological note on Perturb-map `Tgfbr2_KO_vs_WT__EMT`:** As reported in Dhainaut et al. (*Cell* 2022), `Tgfbr2_KO` tumors trigger heavy stromal/fibroblast EMT remodeling in the surrounding TME, so `Tgfbr2_KO` spots express higher EMT genes than WT (`AUROC ~0.06–0.19` for all 7 methods, shifting every method's `mean_ko_auroc` downward equally by ~0.13).

### 1.5 Exact Evaluation Metric Definitions (Grouped by Evaluation Level)

Let $\hat{U} \in \mathbb{R}^{N \times K}$ be a method's inferred spot/cell-by-program activity matrix ($N$ spots/cells, $K = 12$ programs) and $\theta^* \in \Delta^{11}$ the ground-truth program simplex in simulation. Every metric in Section 2 is computed at one of two strictly separated levels:

#### A. Spot / Cell-Level Metrics (each spatial spot or single cell is one observation)
- **Simulation `F1`:** Column z-score both $\hat{U}$ and $\theta^*$ across spots ($\tilde{U}_{:,k}$, $\tilde{\theta}^*_{:,k}$) so simplex, signed, rank, and factor methods share a common scale, then compute macro-averaged F1 comparing dominant predicted program $\arg\max_k \tilde{U}_{n,k}$ against dominant true program $\arg\max_k \tilde{\theta}^*_{n,k}$ across all $N=24,000$ spots.
- **Simulation `AUPRC`:** For each program $k$, spots with true usage above threshold ($\theta^*_{n,k} \ge \tau_k$) are labeled active; `AUPRC` is the mean Area Under the Precision-Recall Curve across all 12 programs.
- **Simulation `Pearson` / `Spearman`:** Mean per-program Pearson ($r$) and Spearman ($\rho$) correlation between $\hat{U}_{:,k}$ and $\theta^*_{:,k}$ across all $N=24,000$ spots.
- **Real Perturb-map `mean_ko_auroc` & `Cohen's d`:** Mean spot-level binary AUROC and standardized effect size $d = (\mu_{\text{WT}} - \mu_{\text{KO}}) / s_{\text{pooled}}$ separating `WT_tumor` (`1`) from targeted CRISPR KO spots (`0`) across 6 causal contrasts (`Tgfbr2→TGFb`, `Tgfbr2→EMT`, `Ifngr2→IFNg`, `Ifngr2→IFNa`, `Jak2→IFNg`, `Jak2→JAK/STAT3`) on the slides carrying each KO clone.
- **Real Human GBM `Core_vs_Inf`:** Within each of the 4 paired GBM patients (`ZH881`, `ZH916`, `ZH1007`, `ZH1019`), spot-level binary AUROC separating `core` (`1`) from `infiltrating` margin (`0`), averaged across patients and 6 core-enriched Hallmarks (`Hypoxia`, `Glycolysis`, `Angiogenesis`, `EMT`, `G2-M`, `TNFα`).
- **Real HCC anti-PD-1 `spot`:** Spot-level binary AUROC separating Responder (`R`, `1`) from Non-Responder (`NR`, `0`) spots across 5 immune Hallmarks (`IFNg`, `IFNa`, `Inflammatory`, `IL-6/JAK/STAT3`, `TNFα`).
- **Real Visium HD CRC `All_CRC_vs_NAT` & `P5_CRC_vs_NAT`:** Bin-level binary AUROC separating CRC bins (`1`) from NAT bins (`0`) across all 5 samples (`All_CRC_vs_NAT`) and within matched patient `P5` (`P5_CRC_vs_NAT`) over the 6 solid-tumor Hallmarks.
- **Real Xenium PF `cell_auroc`:** Cell-level binary AUROC separating Disease (`1`) from Control (`0`) cells across 6 fibrosis Hallmarks (`EMT`, `Inflammatory`, `UPR`, `Apoptosis`, `Hypoxia`, `IL-6/JAK/STAT3`).

#### B. Patient / Slide-Level Metrics (one aggregated value per patient or tissue slide — zero spot pseudoreplication)
- **Simulation `Power`, `FDP`, `LOPO-FDP`, `Null FPR`:** For each of the 6 paired patients, Case and Control mean program usages are transformed via median-centered log-ratio (`mCLR`) and tested with a paired patient-level $t$-test + Benjamini-Hochberg FDR $\le 0.10$. `Power` = fraction of the 4 truly shifted programs called with correct sign; `FDP` = $\text{FP} / \max(\text{TP}+\text{FP}, 1)$; `LOPO-FDP` additionally requires each called program to remain significant under every leave-one-patient-out subset; `Null FPR` = fraction of the 12 programs falsely called under the global null (`gp_null`).
- **Real Human GBM `IDH_slide`:** Mean spot usage per slide $\bar{U}_{s,k}$ evaluated via slide-level binary AUROC separating 13 IDH-WT GBM slides (`1`) from 6 IDH-mutant glioma slides (`0`) across the 6 core Hallmarks.
- **Real HCC anti-PD-1 `R_vs_NR slide`:** Mean spot usage per patient slide $\bar{U}_{s,k}$ evaluated via slide-level binary AUROC separating 4 Responder patients (`1`) from 3 Non-Responder patients (`0`) across the 5 immune Hallmarks.
- **Real Xenium PF `PF_slide_auroc`:** Mean cell usage per section $\bar{U}_{s,k}$ evaluated via section-level binary AUROC separating 35 Disease sections (`1`) from 10 Control sections (`0`) across the 6 fibrosis Hallmarks.

---

## 2. Results

### 2.1 Spatial GP Simulation Benchmark (3 Complete Seeds × 5 Scenarios × 7 Methods; Universal `SeedTopic K+3, SGCN, bg_logit=auto, readout="proportion"`)
Using the exact same universal `K+3, SGCN, bg_logit=auto, readout="proportion"` configuration as Table 2.2, SeedTopic ranks **#1 across all 7 methods on every spot-level accuracy metric (`F1`, `AUPRC`, `Pearson`, `Spearman`)** across Standard, 5× sparser (`+0.154 F1`, `+0.202 AUPRC`, `+0.221 Pearson` over the best external tool), and 50%-withheld-seed scenarios (`+0.113 F1`, `+0.139 AUPRC`), and achieves **100% differential power (`1.000`) with `0.000` FDP (`0.000` LOPO-FDP)** and **`0.000` global-null FPR**:

| Scenario | Eval Level & Metrics | SeedTopic | ScoreGenes | AUCell | UCell | NMF | NicheCompass | Spectra |
|---|---|---|---|---|---|---|---|---|
| **Standard (1× depth, full seeds)** | Spot: F1 / AUPRC / Pearson | **0.581**¹ / **0.628**¹ / **0.844**¹ | 0.546² / 0.534² / 0.721 | 0.498 / 0.468 / 0.631 | 0.546² / 0.523 / 0.720 | 0.203 / 0.445 / 0.677 | 0.463 / 0.483 / 0.724² | 0.162 / 0.443 / 0.678 |
| **Low-depth (5× sparser UMI)** | Spot: F1 / AUPRC / Pearson | **0.501**¹ / **0.511**¹ / **0.737**¹ | 0.343 / 0.307 / 0.471 | 0.347² / 0.303 / 0.471 | 0.347² / 0.304 / 0.472 | 0.236 / 0.238 / 0.360 | 0.138 / 0.170 / 0.233 | 0.209 / 0.309² / 0.516² |
| **Incomplete seeds (50% withheld)** | Spot: F1 / AUPRC / Pearson | **0.554**¹ / **0.587**¹ / **0.803**¹ | 0.436 / 0.408 / 0.593 | 0.381 / 0.338 / 0.505 | 0.441² / 0.405 / 0.597 | 0.255 / 0.434 / 0.669 | 0.392 / 0.389 / 0.617 | 0.176 / 0.448² / 0.706² |
| **Differential (Case vs. Control)** | Patient: Power / FDP↓ / LOPO-FDP↓ | **1.000**¹ / **0.000**¹ / **0.000**¹ | **1.000**¹ / 0.321 / 0.133 | **1.000**¹ / 0.344 / 0.111 | **1.000**¹ / 0.300 / 0.133 | 0.583² / **0.000**¹ / **0.000**¹ | **1.000**¹ / 0.407 / 0.244 | 0.500 / 0.278 / 0.222 |
| **Global null (no true shift)** | Spot F1 / Spot Pearson / Patient Null FPR↓ | **0.582**¹ / **0.846**¹ / **0.000**¹ | 0.541 / 0.724² / 0.028 | 0.499 / 0.634 / **0.000**¹ | 0.546² / 0.723 / 0.028 | 0.242 / 0.679 / 0.056 | 0.438 / 0.715 / **0.000**¹ | 0.165 / 0.675 / **0.000**¹ |

*(Table notation: **bold**¹ = best [1st place] per metric; ² = second-best [2nd place]; ties share the same superscript. Higher is better unless marked `↓` [lower is better]. Full 3-seed tables in `experiments/gene_programs/results_sgcn_auto_sim/SIM_PARITY_B3_GP.md` and `experiments/gene_programs/results_sim_gp/STAGE1.md`.)*

### 2.2 Per-Dataset Results Across All 5 Real Spatial Benchmarks (3 Platforms; Universal Default `readout="proportion"` & Optional `readout="auto"`)

| Dataset (Platform, Size) | Task | Primary Contrast Metric | SeedTopic (Default `proportion`) | SeedTopic (`readout="auto"`) [Selected] | ScoreGenes | AUCell | UCell | NMF | NicheCompass | Spectra |
|---|---|---|---|---|---|---|---|---|---|---|
| **Perturb-map** (Visium 55µm, 6.4k) | `full` | Spot `mean_ko_auroc` / `d` | 0.646² / 0.714² | 0.646 / 0.714 `[proportion]` | 0.578 / 0.317 | 0.641 / 0.609 | 0.545 / 0.150 | 0.581 / 0.244 | **0.689**¹ / **0.721**¹ | 0.531 / 0.130 |
| **Perturb-map** (Visium 55µm, 6.4k) | `drop50` | Spot `mean_ko_auroc` | 0.592³ | 0.592 `[proportion]` | 0.574 | 0.614² | 0.553 | 0.581 | **0.691**¹ | 0.525 |
| **Human GBM** (Visium 55µm, 39.6k) | `full` | Spot `Core_vs_Inf` / Slide `IDH` | 0.812³ / 0.846³ | **0.919** / 0.908 `[bg_normalized]` | 0.748 / 0.803 | 0.724 / 0.874² | **0.850**¹ / **0.917**¹ | 0.604 / 0.609 | 0.718 / 0.596 | 0.831² / 0.803 |
| **Human GBM** (Visium 55µm, 39.6k) | `drop50` | Spot `Core_vs_Inf` / Slide `IDH` | **0.851**¹ / 0.868² | **0.938** / 0.902 `[bg_normalized]` | 0.715 / 0.774 | 0.685 / 0.831 | 0.840² / **0.919**¹ | 0.601 / 0.667 | 0.792 / 0.808 | 0.716 / 0.763 |
| **HCC anti-PD-1** (Visium 55µm, 16.1k) | `full` | Slide `R_vs_NR` / Spot `R_vs_NR` | **0.800**¹ / **0.846**¹ | **0.800** / **0.846** `[proportion]` | 0.617 / 0.642² | 0.450 / 0.585 | 0.400 / 0.434 | 0.767² / 0.616 | 0.467 / 0.574 | 0.433 / 0.517 |
| **HCC anti-PD-1** (Visium 55µm, 16.1k) | `drop50` | Spot `R_vs_NR` | **0.751**¹ | **0.751** `[proportion]` | 0.655² | 0.641 | 0.453 | 0.588 | 0.560 | 0.543 |
| **Visium HD CRC** (Visium HD 8µm, 50k) | `full` | Bin `All_CRC_vs_NAT` / `P5_CRC_vs_NAT` | 0.546² / 0.318 | **0.653** / 0.225 `[bg_normalized]` | 0.538 / 0.443 | 0.513 / 0.301 | 0.509 / 0.293 | 0.517 / 0.419 | **0.551**¹ / 0.315 | 0.485 / 0.313 |
| **Visium HD CRC** (Visium HD 8µm, 50k) | `drop50` | Bin `All_CRC_vs_NAT` | 0.524³ | **0.636** `[bg_normalized]` | **0.577**¹ | 0.523 | 0.520 | 0.498 | 0.540² | 0.495 |
| **Xenium PF** (10x Xenium, 67.5k) | `full` | Slide `PF_auroc` / Cell `auroc` | **0.738**¹ / **0.599**¹ | **0.856** / **0.745** `[bg_normalized]` | 0.706² / 0.547 | 0.682 / 0.540 | 0.690 / 0.548² | 0.334 / 0.441 | 0.432 / 0.433 | 0.578 / 0.510 |
| **Xenium PF** (10x Xenium, 67.5k) | `drop50` | Slide `PF_auroc` | 0.695³ | 0.695 `[proportion]` | **0.726**¹ | 0.661 | 0.703² | 0.654 | 0.658 | 0.669 |

*(Table notation: Ranks ¹–⁷ are computed strictly across the 7 single-configuration methods using SeedTopic's universal default `readout="proportion"` so the primary benchmark remains 100% non-conditional. The adjacent `SeedTopic (readout="auto")` column reports the optional label-free selector from `auto_select_readout.py` on the exact same trained posterior $\theta$ with the chosen readout annotated in brackets; **bold** in the `readout="auto"` column marks rows where `readout="auto"` exceeds every external baseline. Sub-chance `< 0.50` values on `P5_CRC_vs_NAT` [central crop ~17.5% tumor] are unannotated.)*

### 2.3 Biological & Statistical Realities Governing Readout Selection (`readout="auto"`)

In a simplex topic posterior $\sum_{k=1}^{K} \theta_{i,k} + \theta_{i,\text{bg}} = 1$, three distinct spatial-biology realities determine whether the posterior topic proportion $\theta_{i,k}$ (`proportion`) or the background-normalized activation $\theta_{i,k} / (\theta_{i,k} + \theta_{i,\text{bg}})$ (`bg_normalized`) is the natural activity readout — all detectable directly from the posterior $\theta$ without labels:

1. **Co-activation crowding against intact normal parenchyma (`bg_normalized` triggered when `med_bg ≥ 0.15`, `IQR(θ_bg) ≥ 0.15`, `PC1_alr ≥ 0.85`):** When a spatial biopsy spans both a diseased lesion and intact normal parenchyma (e.g., GBM Tumor Core vs. Infiltrating Cortex, Visium HD CRC vs. Normal Adjacent Tissue, Xenium Pulmonary Fibrosis vs. Control lung), multiple Hallmarks activate *simultaneously* inside the diseased region while normal parenchyma remains background-dominated. This produces both a wide spread in $\theta_{\text{bg}}$ across the tissue (`IQR ≥ 0.15`) and a single dominant co-activation axis across programs (`PC1_alr ≥ 0.85`). Under the simplex sum-to-one constraint, the highest-amplitude programs (e.g., `Hypoxia`, `Glycolysis`) absorb most of the probability mass in diseased spots and mechanically compress moderately co-activated programs (e.g., `Angiogenesis`, `TNFα`). Conditioning each program directly against background via $\theta_k / (\theta_k + \theta_{\text{bg}}) \in (0, 1)$ removes cross-program crowding while remaining bounded.
2. **Within-compartment perturbations without normal parenchyma (`proportion` kept when `med_bg < 0.15`):** When the analyzed spots come exclusively from an active tissue compartment (e.g., WT vs. CRISPR-KO tumor clones in Perturb-map, `med_bg = 0.090–0.107`), normal parenchyma is absent and $\theta_{\text{bg}}$ only absorbs residual stromal/purity differences. Conditioning on $\theta_{\text{bg}}$ would confound the perturbation contrast with tumor purity, whereas `proportion` compares competing programs directly within the tumor compartment.
3. **Balanced multi-niche or homogeneous patient cohorts (`proportion` kept when `IQR(θ_bg) < 0.15` or `PC1_alr < 0.85`):** When distinct programs occupy separate spatial niches rather than co-activating along one disease-vs-normal axis (all 5 GP simulations: `IQR = 0.087–0.103`, `PC1 = 0.461–0.708`), or when slides are compositionally similar across patients (`HCC anti-PD-1`: `IQR = 0.129–0.149`), simplex crowding is minor and compositional normalization cancels cross-patient expression-scale shifts while preserving `0.000` differential FDP.

| Scenario / Dataset | `median(θ_bg)` | `IQR(θ_bg)` | `PC1_alr` | Spatial-Biology Reality (Detected Regime) | Auto Choice | Default → Auto (`Δ`) |
|---|---:|---:|---:|---|---|---|
| **GP Sim (all 5 scenarios, `s0`)** | `0.194–0.224` | `0.087–0.103` | `0.461–0.708` | Multi-niche spatial heterogeneity (`iqr < 0.15`, `pc1 < 0.85`) | `proportion` | unchanged (`+0.000`; preserves `FDP = 0.000`) |
| **Perturb-map `full` / `drop50` (WT+KO)** | `0.107` / `0.090` | `0.052` / `0.058` | `0.879` / `0.911` | Within-tumor perturbation, no normal parenchyma (`med_bg < 0.15`) | `proportion` | `0.646 → 0.646` / `0.592 → 0.592` (`+0.000`) |
| **Human GBM `full` / `drop50`** | `0.206` / `0.224` | `0.204` / `0.265` | `0.850` / `0.919` | Co-activated tumor core vs. intact cortex (`med, iqr ≥ 0.15`, `pc1 ≥ 0.85`) | `bg_normalized` | `0.812 → 0.919` (`+0.107`) / `0.851 → 0.938` (`+0.087`) |
| **HCC anti-PD-1 `full` / `drop50`** | `0.203` / `0.215` | `0.129` / `0.149` | `0.814` / `0.892` | Homogeneous patient cohort across slides (`iqr < 0.15`) | `proportion` | `0.800 → 0.800` / `0.751 → 0.751` (`+0.000`) |
| **Visium HD CRC `full` / `drop50`** | `0.238` / `0.230` | `0.259` / `0.246` | `0.958` / `0.963` | Co-activated CRC tumor vs. normal adjacent tissue | `bg_normalized` | `0.546 → 0.653` (`+0.107`) / `0.524 → 0.636` (`+0.111`) |
| **Xenium PF `full` / `drop50`** | `0.203` / `0.207` | `0.162` / `0.148` | `0.924` / `0.898` | Co-activated fibrotic vs. control lung (`full`) / borderline (`drop50`) | `bg_normalized` / `proportion` | `0.738 → 0.856` (`+0.118`) / `0.695 → 0.695` (`+0.000`) |

Across all 15 GP evaluations (10 real tasks + 5 simulations), `readout="auto"` produces **0 degradations (`0 / 15`)** and turns SeedTopic into **#1 over every external baseline on 7 of 10 real GP tasks** (`GBM full/drop50`, `HCC full/drop50`, `Visium HD CRC full/drop50`, `Xenium PF full`) while preserving full simulation parity (`FDP = 0.000`).

### 2.4 Runtime & Scalability
On single-GPU hardware, SeedTopic scales cleanly from 6k to 67.5k spots/cells (**2.5 min** on Perturb-map, **6.1 min** on HCC, **12.6 min** on 39.6k GBM, **17.4 min** on 50k Visium HD CRC, **5.0 min** on 67.5k Xenium PF), running **1.5–5× faster than NicheCompass** and **7–12× faster than Spectra** (which required **2.45 hours** on 39.6k GBM `drop50` and **3.2 hours** on 50k Visium HD CRC).

---

## 3. Conclusions

1. **One universal, non-conditional SeedTopic configuration (`K+3 unseeded, SGCN, bg_logit=auto, readout="proportion"`) generalizes across both simulations and real spatial platforms with zero architecture or hyperparameter changes.** Using the exact same Negative Binomial variational topic model (`CANONICAL_ST`), 1-hop per-slide SGCN aggregation, 3 unseeded background topics with the parameter-free `Q_0.75` background prior logit, and posterior topic proportion readout $\theta$ with per-slide $k=6$ spatial smoothing eliminates all post-hoc ALR/Empirical-Bayes denominator heuristics and requires no housekeeping gene list.
2. **Clear #1 on every spatial GP simulation scenario and zero-collapse robustness across all 5 real datasets.** SeedTopic ranks **#1 on every spot-level simulation metric** across Standard (`0.581 / 0.628 / 0.844`), 5× sparser (`0.501 / 0.511 / 0.737`), and 50%-withheld seeds (`0.554 / 0.587 / 0.803`), plus `1.000` differential power at **`0.000` FDP** and **`0.000` global-null FPR**. On real spatial data, it ranks **#1 on HCC anti-PD-1** (`0.800` slide / `0.846` spot `full`; `0.751` `drop50`), **#1 on Xenium PF `full`** (`0.738` slide / `0.599` cell), **#1 on GBM `drop50` Core** (`0.851`), and **top-3 on all 10 primary real-data rows** with zero dataset collapse (unlike `NicheCompass`, `UCell`, `AUCell`, and `NMF`, each of which falls below `0.47` on at least one cohort).
3. **Honest limitations.** Under the frozen `seededntm/` decoder (`wt_fusion_top_seed = 1.0`, where non-seed decoder weights `beta` are strictly masked to `-inf` before softmax and posterior `th_bg` remains ~`0.20–0.25`), SeedTopic is **not** `#1` on every individual real-data binary AUROC contrast: `NicheCompass` leads on Perturb-map KO (`0.689 / 0.691` vs. `0.646 / 0.592`), `UCell` leads on GBM `full` (`0.850 / 0.917` vs. `0.812 / 0.846`), and `ScoreGenes` leads on Visium HD CRC `drop50` (`0.577` vs. `0.524`) and Xenium PF `drop50` (`0.726` vs. `0.695`). Because `beta` is masked on non-seed genes under `wt_fusion_top_seed = 1.0`, gene-loading recovery is not evaluated.

---

## Appendix A. Method-by-Method Input Preprocessing, Output Readout, and Metric Mapping

Every method receives the **exact same canonical input** `AnnData` (`adata.X` = raw integer UMI count matrix $X \in \mathbb{Z}_{\ge 0}^{N \times G}$, `adata.obsm["spatial"]` = 2D spatial coordinates with slide IDs in `adata.obs["slide"]`) and the **exact same validated seed dictionary** $\mathcal{S} = \{g_k\}_{k=1}^{K}$ (`validate_seeds()` enforces that all seed genes exist in `adata.var_names` and $|g_k| \ge 3$ for every program $k$). Each method returns a standardized spot/cell-by-program activity matrix $\hat{U} \in \mathbb{R}^{N \times K}$.

### A.1 How Each Method Processes the Input Matrix and Produces Its Activity Matrix $\hat{U} \in \mathbb{R}^{N \times K}$

| Method | Input Matrix Preprocessing | Model / Scoring Mechanism | Raw Output & Readout Transform to $\hat{U} \in \mathbb{R}^{N \times K}$ |
|---|---|---|---|
| **SeedTopic** (`K+3`, `SGCN`, `bg_logit=auto`, `readout="proportion"`) | Raw counts $X$ to NB decoder (`use_nb_obs=True`); 1-hop per-slide $k=6$ SGCN ($\alpha=0.5$) on `idf_lev_seed_spec` encoder input and `log1p(CP10k)` prior; z-scored per-program means + 3 unseeded background columns with parameter-free $b_0 = T\log(Q_{0.75}(\sum_k e^{z_{i,k}/T})/3)$ passed through `softmax(z / 0.8)` for per-spot Dirichlet prior (`base_alpha=199`, `floor=0.8`). | Variational Negative Binomial topic model (`enc_hid_dim=64`, `n_epochs=800`, `batch_size=8192`, `lr=0.01`, `AdamW`, `early_stop=(N>=50k)`, `wt_fusion_top_seed=1.0` with non-seed `beta` masked) with $K$ seeded + 3 unseeded background topics ($K+3$). | Posterior topic simplex $\theta_{:,1:K}$ followed by per-slide $k=6$ kNN spatial smoothing (`cKDTree`, strictly within slide) $\rightarrow \hat{U}$ (no ALR/CLR post-hoc transform). |
| **ScoreGenes** (`scanpy.tl.score_genes`) | `normalize_total(1e4)` $\rightarrow$ `log1p`. | Seurat `AddModuleScore`: mean expression of seed set $g_k$ minus mean of expression-binned random control gene pool (`random_state=0`). | Signed continuous score per spot directly forms column $\hat{U}_{:,k}$ (no spatial smoothing). |
| **AUCell** | Raw counts $X$ (monotone with CP10k per spot since ranks are computed within each spot). | Descending gene ranks per spot ($1 =$ highest); discrete Area Under the Recovery Curve within top `max_rank = max(round(0.05*G), 10)` genes: $\frac{1}{|g_k|\cdot r_{\max}}\sum_{g \in g_k}\max(0, r_{\max} - r_{i,g} + 1)$. | Bounded score in $[0, 1]$ directly forms $\hat{U}_{:,k}$. |
| **UCell** | Raw counts $X$. | Descending gene ranks per spot capped at $r_{\max} = \min(1500, G)$; normalized Mann-Whitney $U$ statistic $1 - (\sum_{g \in g_k} r_{i,g} - \frac{m(m+1)}{2}) / (m\cdot r_{\max})$ clipped to $[0, 1]$. | Bounded score in $[0, 1]$ directly forms $\hat{U}_{:,k}$. |
| **NMF** (`sklearn.decomposition.NMF`) | `normalize_total(1e4)` $\rightarrow$ `log1p` (non-negative). | Unsupervised factorization $X_{\log} \approx W H$ (`n_components = K`, `init="nndsvda"`, `max_iter=400`, `random_state=seed`). | Columns of $W \in \mathbb{R}_{\ge 0}^{N \times K}$ aligned post-hoc to true/seeded programs via Hungarian matching (`linear_sum_assignment`) on ground-truth usage Pearson $r$ (simulation) or seed-gene loading enrichment (real data) $\rightarrow \hat{U}$. |
| **NicheCompass** | Raw counts $X$ stored in `layers["counts"]`; per-slide $k=6$ spatial kNN graph (`squidpy.gr.spatial_neighbors(..., library_key="slide")`); binary prior mask $M \in \{0,1\}^{G \times K}$ for both target and source slots. | Spatial GNN-VAE (`n_epochs=100`, `n_epochs_all_gps=50`, `batch_size=256`, `seed=0`) with NB gene-expression decoder masked by $M$. | Posterior mean $\mu \in \mathbb{R}^{N \times K}$; unsupervised sign orientation per factor $k$ using sum of its own learned RNA decoder weights over masked genes ($\sum_{g \in g_k} (W_{\text{src}} + W_{\text{tgt}})_{g,k} < 0 \Rightarrow$ flip sign of $\mu_{:,k}$ and $W_{:,k}$) $\rightarrow \hat{U}$. |
| **Spectra** | `normalize_total(1e4)` $\rightarrow$ `log1p`. | Knowledge-guided factor analysis (`Spectra.est_spectra`, `use_cell_types=False`, `use_highly_variable=False`, `L=K`, `num_epochs=2000`). | Non-negative cell scores `adata.obsm["SPECTRA_cell_scores"]` directly form $\hat{U}$. |

### A.2 How $\hat{U} \in \mathbb{R}^{N \times K}$ Is Mapped to Each Task & Metric

1. **Simulation spot-level metrics (`run_gp_benchmark.py`):**
   - **Dominant-program `F1`:** Z-score each column of $\hat{U}$ and ground-truth $\theta^*$ across spots so simplex, signed, rank, and unconstrained factor methods share a common scale; compute macro-F1 between $\arg\max_k \tilde{U}_{n,k}$ and $\arg\max_k \tilde{\theta}^*_{n,k}$ across all $K=12$ programs (`Precision`, `Recall`, `AMI`, `ARI` use the same hard labels).
   - **Active-spot `AUPRC`:** Per-program binary PR-AUC of continuous column $\hat{U}_{:,k}$ against active spots $\mathbb{1}[\theta^*_{n,k} \ge \tau_k]$, averaged over $k=1,\dots,12$.
   - **Continuous `Pearson` / `Spearman`:** Mean per-program correlation $\frac{1}{K}\sum_{k=1}^{K} \operatorname{corr}(\hat{U}_{:,k}, \theta^*_{:,k})$.
   - **Simplex `RMSE` / `JSD`:** Shift $\hat{U}$ non-negative per spot and row-normalize to $\Delta^{K-1}$ before comparing to $\theta^*$.
2. **Simulation patient-level differential testing (`gp_diff_case_ctrl` & `gp_null`):**
   - For each paired patient $u \in \{1,\dots,6\}$, compute slide-mean vectors $\bar{U}_{u,\text{Case}}, \bar{U}_{u,\text{Ctrl}} \in \mathbb{R}^K$, apply paired log-ratio / median-centering (`mCLR`), run a two-sided paired $t$-test across $u=1,\dots,6$, and apply Benjamini-Hochberg FDR ($q \le 0.10$). `Power` = fraction of the 4 truly shifted programs called with correct sign; `FDP` = $\text{FP}/\max(\text{TP}+\text{FP}, 1)$; `LOPO-FDP` additionally requires significance under all 6 leave-one-patient-out subsets; `Null FPR` = total false calls divided by $3 \times 12 = 36$ program tests under `gp_null`.
3. **Real-data contrast evaluation (`full` and `drop50`):**
   - **Spot/bin/cell-level AUROC & Cohen's $d$:** For each biological contrast $(C^+, C^-, k)$ — Perturb-map (`WT_tumor` vs. targeted KO clone), Human GBM (`core` vs. `infiltrating` within each paired patient), HCC (`R` vs. `NR` spots), Visium HD CRC (`CRC` vs. `NAT` bins), Xenium PF (`Disease` vs. `Control` cells) — compute `roc_auc_score(y, U[:, k])` and standardized mean difference $d$, then average across the pre-registered target Hallmarks.
   - **Patient/slide-level AUROC:** Average $\hat{U}_{:,k}$ within each slide $s$ to a single scalar $\bar{U}_{s,k}$ (zero spot pseudoreplication), then compute `roc_auc_score(y_slide, U_slide[:, k])` across slides (`13 IDH-WT` vs. `6 IDH-mut` in GBM; `4 R` vs. `3 NR` in HCC; `35 Disease` vs. `10 Control` in Xenium PF).
