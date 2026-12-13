# Spatial Signaling Pathway Activity Benchmark (PROGENy 14 Signed Pathways): Methods & Results

> **Scope:** This report covers **Track 3 — Signaling Pathway Activity** (`experiments/pathways/`, official PROGENy 14 signed signaling pathways + 14-pathway signed spatial simulation). It is strictly separate from **Track 1 — Cell-Cell Communication** (`experiments/cellpair/`, cell-pair/edge level) and **Track 2 — Spatial Gene Programs** (`experiments/gene_programs/`, MSigDB Hallmarks). See `experiments/BENCHMARKS_OVERVIEW.md`.

---

## 1. Methods

### 1.1 Prior Knowledge: Official PROGENy 14 Signed Signaling Pathways
- **14 canonical signaling pathways:** `Androgen`, `EGFR`, `Estrogen`, `Hypoxia`, `JAK-STAT`, `MAPK`, `NFkB`, `PI3K`, `TGFb`, `TNFa`, `Trail`, `VEGF`, `WNT`, `p53` (`experiments/pathways/data/progeny_human.csv`, downloaded from OmniPath; mapped to mouse symbols via title-case ortholog matching for Perturb-map).
- **Signed footprint vs. positive-target input:**
  - Linear footprint methods (`PROGENy ULM`, `PROGENy MLM`) receive the full signed top-100 footprint weight matrix $W \in \mathbb{R}^{G \times 14}$ (both activating/positive and repressing/negative target genes).
  - Gene-set and topic models (`SeedTopic`, `ssGSEA`, `score_genes`, `AUCell`, `UCell`, `NicheCompass`, `Spectra`) receive the top-50 positive-weight target genes per pathway.
- **Universal SeedTopic configuration (identical across all simulations and real cohorts):**
  - `seedtopic` (**$K + 3 = 17$ topics**, `fixed_b3_unseeded_alr_med_sp6`): Canonical SeedTopic (`use_nb_obs=True`, `idf_lev_seed_spec`, `n_epochs=800`, `batch_size=8192`, `lr=0.01`, `base_alpha=199`, `floor=0.8`, `temperature=0.8`) with `log1p` z-scored prior + **3 unseeded background topics** (`features: []`, zero housekeeping gene list) + **median-shrunk Empirical-Bayes ALR** $s_{i,k} = \log(\theta_{i,k} + 10^{-6}) - \log(\theta_{i,\text{bg}} + \operatorname{median}_j(\theta_{j,\text{bg}}))$, where $\theta_{i,\text{bg}} = \sum_{b=1}^{3} \theta_{i, K+b}$, followed by per-slide $k = 6$ kNN spatial smoothing (canonical `k_neighbors = 6`). Selected by cross-study universal ablation (`experiments/shared_spatial/UNIVERSAL_GRID_LEADERBOARD.md`) with zero per-dataset switching.

### 1.2 Baselines (9 Methods, Identical Raw-Count Inputs)
`seedtopic` ($K+3$, `alr_med_sp6`), `progeny_ulm` (`decoupleR` Univariate Linear Model), `progeny_mlm` (`decoupleR` Multivariate Linear Model), `ssgsea`, `score_genes`, `aucell`, `ucell`, `nichecompass`, `spectra`.

### 1.3 Signed 14-Pathway Spatial Simulation Design (`run_pathway_sim.py`)
To benchmark intracellular signaling inference against exact ground truth without circularity, we generate a **multi-patient spatial Negative Binomial dataset** of **6 paired patients × 2 slides (Control + Case) × 1,500 spots/slide = 18,000 spots** and **558 genes** (14 signaling pathways of 20 activating + 10 repressing target genes each, with 20% cross-pathway positive-target overlap, plus 200 background/housekeeping genes). Each pathway exhibits distinct spatial patterns (gradients and localized signaling niches), passed through sublinear Hill saturation and patient/slice batch effects before Gamma-Poisson NB count sampling.

We evaluate **four human-interpretable stress scenarios** (3 independent random seeds each):
1. **Standard (normal sequencing depth, complete footprints):** Baseline test asking how accurately each method recovers continuous spot-level activity of 14 overlapping, signed signaling pathways when all target genes are known and sequencing depth is standard (`1×` UMI depth).
2. **Low-depth (5× sparser UMI counts):** Identical tissue and pathways, but sequencing depth is downsampled to `0.2×` (5× fewer UMIs per spot), mimicking ultra-sparse high-resolution spatial technologies where individual target genes frequently drop out to zero.
3. **Incomplete target knowledge (50% of activating target genes hidden):** Half of each pathway's true activating target genes are randomly withheld from every method's input gene set and footprint matrix $W$. Evaluates **robustness of spot-level pathway activity inference** when half of the known target genes are missing.
4. **Case vs. Control differential signaling (6 paired patients):** In the Case slide (`g = 1`) of each paired patient, 2 pathways (`EGFR`, `JAK-STAT`) are truly upregulated (`2.8×`) and 2 pathways (`TGFb`, `p53`) are truly downregulated (`0.35×`), while the remaining 10 pathways are unchanged. Tests patient-level differential detection power (`diff_power`) and false-discovery control (`diff_fdp`) at BH-FDR $\le 0.10$ without spot-level pseudoreplication.

### 1.4 Exact Evaluation Metric Definitions (Grouped by Evaluation Level)

Let $\hat{U} \in \mathbb{R}^{N \times P}$ denote each method's inferred spot-by-pathway activity matrix ($N$ spots, $P = 14$ pathways) and $T \in \mathbb{R}^{N \times P}$ the ground-truth pathway activity in simulation. Every metric is computed at one of two strictly separated levels:

#### A. Spot-Level Metrics (each individual spatial spot $n \in \{1,\dots,N\}$ is one observation)
- **Simulation `F1` (Macro-averaged dominant-pathway F1):** To compare simplex-valued (`SeedTopic`), signed (`PROGENy ULM/MLM`, `score_genes`), and rank-based (`ssGSEA`, `AUCell`, `UCell`) outputs on a common scale, each pathway column is z-scored across spots ($\tilde{U}_{:,p} = (\hat{U}_{:,p} - \mu_p)/\sigma_p$, $\tilde{T}_{:,p} = (T_{:,p} - \mu_p^T)/\sigma_p^T$). Each spot is assigned its dominant pathway $\hat{y}_n = \arg\max_p \tilde{U}_{n,p}$ vs. $y_n = \arg\max_p \tilde{T}_{n,p}$, and `F1` is the macro-averaged F1 across all $P=14$ pathways.
- **Simulation `AUPRC` (Mean active-spot AUPRC):** For each pathway $p$, spots in the top quartile of true activity ($y_{n,p} = \mathbb{1}[T_{n,p} \ge Q_{0.75}(T_{:,p})]$) are labeled active, and `AUPRC` is the mean Area Under the Precision-Recall Curve $\frac{1}{P}\sum_{p=1}^P \text{AP}(y_{:,p}, \hat{U}_{:,p})$ across all 14 pathways.
- **Simulation `Pearson` / `Spearman`:** Mean per-pathway Pearson ($r$) and Spearman ($\rho$) correlation between inferred activity $\hat{U}_{:,p}$ and ground-truth activity $T_{:,p}$ across all $N=18,000$ spots: $\frac{1}{P}\sum_{p=1}^P \text{corr}(\hat{U}_{:,p}, T_{:,p})$.
- **Real Perturb-map `mean_ko_auroc`:** Mean spot-level binary AUROC separating wild-type tumor spots (`WT_tumor`, label `1`) from CRISPR knockout spots (label `0`) across the 3 targeted causal contrasts on the slides carrying each KO clone: (`Tgfbr2_KO → TGFb` on `KP_1, KP_2, KP_4` [note: biologically inverted `0.24–0.46` for all 9 methods due to stromal TGF-β/EMT remodeling in surrounding Visium spots, Dhainaut et al. *Cell* 2022]; `Ifngr2_KO → JAK-STAT` on `KP_2, KP_3`; `Jak2_KO → JAK-STAT` on `KP_1`).
- **Real Perturb-map `mean_tn_auroc`:** Mean spot-level binary AUROC separating `WT_tumor` (label `1`) from `Normal` lung (label `0`) across all 4 slides on the 4 canonical tumor-activated pathways (`MAPK`, `EGFR`, `Hypoxia`, `VEGF`).
- **Real HCC anti-PD-1 `spot_auroc`:** Mean spot-level binary AUROC separating Responder (`R`, label `1`) from Non-Responder (`NR`, label `0`) spots across the 4 immunotherapy pathways (`JAK-STAT`, `NFkB`, `TNFa`, `Trail`).
- **Real Human GBM `Core_vs_Inf`:** For each of the 4 paired GBM patients (`ZH881`, `ZH916`, `ZH1007`, `ZH1019`) and each of the 6 core-enriched pathways (`Hypoxia`, `VEGF`, `NFkB`, `TNFa`, `EGFR`, `MAPK`), we compute the within-patient spot-level binary AUROC separating `core` (label `1`) from `infiltrating` margin (label `0`), then average across patients and pathways.

#### B. Patient / Slide-Level Metrics (one aggregated value per patient or slide — zero spot pseudoreplication)
- **Simulation `diff_power` & `diff_fdp` (Paired patient-level differential signaling):** For each patient $u \in \{1,\dots,6\}$, we compute the paired Case-minus-Control mean difference vector $d_u = \bar{U}_{u,\text{Case}} - \bar{U}_{u,\text{Control}} \in \mathbb{R}^{14}$ and median-center across pathways ($d_u \leftarrow d_u - \text{median}(d_u)$) to remove global shifts. For each pathway $p$, a two-sided one-sample $t$-test tests $H_0: \mathbb{E}[d_{u,p}] = 0$ across the 6 patients, followed by Benjamini-Hochberg FDR adjustment (`called` iff $q_p \le 0.10$). A call is a True Positive (`TP`) iff pathway $p$ is truly shifted AND $\text{sign}(\bar{d}_p) = \text{sign}(y_p^{\text{true}})$; otherwise it is a False Positive (`FP`). Then:
  $$\text{diff\_power} = \frac{\text{TP}}{4}, \qquad \text{diff\_fdp} = \frac{\text{FP}}{\max(\text{TP} + \text{FP}, 1)}.$$
- **Real HCC anti-PD-1 `slide_auroc`:** For each of the 7 patient slides, we first average spot scores to one scalar per slide $\bar{U}_{s,p}$, then compute the slide-level binary AUROC separating the 4 Responder slides (`1`) from the 3 Non-Responder slides (`0`), averaged over `JAK-STAT`, `NFkB`, `TNFa`, `Trail`.
- **Real Human GBM `IDH_slide`:** For each of the 19 glioma slides, we average spot scores to one scalar per slide $\bar{U}_{s,p}$, then compute the slide-level binary AUROC separating the 13 IDH-wild-type GBM slides (`1`) from the 6 IDH-mutant slides (`0`), averaged over `Hypoxia`, `VEGF`, `NFkB`, `TNFa`, `EGFR`, `MAPK`.

---

## 2. Results

### 2.1 Signed 14-Pathway Spatial Simulation (3 Complete Seeds — 100% Complete, All 9 Methods; Universal `SeedTopic K+3 alr_med_sp6`)

*(Table notation for Section 2.1 & 2.2: **bold**¹ = best [1st place] per column; ² = second-best [2nd place]; ties share the same superscript. Higher is better for all metrics except `diff_fdp↓` [lower is better].)*

#### Scenario 1 — Standard (normal sequencing depth, complete footprints; Spot-level metrics)
| Method | Spot `F1` | Spot `AUPRC` | Spot `Pearson` | Spot `Spearman` | Runtime (s) |
|---|---|---|---|---|---|
| `seedtopic` ($K+3$, `alr_med_sp6`) | **0.661 ± 0.014**¹ | **0.899 ± 0.004**¹ | **0.844 ± 0.002**¹ | **0.748 ± 0.002**¹ | 281.0 ± 3.0 |
| `progeny_ulm` | 0.495 ± 0.010² | 0.692 ± 0.004² | 0.632 ± 0.002² | 0.537 ± 0.004² | 0.3 ± 0.0 |
| `progeny_mlm` | 0.493 ± 0.008 | 0.689 ± 0.002 | 0.630 ± 0.001 | 0.535 ± 0.004 | 0.4 ± 0.0 |
| `ssgsea` | 0.437 ± 0.008 | 0.598 ± 0.003 | 0.502 ± 0.004 | 0.437 ± 0.001 | 2.2 ± 0.1 |
| `score_genes` | 0.480 ± 0.010 | 0.684 ± 0.003 | 0.625 ± 0.002 | 0.528 ± 0.003 | 1.7 ± 0.1 |
| `aucell` | 0.430 ± 0.012 | 0.575 ± 0.004 | 0.550 ± 0.005 | 0.399 ± 0.005 | 2.0 ± 0.0 |
| `ucell` | 0.483 ± 0.010 | 0.684 ± 0.003 | 0.625 ± 0.001 | 0.529 ± 0.002 | 2.0 ± 0.0 |
| `nichecompass` | 0.246 ± 0.073 | 0.484 ± 0.069 | 0.374 ± 0.058 | 0.351 ± 0.063 | 204.6 ± 67.7 |
| `spectra` | 0.408 ± 0.046 | 0.602 ± 0.049 | 0.510 ± 0.074 | 0.434 ± 0.056 | 107.3 ± 50.1 |

#### Scenario 2 — Low-depth (5× sparser UMI counts; Spot-level metrics)
| Method | Spot `F1` | Spot `AUPRC` | Spot `Pearson` | Spot `Spearman` | Runtime (s) |
|---|---|---|---|---|---|
| `seedtopic` ($K+3$, `alr_med_sp6`) | **0.474 ± 0.009**¹ | **0.708 ± 0.007**¹ | **0.629 ± 0.009**¹ | **0.536 ± 0.009**¹ | 279.9 ± 1.0 |
| `progeny_ulm` | 0.284 ± 0.007 | 0.469 ± 0.006² | 0.379 ± 0.008² | 0.305 ± 0.006² | 0.3 ± 0.0 |
| `progeny_mlm` | 0.285 ± 0.009² | 0.468 ± 0.004 | 0.378 ± 0.006 | 0.304 ± 0.002 | 0.4 ± 0.0 |
| `ssgsea` | 0.230 ± 0.003 | 0.409 ± 0.003 | 0.273 ± 0.003 | 0.228 ± 0.004 | 2.3 ± 0.1 |
| `score_genes` | 0.278 ± 0.007 | 0.467 ± 0.007 | 0.379 ± 0.009² | 0.299 ± 0.008 | 1.7 ± 0.1 |
| `aucell` | 0.283 ± 0.009 | 0.448 ± 0.006 | 0.367 ± 0.008 | 0.287 ± 0.007 | 1.9 ± 0.0 |
| `ucell` | 0.278 ± 0.007 | 0.466 ± 0.006 | 0.378 ± 0.008 | 0.300 ± 0.008 | 2.0 ± 0.1 |
| `nichecompass` | 0.122 ± 0.023 | 0.363 ± 0.008 | 0.219 ± 0.008 | 0.206 ± 0.009 | 255.9 ± 29.7 |
| `spectra` | 0.256 ± 0.017 | 0.444 ± 0.015 | 0.341 ± 0.024 | 0.265 ± 0.018 | 112.1 ± 38.1 |

#### Scenario 3 — Incomplete target knowledge (50% activating target genes hidden; Spot-level robustness)
| Method | Spot `F1` | Spot `AUPRC` | Spot `Pearson` | Spot `Spearman` | Runtime (s) |
|---|---|---|---|---|---|
| `seedtopic` ($K+3$, `alr_med_sp6`) | **0.604 ± 0.017**¹ | **0.850 ± 0.006**¹ | **0.787 ± 0.006**¹ | **0.678 ± 0.008**¹ | 280.0 ± 2.2 |
| `progeny_ulm` | 0.383 ± 0.005 | 0.580 ± 0.009² | 0.504 ± 0.010 | 0.425 ± 0.005 | 0.3 ± 0.1 |
| `progeny_mlm` | 0.384 ± 0.005² | 0.580 ± 0.006² | 0.505 ± 0.007² | 0.426 ± 0.003² | 0.4 ± 0.0 |
| `ssgsea` | 0.343 ± 0.007 | 0.520 ± 0.002 | 0.410 ± 0.002 | 0.351 ± 0.002 | 2.4 ± 0.2 |
| `score_genes` | 0.362 ± 0.005 | 0.562 ± 0.007 | 0.487 ± 0.008 | 0.405 ± 0.004 | 1.5 ± 0.1 |
| `aucell` | 0.316 ± 0.002 | 0.460 ± 0.007 | 0.416 ± 0.011 | 0.307 ± 0.008 | 2.1 ± 0.1 |
| `ucell` | 0.368 ± 0.004 | 0.567 ± 0.006 | 0.492 ± 0.007 | 0.409 ± 0.003 | 2.2 ± 0.2 |
| `nichecompass` | 0.259 ± 0.051 | 0.501 ± 0.026 | 0.374 ± 0.025 | 0.357 ± 0.019 | 223.3 ± 46.4 |
| `spectra` | 0.305 ± 0.079 | 0.502 ± 0.072 | 0.386 ± 0.117 | 0.329 ± 0.091 | 125.8 ± 16.5 |

#### Scenario 4 — Case vs. Control differential signaling (6 paired patients; Spot-level + Patient-level metrics)
| Method | Spot `F1` | Spot `AUPRC` | Spot `Pearson` | Spot `Spearman` | Patient `diff_power` | Patient `diff_fdp`↓ | Runtime (s) |
|---|---|---|---|---|---|---|---|
| `seedtopic` ($K+3$, `alr_med_sp6`) | **0.681 ± 0.018**¹ | **0.878 ± 0.003**¹ | **0.832 ± 0.008**¹ | **0.739 ± 0.010**¹ | **1.000 ± 0.000**¹ | 0.344 ± 0.150 | 280.5 ± 2.3 |
| `progeny_ulm` | 0.494 ± 0.019 | 0.672 ± 0.007 | 0.619 ± 0.011 | 0.526 ± 0.002 | **1.000 ± 0.000**¹ | 0.421 ± 0.084 | 0.3 ± 0.0 |
| `progeny_mlm` | 0.495 ± 0.020² | 0.675 ± 0.008² | 0.624 ± 0.012² | 0.531 ± 0.003² | **1.000 ± 0.000**¹ | 0.178 ± 0.168² | 0.4 ± 0.0 |
| `ssgsea` | 0.435 ± 0.017 | 0.583 ± 0.004 | 0.490 ± 0.007 | 0.427 ± 0.004 | **1.000 ± 0.000**¹ | **0.133 ± 0.115**¹ | 2.2 ± 0.1 |
| `score_genes` | 0.479 ± 0.017 | 0.661 ± 0.004 | 0.608 ± 0.007 | 0.509 ± 0.004 | **1.000 ± 0.000**¹ | 0.376 ± 0.157 | 1.7 ± 0.1 |
| `aucell` | 0.431 ± 0.018 | 0.561 ± 0.004 | 0.542 ± 0.014 | 0.388 ± 0.002 | 0.833 ± 0.144² | 0.440 ± 0.169 | 2.0 ± 0.1 |
| `ucell` | 0.483 ± 0.018 | 0.663 ± 0.005 | 0.612 ± 0.008 | 0.517 ± 0.004 | **1.000 ± 0.000**¹ | 0.395 ± 0.180 | 2.0 ± 0.0 |
| `nichecompass` | 0.207 ± 0.054 | 0.437 ± 0.078 | 0.255 ± 0.139 | 0.242 ± 0.155 | 0.833 ± 0.144² | 0.672 ± 0.075 | 248.0 ± 12.0 |
| `spectra` | 0.384 ± 0.136 | 0.570 ± 0.124 | 0.470 ± 0.186 | 0.407 ± 0.142 | 0.833 ± 0.289² | 0.267 ± 0.306 | 107.0 ± 35.2 |

---

### 2.2 Real-Data PROGENy 14-Pathway Cohorts (100% Complete Across All 3 Cohorts & All 9 Methods; Universal `SeedTopic K+3 alr_med_sp6`)

#### Cohort 1 — Perturb-map Lung Tumor CRISPR KO (`GSE193460`, 6,363 spots; Spot-level metrics — 100% Complete)
| Method | `full` Spot `mean_ko_auroc` | `full` Spot `mean_tn_auroc` | `drop50` Spot `mean_ko_auroc` | `drop50` Spot `mean_tn_auroc` |
|---|---|---|---|---|
| `seedtopic` ($K+3$, `alr_med_sp6`) | 0.544 | 0.875 | 0.568² | 0.850 |
| `progeny_ulm` | 0.524 | 0.821 | 0.522 | 0.733 |
| `progeny_mlm` | 0.518 | 0.749 | 0.518 | 0.723 |
| `ssgsea` | 0.540 | 0.913 | 0.562 | 0.870 |
| `score_genes` | 0.529 | 0.833 | 0.527 | 0.763 |
| `aucell` | **0.666**¹ | 0.725 | **0.637**¹ | 0.729 |
| `ucell` | 0.535 | 0.948² | 0.559 | 0.914² |
| `nichecompass` | 0.642² | **0.957**¹ | 0.545 | **0.934**¹ |
| `spectra` | 0.540 | 0.904 | 0.560 | 0.781 |

*(Table notation: **bold**¹ = best [1st place] per column; ² = second-best [2nd place]; ties share the same superscript. Higher is better for all AUROC columns.)*

#### Cohort 2 — Human HCC anti-PD-1 Immunotherapy (7 patients, 16,128 spots; Patient/Slide-level & Spot-level)
| Method | `full` Slide `R_vs_NR` | `full` Spot `R_vs_NR` | `drop50` Slide `R_vs_NR` | `drop50` Spot `R_vs_NR` |
|---|---|---|---|---|
| `seedtopic` ($K+3$, `alr_med_sp6`) | 0.521 | 0.520 | 0.438 | 0.476 |
| `progeny_ulm` | **0.583**¹ | 0.578² | **0.583**¹ | 0.556² |
| `progeny_mlm` | 0.562² | 0.527 | 0.542² | 0.534 |
| `ssgsea` | 0.354 | 0.446 | 0.396 | 0.468 |
| `score_genes` | 0.333 | 0.451 | 0.354 | 0.422 |
| `aucell` | 0.208 | 0.361 | 0.250 | 0.344 |
| `ucell` | 0.417 | 0.415 | 0.396 | 0.412 |
| `nichecompass` | 0.271 | 0.401 | 0.042 | 0.187 |
| `spectra` | 0.562² | **0.617**¹ | 0.542² | **0.571**¹ |

*(Table notation: **bold**¹ = best [1st place] per column; ² = second-best [2nd place]; ties share the same superscript. Higher is better for all AUROC columns.)*

#### Cohort 3 — Human GBM Spatial Atlas (`GSE237183`, 19 slides, 39,564 spots; Spot-level & Slide-level)
| Method | `full` Spot `Core_vs_Inf` | `full` Slide `IDH` | `drop50` Spot `Core_vs_Inf` | `drop50` Slide `IDH` |
|---|---|---|---|---|
| `seedtopic` ($K+3$, `alr_med_sp6`) | **0.834**¹ | 0.835² | 0.801² | 0.803 |
| `progeny_ulm` | 0.599 | 0.697 | 0.600 | 0.690 |
| `progeny_mlm` | 0.588 | 0.677 | 0.601 | 0.679 |
| `ssgsea` | 0.535 | 0.630 | 0.526 | 0.626 |
| `score_genes` | 0.575 | 0.635 | 0.575 | 0.628 |
| `aucell` | 0.621 | 0.763 | 0.579 | 0.654 |
| `ucell` | 0.791² | **0.921**¹ | 0.766 | **0.897**¹ |
| `nichecompass` | 0.731 | 0.825 | **0.837**¹ | 0.846² |
| `spectra` | 0.771 | 0.833 | 0.768 | 0.823 |

*(Table notation: **bold**¹ = best [1st place] per column; ² = second-best [2nd place]; ties share the same superscript. Higher is better for all AUROC columns. Cross-cohort universal ablation records across all 7 architectures × readouts are preserved in `experiments/shared_spatial/UNIVERSAL_GRID_LEADERBOARD.md`.)*

#### Cross-Cohort Summary Across All 3 Real PROGENy Cohorts (10 Primary Columns: 5 `full` + 5 `drop50`)
| Method | `full` Mean AUROC | `drop50` Mean AUROC | All-10 Mean AUROC | `full` Avg Rank↓ | `drop50` Avg Rank↓ | **All-10 Avg Rank↓** |
|---|---:|---:|---:|---:|---:|---:|
| `seedtopic` ($K+3$, `alr_med_sp6`) | **0.722**¹ | 0.692 | 0.707 | **3.00**¹ | **3.20**¹ | **3.10**¹ |
| `ucell` | **0.722**¹ | **0.706**¹ | **0.714**¹ | 3.20² | 3.50² | 3.35² |
| `spectra` | **0.722**¹ | 0.695² | 0.708² | 3.40 | 3.50² | 3.45 |
| `nichecompass` | 0.685 | 0.641 | 0.663 | 3.80 | 3.80 | 3.80 |
| `progeny_ulm` | 0.645 | 0.626 | 0.635 | 5.60 | 5.40 | 5.50 |
| `aucell` | 0.597 | 0.570 | 0.583 | 5.80 | 6.20 | 6.00 |
| `ssgsea` | 0.594 | 0.596 | 0.595 | 6.30 | 5.90 | 6.10 |
| `progeny_mlm` | 0.619 | 0.613 | 0.616 | 6.70 | 6.30 | 6.50 |
| `score_genes` | 0.581 | 0.569 | 0.575 | 7.20 | 7.20 | 7.20 |

*(Summary computed across the 5 primary contrast columns per task: `Pmap KO`, `Pmap TN`, `HCC Slide`, `GBM Core`, `GBM IDH`; lower is better for `Avg Rank↓`.)*

---

## Appendix A. Method-by-Method Input Preprocessing, Output Readout, and Metric Mapping

Every method receives the **exact same canonical input** `AnnData` (`adata.X` = raw integer UMI counts $X \in \mathbb{Z}_{\ge 0}^{N \times G}$, `adata.obsm["spatial"]` = 2D spatial coordinates with slide IDs in `adata.obs["slide"]`). Signed linear footprint methods (`PROGENy ULM`, `PROGENy MLM`) receive the signed top-100 PROGENy weight matrix $W \in \mathbb{R}^{G \times 14}$; gene-set and topic methods (`SeedTopic`, `ssGSEA`, `ScoreGenes`, `AUCell`, `UCell`, `NicheCompass`, `Spectra`) receive the identical validated positive-target seed dictionary $\mathcal{S} = \{g_p\}_{p=1}^{14}$ (top-50 activating targets per pathway; 50% randomly withheld in `drop50`). Each method outputs a spot-by-pathway activity matrix $\hat{U} \in \mathbb{R}^{N \times 14}$.

### A.1 How Each Method Processes the Input Matrix and Produces Its Activity Matrix $\hat{U} \in \mathbb{R}^{N \times 14}$

| Method | Input Matrix Preprocessing | Model / Scoring Mechanism | Raw Output & Readout Transform to $\hat{U} \in \mathbb{R}^{N \times 14}$ | Learned Target Loadings $\hat{B}$ (`pw_drop50` $\beta$) |
|---|---|---|---|---|
| **SeedTopic** (`K+3`, `alr_med_sp6`) | Raw counts $X$ to NB decoder (`use_nb_obs=True`); `idf_lev_seed_spec` encoder input; `log1p(CP10k)` per-pathway mean z-scored across spots + 3 zero-logit background columns passed through `softmax(z / 0.8)` for per-spot Dirichlet prior (`base_alpha=199`, `floor=0.8`). | Variational Negative Binomial topic model (`enc_hid_dim=64`, `n_epochs=800`, `batch_size=8192`, `lr=0.01`, `AdamW`, `early_stop=(N>=50k)`) with $P=14$ seeded + 3 unseeded background topics ($K+3=17$). | Posterior topic simplex $\theta \in \Delta^{16}$; $\theta_{i,\text{bg}} = \sum_{b=1}^{3} \theta_{i,14+b}$; median-shrunk EB-ALR $s_{i,p} = \log(\theta_{i,p}+10^{-6}) - \log(\theta_{i,\text{bg}} + \operatorname{median}_j(\theta_{j,\text{bg}}))$, followed by per-slide $k=6$ kNN spatial smoothing (`cKDTree`, strictly within slide) $\rightarrow \hat{U}$. | Pearson correlation between each pathway's readout column $\hat{U}_{:,p}$ and `log1p(CP10k)` expression across all $G$ genes. |
| **PROGENy-ULM** (`decoupleR` ULM) | `normalize_total(1e4)` $\rightarrow$ `log1p` ($X_{\log} \in \mathbb{R}^{N \times G}$); signed footprint matrix $W \in \mathbb{R}^{G \times 14}$. | Univariate OLS per spot $i$ and pathway $p$: Pearson correlation $r_{i,p}$ between centered $X_{\log,i}$ and $W_{:,p}$, converted to exact OLS $t$-statistic $t_{i,p} = r_{i,p}\sqrt{(G-2)/(1-r_{i,p}^2)}$. | Signed $t$-statistic matrix directly forms $\hat{U}$. | None (`loadings=None`). |
| **PROGENy-MLM** (`decoupleR` MLM) | `normalize_total(1e4)` $\rightarrow$ `log1p` ($X_{\log}$); joint design matrix $D = [\mathbf{1}, W] \in \mathbb{R}^{G \times 15}$. | Joint multivariate OLS across all 14 pathways simultaneously (ridge-stabilized $(D^\top D + 10^{-8}I)^{-1} D^\top X_{\log}^\top$, $\text{df}=G-15$); coefficient divided by OLS standard error $\hat{\beta}_{p,i} / \operatorname{SE}_{p,i}$. | Signed joint OLS $t$-statistic matrix directly forms $\hat{U}$. | None (`loadings=None`). |
| **ssGSEA** (Barbie et al. *Nature* 2009) | `normalize_total(1e4)` $\rightarrow$ `log1p` ($X_{\log}$). | Genes sorted descending per spot; rank-weighted Kolmogorov-Smirnov enrichment score ($\alpha = 0.25$) summing $(P_{\text{hit}} - P_{\text{miss}})$ across ranks for each positive-target set $g_p$. | Continuous enrichment score directly forms $\hat{U}_{:,p}$. | None (`loadings=None`). |
| **ScoreGenes** (`scanpy.tl.score_genes`) | `normalize_total(1e4)` $\rightarrow$ `log1p`. | Seurat `AddModuleScore`: mean expression of positive-target set $g_p$ minus expression-matched control gene pool (`random_state=0`). | Signed score directly forms $\hat{U}_{:,p}$. | None (`loadings=None`). |
| **AUCell** | Raw counts $X$. | Descending gene ranks per spot; discrete Area Under the Recovery Curve up to `max_rank = max(round(0.05*G), 10)`. | Bounded score in $[0, 1]$ directly forms $\hat{U}_{:,p}$. | None (`loadings=None`). |
| **UCell** | Raw counts $X$. | Descending gene ranks per spot capped at $r_{\max} = \min(1500, G)$; normalized Mann-Whitney $U$ statistic clipped to $[0, 1]$. | Bounded score in $[0, 1]$ directly forms $\hat{U}_{:,p}$. | None (`loadings=None`). |
| **NicheCompass** | Raw counts $X$ in `layers["counts"]`; per-slide $k=6$ spatial kNN graph (`squidpy.gr.spatial_neighbors(..., library_key="slide")`); binary positive-target mask $M \in \{0,1\}^{G \times 14}$. | Spatial GNN-VAE (`n_epochs=100`, `n_epochs_all_gps=50`, `batch_size=256`, `seed=0`) with masked NB decoder. | Posterior mean $\mu \in \mathbb{R}^{N \times 14}$; unsupervised sign orientation per pathway $p$ using sum of its own learned RNA decoder weights over masked target genes ($\sum_{g \in g_p} (W_{\text{src}}+W_{\text{tgt}})_{g,p} < 0 \Rightarrow$ flip sign) $\rightarrow \hat{U}$. | Oriented source decoder weights $W_{\text{src}}^\top \in \mathbb{R}^{14 \times G}$. |
| **Spectra** | `normalize_total(1e4)` $\rightarrow$ `log1p`. | Knowledge-guided factor analysis (`Spectra.est_spectra`, `use_cell_types=False`, `use_highly_variable=False`, `L=14`, `num_epochs=2000`). | Non-negative cell scores `adata.obsm["SPECTRA_cell_scores"]` directly form $\hat{U}$. | Factor matrix `adata.uns["SPECTRA_factors"]` $\in \mathbb{R}^{14 \times G}$. |

### A.2 How $\hat{U} \in \mathbb{R}^{N \times 14}$ Is Mapped to Each Task & Metric

1. **Simulation spot-level metrics (`run_pathway_sim.py`):**
   - **Dominant-pathway `F1`:** Z-score each column of $\hat{U}$ and ground-truth $T$ across spots so simplex, $t$-statistic, and rank methods share a common scale; compute macro-F1 between $\arg\max_p \tilde{U}_{n,p}$ and $\arg\max_p \tilde{T}_{n,p}$.
   - **Active-spot `AUPRC`:** Per-pathway PR-AUC of $\hat{U}_{:,p}$ against top-quartile active spots $\mathbb{1}[T_{n,p} \ge Q_{0.75}(T_{:,p})]$, averaged over $p=1,\dots,14$.
   - **Continuous `Pearson` / `Spearman`:** Mean per-pathway correlation $\frac{1}{14}\sum_{p=1}^{14} \operatorname{corr}(\hat{U}_{:,p}, T_{:,p})$.
   - **Held-out target recovery (`pw_drop50` `beta_auprc`):** For methods returning $\hat{B}$, rank all non-seed genes by $\hat{B}_{p,:}$ and compute PR-AUC / NDCG@50 / Recall@20 against the withheld 50% positive target genes.
2. **Simulation patient-level differential signaling (`pw_diff_case_ctrl`):**
   - For each paired patient $u \in \{1,\dots,6\}$, compute $d_u = \bar{U}_{u,\text{Case}} - \bar{U}_{u,\text{Ctrl}} \in \mathbb{R}^{14}$ and median-center across pathways ($d_u \leftarrow d_u - \operatorname{median}(d_u)$). Run a two-sided one-sample $t$-test across the 6 patients with BH-FDR ($q \le 0.10$); compute `diff_power = TP / 4` and `diff_fdp = FP / max(TP + FP, 1)`.
3. **Real-data cohort evaluation (`run_real_pathways.py`, `full` and `drop50`):**
   - **Spot-level AUROC:** `roc_auc_score(y, U[:, p])` averaged over pre-registered pathways for Perturb-map CRISPR KO (`Tgfbr2→TGFb`, `Ifngr2→JAK-STAT`, `Jak2→JAK-STAT`), Perturb-map Tumor vs. Normal (`MAPK`, `EGFR`, `Hypoxia`, `VEGF`), HCC (`R` vs. `NR` spots on `JAK-STAT`, `NFkB`, `TNFa`, `Trail`), and Human GBM paired patients (`core` vs. `infiltrating` on `Hypoxia`, `VEGF`, `NFkB`, `TNFa`, `EGFR`, `MAPK`).
   - **Patient/slide-level AUROC:** Average $\hat{U}_{:,p}$ per slide to a single scalar $\bar{U}_{s,p}$ (zero spot pseudoreplication), then compute `roc_auc_score(y_slide, U_slide[:, p])` across slides (`4 R` vs. `3 NR` in HCC; `13 IDH-WT` vs. `6 IDH-mut` in GBM).
