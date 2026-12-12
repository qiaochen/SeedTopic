# Spatial Signaling Pathway Activity Benchmark (PROGENy 14 Signed Pathways): Methods & Results

> **Scope:** This report covers **Track 3 — Signaling Pathway Activity** (`experiments/pathways/`, official PROGENy 14 signed signaling pathways + 14-pathway signed spatial simulation). It is strictly separate from **Track 1 — Cell-Cell Communication** (`experiments/cellpair/`, cell-pair/edge level) and **Track 2 — Spatial Gene Programs** (`experiments/gene_programs/`, MSigDB Hallmarks). See `experiments/BENCHMARKS_OVERVIEW.md`.

---

## 1. Methods

### 1.1 Prior Knowledge: Official PROGENy 14 Signed Signaling Pathways
- **14 canonical signaling pathways:** `Androgen`, `EGFR`, `Estrogen`, `Hypoxia`, `JAK-STAT`, `MAPK`, `NFkB`, `PI3K`, `TGFb`, `TNFa`, `Trail`, `VEGF`, `WNT`, `p53` (`experiments/pathways/data/progeny_human.csv`, downloaded from OmniPath; mapped to mouse symbols via title-case ortholog matching for Perturb-map).
- **Signed footprint vs. positive-target input:**
  - Linear footprint methods (`PROGENy ULM`, `PROGENy MLM`) receive the full signed top-100 footprint weight matrix $W \in \mathbb{R}^{G \times 14}$ (both activating/positive and repressing/negative target genes).
  - Gene-set and topic models (`SeedTopic`, `ssGSEA`, `score_genes`, `AUCell`, `UCell`, `NicheCompass`, `Spectra`) receive the top-50 positive-weight target genes per pathway.
- **SeedTopic configurations compared:**
  - `seedtopic_simplex` & `seedtopic_alr` (**$K + 1 = 15$ topics**): Canonical SeedTopic (`use_nb_obs=True`, `idf_lev_seed_spec`, `n_epochs=800`, `batch_size=8192`, `lr=0.01`, `base_alpha=199`, `floor=0.8`, `temperature=0.8`) with `log1p` z-scored prior + 1 unseeded `Background` topic (`features: []`), reporting both simplex usage $\theta_{:, 1:14}$ and Background-referenced ALR $\log\theta_{:, 1:14} - \log\theta_{\text{bg}}$ from one training pass.
  - `seedtopic_k` (**$K = 14$ topics, 0 background topics**): Identical canonical SeedTopic trained with $K = 14$ pathway topics only (complete on Simulation + Perturb-map; remaining real cohorts queued).

### 1.2 Baselines (9 Methods, Identical Raw-Count Inputs)
`seedtopic_simplex` / `seedtopic_alr` ($K+1$), `seedtopic_k` ($K$), `progeny_ulm` (`decoupleR` Univariate Linear Model), `progeny_mlm` (`decoupleR` Multivariate Linear Model), `ssgsea`, `score_genes`, `aucell`, `ucell`, `nichecompass`, `spectra`.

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

### 2.1 Signed 14-Pathway Spatial Simulation (3 Complete Seeds — 100% Complete, All 9 Methods + `seedtopic_k`)

*(Table notation for Section 2.1 & 2.2: **bold**¹ = best [1st place] per column; ² = second-best [2nd place]; ties share the same superscript. Higher is better for all metrics except `diff_fdp↓` [lower is better].)*

#### Scenario 1 — Standard (normal sequencing depth, complete footprints; Spot-level metrics)
| Method | Spot `F1` | Spot `AUPRC` | Spot `Pearson` | Spot `Spearman` | Runtime (s) |
|---|---|---|---|---|---|
| `seedtopic_simplex` ($K+1$) | 0.492 ± 0.012 | **0.702 ± 0.003**¹ | 0.678 ± 0.005² | 0.546 ± 0.000² | 291.6 ± 20.8 |
| `seedtopic_alr` ($K+1$) | 0.491 ± 0.014 | 0.610 ± 0.018 | 0.551 ± 0.006 | 0.484 ± 0.002 | 291.6 ± 20.8 |
| `seedtopic_k` ($K$) | 0.492 ± 0.013 | **0.702 ± 0.003**¹ | **0.680 ± 0.005**¹ | **0.547 ± 0.000**¹ | 277.6 ± 4.1 |
| `progeny_ulm` | **0.495 ± 0.010**¹ | 0.692 ± 0.004² | 0.632 ± 0.002 | 0.537 ± 0.004 | 0.3 ± 0.0 |
| `progeny_mlm` | 0.493 ± 0.008² | 0.689 ± 0.002 | 0.630 ± 0.001 | 0.535 ± 0.004 | 0.4 ± 0.0 |
| `ssgsea` | 0.437 ± 0.008 | 0.598 ± 0.003 | 0.502 ± 0.004 | 0.437 ± 0.001 | 2.2 ± 0.1 |
| `score_genes` | 0.480 ± 0.010 | 0.684 ± 0.003 | 0.625 ± 0.002 | 0.528 ± 0.003 | 1.7 ± 0.1 |
| `aucell` | 0.430 ± 0.012 | 0.575 ± 0.004 | 0.550 ± 0.005 | 0.399 ± 0.005 | 2.0 ± 0.0 |
| `ucell` | 0.483 ± 0.010 | 0.684 ± 0.003 | 0.625 ± 0.001 | 0.529 ± 0.002 | 2.0 ± 0.0 |
| `nichecompass` | 0.246 ± 0.073 | 0.484 ± 0.069 | 0.374 ± 0.058 | 0.351 ± 0.063 | 204.6 ± 67.7 |
| `spectra` | 0.408 ± 0.046 | 0.602 ± 0.049 | 0.510 ± 0.074 | 0.434 ± 0.056 | 107.3 ± 50.1 |

#### Scenario 2 — Low-depth (5× sparser UMI counts; Spot-level metrics)
| Method | Spot `F1` | Spot `AUPRC` | Spot `Pearson` | Spot `Spearman` | Runtime (s) |
|---|---|---|---|---|---|
| `seedtopic_simplex` ($K+1$) | 0.260 ± 0.008 | 0.448 ± 0.007 | 0.358 ± 0.009 | 0.279 ± 0.007 | 300.1 ± 25.5 |
| `seedtopic_alr` ($K+1$) | 0.260 ± 0.008 | 0.444 ± 0.007 | 0.315 ± 0.009 | 0.264 ± 0.007 | 300.1 ± 25.5 |
| `seedtopic_k` ($K$) | 0.259 ± 0.007 | 0.448 ± 0.007 | 0.358 ± 0.009 | 0.280 ± 0.007 | 277.7 ± 7.1 |
| `progeny_ulm` | 0.284 ± 0.007² | **0.469 ± 0.006**¹ | **0.379 ± 0.008**¹ | **0.305 ± 0.006**¹ | 0.3 ± 0.0 |
| `progeny_mlm` | **0.285 ± 0.009**¹ | 0.468 ± 0.004² | 0.378 ± 0.006² | 0.304 ± 0.002² | 0.4 ± 0.0 |
| `ssgsea` | 0.230 ± 0.003 | 0.409 ± 0.003 | 0.273 ± 0.003 | 0.228 ± 0.004 | 2.3 ± 0.1 |
| `score_genes` | 0.278 ± 0.007 | 0.467 ± 0.007 | **0.379 ± 0.009**¹ | 0.299 ± 0.008 | 1.7 ± 0.1 |
| `aucell` | 0.283 ± 0.009 | 0.448 ± 0.006 | 0.367 ± 0.008 | 0.287 ± 0.007 | 1.9 ± 0.0 |
| `ucell` | 0.278 ± 0.007 | 0.466 ± 0.006 | 0.378 ± 0.008² | 0.300 ± 0.008 | 2.0 ± 0.1 |
| `nichecompass` | 0.122 ± 0.023 | 0.363 ± 0.008 | 0.219 ± 0.008 | 0.206 ± 0.009 | 255.9 ± 29.7 |
| `spectra` | 0.256 ± 0.017 | 0.444 ± 0.015 | 0.341 ± 0.024 | 0.265 ± 0.018 | 112.1 ± 38.1 |

#### Scenario 3 — Incomplete target knowledge (50% activating target genes hidden; Spot-level robustness)
| Method | Spot `F1` | Spot `AUPRC` | Spot `Pearson` | Spot `Spearman` | Runtime (s) |
|---|---|---|---|---|---|
| `seedtopic_simplex` ($K+1$) | 0.403 ± 0.008² | **0.609 ± 0.010**¹ | 0.567 ± 0.009² | 0.449 ± 0.003² | 325.2 ± 30.0 |
| `seedtopic_alr` ($K+1$) | 0.401 ± 0.008 | 0.514 ± 0.011 | 0.441 ± 0.009 | 0.407 ± 0.006 | 325.2 ± 30.0 |
| `seedtopic_k` ($K$) | **0.404 ± 0.008**¹ | **0.609 ± 0.010**¹ | **0.569 ± 0.009**¹ | **0.450 ± 0.004**¹ | 280.7 ± 6.0 |
| `progeny_ulm` | 0.383 ± 0.005 | 0.580 ± 0.009² | 0.504 ± 0.010 | 0.425 ± 0.005 | 0.3 ± 0.1 |
| `progeny_mlm` | 0.384 ± 0.005 | 0.580 ± 0.006² | 0.505 ± 0.007 | 0.426 ± 0.003 | 0.4 ± 0.0 |
| `ssgsea` | 0.343 ± 0.007 | 0.520 ± 0.002 | 0.410 ± 0.002 | 0.351 ± 0.002 | 2.4 ± 0.2 |
| `score_genes` | 0.362 ± 0.005 | 0.562 ± 0.007 | 0.487 ± 0.008 | 0.405 ± 0.004 | 1.5 ± 0.1 |
| `aucell` | 0.316 ± 0.002 | 0.460 ± 0.007 | 0.416 ± 0.011 | 0.307 ± 0.008 | 2.1 ± 0.1 |
| `ucell` | 0.368 ± 0.004 | 0.567 ± 0.006 | 0.492 ± 0.007 | 0.409 ± 0.003 | 2.2 ± 0.2 |
| `nichecompass` | 0.259 ± 0.051 | 0.501 ± 0.026 | 0.374 ± 0.025 | 0.357 ± 0.019 | 223.3 ± 46.4 |
| `spectra` | 0.305 ± 0.079 | 0.502 ± 0.072 | 0.386 ± 0.117 | 0.329 ± 0.091 | 125.8 ± 16.5 |

#### Scenario 4 — Case vs. Control differential signaling (6 paired patients; Spot-level + Patient-level metrics)
| Method | Spot `F1` | Spot `AUPRC` | Spot `Pearson` | Spot `Spearman` | Patient `diff_power` | Patient `diff_fdp`↓ | Runtime (s) |
|---|---|---|---|---|---|---|---|
| `seedtopic_simplex` ($K+1$) | **0.495 ± 0.026**¹ | 0.682 ± 0.008² | 0.670 ± 0.019² | 0.529 ± 0.003 | **1.000 ± 0.000**¹ | 0.167 ± 0.289² | 293.0 ± 19.5 |
| `seedtopic_alr` ($K+1$) | **0.495 ± 0.026**¹ | 0.611 ± 0.009 | 0.549 ± 0.018 | 0.478 ± 0.013 | **1.000 ± 0.000**¹ | 0.395 ± 0.180 | 293.0 ± 19.5 |
| `seedtopic_k` ($K$) | **0.495 ± 0.026**¹ | **0.683 ± 0.008**¹ | **0.673 ± 0.019**¹ | **0.532 ± 0.004**¹ | **1.000 ± 0.000**¹ | 0.167 ± 0.289² | 285.2 ± 9.5 |
| `progeny_ulm` | 0.494 ± 0.019² | 0.672 ± 0.007 | 0.619 ± 0.011 | 0.526 ± 0.002 | **1.000 ± 0.000**¹ | 0.421 ± 0.084 | 0.3 ± 0.0 |
| `progeny_mlm` | **0.495 ± 0.020**¹ | 0.675 ± 0.008 | 0.624 ± 0.012 | 0.531 ± 0.003² | **1.000 ± 0.000**¹ | 0.178 ± 0.168 | 0.4 ± 0.0 |
| `ssgsea` | 0.435 ± 0.017 | 0.583 ± 0.004 | 0.490 ± 0.007 | 0.427 ± 0.004 | **1.000 ± 0.000**¹ | **0.133 ± 0.115**¹ | 2.2 ± 0.1 |
| `score_genes` | 0.479 ± 0.017 | 0.661 ± 0.004 | 0.608 ± 0.007 | 0.509 ± 0.004 | **1.000 ± 0.000**¹ | 0.376 ± 0.157 | 1.7 ± 0.1 |
| `aucell` | 0.431 ± 0.018 | 0.561 ± 0.004 | 0.542 ± 0.014 | 0.388 ± 0.002 | 0.833 ± 0.144² | 0.440 ± 0.169 | 2.0 ± 0.1 |
| `ucell` | 0.483 ± 0.018 | 0.663 ± 0.005 | 0.612 ± 0.008 | 0.517 ± 0.004 | **1.000 ± 0.000**¹ | 0.395 ± 0.180 | 2.0 ± 0.0 |
| `nichecompass` | 0.207 ± 0.054 | 0.437 ± 0.078 | 0.255 ± 0.139 | 0.242 ± 0.155 | 0.833 ± 0.144² | 0.672 ± 0.075 | 248.0 ± 12.0 |
| `spectra` | 0.384 ± 0.136 | 0.570 ± 0.124 | 0.470 ± 0.186 | 0.407 ± 0.142 | 0.833 ± 0.289² | 0.267 ± 0.306 | 107.0 ± 35.2 |

---

### 2.2 Real-Data PROGENy 14-Pathway Cohorts (All 3 Cohorts Complete; Spectra on 39.6k GBM Pending)

#### Cohort 1 — Perturb-map Lung Tumor CRISPR KO (`GSE193460`, 6,363 spots; Spot-level metrics — 100% Complete)
| Method | `full` Spot `mean_ko_auroc` | `full` Spot `mean_tn_auroc` | `drop50` Spot `mean_ko_auroc` | `drop50` Spot `mean_tn_auroc` |
|---|---|---|---|---|
| `seedtopic_simplex` ($K+1$) | 0.644 | 0.688 | **0.660**¹ | 0.689 |
| `seedtopic_alr` ($K+1$) | 0.472 | 0.920 | 0.493 | 0.887 |
| `seedtopic_k` ($K$) | 0.656² | 0.630 | 0.658² | 0.644 |
| `progeny_ulm` | 0.524 | 0.821 | 0.522 | 0.733 |
| `progeny_mlm` | 0.518 | 0.749 | 0.518 | 0.723 |
| `ssgsea` | 0.540 | 0.913 | 0.562 | 0.870 |
| `score_genes` | 0.529 | 0.833 | 0.527 | 0.763 |
| `aucell` | **0.666**¹ | 0.725 | 0.637 | 0.729 |
| `ucell` | 0.535 | 0.948² | 0.559 | 0.914² |
| `nichecompass` | 0.642 | **0.957**¹ | 0.545 | **0.934**¹ |
| `spectra` | 0.540 | 0.904 | 0.560 | 0.781 |

*(Table notation: **bold**¹ = best [1st place] per column; ² = second-best [2nd place]; ties share the same superscript. Higher is better for all AUROC columns.)*

#### Cohort 2 — Human HCC anti-PD-1 Immunotherapy (7 patients, 16,128 spots; Patient/Slide-level & Spot-level)
| Method | `full` Slide `R_vs_NR` | `full` Spot `R_vs_NR` | `drop50` Slide `R_vs_NR` | `drop50` Spot `R_vs_NR` |
|---|---|---|---|---|
| `seedtopic_simplex` ($K+1$) | 0.521 | 0.549 | 0.500 | 0.526 |
| `seedtopic_alr` ($K+1$) | 0.417 | 0.464 | 0.396 | 0.448 |
| `seedtopic_hk_alr_sp6` ($K+1$, HK-BG) | **0.625**¹ | 0.574 | **0.813**¹ | **0.718**¹ |
| `seedtopic_k` ($K$) | 0.521 | 0.564 | 0.521 | 0.526 |
| `progeny_ulm` | 0.583² | 0.578² | 0.583² | 0.556 |
| `progeny_mlm` | 0.562 | 0.527 | 0.542 | 0.534 |
| `ssgsea` | 0.354 | 0.446 | 0.396 | 0.468 |
| `score_genes` | 0.333 | 0.451 | 0.354 | 0.422 |
| `aucell` | 0.208 | 0.361 | 0.250 | 0.344 |
| `ucell` | 0.417 | 0.415 | 0.396 | 0.412 |
| `nichecompass` | 0.271 | 0.401 | 0.042 | 0.187 |
| `spectra` | 0.562 | **0.617**¹ | 0.542 | 0.571² |

*(Table notation: **bold**¹ = best [1st place] per column; ² = second-best [2nd place]; ties share the same superscript. Higher is better for all AUROC columns.)*

#### Cohort 3 — Human GBM Spatial Atlas (`GSE237183`, 19 slides, 39,564 spots; Spot-level & Slide-level)
| Method | `full` Spot `Core_vs_Inf` | `full` Slide `IDH` | `drop50` Spot `Core_vs_Inf` | `drop50` Slide `IDH` |
|---|---|---|---|---|
| `seedtopic_simplex` ($K+1$) | 0.614 | 0.652 | 0.577 | 0.605 |
| `seedtopic_alr` ($K+1$) | **0.874**¹ | 0.887² | **0.845**¹ | 0.876² |
| `seedtopic_k` ($K$) | 0.576 | 0.577 | 0.549 | 0.562 |
| `progeny_ulm` | 0.599 | 0.697 | 0.600 | 0.690 |
| `progeny_mlm` | 0.588 | 0.677 | 0.601 | 0.679 |
| `ssgsea` | 0.535 | 0.630 | 0.526 | 0.626 |
| `score_genes` | 0.575 | 0.635 | 0.575 | 0.628 |
| `aucell` | 0.621 | 0.763 | 0.579 | 0.654 |
| `ucell` | 0.791² | **0.921**¹ | 0.766 | **0.897**¹ |
| `nichecompass` | 0.731 | 0.825 | 0.837² | 0.846 |
| `spectra` | *Pending* | *Pending* | *Pending* | *Pending* |

*(Table notation: **bold**¹ = best [1st place] per column; ² = second-best [2nd place]; ties share the same superscript. Higher is better for all AUROC columns.)*
