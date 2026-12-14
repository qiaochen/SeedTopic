# Spatial Signaling Pathway Activity Benchmark (PROGENy 14 Signed Pathways): Methods & Results

> **Scope:** This report covers **Track 3 — Signaling Pathway Activity** (`experiments/pathways/`, official PROGENy 14 signed signaling pathways + 14-pathway signed spatial simulation). It is strictly separate from **Track 1 — Cell-Cell Communication** (`experiments/cellpair/`, cell-pair/edge level) and **Track 2 — Spatial Gene Programs** (`experiments/gene_programs/`, MSigDB Hallmarks). See `experiments/BENCHMARKS_OVERVIEW.md`.

---

## 1. Methods

### 1.1 Prior Knowledge: Official PROGENy 14 Signed Signaling Pathways
- **14 canonical signaling pathways:** `Androgen`, `EGFR`, `Estrogen`, `Hypoxia`, `JAK-STAT`, `MAPK`, `NFkB`, `PI3K`, `TGFb`, `TNFa`, `Trail`, `VEGF`, `WNT`, `p53` (`experiments/pathways/data/progeny_human.csv`, downloaded from OmniPath; mapped to mouse symbols via title-case ortholog matching for Perturb-map).
- **Signed footprint vs. positive-target input:**
  - Linear footprint methods (`PROGENy ULM`, `PROGENy MLM`) receive the full signed top-100 footprint weight matrix $W \in \mathbb{R}^{G \times 14}$ (both activating/positive and repressing/negative target genes).
  - Gene-set and topic models (`SeedTopic`, `ssGSEA`, `score_genes`, `AUCell`, `UCell`, `NicheCompass`, `Spectra`) receive the top-50 positive-weight target genes per pathway.
- **Universal SeedTopic configuration (default `readout="proportion"`, identical across all simulations and real cohorts):**
  - `seedtopic` (**$K + 3 = 17$ topics**, `SGCN, bg_logit=auto, readout="proportion"`): Canonical SeedTopic (`use_nb_obs=True`, `idf_lev_seed_spec`, `n_epochs=800`, `batch_size=8192`, `lr=0.01`, `base_alpha=199`, `floor=0.8`, `temperature=0.8`) with 1-hop per-slide $k=6$ SGCN input aggregation ($\alpha = 0.5$), `log1p` z-scored prior + **3 unseeded background topics** (`features: []`, zero housekeeping gene list) anchored at parameter-free $b_0 = T \log(Q_{0.75}(\sum_{k=1}^{K} e^{z_{i,k}/T}) / 3)$, and posterior topic proportion readout $\theta_{:,1:14}$ with canonical per-slide $k = 6$ kNN spatial smoothing. Zero modifications to core `seededntm/` and zero per-dataset switching (`experiments/pathways/results_sgcn_auto_sim/` and `experiments/pathways/results_sgcn_auto_real/`).
  - *Why specifically $B = 3$ (not $0$, $1$, or a larger/adaptive $B$)?* Non-target spatial UMI variance spans three orthogonal biological axes (*intact host parenchyma*, *stroma/ECM/vasculature*, and *basal/technical variation*). Under `bg_logit=auto`, dividing by $B$ keeps total prior background mass invariant to $B$ while $B$ sets the background emission rank: $B=0$ collapses on Tumor-vs-Normal, $B=1$ is under-parameterized on heterogeneous multi-patient cohorts (`PW HCC`: `0.375` vs. `0.521`), and larger data-adaptive $B \in [1, 8]$ (`SVD`/`Leiden`) absorb genuine disease variance (`PW HCC`: `0.396`). Fixed $B = 3$ ranked **#1** across the 7-architecture cross-study ablation (`experiments/shared_spatial/SEEDTOPIC_DESIGN_RATIONALE.md`).
- **Optional adaptive readout (`readout="auto"`, `experiments/shared_spatial/auto_select_readout.py`):** Operates on the **exact same trained posterior** $\theta \in \Delta^{16}$ (zero retraining, zero ground-truth labels) using $(\operatorname{median}(\theta_{\text{bg}}), \operatorname{IQR}(\theta_{\text{bg}}), \text{PC1}_{\text{alr}})$ on the analyzed spot subset: keeps `proportion` in within-compartment contrasts lacking normal parenchyma ($\operatorname{median}(\theta_{\text{bg}}) < 0.15$, e.g., Perturb-map WT vs. KO tumor) and balanced multi-niche signaling (all 4 pathway simulations: $\operatorname{IQR} \le 0.111$, $\text{PC1} \le 0.689$), and switches to `bg_normalized` ($\theta_p / (\theta_p + \theta_{\text{bg}}) \in (0, 1)$, spatially smoothed within slide) when intact normal background ($\operatorname{median} \ge 0.15$) co-occurs with multi-pathway co-activation crowding ($\operatorname{IQR} \ge 0.15$ and $\text{PC1}_{\text{alr}} \ge 0.85$; e.g., Perturb-map Tumor vs. Normal, GBM Core vs. Infiltrating, HCC).

### 1.2 Baselines (9 Methods, Identical Raw-Count Inputs)
`seedtopic` ($K+3$, `SGCN`, `bg_logit=auto`, `readout="proportion"`), `progeny_ulm` (`decoupleR` Univariate Linear Model), `progeny_mlm` (`decoupleR` Multivariate Linear Model), `ssgsea`, `score_genes`, `aucell`, `ucell`, `nichecompass`, `spectra`.

### 1.3 Signed 14-Pathway Spatial Simulation Design (`run_pathway_sim.py`)
To benchmark intracellular signaling inference against exact ground truth without circularity, we generate a **multi-patient spatial Negative Binomial dataset** of **6 paired patients × 2 slides (Control + Case) × 1,500 spots/slide = 18,000 spots** and **558 genes** (14 signaling pathways of 20 activating + 10 repressing target genes each, with 20% cross-pathway positive-target overlap, plus 200 background/housekeeping genes). Each pathway exhibits distinct spatial patterns (gradients and localized signaling niches), passed through sublinear Hill saturation and patient/slice batch effects before Gamma-Poisson NB count sampling.

We evaluate **four human-interpretable stress scenarios** (3 independent random seeds each):
1. **Standard (normal sequencing depth, complete footprints):** Baseline test asking how accurately each method recovers continuous spot-level activity of 14 overlapping, signed signaling pathways when all target genes are known and sequencing depth is standard (`1×` UMI depth).
2. **Low-depth (5× sparser UMI counts):** Identical tissue and pathways, but sequencing depth is downsampled to `0.2×` (5× fewer UMIs per spot), mimicking ultra-sparse high-resolution spatial technologies where individual target genes frequently drop out to zero.
3. **Incomplete target knowledge (50% of activating target genes hidden):** Half of each pathway's true activating target genes are randomly withheld from every method's input gene set and footprint matrix $W$. Evaluates **robustness of spot-level pathway activity inference** when half of the known target genes are missing.
4. **Case vs. Control differential signaling (6 paired patients):** In the Case slide (`g = 1`) of each paired patient, 2 pathways (`EGFR`, `JAK-STAT`) are truly upregulated (`2.8×`) and 2 pathways (`TGFb`, `p53`) are truly downregulated (`0.35×`), while the remaining 10 pathways are unchanged. Tests patient-level differential detection power (`diff_power`) and false-discovery control (`diff_fdp`) at BH-FDR $\le 0.10$ without spot-level pseudoreplication.

### 1.4 Real Spatial Cohorts & Evaluation Protocol (`run_real_pathways.py`)
We evaluate all 9 methods across **three real 10x Visium cohorts** (`Perturb-map` `6,363` spots / 4 slides; `HCC anti-PD-1` `16,128` spots / 7 patients; `Human GBM Atlas` `39,564` spots / 19 slides; full cohort metadata in `experiments/gene_programs/GENE_PROGRAMS_STUDY.md` §1.4.2):
- **Single-fit multi-contrast evaluation:** Every method is trained **once** per cohort on the untouched raw-count matrix. Multiple contrasts on the same dataset (e.g., Perturb-map within-tumor `WT_tumor vs. CRISPR_KO` [`KO`] and `WT_tumor vs. Normal_lung` [`TN`], or GBM `Core_vs_Inf` and `IDH`) are evaluated from that exact same trained output without refitting.
- **Incomplete-prior stress test (`full` vs. `drop50`):** `drop50` is a **real-data incomplete-prior stress test** (not synthetic expression): tissue UMI counts, coordinates, and labels remain 100% real, while 50% of each pathway's activating target genes are randomly withheld identically from every method's input gene set / footprint matrix $W$ to test robustness under incomplete pathway annotations.

### 1.5 Exact Evaluation Metric Definitions (Grouped by Evaluation Level)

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

### 2.1 Signed 14-Pathway Spatial Simulation (3 Complete Seeds — 100% Complete, All 9 Methods; Universal `SeedTopic K+3, SGCN, bg_logit=auto, readout="proportion"`)

*(Table notation for Section 2.1 & 2.2: **bold**¹ = best [1st place] per column; ² = second-best [2nd place]; ties share the same superscript. Additional superscripts [³–⁹] on the `seedtopic` row show SeedTopic's exact rank across all 9 methods in every column. Higher is better for all metrics except `diff_fdp↓` and `Avg Rank↓` [lower is better].)*

#### Scenario 1 — Standard (normal sequencing depth, complete footprints; Spot-level metrics)
| Method | Spot `F1` | Spot `AUPRC` | Spot `Pearson` | Spot `Spearman` | Runtime (s) |
|---|---|---|---|---|---|
| `seedtopic` ($K+3$, `SGCN`, `auto`, `proportion`) | **0.678 ± 0.016**¹ | **0.923 ± 0.003**¹ | **0.865 ± 0.004**¹ | **0.775 ± 0.003**¹ | 277.4 ± 12.1 |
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
| `seedtopic` ($K+3$, `SGCN`, `auto`, `proportion`) | **0.503 ± 0.012**¹ | **0.757 ± 0.004**¹ | **0.699 ± 0.005**¹ | **0.592 ± 0.008**¹ | 271.5 ± 2.3 |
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
| `seedtopic` ($K+3$, `SGCN`, `auto`, `proportion`) | **0.622 ± 0.023**¹ | **0.881 ± 0.003**¹ | **0.820 ± 0.001**¹ | **0.705 ± 0.007**¹ | 267.8 ± 4.1 |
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
| `seedtopic` ($K+3$, `SGCN`, `auto`, `proportion`) | **0.696 ± 0.017**¹ | **0.901 ± 0.002**¹ | **0.858 ± 0.002**¹ | **0.769 ± 0.012**¹ | **1.000 ± 0.000**¹ | **0.067 ± 0.115**¹ | 269.5 ± 5.8 |
| `progeny_ulm` | 0.494 ± 0.019 | 0.672 ± 0.007 | 0.619 ± 0.011 | 0.526 ± 0.002 | **1.000 ± 0.000**¹ | 0.421 ± 0.084 | 0.3 ± 0.0 |
| `progeny_mlm` | 0.495 ± 0.020² | 0.675 ± 0.008² | 0.624 ± 0.012² | 0.531 ± 0.003² | **1.000 ± 0.000**¹ | 0.178 ± 0.168 | 0.4 ± 0.0 |
| `ssgsea` | 0.435 ± 0.017 | 0.583 ± 0.004 | 0.490 ± 0.007 | 0.427 ± 0.004 | **1.000 ± 0.000**¹ | 0.133 ± 0.115² | 2.2 ± 0.1 |
| `score_genes` | 0.479 ± 0.017 | 0.661 ± 0.004 | 0.608 ± 0.007 | 0.509 ± 0.004 | **1.000 ± 0.000**¹ | 0.376 ± 0.157 | 1.7 ± 0.1 |
| `aucell` | 0.431 ± 0.018 | 0.561 ± 0.004 | 0.542 ± 0.014 | 0.388 ± 0.002 | 0.833 ± 0.144² | 0.440 ± 0.169 | 2.0 ± 0.1 |
| `ucell` | 0.483 ± 0.018 | 0.663 ± 0.005 | 0.612 ± 0.008 | 0.517 ± 0.004 | **1.000 ± 0.000**¹ | 0.395 ± 0.180 | 2.0 ± 0.0 |
| `nichecompass` | 0.207 ± 0.054 | 0.437 ± 0.078 | 0.255 ± 0.139 | 0.242 ± 0.155 | 0.833 ± 0.144² | 0.672 ± 0.075 | 248.0 ± 12.0 |
| `spectra` | 0.384 ± 0.136 | 0.570 ± 0.124 | 0.470 ± 0.186 | 0.407 ± 0.142 | 0.833 ± 0.289² | 0.267 ± 0.306 | 107.0 ± 35.2 |

---

### 2.2 Real-Data PROGENy 14-Pathway Cohorts (100% Complete Across All 3 Cohorts & All 9 Methods; Universal `SeedTopic K+3, SGCN, bg_logit=auto, readout="proportion"`)

#### Cohort 1 — Perturb-map Lung Tumor CRISPR KO (`GSE193460`, 6,363 spots; Spot-level metrics — 100% Complete)
| Method | `full` Spot `mean_ko_auroc` | `full` Spot `mean_tn_auroc` | `drop50` Spot `mean_ko_auroc` | `drop50` Spot `mean_tn_auroc` | `Avg Rank`↓ |
|---|---|---|---|---|---|
| `seedtopic` *(default `proportion`)* | 0.577³ | 0.883⁵ | 0.614² | 0.846⁴ | 3.50³ |
| `seedtopic (readout="auto")` *(swapped rank)* | 0.577³ `[proportion]` | **0.976**¹ `[bg_normalized]` | 0.614² `[proportion]` | **0.971**¹ `[bg_normalized]` | **1.75**¹ *(swapped)* |
| `progeny_ulm` | 0.524 | 0.821 | 0.522 | 0.733 | 7.50 |
| `progeny_mlm` | 0.518 | 0.749 | 0.518 | 0.723 | 8.75 |
| `ssgsea` | 0.540 | 0.913 | 0.562 | 0.870 | 3.38² |
| `score_genes` | 0.529 | 0.833 | 0.527 | 0.763 | 6.50 |
| `aucell` | **0.666**¹ | 0.725 | **0.637**¹ | 0.729 | 4.75 |
| `ucell` | 0.535 | 0.948² | 0.559 | 0.914² | 3.75 |
| `nichecompass` | 0.642² | **0.957**¹ | 0.545 | **0.934**¹ | **2.50**¹ |
| `spectra` | 0.540 | 0.904 | 0.560 | 0.781 | 4.38 |

*(Table notation: Ranks ¹–⁹ and `Avg Rank↓` on the 9 primary rows are computed strictly using SeedTopic's universal default `readout="proportion"`. The `seedtopic (readout="auto")` row reports the **swapped rank** and swapped `Avg Rank↓` achieved by replacing the universal `proportion` SeedTopic solution with `readout="auto"` against the 8 external baselines.)*

#### Cohort 2 — Human HCC anti-PD-1 Immunotherapy (7 patients, 16,128 spots; Patient/Slide-level & Spot-level)
| Method | `full` Slide `R_vs_NR` | `full` Spot `R_vs_NR` | `drop50` Slide `R_vs_NR` | `drop50` Spot `R_vs_NR` | `Avg Rank`↓ |
|---|---|---|---|---|---|
| `seedtopic` *(default `proportion`)* | 0.521⁴ | 0.510⁴ | 0.479⁴ | 0.497⁴ | 4.00⁴ |
| `seedtopic (readout="auto")` *(swapped rank)* | 0.562² `[bg_normalized]` | 0.548³ `[bg_normalized]` | 0.479⁴ `[bg_normalized]` | 0.483⁴ `[bg_normalized]` | 3.50⁴ *(swapped)* |
| `progeny_ulm` | **0.583**¹ | 0.578² | **0.583**¹ | 0.556² | **1.50**¹ |
| `progeny_mlm` | 0.562² | 0.527 | 0.542² | 0.534 | 2.75 |
| `ssgsea` | 0.354 | 0.446 | 0.396 | 0.468 | 5.62 |
| `score_genes` | 0.333 | 0.451 | 0.354 | 0.422 | 6.25 |
| `aucell` | 0.208 | 0.361 | 0.250 | 0.344 | 8.50 |
| `ucell` | 0.417 | 0.415 | 0.396 | 0.412 | 6.12 |
| `nichecompass` | 0.271 | 0.401 | 0.042 | 0.187 | 8.50 |
| `spectra` | 0.562² | **0.617**¹ | 0.542² | **0.571**¹ | 1.75² |

*(Table notation: Ranks ¹–⁹ and `Avg Rank↓` are computed strictly across the 9 single-configuration methods using SeedTopic's universal default `readout="proportion"`.)*

#### Cohort 3 — Human GBM Spatial Atlas (`GSE237183`, 19 slides, 39,564 spots; Spot-level & Slide-level)
| Method | `full` Spot `Core_vs_Inf` | `full` Slide `IDH` | `drop50` Spot `Core_vs_Inf` | `drop50` Slide `IDH` | `Avg Rank`↓ |
|---|---|---|---|---|---|
| `seedtopic` *(default `proportion`)* | **0.802**¹ | 0.831³ | 0.832² | 0.799⁴ | 2.50² |
| `seedtopic (readout="auto")` *(swapped rank)* | **0.880**¹ `[bg_normalized]` | 0.889² `[bg_normalized]` | **0.885**¹ `[bg_normalized]` | 0.870² `[bg_normalized]` | **1.50**¹ *(swapped)* |
| `progeny_ulm` | 0.599 | 0.697 | 0.600 | 0.690 | 5.75 |
| `progeny_mlm` | 0.588 | 0.677 | 0.601 | 0.679 | 6.25 |
| `ssgsea` | 0.535 | 0.630 | 0.526 | 0.626 | 9.00 |
| `score_genes` | 0.575 | 0.635 | 0.575 | 0.628 | 8.00 |
| `aucell` | 0.621 | 0.763 | 0.579 | 0.654 | 6.00 |
| `ucell` | 0.791² | **0.921**¹ | 0.766 | **0.897**¹ | **2.00**¹ |
| `nichecompass` | 0.731 | 0.825 | **0.837**¹ | 0.846² | 2.75 |
| `spectra` | 0.771 | 0.833² | 0.768 | 0.823 | 2.75 |

*(Table notation: Ranks ¹–⁹ and `Avg Rank↓` are computed strictly across the 9 single-configuration methods using SeedTopic's universal default `readout="proportion"`. Cross-cohort universal ablation records are preserved in `experiments/shared_spatial/UNIVERSAL_GRID_LEADERBOARD.md`.)*

### 2.3 Biological & Statistical Realities Governing Readout Selection (`readout="auto"`)

In intracellular signaling, the exact same biological distinction governs whether the posterior topic proportion $\theta_{i,p}$ (`proportion`) or the background-normalized activation $\theta_{i,p} / (\theta_{i,p} + \theta_{i,\text{bg}})$ (`bg_normalized`) is triggered from the posterior $\theta \in \Delta^{16}$:

1. **Multi-pathway co-activation against normal parenchyma (`bg_normalized` when `med_bg ≥ 0.15`, `IQR(θ_bg) ≥ 0.15`, `PC1_alr ≥ 0.85`):** Tumor-vs-normal and core-vs-infiltrating contrasts (Perturb-map Tumor vs. Normal lung, GBM Core vs. Infiltrating cortex, HCC) co-activate 4–6 canonical signaling pathways (`MAPK`, `EGFR`, `Hypoxia`, `VEGF`, `NFkB`, `TNFa`) simultaneously in the lesion while normal tissue retains high $\theta_{\text{bg}}$. Under simplex closure, the strongest pathways crowd down moderately active pathways; conditioning each pathway against $\theta_{\text{bg}}$ removes cross-pathway crowding (`Perturb-map TN: 0.883 → 0.976`, `GBM Core: 0.802 → 0.880`).
2. **Within-tumor causal perturbations (`proportion` when `med_bg < 0.15`):** On the very same Perturb-map slides, restricting analysis to `WT_tumor` vs. `CRISPR KO` spots removes normal lung parenchyma (`med_bg = 0.058–0.060`), so $\theta_{\text{bg}}$ reflects only residual stromal purity rather than normal baseline. Keeping `proportion` avoids inverting the KO contrast.
3. **Balanced multi-niche signaling (`proportion` when `IQR(θ_bg) < 0.15` or `PC1_alr < 0.85`):** Across all 4 signed 14-pathway simulations, pathways occupy distinct spatial gradients and localized niches (`IQR = 0.065–0.111`, `PC1 = 0.368–0.689`), so `proportion` remains active and preserves #1 simulation accuracy and `0.067` differential FDP.

| Scenario / Cohort | `median(θ_bg)` | `IQR(θ_bg)` | `PC1_alr` | Spatial-Biology Reality (Detected Regime) | Auto Choice | Default → Auto (`Δ`) |
|---|---:|---:|---:|---|---|---|
| **PW Sim (all 4 scenarios, `s0`)** | `0.156–0.205` | `0.065–0.111` | `0.368–0.689` | Multi-niche spatial signaling (`iqr < 0.15`, `pc1 < 0.85`) | `proportion` | unchanged (`+0.000`; preserves `FDP = 0.067`) |
| **Perturb-map `full` / `drop50` (KO)** | `0.060` / `0.058` | `0.054` / `0.055` | `0.927` / `0.920` | Within-tumor CRISPR perturbation, no normal lung (`med_bg < 0.15`) | `proportion` | `0.577 → 0.577` / `0.614 → 0.614` (`+0.000`) |
| **Perturb-map `full` / `drop50` (TN)** | `0.263` / `0.261` | `0.200` / `0.218` | `0.975` / `0.966` | Co-activated tumor vs. intact normal lung (`med, iqr ≥ 0.15`, `pc1 ≥ 0.85`) | `bg_normalized` | `0.883 → 0.976` (`+0.093`) / `0.846 → 0.971` (`+0.124`) |
| **HCC anti-PD-1 `full` / `drop50`** | `0.261` / `0.233` | `0.185` / `0.203` | `0.983` / `0.975` | Co-activated immune/tumor niches vs. background | `bg_normalized` | `0.521 → 0.562` (`+0.042`) / `0.479 → 0.479` (slide; spot `0.497 → 0.483`) |
| **Human GBM `full` / `drop50` (Core)** | `0.237` / `0.239` | `0.324` / `0.287` | `0.971` / `0.970` | Co-activated tumor core vs. intact infiltrating cortex | `bg_normalized` | `0.802 → 0.880` (`+0.077`) / `0.832 → 0.885` (`+0.053`) |

#### Practical Usage Conditions (`proportion` vs. `bg_normalized` vs. `auto`)
- **Use `readout="proportion"` (default)** for **within-compartment perturbations** (e.g., Perturb-map WT vs. CRISPR-KO tumor clones lacking normal parenchyma) and **multi-niche spatial signaling tissues** (all 4 pathway simulations), where compositional normalization cancels cross-slide/cross-lesion scale shifts and avoids purity confounding.
- **Use `readout="bg_normalized"`** for **tumor/lesion vs. intact normal parenchyma** contrasts (e.g., Perturb-map Tumor vs. Normal lung, GBM Core vs. Infiltrating Cortex) where 4–6 signaling pathways co-activate simultaneously against normal tissue background.
- **Use `readout="auto"`** for automatic, label-free selection between `proportion` and `bg_normalized` on the analyzed spot set. When restricting analysis to a single compartment on a mixed slide (e.g., `WT_tumor` vs. `KO` spots on Perturb-map slides that also contain normal lung), pass `subset_mask` to `compute_seedtopic_readout()` so the posterior diagnostics reflect the exact analyzed compartment.

**Distinct prior-knowledge reality (signed repression footprints):** On HCC anti-PD-1, `SeedTopic` matches or exceeds `PROGENy-ULM` on `NFkB` (`0.833` vs. `0.750`), `JAK-STAT` (`0.417` vs. `0.333`), and `TNFa` (`0.667` vs. `0.500`), while the remaining gap is isolated to `Trail` (`0.167` vs. `0.750`). In PROGENy, `Trail` discriminative signal in HCC is carried primarily by repressed (negative-weight) target genes (removing negative weights reduces `PROGENy-ULM` itself on `Trail` from `0.750 → 0.000`). Because positive-seed topic models observe activating targets only, pathways dominated by transcriptional repression represent a prior-knowledge regime outside readout selection.

---

## 3. Conclusions

1. **One universal, non-conditional SeedTopic configuration (`K+3 unseeded, SGCN, bg_logit=auto, readout="proportion"`) ranks #1 on every signed 14-pathway spatial simulation scenario.** Across Standard, 5× sparser (`+0.218 F1`, `+0.288 AUPRC`, `+0.320 Pearson` over the best external tool), 50%-withheld target genes (`+0.238 F1`, `+0.301 AUPRC`), and Case-vs-Control differential signaling (`1.000` power at `0.067` FDP vs. `0.133–0.672` for all 8 baselines), SeedTopic leads all 9 methods with zero architecture or hyperparameter changes.
2. **Consistent real-cohort performance with adaptive readout lifting tumor-vs-normal contrasts to #1.** Under the universal default `readout="proportion"`, SeedTopic ranks `#1` on GBM `full` Core (`0.802`), `#2` on Perturb-map `drop50` KO (`0.614`) and GBM `drop50` Core (`0.832`), and avoids the cohort collapses seen in `NicheCompass` (`0.042` on HCC `drop50`) and `AUCell` (`0.208` on HCC `full`). Enabling `readout="auto"` lifts Perturb-map Tumor vs. Normal to **`0.976 / 0.971`** (`#1`) and GBM Core to **`0.880 / 0.885`** (`#1`) while keeping all simulations and Perturb-map KO contrasts unchanged on `proportion`.
3. **Honest limitations.** On Perturb-map CRISPR KO, `AUCell` leads on causal KO separation (`0.666 / 0.637` vs. `0.577 / 0.614`). On HCC anti-PD-1, signed linear models (`PROGENy-ULM`, `PROGENy-MLM`) and `Spectra` outperform positive-target gene-set/topic methods primarily because PROGENy `Trail` relies on negative-weight repressed target genes. Because `wt_fusion_top_seed = 1.0` masks non-seed decoder weights `beta` to `-inf`, target-gene loading recovery is not evaluated.

---

## Appendix A. Method-by-Method Input Preprocessing, Output Readout, and Metric Mapping

Every method receives the **exact same canonical input** `AnnData` (`adata.X` = raw integer UMI counts $X \in \mathbb{Z}_{\ge 0}^{N \times G}$, `adata.obsm["spatial"]` = 2D spatial coordinates with slide IDs in `adata.obs["slide"]`). Signed linear footprint methods (`PROGENy ULM`, `PROGENy MLM`) receive the signed top-100 PROGENy weight matrix $W \in \mathbb{R}^{G \times 14}$; gene-set and topic methods (`SeedTopic`, `ssGSEA`, `ScoreGenes`, `AUCell`, `UCell`, `NicheCompass`, `Spectra`) receive the identical validated positive-target seed dictionary $\mathcal{S} = \{g_p\}_{p=1}^{14}$ (top-50 activating targets per pathway; 50% randomly withheld in `drop50`). Each method outputs a spot-by-pathway activity matrix $\hat{U} \in \mathbb{R}^{N \times 14}$.

### A.1 How Each Method Processes the Input Matrix and Produces Its Activity Matrix $\hat{U} \in \mathbb{R}^{N \times 14}$

| Method | Input Matrix Preprocessing | Model / Scoring Mechanism | Raw Output & Readout Transform to $\hat{U} \in \mathbb{R}^{N \times 14}$ |
|---|---|---|---|
| **SeedTopic** (`K+3`, `SGCN`, `bg_logit=auto`, `readout="proportion"`) | Raw counts $X$ to NB decoder (`use_nb_obs=True`); 1-hop per-slide $k=6$ SGCN ($\alpha=0.5$) on `idf_lev_seed_spec` encoder input and `log1p(CP10k)` prior; z-scored per-pathway means + 3 unseeded background columns with parameter-free $b_0 = T\log(Q_{0.75}(\sum_k e^{z_{i,k}/T})/3)$ passed through `softmax(z / 0.8)` for per-spot Dirichlet prior (`base_alpha=199`, `floor=0.8`). | Variational Negative Binomial topic model (`enc_hid_dim=64`, `n_epochs=800`, `batch_size=8192`, `lr=0.01`, `AdamW`, `early_stop=(N>=50k)`, `wt_fusion_top_seed=1.0` with non-seed `beta` masked) with $P=14$ seeded + 3 unseeded background topics ($K+3=17$). | Posterior topic proportion $\theta_{:,1:14}$ (`readout="proportion"`, default) or background-normalized activation $\theta_{:,p}/(\theta_{:,p}+\theta_{\text{bg}})$ (`readout="bg_normalized"` or label-free `readout="auto"`), followed by per-slide $k=6$ kNN spatial smoothing (`cKDTree`, strictly within slide) $\rightarrow \hat{U}$. |
| **PROGENy-ULM** (`decoupleR` ULM) | `normalize_total(1e4)` $\rightarrow$ `log1p` ($X_{\log} \in \mathbb{R}^{N \times G}$); signed footprint matrix $W \in \mathbb{R}^{G \times 14}$. | Univariate OLS per spot $i$ and pathway $p$: Pearson correlation $r_{i,p}$ between centered $X_{\log,i}$ and $W_{:,p}$, converted to exact OLS $t$-statistic $t_{i,p} = r_{i,p}\sqrt{(G-2)/(1-r_{i,p}^2)}$. | Signed $t$-statistic matrix directly forms $\hat{U}$. |
| **PROGENy-MLM** (`decoupleR` MLM) | `normalize_total(1e4)` $\rightarrow$ `log1p` ($X_{\log}$); joint design matrix $D = [\mathbf{1}, W] \in \mathbb{R}^{G \times 15}$. | Joint multivariate OLS across all 14 pathways simultaneously (ridge-stabilized $(D^\top D + 10^{-8}I)^{-1} D^\top X_{\log}^\top$, $\text{df}=G-15$); coefficient divided by OLS standard error $\hat{\beta}_{p,i} / \operatorname{SE}_{p,i}$. | Signed joint OLS $t$-statistic matrix directly forms $\hat{U}$. |
| **ssGSEA** (Barbie et al. *Nature* 2009) | `normalize_total(1e4)` $\rightarrow$ `log1p` ($X_{\log}$). | Genes sorted descending per spot; rank-weighted Kolmogorov-Smirnov enrichment score ($\alpha = 0.25$) summing $(P_{\text{hit}} - P_{\text{miss}})$ across ranks for each positive-target set $g_p$. | Continuous enrichment score directly forms $\hat{U}_{:,p}$. |
| **ScoreGenes** (`scanpy.tl.score_genes`) | `normalize_total(1e4)` $\rightarrow$ `log1p`. | Seurat `AddModuleScore`: mean expression of positive-target set $g_p$ minus expression-matched control gene pool (`random_state=0`). | Signed score directly forms $\hat{U}_{:,p}$. |
| **AUCell** | Raw counts $X$. | Descending gene ranks per spot; discrete Area Under the Recovery Curve up to `max_rank = max(round(0.05*G), 10)`. | Bounded score in $[0, 1]$ directly forms $\hat{U}_{:,p}$. |
| **UCell** | Raw counts $X$. | Descending gene ranks per spot capped at $r_{\max} = \min(1500, G)$; normalized Mann-Whitney $U$ statistic clipped to $[0, 1]$. | Bounded score in $[0, 1]$ directly forms $\hat{U}_{:,p}$. |
| **NicheCompass** | Raw counts $X$ in `layers["counts"]`; per-slide $k=6$ spatial kNN graph (`squidpy.gr.spatial_neighbors(..., library_key="slide")`); binary positive-target mask $M \in \{0,1\}^{G \times 14}$. | Spatial GNN-VAE (`n_epochs=100`, `n_epochs_all_gps=50`, `batch_size=256`, `seed=0`) with masked NB decoder. | Posterior mean $\mu \in \mathbb{R}^{N \times 14}$; unsupervised sign orientation per pathway $p$ using sum of its own learned RNA decoder weights over masked target genes ($\sum_{g \in g_p} (W_{\text{src}}+W_{\text{tgt}})_{g,p} < 0 \Rightarrow$ flip sign) $\rightarrow \hat{U}$. |
| **Spectra** | `normalize_total(1e4)` $\rightarrow$ `log1p`. | Knowledge-guided factor analysis (`Spectra.est_spectra`, `use_cell_types=False`, `use_highly_variable=False`, `L=14`, `num_epochs=2000`). | Non-negative cell scores `adata.obsm["SPECTRA_cell_scores"]` directly form $\hat{U}$. |

### A.2 How $\hat{U} \in \mathbb{R}^{N \times 14}$ Is Mapped to Each Task & Metric

1. **Simulation spot-level metrics (`run_pathway_sim.py`):**
   - **Dominant-pathway `F1`:** Z-score each column of $\hat{U}$ and ground-truth $T$ across spots so simplex, $t$-statistic, and rank methods share a common scale; compute macro-F1 between $\arg\max_p \tilde{U}_{n,p}$ and $\arg\max_p \tilde{T}_{n,p}$.
   - **Active-spot `AUPRC`:** Per-pathway PR-AUC of $\hat{U}_{:,p}$ against top-quartile active spots $\mathbb{1}[T_{n,p} \ge Q_{0.75}(T_{:,p})]$, averaged over $p=1,\dots,14$.
   - **Continuous `Pearson` / `Spearman`:** Mean per-pathway correlation $\frac{1}{14}\sum_{p=1}^{14} \operatorname{corr}(\hat{U}_{:,p}, T_{:,p})$.
2. **Simulation patient-level differential signaling (`pw_diff_case_ctrl`):**
   - For each paired patient $u \in \{1,\dots,6\}$, compute $d_u = \bar{U}_{u,\text{Case}} - \bar{U}_{u,\text{Ctrl}} \in \mathbb{R}^{14}$ and median-center across pathways ($d_u \leftarrow d_u - \operatorname{median}(d_u)$). Run a two-sided one-sample $t$-test across the 6 patients with BH-FDR ($q \le 0.10$); compute `diff_power = TP / 4` and `diff_fdp = FP / max(TP + FP, 1)`.
3. **Real-data cohort evaluation (`run_real_pathways.py`, `full` and `drop50`):**
   - **Spot-level AUROC:** `roc_auc_score(y, U[:, p])` averaged over pre-registered pathways for Perturb-map CRISPR KO (`Tgfbr2→TGFb`, `Ifngr2→JAK-STAT`, `Jak2→JAK-STAT`), Perturb-map Tumor vs. Normal (`MAPK`, `EGFR`, `Hypoxia`, `VEGF`), HCC (`R` vs. `NR` spots on `JAK-STAT`, `NFkB`, `TNFa`, `Trail`), and Human GBM paired patients (`core` vs. `infiltrating` on `Hypoxia`, `VEGF`, `NFkB`, `TNFa`, `EGFR`, `MAPK`).
   - **Patient/slide-level AUROC:** Average $\hat{U}_{:,p}$ per slide to a single scalar $\bar{U}_{s,p}$ (zero spot pseudoreplication), then compute `roc_auc_score(y_slide, U_slide[:, p])` across slides (`4 R` vs. `3 NR` in HCC; `13 IDH-WT` vs. `6 IDH-mut` in GBM).
