# Spatial Signaling Pathway Activity Benchmark (PROGENy 14 Signed Pathways): Methods & Results

> **Scope:** This report covers **Track 3 — Signaling Pathway Activity** (`experiments/pathways/`, official PROGENy 14 signed signaling pathways + 14-pathway signed simulation). It is strictly separate from **Track 1 — Cell-Cell Communication** (`experiments/cellpair/`, cell-pair/edge level) and **Track 2 — Spatial Gene Programs** (`experiments/gene_programs/`, MSigDB Hallmarks). See `experiments/BENCHMARKS_OVERVIEW.md`.

---

## 1. Methods

### 1.1 Prior Knowledge: Official PROGENy 14 Signed Pathways
- **Pathways ($K = 14$):** `Androgen`, `EGFR`, `Estrogen`, `Hypoxia`, `JAK-STAT`, `MAPK`, `NFkB`, `PI3K`, `TGFb`, `TNFa`, `Trail`, `VEGF`, `WNT`, `p53` (`experiments/pathways/data/progeny_human.csv`, downloaded from OmniPath).
- **Signed vs. positive-target usage:** Linear footprint methods (`PROGENy ULM`, `PROGENy MLM`) receive the full signed top-100 footprint weight matrix $W \in \mathbb{R}^{G \times 14}$ (both positive and negative target weights). Gene-set / topic methods (`SeedTopic`, `ssGSEA`, `score_genes`, `AUCell`, `UCell`, `NicheCompass`, `Spectra`) receive the top-50 positive-weight target genes per pathway.
- **SeedTopic configuration (currently evaluated):** Canonical hyperparameters (`use_nb_obs=True`, `idf_lev_seed_spec`, `n_epochs=800`, `batch_size=8192`, `lr=0.01`, `base_alpha=199`, `floor=0.8`, `temperature=0.8`), trained with **$K + 1 = 15$ topics** (`log1p` z-scored prior + 1 unseeded `Background` topic), reporting both `seedtopic_simplex` ($\theta_{:, 1:14}$) and `seedtopic_alr` ($\log\theta_{:, 1:14} - \log\theta_{\text{bg}}$) from a single training pass.

### 1.2 Baselines (9 Methods, Identical Raw-Count Inputs)
1. `seedtopic_simplex` / `seedtopic_alr` — Canonical SeedTopic (`K + 1` topics, single train)
2. `progeny_ulm` — Univariate Linear Model (`decoupleR` / PROGENy standard, signed $W$)
3. `progeny_mlm` — Multivariate Linear Model (`decoupleR` / PROGENy multivariate, signed $W$)
4. `ssgsea` — Single-sample Gene Set Enrichment Analysis
5. `score_genes` — Control-matched gene-set scoring (`scanpy.tl.score_genes`)
6. `aucell` — Rank-based area-under-recovery-curve scoring
7. `ucell` — Mann-Whitney $U$ rank signature scoring
8. `nichecompass` — Spatial GNN-VAE with prior mask
9. `spectra` — Knowledge-guided factor analysis

### 1.3 Evaluation Levels (Explicitly Separated)
- **Spot level:** Simulation (`F1`, `AUPRC`, `Pearson`, `Spearman` across 18,000 spots); real Perturb-map (`mean_ko_auroc`, `mean_tn_auroc`); real HCC anti-PD-1 (`spot_auroc`); real Human GBM (`Core_vs_Inf` within matched patients).
- **Patient / slide level (zero spot pseudoreplication):** Simulation Case vs. Control test (6 paired patients: `diff_power`, `diff_fdp`); real HCC anti-PD-1 (`slide_auroc`, 4 R vs. 3 NR); real Human GBM (`IDH_slide`, 13 IDH-WT vs. 6 IDH-mutant).
- **Gene level (incomplete-target recovery):** 50% withheld positive target genes ranked among all non-seed genes (`beta_auprc`, `beta_ndcg@50`, `beta_recall@20`).

---

## 2. Results

### 2.1 Signed 14-Pathway Spatial Simulation (`experiments/pathways/results_sim_pathways/PATHWAY_SIM.md`)
*Status: Job `6072002` in progress — 3/3 seeds complete for Standard & Low-depth; 2/3 seeds complete for Incomplete targets & Differential. Final 3-seed tables will be updated upon completion.*

### 2.2 Real-Data PROGENy 14-Pathway Cohorts (`experiments/pathways/results_real_pathways/`)
*Status: Job `6072003` running — `Perturb-map` (`full` & `drop50`), `HCC anti-PD-1` (`full` & `drop50`), and `Human GBM` (`full` & `drop50`) will be populated upon completion.*
