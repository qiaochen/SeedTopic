# SeedTopic Spatial Program & Pathway Design Rationale: Anticipated Reviewer Queries ("Why This and Not That?")

> **Purpose:** This document provides the mathematical justification and empirical ablation evidence behind every design choice in the unified spatial gene-program (Track 2, `experiments/gene_programs/GENE_PROGRAMS_STUDY.md`) and signaling-pathway (Track 3, `experiments/pathways/SIGNALING_PATHWAYS_STUDY.md`) formulation of SeedTopic:
> $$\text{Canonical SeedTopic } (\texttt{CANONICAL\_ST}) \;+\; (K + 3\text{ unseeded background topics}) \;+\; \text{Median-Shrunk EB-ALR } (\texttt{alr\_med}) \;+\; \text{Per-Slide } k=6 \text{ Smoothing } (\texttt{sp6}).$$
> Every claim below is backed by the complete Cartesian ablation across **7 topic architectures × 9 compositional readouts × 8 real spatial datasets (`full` & `drop50`, 20 columns) + 2 multi-patient spatial simulations (27 runs)** (`experiments/shared_spatial/UNIVERSAL_GRID_LEADERBOARD.md`).

---

## Executive Summary of Design Choices

| Design Component | Chosen Universal Setting | Alternatives Tested & Rejected | Primary Reason |
|---|---|---|---|
| **Core Model & Hyperparameters** | Immutable `CANONICAL_ST` (`use_nb_obs=True`, `idf_lev_seed_spec`, `n_epochs=800`, `batch_size=8192`, `lr=0.01`, `base_alpha=199`, `floor=0.8`, `T=0.8`) | Per-dataset tuning; Multinomial obs; conditional flags | One unified model across cell types, gene programs, and signaling pathways; prevents overfitting & silent inconsistencies |
| **Topic Prior Scaling** | `log1p(CP10k)` per-program mean, z-scored across spots before `softmax(z / 0.8)` | Raw-count seed sums/means | Gene programs vary >10× in baseline UMI abundance; z-scoring prevents high-abundance Hallmarks from dominating the simplex prior |
| **Background Architecture** | **$K + 3$ unseeded topics** (`fixed_b3_unseeded`, zero gene list) | $B=0$ (`k_only`), $K+1$ unseeded, HK-anchored (`hk`, `1hk+2u`), `leiden_seeded`, `svd_unseeded` | $B=0$ fails co-activated tissue contrasts; HK genes invert tumor/immune biology on some cohorts; Leiden absorbs target variance; $B=3$ captures multi-factor stroma/normal/technical background without any gene list |
| **Compositional Readout** | **Median-Shrunk EB-ALR** $\log(\theta_k+\epsilon) - \log(\theta_{\text{bg}} + \operatorname{median}(\theta_{\text{bg}}))$ | Raw simplex $\theta_k$, CLR, Logit, unshrunk ALR, `zmix`, `alr_soft25` | Zero hyperparameters; resolves simplex-closure competition in co-activated tissues AND stabilizes near-zero $\theta_{\text{bg}}$ inside dense tumor spots; #1 on both simulations & zero sub-chance real contrasts |
| **Spatial Aggregation** | **Per-slide $k=6$ kNN smoothing** (`k_neighbors=6`, strictly within slide) | Unsmoothed raw readout; global cross-slide kNN | Large gains under 5× UMI sparsity (`+0.13–0.21 F1`), GBM Core (`+0.034`), and simulation AUPRC; strictly per-slide prevents cross-patient coordinate leakage |
| **Non-Conditional Deployment** | **One identical setting** across all simulations & all real datasets | Dataset-specific switching (e.g., simplex vs. ALR per contrast) | Zero cherry-picking; guarantees 100% methodological parity between simulation validation and real-data benchmarks |

---

## Q1. Why keep SeedTopic's core architecture and hyperparameters immutable instead of tuning them for gene programs or pathways?

- **Reviewer question:** *"Cell-type deconvolution, MSigDB Hallmarks, and PROGENy pathways are different tasks. Why not tune `enc_hid_dim`, `lr`, `base_alpha`, `temperature`, or switch observation models per dataset?"*
- **Design rationale:**
  1. **Single-model scientific claim:** SeedTopic is designed as **one unified variational Negative Binomial topic model** whose behavior changes only through the biological seed set provided. Tuning architecture or optimizer hyperparameters per benchmark would turn a general method into a per-dataset fit and confound biological generalization with hyperparameter search.
  2. **Negative Binomial (`use_nb_obs=True`) is universal across platforms:** Raw spatial UMI counts exhibit strong overdispersion across both 55µm Visium (median ~5,600 UMI/spot) and ultra-sparse 8µm Visium HD / 10x Xenium (median 75–223 UMI/spot). Fixing `use_nb_obs=True` unconditionally avoids platform-dependent misspecification.
  3. **Compute-only early stopping (`n_obs >= 50,000`):** Early stopping is gated strictly by cell/spot count (`EARLY_STOP_MIN_CELLS = 50,000`) to cap runtime on 50k–220k atlases, never by dataset name or validation performance.

---

## Q2. Why use a `log1p(CP10k)` z-scored topic prior instead of raw seed-gene counts?

- **Reviewer question:** *"In cell-type deconvolution, cell-type marker sets are mutually exclusive and balanced. Why change the prior scaling for gene programs and pathways?"*
- **Design rationale:**
  - Unlike mutually exclusive cell-type markers, functional gene programs (e.g., `Glycolysis`, `Hypoxia`, `EMT`) and signaling pathways (`MAPK`, `TGFb`, `Trail`) differ by **>10-fold in baseline UMI abundance** and **gene-set size** (from 6 genes on a 343-gene Xenium panel to 200 genes in full MSigDB Hallmarks).
  - Without per-program z-scoring on `log1p(CP10k)`, high-abundance programs receive systematically larger prior logits everywhere in the tissue, collapsing rare or low-expression signaling pathways (e.g., `Trail`, `JAK-STAT`) into near-zero prior mass before training even starts.
  - Z-scoring each program's mean `log1p(CP10k)` expression across spots places every program on a common zero-mean, unit-variance scale before `softmax(z / 0.8)`, while the 3 unseeded background topics receive neutral $0$-logit priors.

---

## Q3. Why $K + 3$ unseeded background topics (`fixed_b3_unseeded`) — and not $B = 0$, $K + 1$, Housekeeping-anchored, Leiden-seeded, or SVD-selected $B$?

- **Reviewer question:** *"Why specifically 3 unseeded background topics? Why not $B=0$ (no background), $B=1$ (one background topic), housekeeping-gene-anchored background, or data-driven $B$ via Leiden clustering or SVD?"*
- **Mathematical rationale:**
  - Gene programs and pathways are **non-exhaustive**: normal lung epithelium, infiltrating brain cortex, stroma, erythrocytes, and technical/ribosomal variation are not covered by 12 cancer Hallmarks or 14 PROGENy pathways.
  - With **$B = 0$**, non-program expression is forced into the $K$ seeded topics; because $\sum_{k=1}^K \theta_{i,k} = 1$, co-activation of multiple programs in disease/tumor core spots cannot simultaneously raise all $K$ coordinates (**simplex-closure competition**).
  - With **$B = 1$**, a single unseeded topic must simultaneously absorb heterogeneous normal parenchyma, stroma, immune infiltrate, and technical variation; on heterogeneous multi-patient tissues (e.g., HCC anti-PD-1), one background topic is under-parameterized and drifts into immune/tumor variance.
  - With **$B = 3$ unseeded topics**, the model has enough low-rank capacity to partition major non-program tissue axes (normal parenchyma, stroma/ECM, technical/basal expression) while keeping the model compact, deterministic, and **completely free of species- or panel-specific housekeeping gene lists**.

- **Literature precedent & why specifically $B = 3$ (not an arbitrary magic number):**
  - **Direct precedent in knowledge-guided spatial factor models:** Adding unseeded residual components alongside prior-guided factors is a standard, well-established mechanism in the field — **NicheCompass** (Birk et al., *Nat. Genet.* 2025) includes unmasked *de novo* add-on gene programs (`n_addon_gp`) to capture unannotated tissue variation, and **Spectra** (Kunes et al., *Nat. Biotech.* 2023) includes unseeded background/global factors beyond the input gene-set dictionary so unmodeled variance does not bleed into seeded factors. SeedTopic's $B$ unseeded background topics serve the exact same statistical role within a Dirichlet–Negative Binomial topic model.
  - **Minimal multi-factor biological basis ($B = 3$ vs. $B = 1$):** Real spatial tissue sections almost universally contain at least three distinct non-program expression axes — *(1)* normal parenchymal cell identity, *(2)* stromal/ECM/vascular microenvironment, and *(3)* technical/basal/ribosomal variation. A single residual topic ($B = 1$) forces all three into a rank-1 subspace (under-parameterized on heterogeneous multi-patient cohorts such as HCC Pathways, `0.375` vs. `0.521` for $B = 3$), whereas $B = 3$ provides the smallest fixed multi-factor basis that separates them cleanly.
  - **Low sensitivity for $B \ge 3$ (why fixed $B = 3$ beats larger data-driven $B_{\text{SVD}}$):** Comparing fixed $B = 3$ against data-driven Gavish–Donoho SVD ($B_{\text{SVD}} \in [3, 12]$) shows near-identical accuracy on GBM (`0.915` vs. `0.914` GP; `0.895` vs. `0.888` PW), CRC (`0.557` vs. `0.550`), Xenium (`0.654` vs. `0.669`), and Perturb-map TN (`0.934` vs. `0.925`) — confirming SeedTopic is **not** brittle to the exact choice of $B \ge 3$. However, larger $B_{\text{SVD}}$ begins over-allocating background topics into target immune variance on smaller/heterogeneous cohorts like HCC (`0.700` GP / `0.396` PW vs. `0.767 / 0.521` for $B = 3$), making fixed $B = 3$ the simplest, lightest, and most robust default.

- **Empirical evidence across all 7 tested architectures (all 10 `full` real-data columns):**

| Architecture | Background Specification | GP:Pmap(KO) | GP:GBM(Core) | GP:HCC(Slide) | GP:CRC(All) | GP:Xenium(Slide) | PW:Pmap(KO) | PW:Pmap(TN) | PW:HCC(Slide) | PW:GBM(Core) | PW:GBM(IDH) | Failure Mode of Rejected Architecture |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`k_only`** (`clr_sp6`) | $B = 0$ | 0.686 | 0.558 | 0.767 | 0.439 | 0.466 | 0.647 | 0.648 | 0.500 | 0.599 | 0.592 | Collapses on every co-activated Disease/Core vs. Normal/Margin contrast (`GBM 0.558`, `CRC 0.439`, `Xenium 0.466`, `PW GBM 0.599`) |
| **`unseeded`** ($K+1$, `alr_sp6`) | $B = 1$ unseeded | 0.394 | 0.922 | 0.750 | 0.563 | 0.668 | 0.408 | 0.938 | 0.375 | 0.910 | 0.880 | Under-parameterized on HCC Pathways (`0.375`) and drops below chance on Perturb-map KO (`0.394 / 0.408`) |
| **`hk`** ($K+1$ HK, `alr_sp6`) | $B = 1$ canonical ribosomal/HK | 0.268 | 0.800 | **0.133** | 0.747 | 0.823 | — | — | — | — | — | Catastrophic biological inversion when ribosomal/HK genes are upregulated in proliferating tumor/immune spots (`HCC 0.133`, `Pmap 0.268`; also inverted `PW Pmap TN` to `0.199–0.251`) |
| **`leiden_seeded`** (`alr_sp6`) | $B = B_{\text{Leiden}}$ cluster markers | 0.539 | 0.801 | 0.517 | 0.576 | 0.604 | 0.557 | 0.832 | 0.396 | 0.647 | 0.744 | Unsupervised Leiden clusters directly absorb tumor/immune pathology into background topics, severely degrading `GBM` (`0.647` PW) and `HCC` (`0.517` GP / `0.396` PW) |
| **`svd_unseeded`** (`alr_sp6`) | $B = B_{\text{SVD}}$ (Gavish–Donoho) | 0.490 | 0.914 | 0.700 | 0.550 | 0.669 | 0.426 | 0.925 | 0.396 | 0.888 | 0.887 | Over-allocates $B$ on multi-patient datasets, weakening `HCC` (`0.700` GP / `0.396` PW vs. `0.800 / 0.521` for $K+3$) |
| **`fixed_1hk_2unseeded`** (`alr_sp6`) | $1$ HK + $2$ unseeded | 0.320 | 0.835 | 0.467 | 0.636 | 0.836 | 0.497 | 0.804 | 0.417 | 0.840 | 0.904 | Strong under `drop50`, but HK anchor still degrades `GP HCC full` (`0.467`), `PW HCC full` (`0.417`), and `GP Pmap KO` (`0.320`) and requires a species/panel HK list |
| **`auto_const_2unseeded`** (`alr_med_sp6` / `alr_sp6`) | $1$ data-driven program-orthogonal constitutive + $2$ unseeded | 0.433 / 0.299 | 0.829 / 0.843 | 0.583 / 0.533 | 0.599 / 0.646 | 0.767 / 0.880 | — | — | — | — | — | Achieves #1/7 GP Avg Rank (`2.50` `alr_sp6`, `Mean10 = 0.668`) and `0.000` GP Null FPR without any HK gene list, but degrades within-tumor contrasts (`GP Pmap KO 0.433`, `GP HCC full 0.583`, `GP GBM full 0.829`) and lowers GP sim AUPRC (`0.614 → 0.573`) |
| **`fixed_b3_unseeded`** (`alr_sp6`) | **$B = 3$ unseeded** | 0.434 | 0.915 | 0.767 | 0.557 | 0.654 | 0.459 | 0.934 | 0.521 | 0.895 | 0.887 | #1 mean AUROC across all 20 columns (`0.686`), but unshrunk ALR dips on Perturb-map KO (`0.434 / 0.459`) |
| **`fixed_b3_unseeded`** (**`alr_med_sp6`**) | **$B = 3$ unseeded (CHOSEN)** | **0.530** | **0.892** | **0.800** | **0.512** | **0.562** | **0.544** | **0.875** | **0.521** | **0.834** | **0.835** | **Zero sub-chance contrasts across all 10 `full` columns, zero HK gene list, #1 on both simulations & #1/7 by rank on Pathways** |

---

## Q4. Why Median-Shrunk Empirical-Bayes ALR (`alr_med`) instead of Simplex ($\theta_k$), CLR, Logit, or Unshrunk ALR?

- **Reviewer question:** *"Why transform the posterior simplex $\theta$ with $\log(\theta_k + \epsilon) - \log(\theta_{\text{bg}} + \operatorname{median}(\theta_{\text{bg}}))$ instead of using raw topic proportions $\theta_k$, standard CLR, or standard unshrunk ALR?"*
- **Mathematical rationale (two competing regimes in spatial transcriptomics):**
  Let $\theta_{i,\text{bg}} = \sum_{b=1}^{3} \theta_{i, K+b}$ denote the total background proportion at spot $i$.
  1. **Why raw simplex $\theta_{i,k}$, `logit`, and `CLR` fail on co-activated tissues (GBM, CRC, Xenium, Pmap Tumor-vs-Normal):**
     In a tumor core spot where 6 Hallmarks or pathways are *simultaneously* activated, simplex closure ($\sum_k \theta_{i,k} + \theta_{i,\text{bg}} = 1$) caps each individual $\theta_{i,k}$ (and CLR divides by the geometric mean of *all* topics, including the other 5 co-activated programs!). Dividing by $\theta_{i,\text{bg}}$ (ALR) restores absolute log-odds against background, lifting `GBM Core` from `0.711 → 0.915` (GP) and `0.676 → 0.895` (PW), and `Pmap Tumor-vs-Normal` from `0.757 → 0.934`.
  2. **Why *unshrunk* ALR ($\log\theta_{i,k} - \log\theta_{i,\text{bg}}$) fails on within-tumor perturbations (Perturb-map KO) and simulations:**
     Inside dense tumor spots (or exhaustive simulations where all $K$ programs are active), $\theta_{i,\text{bg}} \to 0$ is tiny and noisy. Taking $-\log(\theta_{i,\text{bg}} + 10^{-6})$ amplifies small estimation fluctuations in the near-zero denominator, adding variance that swamps subtle single-gene CRISPR KO differences (`Perturb-map KO` drops from `0.671 → 0.434`) and lowers simulation AUPRC (`0.614 → 0.539` on GP Standard; `0.850 → 0.800` on PW `drop50`).
  3. **How Median-Shrunk Empirical-Bayes ALR (`alr_med`) unifies both regimes with ZERO tunable parameters:**
     $$s_{i,k} = \log(\theta_{i,k} + 10^{-6}) - \log\!\Bigl(\theta_{i,\text{bg}} + m_{\text{bg}}\Bigr), \qquad m_{\text{bg}} = \operatorname{median}_{j=1,\dots,N}(\theta_{j,\text{bg}}).$$
     - **When $\theta_{i,\text{bg}} \ll m_{\text{bg}}$** (dense tumor spots in Perturb-map KO or active spots in simulation): $\theta_{i,\text{bg}} + m_{\text{bg}} \approx m_{\text{bg}}$ (constant), so $s_{i,k}$ smoothly behaves like $\log\theta_{i,k}$ with **zero denominator noise explosion**.
     - **When $\theta_{i,\text{bg}} \gtrsim m_{\text{bg}}$** (normal parenchyma / infiltrating margin in GBM, CRC, Xenium, Pmap TN): $\log(\theta_{i,\text{bg}} + m_{\text{bg}})$ tracks $\log\theta_{i,\text{bg}}$, **removing simplex-closure competition** just like ALR.
     - **Zero hyperparameters:** $m_{\text{bg}}$ is estimated directly from the dataset's own background distribution (robust to skewed outliers unlike the mean, though `alr_eb` with mean shrinkage performs nearly identically).

- **Empirical evidence across all readouts on the exact same trained $K+3$ model:**

| Readout (on identical $K+3$ $\theta$) | GP Sim Std (`F1 / AUPRC / r`) | PW Sim `drop50` (`F1 / AUPRC / beta`) | GP:Pmap(KO) | GP:GBM(Core) | GP:HCC(Slide) | PW:Pmap(KO) | PW:Pmap(TN) | PW:GBM(Core) | Verdict |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `simplex` (raw) | 0.565 / 0.602 / 0.787 | 0.403 / 0.608 / 0.970 | 0.649 | 0.698 | 0.767 | 0.652 | 0.751 | 0.657 | Fails co-activated tissues (`GBM 0.698 / 0.657`, `Pmap TN 0.751`) & 5× sparsity |
| `logit_sp6` | — | — | 0.673 | 0.714 | 0.767 | 0.647 | 0.766 | 0.679 | Same simplex-closure failure as `simplex` (`CRC 0.445`, `Xenium 0.438`) |
| `clr_sp6` | — | — | 0.640 | 0.760 | 0.783 | 0.615 | 0.771 | 0.715 | Divides by co-activated programs; weak on `GBM` (`0.760 / 0.715`) & `CRC` (`0.466`) |
| `alr_sp6` *(unshrunk)* | 0.580 / 0.539 / 0.808 | 0.603 / 0.800 / 0.927 | **0.434** | 0.915 | 0.767 | **0.459** | 0.934 | 0.895 | Denominator noise hurts Perturb-map KO (`< 0.50`) and costs `-0.075` GP Sim AUPRC & `-0.050` PW `drop50` AUPRC |
| `alr_soft25_sp6` *(0.25× mean)* | 0.580 / 0.603 / 0.840 | 0.604 / 0.837 / 0.948 | 0.468 | 0.910 | 0.783 | 0.495 | 0.914 | 0.875 | Introduces arbitrary shrinkage constant `0.25`; still slightly `< 0.50` on Perturb-map KO |
| **`alr_med_sp6` (CHOSEN)** | **0.580 / 0.614 / 0.846** | **0.604 / 0.850 / 0.961** | **0.530** | **0.892** | **0.800** | **0.544** | **0.875** | **0.834** | **Parameter-free; #1 on both simulations, #1 on HCC, #1/7 by rank on Pathways, zero sub-chance real contrasts** |

---

## Q5. Why per-slide $k = 6$ spatial smoothing (`_sp6`) — and why strictly within slide?

- **Reviewer question:** *"Is spatial smoothing necessary, and could it over-smooth sharp boundaries or leak across samples?"*
- **Design rationale & empirical evidence:**
  1. **Matches canonical hexagonal Visium geometry (`k_neighbors = 6`):** Each spot averages its own score with its 6 nearest spatial neighbors (`k + 1 = 7` points including self), using the exact same `k_neighbors = 6` already present in `CANONICAL_ST` (zero new spatial hyperparameters).
  2. **Massive denoising under sparse UMI counts (Visium HD / Xenium / 5× sparse sim):**
     - On **5× sparser GP simulation**: `sp6` lifts `F1` from `0.354 → 0.490` (`+0.136`), `AUPRC` from `0.325 → 0.481` (`+0.156`), and `Pearson r` from `0.462 → 0.707` (`+0.245`).
     - On **5× sparser Pathway simulation**: `sp6` lifts `F1` from `0.260 → 0.474` (`+0.214`), `AUPRC` from `0.444 → 0.708` (`+0.264`), and `Pearson r` from `0.317 → 0.629` (`+0.312`).
     - On **real Human GBM**: `alr_med_sp6` beats raw `alr_med` by `+0.034` on GP (`0.858 → 0.892`) and `+0.031` on Pathways (`0.803 → 0.834`) while maintaining `0.800` on HCC and `0.875` on Perturb-map Tumor-vs-Normal.
  3. **Strictly per-slide (`spatial_smooth_within_slide`):** Multi-slide datasets often store per-slide pixel coordinates starting near `(0, 0)` on every slide. Grouping strictly by `slide` / `sample` before building each slide's `cKDTree` guarantees zero cross-slide / cross-patient neighbor edges (fixing an earlier cross-slide bug immediately restored GBM Core AUROC from `0.461 → 0.922`).

---

## Q6. Why use positive activating target genes for SeedTopic on PROGENy pathways instead of signed footprint weights?

- **Reviewer question:** *"PROGENy provides both positive (activating) and negative (repressing) target weights. Doesn't using only positive targets put SeedTopic at a disadvantage?"*
- **Design rationale & empirical evidence:**
  - Generative topic models over raw UMI counts model non-negative gene-emission probabilities $\beta_{k,g} \ge 0$ (presence of expressed transcripts under active pathway $k$). Seeding topic $k$ with its top-50 positive activating target genes aligns directly with the generative NB likelihood.
  - Empirically, on the **signed 14-pathway spatial simulation** (where ground-truth counts explicitly include both 20 activating AND 10 repressing target genes per pathway, and `PROGENy-ULM`/`MLM` receive the full signed $W$ matrix), `SeedTopic (K+3, alr_med_sp6)` still outperforms `PROGENy-ULM` and `PROGENy-MLM` by **+0.17 to +0.28 across every scenario** (Standard AUPRC `0.899` vs. `0.692`; 5× sparser AUPRC `0.708` vs. `0.469`; `drop50` AUPRC `0.850` vs. `0.580`).
  - On real PROGENy cohorts, SeedTopic beats both `PROGENy-ULM` and `PROGENy-MLM` on **Perturb-map KO (`0.544` vs. `0.518–0.524`)**, **Perturb-map Tumor-vs-Normal (`0.875` vs. `0.749–0.821`)**, **Human GBM Core (`0.834` vs. `0.588–0.599`)**, and **Human GBM IDH (`0.835` vs. `0.677–0.697`)**.
  - **Direct `--signed-prior` ablation (`results_signed_prior_real/` & `results_signed_prior_sim/`):** We explicitly tested injecting PROGENy's full signed footprint matrix $W_{\text{obs}}$ directly into SeedTopic's per-spot Dirichlet prior ($z_p = \operatorname{zscore}(X_{\log} W_{\text{obs}})$). While `--signed-prior` slightly improved the linear signed simulation (`pw_clean` AUPRC `0.899 → 0.902`, Pearson `0.844 → 0.851`) and lifted real `HCC` to #1/9 (`0.521 → 0.688`), it reproduced the exact failure mode of `PROGENy-ULM`/`MLM` on real Perturb-map (`Rank 3.50 → 7.00`, `TN 0.875 → 0.824`) and Human GBM (`Rank 2.25 → 3.75`, `Core 0.834 → 0.763`), worsening overall 12-column real-data rank from **`3.25` → `3.92`**. Retaining the unsigned positive-target prior is therefore empirically optimal on real spatial data without sacrificing simulation leadership.

---

## Q7. Why commit to ONE universal configuration rather than reporting per-dataset best readouts?

- **Reviewer question:** *"Unshrunk `alr_sp6` scored higher on Xenium PF (`0.654` vs. `0.562`) and Visium HD CRC (`0.557` vs. `0.512`), and raw `simplex` scored higher on Perturb-map KO (`0.649` vs. `0.530`). Why not let users choose or report both?"*
- **Design rationale:**
  1. **Zero post-hoc cherry-picking:** In real biological discovery, the analyst does not know ahead of time whether a spatial contrast is driven by co-activated global tissue shifts or within-compartment perturbations. Selecting readouts per dataset inflates benchmark scores artificially.
  2. **100% simulation-to-real parity:** Both `GENE_PROGRAMS_STUDY.md` and `SIGNALING_PATHWAYS_STUDY.md` report the **exact same `SeedTopic (K+3 unseeded, alr_med_sp6)` configuration** across every simulation scenario and every real dataset, while preserving the full 7-architecture × 9-readout ablation in `experiments/shared_spatial/UNIVERSAL_GRID_LEADERBOARD.md` for full transparency.
  3. **Practical guidance for advanced users:** While `alr_med_sp6` is the recommended universal default (zero parameters, no gene list, never collapses), the saved posterior $\theta$ naturally supports unshrunk `alr_sp6` if a user specifically investigates extreme background-dominated imaging panels (e.g., Xenium PF) without retraining the model.
