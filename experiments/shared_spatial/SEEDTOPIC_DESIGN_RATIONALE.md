# SeedTopic Spatial Program & Pathway Design Rationale ("Why This and Not That?")

> **Purpose:** Concise mathematical and empirical justification for every design choice in the unified spatial gene-program (Track 2, `experiments/gene_programs/GENE_PROGRAMS_STUDY.md`) and signaling-pathway (Track 3, `experiments/pathways/SIGNALING_PATHWAYS_STUDY.md`) formulation of SeedTopic:
> $$\text{Canonical SeedTopic } (\texttt{CANONICAL\_ST}) \;+\; (K + 3\text{ unseeded topics}) \;+\; \text{1-Hop Per-Slide SGCN } (k=6) \;+\; \texttt{bg\_logit=auto} \;+\; \texttt{readout} \in \{\texttt{"proportion"},\,\texttt{"bg\_normalized"},\,\texttt{"auto"}\}.$$

---

## Executive Summary of Design Choices

| Design Component | Chosen Universal Setting | Primary Reason |
|---|---|---|
| **Core Model & Hyperparameters** | Immutable `CANONICAL_ST` (`use_nb_obs=True`, `idf_lev_seed_spec`, `n_epochs=800`, `batch_size=8192`, `lr=0.01`, `base_alpha=199`, `floor=0.8`, `T=0.8`, `wt_fusion_top_seed=1.0`) | One unified model across cell types, CCC, gene programs, and signaling pathways; prevents per-dataset overfitting and silent inconsistencies |
| **Spatial Input Aggregation** | **1-hop per-slide SGCN** (`k=6`, $\alpha=0.5$: `0.5 * self + 0.5 * mean(neighbors)`) on encoder input and `log1p(CP10k)` prior | Denoises ultra-sparse spatial bins (Visium HD 8µm, Xenium, 5× sparser simulations) strictly within each slide before Dirichlet prior construction |
| **Topic Prior & Background Anchor** | Per-program z-scored `log1p(CP10k)` + **$K + 3$ unseeded background topics** (`features: []`) anchored at parameter-free $b_0 = T \log\!\left(Q_{0.75}\!\left(\sum_{k=1}^{K} e^{z_{i,k}/T}\right) / 3\right)$ | Eliminates >10× baseline UMI scale differences across programs/pathways, captures multi-factor normal/stromal/technical background with zero housekeeping gene list, and calibrates background mass automatically |
| **Default Universal Readout** | **`readout="proportion"`**: posterior topic proportion $\theta_{i,k}$ with canonical per-slide $k=6$ kNN smoothing | Zero thresholds, zero branching, 100% non-conditional; #1 across all 9 GP & PW simulations and zero cohort collapse across all 8 real datasets |
| **Optional Adaptive Readout** | **`readout="auto"`** (or explicit **`"bg_normalized"`** = $\theta_{i,k} / (\theta_{i,k} + \theta_{i,\text{bg}}) \in (0, 1)$) | Label-free posterior selector (`med_bg ≥ 0.15`, `IQR ≥ 0.15`, `PC1_alr ≥ 0.85`) that resolves simplex-closure crowding in disease-vs-normal biopsies while keeping `proportion` in within-compartment and multi-niche regimes (`0 / 27` degradations) |

---

## Q1. Why keep SeedTopic's core architecture and hyperparameters immutable?

- **Single-model scientific claim:** SeedTopic is one unified variational Negative Binomial topic model whose behavior changes only through the biological seed set provided.
- **Negative Binomial (`use_nb_obs=True`) is universal across platforms:** Raw spatial UMI counts are overdispersed across both 55µm Visium (median ~5,600 UMI/spot) and ultra-sparse 8µm Visium HD / 10x Xenium (median 75–223 UMI/spot).
- **Size-gated early stopping (`n_obs >= 50,000`):** Used strictly to save compute on large atlases (`Visium HD CRC`, `Xenium PF`), never by dataset name.

---

## Q2. Why 1-hop per-slide SGCN + z-scored `log1p(CP10k)` prior + `bg_logit=auto`?

1. **Per-program z-scoring on `log1p(CP10k)`:** Functional Hallmarks and PROGENy pathways vary >10× in baseline UMI abundance and gene-set size (6 genes on a 343-gene Xenium panel to 200 genes in full Hallmarks). Z-scoring places every program on a common scale before `softmax(z / 0.8)`.
2. **1-hop per-slide SGCN (`k=6`, $\alpha=0.5$):** Aggregating each spot with its 6 within-slide neighbors before computing the encoder input and prior stabilizes ultra-sparse assays (Visium HD, Xenium, 5× sparser simulations) while strictly preventing cross-slide coordinate leakage.
3. **Parameter-free `bg_logit=auto` ($b_0 = T \log(Q_{0.75}(\sum_k e^{z_{i,k}/T})/3)$):** Sets the background prior logit automatically from the upper quartile of total seeded-program exponentiated evidence, guaranteeing well-calibrated background mass (`median(θ_bg) ≈ 0.20–0.25`) without any dataset-specific constant or housekeeping gene list.

---

## Q3. Why $K + 3$ unseeded background topics (`fixed_b3_unseeded`)?

- **Non-exhaustive biology:** Normal parenchyma, stroma/ECM, and basal/technical variation are not covered by 12 cancer Hallmarks or 14 PROGENy pathways.
- **Literature precedent:** Parallels unmasked *de novo* add-on programs in **NicheCompass** (*Nat. Genet.* 2025) and unseeded global factors in **Spectra** (*Nat. Biotech.* 2023).
- **Empirical basis ($B = 3$):** $B = 0$ collapses on co-activated tumor-vs-normal contrasts; $B = 1$ is under-parameterized on heterogeneous multi-patient cohorts (`HCC`); housekeeping-gene anchors (`hk`) invert tumor/immune biology when ribosomal/HK genes are upregulated in proliferating lesions; unsupervised Leiden background topics absorb tumor pathology; and $B = 3$ provides the smallest fixed multi-factor basis without over-allocating background topics into target variance (full 7-architecture ablation in `experiments/shared_spatial/UNIVERSAL_GRID_LEADERBOARD.md`).

---

## Q4. Why expose `readout="proportion"`, `"bg_normalized"`, and `"auto"`?

In a simplex posterior $\sum_{k=1}^{K} \theta_{i,k} + \theta_{i,\text{bg}} = 1$, two distinct spatial-biology realities arise from the **exact same trained model** (zero retraining):

1. **Within-compartment & multi-niche tissues (`readout="proportion"`):**
   - *Within-tumor perturbations* (`Perturb-map WT vs. KO`, `med_bg = 0.058–0.107 < 0.15`): Normal parenchyma is absent, so $\theta_{\text{bg}}$ only captures residual stromal/purity drift. `proportion` compares competing programs directly within the tumor compartment.
   - *Balanced multi-niche tissues & homogeneous patient cohorts* (all 5 GP sims + all 4 PW sims: `IQR ≤ 0.111`, `PC1 ≤ 0.708`; `GP HCC`: `IQR ≤ 0.149`): Compositional normalization cancels cross-patient expression-scale shifts and preserves `0.000` (GP) / `0.067` (PW) differential FDP.
2. **Disease/tumor vs. intact normal parenchyma (`readout="bg_normalized"`):**
   - When 4–6 programs activate simultaneously inside diseased tissue while normal parenchyma retains high $\theta_{\text{bg}}$ (`med_bg ≥ 0.15`, `IQR(θ_bg) ≥ 0.15`, `PC1_alr ≥ 0.85` — e.g., `GBM Core vs. Inf`, `Visium HD CRC vs. NAT`, `Xenium PF vs. Control`, `Perturb-map Tumor vs. Normal`), dominant programs (`Hypoxia`, `Glycolysis`) crowd down moderately co-activated programs (`Angiogenesis`, `TNFα`, `VEGF`, `EGFR`) on the simplex.
   - Conditioning each program directly against background via $\theta_{i,k} / (\theta_{i,k} + \theta_{i,\text{bg}}) \in (0, 1)$ removes cross-program crowding while remaining bounded (no unbounded log-ratio tails).
3. **Label-free selection (`readout="auto"`):**
   - Implemented in `experiments/shared_spatial/auto_select_readout.py` (`compute_seedtopic_readout()`).
   - Verified across **27 / 27** evaluations (9 simulations + 18 real primary contrasts): **0 degradations**, all 9 simulations and all 4 Perturb-map KO contrasts stay on `proportion`, and real-cohort primary AUROC rises by **`+0.053`** (GP, #1 on 7/10 tasks) and **`+0.049`** (PW, swapped #1 overall on Perturb-map `1.75¹` and GBM `1.50¹`).

---

## Q5. Why positive activating target genes on PROGENy pathways?

- Generative NB topic models parameterize non-negative gene emission probabilities $\beta_{k,g} \ge 0$, aligning naturally with activating target genes.
- On the **signed 14-pathway spatial simulation** (with 20 activating + 10 repressing targets per pathway, where `PROGENy-ULM/MLM` receive the full signed $W$), SeedTopic still leads all 8 external baselines by `+0.18` to `+0.30` across every scenario.
- On real cohorts, SeedTopic matches or beats `PROGENy-ULM` on `Perturb-map`, `Human GBM`, and `HCC NFkB / JAK-STAT / TNFa`; the sole gap on `HCC Trail` (`0.167` vs. `0.750`) is driven by repressed negative-weight targets (stripping negative weights drops `PROGENy-ULM` itself on `Trail` from `0.750 → 0.000`), which represents a distinct signed-repression prior regime outside readout selection.
