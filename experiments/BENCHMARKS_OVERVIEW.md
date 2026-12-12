# SeedTopic Benchmark Architecture Overview

To keep every scientific question, dataset, baseline set, and evaluation level strictly separated and unambiguous, SeedTopic benchmarks are organized into **three independent tracks** plus one **benchmark-agnostic shared loader/metric layer**:

| Track | Directory | Biological Task | Unit of Analysis | Gene Sets / Priors | Dedicated Baselines | Primary Report |
|---|---|---|---|---|---|---|
| **1. Cell-Cell Communication (CCC)** | `experiments/cellpair/` | Spatial ligand–receptor communication & differential niches | **Cell-pair / spatial edge level** (+ patient-level differential tests & niche F1) | Ligand–receptor pathway pairs ($K$ topics, `0` background topics) | COMMOT, CellPhoneDB, Model-free oracle, Harmonics | `experiments/cellpair/SIMULATION_STUDY.md` |
| **2. Spatial Gene Programs** | `experiments/gene_programs/` | Multi-program spatial state inference & missing-gene expansion | **Spot / cell level**, **Patient / slide level**, **Gene level** | MSigDB Hallmarks (12 programs) + 12-program simulation | Scanpy `score_genes`, AUCell, UCell, NMF, NicheCompass, Spectra | `experiments/gene_programs/GENE_PROGRAMS_STUDY.md` |
| **3. Signaling Pathway Activity** | `experiments/pathways/` | Causal & clinical intracellular signaling pathway activity | **Spot / cell level**, **Patient / slide level**, **Gene level** | Official PROGENy 14 signed signaling pathways + 14-pathway signed simulation | **PROGENy ULM**, **PROGENy MLM**, **ssGSEA**, `score_genes`, AUCell, UCell, NicheCompass, Spectra | `experiments/pathways/SIGNALING_PATHWAYS_STUDY.md` |
| **Shared Layer** | `experiments/shared_spatial/` | Raw Visium cohort loaders (`Perturb-map`, `HCC anti-PD-1`, `Human GBM`) & level-tagged metric helpers | — | None (dataset-only raw counts, zero gene-set coupling) | — | — |

---

## Plain-English Naming Conventions

### Evaluation Levels (never conflated in tables or text)
1. **Cell-pair / edge level** *(Track 1 CCC only)*: Every directed spatial neighbor pair $(i, j)$ is one observation.
2. **Spot / cell level** *(Tracks 2 & 3)*: Every spatial spot or single cell is one observation (`F1`, `AUPRC`, `Pearson`, `Spearman`, within-slide/spot binary `AUROC`).
3. **Patient / slide level** *(Tracks 1, 2 & 3)*: One summary value per patient or tissue slide — zero spot-level pseudoreplication (cohort `slide_auroc`, paired patient-level differential `Power` & `FDP`).
4. **Gene level** *(Tracks 2 & 3, incomplete-seed tasks)*: Every non-seed gene in the transcriptome is one candidate observation (`beta_auprc`, `beta_ndcg@50`, `beta_recall@20` measuring recovery of 50% withheld true genes).

### Simulation Scenario Plain-English Labels
- **Spatial Gene Programs (`experiments/gene_programs/`):**
  - *Standard (1× depth, full seeds)* (`gp_overlap_clean`)
  - *Low-depth (5× sparser UMI)* (`gp_sparse_02x`)
  - *Incomplete seeds (50% withheld)* (`gp_seed_drop_50`)
  - *Differential (Case vs. Control, 6 paired patients)* (`gp_diff_case_ctrl`)
  - *Global null (false-positive check)* (`gp_null`)
- **Signaling Pathway Activity (`experiments/pathways/`):**
  - *Standard (1× depth, full footprints)* (`pw_clean`)
  - *Low-depth (5× sparser UMI)* (`pw_sparse_02x`)
  - *Incomplete targets (50% withheld)* (`pw_drop50`)
  - *Differential (Case vs. Control, 6 paired patients)* (`pw_diff_case_ctrl`)
