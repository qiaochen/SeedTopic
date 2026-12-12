# SeedTopic Benchmark Architecture Overview

To keep every scientific question, dataset, baseline set, and evaluation level strictly separated and unambiguous, SeedTopic benchmarks are organized into **three independent tracks** plus one **benchmark-agnostic shared loader/metric layer**:

| Track | Directory | Biological Task | Unit of Analysis | Gene Sets / Priors | Dedicated Baselines | Primary Report |
|---|---|---|---|---|---|---|
| **1. Cell-Cell Communication (CCC)** | `experiments/cellpair/` | Spatial ligand–receptor communication & differential niches | **Cell-pair / spatial edge level** (+ patient-level differential tests & niche F1) | Ligand–receptor pathway pairs ($K$ topics, `0` background topics) | COMMOT, CellPhoneDB, Model-free oracle, Harmonics | `experiments/cellpair/SIMULATION_STUDY.md` |
| **2. Spatial Gene Programs** | `experiments/gene_programs/` | Multi-program spatial state inference & robustness to incomplete seeds | **Spot / cell level**, **Patient / slide level** | MSigDB Hallmarks (12 programs) + 12-program simulation | Scanpy `score_genes`, AUCell, UCell, NMF, NicheCompass, Spectra | `experiments/gene_programs/GENE_PROGRAMS_STUDY.md` |
| **3. Signaling Pathway Activity** | `experiments/pathways/` | Causal & clinical intracellular signaling pathway activity | **Spot / cell level**, **Patient / slide level** | Official PROGENy 14 signed signaling pathways + 14-pathway signed simulation | **PROGENy ULM**, **PROGENy MLM**, **ssGSEA**, `score_genes`, AUCell, UCell, NicheCompass, Spectra | `experiments/pathways/SIGNALING_PATHWAYS_STUDY.md` |
| **Shared Layer** | `experiments/shared_spatial/` | Raw Visium cohort loaders (`Perturb-map`, `HCC anti-PD-1`, `Human GBM`) & level-tagged metric helpers | — | None (dataset-only raw counts, zero gene-set coupling) | — | — |

---

## Evaluation Levels (Explicitly Separated in Every Report)
1. **Cell-pair / edge level** *(Track 1 CCC only)*: Every directed spatial neighbor pair $(i, j)$ is one observation.
2. **Spot / cell level** *(Tracks 2 & 3)*: Every spatial spot or single cell is one observation (`F1`, `AUPRC`, `Pearson`, `Spearman`, within-slide/spot binary `AUROC`).
3. **Patient / slide level** *(Tracks 1, 2 & 3)*: One summary value per patient or tissue slide — zero spot-level pseudoreplication (cohort `slide_auroc`, paired patient-level differential `Power` & `FDP`).

*(Scope note: At canonical `wt_fusion_top_seed=1.0`, SeedTopic's non-seed decoder weights are turned off by design, so de novo target-gene expansion is out of scope. The 50%-missing-genes `drop50` task strictly evaluates **robustness of spot-level and patient/slide-level activity inference** under incomplete prior knowledge.)*

---

## Human-Understandable Simulation Scenario Descriptions

### Track 2 — Spatial Gene Programs (`experiments/gene_programs/`)
6 paired patients × 2 slides (Control + Case) × 2,000 spots = 24,000 spots, 12 overlapping gene programs (20 genes each, 20% cross-program gene overlap) + 300 background/cell-type genes, with sublinear Hill saturation and patient/slice batch effects:
1. **Standard (normal depth, full seeds)** (`gp_overlap_clean`): Baseline recovery of 12 spatially smooth, overlapping continuous gene programs at `1×` sequencing depth when all 20 seed genes per program are provided.
2. **Low-depth (5× sparser UMI counts)** (`gp_sparse_02x`): Same tissue and programs with sequencing depth downsampled to `0.2×` (5× fewer UMIs per spot), mimicking ultra-sparse high-resolution assays (Visium HD / Xenium).
3. **Incomplete seeds (50% of genes hidden)** (`gp_seed_drop_50`): Half (10/20) of each program's true genes are randomly withheld from input seeds to test spot-level activity-inference robustness under incomplete prior knowledge.
4. **Case vs. Control differential programs (6 paired patients)** (`gp_diff_case_ctrl`): 2 programs upregulated (`2.8×`) and 2 downregulated (`0.35×`) in Case vs. Control across 6 paired patients (8 unchanged), testing patient-level detection power and false-discovery control.
5. **Global null (no true difference)** (`gp_null`): Identical Control and Case activity across all 12 programs; checks false-positive rate under the strict null.

### Track 3 — Signaling Pathway Activity (`experiments/pathways/`)
6 paired patients × 2 slides (Control + Case) × 1,500 spots = 18,000 spots, 14 signed signaling pathways (20 activating + 10 repressing target genes each, 20% cross-pathway positive-target overlap) + 200 background/housekeeping genes, with sublinear Hill saturation and patient/slice batch effects:
1. **Standard (normal depth, complete footprints)** (`pw_clean`): Baseline spot-level recovery of 14 overlapping signed signaling pathways at `1×` sequencing depth with full footprints provided.
2. **Low-depth (5× sparser UMI counts)** (`pw_sparse_02x`): Sequencing depth downsampled to `0.2×` (5× fewer UMIs per spot) to test robustness against heavy single-gene dropout.
3. **Incomplete target knowledge (50% of activating targets hidden)** (`pw_drop50`): Half of each pathway's activating target genes are withheld from input seeds and footprint matrix $W$, testing spot-level activity-inference robustness under incomplete prior knowledge.
4. **Case vs. Control differential signaling (6 paired patients)** (`pw_diff_case_ctrl`): 2 pathways upregulated (`2.8×`) and 2 downregulated (`0.35×`) in Case vs. Control across 6 paired patients (10 unchanged), testing patient-level detection power and false-discovery control.

---

## Live Slurm Job Sync & Pending Slots
| Job ID | Name | Track | Status | Target Document Slot |
|---|---|---|---|---|
| `6071583` | `gp_gbm_sp_d50` | Track 2 | **COMPLETED** | Updated in `GENE_PROGRAMS_STUDY.md` Tables 2.3 & 2.4 (`ddc3647`) |
| `6072002` | `pw_sim` | Track 3 | **COMPLETED** | Updated in `SIGNALING_PATHWAYS_STUDY.md` Section 2.1 (all 4 scenarios × 3 seeds) |
| `6071582` | `gp_gbm_sp_full` | Track 2 | `RUNNING` (3h31m) | `GENE_PROGRAMS_STUDY.md` Table 2.3 (`Human GBM full`, Spectra) |
| `6072003` | `pw_real` | Track 3 | `RUNNING` (1h03m) | `SIGNALING_PATHWAYS_STUDY.md` Section 2.2 (`Perturb-map` synced; `HCC` & `GBM` running) |
| `6072311` | `gp_univ` | Track 2 | `PENDING` | Universal SeedTopic readout + HK-BG + `k=6` ablation → then unified Table 2.1 rerun |
| `6073646` | `pw_stk` | Track 3 | `PENDING` | `SIGNALING_PATHWAYS_STUDY.md` `seedtopic_k` ($K$ topics, 0 background) rows |
