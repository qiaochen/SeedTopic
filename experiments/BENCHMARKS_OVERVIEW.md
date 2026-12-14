# SeedTopic Benchmark Architecture Overview

To keep every scientific question, dataset, baseline set, and evaluation level strictly separated and unambiguous, SeedTopic benchmarks are organized into **three independent tracks** plus one **benchmark-agnostic shared loader/readout layer**:

| Track | Directory | Biological Task | Unit of Analysis | Gene Sets / Priors | Dedicated Baselines | Primary Report |
|---|---|---|---|---|---|---|
| **0. Cell-Type Deconvolution** | `experiments/benchmark_fair/` | Spatial cell typing & spot deconvolution (`ref-based`, `hybrid`, `ref-free`) | **Spot / cell level** (4 datasets × 10 metrics) | Reference DE top-20 / Autonomous Seed Agent v4.1 (`DECONV_MODE_DEFAULTS`) | FlashDeconv, RCTD, Cell2Location, Stereoscope, MarkerScore, STAMP | `experiments/benchmark_fair/DECONVOLUTION_STUDY.md` |
| **1. Cell-Cell Communication (CCC)** | `experiments/cellpair/` | Spatial ligand–receptor communication & differential niches | **Cell-pair / spatial edge level** (+ patient-level differential tests & niche F1) | Ligand–receptor pathway pairs ($K$ topics, `0` background topics) | COMMOT, CellPhoneDB, Model-free oracle, Harmonics | `experiments/cellpair/SIMULATION_STUDY.md` |
| **2. Spatial Gene Programs** | `experiments/gene_programs/` | Multi-program spatial state inference & robustness to incomplete seeds | **Spot / cell level**, **Patient / slide level** | MSigDB Hallmarks (12 programs) + 12-program simulation | Scanpy `score_genes`, AUCell, UCell, NMF, NicheCompass, Spectra | `experiments/gene_programs/GENE_PROGRAMS_STUDY.md` |
| **3. Signaling Pathway Activity** | `experiments/pathways/` | Causal & clinical intracellular signaling pathway activity | **Spot / cell level**, **Patient / slide level** | Official PROGENy 14 signed signaling pathways + 14-pathway signed simulation | **PROGENy ULM**, **PROGENy MLM**, **ssGSEA**, `score_genes`, AUCell, UCell, NicheCompass, Spectra | `experiments/pathways/SIGNALING_PATHWAYS_STUDY.md` |
| **Shared Layer** | `experiments/shared_spatial/` | Raw Visium cohort loaders (`Perturb-map`, `HCC anti-PD-1`, `Human GBM`), level-tagged metric helpers, & exposure-ready readout selector (`auto_select_readout.py`) | — | None (dataset-only raw counts, zero gene-set coupling) | — | — |

---

## Evaluation Levels (Explicitly Separated in Every Report)
1. **Cell-pair / edge level** *(Track 1 CCC only)*: Every directed spatial neighbor pair $(i, j)$ is one observation.
2. **Spot / cell level** *(Tracks 2 & 3)*: Every spatial spot or single cell is one observation (`F1`, `AUPRC`, `Pearson`, `Spearman`, within-slide/spot binary `AUROC`).
3. **Patient / slide level** *(Tracks 1, 2 & 3)*: One summary value per patient or tissue slide — zero spot-level pseudoreplication (cohort `slide_auroc`, paired patient-level differential `Power` & `FDP`).

---

## SeedTopic Readout Modes & Usage Conditions (Tracks 2 & 3)

Tracks 2 and 3 share the exact same trained universal SeedTopic model ($K + 3$ topics, 1-hop per-slide $k=6$ SGCN, parameter-free `bg_logit=auto`) and expose three zero-retraining readout modes via `compute_seedtopic_readout(..., readout=...)` in `experiments/shared_spatial/auto_select_readout.py`:

| `readout` Mode | Mathematical Definition (with per-slide $k=6$ smoothing) | Biological Question Answered | Recommended Application Scenarios |
|---|---|---|---|
| **`"proportion"`** *(default)* | $\theta_{i,k}$ (posterior topic proportion) | *"Among active programs/pathways, what share of this spot's transcriptional identity belongs to program $k$?"* | **Within-compartment** perturbations lacking normal parenchyma (e.g., WT vs. CRISPR-KO tumor clones), **homogeneous patient cohorts** across slides (e.g., HCC anti-PD-1 R vs. NR), and **multi-niche spatial tissues** (all GP & PW simulations). Preserves compositional normalization to cancel cross-slide/cross-lesion scale shifts. |
| **`"bg_normalized"`** | $\dfrac{\theta_{i,k}}{\theta_{i,k} + \theta_{i,\text{bg}}} \in (0, 1)$ | *"How active is program $k$ relative to normal tissue background, independent of how many other programs co-activate alongside it?"* | **Disease/tumor vs. intact normal parenchyma** contrasts (e.g., GBM Core vs. Infiltrating Cortex, Visium HD CRC vs. NAT, Xenium PF vs. Control lung, Perturb-map Tumor vs. Normal lung). Prevents dominant programs (`Hypoxia`, `Glycolysis`) from crowding down moderately co-activated programs (`Angiogenesis`, `TNFα`, `VEGF`, `EGFR`) on the simplex. |
| **`"auto"`** | Label-free posterior selector choosing `"bg_normalized"` iff $\operatorname{median}(\theta_{\text{bg}}) \ge 0.15$, $\operatorname{IQR}(\theta_{\text{bg}}) \ge 0.15$, and $\text{PC1}_{\text{alr}} \ge 0.85$; otherwise `"proportion"` | *"Automatically match readout to the tissue geometry on the analyzed spots."* | General-purpose default when the user does not wish to specify tissue geometry manually. Verified with **0 degradations** across all 9 simulations and all 18 real primary contrasts (`+0.05` mean real-cohort AUROC lift). |

**Usage note:** Pass `subset_mask` when evaluating a specific compartment (e.g., tumor-only spots on a slide that also contains normal tissue) so `readout="auto"` computes $(\operatorname{median}(\theta_{\text{bg}}), \operatorname{IQR}(\theta_{\text{bg}}), \text{PC1}_{\text{alr}})$ on the exact analyzed spot set.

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

## Current Benchmark Sync Status
| Track / Component | Status | Notes |
|---|---|---|
| **Track 0 — Cell-Type Deconvolution** (`experiments/benchmark_fair/DECONVOLUTION_STUDY.md`) | **COMPLETE** | Exhaustive 36-config × 4-dataset × 3-mode sweep (432/432 rows) + **Autonomous Reference-Free Seed Agent v4.1** promoted as default across all 4 datasets, `seedtopic_api.py`, demo notebook, and 9-slide PPTX. |
| **Track 1 — CCC** (`experiments/cellpair/SIMULATION_STUDY.md`) | **COMPLETE** | All 3 pillars (13 scenarios) + external `scMultiSim` benchmark complete. |
| **Track 2 — GP Real Cohorts** (`GENE_PROGRAMS_STUDY.md` §2.2–2.3) | **COMPLETE** | All 5 real datasets (`full` & `drop50`, 7 methods) + `readout="proportion"` & `readout="auto"` synced. |
| **Track 2 — GP Simulation Fair `F1` Refresh** (`6086431` `gp_sim_fair`) | **COMPLETE** | Fair column z-scored `F1` across all 7 methods × 5 scenarios × 3 seeds synced into `GENE_PROGRAMS_STUDY.md` Table 2.1 (`results_sgcn_auto_sim_fair/` & `results_sim_gp_fair/`). |
| **Track 3 — Signaling Pathways** (`SIGNALING_PATHWAYS_STUDY.md`) | **COMPLETE** | All 4 simulations (3 seeds × 9 methods), all 3 real cohorts (`full` & `drop50`), and `readout="proportion"` & `readout="auto"` synced. |
