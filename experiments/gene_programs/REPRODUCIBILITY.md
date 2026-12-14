# SeedTopic Spatial Gene Programs (Track 2 — MSigDB Hallmarks) — End-to-End Reproducibility Guide

> **Audience:** An independent researcher or AI agent starting in a fresh session on branch `feat/ccc-extensions`. Following this guide reproduces **all 5 GP simulation scenarios (3 seeds × 7 methods, fair column z-scored `F1`), all 5 real spatial cohorts across 3 platforms (`full` & `drop50`, default `proportion` & `auto` readouts), all 8 report figures, and the 9-slide PowerPoint deck (`SeedTopic_Gene_Programs_Report.pptx`)**.

---

## 1. Core Constraints

1. **Core `seededntm/` is untouched.** All Track 2 scripts live under `experiments/gene_programs/` and `experiments/shared_spatial/`.
2. **One universal model (`CANONICAL_ST` + `K+3` + SGCN + `bg_logit=auto`):**
   - `use_nb_obs=True`, `idf_lev_seed_spec`, `enc_hid_dim=64`, `n_epochs=800`, `batch_size=8192`, `lr=0.01` (`AdamW`, `betas=(0.90, 0.999)`), `clip_norm=5.0`, `wt_fusion_top_seed=1.0`, `pos_scale=0.5`, `dropout=0.2`, `is_group_mode=False`, `seed=0`, `base_alpha=199`, `floor=0.8`, `temperature=0.8`, `k_neighbors=6`.
   - `early_stop=True` **iff** `n_obs >= 50,000` (size-based: `Visium HD CRC` 50k, `Xenium PF` 67.5k).
   - 1-hop per-slide SGCN (`k=6`, $\alpha=0.5$), 3 unseeded background topics (`fixed_b3_unseeded`), parameter-free `bg_logit="auto"`.
3. **Readout modes (`experiments/shared_spatial/auto_select_readout.py`):**
   - Default universal: `readout="proportion"` ($\theta_{i,k}$, per-slide $k=6$ smoothed).
   - Optional adaptive: `readout="auto"` (selects `"bg_normalized"` = $\theta_{i,k}/(\theta_{i,k}+\theta_{i,\text{bg}})$ iff `med_bg ≥ 0.15`, `IQR(θ_bg) ≥ 0.15`, `PC1_alr ≥ 0.85`; else `"proportion"`). Pass `subset_mask` when evaluating a specific compartment on a mixed slide (e.g., `ko_group != "Normal"` on Perturb-map).
4. **Never set `CUDA_VISIBLE_DEVICES`.** Always use `--device cuda:0` inside Slurm GPU jobs.
5. **Shell strict mode:** Use `set -eo pipefail` (never `set -u`) around `micromamba activate`.
6. **Clean start before reruns:** Remove target output directories (`rm -rf`) before re-running after code changes.

---

## 2. Software Environment (`micromamba`)

| Environment | Used For | Key Packages |
|---|---|---|
| `seededntm` | SeedTopic, ScoreGenes, AUCell, UCell, NMF, NicheCompass, Spectra, evaluation, matplotlib figures, PowerPoint assembly | Python 3.11, PyTorch (CUDA), Pyro, `anndata`, `scanpy`, `nichecompass`, `spectra`, `scipy`, `scikit-learn`, `matplotlib`, `python-pptx` |

---

## 3. Golden Reference Verification Targets

### A. Spatial GP Simulation (3 seeds × 5 scenarios × 7 methods, fair column z-scored `F1`)
Outputs: `experiments/gene_programs/results_sgcn_auto_sim_fair/SIM_PARITY_B3_GP.md` and `experiments/gene_programs/results_sim_gp_fair/STAGE1.md`.

| Scenario | SeedTopic (`proportion` = `auto`) | Best External Baseline |
|---|---|---|
| **Standard (`gp_overlap_clean`)** | F1 **`0.637`¹** / AUPRC **`0.657`¹** / Pearson **`0.844`¹** | UCell `0.570` / ScoreGenes `0.549` / NicheCompass `0.724` |
| **Low-depth (`gp_sparse_02x`)** | F1 **`0.537`¹** / AUPRC **`0.534`¹** / Pearson **`0.737`¹** | Spectra `0.381` / `0.334` / `0.528` |
| **Incomplete seeds (`gp_seed_drop_50`)** | F1 **`0.601`¹** / AUPRC **`0.614`¹** / Pearson **`0.803`¹** | Spectra `0.511` / `0.469` / `0.710` |
| **Differential (`gp_diff_case_ctrl`)** | Power **`1.000`¹** / FDP **`0.000`¹** / LOPO-FDP **`0.000`¹** | NMF `0.583 / 0.000 / 0.000`; ScoreGenes/UCell `1.000 / 0.300–0.321` |
| **Global null (`gp_null`)** | F1 **`0.636`¹** / Pearson **`0.846`¹** / Null FPR **`0.000`¹** | UCell `0.564` / NicheCompass `0.758` / `0.000` |

### B. Five Real Spatial Cohorts (`full` & `drop50`)
Outputs: `experiments/gene_programs/results_sgcn_auto_real/` and `results_{perturbmap,gbm,hcc_pd1,vhd_crc,xenium_pf}/`.

| Dataset | Task | Primary Metric | SeedTopic (`proportion`) | SeedTopic (`auto`) [Selected, *swapped rank*] |
|---|---|---|---|---|
| **Perturb-map** | `full` / `drop50` | Spot `mean_ko_auroc` | `0.646²` / `0.592³` | `0.646²` / `0.592³` `[proportion]` |
| **Human GBM** | `full` / `drop50` | Spot `Core_vs_Inf` (Slide `IDH`) | `0.812³` (`0.846³`) / **`0.851`¹** (`0.868²`) | **`0.919`¹** (`0.908²`) / **`0.938`¹** (`0.902²`) `[bg_normalized]` |
| **HCC anti-PD-1** | `full` / `drop50` | Slide `R_vs_NR` / Spot `R_vs_NR` | **`0.800`¹** / **`0.751`¹** | **`0.800`¹** / **`0.751`¹** `[proportion]` |
| **Visium HD CRC** | `full` / `drop50` | Bin `All_CRC_vs_NAT` | `0.546²` / `0.524³` | **`0.653`¹** / **`0.636`¹** `[bg_normalized]` |
| **Xenium PF** | `full` / `drop50` | Slide `PF_auroc` | **`0.738`¹** / `0.695³` | **`0.856`¹** `[bg_normalized]` / `0.695³` `[proportion]` |

---

## 4. Step-by-Step Replication Commands

All commands are run from the repository root (`cd /path/to/SeedTopic`).

### Stage 1: Multi-Patient Spatial GP Simulation (All 7 Methods × 5 Scenarios × 3 Seeds, Fair `F1`)
```bash
# Single self-contained Slurm GPU job (~3h 25m on 1 GPU):
# runs SeedTopic (K+3, SGCN, bg_logit=auto) into results_sgcn_auto_sim_fair/
# and all 6 external baselines into results_sim_gp_fair/ with identical column z-scored F1.
sbatch experiments/gene_programs/submit_gp_sim_fair_all7.sbatch
```

### Stage 2: External Baselines on All 5 Real Spatial Cohorts (`full` & `drop50`)
```bash
# Each runner writes metrics_full.json and metrics_drop50.json into results_<dataset>/:
micromamba run -n seededntm python experiments/gene_programs/run_perturbmap_gp.py --device cuda:0
micromamba run -n seededntm python experiments/gene_programs/run_gbm_gp.py --device cuda:0
micromamba run -n seededntm python experiments/gene_programs/run_hcc_gp.py --device cuda:0
micromamba run -n seededntm python experiments/gene_programs/run_vhd_crc_gp.py --device cuda:0
micromamba run -n seededntm python experiments/gene_programs/run_xenium_pf_gp.py --device cuda:0
```

### Stage 3: Universal SeedTopic (`K+3`, SGCN, `bg_logit=auto`) on All 5 Real Cohorts (with Saved Posteriors)
```bash
micromamba run -n seededntm python experiments/shared_spatial/eval_kb_universal.py \
  --track gp \
  --modes fixed_b3_unseeded \
  --sgcn \
  --bg-logit auto \
  --save-theta \
  --device cuda:0 \
  --out experiments/gene_programs/results_sgcn_auto_real
```

### Stage 4: Figures & 9-Slide PowerPoint Deck (CPU, ~2 min)
```bash
micromamba run -n seededntm python experiments/shared_spatial/build_study_pptx.py
# Outputs:
#   experiments/gene_programs/figures_report/*.png (8 figures, 300 DPI)
#   experiments/gene_programs/SeedTopic_Gene_Programs_Report.pptx (9 slides)
```
