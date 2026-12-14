# SeedTopic Spatial Signaling Pathway Activity (Track 3 — PROGENy 14) — End-to-End Reproducibility Guide

> **Audience:** An independent researcher or AI agent starting in a fresh session on branch `feat/ccc-extensions`. Following this guide reproduces **all 4 signed 14-pathway spatial simulations (3 seeds × 9 methods), all 3 real Visium cohorts (`full` & `drop50`, default `proportion` & `auto` readouts with swapped ranks), all 6 report figures, and the 7-slide PowerPoint deck (`SeedTopic_Signaling_Pathways_Report.pptx`)**.

---

## 1. Core Constraints

1. **Core `seededntm/` is untouched.** All Track 3 scripts live under `experiments/pathways/` and `experiments/shared_spatial/`.
2. **Exact same universal SeedTopic model as Track 2 (`CANONICAL_ST` + `K+3=17` + SGCN + `bg_logit=auto`):**
   - `use_nb_obs=True`, `idf_lev_seed_spec`, `enc_hid_dim=64`, `n_epochs=800`, `batch_size=8192`, `lr=0.01`, `base_alpha=199`, `floor=0.8`, `temperature=0.8`, `wt_fusion_top_seed=1.0`, `k_neighbors=6`.
   - 1-hop per-slide SGCN (`k=6`, $\alpha=0.5$), 3 unseeded background topics (`fixed_b3_unseeded`), parameter-free `bg_logit="auto"`.
3. **Prior knowledge (`experiments/pathways/data/progeny_human.csv`):**
   - `PROGENy-ULM` and `PROGENy-MLM` receive the full signed top-100 footprint matrix $W \in \mathbb{R}^{G \times 14}$.
   - `SeedTopic`, `ssGSEA`, `ScoreGenes`, `AUCell`, `UCell`, `NicheCompass`, and `Spectra` receive the identical top-50 positive-weight target genes per pathway (`drop50` randomly withholds 50% of activating targets identically across all 9 methods).
4. **Single-fit multi-contrast evaluation & `subset_mask`:** Every method is trained **once** per real cohort. On `Perturb-map`, pass `subset_mask=(ko_group != "Normal")` for `KO` and `subset_mask=isin(ko_group, ["WT_tumor", "Normal"])` for `TN` when calling `compute_seedtopic_readout(..., readout="auto")`.
5. **Never set `CUDA_VISIBLE_DEVICES`.** Always use `--device cuda:0` inside Slurm GPU jobs.

---

## 2. Software Environment (`micromamba`)

| Environment | Used For | Key Packages |
|---|---|---|
| `seededntm` | All 9 methods (`SeedTopic`, `PROGENy-ULM`, `PROGENy-MLM`, `ssGSEA`, `ScoreGenes`, `AUCell`, `UCell`, `NicheCompass`, `Spectra`), evaluation, figures, PowerPoint deck | Python 3.11, PyTorch (CUDA), Pyro, `anndata`, `scanpy`, `nichecompass`, `spectra`, `scipy`, `scikit-learn`, `matplotlib`, `python-pptx` |

---

## 3. Golden Reference Verification Targets

### A. Signed 14-Pathway Spatial Simulation (3 seeds × 4 scenarios × 9 methods)
Outputs: `experiments/pathways/results_sgcn_auto_sim/SIM_PARITY_B3_PATHWAYS.md` and `experiments/pathways/results_sim_pathways/PATHWAY_SIM.md`.

| Scenario | SeedTopic (`proportion` = `auto`) | Best External Baseline |
|---|---|---|
| **Standard (`pw_clean`)** | F1 **`0.678`¹** / AUPRC **`0.923`¹** / Pearson **`0.865`¹** / Spearman **`0.775`¹** | PROGENy-ULM `0.495 / 0.692 / 0.632 / 0.537` |
| **Low-depth (`pw_sparse_02x`)** | F1 **`0.503`¹** / AUPRC **`0.757`¹** / Pearson **`0.699`¹** / Spearman **`0.592`¹** | PROGENy-MLM/ULM `0.285 / 0.469 / 0.379 / 0.305` |
| **Incomplete targets (`pw_drop50`)** | F1 **`0.622`¹** / AUPRC **`0.881`¹** / Pearson **`0.820`¹** / Spearman **`0.705`¹** | PROGENy-MLM `0.384 / 0.580 / 0.505 / 0.426` |
| **Differential (`pw_diff_case_ctrl`)** | Power **`1.000`¹** / FDP **`0.067`¹** (Spot F1 **`0.696`¹**, AUPRC **`0.901`¹**) | ssGSEA `1.000 / 0.133`; PROGENy-MLM `1.000 / 0.178` |

### B. Three Real Visium Cohorts (`full` & `drop50`, 9 methods)
Outputs: `experiments/pathways/results_sgcn_auto_real/` and `experiments/pathways/results_real_pathways/`.

| Cohort | Contrast | SeedTopic (`proportion`) | SeedTopic (`auto`) [Selected, *swapped rank*] | Default → Swapped `Avg Rank↓` |
|---|---|---|---|---|
| **Perturb-map** | `full` KO / TN · `drop50` KO / TN | `0.577³` / `0.883⁵` · `0.614²` / `0.846⁴` | `0.577³` `[P]` / **`0.976`¹** `[BG]` · `0.614²` `[P]` / **`0.971`¹** `[BG]` | `3.50³` → **`1.75`¹** |
| **HCC anti-PD-1** | `full` Slide / Spot · `drop50` Slide / Spot | `0.521⁴` / `0.510⁴` · `0.479⁴` / `0.497⁴` | `0.562²` / `0.548³` · `0.479⁴` / `0.483⁴` `[BG]` | `4.00⁴` → `3.50⁴` |
| **Human GBM** | `full` Core / IDH · `drop50` Core / IDH | **`0.802`¹** / `0.831³` · `0.832²` / `0.799⁴` | **`0.880`¹** / `0.889²` · **`0.885`¹** / `0.870²` `[BG]` | `2.50²` → **`1.50`¹** |

---

## 4. Step-by-Step Replication Commands

All commands are run from the repository root (`cd /path/to/SeedTopic`).

### Stage 1: Signed 14-Pathway Spatial Simulation (All 9 Methods × 4 Scenarios × 3 Seeds)
```bash
# 1a. External baselines (8 methods x 4 scenarios x 3 seeds)
micromamba run -n seededntm python experiments/pathways/run_pathway_sim.py \
  --device cuda:0 \
  --out experiments/pathways/results_sim_pathways

# 1b. Universal SeedTopic (K+3, SGCN, bg_logit=auto) simulation parity
micromamba run -n seededntm python experiments/shared_spatial/eval_sim_b3_parity.py \
  --track pw \
  --sgcn \
  --bg-logit auto \
  --save-theta \
  --device cuda:0 \
  --out experiments/pathways/results_sgcn_auto_sim
```

### Stage 2: External Baselines on All 3 Real Visium Cohorts (`full` & `drop50`)
```bash
micromamba run -n seededntm python experiments/pathways/run_real_pathways.py \
  --datasets perturbmap hcc_pd1 gbm \
  --tasks full drop50 \
  --device cuda:0 \
  --out experiments/pathways/results_real_pathways
```

### Stage 3: Universal SeedTopic (`K+3`, SGCN, `bg_logit=auto`) on All 3 Real Cohorts (with Saved Posteriors)
```bash
micromamba run -n seededntm python experiments/shared_spatial/eval_kb_universal.py \
  --track pw \
  --modes fixed_b3_unseeded \
  --sgcn \
  --bg-logit auto \
  --save-theta \
  --device cuda:0 \
  --out experiments/pathways/results_sgcn_auto_real
```

### Stage 4: Figures & 7-Slide PowerPoint Deck (CPU, ~2 min)
```bash
micromamba run -n seededntm python experiments/shared_spatial/build_study_pptx.py
# Outputs:
#   experiments/pathways/figures_report/*.png (6 figures, 300 DPI)
#   experiments/pathways/SeedTopic_Signaling_Pathways_Report.pptx (7 slides)
```
