# SeedTopic Spatial Single-Cell & Spot Deconvolution Benchmarks — End-to-End Reproducibility Guide

> **Audience:** An independent AI agent or researcher starting in a fresh chat session on this repository (`feat/ccc-extensions`). Following this document step-by-step replicates **all 3 SeedTopic winning tracks** (**Ref-based Hybrid `SeedTopic+blend` (`dslevel_entgate`)**, **Ref-based Seed `SeedTopic(topic-only)`**, and **Ref-free `SeedTopic(ref-free)`**) alongside all 6 external baselines (`FlashDeconv`, `RCTD`, `Cell2Location`, `Stereoscope`, `MarkerScore`, `STAMP`) across the **4 canonical spatial datasets** (`visium_NPC`, `xenium_BC`, `visiumHD_CRC_I`, `visiumHD_CRC_II`) plus the large-scale Visium HD cell-level cohort (`crc_p2_cells`, `221k` cells).
>
> *(For the companion Spatial Cell–Cell Communication [CCC] benchmark across 4 cohorts × 6 CCC methods, see `experiments/cellpair/REPRODUCIBILITY.md`.)*

---

## 1. Core Principle & Canonical Immutable Hyperparameters

1. **SeedTopic is ONE model.** Reference-based and reference-free tracks differ **only** in seed derivation (`seeds.json` vs `seeds_leiden_chatgpt.json`). Everything else (spatial `adata`, preprocessing, representation, prior, model architecture, hyperparameters, training loop, evaluation) is identical.
2. **Never set `CUDA_VISIBLE_DEVICES`.** Always use `--device cuda` / `cuda:0`.
3. **Never vary hyperparameters by dataset name.** The only size-based rule is `early_stop=True` iff `n_obs >= 50,000` (`EARLY_STOP_MIN_CELLS` in `run_fair_benchmark.py`, covering `xenium_BC` 159k and `crc_p2_cells` 221k).
4. **Clean start before every rerun.** Delete or archive all cached outputs (`fair_benchmark_results.json`, `raw_outputs/`, `logs/`) before rerunning after code changes.
5. **Shell strict mode:** Use `set -eo pipefail` (never `set -u`) around `micromamba activate`.
6. **Git hygiene:** Use `/usr/bin/git` with **no `--trailer` flags** and no AI co-author metadata.

### Canonical SeedTopic Hyperparameters (Immutable)
| Parameter | Value | Notes |
|---|---|---|
| `use_nb_obs` | `True` | Always Negative Binomial (`NegativeBinomialMeanConc` float32-stable fix in `seededntm/model.py`) |
| `enc_hid_dim` | `64` | 64-dim MLP encoder |
| `n_epochs` | `800` | Full 800 epochs for `n_obs < 50,000`; `early_stop=True` iff `n_obs >= 50,000` |
| `batch_size` | `8192` | Mini-batch SVI |
| `lr` | `0.01` | `AdamW(betas=(0.90, 0.999))`, `clip_norm=5.0` |
| `wt_fusion_top_seed` | `1.0` | Seed-masked topic–gene matrix |
| `pos_scale` | `0.5` | |
| `dropout` | `0.2` | |
| `is_group_mode` | `False` | |
| `seed` | `0` | Deterministic CUBLAS (`CUBLAS_WORKSPACE_CONFIG=:4096:8`) |
| `base_alpha` | `199` | Seed prior weight |
| `floor` | `0.8` | |
| `temperature` | `0.8` | Softmax temperature for topic prior |
| `representation` | `idf_lev_seed_spec` | Universal ablation winner (avg rank #1 across 4 datasets) |
| `prior_mode` | `log1p_mean` | Exhaustive 36-config × 4-dataset deconvolution sweep winner (see `DECONV_MODE_DEFAULTS` below) |

### Universal Deconvolution Mode Defaults (`DECONV_MODE_DEFAULTS`, `run_fair_benchmark.py`)
| Mode | `prior_type` | `sgcn_alpha` | `n_bg` | `smooth_theta` | 4-Dataset Primary AvgRank↓ |
|---|---|---:|---:|---|---:|
| `seedtopic` *(ref-based topic-only)* | `log1p_mean` | `0.2` | `0` ($K$) | `False` | `6.42` (#1) |
| `seedtopic_blend` *(hybrid + NNLS)* | `log1p_mean` | `0.2` | `3` ($K+3$, `bg_logit="auto"`) | `False` | `6.92` (#1) |
| `seedtopic_reffree` *(Agent v4.1)* | `log1p_mean` | `0.0` | `0` ($K$) | `False` | `6.75` (#1) |

### Canonical Ref-Based Hybrid Parameters (`dslevel_entgate`, Immutable)
When a scRNA-seq reference is available (non-missing cell types), the default ref-based enhancement is the **dataset-level entropy-gated NNLS post-hoc blend** (`docs/DSLEVEL_POSTHOC_BLEND.md`):

| Parameter | Value | Notes |
|---|---|---|
| `g1` / `t1` | `20.0` / `0.80` | Split-half NNLS stability sigmoid gain & threshold |
| `g2` / `t2` | `10.0` / `0.85` | Max-proportion confidence sigmoid gain & threshold |
| `w_min` / `w_max` | `0.05` / `0.95` | Floor & ceiling blend weights |
| `gamma_ent` / `H_thresh` | `5.0` / `0.5` | Normalized theta-entropy gate sharpness & threshold |
| NNLS spatial smoothing | **`DISABLED`** | Ablation (2026-06-25) confirmed disabling smoothing improves F1 on 3/4 datasets |

---

## 2. Software Environments (`micromamba`)

| Environment | Methods & Tasks | Key Packages |
|---|---|---|
| `seededntm` | Preprocessing, unit tests, `SeedTopic (ref-based)`, `SeedTopic+blend`, `SeedTopic (ref-free)`, `STAMP`, `Cell2Location`, `Stereoscope`, evaluation & plots | Python 3.11, PyTorch (CUDA), Pyro, `anndata`, `scanpy`, `sctm`, `squidpy`, `scipy`, `pytest`, `openpyxl` |
| `transpa` | `FlashDeconv`, `RCTD`, `MarkerScore` | `flashdeconv>=0.1.6`, `rctd-py>=0.3.2`, `scanpy`, `torch` |

---

## 3. Canonical Datasets & Inputs

All methods receive the exact same `experiments/benchmark_fair/data/processed/{dataset}/spatial_adata.h5ad` (raw counts in `.X`) and `reference_subset.h5ad` (subsetted to the exact \(K\) ground-truth cell types):

| Dataset | Platform | \(K\) Types | Spots / Cells | Reference & Seeds |
|---|---|---:|---:|---|
| `visium_NPC` | 10x Visium | 7 | `1,331` | `NPC_single_cell_ref.h5ad`; 5,000 HVGs (`seurat_v3`) |
| `xenium_BC` | 10x Xenium | 19 | `159,226` | 10x h5 + MOESM4 annotations (`early_stop=True`) |
| `visiumHD_CRC_I` | 10x Visium HD (ROI 1) | 5 | `2,580` | Shared 32-type CRC scRNA-seq ref subset to \(K=5\); 5,000 HVGs |
| `visiumHD_CRC_II` | 10x Visium HD (ROI 2) | 6 | `2,275` | Shared 32-type CRC scRNA-seq ref subset to \(K=6\); 5,000 HVGs |
| `crc_p2_cells` *(extended)* | 10x Visium HD (P2 cells) | — | `221k` | Standalone large-scale cell-level benchmark (`experiments/crc_p2_new/`, `early_stop=True`) |

**Mandatory seed-collapse check:** After seed derivation (both ref-based Wilcoxon top-20 and ref-free Leiden/LLM), verify all \(K\) expected cell types are present with \(\ge 3\) genes each, and that **100% of seed genes exist in `spatial_adata.var_names`** (fail loudly if any gene is missing).

---

## 4. Golden Reference Verification Targets (All 10 Metrics, Post-NB-Fix)

Source: `experiments/benchmark_fair/fair_benchmark_correct_metrics.json` (all 9 methods evaluated on identical spot sets via `eval_correct_metrics.py`; Hungarian matching used **only** for unsupervised `STAMP`, direct matching for all named/seeded methods).

### `visium_NPC` (`n = 1,331` spots, \(K = 7\))
| Method | F1 | Precision | Recall | AMI | ARI | AUPRC | Pearson | Spearman | RMSE | JSD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FlashDeconv | 0.531 | 0.662 | 0.476 | 0.450 | 0.543 | 0.639 | 0.732 | 0.564 | 0.252 | 0.252 |
| RCTD | 0.306 | 0.474 | 0.278 | 0.238 | 0.247 | 0.601 | 0.626 | 0.455 | 0.273 | 0.270 |
| Cell2Location | 0.566 | 0.739 | 0.558 | 0.568 | 0.667 | 0.766 | 0.798 | 0.577 | 0.235 | 0.236 |
| Stereoscope | 0.660 | 0.751 | 0.624 | 0.430 | 0.491 | 0.673 | 0.733 | 0.553 | 0.252 | 0.257 |
| MarkerScore | 0.500 | 0.568 | 0.536 | 0.365 | 0.374 | 0.647 | 0.579 | 0.496 | 0.319 | 0.402 |
| STAMP | 0.367 | 0.534 | 0.400 | 0.301 | 0.265 | 0.543 | 0.594 | 0.484 | 0.282 | 0.285 |
| **SeedTopic+blend** | **0.644** | **0.689** | **0.621** | **0.533** | **0.704** | **0.666** | **0.731** | **0.572** | **0.310** | **0.387** |
| **SeedTopic(topic-only)** | **0.605** | **0.633** | **0.598** | **0.473** | **0.661** | **0.637** | **0.701** | **0.555** | **0.307** | **0.380** |
| **SeedTopic(ref-free)** | **0.478** | **0.499** | **0.514** | **0.417** | **0.590** | **0.566** | **0.663** | **0.521** | **0.302** | **0.371** |

### `xenium_BC` (`n = 159,226` cells, \(K = 19\))
| Method | F1 | Precision | Recall | AMI | ARI | AUPRC | Pearson | Spearman | RMSE | JSD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FlashDeconv | 0.556 | 0.635 | 0.669 | 0.634 | 0.510 | 0.674 | 0.700 | 0.600 | 0.163 | 0.213 |
| RCTD | 0.691 | 0.705 | 0.794 | 0.721 | 0.692 | 0.793 | 0.812 | 0.372 | 0.131 | 0.179 |
| Cell2Location | 0.582 | 0.566 | 0.758 | 0.641 | 0.490 | 0.752 | 0.722 | 0.366 | 0.156 | 0.208 |
| Stereoscope | 0.523 | 0.516 | 0.703 | 0.561 | 0.376 | 0.638 | 0.635 | 0.319 | 0.174 | 0.289 |
| MarkerScore | 0.519 | 0.514 | 0.675 | 0.572 | 0.514 | 0.640 | 0.678 | 0.366 | 0.171 | 0.326 |
| STAMP | 0.398 | 0.446 | 0.533 | 0.606 | 0.300 | 0.529 | 0.520 | 0.331 | 0.191 | 0.398 |
| **SeedTopic+blend** | **0.639** | **0.676** | **0.761** | **0.686** | **0.609** | **0.800** | **0.731** | **0.371** | **0.190** | **0.425** |
| **SeedTopic(topic-only)** | **0.608** | **0.604** | **0.788** | **0.645** | **0.560** | **0.751** | **0.678** | **0.364** | **0.190** | **0.419** |
| **SeedTopic(ref-free)** | **0.550** | **0.529** | **0.706** | **0.640** | **0.519** | **0.644** | **0.638** | **0.358** | **0.189** | **0.413** |

### `visiumHD_CRC_I` (`n = 2,580` spots, \(K = 5\))
| Method | F1 | Precision | Recall | AMI | ARI | AUPRC | Pearson | Spearman | RMSE | JSD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FlashDeconv | 0.815 | 0.764 | 0.894 | 0.766 | 0.853 | 0.935 | 0.946 | 0.839 | 0.131 | 0.047 |
| RCTD | 0.818 | 0.758 | 0.908 | 0.752 | 0.831 | 0.938 | 0.931 | 0.688 | 0.151 | 0.074 |
| Cell2Location | 0.775 | 0.700 | 0.948 | 0.749 | 0.809 | 0.935 | 0.931 | 0.687 | 0.148 | 0.065 |
| Stereoscope | 0.647 | 0.593 | 0.903 | 0.619 | 0.690 | 0.785 | 0.854 | 0.662 | 0.211 | 0.123 |
| MarkerScore | 0.698 | 0.646 | 0.898 | 0.654 | 0.729 | 0.898 | 0.860 | 0.670 | 0.249 | 0.203 |
| STAMP | 0.495 | 0.495 | 0.642 | 0.439 | 0.270 | 0.712 | 0.616 | 0.537 | 0.315 | 0.253 |
| **SeedTopic+blend** | **0.846** | **0.791** | **0.949** | **0.796** | **0.864** | **0.951** | **0.948** | **0.690** | **0.176** | **0.127** |
| **SeedTopic(topic-only)** | **0.583** | **0.539** | **0.906** | **0.581** | **0.571** | **0.857** | **0.745** | **0.600** | **0.303** | **0.269** |
| **SeedTopic(ref-free)** | **0.622** | **0.564** | **0.861** | **0.624** | **0.656** | **0.875** | **0.799** | **0.609** | **0.287** | **0.252** |

### `visiumHD_CRC_II` (`n = 2,275` spots, \(K = 6\))
| Method | F1 | Precision | Recall | AMI | ARI | AUPRC | Pearson | Spearman | RMSE | JSD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FlashDeconv | 0.707 | 0.664 | 0.780 | 0.601 | 0.800 | 0.812 | 0.961 | 0.865 | 0.103 | 0.035 |
| RCTD | 0.727 | 0.874 | 0.694 | 0.640 | 0.771 | 0.858 | 0.969 | 0.645 | 0.092 | 0.033 |
| Cell2Location | 0.747 | 0.747 | 0.793 | 0.614 | 0.797 | 0.835 | 0.962 | 0.645 | 0.103 | 0.039 |
| Stereoscope | 0.471 | 0.384 | 0.779 | 0.291 | 0.388 | 0.381 | 0.842 | 0.599 | 0.201 | 0.118 |
| MarkerScore | 0.592 | 0.542 | 0.747 | 0.442 | 0.616 | 0.687 | 0.903 | 0.637 | 0.263 | 0.264 |
| STAMP | 0.131 | 0.199 | 0.264 | 0.123 | 0.032 | 0.234 | 0.202 | 0.221 | 0.377 | 0.415 |
| **SeedTopic+blend** | **0.745** | **0.663** | **0.894** | **0.590** | **0.730** | **0.836** | **0.951** | **0.642** | **0.177** | **0.152** |
| **SeedTopic(topic-only)** | **0.389** | **0.322** | **0.722** | **0.246** | **0.348** | **0.715** | **0.690** | **0.479** | **0.333** | **0.378** |
| **SeedTopic(ref-free)** | **0.352** | **0.298** | **0.710** | **0.212** | **0.285** | **0.632** | **0.560** | **0.435** | **0.334** | **0.380** |

---

## 5. Step-by-Step Replication Pipeline

All commands run from the repository root (copy `.env.example` to `.env` once to configure local paths; `.env` is gitignored and auto-loaded by Slurm/Python scripts):
```bash
cd /path/to/SeedTopic   # or source .env (see .env.example)
eval "$(micromamba shell hook -s bash)"
```

### Stage 0: Pre-Flight Unit Tests (Mandatory)
```bash
micromamba activate seededntm
python -m pytest -q -p no:cacheprovider \
  experiments/benchmark_fair/test_benchmark_correctness.py \
  tests/test_nb_stable.py \
  experiments/v3_reffree_leverage/test_v28_twofactor.py
```

### Stage 1: Raw Data, Preprocessing & Seed Derivation
Skip if `experiments/benchmark_fair/data/processed/{visium_NPC,xenium_BC,visiumHD_CRC_I,visiumHD_CRC_II}/` already exists.
```bash
# 1a. Copy raw datasets and preprocess -> processed/{dataset}/{spatial_adata.h5ad,reference_subset.h5ad,ground_truth.csv,seeds.json}
bash experiments/benchmark_fair/copy_raw_data.sh
micromamba activate seededntm
python experiments/benchmark_fair/preprocess_data.py --all

# 1b. (Optional) Regenerate reference-free seeds using the default Autonomous Seed Agent v4.1
python experiments/reffree_seed_agent/seed_agent.py --dataset all
# Promoted to experiments/benchmark_fair/data/processed/{dataset}/seeds_leiden_chatgpt.json
# (or call st.derive_reffree_seeds(adata, target_types, tissue_desc) in Python)
```

### Stage 2: Universal Representation & Prior Ablation (36 Runs)
Confirms the universal winning configuration (`idf_lev_seed_spec` + `standard`):
```bash
# Submit on GPU node (Slurm) or run locally via run_ablation.sh
sbatch experiments/benchmark_fair/submit_ablation_nbfix.sbatch

# Analyze cross-dataset average rank -> confirms idf_lev_seed_spec + standard
micromamba activate seededntm
python experiments/benchmark_fair/run_rep_prior_ablation.py --analyze
```

### Stage 3: Full 9-Method Fair Benchmark (4 Canonical Datasets)

#### 3a. Reference-Based External Baselines (`transpa` env)
```bash
micromamba activate transpa
for ds in visium_NPC xenium_BC visiumHD_CRC_I visiumHD_CRC_II; do
  python experiments/benchmark_fair/run_fair_benchmark.py \
    --dataset "$ds" --methods flashdeconv rctd marker_scoring
done
```

#### 3b. Topic & Deep Baselines (`seededntm` env)
```bash
micromamba activate seededntm
for ds in visium_NPC xenium_BC visiumHD_CRC_I visiumHD_CRC_II; do
  python experiments/benchmark_fair/run_fair_benchmark.py \
    --dataset "$ds" --methods stamp cell2location stereoscope --device cuda
done
```

#### 3c. All 3 SeedTopic Winning Tracks (`ref-based`, `ref-free`, & `dslevel_entgate` Hybrid Blend — Slurm GPU)
The single Slurm launcher `submit_seedtopic_nbfix.sbatch` archives prior SeedTopic outputs, verifies the float32-stable NB fix (`NegativeBinomialMeanConc`), runs unit tests, fits **`SeedTopic (ref-based)`** and **`SeedTopic (ref-free)`**, computes the canonical **`dslevel_entgate` hybrid blend** (NNLS spatial smoothing disabled, `run_seedtopic_blend_nosmooth.py`), saves topic-only proportions, and recomputes all 10 metrics (`eval_correct_metrics.py`):
```bash
sbatch experiments/benchmark_fair/submit_seedtopic_nbfix.sbatch
```

#### 3d. (Optional) Full Phase 10 Post-Hoc Blend Ablation (32 Runs)
Replicates the `dslevel_entgate` selection study (`docs/DSLEVEL_POSTHOC_BLEND.md`):
```bash
bash experiments/v3_reffree_leverage/run_v28_twofactor_phase10.sh
```

### Stage 4: Large-Scale Visium HD Cell-Level Benchmark (`crc_p2_cells`, `221k` cells)
```bash
# Prepares data, derives ref-free seeds, runs all methods (including seedtopic_es, seedtopic_reffree_es, seedtopic_blend_es), and evaluates
sbatch experiments/crc_p2_new/submit_run_all.sbatch
```

### Stage 5: Verification & Fair Evaluation Tables
```bash
micromamba activate seededntm
python experiments/benchmark_fair/eval_correct_metrics.py
python experiments/benchmark_fair/evaluate_fair_tables.py
```

---

## 6. Code & Artifact Inventory

- **Core model (`seededntm/`):** `model.py` (float32-stable `NegativeBinomialMeanConc`), `distributions.py`, `util.py` (prior indexed by `topic_index`), `silver_seed_pipeline.py`, `marker_agent/`.
- **Fair benchmark (`experiments/benchmark_fair/`):**
  - `run_fair_benchmark.py` — Unified 9-method benchmark runner.
  - `submit_seedtopic_nbfix.sbatch` — Clean-start Slurm GPU launcher for all 3 SeedTopic tracks + evaluation.
  - `run_seedtopic_blend_nosmooth.py` — Canonical `dslevel_entgate` hybrid blend (NNLS spatial smoothing disabled).
  - `run_rep_prior_ablation.py` + `submit_ablation_nbfix.sbatch` — 9-config × 4-dataset universal config ablation.
  - `eval_correct_metrics.py`, `evaluate_fair_tables.py`, `test_benchmark_correctness.py`.
  - Tracked golden results: `fair_benchmark_correct_metrics.json`, `fair_benchmark_results.json`, `ablation_results.json`.
- **Hybrid blend & ref-free track (`experiments/v3_reffree_leverage/`, `docs/`):**
  - `run_v28_twofactor.py`, `run_v28_twofactor_phase10.sh`, `test_v28_twofactor.py`, `docs/DSLEVEL_POSTHOC_BLEND.md`, `experiments/run_reffree_v2.py`.
- **Extended Visium HD cell-level benchmark (`experiments/crc_p2_new/`):**
  - `prepare_data.py`, `derive_reffree_seeds.py`, `run_methods.py`, `evaluate.py`, `submit_run_all.sbatch`, `test_pipeline.py`.

---

## 7. Known Pitfalls & Lessons Learned (For Future Agents)

1. **`use_nb_obs=True` is universal (2025-05-25 lesson):** Never condition `use_nb_obs` on dataset name. Every dataset uses the Negative Binomial observation model (`NegativeBinomialMeanConc`).
2. **Always index topic priors by `info['topic_index']` (2025-05-26 lesson):** Never write to column `i` by Python dict iteration order; non-alphabetical seed JSON keys silently permute topic columns otherwise.
3. **RCTD spot filtering fairness:** RCTD drops low-confidence spots natively. Always evaluate all methods on both the full spot set and the RCTD-filtered spot intersection (`rctd_pixel_mask.npy`) before comparing.
4. **NNLS spatial smoothing disabled (2026-06-25 ablation):** Applying \(k = 7\) spatial diffusion to NNLS proportions before blending degrades F1 on 3/4 datasets (`NPC`, `xenium_BC`, `CRC_II`). Always use `run_seedtopic_blend_nosmooth.py` (smoothing disabled).
5. **Direct vs Hungarian matching:** Use direct label matching (`argmax`) for all named/seeded methods (`SeedTopic`, `FlashDeconv`, `RCTD`, `Cell2Location`, `Stereoscope`, `MarkerScore`). Use Hungarian matching **only** for unsupervised `STAMP`.
