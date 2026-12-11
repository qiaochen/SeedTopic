# SeedTopic Spatial Cell–Cell Communication (CCC) — End-to-End Reproducibility Guide

> **Audience:** An independent AI agent or researcher starting in a fresh chat session on this repository (`feat/ccc-extensions`). Following this document step-by-step replicates **all 4 real-tissue cohorts, the strict matched 6-method external CCC benchmark across all 4 cohorts (including runtime & peak memory), all 8 publication figures, and the 21-slide PI PowerPoint deck**.

---

## 1. Core Principle & Non-Negotiable Constraints

1. **Core `seededntm/` is unchanged.** Every CCC experiment lives in standalone scripts under `experiments/cellpair/`. Do **not** modify `seededntm/` source files.
2. **One universal model & differential estimator.** Every cohort uses identical canonical SeedTopic hyperparameters and `seedtopic_mclr` (no per-dataset tuning):
   - `use_nb_obs=True`, `enc_hid_dim=64`, `n_epochs=800`, `batch_size=8192`, `lr=0.01` (`AdamW`, `betas=(0.90, 0.999)`), `clip_norm=5.0`, `wt_fusion_top_seed=1.0`, `pos_scale=0.5`, `dropout=0.2`, `is_group_mode=False`, `seed=0`, `base_alpha=199`, `floor=0.8`, `temperature=0.8`, `representation="idf_lev_seed_spec"`, `prior_mode="standard"`, `n_background=0`, `k_neighbors=6`.
   - `early_stop=True` **if and only if** `n_train >= 50,000` edge documents (size-based, never by dataset name).
3. **Never set `CUDA_VISIBLE_DEVICES`.** Always pass `--device cuda:0` inside Slurm GPU jobs.
4. **Shell strict mode:** Use `set -eo pipefail` (never `set -u`) around `micromamba activate`.
5. **Clean start before reruns:** Delete prior target output directories (`rm -rf`) before re-running after any code change; never mix outputs across commits.
6. **Git hygiene:** Use `/usr/bin/git` with **no `--trailer` flags** and no AI co-author metadata.

---

## 2. Software Environments (`micromamba`)

All experiments run across five isolated `micromamba` environments:

| Environment | Used For | Key Packages / Versions |
|---|---|---|
| `seededntm` | Canonical SeedTopic training/scoring, paired EB + BH + LOPO evaluation, figures, PPTX deck | Python 3.11, PyTorch (CUDA), Pyro, `anndata`, `scipy`, `matplotlib`, `python-pptx`, `pytest` |
| `harmonics` | Condition-specific spatial communication niche discovery (`Control` vs `Case`) | `harmonics` (Liu et al., *bioRxiv* 2026) |
| `cccbench` | Non-spatial external CCC baselines (`LIANA+`, `CellPhoneDB`) & CellChat score parsing | `liana 1.10.0`, `squidpy 1.8.2` |
| `commot` | Spatial optimal transport CCC baseline (`COMMOT`) | `commot` (Cang et al., *Nat Methods* 2023) |
| `cellchat` | Spatial contact-dependent CCC baseline (`CellChat v2`) | R 4.3.3, `CellChat 2.2.0.9001` (Jin et al., *Nat Protoc* 2025) |

---

## 3. Golden Reference Verification Targets

After completing Stages 1–5 below, verify your outputs against these exact reference checkpoints (from branch `feat/ccc-extensions`):

### A. Multi-Cohort Real-Tissue Studies
| Cohort | Output Report | Expected Key Metrics |
|---|---|---|
| **Paired CRC (`crc_wtx`)** — 19 samples, 554,633 cells, 3.33M edges, 7 pts (6 paired) | `results_cellpair_harmonics/crc_wtx/REPORT.md` | `CRC vs REF`: **`53 / 920`** LOPO (`+34 / −19`, vs `1` raw L×R); `TVA vs REF`: **`30 / 2,260`** LOPO (vs `0` raw L×R); Harmonics: **`5 / 5`** niches (`R0`–`R4`) validated by strictly non-LR NicheNet v2 targets at `p < 0.005` (vs `2 / 6` cell-type-only Harmonics). |
| **Pulmonary Fibrosis (`xenium_pf`)** — 35 donors (26 PF vs 9 Ctrl), 1,109,944 cells, 6.67M edges | `results_cellpair_harmonics/xenium_pf/REPORT.md` | `COLLAGEN` (`+0.43, q=3.4e-4`), `CCL` (`+0.09, q=5.9e-4`), `MHC-II` (`+0.25, q=4.6e-3`), `CXCL` (`+0.07, q=0.010`) all LOPO UP; **`600`** LOPO sender→receiver pairs (vs `386` raw L×R); Harmonics COLLAGEN niche **`+0.192`** (2.3× cell-type-only `+0.082`) in **`26 / 26`** PF patients. |
| **HCC Anti-PD-1 (`hcc_pd1`)** — 7 pts (4 R vs 3 NR), 16,128 spots, 96.8k edges | `results_cellpair_harmonics/hcc_pd1/REPORT.md` | `MHC-I` (`+0.19, p=0.040`), `COLLAGEN` (`+0.13, p=0.016`), `MHC-II` (`+0.11, p=0.013`) top 3 UP; Harmonics: **`4 / 4`** Responders replicate `MHC-I / MK / APP` niche (`min 30%`/pt; cell-type-only finds `0`). |
| **Visium HD Super-Resolution (`finest_P2CRC`)** — 100,000 spots, 13 pathways | `results_cellpair_harmonics/finest_P2CRC/REPORT.md` | 1,898-entry sender→receiver matrix Pearson *r* vs measured 8 µm GT: FineST boosts `seedtopic_prop` **`0.687 → 0.919`** (`seedtopic_rate` `0.753 → 0.845`) while degrading raw L×R (`0.827 → 0.769`); spot-level mean *r*: **`0.444`** vs **`0.020`**; Moran's *I*: **`0.692`** vs **`0.249`**. |

### B. Strict Matched 12-Sample (`306,478`-cell, `1,824,338`-edge) 6-Method CRC Benchmark (`real_crc_wtx`)
Report: `experiments/cellpair/results_cellpair_harmonics/external_ccc_crc/REPORT.md` & `BENCHMARK_SCHEMA.md`.

| Method | Spatial? | Pathway LOPO | Sender → Receiver LOPO (Rate) | Null Max (31 flips) | Reference Runtime | Reference `MaxRSS` |
|---|---|---|---|---|---|---|
| **SeedTopic (`mCLR`, matched 306k)** | Yes (`k = 6`) | `10 / 20` | **`101 / 860` (`11.74%`, `+62 / −39`)** | **`0 / 31`** | `34.8 min` (1 GPU, 153 ep) | `43.0 GB` (`0.35 GB` GPU) |
| **LIANA+ (`native` / `mCLR`)** | No | `8 / 19` · `11 / 20` | `87 / 2,260` (`3.85%`) · `47 / 2,389` (`1.97%`) | `7 / 31` · `0 / 31` | `1.9 min` (12 CPUs) | `< 16 GB` |
| **CellPhoneDB (`native` / `mCLR`)** | No | `6 / 20` · `2 / 20` | `0 / 7,034` (`0%`) · `22 / 7,916` (`0.28%`) | `0 / 31` · `0 / 31` | `2.2 min` (12 CPUs) | `< 16 GB` |
| **Raw L×R (`native` / `mCLR`, matched 306k)** | Yes (`k = 6`) | `7 / 20` · `6 / 20` | `1 / 860` (`0.12%`) · `0 / 860` (`0%`) | `2 / 31` · `2 / 31` | `1.1 min` (CPU) | `4.3 GB` |
| **CellChat v2 (`native` / `mCLR`)** | Yes (`22.2 µm`) | `6 / 19` · `4 / 20` | **`0 / 1,466` · `0 / 1,557` (`0%`)** | `0 / 31` · `0 / 31` | `7.7 min` (12 CPUs) | `14.7 GB` |
| **COMMOT (`native` / `mCLR`)** | Yes OT (`22.2 µm`) | `0 / 20` · `1 / 20` | **`0 / 7,744` · `0 / 7,885` (`0%`)** | `0 / 31` · `0 / 31` | `2h 18.6 min` (12 CPUs) | `111.2 GB` |

*(Stability check: matched 12-sample SeedTopic recovers **46 / 53 = 86.8%** of full 19-sample SeedTopic calls with 100% exact sign agreement.)*

### C. Multi-Cohort External CCC Benchmarks (`hcc_pd1`, `xenium_pf`, `finest_P2CRC`)
Reports: `experiments/cellpair/results_cellpair_harmonics/external_ccc_multicohort/{hcc_pd1,xenium_pf,finest_P2CRC}/REPORT.md`.

| Cohort | SeedTopic | Raw L×R | LIANA+ (`mCLR` / `nat`) | CellPhoneDB (`mCLR` / `nat`) | CellChat v2 (`mCLR` / `nat`) | COMMOT (`mCLR` / `nat`) |
|---|---|---|---|---|---|---|
| **`xenium_pf`** (1.11M cells, 35 pts, LOPO rate) | **`34.9%`** (`600/1720`, 49.3m, `11.7 GB`) | `22.8%` (`386/1692`) | `3.9%` / `8.0%` (`1.7m, 1.0 GB`) | `7.0%` / `15.1%` (`3.5m, 3.6 GB`) | `11.5%` / `13.9%` (`13.7m, 1.5 GB`) | `7.5%` / `7.0%` (`1h 49.9m, 82.1 GB`, `0/8` pw LOPO) |
| **`finest_P2CRC`** (100k spots, FineST 8 µm → GT *r*) | **`0.919`** (`+0.232`, ρ `0.763`) | `0.769` (`−0.058`) | `0.474` / `0.474` (`2.5m, 0.6 GB`) | `0.644` / `0.682` (`−0.106`, `2.2m, 1.0 GB`) | `0.735` / `0.735` (`12.0m, 1.2 GB`) | `0.634` / `0.783` (`52.8m, 85.7 GB`) |
| **`hcc_pd1`** (16k spots, 4 R vs 3 NR, pair BH) | `0` (`125` nom `p<0.05`, `7.9m`) | `77` (uncal) | `0` / `0` (`2.0m, 0.5 GB`) | `9` / `7` (null max `32–44`, `0.5m`) | `0` / `0` (`0.3m, 0.6 GB`) | `0` / `0` (`11.0m, 0.6 GB`) |

---

## 4. Step-by-Step Replication Pipeline

All commands are run from the repository root (copy `.env.example` to `.env` once to configure local paths; `.env` is gitignored and auto-loaded by Slurm/Python scripts):
```bash
cd /path/to/SeedTopic   # or source .env (see .env.example)
eval "$(micromamba shell hook -s bash)"
```

### Stage 0: Pre-Flight Unit Tests (Mandatory Before Compute Jobs)
```bash
micromamba activate seededntm
python -m pytest -q -p no:cacheprovider \
  experiments/cellpair/tests_ext/test_cellpair_harmonics_study.py \
  experiments/cellpair/tests_ext/test_cellpair_harmonics_unpaired.py \
  experiments/cellpair/tests_ext/test_finest_cellpair_study.py \
  experiments/cellpair/tests_ext/test_bench_ccc.py
```

### Stage 1: Raw Data Acquisition, Preprocessing & Spatial Edge Graphs
Skip if `experiments/cellpair/results_condition_study/edges/{crc_wtx,xenium_pf,hcc_pd1}/` and FineST tracks already exist on disk.

Public sources:
- **`crc_wtx`:** Crowell et al. (2025), *bioRxiv* `2025.06.23.660674`, Zenodo `15574384` (CosMx WTX human CRC).
- **`xenium_pf`:** GEO `GSE250346` (Vannan et al., 2025, 10x Xenium human pulmonary fibrosis).
- **`hcc_pd1`:** GEO `GSE238264` (Zhang et al., 2023, 10x Visium HCC anti-PD-1).
- **`finest_P2CRC`:** GEO `GSE280318` + 10x Genomics Human Colon Cancer Visium HD (`P2CRC`) + FineST.
- **Prior / Validation DBs:** CellChatDB v2 (Jin et al., *Nat Protoc* 2025) & NicheNet v2 (Browaeys et al., *Nat Methods* 2020).

```bash
# 1a. Download GEO cohorts (vhd_crc, hcc_pd1, xenium_pf)
bash experiments/cellpair/download_ccc_data.sh vhd_crc hcc_pd1 xenium_pf

# 1b. Convert Xenium PF RDS -> h5ad (if starting from raw GEO RDS)
micromamba activate cellchat
Rscript experiments/cellpair/convert_xenium_pf.R

# 1c. Standardize cohorts & build directed k=6 kNN spatial edge graphs + CellChatDB F1 seeds
micromamba activate seededntm
python experiments/cellpair/prepare_ccc_data.py
python experiments/cellpair/build_edges_ccc.py

# 1d. Prepare Visium HD 16um / FineST 8um / measured 8um tracks
python experiments/cellpair/prepare_finest_track.py
```

### Stage 2: Multi-Cohort SeedTopic + Harmonics + FineST Studies (Slurm GPU)
Submit the three self-contained Slurm GPU launchers (each runs pre-flight pytest, cleans its output directory, fits canonical SeedTopic on `cuda:0`, runs Harmonics in `harmonics` env, and writes `REPORT.md` + `summary.json`):
```bash
# 2a. Paired CRC (crc_wtx: 554k cells, 3.33M edges; ~57 min total on 1 GPU)
sbatch experiments/cellpair/submit_cellpair_harmonics.sbatch

# 2b. Unpaired cohorts (hcc_pd1 + xenium_pf: 1.11M cells, 6.67M edges; ~1.1 h total on 1 GPU)
sbatch experiments/cellpair/submit_cellpair_harmonics_unpaired.sbatch

# 2c. Visium HD Super-Resolution (finest_P2CRC: 100k spots; ~30 min on 1 GPU)
sbatch experiments/cellpair/submit_finest_cellpair.sbatch
```

### Stage 3: External CCC Baselines on Paired CRC (`real_crc_wtx`, 306,478 cells, Slurm CPU)
Exports the tool-neutral 12-sample cache (`bench_ccc_cache/real_crc_wtx`, 6 paired `REF + CRC` patients, 306,478 cells, 1,824,338 edges, `contact_range = 22.23 µm`) and runs `LIANA+`, `CellPhoneDB`, `COMMOT`, and `CellChat v2` in their respective environments (~2h 34m total on 24 CPUs, dominated by COMMOT's 2h 18.6m):
```bash
sbatch experiments/cellpair/submit_external_ccc_crc.sbatch
```

### Stage 4: Strict Matched 12-Sample (`306,478`-cell) SeedTopic + Raw L×R Benchmark (Slurm GPU)
Run **after** Stage 3's `--export` step has created `bench_ccc_cache/real_crc_wtx`. Runs Raw L×R (`--model-free`) and canonical SeedTopic (`--seedtopic --device cuda:0`) in separate `/usr/bin/time -v` processes on the exact same 306,478-cell cache (~36 min total on 1 GPU), then runs unified 6-method evaluation:
```bash
# 4a. Submit matched SeedTopic + Raw LxR benchmark (isolated runtime & MaxRSS)
sbatch experiments/cellpair/submit_matched_crc_benchmark.sbatch

# 4b. After BOTH Stage 3 and Stage 4a complete, run unified 6-method evaluation + 31-flip calibration:
micromamba activate seededntm
python experiments/cellpair/external_ccc_crc_benchmark.py --evaluate
# 4c. Multi-cohort external CCC benchmarks on hcc_pd1, finest_P2CRC, and xenium_pf (4 parallel Slurm CPU jobs):
sbatch experiments/cellpair/submit_ext_ccc_hcc.sbatch
sbatch experiments/cellpair/submit_ext_ccc_finest.sbatch
sbatch experiments/cellpair/submit_ext_ccc_xenium_pf.sbatch
sbatch experiments/cellpair/submit_ext_commot_xenium_pf.sbatch
```

### Stage 5: Publication Figures & 21-Slide PI PowerPoint Deck
Run after Stages 2, 3, and 4 complete:
```bash
micromamba activate seededntm

# 5a. Generate all 8 publication figures -> results_cellpair_harmonics/pi_figures/pi_fig{1..8}_*.png
python experiments/cellpair/plot_pi_figures.py
python experiments/cellpair/plot_pi_umap.py
python experiments/cellpair/plot_pi_external_ccc.py
python experiments/cellpair/plot_pi_multicohort_ext.py

# 5b. Build 21-slide native PowerPoint deck -> results_cellpair_harmonics/SeedTopic_CellPair_CCC_PI_Deck.pptx
python experiments/cellpair/build_pi_pptx.py

# 5c. Verify 21/21 slides have Speaker Notes
python -c "
from pptx import Presentation
prs = Presentation('experiments/cellpair/results_cellpair_harmonics/SeedTopic_CellPair_CCC_PI_Deck.pptx')
assert len(prs.slides) == 21
assert all(s.has_notes_slide and s.notes_slide.notes_text_frame.text.strip() for s in prs.slides)
print('VERIFIED: 21/21 slides with Speaker Notes')
"
```

---

## 5. Complete Code & Artifact Inventory

### Core Library Modules (under `experiments/cellpair/`)
- `seedtopic_ccc.py` — Canonical SeedTopic wrapper, `CANONICAL` hyperparameter dict, `edge_documents()`, `check_seeds()`, `topic_prior()`.
- `lr_db.py` — CellChatDB v2 ligand–receptor database parser, pathway seed builder, and mandatory seed-collapse validator.
- `ccc_ext.py`, `ccc_ext_real.py`, `explore_twosided.py`, `condition_study.py` — Edge scoring (`seedtopic_pair_scores`, `mf_edge_scores`), `MAX_TRAIN_DOCS = 1,000,000`, normalization, and real-tissue utilities.
- `nichenet_targets.py`, `crc_response_topic_study.py` — Strictly non-LR NicheNet v2 downstream target scoring.
- `run_directions_real.py`, `ccc_directions.py`, `build_edges_ccc.py`, `prepare_ccc_data.py`, `prepare_finest_track.py` — Data loading, spatial kNN graph construction, and FineST track prep.

### Experiment Runners & Slurm Launchers (under `experiments/cellpair/`)
- `cellpair_harmonics_study.py` + `submit_cellpair_harmonics.sbatch` — Paired CRC (`crc_wtx`) SeedTopic + Harmonics + NicheNet v2.
- `cellpair_harmonics_unpaired.py` + `submit_cellpair_harmonics_unpaired.sbatch` — Unpaired `hcc_pd1` & `xenium_pf` SeedTopic + Harmonics.
- `finest_cellpair_study.py` + `submit_finest_cellpair.sbatch` — Visium HD `P2CRC` 16 µm vs FineST 8 µm vs measured 8 µm GT.
- `bench_ccc_export.py`, `bench_ccc_tools.py`, `bench_ccc_cellchat.R` — Tool-neutral exporter & runners for `LIANA+`, `CellPhoneDB`, `COMMOT`, and `CellChat v2`.
- `external_ccc_crc_benchmark.py` + `submit_external_ccc_crc.sbatch` — End-to-end 6-method paired CRC benchmark + 31-flip paired sign-flip null calibration.
- `run_matched_crc_benchmark.py` + `submit_matched_crc_benchmark.sbatch` — Strict matched 12-sample (306k-cell) isolated SeedTopic & Raw L×R benchmark.
- `external_ccc_multicohort.py` + `submit_ext_ccc_{hcc,finest,xenium_pf}.sbatch` + `submit_ext_commot_xenium_pf.sbatch` — Multi-cohort 6-method external CCC benchmarks & null calibration on `hcc_pd1`, `finest_P2CRC`, and `xenium_pf`.

### Plotting, Presentation & Result Summaries
- `plot_pi_figures.py`, `plot_pi_umap.py`, `plot_pi_external_ccc.py`, `plot_pi_multicohort_ext.py`, `build_pi_pptx.py`
- Tracked lightweight results: `results_cellpair_harmonics/{crc_wtx,hcc_pd1,xenium_pf,finest_P2CRC,external_ccc_crc}/{REPORT.md,summary.json,BENCHMARK_SCHEMA.md,*.csv}`, `results_cellpair_harmonics/external_ccc_multicohort/{hcc_pd1,xenium_pf,finest_P2CRC}/{REPORT.md,*.csv}`, `bench_ccc_scores/real_crc_wtx/{seedtopic_matched,model_free_matched}/metrics.json`, `results_cellpair_harmonics/pi_figures/pi_fig{1..9}_*.png`, and `results_cellpair_harmonics/SeedTopic_CellPair_CCC_PI_Deck.pptx` (26 slides: 19 main slides + 7 appendices including Reviewer Q&A 1/3–3/3 on K/S selection, matched-860 / MIN_PAIR_EDGES=50, and 101/860 call verification).
- **Excluded from git (regenerated by Stages 1–4):** large binary arrays (`data/raw/`, `bench_ccc_cache/`, `bench_ccc_scores/*/native.npz`, `results_cellpair_harmonics/*/profiles.npz`, Slurm logs).

---

## 6. Known Pitfalls & Lessons Learned (For Future Agents)

1. **Dense `L` and `R` for `seedtopic_pair_scores`:** `seedtopic_ccc.edge_documents()` calls `np.concatenate([L[src], R[dst]], axis=1)` and requires dense `np.ndarray` (`float32`), **not** `scipy.sparse.csr_matrix`.
2. **Feature prefix convention:** `bench_ccc_cache/real_crc_wtx` uses `L.<unit>` / `R.<unit>` (avoiding `:` and `_` for R/Python external tools), whereas `seedtopic_ccc.check_seeds()` requires `L:<unit>` / `R:<unit>` to validate non-collapse across both ligands and receptors (`run_matched_crc_benchmark.py` maps `.` → `:` automatically).
3. **CellChat v2 `NA` contact probability:** In `bench_ccc_cellchat.R`, cell-type pairs with 0 physical contacts within `contact.range = 22.23 µm` produce `NA` in `netP$prob` under `contact.dependent=TRUE`; these **must** be converted to `0` (fixed in commit `c2c9b82`), otherwise `R` propagates `NA` across pathways.
4. **Always index topic columns by `info['topic_index']`:** Never rely on Python dict iteration order when mapping seed JSON entries to matrix columns.
5. **Runtime & memory isolation:** When comparing compute cost across methods, run each method in its own `/usr/bin/time -v` process on the exact same `bench_ccc_cache/real_crc_wtx` input (as in `submit_matched_crc_benchmark.sbatch`).

---

## 7. Ground-Truth Spatial CCC & Communication-Niche Simulation Suite

### 7.1 How Simulated Datasets Are Constructed & Biological Soundness

Each simulated dataset is generated deterministically by `experiments/cellpair/sim_gt_generator.py` (illustrated in `results_sim_gt/fig_sim_workflow_toy.png`, built by `plot_sim_toy_workflow.py`):

1. **Tissue Geometry & Cell Types (per replicate):**
   - 6 paired patients × (1 Control + 1 Case slice) = **12 slices**, 2,000 cells/slice in a `1000 × 1000 µm` square (**24,000 cells**).
   - `K = 6` cell types (`Epi` 30%, `Fib` 20%, `Endo` 12%, `Mac` 15%, `Tcell` 13%, `Bcell` 10%) arranged in **30 contiguous Voronoi patches** to mimic tissue domains, with **15% random cell-type mixing** to simulate infiltration.
   - Within each slice, every cell connects to its `k = 6` nearest neighbors (**144,000 directed edges** `i → j`).
2. **Pathways & Background Genes:**
   - **16 pathways (`PW00`–`PW15`)**, each with 4–6 cognate LR pairs (73 pairs, 41 ligands, 37 receptors) and cell-type-specific sender/receiver expression (`~12×` above baseline). Every odd pathway shares 1 receptor with the preceding even pathway (**8 shared receptors**, ~10% overlap) to reflect CellChatDB receptor sharing.
   - **300 non-LR background genes** (25 markers/type, `~6×` boosted) carry ~97% of each cell's UMI count (`~1,500` UMIs/cell at 1× depth), so library-size normalization behaves like real spatial transcriptomics.
3. **Negative-Binomial Count Model:**
   - Expected count $\mu_{i,g} = \text{depth}_i \cdot \text{base\_rate}_{k,g} \cdot \exp(\text{patient}_{u,g} + \text{slice}_{s,g}) \cdot \text{planted\_mult}_{i,g}$, with shared patient effects $\mathcal{N}(0, 0.2)$ across paired Control/Case slices, slice variation $\mathcal{N}(0, 0.1)$, log-normal cell depth heterogeneity, and NB dispersion `size = 5`.
4. **Scenario-Specific Ground-Truth Planting (Case slices only):**
   - **Pillar 1 (Calibration & Recovery):** `null` (1×), `depth_shift` (`2.5×` Case depth), `comp_shift` (`2×` `Epi` proportion), `closure_trap` (`PW04`/`PW11` unshared genes `8×` tissue-wide, other 14 pathways strictly `1×`), `planted_2pw_med` (`PW02`/`PW07` `4×` on 70% of physically contacting sender–receiver pairs), `planted_4pw_mixed` (`2` up + `2` down contact-planted).
   - **Pillar 2 (Communication Niches):** Case slices share the **exact same cell coordinates and cell types** as Control (`niche_null`: no change; `niche_pure_comm`: random 25% circular disk activates `PW05`/`PW12` `6×`; `niche_comm_plus_noise`: same disk at `0.3×` depth + 20% out-of-disk spillover).
   - **Pillar 3 (Sparsity & Panel Dropout):** Uses `planted_2pw_med` truth under `sparse_03x` / `sparse_01x` (`0.3×` / `0.1×` depth) and `gene_drop_30` / `gene_drop_50` (30% / ~44% LR genes removed panel-wide while keeping ≥1 complete pair and ≥3 seed genes per pathway).

**Biological Realism vs. Idealized Scope (Reviewer-Safe Framing):**
- *Follows spatial patterns & biology:* contiguous cell-type domains with 15% infiltration, contact-dependent LR activation on physically adjacent cells, paired multi-patient NB counts with library-size heterogeneity and background marker genes, receptor sharing across pathways, and Visium HD 8 µm / Xenium sparsity & panel dropout.
- *Intentionally idealized:* square Voronoi geometry (not real segmented histology), independent gene sampling given cell type/patient/slice (no downstream regulatory cascades), and deliberate stress-test ablations (identical Control/Case layouts in Pillar 2; uniform 8× surge in `closure_trap`) designed to isolate specific statistical failure modes rather than literal disease states.
- *Fairness & governance:* All 6 CCC methods (`SeedTopic`, `Model-free L×R`, `CellChat v2`, `COMMOT`, `CellPhoneDB`, `LIANA+`) receive identical `bench_ccc_export` caches (MD5-verified); canonical SeedTopic hyperparameters are immutable (`n_epochs = 800`); pass/fail thresholds are pre-registered in `summarize_sim_gt.py` with seed-major `--futility` stopping and `18/18` passing pre-flight unit tests (`tests_ext/test_sim_gt.py`).

### 7.2 Completed Results & Audit Trail

- **v1 Run (Slurm job `6059040`, commit `e7409c4`, backed up in `_backups/sim_gt_v1_p2p3_complete/`):**
  - **Pillar 2 (Communication Niches, 5/5 seeds — PASS):** With identical cell-type layouts in Control and Case, `SeedTopic + Harmonics` achieved `0.000` false CSN fraction on `niche_null` and `F1 = 0.924 ± 0.029`, `Recall = 0.995 ± 0.005`, `AMI = 0.426`, `ARI = 0.254`, `6/6` patient replication on `niche_pure_comm`, whereas `Raw Harmonics (celltype_only)` failed completely (`F1 = 0.008 ± 0.018`). Under `0.3×` depth + `20%` spillover (`niche_comm_plus_noise`), `SeedTopic + Harmonics` avoided `Model-free + Harmonics`'s over-expansion (`csn_cell_frac = 0.360` vs `0.554`, `ARI = 0.087` vs `0.044`, `0.4` vs `1.2` false CSNs).
  - **Pillar 3 (Sparsity & Gene-Panel Dropout, 5/5 seeds — PASS):** `seedtopic_mclr` passed all 4 pre-registered criteria (`sparse_03x`: Power `1.000`, FDP `0.067`; `gene_drop_30`: Power `1.000`, FDP `0.000`; `srp_auprc = 0.950–1.000`). At extreme `0.1×` sparsity (`sparse_01x`), SeedTopic's multi-gene topic denoising led edge-level recovery (`edge_auroc = 0.703` vs `model_free` `0.626` and `COMMOT` `0.622`). Under 30%–50% panel dropout, `LIANA+` (`0.000` power), `CellChat` (`0.000–0.200` power, `0.57–0.60` FDP), and `COMMOT` (`0.200–0.400` power) degraded sharply while `seedtopic_mclr` / `seedtopic_mclr_z` remained calibrated (`0.000–0.133` FDP, `0.900–1.000` power).
  - **Pillar 1 (v1 stopped for futility after seed 0, recorded in commit `3b5aa01`):** Root-cause diagnosis identified (1) posterior temperature sharpening under 2.5× `depth_shift` (`MAD(Case)/MAD(Control) = 1.248`, `r = +0.593, p = 0.016`), which additive `mCLR` alone cannot cancel; and (2) a shared-receptor leak in `closure_trap` (`PW04`/`PW11` shared receptors with `PW05`/`PW10`, causing even non-compositional `model_free` to hit `FDP = 0.60`) plus cell-type-coupled closure heterogeneity.
- **v2 Pillar 1 Run & Futility Stop (commit `fd31165`, Slurm job `6060623`, 35m41s, archived in `_backups/sim_gt_v2_p1_partial_6runs/`):**
  - `seedtopic_mclr_z` fixed `depth_shift` (`0` calls, `FDP = 0.000`), and both `seedtopic_mclr` and `seedtopic_mclr_z` passed seed 0 on `null` (`0.000` FDP), `comp_shift` (`0.000` FDP — where `COMMOT` and `CellPhoneDB` failed with `FDP = 1.000`), `planted_2pw_med` (`Power = 1.000, FDP = 0.000, AUROC = 1.000`), and `planted_4pw_mixed` (`FDP = 0.000`).
  - Pillar 1 stopped for futility after seed 0 solely on `closure_trap` (`Power = 1.000, AUROC = 1.000, AUPRC = 1.000`, but `10` calls → `FDP = 0.800`, 5-seed best-reachable mean `0.160 > 0.10`): under an 8× tissue-wide surge of 2 pathways (`logFC = +1.29, +2.30`), small residual shifts (`−0.17` to `+0.08`) on non-planted pathways crossed `BH q < 0.05` against an exact zero-null test.
- **Universal Default Verification on Real Cohorts (`check_mclr_z_and_lfc_real.py`, commit `8e0293b`):**
  - Testing `seedtopic_mclr_z` on saved real-cohort score tensors showed that dividing by per-pair `MAD(O)` collapses Paired CRC pair-level LOPO calls from `101 → 0 / 860` and reduces Xenium PF cell-profile calls by 25% (`203 → 152`).
  - Testing fixed `|logFC|` cutoffs (`0.05–0.25`) in the hypothesis test showed they wipe out sparse-depth power (`sparse_03x`: `1.00 → 0.10 → 0.00`; `sparse_01x`: `0.90 → 0.00`) because Dirichlet shrinkage (`base_alpha = 199`) scales `logFC` magnitude with sequencing depth.
  - **Final Universal Default (unchanged benchmark performance):** Keep **`seedtopic_mclr` + patient-level EB moderated t-test + BH `q < 0.05` + LOPO** with **no hard `|logFC|` cutoff** in the hypothesis test, paired with **mandatory `logFC` reporting and `|logFC|` ranking** (the DESeq2/limma two-step standard). Document the two scope boundaries transparently: (1) `>2×` Case/Control depth imbalance and (2) `8×` tissue-wide compositional surges where `mCLR` keeps ranking exact (`AUROC = 1.000`) while small residual shifts require `logFC` inspection.

### 7.3 Status & Completed Artifacts

1. **Pillars 2 & 3 (5/5 seeds each) are complete and PASS** (`results_sim_gt/STAGE1.md`, `verdicts.csv`, `fig_sim_p2_niches.png`, `fig_sim_p3_sparsity.png`; backed up in `_backups/sim_gt_v1_p2p3_complete/`).
2. **Pillar 1 v2 partial runs (seed 0, 6 scenarios) are archived** in `_backups/sim_gt_v2_p1_partial_6runs/` with revision logs in `submit_sim_gt.sbatch`.
3. **All real-cohort benchmarks (CRC, PF, HCC, Visium HD FineST) remain 100% unchanged** under canonical `seedtopic_mclr`, with post-hoc reviewer verification scripts (`check_crc_matched860.py`, `check_mclr_z_and_lfc_real.py`) and the 26-slide PI deck (`SeedTopic_CellPair_CCC_PI_Deck.pptx`) complete.

### 7.4 Supplementary Note: Definition of `K`, `S`, and Top-20 Pathway Selection

- **Notation:** In CCC benchmarks, `K` = number of SeedTopic signaling pathway topics per directed edge ($\theta_{ij} \in \Delta^{K-1}$), and `S` = number of annotated cell types (yielding $S \times S \times K$ sender–receiver–pathway combinations).
- **Deterministic selection (`lr_db.pathway_seeds`):** Pathways in CellChatDB v2 are kept only if they have $\ge 1$ measured ligand, $\ge 1$ measured receptor, and $\ge 3$ total LR units (anti-collapse check), then ranked by total measured LR expression to take the top `n_topics = 20` on whole-transcriptome platforms (`crc_wtx`: `K=20, S=20`; `hcc_pd1`: `K=20, S=7`), or all eligible pathways on smaller/shared panels (`xenium_pf`: `K=8, S=47`; `finest_P2CRC`: `K=13, S=22`; `sim_gt`: `K=16, S=6`).
- **Soundness & caveat:** Taking `top 20` is sound for unsupervised whole-transcriptome benchmarking because spatial LR expression is strongly long-tailed (avoiding near-zero collapsed topics), ensures all 6 methods are benchmarked on identical pathways, and gives `mCLR` a stable median reference. The trade-off is that tissue-wide UMI ranking can miss rare, spatially localized low-abundance pathways (e.g., niche cytokines or immune checkpoints); `K = 20` is a default, not an architectural limit—users can raise `n_topics` or append curated pathways passing the $\ge 3$ LR unit check.
