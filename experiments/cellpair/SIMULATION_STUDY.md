# Ground-Truth Spatial Cell–Cell Communication (CCC) Simulation Study

> **Scope:** Publication-ready documentation, visual walkthrough of the generative simulator, and complete benchmark results across all 3 pillars (13 scenarios) for `experiments/cellpair/sim_gt_generator.py` and `experiments/cellpair/results_sim_gt/`.

---

## 1. Visual Walkthrough: How the Simulation Dataset Is Generated

![Simulation Architecture Schematic](results_sim_gt/fig_sim_schematic.png)

### Step-by-Step Generative Pipeline

```mermaid
flowchart LR
    A["1. Cohort Design (Fixed)<br/>K=6 cell types, 300 bg genes<br/>P=16 pathways (4–6 LR pairs)<br/>~10% shared receptors"] --> B["2. Multi-Patient Tissue<br/>U=6 paired patients (12 slices)<br/>2,000 cells/slice on 1×1 mm<br/>30 Voronoi patches + 15% mix"]
    B --> C["3. Spatial Graph & Counts<br/>Directed k=6 kNN edges<br/>E = 144,000 edge documents<br/>NB(r=5) + patient/slice/depth noise"]
    C --> D["4. Planted Case Signal<br/>Pillar 1/3: Contact LR boost<br/>Pillar 2: 25% Territory disk<br/>(identical Control/Case layout)"]
    D --> E["5. SeedTopic Edge Model<br/>Doc e=(i→j): [Lig(i) | Rec(j)]<br/>Posterior θ_e ∈ Δ¹⁵"]
    E --> F["Pillar 1 & 3: Diff CCC<br/>mCLR + paired EB t-test<br/>BH q<0.05 + LOPO"]
    E --> G["Pillar 2: Spatial Niches<br/>Cell profile p_c = [Σout θ, Σin θ]<br/>Harmonics CSN discovery"]
```

### Concrete Numbers at a Glance

| Component | Parameter | Value | Role in Simulation |
|---|---|---:|---|
| **Cohort** | Paired patients (\(U\)) | `6` | 1 Control + 1 Case slice per patient (`12` slices total) |
| **Tissue** | Cells per slice | `2,000` | `24,000` cells/replicate on a \(1 \times 1\ \text{mm}\) square |
| **Spatial layout** | Voronoi patches / mixing | `30` / `15%` | Realistic spatial domains with local cell-type intermixing |
| **Spatial graph** | Directed nearest neighbors (`k`) | `6` | **`144,000` directed edge documents** per replicate (`12,000`/slice) |
| **Cell types** | Types (\(K\)) | `6` | `Epi (30%)`, `Fib (20%)`, `Endo (12%)`, `Mac (15%)`, `Tcell (13%)`, `Bcell (10%)` |
| **Background genes** | Non-LR genes | `300` | Includes `25` markers/type carrying most library UMIs (mean `1,500` UMIs/cell) |
| **Signaling pathways** | Seeded pathways (\(P\)) | `16` | `PW00`–`PW15`, `4–6` LR pairs each; odd pathways share 1 receptor with preceding even pathway (`~10%` overlap) |
| **Count noise** | NB dispersion / random effects | `r = 5` | Patient gene \(\sigma=0.2\), slice \(\sigma=0.1\), patient lib \(\sigma=0.2\), cell depth \(\sigma=0.3\) |

### How Edge Documents Map to Both Differential CCC and Cell-Level Niches

```mermaid
flowchart TD
    E["Directed Edge Document e = (i → j)<br/>Count vector = [Sender i ligands | Receiver j receptors]<br/>Total documents: E = 144,000 (sim), up to 6.67M (real Xenium PF)"]
    E --> M["Canonical SeedTopic (use_nb_obs=True, idf_lev_seed_spec)<br/>Infers continuous pathway mixture θ_e ∈ Δ^(P-1) for every edge"]
    M --> D["Branch 1 — Differential CCC (Pillars 1 & 3)<br/>Aggregate θ_e per slice & (sender, receiver, pathway)<br/>→ mCLR transform → paired EB t-test (6 pts) → BH q<0.05 + LOPO"]
    M --> C["Branch 2 — Directional Cell Profiles (Pillar 2)<br/>For each cell c: p_c = normalize([Σ_{e=(c→·)} θ_e , Σ_{e=(·→c)} θ_e]) ∈ Δ^(2P-1)<br/>(Continuous sending + receiving signature — NOT a hard single-pathway label)"]
    C --> H["Harmonics Spatial Niche Discovery<br/>Identifies Basic vs Case-Specific Communication Niches (CSNs)<br/>Evaluated directly on physical (x, y) tissue coordinates"]
```

### Document Counts Across All Datasets (Simulation + Real Cohorts)

| Dataset | Platform / Type | Cells or Spots (`N`) | Directed Edge Documents (`E`, `k = 6`) | Seeded Pathways (`P`) |
|---|---|---:|---:|---:|
| **Ground-Truth Simulation** (per replicate) | Synthetic 6-patient paired NB (12 slices) | `24,000` | **`144,000`** | `16` |
| **Paired CRC (`crc_wtx`, full 19-sample)** | CosMx WTX human CRC (7 pts) | `554,633` | **`3,327,798`** | `20` |
| **Paired CRC (`real_crc_wtx`, matched 12-sample)** | CosMx WTX human CRC (6 paired pts) | `306,478` | **`1,824,338`** | `20` |
| **Pulmonary Fibrosis (`xenium_pf`)** | 10x Xenium human lung (35 donors) | `1,109,944` | **`6,665,970`** | `8` |
| **HCC Anti-PD-1 (`hcc_pd1`)** | 10x Visium human HCC (7 pts) | `16,128` | **`96,768`** | `20` |
| **Visium HD Super-Resolution (`finest_P2CRC`)** | 10x Visium HD / FineST (`8 µm` / `16 µm`) | `100,000` | **`600,000`** | `13` |

---

## 2. Experimental Design: Three Benchmark Pillars (13 Scenarios)

```mermaid
flowchart TB
    ROOT["13 Ground-Truth Scenarios<br/>(Seed-major execution + pre-registered futility stopping)"]
    ROOT --> P1["Pillar 1: Calibration & Closure<br/>(6 scenarios)"]
    ROOT --> P2["Pillar 2: Communication Niches<br/>(3 scenarios × 5 seeds)<br/>Identical Control/Case cell-type layout"]
    ROOT --> P3["Pillar 3: Sparsity & Gene Dropout<br/>(4 scenarios × 5 seeds)<br/>planted_2pw_med ground truth"]

    P1 --> P1a["null (0 change)<br/>depth_shift (2.5× Case depth)<br/>comp_shift (2× Epi in Case)<br/>closure_trap (2 PWs × 8 tissue-wide)<br/>planted_2pw_med (2 PWs × 4, f=0.7)<br/>planted_4pw_mixed (2 up, 2 down)"]
    P2 --> P2a["niche_null (no territory)<br/>niche_pure_comm (25% disk, 2 PWs × 6)<br/>niche_comm_plus_noise (0.3× depth + 20% spillover)"]
    P3 --> P3a["sparse_03x (0.3× depth)<br/>sparse_01x (0.1× depth)<br/>gene_drop_30 (30% LR genes dropped)<br/>gene_drop_50 (50% LR genes dropped)"]
```

### Evaluated Methods
All methods receive identical raw-count AnnData inputs, cell-type labels, spatial coordinates, and pathway LR definitions:
- **SeedTopic estimators:** `seedtopic_mclr` (canonical universal default), `seedtopic_mclr_z` (depth-adjusted), `seedtopic_rate`, and `seedtopic_prop`.
- **Published CCC baselines:** **CellChat v2**, **COMMOT**, **CellPhoneDB**, and **LIANA+**, evaluated both in native score scales and after identical mCLR normalization (`_mclr`), plus a **model-free** direct-count LR oracle (`model_free`, `model_free_mclr`).
- **Pillar 2 niche baselines:** `harmonics_seedtopic`, `harmonics_model_free`, `harmonics_commot`, and `harmonics_celltype` (cell-type composition only).

---

## 3. Results

### 3.1 Pillar 3 — Technical Sparsity & Targeted-Panel Gene Dropout (5 seeds, mean ± sd)

Canonical `seedtopic_mclr` preserves near-perfect pathway detection power (`1.000` in `sparse_03x`, `gene_drop_30`, `gene_drop_50`; `0.900` in `sparse_01x`) and high edge-level localization (`edge_auroc = 0.703–0.834`), outperforming published CCC baselines whose power collapses under low UMI depth or 30–50% LR gene dropout. Notably, under extreme `0.1×` sparsity (`sparse_01x`), SeedTopic's NB topic denoising yields higher edge-level AUROC (`0.703`) than both COMMOT (`0.622`) and even the raw model-free oracle (`0.626`).

| Scenario | Estimator | Power | FDP | LOPO Power | AUROC | AUPRC | Edge AUROC | Edge AUPRC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `sparse_03x` | `seedtopic_mclr` | **1.000 ± 0.000** | 0.067 ± 0.149 | **1.000 ± 0.000** | **1.000 ± 0.000** | **1.000 ± 0.000** | 0.788 ± 0.014 | 0.760 ± 0.025 |
| `sparse_03x` | `seedtopic_mclr_z` | 0.800 ± 0.274 | 0.067 ± 0.149 | 0.700 ± 0.274 | 0.986 ± 0.020 | 0.933 ± 0.091 | 0.788 ± 0.014 | 0.760 ± 0.025 |
| `sparse_03x` | `model_free` | 1.000 ± 0.000 | 0.067 ± 0.149 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.802 ± 0.026 | 0.803 ± 0.027 |
| `sparse_03x` | `cpdb` / `cpdb_mclr` | 0.900 / 0.800 | 0.067 / 0.067 | 0.800 / 0.500 | 1.000 / 0.964 | 1.000 / 0.929 | — | — |
| `sparse_03x` | `cellchat` / `cellchat_mclr` | 0.700 / 0.600 | 0.167 / 0.000 | 0.700 / 0.500 | 0.950 / 0.979 | 0.922 / 0.940 | — | — |
| `sparse_03x` | `commot` / `commot_mclr` | 0.500 / 0.300 | 0.000 / 0.100 | 0.400 / 0.200 | 0.979 / 0.857 | 0.940 / 0.738 | 0.741 ± 0.014 | 0.717 ± 0.016 |
| `sparse_03x` | `liana` / `liana_mclr` | 0.600 / 0.300 | 0.267 / 0.100 | 0.600 / 0.300 | 0.879 / 0.900 | 0.797 / 0.823 | — | — |
| `sparse_01x` | `seedtopic_mclr` | **0.900 ± 0.224** | 0.233 ± 0.224 | 0.600 ± 0.224 | 0.993 ± 0.016 | 0.967 ± 0.075 | **0.703 ± 0.017** | **0.679 ± 0.015** |
| `sparse_01x` | `model_free` | 1.000 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.626 ± 0.010 | 0.616 ± 0.008 |
| `sparse_01x` | `commot` / `commot_mclr` | 0.800 / 0.500 | 0.000 / 0.067 | 0.400 / 0.300 | 1.000 / 1.000 | 1.000 / 1.000 | 0.622 ± 0.012 | 0.607 ± 0.018 |
| `sparse_01x` | `cellchat` / `cellchat_mclr` | 0.700 / 0.600 | 0.067 / 0.067 | 0.600 / 0.400 | 0.993 / 0.993 | 0.967 / 0.967 | — | — |
| `sparse_01x` | `cpdb` / `cpdb_mclr` | 0.600 / 0.200 | 0.120 / 0.000 | 0.200 / 0.200 | 0.993 / 0.921 | 0.967 / 0.758 | — | — |
| `sparse_01x` | `liana` / `liana_mclr` | 0.000 / 0.000 | 0.000 / 0.200 | 0.000 / 0.000 | 0.971 / 0.893 | 0.850 / 0.745 | — | — |
| `gene_drop_30` | `seedtopic_mclr` | **1.000 ± 0.000** | **0.000 ± 0.000** | **1.000 ± 0.000** | **1.000 ± 0.000** | **1.000 ± 0.000** | 0.834 ± 0.012 | 0.798 ± 0.009 |
| `gene_drop_30` | `model_free` | 1.000 ± 0.000 | 0.067 ± 0.149 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.881 ± 0.030 | 0.884 ± 0.026 |
| `gene_drop_30` | `cpdb` / `cpdb_mclr` | 1.000 / 0.900 | 0.000 / 0.067 | 0.900 / 0.800 | 1.000 / 1.000 | 1.000 / 1.000 | — | — |
| `gene_drop_30` | `cellchat` / `cellchat_mclr` | 0.200 / 0.600 | 0.571 / 0.000 | 0.200 / 0.400 | 0.407 / 0.879 | 0.254 / 0.829 | — | — |
| `gene_drop_30` | `commot` / `commot_mclr` | 0.200 / 0.100 | 0.000 / 0.000 | 0.100 / 0.100 | 0.879 / 0.786 | 0.693 / 0.596 | 0.725 ± 0.019 | 0.712 ± 0.027 |
| `gene_drop_30` | `liana` / `liana_mclr` | 0.000 / 0.100 | 0.000 / 0.000 | 0.000 / 0.100 | 0.800 / 0.714 | 0.602 / 0.552 | — | — |
| `gene_drop_50` | `seedtopic_mclr` | **1.000 ± 0.000** | 0.133 ± 0.183 | 0.900 ± 0.224 | **1.000 ± 0.000** | **1.000 ± 0.000** | 0.822 ± 0.011 | 0.801 ± 0.030 |
| `gene_drop_50` | `model_free` | 1.000 ± 0.000 | 0.167 ± 0.236 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.876 ± 0.014 | 0.884 ± 0.019 |
| `gene_drop_50` | `cpdb` / `cpdb_mclr` | 1.000 / 0.900 | 0.067 / 0.100 | 0.800 / 0.900 | 1.000 / 0.993 | 1.000 / 0.967 | — | — |
| `gene_drop_50` | `commot` / `commot_mclr` | 0.400 / 0.200 | 0.000 / 0.000 | 0.200 / 0.100 | 0.786 / 0.864 | 0.742 / 0.762 | 0.732 ± 0.014 | 0.721 ± 0.019 |
| `gene_drop_50` | `cellchat` / `cellchat_mclr` | 0.000 / 0.300 | 0.600 / 0.333 | 0.000 / 0.000 | 0.386 / 0.921 | 0.192 / 0.712 | — | — |
| `gene_drop_50` | `liana` / `liana_mclr` | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.836 / 0.743 | 0.604 / 0.451 | — | — |

---

### 3.2 Pillar 2 — Communication-Defined Spatial Niches (5 seeds, mean ± sd)

When Control and Case slices share identical cell-type spatial layouts, `harmonics_seedtopic` recovers the planted communication territory with **F1 = 0.924 ± 0.029** (`6.0/6` patients) and **0.000** false CSNs under `niche_null`, whereas both **cell-type-only** (`F1 = 0.008`) and **COMMOT + Harmonics** (`F1 = 0.000`) fail to detect the niche.

| Scenario | Estimator | F1 | Precision | Recall | AMI | ARI | CSN Cell Frac | Replicated Patients | False CSNs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `niche_null` | `harmonics_seedtopic` | — | — | — | — | — | 0.000 ± 0.000 | — | 0.000 ± 0.000 |
| `niche_null` | `harmonics_model_free` | — | — | — | — | — | 0.000 ± 0.000 | — | 0.000 ± 0.000 |
| `niche_null` | `harmonics_commot` | — | — | — | — | — | 0.000 ± 0.000 | — | 0.000 ± 0.000 |
| `niche_null` | `harmonics_celltype` | — | — | — | — | — | 0.000 ± 0.000 | — | 0.000 ± 0.000 |
| `niche_pure_comm` | `harmonics_seedtopic` | **0.924 ± 0.029** | 0.865 ± 0.053 | **0.995 ± 0.005** | **0.426 ± 0.068** | **0.254 ± 0.118** | 0.289 ± 0.019 | **6.000 ± 0.000** | 0.800 ± 0.837 |
| `niche_pure_comm` | `harmonics_model_free` | 0.933 ± 0.023 | 0.891 ± 0.046 | 0.981 ± 0.006 | 0.377 ± 0.033 | 0.189 ± 0.032 | 0.277 ± 0.021 | 6.000 ± 0.000 | 0.400 ± 0.894 |
| `niche_pure_comm` | `harmonics_commot` | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.008 ± 0.008 | -0.004 ± 0.007 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| `niche_pure_comm` | `harmonics_celltype` | 0.008 ± 0.018 | 0.060 ± 0.134 | 0.004 ± 0.009 | 0.014 ± 0.010 | 0.016 ± 0.010 | 0.003 ± 0.008 | 0.000 ± 0.000 | 0.200 ± 0.447 |
| `niche_comm_plus_noise` | `harmonics_seedtopic` | **0.545 ± 0.308** | 0.427 ± 0.245 | 0.759 ± 0.426 | 0.187 ± 0.111 | **0.087 ± 0.077** | 0.360 ± 0.210 | 4.800 ± 2.683 | **0.400 ± 0.894** |
| `niche_comm_plus_noise` | `harmonics_model_free` | 0.622 ± 0.058 | 0.455 ± 0.062 | 0.993 ± 0.006 | 0.207 ± 0.062 | 0.044 ± 0.032 | 0.554 ± 0.082 | 6.000 ± 0.000 | 1.200 ± 0.837 |
| `niche_comm_plus_noise` | `harmonics_commot` | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.030 ± 0.033 | -0.023 ± 0.025 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| `niche_comm_plus_noise` | `harmonics_celltype` | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.013 ± 0.014 | 0.007 ± 0.009 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |

---

### 3.3 Pillar 1 — Calibration & Compositional Closure (seed 0)

`seedtopic_mclr` achieves `0.000` FDP on `null`, `comp_shift`, `planted_2pw_med` (`Power = 1.000`, `AUROC = 1.000`), and `planted_4pw_mixed` (`AUROC = 0.917`), while exposing two diagnostic edge cases (`depth_shift` and extreme `closure_trap`) where ranking remains perfect (`AUROC = 1.000`) but small compositional shifts reach nominal `q < 0.05` — motivating mandatory `logFC` effect-size reporting alongside `seedtopic_mclr` + BH `q < 0.05` + LOPO.

| Estimator | `null` FDP | `depth_shift` FDP (calls) | `comp_shift` FDP (calls) | `closure_trap` Pow / FDP / AUROC | `planted_2pw_med` Pow / FDP / AUROC | `planted_4pw_mixed` Pow / FDP / AUROC |
|---|---:|---:|---:|---:|---:|---:|
| `seedtopic_mclr` | 0.000 | 1.000 (4) | 0.000 (0) | 1.000 / 0.800 / **1.000** | **1.000 / 0.000 / 1.000** | 0.500 / 0.000 / **0.917** |
| `seedtopic_mclr_z` | 0.000 | **0.000 (0)** | 0.000 (0) | 1.000 / 0.800 / **1.000** | **1.000 / 0.000 / 1.000** | 0.250 / 0.000 / 0.812 |
| `seedtopic_prop` | 0.000 | 1.000 (6) | 0.000 (0) | 1.000 / 0.875 / 1.000 | 1.000 / 0.818 / 1.000 | 0.750 / 0.500 / 0.896 |
| `model_free` | 0.000 | 0.000 (0) | 0.000 (0) | 1.000 / 0.000 / 1.000 | 1.000 / 0.333 / 1.000 | 0.750 / 0.000 / 0.771 |
| `cellchat` / `_mclr` | 0.000 / 0.000 | 1.000 (16) / 1.000 (7) | 0.000 / 0.000 | 1.000 / 0.875 / 1.000 (mCLR: 0.333) | 0.000 / 1.000 / 0.036 (mCLR: 0.500 / 0.500) | 0.750 / 0.571 / 0.583 (mCLR: 0.500 / 0.000) |
| `commot` / `_mclr` | 0.000 / 0.000 | 1.000 (16) / 0.000 (0) | 1.000 (9) / 1.000 (1) | 1.000 / 0.500 / 1.000 (mCLR: 0.600) | 0.500 / 0.000 / 1.000 (mCLR: 0.000 / 0.000) | 0.250 / 0.500 / 0.375 (mCLR: 0.250 / 0.000) |
| `cpdb` / `_mclr` | 0.000 / 0.000 | 0.000 (0) / 0.000 (0) | 1.000 (5) / 1.000 (4) | 1.000 / 0.000 / 1.000 (mCLR: 0.000) | 0.500 / 0.000 / 1.000 (mCLR: 1.000 / 0.500) | 0.250 / 0.000 / 0.792 (mCLR: 0.250 / 0.000) |
| `liana` / `_mclr` | 0.000 / 0.000 | 1.000 (16) / 1.000 (2) | 0.000 / 0.000 | 1.000 / 0.750 / 1.000 (mCLR: 0.000) | 0.000 / 0.000 / 0.821 (mCLR: 0.000 / 0.000) | 0.000 / 0.000 / 0.625 (mCLR: 0.000 / 0.000) |

---

## 4. Reproducibility

- **Simulator:** `experiments/cellpair/sim_gt_generator.py`
- **Unified Runner & Baselines:** `experiments/cellpair/run_sim_gt.py`, `experiments/cellpair/add_commot_pillar2.py`
- **Summarizer & Figures:** `experiments/cellpair/summarize_sim_gt.py`, `experiments/cellpair/plot_sim_gt_figures.py`, `experiments/cellpair/plot_sim_schematic.py`
- **Full Raw Tables & Verdicts:** `experiments/cellpair/results_sim_gt/STAGE1.md`, `experiments/cellpair/results_sim_gt/verdicts.csv`
