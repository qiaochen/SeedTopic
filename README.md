# SeedTopic

**Knowledge-informed Negative Binomial neural topic modeling for spatial transcriptomics — unified across cell typing, spot deconvolution, spatial cell–cell communication (CCC), spatial gene programs, and intracellular signaling pathway activity.**

Unlike fully unsupervised topic models whose latent topics are difficult to align or interpret, **SeedTopic** incorporates domain prior knowledge through **topic seeds** (cell-type markers, ligand–receptor pathway pairs, MSigDB Hallmarks, or PROGENy target genes). The exact same canonical model architecture and hyperparameters power **four spatial biology tasks**:

1. **Spatial Cell Typing & Deconvolution** (reference-based topic-only: `log1p_mean` prior + gentle `sgcn=0.2`, `K` topics; reference-based hybrid `dslevel_entgate` blend: `log1p_mean` prior + `sgcn=0.2` + `K+3` unseeded topics; reference-free Leiden + LLM seeds: `log1p_mean` prior, `K` topics — defined in `DECONV_MODE_DEFAULTS` in `experiments/benchmark_fair/run_fair_benchmark.py`).
2. **Spatial Cell–Cell Communication (CCC)** by changing only the input document from a single cell to a **directed spatial cell pair** \(x_{ij} = [L_i ; R_j]\), driving both patient-replicated differential CCC (`seedtopic_mclr`) and communication-aware spatial niches (`Harmonics`).
3. **Spatial Gene Program Discovery (MSigDB Hallmarks)** using $K + 3$ topics (3 unseeded background topics), 1-hop per-slide $k=6$ SGCN input aggregation, parameter-free `bg_logit=auto`, and exposure-ready readout modes (`proportion`, `bg_normalized`, `auto`).
4. **Intracellular Signaling Pathway Activity (PROGENy 14 Pathways)** using the exact same universal $K + 3$ spatial formulation with zero pathway-specific tuning.

![SeedTopic](resources/SeedTopic.png)

---

## 1. Installation & Environment Setup

Using `micromamba` (replace `micromamba` with `conda` if preferred):

```bash
micromamba create -n seededntm python=3.11 -y
micromamba activate seededntm
micromamba install -c conda-forge gxx_linux-64 gcc_linux-64 pyproj cmake hdf5 pyarrow matplotlib-inline ipython -y

git clone https://github.com/qiaochen/SeedTopic.git
cd SeedTopic
pip install .

# Optional: configure local cluster/data paths (gitignored; never commit .env)
cp .env.example .env   # edit SEEDTOPIC_ROOT and any optional local paths
```

---

## 2. Worked Example 1: Spatial Cell Typing & Deconvolution (Python)

### Input Format
- **`spatial_adata.h5ad`:** `AnnData` with **raw integer counts** in `.X` (`n_cells × n_genes`) and spatial coordinates in `.obsm["spatial"]`.
- **`seeds.json`:** Dictionary mapping each topic (cell type) to its `topic_index` (`0..K-1`) and seed marker `features` (all seed genes must exist in `adata.var_names`):

```json
{
  "B":          {"topic_index": 0, "features": ["MS4A1", "CD79A", "CD79B", "..."]},
  "Fibroblast": {"topic_index": 1, "features": ["COL1A1", "COL1A2", "DCN", "..."]},
  "T":          {"topic_index": 2, "features": ["CD3D", "CD3E", "TRAC", "..."]}
}
```

### End-to-End Python Walkthrough (Default Configuration)

```python
import json
import scanpy as sc
import seedtopic_api as st

adata = sc.read_h5ad("experiments/benchmark_fair/data/processed/visium_NPC/spatial_adata.h5ad")
adata_ref = sc.read_h5ad("experiments/benchmark_fair/data/processed/visium_NPC/reference_subset.h5ad")
seeds_ref = json.loads(open("experiments/benchmark_fair/data/processed/visium_NPC/seeds.json").read())
seeds_reffree = json.loads(open("experiments/benchmark_fair/data/processed/visium_NPC/seeds_leiden_chatgpt.json").read())

# 1. Ref-based SeedTopic (log1p_mean prior, sgcn=0.2, K topics)
props_ref, ct_names = st.fit_celltypes(adata, seeds_ref, mode="seedtopic", device="cuda:0")

# 2. Ref-based Hybrid (log1p_mean prior, sgcn=0.2, K+3 topics + entropy-gated reference NNLS blend)
theta_for_blend, _ = st.fit_celltypes(adata, seeds_ref, mode="seedtopic_blend", device="cuda:0")
props_blend, diag = st.blend_with_reference(adata, adata_ref, "Cluster", seeds_ref, theta_for_blend)

# 3. Ref-free SeedTopic (log1p_mean prior, sgcn=0.0, K topics, unsupervised silver seeds)
props_reffree, _ = st.fit_celltypes(adata, seeds_reffree, mode="seedtopic_reffree", device="cuda:0")
```

### Three Supported Cell-Typing Modes
| Mode | Universal Mode Defaults (4-Dataset Sweep #1) | Seed Source | Python Entry Point |
|---|---|---|---|
| **Ref-based** | `log1p_mean`, `sgcn=0.2`, `K` topics | Wilcoxon DE top-20 genes per cell type from scRNA-seq reference | `st.fit_celltypes(adata, seeds_ref, mode="seedtopic")` |
| **Ref-based Hybrid** | `log1p_mean`, `sgcn=0.2`, `K+3` topics + `dslevel_entgate` NNLS | Same ref-based seeds + entropy-gated reference NNLS blend | `st.fit_celltypes(..., mode="seedtopic_blend")` + `st.blend_with_reference(...)` |
| **Ref-free** | `log1p_mean`, `sgcn=0.0`, `K` topics | Unsupervised Leiden clustering + LLM marker agent (`SilverSeedPipeline`) | `st.fit_celltypes(adata, seeds_reffree, mode="seedtopic_reffree")` |

---

## 3. Worked Example 2: Spatial Cell–Cell Communication (CCC) on Directed Cell Pairs

Canonical SeedTopic requires **zero model changes** for spatial CCC — only the input document changes from a single cell to a directed spatial edge \(i \to j\) concatenating sender \(i\)'s ligand counts and receiver \(j\)'s receptor counts: \(x_{ij} = [L_i ; R_j]\).

```python
import seedtopic_api as st

# 1. Fit SeedTopic on directed spatial cell-pair documents x_ij = [L_i ; R_j]
theta_edges, info = st.fit_spatial_ccc(L, R, src, dst, feature_names, pathway_seeds, device="cuda:0")

# 2. Branch 3A — Patient-level differential CCC (mCLR + Empirical Bayes t-test)
pw_df = st.differential_ccc(theta_edges, edge_patients, ctrl_patients, case_patients, pathway_names)

# 3. Branch 3B — Directional 2P per-cell niche profiles [send ; recv] for Harmonics
niche_profiles = st.build_niche_profiles(src, dst, edge_rates, n_cells=N)
```

---

## 4. Worked Example 3: Spatial Gene Programs & Signaling Pathways (`K + 3`, SGCN, `readout`)

For non-exhaustive functional gene programs (e.g., MSigDB Hallmarks) and signaling pathways (e.g., PROGENy 14 pathways), SeedTopic uses the exact same canonical Negative Binomial model with **3 unseeded background topics** (`K + 3`), 1-hop per-slide $k = 6$ SGCN input aggregation, and parameter-free automatic background prior (`bg_logit="auto"`). Fixed $B = 3$ is the minimal multi-factor basis separating the three orthogonal non-target spatial axes (*intact host parenchyma*, *stroma/ECM*, and *basal/technical variation*) — under `bg_logit="auto"`, total prior background mass is invariant to $B$, and fixed $B = 3$ outperformed $B = 0$, $B = 1$, housekeeping-seeded, and adaptive $B \in [1, 8]$ (`SVD`/`Leiden`) across the 10-cohort ablation (see [`SEEDTOPIC_DESIGN_RATIONALE.md`](experiments/shared_spatial/SEEDTOPIC_DESIGN_RATIONALE.md)). Once trained, the same posterior $\theta \in \Delta^{K+2}$ supports three exposure-ready readout modes via `compute_seedtopic_readout()`:

```python
from experiments.shared_spatial.eval_kb_universal import fit_kb_and_readouts
from experiments.shared_spatial.auto_select_readout import compute_seedtopic_readout

# 1. Train once on raw-count AnnData (adata.X = raw integer counts, adata.obsm["spatial"], adata.obs["slide"])
B, _, theta = fit_kb_and_readouts(
    adata, seeds, mode="fixed_b3_unseeded", device="cuda:0", sgcn=True, bg_logit="auto",
)

# 2a. Default universal readout ("proportion"): within-compartment, homogeneous cohorts, multi-niche tissues
res_prop = compute_seedtopic_readout(theta, adata, n_seeded=len(seeds), readout="proportion")

# 2b. Background-normalized readout ("bg_normalized"): disease/tumor vs. intact normal parenchyma
res_bg = compute_seedtopic_readout(theta, adata, n_seeded=len(seeds), readout="bg_normalized")

# 2c. Label-free adaptive readout ("auto"): automatically picks "proportion" or "bg_normalized"
#     Pass subset_mask when analyzing a specific compartment (e.g., tumor-only spots on a mixed slide)
res_auto = compute_seedtopic_readout(theta, adata, n_seeded=len(seeds), readout="auto", subset_mask=tumor_mask)
print(res_auto.readout, res_auto.regime)  # e.g. "proportion" or "bg_normalized"
```

### When to Use Each Readout Mode
| `readout` Mode | Formula (per-slide $k=6$ smoothed) | Best For |
|---|---|---|
| **`"proportion"`** *(default)* | $\theta_{i,k}$ | Within-compartment perturbations (WT vs. KO tumor), homogeneous patient cohorts (HCC R vs. NR), multi-niche spatial tissues (all simulations) |
| **`"bg_normalized"`** | $\theta_{i,k} / (\theta_{i,k} + \theta_{i,\text{bg}}) \in (0, 1)$ | Disease/tumor vs. intact normal parenchyma (GBM Core vs. Cortex, CRC vs. NAT, Pulmonary Fibrosis vs. Control, Perturb-map Tumor vs. Normal) |
| **`"auto"`** | Label-free posterior selector (`med_bg ≥ 0.15`, `IQR ≥ 0.15`, `PC1_alr ≥ 0.85` → `bg_normalized`; else `proportion`) | Automatic geometry-matched selection on the analyzed spots (`0 / 27` degradations across all GP & PW simulations + real cohorts) |

See standalone runnable scripts in [`examples/example_gene_programs.py`](examples/example_gene_programs.py) and [`examples/example_signaling_pathways.py`](examples/example_signaling_pathways.py).

---

## 5. Command-Line Usage (`infer_seededntm`)

For quick CLI runs (run `infer_seededntm --help` for all options):

```bash
infer_seededntm \
  --condition_feat_path "$TOPIC_SEEDS_PATH" \
  --batch_size 8192 \
  --adata_h5ad_path "$ADATA_PATH" \
  --key_input "$KEY_INPUT" \
  --key_count_out "$KEY_OUT" \
  --num_topics "$NUM_TOPICS" \
  --exp_outdir "$OUT_DIR" \
  --key_topic_prior "$KEY_TOPIC_PRIOR" \
  --reg_topic_prior 199
```

Key flags:
- `--condition_feat_path`: topic seed JSON/text file (see `demo/topic_seeds.txt` or `seeds.json`).
- `--adata_h5ad_path`: input `AnnData` `.h5ad` file.
- `--key_input`: `.obsm` key for the input representation.
- `--key_count_out`: `.obsm` key for raw counts (use `--key_normal_out` only for normalized observations).
- `--key_topic_prior` / `--reg_topic_prior`: `.obsm` key for topic priors and Dirichlet prior weight (`199` canonical).

---

## 6. Demo Notebooks, Reports, PowerPoint Decks, & Reproducibility Guides

- **Runnable Examples & Demo Notebooks:**
  - **Spatial Gene Programs (`K+3`, SGCN, `proportion` / `bg_normalized` / `auto`):** [`examples/example_gene_programs.py`](examples/example_gene_programs.py)
  - **Signaling Pathway Activity (PROGENy, single-fit multi-contrast `KO` & `TN`):** [`examples/example_signaling_pathways.py`](examples/example_signaling_pathways.py)
  - **All 3 Canonical Cell-Typing Modes (`visium_NPC` — Ref-based, Hybrid `dslevel_entgate`, Ref-free):** [`demo/demo_celltyping_modes.ipynb`](demo/demo_celltyping_modes.ipynb)
  - **Spatial Cell–Cell Communication (`hcc_pd1` — `seedtopic_mclr` & `2P` Harmonics):** [`demo/demo_spatial_ccc.ipynb`](demo/demo_spatial_ccc.ipynb)
  - *(Execute & verify demo notebooks on GPU via `sbatch demo/submit_verify_demos.sbatch`)*
- **Benchmark Reports & Presentation Decks:**
  - **Cross-Track Architecture Overview:** [`experiments/BENCHMARKS_OVERVIEW.md`](experiments/BENCHMARKS_OVERVIEW.md)
  - **Track 1 — Spatial Cell–Cell Communication (CCC):** [`experiments/cellpair/SIMULATION_STUDY.md`](experiments/cellpair/SIMULATION_STUDY.md) · [`experiments/cellpair/REPRODUCIBILITY.md`](experiments/cellpair/REPRODUCIBILITY.md)
  - **Track 2 — Spatial Gene Programs (MSigDB Hallmarks):** [`experiments/gene_programs/GENE_PROGRAMS_STUDY.md`](experiments/gene_programs/GENE_PROGRAMS_STUDY.md) · [`experiments/gene_programs/REPRODUCIBILITY.md`](experiments/gene_programs/REPRODUCIBILITY.md) · [`experiments/gene_programs/SeedTopic_Gene_Programs_Report.pptx`](experiments/gene_programs/SeedTopic_Gene_Programs_Report.pptx)
  - **Track 3 — Signaling Pathway Activity (PROGENy 14):** [`experiments/pathways/SIGNALING_PATHWAYS_STUDY.md`](experiments/pathways/SIGNALING_PATHWAYS_STUDY.md) · [`experiments/pathways/REPRODUCIBILITY.md`](experiments/pathways/REPRODUCIBILITY.md) · [`experiments/pathways/SeedTopic_Signaling_Pathways_Report.pptx`](experiments/pathways/SeedTopic_Signaling_Pathways_Report.pptx)
  - **Track 0 — Spatial Cell Typing & Deconvolution:** [`experiments/benchmark_fair/DECONVOLUTION_STUDY.md`](experiments/benchmark_fair/DECONVOLUTION_STUDY.md) · [`experiments/benchmark_fair/REPRODUCIBILITY.md`](experiments/benchmark_fair/REPRODUCIBILITY.md) · [`experiments/benchmark_fair/SeedTopic_Deconvolution_Report.pptx`](experiments/benchmark_fair/SeedTopic_Deconvolution_Report.pptx) · [`docs/DSLEVEL_POSTHOC_BLEND.md`](docs/DSLEVEL_POSTHOC_BLEND.md)
  - **Design Rationale (Tracks 2 & 3):** [`experiments/shared_spatial/SEEDTOPIC_DESIGN_RATIONALE.md`](experiments/shared_spatial/SEEDTOPIC_DESIGN_RATIONALE.md)
