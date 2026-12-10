# SeedTopic

**Knowledge-informed Negative Binomial neural topic modeling for spatial transcriptomics — unified across cell typing, spot deconvolution, and spatial cell–cell communication (CCC).**

Unlike fully unsupervised topic models whose latent topics are difficult to align or interpret, **SeedTopic** incorporates domain prior knowledge through **topic seeds** (cell-type marker genes or pathway ligand–receptor gene sets). The exact same canonical model architecture and hyperparameters power:

1. **Spatial Cell Typing & Deconvolution** (reference-based seeds, reference-based hybrid `dslevel_entgate` blend, and reference-free Leiden + LLM silver seeds).
2. **Spatial Cell–Cell Communication (CCC)** by changing only the input document from a single cell to a **directed spatial cell pair** \(x_{ij} = [L_i ; R_j]\), driving both patient-replicated differential CCC (`seedtopic_mclr`) and communication-aware spatial niches (`Harmonics`).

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

# 1. Ref-based SeedTopic
props_ref, ct_names = st.fit_celltypes(adata, seeds_ref, device="cuda")

# 2. Ref-based Hybrid (entropy-gated reference NNLS blend)
props_blend, diag = st.blend_with_reference(adata, adata_ref, "Cluster", seeds_ref, props_ref)

# 3. Ref-free SeedTopic (identical model, unsupervised silver seeds)
props_reffree, _ = st.fit_celltypes(adata, seeds_reffree, device="cuda")
```

### Three Supported Cell-Typing Modes
| Mode | Seed Source | Python Entry Point |
|---|---|---|
| **Ref-based** | Wilcoxon DE top-20 genes per cell type from scRNA-seq reference | `st.fit_celltypes(adata, seeds_ref)` |
| **Ref-based Hybrid** | Same ref-based seeds + default entropy-gated reference NNLS blend | `st.blend_with_reference(adata, adata_ref, key, seeds_ref, props_ref)` |
| **Ref-free** | Unsupervised Leiden clustering + LLM marker agent (`SilverSeedPipeline`) | `st.fit_celltypes(adata, seeds_reffree)` |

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

## 4. Command-Line Usage (`infer_seededntm`)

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

## 5. Demo Notebooks & Reproducibility Guides

- **Interactive Demo Notebooks:**
  - **All 3 Canonical Cell-Typing Modes (`visium_NPC` — Ref-based Seed, Ref-based Hybrid `dslevel_entgate`, & Ref-free):** [`demo/demo_celltyping_modes.ipynb`](demo/demo_celltyping_modes.ipynb)
  - **Spatial Cell–Cell Communication on Directed Cell Pairs (`hcc_pd1` — `seedtopic_mclr` & `2P` Harmonics profiles):** [`demo/demo_spatial_ccc.ipynb`](demo/demo_spatial_ccc.ipynb)
  - *(Execute & verify both notebooks end-to-end on a GPU node via `sbatch demo/submit_verify_demos.sbatch`)*
  - Legacy introductory demos (`visium_fluo`): [`demo/demo.ipynb`](demo/demo.ipynb) (all-topic seeding) and [`demo/demo_seed_single_topic.ipynb`](demo/demo_seed_single_topic.ipynb) (single-topic seeding)
- **End-to-End Benchmark Reproducibility Guides:**
  - **Spatial Single-Cell & Spot Deconvolution Benchmarks** (`visium_NPC`, `xenium_BC`, `visiumHD_CRC_I`, `visiumHD_CRC_II`, `crc_p2_cells`; all 9 methods × 10 metrics): [`experiments/benchmark_fair/REPRODUCIBILITY.md`](experiments/benchmark_fair/REPRODUCIBILITY.md)
  - **Spatial Cell–Cell Communication (CCC) Benchmarks** (`crc_wtx`, `xenium_pf`, `hcc_pd1`, `finest_P2CRC`; all 6 CCC methods, null calibration, runtime/RAM, figures, & 21-slide deck): [`experiments/cellpair/REPRODUCIBILITY.md`](experiments/cellpair/REPRODUCIBILITY.md)
  - **Entropy-Gated Post-Hoc NNLS Blend Design (`dslevel_entgate`):** [`docs/DSLEVEL_POSTHOC_BLEND.md`](docs/DSLEVEL_POSTHOC_BLEND.md)
