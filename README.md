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

### End-to-End Python Walkthrough (Canonical Hyperparameters)

```python
import json
from pathlib import Path
import numpy as np
import scanpy as sc
import torch
from scipy.sparse import issparse
from scipy.stats import entropy

from seededntm.experiment import preprocess_ST
from seededntm.util import compute_topic_prior
from experiments.run_seedtopic import compute_representation
from experiments.benchmark_fair.run_rep_prior_ablation import run_perspot_dirichlet

# 1. Load spatial raw counts & seed JSON (ref-based DE top-20 or ref-free silver seeds)
adata = sc.read_h5ad("experiments/benchmark_fair/data/processed/visium_NPC/spatial_adata.h5ad")
with open("experiments/benchmark_fair/data/processed/visium_NPC/seeds.json") as f:
    seeds = json.load(f)
K = len(seeds)

# 2. Compute universal input representation (idf_lev_seed_spec) & standard topic prior (T = 0.8)
rep = compute_representation(adata.X, np.asarray(adata.var_names), seeds, "idf_lev_seed_spec", K)
prior = compute_topic_prior(adata, seeds, temperature=0.8)  # columns indexed by topic_index

# 3. Confidence-adaptive per-spot Dirichlet prior weight: alpha_i in [0.8 * 199, 199]
conf = np.clip(1.0 - entropy(prior, axis=1) / np.log(K), 0.0, 1.0)
alpha = (199.0 * (0.8 + 0.2 * conf)).astype(np.float32)

# 4. Prepare SeedTopic inputs (raw counts for NB decoder) & train canonical model
raw_counts = np.asarray(adata.X.todense() if issparse(adata.X) else adata.X, dtype=np.float32)
exp_data = preprocess_ST(
    adata=adata,
    n_topics=K,
    input_rep=rep,
    out_counts=raw_counts,
    out_normal=None,
    condition_feat_path="experiments/benchmark_fair/data/processed/visium_NPC/seeds.json",
    topic_prior=prior.astype(np.float32),
)

# Canonical settings: use_nb_obs=True, enc_hid_dim=64, lr=0.01, batch_size=8192, n_epochs=800
# Enable early_stop=True only for large datasets (n_obs >= 50,000)
df_theta = run_perspot_dirichlet(
    exp_data,
    K,
    out_dir="out_visium_npc",
    alpha=alpha,
    device=torch.device("cuda:0"),
    early_stop=(adata.n_obs >= 50_000),
    n_epochs=800,
    batch_size=8192,
    seed=0,
)
# df_theta: (n_cells x K) posterior cell-type proportions summing to 1 per spot/cell
```

### Three Supported Cell-Typing Modes
| Mode | Seed Source | Optional Post-Hoc Enhancement | Entry Script |
|---|---|---|---|
| **Ref-based Seed** | Wilcoxon DE top-20 genes per cell type from scRNA-seq reference | None (topic-only `df_theta`) | `experiments/benchmark_fair/run_fair_benchmark.py --methods seedtopic` |
| **Ref-based Hybrid (`dslevel_entgate`)** | Same ref-based seeds | Entropy-gated dataset-level NNLS blend (NNLS spatial smoothing disabled; see `docs/DSLEVEL_POSTHOC_BLEND.md`) | `experiments/benchmark_fair/run_seedtopic_blend_nosmooth.py` |
| **Ref-free** | Unsupervised Leiden clustering + LLM marker agent (`SilverSeedPipeline`) | None | `experiments/run_reffree_v2.py` → `run_fair_benchmark.py --methods seedtopic_reffree` |

---

## 3. Worked Example 2: Spatial Cell–Cell Communication (CCC) on Directed Cell Pairs

Canonical SeedTopic requires **zero model changes** for spatial CCC — only the input document changes from a single cell to a directed spatial edge \(i \to j\) concatenating sender \(i\)'s ligand counts and receiver \(j\)'s receptor counts: \(x_{ij} = [L_i ; R_j]\).

```python
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

from experiments.cellpair.seedtopic_ccc import (
    edge_documents,
    feature_names,
    pathway_seeds,
    run_seedtopic,
)

# Suppose you have per-cell raw count matrices for ligand units L (N x n_L) and
# receptor units R (N x n_R), spatial coordinates coords (N x 2), and CellChatDB
# pathway seed definitions `seed_list` (from experiments/cellpair/lr_db.py).

# 1. Build directed k = 6 spatial kNN graph (no self-loops)
_, nbrs = cKDTree(coords).query(coords, k=7)
src = np.repeat(np.arange(len(coords)), 6)
dst = nbrs[:, 1:].ravel()

# 2. Construct directed edge documents x_ij = [L_i ; R_j] (dense float32 integer counts)
Y_edges = edge_documents(L, R, src, dst)                    # shape: (6*N, n_L + n_R)
feats   = feature_names(ligand_units, receptor_units)       # ["L:COL1A1", ..., "R:ITGB1", ...]
seeds   = pathway_seeds(seed_list, ligand_units, receptor_units)

# 3. Fit unchanged canonical SeedTopic on edge documents
res = run_seedtopic(Y_edges, feats, seeds, out_dir=Path("out_ccc_demo"), device="cuda:0")
theta_edges = res["theta"]   # (n_edges x P) denoised pathway probabilities per directed edge
topic_names = res["topic_names"]

# 4. Downstream Branch 3A — Compositional Differential CCC (Median-Centered Log-Ratio, mCLR):
#    Aggregate theta_edges per patient x condition x (sender_type -> receiver_type), then apply:
#    mCLR(p) = log(theta_p + 1e-6) - median_{p'} log(theta_{p'} + 1e-6)
#    followed by patient-level Empirical Bayes t-test + BH q < 0.05 + Leave-One-Patient-Out (LOPO).

# 5. Downstream Branch 3B — Communication-Aware Spatial Niches (Harmonics):
#    Pool each cell i's outgoing & incoming edges into a 2P profile [send ; recv],
#    power-sharpen (power = 3), and pass directly to Harmonics.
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
