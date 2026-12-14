# SeedTopic

**Knowledge-informed Negative Binomial neural topic modeling for spatial transcriptomics — unified across cell typing, spot deconvolution, spatial cell–cell communication (CCC), spatial gene programs, and intracellular signaling pathway activity.**

Unlike fully unsupervised topic models whose latent topics are difficult to align or interpret, **SeedTopic** incorporates domain prior knowledge through **topic seeds** (cell-type markers, ligand–receptor pathway pairs, MSigDB Hallmarks, or PROGENy target genes). The exact same canonical Negative Binomial model architecture and hyperparameters power **four spatial biology workflows**:

| Capability | Biological Task | Modes / Variants | Key Entry Points |
|---|---|---|---|
| **1. Spatial Cell Typing & Deconvolution** | Per-spot / per-cell cell-type proportion estimation across Visium, Visium HD, and Xenium | **3 Modes:** (a) Ref-based (`seedtopic`), (b) Ref-based Hybrid (`seedtopic_blend` + `dslevel_entgate` NNLS), (c) Ref-free (`seedtopic_reffree`) | `st.fit_celltypes()`, `st.blend_with_reference()` |
| **1b. Autonomous Reference-Free Seed Agent (v4.1)** | Fully automated seed derivation from raw spatial counts + target cell-type names (zero scRNA-seq reference) | Auto-selects **Regime A** (targeted panels `≤ 600` genes: Leiden over-clustering, LLM cluster assignment & merging, grouped DE) or **Regime B** (whole-transcriptome `> 600` genes: multi-res Leiden, canonical anchors, margin-purified expansion, cross-lineage de-contamination & Critic QC) | `st.derive_reffree_seeds()`, `experiments/reffree_seed_agent/seed_agent.py` |
| **2. Spatial Cell–Cell Communication (CCC) & Niches** | Directed spatial ligand–receptor communication, patient-replicated differential CCC, and communication-aware spatial niches | Directed edge documents $x_{ij} = [L_i; R_j]$ $\to$ `seedtopic_mclr` Empirical Bayes differential test + `2P` directional Harmonics niche discovery | `st.fit_spatial_ccc()`, `st.differential_ccc()`, `st.build_niche_profiles()`, `st.run_harmonics()` |
| **3. Spatial Gene Program Discovery** | Multi-program spatial transcriptional state inference (e.g., MSigDB Hallmarks) robust to sparse counts & incomplete seeds | Universal $K + 3$ topics (3 unseeded background topics), per-slide 1-hop SGCN, `bg_logit="auto"`, and `proportion` / `bg_normalized` / `auto` readouts | `fit_kb_and_readouts()`, `compute_seedtopic_readout()` |
| **4. Intracellular Signaling Pathway Activity** | Causal & clinical pathway activity inference (e.g., PROGENy 14 pathways) across tumor/normal and perturbation contrasts | Exact same universal $K + 3$ spatial formulation with zero pathway-specific tuning | `fit_kb_and_readouts()`, `compute_seedtopic_readout()` |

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

# 3. Ref-free SeedTopic (log1p_mean prior, sgcn=0.0, K topics, default Agent v4.1 seeds)
#    Derive directly on any new tissue with zero scRNA-seq reference:
#    seeds_reffree, trace = st.derive_reffree_seeds(adata, target_types, tissue_desc="Human NPC Visium")
props_reffree, _ = st.fit_celltypes(adata, seeds_reffree, mode="seedtopic_reffree", device="cuda:0")
```

### Three Supported Cell-Typing Modes
| Mode | Universal Mode Defaults (4-Dataset Sweep #1) | Seed Source | Python Entry Point |
|---|---|---|---|
| **Ref-based** | `log1p_mean`, `sgcn=0.2`, `K` topics | Wilcoxon DE top-20 genes per cell type from scRNA-seq reference | `st.fit_celltypes(adata, seeds_ref, mode="seedtopic")` |
| **Ref-based Hybrid** | `log1p_mean`, `sgcn=0.2`, `K+3` topics + `dslevel_entgate` NNLS | Same ref-based seeds + entropy-gated reference NNLS blend | `st.fit_celltypes(..., mode="seedtopic_blend")` + `st.blend_with_reference(...)` |
| **Ref-free** | `log1p_mean`, `sgcn=0.0`, `K` topics | **Autonomous Reference-Free Seed Agent v4.1** (`st.derive_reffree_seeds()`) | `st.derive_reffree_seeds(...)` → `st.fit_celltypes(..., mode="seedtopic_reffree")` |

### 2.1 Configuring & Running the Autonomous Reference-Free Seed Agent (v4.1)

When no matched scRNA-seq reference or curated marker list is available, **Seed Agent v4.1** derives clean, non-collapsed, 20-gene-per-type seeds using **only** `adata` (raw spatial counts), `target_types`, and a short `tissue_desc`.

![Seed Agent v4.1 Workflow](experiments/reffree_seed_agent/fig_agent_v41_architecture.png)

**1. LLM Configuration (Environment Variables or Default):**
Set your Azure OpenAI Responses API credentials in `.env` or your shell (if omitted, `seed_agent.py` falls back to its configured defaults):
```bash
export AZURE_OPENAI_ENDPOINT="https://<your-resource>.cognitiveservices.azure.com/openai/responses?api-version=2025-04-01-preview"
export AZURE_OPENAI_API_KEY="<your-api-key>"
export AZURE_OPENAI_DEPLOYMENT="gpt-4o-2"   # or your deployed model name
```

**2. Fully Automated Two-Regime Pipeline (Auto-Selected by Gene Panel Size):**
- **Regime A — Targeted Single-Cell Panels (`adata.n_vars <= 600`, e.g., Xenium / CosMx / MERFISH):**
  1. Auto-tuned Leiden over-clustering (`n_clusters >= 1.8 * K`) + per-cluster Wilcoxon DE candidate gene finding.
  2. Two-pass LLM cluster-to-type assignment & cluster merging (maps and merges sub-clusters into all $K$ target cell types without collapse).
  3. Grouped one-vs-rest Wilcoxon DE across merged cell types + anchor-purified recovery for rare/hybrid cell types.
  4. LLM Critic biological QC & anti-collapse verification.
- **Regime B — Whole-Transcriptome Spatial Data (`adata.n_vars > 600`, e.g., Visium / Visium HD):**
  1. Multi-resolution Leiden clustering (`res=0.6, 1.5`) + Wilcoxon DE dataset exploration.
  2. Organ-agnostic LLM canonical lineage anchor proposal (restricted strictly to `adata.var_names`).
  3. Margin-purified spatial spot expansion (isolates rare/dispersed types even inside mixed multi-cellular spots).
  4. Cross-lineage specificity de-contamination (removes bystander stromal/tumor bleed) + $K \times K$ diagonal-dominance audit & LLM Critic surgical refinement.

**3. Python & CLI Usage:**
```python
import scanpy as sc
import seedtopic_api as st

adata = sc.read_h5ad("experiments/benchmark_fair/data/processed/visium_NPC/spatial_adata.h5ad")
target_types = ["B", "Myeloid", "T", "Treg", "fibroblast", "normal", "tumor"]
tissue_desc = "Human nasopharyngeal carcinoma tumor microenvironment (10x Visium)"

# Fully automated seed derivation (zero scRNA-seq reference)
seeds_reffree, trace = st.derive_reffree_seeds(
    adata, target_types=target_types, tissue_desc=tissue_desc, top_n_genes=20, seed=0
)

# Run SeedTopic in reference-free mode
props_reffree, ct_names = st.fit_celltypes(adata, seeds_reffree, mode="seedtopic_reffree", device="cuda:0")
```
```bash
# Or run via CLI across all 4 benchmark datasets (CPU-only, writes validated seeds JSON)
micromamba run -n seededntm python experiments/reffree_seed_agent/seed_agent.py --all
micromamba run -n seededntm python experiments/reffree_seed_agent/seed_agent.py --dataset xenium_BC
```
Across all 4 canonical benchmarks, Agent v4.1 improves reference-free SeedTopic over legacy Leiden-ChatGPT on **4/4 datasets** (`+0.013` to `+0.070 F1`, `+0.006` to `+0.130 AUPRC`) and outperforms unsupervised `STAMP` by `+0.11` to `+0.22 F1` with direct named cell types.

---

## 3. Worked Example 2: Spatial Cell–Cell Communication (CCC) on Directed Cell Pairs

Canonical SeedTopic requires **zero model changes** for spatial CCC — only the input document changes from a single cell to a directed spatial edge \(i \to j\) concatenating sender \(i\)'s ligand counts and receiver \(j\)'s receptor counts: \(x_{ij} = [L_i ; R_j]\).

```python
import seedtopic_api as st

# 1. Fit SeedTopic on directed spatial cell-pair documents x_ij = [L_i ; R_j]
theta_edges, info = st.fit_spatial_ccc(L, R, src, dst, feature_names, pathway_seeds, device="cuda:0")

# 2. Branch 3A — Patient-level differential CCC (mCLR + Empirical Bayes t-test)
pw_df = st.differential_ccc(theta_edges, edge_patients, ctrl_patients, case_patients, pathway_names)

# 3. Branch 3B — Directional 2P per-cell niche profiles [send ; recv] -> Harmonics niche discovery
niche_profiles = st.build_niche_profiles(src, dst, edge_rates, n_cells=N)
niche_labels, diag = st.run_harmonics(
    features=niche_profiles, cell_type=cell_types, coords=coords,
    sample=samples, condition=conditions, ctrl="NR", case="R",
)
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
