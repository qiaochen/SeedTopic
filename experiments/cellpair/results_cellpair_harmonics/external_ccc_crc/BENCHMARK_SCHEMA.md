# External CCC Benchmark: Methods, Reference Sources, and Running Schema

## 1. Real-Tissue Benchmark Cohort (`real_crc_wtx`)

- **Primary Source:** Crowell et al. (2025), *bioRxiv* `2025.06.23.660674`, Zenodo `15574384` (CosMx Whole Transcriptome human Colorectal Cancer).
- **Subset Exported for Head-to-Head Paired Benchmark (`bench_ccc_cache/real_crc_wtx`):**
  - **6 paired patients** with both pathologist-annotated `REF` (normal mucosa) and `CRC` (carcinoma) domains:
    `23H42952_A19`, `24H12439_A4`, `B-1970164-01-04`, `B-2080151-01-18`, `B1891803_1-5`, `B1914093_B1-2`.
  - **Scale:** `306,478` cells, `1,824,338` directed `k = 6` spatial edges (`REF` and `CRC` intra-domain edges).
  - **Cell Types (`S = 20`):** `B`, `CAF`, `DC`, `SMC_myofib`, `T_CD4`, `T_CD8`, `endothelial`, `epi_EE`, `epi_entero`, `epi_fetal`, `epi_prolif`, `epi_secretory`, `epi_stem`, `fibroblast`, `lymphatic`, `macrophage`, `mast`, `neutrophil`, `pericyte`, `plasma`.
  - **Pathways (`D = 20`, CellChatDB v2):** `MHC-I`, `COLLAGEN`, `CEACAM`, `MHC-II`, `ADGRG`, `MIF`, `CCL`, `MK`, `LAMININ`, `FN1`, `CXCL`, `Prostaglandin`, `PTN`, `APP`, `GALECTIN`, `THBS`, `NECTIN`, `SerotoninDopamin`, `FGF`, `ANGPTL`.
  - **Spatial Contact Range:** `22.23 µm` (99th percentile of `k = 6` nearest-neighbor edge lengths).
  - **Cache Provenance:** git `22b35fb2ef1510574616a49d8fd5a4ef8950cc01`, `X_data` MD5 `83b504eec138f16c8f8c31e71e8ea891`, `src` MD5 `ad2f429cb3929f72bdc28895c367229e`, `dst` MD5 `bf1b5f8b194c8477d96877f47cfde188`.

### Companion Multi-Cohort Real-Tissue Benchmarks (in Main Study)
1. **Pulmonary Fibrosis (`xenium_pf`):** GEO `GSE250346` (Vannan et al., 2025) — 10x Xenium (343-gene panel), 35 donors (26 PF vs 9 Control), 1,109,944 cells, 6.67M edges.
2. **HCC Anti-PD-1 (`hcc_pd1`):** GEO `GSE238264` (Zhang et al., 2023) — 10x Visium WTX, 7 patients (4 Responders vs 3 Non-Responders), 16,128 spots, 96.8k edges.
3. **Visium HD Super-Resolution (`finest_P2CRC`):** GEO `GSE280318` + 10x Genomics Human Colon Cancer Visium HD (`P2CRC`) + FineST (8 µm super-resolution vs measured 8 µm GT), 100,000 spots, 600k edges.

---

## 2. Benchmarked Methods & Reference Citations

| Method | Type | Spatial? | Reference | Environment | Key Version |
|---|---|---|---|---|---|
| **SeedTopic (`seedtopic_mclr`)** | NB topic model on directed cell pairs `[L_i ; R_j]` | Yes (`k = 6` kNN) | Canonical SeedTopic (unchanged) + CellChatDB v2 | `seededntm` | `seededntm` (canonical) |
| **Raw L×R (`model_free`)** | Normalized cognate ligand × receptor product | Yes (`k = 6` kNN) | Model-free edge baseline (`condition_study.mf_edge_scores`) | `seededntm` | — |
| **COMMOT (`commot_native`)** | Collective spatial optimal transport | Yes (`dis_thr = 22.23 µm`) | Cang et al., *Nature Methods* (2023) | `commot` | `commot` |
| **CellChat v2 (`cellchat_native`)** | Contact-dependent spatial signaling (`netP`) | Yes (`contact.range = 22.23 µm`) | Jin et al., *Nature Protocols* (2025) | `cellchat` | `CellChat 2.2.0.9001` (R 4.3.3) |
| **LIANA+ (`liana_native`)** | Consensus rank aggregate (`rank_aggregate`) | No (non-spatial) | Dimitrov et al., *Nature Cell Biology* (2024) | `cccbench` | `liana 1.10.0` |
| **CellPhoneDB (`cpdb_native`)** | Permutation-based mean LR (`squidpy.gr.ligrec`) | No (non-spatial) | Efremova et al., *Nature Protocols* (2020); Palla et al., *Nat Methods* (2022) | `cccbench` | `squidpy 1.8.2` |

### Independent Downstream & Niche Validation Resources
- **NicheNet v2:** Browaeys et al., *Nature Methods* (2020) — top-250 downstream target genes per pathway, **strictly excluding all ligand and receptor genes** used by SeedTopic.
- **Harmonics:** Liu et al., *bioRxiv* `2026.10.12.758505` — multi-slice condition-specific niche discovery (`Control = REF` vs `Case = CRC`).

---

## 3. Running Schema & Tool Configurations

All tools consume the exact same exported cache (`bench_ccc_cache/real_crc_wtx/{cells.h5ad, slides/, lr.csv, edges.npz, meta.json}`) with identical raw counts, cell types, coordinates, total-count size factor `lib`, and 20 CellChatDB pathways.

| Method | Input Normalization (Authors' Default) | Key Hyperparameters / Running Config | Measured Runtime & Peak Memory (`real_crc_wtx`, 306,478 cells, 1,824,338 edges) |
|---|---|---|---|
| **SeedTopic (`seedtopic_mclr`, matched 306k)** | Raw counts `[L_i ; R_j]` | `use_nb_obs=True`, `enc_hid_dim=64`, `n_epochs=800`, `batch_size=8192`, `lr=0.01`, `base_alpha=199`, `floor=0.8`, `temperature=0.8`, `idf_lev_seed_spec`, `n_background=0`, `early_stop=True` (`n_obs >= 50k`, stopped at 153 epochs) | `submit_matched_crc_benchmark.sbatch` (`6033361`, H200 GPU): **34.8 min (`2,089 s`)**, MaxRSS **43.0 GB**, GPU VRAM **0.35 GB** *(full 19-sample 554k-cell fit: 39.7 min, 81.5 GB w/ WTX+NicheNet; `xenium_pf` 6.67M edges: 49.3 min, 11.7 GB)* |
| **Raw L×R (`model_free`, matched 306k)** | `counts / lib * 1e4` | Cognate ligand × receptor edge product (`condition_study.mf_edge_scores`), aggregated per `(unit, group, s, r, d)` | `submit_matched_crc_benchmark.sbatch` (`6033361`, CPU): **1.1 min (`66.8 s`)**, MaxRSS **4.3 GB** |
| **LIANA+ (`liana_native` / `liana_mclr`)** | `log1p(counts / lib * 1e4)` | `rank_aggregate`, `expr_prop=0.1`, `min_cells=10`, `n_perms=100`, `seed=0`, `-log10(magnitude_rank)` summed per pathway | `submit_external_ccc_crc.sbatch` (`6031851`, 12 CPUs): **1.9 min (`112 s`)**, MaxRSS < 16 GB |
| **CellPhoneDB (`cpdb_native` / `cpdb_mclr`)** | `counts / lib * 1e4` | `squidpy.gr.ligrec`, `n_perms=1000`, `threshold=0.01`, `alpha=0.05`, `min_cells=10`, `seed=0`, mean where `p < 0.05` summed per pathway | `submit_external_ccc_crc.sbatch` (`6031851`, 12 CPUs): **2.2 min (`129 s`)**, MaxRSS < 16 GB |
| **CellChat v2 (`cellchat_native` / `cellchat_mclr`)** | `log1p(counts / lib * 1e4)` | `datatype="spatial"`, `do.DE=FALSE`, `min.cells=10`, `type="truncatedMean"`, `trim=0.1`, `distance.use=FALSE`, `interaction.range=250`, `contact.dependent=TRUE`, `contact.range=22.23 µm`, `nboot=100`, `thresh=0.05`, `netP$prob` (`NA -> 0`) | `ext_cellchat_crc` (`6032674`, 12 CPUs): **7.7 min (`464 s`)**, MaxRSS **14.7 GB** |
| **COMMOT (`commot_native` / `commot_mclr`)** | `log1p(counts / lib * 1e4)` | `spatial_communication` per slide, `dis_thr=22.23 µm`, `heteromeric=False`, `pathway_sum`, cluster-level transport per `(unit, group, s, r, d)` | `submit_external_ccc_crc.sbatch` (`6031851`, 12 CPUs): **2h 18.6 min (`8,315 s`)**, MaxRSS **111.2 GB** |

---

## 4. Identical Statistical Evaluation & Calibration Protocol

- **Unit of Replication:** Paired patients (`U = 6`), **never** individual cells (prevents pseudoreplication).
- **Paired Contrast (`CRC vs REF`):**
  - For SeedTopic (`seedtopic_mclr`): `mCLR(p) = log(mean_theta_p + eps) - median_q log(mean_theta_q + eps)` per patient × domain × `(sender, receiver)`.
  - For external methods: `Delta = log(V_CRC + eps) - log(V_REF + eps)` with `eps = 0.05 * mean(V > 0)`.
- **Hypothesis Test:** Smyth (2004) / `limma` Empirical Bayes moderated two-sided paired *t*-test (`eb_paired_t`), Benjamini–Hochberg FDR (`q < 0.05`), plus **Leave-One-Patient-Out (LOPO)** (`p < 0.05` with sign preserved when dropping any single patient).
- **Null-Permutation Calibration:** Exact paired sign-flip test across all `2^(6-1) - 1 = 31` non-trivial sign-flip configurations of the 6 paired patients (`null_signflip_calibration`), verifying mean/median/max false BH and LOPO calls under the null.
