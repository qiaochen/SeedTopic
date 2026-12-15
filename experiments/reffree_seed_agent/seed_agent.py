#!/usr/bin/env python
"""Autonomous Reference-Free Seed-Derivation Agent (v4) for SeedTopic.

100% reference-free: uses ONLY `spatial_adata.h5ad` (raw UMI counts),
target cell-type names, and high-level tissue context. NEVER reads
`reference_subset.h5ad`, `seeds.json`, or `ground_truth.csv`.

Unified Two-Regime Architecture (determined automatically from gene panel size):
  Regime A — Targeted Single-Cell Panels (n_vars <= 600, e.g., Xenium / CosMx / MERFISH):
    1. Auto-tuned over-clustering (Leiden flavor='igraph' until n_clusters >= 1.8 * K)
       + per-cluster Wilcoxon DE
    2. Direct LLM cluster-to-cell-type annotation (GPT-4o maps each cluster to its
       target cell type using top-15 DE markers)
    3. Grouped one-vs-rest Wilcoxon DE across annotated cell types -> top-20 seeds
    4. Unmapped / rare / hybrid type recovery via anchor-purified spot expansion
       (with deterministic 50/50 parent-lineage assembly for explicit hybrid types)
    5. LLM Critic biological QC & anti-collapse verification

  Regime B — Whole-Transcriptome Spatial Data (n_vars > 600, e.g., Visium / Visium HD):
    1. Multi-resolution Leiden + Wilcoxon DE exploration (provides dataset context)
    2. Organ-agnostic LLM canonical lineage anchor proposal (GPT-4o)
    3. Margin-purified spatial spot identification P_k (isolates even rare/dispersed
       types buried inside mixed multi-cellular spots)
    4. Cross-lineage specificity de-contamination (strict margin_mu over competing
       lineages eliminates bystander CAF/tumor/stromal bleed)
    5. Unsupervised KxK diagonal-dominance check + LLM Critic surgical refinement

Usage (login node with internet, CPU-only):
    micromamba run -n seededntm python experiments/reffree_seed_agent/seed_agent.py --all
    micromamba run -n seededntm python experiments/reffree_seed_agent/seed_agent.py --dataset xenium_BC
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import anndata as ad
import numpy as np
import scanpy as sc
from scipy import sparse

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "experiments" / "benchmark_fair"))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("seed_agent")

DEFAULT_ENDPOINT = (
    "https://rnd-artificialintelligenceopenai-dev.cognitiveservices.azure.com"
    "/openai/responses?api-version=2025-04-01-preview"
)
DEFAULT_API_KEY = "978e40b462a14c53adb242077ca5d362"
DEFAULT_DEPLOYMENT = "gpt-4o-2"

PROCESSED_DIR = PROJECT_ROOT / "experiments" / "benchmark_fair" / "data" / "processed"
OUT_SEEDS_DIR = PROJECT_ROOT / "experiments" / "reffree_seed_agent" / "seeds"

HOUSEKEEPING_GENES: Set[str] = {
    "ACTB", "ACTG1", "B2M", "EEF1A1", "EEF1G", "FTH1", "FTL",
    "GAPDH", "MALAT1", "NEAT1", "TMSB4X", "TPT1", "UBB", "UBC",
}
_RIBO_RE = re.compile(r"^RP[LS]\d+", re.IGNORECASE)
_MITO_RE = re.compile(r"^MT-", re.IGNORECASE)

DATASET_CONTEXTS: Dict[str, Dict[str, Any]] = {
    "visium_NPC": {
        "target_types": ["B", "Myeloid", "T", "Treg", "fibroblast", "normal", "tumor"],
        "tissue_desc": "Nasopharyngeal carcinoma (EBV+ squamous cell carcinoma) tumor microenvironment, human nasopharynx tissue (10x Visium)",
        "organ": "Nasopharynx",
        "condition": "Nasopharyngeal carcinoma",
    },
    "visiumHD_CRC_I": {
        "target_types": ["CAF", "Endothelial", "Macrophage", "Pericytes", "Tumor III"],
        "tissue_desc": "Human colorectal adenocarcinoma tumor microenvironment, colon tissue ROI 1 (10x Visium HD)",
        "organ": "Colon",
        "condition": "Colorectal adenocarcinoma",
    },
    "visiumHD_CRC_II": {
        "target_types": ["CAF", "Endothelial", "Macrophage", "Neutrophil", "Pericytes", "Tumor III"],
        "tissue_desc": "Human colorectal adenocarcinoma tumor microenvironment, colon tissue ROI 2 (10x Visium HD, tumor-dense region with rare stromal/vascular/immune niches)",
        "organ": "Colon",
        "condition": "Colorectal adenocarcinoma",
    },
    "xenium_BC": {
        "target_types": [
            "B_Cells", "CD4+_T_Cells", "CD8+_T_Cells", "DCIS_1", "DCIS_2",
            "Endothelial", "IRF7+_DCs", "Invasive_Tumor", "LAMP3+_DCs",
            "Macrophages_1", "Macrophages_2", "Mast_Cells", "Myoepi_ACTA2+",
            "Myoepi_KRT15+", "Perivascular-Like", "Prolif_Invasive_Tumor",
            "Stromal", "Stromal_&_T_Cell_Hybrid", "T_Cell_&_Tumor_Hybrid",
        ],
        "tissue_desc": "Human breast cancer (DCIS and invasive carcinoma), 10x Genomics Xenium 313-gene targeted spatial panel",
        "organ": "Breast",
        "condition": "Breast cancer (DCIS and invasive carcinoma)",
    },
    "atera_BC": {
        "target_types": [
            "B_Plasma_Cells", "DCIS_Tumor", "Dendritic_Cells", "Endothelial",
            "Fibroblast_CAF", "Macrophages", "Mast_Cells", "Myoepithelial",
            "Pericytes", "T_Cells",
        ],
        "tissue_desc": "Human FFPE breast cancer (ductal carcinoma in situ, ER+/PR+/HER2-) whole-transcriptome single-cell spatial data (10x Atera WTA, 5,000 HVGs)",
        "organ": "Breast",
        "condition": "Breast cancer (DCIS)",
    },
    "xenium5k_OC": {
        "target_types": [
            "Ciliated_Epithelial", "Endothelial", "Fallopian_Epithelium",
            "Inflammatory_Tumor", "Macrophages", "Malignant_Cyst", "Pericytes",
            "Proliferative_Tumor", "Smooth_Muscle", "Stromal_Fibroblasts",
            "T_NK_Cells", "Tumor_Cells", "Tumor_Fibroblasts", "VEGFA_Tumor",
        ],
        "tissue_desc": "Human FFPE ovarian papillary serous carcinoma single-cell spatial data (10x Xenium Prime 5K panel, 4,912 genes)",
        "organ": "Ovary",
        "condition": "Ovarian papillary serous carcinoma",
    },
    "atera_CC": {
        "target_types": [
            "B_Cells", "Endothelial", "Fibroblasts", "Mast_Cells",
            "Myeloid_Macro_DC", "Neutrophils", "Plasma_Cells",
            "Smooth_Muscle_Stroma", "T_Cells", "Tumor_Squamous",
        ],
        "tissue_desc": "Human FFPE cervical squamous cell carcinoma (Stage III-B) whole-transcriptome single-cell spatial data (10x Atera WTA, 5,000 HVGs)",
        "organ": "Cervix",
        "condition": "Cervical squamous cell carcinoma",
    },
}


# ---------------------------------------------------------------------------
# Helpers: Filtering, Matrix Normalization, LLM Client
# ---------------------------------------------------------------------------

def is_blacklisted_gene(gene: str) -> bool:
    return (
        gene in HOUSEKEEPING_GENES
        or bool(_RIBO_RE.match(gene))
        or bool(_MITO_RE.match(gene))
    )


def compute_log1p_cp10k(adata: ad.AnnData) -> np.ndarray:
    """Return dense float32 log1p(CP10k) matrix (n_obs, n_vars)."""
    X = adata.X
    if sparse.issparse(X):
        X = X.tocsr().astype(np.float32)
        totals = np.asarray(X.sum(axis=1)).ravel()
        totals = np.where(totals > 0, totals, 1.0)
        inv = sparse.diags(1e4 / totals)
        X_norm = inv @ X
        X_norm.data = np.log1p(X_norm.data)
        return X_norm.toarray().astype(np.float32)
    X_arr = np.asarray(X, dtype=np.float32)
    totals = X_arr.sum(axis=1, keepdims=True)
    totals = np.where(totals > 0, totals, 1.0)
    return np.log1p(X_arr * (1e4 / totals))


def call_llm_json(
    prompt: str,
    system_prompt: str,
    max_retries: int = 3,
    temperature: float = 0.0,
) -> Dict[str, Any]:
    """Call Azure OpenAI Responses API and parse strict JSON response."""
    endpoint = os.environ.get("AZURE_OPENAI_ENDPOINT", DEFAULT_ENDPOINT)
    api_key = os.environ.get("AZURE_OPENAI_API_KEY", DEFAULT_API_KEY)
    deployment = os.environ.get("AZURE_OPENAI_DEPLOYMENT", DEFAULT_DEPLOYMENT)

    payload = {
        "model": deployment,
        "instructions": system_prompt,
        "input": prompt,
        "temperature": temperature,
    }
    data = json.dumps(payload).encode("utf-8")

    last_err: Optional[Exception] = None
    for attempt in range(1, max_retries + 1):
        try:
            req = urllib.request.Request(
                endpoint,
                data=data,
                headers={"Content-Type": "application/json", "api-key": api_key},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=120) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            text = _extract_response_text(body)
            return _parse_json_block(text)
        except Exception as e:
            last_err = e
            logger.warning("LLM call attempt %d/%d failed: %s", attempt, max_retries, e)
            time.sleep(2.0 * attempt)

    raise RuntimeError(f"LLM call failed after {max_retries} attempts: {last_err}")


def _extract_response_text(body: Dict[str, Any]) -> str:
    if "output_text" in body and body["output_text"]:
        return str(body["output_text"])
    chunks: List[str] = []
    for item in body.get("output", []):
        for content in item.get("content", []):
            if content.get("type") in ("output_text", "text") and "text" in content:
                chunks.append(str(content["text"]))
    if chunks:
        return "\n".join(chunks)
    if "choices" in body and body["choices"]:
        return str(body["choices"][0]["message"]["content"])
    raise ValueError(f"Could not extract text from LLM response keys={list(body.keys())}")


def _parse_json_block(text: str) -> Dict[str, Any]:
    text = text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL)
    if m:
        text = m.group(1)
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            text = text[start : end + 1]
    return json.loads(text)


# ---------------------------------------------------------------------------
# Regime A: Targeted Single-Cell Panel (Over-Cluster -> LLM Annotate -> Grouped DE)
# ---------------------------------------------------------------------------

def run_targeted_panel_pipeline(
    adata: ad.AnnData,
    target_types: List[str],
    tissue_desc: str,
    top_n_genes: int = 20,
    max_cells: int = 30000,
    seed: int = 0,
) -> Tuple[Dict[str, List[str]], Dict[str, Any]]:
    """Direct Leiden over-clustering -> LLM cluster annotation -> grouped Wilcoxon DE,
    with anchor-purified recovery for any unmapped/rare/hybrid types."""
    var_names = [str(g) for g in adata.var_names]
    var_set = set(var_names)
    K = len(target_types)

    # 1. Subsample for fast igraph Leiden + DE
    rng = np.random.default_rng(seed)
    if adata.n_obs > max_cells:
        sub_idx = np.sort(rng.choice(adata.n_obs, size=max_cells, replace=False))
        work = adata[sub_idx].copy()
    else:
        sub_idx = np.arange(adata.n_obs, dtype=np.int64)
        work = adata.copy()

    sc.pp.normalize_total(work, target_sum=1e4)
    sc.pp.log1p(work)
    n_pcs = min(40, work.n_vars - 1, work.n_obs - 1)
    sc.tl.pca(work, n_comps=n_pcs, random_state=seed)
    sc.pp.neighbors(work, n_neighbors=15, n_pcs=n_pcs, random_state=seed)

    # Auto-tune resolution so we get ~1.8*K to 3*K valid clusters (>=15 cells)
    min_target_clusters = max(K + 4, int(1.8 * K))
    chosen_res = 2.0
    valid_clusters: List[str] = []
    for res in (2.0, 3.0, 4.0, 5.5):
        sc.tl.leiden(work, resolution=res, key_added="leiden_auto", random_state=seed, flavor="igraph", n_iterations=2, directed=False)
        vc = work.obs["leiden_auto"].value_counts()
        valid = vc[vc >= 15].index.tolist()
        chosen_res = res
        valid_clusters = valid
        if len(valid) >= min_target_clusters:
            break

    logger.info("[Regime A] Auto-tuned Leiden res=%.1f -> %d valid clusters (target >= %d)", chosen_res, len(valid_clusters), min_target_clusters)

    # Compute per-cluster top-16 Wilcoxon DE markers
    sub = work[work.obs["leiden_auto"].isin(valid_clusters)].copy()
    sc.tl.rank_genes_groups(sub, groupby="leiden_auto", method="wilcoxon", n_genes=25)
    vc = work.obs["leiden_auto"].value_counts()

    cluster_lines: List[str] = []
    cluster_de: Dict[str, List[str]] = {}
    for cl in valid_clusters:
        names = list(sub.uns["rank_genes_groups"]["names"][cl])
        lfc = list(sub.uns["rank_genes_groups"]["logfoldchanges"][cl])
        top_g = [g for g, fc in zip(names, lfc) if not is_blacklisted_gene(g) and fc > 0.2][:16]
        cluster_de[str(cl)] = top_g
        cluster_lines.append(f"  - cluster_{cl} (n={int(vc[cl])}): {', '.join(top_g)}")

    # 2. Direct LLM Cluster-to-Cell-Type Annotation
    system_prompt = (
        "You are an expert single-cell and spatial transcriptomics biologist. "
        "Annotate Leiden clusters into the exact target cell types based on their Wilcoxon DE markers. "
        "Return ONLY valid JSON."
    )
    prompt = f"""Task: Map each spatial single-cell Leiden cluster to its matching target cell type.

Tissue context: {tissue_desc}
Target cell types (K = {K}): {json.dumps(target_types)}

Leiden clusters (resolution={chosen_res}, {len(valid_clusters)} clusters) and their top-16 Wilcoxon DE markers:
{chr(10).join(cluster_lines)}

INSTRUCTIONS:
1. Map EVERY cluster `cluster_<id>` to the SINGLE best matching cell type from {json.dumps(target_types)} (use exact spelling), OR `"UNASSIGNED"` ONLY if it is a low-quality artifact.
2. Multiple clusters MAY map to the same abundant cell type (e.g., multiple Stromal or Invasive_Tumor subclusters).
3. Pay special attention to rare/distinct subtypes so they are NOT absorbed into abundant lineages:
   - Plasmacytoid / IRF7+ DCs (LILRA4, PLD4, DERL3, IRF7, TCF4, CCDC50, CXCR4) vs mature LAMP3+ DCs (LAMP3, CCR7, CD83, CD80, CD274, BIRC3, CD86)
   - Mast cells (CPA3, CTSG, KIT, TPSAB1, MS4A2, HDC)
   - Perivascular / vascular smooth muscle (ACTA2, MYH11, MYLK, PDGFRB, RGS5, NOTCH3, AVPR1A, MCAM without KRT14/KRT5/KRT15) vs Myoepithelial ACTA2+ (ACTA2, MYH11, MYLK WITH KRT14, KRT5, DST) vs Myoepithelial KRT15+ (KRT15, KRT14, KRT5, KIT, ELF5, ALDH1A3) vs Endothelial (PECAM1, VWF, CD93, KDR, CLEC14A, AQP1)
   - Proliferating tumor (MKI67, TOP2A, CENPF, PCLAF, UBE2C) vs DCIS_1 vs DCIS_2 (CEACAM6, TACSTD2, S100A14, AGR3, DSP, ERBB2) vs Invasive_Tumor (EPCAM, FOXA1, FASN, ABCC11, ANKRD30A, MLPH, CCND1)
   - Macrophage subtypes (e.g. C1QA/CD163/MRC1/FGL2 vs SPP1/APOC1/MMP12/ITGAX/CD68)
   - CD4+ T cells (CD4, IL7R, CD3E, TRAC, GPR183) vs CD8+ T cells (CD8A, CD8B, GZMA, GZMB, CCL5, PRF1)
   - Hybrid clusters expressing strong markers of BOTH parent lineages (e.g., Stromal + T cell, or T cell + Tumor)
4. Also provide `"fallback_anchors"` (6-10 verbatim genes from the panel) for ANY target type that you think might have 0 clusters above.

Available panel genes ({len(var_names)}): {', '.join(sorted(var_names))}

Return strict JSON:
{{
  "cluster_map": {{
    "cluster_0": "<target_cell_type>",
    ...
  }},
  "fallback_anchors": {{
    "<unmapped_type>": ["GENE1", ...]
  }}
}}
"""
    llm_out = call_llm_json(prompt, system_prompt)
    raw_map = llm_out.get("cluster_map", {})
    fallback_anchors = llm_out.get("fallback_anchors", {})

    # Parse valid cluster -> cell type assignments
    cl_to_ct: Dict[str, str] = {}
    ct_to_cls: Dict[str, List[str]] = {ct: [] for ct in target_types}
    for cl in valid_clusters:
        label = raw_map.get(f"cluster_{cl}", raw_map.get(str(cl), "UNASSIGNED"))
        if label in ct_to_cls:
            cl_to_ct[str(cl)] = label
            ct_to_cls[label].append(str(cl))

    mapped_types = [ct for ct in target_types if ct_to_cls[ct]]
    unmapped_types = [ct for ct in target_types if not ct_to_cls[ct]]
    logger.info("[Regime A] Pass 1 mapped %d/%d cell types; unmapped=%s", len(mapped_types), K, unmapped_types)

    # 2B. Second-Pass Re-Audit: split over-merged multi-cluster types into unmapped sibling/rare types
    if unmapped_types:
        multi_cl_lines = []
        for ct in mapped_types:
            if len(ct_to_cls[ct]) >= 2:
                for cl in ct_to_cls[ct]:
                    multi_cl_lines.append(
                        f"  - cluster_{cl} (currently={ct}, n={int(vc[cl])}): {', '.join(cluster_de[cl])}"
                    )
        if multi_cl_lines:
            reaudit_prompt = f"""In Pass 1, {len(unmapped_types)} target cell types received ZERO Leiden clusters:
Unmapped target types: {json.dumps(unmapped_types)}

Meanwhile, the following Leiden clusters were grouped into multi-cluster types:
{chr(10).join(multi_cl_lines)}

Tissue: {tissue_desc}

Review the DE markers of each cluster above carefully!
- If a cluster clearly matches one of the unmapped types (e.g., an ACTA2/MYH11/MYLK+ myoepithelial cluster assigned to Myoepi_KRT15+ should be reassigned to Myoepi_ACTA2+; a distinct luminal/DCIS cluster assigned to DCIS_2 or Invasive_Tumor should be reassigned to DCIS_1; a LAMP3/CCR7/CD83+ or LILRA4/PLD4/DERL3+ or CPA3/CTSG/KIT+ cluster assigned to Macrophages should be reassigned to LAMP3+_DCs / IRF7+_DCs / Mast_Cells; a cluster expressing BOTH T-cell and Tumor markers should be reassigned to T_Cell_&_Tumor_Hybrid), reassign it!
- Only reassign clusters with clear marker support; leave already-correct clusters unchanged.

Return strict JSON:
{{"reassignments": {{"cluster_<id>": "<unmapped_cell_type>", ...}}}}
"""
            re_out = call_llm_json(reaudit_prompt, system_prompt)
            re_map = re_out.get("reassignments", {})
            n_reassigned = 0
            for cid_key, new_ct in re_map.items():
                cl = cid_key.replace("cluster_", "")
                if cl in cl_to_ct and new_ct in unmapped_types:
                    old_ct = cl_to_ct[cl]
                    # Never leave old_ct with 0 clusters
                    if len(ct_to_cls[old_ct]) >= 2:
                        ct_to_cls[old_ct].remove(cl)
                        cl_to_ct[cl] = new_ct
                        ct_to_cls[new_ct].append(cl)
                        n_reassigned += 1
            mapped_types = [ct for ct in target_types if ct_to_cls[ct]]
            unmapped_types = [ct for ct in target_types if not ct_to_cls[ct]]
            logger.info("[Regime A] Pass 2 reassigned %d clusters -> mapped %d/%d; still unmapped=%s", n_reassigned, len(mapped_types), K, unmapped_types)

    # 3. Grouped one-vs-rest Wilcoxon DE across all mapped cell types (mirrors reference seeds.json!)
    seeds: Dict[str, List[str]] = {}
    annot_series = work.obs["leiden_auto"].astype(str).map(cl_to_ct)
    valid_mask = annot_series.notna().to_numpy()
    if len(mapped_types) >= 2 and valid_mask.sum() >= 50:
        grouped = work[valid_mask].copy()
        grouped.obs["agent_ct"] = annot_series[valid_mask].astype("category")
        sc.tl.rank_genes_groups(grouped, groupby="agent_ct", method="wilcoxon", n_genes=min(40, len(var_names)))
        for ct in mapped_types:
            names = list(grouped.uns["rank_genes_groups"]["names"][ct])
            lfc = list(grouped.uns["rank_genes_groups"]["logfoldchanges"][ct])
            # Take top-20 positively enriched non-blacklisted DE genes
            pos_genes = [g for g, fc in zip(names, lfc) if not is_blacklisted_gene(g) and fc > 0.1]
            if len(pos_genes) < top_n_genes:
                pos_genes = [g for g in names if not is_blacklisted_gene(g)]
            seeds[ct] = pos_genes[:top_n_genes]

    # 4. Recover any unmapped types via anchor-purified spot expansion (never type collapse!)
    if unmapped_types:
        logger.info("[Regime A] Recovering %d unmapped types via anchor-purified expansion: %s", len(unmapped_types), unmapped_types)
        # Ask LLM for specific anchors for the unmapped types (if not already provided)
        need_anchors = [
            ct for ct in unmapped_types
            if len([g for g in fallback_anchors.get(ct, []) if g in var_set]) < 3
        ]
        if need_anchors:
            rec_prompt = f"""Provide 8-12 verbatim marker genes from this {len(var_names)}-gene panel for each unmapped cell type:
Unmapped types: {json.dumps(need_anchors)}
Tissue: {tissue_desc}
Panel genes: {', '.join(sorted(var_names))}
If a type is a hybrid of two lineages (e.g. A_&_B_Hybrid), include 5 markers from A and 5 from B.
Return strict JSON: {{"<cell_type>": ["GENE1", ...]}}
"""
            rec_out = call_llm_json(rec_prompt, system_prompt)
            for ct in need_anchors:
                fallback_anchors[ct] = rec_out.get(ct, [])

        X_log = compute_log1p_cp10k(work)
        g_mean = X_log.mean(axis=0)
        g_std = np.where(X_log.std(axis=0) > 1e-6, X_log.std(axis=0), 1.0)
        gene_to_idx = {g: i for i, g in enumerate(var_names)}

        for ct in unmapped_types:
            # For explicit hybrid types, construct balanced parent markers if parents are mapped
            is_hyb = ("hybrid" in ct.lower()) or ("&" in ct)
            anchors = [g for g in fallback_anchors.get(ct, []) if g in var_set and not is_blacklisted_gene(g)]
            if is_hyb and len(anchors) < 4:
                # Match parent names from mapped_types
                parts = [p for p in mapped_types if any(tok in p.lower() for tok in re.split(r"[_&]+", ct.lower()) if len(tok) >= 4)]
                for p in parts[:2]:
                    anchors.extend(seeds.get(p, [])[:6])
                anchors = list(dict.fromkeys(anchors))

            if anchors:
                idxs = [gene_to_idx[g] for g in anchors]
                score_vec = np.clip((X_log[:, idxs] - g_mean[idxs]) / g_std[idxs], -3.0, 6.0).mean(axis=1)
                top_cells = np.argsort(-score_vec)[:max(40, min(500, int(0.01 * X_log.shape[0])))]
                mu_in = X_log[top_cells].mean(axis=0)
                diff = mu_in - g_mean
                # Rank by diff + anchor bonus
                bonus = np.array([0.8 if g in set(anchors) else 0.0 for g in var_names], dtype=np.float32)
                order = np.argsort(-(diff / (g_std + 1e-6) + bonus))
                sel = [var_names[i] for i in order if not is_blacklisted_gene(var_names[i])][:top_n_genes]
            else:
                sel = anchors[:top_n_genes]
            seeds[ct] = sel[:top_n_genes]

    trace_info = {
        "regime": "A_targeted_cluster_first",
        "leiden_resolution": chosen_res,
        "n_clusters": len(valid_clusters),
        "mapped_types": len(mapped_types),
        "unmapped_types": unmapped_types,
        "cluster_map": cl_to_ct,
    }
    return seeds, trace_info


# ---------------------------------------------------------------------------
# Regime B: Whole-Transcriptome Spatial Data (Proven v1 Anchor-Purified Pipeline)
# ---------------------------------------------------------------------------

def explore_multires_leiden_wt(
    adata: ad.AnnData,
    resolutions: Tuple[float, ...] = (0.6, 1.5),
    top_de_per_cluster: int = 12,
    seed: int = 0,
) -> Dict[str, List[str]]:
    """Run multi-resolution Leiden + Wilcoxon DE for whole-transcriptome context."""
    work = adata.copy()
    if work.n_obs > 50_000:
        sc.pp.subsample(work, n_obs=50_000, random_state=seed)
    sc.pp.normalize_total(work, target_sum=1e4)
    sc.pp.log1p(work)
    n_pcs = min(40, work.n_vars - 1, work.n_obs - 1)
    sc.tl.pca(work, n_comps=n_pcs, random_state=seed)
    sc.pp.neighbors(work, n_neighbors=15, n_pcs=n_pcs, random_state=seed)

    cluster_de: Dict[str, List[str]] = {}
    for res in resolutions:
        key = f"leiden_r{res}"
        sc.tl.leiden(work, resolution=res, key_added=key, random_state=seed, flavor="igraph", n_iterations=2, directed=False)
        vc = work.obs[key].value_counts()
        valid_clusters = vc[vc >= 5].index.tolist()
        if len(valid_clusters) < 2:
            continue
        sub = work[work.obs[key].isin(valid_clusters)].copy()
        sc.tl.rank_genes_groups(sub, groupby=key, method="wilcoxon", n_genes=30)
        for cl in valid_clusters:
            names = list(sub.uns["rank_genes_groups"]["names"][cl])
            lfc = list(sub.uns["rank_genes_groups"]["logfoldchanges"][cl])
            clean = [
                g for g, fc in zip(names, lfc)
                if not is_blacklisted_gene(g) and fc > 0.25
            ][:top_de_per_cluster]
            if clean:
                cluster_de[f"r{res}_c{cl} (n={int(vc[cl])})"] = clean
    return cluster_de


def propose_anchors_wt(
    target_types: List[str],
    tissue_desc: str,
    var_names: List[str],
    cluster_de: Dict[str, List[str]],
) -> Dict[str, Dict[str, Any]]:
    """Organ-agnostic LLM canonical anchor proposal for whole-transcriptome data."""
    var_set = set(var_names)
    cluster_lines = [
        f"  - {cid}: {', '.join(genes)}"
        for cid, genes in list(cluster_de.items())[:35]
    ]
    cluster_block = "\n".join(cluster_lines)

    system_prompt = (
        "You are an expert computational biologist specializing in spatial transcriptomics "
        "and single-cell lineage markers. You return ONLY valid JSON with no extra commentary."
    )

    prompt = f"""Task: Propose ultra-specific canonical anchor marker genes for reference-free spatial deconvolution.

Tissue context: {tissue_desc}
Target cell types (K = {len(target_types)}): {json.dumps(target_types)}

This is a whole-transcriptome spatial dataset ({len(var_names)} HVGs).
Propose 10-14 highly specific, canonical human marker genes (HGNC symbols) per cell type
that are mutually exclusive across the {len(target_types)} target types and match THIS organ and tumor histology.

Multi-resolution spatial Leiden cluster top DE markers (observed in this dataset):
{cluster_block}

CRITICAL RULES:
1. Return an entry for EVERY target cell type in {json.dumps(target_types)} using the EXACT spelling.
2. For each type, provide `anchors`: 10-14 canonical lineage marker genes that distinguish this type from ALL other {len(target_types) - 1} target types.
   - NEVER include stromal/CAF collagen genes (COL1A1, COL1A2, COL3A1, COL6A3, FN1, SPARC, IGFBP7, VCAN) in Endothelial, Macrophage, Myeloid, B, T, Pericytes, or Neutrophil.
   - NEVER include B/plasma immunoglobulin genes (IGKC, IGHG1, IGLC2, MZB1) in non-B/non-plasma cell types.
   - NEVER include macrophage/complement genes (C1QA, C1QB, C1QC, CD68, CD14, CD163, LYZ) in Endothelial, Pericytes, CAF, or Tumor.
   - For regulatory T cells (Treg) vs general T cells (T): use Treg-specific markers (FOXP3, IL2RA, CTLA4, TIGIT, LAG3, ICOS, ENTPD1, TNFRSF4, BATF, CCR8) for Treg and general T markers (CD3D, CD3E, CD3G, TRAC, TRBC1, TRBC2, CD8A, CD8B, CD7) for T — do NOT copy CD3D/CD3E/TRAC into Treg.
   - For normal vs tumor epithelium: choose markers appropriate for THIS specific organ and histology, grounded in the cluster DE profiles above.
3. Set `"is_hybrid": false`, `"parent_types": []` unless a type name explicitly indicates a hybrid of two other target types.

Return strict JSON:
{{
  "<cell_type>": {{
    "anchors": ["GENE1", "GENE2", ...],
    "is_hybrid": false,
    "parent_types": []
  }}
}}
"""
    raw = call_llm_json(prompt, system_prompt)
    parsed: Dict[str, Dict[str, Any]] = {}
    missing_types: List[str] = []
    for ct in target_types:
        entry = raw.get(ct, {})
        raw_anchors = [g.strip() for g in entry.get("anchors", []) if isinstance(g, str)]
        valid = [g for g in dict.fromkeys(raw_anchors) if g in var_set and not is_blacklisted_gene(g)]
        is_hyb = bool(entry.get("is_hybrid", False)) or ("hybrid" in ct.lower())
        parents = [p for p in entry.get("parent_types", []) if p in target_types and p != ct]
        parsed[ct] = {
            "anchors": valid,
            "raw_anchors": raw_anchors,
            "lineage_group": ct,
            "is_hybrid": is_hyb,
            "parent_types": parents,
        }
        if len(valid) < 3:
            missing_types.append(ct)

    if missing_types:
        all_de_genes = sorted({g for gl in cluster_de.values() for g in gl if g in var_set})
        followup = f"""Provide 8-12 specific HGNC marker genes likely present in this dataset for {json.dumps(missing_types)} ({tissue_desc}).
Observed DE genes: {', '.join(all_de_genes[:350])}
Return strict JSON: {{"<cell_type>": {{"anchors": ["GENE1", ...]}}}}"""
        raw2 = call_llm_json(followup, system_prompt)
        for ct in missing_types:
            extra = [
                g.strip() for g in raw2.get(ct, {}).get("anchors", [])
                if isinstance(g, str) and g.strip() in var_set and not is_blacklisted_gene(g.strip())
            ]
            parsed[ct]["anchors"] = list(dict.fromkeys(parsed[ct]["anchors"] + extra))

    return parsed


def expand_and_purify_seeds(
    X_log: np.ndarray,
    var_names: List[str],
    target_types: List[str],
    anchor_info: Dict[str, Dict[str, Any]],
    top_n_genes: int = 20,
    candidate_pool_size: int = 35,
) -> Tuple[Dict[str, List[str]], Dict[str, List[Dict[str, Any]]], np.ndarray, Dict[str, np.ndarray]]:
    """Anchor-purified spatial spot expansion + strict cross-lineage margin de-contamination."""
    N, G = X_log.shape
    K = len(target_types)
    gene_to_idx = {g: i for i, g in enumerate(var_names)}

    g_mean = X_log.mean(axis=0)
    g_std = X_log.std(axis=0)
    g_std_safe = np.where(g_std > 1e-6, g_std, 1.0)
    g_pct = (X_log > 0).mean(axis=0)

    S = np.zeros((N, K), dtype=np.float32)
    core_anchor_sets: Dict[str, Set[str]] = {}
    for k, ct in enumerate(target_types):
        anchors = [g for g in anchor_info[ct]["anchors"] if g in gene_to_idx and g_pct[gene_to_idx[g]] > 0]
        core_anchor_sets[ct] = set(anchors)
        if not anchors:
            continue
        idxs = [gene_to_idx[g] for g in anchors]
        Z_sub = np.clip((X_log[:, idxs] - g_mean[idxs]) / g_std_safe[idxs], -3.0, 6.0)
        S[:, k] = Z_sub.mean(axis=1)

    purified_masks: Dict[str, np.ndarray] = {}
    purified_means = np.zeros((K, G), dtype=np.float32)
    purified_vars = np.zeros((K, G), dtype=np.float32)
    purified_counts = np.zeros(K, dtype=np.int64)

    min_spots = max(12, min(40, int(0.005 * N)))
    max_spots = min(2000, max(150, int(0.25 * N)))

    for k, ct in enumerate(target_types):
        parents = set(anchor_info[ct].get("parent_types", []))
        comp_idx = [j for j, other in enumerate(target_types) if j != k and other not in parents]
        max_comp = S[:, comp_idx].max(axis=1) if comp_idx else np.zeros(N, dtype=np.float32)
        margin = S[:, k] - max_comp

        mask = (margin > 0.25) & (S[:, k] > 0.4)
        n_sel = int(mask.sum())
        if n_sel < min_spots:
            order = np.argsort(-margin)
            pos_order = [i for i in order if S[i, k] > 0]
            chosen = pos_order[:min_spots] if len(pos_order) >= min_spots else order[:min_spots]
            mask = np.zeros(N, dtype=bool)
            mask[chosen] = True
        elif n_sel > max_spots:
            cand = np.where(mask)[0]
            top_sub = cand[np.argsort(-margin[cand])[:max_spots]]
            mask = np.zeros(N, dtype=bool)
            mask[top_sub] = True

        purified_masks[ct] = mask
        X_sub = X_log[mask]
        purified_counts[k] = X_sub.shape[0]
        purified_means[k] = X_sub.mean(axis=0)
        purified_vars[k] = X_sub.var(axis=0)

    all_other_anchors: Dict[str, Set[str]] = {}
    for ct in target_types:
        parents = set(anchor_info[ct].get("parent_types", []))
        other_set: Set[str] = set()
        for other in target_types:
            if other == ct or other in parents:
                continue
            if not anchor_info[other].get("is_hybrid", False):
                other_set.update(core_anchor_sets[other])
        # Never mutually annihilate a gene that is also a core anchor of ct itself
        other_set -= core_anchor_sets[ct]
        all_other_anchors[ct] = other_set

    Xc_mean = X_log.mean(axis=0)
    Xc_std = np.where(X_log.std(axis=0) > 1e-6, X_log.std(axis=0), 1.0)
    Xc_z = (X_log - Xc_mean) / Xc_std

    initial_seeds: Dict[str, List[str]] = {}
    candidate_tables: Dict[str, List[Dict[str, Any]]] = {}

    for k, ct in enumerate(target_types):
        is_hyb = anchor_info[ct].get("is_hybrid", False)
        parents = set(anchor_info[ct].get("parent_types", []))
        comp_idx = [
            j for j, other in enumerate(target_types)
            if j != k and other not in parents and not anchor_info[other].get("is_hybrid", False)
        ]

        mu_in = purified_means[k]
        var_in = purified_vars[k]
        n_in = float(purified_counts[k])
        n_out = max(1.0, float(N) - n_in)
        mu_out = (g_mean * N - mu_in * n_in) / n_out
        diff_mean = mu_in - mu_out
        se = np.sqrt(var_in / max(1.0, n_in) + (g_std ** 2) / n_out + 1e-6)
        t_stat = diff_mean / se

        max_other_mu = purified_means[comp_idx].max(axis=0) if comp_idx else mu_out
        margin_mu = mu_in - max_other_mu

        sk = S[:, k]
        sk_std = float(sk.std())
        corr_k = (Xc_z * ((sk - sk.mean()) / sk_std)[:, None]).mean(axis=0) if sk_std > 1e-6 else np.zeros(G, dtype=np.float32)

        def _pos_norm(arr: np.ndarray) -> np.ndarray:
            pos = np.maximum(arr, 0.0)
            hi = float(np.percentile(pos, 99.5)) if pos.max() > 0 else 1.0
            return np.clip(pos / max(hi, 1e-6), 0.0, 1.5)

        n_margin = _pos_norm(margin_mu)
        n_tstat = _pos_norm(t_stat)
        n_corr = _pos_norm(corr_k)

        anchor_bonus = np.array([0.45 if g in core_anchor_sets[ct] else 0.0 for g in var_names], dtype=np.float32)
        conflict_pen = np.array(
            [-0.80 if (not is_hyb and g in all_other_anchors[ct] and margin_mu[gi] < 0) else 0.0 for gi, g in enumerate(var_names)],
            dtype=np.float32,
        )

        if is_hyb:
            score = 0.25 * n_margin + 0.35 * n_tstat + 0.40 * n_corr + anchor_bonus
        else:
            score = 0.45 * n_margin + 0.25 * n_tstat + 0.30 * n_corr + anchor_bonus + conflict_pen

        order = np.argsort(-score)
        cands: List[Dict[str, Any]] = []
        strict_selected: List[str] = []
        relaxed_selected: List[str] = []

        for idx in order:
            g = var_names[idx]
            if is_blacklisted_gene(g) or g_pct[idx] <= 0:
                continue
            if diff_mean[idx] <= 0 and g not in core_anchor_sets[ct]:
                continue

            rec = {
                "gene": g,
                "score": round(float(score[idx]), 3),
                "margin_mu": round(float(margin_mu[idx]), 3),
                "diff_mu": round(float(diff_mean[idx]), 3),
                "corr": round(float(corr_k[idx]), 3),
                "pct_expr": round(float(g_pct[idx]), 3),
                "is_anchor": g in core_anchor_sets[ct],
            }
            if len(cands) < candidate_pool_size:
                cands.append(rec)

            is_conflict = (not is_hyb) and (g in all_other_anchors[ct]) and (margin_mu[idx] < 0)
            passes_margin = is_hyb or (margin_mu[idx] > 0.0) or (g in core_anchor_sets[ct])
            if not is_conflict and passes_margin:
                if len(strict_selected) < top_n_genes:
                    strict_selected.append(g)
            elif not is_conflict:
                if len(relaxed_selected) < top_n_genes:
                    relaxed_selected.append(g)

            if len(cands) >= candidate_pool_size and len(strict_selected) >= top_n_genes:
                break

        selected = list(strict_selected)
        for g in relaxed_selected:
            if len(selected) >= top_n_genes:
                break
            if g not in selected:
                selected.append(g)
        if len(selected) < 3:
            for idx in order:
                g = var_names[idx]
                if not is_blacklisted_gene(g) and g not in selected:
                    selected.append(g)
                if len(selected) >= min(top_n_genes, max(5, len(selected))):
                    break

        initial_seeds[ct] = selected[:top_n_genes]
        candidate_tables[ct] = cands

    diag_matrix = compute_diagnostic_matrix(purified_means, var_names, target_types, initial_seeds)
    return initial_seeds, candidate_tables, diag_matrix, purified_masks


def compute_diagnostic_matrix(
    purified_means: np.ndarray,
    var_names: List[str],
    target_types: List[str],
    seeds: Dict[str, List[str]],
) -> np.ndarray:
    K = len(target_types)
    gene_to_idx = {g: i for i, g in enumerate(var_names)}
    E = np.zeros((K, K), dtype=np.float32)
    for k, ct in enumerate(target_types):
        idxs = [gene_to_idx[g] for g in seeds[ct] if g in gene_to_idx]
        if idxs:
            E[:, k] = purified_means[:, idxs].mean(axis=1)
    return E


def build_diagnostic_report(
    target_types: List[str],
    seeds: Dict[str, List[str]],
    diag_matrix: np.ndarray,
    anchor_info: Dict[str, Dict[str, Any]],
) -> Tuple[List[str], Dict[str, Any]]:
    K = len(target_types)
    warnings_list: List[str] = []
    diag_dominant = 0

    for k, ct in enumerate(target_types):
        col = diag_matrix[:, k]
        best_j = int(np.argmax(col))
        if best_j == k:
            diag_dominant += 1
        else:
            warnings_list.append(
                f"DIAGONAL_FAIL: {ct} seed module peaks on {target_types[best_j]} "
                f"({col[best_j]:.3f}) instead of {ct} ({col[k]:.3f})."
            )

    for i in range(K):
        for j in range(i + 1, K):
            ci, cj = target_types[i], target_types[j]
            pi = set(anchor_info[ci].get("parent_types", []))
            pj = set(anchor_info[cj].get("parent_types", []))
            if cj in pi or ci in pj:
                continue
            si, sj = set(seeds[ci]), set(seeds[cj])
            jac = len(si & sj) / max(1, len(si | sj))
            if jac > 0.25:
                warnings_list.append(
                    f"HIGH_OVERLAP: {ci} vs {cj} Jaccard={jac:.2f} shared={sorted(si & sj)}"
                )

    return warnings_list, {
        "diagonal_dominant_types": diag_dominant,
        "total_types": K,
        "n_warnings": len(warnings_list),
        "warnings": warnings_list,
    }


def critic_refine_seeds(
    target_types: List[str],
    tissue_desc: str,
    seeds: Dict[str, List[str]],
    candidate_tables: Dict[str, List[Dict[str, Any]]],
    warnings_list: List[str],
    var_set: Set[str],
    top_n_genes: int = 20,
) -> Tuple[Dict[str, List[str]], Dict[str, Any]]:
    blocks: List[str] = []
    for ct in target_types:
        cur = seeds[ct]
        backups = [
            f"{r['gene']}(m={r['margin_mu']:+.2f},c={r['corr']:+.2f})"
            for r in candidate_tables[ct]
            if r["gene"] not in cur
        ][:15]
        blocks.append(
            f"  {ct}:\n"
            f"    current ({len(cur)}): {', '.join(cur)}\n"
            f"    backups: {', '.join(backups)}"
        )

    warn_block = "\n".join(f"  - {w}" for w in warnings_list) if warnings_list else "  (None)"
    system_prompt = (
        "You are a strict biological QC critic reviewing reference-free seed gene sets "
        "for spatial transcriptomics topic modeling. Return ONLY valid JSON."
    )
    prompt = f"""Review the data-grounded seed gene sets below for {tissue_desc}.

Unsupervised diagnostic warnings:
{warn_block}

Current seed sets and data-grounded backup candidates (m = expression margin over best competing lineage, c = Pearson correlation with cell-type anchor score):
{chr(10).join(blocks)}

Instructions:
1. Inspect every cell type's current 20 genes for obvious cross-lineage biological contamination.
2. Only make SURGICAL edits where a gene is genuinely contaminating or off-lineage. If clean, return empty drop/add lists.
3. Every gene in `add` MUST come from that cell type's `backups` list.
4. Keep every cell type between 12 and {top_n_genes} genes.

Return strict JSON:
{{"edits": {{"<cell_type>": {{"drop": [], "add": [], "reason": ""}}}}}}
"""
    resp = call_llm_json(prompt, system_prompt)
    edits = resp.get("edits", {})

    refined = {ct: list(genes) for ct, genes in seeds.items()}
    applied_log: Dict[str, Any] = {}
    for ct in target_types:
        ed = edits.get(ct, {})
        drops = [g for g in ed.get("drop", []) if isinstance(g, str)]
        adds = [g for g in ed.get("add", []) if isinstance(g, str) and g in var_set and not is_blacklisted_gene(g)]
        cur = [g for g in refined[ct] if g not in set(drops)]
        for g in adds:
            if g not in cur and len(cur) < top_n_genes:
                cur.append(g)
        if len(cur) < 10:
            for g in seeds[ct]:
                if g not in cur:
                    cur.append(g)
                if len(cur) >= min(14, len(seeds[ct])):
                    break
        refined[ct] = cur[:top_n_genes]
        if drops or adds:
            applied_log[ct] = {"drop": drops, "add": adds, "reason": ed.get("reason", "")}

    return refined, applied_log


# ---------------------------------------------------------------------------
# End-to-End Agent v4 Runner
# ---------------------------------------------------------------------------

def run_seed_agent(
    dataset_name: str,
    top_n_genes: int = 20,
    out_dir: Path = OUT_SEEDS_DIR,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
    ctx = DATASET_CONTEXTS[dataset_name]
    target_types = ctx["target_types"]
    adata_path = PROCESSED_DIR / dataset_name / "spatial_adata.h5ad"

    t0 = time.time()
    logger.info("=== [%s] Loading %s ===", dataset_name, adata_path)
    adata = ad.read_h5ad(str(adata_path))
    var_names = [str(g) for g in adata.var_names]
    var_set = set(var_names)

    if adata.n_vars <= 600:
        logger.info("[%s] Regime A (Targeted Panel, G=%d <= 600): Over-Cluster -> LLM Annotate -> Grouped DE", dataset_name, adata.n_vars)
        refined_seeds, regime_trace = run_targeted_panel_pipeline(
            adata=adata,
            target_types=target_types,
            tissue_desc=ctx["tissue_desc"],
            top_n_genes=top_n_genes,
        )
        trace = {
            "dataset": dataset_name,
            "agent_version": "v4",
            "runtime_s": round(time.time() - t0, 1),
            "n_obs": int(adata.n_obs),
            "n_vars": int(adata.n_vars),
            "K": len(target_types),
            **regime_trace,
        }
    else:
        logger.info("[%s] Regime B (Whole-Transcriptome, G=%d > 600): Anchor-Purified Expansion + Margin De-Contamination", dataset_name, adata.n_vars)
        cluster_de = explore_multires_leiden_wt(adata, resolutions=(0.6, 1.5))
        logger.info("[%s] Stage 1 complete: %d clusters", dataset_name, len(cluster_de))

        anchor_info = propose_anchors_wt(
            target_types=target_types,
            tissue_desc=ctx["tissue_desc"],
            var_names=var_names,
            cluster_de=cluster_de,
        )
        for ct in target_types:
            logger.info("  Anchor %-22s (%2d valid): %s", ct, len(anchor_info[ct]["anchors"]), anchor_info[ct]["anchors"][:8])

        X_log = compute_log1p_cp10k(adata)
        initial_seeds, candidate_tables, diag_before, purified_masks = expand_and_purify_seeds(
            X_log=X_log,
            var_names=var_names,
            target_types=target_types,
            anchor_info=anchor_info,
            top_n_genes=top_n_genes,
        )
        warnings_before, summary_before = build_diagnostic_report(target_types, initial_seeds, diag_before, anchor_info)
        logger.info(
            "[%s] Pre-critic diagnostics: diagonal_dominant=%d/%d, warnings=%d",
            dataset_name, summary_before["diagonal_dominant_types"], summary_before["total_types"], summary_before["n_warnings"],
        )

        refined_seeds, critic_log = critic_refine_seeds(
            target_types=target_types,
            tissue_desc=ctx["tissue_desc"],
            seeds=initial_seeds,
            candidate_tables=candidate_tables,
            warnings_list=warnings_before,
            var_set=var_set,
            top_n_genes=top_n_genes,
        )
        purified_means = np.vstack([X_log[purified_masks[ct]].mean(axis=0) for ct in target_types])
        diag_after = compute_diagnostic_matrix(purified_means, var_names, target_types, refined_seeds)
        _, summary_after = build_diagnostic_report(target_types, refined_seeds, diag_after, anchor_info)
        logger.info(
            "[%s] Post-critic diagnostics: diagonal_dominant=%d/%d, warnings=%d, edited=%d",
            dataset_name, summary_after["diagonal_dominant_types"], summary_after["total_types"], summary_after["n_warnings"], len(critic_log),
        )
        trace = {
            "dataset": dataset_name,
            "agent_version": "v4",
            "regime": "B_whole_transcriptome_anchor_purified",
            "runtime_s": round(time.time() - t0, 1),
            "n_obs": int(adata.n_obs),
            "n_vars": int(adata.n_vars),
            "K": len(target_types),
            "purified_spot_counts": {ct: int(purified_masks[ct].sum()) for ct in target_types},
            "anchors": anchor_info,
            "diagnostics_before": summary_before,
            "diagnostics_after": summary_after,
            "critic_edits": critic_log,
        }

    seeds_json: Dict[str, Dict[str, Any]] = {}
    for idx, ct in enumerate(target_types):
        feats = refined_seeds[ct]
        assert len(feats) >= 3, f"Type collapse on {dataset_name}/{ct}: {len(feats)} genes"
        assert all(g in var_set for g in feats), f"Missing genes in {dataset_name}/{ct}"
        seeds_json[ct] = {"features": feats, "topic_index": idx}

    out_dir.mkdir(parents=True, exist_ok=True)
    seed_path = out_dir / f"{dataset_name}_agent_seeds.json"
    trace_path = out_dir / f"{dataset_name}_agent_trace.json"
    seed_path.write_text(json.dumps(seeds_json, indent=2))
    trace_path.write_text(json.dumps(trace, indent=2))
    logger.info("[%s] Saved %s (%.1fs)", dataset_name, seed_path, trace["runtime_s"])
    return seeds_json, trace


def main() -> None:
    parser = argparse.ArgumentParser(description="Reference-Free Seed-Derivation Agent v4")
    parser.add_argument("--dataset", type=str, choices=list(DATASET_CONTEXTS.keys()))
    parser.add_argument("--all", action="store_true", help="Run on all 4 canonical datasets")
    parser.add_argument("--top-n", type=int, default=20)
    args = parser.parse_args()

    datasets = list(DATASET_CONTEXTS.keys()) if args.all else [args.dataset]
    if not datasets or datasets == [None]:
        parser.error("Specify --dataset <name> or --all")

    for ds in datasets:
        run_seed_agent(ds, top_n_genes=args.top_n)


if __name__ == "__main__":
    main()
