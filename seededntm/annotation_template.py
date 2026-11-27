"""Interactive annotation template utilities for SeedTopic reference-free pipeline.

Provides:
- generate_annotation_prompt(): Build structured LLM prompts for cluster annotation
- fetch_reference_markers(): Retrieve canonical markers from multiple databases
- parse_annotation_response(): Robustly parse LLM JSON annotation responses
"""

from __future__ import annotations

import difflib
import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# Curated canonical markers for well-known lineages. These supplement database
# results which often miss key markers (e.g., TCR genes for T cells).
_CURATED_CANONICAL_MARKERS: Dict[str, List[str]] = {
    "T": ["CD3D", "CD3E", "CD3G", "TRAC", "TRBC1", "TRBC2", "CD8A", "CD8B",
          "CD4", "GZMA", "GZMB", "GZMK", "NKG7", "PRF1", "CCL5", "IL7R",
          "CD52", "CORO1A", "LIMD2", "PTPRC"],
    "CD4_T": ["CD3D", "CD3E", "CD4", "IL7R", "CCR7", "TCF7", "LEF1",
              "SELL", "CD27", "CD28", "TRAC", "TRBC1", "TRBC2", "CD52"],
    "CD8_T": ["CD3D", "CD3E", "CD8A", "CD8B", "GZMA", "GZMB", "GZMK",
              "PRF1", "NKG7", "CCL5", "TRAC", "TRBC1", "TRBC2", "IFNG"],
    "Treg": ["FOXP3", "IL2RA", "CTLA4", "ICOS", "TIGIT", "ENTPD1", "TNFRSF4",
             "TNFRSF18", "BATF", "IKZF2", "LAG3", "CD3D", "CD3E", "CD4"],
    "B": ["CD79A", "CD79B", "MS4A1", "CD19", "CD22", "BANK1", "PAX5",
          "IGKC", "IGHM", "IGHG1", "IGLC1", "MZB1", "JCHAIN", "XBP1",
          "IGHG4", "IGHA1", "CR2"],
    "Myeloid": ["CD68", "CD14", "CD163", "CSF1R", "ITGAM", "C1QA", "C1QB",
                "AIF1", "LYZ", "FCER1G", "TYROBP", "FCGR3A", "S100A8", "S100A9",
                "HLA-DRA", "HLA-DRB1"],
    "Macrophage": ["CD68", "CD163", "C1QA", "C1QB", "CSF1R", "APOE",
                   "MRC1", "TREM2", "AIF1", "TYROBP", "LYZ", "FCGR3A"],
    "Dendritic": ["ITGAX", "CD1C", "CLEC9A", "CLEC10A", "FCER1A", "IRF8",
                  "IRF7", "LAMP3", "CCR7", "HLA-DRA", "HLA-DRB1", "CD74",
                  "BATF3", "XCR1", "CD209"],
    "Mast": ["KIT", "TPSAB1", "TPSB2", "CPA3", "HPGDS", "HDC", "MS4A2",
             "FCER1A", "GATA2", "IL1RL1", "CTSG"],
    "Neutrophil": ["S100A8", "S100A9", "S100A12", "CSF3R", "FCGR3B",
                   "CXCR2", "CXCR1", "G0S2", "MNDA", "FPR1", "NAMPT",
                   "IL1B", "IFITM2", "AQP9"],
    "Pericyte": ["RGS5", "PDGFRB", "ACTA2", "NOTCH3", "MCAM", "CSPG4",
                 "TAGLN", "MYH11", "DES", "ABCC9", "KCNJ8", "GJA4"],
    "fibroblast": ["COL1A1", "COL1A2", "COL3A1", "DCN", "LUM", "VIM",
                   "FAP", "PDGFRB", "SPARC", "BGN", "FN1", "THY1", "ACTA2"],
    "CAF": ["COL1A1", "COL1A2", "COL3A1", "FAP", "PDGFRB", "POSTN",
            "FN1", "ACTA2", "TAGLN", "MMP2", "MMP11", "SPARC", "BGN",
            "DCN", "LUM", "THY1"],
    "Endothelial": ["PECAM1", "VWF", "CDH5", "CLDN5", "FLT1", "KDR",
                    "EMCN", "ERG", "RAMP2", "PLVAP", "ACKR1", "SELE"],
    "NK": ["NKG7", "GNLY", "KLRD1", "KLRB1", "NCAM1", "FCGR3A", "PRF1",
           "GZMB", "GZMA", "NCR1"],
    "DCIS": ["KRT19", "KRT18", "KRT8", "EPCAM", "MUC1", "ESR1", "PGR",
             "ERBB2", "CCND1", "MYC", "GATA3", "FOXA1", "AGR2", "TFF1",
             "TFF3", "ANKRD30A", "CEACAM6"],
    "Invasive_Tumor": ["KRT14", "KRT5", "KRT17", "MMP9", "MMP2", "VIM",
                       "SNAI1", "SNAI2", "TWIST1", "CDH2", "FN1", "ITGB1",
                       "SOX4", "EZH2", "TOP2A", "MKI67"],
    "Myoepithelial": ["ACTA2", "KRT14", "KRT5", "KRT17", "MYL9", "TAGLN",
                      "CNN1", "MYLK", "OXTR", "TP63", "SERPINB5", "KRT15"],
    "Perivascular": ["RGS5", "PDGFRB", "ACTA2", "NOTCH3", "MYH11", "TAGLN",
                     "DES", "MCAM", "CSPG4", "ABCC9", "KCNJ8"],
    "Tumor": ["EPCAM", "KRT8", "KRT18", "KRT19", "MKI67", "TOP2A",
              "CDK1", "PCNA", "MYC", "SOX4", "MDK", "S100A14"],
}


def _build_hybrid_markers(cell_type: str) -> List[str]:
    """Build combined markers for hybrid cell types by merging constituent types."""
    import re as _re
    cleaned = _re.sub(r'[_\s]*[Hh]ybrid$', '', cell_type)
    parts = [p.strip().strip('_') for p in cleaned.split('&')]

    combined = []
    seen: set = set()
    for part in parts:
        sub_markers = _match_curated_markers(part)
        for g in sub_markers[:7]:
            if g.upper() not in seen:
                seen.add(g.upper())
                combined.append(g)
    return combined


def _match_curated_markers(cell_type: str) -> List[str]:
    """Match a cell type name to curated canonical markers using strict rules."""
    ct_lower = cell_type.lower().replace("_", " ").replace("+", "").strip()

    # Exact match first (case-insensitive)
    for key, genes in _CURATED_CANONICAL_MARKERS.items():
        if key.lower() == ct_lower:
            return genes

    # Detect hybrid/mixed types (contains "&" or "hybrid")
    if "&" in cell_type or "hybrid" in ct_lower:
        return _build_hybrid_markers(cell_type)

    # Specific substring rules (ordered from specific to general)
    if "treg" in ct_lower or "regulatory" in ct_lower:
        return _CURATED_CANONICAL_MARKERS["Treg"]
    if "mast" in ct_lower:
        return _CURATED_CANONICAL_MARKERS["Mast"]
    if ct_lower.startswith("cd4") and ("t" in ct_lower):
        return _CURATED_CANONICAL_MARKERS["CD4_T"]
    if ct_lower.startswith("cd8") and ("t" in ct_lower):
        return _CURATED_CANONICAL_MARKERS["CD8_T"]
    if ct_lower in ("t", "t cell", "t cells", "t lymphocyte"):
        return _CURATED_CANONICAL_MARKERS["T"]
    if "t cell" in ct_lower and "tumor" in ct_lower:
        return _CURATED_CANONICAL_MARKERS["T"]
    if "t cell" in ct_lower:
        return _CURATED_CANONICAL_MARKERS["T"]
    if "b cell" in ct_lower or ct_lower in ("b", "b cells"):
        return _CURATED_CANONICAL_MARKERS["B"]
    if "mast" in ct_lower:
        return _CURATED_CANONICAL_MARKERS["Mast"]
    if "neutrophil" in ct_lower:
        return _CURATED_CANONICAL_MARKERS["Neutrophil"]
    if "irf7" in ct_lower or "lamp3" in ct_lower or "dendritic" in ct_lower or "dc" in ct_lower.split():
        return _CURATED_CANONICAL_MARKERS["Dendritic"]
    if "macrophage" in ct_lower:
        return _CURATED_CANONICAL_MARKERS["Macrophage"]
    if "myeloid" in ct_lower or "monocyte" in ct_lower:
        return _CURATED_CANONICAL_MARKERS["Myeloid"]
    if "dcis" in ct_lower:
        return _CURATED_CANONICAL_MARKERS["DCIS"]
    if "prolif" in ct_lower and ("tumor" in ct_lower or "invasive" in ct_lower):
        return _CURATED_CANONICAL_MARKERS["Invasive_Tumor"]
    if "invasive" in ct_lower and "tumor" in ct_lower:
        return _CURATED_CANONICAL_MARKERS["Invasive_Tumor"]
    if "tumor" in ct_lower:
        return _CURATED_CANONICAL_MARKERS["Tumor"]
    if "myoepi" in ct_lower or "myoepithelial" in ct_lower:
        return _CURATED_CANONICAL_MARKERS["Myoepithelial"]
    if "pericyte" in ct_lower or "perivascular" in ct_lower:
        return _CURATED_CANONICAL_MARKERS["Perivascular"]
    if "fibroblast" in ct_lower or "stromal" in ct_lower:
        return _CURATED_CANONICAL_MARKERS["fibroblast"]
    if "caf" == ct_lower:
        return _CURATED_CANONICAL_MARKERS["CAF"]
    if "endothelial" in ct_lower:
        return _CURATED_CANONICAL_MARKERS["Endothelial"]
    if "nk" in ct_lower.split() or "natural killer" in ct_lower:
        return _CURATED_CANONICAL_MARKERS["NK"]

    # No match
    return []


def generate_annotation_prompt(
    markers_per_cluster: Dict[str, List[str]],
    tissue_description: str,
    expected_cell_types: List[str],
    condition: str,
    organ: str,
    reference_markers: Optional[Dict[str, List[str]]] = None,
    study_reference: str = "",
    top_n: int = 20,
    require_all_types: bool = False,
) -> str:
    """Build a structured LLM prompt for cluster-to-cell-type annotation.

    Args:
        markers_per_cluster: DE markers per Leiden cluster.
        tissue_description: Free-text tissue/sample description.
        expected_cell_types: Canonical cell type names to map to.
        condition: Disease condition (e.g. "EBV+ squamous cell carcinoma").
        organ: Tissue organ (e.g. "Nasopharynx").
        reference_markers: Optional database-fetched markers per expected type.
        study_reference: Optional paper/study reference for context.
        top_n: Max markers to show per cluster.
        require_all_types: If True, add constraint that every expected type
            must be assigned to at least one cluster.

    Returns:
        Formatted prompt string for LLM annotation.
    """
    sections: List[str] = []

    # Build prompt matching the proven working format (natural language, single flow)
    parts: List[str] = []

    # Opening — clinical expert + study context
    parts.append(
        f"You are an expert clinical scientist in human {organ.lower()} cancer. "
        f"I want to analyze spatial transcriptomics data"
    )
    if study_reference:
        parts[-1] += f" from the study \"{study_reference}\""
    parts[-1] += (
        f". I am analyzing {len(expected_cell_types)} cell types: "
        f"{', '.join(expected_cell_types[:-1])}, and {expected_cell_types[-1]}."
    )

    # Task — natural, disease-aware
    n_clusters = len(markers_per_cluster)
    parts.append(
        f"Given the study context, your task is to merge the following "
        f"{n_clusters} cell clusters to the {len(expected_cell_types)} cell types. "
        f"Please make decisions aware of the fact that this is a patient sample "
        f"with {condition}."
    )

    # Clusters with DE markers — exact format that worked
    cluster_lines = []
    for cluster_id in sorted(markers_per_cluster.keys(), key=lambda x: int(x) if x.isdigit() else x):
        genes = markers_per_cluster[cluster_id][:top_n]
        cluster_lines.append(f"cluster {cluster_id}: {', '.join(genes)}")
    parts.append(
        f"The {n_clusters} cell clusters with candidate marker genes are as "
        f"following:\n" + "\n".join(cluster_lines)
    )

    # Database instruction — exact wording from working prompt
    parts.append(
        "You can search evidence in various databases such as GWAS catalog "
        "(https://www.ebi.ac.uk/gwas/home), NCBI gene "
        "(https://www.ncbi.nlm.nih.gov/gene/), OMIM (https://www.omim.org/), "
        "Genereview (https://www.ncbi.nlm.nih.gov/books/NBK1116/), and PubMed "
        "papers (https://pubmed.ncbi.nlm.nih.gov/) to evaluate most likely "
        f"marker genes for each of the {len(expected_cell_types)} cell types. "
        "Try to assign each cluster to the most likely cell type."
    )

    # Output format — minimal, appended at end
    parts.append(
        "Please return your answer as JSON:\n"
        '{"annotations": {"0": "CellTypeName", "1": "CellTypeName", ...}, '
        '"merge_notes": "brief reasoning"}\n'
        "Use EXACT cell type names from my list above."
    )

    return "\n\n".join(parts)


def fetch_reference_markers(
    expected_cell_types: List[str],
    tissue: str,
    organ: str,
    condition: str,
    species: str = "Human",
    max_markers_per_type: int = 15,
    gene_panel: Optional[List[str]] = None,
) -> Dict[str, List[str]]:
    """Fetch reference markers from multiple databases for expected cell types.

    Uses Tier 1 (local/fast) and Tier 3 (disease context) sources from the
    MarkerSearchAgent source library.

    Args:
        expected_cell_types: Cell types to fetch markers for.
        tissue: Tissue description for queries.
        organ: Organ name.
        condition: Disease condition.
        species: Species (default "Human").
        max_markers_per_type: Max markers to return per type.
        gene_panel: Optional gene panel to filter results.

    Returns:
        Dict mapping cell type name to list of marker gene symbols.
    """
    from seededntm.marker_agent.sources import (
        CellMarkerSource,
        DisGeNETSource,
        OpenTargetsSource,
        PanglaoDBSource,
        PubTator3Source,
        ScTypeDBSource,
    )

    # Instantiate sources
    tier1_sources = []
    tier3_sources = []

    try:
        tier1_sources.append(("PanglaoDB", PanglaoDBSource()))
    except Exception as e:
        logger.warning("Failed to instantiate PanglaoDB: %s", e)

    try:
        tier1_sources.append(("CellMarker", CellMarkerSource()))
    except Exception as e:
        logger.warning("Failed to instantiate CellMarker: %s", e)

    try:
        tier1_sources.append(("ScTypeDB", ScTypeDBSource()))
    except Exception as e:
        logger.warning("Failed to instantiate ScTypeDB: %s", e)

    try:
        tier3_sources.append(("DisGeNET", DisGeNETSource()))
    except Exception as e:
        logger.warning("Failed to instantiate DisGeNET: %s", e)

    try:
        tier3_sources.append(("OpenTargets", OpenTargetsSource()))
    except Exception as e:
        logger.warning("Failed to instantiate OpenTargets: %s", e)

    if condition:
        try:
            tier3_sources.append(("PubTator3", PubTator3Source()))
        except Exception as e:
            logger.warning("Failed to instantiate PubTator3: %s", e)

    all_sources = tier1_sources + tier3_sources
    n_sources_total = len(all_sources)
    logger.info(
        "Fetching reference markers for %d cell types from %d sources...",
        len(expected_cell_types), n_sources_total,
    )

    gene_panel_upper = {g.upper() for g in gene_panel} if gene_panel else None

    def _fetch_for_type(cell_type: str) -> Tuple[str, List[str]]:
        """Fetch markers for a single cell type across all sources sequentially."""
        gene_scores: Dict[str, float] = {}
        gene_source_count: Dict[str, int] = {}

        # Disease sources produce misleading results for generic types like
        # "tumor", "normal", "fibroblast" — only use Tier 1 curated DBs for these.
        _GENERIC_TYPES = {"tumor", "normal", "tumour", "epithelial", "stroma", "stromal"}
        ct_lower = cell_type.lower().replace("_", " ").replace("-", " ")
        is_generic = any(g in ct_lower for g in _GENERIC_TYPES)

        sources_to_use = tier1_sources if is_generic else all_sources

        for source_name, source in sources_to_use:
            try:
                kwargs: Dict[str, Any] = {"tissue": tissue, "species": species}
                if not is_generic:
                    kwargs["condition"] = condition
                hits = source.search(cell_type, **kwargs)
                for hit in hits:
                    gene = hit.gene_symbol.upper()
                    gene_scores[gene] = gene_scores.get(gene, 0) + hit.score
                    gene_source_count[gene] = gene_source_count.get(gene, 0) + 1
            except Exception as e:
                logger.debug(
                    "  %s: source %s failed for '%s': %s",
                    cell_type, source_name, cell_type, e,
                )
                continue

        # Apply multi-source bonus: score * (1 + 0.2*(n_sources-1))
        for gene in gene_scores:
            n_src = gene_source_count.get(gene, 1)
            if n_src > 1:
                gene_scores[gene] *= (1 + 0.2 * (n_src - 1))

        # Filter to gene panel if provided
        if gene_panel_upper is not None:
            gene_scores = {g: s for g, s in gene_scores.items() if g in gene_panel_upper}

        # Sort by score, take top N
        sorted_genes = sorted(gene_scores.keys(), key=lambda g: gene_scores[g], reverse=True)
        top_genes = sorted_genes[:max_markers_per_type]

        # Restore original case from gene_panel if available
        if gene_panel:
            panel_case_map = {g.upper(): g for g in gene_panel}
            top_genes = [panel_case_map.get(g, g) for g in top_genes]

        return cell_type, top_genes

    # Parallel queries across cell types (sequential across sources within each type)
    results: Dict[str, List[str]] = {}
    with ThreadPoolExecutor(max_workers=min(4, len(expected_cell_types))) as executor:
        futures = {
            executor.submit(_fetch_for_type, ct): ct
            for ct in expected_cell_types
        }
        for future in futures:
            try:
                ct, markers = future.result(timeout=120)
                results[ct] = markers
                logger.info("  %s: %d reference markers", ct, len(markers))
            except Exception as e:
                ct = futures[future]
                logger.warning("  %s: fetch failed (%s)", ct, e)
                results[ct] = []

    return results


def parse_annotation_response(
    response: str,
    expected_cell_types: Optional[List[str]] = None,
    n_clusters: Optional[int] = None,
) -> Tuple[Dict[str, str], List[str]]:
    """Robustly parse LLM annotation response into cluster-to-type mapping.

    Implements ordered fallback parsing strategies and fuzzy matching.

    Args:
        response: Raw LLM response text.
        expected_cell_types: Optional list for validation/fuzzy matching.
        n_clusters: Optional expected number of clusters for completeness check.

    Returns:
        Tuple of (cluster_to_type_map, warnings_list).
        Never raises — returns best effort + warnings.
    """
    warnings: List[str] = []
    cluster_map: Dict[str, str] = {}

    # 1. Strip whitespace
    text = response.strip()

    # 2. Strip code fences
    if text.startswith("```json") or text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else text[3:]
        text = text.rsplit("```", 1)[0]
        text = text.strip()

    # 3. Try direct JSON parse
    parsed = None
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        pass

    # 4. If direct parse fails, find largest {...} block
    if parsed is None:
        json_blocks = re.findall(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", text, re.DOTALL)
        if json_blocks:
            largest = max(json_blocks, key=len)
            try:
                parsed = json.loads(largest)
            except json.JSONDecodeError:
                pass

    # 5. Extract from "annotations" key if present
    if parsed is not None and isinstance(parsed, dict):
        if "annotations" in parsed:
            parsed = parsed["annotations"]

    # 6-7. Normalize keys and extract cell_type
    if parsed is not None and isinstance(parsed, dict):
        for key, value in parsed.items():
            # Normalize key: strip "cluster_" prefix
            clean_key = str(key)
            if clean_key.lower().startswith("cluster_"):
                clean_key = clean_key[len("cluster_"):]
            clean_key = clean_key.strip()

            # Extract cell_type from value
            if isinstance(value, str):
                cell_type = value
            elif isinstance(value, dict):
                cell_type = value.get("cell_type", value.get("type", str(value)))
            else:
                cell_type = str(value)

            cluster_map[clean_key] = cell_type

    # 10. If all parsing failed, try regex patterns
    if not cluster_map:
        # Pattern: "0": {"cell_type": "TypeName", ...}
        pattern1 = re.findall(
            r'"(\d+)":\s*\{[^}]*"cell_type":\s*"([^"]+)"', response, re.DOTALL
        )
        if pattern1:
            for cluster_id, cell_type in pattern1:
                cluster_map[cluster_id] = cell_type
        else:
            # Pattern: "0": "TypeName"
            pattern2 = re.findall(r'"(\d+)":\s*"([^"]+)"', response)
            if pattern2:
                for cluster_id, cell_type in pattern2:
                    cluster_map[cluster_id] = cell_type

    if not cluster_map:
        warnings.append("Failed to parse any cluster annotations from LLM response")
        return cluster_map, warnings

    # 8. Validate against expected_cell_types with fuzzy matching
    if expected_cell_types:
        validated_map: Dict[str, str] = {}
        for cluster_id, cell_type in cluster_map.items():
            # Exact match first (case-insensitive)
            matched = None
            for et in expected_cell_types:
                if et.lower() == cell_type.lower():
                    matched = et
                    break

            if matched is None:
                # Fuzzy matching
                close = difflib.get_close_matches(
                    cell_type, expected_cell_types, n=1, cutoff=0.6
                )
                if close:
                    matched = close[0]
                    warnings.append(
                        f"Cluster {cluster_id}: fuzzy-matched '{cell_type}' -> '{matched}'"
                    )

            if matched is None:
                warnings.append(
                    f"Cluster {cluster_id}: unknown type '{cell_type}' not in expected list"
                )
                validated_map[cluster_id] = cell_type
            else:
                validated_map[cluster_id] = matched

        cluster_map = validated_map

    # 9. Warn on missing clusters and duplicate assignments
    if n_clusters is not None:
        expected_ids = {str(i) for i in range(n_clusters)}
        found_ids = set(cluster_map.keys())
        missing = expected_ids - found_ids
        if missing:
            warnings.append(f"Missing clusters in annotations: {sorted(missing)}")

    # Check for duplicate type assignments (informational)
    type_counts: Dict[str, List[str]] = {}
    for cid, ct in cluster_map.items():
        type_counts.setdefault(ct, []).append(cid)
    duplicates = {ct: cids for ct, cids in type_counts.items() if len(cids) > 1}
    if duplicates:
        for ct, cids in duplicates.items():
            warnings.append(f"Type '{ct}' assigned to multiple clusters: {cids}")

    return cluster_map, warnings
