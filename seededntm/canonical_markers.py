"""
Built-in canonical marker database for Knowledge-Validated Rescue.

Sources: CellMarker2 (http://bio-bigdata.hrbmu.edu.cn/CellMarker/)
         PanglaoDB (https://panglaodb.se/)

Covers major lineages across tissues. Used when the data-first pipeline
cannot map a cell type to any cluster (score=0 reassignment).
"""

from typing import Dict, List, Optional
import re

# Canonical markers per lineage. Ordered roughly by specificity/universality.
CANONICAL_MARKERS: Dict[str, List[str]] = {
    "T_cell": [
        "CD3E", "CD3D", "CD3G", "CD2", "CD7", "LCK", "TRAC",
        "CCL5", "NKG7", "GZMA", "GZMB", "GZMK", "PRF1",
        "TRBC1", "TRBC2", "IL7R", "CD27", "CD28",
        "IFNG", "CD69", "KLRK1", "EOMES", "TBX21",
        "CXCR3", "IL2RG", "STAT4", "CD96", "PTPRC",
    ],
    "CD4_T_cell": [
        "CD3E", "CD3D", "CD4", "IL7R", "TRAC", "LCK",
        "CD40LG", "ICOS", "CD28", "MAL", "TCF7",
        "STAT4", "CCR7", "LEF1", "SELL", "CD27",
        "TRAT1", "ITK", "CD2", "CD5", "TRBC1", "TRBC2",
        "FOXP3", "IL2RA", "CCL20", "CTLA4",
    ],
    "CD8_T_cell": [
        "CD3E", "CD3D", "CD8A", "CD8B", "GZMA", "GZMB", "GZMK",
        "PRF1", "NKG7", "CCL5", "KLRD1", "EOMES",
        "TRAC", "TRBC1", "TRBC2", "IFNG", "GNLY",
        "CXCR3", "KLRG1", "TBX21", "RUNX3",
        "CD2", "LCK", "LAG3", "HAVCR2", "PDCD1",
    ],
    "Treg": [
        "FOXP3", "IL2RA", "CTLA4", "TIGIT", "ICOS",
        "TNFRSF4", "TNFRSF18", "BATF", "IKZF2",
        "ENTPD1", "CCR6", "IL10", "LRRC32", "DUSP4",
        "RTKN2", "CD3E", "CD3D", "CD4", "CD7", "LCK",
        "LAYN", "CD52", "STAM", "LAIR2", "CCR4",
        "PRDM1", "MAF", "IRF4", "STAT5A",
    ],
    "NK_cell": [
        "NKG7", "GNLY", "KLRD1", "KLRF1", "KLRB1", "KLRC1",
        "NCAM1", "FCGR3A", "NCR1", "NCR3",
        "PRF1", "GZMB", "GZMA", "IFNG", "CCL5",
        "CXCR4", "CD7", "CD2", "HOPX", "FGFBP2",
        "TYROBP", "SH2D1B", "IL2RB", "TBX21",
        "EOMES", "ID2", "XCL1", "XCL2",
    ],
    "B_cell": [
        "CD79A", "CD79B", "MS4A1", "CD19", "CD37", "BANK1",
        "BLK", "CD22", "FCER2", "PAX5", "CR2",
        "TCL1A", "VPREB3", "IGHM", "IGHD", "IGKC",
        "MEF2C", "FCRL1", "FCRL2", "EBF1",
        "CD24", "CXCR5", "BLNK", "RALGPS2",
        "STAP1", "P2RX5", "SPIB", "IRF8",
    ],
    "plasma_cell": [
        "MZB1", "JCHAIN", "XBP1", "DERL3", "SDC1",
        "IGHG1", "IGHG2", "IGHG3", "IGHG4",
        "IGHA1", "IGHA2", "IGKC", "IGLC1", "IGLC2", "IGLC3",
        "CD38", "PRDM1", "IRF4", "TNFRSF17",
        "SEC11C", "FKBP11", "SSR4", "MANF",
        "HERPUD1", "TENT5C", "SLAMF7",
    ],
    "myeloid": [
        "LYZ", "CST3", "CD68", "AIF1", "TYROBP", "FCER1G",
        "CD14", "FCGR3A", "S100A9", "S100A8",
        "CD163", "MRC1", "MSR1", "MARCO",
        "C1QA", "C1QB", "C1QC", "APOE",
        "ITGAM", "ITGAX", "SPI1", "CYBB",
        "HLA-DRA", "HLA-DRB1", "CD74",
        "LST1", "COTL1", "FTL", "CTSB",
    ],
    "macrophage": [
        "CD68", "CD163", "MRC1", "MSR1", "MARCO",
        "C1QA", "C1QB", "C1QC", "APOE", "APOC1",
        "LYZ", "CST3", "TYROBP", "FCER1G",
        "AIF1", "CD14", "FCGR3A", "ITGAM",
        "TREM2", "GPNMB", "SPP1", "FN1",
        "MMP9", "MMP12", "IL1B", "TNF",
        "HLA-DRA", "CD74", "CTSB", "CTSL",
    ],
    "dendritic_cell": [
        "HLA-DRA", "HLA-DRB1", "HLA-DQA1", "CD74",
        "ITGAX", "FLT3", "CLEC9A", "BATF3",
        "IRF8", "IRF4", "CD1C", "FCER1A",
        "LAMP3", "CCR7", "CD80", "CD86",
        "CCL22", "CCL17", "IDO1", "BIRC3",
        "XCR1", "CLNK", "CADM1", "WDFY4",
        "TCF4", "IRF7", "ITM2C", "PLD4",
    ],
    "mast_cell": [
        "CPA3", "TPSAB1", "TPSB2", "KIT", "HDC",
        "CTSG", "MS4A2", "FCER1A", "HPGDS",
        "SLC18A2", "GATA2", "RGS13", "CLU",
        "IL1RL1", "SRGN", "CD63", "ENPP3",
        "MAOB", "VWA5A", "IL13", "CD9",
    ],
    "neutrophil": [
        "CSF3R", "CXCR2", "CXCR1", "FCGR3B",
        "S100A8", "S100A9", "S100A12", "MMP9",
        "CEACAM8", "ELANE", "MPO", "LTF",
        "CAMP", "AZU1", "CTSG", "PRTN3",
        "LCN2", "NAMPT", "IL1B", "CXCL8",
        "G0S2", "MNDA", "SLC25A37", "PADI4",
    ],
    "fibroblast": [
        "COL1A1", "COL1A2", "COL3A1", "COL6A1", "COL6A2",
        "FN1", "SPARC", "DCN", "LUM", "BGN",
        "FAP", "PDGFRA", "PDGFRB", "THY1",
        "ACTA2", "VIM", "DES", "POSTN",
        "IGFBP7", "IGFBP4", "IGFBP5", "IGFBP3",
        "MMP2", "MMP3", "TIMP1", "A2M",
        "TAGLN", "CXCL12", "CXCL14", "CCDC80",
    ],
    "CAF": [
        "FAP", "PDGFRA", "COL1A1", "COL1A2", "COL3A1",
        "POSTN", "FN1", "SPARC", "ACTA2", "TAGLN",
        "THY1", "PDPN", "DCN", "LUM",
        "MMP2", "MMP11", "CXCL12", "IL6",
        "TNC", "COMP", "INHBA", "SFRP2",
        "COL11A1", "COL5A1", "LRRC15", "NOX4",
    ],
    "endothelial": [
        "PECAM1", "VWF", "CDH5", "KDR", "FLT1",
        "ENG", "EMCN", "EGFL7", "ESAM",
        "CD93", "CLDN5", "ERG", "TIE1",
        "PLVAP", "AQP1", "RAMP2", "RAMP3",
        "GNG11", "ECSCR", "ACKR1", "SELE",
        "ICAM1", "VCAM1", "NOS3", "FLT4",
    ],
    "pericyte": [
        "RGS5", "PDGFRB", "NOTCH3", "CSPG4", "MCAM",
        "ACTA2", "TAGLN", "MYL9", "DES",
        "ABCC9", "KCNJ8", "STEAP4", "COX4I2",
        "HIGD1B", "GJA4", "NDUFA4L2", "ATP13A5",
        "IGFBP7", "COL4A1", "COL4A2", "EPAS1",
        "VTN", "IFITM1", "CD248", "LAMC3",
    ],
    "smooth_muscle": [
        "ACTA2", "MYH11", "TAGLN", "CNN1", "DES",
        "MYL9", "MYLK", "CALD1", "LMOD1",
        "ACTG2", "SYNPO2", "PLN", "CASQ2",
        "SMTN", "MCAM", "RGS5", "PDGFRB",
        "NOTCH3", "MUSTN1", "NEXN", "TPM2",
    ],
    "epithelial": [
        "EPCAM", "KRT8", "KRT18", "KRT19", "KRT7",
        "CDH1", "CLDN3", "CLDN4", "CLDN7",
        "MUC1", "TACSTD2", "ELF3", "GRHL2",
        "KRT5", "KRT14", "KRT15", "KRT17",
        "S100A14", "SPINT2", "MAL2", "SFN",
        "DSP", "JUP", "PKP3", "PERP",
    ],
    "tumor_epithelial": [
        "EPCAM", "KRT8", "KRT18", "KRT19", "KRT7",
        "KRT5", "KRT14", "KRT15", "KRT17",
        "S100A14", "SOX4", "MDK", "MKI67",
        "TOP2A", "STMN1", "HMGA1", "CLDN4",
        "CDH1", "TACSTD2", "SFN", "FASN",
        "MYC", "CCND1", "ERBB2", "CD24",
    ],
}

# Aliases: map various user-supplied type names to the canonical lineage key.
_ALIASES: Dict[str, str] = {
    # T cells
    "t": "T_cell",
    "t_cell": "T_cell",
    "t_cells": "T_cell",
    "t cell": "T_cell",
    "t cells": "T_cell",
    # CD4
    "cd4": "CD4_T_cell",
    "cd4_t": "CD4_T_cell",
    "cd4+_t_cells": "CD4_T_cell",
    "cd4+ t cells": "CD4_T_cell",
    "cd4_t_cell": "CD4_T_cell",
    "cd4_t_cells": "CD4_T_cell",
    "t helper": "CD4_T_cell",
    # CD8
    "cd8": "CD8_T_cell",
    "cd8_t": "CD8_T_cell",
    "cd8+_t_cells": "CD8_T_cell",
    "cd8+ t cells": "CD8_T_cell",
    "cd8_t_cell": "CD8_T_cell",
    "cd8_t_cells": "CD8_T_cell",
    "cytotoxic t": "CD8_T_cell",
    # Treg
    "treg": "Treg",
    "tregs": "Treg",
    "t_reg": "Treg",
    "regulatory t": "Treg",
    # NK
    "nk": "NK_cell",
    "nk_cell": "NK_cell",
    "nk_cells": "NK_cell",
    "nk cell": "NK_cell",
    "natural killer": "NK_cell",
    # B cells
    "b": "B_cell",
    "b_cell": "B_cell",
    "b_cells": "B_cell",
    "b cell": "B_cell",
    "b cells": "B_cell",
    # Plasma
    "plasma": "plasma_cell",
    "plasma_cell": "plasma_cell",
    "plasma_cells": "plasma_cell",
    "plasma cell": "plasma_cell",
    # Myeloid
    "myeloid": "myeloid",
    "monocyte": "myeloid",
    "monocytes": "myeloid",
    "mono": "myeloid",
    # Macrophage
    "macrophage": "macrophage",
    "macrophages": "macrophage",
    "macrophages_1": "macrophage",
    "macrophages_2": "macrophage",
    "macro": "macrophage",
    # DC
    "dc": "dendritic_cell",
    "dcs": "dendritic_cell",
    "dendritic": "dendritic_cell",
    "dendritic_cell": "dendritic_cell",
    "dendritic cell": "dendritic_cell",
    "dendritic cells": "dendritic_cell",
    "irf7+_dcs": "dendritic_cell",
    "lamp3+_dcs": "dendritic_cell",
    # Mast
    "mast": "mast_cell",
    "mast_cell": "mast_cell",
    "mast_cells": "mast_cell",
    "mast cell": "mast_cell",
    # Neutrophil
    "neutrophil": "neutrophil",
    "neutrophils": "neutrophil",
    # Fibroblast
    "fibroblast": "fibroblast",
    "fibroblasts": "fibroblast",
    "fib": "fibroblast",
    "stromal": "fibroblast",
    # CAF
    "caf": "CAF",
    "cancer-associated fibroblast": "CAF",
    "cancer associated fibroblast": "CAF",
    # Endothelial
    "endothelial": "endothelial",
    "endothelium": "endothelial",
    "endo": "endothelial",
    # Pericyte
    "pericyte": "pericyte",
    "pericytes": "pericyte",
    "perivascular": "pericyte",
    "perivascular-like": "pericyte",
    # Smooth muscle
    "smooth_muscle": "smooth_muscle",
    "smooth muscle": "smooth_muscle",
    "smc": "smooth_muscle",
    "vsmc": "smooth_muscle",
    "myoepi_acta2+": "smooth_muscle",
    "myoepi_krt15+": "epithelial",
    # Epithelial
    "epithelial": "epithelial",
    "epithelium": "epithelial",
    # Tumor
    "tumor": "tumor_epithelial",
    "tumour": "tumor_epithelial",
    "cancer": "tumor_epithelial",
    "malignant": "tumor_epithelial",
    "tumor_epithelial": "tumor_epithelial",
    "tumor iii": "tumor_epithelial",
    "dcis_1": "tumor_epithelial",
    "dcis_2": "tumor_epithelial",
    "invasive_tumor": "tumor_epithelial",
    "prolif_invasive_tumor": "tumor_epithelial",
    "normal": "epithelial",
}

# Pattern-based matching rules (applied if alias lookup fails)
_PATTERNS = [
    (re.compile(r"cd4.*t", re.IGNORECASE), "CD4_T_cell"),
    (re.compile(r"cd8.*t", re.IGNORECASE), "CD8_T_cell"),
    (re.compile(r"t.?reg", re.IGNORECASE), "Treg"),
    (re.compile(r"\btreg\b", re.IGNORECASE), "Treg"),
    (re.compile(r"^t$|^t.cell", re.IGNORECASE), "T_cell"),
    (re.compile(r"nk|natural.killer", re.IGNORECASE), "NK_cell"),
    (re.compile(r"b.cell|^b$", re.IGNORECASE), "B_cell"),
    (re.compile(r"plasma", re.IGNORECASE), "plasma_cell"),
    (re.compile(r"macrophage", re.IGNORECASE), "macrophage"),
    (re.compile(r"myeloid|monocyte", re.IGNORECASE), "myeloid"),
    (re.compile(r"dendritic|^dc[s]?$|^dc[s]?[_\s]", re.IGNORECASE), "dendritic_cell"),
    (re.compile(r"mast", re.IGNORECASE), "mast_cell"),
    (re.compile(r"neutrophil", re.IGNORECASE), "neutrophil"),
    (re.compile(r"(?<![&])fibroblast|^fib$|^stromal$", re.IGNORECASE), "fibroblast"),
    (re.compile(r"caf|cancer.associated.fib", re.IGNORECASE), "CAF"),
    (re.compile(r"endothel", re.IGNORECASE), "endothelial"),
    (re.compile(r"pericyte|perivascular", re.IGNORECASE), "pericyte"),
    (re.compile(r"smooth.muscle|smc|vsmc", re.IGNORECASE), "smooth_muscle"),
    (re.compile(r"epithel|normal", re.IGNORECASE), "epithelial"),
    (re.compile(r"tumor|tumour|cancer|malignan", re.IGNORECASE), "tumor_epithelial"),
]


def get_canonical_markers(type_name: str) -> List[str]:
    """Retrieve canonical markers for a cell type name.

    Uses alias lookup first, then pattern-based matching.
    For hybrid types (containing '&'), returns combined markers from
    both constituent types (top 10 each).
    Returns empty list if no match found.
    """
    # Normalize the input
    normalized = type_name.strip().lower().replace("+", "+").replace(" ", "_")
    # Also try with underscores replaced by spaces for alias matching
    normalized_space = type_name.strip().lower().replace("_", " ").replace("+", "+")

    # Handle hybrid/mixed types — combine markers from constituents
    if "hybrid" in normalized or "&" in type_name:
        parts = re.split(r'\s*&\s*', type_name.replace("_Hybrid", "").replace("_hybrid", ""))
        combined = []
        seen = set()
        for part in parts:
            part = part.strip().strip("_")
            sub_markers = get_canonical_markers(part)
            for g in sub_markers[:12]:
                if g not in seen:
                    combined.append(g)
                    seen.add(g)
        return combined

    # Direct alias lookup
    if normalized in _ALIASES:
        key = _ALIASES[normalized]
        return list(CANONICAL_MARKERS[key])
    if normalized_space in _ALIASES:
        key = _ALIASES[normalized_space]
        return list(CANONICAL_MARKERS[key])

    # Try without trailing numbers (e.g., "Macrophages_1" -> "macrophages")
    stripped = re.sub(r"[_\s]*\d+$", "", normalized)
    if stripped in _ALIASES:
        key = _ALIASES[stripped]
        return list(CANONICAL_MARKERS[key])

    # Pattern matching
    for pattern, key in _PATTERNS:
        if pattern.search(type_name):
            return list(CANONICAL_MARKERS[key])

    # No match — this type is tissue-specific, no canonical fallback
    return []


def get_lineage_key(type_name: str) -> Optional[str]:
    """Return the canonical lineage key for a type name, or None."""
    if "hybrid" in type_name.lower() or "&" in type_name:
        return None
    normalized = type_name.strip().lower().replace("+", "+").replace(" ", "_")
    normalized_space = type_name.strip().lower().replace("_", " ").replace("+", "+")

    if normalized in _ALIASES:
        return _ALIASES[normalized]
    if normalized_space in _ALIASES:
        return _ALIASES[normalized_space]

    stripped = re.sub(r"[_\s]*\d+$", "", normalized)
    if stripped in _ALIASES:
        return _ALIASES[stripped]

    for pattern, key in _PATTERNS:
        if pattern.search(type_name):
            return key

    return None
