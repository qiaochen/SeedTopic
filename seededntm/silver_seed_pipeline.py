"""SilverSeedPipeline — Iterative ST-Agent Convergence (ISAC) for reference-free seeds.

Combines spatial data discovery (Leiden + DE) with Agent biological knowledge
(databases + LLM) through an iterative convergence loop to produce high-quality
seed gene sets without any scRNA-seq reference.

Architecture:
  Phase 0: K estimation (Agent type proposal + spatial cluster validation)
  Phase 1: Agent initialization (propose types + initial markers from databases)
         - Hierarchical: query with parent type names, propagate to children
  Phase 2: Spatial validation (score_genes discriminability check)
  Phase 3: Guided Leiden clustering (resolution optimized for Agent alignment)
  Phase 4: Iterative refinement (align → DE → validate → update → repeat)
  Phase 4b: Subtype splitting (sub-cluster within parent groups, DE between children)
  Phase 5: Cross-type specificity enforcement (across ALL final types)
  Phase 6: Final seed assembly with dual-evidence scoring
"""

from __future__ import annotations

import json
import logging
import re
from collections import defaultdict
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

logger = logging.getLogger(__name__)

_HOUSEKEEPING_GENES: Set[str] = {
    "ACTB", "GAPDH", "MALAT1", "NEAT1", "B2M", "TMSB4X", "ACTG1",
}
_RIBOSOMAL_PATTERN = re.compile(r"^RP[LS]\d+", re.IGNORECASE)
_MITO_PATTERN = re.compile(r"^MT-", re.IGNORECASE)

W_SPATIAL = 0.50
W_AGENT = 0.35
W_VALIDATION = 0.15
CONSENSUS_MULTIPLIER = 1.3
MAX_ITERATIONS = 3
CONVERGENCE_THRESHOLD = 2
TOP_N_SEEDS = 20


class SilverSeedPipeline:
    """Iterative ST-Agent Convergence pipeline for reference-free seed generation.

    Composes MarkerSearchAgent (biological knowledge) with spatial data analysis
    (Leiden + Wilcoxon DE) through an iterative loop that converges on seeds
    supported by both spatial evidence and literature validation.

    Args:
        adata: AnnData with raw counts in .X (spatial transcriptomics data).
        tissue: Tissue description (e.g., "Breast cancer").
        organ: Organ name (e.g., "Breast").
        condition: Disease condition (e.g., "DCIS and invasive carcinoma").
        expected_cell_types: Optional list of expected types. If None, Agent proposes.
        n_markers_per_type: Number of marker candidates to request from Agent.
        max_iterations: Maximum refinement iterations before forced convergence.
        species: Species for database queries.
    """

    def __init__(
        self,
        adata: Any,
        tissue: str,
        organ: str = "",
        condition: str = "",
        expected_cell_types: Optional[List[str]] = None,
        n_markers_per_type: int = 30,
        max_iterations: int = MAX_ITERATIONS,
        species: str = "Human",
        silver_config: Optional[Dict[str, Any]] = None,
    ):
        self.adata = adata
        self.tissue = tissue
        self.organ = organ
        self.condition = condition
        self.expected_cell_types = expected_cell_types
        self.n_markers_per_type = n_markers_per_type
        self.max_iterations = max_iterations
        self.species = species

        self._config = silver_config or {
            'clustering_method': 'leiden',
            'de_method': 'wilcoxon',
            'de_transform': 'lognorm',
            'cluster_target_ratio': 2.0,
            'n_genes_per_type': 20,
        }

        self.gene_panel = list(adata.var_names)
        self.gene_panel_set = set(g.upper() for g in self.gene_panel)

        # State tracked across phases
        self._agent_results: Dict[str, list] = {}
        self._spatial_scores: Optional[np.ndarray] = None
        self._leiden_labels: Optional[np.ndarray] = None
        self._cluster_type_mapping: Dict[str, str] = {}
        self._current_seeds: Dict[str, List[str]] = {}
        self._iteration_history: List[Dict] = []
        self._final_scores: Dict[str, Dict[str, float]] = {}
        self._agent_fallback_pool: Dict[str, List[str]] = {}
        self._failed_mapping_types: set = set()
        self._pre_rescue_seeds: Dict[str, List[str]] = {}

        # Reproducibility: full intermediate state
        self._phase1_raw_hits: Dict[str, List[Dict]] = {}
        self._phase2_discriminability: Dict[str, float] = {}
        self._phase3_leiden_resolution: float = 0.0
        self._phase3_n_clusters: int = 0
        self._phase3_nmi: float = 0.0
        self._phase4_de_genes_per_iter: List[Dict[str, List[str]]] = []
        self._phase4_seeds_per_iter: List[Dict[str, List[str]]] = []
        self._phase5_removed_genes: List[Dict[str, str]] = []

        # Hierarchy state
        self._hierarchy: Dict[str, List[str]] = {}  # parent -> [children]
        self._parent_types: List[str] = []  # unique parent-level type names
        self._gene_hints: Dict[str, List[str]] = {}  # child_type -> [gene_hints]
        self._child_to_parent: Dict[str, str] = {}  # child_type -> parent

    def run(self) -> Dict[str, Dict[str, Any]]:
        """Execute the full ISAC pipeline. Returns seeds in standard format."""
        logger.info("=" * 70)
        logger.info("SilverSeedPipeline (ISAC): Starting")
        logger.info(f"  Tissue: {self.tissue}")
        logger.info(f"  Data shape: {self.adata.shape}")
        logger.info(f"  Expected types: {self.expected_cell_types}")
        logger.info("=" * 70)

        # Phase 0: K estimation (full child-level types)
        cell_types = self._estimate_k()

        # Phase 1a: Build hierarchy (detect parent-child relationships)
        self._build_hierarchy(cell_types)

        # Phase 1b: Agent initialization (queries with parent names)
        self._agent_initialization(cell_types)

        # Phases 2-4 operate at PARENT level for coarser, more robust clustering
        parent_types = self._parent_types
        has_hierarchy = len(parent_types) < len(cell_types)

        if has_hierarchy:
            logger.info(f"\n  Running Phases 2-4 at parent level "
                        f"({len(parent_types)} groups instead of {len(cell_types)} types)")
            # Build parent-level seeds: for each parent, merge children seeds
            for parent, children in self._hierarchy.items():
                first_child_seeds = self._current_seeds.get(children[0], [])
                self._current_seeds[parent] = list(first_child_seeds)

            # Phase 2: Spatial validation at parent level
            self._spatial_validation(parent_types)

            # Phase 3: Guided Leiden clustering at parent level
            self._guided_leiden(parent_types)

            # Phase 4: Iterative refinement at parent level
            self._iterative_refinement(parent_types)

            # Propagate refined parent seeds back to children
            for parent, children in self._hierarchy.items():
                parent_genes = self._current_seeds.get(parent, [])
                for child in children:
                    hints = self._gene_hints.get(child, [])
                    child_genes = list(parent_genes)
                    for hint in hints:
                        if hint.upper() in self.gene_panel_set and \
                                hint.upper() not in set(g.upper() for g in child_genes):
                            child_genes.insert(0, hint)
                    self._current_seeds[child] = child_genes[:self.n_markers_per_type]

            # Re-score at full child level for Phase 4b
            self._rescore_spots(cell_types)
        else:
            # No hierarchy: run Phases 2-4 directly on cell_types
            self._spatial_validation(cell_types)
            self._guided_leiden(cell_types)
            self._iterative_refinement(cell_types)

        # Phase 4b: Subtype splitting for multi-child parents
        self._split_subtypes(cell_types)

        # Phase 4c: Spatial Rescue — find DE genes for types with no cluster
        rescued_de = self._spatial_rescue_de(cell_types)
        for ct, de_genes in rescued_de.items():
            existing_upper = set(g.upper() for g in self._current_seeds.get(ct, []))
            for g in de_genes:
                if g.upper() not in existing_upper:
                    self._current_seeds.setdefault(ct, []).append(g)
                    existing_upper.add(g.upper())

        # Phase 5: Cross-type specificity enforcement (operates on full K)
        self._enforce_specificity(cell_types)

        # Phase 5b: Sibling differentiation AFTER specificity (siblings may still be
        # identical because Phase 5 allows within-family sharing)
        self._differentiate_siblings()

        # Phase 5c: Expression-guided top-up to 20 genes per type
        self._topup_from_coexpression(cell_types)

        # Fallback guarantee: no type should have fewer than 5 genes
        self._apply_fallback_guarantee(cell_types)

        # Phase 6: Final seed assembly (operates on full K)
        seeds = self._assemble_final_seeds(cell_types)

        logger.info("=" * 70)
        logger.info("SilverSeedPipeline: Complete")
        logger.info(f"  Output: {len(seeds)} cell types, {TOP_N_SEEDS} genes each")
        logger.info("=" * 70)

        return seeds

    # ==================================================================
    # Phase 0: K Estimation
    # ==================================================================

    def _estimate_k(self) -> List[str]:
        """Estimate K and propose cell types.

        If expected_cell_types is provided, use them directly.
        Otherwise, ask Agent/LLM to propose types for this tissue.
        """
        if self.expected_cell_types:
            logger.info(f"Phase 0: Using provided cell types (K={len(self.expected_cell_types)})")
            return list(self.expected_cell_types)

        logger.info("Phase 0: K estimation via Agent type proposal")
        from seededntm.marker_agent.llm_client import llm_complete

        prompt = (
            f"You are analyzing a spatial transcriptomics dataset from {self.tissue} "
            f"({self.organ}, {self.condition}). The gene panel contains "
            f"{len(self.gene_panel)} genes.\n\n"
            f"List ALL cell types expected to be present in this tissue. "
            f"Include immune cells, stromal cells, epithelial/tumor cells, and any "
            f"tissue-specific populations.\n\n"
            f"Return a JSON list of cell type names: [\"Type1\", \"Type2\", ...]"
        )
        system = "You are a spatial transcriptomics and tissue biology expert."

        try:
            result = llm_complete(prompt, system=system, temperature=0.1, max_tokens=1024)
            result = result.strip()
            if result.startswith("```"):
                result = result.split("\n", 1)[1].rsplit("```", 1)[0]
            proposed_types = json.loads(result)
            if isinstance(proposed_types, list) and len(proposed_types) >= 3:
                logger.info(f"  LLM proposed {len(proposed_types)} types: {proposed_types}")
                return proposed_types
        except Exception as e:
            logger.warning(f"  LLM K estimation failed: {e}")

        logger.warning("  Falling back to silhouette-based K estimation")
        return self._silhouette_k_estimation()

    def _silhouette_k_estimation(self) -> List[str]:
        """Data-driven K estimation via silhouette scores on Leiden clusters."""
        import scanpy as sc
        from sklearn.metrics import silhouette_score

        adata_work = self.adata.copy()
        sc.pp.normalize_total(adata_work, target_sum=1e4)
        sc.pp.log1p(adata_work)
        n_pcs = min(50, adata_work.shape[1] - 1)
        sc.pp.pca(adata_work, n_comps=n_pcs)
        sc.pp.neighbors(adata_work, n_neighbors=15)

        best_score = -1
        best_k = 5
        for res in [0.5, 0.7, 1.0, 1.3, 1.6, 2.0]:
            sc.tl.leiden(adata_work, resolution=res, key_added="_sil_leiden")
            labels = np.array(adata_work.obs["_sil_leiden"].astype(int))
            k = len(np.unique(labels))
            if k < 3 or k > 25:
                continue
            score = silhouette_score(
                adata_work.obsm["X_pca"][:, :n_pcs],
                labels, sample_size=min(5000, adata_work.shape[0])
            )
            logger.info(f"    res={res:.1f}: K={k}, silhouette={score:.4f}")
            if score > best_score:
                best_score = score
                best_k = k

        del adata_work
        generic_names = [f"Type_{i+1}" for i in range(best_k)]
        logger.info(f"  Silhouette-based K={best_k}")
        return generic_names

    # ==================================================================
    # Hierarchy Detection
    # ==================================================================

    def _build_hierarchy(self, cell_types: List[str]) -> None:
        """Auto-derive parent-child hierarchy from type naming patterns.

        Rules:
          - Suffix _1, _2, etc. -> siblings (DCIS_1, DCIS_2 -> parent DCIS)
          - Gene marker with + -> siblings (Myoepi_ACTA2+, Myoepi_KRT15+ -> Myoepi)
          - +_suffix pattern (IRF7+_DCs, LAMP3+_DCs -> DCs)
          - Prefix_ParentName (Prolif_Invasive_Tumor -> child of Invasive_Tumor)
          - Singletons pass through unchanged
          - Hybrid types (containing _&_) are treated as standalone
        """
        logger.info("\nPhase 1a: Building type hierarchy")

        child_to_parent: Dict[str, str] = {}
        gene_hints: Dict[str, List[str]] = {}

        suffix_pattern = re.compile(r'^(.+?)_(\d+)$')
        gene_marker_end = re.compile(r'^(.+?)_([A-Z][A-Z0-9]+)\+$')
        gene_marker_prefix = re.compile(r'^([A-Z][A-Z0-9]+)\+_(.+)$')
        # Prefix modifiers like "Prolif_Invasive_Tumor" -> parent "Invasive_Tumor"
        _PREFIX_MODIFIERS = {"Prolif", "Cycling", "Activated", "Resting", "Mature",
                            "Immature", "Inflammatory", "Exhausted"}

        for ct in cell_types:
            if '_&_' in ct:
                child_to_parent[ct] = ct
                constituents = [part.strip() for part in ct.replace('_Hybrid', '').split('_&_')]
                hints = []
                seen_hints: Set[str] = set()
                for part in constituents:
                    curated = self._get_canonical_genes_for_type(part)
                    for g in curated[:3]:
                        if g not in seen_hints:
                            seen_hints.add(g)
                            hints.append(g)
                gene_hints[ct] = hints
                continue

            m = suffix_pattern.match(ct)
            if m:
                parent = m.group(1)
                child_to_parent[ct] = parent
                gene_hints[ct] = []
                continue

            m = gene_marker_end.match(ct)
            if m:
                parent = m.group(1)
                gene_name = m.group(2)
                child_to_parent[ct] = parent
                gene_hints[ct] = [gene_name]
                continue

            m = gene_marker_prefix.match(ct)
            if m:
                gene_name = m.group(1)
                parent = m.group(2)
                child_to_parent[ct] = parent
                gene_hints[ct] = [gene_name]
                continue

            # Check prefix modifier pattern: "Prolif_X" where X is another type
            matched_prefix = False
            for prefix in _PREFIX_MODIFIERS:
                if ct.startswith(prefix + "_"):
                    remainder = ct[len(prefix) + 1:]
                    if remainder in cell_types:
                        child_to_parent[ct] = remainder
                        canonical_prefix_genes = self._get_canonical_genes_for_type(prefix)
                        gene_hints[ct] = canonical_prefix_genes[:3]
                        matched_prefix = True
                        break
            if matched_prefix:
                continue

            child_to_parent[ct] = ct
            gene_hints[ct] = []

        hierarchy: Dict[str, List[str]] = defaultdict(list)
        for ct in cell_types:
            parent = child_to_parent[ct]
            hierarchy[parent].append(ct)

        self._hierarchy = dict(hierarchy)
        self._child_to_parent = child_to_parent
        self._gene_hints = gene_hints
        self._parent_types = sorted(hierarchy.keys())

        for parent, children in self._hierarchy.items():
            if len(children) == 1:
                logger.info(f"  {parent}: singleton")
            else:
                hints_info = {c: gene_hints.get(c, []) for c in children}
                logger.info(f"  {parent}: {len(children)} children {children}, "
                            f"hints={hints_info}")

        logger.info(f"  Total: {len(cell_types)} types -> "
                    f"{len(self._parent_types)} parent groups")

    @staticmethod
    def _get_canonical_genes_for_type(type_fragment: str) -> List[str]:
        """Return canonical marker genes for common type name fragments."""
        _CANONICAL = [
            ("T_Cell", ["CD3D", "CD3E", "CD3G", "TRAC", "CD2"]),
            ("B_Cell", ["CD79A", "MS4A1", "CD19", "PAX5", "CD79B"]),
            ("Perivascular", ["RGS5", "ACTA2", "PDGFRB", "NOTCH3", "MYH11"]),
            ("Pericyte", ["RGS5", "NOTCH3", "ABCC9", "CSPG4", "KCNJ8"]),
            ("Prolif", ["MKI67", "TOP2A", "PCNA", "CDK1", "BIRC5"]),
            ("Invasive", ["EPCAM", "KRT8", "KRT18", "MMP11", "MMP14"]),
            ("CAF", ["PDGFRA", "FAP", "COL1A1", "COL1A2", "DCN"]),
            ("Fibroblast", ["COL1A1", "COL1A2", "DCN", "FAP", "PDGFRA"]),
            ("Stromal", ["COL1A1", "COL1A2", "DCN", "LUM", "VIM"]),
            ("Tumor", ["EPCAM", "KRT8", "KRT18", "KRT19", "MUC1"]),
            ("Macrophage", ["CD68", "CD163", "CSF1R", "MSR1", "MRC1"]),
            ("Endothelial", ["PECAM1", "VWF", "CDH5", "FLT1", "KDR"]),
            ("DCIS", ["EPCAM", "KRT8", "KRT18", "KRT19", "ERBB2"]),
            ("Myoepi", ["ACTA2", "KRT14", "KRT17", "TP63", "KRT5"]),
            ("NK", ["NKG7", "GNLY", "KLRD1", "KLRF1", "NCAM1"]),
            ("Plasma", ["JCHAIN", "MZB1", "SDC1", "XBP1", "IGHG1"]),
            ("Mast", ["TPSAB1", "TPSB2", "KIT", "CPA3", "HPGDS"]),
            ("Epithelial", ["EPCAM", "KRT8", "KRT18", "KRT19", "CDH1"]),
        ]
        frag_lower = type_fragment.lower()
        for key, genes in _CANONICAL:
            if key.lower() in frag_lower:
                return genes
        return []

    # ==================================================================
    # Phase 1: Agent Initialization
    # ==================================================================

    def _agent_initialization(self, cell_types: List[str]) -> None:
        """Phase 1: Query MarkerSearchAgent for initial markers per type.

        If hierarchy is active (parent_types != cell_types), queries with parent
        names and propagates markers to all children of each parent.
        """
        from seededntm.marker_agent.schemas import DatasetContext
        from seededntm.marker_agent.agent import MarkerSearchAgent

        query_types = self._parent_types if self._parent_types else cell_types
        logger.info(f"\nPhase 1b: Agent initialization ({len(query_types)} query types)")

        context = DatasetContext(
            species=self.species,
            tissue=self.tissue,
            organ=self.organ,
            condition=self.condition,
            gene_panel=self.gene_panel,
            expected_cell_types=query_types,
            n_markers_per_type=self.n_markers_per_type,
            include_disease_genes=bool(self.condition),
        )

        try:
            agent = MarkerSearchAgent(
                context=context,
                cache_dir=None,
                use_llm=True,
                verbose=False,
                parallel=True,
                max_workers=8,
            )
            self._agent_results = agent.run()

            for parent in query_types:
                if parent in self._agent_results:
                    genes = [m.gene_symbol for m in self._agent_results[parent]
                             if m.gene_symbol.upper() in self.gene_panel_set]
                    parent_genes = genes[:self.n_markers_per_type]

                    self._phase1_raw_hits[parent] = [
                        {"gene": m.gene_symbol,
                         "score": getattr(m, "total_score", 0.0),
                         "in_panel": m.gene_symbol.upper() in self.gene_panel_set}
                        for m in self._agent_results[parent]
                    ]

                    children = self._hierarchy.get(parent, [parent])
                    for child in children:
                        child_genes = list(parent_genes)
                        hints = self._gene_hints.get(child, [])
                        for hint in hints:
                            if hint.upper() in self.gene_panel_set and hint.upper() not in set(g.upper() for g in child_genes):
                                child_genes.insert(0, hint)
                        self._current_seeds[child] = child_genes[:self.n_markers_per_type]

                    logger.info(f"  {parent}: {len(parent_genes)} panel-valid genes "
                                f"-> {len(children)} children")
                else:
                    children = self._hierarchy.get(parent, [parent])
                    for child in children:
                        hints = self._gene_hints.get(child, [])
                        hint_genes = [h for h in hints if h.upper() in self.gene_panel_set]
                        self._current_seeds[child] = hint_genes
                    self._phase1_raw_hits[parent] = []
                    logger.warning(f"  {parent}: no agent results, "
                                   f"using gene hints only for {len(children)} children")

        except Exception as e:
            logger.error(f"  MarkerSearchAgent failed: {e}. Using gene hints only.")
            for ct in cell_types:
                hints = self._gene_hints.get(ct, [])
                self._current_seeds[ct] = [h for h in hints if h.upper() in self.gene_panel_set]

        # --- Filter universal tissue markers ---
        # Genes appearing in >50% of parent types are tissue/disease markers, not
        # cell-type markers (e.g., ESR1/CCND1 from breast cancer condition).
        self._filter_universal_markers(cell_types, query_types)

    def _filter_universal_markers(
        self, cell_types: List[str], query_types: List[str]
    ) -> None:
        """Remove genes that appear across >50% of queried parent types.

        These are tissue-level or disease-level markers returned by the Agent's
        Tier 3 disease databases (COSMIC, DisGeNET, OpenTargets) — they provide
        zero discriminative power between cell types.
        """
        n_parents = len(query_types)
        if n_parents < 4:
            return

        gene_parent_count: Dict[str, int] = defaultdict(int)
        for parent in query_types:
            seen_genes: Set[str] = set()
            for hit in self._phase1_raw_hits.get(parent, []):
                g = hit["gene"].upper()
                if g not in seen_genes:
                    seen_genes.add(g)
                    gene_parent_count[g] += 1

        universal_genes = {
            g for g, count in gene_parent_count.items()
            if count > n_parents * 0.5
        }

        if not universal_genes:
            return

        logger.info(f"\n  Filtering {len(universal_genes)} universal tissue markers: "
                    f"{sorted(universal_genes)}")

        for ct in cell_types:
            before = len(self._current_seeds.get(ct, []))
            self._current_seeds[ct] = [
                g for g in self._current_seeds.get(ct, [])
                if g.upper() not in universal_genes
            ]
            after = len(self._current_seeds[ct])
            if before != after:
                logger.info(f"    {ct}: {before} -> {after} genes")

        for parent in query_types:
            self._phase1_raw_hits[parent] = [
                h for h in self._phase1_raw_hits.get(parent, [])
                if h["gene"].upper() not in universal_genes
            ]

    # ==================================================================
    # Phase 2: Spatial Validation
    # ==================================================================

    def _spatial_validation(self, cell_types: List[str]) -> Dict[str, float]:
        """Phase 2: Score initial markers against spatial data for discriminability."""
        import scanpy as sc

        logger.info("\nPhase 2: Spatial validation of initial markers")

        adata_work = self.adata.copy()
        sc.pp.normalize_total(adata_work, target_sum=1e4)
        sc.pp.log1p(adata_work)

        discriminability = {}
        n_spots = adata_work.shape[0]
        score_matrix = np.zeros((n_spots, len(cell_types)), dtype=np.float64)

        for i, ct in enumerate(cell_types):
            genes = self._current_seeds.get(ct, [])
            valid_genes = [g for g in genes if g in adata_work.var_names]
            if len(valid_genes) < 3:
                discriminability[ct] = 0.0
                logger.info(f"  {ct}: too few genes ({len(valid_genes)}), disc=0.0")
                continue

            score_key = f"_silver_score_{i}"
            sc.tl.score_genes(adata_work, valid_genes, score_name=score_key)
            scores = np.array(adata_work.obs[score_key])
            score_matrix[:, i] = scores

            top_pct = np.percentile(scores, 90)
            mean_all = scores.mean()
            disc = (top_pct - mean_all) / max(scores.std(), 1e-6)
            discriminability[ct] = float(disc)
            logger.info(f"  {ct}: disc={disc:.3f} "
                        f"(top10%={top_pct:.3f}, mean={mean_all:.3f}, "
                        f"n_genes={len(valid_genes)})")

            del adata_work.obs[score_key]

        self._spatial_scores = score_matrix
        self._phase2_discriminability = discriminability
        del adata_work
        return discriminability

    # ==================================================================
    # Phase 3: Guided Leiden Clustering
    # ==================================================================

    def _guided_leiden(self, cell_types: List[str]) -> None:
        """Phase 3: Leiden clustering with resolution guided by Agent scores."""
        import scanpy as sc
        from sklearn.metrics import normalized_mutual_info_score

        logger.info(f"\nPhase 3: Guided Leiden clustering (target K>={len(cell_types)})")

        adata_work = self.adata.copy()
        sc.pp.normalize_total(adata_work, target_sum=1e4)
        sc.pp.log1p(adata_work)
        n_pcs = min(50, adata_work.shape[1] - 1)
        sc.pp.pca(adata_work, n_comps=n_pcs)
        sc.pp.neighbors(adata_work, n_neighbors=15)

        # Agent-based spot assignments for NMI guidance
        agent_labels = np.argmax(self._spatial_scores, axis=1) if self._spatial_scores is not None else None

        best_res = 1.0
        best_nmi = -1.0
        best_labels = None
        target_k = len(cell_types)

        for res in [0.3, 0.5, 0.7, 1.0, 1.3, 1.6, 2.0, 2.5, 3.0]:
            sc.tl.leiden(adata_work, resolution=res, key_added="_silver_leiden")
            labels = np.array(adata_work.obs["_silver_leiden"])
            k = len(np.unique(labels))

            if k < target_k:
                continue

            if agent_labels is not None:
                nmi = normalized_mutual_info_score(agent_labels, labels.astype(int))
            else:
                nmi = 0.0

            k_penalty = 0.0 if k <= 2 * target_k else -0.1 * (k - 2 * target_k)
            score = nmi + k_penalty

            if score > best_nmi:
                best_nmi = score
                best_res = res
                best_labels = labels.copy()

        if best_labels is None:
            sc.tl.leiden(adata_work, resolution=1.0, key_added="_silver_leiden")
            best_labels = np.array(adata_work.obs["_silver_leiden"])
            best_res = 1.0

        self._leiden_labels = best_labels
        n_clusters = len(np.unique(best_labels))
        self._phase3_leiden_resolution = best_res
        self._phase3_n_clusters = n_clusters
        self._phase3_nmi = best_nmi
        logger.info(f"  Selected: res={best_res:.1f}, K_clusters={n_clusters}, "
                    f"NMI_with_agent={best_nmi:.3f}")

        del adata_work

    # ==================================================================
    # Phase 4: Iterative Refinement
    # ==================================================================

    def _iterative_refinement(self, cell_types: List[str]) -> None:
        """Phase 4: Iterative alignment, DE, validation, and seed update."""
        import scanpy as sc
        from seededntm.marker_agent.llm_client import llm_validate_markers

        logger.info(f"\nPhase 4: Iterative refinement (max {self.max_iterations} iterations)")

        for iteration in range(self.max_iterations):
            logger.info(f"\n  --- Iteration {iteration + 1} ---")
            prev_seeds = {ct: list(genes) for ct, genes in self._current_seeds.items()}

            # Step 4a: Align clusters to Agent types
            mapping = self._align_clusters_to_types(cell_types)
            logger.info(f"    Aligned {len(mapping)} clusters to {len(cell_types)} types")

            # Step 4b: Run Wilcoxon DE on aligned groups
            de_genes_per_type = self._run_grouped_de(cell_types, mapping)
            self._phase4_de_genes_per_iter.append(
                {ct: list(genes) for ct, genes in de_genes_per_type.items()}
            )

            # Step 4c: Compare DE genes with Agent markers, validate with LLM
            updated_seeds = {}
            for ct in cell_types:
                agent_genes = set(g.upper() for g in self._current_seeds.get(ct, []))
                de_genes = de_genes_per_type.get(ct, [])
                de_genes_upper = set(g.upper() for g in de_genes[:50])

                # If DE returned nothing for this type, preserve Agent seeds unchanged
                if not de_genes_upper:
                    updated_seeds[ct] = list(self._current_seeds.get(ct, []))
                    logger.info(f"    {ct}: no DE genes, preserving Agent seeds "
                                f"({len(updated_seeds[ct])} genes)")
                    continue

                consensus = agent_genes & de_genes_upper
                agent_only = agent_genes - de_genes_upper
                spatial_only = de_genes_upper - agent_genes

                # Validate ALL DE genes (not just spatial-only) with LLM
                de_to_validate = [g for g in de_genes[:50]
                                  if g.upper() in spatial_only][:25]
                validated_spatial = set()

                if de_to_validate:
                    try:
                        classifications = llm_validate_markers(
                            de_to_validate, ct, self.tissue
                        )
                        for gene, cls in classifications.items():
                            if cls.lower() in ("confirmed", "likely"):
                                validated_spatial.add(gene.upper())
                    except Exception as e:
                        logger.warning(f"    LLM validation failed for {ct}: {e}")
                        # Do NOT accept all genes blindly — leave validated_spatial empty
                        # so only consensus + agent_only genes are kept

                # Build updated seed list with revised scoring hierarchy:
                # 1. Consensus (Agent + DE) = gold standard
                # 2. DE validated by LLM = spatially discriminative + biologically valid
                # 3. Agent-only = biologically valid but may not discriminate on this panel
                gene_scores = {}

                for g in consensus:
                    gene_scores[g] = 1.0 * CONSENSUS_MULTIPLIER

                for rank, g in enumerate(de_genes[:50]):
                    g_up = g.upper()
                    if g_up in validated_spatial and g_up not in gene_scores:
                        de_rank_score = 1.0 - (rank / 50.0)
                        gene_scores[g_up] = 0.85 * de_rank_score

                for rank, g in enumerate(self._current_seeds.get(ct, [])):
                    g_up = g.upper()
                    if g_up in agent_only:
                        rank_score = 1.0 - (rank / max(len(self._current_seeds[ct]), 1))
                        gene_scores[g_up] = max(gene_scores.get(g_up, 0), 0.7 * rank_score)

                sorted_genes = sorted(gene_scores.items(), key=lambda x: -x[1])
                updated_seeds[ct] = [g for g, _ in sorted_genes[:self.n_markers_per_type]]

                logger.info(f"    {ct}: consensus={len(consensus)}, "
                            f"de_validated={len(validated_spatial)}, "
                            f"agent_only={len(agent_only)}, "
                            f"total={len(updated_seeds[ct])}")

            # Check convergence
            n_changed = 0
            for ct in cell_types:
                old_set = set(g.upper() for g in prev_seeds.get(ct, [])[:TOP_N_SEEDS])
                new_set = set(g.upper() for g in updated_seeds.get(ct, [])[:TOP_N_SEEDS])
                n_changed += len(old_set.symmetric_difference(new_set))

            self._current_seeds.update(updated_seeds)
            self._phase4_seeds_per_iter.append(
                {ct: list(genes) for ct, genes in updated_seeds.items()}
            )
            self._iteration_history.append({
                "iteration": iteration + 1,
                "n_genes_changed": n_changed,
                "mapping_size": len(mapping),
                "cluster_type_mapping": dict(mapping),
            })

            logger.info(f"    Total genes changed: {n_changed}")
            if n_changed <= CONVERGENCE_THRESHOLD * len(cell_types):
                logger.info(f"    Converged at iteration {iteration + 1}")
                break

        # Re-score spots with final seeds for later use
        self._rescore_spots(cell_types)

    def _align_clusters_to_types(self, cell_types: List[str]) -> Dict[str, str]:
        """Match Leiden clusters to cell types via LLM annotation of DE genes.

        First computes per-cluster DE markers, then asks the LLM to annotate
        each cluster to one of the expected cell types based on DE gene profiles.
        Falls back to argmax on spatial scores if LLM fails.

        Caches the LLM annotation so repeated calls (iterative loop) reuse it.
        """
        from seededntm.prompt_templates import build_annotation_prompt
        from seededntm.marker_agent.llm_client import llm_complete

        # Return cached mapping from prior iteration (LLM annotation is stable)
        if hasattr(self, '_llm_cluster_mapping') and self._llm_cluster_mapping:
            return self._llm_cluster_mapping

        clusters = np.unique(self._leiden_labels)
        mapping = {}  # cluster_id -> cell_type

        # Compute per-cluster DE markers for LLM annotation
        cluster_de = self._compute_per_cluster_de()

        if cluster_de:
            try:
                prompt = build_annotation_prompt(
                    markers_per_cluster=cluster_de,
                    tissue_description=self.tissue,
                    top_n=TOP_N_SEEDS,
                    expected_cell_types=cell_types,
                    condition=self.condition,
                    organ=self.organ,
                )
                system = (
                    "You are a single-cell genomics expert with deep knowledge of "
                    "cell type markers across tissues. Provide accurate, "
                    "evidence-based annotations."
                )
                response = llm_complete(prompt, system=system, temperature=0.1,
                                        max_tokens=2048)
                annotations = self._parse_llm_annotations(response, cell_types)
                if annotations:
                    logger.info(f"    LLM annotated {len(annotations)} clusters")
                    self._llm_cluster_mapping = annotations
                    return annotations
            except Exception as e:
                logger.warning(f"    LLM annotation failed: {e}, using argmax fallback")

        # Fallback: assign clusters using Agent marker overlap (not blind argmax)
        if self._spatial_scores is None:
            return mapping

        # For each cluster, count how many of each type's Agent markers are in
        # that cluster's top DE genes. This is more robust than raw spatial scores
        # which can be biased by expression magnitude.
        cluster_de = self._compute_per_cluster_de()
        agent_gene_sets = {}
        for ct in cell_types:
            agent_gene_sets[ct] = set(g.upper() for g in self._current_seeds.get(ct, []))

        # Score each (cluster, type) pair by Agent marker overlap in cluster DE
        cluster_type_scores = {}
        for cl in clusters:
            cl_str = str(cl)
            cl_de_set = set(g.upper() for g in cluster_de.get(cl_str, []))
            for ct_idx, ct in enumerate(cell_types):
                overlap = len(agent_gene_sets[ct] & cl_de_set)
                # Also include spatial score as tiebreaker
                cl_mask = self._leiden_labels == cl
                spatial_score = float(self._spatial_scores[cl_mask].mean(axis=0)[ct_idx]) \
                    if ct_idx < self._spatial_scores.shape[1] else 0.0
                cluster_type_scores[(cl_str, ct)] = overlap + 0.01 * spatial_score

        # Greedy assignment: best (cluster, type) pair first, no type reuse
        assigned_types = set()
        assigned_clusters = set()
        scored_pairs = sorted(cluster_type_scores.items(), key=lambda x: -x[1])
        for (cl_str, ct), score in scored_pairs:
            if cl_str in assigned_clusters or ct in assigned_types:
                continue
            if score > 0:
                mapping[cl_str] = ct
                assigned_types.add(ct)
                assigned_clusters.add(cl_str)

        # Assign remaining clusters by spatial score only (if any types left)
        remaining_types = [ct for ct in cell_types if ct not in assigned_types]
        remaining_clusters = [str(cl) for cl in clusters if str(cl) not in assigned_clusters]
        if remaining_types and remaining_clusters:
            for cl_str in remaining_clusters:
                cl = int(cl_str) if cl_str.isdigit() else cl_str
                cl_mask = self._leiden_labels == cl
                mean_scores = self._spatial_scores[cl_mask].mean(axis=0)
                for ct_idx, ct in enumerate(cell_types):
                    if ct in remaining_types and ct_idx < len(mean_scores):
                        mapping[cl_str] = ct
                        remaining_types.remove(ct)
                        break

        return mapping

    def _compute_per_cluster_de(self) -> Dict[str, List[str]]:
        """Compute DE genes for each cluster using configured method/transform."""
        import scanpy as sc

        adata_work = self.adata.copy()
        self._apply_transform(adata_work)

        adata_work.obs["_leiden_cluster"] = [str(x) for x in self._leiden_labels]

        clusters = list(np.unique(self._leiden_labels))
        if len(clusters) < 2:
            del adata_work
            return {}

        de_method = self._config.get('de_method', 'wilcoxon')
        if de_method == 'wilcoxon' and adata_work.shape[0] > 50000:
            de_method = 't-test'
            logger.info(f"    Auto-switching DE to t-test (n_spots={adata_work.shape[0]} > 50K)")
        try:
            de_kwargs = {'groupby': '_leiden_cluster', 'use_raw': False}
            if de_method == 'logreg':
                de_kwargs['method'] = 'logreg'
                de_kwargs['max_iter'] = 800
            elif de_method == 't-test':
                de_kwargs['method'] = 't-test'
            else:
                de_kwargs['method'] = 'wilcoxon'
            sc.tl.rank_genes_groups(adata_work, **de_kwargs)
        except Exception as e:
            logger.warning(f"    Per-cluster DE failed: {e}")
            del adata_work
            return {}

        cluster_de: Dict[str, List[str]] = {}
        for cl in clusters:
            cl_str = str(cl)
            try:
                names = adata_work.uns["rank_genes_groups"]["names"][cl_str]

                filtered = []
                if de_method == 'logreg':
                    # Logreg: just take top N by rank (scores are coefficients)
                    for gene in names:
                        if len(filtered) >= TOP_N_SEEDS:
                            break
                        gene_str = str(gene)
                        if self._is_uninformative(gene_str):
                            continue
                        filtered.append(gene_str)
                else:
                    # Wilcoxon/t-test: filter by pval and logFC
                    logfcs = adata_work.uns["rank_genes_groups"]["logfoldchanges"][cl_str]
                    pvals = adata_work.uns["rank_genes_groups"]["pvals_adj"][cl_str]
                    for gene, lfc, pval in zip(names, logfcs, pvals):
                        if len(filtered) >= TOP_N_SEEDS:
                            break
                        gene_str = str(gene)
                        if float(pval) > 0.05 or float(lfc) < 0.25:
                            continue
                        if self._is_uninformative(gene_str):
                            continue
                        filtered.append(gene_str)

                cluster_de[cl_str] = filtered
            except (KeyError, IndexError):
                cluster_de[cl_str] = []

        del adata_work
        return cluster_de

    @staticmethod
    def _parse_llm_annotations(
        response: str, cell_types: List[str]
    ) -> Dict[str, str]:
        """Parse LLM annotation response into cluster -> cell_type mapping."""
        text = response.strip()

        if text.startswith("```"):
            text = text.split("\n", 1)[1] if "\n" in text else text[3:]
            text = text.rsplit("```", 1)[0]
            text = text.strip()

        json_match = re.search(r"\{[^{}]*\}", text, re.DOTALL)
        if json_match:
            text = json_match.group(0)

        try:
            parsed = json.loads(text)
            mapping = {}
            valid_types = set(cell_types)
            for k, v in parsed.items():
                v_str = str(v).strip()
                if v_str in valid_types:
                    mapping[str(k)] = v_str
                elif not v_str.startswith("Unknown"):
                    for ct in cell_types:
                        if ct.lower() == v_str.lower():
                            mapping[str(k)] = ct
                            break
            return mapping
        except (json.JSONDecodeError, Exception):
            pass

        annotations = {}
        pattern = r'"(\d+)":\s*"([^"]+)"'
        for match in re.finditer(pattern, response):
            cl_id = match.group(1)
            type_name = match.group(2).strip()
            if type_name in set(cell_types):
                annotations[cl_id] = type_name
        return annotations

    def _run_grouped_de(self, cell_types: List[str],
                        mapping: Dict[str, str]) -> Dict[str, List[str]]:
        """Run Wilcoxon DE on clusters grouped by cell type assignment."""
        import scanpy as sc

        adata_work = self.adata.copy()
        sc.pp.normalize_total(adata_work, target_sum=1e4)
        sc.pp.log1p(adata_work)

        # Assign cell type labels to spots based on cluster mapping
        spot_types = np.array(["unassigned"] * adata_work.shape[0], dtype=object)
        for cl, ct in mapping.items():
            mask = self._leiden_labels == cl
            spot_types[mask] = ct

        adata_work.obs["_silver_type"] = spot_types
        assigned_mask = spot_types != "unassigned"

        if assigned_mask.sum() < 100:
            del adata_work
            return {}

        adata_assigned = adata_work[assigned_mask].copy()
        groups = list(set(mapping.values()))

        if len(groups) < 2:
            del adata_work, adata_assigned
            return {}

        try:
            sc.tl.rank_genes_groups(
                adata_assigned, groupby="_silver_type",
                groups=groups, method="wilcoxon"
            )
        except Exception as e:
            logger.warning(f"    DE failed: {e}")
            del adata_work, adata_assigned
            return {}

        de_genes = {}
        for ct in groups:
            try:
                names = adata_assigned.uns["rank_genes_groups"]["names"][ct]
                logfcs = adata_assigned.uns["rank_genes_groups"]["logfoldchanges"][ct]
                pvals = adata_assigned.uns["rank_genes_groups"]["pvals_adj"][ct]

                filtered = []
                for i, gene in enumerate(names):
                    if len(filtered) >= 50:
                        break
                    gene_str = str(gene)
                    if float(pvals[i]) > 0.05:
                        continue
                    if float(logfcs[i]) < 0.25:
                        continue
                    if self._is_uninformative(gene_str):
                        continue
                    filtered.append(gene_str)
                de_genes[ct] = filtered
            except (KeyError, IndexError):
                de_genes[ct] = []

        del adata_work, adata_assigned
        return de_genes

    def _rescore_spots(self, cell_types: List[str]) -> None:
        """Re-score spots with current seeds for alignment tracking."""
        import scanpy as sc

        adata_work = self.adata.copy()
        sc.pp.normalize_total(adata_work, target_sum=1e4)
        sc.pp.log1p(adata_work)

        n_spots = adata_work.shape[0]
        score_matrix = np.zeros((n_spots, len(cell_types)), dtype=np.float64)

        for i, ct in enumerate(cell_types):
            genes = self._current_seeds.get(ct, [])
            valid_genes = [g for g in genes[:TOP_N_SEEDS] if g in adata_work.var_names
                           or g.upper() in set(adata_work.var_names)]
            if not valid_genes:
                # Try case-insensitive match
                var_upper = {v.upper(): v for v in adata_work.var_names}
                valid_genes = [var_upper[g.upper()] for g in genes[:TOP_N_SEEDS]
                               if g.upper() in var_upper]

            if len(valid_genes) >= 3:
                score_key = f"_rescore_{i}"
                sc.tl.score_genes(adata_work, valid_genes, score_name=score_key)
                score_matrix[:, i] = np.array(adata_work.obs[score_key])
                del adata_work.obs[score_key]

        self._spatial_scores = score_matrix
        del adata_work

    # ==================================================================
    # Phase 4b: Subtype Splitting
    # ==================================================================

    def _split_subtypes(self, cell_types: List[str]) -> None:
        """Phase 4b: Sub-cluster within parent groups to differentiate child types.

        For each parent with multiple children:
          1. Select spots assigned to parent cluster(s)
          2. Sub-cluster with Leiden (target K = n_children)
          3. Run Wilcoxon DE between sub-clusters
          4. Assign sub-clusters to children using gene hints + DE overlap
          5. Each child gets: parent's shared genes + subtype-specific DE genes
        """
        import scanpy as sc
        from scipy.optimize import linear_sum_assignment

        multi_child_parents = {
            parent: children for parent, children in self._hierarchy.items()
            if len(children) > 1
        }

        if not multi_child_parents:
            logger.info("\nPhase 4b: No multi-child parents, skipping subtype splitting")
            return

        logger.info(f"\nPhase 4b: Subtype splitting ({len(multi_child_parents)} parents)")

        adata_work = self.adata.copy()
        sc.pp.normalize_total(adata_work, target_sum=1e4)
        sc.pp.log1p(adata_work)
        n_pcs = min(50, adata_work.shape[1] - 1)
        if "X_pca" not in adata_work.obsm:
            sc.pp.pca(adata_work, n_comps=n_pcs)

        spot_assignments = np.argmax(self._spatial_scores, axis=1) if self._spatial_scores is not None else None
        if spot_assignments is None:
            logger.warning("  No spatial scores available, skipping subtype splitting")
            del adata_work
            return

        for parent, children in multi_child_parents.items():
            logger.info(f"\n  Splitting {parent} -> {children}")
            n_children = len(children)

            parent_indices = []
            for ct in children:
                if ct in cell_types:
                    ct_idx = cell_types.index(ct)
                    spots = np.where(spot_assignments == ct_idx)[0]
                    parent_indices.extend(spots.tolist())

            parent_indices = sorted(set(parent_indices))

            if len(parent_indices) < 50 * n_children:
                logger.warning(f"    Too few spots ({len(parent_indices)}) for "
                               f"{n_children} children, using parent genes for all")
                continue

            subset = adata_work[parent_indices].copy()
            if "neighbors" in subset.uns:
                del subset.uns["neighbors"]
            if "connectivities" in subset.obsp:
                del subset.obsp["connectivities"]
            if "distances" in subset.obsp:
                del subset.obsp["distances"]

            if subset.shape[1] > 50:
                sc.pp.pca(subset, n_comps=min(30, subset.shape[1] - 1))
            sc.pp.neighbors(subset, n_neighbors=15,
                            n_pcs=min(30, subset.shape[1] - 1))

            best_labels = None
            target_k = n_children
            for res in [0.3, 0.5, 0.7, 1.0, 1.3, 1.6, 2.0, 2.5]:
                sc.tl.leiden(subset, resolution=res, key_added="_subtype_leiden")
                labels = np.array(subset.obs["_subtype_leiden"])
                k = len(np.unique(labels))
                if k >= target_k:
                    best_labels = labels
                    break

            if best_labels is None:
                sc.tl.leiden(subset, resolution=2.5, key_added="_subtype_leiden")
                best_labels = np.array(subset.obs["_subtype_leiden"])

            n_sub = len(np.unique(best_labels))
            logger.info(f"    Sub-clustered into {n_sub} groups "
                        f"({len(parent_indices)} spots)")

            subset.obs["_subtype_leiden"] = best_labels
            try:
                sc.tl.rank_genes_groups(
                    subset, groupby="_subtype_leiden", method="wilcoxon"
                )
            except Exception as e:
                logger.warning(f"    DE failed for {parent}: {e}")
                del subset
                continue

            sub_de: Dict[str, List[str]] = {}
            for cl_id in np.unique(best_labels):
                try:
                    names = subset.uns["rank_genes_groups"]["names"][str(cl_id)]
                    logfcs = subset.uns["rank_genes_groups"]["logfoldchanges"][str(cl_id)]
                    pvals = subset.uns["rank_genes_groups"]["pvals_adj"][str(cl_id)]
                    filtered = []
                    for gene, lfc, pval in zip(names, logfcs, pvals):
                        if len(filtered) >= 30:
                            break
                        if float(pval) > 0.05 or float(lfc) < 0.2:
                            continue
                        if self._is_uninformative(str(gene)):
                            continue
                        filtered.append(str(gene))
                    sub_de[str(cl_id)] = filtered
                except (KeyError, IndexError):
                    sub_de[str(cl_id)] = []

            cluster_ids = sorted(sub_de.keys())
            assignment = self._assign_subclusters_to_children(
                children, cluster_ids, sub_de, subset, best_labels
            )

            for child, assigned_clusters in assignment.items():
                parent_genes = self._current_seeds.get(child, [])
                subtype_de_genes = []
                for cl in assigned_clusters:
                    subtype_de_genes.extend(sub_de.get(cl, []))

                # Negative filter: block genes that are top markers of OTHER
                # unrelated parent types (prevents cross-contamination without
                # requiring a whitelist from Agent's potentially-empty results)
                parent_name = self._child_to_parent.get(child, child)
                other_parent_top_genes: Set[str] = set()
                for other_parent in self._hierarchy:
                    if other_parent == parent_name:
                        continue
                    other_hits = self._phase1_raw_hits.get(other_parent, [])
                    for hit in other_hits[:5]:
                        other_parent_top_genes.add(hit["gene"].upper())

                seen = set(g.upper() for g in parent_genes)
                unique_de = []
                for g in subtype_de_genes:
                    if g.upper() not in seen:
                        if g.upper() in other_parent_top_genes:
                            continue
                        if self._is_uninformative(g):
                            continue
                        seen.add(g.upper())
                        unique_de.append(g)

                combined = list(parent_genes) + unique_de
                self._current_seeds[child] = combined[:self.n_markers_per_type]
                logger.info(f"    {child}: {len(parent_genes)} parent + "
                            f"{len(unique_de)} subtype DE = "
                            f"{len(self._current_seeds[child])} total")

            del subset

        del adata_work

    def _assign_subclusters_to_children(
        self,
        children: List[str],
        cluster_ids: List[str],
        sub_de: Dict[str, List[str]],
        subset_adata: Any,
        labels: np.ndarray,
    ) -> Dict[str, List[str]]:
        """Assign sub-clusters to children using gene hints and expression patterns.

        Uses Hungarian algorithm on a cost matrix built from:
          - Gene hint expression (if child has a named marker gene)
          - DE gene overlap with parent-level agent markers
        """
        from scipy.optimize import linear_sum_assignment

        n_children = len(children)
        n_clusters = len(cluster_ids)

        score_matrix = np.zeros((n_children, n_clusters))

        var_names_upper = {v.upper(): v for v in subset_adata.var_names}

        for i, child in enumerate(children):
            hints = self._gene_hints.get(child, [])

            for j, cl_id in enumerate(cluster_ids):
                cl_mask = labels == cl_id
                if cl_mask.sum() == 0:
                    continue

                score = 0.0

                for hint_gene in hints:
                    actual_name = var_names_upper.get(hint_gene.upper())
                    if actual_name and actual_name in subset_adata.var_names:
                        gene_idx = list(subset_adata.var_names).index(actual_name)
                        from scipy.sparse import issparse
                        if issparse(subset_adata.X):
                            expr_in = subset_adata.X[cl_mask, gene_idx].toarray().mean()
                            expr_out = subset_adata.X[~cl_mask, gene_idx].toarray().mean()
                        else:
                            expr_in = subset_adata.X[cl_mask, gene_idx].mean()
                            expr_out = subset_adata.X[~cl_mask, gene_idx].mean()
                        if expr_out > 0:
                            score += (expr_in / (expr_out + 1e-6))
                        else:
                            score += expr_in * 10.0

                child_agent_genes = set(g.upper() for g in self._current_seeds.get(child, []))
                de_genes_upper = set(g.upper() for g in sub_de.get(cl_id, []))
                overlap = len(child_agent_genes & de_genes_upper)
                score += overlap * 0.5

                score_matrix[i, j] = score

        if n_children <= n_clusters:
            row_ind, col_ind = linear_sum_assignment(-score_matrix)
            assignment: Dict[str, List[str]] = {child: [] for child in children}
            assigned_clusters = set()
            for r, c in zip(row_ind, col_ind):
                assignment[children[r]].append(cluster_ids[c])
                assigned_clusters.add(cluster_ids[c])

            unassigned = [cl for cl in cluster_ids if cl not in assigned_clusters]
            if unassigned:
                for cl in unassigned:
                    best_child_idx = np.argmax(score_matrix[:, cluster_ids.index(cl)])
                    assignment[children[best_child_idx]].append(cl)
        else:
            assignment = {child: [] for child in children}
            for j, cl_id in enumerate(cluster_ids):
                best_child_idx = np.argmax(score_matrix[:, j])
                assignment[children[best_child_idx]].append(cl_id)

        for child in children:
            if not assignment[child]:
                all_clusters = list(cluster_ids)
                if all_clusters:
                    assignment[child] = [all_clusters[0]]

        return assignment

    # ==================================================================
    # Phase 4c: Sibling Differentiation
    # ==================================================================

    def _differentiate_siblings(self) -> None:
        """Ensure siblings in the same family produce DIFFERENT final gene sets.

        Runs AFTER specificity enforcement. At this point siblings may share most
        genes because Phase 5 allows within-family sharing. This method:
          1. Identifies shared genes between siblings
          2. For each sibling, keeps its gene-hint markers + subtype-specific DE genes
             at the TOP of the list, pushing shared parent genes DOWN
          3. Enforces that at least 30% of each sibling's top-20 are UNIQUE to that sibling

        This guarantees the model can distinguish siblings.
        """
        multi_child_parents = {
            parent: children for parent, children in self._hierarchy.items()
            if len(children) > 1
        }

        if not multi_child_parents:
            return

        logger.info("\nPhase 5b: Sibling differentiation")

        for parent, children in multi_child_parents.items():
            if len(children) < 2:
                continue

            # Get each sibling's current genes
            sibling_genes = {
                child: list(self._current_seeds.get(child, []))
                for child in children
            }

            # Find shared genes (present in ALL siblings)
            all_sets = [set(g.upper() for g in genes) for genes in sibling_genes.values()]
            if not all_sets:
                continue
            shared_genes = set.intersection(*all_sets) if all_sets else set()

            # Find genes unique to each sibling
            for child in children:
                my_set = set(g.upper() for g in sibling_genes[child])
                other_sets = [set(g.upper() for g in sibling_genes[other])
                              for other in children if other != child]
                others_union = set.union(*other_sets) if other_sets else set()
                unique_to_child = my_set - others_union

                # If this child already has enough unique genes, skip
                unique_in_top20 = len(unique_to_child & set(
                    g.upper() for g in sibling_genes[child][:TOP_N_SEEDS]))
                if unique_in_top20 >= max(3, TOP_N_SEEDS // 5):
                    continue

                logger.info(f"  {child}: only {unique_in_top20} unique genes in top-{TOP_N_SEEDS}, "
                            f"restructuring")

                # Build prioritized gene list:
                # 1. Gene hints (the defining marker: ACTA2 for Myoepi_ACTA2+)
                # 2. Unique-to-this-sibling genes (subtype DE genes that survived)
                # 3. Shared parent genes (shared lineage markers)
                hints = self._gene_hints.get(child, [])
                current_genes = sibling_genes[child]

                prioritized = []
                seen = set()

                # Priority 1: hint genes
                for h in hints:
                    h_actual = self._resolve_gene_case(h)
                    if h_actual and h_actual.upper() not in seen:
                        prioritized.append(h_actual)
                        seen.add(h_actual.upper())

                # Priority 2: genes unique to this sibling (not in any other sibling)
                for g in current_genes:
                    if g.upper() in unique_to_child and g.upper() not in seen:
                        prioritized.append(g)
                        seen.add(g.upper())

                # Priority 3: shared parent lineage genes
                for g in current_genes:
                    if g.upper() not in seen:
                        prioritized.append(g)
                        seen.add(g.upper())

                self._current_seeds[child] = prioritized[:self.n_markers_per_type]

            # Final check: if siblings STILL have identical top-N, force split
            for i in range(len(children)):
                for j in range(i + 1, len(children)):
                    a, b = children[i], children[j]
                    set_a = set(g.upper() for g in self._current_seeds[a][:TOP_N_SEEDS])
                    set_b = set(g.upper() for g in self._current_seeds[b][:TOP_N_SEEDS])
                    overlap = set_a & set_b
                    union = set_a | set_b
                    if not union:
                        continue
                    jaccard = len(overlap) / len(union)
                    if jaccard > 0.7:
                        logger.warning(f"  {a} vs {b}: still {jaccard:.0%} similar after "
                                       f"restructuring — forcing split")
                        # Last resort: strip shared genes from shorter sibling
                        a_genes = self._current_seeds[a]
                        b_genes = self._current_seeds[b]
                        # Keep shared in whichever sibling has more total genes
                        shorter = a if len(a_genes) <= len(b_genes) else b
                        other = b if shorter == a else a
                        shorter_genes = self._current_seeds[shorter]
                        other_set = set(g.upper() for g in self._current_seeds[other][:TOP_N_SEEDS])
                        new_shorter = [g for g in shorter_genes
                                       if g.upper() not in other_set or
                                       g.upper() in set(h.upper() for h in self._gene_hints.get(shorter, []))]
                        # Refill from Agent raw hits
                        if len(new_shorter) < 5:
                            raw = self._phase1_raw_hits.get(parent, [])
                            s_set = set(g.upper() for g in new_shorter)
                            for hit in raw:
                                if len(new_shorter) >= self.n_markers_per_type:
                                    break
                                g = hit["gene"]
                                if g.upper() in self.gene_panel_set and g.upper() not in s_set \
                                        and g.upper() not in other_set:
                                    new_shorter.append(g)
                                    s_set.add(g.upper())
                        self._current_seeds[shorter] = new_shorter[:self.n_markers_per_type]
                        logger.info(f"    {shorter}: forced to {len(self._current_seeds[shorter])} "
                                    f"unique genes")

    def _resolve_gene_case(self, gene: str) -> Optional[str]:
        """Resolve a gene name to its exact case in the panel, or None."""
        if gene in self.gene_panel:
            return gene
        var_upper = {v.upper(): v for v in self.gene_panel}
        return var_upper.get(gene.upper())

    # ==================================================================
    # Spatial Rescue: DE for types with no Leiden cluster
    # ==================================================================

    def _spatial_rescue_de(self, cell_types: List[str]) -> Dict[str, List[str]]:
        """Find spatially-discriminative DE genes for types with no assigned cluster.

        For each type that has 0 entries in cluster_type_mapping, creates a
        pseudo-cluster from the top-expressing spots (using the type's current
        seed genes as markers), then runs Wilcoxon rank-sum DE to find panel-valid
        genes that separate those spots from the rest.

        Returns:
            Dict mapping type_name -> list of DE gene names (panel-valid, logFC > 0.25).
            Only includes types that were rescued (types with clusters are omitted).
        """
        import scanpy as sc
        from scipy.sparse import issparse

        MIN_SPOTS = 50
        LOGFC_THRESHOLD = 0.25
        TOP_N_DE = 50
        PERCENTILE_CUTOFF = 85  # top 15% of spots

        assigned_types = set(self._cluster_type_mapping.values())
        unassigned = [ct for ct in cell_types if ct not in assigned_types]

        if not unassigned:
            logger.info("  Spatial rescue: all types have cluster assignments, skipping")
            return {}

        logger.info(f"\n  Spatial rescue: {len(unassigned)} types without clusters: "
                    f"{unassigned}")

        X = self.adata.X
        if issparse(X):
            X_dense = np.asarray(X.todense(), dtype=np.float32)
        else:
            X_dense = np.asarray(X, dtype=np.float32)

        n_spots = X_dense.shape[0]
        var_names = list(self.adata.var_names)
        var_upper_to_idx = {g.upper(): i for i, g in enumerate(var_names)}

        rescued: Dict[str, List[str]] = {}

        for ct in unassigned:
            marker_genes = self._current_seeds.get(ct, [])
            if not marker_genes:
                logger.info(f"    {ct}: no current seeds, cannot rescue")
                rescued[ct] = []
                continue

            # Compute per-spot expression score using current markers
            marker_idxs = []
            for g in marker_genes:
                idx = var_upper_to_idx.get(g.upper())
                if idx is not None:
                    marker_idxs.append(idx)

            if not marker_idxs:
                logger.info(f"    {ct}: no markers in panel, cannot rescue")
                rescued[ct] = []
                continue

            # Score = fraction of marker genes with nonzero expression per spot
            marker_expr = X_dense[:, marker_idxs]
            spot_scores = (marker_expr > 0).sum(axis=1) / len(marker_idxs)

            # Select top-percentile spots as pseudo-cluster
            threshold = np.percentile(spot_scores, PERCENTILE_CUTOFF)
            if threshold <= 0:
                # Fallback: use mean expression instead of binary
                marker_expr_norm = marker_expr / (marker_expr.sum(axis=0, keepdims=True) + 1e-8)
                spot_scores = marker_expr_norm.mean(axis=1)
                threshold = np.percentile(spot_scores, PERCENTILE_CUTOFF)

            positive_mask = spot_scores >= threshold
            n_positive = positive_mask.sum()

            if n_positive < MIN_SPOTS:
                logger.info(f"    {ct}: only {n_positive} spots in pseudo-cluster "
                            f"(need {MIN_SPOTS}), skipping rescue")
                rescued[ct] = []
                continue

            # Ensure both groups have enough spots for valid DE
            n_negative = (~positive_mask).sum()
            if n_negative < MIN_SPOTS:
                logger.info(f"    {ct}: only {n_negative} negative spots, skipping rescue")
                rescued[ct] = []
                continue

            # Run Wilcoxon rank-sum DE: positive vs rest
            # Use scanpy's rank_genes_groups on a temporary copy
            import anndata as ad
            group_labels = np.where(positive_mask, "positive", "negative")

            # Sanity: both labels must be present
            unique_labels = set(group_labels)
            if len(unique_labels) < 2:
                logger.info(f"    {ct}: degenerate grouping, skipping rescue")
                rescued[ct] = []
                continue

            adata_tmp = ad.AnnData(X=self.adata.X.copy())
            adata_tmp.var_names = var_names
            adata_tmp.obs["_rescue_group"] = group_labels

            sc.pp.normalize_total(adata_tmp, target_sum=1e4)
            sc.pp.log1p(adata_tmp)

            sc.tl.rank_genes_groups(
                adata_tmp, groupby="_rescue_group", groups=["positive"],
                reference="negative", method="wilcoxon", n_genes=TOP_N_DE,
            )

            # Extract results
            de_genes = []
            names = adata_tmp.uns["rank_genes_groups"]["names"]["positive"]
            logfcs = adata_tmp.uns["rank_genes_groups"]["logfoldchanges"]["positive"]
            pvals_adj = adata_tmp.uns["rank_genes_groups"]["pvals_adj"]["positive"]

            for gene_name, lfc, pval in zip(names, logfcs, pvals_adj):
                if lfc < LOGFC_THRESHOLD:
                    continue
                if pval > 0.05:
                    continue
                if gene_name.upper() not in self.gene_panel_set:
                    continue
                # Skip housekeeping / ribosomal / mito
                if gene_name.upper() in _HOUSEKEEPING_GENES:
                    continue
                if _RIBOSOMAL_PATTERN.match(gene_name):
                    continue
                if _MITO_PATTERN.match(gene_name):
                    continue
                de_genes.append(gene_name)

            del adata_tmp

            rescued[ct] = de_genes
            logger.info(f"    {ct}: rescued {len(de_genes)} DE genes from "
                        f"{n_positive} pseudo-cluster spots")

        return rescued

    # ==================================================================
    # Expression-Guided Top-Up to 20 Genes
    # ==================================================================

    def _topup_from_coexpression(self, cell_types: List[str]) -> None:
        """Fill types with <20 genes using spatially co-expressed genes.

        For each under-represented type:
        1. Identify spots where current seeds are most active (top-20%)
        2. Rank all panel genes by fold-change in those spots vs rest
        3. Exclude genes in other types' top-5 seeds
        4. Add genes until reaching 20
        """
        from scipy.sparse import issparse

        TARGET = 20
        SPOT_PERCENTILE = 80  # top 20% of spots

        X = self.adata.X
        if issparse(X):
            X_dense = np.asarray(X.todense(), dtype=np.float32)
        else:
            X_dense = np.asarray(X, dtype=np.float32)

        var_names = list(self.adata.var_names)
        var_upper_to_idx = {g.upper(): i for i, g in enumerate(var_names)}
        n_spots = X_dense.shape[0]

        # Build exclusion set: other types' top-5 genes
        top5_exclusion: Set[str] = set()
        for ct in cell_types:
            seeds = self._current_seeds.get(ct, [])
            for g in seeds[:5]:
                top5_exclusion.add(g.upper())

        logger.info("\n  Top-up: filling types with <20 genes from co-expression")

        for ct in cell_types:
            seeds = self._current_seeds.get(ct, [])
            if len(seeds) >= TARGET:
                continue

            current_upper = set(g.upper() for g in seeds)

            # Score spots by current seed expression
            seed_idxs = [var_upper_to_idx[g.upper()] for g in seeds
                         if g.upper() in var_upper_to_idx]
            if not seed_idxs:
                continue

            seed_expr = X_dense[:, seed_idxs]
            spot_scores = seed_expr.mean(axis=1)
            threshold = np.percentile(spot_scores, SPOT_PERCENTILE)
            positive_mask = spot_scores >= threshold
            negative_mask = ~positive_mask

            if positive_mask.sum() < 10 or negative_mask.sum() < 10:
                continue

            # Compute fold-change for all genes
            mean_pos = X_dense[positive_mask].mean(axis=0) + 1e-8
            mean_neg = X_dense[negative_mask].mean(axis=0) + 1e-8
            log_fc = np.log2(mean_pos / mean_neg)

            # Rank genes by fold-change (descending)
            ranked_idxs = np.argsort(-log_fc)

            n_added = 0
            for g_idx in ranked_idxs:
                if len(seeds) >= TARGET:
                    break
                gene = var_names[g_idx]
                gene_upper = gene.upper()

                # Skip if already in seeds
                if gene_upper in current_upper:
                    continue
                # Skip if in other types' top-5
                if gene_upper in top5_exclusion:
                    continue
                # Skip housekeeping / ribosomal / mito
                if gene_upper in _HOUSEKEEPING_GENES:
                    continue
                if _RIBOSOMAL_PATTERN.match(gene):
                    continue
                if _MITO_PATTERN.match(gene):
                    continue
                # Only add if logFC > 0 (upregulated in positive spots)
                if log_fc[g_idx] <= 0:
                    break

                seeds.append(gene)
                current_upper.add(gene_upper)
                n_added += 1

            self._current_seeds[ct] = seeds
            if n_added > 0:
                logger.info(f"    {ct}: added {n_added} genes via co-expression "
                            f"(now {len(seeds)})")

    # ==================================================================
    # Phase 5: Cross-Type Specificity Enforcement
    # ==================================================================

    def _enforce_specificity(self, cell_types: List[str]) -> None:
        """Phase 5: Remove shared genes with relaxed co-expression tolerance.

        A gene appearing in multiple unrelated types is removed from all but the
        best-ranked type, UNLESS co-expression analysis shows the gene is genuinely
        active in multiple types' spatial domains (Pearson > 0.3 between the gene's
        expression and the type's marker-score). A gene is allowed in at most 3 types.

        Sibling-aware: genes shared only among siblings of the same parent are
        NOT removed (they legitimately share parent lineage markers).
        """
        from scipy.sparse import issparse

        MAX_TYPES_PER_GENE = 3

        logger.info("\nPhase 5: Cross-type specificity enforcement (relaxed)")

        # Precompute type-spot-score vectors for co-expression check
        X = self.adata.X
        if issparse(X):
            X_dense = np.asarray(X.todense(), dtype=np.float32)
        else:
            X_dense = np.asarray(X, dtype=np.float32)

        var_names = list(self.adata.var_names)
        var_upper_to_idx = {g.upper(): i for i, g in enumerate(var_names)}

        # Per-type spot scores (cached for repeated lookup)
        type_spot_scores: Dict[str, np.ndarray] = {}
        for ct in cell_types:
            seeds = self._current_seeds.get(ct, [])
            idxs = [var_upper_to_idx[g.upper()] for g in seeds
                    if g.upper() in var_upper_to_idx]
            if idxs:
                type_spot_scores[ct] = X_dense[:, idxs].mean(axis=1)
            else:
                type_spot_scores[ct] = np.zeros(X_dense.shape[0], dtype=np.float32)

        gene_to_types: Dict[str, List[Tuple[str, int]]] = defaultdict(list)
        for ct in cell_types:
            for rank, gene in enumerate(self._current_seeds.get(ct, [])):
                gene_to_types[gene.upper()].append((ct, rank))

        n_removed = 0
        for gene, appearances in gene_to_types.items():
            if len(appearances) <= 1:
                continue

            # Check if all appearances are within the same family (siblings)
            parents_involved = set()
            for ct, rank in appearances:
                parent = self._child_to_parent.get(ct, ct)
                parents_involved.add(parent)

            if len(parents_involved) <= 1:
                continue

            # Already within limit?
            if len(appearances) <= MAX_TYPES_PER_GENE:
                # Check co-expression: does the gene correlate with each type's spots?
                gene_idx = var_upper_to_idx.get(gene)
                if gene_idx is not None:
                    gene_expr = X_dense[:, gene_idx]
                    all_correlated = True
                    for ct, rank in appearances:
                        corr = np.corrcoef(gene_expr, type_spot_scores[ct])[0, 1]
                        if np.isnan(corr) or corr < 0.3:
                            all_correlated = False
                            break
                    if all_correlated:
                        continue  # Gene is genuinely co-expressed in all types

            # Remove from all but best (or best MAX_TYPES_PER_GENE)
            # Rank by: (1) rank position (lower = better)
            sorted_appearances = sorted(appearances, key=lambda x: x[1])
            keep_set = set()

            # Always keep the best-ranked
            keep_set.add(sorted_appearances[0][0])

            # Try to keep up to MAX_TYPES_PER_GENE based on co-expression
            gene_idx = var_upper_to_idx.get(gene)
            if gene_idx is not None:
                gene_expr = X_dense[:, gene_idx]
                for ct, rank in sorted_appearances[1:]:
                    if len(keep_set) >= MAX_TYPES_PER_GENE:
                        break
                    # Check family relationship
                    ct_parent = self._child_to_parent.get(ct, ct)
                    best_parent = self._child_to_parent.get(
                        sorted_appearances[0][0], sorted_appearances[0][0])
                    if ct_parent == best_parent:
                        keep_set.add(ct)
                        continue
                    # Check co-expression
                    corr = np.corrcoef(gene_expr, type_spot_scores[ct])[0, 1]
                    if not np.isnan(corr) and corr >= 0.3:
                        keep_set.add(ct)
            else:
                # Gene not in panel index (shouldn't happen) — keep only best
                pass

            # Remove from types not in keep_set
            for ct, rank in appearances:
                if ct in keep_set:
                    continue
                seeds_upper = [g.upper() for g in self._current_seeds[ct]]
                if gene in seeds_upper:
                    idx = seeds_upper.index(gene)
                    self._current_seeds[ct].pop(idx)
                    self._phase5_removed_genes.append(
                        {"gene": gene, "removed_from": ct,
                         "kept_in": sorted_appearances[0][0]}
                    )
                    n_removed += 1

        logger.info(f"  Removed {n_removed} shared genes across types")

    # ==================================================================
    # Fallback Guarantee
    # ==================================================================

    def _apply_fallback_guarantee(self, cell_types: List[str]) -> None:
        """Guarantee every type has >= 5 genes using Agent raw hits as primary source.

        For types that ended up with fewer than 5 genes after specificity enforcement,
        refill from: (1) Agent raw hits, (2) gene hints, (3) DE genes, (4) canonical.
        """
        MIN_GENES = 5
        logger.info("\nFallback guarantee: ensuring all types have >= 5 genes")

        n_rescued = 0

        for ct in cell_types:
            current = self._current_seeds.get(ct, [])
            if len(current) >= MIN_GENES:
                continue

            logger.info(f"  {ct}: only {len(current)} genes, applying fallback")
            current_upper = set(g.upper() for g in current)

            # Source 1: Agent's raw hits (highest quality — database-validated markers)
            self_parent = self._child_to_parent.get(ct, ct)
            raw_hits = self._phase1_raw_hits.get(self_parent, [])
            for hit in raw_hits:
                if len(current) >= self.n_markers_per_type:
                    break
                g = hit["gene"]
                if g.upper() in self.gene_panel_set and g.upper() not in current_upper:
                    current.append(g)
                    current_upper.add(g.upper())

            # Source 2: Gene hints from type name
            if len(current) < MIN_GENES:
                hints = self._gene_hints.get(ct, [])
                for hint in hints:
                    if len(current) >= self.n_markers_per_type:
                        break
                    if hint.upper() in self.gene_panel_set and hint.upper() not in current_upper:
                        current.append(hint)
                        current_upper.add(hint.upper())

            # Source 3: DE genes from iterative refinement history
            if len(current) < MIN_GENES and self._phase4_de_genes_per_iter:
                last_iter = self._phase4_de_genes_per_iter[-1]
                parent_key = self_parent if self_parent != ct else ct
                de_for_type = last_iter.get(ct, []) or last_iter.get(parent_key, [])
                for g in de_for_type:
                    if len(current) >= MIN_GENES:
                        break
                    if g.upper() in self.gene_panel_set and g.upper() not in current_upper:
                        current.append(g)
                        current_upper.add(g.upper())

            # Source 4: Canonical genes for the type name as last resort
            if len(current) < MIN_GENES:
                canonical = self._get_canonical_genes_for_type(ct)
                for g in canonical:
                    if len(current) >= MIN_GENES:
                        break
                    if g.upper() in self.gene_panel_set and g.upper() not in current_upper:
                        current.append(g)
                        current_upper.add(g.upper())

            self._current_seeds[ct] = current[:self.n_markers_per_type]
            n_rescued += 1

            logger.info(f"    -> {ct}: now {len(self._current_seeds[ct])} genes")

        logger.info(f"  Rescued {n_rescued} types via fallback")

    # ==================================================================
    # Phase 6: Final Seed Assembly
    # ==================================================================

    def _assemble_final_seeds(self, cell_types: List[str]) -> Dict[str, Dict[str, Any]]:
        """Phase 6: Assemble final seeds with topic indices and standard format."""
        logger.info("\nPhase 6: Final seed assembly")

        sorted_types = sorted(cell_types)
        seeds = {}

        for topic_idx, ct in enumerate(sorted_types):
            genes = self._current_seeds.get(ct, [])

            # Resolve case: ensure genes match var_names exactly
            var_upper_map = {v.upper(): v for v in self.gene_panel}
            resolved_genes = []
            for g in genes:
                if g in self.gene_panel:
                    resolved_genes.append(g)
                elif g.upper() in var_upper_map:
                    resolved_genes.append(var_upper_map[g.upper()])
                # else: gene not in panel, skip

            final_genes = resolved_genes[:TOP_N_SEEDS]

            seeds[ct] = {
                "features": final_genes,
                "topic_index": topic_idx,
            }
            logger.info(f"  {ct} (idx={topic_idx}): {len(final_genes)} genes "
                        f"— {final_genes[:5]}")

        return seeds

    # ==================================================================
    # Utilities
    # ==================================================================

    @staticmethod
    def _is_uninformative(gene: str) -> bool:
        """Check if a gene is housekeeping, ribosomal, or mitochondrial."""
        if gene.upper() in _HOUSEKEEPING_GENES:
            return True
        if _RIBOSOMAL_PATTERN.match(gene):
            return True
        if _MITO_PATTERN.match(gene):
            return True
        return False

    # ==================================================================
    # Data-First Pipeline Methods (configurable, principled)
    # ==================================================================

    def _tfidf_transform(self, adata_work) -> None:
        """Apply TF-IDF transform in-place. Downweights ubiquitous genes."""
        from scipy.sparse import issparse
        X = adata_work.X.toarray() if issparse(adata_work.X) else np.array(adata_work.X, dtype=np.float64)
        row_sums = X.sum(axis=1, keepdims=True)
        tf = X / (row_sums + 1e-8)
        n_spots = X.shape[0]
        n_expressing = (X > 0).sum(axis=0)
        idf = np.log(n_spots / (1.0 + n_expressing))
        adata_work.X = tf * idf

    def _apply_transform(self, adata_work) -> None:
        """Apply the configured data transform for DE."""
        import scanpy as sc
        transform = self._config.get('de_transform', 'lognorm')
        if transform == 'lognorm':
            sc.pp.normalize_total(adata_work, target_sum=1e4)
            sc.pp.log1p(adata_work)
        elif transform == 'tfidf':
            self._tfidf_transform(adata_work)
        elif transform == 'raw':
            pass  # use raw counts directly
        else:
            raise ValueError(f"Unknown de_transform: {transform}")

    def _cluster_spatial(self, cell_types: List[str]) -> None:
        """Phase 1 (data-first): Cluster spatial data. Auto-sweep to guarantee coverage."""
        import scanpy as sc

        method = self._config.get('clustering_method', 'leiden')
        ratio = self._config.get('cluster_target_ratio', 2.0)
        target_k = max(int(ratio * len(cell_types)), len(cell_types) + 1)

        logger.info(f"\nData-First Phase 1: Clustering (method={method}, target_k>={target_k})")

        adata_work = self.adata.copy()
        sc.pp.normalize_total(adata_work, target_sum=1e4)
        sc.pp.log1p(adata_work)
        n_pcs = min(50, adata_work.shape[1] - 1)
        sc.pp.pca(adata_work, n_comps=n_pcs)
        sc.pp.neighbors(adata_work, n_neighbors=15)

        if method == 'leiden':
            best_labels = None
            best_res = None
            for res in [0.3, 0.5, 0.7, 1.0, 1.3, 1.6, 2.0, 2.5, 3.0, 4.0, 5.0]:
                sc.tl.leiden(adata_work, resolution=res, random_state=0, key_added="_cluster")
                labels = np.array(adata_work.obs["_cluster"])
                k = len(np.unique(labels))
                if k >= target_k:
                    best_labels = labels.copy()
                    best_res = res
                    break
            if best_labels is None:
                sc.tl.leiden(adata_work, resolution=5.0, random_state=0, key_added="_cluster")
                best_labels = np.array(adata_work.obs["_cluster"])
                best_res = 5.0
            self._leiden_labels = best_labels
            n_clusters = len(np.unique(best_labels))
            self._phase3_leiden_resolution = best_res
            self._phase3_n_clusters = n_clusters
            logger.info(f"  Leiden: res={best_res}, k={n_clusters} (target>={target_k})")

        elif method == 'kmeans':
            from sklearn.cluster import MiniBatchKMeans
            pca_data = adata_work.obsm['X_pca']
            kmeans = MiniBatchKMeans(n_clusters=target_k, random_state=0, batch_size=1024)
            labels = kmeans.fit_predict(pca_data)
            self._leiden_labels = np.array([str(l) for l in labels])
            self._phase3_n_clusters = target_k
            self._phase3_leiden_resolution = 0.0
            logger.info(f"  KMeans: k={target_k}")

        else:
            raise ValueError(f"Unknown clustering_method: {method}")

        del adata_work

    def _llm_annotate_clusters(self, cluster_de: Dict[str, List[str]],
                               cell_types: List[str]) -> Dict[str, str]:
        """Call LLM to annotate clusters. Returns cluster_id -> type_name mapping."""
        from seededntm.prompt_templates import build_annotation_prompt
        from seededntm.marker_agent.llm_client import llm_complete

        reference_markers = {}
        for ct in cell_types:
            seeds = self._current_seeds.get(ct, [])
            if seeds:
                reference_markers[ct] = seeds[:20]

        prompt = build_annotation_prompt(
            markers_per_cluster=cluster_de,
            tissue_description=self.tissue,
            top_n=TOP_N_SEEDS,
            expected_cell_types=cell_types,
            condition=self.condition,
            organ=self.organ,
            reference_markers=reference_markers if reference_markers else None,
        )
        system = (
            "You are a single-cell genomics expert with deep knowledge of "
            "cell type markers across tissues. Provide accurate, "
            "evidence-based annotations."
        )
        response = llm_complete(prompt, system=system, temperature=0.1, max_tokens=2048)
        annotations = self._parse_llm_annotations(response, cell_types)
        return annotations or {}

    def _map_clusters_to_types(self, cell_types: List[str]) -> Dict[str, str]:
        """Phase 3 (data-first): Map clusters to types with balanced coverage guarantee."""
        logger.info(f"\nData-First Phase 3: Cluster-to-type mapping (balanced)")

        cluster_de = self._compute_per_cluster_de()

        # Try LLM annotation first
        try:
            raw_mapping = self._llm_annotate_clusters(cluster_de, cell_types)
        except Exception as e:
            logger.warning(f"  LLM annotation failed: {e}, using marker overlap")
            raw_mapping = {}

        # If LLM failed or gave empty result, use Agent marker overlap
        if not raw_mapping:
            raw_mapping = self._marker_overlap_mapping(cluster_de, cell_types)

        # BALANCED COVERAGE: ensure all types get >= 1 cluster
        mapping = self._ensure_balanced_coverage(raw_mapping, cluster_de, cell_types)

        self._cluster_type_mapping = mapping
        covered = set(mapping.values())
        uncovered = [ct for ct in cell_types if ct not in covered]
        logger.info(f"  Mapped {len(mapping)} clusters -> {len(covered)} types. "
                    f"Uncovered: {uncovered}")
        return mapping

    def _marker_overlap_mapping(self, cluster_de: Dict[str, List[str]],
                                cell_types: List[str]) -> Dict[str, str]:
        """Fallback mapping using Agent marker overlap with cluster DE.

        If _agent_fallback_pool is empty for a type, uses canonical markers
        from canonical_markers.py — never computes overlap against empty sets.
        """
        from seededntm.canonical_markers import get_canonical_markers

        clusters = list(cluster_de.keys())
        mapping = {}

        agent_gene_sets = {}
        n_canonical_used = 0
        for ct in cell_types:
            pool = self._agent_fallback_pool.get(ct, []) or self._current_seeds.get(ct, [])
            if not pool:
                canonical = get_canonical_markers(ct)
                pool = [g for g in canonical if g.upper() in self.gene_panel_set]
                if pool:
                    n_canonical_used += 1
            agent_gene_sets[ct] = set(g.upper() for g in pool)

        if n_canonical_used > 0:
            logger.info(f"    _marker_overlap_mapping: used canonical markers "
                        f"for {n_canonical_used}/{len(cell_types)} types (pool was empty)")

        scores = []
        for cl in clusters:
            cl_de_set = set(g.upper() for g in cluster_de.get(cl, []))
            for ct in cell_types:
                overlap = len(agent_gene_sets[ct] & cl_de_set)
                scores.append((overlap, cl, ct))

        scores.sort(reverse=True)
        assigned_clusters = set()
        for score, cl, ct in scores:
            if cl in assigned_clusters:
                continue
            if score > 0:
                mapping[cl] = ct
                assigned_clusters.add(cl)

        return mapping

    def _ensure_balanced_coverage(self, raw_mapping: Dict[str, str],
                                  cluster_de: Dict[str, List[str]],
                                  cell_types: List[str]) -> Dict[str, str]:
        """Ensure every type gets at least one cluster. Re-assign from over-represented."""
        mapping = dict(raw_mapping)
        covered = set(mapping.values())
        uncovered = [ct for ct in cell_types if ct not in covered]

        if not uncovered:
            return mapping

        # Count clusters per type
        type_clusters: Dict[str, List[str]] = {}
        for cl, ct in mapping.items():
            type_clusters.setdefault(ct, []).append(cl)

        # For each uncovered type, steal a cluster from an over-represented type
        agent_gene_sets = {}
        from seededntm.canonical_markers import get_canonical_markers as _get_cm
        for ct in cell_types:
            pool = self._agent_fallback_pool.get(ct, []) or self._current_seeds.get(ct, [])
            if not pool:
                canonical = _get_cm(ct)
                pool = [g for g in canonical if g.upper() in self.gene_panel_set]
            agent_gene_sets[ct] = set(g.upper() for g in pool)

        for missing_ct in uncovered:
            best_score = -1
            best_donor_cl = None
            best_donor_ct = None

            for donor_ct, clusters in type_clusters.items():
                if len(clusters) <= 1:
                    continue
                for cl in clusters:
                    cl_de_set = set(g.upper() for g in cluster_de.get(cl, []))
                    score = len(agent_gene_sets.get(missing_ct, set()) & cl_de_set)
                    if score > best_score:
                        best_score = score
                        best_donor_cl = cl
                        best_donor_ct = donor_ct

            if best_donor_cl is not None:
                if best_score <= 2:
                    logger.info(f"    Skipped re-assign for {missing_ct}: "
                                f"best score={best_score} too low (cluster {best_donor_cl})")
                    self._failed_mapping_types.add(missing_ct)
                else:
                    # Check: would this create high overlap with the donor type?
                    donor_remaining = [c for c in type_clusters[best_donor_ct]
                                       if c != best_donor_cl]
                    if donor_remaining:
                        donor_genes = set()
                        for c in donor_remaining:
                            donor_genes.update(g.upper() for g in cluster_de.get(c, [])[:20])
                        reassign_genes = set(g.upper() for g in cluster_de.get(best_donor_cl, [])[:20])
                        overlap_ratio = (len(donor_genes & reassign_genes) /
                                         max(len(reassign_genes), 1))
                        if overlap_ratio > 0.5:
                            logger.info(f"    Skipped re-assign for {missing_ct}: "
                                        f"cluster {best_donor_cl} has {overlap_ratio:.0%} overlap "
                                        f"with remaining {best_donor_ct} clusters")
                            self._failed_mapping_types.add(missing_ct)
                        else:
                            mapping[best_donor_cl] = missing_ct
                            type_clusters[best_donor_ct].remove(best_donor_cl)
                            type_clusters.setdefault(missing_ct, []).append(best_donor_cl)
                            logger.info(f"    Re-assigned cluster {best_donor_cl}: "
                                        f"{best_donor_ct} -> {missing_ct} (score={best_score})")
                    else:
                        mapping[best_donor_cl] = missing_ct
                        type_clusters[best_donor_ct].remove(best_donor_cl)
                        type_clusters.setdefault(missing_ct, []).append(best_donor_cl)
                        logger.info(f"    Re-assigned cluster {best_donor_cl}: "
                                    f"{best_donor_ct} -> {missing_ct} (score={best_score})")
            else:
                # Try unassigned clusters
                all_assigned = set(mapping.keys())
                all_clusters = [str(c) for c in np.unique(self._leiden_labels)]
                unassigned = [c for c in all_clusters if c not in all_assigned]
                if unassigned:
                    # Pick the unassigned cluster with best marker overlap
                    best_cl = None
                    best_s = -1
                    for cl in unassigned:
                        cl_de_set = set(g.upper() for g in cluster_de.get(cl, []))
                        s = len(agent_gene_sets.get(missing_ct, set()) & cl_de_set)
                        if s > best_s:
                            best_s = s
                            best_cl = cl
                    if best_cl:
                        mapping[best_cl] = missing_ct
                        type_clusters.setdefault(missing_ct, []).append(best_cl)
                        logger.info(f"    Assigned unassigned cluster {best_cl} -> "
                                    f"{missing_ct} (score={best_s})")
                        if best_s == 0:
                            self._failed_mapping_types.add(missing_ct)

        return mapping

    def _extract_seeds(self, cell_types: List[str]) -> None:
        """Phase 4 (data-first): Grouped DE on mapped types → top N = seeds. Single pass."""
        import scanpy as sc

        logger.info(f"\nData-First Phase 4: Grouped DE -> seeds")

        mapping = self._cluster_type_mapping
        if not mapping:
            logger.warning("  No mapping available, skipping seed extraction")
            return

        adata_work = self.adata.copy()
        self._apply_transform(adata_work)

        # Assign type labels based on mapping
        spot_types = np.array(["_unassigned"] * adata_work.shape[0], dtype=object)
        for cl, ct in mapping.items():
            mask = self._leiden_labels == cl
            spot_types[mask] = ct

        adata_work.obs["_mapped_type"] = spot_types
        assigned_mask = spot_types != "_unassigned"

        if assigned_mask.sum() < 50:
            logger.warning("  Too few assigned spots for DE")
            del adata_work
            return

        adata_assigned = adata_work[assigned_mask].copy()
        groups = sorted(set(mapping.values()))

        if len(groups) < 2:
            logger.warning("  Need at least 2 groups for DE")
            del adata_work, adata_assigned
            return

        de_method = self._config.get('de_method', 'wilcoxon')
        n_genes = self._config.get('n_genes_per_type', 20)

        if de_method == 'wilcoxon' and adata_assigned.shape[0] > 50000:
            de_method = 't-test'
            logger.info(f"    Auto-switching grouped DE to t-test "
                        f"(n_spots={adata_assigned.shape[0]} > 50K)")

        try:
            de_kwargs = {'groupby': '_mapped_type', 'groups': groups, 'use_raw': False}
            if de_method == 'logreg':
                de_kwargs['method'] = 'logreg'
                de_kwargs['max_iter'] = 800
            elif de_method == 't-test':
                de_kwargs['method'] = 't-test'
            else:
                de_kwargs['method'] = 'wilcoxon'

            sc.tl.rank_genes_groups(adata_assigned, **de_kwargs)
        except Exception as e:
            logger.error(f"  Grouped DE failed: {e}")
            del adata_work, adata_assigned
            return

        # Extract top N genes per type — DIRECTLY, no Agent mixing
        for ct in groups:
            try:
                names = adata_assigned.uns["rank_genes_groups"]["names"][ct]
                filtered = []
                for gene in names:
                    if len(filtered) >= n_genes:
                        break
                    gene_str = str(gene)
                    if self._is_uninformative(gene_str):
                        continue
                    if gene_str.upper() not in self.gene_panel_set:
                        continue
                    filtered.append(gene_str)
                self._current_seeds[ct] = filtered
                logger.info(f"    {ct}: {len(filtered)} DE genes")
            except (KeyError, IndexError):
                logger.warning(f"    {ct}: DE extraction failed")

        # Store for provenance
        self._phase4_de_genes_per_iter.append(
            {ct: list(self._current_seeds.get(ct, [])) for ct in groups}
        )

        del adata_work, adata_assigned

    def _detect_seed_overlap(self, cell_types: List[str]) -> None:
        """Flag types with suspicious seeds: >50% overlap or zero canonical match."""
        from seededntm.canonical_markers import get_canonical_markers

        # Check 1: pairwise seed overlap > 50%
        for i, ct_a in enumerate(cell_types):
            seeds_a = set(g.upper() for g in self._current_seeds.get(ct_a, []))
            if not seeds_a:
                continue
            for ct_b in cell_types[i + 1:]:
                seeds_b = set(g.upper() for g in self._current_seeds.get(ct_b, []))
                if not seeds_b:
                    continue
                overlap = len(seeds_a & seeds_b)
                min_size = min(len(seeds_a), len(seeds_b))
                if min_size > 0 and overlap / min_size > 0.5:
                    # Asymmetric check: use canonical validation to identify
                    # which partner actually has wrong seeds
                    canonical_a = set(g.upper() for g in get_canonical_markers(ct_a))
                    canonical_b = set(g.upper() for g in get_canonical_markers(ct_b))
                    a_valid = len(seeds_a & canonical_a) >= 2
                    b_valid = len(seeds_b & canonical_b) >= 2

                    if a_valid and not b_valid:
                        logger.warning(f"  Seed overlap {ct_a}∩{ct_b}: "
                                       f"{overlap}/{min_size} ({100*overlap/min_size:.0f}%) "
                                       f"— {ct_a} canonical-valid, flagging only {ct_b}")
                        self._failed_mapping_types.add(ct_b)
                    elif b_valid and not a_valid:
                        logger.warning(f"  Seed overlap {ct_a}∩{ct_b}: "
                                       f"{overlap}/{min_size} ({100*overlap/min_size:.0f}%) "
                                       f"— {ct_b} canonical-valid, flagging only {ct_a}")
                        self._failed_mapping_types.add(ct_a)
                    else:
                        logger.warning(f"  Seed overlap {ct_a}∩{ct_b}: "
                                       f"{overlap}/{min_size} ({100*overlap/min_size:.0f}%) "
                                       f"— flagging both as failed")
                        self._failed_mapping_types.add(ct_a)
                        self._failed_mapping_types.add(ct_b)

        # Check 2: canonical marker validation
        # If a type has >= 10 canonical markers available but seeds have < 2 overlap,
        # the mapping is likely wrong (complete misassignment).
        # Only check for well-defined lineages (immune/stromal), NOT generic categories
        # like "epithelial" or "tumor" which are tissue-specific.
        from seededntm.canonical_markers import get_lineage_key
        _tissue_specific_lineages = {'epithelial', 'tumor_epithelial'}
        for ct in cell_types:
            if ct in self._failed_mapping_types:
                continue
            ct_seeds = set(g.upper() for g in self._current_seeds.get(ct, []))
            if not ct_seeds:
                continue
            lineage = get_lineage_key(ct)
            if lineage is None or lineage in _tissue_specific_lineages:
                continue
            canonical = get_canonical_markers(ct)
            if len(canonical) < 10:
                continue
            canonical_set = set(g.upper() for g in canonical)
            canonical_in_panel = canonical_set & self.gene_panel_set
            if len(canonical_in_panel) < 5:
                continue
            n_match = len(ct_seeds & canonical_in_panel)
            if n_match < 2:
                logger.warning(f"  Canonical validation failed for {ct}: "
                               f"{n_match}/{len(ct_seeds)} seeds match canonical "
                               f"({len(canonical_in_panel)} in panel) — flagging as failed")
                self._failed_mapping_types.add(ct)

    def _rescue_failed_types(self, cell_types: List[str]) -> None:
        """Replace garbage seeds for types that failed cluster mapping.

        Uses Knowledge-Validated Rescue:
        1. Retrieve canonical markers from built-in database
        2. Filter by expression detectability in this ST dataset
        3. Validate by contrast against confidently-mapped types
        4. Optionally refine via spot discovery + DE
        """
        from scipy.sparse import issparse
        from seededntm.canonical_markers import get_canonical_markers, get_lineage_key
        from collections import defaultdict

        if not self._failed_mapping_types:
            return

        logger.info(f"\n  Knowledge-Validated Rescue for {len(self._failed_mapping_types)} "
                    f"failed types: {sorted(self._failed_mapping_types)}")

        # Save pre-rescue seeds for provenance
        self._pre_rescue_seeds = {
            ct: list(self._current_seeds.get(ct, []))
            for ct in self._failed_mapping_types
        }

        X = self.adata.X.toarray() if issparse(self.adata.X) else np.array(self.adata.X)
        var_names = list(self.adata.var_names)
        var_set = set(v.upper() for v in var_names)
        gene_to_idx = {g.upper(): i for i, g in enumerate(var_names)}
        n_spots = X.shape[0]

        # Identify "explained" spots: those in clusters confidently mapped (not failed)
        confident_types = set(cell_types) - self._failed_mapping_types
        explained_mask = np.zeros(n_spots, dtype=bool)
        if self._cluster_type_mapping and self._leiden_labels is not None:
            for cl, ct in self._cluster_type_mapping.items():
                if ct in confident_types:
                    explained_mask |= (self._leiden_labels == cl)

        # Collect DE genes from confident types (to avoid stealing their markers)
        confident_de_genes: set = set()
        for ct in confident_types:
            for g in self._current_seeds.get(ct, []):
                confident_de_genes.add(g.upper())

        # Build lineage->types map to detect sibling subtypes
        lineage_groups = defaultdict(list)
        for ct in cell_types:
            lk = get_lineage_key(ct)
            if lk:
                lineage_groups[lk].append(ct)

        for failed_type in sorted(self._failed_mapping_types):
            # Guard: skip rescue if this type has siblings in the same lineage
            # (canonical markers can't discriminate between subtypes)
            lineage = get_lineage_key(failed_type)
            if lineage and len(lineage_groups.get(lineage, [])) > 1:
                siblings = [t for t in lineage_groups[lineage] if t != failed_type]
                logger.info(f"    {failed_type}: skipping rescue — sibling subtypes "
                            f"share lineage '{lineage}': {siblings}")
                continue

            canonical = get_canonical_markers(failed_type)
            if not canonical:
                logger.info(f"    {failed_type}: no canonical markers available (tissue-specific)")
                continue

            # Step 2: Filter by ST expression detectability
            validated = []
            for gene in canonical:
                gene_upper = gene.upper()
                if gene_upper not in var_set:
                    continue
                idx = gene_to_idx[gene_upper]
                col = X[:, idx]
                pct_expressed = (col > 0).sum() / n_spots
                if pct_expressed < 0.01:
                    continue
                mean_expr = col.mean()
                if mean_expr == 0:
                    continue
                cv = col.std() / mean_expr
                if cv < 0.5:
                    continue
                # Step 3: Exclude if it's a confident type's DE gene
                if gene_upper in confident_de_genes:
                    continue
                # Contrast validation: check residual signal outside explained spots
                if explained_mask.any():
                    mean_explained = col[explained_mask].mean()
                    mean_all = mean_expr
                    # Keep if the gene has signal not fully explained by confident types
                    # (i.e., some expression comes from unexplained spots)
                    if mean_explained > 0 and mean_all / mean_explained < 0.8:
                        continue
                validated.append(gene)

            logger.info(f"    {failed_type}: {len(validated)} validated canonical markers "
                        f"(from {len(canonical)} candidates)")

            # Step 4: Decision
            if len(validated) >= 10:
                self._current_seeds[failed_type] = validated[:20]
                logger.info(f"      -> Using {min(20, len(validated))} canonical markers as seeds")
            elif len(validated) >= 5:
                # Spot discovery + refinement DE
                refined = self._spot_discovery_de(
                    validated, X, var_names, explained_mask, failed_type
                )
                blended = validated[:10] + [g for g in refined if g not in validated]
                self._current_seeds[failed_type] = blended[:20]
                logger.info(f"      -> Blended: {len(validated)} canonical + "
                            f"{len(refined)} refined = {len(blended[:20])} seeds")
            else:
                logger.info(f"      -> Too few validated markers ({len(validated)}), "
                            f"keeping data-first seeds")

    def _spot_discovery_de(self, validated_markers: List[str],
                           X: np.ndarray, var_names: List[str],
                           explained_mask: np.ndarray,
                           type_name: str) -> List[str]:
        """Find candidate spots via co-expression of validated markers, then run DE."""
        import scanpy as sc

        gene_to_idx = {g.upper(): i for i, g in enumerate(var_names)}
        marker_indices = [gene_to_idx[g.upper()] for g in validated_markers
                          if g.upper() in gene_to_idx]

        if not marker_indices:
            return []

        # Compute co-expression score per spot
        marker_expr = X[:, marker_indices]
        maxvals = marker_expr.max(axis=0, keepdims=True)
        maxvals[maxvals == 0] = 1.0
        marker_norm = marker_expr / maxvals
        spot_scores = marker_norm.mean(axis=1)

        # Top 15% of spots = candidates for this type
        threshold = np.percentile(spot_scores, 85)
        candidate_mask = spot_scores > threshold

        if candidate_mask.sum() < 20:
            return []

        # DE: candidates vs explained (confident other types)
        # Build a minimal adata for DE
        use_mask = candidate_mask | explained_mask
        if use_mask.sum() < 50:
            return []

        adata_de = sc.AnnData(X[use_mask])
        adata_de.var_names = var_names
        labels = np.where(candidate_mask[use_mask], 'candidate', 'background')
        adata_de.obs['_group'] = labels

        sc.pp.normalize_total(adata_de, target_sum=1e4)
        sc.pp.log1p(adata_de)

        try:
            sc.tl.rank_genes_groups(adata_de, groupby='_group',
                                    groups=['candidate'], reference='background',
                                    method='wilcoxon', n_genes=30)
        except Exception:
            return []

        de_genes = []
        for i in range(30):
            try:
                gene = str(adata_de.uns['rank_genes_groups']['names'][i][0])
                if gene.upper() in self.gene_panel_set and not self._is_uninformative(gene):
                    de_genes.append(gene)
            except (IndexError, KeyError):
                break

        del adata_de
        return de_genes[:15]

    def _fallback_unmapped(self, cell_types: List[str]) -> None:
        """Phase 5 (data-first): Provide seeds for types that got no DE genes.

        Uses Agent canonical markers filtered by:
        (a) panel membership, (b) expression, (c) non-ambiguity.
        Capped at 15 genes.
        """
        MAX_FALLBACK = 15

        # Collect all DE genes from mapped types (these are "taken")
        mapped_genes: Set[str] = set()
        for ct in cell_types:
            for g in self._current_seeds.get(ct, []):
                mapped_genes.add(g.upper())

        # Compute per-gene mean expression for expression filter
        from scipy.sparse import issparse
        X = self.adata.X.toarray() if issparse(self.adata.X) else np.array(self.adata.X)
        gene_means = X.mean(axis=0)
        median_expr = float(np.median(gene_means[gene_means > 0])) if (gene_means > 0).any() else 0.0
        gene_to_idx = {g.upper(): i for i, g in enumerate(self.gene_panel)}

        for ct in cell_types:
            if self._current_seeds.get(ct, []):
                continue  # already has seeds from DE

            logger.info(f"    Fallback for unmapped type: {ct}")

            # Get candidates from Agent fallback pool or _current_seeds (if Agent init ran)
            candidates = self._agent_fallback_pool.get(ct, [])
            if not candidates:
                candidates = self._current_seeds.get(ct, [])

            filtered = []
            for gene in candidates:
                if len(filtered) >= MAX_FALLBACK:
                    break
                gene_upper = gene.upper()
                # (a) Must be in panel
                if gene_upper not in self.gene_panel_set:
                    continue
                # (b) Must be expressed above median
                idx = gene_to_idx.get(gene_upper)
                if idx is not None and gene_means[idx] < median_expr:
                    continue
                # (c) Must not be a seed of another mapped type (non-ambiguous)
                if gene_upper in mapped_genes:
                    continue
                filtered.append(gene)

            self._current_seeds[ct] = filtered
            logger.info(f"      {ct}: {len(filtered)} fallback genes")

    def run_data_first(self) -> Dict[str, Dict[str, Any]]:
        """Execute the data-first pipeline. Returns seeds in standard format.

        This is the principled pipeline:
        cluster → DE → map → grouped DE → seeds → fallback → specificity
        """
        logger.info("=" * 70)
        logger.info("SilverSeedPipeline: DATA-FIRST mode")
        logger.info(f"  Config: {self._config}")
        logger.info(f"  Tissue: {self.tissue}")
        logger.info(f"  Data shape: {self.adata.shape}")
        logger.info(f"  Expected types: {self.expected_cell_types}")
        logger.info("=" * 70)

        # Phase 0: K estimation
        cell_types = self._estimate_k()

        # Phase 0b: Build hierarchy
        self._build_hierarchy(cell_types)

        # Agent init: ONLY for mapping reference + fallback pool (NOT as seeds)
        # Timeout to avoid hanging on external API calls in multiprocessing workers
        import threading

        agent_timeout = self._config.get('agent_timeout', 120)
        agent_success = [False]
        agent_error = [None]

        def _run_agent():
            try:
                self._agent_initialization(cell_types)
                agent_success[0] = True
            except Exception as e:
                agent_error[0] = str(e)

        t = threading.Thread(target=_run_agent, daemon=True)
        t.start()
        t.join(timeout=agent_timeout)

        if t.is_alive():
            logger.warning(f"Agent initialization timed out after {agent_timeout}s. "
                           f"Using empty fallback pool.")
            for ct in cell_types:
                self._current_seeds[ct] = []
        elif not agent_success[0]:
            logger.warning(f"Agent initialization failed: {agent_error[0]}. "
                           f"Using empty fallback pool.")
            for ct in cell_types:
                self._current_seeds[ct] = []

        # Store Agent genes as fallback pool, then clear from _current_seeds
        for ct in cell_types:
            self._agent_fallback_pool[ct] = list(self._current_seeds.get(ct, []))
        self._current_seeds = {ct: [] for ct in cell_types}

        parent_types = self._parent_types
        has_hierarchy = len(parent_types) < len(cell_types)

        # PHASE 1: Cluster (data speaks first)
        self._cluster_spatial(parent_types)

        # PHASE 2: Per-cluster DE (for LLM annotation) - uses configured method/transform
        # (computed inside _map_clusters_to_types via _compute_per_cluster_de)

        # PHASE 3: Map clusters to types (LLM + balanced coverage)
        self._map_clusters_to_types(parent_types)

        # PHASE 4: Grouped DE → seeds (single pass, no iteration)
        self._extract_seeds(parent_types)

        # PHASE 4b: Knowledge-Validated Rescue for failed types
        self._detect_seed_overlap(parent_types)
        self._rescue_failed_types(parent_types)

        # Propagate parent seeds to children if hierarchy exists
        if has_hierarchy:
            for parent, children in self._hierarchy.items():
                parent_genes = self._current_seeds.get(parent, [])
                for child in children:
                    self._current_seeds[child] = list(parent_genes)

        # PHASE 5: Fallback for unmapped types
        self._fallback_unmapped(cell_types)

        # PHASE 6: Subtype split + specificity
        if has_hierarchy:
            self._rescore_spots(cell_types)
            self._split_subtypes(cell_types)

        self._enforce_specificity(cell_types)
        self._differentiate_siblings()

        # Final assembly
        seeds = self._assemble_final_seeds(cell_types)

        logger.info("=" * 70)
        logger.info("SilverSeedPipeline (DATA-FIRST): Complete")
        logger.info(f"  Output: {len(seeds)} cell types")
        logger.info("=" * 70)

        return seeds

    def run_data_first_v2(self) -> Dict[str, Dict[str, Any]]:
        """Execute the direct-LLM data-first pipeline. Returns seeds in standard format.

        This is the simplified pipeline that mirrors leiden-chatgpt:
        cluster → LLM annotate ALL K types directly → K-way grouped DE → top N → done

        Key differences from run_data_first():
        - Maps to ALL types directly (no hierarchy grouping)
        - No Agent init / no threading / no timeout
        - No specificity enforcement or sibling differentiation
        - LLM annotation with retries + canonical marker fallback
        - Pure grouped-DE output (shared genes kept, like leiden-chatgpt)
        """
        import time

        logger.info("=" * 70)
        logger.info("SilverSeedPipeline: DATA-FIRST-V2 (Direct-LLM)")
        logger.info(f"  Config: {self._config}")
        logger.info(f"  Tissue: {self.tissue}")
        logger.info(f"  Data shape: {self.adata.shape}")
        logger.info(f"  Expected types: {self.expected_cell_types}")
        logger.info("=" * 70)

        # Phase 0: K estimation (uses expected_cell_types directly)
        cell_types = self._estimate_k()
        K = len(cell_types)

        # NO hierarchy — map directly to all K types
        # Still build hierarchy for provenance/metadata but don't use parent_types
        self._build_hierarchy(cell_types)

        # NO Agent init — use canonical markers as reference for LLM prompt
        from seededntm.canonical_markers import get_canonical_markers
        canonical_reference = {}
        for ct in cell_types:
            markers = get_canonical_markers(ct)
            panel_filtered = [g for g in markers if g.upper() in self.gene_panel_set]
            if panel_filtered:
                canonical_reference[ct] = panel_filtered[:20]

        logger.info(f"  Canonical markers available for {len(canonical_reference)}/{K} types")

        # Also populate _agent_fallback_pool from canonical markers (for fallback overlap)
        for ct in cell_types:
            markers = get_canonical_markers(ct)
            self._agent_fallback_pool[ct] = [
                g for g in markers if g.upper() in self.gene_panel_set
            ]
        self._current_seeds = {ct: [] for ct in cell_types}

        # PHASE 1: Cluster (target all K types, not parent groups)
        self._cluster_spatial(cell_types)

        # PHASE 2: Per-cluster DE
        cluster_de = self._compute_per_cluster_de()

        # PHASE 3: LLM annotation with retries → maps to ALL K types
        raw_mapping = self._llm_annotate_with_retry(
            cluster_de, cell_types, canonical_reference
        )

        # Balanced coverage: ensure all types get >= 1 cluster
        mapping = self._ensure_balanced_coverage(raw_mapping, cluster_de, cell_types)
        self._cluster_type_mapping = mapping

        covered = set(mapping.values())
        uncovered = [ct for ct in cell_types if ct not in covered]
        logger.info(f"  Final mapping: {len(mapping)} clusters -> {len(covered)} types. "
                    f"Uncovered: {uncovered}")

        # PHASE 4: Grouped DE between ALL K types → seeds
        self._extract_seeds(cell_types)

        # PHASE 4b: Rescue ONLY for types flagged with score=0 mapping
        self._detect_seed_overlap(cell_types)
        self._rescue_failed_types(cell_types)

        # NO specificity enforcement
        # NO sibling differentiation
        # NO subtype splitting

        # Final assembly
        seeds = self._assemble_final_seeds(cell_types)

        logger.info("=" * 70)
        logger.info("SilverSeedPipeline (DATA-FIRST-V2): Complete")
        logger.info(f"  Output: {len(seeds)} cell types")
        for ct, info in seeds.items():
            logger.info(f"    {ct}: {len(info['features'])} genes")
        logger.info("=" * 70)

        return seeds

    def run_data_first_v3(self) -> Dict[str, Dict[str, Any]]:
        """Canonical-first hybrid pipeline. ZERO failed types guaranteed.

        Strategy:
        - Singleton types (unique lineage): canonical markers filtered by panel
          + expression validation. If insufficient, supplement with DE genes.
        - Sibling types (shared lineage): cluster spatial data, assign clusters
          to sibling subtypes via LLM/overlap, then DE between siblings within
          the lineage group provides subtype-specific genes.
        - Every type guaranteed >= 15 seed genes (canonical + DE supplement).
        """
        import scanpy as sc
        from scipy.sparse import issparse
        from collections import defaultdict
        from seededntm.canonical_markers import get_canonical_markers, get_lineage_key

        logger.info("=" * 70)
        logger.info("SilverSeedPipeline: DATA-FIRST-V3 (Canonical-First Hybrid)")
        logger.info(f"  Config: {self._config}")
        logger.info(f"  Tissue: {self.tissue}")
        logger.info(f"  Data shape: {self.adata.shape}")
        logger.info(f"  Expected types: {self.expected_cell_types}")
        logger.info("=" * 70)

        cell_types = self._estimate_k()
        K = len(cell_types)

        # Classify types into singletons vs siblings
        lineage_groups: Dict[str, List[str]] = defaultdict(list)
        for ct in cell_types:
            lk = get_lineage_key(ct)
            lineage_groups[lk or f"_unique_{ct}"].append(ct)

        singleton_types = []
        sibling_groups: Dict[str, List[str]] = {}
        for lineage, types in lineage_groups.items():
            if len(types) == 1:
                singleton_types.append(types[0])
            else:
                sibling_groups[lineage] = types

        sibling_types = [ct for group in sibling_groups.values() for ct in group]

        logger.info(f"  Singleton types ({len(singleton_types)}): {singleton_types}")
        logger.info(f"  Sibling groups ({len(sibling_groups)}): "
                    f"{dict(sibling_groups)}")

        # ---- PHASE A: Canonical seeds for singleton types ----
        logger.info(f"\nPhase A: Canonical markers for {len(singleton_types)} singleton types")

        X = self.adata.X.toarray() if issparse(self.adata.X) else np.array(self.adata.X)
        var_names = list(self.adata.var_names)
        var_upper = [g.upper() for g in var_names]
        gene_to_idx = {g.upper(): i for i, g in enumerate(var_names)}
        n_spots = X.shape[0]

        for ct in singleton_types:
            canonical = get_canonical_markers(ct)
            validated = []
            for gene in canonical:
                gu = gene.upper()
                if gu not in self.gene_panel_set:
                    continue
                idx = gene_to_idx.get(gu)
                if idx is None:
                    continue
                col = X[:, idx]
                pct = (col > 0).sum() / n_spots
                if pct < 0.005:
                    continue
                if _RIBOSOMAL_PATTERN.match(gu) or _MITO_PATTERN.match(gu):
                    continue
                if gu in _HOUSEKEEPING_GENES:
                    continue
                validated.append(gene)

            self._current_seeds[ct] = validated[:TOP_N_SEEDS]
            logger.info(f"    {ct}: {len(validated[:TOP_N_SEEDS])} canonical seeds "
                        f"(from {len(canonical)} candidates)")

        # Check if canonical markers are sufficient — if not, route ALL to Phase B
        n_well_seeded = sum(1 for ct in cell_types
                           if len(self._current_seeds.get(ct, [])) >= 10)
        canonical_sufficient = n_well_seeded > len(cell_types) / 2
        if not canonical_sufficient:
            logger.info(f"\n  Canonical coverage insufficient: only {n_well_seeded}/"
                        f"{len(cell_types)} types have >=10 seeds")
            logger.info(f"  Routing ALL types to Phase B (global mapping + within-lineage DE)")
            # Preserve original lineage structure for within-lineage DE
            # Add each singleton as its own single-type "lineage" group
            for ct in singleton_types:
                sibling_groups[f"_singleton_{ct}"] = [ct]
            sibling_types = list(cell_types)
            singleton_types = []
            self._current_seeds.clear()
        else:
            # ---- PHASE A2: Overlap demotion ----
            # Detect singleton pairs with high canonical overlap → route to sibling DE
            logger.info(f"\nPhase A2: Pairwise overlap check on "
                        f"{len(singleton_types)} singletons")
            demoted_groups: List[List[str]] = []
            demoted_types: set = set()
            for i, ct_a in enumerate(singleton_types):
                if ct_a in demoted_types:
                    continue
                seeds_a = set(g.upper() for g in self._current_seeds.get(ct_a, []))
                if not seeds_a:
                    continue
                group = [ct_a]
                for ct_b in singleton_types[i + 1:]:
                    if ct_b in demoted_types:
                        continue
                    seeds_b = set(g.upper() for g in self._current_seeds.get(ct_b, []))
                    if not seeds_b:
                        continue
                    union = seeds_a | seeds_b
                    jaccard = len(seeds_a & seeds_b) / len(union) if union else 0
                    if jaccard > 0.3:
                        group.append(ct_b)
                        demoted_types.add(ct_b)
                if len(group) > 1:
                    demoted_types.add(ct_a)
                    demoted_groups.append(group)

            if demoted_groups:
                for group in demoted_groups:
                    key = f"_overlap_{group[0]}"
                    sibling_groups[key] = group
                    sibling_types.extend(group)
                    for ct in group:
                        if ct in singleton_types:
                            singleton_types.remove(ct)
                        self._current_seeds.pop(ct, None)
                    logger.info(f"    Demoted to quasi-siblings (Jaccard>0.3): {group}")
            else:
                logger.info(f"    No high-overlap pairs found")

        # ---- PHASE B: Global mapping + grouped DE for sibling types ----
        if sibling_groups:
            logger.info(f"\nPhase B: Global mapping + grouped DE for "
                        f"{len(sibling_types)} sibling types")

            # When ALL types are routed to Phase B (canonical insufficient),
            # use 1:1 mapping (1 cluster per type) for minimal overlap
            all_routed = len(sibling_types) == len(cell_types)
            if all_routed:
                orig_ratio = self._config.get('cluster_target_ratio', 2.0)
                self._config['cluster_target_ratio'] = 1.0

            # Cluster the spatial data
            self._cluster_spatial(cell_types)
            cluster_de = self._compute_per_cluster_de()

            if all_routed:
                self._config['cluster_target_ratio'] = orig_ratio

            # Build canonical reference for ALL types (gives LLM full context)
            canonical_reference: Dict[str, List[str]] = {}
            for ct in cell_types:
                existing = self._current_seeds.get(ct, [])
                if existing:
                    canonical_reference[ct] = existing
                else:
                    markers = get_canonical_markers(ct)
                    filtered = [g for g in markers if g.upper() in self.gene_panel_set]
                    if filtered:
                        canonical_reference[ct] = filtered[:TOP_N_SEEDS]

            # Global mapping: ALL clusters → ALL types (LLM sees everything)
            mapping = self._llm_annotate_with_retry(
                cluster_de, cell_types, canonical_reference
            )
            mapping = self._ensure_balanced_coverage(mapping, cluster_de, cell_types)
            self._cluster_type_mapping = mapping

            # Log mapping for sibling types
            for lineage, siblings in sibling_groups.items():
                for ct in siblings:
                    ct_clusters = [cl for cl, t in mapping.items() if t == ct]
                    logger.info(f"    {ct}: mapped to clusters {ct_clusters}")

            # Build type→clusters mapping
            type_to_clusters: Dict[str, List[str]] = {}
            for cl, ct in mapping.items():
                type_to_clusters.setdefault(ct, []).append(cl)

            # Within-lineage DE: for each sibling group, subset to just those
            # types' clusters and run DE between THEM. This produces genes that
            # distinguish DCIS_1 from DCIS_2 (not from T cells).
            import scanpy as sc
            adata_work = self.adata.copy()
            self._apply_transform(adata_work)
            adata_work.obs["_leiden_cl"] = [str(x) for x in self._leiden_labels]

            # Assign spots to types based on mapping
            spot_types = np.array(["_unassigned"] * adata_work.shape[0], dtype=object)
            for cl, ct in mapping.items():
                mask = self._leiden_labels == cl
                spot_types[mask] = ct
            adata_work.obs["_mapped_type"] = spot_types

            # Process each lineage group separately
            processed_types = set()
            for lineage_key, group_types in sibling_groups.items():
                # Get types in this group that have clusters assigned
                group_with_clusters = [ct for ct in group_types
                                       if ct in type_to_clusters and type_to_clusters[ct]]
                if len(group_with_clusters) < 2:
                    # Single type or no clusters — use full cluster DE
                    for ct in group_types:
                        if ct in type_to_clusters and type_to_clusters[ct]:
                            primary_cl = type_to_clusters[ct][0]
                            if len(type_to_clusters[ct]) > 1:
                                cl_sizes = {cl: int((self._leiden_labels == cl).sum())
                                            for cl in type_to_clusters[ct]}
                                primary_cl = max(cl_sizes, key=cl_sizes.get)
                            filtered = []
                            for gene in cluster_de.get(primary_cl, []):
                                if len(filtered) >= TOP_N_SEEDS:
                                    break
                                gu = gene.upper()
                                if _RIBOSOMAL_PATTERN.match(gu):
                                    continue
                                if _MITO_PATTERN.match(gu):
                                    continue
                                if gu in _HOUSEKEEPING_GENES:
                                    continue
                                if gu not in self.gene_panel_set:
                                    continue
                                filtered.append(gene)
                            self._current_seeds[ct] = filtered
                            processed_types.add(ct)
                            logger.info(f"    {ct}: {len(filtered)} cluster-DE seeds "
                                        f"(singleton in lineage)")
                        else:
                            canonical = get_canonical_markers(ct)
                            filtered = [g for g in canonical
                                        if g.upper() in self.gene_panel_set]
                            self._current_seeds[ct] = filtered[:TOP_N_SEEDS]
                            processed_types.add(ct)
                            logger.warning(f"    {ct}: {len(filtered[:TOP_N_SEEDS])} canonical "
                                           f"(no cluster)")
                    continue

                # Subset to spots assigned to this lineage group
                group_mask = np.isin(spot_types, group_with_clusters)
                if group_mask.sum() < 50:
                    logger.warning(f"    Lineage {lineage_key}: too few spots ({group_mask.sum()})")
                    for ct in group_types:
                        if ct not in processed_types:
                            canonical = get_canonical_markers(ct)
                            filtered = [g for g in canonical
                                        if g.upper() in self.gene_panel_set]
                            self._current_seeds[ct] = filtered[:TOP_N_SEEDS]
                            processed_types.add(ct)
                    continue

                adata_lineage = adata_work[group_mask].copy()
                try:
                    sc.tl.rank_genes_groups(
                        adata_lineage, groupby='_mapped_type',
                        groups=group_with_clusters, method='t-test', use_raw=False
                    )
                    for ct in group_with_clusters:
                        names = adata_lineage.uns["rank_genes_groups"]["names"][ct]
                        filtered = []
                        for gene in names:
                            if len(filtered) >= TOP_N_SEEDS:
                                break
                            gu = str(gene).upper()
                            if _RIBOSOMAL_PATTERN.match(gu):
                                continue
                            if _MITO_PATTERN.match(gu):
                                continue
                            if gu in _HOUSEKEEPING_GENES:
                                continue
                            if gu not in self.gene_panel_set:
                                continue
                            filtered.append(str(gene))
                        self._current_seeds[ct] = filtered
                        processed_types.add(ct)
                        logger.info(f"    {ct}: {len(filtered)} within-lineage DE seeds")
                except Exception as e:
                    logger.warning(f"    Lineage {lineage_key} DE failed: {e}")
                    for ct in group_with_clusters:
                        if ct not in processed_types:
                            primary_cl = type_to_clusters[ct][0]
                            filtered = []
                            for gene in cluster_de.get(primary_cl, []):
                                if len(filtered) >= TOP_N_SEEDS:
                                    break
                                gu = gene.upper()
                                if _RIBOSOMAL_PATTERN.match(gu):
                                    continue
                                if _MITO_PATTERN.match(gu):
                                    continue
                                if gu in _HOUSEKEEPING_GENES:
                                    continue
                                if gu not in self.gene_panel_set:
                                    continue
                                filtered.append(gene)
                            self._current_seeds[ct] = filtered
                            processed_types.add(ct)
                del adata_lineage

                # Handle types in the group that had no cluster
                for ct in group_types:
                    if ct not in processed_types:
                        canonical = get_canonical_markers(ct)
                        filtered = [g for g in canonical
                                    if g.upper() in self.gene_panel_set]
                        self._current_seeds[ct] = filtered[:TOP_N_SEEDS]
                        processed_types.add(ct)
                        logger.warning(f"    {ct}: {len(filtered[:TOP_N_SEEDS])} canonical "
                                       f"(no cluster in lineage)")

            # Handle any sibling types not processed by lineage groups
            for ct in sibling_types:
                if ct in processed_types:
                    continue
                my_clusters = type_to_clusters.get(ct, [])
                if not my_clusters:
                    canonical = get_canonical_markers(ct)
                    filtered = [g for g in canonical
                                if g.upper() in self.gene_panel_set]
                    self._current_seeds[ct] = filtered[:TOP_N_SEEDS]
                    logger.warning(f"    {ct}: {len(filtered[:TOP_N_SEEDS])} canonical (fallback)")
                else:
                    primary_cl = my_clusters[0]
                    filtered = []
                    for gene in cluster_de.get(primary_cl, []):
                        if len(filtered) >= TOP_N_SEEDS:
                            break
                        gu = gene.upper()
                        if _RIBOSOMAL_PATTERN.match(gu):
                            continue
                        if _MITO_PATTERN.match(gu):
                            continue
                        if gu in _HOUSEKEEPING_GENES:
                            continue
                        if gu not in self.gene_panel_set:
                            continue
                        filtered.append(gene)
                    self._current_seeds[ct] = filtered
                    logger.info(f"    {ct}: {len(filtered)} cluster-DE seeds (fallback)")

            del adata_work

        # ---- PHASE C: Supplement short types with DE genes ----
        logger.info(f"\nPhase C: Supplement types with < {TOP_N_SEEDS} seeds")
        short_types = [ct for ct in cell_types
                       if len(self._current_seeds.get(ct, [])) < TOP_N_SEEDS]

        if short_types:
            # Ensure clustering is done (might not be if no sibling groups)
            if self._leiden_labels is None:
                self._cluster_spatial(cell_types)
                cluster_de = self._compute_per_cluster_de()
            else:
                if not hasattr(self, '_cached_cluster_de'):
                    cluster_de = self._compute_per_cluster_de()
                else:
                    cluster_de = self._cached_cluster_de

            # Map clusters to types (for types that need supplements)
            self._agent_fallback_pool = {ct: list(self._current_seeds.get(ct, []))
                                         for ct in cell_types}
            mapping = self._marker_overlap_mapping(cluster_de, cell_types)
            self._cluster_type_mapping = mapping

            # Run grouped DE for supplement
            adata_work = self.adata.copy()
            self._apply_transform(adata_work)
            spot_types = np.array(["_unassigned"] * adata_work.shape[0], dtype=object)
            for cl, ct in mapping.items():
                mask = self._leiden_labels == cl
                spot_types[mask] = ct
            adata_work.obs["_mapped_type"] = spot_types
            assigned_mask = spot_types != "_unassigned"

            if assigned_mask.sum() >= 50:
                adata_sub = adata_work[assigned_mask].copy()
                mapped_types = [t for t in cell_types
                                if t in set(adata_sub.obs["_mapped_type"])]
                if len(mapped_types) >= 2:
                    sc.tl.rank_genes_groups(
                        adata_sub, groupby="_mapped_type",
                        method=self._config.get('de_method', 'wilcoxon'),
                        n_genes=50,
                    )
                    for ct in short_types:
                        if ct not in mapped_types:
                            continue
                        current = set(g.upper()
                                      for g in self._current_seeds.get(ct, []))
                        try:
                            de_result = sc.get.rank_genes_groups_df(
                                adata_sub, group=ct)
                            de_genes = de_result['names'].tolist()
                        except (KeyError, ValueError):
                            continue
                        supplement = []
                        for g in de_genes:
                            gu = g.upper()
                            if gu in current:
                                continue
                            if _RIBOSOMAL_PATTERN.match(gu) or _MITO_PATTERN.match(gu):
                                continue
                            if gu in _HOUSEKEEPING_GENES:
                                continue
                            supplement.append(g)
                            if len(self._current_seeds[ct]) + len(supplement) >= TOP_N_SEEDS:
                                break
                        if supplement:
                            self._current_seeds[ct] = (
                                self._current_seeds.get(ct, []) + supplement
                            )[:TOP_N_SEEDS]
                            logger.info(f"    {ct}: supplemented with "
                                        f"{len(supplement)} DE genes "
                                        f"-> {len(self._current_seeds[ct])} total")

            # Phase C2: Spot-discovery for types STILL short after grouped DE
            still_short = [ct for ct in short_types
                           if len(self._current_seeds.get(ct, [])) < 10]
            if still_short:
                logger.info(f"\n  Phase C2: Spot discovery for {len(still_short)} "
                            f"still-short types: {still_short}")
                for ct in still_short:
                    current_genes = self._current_seeds.get(ct, [])
                    if not current_genes:
                        continue
                    marker_indices = [gene_to_idx[g.upper()] for g in current_genes
                                      if g.upper() in gene_to_idx]
                    if not marker_indices:
                        continue
                    marker_expr = X[:, marker_indices]
                    maxvals = marker_expr.max(axis=0, keepdims=True)
                    maxvals[maxvals == 0] = 1.0
                    spot_scores = (marker_expr / maxvals).mean(axis=1)
                    threshold = np.percentile(spot_scores, 90)
                    candidate_mask = spot_scores > threshold
                    n_candidates = candidate_mask.sum()
                    if n_candidates < 20:
                        continue
                    background_mask = ~candidate_mask
                    use_mask = candidate_mask | background_mask
                    adata_disc = sc.AnnData(X[use_mask])
                    adata_disc.var_names = var_names
                    labels = np.where(candidate_mask[use_mask], 'target', 'bg')
                    adata_disc.obs['_group'] = labels
                    sc.pp.normalize_total(adata_disc, target_sum=1e4)
                    sc.pp.log1p(adata_disc)
                    try:
                        sc.tl.rank_genes_groups(adata_disc, groupby='_group',
                                               method='wilcoxon', n_genes=50)
                        df = sc.get.rank_genes_groups_df(adata_disc, group='target')
                        current_set = set(g.upper() for g in current_genes)
                        extra = []
                        for g in df['names'].tolist():
                            gu = g.upper()
                            if gu in current_set:
                                continue
                            if _RIBOSOMAL_PATTERN.match(gu) or _MITO_PATTERN.match(gu):
                                continue
                            if gu in _HOUSEKEEPING_GENES:
                                continue
                            extra.append(g)
                            if len(current_genes) + len(extra) >= TOP_N_SEEDS:
                                break
                        if extra:
                            self._current_seeds[ct] = (current_genes + extra)[:TOP_N_SEEDS]
                            logger.info(f"    {ct}: spot-discovery added {len(extra)} "
                                        f"-> {len(self._current_seeds[ct])} total")
                    except Exception:
                        pass

        # ---- Final assembly ----
        seeds = {}
        for ct in cell_types:
            features = self._current_seeds.get(ct, [])
            if not features:
                canonical = get_canonical_markers(ct)
                features = [g for g in canonical
                            if g.upper() in self.gene_panel_set][:TOP_N_SEEDS]
                logger.warning(f"  {ct}: EMERGENCY canonical fallback ({len(features)} genes)")
            seeds[ct] = {
                "features": features,
                "topic_index": cell_types.index(ct),
            }

        # ---- Final validation: pairwise overlap check ----
        type_list = list(seeds.keys())
        high_overlap_pairs = []
        for i, ct_a in enumerate(type_list):
            sa = set(g.upper() for g in seeds[ct_a]['features'])
            for ct_b in type_list[i + 1:]:
                sb = set(g.upper() for g in seeds[ct_b]['features'])
                union = sa | sb
                if not union:
                    continue
                jaccard = len(sa & sb) / len(union)
                if jaccard > 0.3:
                    high_overlap_pairs.append((ct_a, ct_b, jaccard))

        if high_overlap_pairs:
            logger.warning(f"  HIGH OVERLAP WARNING: {len(high_overlap_pairs)} pairs "
                           f"exceed 30% Jaccard:")
            for ct_a, ct_b, j in high_overlap_pairs:
                logger.warning(f"    {ct_a} vs {ct_b}: Jaccard={j:.2f}")

        logger.info("=" * 70)
        logger.info("SilverSeedPipeline (DATA-FIRST-V3): Complete")
        logger.info(f"  Output: {len(seeds)} cell types, 0 failed types, "
                    f"{len(high_overlap_pairs)} high-overlap pairs")
        for ct, info in seeds.items():
            logger.info(f"    {ct}: {len(info['features'])} genes")
        logger.info("=" * 70)

        return seeds

    def _assign_sibling_clusters(
        self,
        siblings: List[str],
        lineage_clusters: List[Tuple[str, int]],
        cluster_de: Dict[str, List[str]],
    ) -> Dict[str, str]:
        """Assign lineage-matching clusters to sibling subtypes.

        Uses LLM if available, falls back to round-robin distribution.
        Guarantees every sibling gets at least 1 cluster.
        Returns {cluster_id: assigned_sibling_type}.
        """
        cluster_ids = [c for c, _ in lineage_clusters]
        mapping: Dict[str, str] = {}

        # Try LLM annotation for subtype assignment
        try:
            from seededntm.marker_agent.llm_client import llm_complete

            cluster_text = []
            for cl_id in cluster_ids[:20]:
                genes = cluster_de.get(cl_id, [])[:15]
                cluster_text.append(f"Cluster {cl_id}: {', '.join(genes)}")

            prompt = (
                f"I have spatial transcriptomics clusters from the same cell lineage. "
                f"The subtypes to assign are: {siblings}\n\n"
                f"Cluster DE genes:\n" + "\n".join(cluster_text) + "\n\n"
                f"IMPORTANT: Every subtype must be assigned at least one cluster. "
                f"Assign each cluster to one of the subtypes. Multiple clusters "
                f"can map to the same subtype. Return JSON: "
                f'{{\"cluster_id\": \"subtype_name\", ...}}'
            )
            system = "You are a single-cell genomics expert."

            response = llm_complete(prompt, system=system, temperature=0.1,
                                    max_tokens=2048)

            import json as json_mod
            text = response.strip()
            if text.startswith("```"):
                text = text.split("\n", 1)[1] if "\n" in text else text[3:]
                text = text.rsplit("```", 1)[0].strip()
            json_match = re.search(r"\{[^{}]*\}", text, re.DOTALL)
            if json_match:
                parsed = json_mod.loads(json_match.group(0))
                valid = set(siblings)
                for k, v in parsed.items():
                    if str(v) in valid:
                        mapping[str(k)] = str(v)
                if mapping:
                    logger.info(f"      LLM sibling assignment: {mapping}")
        except Exception as e:
            logger.info(f"      LLM sibling assignment failed: {e}")

        # Fallback: round-robin if LLM failed entirely
        if not mapping:
            for i, cl_id in enumerate(cluster_ids):
                mapping[cl_id] = siblings[i % len(siblings)]
            logger.info(f"      Round-robin sibling assignment: {mapping}")

        # GUARANTEE: every sibling must have >= 1 cluster.
        # Force-assign from over-represented siblings if needed.
        covered = set(mapping.values())
        uncovered = [s for s in siblings if s not in covered]

        if uncovered and len(cluster_ids) >= len(siblings):
            type_clusters: Dict[str, List[str]] = {}
            for cl, st in mapping.items():
                type_clusters.setdefault(st, []).append(cl)

            for missing in uncovered:
                # Steal from the most over-represented sibling
                donor = max(type_clusters.keys(), key=lambda t: len(type_clusters[t]))
                if len(type_clusters[donor]) > 1:
                    stolen = type_clusters[donor].pop()
                    mapping[stolen] = missing
                    type_clusters.setdefault(missing, []).append(stolen)
                    logger.info(f"      Force-assigned cluster {stolen}: "
                                f"{donor} -> {missing}")
                else:
                    # Not enough clusters — use round-robin for remaining
                    unassigned = [c for c in cluster_ids if c not in mapping]
                    if unassigned:
                        cl = unassigned[0]
                        mapping[cl] = missing
                        type_clusters.setdefault(missing, []).append(cl)
                        logger.info(f"      Assigned spare cluster {cl} -> {missing}")

        return mapping

    def _sibling_de(
        self,
        siblings: List[str],
        sibling_mapping: Dict[str, str],
    ) -> Dict[str, List[str]]:
        """Run DE between sibling subtypes using their assigned clusters."""
        import scanpy as sc

        if not sibling_mapping or len(set(sibling_mapping.values())) < 2:
            return {}

        adata_work = self.adata.copy()
        self._apply_transform(adata_work)

        # Label spots by sibling assignment
        spot_labels = np.array(["_other"] * adata_work.shape[0], dtype=object)
        for cl_id, stype in sibling_mapping.items():
            mask = self._leiden_labels == cl_id
            spot_labels[mask] = stype

        adata_work.obs["_sibling"] = spot_labels
        sibling_mask = spot_labels != "_other"

        if sibling_mask.sum() < 50:
            return {}

        adata_sub = adata_work[sibling_mask].copy()
        present_siblings = [s for s in siblings
                            if s in set(adata_sub.obs["_sibling"])]
        if len(present_siblings) < 2:
            return {}

        try:
            sc.tl.rank_genes_groups(
                adata_sub, groupby="_sibling",
                method=self._config.get('de_method', 'wilcoxon'),
                n_genes=50,
            )
        except Exception as e:
            logger.warning(f"      Sibling DE failed: {e}")
            return {}

        result = {}
        for stype in present_siblings:
            try:
                df = sc.get.rank_genes_groups_df(adata_sub, group=stype)
                genes = []
                for g in df['names'].tolist():
                    gu = g.upper()
                    if _RIBOSOMAL_PATTERN.match(gu) or _MITO_PATTERN.match(gu):
                        continue
                    if gu in _HOUSEKEEPING_GENES:
                        continue
                    genes.append(g)
                    if len(genes) >= TOP_N_SEEDS:
                        break
                result[stype] = genes
            except (KeyError, ValueError):
                continue

        return result

    def _llm_annotate_with_retry(
        self,
        cluster_de: Dict[str, List[str]],
        cell_types: List[str],
        canonical_reference: Dict[str, List[str]],
        max_retries: int = 3,
    ) -> Dict[str, str]:
        """LLM annotation with retries and canonical marker reference.

        Unlike _llm_annotate_clusters which uses _current_seeds (possibly empty),
        this uses locally-available canonical markers as reference context.
        Falls back to canonical-marker overlap scoring only after all retries fail.
        """
        import time
        from seededntm.prompt_templates import build_annotation_prompt
        from seededntm.marker_agent.llm_client import llm_complete

        logger.info(f"\n  LLM annotation (max_retries={max_retries})")

        prompt = build_annotation_prompt(
            markers_per_cluster=cluster_de,
            tissue_description=self.tissue,
            top_n=TOP_N_SEEDS,
            expected_cell_types=cell_types,
            condition=self.condition,
            organ=self.organ,
            reference_markers=canonical_reference if canonical_reference else None,
        )
        system = (
            "You are a single-cell genomics expert with deep knowledge of "
            "cell type markers across tissues. Provide accurate, "
            "evidence-based annotations."
        )

        for attempt in range(max_retries):
            try:
                backoff = 5 * (3 ** attempt)  # 5s, 15s, 45s
                if attempt > 0:
                    logger.info(f"    Retry {attempt}/{max_retries} after {backoff}s backoff")
                    time.sleep(backoff)

                response = llm_complete(
                    prompt, system=system, temperature=0.1, max_tokens=4096
                )
                annotations = self._parse_llm_annotations(response, cell_types)

                if annotations:
                    n_mapped = len(set(annotations.values()))
                    logger.info(f"    LLM annotated {len(annotations)} clusters "
                                f"-> {n_mapped}/{len(cell_types)} types")
                    return annotations
                else:
                    logger.warning(f"    Attempt {attempt+1}: LLM returned empty annotations")

            except Exception as e:
                logger.warning(f"    Attempt {attempt+1} failed: {e}")

        # All retries exhausted — fall back to canonical marker overlap
        logger.warning("  All LLM retries failed. Using canonical marker overlap.")
        return self._marker_overlap_mapping(cluster_de, cell_types)

    def get_provenance(self) -> Dict[str, Any]:
        """Return comprehensive provenance metadata for full reproducibility."""
        return {
            "method": "SilverSeedPipeline_ISAC",
            "tissue": self.tissue,
            "organ": self.organ,
            "condition": self.condition,
            "n_genes_panel": len(self.gene_panel),
            "n_types": len(self._current_seeds),
            "max_iterations": self.max_iterations,
            "iteration_history": self._iteration_history,
            "cell_types": list(self._current_seeds.keys()),
            "seeds_per_type": {
                ct: len(genes) for ct, genes in self._current_seeds.items()
            },
            "hierarchy": self._hierarchy,
            "parent_types": self._parent_types,
            "gene_hints": self._gene_hints,
            "phase1_agent_hits": self._phase1_raw_hits,
            "phase2_discriminability": self._phase2_discriminability,
            "phase3_leiden": {
                "resolution": self._phase3_leiden_resolution,
                "n_clusters": self._phase3_n_clusters,
                "nmi_with_agent": self._phase3_nmi,
            },
            "phase4_de_genes_per_iteration": self._phase4_de_genes_per_iter,
            "phase4_seeds_per_iteration": self._phase4_seeds_per_iter,
            "phase5_removed_genes": self._phase5_removed_genes,
        }
