#!/usr/bin/env python
"""Unit tests for experiments/reffree_seed_agent/seed_agent.py (v4, no LLM/GPU needed)."""

import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import seed_agent as sa


def test_expand_and_purify_eliminates_cross_lineage_contamination():
    """Rare types inside a tumor-dominant tissue must not inherit CAF/Tumor genes."""
    rng = np.random.default_rng(42)
    N, G = 400, 700
    var_names = [f"G{i}" for i in range(G)]
    X = rng.exponential(0.05, size=(N, G)).astype(np.float32)

    X[:300, 0:10] += 3.0
    X[300:350, 10:20] += 3.5
    X[350:375, 20:30] += 3.0
    X[350:375, 10:15] += 0.8
    X[375:400, 30:40] += 3.0
    X[375:400, 10:15] += 0.8

    target_types = ["Tumor", "CAF", "Endo", "Macro"]
    anchor_info = {
        "Tumor": {"anchors": ["G0", "G1", "G2"], "is_hybrid": False, "parent_types": []},
        "CAF": {"anchors": ["G10", "G11", "G12"], "is_hybrid": False, "parent_types": []},
        "Endo": {"anchors": ["G20", "G21", "G22"], "is_hybrid": False, "parent_types": []},
        "Macro": {"anchors": ["G30", "G31", "G32"], "is_hybrid": False, "parent_types": []},
    }

    seeds, _, diag, _ = sa.expand_and_purify_seeds(
        X_log=X, var_names=var_names, target_types=target_types,
        anchor_info=anchor_info, top_n_genes=10,
    )
    assert set(seeds["Tumor"]) == {f"G{i}" for i in range(0, 10)}
    assert set(seeds["CAF"]) == {f"G{i}" for i in range(10, 20)}
    assert set(seeds["Endo"]) == {f"G{i}" for i in range(20, 30)}
    assert set(seeds["Macro"]) == {f"G{i}" for i in range(30, 40)}

    warnings_list, summary = sa.build_diagnostic_report(target_types, seeds, diag, anchor_info)
    assert summary["diagonal_dominant_types"] == 4
    assert len(warnings_list) == 0


def test_shared_core_anchor_never_mutually_annihilated():
    """Shared canonical marker (e.g. ACTA2) must not be mutually deleted from both types."""
    rng = np.random.default_rng(11)
    N, G = 300, 100
    var_names = [f"G{i}" for i in range(G)]
    X = rng.exponential(0.05, size=(N, G)).astype(np.float32)

    X[:100, 0:10] += 3.0
    X[100:200, 0] += 3.0
    X[100:200, 10:19] += 3.0
    X[200:300, 20:30] += 3.0

    target_types = ["Myoepi", "Perivascular", "Other"]
    anchor_info = {
        "Myoepi": {"anchors": ["G0", "G1", "G2"], "is_hybrid": False, "parent_types": []},
        "Perivascular": {"anchors": ["G0", "G10", "G11"], "is_hybrid": False, "parent_types": []},
        "Other": {"anchors": ["G20", "G21", "G22"], "is_hybrid": False, "parent_types": []},
    }

    seeds, _, _, _ = sa.expand_and_purify_seeds(
        X_log=X, var_names=var_names, target_types=target_types,
        anchor_info=anchor_info, top_n_genes=10,
    )
    assert "G0" in seeds["Myoepi"]
    assert "G0" in seeds["Perivascular"]


def test_hybrid_type_allows_parent_markers():
    rng = np.random.default_rng(7)
    N, G = 300, 40
    var_names = [f"G{i}" for i in range(G)]
    X = rng.exponential(0.05, size=(N, G)).astype(np.float32)

    X[:100, 0:10] += 3.0
    X[100:200, 10:20] += 3.0
    X[200:300, 0:10] += 2.2
    X[200:300, 10:20] += 2.2

    target_types = ["Stromal", "T_Cell", "Stromal_&_T_Cell_Hybrid"]
    anchor_info = {
        "Stromal": {"anchors": ["G0", "G1", "G2"], "is_hybrid": False, "parent_types": []},
        "T_Cell": {"anchors": ["G10", "G11", "G12"], "is_hybrid": False, "parent_types": []},
        "Stromal_&_T_Cell_Hybrid": {
            "anchors": ["G0", "G1", "G10", "G11"],
            "is_hybrid": True,
            "parent_types": ["Stromal", "T_Cell"],
        },
    }

    seeds, _, _, _ = sa.expand_and_purify_seeds(
        X_log=X, var_names=var_names, target_types=target_types,
        anchor_info=anchor_info, top_n_genes=10,
    )
    hyb_set = set(seeds["Stromal_&_T_Cell_Hybrid"])
    assert len(hyb_set & {f"G{i}" for i in range(0, 10)}) >= 2
    assert len(hyb_set & {f"G{i}" for i in range(10, 20)}) >= 2


def test_json_parser_handles_fences():
    raw = "Here is the JSON:\n```json\n{\"A\": {\"anchors\": [\"CD3D\"]}}\n```"
    parsed = sa._parse_json_block(raw)
    assert parsed["A"]["anchors"] == ["CD3D"]


if __name__ == "__main__":
    test_expand_and_purify_eliminates_cross_lineage_contamination()
    test_shared_core_anchor_never_mutually_annihilated()
    test_hybrid_type_allows_parent_markers()
    test_json_parser_handles_fences()
    print("ALL 4 SEED AGENT UNIT TESTS PASSED")
