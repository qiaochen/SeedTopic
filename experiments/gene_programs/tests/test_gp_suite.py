#!/usr/bin/env python3
"""Pre-flight unit tests for the Spatial Gene Program (GP) benchmark suite."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent.parent
REPO = HERE.parents[1]
for p in (REPO, HERE, REPO / "experiments" / "cellpair"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import gp_baselines as gpb
import run_gp_benchmark as runner
import sim_gp_generator as gen
import summarize_gp_benchmark as summ


def test_simulator_all_scenarios_and_determinism():
    for scen in gen.SCENARIOS:
        s1 = gen.simulate(scen, seed=0, n_patients=2, cells_per_slice=120)
        s2 = gen.simulate(scen, seed=0, n_patients=2, cells_per_slice=120)
        assert s1.checksum() == s2.checksum()
        assert s1.X.shape[0] == 2 * 2 * 120
        assert (s1.X >= 0).all()
        assert np.allclose(s1.theta_true.sum(axis=1), 1.0, atol=1e-5)
        if scen == "gp_seed_drop_50":
            assert s1.heldout_mask.sum() > 0
            assert not (s1.heldout_mask & s1.seed_mask).any()
        if scen == "gp_denovo_unseeded":
            assert s1.n_unseeded == 2
            assert len(s1.seeds_dict) == len(s1.program_names) - 2
        if scen == "gp_diff_case_ctrl":
            assert (s1.y_diff > 0).sum() == 3
            assert (s1.y_diff < 0).sum() == 1
        if scen == "gp_null":
            assert (s1.y_diff == 0).all()


def test_seed_validation_anticollapse_and_nonalphabetical_order():
    sim = gen.simulate("gp_overlap_clean", seed=0, n_patients=2, cells_per_slice=80)
    # Reverse key order to verify topic_index indexing never relies on dict iteration order
    rev_seeds = dict(reversed(list(sim.seeds_dict.items())))
    ordered = gpb.validate_seeds(rev_seeds, sim.gene_names)
    assert ordered == list(sim.program_names)

    # Missing gene must fail loudly
    bad = {"GP0": {"genes": ["NON_EXISTENT_GENE", "GP0_g0", "GP0_g1"], "topic_index": 0}}
    with pytest.raises(ValueError, match="missing seed genes"):
        gpb.validate_seeds(bad, sim.gene_names)

    # Fewer than 3 genes must trigger type-collapse failure
    short = {"GP0": {"genes": [sim.gene_names[0], sim.gene_names[1]], "topic_index": 0}}
    with pytest.raises(ValueError, match="collapsed"):
        gpb.validate_seeds(short, sim.gene_names)


def test_end_to_end_baselines_and_seedtopic_cpu_smoke(tmp_path: Path):
    out_json = runner.run_sim_one(
        scenario="gp_seed_drop_50",
        seed=0,
        methods=["seedtopic", "score_genes", "aucell", "ucell", "nmf"],
        out_root=tmp_path,
        device="cpu",
        n_epochs=5,
        n_patients=3,
        cells_per_slice=100,
    )
    doc = json.loads(out_json.read_text())
    assert len(doc["rows"]) == 5
    for row in doc["rows"]:
        for k in ("F1", "Precision", "Recall", "AMI", "ARI", "AUPRC", "Pearson", "Spearman", "RMSE", "JSD", "morans_i"):
            assert np.isfinite(row[k]), f"{row['method']} metric {k} not finite: {row[k]}"
        if row["method"] == "seedtopic":
            assert np.isfinite(row["beta_auprc"])
            assert np.isfinite(row["beta_ndcg"])

    futile, md_path = summ.write_summary(tmp_path)
    assert md_path.exists()
    assert (tmp_path / "verdicts.csv").exists()
    assert not futile  # 1 seed of 5 cannot yet rule out 5-seed criteria except impossible cases
