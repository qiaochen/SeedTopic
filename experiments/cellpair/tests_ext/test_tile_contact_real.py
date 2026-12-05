"""Unit tests for tile_contact_real (seededntm environment)."""
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[2]))

import condition_study as cs  # noqa: E402
import tile_contact_real as tcr  # noqa: E402
import tile_contact_study as tcs  # noqa: E402
from build_edges_ccc import null_strata, repair_null, spatial_blocks, stratified_permutation  # noqa: E402,E501


def slides(seed=0, n_slides=4, n=1500, S=3):
    """n_slides slides with overlapping coordinates; 6-NN edges within a slide; look-alike
    receivers by build_edges_ccc's strata (slide, type, block)."""
    rng = np.random.default_rng(seed)
    sample = np.repeat(np.arange(n_slides), n)
    coords = rng.uniform(0, 300, (n_slides * n, 2))
    ct = rng.integers(0, S, len(sample))
    src, dst = [], []
    for s in range(n_slides):
        idx = np.flatnonzero(sample == s)
        _, nb = cKDTree(coords[idx]).query(coords[idx], k=7)
        src.append(np.repeat(idx, 6))
        dst.append(idx[nb[:, 1:].ravel()])
    src, dst = np.concatenate(src), np.concatenate(dst)
    dist = np.linalg.norm(coords[src] - coords[dst], axis=1).astype(np.float32)
    med = {s: float(np.median(dist[sample[src] == s])) for s in range(n_slides)}
    st = null_strata(dst, sample, ct, spatial_blocks(coords, sample, med))
    nl = []
    for sd in (1, 2):
        d, _ = repair_null(src, stratified_permutation(dst, st, sd), st, None, sd)
        nl.append(d)
    return sample, coords, ct, src, dst, dist, med, nl[0], nl[1]


def test_slide_colour_matches_blocks_and_nulls():
    sample, coords, ct, src, dst, dist, med, nl, nl2 = slides()
    block, col = tcr.slide_colour(coords, sample, med)
    np.testing.assert_array_equal(block, spatial_blocks(coords, sample, med))
    info = tcr.check_tiles(block, col, dst, nl, nl2)
    assert info["blocks_one_colour"] and 0.3 < col.mean() < 0.7
    bad = col.copy()
    bad[dst[0]] = 1 - bad[dst[0]]
    with pytest.raises(RuntimeError):
        tcr.check_tiles(block, bad, dst, nl, nl2)


def test_single_slide_per_patient_equals_study():
    """With one slide per patient (stage 1), slide units + patient mean = the study's result."""
    sample, coords, ct, src, dst, dist, med, nl, nl2 = slides(1)
    rng = np.random.default_rng(1)
    r, n = rng.gamma(20, 0.05, (len(src), 4)), rng.gamma(20, 0.05, (len(src), 4))
    eps = cs.EPS_FRAC * r.mean(0)
    _, col = tcr.slide_colour(coords, sample, med)
    V_slide, _ = tcs.locate_test(r, n, eps, ct, src, dst, nl, nl2, sample, coords, col, 3, 100,
                                 0.05)
    Vp = tcr.patient_delta(V_slide, np.arange(4), 4)
    np.testing.assert_allclose(Vp, V_slide, equal_nan=True)


def test_patient_delta_mean_over_slides():
    V = np.array([[1.0, np.nan, np.nan], [3.0, 2.0, np.nan], [5.0, np.nan, np.nan]])
    Vp = tcr.patient_delta(V, np.array([0, 0, 1]), 3)
    np.testing.assert_allclose(Vp[0], [2.0, 2.0, np.nan], equal_nan=True)
    np.testing.assert_allclose(Vp[1], [5.0, np.nan, np.nan], equal_nan=True)
    assert np.isnan(Vp[2]).all()


def test_two_slides_never_mix():
    """Overlapping slides: shifting one slide's coordinates far away changes nothing."""
    sample, coords, ct, src, dst, dist, med, nl, nl2 = slides(2, n_slides=2)
    rng = np.random.default_rng(2)
    r, n = rng.gamma(20, 0.05, (len(src), 4)), rng.gamma(20, 0.05, (len(src), 4))
    eps = cs.EPS_FRAC * r.mean(0)
    _, col = tcr.slide_colour(coords, sample, med)
    V1, _ = tcs.locate_test(r, n, eps, ct, src, dst, nl, nl2, sample, coords, col, 3, 100, 0.05)
    shifted = coords.copy()
    shifted[sample == 1] += 1e5
    _, col2 = tcr.slide_colour(shifted, sample, med)
    np.testing.assert_array_equal(col, col2)
    V2, _ = tcs.locate_test(r, n, eps, ct, src, dst, nl, nl2, sample, shifted, col2, 3, 100, 0.05)
    np.testing.assert_allclose(V1, V2, equal_nan=True)


def test_design_constants():
    assert tcr.TAG == "xenium_pf" and tcr.ESTIMATOR == "seedtopic" and tcr.MAX_NC_CALLS == 2
    assert (tcs.K_NEIGH, tcs.FRAC) == (100, 0.05)


def test_cli_guard(tmp_path):
    with pytest.raises(SystemExit):
        tcr.main(["--n_epochs", "10"])
