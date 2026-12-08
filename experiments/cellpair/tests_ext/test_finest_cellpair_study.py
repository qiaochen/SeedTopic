import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import finest_cellpair_study as fcs  # noqa: E402


def test_morans_i_separates_smooth_from_random():
    # 1D chain of 100 nodes: smooth signal -> Moran's I near +1; alternating -> near -1
    N = 100
    src = np.concatenate([np.arange(N - 1), np.arange(1, N)])
    dst = np.concatenate([np.arange(1, N), np.arange(N - 1)])
    smooth = np.linspace(-1.0, 1.0, N)[:, None]
    alt = np.where(np.arange(N) % 2 == 0, 1.0, -1.0)[:, None]
    mi = fcs.morans_i_edges(src, dst, np.hstack([smooth, alt]))
    assert mi[0] > 0.9
    assert mi[1] < -0.9


def test_cohens_d_and_cell_pathway_activity():
    a = np.array([[2.0, 0.0]] * 10) + np.random.default_rng(0).normal(0, 0.1, (10, 2))
    b = np.array([[0.0, 2.0]] * 10) + np.random.default_rng(1).normal(0, 0.1, (10, 2))
    cd = fcs.cohens_d(a, b)
    assert cd[0] > 5.0 and cd[1] < -5.0
    src = np.array([0, 1])
    dst = np.array([1, 2])
    sc = np.array([[2.0, 0.0], [0.0, 4.0]])
    act = fcs.cell_pathway_activity(src, dst, sc, n_cells=3)
    assert np.allclose(act[0], [2.0, 0.0])
    assert np.allclose(act[1], [1.0, 2.0])
    assert np.allclose(act[2], [0.0, 4.0])
