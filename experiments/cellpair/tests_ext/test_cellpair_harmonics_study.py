import sys
from pathlib import Path

import numpy as np
from scipy.stats import ttest_1samp

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import cellpair_harmonics_study as ch  # noqa: E402


def test_cell_comm_profiles_sum_to_one_and_separate_direction():
    src = np.array([0, 0, 1])
    dst = np.array([1, 2, 0])
    sc = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 3.0]])
    P = ch.cell_comm_profiles(src, dst, sc, n_cells=4)
    assert P.shape == (4, 4)
    assert np.allclose(P.sum(1), 1.0)
    # Cell 0: outgoing [2, 0], incoming [0, 3] -> [0.4, 0.0, 0.0, 0.6]
    assert np.allclose(P[0], [0.4, 0.0, 0.0, 0.6])
    # Cell 3 (isolated): uniform 0.25
    assert np.allclose(P[3], 0.25)


def test_eb_paired_t_and_lopo():
    rng = np.random.default_rng(0)
    diffs = rng.normal(0.0, 0.1, size=(6, 20))
    diffs[:, 0] += 0.5
    mean, sd, n, t_raw, t_mod, p_mod, d0 = ch.eb_paired_t(diffs)
    assert d0 > 1.0
    assert p_mod[0] < 1e-4
    ref = ttest_1samp(diffs[:, 0], 0.0)
    assert np.isclose(t_raw[0], ref.statistic)
    wp, holds = ch.lopo_check_1d(diffs[:, 0], mean[0])
    assert holds and wp < 0.05
    # Flip sign of 2 patients -> LOPO should fail
    bad = np.array([0.5, 0.5, 0.5, 0.5, -0.4, -0.4])
    _, holds_bad = ch.lopo_check_1d(bad, bad.mean())
    assert not holds_bad
