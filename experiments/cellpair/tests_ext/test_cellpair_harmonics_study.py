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


def test_edge_lr_rate_breaks_simplex_closure():
    # Edge 0 (REF): pw0=10, pw1=10, total=20 -> theta=[0.5, 0.5], lib=1000+1000=2000 -> lr_rate=100
    # Edge 1 (CRC): pw0=100, pw1=30, total=130 -> theta=[100/130, 30/130] (pw1 DROPS on simplex!)
    # Multiplying theta by edge_lr_rate recovers pw0=500 (+400%) and pw1=150 (+200%) — BOTH UP!
    L_sum = np.array([10.0, 65.0])
    R_sum = np.array([10.0, 65.0])
    lib = np.array([1000.0, 1000.0])
    src = np.array([0, 1])
    dst = np.array([0, 1])
    rate = ch.edge_lr_rate(L_sum, R_sum, lib, src, dst)
    theta = np.array([[0.5, 0.5], [100.0 / 130.0, 30.0 / 130.0]])
    sc_rate = theta * rate[:, None]
    assert theta[1, 1] < theta[0, 1]  # simplex closure makes pw1 appear down
    assert sc_rate[1, 0] > sc_rate[0, 0] and sc_rate[1, 1] > sc_rate[0, 1]  # NB-rate shows both up


def test_sharpen_profiles_preserves_simplex_and_increases_contrast():
    P = np.array([[0.6, 0.3, 0.1], [0.0, 0.0, 0.0]])
    Q = ch.sharpen_profiles(P, power=3.0)
    assert np.allclose(Q.sum(1), 1.0)
    assert Q[0, 0] > P[0, 0] and Q[0, 2] < P[0, 2]
    assert np.allclose(Q[1], 1.0 / 3.0)


def test_mclr_transform_cancels_simplex_closure_shift():
    # 5 pathways: pw0 surges 10x in case, pw1..4 unchanged -> simplex drops pw1..4 equally
    ref = np.array([1.0, 1.0, 1.0, 1.0, 1.0])
    case = np.array([10.0, 1.0, 1.0, 1.0, 1.0])
    p_ref = ref / ref.sum()
    p_case = case / case.sum()
    diff = ch.mclr_transform(np.log(p_case)) - ch.mclr_transform(np.log(p_ref))
    assert np.isclose(diff[0], np.log(10.0))
    assert np.allclose(diff[1:], 0.0)
