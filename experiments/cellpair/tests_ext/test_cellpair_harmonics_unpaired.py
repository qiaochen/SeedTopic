import sys
from pathlib import Path

import numpy as np
from scipy.stats import ttest_ind

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import cellpair_harmonics_unpaired as chu  # noqa: E402


def test_eb_two_sample_t_matches_scipy_and_lopo():
    rng = np.random.default_rng(7)
    Y_ctrl = rng.normal(0.0, 0.2, size=(5, 20))
    Y_case = rng.normal(0.0, 0.2, size=(6, 20))
    Y_case[:, 0] += 0.9
    diff, se, n1, n0, t_raw, t_mod, p_mod, d0 = chu.eb_two_sample_t(Y_case, Y_ctrl)
    assert d0 > 1.0
    ref = ttest_ind(Y_case[:, 0], Y_ctrl[:, 0], equal_var=True)
    assert np.isclose(t_raw[0], ref.statistic)
    assert p_mod[0] < 1e-4
    wp, holds = chu.lopo_two_sample(Y_case[:, 0], Y_ctrl[:, 0], diff[0])
    assert holds and wp < 0.05
    # Single-patient outlier must fail LOPO
    out_case = np.array([0.0, 0.0, 0.0, 0.0, 5.0])
    out_ctrl = np.array([0.0, 0.0, 0.0, 0.0])
    _, holds_out = chu.lopo_two_sample(out_case, out_ctrl, out_case.mean() - out_ctrl.mean())
    assert not holds_out
