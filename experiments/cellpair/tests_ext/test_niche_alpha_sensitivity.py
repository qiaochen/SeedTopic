"""Unit tests for niche_alpha_sensitivity: the prior weight is scaled where training reads it."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[2]))

import ccc_directions as cd  # noqa: E402
import niche_alpha_sensitivity as nas  # noqa: E402
import seedtopic_ccc as st  # noqa: E402


def test_scaling_reaches_training_path_and_is_idempotent():
    rng = np.random.default_rng(0)
    prior = rng.dirichlet(np.ones(8), 50)
    prior[3] = 0
    orig = getattr(st.per_document_alpha, "_orig", st.per_document_alpha)
    try:
        base = cd.per_document_alpha(prior)
        assert base[3] == 0 and 159 < base[base > 0].min() and base.max() <= 199
        nas.set_base_alpha(20)
        np.testing.assert_allclose(cd.per_document_alpha(prior), base * 20 / 199, rtol=1e-6)
        nas.set_base_alpha(2)
        np.testing.assert_allclose(cd.per_document_alpha(prior), base * 2 / 199, rtol=1e-6)
        nas.set_base_alpha(199)
        np.testing.assert_allclose(cd.per_document_alpha(prior), base, rtol=1e-6)
        assert st.CANONICAL["base_alpha"] == 199
    finally:
        st.per_document_alpha = orig


def test_design_constants():
    assert nas.ALPHAS[0] == nas.CANONICAL_ALPHA == st.CANONICAL["base_alpha"]
    assert set(nas.SCENARIOS) <= set(st.__dict__.get("SCENARIOS", nas.SCENARIOS))
    assert tuple(nas.SEEDS) == (5, 6, 7, 8, 9)
