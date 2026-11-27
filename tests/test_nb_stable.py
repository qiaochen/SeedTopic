"""NegativeBinomialMeanConc: same density as GammaPoisson, accurate in float32 at small dispersion."""
import math

import pyro
import pyro.distributions as D
import pytest
import torch

from seededntm.distributions import NegativeBinomialMeanConc, lgamma_diff

mp = pytest.importorskip("mpmath")
mp.mp.dps = 50


def _ref(c, m, k):
    c, m = mp.mpf(c), mp.mpf(m)
    return float(mp.loggamma(c + k) - mp.loggamma(c) - mp.loggamma(k + 1)
                 - c * mp.log1p(m / c) + k * (mp.log(m) - mp.log(c + m)))


def test_matches_gammapoisson_float64():
    m = torch.tensor([1e-4, 0.05, 0.7, 3.0, 40.0], dtype=torch.float64).view(-1, 1)
    c = torch.tensor([0.05, 0.9, 7.0, 55.0, 4e3], dtype=torch.float64).view(1, -1)
    for k in [0, 1, 3, 17, 150]:
        v = torch.full((5, 5), float(k), dtype=torch.float64)
        new = NegativeBinomialMeanConc(m, c).log_prob(v)
        old = D.GammaPoisson(c, c / m).log_prob(v)
        assert torch.allclose(new, old, atol=1e-8, rtol=1e-8)


@pytest.mark.parametrize("m", [1e-8, 2.65e-4, 0.3, 30.0])
@pytest.mark.parametrize("k", [0, 1, 5, 200])
@pytest.mark.parametrize("log_disp", [-15.0, -10.0, -6.0, -3.0, 0.0, 2.0])
def test_float32_accuracy_and_finite_grads(m, k, log_disp):
    u = torch.tensor(log_disp, requires_grad=True)
    mm = torch.tensor(m, requires_grad=True)
    c = 1 / u.exp() ** 2
    lp = NegativeBinomialMeanConc(mm, c).log_prob(torch.tensor(float(k)))
    ref = _ref(math.exp(-2 * log_disp), m, k)
    assert abs(lp.item() - ref) <= 1e-4 * (1 + abs(ref))
    assert lp.item() <= 1e-6
    gu, gm = torch.autograd.grad(lp, [u, mm])
    assert torch.isfinite(gu) and torch.isfinite(gm)


def test_lgamma_diff_branches_agree():
    c = torch.tensor([9.999, 10.0, 10.001], dtype=torch.float64)
    k = torch.tensor([3.0, 3.0, 3.0], dtype=torch.float64)
    assert torch.allclose(lgamma_diff(c, k), torch.lgamma(c + k) - torch.lgamma(c), atol=1e-10)
    assert torch.all(lgamma_diff(c, torch.zeros_like(c)) == 0)


def test_no_nan_grad_from_unused_branch():
    c = torch.tensor([1e-8, 5.0, 1e12], requires_grad=True)
    lgamma_diff(c, torch.tensor([2.0, 2.0, 2.0])).sum().backward()
    assert torch.isfinite(c.grad).all()


def test_shapes_expand_to_event_and_sample():
    m = torch.rand(4, 6) + 0.1
    c = torch.rand(6) + 0.5
    d = NegativeBinomialMeanConc(m, c)
    assert d.batch_shape == (4, 6)
    e = d.expand((3, 4, 6))
    assert e.batch_shape == (3, 4, 6)
    ev = d.to_event(1)
    assert ev.event_shape == (6,) and ev.batch_shape == (4,)
    s = d.sample((2,))
    assert s.shape == (2, 4, 6) and torch.all(s >= 0) and torch.all(s == s.round())
    assert torch.allclose(d.mean, m) and torch.allclose(d.variance, m + m ** 2 / c)


def test_in_pyro_plate_trace():
    obs = torch.poisson(torch.full((8, 5), 2.0))

    def model():
        with pyro.plate("n", 8):
            pyro.sample("x", NegativeBinomialMeanConc(torch.full((8, 5), 2.0),
                                                      torch.full((5,), 3.0)).to_event(1), obs=obs)

    tr = pyro.poutine.trace(model).get_trace()
    tr.compute_log_prob()
    assert tr.nodes["x"]["log_prob"].shape == (8,)
    assert torch.isfinite(tr.nodes["x"]["log_prob"]).all()
