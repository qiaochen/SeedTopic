"""Negative binomial parameterised by mean and concentration, with a float32-stable log_prob.

Same density as ``GammaPoisson(concentration, concentration / mean)``:

    log P(k) = [lgamma(c + k) - lgamma(c)] - lgamma(k + 1) - c * log1p(m / c) + k * (log m - log(c + m))

Pyro's GammaPoisson evaluates ``c * log(rate) - (c + k) * log(1 + rate)`` and
``-log_beta(c, k + 1)``; both cancel catastrophically in float32 once c >> 1/m (rare features
with small dispersion), returning log-probabilities of exactly 0 and exploding gradients.
Here no term cancels: the rate terms use log1p, the lgamma difference uses a Stirling expansion
for c >= _STIRLING_MIN, and the mean enters directly (no rate = c / m division).
"""
from __future__ import annotations

import torch
from pyro.distributions import GammaPoisson, TorchDistribution
from torch.distributions import constraints
from torch.distributions.utils import broadcast_all

_STIRLING_MIN = 10.0


def _stirling_tail(z):
    zi = 1.0 / z
    zi2 = zi * zi
    return zi * (1.0 / 12 - zi2 * (1.0 / 360 - zi2 / 1260))


def lgamma_diff(c, k):
    """lgamma(c + k) - lgamma(c) for c > 0, k >= 0, without float32 cancellation at large c."""
    small = c < _STIRLING_MIN
    c_small = torch.where(small, c, torch.full_like(c, _STIRLING_MIN))
    c_big = torch.where(small, torch.full_like(c, _STIRLING_MIN), c)
    direct = torch.lgamma(c_small + k) - torch.lgamma(c_small)
    stirling = (k * torch.log(c_big) + (c_big + k - 0.5) * torch.log1p(k / c_big) - k
                + _stirling_tail(c_big + k) - _stirling_tail(c_big))
    return torch.where(small, direct, stirling)


class NegativeBinomialMeanConc(TorchDistribution):
    arg_constraints = {"mean_param": constraints.positive, "concentration": constraints.positive}
    support = constraints.nonnegative_integer

    def __init__(self, mean, concentration, validate_args=None):
        self.mean_param, self.concentration = broadcast_all(mean, concentration)
        super().__init__(self.mean_param.shape, validate_args=validate_args)

    @property
    def mean(self):
        return self.mean_param

    @property
    def variance(self):
        return self.mean_param + self.mean_param ** 2 / self.concentration

    def expand(self, batch_shape, _instance=None):
        new = self._get_checked_instance(NegativeBinomialMeanConc, _instance)
        batch_shape = torch.Size(batch_shape)
        new.mean_param = self.mean_param.expand(batch_shape)
        new.concentration = self.concentration.expand(batch_shape)
        super(NegativeBinomialMeanConc, new).__init__(batch_shape, validate_args=False)
        new._validate_args = self._validate_args
        return new

    def sample(self, sample_shape=torch.Size()):
        return GammaPoisson(self.concentration, self.concentration / self.mean_param).sample(
            sample_shape)

    def log_prob(self, value):
        if self._validate_args:
            self._validate_sample(value)
        c, m = self.concentration, self.mean_param
        return (lgamma_diff(c, value) - torch.lgamma(value + 1)
                - c * torch.log1p(m / c) + value * (torch.log(m) - torch.log(c + m)))
