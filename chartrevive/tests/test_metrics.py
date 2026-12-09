"""Metric sanity checks, including degenerate single-point series."""

from __future__ import annotations

import math

import numpy as np

from chartrevive.eval.metrics import nrmse


def test_nrmse_regular_series() -> None:
    assert math.isclose(nrmse(np.array([0.0, 10.0]), np.array([1.0, 9.0])), 0.1)


def test_nrmse_single_point_is_undefined_not_huge() -> None:
    value = nrmse(np.array([50.0]), np.array([40.0]))
    assert math.isnan(value)


def test_nrmse_near_constant_is_undefined() -> None:
    value = nrmse(np.array([1.0, 1.0 + 1e-12]), np.array([2.0, 2.0]))
    assert math.isnan(value)
