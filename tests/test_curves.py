"""Nelson-Siegel limits, written from the closed-form load factors."""

from __future__ import annotations

import math

import numpy as np
import pytest

from yubival.data.curves import nelson_siegel


def test_short_tenor_limit_is_beta0_plus_beta1() -> None:
    got = nelson_siegel(np.array([0.0]), 0.02, -0.01, 0.005, 2.0)
    assert float(got[0]) == pytest.approx(0.01, abs=1e-15)


def test_value_at_tau_matches_the_load_factors() -> None:
    # x = tenor / tau = 1. factor = (1 - e^{-1}) / 1, decay = e^{-1}.
    tau = 2.0
    factor = (1.0 - math.exp(-1.0)) / 1.0
    decay = math.exp(-1.0)
    expected = 0.02 + (-0.01) * factor + 0.005 * (factor - decay)
    got = nelson_siegel(np.array([tau]), 0.02, -0.01, 0.005, tau)
    assert float(got[0]) == pytest.approx(expected, abs=1e-15)


def test_vector_betas_broadcast_against_a_tenor_vector() -> None:
    tenor = np.array([0.0, 2.0])
    beta0 = np.array([0.01, 0.02])
    got = nelson_siegel(tenor, beta0, 0.0, 0.0, 2.0)
    assert got.shape == (2,)
    assert float(got[0]) == pytest.approx(0.01)
    assert float(got[1]) == pytest.approx(0.02)
