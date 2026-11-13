"""Identification on slow rows: a 50 Hz runner's log must still give velocities (the derivative window widens to its fit's samples)."""

import numpy as np
import pytest

from pidtuna.identify import smooth_derivatives


@pytest.mark.parametrize("rate_hz", [50.0, 100.0, 1000.0])
def test_smooth_derivatives_recover_a_sine_at_slow_rates(rate_hz):
    t = np.arange(0.0, 2.0, 1.0 / rate_hz)
    q = 0.5 * np.sin(2 * np.pi * 1.0 * t)
    qd, _ = smooth_derivatives(t, q)
    middle = slice(len(t) // 4, 3 * len(t) // 4)
    assert np.max(np.abs(qd[middle] - np.pi * np.cos(2 * np.pi * t[middle]))) < 0.05 * np.pi
