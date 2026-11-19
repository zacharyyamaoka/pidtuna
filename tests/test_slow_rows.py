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


@pytest.mark.parametrize("rows", [8, 10, 12, 13, 14, 40])
def test_a_run_cut_short_after_a_few_rows_is_refused_not_a_crash(rows):
    """A finger whose factory gains let it sag past its travel tripped the runner's guard after 8 rows of an identification tape; the
    moving-row mask, a 'same' convolution with a 13-row kernel, came back 13 long against 8 rows and identification raised a numpy
    broadcast error, killing the tune. A short run gives few rows: the fit falls back to the priors like any other refusal."""

    from pidtuna.identify import identify
    from pidtuna.types import Controller, Gains, PlantModel, Tape, Trace

    t = np.arange(rows) / 100.0
    q = 0.3 * t**2  # accelerating away (sagging), every row moving
    trace = Trace(tape=Tape("ident-fast", "waypoints", legs=((0.1, 0.2, 0.3),)), controller=Controller(Gains(0.02, 0.002)), t=t, q=q, qd=0.6 * t,
                  tau_nm=np.full(rows, 0.01), q_target=np.zeros(rows), qd_target=np.zeros(rows), tau_ff_nm=np.zeros(rows), torque_cap_nm=1.0,
                  reason="travel")  # fmt: skip
    priors = PlantModel(inertia_kg_m2=0.001, viscous_nm_s_rad=0.01, coulomb_nm=0.02, source="datasheet")
    model = identify([trace], priors=priors)
    assert model.source.startswith("prior")
