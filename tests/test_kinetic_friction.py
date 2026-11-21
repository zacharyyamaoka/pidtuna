"""A Stribeck joint's kinetic Coulomb is read above its hump, not as the intercept of a line drawn through it.

WHY (the lever against its truth - kinetic 0.6 N.m, breakaway 0.8 fading over 0.25 rad/s, viscous 0.06 - at pidtuna 74adaaf): the
identification's tau_c tanh(qd / band) + b qd is a line, and over the rows' speeds the friction they carry falls from 0.653 N.m at
0.33 rad/s to 0.634 at 0.55 and rises from there. The line through it read Coulomb 0.647 (+7.8 %, past the 5 % the truth test grants
identification) and viscous 0.006 (-90 %), and the linear-range budget the tune held, (cap - gravity over the reach - Coulomb) / span,
read 73.8 N.m/rad against the truth's 90.2. The truth's own rule (oracle.rules_on_truth) subtracts the kinetic Coulomb.
"""

from __future__ import annotations

import importlib
from dataclasses import replace

import pytest

from pidtuna import tune
from pidtuna.plants.morphologies import case
from pidtuna.plants.servo_sim import ServoSim
from test_admissible_on_truth import TRUTH_SLACK  # the slack the truth test grants identification, read from it so the two never drift

tune_module = importlib.import_module("pidtuna.tune")  # the module, not the function ``pidtuna.tune`` re-exports


@pytest.mark.parametrize("description_seed", (0, 1))
def test_a_stribeck_joints_kinetic_coulomb_is_read_above_its_hump(description_seed):
    lever = case("lever", description_seed=description_seed)
    truth = lever.plant.truth
    assert truth.static_nm > truth.coulomb_nm  # the premise: a breakaway excess that fades with speed (a Stribeck hump)
    tuning = tune(lever.servo, lever.plant, lever.objective, feedforward=lever.feedforward, seed=lever.seed, oracle=False)
    model = tuning.models["lever"]
    error = model.coulomb_nm / truth.coulomb_nm - 1.0
    print(f"seed {description_seed}: Coulomb {model.coulomb_nm:.4f} ({error:+.1%}) viscous {model.viscous_nm_s_rad:.4f} [{model.source}]")
    assert abs(error) <= 0.5 * TRUTH_SLACK, f"Coulomb {model.coulomb_nm:.4f} against the truth's kinetic {truth.coulomb_nm} ({error:+.1%})"
    # the viscous term the line traded away comes back with it (the regression read 0.005-0.006 for 0.06)
    assert model.viscous_nm_s_rad >= 0.5 * truth.viscous_nm_s_rad, model.viscous_nm_s_rad


def test_a_joint_whose_friction_only_rises_with_speed_keeps_the_regressions_friction():
    """The sibling path: the same lever with no breakaway excess (static = kinetic) has no hump, so the regression's Coulomb and viscous
    stand untouched."""

    from pidtuna.identify import kinetic_friction

    captured = []
    real = tune_module.identify

    def spy(traces, **kwargs):
        traces = list(traces)
        model = real(traces, **kwargs)
        if kwargs.get("intervals", True) and len(traces) > 1:
            captured.append((traces, kwargs, model))
        return model

    lever = case("lever", description_seed=0)
    plain = ServoSim(lever.servo, replace(lever.plant.truth, static_nm=None))
    tune_module.identify = spy
    try:
        tuning = tune(lever.servo, plain, lever.objective, feedforward=lever.feedforward, seed=lever.seed, oracle=False)
    finally:
        tune_module.identify = real
    traces, kwargs, fitted = captured[-1]
    same = kinetic_friction(traces, fitted, sample_phase=kwargs["sample_phase"], torque_delay_s=kwargs["torque_delay_s"],
                            min_speed_rad_s=kwargs["min_speed_rad_s"])  # fmt: skip
    assert same is fitted
    assert "Stribeck" not in tuning.models["lever"].source
    assert tuning.models["lever"].coulomb_nm == fitted.coulomb_nm
