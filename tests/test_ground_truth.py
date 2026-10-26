"""The tuner's equations against a simulated joint whose truth is known (examples/validate.py runs the full set)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))

from validate import analytic_limit, curve_mismatch, frictionless, free_response_roots, ideal, sim_limit, step_response  # noqa: E402

from pidtuna import gains as gainlib  # noqa: E402
from pidtuna.plants.demo_joints import demo_joint  # noqa: E402
from pidtuna.types import Gains, PlantModel  # noqa: E402


def _design(name: str, zeta: float):
    servo, truth = demo_joint(name)
    model = PlantModel(truth.inertia_kg_m2, truth.viscous_nm_s_rad, 0.0)
    wn = gainlib.bandwidth_of(servo.gains, model)[0]
    return servo, truth, wn, gainlib.closed_form(model, wn=wn, zeta=zeta)


def test_closed_form_gains_give_the_designed_closed_loop_on_an_ideal_joint():
    for name in ("geared", "lever", "direct_drive"):
        servo, truth, wn, gains = _design(name, 0.8)
        t, error = step_response(servo, ideal(truth), gains)
        measured_wn, measured_zeta = free_response_roots(t, error, wn_guess=wn)
        assert abs(measured_wn / wn - 1) < 0.02 and abs(measured_zeta - 0.8) < 0.02
        assert curve_mismatch(t, error, inertia=truth.inertia_kg_m2, viscous=truth.viscous_nm_s_rad, gains=gains) < 0.01


def test_the_equation_predicts_the_as_built_joint_within_ten_percent():
    # gearbox, backlash, current loop, delay, quantized velocity: the closed form ignores them all, and still holds this well
    for name in ("geared", "geared_load", "pendulum"):
        servo, truth, wn, gains = _design(name, 0.8)
        t, error = step_response(servo, frictionless(truth), gains)
        assert curve_mismatch(t, error, inertia=truth.inertia_kg_m2, viscous=truth.viscous_nm_s_rad, gains=gains) < 0.10


def test_the_ruler_fails_when_the_gains_are_wrong():
    # mutation of the claim: double kp behind the equation's back - the measured curve must no longer match the prediction
    servo, truth, wn, gains = _design("geared", 0.8)
    t, error = step_response(servo, ideal(truth), Gains(2 * gains.kp, gains.kd))
    assert curve_mismatch(t, error, inertia=truth.inertia_kg_m2, viscous=truth.viscous_nm_s_rad, gains=gains) > 0.10


def test_the_analytic_stability_limit_is_conservative():
    analytic = analytic_limit(0.002)
    simulated = sim_limit(0.002, analytic)
    assert analytic <= simulated <= 1.3 * analytic
