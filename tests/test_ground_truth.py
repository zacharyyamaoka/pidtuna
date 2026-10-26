"""The tuner's equations against a simulated joint whose truth is known (examples/validate.py runs the full set)."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))

from validate import analytic_limit, curve_mismatch, frictionless, free_response_roots, ideal, sim_limit, step_response  # noqa: E402

from pidtuna import gains as gainlib  # noqa: E402
from pidtuna.plants.demo_joints import demo_joint  # noqa: E402
from pidtuna.plants.servo_sim import Truth  # noqa: E402
from pidtuna.types import Envelope, Gains, PlantModel, Servo  # noqa: E402


def _joint(name: str):
    """The lever, plus two illustrative joints (round numbers) that span the regimes: a light geared joint on the lever's servo, and a
    direct drive on a slow 100 Hz current loop."""

    servo, truth = demo_joint("lever")
    if name == "lever":
        return servo, truth
    if name == "light":
        return replace(servo, name="light"), replace(truth, inertia_kg_m2=0.005, viscous_nm_s_rad=0.12, gravity_sin_nm=0.05,
                                                        link_inertia_fraction=1 - 0.002 / 0.005, backlash_rad=0.0005)
    direct = Servo("direct", Gains.from_moteus(20.0, 0.3), Envelope(travel_rad=0.5, max_speed_rad_s=5.0, max_torque_nm=1.5, origin_rad=0.0), 1.5, gear_ratio=1.0)
    return direct, Truth(inertia_kg_m2=0.002, viscous_nm_s_rad=0.001, coulomb_nm=0.03, static_nm=0.04, gravity_sin_nm=0.1, torque_bandwidth_hz=100.0,
                         encoder_counts_per_output_rev=16384.0, velocity_noise_rad_s=0.01)  # fmt: skip


def _design(name: str, zeta: float):
    servo, truth = _joint(name)
    model = PlantModel(truth.inertia_kg_m2, truth.viscous_nm_s_rad, 0.0)
    wn = gainlib.bandwidth_of(servo.gains, model)[0]
    return servo, truth, wn, gainlib.closed_form(model, wn=wn, zeta=zeta)


def test_closed_form_gains_give_the_designed_closed_loop_on_an_ideal_joint():
    for name in ("light", "lever", "direct"):
        servo, truth, wn, gains = _design(name, 0.8)
        t, error = step_response(servo, ideal(truth), gains)
        measured_wn, measured_zeta = free_response_roots(t, error, wn_guess=wn)
        assert abs(measured_wn / wn - 1) < 0.02 and abs(measured_zeta - 0.8) < 0.02
        assert curve_mismatch(t, error, inertia=truth.inertia_kg_m2, viscous=truth.viscous_nm_s_rad, gains=gains) < 0.01


def test_the_equation_predicts_the_as_built_joint_within_ten_percent():
    # gearbox, backlash, current loop, delay, quantized velocity: the closed form ignores them all, and still holds this well
    for name in ("light", "lever", "direct"):
        servo, truth, wn, gains = _design(name, 0.8)
        t, error = step_response(servo, frictionless(truth), gains)
        assert curve_mismatch(t, error, inertia=truth.inertia_kg_m2, viscous=truth.viscous_nm_s_rad, gains=gains) < 0.10


def test_the_ruler_fails_when_the_gains_are_wrong():
    # mutation of the claim: double kp behind the equation's back - the measured curve must no longer match the prediction
    servo, truth, wn, gains = _design("lever", 0.8)
    t, error = step_response(servo, ideal(truth), Gains(2 * gains.kp, gains.kd))
    assert curve_mismatch(t, error, inertia=truth.inertia_kg_m2, viscous=truth.viscous_nm_s_rad, gains=gains) > 0.10


def test_the_analytic_stability_limit_is_conservative():
    analytic = analytic_limit(0.002)
    simulated = sim_limit(0.002, analytic)
    assert analytic <= simulated <= 1.3 * analytic
