"""The oracle: a sim that knows its truth fills ``tuning.ideal`` with the closed form on the true model and a brute-force search's
best admissible PD; the search is callable on its own; a plant that hides its truth leaves ``ideal`` None."""

from __future__ import annotations

import math

import pytest

from pidtuna import Objective, PlantModel
from pidtuna import gains as gainlib
from pidtuna.analytic import analytic_controller
from pidtuna.oracle import closed_form_ideal, search_ideal, true_loop, true_model
from pidtuna.plants.demo_joints import demo_joint
from pidtuna.plants.servo_sim import ServoSim


def test_the_closed_form_subtracts_a_spring_and_inverts_exactly():
    """kp = J wn^2 - k, kd = 2 zeta wn J - b: a mass on a spring needs less kp for the same bandwidth."""

    spring = PlantModel(inertia_kg_m2=0.1, viscous_nm_s_rad=0.2, coulomb_nm=0.0, stiffness_nm_rad=4.0)
    gains = gainlib.closed_form(spring, wn=10.0, zeta=0.8)
    assert gains.kp == pytest.approx(0.1 * 100 - 4.0) and gains.kd == pytest.approx(2 * 0.8 * 10 * 0.1 - 0.2)
    wn, zeta = gainlib.bandwidth_of(gains, spring)
    assert wn == pytest.approx(10.0) and zeta == pytest.approx(0.8)
    # below sqrt(k / J) the spring alone is faster: the analytic stage never asks for a negative kp
    analytic, info = analytic_controller(spring, _loop(), Objective())
    assert analytic.kp >= 0 and info["wn"] > math.sqrt(4.0 / 0.1)


def _lever_plant():
    servo, truth = demo_joint("lever")
    return ServoSim(servo, truth), servo


def _loop():
    plant, servo = _lever_plant()
    return true_loop(plant, servo)


def test_the_true_lever_model_carries_its_gravity_as_a_spring():
    plant, servo = _lever_plant()
    model = true_model(plant)
    assert model.inertia_kg_m2 == plant.truth.inertia_kg_m2
    assert model.stiffness_nm_rad == pytest.approx(plant.truth.gravity_sin_nm * math.cos(servo.envelope.origin_rad))
    gains, info = closed_form_ideal(plant, servo, Objective())
    assert (gains.kp, gains.kd) == pytest.approx((info["kp"], info["kd"]))
    assert gains.kp > 0 and info["binding"]


def test_a_sim_fills_the_ideal_and_the_search_is_never_worse_than_the_tune(lever_none):
    servo, _, tuning = lever_none
    ideal = tuning.ideal[servo.name]
    assert ideal.closed_form is not None and ideal.candidates > 3
    assert gainlib.within(ideal.search, servo)  # admissible includes the session's guard
    assert ideal.search_cost <= ideal.tuned_cost * (1 + 1e-9) and ideal.regret >= -1e-9
    assert ideal.tuned_cost == pytest.approx(ideal.search_cost * (1 + ideal.regret))
    assert tuning.log.find(stage="ideal", kind="result") and tuning.log.find(stage="ideal", kind="candidate")


def test_a_plant_that_hides_its_truth_leaves_the_ideal_none(lever_nominal):
    _, _, tuning, _, _ = lever_nominal
    assert tuning.ideal is None


def test_the_search_is_callable_on_its_own():
    plant, servo = _lever_plant()
    result = search_ideal(servo, plant, Objective(repeats=1), feedforward=None)
    assert result.candidates > 3 and math.isfinite(result.search_cost) and gainlib.within(result.search, servo)
    assert result.search_cost <= 2.0 + 1e-9  # never worse than the as-found gains (cost 2 against themselves), which are a candidate
    assert math.isnan(result.regret)  # no tuned gains given: no regret to report
    with pytest.raises(ValueError, match="truth"):
        search_ideal(servo, _Hidden(plant), Objective(repeats=1), feedforward=None)


class _Hidden:
    def __init__(self, plant):
        self.servo, self._plant = plant.servo, plant

    def run(self, tape, controller):
        return self._plant.run(tape, controller)


def test_the_true_model_carries_a_real_spring_too():
    """A mass on a spring: the truth's spring adds to the closed form's k (kp = J wn^2 - k), beside any gravity stiffness."""

    from dataclasses import replace

    plant, servo = _lever_plant()
    sprung = ServoSim(servo, replace(plant.truth, spring_nm_rad=2.5))
    gravity = plant.truth.gravity_sin_nm * math.cos(servo.envelope.origin_rad)
    assert true_model(sprung).stiffness_nm_rad == pytest.approx(2.5 + gravity)
    # a spring whose rest is off the origin loads the joint there: the loop's gravity load carries it
    offset = ServoSim(servo, replace(plant.truth, spring_nm_rad=2.5, spring_rest_rad=servo.envelope.origin_rad - 0.1))
    assert true_loop(offset, servo).gravity_load_nm == pytest.approx(true_loop(plant, servo).gravity_load_nm + 2.5 * 0.1)


def test_an_as_found_that_cannot_finish_is_never_the_search_ideal():
    """A finger whose factory gains let it sag past its travel scored stop p90 NaN; that as-found row sat first among the search's rows,
    every comparison with NaN is False, and min() returned it - an 'ideal' with cost NaN, so no regret could be graded. A run that did
    not finish with stop evidence is not admissible, and a NaN cost never wins."""

    from pidtuna.types import Envelope, Gains, Servo
    from pidtuna.plants.servo_sim import Truth

    servo = Servo("sag", Gains(0.02, 0.002), Envelope(travel_rad=0.3, max_speed_rad_s=3.0, max_torque_nm=1.5, origin_rad=0.0, gain_scale_range=(0.5, 5000.0)), 1.5)
    truth = Truth(inertia_kg_m2=0.005, viscous_nm_s_rad=0.12, coulomb_nm=0.1, static_nm=0.12, gravity_cos_nm=0.3, torque_bandwidth_hz=800.0,
                  velocity_noise_rad_s=0.003)  # fmt: skip
    plant = ServoSim(servo, truth)
    closed, _ = closed_form_ideal(plant, servo, Objective())
    result = search_ideal(servo, plant, Objective(repeats=1), feedforward=None, closed_form=closed)
    assert result.search != servo.gains
    assert math.isfinite(result.search_cost) and result.search_score.complete and result.search_score.stops > 0
