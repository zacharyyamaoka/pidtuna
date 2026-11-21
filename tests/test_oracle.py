"""The oracle: a sim that knows its truth fills ``tuning.ideal`` with the closed form on the true model and a brute-force search's
best admissible PD; the search is callable on its own; a plant that hides its truth leaves ``ideal`` None."""

from __future__ import annotations

import math

import pytest

from pidtuna import Gains, Objective, PlantModel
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


def test_a_sim_fills_the_ideal_even_when_nothing_obeys_the_rules():
    """The demo lever under a caller's 0.25-2x gain range (kd at most 2x a token as-found kd) cannot reach the objective's damping band
    anywhere, so under contract amendment 1 nothing is admissible: the oracle still fills ``ideal`` - the closed form, every grid point
    considered - but has no search ideal to grade against (cost and regret NaN), rather than crowning gains the objective forbids."""

    from pidtuna import tune
    from pidtuna.plants.demo_joints import STOP_ALLOCATION_MRAD

    servo, truth = demo_joint("lever", gain_scale_range=(0.25, 2.0))
    tuning = tune(servo, ServoSim(servo, truth), Objective(stop_allocation_mrad=STOP_ALLOCATION_MRAD["lever"]), feedforward=None)
    ideal = tuning.ideal[servo.name]
    assert ideal.closed_form is not None and ideal.candidates > 3
    assert ideal.info["admissible"] == 0 and ideal.info["outside_rules"] > 0
    assert math.isnan(ideal.search_cost) and math.isnan(ideal.regret)
    assert tuning.log.find(stage="ideal", kind="result") and tuning.log.find(stage="ideal", kind="closed-form")


def test_a_plant_that_hides_its_truth_leaves_the_ideal_none(lever_nominal):
    _, _, tuning, _, _ = lever_nominal
    assert tuning.ideal is None


def test_the_search_is_callable_on_its_own():
    """On a guard wide enough to reach the objective's band, the search finds admissible gains, never worse than the closed form (a
    candidate that obeys every rule by construction, played too)."""

    servo, truth = demo_joint("lever", gain_scale_range=(0.25, 40.0))
    plant = ServoSim(servo, truth)
    closed, _ = closed_form_ideal(plant, servo, Objective())
    closed = gainlib.clip(closed, servo)
    result = search_ideal(servo, plant, Objective(repeats=1), feedforward=None, closed_form=closed)
    assert result.candidates > 3 and math.isfinite(result.search_cost) and gainlib.within(result.search, servo)
    if not result.info["closed_form_rejected"]:
        assert result.search_cost <= result.closed_form_cost * (1 + 1e-9)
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


def test_the_true_loop_carries_the_sims_own_noise_not_a_worst_case():
    """Contract amendment 1: the lever's true loop said 0.042 rad/s of velocity noise - the quantization worst case of a joint dithering a
    count every tick - where the sim adds 0.003 rad/s and a held joint sits still between counts. The count, the delay and the gearbox
    mode stay the truth's own."""

    plant, servo = _lever_plant()
    truth, loop = plant.truth, true_loop(plant, servo)
    assert loop.velocity_noise_rad_s == pytest.approx(truth.velocity_noise_rad_s)
    assert loop.position_quantum_rad == pytest.approx(2 * math.pi / truth.encoder_counts_per_output_rev)
    assert loop.delay_s == truth.measurement_delay_s and loop.structural_hz > 0
    _, info = closed_form_ideal(plant, servo, Objective())
    assert "damping" not in info["binding"]  # no longer a noise proxy capping kd


def test_the_damping_band_is_named_once_and_shared():
    """The refine's zetas and the oracle's admissible damping come from one place: ``Objective.damping_band``."""

    from pidtuna.tune import refine_zetas

    for ratio in (0.6, 0.8, 1.0):
        objective = Objective(damping_ratio=ratio)
        low, high = objective.damping_band
        assert low < ratio < high
        assert (min(refine_zetas(objective)), max(refine_zetas(objective))) == pytest.approx((low, high))
        assert ratio in refine_zetas(objective)


def test_the_search_ideal_obeys_the_objective_and_every_bound_on_the_truth():
    """Contract amendment 1: the ideal is the best PD the caller's rules allow - the tuner's gates, damping inside the objective's band,
    gain margin >= Objective.gain_margin on the true loop and every analytic bound on the true loop. The first oracle crowned gains at
    zeta 0.43 and at a gain margin of 0.85 that no tune under this objective may deliver."""

    from pidtuna.analytic import gain_margin, limits
    from pidtuna.plants.morphologies import case

    crab = case("crab_claw", description_seed=0)
    objective = Objective(repeats=1)
    closed, _ = closed_form_ideal(crab.plant, crab.servo, objective)
    result = search_ideal(crab.servo, crab.plant, objective, feedforward=crab.feedforward, closed_form=closed)
    model, loop = true_model(crab.plant), true_loop(crab.plant, crab.servo)
    _, zeta = gainlib.bandwidth_of(result.search, model)
    low, high = objective.damping_band
    assert low - 1e-6 <= zeta <= high + 1e-6
    assert gain_margin(model.inertia_kg_m2, model.viscous_nm_s_rad, result.search, loop, model.stiffness_nm_rad) >= objective.gain_margin
    assert all(limits(model, loop, result.search, margin=objective.gain_margin, min_damping=low).values())
    assert result.info["outside_rules"] > 0  # the grid still offers them; the rules refuse them


def test_an_arm_ideal_steps_down_until_the_coordinated_check_passes():
    """Contract amendment 1: an arm joint's ideal must pass the same coordinated check ``tune_arm`` applies, so a back-off the arm forces
    is not regret. Here joint a saturates with the whole arm moving above kp 50 and b is fine: a steps down its own admissible list
    (cheapest first, each step >= 5 % softer in wn) to the cheapest that passes; b keeps its per-joint ideal."""

    from pidtuna.oracle import step_down

    ranked = {"a": [(Gains(80.0, 1.0), 0.10, 40.0), (Gains(78.0, 1.0), 0.11, 39.5), (Gains(60.0, 1.0), 0.20, 34.0), (Gains(45.0, 1.0), 0.30, 30.0),
                    (Gains(30.0, 1.0), 0.50, 24.0)],
              "b": [(Gains(10.0, 0.1), 0.05, 20.0), (Gains(8.0, 0.1), 0.07, 18.0)]}  # fmt: skip
    seen = []

    def assess(choice):
        seen.append(dict(choice))
        offenders = ["a"] if choice["a"].kp > 50 else []
        return offenders, offenders, None

    index, history, resolved = step_down(ranked, assess)
    assert resolved and ranked["a"][index["a"]][0].kp == 45.0 and index["b"] == 0
    assert [choice["a"].kp for choice in seen] == [80.0, 60.0, 45.0]  # 78 is not 5 % softer than 80: skipped
    never = step_down(ranked, lambda choice: (["a"], ["a"], None))
    assert not never[2] and ranked["a"][never[0]["a"]][0].kp == 30.0  # nothing softer left: it stops, unresolved


class _TwoAxes:
    """Two independent ServoSim axes behind the ArmPlant seam (no MuJoCo): fast, and each joint knows its truth."""

    def __init__(self, arm, truths):
        self.arm, self.truths = arm, truths

    def joint(self, name, *, holds=None):
        return ServoSim(self.arm.joint(name), self.truths[name])

    def run_arm(self, tapes_by_joint, controllers):
        return {name: ServoSim(self.arm.joint(name), self.truths[name]).run(tape, controllers.get(name) or self.arm.joint(name).as_found)
                for name, tape in tapes_by_joint.items()}  # fmt: skip


def test_tune_arm_grades_each_joint_against_an_ideal_that_passed_the_arm_check(monkeypatch):
    """The arm oracle runs the coordinated check on the joints' ideals together (``oracle.coordinated_ideals``), and every joint's ideal
    says how that went."""

    from pidtuna import oracle as oracle_module
    from pidtuna.arm import tune_arm
    from pidtuna.plants.servo_sim import Truth
    from pidtuna.types import Arm, Envelope, Servo

    calls = []
    real = oracle_module.coordinated_ideals
    monkeypatch.setattr(oracle_module, "coordinated_ideals", lambda *args, **kwargs: calls.append(args) or real(*args, **kwargs))
    axis = lambda name: Servo(name=name, gains=Gains(kp=2.0, kd=0.2), envelope=Envelope(travel_rad=0.3, max_speed_rad_s=1.0, max_torque_nm=5.0, origin_rad=0.0,
                              gain_scale_range=(0.05, 20.0)), torque_limit_nm=5.0)  # fmt: skip
    truth = Truth(inertia_kg_m2=0.02, viscous_nm_s_rad=0.05, coulomb_nm=0.05, torque_bandwidth_hz=800.0, velocity_noise_rad_s=0.002)
    arm = Arm(name="two axes", joints=(axis("a"), axis("b")))
    result = tune_arm(_TwoAxes(arm, {"a": truth, "b": truth}), Objective(repeats=1), oracle=True)
    assert calls and set(result.ideal) == {"a", "b"}
    assert all("arm_check" in ideal.info for ideal in result.ideal.values())
    assert result.log.find(stage="ideal", kind="arm check")


def test_the_lever_linear_range_takes_gravity_over_the_travel_and_the_backlash():
    """Round 3: the lever's closed form (kp 470, its linear-range bound) saturated 26-28 % of the true plant's rows even under the TRUE
    model's feed-forward. The bound took gravity at the origin (0.99 N.m) where the tapes reach 2.04 N.m, and had no backlash (1 mrad
    in the gearbox). The true loop now carries both, and the bound uses them."""

    import numpy as np

    from pidtuna.analytic import linear_range_budget as linear_range_kp

    plant, servo = _lever_plant()
    truth, loop, model = plant.truth, true_loop(plant, servo), true_model(plant)
    assert loop.backlash_rad == pytest.approx(truth.backlash_rad) and loop.origin_rad == servo.envelope.origin_rad
    reach = 0.95 * servo.envelope.travel_rad
    q = np.linspace(servo.envelope.origin_rad - reach, servo.envelope.origin_rad + reach, 401)
    worst = float(np.max(np.abs(truth.gravity_sin_nm * np.sin(q) + truth.gravity_cos_nm * np.cos(q))))
    expected = (3.0 - worst - truth.coulomb_nm) / (0.01 * servo.envelope.travel_rad + truth.backlash_rad)
    assert linear_range_kp(model, loop) == pytest.approx(expected, rel=0.01)


def test_the_linear_range_counts_the_derivative_push_too():
    """Round 3, the lever again: with gravity over the travel and the backlash in, the closed form (kp 90, kd 5.3) still saturated 6.6 %
    of the true plant's rows - every saturated row in motion, at 3-9 mrad of error - while kp 90 with kd 3.0 saturated 2.2 %. An error
    relaxing at the loop's bandwidth also moves at wn x its size, so the PD's whole push (kp + kd wn) x the span must fit the headroom."""

    from pidtuna.analytic import limits, linear_range_budget

    plant, servo = _lever_plant()
    model, loop = true_model(plant), true_loop(plant, servo)
    budget = linear_range_budget(model, loop)
    gains = Gains(0.95 * budget, 5.3)  # kp alone inside the budget; kd x wn pushes it past
    assert not limits(model, loop, gains, margin=2.0)["linear range"]
    wn = gainlib.bandwidth_of(gains, model)[0]
    small = Gains(0.3 * budget, 0.1)
    assert limits(model, loop, small, margin=2.0)["linear range"] == (small.kp + small.kd * gainlib.bandwidth_of(small, model)[0] <= budget)
    assert gains.kp + gains.kd * wn > budget


def test_an_arm_joints_true_loop_takes_the_gravity_the_true_robot_holds_over_the_travel():
    """The five-bar's J2. Round 3: the true loop modelled its gravity as a pendulum through home (3.86 N.m at most over the reach), but a
    closed chain's load climbs toward one end - the load the bound takes is over the reach. Round 5: the constrained projection of the
    bias force (the other actuated joint locked) read 6.69 N.m there, yet the true robot, brought to each pose from below and from
    above, holds 5.27 N.m at most (soft loop closures and passive-joint friction the projection does not carry; at home it holds 3.16
    N.m where the projection says 3.86). A closed chain's true load is what its joint is measured to hold, over the reach."""

    from pidtuna.plants.morphologies import case

    sim = case("five_bar", description_seed=0).arm_plant
    servo = sim.arm.joint("joint_j2")
    reach = 0.95 * servo.envelope.travel_rad
    held = sim.true_held_gravity(servo.name, reach)
    loop = true_loop(sim.joint(servo.name), servo)
    assert loop.origin_rad is None and abs(loop.gravity_load_nm) == pytest.approx(held)
    pendulum = sim.true_joint_model(servo.name).gravity_nm
    assert pendulum < held < sim.true_gravity_over(servo.name, reach)  # more than at home, less than the projection says


def test_every_arm_joint_gets_a_closed_form_cost_on_the_truth():
    """Contract amendment 2 grades a multi-joint joint against tuned_cost / closed_form_cost - 1 as well as its regret, so the closed form's
    cost on the TRUE plant must be there for every arm joint (its gains play beside the search's, whichever side of the rules they fall)."""

    import math

    from pidtuna import tune_arm
    from pidtuna.plants.morphologies import case

    arm = case("rr_arm", description_seed=0)
    tuning = tune_arm(arm.arm_plant, arm.objective, feedforward=arm.feedforward, seeds=arm.seed, oracle=True)
    assert set(tuning.ideal) == {servo.name for servo in arm.arm_plant.arm.joints}
    for joint, ideal in tuning.ideal.items():
        assert ideal.closed_form is not None and ideal.closed_form_cost is not None and math.isfinite(ideal.closed_form_cost), (joint, ideal.closed_form_cost)
