"""The oracle cases: every morphology builds from a seeded WRONG description, no relative gain range hides the closed-form ideal, and
the description - not the hidden truth - is what the analytic start and the feed-forward come from."""

from __future__ import annotations

import math

import pytest

from pidtuna import gains as gainlib
from pidtuna.oracle import closed_form_ideal, true_model
from pidtuna.plants.morphologies import FRICTION_ERROR, INERTIA_ERROR, MORPHOLOGIES, SINGLE, case, errors

ARMS = tuple(name for name in MORPHOLOGIES if name not in SINGLE)


def _joints(morphology):
    if morphology.arm_plant is None:
        return [(morphology.servo, morphology.plant)]
    return [(servo, morphology.arm_plant.joint(servo.name, holds={})) for servo in morphology.arm_plant.arm.joints]


@pytest.mark.parametrize("name", MORPHOLOGIES)
def test_every_morphology_is_described_wrongly_and_its_ideal_is_reachable(name):
    for description_seed in (0, 1):
        morphology = case(name, description_seed=description_seed)
        joints = _joints(morphology)
        assert morphology.dof == len(joints) and set(morphology.inertia_ratio) == {servo.name for servo, _ in joints}
        assert morphology.exact_closed_form == (morphology.dof == 1)
        assert max(max(ratio, 1 / ratio) for ratio in morphology.inertia_ratio.values()) >= INERTIA_ERROR[0] - 1e-9
        for servo, plant in joints:
            described, truth = morphology.described[servo.name], true_model(plant)
            # the ratio is what the description says over what the plant is, and it is the drawn factor
            assert morphology.inertia_ratio[servo.name] == pytest.approx(described.inertia_kg_m2 / truth.inertia_kg_m2, rel=1e-6)
            assert morphology.inertia_ratio[servo.name] == pytest.approx(errors(name, servo.name, description_seed)["inertia"], rel=1e-6)
            assert INERTIA_ERROR[0] - 1e-9 <= max(morphology.inertia_ratio[servo.name], 1 / morphology.inertia_ratio[servo.name]) <= INERTIA_ERROR[1] + 1e-9
            ideal, _ = closed_form_ideal(plant, servo, morphology.objective)
            assert servo.envelope.gain_scale_range is None and servo.envelope.kd_range is None, (name, servo.name)  # no uncited range
            assert gainlib.within(ideal, servo), (name, servo.name)  # the ideal is reachable
            assert gainlib.within(servo.gains, servo)  # and the factory gains still play
            seed = morphology.seed if morphology.arm_plant is None else morphology.seed[servo.name]
            assert seed.kp > 0 and math.isfinite(seed.kd)


def test_a_description_seed_is_a_description():
    """The same seed is the same description; another seed is another one. Friction is off x0-2, inertia x0.5-0.8 or x1.25-2."""

    first, again, other = (case("lever", description_seed=seed) for seed in (0, 0, 1))
    assert first.seed == again.seed and first.inertia_ratio == again.inertia_ratio
    assert first.seed != other.seed
    for seed in range(40):
        factors = errors("rr_arm", "elbow", seed)
        assert FRICTION_ERROR[0] <= factors["friction"] <= FRICTION_ERROR[1]
        assert INERTIA_ERROR[0] <= max(factors["inertia"], 1 / factors["inertia"]) <= INERTIA_ERROR[1]


def test_the_start_and_the_feed_forward_come_from_the_description_not_the_truth():
    """The lever's analytic start and nominal feed-forward follow the description's inertia and friction: halving the truth's friction
    (with the description held) changes neither."""

    from dataclasses import replace

    from pidtuna.analytic import analytic_controller
    from pidtuna.plants import morphologies

    lever = case("lever", description_seed=0)
    described = lever.described["lever"]
    assert lever.feedforward.inertia_kg_m2 == pytest.approx(described.inertia_kg_m2)
    assert lever.feedforward.coulomb_nm == pytest.approx(described.coulomb_nm)
    _, truth, structural, _, _ = morphologies._single_truth("lever")
    softer = replace(truth, coulomb_nm=0.5 * truth.coulomb_nm)
    loop = morphologies.configured_loop(softer, lever.servo, described, structural_hz=structural)
    assert analytic_controller(described, loop, lever.objective)[0] == lever.seed


@pytest.mark.parametrize("name", ARMS)
def test_an_arm_box_adds_only_what_the_robot_model_does_not_feed(name):
    morphology = case(name, description_seed=0)
    for servo in morphology.arm_plant.arm.joints:
        feedforward = morphology.feedforward[servo.name]
        terms = morphology.arm_plant.joint(servo.name, holds={}).feedforward_terms
        if "inertia" not in terms:  # the nominal model feeds inertia and gravity one level up
            assert feedforward.inertia_kg_m2 == 0 and feedforward.gravity_sin_nm == 0 and feedforward.gravity_cos_nm == 0
        else:  # a closed chain: the box carries all four, from the description
            assert feedforward.inertia_kg_m2 == pytest.approx(morphology.described[servo.name].inertia_kg_m2)


def test_the_gallery_grades_exactly_as_the_acceptance_test_does(monkeypatch):
    """examples/robots.py's table mirrors the ruler: regret <= 0.15 on every joint, and on a one-joint plant kp and kd each within 20 % of
    the closed form (pytest.approx's rel: |got - want| <= 0.2 |want|)."""

    import importlib.util
    from pathlib import Path

    from pidtuna.types import Gains, IdealResult, Tuning
    from pidtuna.log import TuningLog

    spec = importlib.util.spec_from_file_location("pid_examples", Path(__file__).resolve().parents[1] / "examples" / "robots.py")
    examples = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(examples)
    monkeypatch.setattr(examples, "closed_form_box", lambda *args, **kwargs: None)  # no sims here: the box is evidence, not the verdict
    lever = case("lever", description_seed=0)
    closed = closed_form_ideal(lever.plant, lever.servo, lever.objective)[0]

    def graded(kp_scale: float, kd_scale: float, regret: float) -> bool:
        ideal = IdealResult(closed_form=closed, search=closed, search_cost=1.0, tuned_cost=1.0 + regret, regret=regret, closed_form_cost=1.0)
        tuning = Tuning(gains={"lever": Gains(closed.kp * kp_scale, closed.kd * kd_scale)}, before={}, after={}, ideal={"lever": ideal}, log=TuningLog())
        return examples.grade(lever, tuning)["pass"]

    assert graded(1.19, 0.81, 0.149)
    assert not graded(1.0, 1.0, 0.151)
    assert not graded(1.21, 1.0, 0.0) and not graded(1.0, 0.79, 0.0)


def test_gravity_over_the_reach_is_read_from_paired_passes_not_extrapolated():
    """The lever under description seed 1: the joint-wide least squares read gravity 4.33 N.m (truth 4.0) because an inertia
    feed-forward makes the tracked motion's acceleration and position collinear, and the linear-range budget lost 40 % to it. The
    up and down passes over the same positions cancel Coulomb; their mean, inertia and viscous removed, is gravity at those positions."""

    from pidtuna import tapes
    from pidtuna.identify import gravity_from_passes, identify
    from pidtuna.types import Controller

    lever = case("lever", description_seed=1)
    traces = [lever.plant.run(tape, Controller(lever.servo.gains, lever.feedforward)) for tape in tapes.identification(lever.servo)]
    fitted = identify(traces, sample_phase=0.0)
    origin, reach = lever.servo.envelope.origin_rad, 0.95 * lever.servo.envelope.travel_rad

    def worst(model) -> float:
        return max(abs(model.gravity_sin_nm * math.sin(q) + model.gravity_cos_nm * math.cos(q)) for q in (origin - reach, origin + reach))

    truth = worst(lever.plant.truth)
    assert worst(fitted) / truth - 1 > 0.03  # the bias this fixes (the joint-wide fit, unchanged)
    passes = gravity_from_passes(traces, fitted, sample_phase=0.0)
    assert abs(worst(passes) / truth - 1) < 0.02
    assert passes.inertia_kg_m2 == fitted.inertia_kg_m2 and "gravity from paired passes" in passes.source
