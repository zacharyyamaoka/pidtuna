"""Hand presets: 2-9 small servos on a parametric palm-and-fingers MJCF, driven by ArmSim and tuned one joint at a time."""

from __future__ import annotations

from dataclasses import replace

import mujoco
import numpy as np
import pytest

from pidtuna.tune import cost, tune
from pidtuna.plants.hand_truths import HOME_RAD, PRESETS, hand, hand_sim, hand_xml
from pidtuna.plants.mujoco_arm import ArmSim
from pidtuna.types import Controller, Feedforward, Gains, Objective, Tape

HOLD_S = 2.0


def _hold_tapes(arm, duration_s: float = HOLD_S) -> dict[str, Tape]:
    return {servo.name: Tape(f"hold-{servo.name}", "hold", duration_s=duration_s) for servo in arm.joints}


def _sag_rad(traces) -> dict[str, float]:
    """Largest departure from the held target over the second half of a hold."""

    return {name: float(np.max(np.abs(trace.q[len(trace.q) // 2 :] - trace.q_target[len(trace.q) // 2 :]))) for name, trace in traces.items()}


@pytest.mark.parametrize("motors", sorted(PRESETS))
def test_each_preset_compiles_with_exactly_its_actuated_joints_and_a_tool_site(motors):
    arm, truths, path = hand(motors)
    assert path.name == f"hand_{motors}.xml" and path.exists()
    model = mujoco.MjModel.from_xml_path(str(path))
    assert model.njnt == model.nv == motors == len(arm.joints) == len(truths)
    assert [servo.name for servo in arm.joints] == [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, index) for index in range(motors)]
    assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tool") >= 0
    assert (model.geom_contype == 0).all() and (model.geom_conaffinity == 0).all()
    assert all(servo.axis == "rotary" and servo.command_rate_hz == 100.0 and servo.envelope.origin_rad == HOME_RAD for servo in arm.joints)
    assert path.read_text() == hand_xml(*PRESETS[motors])  # deterministic


def test_the_family_is_parametric_in_fingers_joints_length_and_mass():
    light = mujoco.MjModel.from_xml_string(hand_xml(4, 2, finger_length_m=0.06, segment_mass_kg=0.01))
    heavy = mujoco.MjModel.from_xml_string(hand_xml(4, 2, finger_length_m=0.12, segment_mass_kg=0.04))
    assert light.nv == heavy.nv == 8
    assert heavy.body_mass.sum() > light.body_mass.sum()
    with pytest.raises(ValueError):
        hand_xml(1, 1)
    with pytest.raises(ValueError):
        hand(4)


def test_holding_home_under_factory_gains_needs_the_feedforward():
    arm, truths, path = hand(9)
    held = _sag_rad(ArmSim(arm, truths, mjcf_path=path).run_arm(_hold_tapes(arm), {}))
    assert max(held.values()) < 1e-3, held
    # WHY frictionless truths for the sag: a joint's 0.02-0.06 N.m Coulomb band exceeds a finger's gravity torque, so with friction it
    # sticks where it stands; the band is what the tuner's feed-forward later fights, the sag is the links alone
    slick = {name: replace(truth, coulomb_nm=0.0, viscous_nm_s_rad=0.0) for name, truth in truths.items()}
    sagging = _sag_rad(ArmSim(arm, slick, mjcf_path=path, model_feedforward=False).run_arm(_hold_tapes(arm), {}))
    assert max(_sag_rad(ArmSim(arm, slick, mjcf_path=path).run_arm(_hold_tapes(arm), {})).values()) < 1e-3
    proximal = [name for name in sagging if name.endswith("_j0")]
    assert all(sagging[name] > 1e-3 for name in proximal), sagging


def test_a_waypoint_tape_on_one_proximal_joint_tracks_while_the_rest_hold():
    sim = hand_sim(9)
    arm = sim.arm
    servo = arm.joint("f1_j0")
    move = Tape("move", "waypoints", legs=((0.2, 0.5, 1.0), (0.0, 0.5, 1.0)), motion_class="step")
    tapes = {**_hold_tapes(arm, 3.0), servo.name: move}
    # WHY the factory gains are not the tracking controller: Coulomb / kp is about 1 rad, so the as-found joint sticks and never leaves home
    stuck = sim.run_arm(tapes, {})[servo.name]
    assert np.max(stuck.q) - HOME_RAD < 5e-3
    stiff = Controller(servo.gains.scaled(5.0, 5.0), Feedforward(coulomb_nm=sim.truths[servo.name].coulomb_nm))
    traces = sim.run_arm(tapes, {servo.name: stiff})
    moving = traces[servo.name]
    assert moving.complete and np.max(moving.q) > HOME_RAD + 0.15
    assert np.sqrt(np.mean((moving.q - moving.q_target) ** 2)) < 0.02
    for name, trace in traces.items():
        if name != servo.name:
            assert np.max(np.abs(trace.q - HOME_RAD)) < 5e-3, name


def test_a_short_tune_on_one_joint_of_the_three_motor_hand_improves_its_cost():
    sim = hand_sim(3)
    servo = sim.arm.joint("f0_j0")
    goal = Objective(repeats=1)
    result = tune(servo, sim.joint(servo.name, holds={}), goal, oracle=False)
    name = servo.name
    assert cost(result.after[name], result.before[name], goal) < cost(result.before[name], result.before[name], goal)


def test_identifying_from_a_stiff_analytic_seed_softens_until_the_command_rate_can_see_the_joint():
    """Factory gains never move a finger, so the tuner identifies at the analytic seed's gains instead - wn.dt ~3 at
    100 Hz commands, where the finger's inertia read 2.7x the model's. It must soften from there, as it does from as-found gains."""

    sim = hand_sim(3, gain_scale_range=(0.001, 1000.0))
    servo = sim.arm.joint("f0_j0")
    seed = Gains(kp=26.6, kd=0.0813)  # the analytic point examples/robots.py computes for this joint
    result = tune(servo, sim.joint(servo.name, holds={}), Objective(repeats=1), seed=seed, oracle=False)
    model = result.models[servo.name]
    assert "analytic seed's gains" in model.source, model.source
    assert 0.7 < model.inertia_kg_m2 / sim.model_inertia(servo.name) < 1.4, model


def test_the_analytic_start_stays_unless_the_search_beats_it_by_the_min_improvement():
    """On a finger the search's pick was 5 % better than the analytic start on the joint's own held-out tapes and
    5-12 % worse once every finger moved. The start is the incumbent: replaced only by a >= min_improvement held-out win."""

    from pidtuna import tapes as tape_math
    from pidtuna.tune import evaluate

    sim = hand_sim(3, gain_scale_range=(0.001, 1000.0))
    servo = sim.arm.joint("f0_j0")
    seed = Gains(kp=26.6, kd=0.0813)
    feedforward = Feedforward(coulomb_nm=0.042, viscous_nm_s_rad=0.0035)  # the description's friction, held fixed in every run
    goal = Objective(repeats=1)
    plant = sim.joint(servo.name, holds={})
    result = tune(servo, plant, goal, seed=seed, feedforward=feedforward, oracle=False)
    tuned = result.gains[servo.name]
    held = [tape_math.within_torque(tape, servo, result.models[servo.name]) for tape in tape_math.evaluation(servo, seed=1)]
    (before, _), (start, _), (after, _) = evaluate(plant, [Controller(gains, feedforward) for gains in (servo.gains, seed, tuned)], held, goal.repeats)
    from pidtuna import gains as gainlib

    low, high = goal.damping_band
    model = result.models[servo.name]
    if low - 1e-3 <= gainlib.bandwidth_of(seed, model)[1] <= high + 1e-3:
        assert cost(after, before, goal) <= cost(start, before, goal) * (1.0 + 1e-9)  # never below where it started
        if tuned != seed:
            assert cost(after, before, goal) <= (1.0 - goal.min_improvement) * cost(start, before, goal), result.notes
    else:
        # contract amendment 1: a start outside the objective's damping band is not an incumbent to fall back on - what comes back
        # obeys the band, even at a cost the out-of-band start beat
        assert tuned != seed and low - 1e-3 <= gainlib.bandwidth_of(tuned, model)[1] <= high + 1e-3, result.notes


def test_the_analytic_start_reads_the_description_not_the_hidden_truth():
    """Taking "datasheet" friction as 70 % of the hidden truth, doubling the hidden friction would move the analytic start (kp 26.56 ->
    28.79, Coulomb feed-forward 0.042 -> 0.084 N.m) before any tuning motion; a nominal model copying the hidden rotor armature
    would move kp 23.8 -> 39.1 when it doubles."""

    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("pid_examples", Path(__file__).resolve().parents[1] / "examples" / "robots.py")
    examples = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(examples)
    arm, truths, path = hand(3, gain_scale_range=(0.001, 1000.0))
    heavier = {name: replace(truth, coulomb_nm=2 * truth.coulomb_nm, viscous_nm_s_rad=2 * truth.viscous_nm_s_rad, armature_kg_m2=2 * truth.armature_kg_m2)
               for name, truth in truths.items()}
    sims = [ArmSim(arm, hidden, mjcf_path=path) for hidden in (truths, heavier)]
    for servo in arm.joints:
        assert sims[0].model_inertia(servo.name) == pytest.approx(sims[1].model_inertia(servo.name), rel=1e-12)
    starts = [examples.arm_seeds(sim, arm, Objective(repeats=1)) for sim in sims]
    seeds = [start[0] for start in starts]
    feedforwards = [examples.arm_feedforwards(sim, arm, start[2]) for sim, start in zip(sims, starts)]
    for name in seeds[0]:
        assert seeds[0][name].kp == pytest.approx(seeds[1][name].kp, rel=1e-6)
        assert seeds[0][name].kd == pytest.approx(seeds[1][name].kd, rel=1e-6)
        assert feedforwards[0][name] == feedforwards[1][name]


@pytest.mark.parametrize("joint", ["f2_j2", "f1_j1", pytest.param("f0_j2", marks=pytest.mark.xfail(reason="the fingertip at this fixed loop still reads J "
                                                                                       "-27 % (the tune's own loop reads +7 %)", strict=False))])
def test_a_finger_inertia_is_read_away_from_its_sticking(joint):
    """Round 9, against the sim's truth (hand_9, first description): fitted per tape with the TRUE gravity and friction removed, a finger's
    chirp still read J -62 % to +36 %; on rows faster than 0.3 rad/s it read -1 % to +18 %. The rows near a reversal, where MuJoCo's dry
    friction sticks, carry what the Coulomb term cannot. Over 30 finger joints the pooled fit went from a median |J error| of 8.4 % (p90
    15.8 %, worst 33 %) to 2.8 % (p90 7.4 %, worst 8.3 %) once every row whose derivative window comes under 0.3 rad/s is left out."""

    from pidtuna import tapes
    from pidtuna.identify import identify
    from pidtuna.oracle import true_model
    from pidtuna.plants.morphologies import case
    from pidtuna.types import Controller, Gains

    hand = case("hand_9", description_seed=0)
    servo, plant = hand.arm_plant.arm.joint(joint), hand.arm_plant.joint(joint, holds={})
    truth = true_model(plant).inertia_kg_m2
    wn = 0.2 * servo.command_rate_hz  # the identification loop the tune aims for, placed on the truth: this tests the fit, not the placement
    probe = Controller(Gains(truth * wn * wn, 2 * 0.8 * wn * truth), hand.feedforward[joint])
    traces = [plant.run(tape, probe) for tape in tapes.identification(servo)]
    model = identify(traces, sample_phase=0.0, min_speed_rad_s=0.075 * servo.envelope.max_speed_rad_s)
    assert abs(model.inertia_kg_m2 / truth - 1) < 0.05, model
