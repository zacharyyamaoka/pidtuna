"""ArmSim: the nominal model feeds the links forward, the payload is its blind spot, one joint tunes while the rest hold."""

from __future__ import annotations

import math
import pickle
import time
from dataclasses import replace

import mujoco
import numpy as np
import pytest

from pidtuna import tapes
from pidtuna.plants.arm_truths import FIXTURE, HOME_RAD, JOINTS, ur5e_arm
from pidtuna.plants.mujoco_arm import ArmSim, JointTruth
from pidtuna.types import Controller, Gains, Tape

HOLD_S = 2.0
GRAVITY_LOADED = ("shoulder_lift_joint", "elbow_joint", "wrist_1_joint")


def _hold_tapes(duration_s: float = HOLD_S, joints=JOINTS) -> dict[str, Tape]:
    return {name: Tape(f"hold-{name}", "hold", duration_s=duration_s) for name in joints}


def _final_error_rad(sim: ArmSim, tapes_by_joint=None, controllers=None) -> dict[str, float]:
    """Mean error over the last 0.2 s of a hold."""

    traces = sim.run_arm(tapes_by_joint or _hold_tapes(), controllers or {})
    return {name: float(np.mean(trace.q[-20:] - trace.q_target[-20:])) for name, trace in traces.items()}


def _frictionless(truths: dict[str, JointTruth]) -> dict[str, JointTruth]:
    return {name: replace(truth, coulomb_nm=0.0, viscous_nm_s_rad=0.0) for name, truth in truths.items()}


@pytest.fixture(scope="module")
def ur5e():
    return ur5e_arm()


def test_home_pose_and_as_found_gains(ur5e):
    arm, _, path = ur5e
    assert path == FIXTURE and path.exists()
    assert list(arm.home.values()) == list(HOME_RAD)
    assert [servo.name for servo in arm.joints] == list(JOINTS)
    assert [servo.torque_limit_nm for servo in arm.joints] == [150, 150, 150, 28, 28, 28]
    for servo in arm.joints:  # wn 15 rad/s, zeta 0.5 on its own inertia: kd / kp = 2 zeta / wn
        assert servo.gains.kd / servo.gains.kp == pytest.approx(2 * 0.5 / 15.0, rel=0.01)


def test_nominal_feedforward_holds_the_links_without_it_the_arm_sags(ur5e):
    arm, truths, path = ur5e
    sim = ArmSim(arm, _frictionless(truths), mjcf_path=path)
    errors = _final_error_rad(sim)
    assert max(abs(value) for value in errors.values()) < 0.5e-3, errors
    sagging = _final_error_rad(ArmSim(arm, _frictionless(truths), mjcf_path=path, model_feedforward=False))
    assert abs(sagging["shoulder_lift_joint"]) > 5e-3, sagging


def test_payload_is_the_nominal_models_blind_spot(ur5e):
    arm, truths, path = ur5e
    clean = _final_error_rad(ArmSim(arm, _frictionless(truths), mjcf_path=path))
    loaded = _final_error_rad(ArmSim(arm, _frictionless(truths), mjcf_path=path, payload_kg=2.0))
    for name in GRAVITY_LOADED:
        assert abs(clean[name]) < 0.5e-3
        assert abs(loaded[name]) > 5e-3, (name, loaded)  # stop error the feed-forward does not remove
    assert abs(loaded["shoulder_pan_joint"]) < 0.5e-3  # a vertical axis carries no payload torque


def test_payload_equals_a_point_mass_at_the_tool_site(ur5e):
    """Independent oracle: the same arm built with an explicit 2 kg body at the tool site gives the same dynamics."""

    arm, truths, path = ur5e
    sim = ArmSim(arm, _frictionless(truths), mjcf_path=path, payload_kg=2.0)
    rig = sim._built()
    text = path.read_text()
    marker = '<site name="tool"'
    explicit = text.replace(marker, f'<body name="payload" pos="0 0.1 0"><inertial mass="2" pos="0 0 0" diaginertia="1e-9 1e-9 1e-9"/></body>{marker}')
    assert explicit != text
    reference = mujoco.MjModel.from_xml_string(explicit)
    reference.dof_armature[:] = rig.true.dof_armature
    data = mujoco.MjData(reference)
    assert rig.true.body_mass.sum() == pytest.approx(reference.body_mass.sum())
    rng = np.random.default_rng(3)
    for _ in range(5):
        q, qd, qdd = (rng.uniform(-1, 1, 6) for _ in range(3))
        torque = []
        for model in (rig.true, reference):
            work = mujoco.MjData(model)
            work.qpos[:], work.qvel[:], work.qacc[:] = q, qd, qdd
            mujoco.mj_inverse(model, work)
            torque.append(work.qfrc_inverse.copy())
        np.testing.assert_allclose(torque[0], torque[1], rtol=1e-6, atol=1e-6)
    del data


def test_single_joint_step_tracks_and_the_rest_hold(ur5e):
    arm, truths, path = ur5e
    sim = ArmSim(arm, truths, mjcf_path=path, payload_kg=0.0)
    servo = arm.joint("wrist_1_joint")
    step = Tape("step", "waypoints", legs=((0.2, 0.4, 1.0), (0.0, 0.4, 1.0)), motion_class="step")
    assert tapes.fits(step, servo) is None
    plant = sim.joint("wrist_1_joint", holds={})
    trace = plant.run(step, servo.as_found)
    assert trace.complete and trace.tape is step and len(trace.t) == int(tapes.duration_s(step) * 100 + 1e-9) + 1
    error = trace.q - trace.q_target
    assert np.sqrt(np.mean(error**2)) < 0.06  # tracks the 0.2 rad step (as-found gains, the friction band sets the stop)
    assert abs(trace.q[-1] - trace.q_target[-1]) < 0.04
    assert np.max(trace.q_target) > servo.envelope.origin_rad + 0.19  # the reference really moved
    # the other five, held, stay within 5 mrad of home while it moves (they are in the same run, tapes of hold)
    together = sim.run_arm({**_hold_tapes(tapes.duration_s(step)), "wrist_1_joint": step}, {})
    for name, other in together.items():
        if name != "wrist_1_joint":
            assert np.max(np.abs(other.q - arm.joint(name).envelope.origin_rad)) < 5e-3, name
    np.testing.assert_array_equal(together["wrist_1_joint"].q, trace.q)  # holding by tape == holding by absence


def test_refusals_raise_value_error(ur5e):
    arm, truths, path = ur5e
    servo = arm.joint("wrist_1_joint")
    too_stiff = Controller(replace(servo.gains, kp=servo.gains.kp * 3.0))
    ok = Tape("ok", "waypoints", legs=((0.1, 0.5, 0.5),))
    assert ArmSim(arm, truths, mjcf_path=path).joint("wrist_1_joint", holds={}).run(ok, too_stiff).complete  # no gain range by default
    arm, truths, path = ur5e_arm(gain_scale_range=(0.25, 2.0))  # a caller's range (one with a source) is enforced
    sim = ArmSim(arm, truths, mjcf_path=path)
    plant = sim.joint("wrist_1_joint", holds={})
    too_far = Tape("far", "waypoints", legs=((0.6, 1.0, 0.5),))  # travel is 0.5 rad
    with pytest.raises(ValueError, match="^refused: "):
        plant.run(too_far, servo.as_found)
    with pytest.raises(ValueError, match="^refused: .*kp"):
        plant.run(ok, too_stiff)
    with pytest.raises(ValueError, match="^refused: .*kd"):
        plant.run(ok, Controller(replace(servo.gains, kd=servo.gains.kd * 0.1)))
    with pytest.raises(ValueError, match="^refused: "):  # a hold outside the range is refused as well
        sim.run_arm(_hold_tapes(0.5, ("wrist_1_joint",)), {"elbow_joint": Controller(Gains(1e5, 1e3))})
    assert plant.run(ok, servo.as_found).complete


def test_run_many_equals_run_in_order(ur5e):
    arm, truths, path = ur5e
    noisy = {name: replace(truth, velocity_noise_rad_s=0.01) for name, truth in truths.items()}
    sim = ArmSim(arm, noisy, mjcf_path=path, seed=5, workers=2)
    servo = arm.joint("wrist_2_joint")
    plant = sim.joint("wrist_2_joint", holds={})
    jobs = [
        (Tape(f"t{index}", "waypoints", legs=((0.05 * (index + 1), 0.4, 0.3),)), Controller(servo.gains.scaled(0.5 + 0.25 * index, 0.5 + 0.25 * index)))
        for index in range(4)
    ]
    batch = plant.run_many(jobs)
    assert [trace.tape.name for trace in batch] == ["t0", "t1", "t2", "t3"]
    for (tape, controller), trace in zip(jobs, batch):
        single = plant.run(tape, controller)
        np.testing.assert_array_equal(trace.q, single.q)
        np.testing.assert_array_equal(trace.tau_nm, single.tau_nm)
    other = plant.with_seed(6).run(*jobs[0])
    assert not np.array_equal(other.qd, batch[0].qd)  # the seed matters


def test_arm_sim_pickles_without_its_models(ur5e):
    arm, truths, path = ur5e
    sim = ArmSim(arm, truths, mjcf_path=path, payload_kg=1.0)
    sim._built()
    clone = pickle.loads(pickle.dumps(sim.joint("elbow_joint", holds={})))
    assert clone.sim._rig is None and clone.servo.name == "elbow_joint"
    assert clone.feedforward_terms == frozenset({"coulomb", "viscous"}) and clone.torque_sample_phase == 0.0


def test_run_arm_returns_a_trace_per_moving_joint_with_the_longest_duration(ur5e):
    arm, truths, path = ur5e
    sim = ArmSim(arm, truths, mjcf_path=path)
    short = Tape("short", "waypoints", legs=((0.1, 0.4, 0.3),))
    long = Tape("long", "waypoints", legs=((0.1, 0.5, 0.5), (-0.1, 0.5, 0.5)))
    traces = sim.run_arm({"elbow_joint": short, "wrist_3_joint": long}, {})
    assert set(traces) == {"elbow_joint", "wrist_3_joint"}
    duration = tapes.duration_s(long)
    for name, tape in (("elbow_joint", short), ("wrist_3_joint", long)):
        trace = traces[name]
        assert trace.tape is tape and trace.complete
        assert len(trace.t) == int(duration * 100 + 1e-9) + 1
        assert trace.t[-1] == pytest.approx(duration)
    # the joint whose tape ended holds its last target (home: the tape returns to its start)
    assert traces["elbow_joint"].q_target[-1] == pytest.approx(arm.joint("elbow_joint").envelope.origin_rad)


def test_runner_guards_abort_and_truncate(ur5e):
    arm, truths, path = ur5e
    # a held joint with a weak hold collapses under the payload: a quarter of its as-found gains and no feed-forward
    sim = ArmSim(arm, truths, mjcf_path=path, payload_kg=8.0, model_feedforward=False)
    servo = arm.joint("shoulder_lift_joint")
    weak = Controller(servo.gains.scaled(0.25, 0.25))
    trace = sim.joint("wrist_1_joint", holds={"shoulder_lift_joint": weak}).run(
        Tape("long-hold", "hold", duration_s=3.0), arm.joint("wrist_1_joint").as_found
    )
    # WHY (2026-11-13): the collapsing shoulder trips the guard; the tuned joint's trace names it instead of claiming the trip itself
    assert trace.reason in {"stopped (shoulder_lift_joint travel)", "stopped (shoulder_lift_joint overspeed)"}, trace.reason
    assert not trace.complete
    assert len(trace.t) < 300


def test_an_abort_names_the_joint_whose_guard_tripped(ur5e):
    arm, truths, path = ur5e
    sim = ArmSim(arm, truths, mjcf_path=path, payload_kg=8.0, model_feedforward=False)
    weak = Controller(arm.joint("shoulder_lift_joint").gains.scaled(0.25, 0.25))
    traces = sim.run_arm({name: Tape(f"hold-{name}", "hold", duration_s=3.0) for name in JOINTS}, {"shoulder_lift_joint": weak})
    culprits = [name for name, trace in traces.items() if trace.reason in {"travel", "overspeed", "diverged"}]
    assert len(culprits) == 1, {name: trace.reason for name, trace in traces.items()}
    for name, trace in traces.items():
        assert not trace.complete
        if name != culprits[0]:
            assert trace.reason.startswith(f"stopped ({culprits[0]} "), trace.reason


def test_ten_second_tape_wall_time(ur5e, capsys):
    arm, truths, path = ur5e
    sim = ArmSim(arm, truths, mjcf_path=path, payload_kg=2.0)
    servo = arm.joint("shoulder_lift_joint")
    tape = Tape("ten", "waypoints", legs=((0.2, 0.5, 2.0), (-0.2, 0.9, 2.5), (0.1, 0.6, 2.4)), motion_class="pickplace")
    assert 9.8 < tapes.duration_s(tape) < 10.5
    plant = sim.joint("shoulder_lift_joint", holds={})
    plant.run(tape, servo.as_found)  # builds the models
    start = time.perf_counter()
    trace = plant.run(tape, servo.as_found)
    wall = time.perf_counter() - start
    with capsys.disabled():
        print(f"\n10 s single-joint tape: {wall:.2f} s wall ({len(trace.t)} rows)")
    assert trace.complete
    assert wall < 3.0


def test_static_model_feedforward_holds_a_closed_chain_away_from_home():
    """A five-bar held 0.25 rad from home on soft gains: the box's home-fitted gravity leaves a sag; the loop-consistent static model
    gravity removes it (and is the gravity torque itself on the open-chain UR5e)."""

    from pidtuna.plants.five_bar_truths import JOINTS as FB_JOINTS, five_bar

    arm, truths, path = five_bar()
    frictionless = {name: replace(truth, coulomb_nm=0.0, viscous_nm_s_rad=0.0) for name, truth in truths.items()}
    soft = {servo.name: Controller(servo.gains.scaled(0.5, 1.0)) for servo in arm.joints}  # no box feed-forward at all
    tapes_by_joint = {name: Tape("away", "waypoints", legs=((0.25, 1.0, 1.5),), motion_class="step") for name in FB_JOINTS}
    errors = {}
    for static in (False, True):
        sim = ArmSim(arm, frictionless, mjcf_path=path, static_model_feedforward=static)
        traces = sim.run_arm(tapes_by_joint, soft)
        if not all(t.complete for t in traces.values()):
            errors[static] = math.inf  # collapsed (measured: without it the soft five-bar falls through its travel guard)
            continue
        errors[static] = max(abs(float(np.mean(t.q[(t.t > 1.6) & (t.t < 2.4)] - t.q_target[(t.t > 1.6) & (t.t < 2.4)]))) for t in traces.values())
    assert errors[True] < 2e-3 and errors[True] < 0.1 * errors[False], errors
