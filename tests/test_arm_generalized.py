"""ArmSim beyond the UR5e: slide joints (a cartesian gantry), passive joints and a loop closure (a five-bar), and the
model queries the analytic starting point reads before anything moves."""

from __future__ import annotations

import copy
import math
from dataclasses import replace

import mujoco
import numpy as np
import pytest

from pidtuna import tapes
from pidtuna.plants.arm_truths import FIXTURE as UR5E_FIXTURE
from pidtuna.plants.arm_truths import HOME_RAD, JOINTS, ur5e_arm
from pidtuna.plants.five_bar_truths import home_rad
from pidtuna.plants.five_bar_truths import PASSIVE, five_bar, five_bar_sim
from pidtuna.plants.gantry_truths import AXES, gantry, gantry_sim
from pidtuna.plants.mujoco_arm import ArmSim, JointTruth
from pidtuna.tune import cost, tune
from pidtuna.types import Goal, Tape

ALL_TERMS = frozenset({"coulomb", "viscous", "inertia", "gravity"})


def _hold_tapes(arm, duration_s: float = 2.0) -> dict[str, Tape]:
    return {servo.name: Tape(f"hold-{servo.name}", "hold", duration_s=duration_s) for servo in arm.joints}


def _final_error(traces) -> dict[str, float]:
    return {name: float(np.mean(trace.q[-20:] - trace.q_target[-20:])) for name, trace in traces.items()}


def _frictionless(truths: dict[str, JointTruth]) -> dict[str, JointTruth]:
    return {name: replace(truth, coulomb_nm=0.0, viscous_nm_s_rad=0.0) for name, truth in truths.items()}


# --- UR5e: the open chain the queries must reduce to ---------------------------------------------------------------------


def test_ur5e_model_queries_are_the_mass_matrix_diagonal_and_the_bias():
    arm, truths, path = ur5e_arm()
    sim = ArmSim(arm, truths, mjcf_path=path, payload_kg=2.0)
    model = mujoco.MjModel.from_xml_path(str(UR5E_FIXTURE))  # independent: the fixture, armature from the truths, home pose
    data = mujoco.MjData(model)
    for index, name in enumerate(JOINTS):
        model.dof_armature[index] = truths[name].armature_kg_m2
    data.qpos[:] = HOME_RAD
    mujoco.mj_forward(model, data)
    mass = np.zeros((model.nv, model.nv))
    mujoco.mj_fullM(model, data, mass)
    for index, name in enumerate(JOINTS):
        assert sim.model_inertia(name) == pytest.approx(mass[index, index], rel=1e-9)
        assert sim.model_gravity(name) == pytest.approx(data.qfrc_bias[index], rel=1e-9, abs=1e-9)
    assert sim.passive_joints == () and sim.model_feedforward_active
    assert sim.joint("elbow_joint", holds={}).feedforward_terms == frozenset({"coulomb", "viscous"})
    assert ArmSim(arm, truths, mjcf_path=path, model_feedforward=False).joint("elbow_joint", holds={}).feedforward_terms == ALL_TERMS
    loop = sim.loop("wrist_1_joint")
    assert loop == {"delay_s": truths["wrist_1_joint"].measurement_delay_s, "torque_bandwidth_hz": truths["wrist_1_joint"].torque_bandwidth_hz,
                    "velocity_filter_hz": truths["wrist_1_joint"].velocity_filter_hz, "loop_hz": 4000.0}  # fmt: skip


# --- gantry: slide joints, metres and newtons ----------------------------------------------------------------------------


@pytest.fixture(scope="module")
def gantry_rig():
    return gantry(payload_kg=0.0)


def test_gantry_z_sags_without_the_model_feedforward_and_holds_with_it(gantry_rig):
    arm, truths, path = gantry_rig
    sim = ArmSim(arm, truths, mjcf_path=path)
    assert all(servo.linear for servo in arm.joints) and sim.model_feedforward_active
    assert sim.model_gravity("axis_z") == pytest.approx((1.2 + 1.5) * 9.81, rel=1e-6)  # N: Z carriage + tool
    assert sim.model_gravity("axis_x") == pytest.approx(0.0, abs=1e-9)
    assert sim.model_inertia("axis_x") == pytest.approx(6 + 3 + 1.2 + 1.5 + truths["axis_x"].armature_kg_m2)  # X moves all
    held = _final_error(sim.run_arm(_hold_tapes(arm), {}))
    assert max(abs(value) for value in held.values()) < 0.2e-3, held  # m
    sagging = _final_error(ArmSim(arm, truths, mjcf_path=path, model_feedforward=False).run_arm(_hold_tapes(arm), {}))
    gravity, coulomb, kp = sim.model_gravity("axis_z"), truths["axis_z"].coulomb_nm, arm.joint("axis_z").gains.kp
    assert sagging["axis_z"] < -0.8 * (gravity - coulomb) / kp, sagging  # down, by about (m g - friction) / kp: 47 mm
    assert abs(sagging["axis_x"]) < 0.2e-3 and abs(sagging["axis_y"]) < 0.2e-3


def test_gantry_x_waypoints_track_in_metres(gantry_rig):
    arm, truths, path = gantry_rig
    sim = ArmSim(arm, truths, mjcf_path=path)
    servo = arm.joint("axis_x")
    tape = Tape("x moves", "waypoints", legs=((0.1, 0.6, 1.0), (-0.1, 0.9, 1.0), (0.0, 0.6, 1.0)), motion_class="pickplace")
    assert tapes.fits(tape, servo) is None
    traces = sim.run_arm({**_hold_tapes(arm, tapes.duration_s(tape)), "axis_x": tape}, {})
    trace = traces["axis_x"]
    assert trace.complete
    assert np.max(trace.q_target) == pytest.approx(0.1, abs=1e-6) and np.min(trace.q_target) == pytest.approx(-0.1, abs=1e-6)
    band = truths["axis_x"].coulomb_nm / servo.gains.kp  # m: where dry friction parks a soft loop (10.6 mm)
    assert np.max(trace.q) == pytest.approx(0.1, abs=1.5 * band)  # metres
    assert np.sqrt(np.mean((trace.q - trace.q_target) ** 2)) < 0.02
    counts = trace.q * 1e5  # the encoder reads 1e5 counts per METRE (a rotary joint would quantize at 2 pi / counts)
    np.testing.assert_allclose(counts, np.round(counts), atol=1e-6)
    for name in ("axis_y", "axis_z"):  # orthogonal axes: X's motion does not reach them
        assert np.max(np.abs(traces[name].q)) < 0.5e-3, name


# --- five-bar: passive joints, a loop closure, projected model queries ---------------------------------------------------


@pytest.fixture(scope="module")
def five_bar_rig():
    return five_bar(payload_kg=0.5)


def _finite_difference_truth(sim: ArmSim, name: str) -> tuple[float, float, float]:
    """(inertia, hold torque, the tree's own M[dof, dof]) of ``name`` from the TRUE plant (payload 0, friction off): the partner
    motor locked by a huge armature, a torque at ``name`` from rest at the fixture's home keyframe, the initial acceleration it
    adds (and the one gravity gives)."""

    arm, truths = sim.arm, sim.truths
    model = copy.copy(sim._built().true)  # the plant the tapes play on, closure stiffness included
    model.dof_frictionloss[:] = 0.0
    model.dof_damping[:] = 0.0
    dofs = {servo.name: int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, servo.name)]) for servo in arm.joints}
    for joint, dof in dofs.items():
        model.dof_armature[dof] = 1e9 if joint != name else truths[joint].armature_kg_m2
    data = mujoco.MjData(model)
    torque = 0.5
    accelerations = []
    for applied in (0.0, torque):
        mujoco.mj_resetDataKeyframe(model, data, 0)
        data.qfrc_applied[dofs[name]] = applied
        mujoco.mj_forward(model, data)
        accelerations.append(float(data.qacc[dofs[name]]))
    inertia = torque / (accelerations[1] - accelerations[0])
    model.dof_armature[dofs[name]] = truths[name].armature_kg_m2
    mass = np.zeros((model.nv, model.nv))
    mujoco.mj_fullM(model, data, mass)
    return inertia, -accelerations[0] * inertia, float(mass[dofs[name], dofs[name]])


def test_five_bar_model_queries_match_a_finite_difference_ground_truth(five_bar_rig):
    arm, truths, path = five_bar_rig
    sim = ArmSim(arm, _frictionless(truths), mjcf_path=path)
    assert set(sim.passive_joints) == set(PASSIVE) and not sim.model_feedforward_active
    assert arm.home == home_rad()  # the fixture's assembled keyframe
    for servo in arm.joints:
        inertia, hold, diagonal = _finite_difference_truth(sim, servo.name)
        assert sim.model_inertia(servo.name) == pytest.approx(inertia, rel=0.05), servo.name
        assert sim.model_gravity(servo.name) == pytest.approx(hold, rel=0.05), servo.name
        # and not the tree's diagonal: the closure drags the passive links (forearm, coupler) along
        assert abs(diagonal - inertia) > 0.1 * inertia, (servo.name, diagonal, inertia)
        assert servo.gains.kp == pytest.approx(sim.model_inertia(servo.name) * 10.0**2, rel=0.01)  # factory wn 10 on it


def test_five_bar_loop_stays_closed_while_j2_moves_and_c1_holds(five_bar_rig):
    arm, truths, path = five_bar_rig
    sim = ArmSim(arm, truths, mjcf_path=path, payload_kg=0.5, payload_site="site_ee")
    servo = arm.joint("joint_j2")
    tape = Tape("j2 moves", "waypoints", legs=((0.25, 0.6, 1.0), (-0.25, 1.0, 1.0), (0.0, 0.6, 1.0)), motion_class="pickplace")
    assert tapes.fits(tape, servo) is None
    plant = sim.joint("joint_j2", holds={})
    assert plant.feedforward_terms == ALL_TERMS
    trace = plant.run(tape, servo.as_found)
    assert trace.complete and set(sim.last_run["passive"]) == set(PASSIVE)
    assert sim.last_run["loop_error_m"] < 1e-4, sim.last_run["loop_error_m"]  # < 0.1 mm through the whole tape
    for name, path_rad in sim.last_run["passive"].items():
        assert np.ptp(path_rad) > 0.1, name  # the passive links really swing
    assert np.max(trace.q_target) > servo.envelope.origin_rad + 0.24
    assert np.sqrt(np.mean((trace.q - trace.q_target) ** 2)) < 0.1
    held = sim.run_arm({"joint_j2": tape, "joint_c1": Tape("hold", "hold", duration_s=tapes.duration_s(tape))}, {})["joint_c1"]
    assert np.max(np.abs(held.q - held.q_target)) < 0.15  # the crank holds (its soft factory gains give a little)


# --- the tuner on both ----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("build, name", [(gantry_sim, "axis_x"), (five_bar_sim, "joint_j2")], ids=["gantry-x", "five-bar-j2"])
def test_tune_improves_held_out_cost(build, name):
    sim = build()
    goal = Goal(repeats=1)
    servo = sim.arm.joint(name)
    result = tune(servo, sim.joint(name, holds={}), goal)
    assert result.after.complete
    assert cost(result.after, result.before, goal) < 0.5 * cost(result.before, result.before, goal), (result.before, result.after)


def test_axes_constants_match_the_fixture():
    model = mujoco.MjModel.from_xml_path(str(gantry(payload_kg=0.0)[2]))
    assert [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, index) for index in range(model.njnt)] == list(AXES)
    assert all(model.jnt_type == mujoco.mjtJoint.mjJNT_SLIDE)


def test_tune_arm_never_leaves_a_coupled_joint_worse_than_as_found(monkeypatch):
    """The five-bar example: the other motor pushing a holding joint read as that joint ringing; every back-off made it
    worse (0.18 -> 0.72 mrad), and the joint was reverted to as found beside its tuned partner - worse than everything as found.
    The per-joint tunes are pinned here (the stiff picks they made) so only tune_arm's coordinated check is under test."""

    from pidtuna import arm as armlib
    from pidtuna.arm import tune_arm
    from pidtuna.types import Controller, Gains, PlantModel, TuneResult

    sim = five_bar_sim(gain_scale_range=(0.001, 1000.0), seed=3)
    picks = {"joint_j2": (Gains(kp=3549.6, kd=25.12), PlantModel(inertia_kg_m2=0.107, viscous_nm_s_rad=0.19, coulomb_nm=0.63)),
             "joint_c1": (Gains(kp=164.0, kd=4.72), PlantModel(inertia_kg_m2=0.187, viscous_nm_s_rad=0.19, coulomb_nm=0.52))}

    def pinned(servo, plant, goal, **_):
        gains, model = picks[servo.name]
        tuned = Controller(gains, servo.as_found.feedforward, label="tuned (pinned)")
        return TuneResult(servo=servo, model=model, baseline=servo.as_found, tuned=tuned, before=None, after=None, sweep=[], candidates=[],
                          verdict={"ringing_threshold_mrad": 0.05})

    monkeypatch.setattr(armlib, "tune", pinned)
    goal = Goal(repeats=1)
    result = tune_arm(sim, goal)
    for name in picks:
        assert result.after[name].complete
        assert cost(result.after[name], result.before[name], goal) <= cost(result.before[name], result.before[name], goal), (name, result.notes)
    # the stiff j2 is the better joint here; it must survive the coordinated check, not be reverted
    assert result.joints["joint_j2"].tuned.gains.kp > 10 * sim.arm.joint("joint_j2").gains.kp, result.notes


@pytest.mark.parametrize("kd", [0.3, 1.0], ids=["underdamped", "lightly-damped"])
def test_tune_arm_never_delivers_a_joint_that_rings(monkeypatch, kd):
    """An arm check that reads "softening raised the ringing" as coupling would let a genuinely ringing joint through. J2 pinned to kd 0.3 rings 8.5 mrad (its own as-found controller rings 4.4 in that company - J2's fault); at kd
    1.0, 4.65 mrad (barely more than as found - coupling, but past the 2 mrad cap all the same). Neither may be delivered."""

    from pidtuna import arm as armlib
    from pidtuna.arm import tune_arm
    from pidtuna.types import Controller, Gains, PlantModel, TuneResult

    sim = five_bar_sim(gain_scale_range=(0.001, 1000.0), seed=3)
    picks = {"joint_j2": (Gains(kp=3549.6, kd=kd), PlantModel(inertia_kg_m2=0.107, viscous_nm_s_rad=0.19, coulomb_nm=0.63)),
             "joint_c1": (Gains(kp=164.0, kd=4.72), PlantModel(inertia_kg_m2=0.187, viscous_nm_s_rad=0.19, coulomb_nm=0.52))}

    def pinned(servo, plant, goal, **_):
        gains, model = picks[servo.name]
        return TuneResult(servo=servo, model=model, baseline=servo.as_found, tuned=Controller(gains, servo.as_found.feedforward, label="pinned"),
                          before=None, after=None, sweep=[], candidates=[], verdict={"ringing_threshold_mrad": 0.05})

    monkeypatch.setattr(armlib, "tune", pinned)
    goal = Goal(repeats=1)
    result = tune_arm(sim, goal)
    # past the cap or 1.5x what the as-found arm itself shows on the check's sets (partners pushing a holding joint ring it too)
    assert all(score.ringing_mrad <= max(goal.ringing_cap_mrad, 1.5 * result.before[name].ringing_mrad) for name, score in result.after.items()), (result.after, result.notes)
    assert result.after["joint_j2"].ringing_mrad <= goal.ringing_cap_mrad  # the joint that rang on its own is back under the cap
    assert result.joints["joint_j2"].tuned.gains != picks["joint_j2"][0]  # backed off (or reverted), not delivered as pinned
    # the delivered proof is the coordinated run of what was delivered
    assert result.joints["joint_j2"].after == result.after["joint_j2"]


def test_tune_arm_holds_every_joints_gates_and_refreshes_a_changed_joints_verdict(monkeypatch):
    """An arm check on ringing and positional cost only would pass a pick riding the torque cap, and a backed-off joint must not keep
    the verdict (wn_tuned) of the controller it replaced. J2 pinned stiff saturates 10 % of rows here."""

    from pidtuna import arm as armlib
    from pidtuna.arm import tune_arm
    from pidtuna.types import Controller, Gains, PlantModel, TuneResult

    sim = five_bar_sim(gain_scale_range=(0.001, 1000.0), seed=3)
    picks = {"joint_j2": (Gains(kp=9000.0, kd=60.0), PlantModel(inertia_kg_m2=0.107, viscous_nm_s_rad=0.19, coulomb_nm=0.63)),
             "joint_c1": (Gains(kp=164.0, kd=4.72), PlantModel(inertia_kg_m2=0.187, viscous_nm_s_rad=0.19, coulomb_nm=0.52))}

    def pinned(servo, plant, goal, **_):
        gains, model = picks[servo.name]
        return TuneResult(servo=servo, model=model, baseline=servo.as_found, tuned=Controller(gains, servo.as_found.feedforward, label="pinned"),
                          before=None, after=None, sweep=[], candidates=[], verdict={"ringing_threshold_mrad": 0.05, "chatter_limit_nm": 0.2, "wn_tuned": 290.0})

    monkeypatch.setattr(armlib, "tune", pinned)
    goal = Goal(repeats=1)
    result = tune_arm(sim, goal)
    for name, score in result.after.items():
        assert score.saturation <= max(goal.max_saturation, 1.1 * result.before[name].saturation), (name, score, result.notes)
        assert score.chatter_nm <= 0.2
    joint = result.joints["joint_j2"]
    assert joint.tuned.gains != picks["joint_j2"][0]
    assert joint.verdict["wn_tuned"] == pytest.approx(joint.tuned.gains.natural_frequency(joint.model.inertia_kg_m2))
    assert any("saturated" in note for note in result.notes)


def test_the_arm_check_plays_tapes_each_joint_can_follow(monkeypatch):
    """Uneased, the five-bar's coordinated pick-and-place asked C1 for more torque than it has - every controller that tracked
    it rode the cap and the whole arm fell back to as found. The check eases each joint's tape with its model, as the per-joint tune does."""

    from pidtuna import arm as armlib
    from pidtuna.arm import coordinated_tapes, tune_arm
    from pidtuna.types import Controller, Gains, PlantModel, TuneResult

    sim = five_bar_sim(gain_scale_range=(0.001, 1000.0), seed=3)
    models = {"joint_j2": PlantModel(inertia_kg_m2=0.107, viscous_nm_s_rad=0.19, coulomb_nm=0.63),
              "joint_c1": PlantModel(inertia_kg_m2=0.187, viscous_nm_s_rad=0.19, coulomb_nm=0.52)}

    def pinned(servo, plant, goal, **_):
        return TuneResult(servo=servo, model=models[servo.name], baseline=servo.as_found, tuned=servo.as_found, before=None, after=None, sweep=[],
                          candidates=[], verdict={"ringing_threshold_mrad": 0.05})

    monkeypatch.setattr(armlib, "tune", pinned)
    result = tune_arm(sim, Goal(repeats=1))
    first = coordinated_tapes(sim, seed=101)
    for name, runs in result.traces["after"].items():
        assert runs[0].tape == tapes.within_torque(first[name], sim.arm.joint(name), models[name])
    assert len(result.traces["after"]["joint_j2"]) == armlib.CHECK_TAPE_SETS


def test_a_heavier_hidden_payload_leaves_the_five_bars_analytic_start_where_it_was():
    """With the hidden payload 0.5 -> 2 kg, C1 sags 31 mrad through a standstill second; a plain RMS reads that motion as velocity
    noise (0.055 rad/s vs the sensor's 0.002) and an analytic start built on it falls from kp 2137 to 94. The payload is hidden:
    the start must not move with it."""

    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("pid_examples", Path(__file__).resolve().parents[1] / "examples" / "robots.py")
    examples = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(examples)
    seeds = []
    for payload in (0.5, 2.0):
        sim = five_bar_sim(payload_kg=payload)
        seeds.append(examples.arm_seeds(sim, sim.arm, Goal())[0])
    for name in seeds[0]:
        assert seeds[1][name].gains.kp == pytest.approx(seeds[0][name].gains.kp, rel=0.02), name
        assert seeds[1][name].gains.kd == pytest.approx(seeds[0][name].gains.kd, rel=0.02), name


class _NoMotion:
    """An ArmSim whose every motion raises: what the analytic start may use is everything else (model queries, configuration)."""

    def __init__(self, sim):
        self._sim = sim

    def __getattr__(self, name):
        if name == "run_arm":
            raise AssertionError("the analytic start moved the robot")
        return getattr(self._sim, name)

    def joint(self, name, *, holds=None):
        plant = self._sim.joint(name, holds=holds)

        class Still:
            feedforward_terms = plant.feedforward_terms

            def run(self, *_, **__):
                raise AssertionError("the analytic start moved the joint")

        return Still()


def test_the_analytic_start_is_computed_before_anything_moves():
    """A standstill second under factory gains reads a lightly damped 10 Hz settle as sensor noise, so a hidden gravity change
    (0.1 -> 2 N.m) would move the start kp 3300 -> 704. The start reads the description and configuration only."""

    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("pid_examples", Path(__file__).resolve().parents[1] / "examples" / "robots.py")
    examples = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(examples)
    sim = five_bar_sim(payload_kg=0.5)
    seeds = examples.arm_seeds(_NoMotion(sim), sim.arm, Goal())[0]
    assert set(seeds) == {servo.name for servo in sim.arm.joints}

    from pidtuna.analytic import analytic_controller
    from pidtuna.plants.servo_sim import Truth
    from pidtuna.types import Envelope, Gains, PlantModel, Servo

    servo = Servo(name="j", gains=Gains(kp=80.0, kd=0.1), envelope=Envelope(travel_rad=0.3, max_speed_rad_s=2.0, max_torque_nm=10.0, origin_rad=0.0),
                  torque_limit_nm=10.0)  # fmt: skip
    nominal = PlantModel(inertia_kg_m2=0.02, viscous_nm_s_rad=0.0, coulomb_nm=0.0, gravity_sin_nm=0.1)
    starts = []
    for gravity in (0.1, 2.0):  # the hidden load; the description keeps saying 0.1
        truth = Truth(inertia_kg_m2=0.02, viscous_nm_s_rad=0.0, coulomb_nm=0.0, gravity_sin_nm=gravity, encoder_counts_per_output_rev=0.0,
                      velocity_noise_rad_s=0.0, measurement_delay_s=0.0)  # fmt: skip
        starts.append(analytic_controller(nominal, examples.configured_loop(truth, servo, nominal), Goal())[0].gains)
    assert starts[0] == starts[1]


def test_the_true_joint_model_is_the_true_robots_and_only_differs_from_the_nominal_by_what_is_hidden():
    """ArmSim.true_joint_model (oracles and tests only): on an open chain its inertia is the TRUE model's mass-matrix
    diagonal at home (payload in), its gravity the true bias torque there. Without a payload - the datasheet rotor inertia equal to the
    truth's in these examples - it equals the nominal model; with one it is heavier where the payload rides."""

    loaded, path = ArmSim(*ur5e_arm(payload_kg=2.0)[:2], mjcf_path=UR5E_FIXTURE, payload_kg=2.0), UR5E_FIXTURE
    rig = loaded._built()
    data = mujoco.MjData(rig.true)
    data.qpos[:] = rig.home_qpos
    mujoco.mj_forward(rig.true, data)
    mass = np.zeros((rig.true.nv, rig.true.nv))
    mujoco.mj_fullM(rig.true, data, mass)
    for servo, dof in zip(loaded.arm.joints, rig.dof_index):
        model = loaded.true_joint_model(servo.name)
        assert model.inertia_kg_m2 == pytest.approx(mass[dof, dof], rel=1e-9), servo.name
        home = servo.envelope.origin_rad or 0.0
        assert model.gravity_sin_nm * math.sin(home) + model.gravity_cos_nm * math.cos(home) == pytest.approx(data.qfrc_bias[dof], abs=1e-9), servo.name
        assert (model.coulomb_nm, model.viscous_nm_s_rad) == (loaded.truths[servo.name].coulomb_nm, loaded.truths[servo.name].viscous_nm_s_rad)
    for name in ("shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint"):
        assert loaded.true_joint_model(name).inertia_kg_m2 > 1.05 * loaded.model_inertia(name), name  # the hidden 2 kg payload
    empty = ArmSim(*ur5e_arm(payload_kg=0.0)[:2], mjcf_path=path, payload_kg=0.0)
    for servo in empty.arm.joints:
        assert empty.true_joint_model(servo.name).inertia_kg_m2 == pytest.approx(empty.model_inertia(servo.name), rel=1e-9), servo.name
