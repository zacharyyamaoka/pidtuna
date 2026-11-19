"""The tuner against rulers it does not own: hidden truths and an analytic stability limit."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from pidtuna import tapes
from pidtuna.finetune import fine_tune
from pidtuna.identify import identify
from pidtuna.plants.demo_joints import STOP_ALLOCATION_MRAD, demo_joint, demo_joints
from pidtuna.plants.servo_sim import ServoSim, Truth, from_model
from pidtuna.score import score
from pidtuna.tune import cost, identification_scale, tune
from pidtuna.types import Controller, Envelope, Gains, Objective, Servo


def _joint(name: str) -> tuple[Servo, Truth]:
    """The lever, or an illustrative joint (round numbers) from another regime: ``light`` is a light geared joint on the lever's servo,
    ``low_friction`` a quasi-direct drive (little friction, a fast current loop, no gravity to see), ``direct`` a direct drive."""

    servo, truth = demo_joint("lever")
    if name == "lever":
        return servo, truth
    if name == "light":
        return replace(servo, name="light", envelope=replace(servo.envelope, travel_rad=0.5, max_speed_rad_s=3.0, origin_rad=0.0)), replace(
            truth, inertia_kg_m2=0.005, viscous_nm_s_rad=0.12, gravity_sin_nm=0.05, link_inertia_fraction=1 - 0.002 / 0.005, backlash_rad=0.0005)
    if name == "low_friction":
        servo = Servo("low_friction", Gains.from_moteus(80.0, 1.0), Envelope(travel_rad=1.0, max_speed_rad_s=10.0, max_torque_nm=1.5, origin_rad=0.0), 2.0,
                      gear_ratio=10.0)  # fmt: skip
        return servo, Truth(inertia_kg_m2=0.001, viscous_nm_s_rad=0.004, coulomb_nm=0.04, static_nm=0.05, torque_bandwidth_hz=800.0,
                            velocity_noise_rad_s=0.003, gear_stiffness_nm_rad=1200.0, gear_damping_nm_s_rad=0.06, link_inertia_fraction=0.4,
                            backlash_rad=0.003)  # fmt: skip
    servo = Servo("direct", Gains.from_moteus(20.0, 0.2), Envelope(travel_rad=1.0, max_speed_rad_s=10.0, max_torque_nm=1.5, origin_rad=2.0), 20.0, gear_ratio=1.0)
    return servo, Truth(inertia_kg_m2=1e-4, viscous_nm_s_rad=0.002, coulomb_nm=0.04, static_nm=0.05, gravity_sin_nm=0.01, torque_bandwidth_hz=800.0,
                        encoder_counts_per_output_rev=16384.0, velocity_noise_rad_s=0.01)  # fmt: skip


def _identified(name: str, *, sample_phase: float = 0.0):
    servo, truth = _joint(name)
    plant = ServoSim(servo, truth)
    first = identify([plant.run(tape, servo.as_found) for tape in tapes.identification(servo)], sample_phase=sample_phase)
    scale = identification_scale(servo, first)
    probe = Controller(servo.gains.scaled(scale, scale))
    return identify([plant.run(tape, probe) for tape in tapes.identification(servo)], sample_phase=sample_phase), truth


@pytest.mark.parametrize("name, inertia_tolerance", [("light", 0.15), ("lever", 0.15), ("low_friction", 0.25), ("direct", 0.30)])
def test_identification_recovers_the_hidden_joint(name, inertia_tolerance):
    model, truth = _identified(name)
    assert model.source.startswith("identified")
    assert abs(model.inertia_kg_m2 / truth.inertia_kg_m2 - 1) < inertia_tolerance
    assert abs(model.coulomb_nm / truth.coulomb_nm - 1) < 0.15
    # WHY relative to friction: a gravity term far below the Coulomb level is weakly identifiable (light: 0.10 vs 0.05 N.m)
    assert abs(model.gravity_nm - math.hypot(truth.gravity_sin_nm, truth.gravity_cos_nm)) < max(0.05, 0.15 * abs(truth.gravity_sin_nm), 0.1 * truth.coulomb_nm)


def test_the_latch_correction_is_what_makes_inertia_right():
    # mutation of the ruler's input: read the sim's latch-time torque as if it were an interval mean (phase 0.5) - J goes wrong
    right, truth = _identified("light", sample_phase=0.0)
    wrong, _ = _identified("light", sample_phase=0.5)
    assert abs(right.inertia_kg_m2 / truth.inertia_kg_m2 - 1) < 0.15
    assert wrong.inertia_kg_m2 / truth.inertia_kg_m2 - 1 > 0.20


# The delayed-joint oracle: a frictionless inertia behind a 2 ms measurement delay, a 150 Hz current loop and a 300 Hz velocity
# filter. Its instability boundary comes from the loop's frequency response, computed here without any tuner code.
J, DELAY, TORQUE_HZ, VELOCITY_HZ, LOOP_HZ, ZETA = 0.01, 0.002, 150.0, 300.0, 4000.0, 0.8


def _gain_margin(wn: float) -> float:
    kp, kd = J * wn * wn, 2 * ZETA * wn * J
    s = 1j * np.logspace(0, 4.5, 100000)
    velocity = s * np.exp(-s * 0.5 / LOOP_HZ) / (1 + s / (2 * math.pi * VELOCITY_HZ))  # backward difference, then the filter
    loop = (kp + kd * velocity) * np.exp(-s * (DELAY + 0.5 / LOOP_HZ)) / (1 + s / (2 * math.pi * TORQUE_HZ)) / (J * s * s)
    crossing = np.argmax(np.unwrap(np.angle(loop)) < -math.pi)
    return 1.0 / abs(loop[crossing])


def _analytic_limit() -> float:
    grid = np.linspace(20, 400, 400)
    return float(grid[np.argmax(np.array([_gain_margin(wn) for wn in grid]) < 1.0)])


def _delayed_joint() -> tuple[Servo, ServoSim]:
    truth = Truth(inertia_kg_m2=J, viscous_nm_s_rad=0.0, coulomb_nm=0.0, torque_bandwidth_hz=TORQUE_HZ, velocity_filter_hz=VELOCITY_HZ,
                  encoder_counts_per_output_rev=1e9, measurement_delay_s=DELAY, loop_hz=LOOP_HZ)
    servo = Servo("delayed", Gains(J * 20**2, 2 * ZETA * 20 * J), Envelope(travel_rad=0.5, max_speed_rad_s=10.0, max_torque_nm=5.0, origin_rad=0.0,
                                                                         gain_scale_range=(0.05, 400.0)), 5.0)
    return servo, ServoSim(servo, truth)


def test_the_oracle_and_the_sim_agree_on_where_the_joint_goes_unstable():
    limit = _analytic_limit()
    servo, plant = _delayed_joint()
    calm = score(plant.run(tapes.steps(servo), Controller(Gains(J * (0.5 * limit) ** 2, 2 * ZETA * 0.5 * limit * J))))
    wild = score(plant.run(tapes.steps(servo), Controller(Gains(J * (1.25 * limit) ** 2, 2 * ZETA * 1.25 * limit * J))))
    assert calm.ringing_mrad < 0.05 and calm.crossings <= 2
    assert wild.ringing_mrad > 1.0


def test_the_sweep_stops_at_the_first_ringing_and_deploys_with_margin():
    limit = _analytic_limit()
    servo, plant = _delayed_joint()
    result = tune(servo, plant, Objective())
    onset, deployed = result.verdicts["delayed"]["wn_onset"], result.verdicts["delayed"]["wn_tuned"]
    assert onset is not None
    assert 0.5 * limit <= onset <= 1.25 * limit  # the ladder steps 1.2x: at most one rung past the boundary
    assert deployed <= limit / math.sqrt(2.0) * (1 + 1e-6)  # kp at most half the critical kp
    assert result.after["delayed"].ringing_mrad < 0.05


def test_tapes_stay_inside_every_envelope():
    for name, (servo, _) in {**demo_joints(), "conveyor": demo_joint("conveyor")}.items():
        for seed in range(60):
            for tape in tapes.evaluation(servo, seed=seed) + [tapes.steps(servo)] + tapes.identification(servo):
                assert tapes.fits(tape, servo) is None, (name, seed, tape.name)


def test_step_tapes_fit_a_short_axis_after_rounding():
    """A 40 mm axis's sharp steps are 2.7 mm: rounding a target to 10 um AFTER timing its move made it 0.04 % too fast for the
    envelope, and the sim refused the sweep's first rung. Every tape of every single-axis plant fits, and short envelopes too."""

    from pidtuna.plants.basic_truths import crab_claw, mass_spring

    servos = [mass_spring()[0], crab_claw()[0]]
    servos += [replace(servos[0], envelope=replace(servos[0].envelope, travel_rad=travel, max_speed_rad_s=speed))
               for travel in (0.004, 0.017, 0.04, 0.13) for speed in (0.05, 0.25, 0.7)]  # fmt: skip
    for servo in servos:
        for tape in [tapes.steps(servo)] + tapes.identification(servo) + tapes.evaluation(servo, seed=3):
            assert tapes.fits(tape, servo) is None, (servo.envelope, tape.name)


def test_a_worn_joint_is_fine_tuned_from_its_own_logs():
    """Commissioned, written, then worn (friction +40 %, inertia +25 %): the logs show the drift, and a twin trust region over kp and kd
    alone (the feed-forward stays the model's job) proposes gains that beat the deployed ones on fresh motion, as the twin predicted."""

    servo, truth = _joint("light")
    goal = Objective(stop_allocation_mrad=4.0)
    commissioned = tune(servo, ServoSim(servo, truth), goal, oracle=False)
    gains, model = commissioned.gains[servo.name], commissioned.models[servo.name]
    deployed = servo.with_gains(gains)  # written to the board: the next session's guard is centred on the commissioned gains
    worn = replace(truth, coulomb_nm=1.4 * truth.coulomb_nm, static_nm=1.4 * truth.static_nm, viscous_nm_s_rad=1.3 * truth.viscous_nm_s_rad,
                   inertia_kg_m2=1.25 * truth.inertia_kg_m2)
    worn_plant = ServoSim(deployed, worn)
    logged = [tapes.within_torque(tape, deployed, model) for seed in (10, 11, 12) for tape in tapes.evaluation(deployed, seed=seed)]
    logs = [worn_plant.run(tape, Controller(gains)) for tape in logged]
    proposal = fine_tune(deployed, gains, logs, twin=lambda fitted: from_model(deployed, fitted, template=truth), objective=goal, commissioning=model,
                         sample_phase=0.0)  # fmt: skip
    assert proposal.changes and isinstance(proposal.proposed, Gains) and proposal.proposed.ki == 0.0
    assert proposal.drift["coulomb"] > 0.25  # it saw the wear (truth +40 %)
    fresh = [tapes.within_torque(tape, deployed, model) for seed in (20, 21) for tape in tapes.evaluation(deployed, seed=seed)]
    before = score([worn_plant.run(tape, Controller(gains)) for tape in fresh])
    after_traces = [worn_plant.run(tape, Controller(proposal.proposed)) for tape in fresh]
    # measured: 0.76 on fresh motion against a twin prediction of 0.75 (with a learned friction feed-forward it was < 0.7 - that is the
    # model side's gain now, not the tuner's)
    assert cost(score(after_traces), before, goal) < 0.85 * cost(before, before, goal)
    assert proposal.canary(after_traces, goal)["keep"]


def test_a_chatter_stop_is_noise_only_when_it_grew_like_kd():
    from pidtuna.tune import chatter_is_noise

    quiet = {"rings": False, "why": [], "chatter_nm": 0.020, "kd": 0.46}
    buzz = {"rings": True, "why": ["chatter"], "chatter_nm": 0.030, "kd": 0.55}  # 1.5x chatter on 1.2x kd: noise
    blow_up = {"rings": True, "why": ["chatter"], "chatter_nm": 1.9, "kd": 0.55}  # the oracle's one-rung jump: an instability
    rang = {"rings": True, "why": ["chatter", "ringing"], "chatter_nm": 0.030, "kd": 0.55}
    assert chatter_is_noise([quiet, buzz])
    assert not chatter_is_noise([quiet, blow_up])
    assert not chatter_is_noise([quiet, rang])
    assert not chatter_is_noise([buzz])  # nothing quiet to compare with: assume the worst


class _RingsUnderTheSeed:
    """A ServoSim on which the seed's gains track 2.5x closer than anything else but oscillate 5 mrad at 8 Hz during holds: the seed
    wins on cost, so only a ringing gate can refuse it."""

    torque_sample_phase = 0.0

    def __init__(self, sim, seed_gains):
        self.sim, self.servo, self.seed_gains = sim, sim.servo, seed_gains

    def with_seed(self, seed):
        return _RingsUnderTheSeed(self.sim.with_seed(seed), self.seed_gains)

    def run(self, tape, controller):
        trace = self.sim.run(tape, controller)
        if (controller.gains.kp, controller.gains.kd) == (self.seed_gains.kp, self.seed_gains.kd):
            holding = np.abs(trace.qd_target) < 1e-9
            trace = replace(trace, q=trace.q_target + 0.4 * (trace.q - trace.q_target) + holding * 0.005 * np.sin(2 * np.pi * 8.0 * trace.t))
        return trace

    def run_many(self, jobs):
        return [self.run(tape, controller) for tape, controller in jobs]


def test_verify_never_delivers_a_seed_the_gates_refuse():
    """A held-out verify choosing between pick and analytic start on cost alone would bring back a seed the search had rejected for
    ringing (14 mrad against a 2 mrad limit), so every rejection gate applies at verify too. Here the guard is narrow, so nothing
    beats as found by much - except the seed, which wins on cost and rings."""

    servo, truth = demo_joint("lever", gain_scale_range=(0.9, 1.1))
    seed = servo.gains.scaled(1.05, 1.05)
    plant = _RingsUnderTheSeed(ServoSim(servo, truth), seed)
    goal = Objective(repeats=1)
    result = tune(servo, plant, goal, seed=seed)
    assert (result.gains[servo.name].kp, result.gains[servo.name].kd) != (seed.kp, seed.kd), result.notes
    assert result.after[servo.name].ringing_mrad <= goal.ringing_cap_mrad
    assert any(event.gates.get("rejected") and "rings" in "; ".join(event.gates["rejected"]) for event in result.log.find(stage="refine", kind="candidate"))


def test_no_controller_above_the_sweeps_deploy_ceiling_is_delivered():
    """A description saying twice the true inertia gives an analytic start of kp 274 (wn 162 on the identified joint); the sweep
    measures a deploy ceiling of wn 115. The grid is clamped to the ceiling, and so must the seed be: every candidate and final but
    as found is held to it."""

    from pidtuna.analytic import LoopModel, analytic_controller
    from pidtuna.types import PlantModel

    servo = Servo(name="j", gains=Gains(kp=20.0, kd=0.4), envelope=Envelope(travel_rad=0.3, max_speed_rad_s=2.0, max_torque_nm=10.0, origin_rad=0.0,
                  gain_scale_range=(0.01, 100.0)), torque_limit_nm=10.0)  # fmt: skip
    described = PlantModel(inertia_kg_m2=0.020, viscous_nm_s_rad=0.0, coulomb_nm=0.0)
    loop = LoopModel(delay_s=0.002, torque_bandwidth_hz=150.0, velocity_filter_hz=300.0, loop_hz=4000.0, torque_cap_nm=10.0, travel=0.3)
    seed, _ = analytic_controller(described, loop, Objective())
    truth = Truth(inertia_kg_m2=0.010, viscous_nm_s_rad=0.0, coulomb_nm=0.0, measurement_delay_s=0.002, torque_bandwidth_hz=150.0,
                  velocity_filter_hz=300.0, velocity_noise_rad_s=0.0)  # fmt: skip
    result = tune(servo, ServoSim(servo, truth), Objective(repeats=1), seed=seed)
    ceiling, inertia = result.verdicts["j"]["wn_max"], result.models["j"].inertia_kg_m2
    assert seed.natural_frequency(inertia) > ceiling  # the fixture's premise: the start sits above it
    assert result.gains["j"].natural_frequency(inertia) <= ceiling * (1 + 1e-6), result.notes
    assert result.gains["j"] != servo.gains, result.notes  # and the tune still finds something under the ceiling (3x better tracking)


def test_the_stop_floor_never_loosens_an_explicit_allocation():
    """The stop rule's 0.05 mrad floor must not override an explicit 0.02 mrad allocation (a stop regressing 0.01 -> 0.04 mrad).
    The floor applies only where the goal states no allocation."""

    from pidtuna.tune import rejections
    from pidtuna.types import Score

    def scored(stop: float, tracking: float) -> Score:
        return Score(stop_p50_mrad=stop, stop_p90_mrad=stop, stop_max_mrad=stop, stops=8, tracking_rms_mrad=tracking, max_error_mrad=tracking,
                     ringing_mrad=0.0, chatter_nm=0.0, saturation=0.0, overshoot=0.0, complete=True)  # fmt: skip

    gates = dict(ringing_mrad=2.0, chatter_nm=1.0)
    assert any("stop p90" in reason for reason in rejections(scored(0.04, 1.0), scored(0.01, 10.0), Objective(stop_allocation_mrad=0.02), **gates))
    assert not rejections(scored(0.008, 1.0), scored(0.0065, 3.0), Objective(), **gates)  # no allocation, under the floor


def test_a_run_with_a_broken_clock_is_not_complete():
    """One NaN timestamp empties the windowed trace; an empty run must not score complete (NaN stop and tracking)."""

    from pidtuna.types import Tape, Trace

    rows = 201
    t = np.arange(rows) / 100.0
    zeros = np.zeros(rows)
    trace = Trace(tape=Tape("t", "hold"), controller=Controller(Gains(1.0, 0.1)), t=t, q=zeros, qd=zeros, tau_nm=zeros, q_target=zeros,
                  qd_target=zeros, tau_ff_nm=zeros, torque_cap_nm=10.0)  # fmt: skip
    assert score(trace).complete
    broken = replace(trace, t=np.concatenate(([np.nan], t[1:])))
    assert not score(broken).complete
