"""tune_arm's coordinated check on fast ServoSim arms (no MuJoCo): small fixtures, each built to slip past one weaker rule."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from pidtuna import arm as armlib
from pidtuna.arm import tune_arm
from pidtuna.plants.servo_sim import ServoSim, Truth
from pidtuna.log import TuningLog
from pidtuna.types import Arm, Controller, Envelope, Gains, Objective, PlantModel, Servo, Tuning


def _pinned(servo, gains, model, verdict):
    """A per-joint tune pinned to ``gains`` (only tune_arm's coordinated check is under test)."""

    return Tuning(gains={servo.name: gains}, before={}, after={}, ideal=None, log=TuningLog(), models={servo.name: model}, verdicts={servo.name: verdict})


def _after_runs(result):
    """Each joint's coordinated runs of what was delivered, from the log (stage "arm", kind "after")."""

    return {event.joint: result.log.traces_of(event) for event in result.log.find(stage="arm", kind="after")}


class _UncoupledArm:
    """Independent ServoSim axes behind the ArmPlant seam: whatever one axis does, the others never feel it."""

    def __init__(self, arm: Arm, truths: dict[str, Truth]):
        self.arm, self.truths = arm, truths

    def joint(self, name: str, *, holds=None):
        return ServoSim(self.arm.joint(name), self.truths[name])

    def run_arm(self, tapes_by_joint, controllers):
        return {name: ServoSim(self.arm.joint(name), self.truths[name]).run(tape, controllers.get(name) or self.arm.joint(name).as_found)
                for name, tape in tapes_by_joint.items()}


def _axis(name: str) -> Servo:
    return Servo(name=name, gains=Gains(kp=1.0, kd=0.2), envelope=Envelope(travel_rad=0.3, max_speed_rad_s=1.0, max_torque_nm=10.0, origin_rad=0.0,
                 gain_scale_range=(0.01, 100.0)), torque_limit_nm=10.0)  # fmt: skip


def test_tune_arm_never_delivers_a_joint_that_rings_on_its_own_even_when_its_factory_gains_ring_too(monkeypatch):
    """Two uncoupled axes (J 0.05, factory kp 1 / kd 0.2, proposal kp 10 / kd 0.6, no friction, 10 N.m cap) ring 2.6-3.6 mrad (here kd
    0.3, which rings past the cap on every axis); a cap relative to the as-found arm would let them through because the soft factory
    gains ring too. Past the cap the joint is replayed with its partners holding still - ringing there is its own."""

    arm = Arm(name="two uncoupled axes", joints=(_axis("a"), _axis("b")))
    truth = Truth(inertia_kg_m2=0.05, viscous_nm_s_rad=0.0, coulomb_nm=0.0, encoder_counts_per_output_rev=1e12, measurement_delay_s=0.0,
                  velocity_noise_rad_s=0.0, torque_bandwidth_hz=1e9, velocity_filter_hz=1e9)  # fmt: skip
    plant = _UncoupledArm(arm, {"a": truth, "b": truth})
    proposal = Gains(kp=10.0, kd=0.3)  # zeta ~0.2: rings past 2 mrad on its own, less than 1.5x the factory arm's 4-6 mrad

    def pinned(servo, joint_plant, goal, **_):
        return _pinned(servo, proposal, PlantModel(inertia_kg_m2=0.05, viscous_nm_s_rad=0.0, coulomb_nm=0.0), {"ringing_threshold_mrad": 0.05})  # fmt: skip

    monkeypatch.setattr(armlib, "tune", pinned)
    goal = Objective(repeats=1)
    result = tune_arm(plant, goal, oracle=False)
    for name, delivered in result.gains.items():
        assert delivered == arm.joint(name).gains or result.after[name].ringing_mrad <= goal.ringing_cap_mrad, (name, result.after[name], result.notes)
        assert delivered != proposal  # the ringing proposal itself is never what comes back


class _InertiaCoupledArm:
    """Two joints sharing an inertia matrix (no friction, no delay): each joint's torque moves the other."""

    RATE_HZ, TICK_S = 100.0, 1e-3

    def __init__(self, arm: Arm, inertia: np.ndarray, cap_nm: float = 10.0):
        self.arm, self.inverse, self.cap = arm, np.linalg.inv(inertia), cap_nm

    def joint(self, name: str, *, holds=None):
        return None  # the per-joint tunes are pinned in these tests; only the coordinated check plays this plant

    def run_arm(self, tapes_by_joint, controllers):
        from pidtuna import tapes as tape_math
        from pidtuna.types import Trace

        names = [servo.name for servo in self.arm.joints]
        rows = int(max(tape_math.duration_s(tapes_by_joint[name]) for name in names) * self.RATE_HZ) + 1
        t = np.arange(rows) / self.RATE_HZ
        refs = [tape_math.render(tapes_by_joint[name], t) for name in names]
        gains = [(controllers.get(name) or self.arm.joint(name).as_found).gains for name in names]
        q, qd = np.zeros(2), np.zeros(2)
        log = {name: {key: [] for key in ("q", "qd", "tau")} for name in names}
        ticks = int(round(1.0 / (self.RATE_HZ * self.TICK_S)))
        for row in range(rows):
            for tick in range(ticks):
                target = np.array([refs[index][0][row] + refs[index][1][row] * tick * self.TICK_S for index in range(2)])
                tau = np.clip([-gains[index].kp * (q[index] - target[index]) - gains[index].kd * (qd[index] - refs[index][1][row]) for index in range(2)],
                              -self.cap, self.cap)
                if tick == 0:
                    for index, name in enumerate(names):
                        log[name]["q"].append(q[index]), log[name]["qd"].append(qd[index]), log[name]["tau"].append(tau[index])
                qd = qd + self.TICK_S * (self.inverse @ tau)
                q = q + self.TICK_S * qd
        out = {}
        for index, name in enumerate(names):
            out[name] = Trace(tape=tapes_by_joint[name], controller=controllers.get(name) or self.arm.joint(name).as_found, t=t, q=np.array(log[name]["q"]),
                              qd=np.array(log[name]["qd"]), tau_nm=np.array(log[name]["tau"]), q_target=refs[index][0], qd_target=refs[index][1],
                              tau_ff_nm=np.zeros(rows), torque_cap_nm=self.cap)  # fmt: skip
        return out


def test_tune_arm_never_delivers_an_arm_that_rings_with_every_target_still(monkeypatch):
    """Two inertia-coupled joints (M [[0.05, 0.04], [0.04, 0.05]], factory kp 1 / kd 0.2, proposals kp 3 / kd 0.6), each quiet replayed
    alone, ring 3.1 mrad together while BOTH targets are stationary - and a cap relative to the soft factory arm, which rings too, would
    deliver them. With every target still, nothing excuses ringing past the cap."""

    arm = Arm(name="two inertia-coupled joints", joints=(_axis("a"), _axis("b")))
    plant = _InertiaCoupledArm(arm, np.array([[0.05, 0.04], [0.04, 0.05]]))
    proposal = Gains(kp=3.0, kd=0.6)

    def pinned(servo, joint_plant, goal, **_):
        return _pinned(servo, proposal, PlantModel(inertia_kg_m2=0.05, viscous_nm_s_rad=0.0, coulomb_nm=0.0), {"ringing_threshold_mrad": 0.05})  # fmt: skip

    monkeypatch.setattr(armlib, "tune", pinned)
    goal = Objective(repeats=1)
    result = tune_arm(plant, goal, oracle=False)
    still = armlib.still_ringing(_after_runs(result))
    for name, delivered in result.gains.items():
        assert delivered != proposal, result.notes
        if delivered != arm.joint(name).gains:  # whatever was delivered beyond as found must not ring with every target still
            assert still[name] is not None and still[name] <= goal.ringing_cap_mrad, (name, still, result.notes)


def test_an_explicit_ringing_limit_is_not_relaxed_by_how_the_as_found_arm_rings(monkeypatch):
    """Objective(ringing_mrad=0.05) on two uncoupled axes: proposals ringing ~0.5 mrad must not go through on a limit raised by the factory
    arm's own ringing. With every target still the explicit limit holds."""

    arm = Arm(name="two uncoupled axes", joints=(_axis("a"), _axis("b")))
    truth = Truth(inertia_kg_m2=0.05, viscous_nm_s_rad=0.0, coulomb_nm=0.0, encoder_counts_per_output_rev=1e12, measurement_delay_s=0.0,
                  velocity_noise_rad_s=0.0, torque_bandwidth_hz=1e9, velocity_filter_hz=1e9)  # fmt: skip
    plant = _UncoupledArm(arm, {"a": truth, "b": truth})
    proposal = Gains(kp=10.0, kd=0.8)

    def pinned(servo, joint_plant, goal, **_):
        return _pinned(servo, proposal, PlantModel(inertia_kg_m2=0.05, viscous_nm_s_rad=0.0, coulomb_nm=0.0), {"ringing_threshold_mrad": 0.05})  # fmt: skip

    monkeypatch.setattr(armlib, "tune", pinned)
    goal = Objective(repeats=1, ringing_mrad=0.05)
    result = tune_arm(plant, goal, oracle=False)
    still = armlib.still_ringing(_after_runs(result))
    # WHY not None: this fixture logs each axis only through its own tape; a gate that skipped every set would read None and this
    # test would pass with 0.47 / 0.58 mrad delivered
    assert all(value is not None for value in still.values()), still
    for name, delivered in result.gains.items():
        if delivered != arm.joint(name).gains:
            assert still[name] <= 0.05, (name, still, result.notes)


def test_saturation_is_compared_set_by_set_against_the_same_sets_as_found_run():
    """As found 10 % on set 1 and 0 % on set 2; a proposal at 0 % and 9 % must not pass on a comparison of worst cases."""

    from pidtuna.types import Tape, Trace

    def run(saturated_share: float) -> Trace:
        rows = 200
        tau = np.zeros(rows)
        tau[: int(saturated_share * rows)] = 10.0
        zeros = np.zeros(rows)
        return Trace(tape=Tape("t", "hold"), controller=Controller(Gains(1.0, 0.1)), t=np.arange(rows) / 100.0, q=zeros, qd=zeros, tau_nm=tau,
                     q_target=zeros, qd_target=zeros, tau_ff_nm=zeros, torque_cap_nm=10.0)  # fmt: skip

    assert armlib.saturates_beyond([run(0.0), run(0.09)], [run(0.10), run(0.0)], 0.02)
    assert not armlib.saturates_beyond([run(0.10), run(0.0)], [run(0.10), run(0.0)], 0.02)


class _OwnTapeLengthArm(_InertiaCoupledArm):
    """The inertia-coupled arm, but each joint logged only through its OWN tape's duration (the simulation itself is unchanged):
    a plant whose per-joint logs differ in length."""

    def run_arm(self, tapes_by_joint, controllers):
        from pidtuna import tapes as tape_math

        out = super().run_arm(tapes_by_joint, controllers)
        trimmed = {}
        for name, trace in out.items():
            keep = trace.t <= tape_math.duration_s(tapes_by_joint[name]) + 1e-9
            trimmed[name] = replace(trace, **{key: getattr(trace, key)[keep] for key in ("t", "q", "qd", "tau_nm", "q_target", "qd_target", "tau_ff_nm")})
        return trimmed


def test_unequal_log_lengths_do_not_bypass_the_all_still_gate(monkeypatch):
    """With each joint's trace kept only through its own tape, every set has unequal lengths; an all-still gate that skipped them all
    (None) would deliver both kp 3 / kd 0.6 proposals ringing 3.2 mrad on the common overlap."""

    arm = Arm(name="two inertia-coupled joints", joints=(_axis("a"), _axis("b")))
    plant = _OwnTapeLengthArm(arm, np.array([[0.05, 0.04], [0.04, 0.05]]))
    proposal = Gains(kp=3.0, kd=0.6)

    def pinned(servo, joint_plant, goal, **_):
        return _pinned(servo, proposal, PlantModel(inertia_kg_m2=0.05, viscous_nm_s_rad=0.0, coulomb_nm=0.0), {"ringing_threshold_mrad": 0.05})  # fmt: skip

    monkeypatch.setattr(armlib, "tune", pinned)
    goal = Objective(repeats=1)
    result = tune_arm(plant, goal, oracle=False)
    still = armlib.still_ringing(_after_runs(result))
    assert all(value is not None for value in still.values()), still
    for name, delivered in result.gains.items():
        assert delivered != proposal, result.notes
        if delivered != arm.joint(name).gains:
            assert still[name] <= goal.ringing_cap_mrad, (name, still, result.notes)


def _held(t: np.ndarray, error: np.ndarray, *, prelude_s: float = 0.0):
    from pidtuna.types import Tape, Trace

    zeros = np.zeros(len(t))
    return Trace(tape=Tape("t", "hold"), controller=Controller(Gains(1.0, 0.1)), t=t, q=error, qd=zeros, tau_nm=zeros, q_target=zeros,
                 qd_target=zeros, tau_ff_nm=zeros, torque_cap_nm=10.0, prelude_s=prelude_s)  # fmt: skip


def test_all_still_rows_are_paired_by_timestamp_not_by_row_index():
    """Equal-length traces whose clocks are 2 s apart, paired row by row, read joint b's 5 mrad sinusoid inside the stretch both hold
    still as 0. On a moving target at a's rows 0-2 s (b's rows are all still) the shared still span is 2-4 s."""

    rows = np.arange(400) / 100.0
    a_q_target_moving = np.where(rows < 2.0, 0.01 * rows, 0.02)
    a = replace(_held(rows, np.full(400, 0.02)), q_target=a_q_target_moving, qd_target=np.where(rows < 2.0, 0.01, 0.0))
    shifted = rows + 2.0  # b's clock runs 2-6 s
    b = _held(shifted, np.where(shifted < 4.0, 5e-3 * np.sin(2 * np.pi * 7.0 * shifted), 0.0))
    still = armlib.still_ringing({"a": [a], "b": [b]})
    assert still["b"] is not None and still["b"] > 2.0, still  # the 5 mrad sinusoid (3.5 mrad RMS) in the shared 2-4 s stretch


def test_a_prelude_is_not_charged_to_the_all_still_gate():
    """Oscillation confined to a 2 s prelude (the move to the tape's origin) must not read 3.5 mrad against a quiet 1 s tape."""

    rows = np.arange(300) / 100.0
    error = np.where(rows < 2.0, 5e-3 * np.sin(2 * np.pi * 7.0 * rows), 0.0)
    still = armlib.still_ringing({"a": [_held(rows, error, prelude_s=2.0)], "b": [_held(rows, np.zeros(300), prelude_s=2.0)]})
    assert still["a"] is not None and still["a"] < 0.01, still


class _NeverTogetherArm(_UncoupledArm):
    """Uncoupled axes whose logs never share a clock (joint b's 1000 s later): no stretch has every target still."""

    def run_arm(self, tapes_by_joint, controllers):
        out = super().run_arm(tapes_by_joint, controllers)
        return {name: (replace(trace, t=trace.t + 1000.0) if name == "b" else trace) for name, trace in out.items()}


def test_a_joint_never_seen_with_every_target_still_is_not_delivered(monkeypatch):
    """None from the all-still gate means 'not checked' and must not let a changed joint through; not proven, not delivered."""

    arm = Arm(name="two uncoupled axes", joints=(_axis("a"), _axis("b")))
    truth = Truth(inertia_kg_m2=0.05, viscous_nm_s_rad=0.0, coulomb_nm=0.0, encoder_counts_per_output_rev=1e12, measurement_delay_s=0.0,
                  velocity_noise_rad_s=0.0, torque_bandwidth_hz=1e9, velocity_filter_hz=1e9)  # fmt: skip
    plant = _NeverTogetherArm(arm, {"a": truth, "b": truth})
    proposal = Gains(kp=10.0, kd=1.4)  # critically damped: only the missing all-still evidence can refuse it

    def pinned(servo, joint_plant, goal, **_):
        return _pinned(servo, proposal, PlantModel(inertia_kg_m2=0.05, viscous_nm_s_rad=0.0, coulomb_nm=0.0), {"ringing_threshold_mrad": 2.0})  # fmt: skip

    monkeypatch.setattr(armlib, "tune", pinned)
    result = tune_arm(plant, Objective(repeats=1), oracle=False)
    assert all(delivered == arm.joint(name).gains for name, delivered in result.gains.items()), result.notes
    assert any("never seen with every target still" in note for note in result.notes), result.notes


def test_each_joint_is_measured_on_its_own_samples():
    """Joint a logged at 100 Hz, joint b at 1 kHz with a coupled 50 Hz oscillation of 5 mrad (3.5 mrad RMS); read on a's clock, b's
    ringing is sampled at the oscillation's zero crossings and reads zero."""

    slow, fast = np.arange(400) / 100.0, np.arange(4000) / 1000.0
    a = _held(slow, np.zeros(len(slow)))
    b = _held(fast, 5e-3 * np.sin(2 * np.pi * 50.0 * fast))
    still = armlib.still_ringing({"a": [a], "b": [b]})
    assert still["b"] is not None and still["b"] > 3.0, still
    assert armlib.still_ringing({"b": [b], "a": [a]})["b"] == pytest.approx(still["b"])  # the order of the joints changes nothing


class _NaNProposalArm(_UncoupledArm):
    """Uncoupled axes whose telemetry is NaN whenever a proposed controller runs (logged "complete")."""

    def __init__(self, arm, truths, proposal):
        super().__init__(arm, truths)
        self.proposal = proposal

    def run_arm(self, tapes_by_joint, controllers):
        out = super().run_arm(tapes_by_joint, controllers)
        return {name: (replace(trace, q=np.full(len(trace.q), np.nan)) if (controllers.get(name) and controllers[name].gains == self.proposal) else trace)
                for name, trace in out.items()}


def test_nan_telemetry_is_not_a_pass(monkeypatch):
    """NaN positions under reason "complete" score NaN, every gate comparison comes out False, and both proposals would be delivered
    with no back-off."""

    from pidtuna.score import score

    arm = Arm(name="two uncoupled axes", joints=(_axis("a"), _axis("b")))
    truth = Truth(inertia_kg_m2=0.05, viscous_nm_s_rad=0.0, coulomb_nm=0.0, encoder_counts_per_output_rev=1e12, measurement_delay_s=0.0,
                  velocity_noise_rad_s=0.0, torque_bandwidth_hz=1e9, velocity_filter_hz=1e9)  # fmt: skip
    proposal = Gains(kp=10.0, kd=1.4)
    plant = _NaNProposalArm(arm, {"a": truth, "b": truth}, proposal)

    def pinned(servo, joint_plant, goal, **_):
        return _pinned(servo, proposal, PlantModel(inertia_kg_m2=0.05, viscous_nm_s_rad=0.0, coulomb_nm=0.0), {"ringing_threshold_mrad": 2.0})  # fmt: skip

    monkeypatch.setattr(armlib, "tune", pinned)
    result = tune_arm(plant, Objective(repeats=1), oracle=False)
    for name, delivered in result.gains.items():
        assert delivered != proposal, result.notes  # the controller whose telemetry proved nothing is never delivered
        assert all(np.all(np.isfinite(trace.q)) for trace in _after_runs(result)[name])  # what was delivered was seen
    nan_run = _held(np.arange(100) / 100.0, np.full(100, np.nan))
    assert not score(nan_run).complete


def _stiff_axis(name: str, kp: float, kd: float) -> Servo:
    return Servo(name=name, gains=Gains(kp=kp, kd=kd), envelope=Envelope(travel_rad=0.3, max_speed_rad_s=1.0, max_torque_nm=10.0, origin_rad=0.0,
                 gain_scale_range=(0.01, 100.0)), torque_limit_nm=10.0)  # fmt: skip


def test_the_arm_never_delivers_a_joint_above_its_deploy_ceiling(monkeypatch):
    """The arm's back-off softens 0.8x and must re-apply the deploy ceiling the joint's sweep measured (else an as-found kp 100 joint
    backed off to wn 36 over a ceiling of 20 is delivered); a proposal above it likewise."""

    arm = Arm(name="two uncoupled axes", joints=(_stiff_axis("a", 10.0, 1.0), _stiff_axis("b", 10.0, 1.0)))
    truth = Truth(inertia_kg_m2=0.05, viscous_nm_s_rad=0.0, coulomb_nm=0.0, encoder_counts_per_output_rev=1e12, measurement_delay_s=0.0,
                  velocity_noise_rad_s=0.0, torque_bandwidth_hz=1e9, velocity_filter_hz=1e9)  # fmt: skip
    plant = _UncoupledArm(arm, {"a": truth, "b": truth})
    proposal = Gains(kp=100.0, kd=4.0)  # wn 45, zeta 0.9: well damped, quiet - only the ceiling can refuse it

    def pinned(servo, joint_plant, goal, **_):
        return _pinned(servo, proposal, PlantModel(inertia_kg_m2=0.05, viscous_nm_s_rad=0.0, coulomb_nm=0.0), {"ringing_threshold_mrad": 2.0, "wn_max": 20.0})  # fmt: skip

    monkeypatch.setattr(armlib, "tune", pinned)
    result = tune_arm(plant, Objective(repeats=1), oracle=False)
    for name, delivered in result.gains.items():
        assert delivered.natural_frequency(0.05) <= 20.0 * (1 + 1e-6) or delivered == arm.joint(name).gains, (name, result.notes)
    # the note names the bandwidth it backed off to, not 0.8x the old one ("wn 35.8" for a joint delivered at 20)
    assert any("backed off to wn 20 rad/s" in note for note in result.notes), result.notes


def test_the_arm_holds_a_changed_joint_to_the_single_axis_stop_and_tracking_rules(monkeypatch):
    """Scored on combined cost alone, a changed joint would be delivered with a stop of 1.5 mrad over a 1.0 mrad allocation because
    tracking improved 4x - the single-axis gate refuses exactly that."""

    arm = Arm(name="two uncoupled axes", joints=(_axis("a"), _axis("b")))
    truth = Truth(inertia_kg_m2=0.05, viscous_nm_s_rad=0.0, coulomb_nm=0.0, encoder_counts_per_output_rev=1e12, measurement_delay_s=0.0,
                  velocity_noise_rad_s=0.0, torque_bandwidth_hz=1e9, velocity_filter_hz=1e9)  # fmt: skip
    plant = _UncoupledArm(arm, {"a": truth, "b": truth})
    proposal = Gains(kp=10.0, kd=1.4)

    def pinned(servo, joint_plant, goal, **_):
        return _pinned(servo, proposal, PlantModel(inertia_kg_m2=0.05, viscous_nm_s_rad=0.0, coulomb_nm=0.0), {"ringing_threshold_mrad": 2.0})  # fmt: skip

    real_scores = armlib._scores

    def scored(traces):  # the proposal stops at 1.5 mrad and tracks at 1.5; as found stops at 1.0 and tracks at 5.8
        out = real_scores(traces)
        for name, runs in traces.items():
            mine = runs[0].controller.gains == proposal
            out[name] = replace(out[name], stop_p90_mrad=1.5 if mine else 1.0, tracking_rms_mrad=1.5 if mine else 5.8)
        return out

    monkeypatch.setattr(armlib, "tune", pinned)
    monkeypatch.setattr(armlib, "_scores", scored)
    result = tune_arm(plant, Objective(repeats=1, stop_allocation_mrad=1.0), oracle=False)
    assert all(delivered != proposal for delivered in result.gains.values()), result.notes


def test_a_partners_change_may_not_push_an_unchanged_joint_past_its_gates(monkeypatch):
    """Only joint a changes; b keeps its as-found controller but its stop goes 1.0 -> 1.5 mrad over a 1.0 mrad allocation (tracking
    5.7 -> 1.6) - stop rules applied only to changed joints would deliver it. b's gates hold whenever anything in the arm changed,
    and the joints that changed are what backs off."""

    arm = Arm(name="two uncoupled axes", joints=(_axis("a"), _axis("b")))
    truth = Truth(inertia_kg_m2=0.05, viscous_nm_s_rad=0.0, coulomb_nm=0.0, encoder_counts_per_output_rev=1e12, measurement_delay_s=0.0,
                  velocity_noise_rad_s=0.0, torque_bandwidth_hz=1e9, velocity_filter_hz=1e9)  # fmt: skip
    plant = _UncoupledArm(arm, {"a": truth, "b": truth})
    proposal = Gains(kp=10.0, kd=1.4)

    def pinned(servo, joint_plant, goal, **_):
        tuned = proposal if servo.name == "a" else servo.gains
        return _pinned(servo, tuned, PlantModel(inertia_kg_m2=0.05, viscous_nm_s_rad=0.0, coulomb_nm=0.0), {"ringing_threshold_mrad": 2.0})  # fmt: skip

    real_scores = armlib._scores

    def scored(traces):  # a's exact proposal moves b's stops: 1.0 -> 1.5 mrad, tracking 5.7 -> 1.6
        out = real_scores(traces)
        pushed = traces["a"][0].controller.gains == proposal
        out["b"] = replace(out["b"], stop_p90_mrad=1.5 if pushed else 1.0, tracking_rms_mrad=1.567 if pushed else 5.69)
        return out

    monkeypatch.setattr(armlib, "tune", pinned)
    monkeypatch.setattr(armlib, "_scores", scored)
    result = tune_arm(plant, Objective(repeats=1, stop_allocation_mrad=1.0), oracle=False)
    assert result.gains["a"] != proposal, result.notes
    assert result.after["b"].stop_p90_mrad <= 1.0, (result.after["b"], result.notes)


def test_a_run_with_no_stops_proves_nothing(monkeypatch):
    """Traces holding one quiet target score stops=0 and stop p90 NaN, and NaN passes every comparison. No stop evidence, no
    delivery; the single-axis gate refuses it too."""

    from pidtuna.tune import rejections

    arm = Arm(name="two uncoupled axes", joints=(_axis("a"), _axis("b")))
    truth = Truth(inertia_kg_m2=0.05, viscous_nm_s_rad=0.0, coulomb_nm=0.0, encoder_counts_per_output_rev=1e12, measurement_delay_s=0.0,
                  velocity_noise_rad_s=0.0, torque_bandwidth_hz=1e9, velocity_filter_hz=1e9)  # fmt: skip
    plant = _UncoupledArm(arm, {"a": truth, "b": truth})
    proposal = Gains(kp=10.0, kd=1.4)

    def pinned(servo, joint_plant, goal, **_):
        return _pinned(servo, proposal, PlantModel(inertia_kg_m2=0.05, viscous_nm_s_rad=0.0, coulomb_nm=0.0), {"ringing_threshold_mrad": 2.0})  # fmt: skip

    real_scores = armlib._scores

    def scored(traces):
        out = real_scores(traces)
        for name, runs in traces.items():
            if runs[0].controller.gains == proposal:
                out[name] = replace(out[name], stops=0, stop_p50_mrad=math.nan, stop_p90_mrad=math.nan, stop_max_mrad=math.nan)
        return out

    monkeypatch.setattr(armlib, "tune", pinned)
    monkeypatch.setattr(armlib, "_scores", scored)
    result = tune_arm(plant, Objective(repeats=1), oracle=False)
    assert all(delivered != proposal for delivered in result.gains.values()), result.notes
    blind = replace(result.before["a"], stops=0, stop_p90_mrad=math.nan)
    assert "no stop evidence" in rejections(blind, result.before["a"], Objective(), ringing_mrad=2.0, chatter_nm=1.0)


def test_best_finishing_never_delivers_a_combination_that_tripped():
    """2026-11-13, the full arm: the as-found arm tripped the coordinated check and the fallback reverted to it. best_finishing picks
    the combination no joint's guard stopped, by least stop + tracking; a partner's "stopped (...)" is not its own trip."""

    import math as _math

    import numpy as _np

    from pidtuna.arm import best_finishing, own_trip
    from pidtuna.types import Controller as _C, Gains as _G, Score as _S, Tape as _T, Trace as _Tr

    def trace(reason):
        t = _np.zeros(3)
        return _Tr(tape=_T("x", "hold", duration_s=1.0), controller=_C(_G(1.0, 0.1)), t=t, q=t, qd=t, tau_nm=t, q_target=t, qd_target=t,
                   tau_ff_nm=t, torque_cap_nm=1.0, reason=reason)

    def score(stop, tracking):
        return _S(stop_p50_mrad=stop, stop_p90_mrad=stop, stop_max_mrad=stop, stops=3, tracking_rms_mrad=tracking, max_error_mrad=tracking, ringing_mrad=0.0,
                  chatter_nm=0.0, saturation=0.0, overshoot=0.0, complete=True)

    as_found = ({"a": "af", "b": "af"}, {"a": score(_math.nan, 300.0), "b": score(_math.nan, 50.0)}, {"a": [trace("travel")], "b": [trace("stopped (a travel)")]})
    tuned = ({"a": "t", "b": "t"}, {"a": score(5.0, 4.0), "b": score(20.0, 10.0)}, {"a": [trace("complete")], "b": [trace("complete")]})
    softer = ({"a": "s", "b": "s"}, {"a": score(9.0, 7.0), "b": score(40.0, 20.0)}, {"a": [trace("complete")], "b": [trace("complete")]})
    assert own_trip(as_found[2]["a"]) and not own_trip(as_found[2]["b"])
    assert best_finishing([as_found, softer, tuned], ["a", "b"]) is tuned
    assert best_finishing([as_found], ["a", "b"]) is None


def test_the_arm_back_off_bisects_between_the_last_passing_and_first_failing_bandwidth():
    """Round 3, hand_6 f1_j0: fixed 0.8x back-offs took the joint from wn 802 to 263 rad/s (kp 16.8) in five rounds, while the oracle's
    ideal passed the same coordinated check at kp 35. Once the arm passes, each backed-off joint bisects between its passing bandwidth and
    the one that last failed, keeping a probe only if the whole check still passes."""

    from pidtuna.arm import REFINE_STEPS, refine_bandwidth

    limit = 300.0
    best = refine_bandwidth(256.0, 320.0, lambda wn: wn <= limit)
    assert 256.0 < best <= limit and best >= limit / (320.0 / 256.0) ** (0.5**REFINE_STEPS)
    assert refine_bandwidth(256.0, 320.0, lambda wn: False) == 256.0  # nothing higher passes: it stays where it passed


def test_a_finger_pushed_by_its_partner_is_not_backed_off_to_the_factory_gains():
    """hand_6 under its first description, finger f1: the coordinated check read f1_j1's hold moving 0.11 mrad at 2.5 Hz while its partner
    moved - against coupled modes of 41 and 52 Hz - and blamed it. Each back-off made it worse (the push over a softer hold), and after five
    the joint went back to the factory gains, 346 mrad of tracking. Replayed alone it is quiet: it is pushed, not ringing, and keeps its tune."""

    from pidtuna.arm import tune_arm
    from pidtuna.plants.morphologies import case

    hand = case("hand_6", description_seed=0)
    tuning = tune_arm(hand.arm_plant, hand.objective, feedforward=hand.feedforward, seeds=hand.seed, oracle=False)
    servo = hand.arm_plant.arm.joint("f1_j1")
    delivered = tuning.gains["f1_j1"]
    assert (delivered.kp, delivered.kd) != (servo.gains.kp, servo.gains.kd), "reverted to the factory gains"
    assert not any("f1_j1: coordinated motion" in note for note in tuning.notes), [note for note in tuning.notes if "f1_j1" in note]


def test_a_gain_margin_bound_finger_reaches_its_lower_damping_ceiling():
    """hand_6 under its first description, f1_j0 (regret 0.40): the gain-margin ceiling was computed at the stated zeta 0.8 (wn 283 on its
    model) and capped every damping in the grid, but at the band's floor the same margin allows a higher bandwidth - where the oracle's
    search sat (zeta 0.70, kp 35.4 against the delivered 26.2). Each damping now gets its own ceiling: the grid's lowest damping plays above
    the stated damping's ceiling, and whatever is delivered still holds every rule on the truth within the admissibility slack."""

    from pidtuna.arm import tune_arm
    from pidtuna.oracle import rules_on_truth
    from pidtuna.plants.morphologies import case

    hand = case("hand_6", description_seed=0)
    tuning = tune_arm(hand.arm_plant, hand.objective, feedforward=hand.feedforward, seeds=hand.seed, oracle=False)
    servo, plant = hand.arm_plant.arm.joint("f1_j0"), hand.arm_plant.joint("f1_j0", holds={})
    stated_ceiling = tuning.log.find(stage="sweep", kind="limit", joint="f1_j0")[-1].data["wn_max"]
    grid = [event.data for event in tuning.log.find(stage="refine", kind="candidate", joint="f1_j0") if event.data.get("pass") == "gains"]
    lowest = min(row["zeta"] for row in grid)
    assert max(row["wn"] for row in grid if abs(row["zeta"] - lowest) < 1e-3) > 1.03 * stated_ceiling, (stated_ceiling, grid)
    assert all(entry["ratio"] <= 1.05 for entry in rules_on_truth(plant, servo, tuning.gains["f1_j0"], hand.objective).values())
