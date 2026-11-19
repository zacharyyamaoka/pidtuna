"""The v2 contract's observable behaviour: pidtuna tunes kp and kd only, under a feed-forward the caller passes and the tuner holds
fixed in every run; out come PD gains as their own structure, never a feed-forward."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from pidtuna import Arm, Feedforward, Gains, Objective, Tuning, config, tapes, tune, tune_arm
from pidtuna.gains import board_spelling
from pidtuna.plants.demo_joints import demo_joint
from pidtuna.plants.servo_sim import ServoSim, Truth
from pidtuna.score import score
from pidtuna.types import Controller, Envelope, Servo

from conftest import Recording

FEEDFORWARD_KEYS = {"feedforward", "host_feedforward", "coulomb_nm", "band_rad_s", "gravity_sin_nm", "gravity_cos_nm", "ripple_cos_nm", "hold_coulomb_nm"}


def _keys(value) -> set[str]:
    if isinstance(value, dict):
        return set(value) | {key for item in value.values() for key in _keys(item)}
    if isinstance(value, list):
        return {key for item in value for key in _keys(item)}
    return set()


def test_tune_returns_a_tuning_whose_gains_are_pd_terms(lever_none):
    servo, _, tuning = lever_none
    assert isinstance(tuning, Tuning)
    assert set(tuning.gains) == set(tuning.before) == set(tuning.after) == {servo.name}
    gains = tuning.gains[servo.name]
    assert isinstance(gains, Gains) and gains.ki == 0.0 and not gains.integrates
    assert gains.kp > 0 and gains.kd >= 0


def test_the_passed_feedforward_is_in_every_controller_the_plant_played(lever_nominal):
    servo, plant, tuning, _, feedforward = lever_nominal
    assert len(plant.played) > 50  # identification, probes, rungs, candidates, verify
    assert {controller.feedforward for controller in plant.played} == {feedforward}
    # and the gains did vary: before and after differ only in kp and kd
    assert len({(controller.gains.kp, controller.gains.kd) for controller in plant.played}) >= 4
    assert any(controller.label == "as found" and controller.gains == servo.gains for controller in plant.played)


def test_no_feedforward_appears_in_the_output_or_in_gains_json(lever_nominal):
    servo, _, tuning, _, _ = lever_nominal
    assert all(type(gains) is Gains for gains in tuning.gains.values())
    assert tuning.ideal is None  # the recording plant hides its truth
    for verdict in tuning.verdicts.values():
        assert not _keys(verdict) & FEEDFORWARD_KEYS, verdict
    document = config.gains_document(tuning, servo)
    assert document["schema"] == "pidtuna/gains-1"
    text = json.dumps(document)
    assert not _keys(json.loads(text)) & FEEDFORWARD_KEYS
    joint = document["joints"][servo.name]
    assert set(joint["tuned"]["gains_si"]) == {"kp", "kd", "ki", "ilimit"} and joint["tuned"]["gains_si"]["ki"] == 0.0
    assert set(joint["model"]) >= {"inertia_kg_m2", "viscous_nm_s_rad"}  # the J and b the gains were mapped from, nothing more of the fit


def test_no_feedforward_and_a_nominal_one_both_tune(lever_none, lever_nominal):
    servo, _, none = lever_none
    _, _, nominal, _, _ = lever_nominal
    for tuning in (none, nominal):
        before, after = tuning.before[servo.name], tuning.after[servo.name]
        assert after.complete and after.stop_p90_mrad <= before.stop_p90_mrad and after.tracking_rms_mrad <= before.tracking_rms_mrad
    # the feed-forward really ran: the nominal model's gravity and friction terms track the lever far better than none, at the same gains
    assert nominal.before[servo.name].tracking_rms_mrad < 0.5 * none.before[servo.name].tracking_rms_mrad


def test_a_feedforward_term_the_plant_cannot_send_is_refused():
    servo, truth = demo_joint("lever")
    plant = ServoSim(servo, truth)
    plant.feedforward_terms = frozenset({"coulomb"})  # a runner that sends a Coulomb tanh only
    with pytest.raises(ValueError, match="gravity"):
        tune(servo, plant, Objective(repeats=1), feedforward=Feedforward(gravity_sin_nm=3.8), oracle=False)


def test_with_gains_returns_new_objects_and_never_mutates():
    servo, _ = demo_joint("lever")
    original = servo.gains
    new = Gains(kp=2 * original.kp, kd=original.kd)
    applied = servo.with_gains(new)
    assert applied is not servo and applied.gains == new and servo.gains == original
    arm = Arm(name="pair", joints=(servo, replace(servo, name="other")))
    moved = arm.with_gains({"other": new})
    assert moved is not arm and moved.joint("other").gains == new and moved.joint("lever").gains == original
    assert arm.joint("other").gains == original  # the original arm is untouched
    with pytest.raises(KeyError):
        arm.with_gains({"missing": new})


def test_on_an_integrating_board_the_output_is_its_ki_with_ilimit_0():
    """A runner cannot change ki per command: "no integrator" on a board with ki set is that ki with ilimit 0 (moteus holds the
    integral to +-ilimit), the same controller as ki 0 in the sim."""

    servo, truth = demo_joint("lever")
    board = servo.with_gains(replace(servo.gains, ki=2.0, ilimit=0.25))
    assert board_spelling(Gains(1.0, 0.1), board) == Gains(1.0, 0.1, ki=2.0, ilimit=0.0)
    assert board_spelling(Gains(1.0, 0.1), servo) == Gains(1.0, 0.1)  # a ki-0 board is untouched
    plant = ServoSim(board, truth)
    tape = tapes.evaluation(board, seed=0)[0]
    off, plain = (plant.run(tape, Controller(gains)) for gains in (Gains(20.0, 0.5, ki=2.0, ilimit=0.0), Gains(20.0, 0.5)))
    assert score(off).stop_p90_mrad == pytest.approx(score(plain).stop_p90_mrad, rel=1e-9)
    tuning = tune(board, plant, Objective(repeats=1), feedforward=None, oracle=False)
    gains = tuning.gains[board.name]
    assert gains.ki == 2.0 and gains.ilimit == 0.0 and not gains.integrates
    assert all(not event.gains.integrates for event in tuning.log.find(stage="refine", kind="candidate"))


class _UncoupledArm:
    """Independent ServoSim axes behind the ArmPlant seam, recording every controller each joint was asked to play."""

    def __init__(self, arm: Arm, truths: dict[str, Truth]):
        self.arm, self.truths = arm, truths
        self.played: dict[str, list[Controller]] = {servo.name: [] for servo in arm.joints}

    def joint(self, name: str, *, holds=None):
        return _Joint(ServoSim(self.arm.joint(name), self.truths[name]), self.played[name])

    def run_arm(self, tapes_by_joint, controllers):
        out = {}
        for name, tape in tapes_by_joint.items():
            controller = controllers.get(name) or self.arm.joint(name).as_found
            self.played[name].append(controller)
            out[name] = ServoSim(self.arm.joint(name), self.truths[name]).run(tape, controller)
        return out


class _Joint(Recording):
    """A recording joint that still shows its sim's truth (so ``tune_arm``'s oracle can fill ``ideal``)."""

    @property
    def truth(self):
        return self.sim.truth

    def with_seed(self, seed: int) -> "_Joint":
        return _Joint(self.sim.with_seed(seed), self.played)


def test_tune_arm_returns_per_joint_gains_under_a_fixed_feedforward():
    def axis(name: str) -> Servo:
        return Servo(name=name, gains=Gains(kp=4.0, kd=0.2), envelope=Envelope(travel_rad=0.3, max_speed_rad_s=1.0, max_torque_nm=5.0, origin_rad=0.0,
                     gain_scale_range=(0.25, 4.0)), torque_limit_nm=5.0)  # fmt: skip

    truth = Truth(inertia_kg_m2=0.02, viscous_nm_s_rad=0.02, coulomb_nm=0.05, torque_bandwidth_hz=500.0, velocity_noise_rad_s=0.0)
    arm = Arm(name="two uncoupled axes", joints=(axis("a"), axis("b")))
    plant = _UncoupledArm(arm, {"a": truth, "b": truth})
    held = {"a": Feedforward(coulomb_nm=0.04), "b": None}
    events = []
    tuning = tune_arm(plant, Objective(repeats=1), feedforward=held, observer=events.append)
    assert set(tuning.gains) == {"a", "b"} and all(type(gains) is Gains and gains.ki == 0.0 for gains in tuning.gains.values())
    assert {controller.feedforward for controller in plant.played["a"]} == {Feedforward(coulomb_nm=0.04)}
    assert {controller.feedforward for controller in plant.played["b"]} == {Feedforward()}
    assert set(tuning.before) == set(tuning.after) == {"a", "b"}
    assert tuning.ideal is not None and set(tuning.ideal) == {"a", "b"}  # each joint's sim knows its truth
    assert [event.to_json() for event in events] == [event.to_json() for event in tuning.log.events]
    assert {event.joint for event in tuning.log.find(stage="tune", kind="start")} == {"a", "b"}
    assert tuning.log.find(stage="arm", kind="after") and all(event.traces for event in tuning.log.find(stage="arm", kind="after"))
