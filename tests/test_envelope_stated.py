"""The Envelope states what a tune may do, or it is refused: no placeholder travel, speed or torque.

WHY (the owner's rule: "no artifical gaurds, we want to use things to the maximum of their datasheet"): the Envelope's defaults - travel
0.3 rad, speed 1 rad/s, torque 1 N.m - cited nothing. The torque one capped every run at min(1 N.m, the servo's datasheet limit), so a
servo rated above 1 N.m that left it out was held to 1 N.m in the sims' clamp, the tapes' easing, the chatter gate, the one-encoder-count
bound, the linear range and the oracle. Now travel and speed are stated (no tape can be planned without them) and an unstated torque cap
is the servo's own ``torque_limit_nm``, its datasheet figure.
"""

from __future__ import annotations

import math
import re
from dataclasses import replace
from pathlib import Path

import pytest

from pidtuna import Envelope, Gains, PlantModel, Servo, tapes
from pidtuna.oracle import true_loop
from pidtuna.plants.servo_sim import ServoSim, Truth
from pidtuna.types import Controller, Tape

# a geared pendulum rated well above 1 N.m (test_no_relative_guard's: 12.42 N.m peak, 4.42 N.m of gravity)
CAP_NM = 12.42
PENDULUM = Truth(inertia_kg_m2=0.120, viscous_nm_s_rad=0.087, coulomb_nm=1.12, static_nm=1.12, stribeck_speed_rad_s=0.25, gravity_sin_nm=4.42,
                 torque_bandwidth_hz=200.0, velocity_noise_rad_s=0.003)  # fmt: skip
MODEL = PlantModel(inertia_kg_m2=0.120, viscous_nm_s_rad=0.087, coulomb_nm=1.12, gravity_sin_nm=4.42)


def _pendulum(**envelope) -> Servo:
    stated = {"travel_rad": 0.3, "max_speed_rad_s": 2.0, "origin_rad": 0.0} | envelope
    return Servo(name="pendulum", gains=Gains.from_moteus(400.0, 8.0), torque_limit_nm=CAP_NM, envelope=Envelope(**stated))


def test_a_bare_envelope_is_refused():
    with pytest.raises(TypeError):
        Envelope()
    with pytest.raises(TypeError):
        Envelope(travel_rad=0.3)  # no speed: no tape can be planned
    with pytest.raises(TypeError):
        Envelope(max_speed_rad_s=1.0)  # no travel
    with pytest.raises(TypeError):
        Envelope(0.3, 1.0)  # keyword-only: a positional 1.0 must not read as a torque or a speed by accident


@pytest.mark.parametrize("field", ["travel_rad", "max_speed_rad_s"])
@pytest.mark.parametrize("value", [0.0, -0.3, math.nan, math.inf])
def test_travel_and_speed_are_finite_and_positive(field, value):
    stated = {"travel_rad": 0.3, "max_speed_rad_s": 1.0} | {field: value}
    with pytest.raises(ValueError, match=field):
        Envelope(**stated)


@pytest.mark.parametrize("value", [0.0, -1.0, math.nan])
def test_a_stated_torque_cap_is_positive(value):
    with pytest.raises(ValueError, match="max_torque_nm"):
        Envelope(travel_rad=0.3, max_speed_rad_s=1.0, max_torque_nm=value)


def test_an_unstated_torque_cap_is_the_servos_datasheet_limit():
    envelope = Envelope(travel_rad=0.3, max_speed_rad_s=2.0)
    assert envelope.max_torque_nm is None  # not stated
    assert envelope.gain_scale_range is None and envelope.kd_range is None and envelope.origin_rad is None
    assert _pendulum().torque_cap_nm == CAP_NM
    # a caller who states a lower cap still gets it; a higher one cannot lift the datasheet limit
    assert _pendulum(max_torque_nm=3.0).torque_cap_nm == 3.0
    assert _pendulum(max_torque_nm=50.0).torque_cap_nm == CAP_NM


def test_the_sim_clamps_at_the_datasheet_limit_when_the_envelope_states_none():
    servo = _pendulum()
    trace = ServoSim(servo, PENDULUM).run(Tape("hold", "hold", duration_s=0.2), Controller(servo.gains))
    assert trace.torque_cap_nm == CAP_NM  # was 1 N.m: min(the default 1 N.m, 12.42)
    # a joint holding 4.42 N.m of gravity at 0.3 rad needs more than 1 N.m: it is not eased onto the old default
    tape = Tape("reach", "waypoints", legs=((0.3, 1.0, 0.5),))
    assert tapes.within_torque(tape, servo, MODEL) == tape
    assert tapes.within_torque(tape, servo, MODEL) == tapes.within_torque(tape, _pendulum(max_torque_nm=CAP_NM), MODEL)


def test_the_oracles_true_loop_holds_the_datasheet_limit():
    servo = _pendulum()
    loop = true_loop(ServoSim(servo, PENDULUM), servo)
    assert loop is not None and loop.torque_cap_nm == CAP_NM


def test_the_arm_sims_clamp_at_each_joints_datasheet_limit():
    pytest.importorskip("mujoco")
    from pidtuna.plants.arm_truths import ur5e_arm
    from pidtuna.plants.mujoco_arm import ArmSim

    arm, truths, path = ur5e_arm()
    unstated = replace(arm, joints=tuple(replace(servo, envelope=replace(servo.envelope, max_torque_nm=None)) for servo in arm.joints))
    traces = ArmSim(unstated, truths, mjcf_path=path).run_arm({name: Tape(f"hold-{name}", "hold", duration_s=0.05) for name in ("elbow_joint",)}, {})
    assert {name: trace.torque_cap_nm for name, trace in traces.items()} == {servo.name: servo.torque_limit_nm for servo in arm.joints
                                                                              if servo.name in traces}  # fmt: skip


def test_no_module_reads_the_envelopes_torque_field_but_the_servos_cap():
    """WHY a source sweep: the 1 N.m placeholder reached nine call sites, each spelling min(envelope.max_torque_nm, torque_limit_nm) on its
    own; an unstated (None) cap must reach all of them through one rule (``Servo.torque_cap_nm``), and a new call site must not re-spell it."""

    root = Path(__file__).resolve().parents[1]
    readers = [f"{path.relative_to(root)}:{number}" for folder in ("src", "examples") for path in sorted((root / folder).rglob("*.py"))
               for number, line in enumerate(path.read_text().splitlines(), 1) if re.search(r"envelope\.max_torque_nm", line)
               and path.name != "types.py"]  # fmt: skip
    assert readers == [], readers
