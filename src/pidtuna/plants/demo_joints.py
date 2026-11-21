"""Demo joints: single-axis servos with plausible hidden truths, for ``ServoSim`` and the ``pidtuna sim`` command.

The joint parameters here are illustrative, not measurements of any specific product. They are round numbers in the regime of a
small geared servo - plausible hidden truths for the tuner to find, not fits. Output frame, SI. Each description states its board's
loop and its gearbox's dead band (``described_loop``), as a real one would; the model terms are left for the tune to identify.

- ``lever``: a geared servo (10:1 planetary) on a 0.12 kg.m2 lever with 4 N.m of gravity (more than its 3 N.m cap).
- ``conveyor``: a belt conveyor as a linear axis (``plants/conveyor_truths.py``).
"""

from __future__ import annotations

from dataclasses import replace

from ..analytic import LoopModel, loop_of_truth
from ..types import Envelope, Gains, Servo
from .conveyor_truths import conveyor
from .servo_sim import Truth

GEARBOX_NOISE_RAD_S = 0.003


def _rigid() -> dict[str, tuple[Servo, Truth]]:
    return {
        "lever": (
            Servo(
                name="lever",
                gains=Gains.from_moteus(100.0, 2.0),
                envelope=Envelope(travel_rad=0.3, max_speed_rad_s=2.0, max_torque_nm=3.0, origin_rad=-0.25),
                torque_limit_nm=3.0,
                part="geared servo, 10:1 planetary",
                gear_ratio=10.0,
            ),
            Truth(
                inertia_kg_m2=0.12,
                viscous_nm_s_rad=0.06,
                coulomb_nm=0.6,
                static_nm=0.8,
                stribeck_speed_rad_s=0.25,
                gravity_sin_nm=4.0,
                torque_bandwidth_hz=250.0,
                velocity_noise_rad_s=GEARBOX_NOISE_RAD_S,
            ),
        ),
    }


# The gearbox each geared joint gets (two masses; see servo_sim.Truth): 0.002 kg.m2 of rotor reflected through 10:1 on the motor
# side, the rest on the link, a 5000 N.m/rad spring and 1 mrad of backlash. WHY keep it: a rigid plant never rings, so without
# the gearbox's resonance the bandwidth sweep would have no edge to find.
GEARBOX = {
    "lever": {"gear_stiffness_nm_rad": 5000.0, "gear_damping_nm_s_rad": 0.3, "link_inertia_fraction": 1 - 0.002 / 0.12, "backlash_rad": 0.001},
}

# Each board's SIGNED rotor turns per output turn (the slope of unwrapped rotor_rev against q / 2 pi): what target-keyed cogging
# needs, and a runner should refuse to guess the sign.
ROTOR_PER_OUTPUT = {"lever": 10.0}

# Each joint's stop-accuracy budget (stop p90, mrad) - the ``Objective.stop_allocation_mrad`` the ``pidtuna sim`` command tunes to.
STOP_ALLOCATION_MRAD = {"lever": 4.0}

NAMES = ("lever", "conveyor")


def described_loop(servo: Servo, truth: Truth) -> LoopModel:
    """The board's loop as its configuration states it - delay, current-loop bandwidth, velocity filter, control rate, one encoder count -
    and the gearbox datasheet's dead band. No sensor noise: a description states none (the tune's chatter gate measures it).

    WHY a demo states its loop (``pidtuna sim lever`` at pidtuna 5db5ceb): without it the tune could apply neither the gain margin nor one
    encoder count, and without the gearbox's 1 mrad of backlash its linear-range budget read 116 N.m/rad where the truth's is 90 - it
    delivered kp 45.7 / kd 2.98, 17.8 % past the linear range on the truth. A real description of a configured board on a catalogue gearbox
    states both (the oracle cases' descriptions do: ``morphologies.configured_loop``)."""

    loop = loop_of_truth(truth, min(servo.envelope.max_torque_nm, servo.torque_limit_nm))
    return replace(loop, velocity_noise_rad_s=0.0, backlash_rad=truth.backlash_rad)


def demo_joints(*, rigid: bool = False) -> dict[str, tuple[Servo, Truth]]:
    """The rotary demo joints (the conveyor is ``demo_joint("conveyor")``), each describing its board's loop; ``rigid=True`` drops the
    gearboxes (and with them the dead band the loop states)."""

    table = {name: (replace(servo, rotor_per_output=ROTOR_PER_OUTPUT.get(name)), truth) for name, (servo, truth) in _rigid().items()}
    if not rigid:
        table = {name: (servo, replace(truth, **GEARBOX.get(name, {}))) for name, (servo, truth) in table.items()}
    return {name: (replace(servo, loop=described_loop(servo, truth)), truth) for name, (servo, truth) in table.items()}


def demo_joint(name: str, *, gain_scale_range: tuple[float, float] | None = None) -> tuple[Servo, Truth]:
    """One demo joint; ``gain_scale_range`` sets a relative gain range on it (None, the default: none - the analytic bounds and the live
    gates hold the tune)."""

    if name == "conveyor":
        servo, truth, _ = conveyor(**({} if gain_scale_range is None else {"gain_scale_range": tuple(gain_scale_range)}))
        return replace(servo, loop=described_loop(servo, truth)), truth
    servo, truth = demo_joints()[name]
    if gain_scale_range is not None:
        servo = replace(servo, envelope=replace(servo.envelope, gain_scale_range=tuple(gain_scale_range)))
    return servo, truth
