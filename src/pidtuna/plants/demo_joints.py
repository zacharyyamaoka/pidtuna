"""Demo joints: single-axis servos with plausible hidden truths, for ``ServoSim`` and the ``pidtuna sim`` command.

The numbers are seeded from measured actuators (an inertia fit per joint, friction, gravity and torque bandwidth from a model
card, the gains and envelope the joint was deployed with) - plausible hidden truths, not fits. Output frame, SI.

- ``geared``: a JMC 60ASM200 + 10:1, unloaded.
- ``geared_load``: the same motor and gearbox carrying a 0.58 N.m gravity load.
- ``lever``: the same motor and gearbox on a 0.12 kg.m2 lever with ~4.1 N.m of gravity (more than its 2.85 N.m cap).
- ``qdd``: a GIM4305-10 quasi-direct drive: low friction, a fast current loop, no gravity to see.
- ``direct_drive``: a JMC 60ASM400 direct drive (no gearbox, 16384-count encoder).
- ``pendulum``: a JMC 60ASM400 direct drive carrying a light pendulum, its current loop at 100 Hz.
- ``conveyor``: a belt conveyor as a linear axis (``plants/conveyor_truths.py``).
"""

from __future__ import annotations

from dataclasses import replace

from ..types import Envelope, Gains, Servo
from .conveyor_truths import conveyor
from .servo_sim import Truth

JMC_PART = "jmc-60asm200-5-1024c"
GEARBOX_NOISE_RAD_S = 0.002
DIRECT_NOISE_RAD_S = 0.01


def _rigid() -> dict[str, tuple[Servo, Truth]]:
    return {
        "geared": (
            Servo(
                name="geared",
                gains=Gains.from_moteus(100.0, 2.0),
                envelope=Envelope(travel_rad=0.5, max_speed_rad_s=3.0, max_torque_nm=2.85, origin_rad=-0.034),
                torque_limit_nm=2.854,
                part=JMC_PART,
                gear_ratio=10.0,
            ),
            Truth(
                inertia_kg_m2=0.005377,
                viscous_nm_s_rad=0.15,
                coulomb_nm=0.65,
                static_nm=0.99,
                stribeck_speed_rad_s=0.2,
                gravity_sin_nm=0.033,
                torque_bandwidth_hz=200.0,
                velocity_noise_rad_s=GEARBOX_NOISE_RAD_S,
            ),
        ),
        "geared_load": (
            Servo(
                name="geared_load",
                gains=Gains.from_moteus(100.0, 2.0),
                envelope=Envelope(travel_rad=0.5, max_speed_rad_s=3.0, max_torque_nm=4.0, origin_rad=0.88),
                torque_limit_nm=5.708,
                part=JMC_PART,
                gear_ratio=10.0,
            ),
            Truth(
                inertia_kg_m2=0.004436,
                viscous_nm_s_rad=0.14,
                coulomb_nm=0.62,
                static_nm=0.80,
                stribeck_speed_rad_s=0.2,
                gravity_sin_nm=0.584,
                torque_bandwidth_hz=200.0,
                velocity_noise_rad_s=GEARBOX_NOISE_RAD_S,
            ),
        ),
        "lever": (
            Servo(
                name="lever",
                gains=Gains.from_moteus(100.0, 2.0),
                envelope=Envelope(travel_rad=0.3, max_speed_rad_s=2.0, max_torque_nm=2.85, origin_rad=-0.35),
                torque_limit_nm=2.854,
                part=JMC_PART,
                gear_ratio=10.0,
            ),
            Truth(
                inertia_kg_m2=0.1219,
                viscous_nm_s_rad=0.08,
                coulomb_nm=0.70,
                static_nm=0.83,
                stribeck_speed_rad_s=0.2,
                gravity_sin_nm=4.12,
                torque_bandwidth_hz=200.0,
                velocity_noise_rad_s=GEARBOX_NOISE_RAD_S,
            ),
        ),
        "qdd": (
            Servo(
                name="qdd",
                gains=Gains.from_moteus(75.0, 1.0),
                envelope=Envelope(travel_rad=1.0, max_speed_rad_s=10.0, max_torque_nm=1.5, origin_rad=0.0),
                torque_limit_nm=1.75,
                part="gim4305-10",
                gear_ratio=10.0,
            ),
            Truth(
                inertia_kg_m2=0.0010,
                viscous_nm_s_rad=0.005,
                coulomb_nm=0.041,
                static_nm=0.05,
                stribeck_speed_rad_s=0.2,
                torque_bandwidth_hz=1000.0,
                velocity_noise_rad_s=GEARBOX_NOISE_RAD_S,
            ),
        ),
        "direct_drive": (
            Servo(
                name="direct_drive",
                gains=Gains.from_moteus(20.0, 0.2),
                envelope=Envelope(travel_rad=1.0, max_speed_rad_s=10.0, max_torque_nm=1.5, origin_rad=2.4),
                torque_limit_nm=30.0,
                part="jmc-60asm400",
                gear_ratio=1.0,
            ),
            Truth(
                inertia_kg_m2=6.6e-5,
                viscous_nm_s_rad=0.0018,
                coulomb_nm=0.037,
                static_nm=0.045,
                stribeck_speed_rad_s=0.2,
                gravity_sin_nm=0.0103,
                torque_bandwidth_hz=1000.0,
                encoder_counts_per_output_rev=16384.0,
                velocity_noise_rad_s=DIRECT_NOISE_RAD_S,
            ),
        ),
    }


# The gearbox each geared joint gets (two masses; see servo_sim.Truth). Rotor inertia reflected through 10:1 is the motor side:
# JMC 60ASM200 rotor 1.83e-5 kg.m2 (datasheet) x 100 = 1.83e-3; GIM4305 rotor 100 g.cm2 x 100 = 1.0e-3 (most of the QDD's
# guessed total, so its link side is a nominal 30 %). Stiffness: neither gearbox publishes one, so a typical 60 mm planetary's
# ~1.7 N.m/arcmin (6000 N.m/rad) and a small one's ~0.3 N.m/arcmin (1000). Backlash: AD60-G10 datasheet 3' (0.87 mrad); the
# QDD measured 12.2' (3.55 mrad). The direct drives have no gearbox.
GEARBOX = {
    "geared": {"gear_stiffness_nm_rad": 6000.0, "gear_damping_nm_s_rad": 0.2, "link_inertia_fraction": 1 - 1.83e-3 / 0.005377, "backlash_rad": 0.00087},
    "geared_load": {"gear_stiffness_nm_rad": 6000.0, "gear_damping_nm_s_rad": 0.2, "link_inertia_fraction": 1 - 1.83e-3 / 0.004436, "backlash_rad": 0.00087},
    "lever": {"gear_stiffness_nm_rad": 6000.0, "gear_damping_nm_s_rad": 0.2, "link_inertia_fraction": 1 - 1.83e-3 / 0.1219, "backlash_rad": 0.00087},
    "qdd": {"gear_stiffness_nm_rad": 1000.0, "gear_damping_nm_s_rad": 0.05, "link_inertia_fraction": 0.3, "backlash_rad": 0.00355},
}


# The pendulum: a direct-drive JMC 60ASM400 in current mode, torque limit 17.5 A x kt 0.079 = 1.38 N.m, current loop 100 Hz. The
# truth's J / friction / gravity are an envelope fit (0.00186 kg.m2) - a stand-in; a tune identifies the plant itself. WHY 5 rad/s:
# as found (zeta ~0.22 at kd 0.2) an 11 rad/s cycle overshot 185 mrad and tripped the travel guard; kd 0.4 is the as-found now.
PENDULUM = (
    Servo(name="pendulum", gains=Gains.from_moteus(20.0, 0.4), envelope=Envelope(travel_rad=0.5, max_speed_rad_s=5.0, max_torque_nm=1.38, origin_rad=3.1),
          torque_limit_nm=1.383, part="jmc-60asm400", gear_ratio=1.0),
    Truth(inertia_kg_m2=0.00186, viscous_nm_s_rad=0.0004, coulomb_nm=0.028, static_nm=0.035, gravity_sin_nm=0.136, torque_bandwidth_hz=100.0,
          encoder_counts_per_output_rev=16384.0, velocity_noise_rad_s=DIRECT_NOISE_RAD_S),
)  # fmt: skip


# Each board's SIGNED rotor turns per output turn (the slope of unwrapped rotor_rev against q / 2 pi): what target-keyed cogging
# needs, and a runner should refuse to guess the sign. The direct drive's was not measured.
ROTOR_PER_OUTPUT = {"geared": 10.0, "lever": 10.0, "geared_load": -10.0, "qdd": -10.0, "pendulum": -1.0}

# Each joint's stop-accuracy budget (stop p90, mrad) - the ``Goal.stop_allocation_mrad`` the ``pidtuna sim`` command tunes to.
STOP_ALLOCATION_MRAD = {"geared": 3.6, "geared_load": 3.6, "lever": 3.6, "qdd": 10.0, "direct_drive": 6.7, "pendulum": 6.7}

NAMES = ("lever", "conveyor", "geared", "geared_load", "qdd", "direct_drive", "pendulum")


def demo_joints(*, rigid: bool = False) -> dict[str, tuple[Servo, Truth]]:
    """The six rotary demo joints (the conveyor is ``demo_joint("conveyor")``); ``rigid=True`` drops the gearboxes."""

    table = {name: (replace(servo, rotor_per_output=ROTOR_PER_OUTPUT.get(name)), truth) for name, (servo, truth) in {**_rigid(), "pendulum": PENDULUM}.items()}
    return table if rigid else {name: (servo, replace(truth, **GEARBOX.get(name, {}))) for name, (servo, truth) in table.items()}


def demo_joint(name: str, *, gain_scale_range: tuple[float, float] | None = None) -> tuple[Servo, Truth]:
    """One demo joint; ``gain_scale_range`` widens the gain bounds for from-scratch sim demos (the default guard is 0.25-2x; the
    conveyor's own default is 0.05-20x)."""

    if name == "conveyor":
        servo, truth, _ = conveyor(**({} if gain_scale_range is None else {"gain_scale_range": tuple(gain_scale_range)}))
        return servo, truth
    servo, truth = demo_joints()[name]
    if gain_scale_range is not None:
        servo = replace(servo, envelope=replace(servo.envelope, gain_scale_range=tuple(gain_scale_range)))
    return servo, truth
