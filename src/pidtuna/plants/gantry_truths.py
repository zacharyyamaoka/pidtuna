"""A hidden cartesian gantry for the sim: three LINEAR axes (m, N), belt-driven X and Y, ball-screw Z under gravity.

The links are ``models/gantry_xyz.xml``: X carriage 6 kg (it moves everything above), Y 3 kg, Z 1.2 kg plus a 1.5 kg
tool, and a payload at site ``tool`` the robot does not know. The axis numbers below are plausible hidden truths, not a fit of
any real machine: a 1.2e-5 kg.m2 motor rotor reflected through a 15 mm belt pulley (J / r^2) or a 10 mm-lead ball screw
(J (2 pi / lead)^2), Coulomb 4-8 N, viscous 15-30 N.s/m, a 1 kHz current loop, 400 Hz velocity filter, 0.5 ms delay and a
1e5 counts/m encoder. The as-found ("factory") gains are deliberately conservative: wn = 8 rad/s, zeta = 0.5 on each axis's
nominal mass at home (``ArmSim.model_inertia``).
"""

from __future__ import annotations

import math
from pathlib import Path

from ..types import Arm, Envelope, Gains, Servo
from .mujoco_arm import ArmSim, JointTruth

FIXTURE = Path(__file__).resolve().parents[1] / "models" / "gantry_xyz.xml"
AXES = ("axis_x", "axis_y", "axis_z")
ROTOR_KG_M2 = 1.2e-5
PULLEY_RADIUS_M = 0.015
SCREW_LEAD_M = 0.010
BELT_REFLECTED_KG = ROTOR_KG_M2 / PULLEY_RADIUS_M**2  # 0.053 kg
SCREW_REFLECTED_KG = ROTOR_KG_M2 * (2.0 * math.pi / SCREW_LEAD_M) ** 2  # 4.74 kg
MAX_FORCE_N = (150.0, 150.0, 300.0)
WN_RAD_S, ZETA = 8.0, 0.5
COMMAND_RATE_HZ = 100.0


def _three_figures(value: float) -> float:
    return float(f"{value:.3g}")


def _truths() -> dict[str, JointTruth]:
    loop = dict(torque_bandwidth_hz=1000.0, velocity_filter_hz=400.0, encoder_counts_per_rev=1e5, measurement_delay_s=0.0005)
    return {
        "axis_x": JointTruth(armature_kg_m2=BELT_REFLECTED_KG, coulomb_nm=8.0, viscous_nm_s_rad=30.0, **loop),
        "axis_y": JointTruth(armature_kg_m2=BELT_REFLECTED_KG, coulomb_nm=5.0, viscous_nm_s_rad=20.0, **loop),
        "axis_z": JointTruth(armature_kg_m2=SCREW_REFLECTED_KG, coulomb_nm=4.0, viscous_nm_s_rad=15.0, **loop),
    }


def _servos(gains: dict[str, Gains], gain_scale_range: tuple[float, float] | None) -> tuple[Servo, ...]:
    return tuple(
        Servo(
            name=name,
            gains=gains[name],
            envelope=Envelope(travel_rad=0.15, max_speed_rad_s=0.5, max_torque_nm=MAX_FORCE_N[index], origin_rad=0.0, gain_scale_range=gain_scale_range),
            torque_limit_nm=MAX_FORCE_N[index],
            command_rate_hz=COMMAND_RATE_HZ,
            axis="linear",
            rotor_inertia_kg_m2=SCREW_REFLECTED_KG if name == "axis_z" else BELT_REFLECTED_KG,  # the drive datasheets; the truth matches here
        )
        for index, name in enumerate(AXES)
    )


def gantry(*, payload_kg: float = 1.0, gain_scale_range: tuple[float, float] | None = None) -> tuple[Arm, dict[str, JointTruth], Path]:
    """(arm, hidden truths, fixture path). ``payload_kg`` is not in the Arm (the nominal model does not know it); ``gantry_sim``
    hands it to ``ArmSim``."""

    truths = _truths()
    provisional = Arm(name="gantry_xyz", joints=_servos({name: Gains(1.0, 1.0) for name in AXES}, gain_scale_range), model_path=str(FIXTURE))
    nominal = ArmSim(provisional, truths, mjcf_path=FIXTURE)
    gains = {}
    for name in AXES:
        mass = nominal.model_inertia(name)
        gains[name] = Gains(kp=_three_figures(mass * WN_RAD_S**2), kd=_three_figures(2.0 * ZETA * WN_RAD_S * mass))
    return Arm(name="gantry_xyz", joints=_servos(gains, gain_scale_range), model_path=str(FIXTURE)), truths, FIXTURE


def gantry_sim(*, payload_kg: float = 1.0, gain_scale_range: tuple[float, float] | None = None, **sim_options) -> ArmSim:
    """The gantry with its hidden truths and payload wired into an ``ArmSim`` (``sim_options``: seed, workers, loop_hz ...)."""

    arm, truths, path = gantry(payload_kg=payload_kg, gain_scale_range=gain_scale_range)
    return ArmSim(arm, truths, mjcf_path=path, payload_kg=payload_kg, **sim_options)
