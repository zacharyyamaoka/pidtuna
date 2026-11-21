"""A hidden XY Cartesian table for the sim: two orthogonal belt-driven LINEAR axes (m, N) in a horizontal plane, no gravity along either.

The links are ``models/xy_cartesian.xml``: X carriage 4 kg (it moves everything), Y 1.5 kg, a 0.5 kg tool plate, and a payload at
site ``tool`` the robot does not know. The axis numbers are illustrative round values, not a fit of any real machine: a 2e-5 kg.m2
rotor through a 12 mm belt pulley (J / r^2 = 0.14 kg reflected), Coulomb 6 / 3 N, viscous 25 / 12 N.s/m, a 1 kHz current loop, a 400 Hz
velocity filter, 0.5 ms delay and a 1e5 counts/m encoder. The as-found ("factory") gains are conservative: wn = 8 rad/s, zeta = 0.5 on
each axis's nominal mass.
"""

from __future__ import annotations

from pathlib import Path

from ..types import Arm, Envelope, Gains, Servo
from .mujoco_arm import ArmSim, JointTruth

FIXTURE = Path(__file__).resolve().parents[1] / "models" / "xy_cartesian.xml"
AXES = ("axis_x", "axis_y")
ROTOR_KG_M2 = 2e-5
PULLEY_RADIUS_M = 0.012
BELT_REFLECTED_KG = ROTOR_KG_M2 / PULLEY_RADIUS_M**2  # 0.14 kg
MAX_FORCE_N = {"axis_x": 120.0, "axis_y": 80.0}
COULOMB_N = {"axis_x": 6.0, "axis_y": 3.0}
VISCOUS_N_S_M = {"axis_x": 25.0, "axis_y": 12.0}
WN_RAD_S, ZETA = 8.0, 0.5
COMMAND_RATE_HZ = 100.0


def _three_figures(value: float) -> float:
    return float(f"{value:.3g}")


def _truths() -> dict[str, JointTruth]:
    loop = dict(torque_bandwidth_hz=1000.0, velocity_filter_hz=400.0, encoder_counts_per_rev=1e5, measurement_delay_s=0.0005, velocity_noise_rad_s=0.001)
    return {name: JointTruth(armature_kg_m2=BELT_REFLECTED_KG, coulomb_nm=COULOMB_N[name], viscous_nm_s_rad=VISCOUS_N_S_M[name], **loop) for name in AXES}


def _servos(gains: dict[str, Gains], gain_scale_range: tuple[float, float] | None) -> tuple[Servo, ...]:
    return tuple(
        Servo(
            name=name,
            gains=gains[name],
            envelope=Envelope(travel_rad=0.15, max_speed_rad_s=0.5, max_torque_nm=MAX_FORCE_N[name], origin_rad=0.0, gain_scale_range=gain_scale_range),
            torque_limit_nm=MAX_FORCE_N[name],
            command_rate_hz=COMMAND_RATE_HZ,
            axis="linear",
            part="belt-driven linear axis",
            rotor_inertia_kg_m2=BELT_REFLECTED_KG,  # the drive datasheet; the truth matches here
        )
        for name in AXES
    )


def xy_cartesian(*, payload_kg: float = 0.4, gain_scale_range: tuple[float, float] | None = None) -> tuple[Arm, dict[str, JointTruth], Path]:
    """(arm, hidden truths, fixture path). ``payload_kg`` is not in the Arm; ``xy_sim`` hands it to ``ArmSim``."""

    truths = _truths()
    provisional = Arm(name="xy_cartesian", joints=_servos({name: Gains(1.0, 1.0) for name in AXES}, gain_scale_range), model_path=str(FIXTURE))
    nominal = ArmSim(provisional, truths, mjcf_path=FIXTURE)
    gains = {}
    for name in AXES:
        mass = nominal.model_inertia(name)
        gains[name] = Gains(kp=_three_figures(mass * WN_RAD_S**2), kd=_three_figures(2.0 * ZETA * WN_RAD_S * mass))
    return Arm(name="xy_cartesian", joints=_servos(gains, gain_scale_range), model_path=str(FIXTURE)), truths, FIXTURE


def xy_sim(*, payload_kg: float = 0.4, gain_scale_range: tuple[float, float] | None = None, **sim_options) -> ArmSim:
    arm, truths, path = xy_cartesian(payload_kg=payload_kg, gain_scale_range=gain_scale_range)
    return ArmSim(arm, truths, mjcf_path=path, payload_kg=payload_kg, **sim_options)
