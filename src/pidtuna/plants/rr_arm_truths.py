"""A hidden 2-DOF planar RR arm for the sim: shoulder and elbow hinges swinging in a vertical plane, a payload the robot does not know.

The links are ``models/rr_arm.xml`` (upper arm 0.30 m / 1.5 kg, forearm 0.25 m / 0.8 kg, a 0.2 kg flange). The actuators are geared
servos: reflected rotor + gearbox armature 0.08 / 0.03 kg.m2, Coulomb 1.2 / 0.6 N.m, viscous 0.6 / 0.25 N.m.s/rad, a 300 Hz current
loop, a 2^17 count encoder at the output. The numbers are illustrative round values, not a fit of any real arm. Home holds both links
off horizontal so gravity loads both joints; the as-found ("factory") gains are wn = 12 rad/s, zeta = 0.5 on the nominal inertia at home.
"""

from __future__ import annotations

from pathlib import Path

from ..types import Arm, Envelope, Gains, Servo
from .mujoco_arm import ArmSim, JointTruth

FIXTURE = Path(__file__).resolve().parents[1] / "models" / "rr_arm.xml"
JOINTS = ("shoulder", "elbow")
HOME_RAD = {"shoulder": -0.5, "elbow": 1.0}
ARMATURE_KG_M2 = {"shoulder": 0.08, "elbow": 0.03}
COULOMB_NM = {"shoulder": 1.2, "elbow": 0.6}
VISCOUS_NM_S_RAD = {"shoulder": 0.6, "elbow": 0.25}
TORQUE_LIMIT_NM = {"shoulder": 40.0, "elbow": 20.0}
WN_RAD_S, ZETA = 12.0, 0.5
COMMAND_RATE_HZ = 100.0


def _three_figures(value: float) -> float:
    return float(f"{value:.3g}")


def _truths() -> dict[str, JointTruth]:
    loop = dict(torque_bandwidth_hz=300.0, velocity_filter_hz=300.0, encoder_counts_per_rev=2**17, measurement_delay_s=0.0005, velocity_noise_rad_s=0.002)
    return {name: JointTruth(armature_kg_m2=ARMATURE_KG_M2[name], coulomb_nm=COULOMB_NM[name], viscous_nm_s_rad=VISCOUS_NM_S_RAD[name], **loop) for name in JOINTS}


def _servos(gains: dict[str, Gains], gain_scale_range: tuple[float, float] | None) -> tuple[Servo, ...]:
    return tuple(
        Servo(
            name=name,
            gains=gains[name],
            envelope=Envelope(travel_rad=0.4, max_speed_rad_s=1.5, max_torque_nm=TORQUE_LIMIT_NM[name], origin_rad=HOME_RAD[name], gain_scale_range=gain_scale_range),
            torque_limit_nm=TORQUE_LIMIT_NM[name],
            command_rate_hz=COMMAND_RATE_HZ,
            part="geared servo",
            rotor_inertia_kg_m2=ARMATURE_KG_M2[name],  # the datasheet's number; the hidden truth matches it here
        )
        for name in JOINTS
    )


def rr_arm(*, payload_kg: float = 0.5, gain_scale_range: tuple[float, float] | None = None) -> tuple[Arm, dict[str, JointTruth], Path]:
    """(arm, hidden truths, fixture path). ``payload_kg`` is not in the Arm (the nominal model does not know it); ``rr_arm_sim`` hands it
    to ``ArmSim``."""

    truths = _truths()
    provisional = Arm(name="rr_arm", joints=_servos({name: Gains(1.0, 1.0) for name in JOINTS}, gain_scale_range), model_path=str(FIXTURE))
    nominal = ArmSim(provisional, truths, mjcf_path=FIXTURE)
    gains = {}
    for name in JOINTS:
        inertia = nominal.model_inertia(name)
        gains[name] = Gains(kp=_three_figures(inertia * WN_RAD_S**2), kd=_three_figures(2.0 * ZETA * WN_RAD_S * inertia))
    return Arm(name="rr_arm", joints=_servos(gains, gain_scale_range), model_path=str(FIXTURE)), truths, FIXTURE


def rr_arm_sim(*, payload_kg: float = 0.5, gain_scale_range: tuple[float, float] | None = None, **sim_options) -> ArmSim:
    arm, truths, path = rr_arm(payload_kg=payload_kg, gain_scale_range=gain_scale_range)
    return ArmSim(arm, truths, mjcf_path=path, payload_kg=payload_kg, **sim_options)
