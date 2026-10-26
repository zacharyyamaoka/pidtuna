"""A hidden UR5e-like arm for the sim: six joints with big-joint / wrist actuators, and a payload the robot does not know.

The links are MuJoCo Menagerie's UR5e (``models/ur5e_bare.xml``). The joint numbers below are plausible hidden
truths, not a fit of any real arm: big joints 0.5 kg.m2 reflected rotor inertia and 4 N.m Coulomb, wrists 0.08 kg.m2 and
0.8 N.m. The as-found ("factory") gains put each joint at wn = 15 rad/s, zeta = 0.5 on its own diagonal inertia at home.
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

from ..types import Arm, Envelope, Gains, Servo
from .mujoco_arm import ArmSim, JointTruth

FIXTURE = Path(__file__).resolve().parents[1] / "models" / "ur5e_bare.xml"
JOINTS = ("shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint")
HOME_RAD = (0.0, -1.2, 1.4, -1.6, -1.57, 0.0)  # gravity loads shoulder_lift, elbow and wrist_1
TORQUE_LIMIT_NM = (150.0, 150.0, 150.0, 28.0, 28.0, 28.0)
WN_RAD_S, ZETA = 15.0, 0.5
COMMAND_RATE_HZ = 100.0


def _three_figures(value: float) -> float:
    return float(f"{value:.3g}")


def _home_inertia_diagonal() -> list[float]:
    """The links' joint-space mass matrix diagonal at home (rotor armature not included), from the nominal model."""

    model = mujoco.MjModel.from_xml_path(str(FIXTURE))
    data = mujoco.MjData(model)
    for name, angle in zip(JOINTS, HOME_RAD):
        data.qpos[model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)]] = angle
    mujoco.mj_forward(model, data)
    mass = np.zeros((model.nv, model.nv))
    mujoco.mj_fullM(model, data, mass)
    return [float(mass[index, index]) for index in range(model.nv)]


def ur5e_arm(*, payload_kg: float = 2.0, gain_scale_range: tuple[float, float] = (0.25, 2.0)) -> tuple[Arm, dict[str, JointTruth], Path]:
    """(arm, hidden truths, fixture path).

    ``payload_kg`` is deliberately not in the Arm: the tuner sees the Arm, and the nominal model does not know the payload.
    It is accepted so a caller states it once; ``ur5e_sim`` hands it to ``ArmSim``.
    """

    links = _home_inertia_diagonal()
    truths: dict[str, JointTruth] = {}
    servos = []
    for index, name in enumerate(JOINTS):
        big = index < 3
        rotor = 0.5 if big else 0.08  # the datasheet's reflected rotor inertia; the hidden truth matches it here
        truth = JointTruth(armature_kg_m2=rotor, coulomb_nm=4.0 if big else 0.8, viscous_nm_s_rad=2.0 if big else 0.3)
        truths[name] = truth
        inertia = links[index] + rotor
        servos.append(
            Servo(
                name=name,
                gains=Gains(kp=_three_figures(inertia * WN_RAD_S**2), kd=_three_figures(2.0 * ZETA * WN_RAD_S * inertia)),
                envelope=Envelope(
                    travel_rad=0.3 if big else 0.5,
                    max_speed_rad_s=1.0 if big else 2.0,
                    max_torque_nm=TORQUE_LIMIT_NM[index],
                    origin_rad=HOME_RAD[index],
                    gain_scale_range=gain_scale_range,
                ),
                torque_limit_nm=TORQUE_LIMIT_NM[index],
                command_rate_hz=COMMAND_RATE_HZ,
                rotor_inertia_kg_m2=rotor,
            )
        )
    return Arm(name="ur5e", joints=tuple(servos), model_path=str(FIXTURE)), truths, FIXTURE


def ur5e_sim(*, payload_kg: float = 2.0, gain_scale_range: tuple[float, float] = (0.25, 2.0), **sim_options) -> ArmSim:
    """The UR5e arm with its hidden truths and payload wired into an ``ArmSim`` (``sim_options``: seed, workers, loop_hz ...)."""

    arm, truths, path = ur5e_arm(payload_kg=payload_kg, gain_scale_range=gain_scale_range)
    return ArmSim(arm, truths, mjcf_path=path, payload_kg=payload_kg, **sim_options)
