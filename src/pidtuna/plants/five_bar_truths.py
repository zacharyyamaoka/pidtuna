"""A hidden five-bar for the sim: a measured bench linkage (two JMC 10:1 motors, a closed coupler loop) under ``ArmSim``.

The links are ``models/five_bar.xml``, generated once from the bench's own scene (L1 0.225, L2 0.228, C1 0.070, C2 0.122,
elbow 0.065 m and a 1.39 kg payload disc) with its motors removed and the ``connect`` closure kept. ``joint_j2`` (the upper
arm, the proximal motor) and ``joint_c1`` (the crank that drives the distal link) are actuated; ``joint_j3`` and ``joint_c2``
are passive. Home is the fixture's ``home`` keyframe (see its provenance comment).

Hidden truths: rotor + gearbox armature from the datasheets (``REFLECTED_ARMATURE_KG_M2`` = (0.183 + 0.13) kg.cm2 x 10^2),
Coulomb and viscous friction, the 200 Hz current loop and velocity noise of the JMC 10:1 demo joints (``plants/demo_joints.py``
``geared`` / ``geared_load``). The payload added at ``site_ee`` is what the robot does not know (the 1.39 kg disc it does).

The as-found ("factory") controller: gains at wn = 10 rad/s, zeta = 0.5 on ``ArmSim.model_inertia``, plus a gravity
feed-forward from the nominal model (value and slope at home, locked partner). WHY the gravity term: a closed chain runs without
the model feed-forward (``ArmSim.model_feedforward_active``), and at wn 10 the links alone sag each motor 0.25-0.3 rad - the
whole tuning travel - where the bench's own command path feeds gravity forward.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np

from ..types import Arm, Envelope, Feedforward, Gains, Servo
from .mujoco_arm import HOME_KEY, ArmSim, JointTruth

FIXTURE = Path(__file__).resolve().parents[1] / "models" / "five_bar.xml"
JOINTS = ("joint_j2", "joint_c1")
PASSIVE = ("joint_j3", "joint_c2")
PAYLOAD_SITE = "site_ee"  # the end of L2, where the bench's payload disc hangs
JMC_PART = "jmc-60asm200-5-1024c"
GEAR_RATIO = 10.0
REFLECTED_ARMATURE_KG_M2 = (0.183e-4 + 0.13e-4) * GEAR_RATIO**2  # JMC rotor + AD60 gearbox (datasheets), input side x N^2
GEARBOX_NOISE_RAD_S = 0.002  # plants/demo_joints.py: the JMC 10:1 joints' velocity noise
MAX_TORQUE_NM = 10.0
WN_RAD_S, ZETA = 10.0, 0.5
COMMAND_RATE_HZ = 100.0
SLOPE_STEP_RAD = 1e-3


def _three_figures(value: float) -> float:
    return float(f"{value:.3g}")


def home_rad() -> dict[str, float]:
    model = mujoco.MjModel.from_xml_path(str(FIXTURE))
    key = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, HOME_KEY)
    return {name: float(model.key_qpos[key][model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)]]) for name in JOINTS}


def _truths() -> dict[str, JointTruth]:
    loop = dict(torque_bandwidth_hz=200.0, velocity_filter_hz=400.0, encoder_counts_per_rev=163840.0, measurement_delay_s=0.00025,
                velocity_noise_rad_s=GEARBOX_NOISE_RAD_S)  # fmt: skip
    return {
        "joint_j2": JointTruth(armature_kg_m2=REFLECTED_ARMATURE_KG_M2, coulomb_nm=0.6, viscous_nm_s_rad=0.15, **loop),
        "joint_c1": JointTruth(armature_kg_m2=REFLECTED_ARMATURE_KG_M2, coulomb_nm=0.5, viscous_nm_s_rad=0.14, **loop),
    }


def _servos(home: dict[str, float], gains: dict[str, Gains], feedforward: dict[str, Feedforward], gain_scale_range: tuple[float, float]) -> tuple[Servo, ...]:
    return tuple(
        Servo(
            name=name,
            gains=gains[name],
            envelope=Envelope(travel_rad=0.3, max_speed_rad_s=2.0, max_torque_nm=MAX_TORQUE_NM, origin_rad=home[name], gain_scale_range=gain_scale_range),
            torque_limit_nm=MAX_TORQUE_NM,
            command_rate_hz=COMMAND_RATE_HZ,
            part=JMC_PART,
            gear_ratio=GEAR_RATIO,
            feedforward=feedforward[name],
            rotor_inertia_kg_m2=REFLECTED_ARMATURE_KG_M2,  # the datasheets' number; the hidden truth matches it here
        )
        for name in JOINTS
    )


def _gravity_feedforward(arm: Arm, truths: dict[str, JointTruth], name: str) -> Feedforward:
    """g_s sin q + g_c cos q matching the nominal gravity torque and its slope at home (the partner motor locked)."""

    home = arm.joint(name).envelope.origin_rad

    def at(offset: float) -> float:
        moved = tuple(replace(servo, envelope=replace(servo.envelope, origin_rad=servo.envelope.origin_rad + offset)) if servo.name == name else servo
                      for servo in arm.joints)  # fmt: skip
        return ArmSim(replace(arm, joints=moved), truths, mjcf_path=FIXTURE).model_gravity(name)

    value = at(0.0)
    slope = (at(SLOPE_STEP_RAD) - at(-SLOPE_STEP_RAD)) / (2.0 * SLOPE_STEP_RAD)
    return Feedforward(
        gravity_sin_nm=_three_figures(value * np.sin(home) + slope * np.cos(home)),
        gravity_cos_nm=_three_figures(value * np.cos(home) - slope * np.sin(home)),
    )


def five_bar(*, payload_kg: float = 0.5, gain_scale_range: tuple[float, float] = (0.05, 20.0)) -> tuple[Arm, dict[str, JointTruth], Path]:
    """(arm, hidden truths, fixture path). ``payload_kg`` is not in the Arm (the nominal model does not know it); ``five_bar_sim``
    hands it to ``ArmSim``."""

    truths, home = _truths(), home_rad()
    provisional = Arm(name="five_bar", joints=_servos(home, {name: Gains(1.0, 1.0) for name in JOINTS}, {name: Feedforward() for name in JOINTS},
                                                           gain_scale_range), model_path=str(FIXTURE))  # fmt: skip
    nominal = ArmSim(provisional, truths, mjcf_path=FIXTURE)
    gains, feedforward = {}, {}
    for name in JOINTS:
        inertia = nominal.model_inertia(name)
        gains[name] = Gains(kp=_three_figures(inertia * WN_RAD_S**2), kd=_three_figures(2.0 * ZETA * WN_RAD_S * inertia))
        feedforward[name] = _gravity_feedforward(provisional, truths, name)
    return Arm(name="five_bar", joints=_servos(home, gains, feedforward, gain_scale_range), model_path=str(FIXTURE)), truths, FIXTURE


def five_bar_sim(*, payload_kg: float = 0.5, gain_scale_range: tuple[float, float] = (0.05, 20.0), **sim_options) -> ArmSim:
    """The five-bar with its hidden truths and payload wired into an ``ArmSim`` (``sim_options``: seed, workers, loop_hz ...)."""

    arm, truths, path = five_bar(payload_kg=payload_kg, gain_scale_range=gain_scale_range)
    return ArmSim(arm, truths, mjcf_path=path, payload_kg=payload_kg, payload_site=PAYLOAD_SITE, **sim_options)
