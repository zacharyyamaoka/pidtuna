"""Every robot morphology as an oracle case: a simulated plant whose truth is known, and a WRONG description of it.

``case(name, description_seed=...)`` builds what a user would hold before tuning - the robot as described (inertia x0.5-2 and friction
x0-2 off the truth, per joint, plus a few percent of noise on gravity and springs), the analytic start computed from that description,
and the nominal feed-forward it implies - beside the hidden plant the tune runs on. The acceptance test
(``tests/test_acceptance_oracle.py``) tunes each one and holds the result against ``tuning.ideal``.

Morphologies (``MORPHOLOGIES``): one joint - an actuator on a lever (a pendulum), a linear actuator on a spring, a belt conveyor and a
one-motor crab claw (``ServoSim``); several joints (MuJoCo, ``ArmSim``) - a 2-DOF planar RR arm, an XY Cartesian table, a closed-chain
five-bar, a 3-axis gantry, a six-axis arm and robot hands of 2, 3, 6 and 9 motors.

Every parameter is illustrative, never a measured rig.
"""

from __future__ import annotations

import math
import zlib
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from ..analytic import LoopModel, analytic_controller, loop_of_truth
from ..types import Feedforward, Gains, Objective, PlantModel, Servo

MORPHOLOGIES = (
    "lever",
    "mass_spring",
    "conveyor",
    "crab_claw",
    "rr_arm",
    "xy_cartesian",
    "five_bar",
    "gantry",
    "six_axis",
    "hand_2",
    "hand_3",
    "hand_6",
    "hand_9",
)

INERTIA_ERROR = (1.25, 2.0)  # the described inertia is off by a factor drawn in this band, up or down (x0.5-0.8 or x1.25-2)
FRICTION_ERROR = (0.0, 2.0)  # the described friction (Coulomb and viscous alike) is the truth's times a factor in this band
NOISE = 0.1  # gravity and spring terms: x(1 + NOISE * N(0, 1)), clipped to +-3 sigma
# WHY the guard spans GUARD_SPAN below the softer and above the stiffer of the factory gains and the description's analytic start: a
# from-scratch tune has no safe as-found gains to stay near, so the guard is what the robot's own two sources vouch for - the soft gains it
# ships with and the start its description computes - widened by the inertia error the description admits to (x2 either way, which moves
# the right kp x2 at one bandwidth), squared as margin. Kp and kd each get their own range (``Envelope.kd_scale_range``). ``case`` refuses
# a guard that would hide the closed-form ideal: the ideal must be reachable for the oracle to grade against it.
GUARD_SPAN = 4.0
NO_STATED_NOISE = 0.0  # the descriptions state no sensor noise: the analytic start bounds none (LoopModel: 0 = unknown)


@dataclass(frozen=True)
class Case:
    """One morphology from one wrong description: the plant to tune, what to pass the tuner, and the truth's yardsticks.

    ``servo`` / ``plant`` for one joint, else ``arm_plant`` (the other pair None). ``feedforward``: what the caller passes to ``tune`` /
    ``tune_arm`` - the nominal model's, as a user would (a ``Feedforward``, or ``{joint: Feedforward}`` for an arm). ``seed``: the analytic
    PD start from the WRONG description (``Gains``, or ``{joint: Gains}``). ``exact_closed_form``: True where the closed form on the true
    model is exact (the one-joint plants). ``inertia_ratio``: ``{joint: described J / true J}``. ``described``: the wrong model per
    joint the seed and the feed-forward came from.
    """

    name: str
    dof: int
    objective: Objective
    feedforward: Any
    seed: Any
    exact_closed_form: bool
    inertia_ratio: dict[str, float]
    servo: Servo | None = None
    plant: Any = None
    arm_plant: Any = None
    described: dict[str, PlantModel] = field(default_factory=dict)
    title: str = ""
    unit: str = "mrad"
    description_seed: int = 0


def _rng(name: str, joint: str, description_seed: int) -> np.random.Generator:
    return np.random.default_rng([int(description_seed) & 0xFFFFFFFF, zlib.crc32(f"{name}/{joint}".encode())])


def errors(name: str, joint: str, description_seed: int) -> dict[str, float]:
    """The description's error factors for one joint: inertia (x0.5-0.8 or x1.25-2), friction (x0-2), gravity and spring noise."""

    rng = _rng(name, joint, description_seed)
    magnitude = math.exp(rng.uniform(math.log(INERTIA_ERROR[0]), math.log(INERTIA_ERROR[1])))
    inertia = magnitude if rng.random() < 0.5 else 1.0 / magnitude
    friction = rng.uniform(*FRICTION_ERROR)
    gravity, spring = (1.0 + NOISE * float(np.clip(rng.standard_normal(), -3.0, 3.0)) for _ in range(2))
    return {"inertia": inertia, "friction": friction, "gravity": gravity, "spring": spring}


def _guarded(servo: Servo, seed: Gains) -> Servo:
    """The servo with a guard from GUARD_SPAN below the softer of its as-found gains and ``seed`` to GUARD_SPAN above the stiffer."""

    kp_low, kp_high = min(servo.gains.kp, seed.kp) / GUARD_SPAN, max(servo.gains.kp, seed.kp) * GUARD_SPAN
    kd_low, kd_high = min(servo.gains.kd, seed.kd) / GUARD_SPAN, max(servo.gains.kd, seed.kd) * GUARD_SPAN
    envelope = replace(servo.envelope, gain_scale_range=(kp_low / servo.gains.kp, kp_high / servo.gains.kp),
                       kd_scale_range=(kd_low / servo.gains.kd, kd_high / servo.gains.kd))  # fmt: skip
    return replace(servo, envelope=envelope)


def _check_guard(name: str, servo: Servo, ideal: Gains, joint: str | None = None) -> None:
    from .. import gains as gainlib

    if not gainlib.within(ideal, servo):
        (kp_low, kp_high), (kd_low, kd_high) = servo.gain_bounds()
        raise ValueError(f"{name}/{joint or servo.name}: the guard kp [{kp_low:.4g}, {kp_high:.4g}] kd [{kd_low:.4g}, {kd_high:.4g}] does not contain "
                         f"the closed-form ideal kp {ideal.kp:.4g} kd {ideal.kd:.4g}; the ideal must be reachable")


# ---------------------------------------------------------------------------------------------------------------------------- one joint


def _single_truth(name: str):
    """(servo with its factory gains, hidden truth, structural mode the description knows (Hz), title, unit)."""

    if name == "lever":
        from .demo_joints import GEARBOX, demo_joint

        servo, truth = demo_joint("lever")
        gearbox = GEARBOX["lever"]
        # the gearbox datasheet's stiffness against the CAD inertia split: the two-mass mode the description can predict
        motor, link = truth.inertia_kg_m2 * (1 - gearbox["link_inertia_fraction"]), truth.inertia_kg_m2 * gearbox["link_inertia_fraction"]
        structural = math.sqrt(gearbox["gear_stiffness_nm_rad"] * (1 / motor + 1 / link)) / (2 * math.pi)
        return servo, truth, structural, "Actuator on a lever", "mrad"
    if name == "conveyor":
        from .conveyor_truths import BELT_KG, NOMINAL_KG, conveyor

        servo, truth, _ = conveyor()
        structural = math.sqrt(2.5e4 * (1.0 / (NOMINAL_KG - BELT_KG) + 1.0 / BELT_KG)) / (2 * math.pi)  # datasheet belt stiffness, empty belt
        return servo, truth, structural, "Conveyor belt", "mm"
    if name == "mass_spring":
        from .basic_truths import mass_spring

        servo, truth = mass_spring()
        return servo, truth, 0.0, "Linear actuator on a spring", "mm"
    if name == "crab_claw":
        from .basic_truths import crab_claw

        servo, truth = crab_claw()
        return servo, truth, 0.0, "Crab claw (1-DOF hand)", "mrad"
    raise ValueError(name)


def described_single(name: str, truth: Any, servo: Servo, description_seed: int) -> tuple[PlantModel, dict[str, float]]:
    """The description's model of a one-joint plant: the truth's terms times the description's error factors."""

    factors = errors(name, servo.name, description_seed)
    origin = servo.envelope.origin_rad or 0.0
    model = PlantModel(inertia_kg_m2=truth.inertia_kg_m2 * factors["inertia"], viscous_nm_s_rad=truth.viscous_nm_s_rad * factors["friction"],
                       coulomb_nm=truth.coulomb_nm * factors["friction"], gravity_sin_nm=truth.gravity_sin_nm * factors["gravity"],
                       gravity_cos_nm=truth.gravity_cos_nm * factors["gravity"], linear=truth.linear, source=f"description (seed {description_seed})")  # fmt: skip
    # the spring-like term the description predicts at the origin: its spring and its gravity's slope there (what the closed form subtracts)
    # the gearbox's datasheet backlash is the description's too (the dead band is a catalogue figure, not a load it gets wrong)
    return replace(model, stiffness_nm_rad=truth.spring_nm_rad * factors["spring"] + model.gravity_stiffness_at(origin),
                   backlash_rad=getattr(truth, "backlash_rad", 0.0)), factors


def configured_loop(truth: Any, servo: Servo, model: PlantModel, *, structural_hz: float = 0.0) -> LoopModel:
    """The loop as the board's configuration states it (delay, current loop, filter, rate, encoder) and the load the DESCRIPTION predicts at
    the origin; no sensor noise (the descriptions state none)."""

    loop = loop_of_truth(truth, min(servo.envelope.max_torque_nm, servo.torque_limit_nm), travel=servo.envelope.travel_rad, structural_hz=structural_hz)
    origin = servo.envelope.origin_rad or 0.0
    load = model.gravity_cos_nm if model.linear else model.gravity_sin_nm * math.sin(origin) + model.gravity_cos_nm * math.cos(origin)
    return replace(loop, velocity_noise_rad_s=NO_STATED_NOISE, gravity_load_nm=load, origin_rad=origin, backlash_rad=model.backlash_rad)


def _single(name: str, description_seed: int, objective: Objective) -> Case:
    from ..oracle import closed_form_ideal
    from .servo_sim import ServoSim

    factory, truth, structural, title, unit = _single_truth(name)
    model, factors = described_single(name, truth, factory, description_seed)
    seed, _ = analytic_controller(model, configured_loop(truth, factory, model, structural_hz=structural), objective)
    servo = replace(_guarded(factory, seed), priors=model, structural_hz=structural or None, loop=configured_loop(truth, factory, model))
    plant = ServoSim(servo, truth)
    ideal = closed_form_ideal(plant, servo, objective)
    _check_guard(name, servo, ideal[0])
    return Case(name=name, dof=1, objective=objective, feedforward=model.feedforward(), seed=seed, exact_closed_form=True,
                inertia_ratio={servo.name: factors["inertia"]}, servo=servo, plant=plant, described={servo.name: model}, title=title, unit=unit,
                description_seed=description_seed)  # fmt: skip


SINGLE = ("lever", "mass_spring", "conveyor", "crab_claw")
SINGLE_OBJECTIVE = Objective()
# WHY one repeat on the arms: an ArmSim tape costs ~10x a ServoSim one and its noise is seeded per tape set; the per-joint gates and the
# coordinated check already play four tape sets
ARM_OBJECTIVE = Objective(repeats=1)


# ------------------------------------------------------------------------------------------------------------------------- several joints


def _arm_truth(name: str):
    """(arm with its factory gains, hidden truths, fixture, payload kg, payload site, title, unit) of a multi-joint morphology."""

    if name == "rr_arm":
        from .rr_arm_truths import rr_arm

        arm, truths, path = rr_arm(payload_kg=0.5)
        return arm, truths, path, 0.5, "tool", "RR arm (2 DOF, vertical plane)", "mrad"
    if name == "xy_cartesian":
        from .xy_truths import xy_cartesian

        arm, truths, path = xy_cartesian(payload_kg=0.4)
        return arm, truths, path, 0.4, "tool", "XY Cartesian table (2 DOF)", "mm"
    if name == "five_bar":
        from .five_bar_truths import PAYLOAD_SITE, five_bar

        arm, truths, path = five_bar(payload_kg=0.5)
        return arm, truths, path, 0.5, PAYLOAD_SITE, "Five-bar (2 DOF, closed chain)", "mrad"
    if name == "gantry":
        from .gantry_truths import gantry

        arm, truths, path = gantry(payload_kg=1.0)
        return arm, truths, path, 1.0, "tool", "Cartesian gantry (3 DOF)", "mm"
    if name == "six_axis":
        from .arm_truths import ur5e_arm

        arm, truths, path = ur5e_arm(payload_kg=2.0)
        return arm, truths, path, 2.0, "tool", "Six-axis arm", "mrad"
    if name.startswith("hand_"):
        from .hand_truths import hand

        motors = int(name.split("_")[1])
        arm, truths, path = hand(motors)
        return arm, truths, path, 0.0, "tool", f"Robot hand ({motors} motors)", "mrad"
    raise ValueError(name)


def _sim(arm, truths, path, payload_kg: float, payload_site: str):
    from .mujoco_arm import ArmSim

    return ArmSim(arm, truths, mjcf_path=path, payload_kg=payload_kg, payload_site=payload_site)


def joint_loop(sim, servo: Servo) -> LoopModel:
    """An arm joint's loop as configured (delay, current loop, filter, rate, the encoder's count) and the gravity the nominal model says it
    holds at home; no sensor noise (the descriptions state none)."""

    configured, truth = sim.loop(servo.name), sim.truths[servo.name]
    quantum = ((1.0 if servo.linear else 2 * math.pi) / truth.encoder_counts_per_rev) if truth.encoder_counts_per_rev else 0.0
    return LoopModel(delay_s=configured["delay_s"], torque_bandwidth_hz=configured["torque_bandwidth_hz"], velocity_filter_hz=configured["velocity_filter_hz"],
                     loop_hz=configured["loop_hz"], velocity_noise_rad_s=NO_STATED_NOISE, position_quantum_rad=quantum,
                     torque_cap_nm=min(servo.envelope.max_torque_nm, servo.torque_limit_nm), travel=servo.envelope.travel_rad,
                     gravity_load_nm=sim.model_gravity(servo.name), origin_rad=servo.envelope.origin_rad or 0.0)  # fmt: skip


def _wrong_inertia(name: str, arm, truths, path, payload_kg: float, payload_site: str, description_seed: int):
    """(arm, truths) whose nominal model says each joint's effective inertia is ``errors(...)["inertia"]`` x the truth's.

    The description's number is the datasheet rotor armature (``Servo.rotor_inertia_kg_m2``) the nominal model adds to the links; the
    truth's is ``JointTruth.armature_kg_m2``. A joint's effective inertia (the other actuated joints locked) is its links' plus its own
    armature, so either moves it one for one. WHY two ways: a description heavier than the truth is a datasheet armature set high; one
    LIGHTER than the links alone cannot come from a negative armature, so there the description keeps its datasheet number and the hidden
    truth carries the heavier rotor instead - the ratio the tuner faces is the same.
    """

    bare = replace(arm, joints=tuple(replace(servo, rotor_inertia_kg_m2=0.0) for servo in arm.joints))
    links = {servo.name: _sim(bare, truths, path, payload_kg, payload_site).model_inertia(servo.name) for servo in arm.joints}
    truth_sim = _sim(arm, truths, path, payload_kg, payload_site)
    servos, new_truths = [], dict(truths)
    for servo in arm.joints:
        target = errors(name, servo.name, description_seed)["inertia"]
        true_inertia = truth_sim.true_joint_model(servo.name).inertia_kg_m2
        described = target * true_inertia - links[servo.name]
        if described >= 0.0:
            servos.append(replace(servo, rotor_inertia_kg_m2=described))
        else:
            datasheet = servo.rotor_inertia_kg_m2 or 0.0
            heavier = (links[servo.name] + datasheet) / target - true_inertia
            new_truths[servo.name] = replace(truths[servo.name], armature_kg_m2=truths[servo.name].armature_kg_m2 + heavier)
            servos.append(servo)
    return replace(arm, joints=tuple(servos)), new_truths


def arm_case(name: str, description_seed: int, objective: Objective) -> Case:
    from ..oracle import closed_form_ideal

    factory_arm, truths, path, payload_kg, payload_site, title, unit = _arm_truth(name)
    arm, truths = _wrong_inertia(name, factory_arm, truths, path, payload_kg, payload_site, description_seed)
    sim = _sim(arm, truths, path, payload_kg, payload_site)
    model_feedforward = sim.model_feedforward_active
    described, seeds, feedforwards, guarded = {}, {}, {}, []
    for servo in arm.joints:
        factors = errors(name, servo.name, description_seed)
        truth = truths[servo.name]
        if model_feedforward:
            gravity_sin = gravity_cos = 0.0  # the robot model feeds gravity one level up
        elif servo.feedforward.gravity_sin_nm or servo.feedforward.gravity_cos_nm:
            # a closed chain's box carries gravity: the description's own fit at home (value and slope), with its error
            gravity_sin, gravity_cos = servo.feedforward.gravity_sin_nm * factors["gravity"], servo.feedforward.gravity_cos_nm * factors["gravity"]
        else:
            held = sim.model_gravity(servo.name) * factors["gravity"]
            home = servo.envelope.origin_rad or 0.0
            gravity_sin, gravity_cos = (0.0, held) if servo.linear else (held * math.sin(home), held * math.cos(home))
        model = PlantModel(inertia_kg_m2=sim.model_inertia(servo.name), viscous_nm_s_rad=truth.viscous_nm_s_rad * factors["friction"],
                           coulomb_nm=truth.coulomb_nm * factors["friction"], gravity_sin_nm=gravity_sin, gravity_cos_nm=gravity_cos, linear=servo.linear,
                           source=f"description (seed {description_seed})")  # fmt: skip
        seed, _ = analytic_controller(model, joint_loop(sim, servo), objective)
        feedforward = model.feedforward()
        if model_feedforward:
            feedforward = replace(feedforward, inertia_kg_m2=0.0, gravity_sin_nm=0.0, gravity_cos_nm=0.0)  # the box adds friction only
        described[servo.name], seeds[servo.name], feedforwards[servo.name] = model, seed, feedforward
        guarded.append(replace(_guarded(servo, seed), priors=model, feedforward=Feedforward(linear=servo.linear), loop=joint_loop(sim, servo)))
    arm = replace(arm, joints=tuple(guarded))
    sim = _sim(arm, truths, path, payload_kg, payload_site)
    ratios = {}
    for servo in arm.joints:
        plant = sim.joint(servo.name, holds={})
        ratios[servo.name] = sim.model_inertia(servo.name) / sim.true_joint_model(servo.name).inertia_kg_m2
        _check_guard(name, servo, closed_form_ideal(plant, servo, objective)[0])
    return Case(name=name, dof=len(arm.joints), objective=objective, feedforward=feedforwards, seed=seeds, exact_closed_form=False,
                inertia_ratio=ratios, arm_plant=sim, described=described, title=title, unit=unit, description_seed=description_seed)  # fmt: skip


def case(name: str, *, description_seed: int) -> Case:
    """The ``name`` morphology described wrongly from ``description_seed`` (deterministic: the same seed is the same description)."""

    if name not in MORPHOLOGIES:
        raise ValueError(f"unknown morphology {name!r}; one of {', '.join(MORPHOLOGIES)}")
    if name in SINGLE:
        return _single(name, description_seed, SINGLE_OBJECTIVE)
    return arm_case(name, description_seed, ARM_OBJECTIVE)
