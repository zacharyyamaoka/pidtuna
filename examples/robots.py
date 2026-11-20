"""Every robot morphology, tuned from a WRONG description and graded against the oracle - plus the older factory / analytic / tuned comparison.

    python examples/robots.py --out /tmp/pidtuna-gallery [--only lever rr_arm ...] [--seeds 0 1]      # needs pidtuna[arm]
    python examples/robots.py --compare --out /tmp/pidtuna-robots [--only lever conveyor ...]         # the older comparison

The gallery (default): for each morphology in ``pidtuna.plants.morphologies.MORPHOLOGIES`` and each description seed, ``case(name,
description_seed=seed)`` builds the hidden plant and a description of it that is wrong (inertia x0.5-2, friction x0-2, noise), the analytic
start from that description and the nominal feed-forward; ``tune`` / ``tune_arm`` run from there with the oracle on, exactly as
``tests/test_acceptance_oracle.py`` does, and the result is graded by the same thresholds. It writes, into ``--out``:

- ``results.json`` - the summary table (schema below);
- ``results.md`` - the same table as Markdown;
- ``<robot>/seed<k>/report.html`` - ``tuning.log.to_html``: every stage, rung and candidate of that tune.

``results.json`` (schema ``pidtuna/oracle-gallery-1``; the website re-exports from it)::

    {"schema": "pidtuna/oracle-gallery-1",
     "thresholds": {"closed_form_tolerance": 0.2, "max_regret": 0.15, "min_wrongness": 1.25},
     "rows": [{                                   # one per (robot, description seed)
        "robot": "lever", "title": str, "dof": int, "description_seed": int, "unit": "mrad" | "mm",
        "exact_closed_form": bool,                # the 20 % closed-form check applies (the one-joint plants)
        "pass": bool, "seconds": float, "report": "lever/seed0/report.html",
        "joints": [{
            "joint": str, "inertia_ratio": float, # described J / true J
            "as_found": {"kp", "kd", "cost"},     # cost: the oracle's (stop p90 + tracking RMS, each over as found's): as found = 2
            "seed": {"kp", "kd"},                 # the analytic start from the wrong description
            "tuned": {"kp", "kd", "cost"},
            "closed_form": {"kp", "kd", "cost", "binding", "regret", "box"},   # analytic_controller on the TRUE model; cost and regret
                                                  # (cost / search cost - 1) where its gains could play inside the guard, else null;
                                                  # box (one-joint plants): {"regret", "kp", "kd", "points", "check_tuned_cost"} - the
                                                  # best regret of the closed form and its +-20 % corners on the oracle's tapes
            "search": {"kp", "kd", "cost", "gain_margin"},               # the best admissible PD the brute-force grid found; its gain
                                                  # margin on the true loop model (the closed form holds objective.gain_margin = 2)
            "regret": float,                      # tuned cost / search cost - 1 (null when ungraded)
            "ungraded": str | null,               # why there is no regret (the search found no admissible candidate), in words
            "on_truth": {rule: float},            # the delivered gains replayed on the truth (oracle.rules_on_truth): value / limit per
                                                  # rule, > 1 breaks it (damping floor and ceiling, gain margin, encoder count, linear range)
            "identified": {"inertia_error", "viscous_error"} | null,  # the tune's identified model against the truth: model / truth - 1
            "closed_form_error": {"kp", "kd"},    # tuned / closed form - 1
            "checks": {"regret": bool, "closed_form": bool | null},
            "pass": bool}]}]}

Costs and gains are SI at the joint output (N.m/rad, N.m.s/rad; a linear axis N/m, N.s/m). NaN is written as null.

The comparison (``--compare``): for the older robot list, three sets of gains each - factory, the analytic starting point, the tuned result:
- factory   the gains it ships with (deliberately conservative defaults, as a vendor or a first bring-up would set);
- analytic  ``analytic.analytic_controller`` on what the DESCRIPTION knows (CAD / mass matrix, datasheet friction, the configured
            loop and sensors) - computed before any tuning motion;
- tuned     ``tune`` / ``tune_arm`` seeded with the analytic point: identify, sweep, refine, verify on the hidden true plant.
All three run under the same feed-forward - the description's nominal model (``nominal_feedforward`` / ``arm_feedforwards``), held
fixed - so they differ only in kp and kd, and all three play the same motion no tuner stage has seen (a single joint's evaluation tapes, seed 2; for a multi-joint robot, every joint's own pick-and-place
tape at once, seed 202). Writes ``<out>/<robot>/summary.json`` and ``traces.npz`` per robot, and ``<out>/index.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pidtuna import config, tapes
from pidtuna import gains as gainlib
from pidtuna.analytic import LoopModel, analytic_controller, candidate, limits, loop_of_truth
from pidtuna.arm import coordinated_tapes, eased, tune_arm
from pidtuna.plants.servo_sim import ServoSim
from pidtuna.score import score
from pidtuna.tune import evaluate, tune
from pidtuna.types import Controller, Feedforward, Gains, Objective, PlantModel, Tape

VIRTUAL_GUARD = (0.001, 1000.0)  # sim only: factory gains are deliberately soft; a finger joint's analytic point sits ~700x above them
GOAL = Objective()
EVALUATION_SEED, ARM_EVALUATION_SEED = 2, 202  # held-out motion no tuner stage has seen
# WHY no sensor noise in the analytic start: read from the hidden truth it would peek; measured over a standstill second it counts the
# joint's own sag (the five-bar under a 2 kg payload) or settling ring (a 10 Hz, lightly damped hold) as noise, so a hidden load would
# move the start. The descriptions here state no noise, so the start bounds none (LoopModel: 0 = unknown) - it is computed before
# anything moves - and the tuner's identification and sweep meet the real noise. (The noise bound bound none of the 33 starts.)
NO_STATED_NOISE = 0.0
ARM_GOAL = Objective(repeats=1)


def _scores(traces) -> dict:
    return config.score_dict(score(traces))


def bound_limits(model: PlantModel, loop: LoopModel, goal: Objective) -> dict[str, float | None]:
    """Each analytic bound alone: the largest wn whose gains it passes (None: none below 5000 rad/s). The report draws these as
    the walls the analytic point stops at."""

    def passes(name: str, wn: float) -> bool:
        return limits(model, loop, candidate(model, loop, wn, goal.damping_ratio), margin=goal.gain_margin)[name]

    out: dict[str, float | None] = {}
    for name in limits(model, loop, candidate(model, loop, 1.0, goal.damping_ratio), margin=goal.gain_margin):
        low, high = math.log(0.5), math.log(5000.0)
        if passes(name, 5000.0):
            out[name] = None
            continue
        if not passes(name, 0.5):
            out[name] = 0.5
            continue
        for _ in range(40):
            middle = 0.5 * (low + high)
            low, high = (middle, high) if passes(name, math.exp(middle)) else (low, middle)
        out[name] = math.exp(low)
    return out


def single_axis_setup(name: str):
    """(servo, hidden truth, the description's nominal model, the configured loop, title, unit, description) of the lever or the conveyor -
    the setup ``single_axis`` uses."""

    if name == "lever":
        from pidtuna.plants.demo_joints import demo_joint

        servo, truth = demo_joint("lever", gain_scale_range=VIRTUAL_GUARD)
        # what CAD + datasheet give (literals - the description never reads the hidden Truth): the lever and hub without the cable and
        # bracket, the gearbox datasheet's friction, CAD gravity
        nominal = PlantModel(inertia_kg_m2=0.104, viscous_nm_s_rad=0.05, coulomb_nm=0.5, gravity_sin_nm=3.8, source="CAD + datasheet")
        loop = configured_loop(truth, servo, nominal)
        title, unit, description = "Actuator on a lever", "mrad", "a geared servo (10:1) driving a 0.12 kg·m² lever with 4 N·m of gravity"
    elif name == "conveyor":
        from pidtuna.plants.conveyor_truths import BELT_KG, NOMINAL_KG, conveyor

        servo, truth, nominal = conveyor(gain_scale_range=VIRTUAL_GUARD)
        belt_hz = math.sqrt(2.5e4 * (1.0 / (NOMINAL_KG - BELT_KG) + 1.0 / BELT_KG)) / (2 * math.pi)  # datasheet belt stiffness, empty belt
        loop = configured_loop(truth, servo, nominal, structural_hz=belt_hz)
        title, unit, description = "Conveyor belt", "mm", "a belt conveyor driven through 10:1 and a 50 mm drum, carrying 15 kg of parcels the description does not know about"
    else:
        raise ValueError(name)
    return servo, truth, nominal, loop, title, unit, description


def nominal_feedforward(nominal: PlantModel) -> Feedforward:
    """The description's own feed-forward for a single axis: its nominal model's inertia, friction and gravity (never the hidden truth's)."""

    return nominal.feedforward()


def single_axis(name: str, log=lambda _: None, *, oracle: bool = True) -> tuple[dict, dict]:
    """A lever (a gravity-loaded geared joint) or a conveyor belt: ServoSim, the description's model, three sets of gains."""

    servo, truth, nominal, loop, title, unit, description = single_axis_setup(name)
    analytic, info = analytic_controller(nominal, loop, GOAL)
    feedforward = nominal_feedforward(nominal)
    log(f"== {title}: analytic start from the description: {info['label']}, kp {analytic.kp:.4g} kd {analytic.kd:.4g}")
    plant = ServoSim(servo, truth)
    started = time.time()
    result = tune(servo, plant, GOAL, seed=analytic, feedforward=feedforward, log=log, oracle=oracle)
    tuned, model = result.gains[servo.name], result.models[servo.name]
    # WHY seed 2: tune's own verify gate already chose between as found and the pick on seed 1; the comparison here must be motion
    # no stage of the tuner has seen
    held = [tapes.within_torque(tape, servo, model) for tape in tapes.evaluation(servo, seed=EVALUATION_SEED)]
    played = evaluate(plant, [Controller(gains, feedforward, label=label) for gains, label in ((servo.gains, "factory"), (analytic, "analytic"), (tuned, "tuned"))],
                      held, GOAL.repeats)  # fmt: skip
    summary = {
        "robot": name, "title": title, "description": description, "unit": unit, "kind": "single axis", "seconds": time.time() - started,
        "feedforward_held": asdict(feedforward),
        "joints": {servo.name: {
            "axis": servo.axis,
            "factory": {"gains": asdict(servo.gains), "score": _scores(played[0][1])},
            "analytic": {"gains": asdict(analytic), "score": _scores(played[1][1]),
                         "wn": info["wn"], "zeta": info["zeta"], "binding": info["binding"], "gain_margin": info["gain_margin"],
                         "bounds": bound_limits(nominal, loop, GOAL)},
            "tuned": {"gains": asdict(tuned), "score": _scores(played[2][1]), "verdict": result.verdicts[servo.name], "notes": result.notes,
                      "ideal": config.ideal_dict((result.ideal or {}).get(servo.name))},
            "model": {"nominal": config.model_dict(nominal), "identified": config.model_dict(model),
                      "truth": {"inertia": truth.inertia_kg_m2, "coulomb": truth.coulomb_nm, "viscous": truth.viscous_nm_s_rad,
                                "gravity": math.hypot(truth.gravity_sin_nm, truth.gravity_cos_nm)}},
        }},
    }
    # WHY every evaluation trace, not the first: the summary scores all eight; with one kept, the traces could not reproduce their own
    # aggregate (the lever's first tuned trace rescored 8.6 mrad against the aggregate 6.5)
    traces = {f"{label}:{servo.name}": list(played[index][1]) for index, label in enumerate(("factory", "analytic", "tuned"))}
    return summary, traces


def configured_loop(truth, servo, nominal: PlantModel, *, structural_hz: float = 0.0) -> LoopModel:
    """A ServoSim joint's loop as its configuration states it (delay, current loop, filter, rate, encoder - board settings) and the gravity
    the description predicts at the origin. No sensor noise: the description states none (``NO_STATED_NOISE``)."""

    loop = loop_of_truth(truth, min(servo.envelope.max_torque_nm, servo.torque_limit_nm), travel=servo.envelope.travel_rad, structural_hz=structural_hz)
    origin = servo.envelope.origin_rad or 0.0
    load = nominal.gravity_cos_nm if nominal.linear else nominal.gravity_sin_nm * math.sin(origin) + nominal.gravity_cos_nm * math.cos(origin)
    return replace(loop, velocity_noise_rad_s=NO_STATED_NOISE, gravity_load_nm=load)


def _loop_of_joint(sim, servo, truth) -> LoopModel:
    """An arm joint's configured loop (ArmSim.loop: delay, current loop, filter, rate; the encoder's counts); no sensor noise (``NO_STATED_NOISE``)."""

    loop = sim.loop(servo.name) if hasattr(sim, "loop") else {}
    counts = truth.encoder_counts_per_rev
    quantum = ((1.0 if servo.linear else 2 * math.pi) / counts) if counts else 0.0
    loop_hz = loop.get("loop_hz", getattr(sim, "loop_hz", 4000.0))
    return LoopModel(delay_s=loop["delay_s"], torque_bandwidth_hz=loop["torque_bandwidth_hz"], velocity_filter_hz=loop["velocity_filter_hz"], loop_hz=loop_hz,
                     velocity_noise_rad_s=NO_STATED_NOISE, position_quantum_rad=quantum,
                     torque_cap_nm=min(servo.envelope.max_torque_nm, servo.torque_limit_nm), travel=servo.envelope.travel_rad,
                     gravity_load_nm=sim.model_gravity(servo.name))  # the arm's feed-forward or the box's: it uses this joint's cap either way


def arm_seeds(sim, arm, goal: Objective) -> tuple[dict, dict, dict, dict]:
    """Per joint, the analytic start (PD gains) from what the DESCRIPTION knows: the robot model's inertia and (closed chains) gravity, the
    servo's friction priors where its description has them (none otherwise), the configured loop - nothing measured, nothing moved. WHY a
    function with a test: taking "datasheet" friction as a share of the hidden truth, doubling the hidden friction would move the start
    before anything had moved. Returns (seeds, infos, nominal models, bounds)."""

    seeds, infos, nominal, bounds = {}, {}, {}, {}
    for servo in arm.joints:
        terms = sim.joint(servo.name, holds={}).feedforward_terms
        coulomb_only = "inertia" not in terms  # the robot model feeds gravity / link inertia one level up
        # a closed chain has no model feed-forward one level up (ArmSim switches it off), so its box carries gravity: the description's
        # holding torque at home, as a pendulum through home (a slide: a constant force)
        gravity = 0.0 if coulomb_only else sim.model_gravity(servo.name)
        home = servo.envelope.origin_rad or 0.0
        gravity_sin, gravity_cos = (0.0, gravity) if servo.linear else (gravity * math.sin(home), gravity * math.cos(home))
        priors = servo.priors
        model = PlantModel(inertia_kg_m2=sim.model_inertia(servo.name), viscous_nm_s_rad=priors.viscous_nm_s_rad if priors else 0.0,
                           coulomb_nm=priors.coulomb_nm if priors else 0.0, gravity_sin_nm=gravity_sin, gravity_cos_nm=gravity_cos,
                           source="robot model + servo priors" if priors else "robot model (no friction in the description)", linear=servo.linear)
        loop = _loop_of_joint(sim, servo, sim.truths[servo.name])
        seed, info = analytic_controller(model, loop, goal)
        bounds[servo.name] = bound_limits(model, loop, goal)
        seeds[servo.name], infos[servo.name], nominal[servo.name] = seed, info, model
    return seeds, infos, nominal, bounds


def arm_feedforwards(sim, arm, nominal: dict[str, PlantModel]) -> dict[str, Feedforward]:
    """Per joint, the feed-forward its box adds, from the description's nominal model (``arm_seeds``' third value): friction only where
    the robot model feeds gravity and link inertia one level up; the whole nominal model on a closed chain, where it cannot."""

    out = {}
    for servo in arm.joints:
        feedforward = nominal[servo.name].feedforward()
        if "inertia" not in sim.joint(servo.name, holds={}).feedforward_terms:
            feedforward = replace(feedforward, inertia_kg_m2=0.0, gravity_sin_nm=0.0, gravity_cos_nm=0.0)
        out[servo.name] = feedforward
    return out


def arm_setup(name: str):
    """(ArmSim, fixture path, payload kg, tool site, title, unit, description) of an arm-like robot - the setup ``multi_joint`` and
    an oracle study can share."""

    from pidtuna.plants.mujoco_arm import ArmSim

    payload, tool_site = 0.0, "tool"
    if name == "ur5e":
        from pidtuna.plants.arm_truths import ur5e_arm

        arm, truths, path = ur5e_arm(payload_kg=2.0, gain_scale_range=VIRTUAL_GUARD)
        payload = 2.0
        title, unit, description = "6-axis robot arm", "mrad", "a UR5e-class 6-axis arm with a 2 kg payload its model does not know"
    elif name == "gantry":
        from pidtuna.plants.gantry_truths import gantry

        arm, truths, path = gantry(payload_kg=1.0, gain_scale_range=VIRTUAL_GUARD)
        payload = 1.0
        title, unit, description = "Cartesian gantry", "mm", "an XYZ gantry: belt-driven X and Y, ball-screw Z carrying a tool and a 1 kg payload"
    elif name == "five_bar":
        from pidtuna.plants.five_bar_truths import five_bar

        arm, truths, path = five_bar(payload_kg=0.5, gain_scale_range=VIRTUAL_GUARD)
        payload, tool_site = 0.5, "site_ee"
        title, unit, description = "Five-bar arm", "mrad", "a closed-chain five-bar elbow (measured plant), J2 and C1 driven, J3 and C2 passive"
    elif name.startswith("hand_"):
        from pidtuna.plants.hand_truths import hand

        motors = int(name.split("_")[1])
        arm, truths, path = hand(motors, gain_scale_range=VIRTUAL_GUARD)
        title, unit, description = f"Robot hand, {motors} motors", "mrad", {2: "two opposed fingers (a claw)", 3: "three fingers x 1 joint",
                                                                             6: "three fingers x 2 joints", 9: "three fingers x 3 joints"}[motors]
    else:
        raise ValueError(name)
    kwargs = {"mjcf_path": path, "payload_kg": payload}
    if payload and "payload_site" in ArmSim.__init__.__code__.co_varnames:
        kwargs["payload_site"] = tool_site
    return ArmSim(arm, truths, **kwargs), path, payload, tool_site, title, unit, description


def multi_joint(name: str, log=lambda _: None, *, oracle: bool = True) -> tuple[dict, dict]:
    """An arm-like robot in MuJoCo: per joint the analytic point from the NOMINAL model, tune_arm seeded with it under the description's
    feed-forward, then every joint playing its own held-out pick-and-place tape at once under factory / analytic / tuned gains."""

    sim, path, payload, tool_site, title, unit, description = arm_setup(name)
    arm = sim.arm
    seeds, infos, nominal, bounds = arm_seeds(sim, arm, ARM_GOAL)
    feedforwards = arm_feedforwards(sim, arm, nominal)
    for servo in arm.joints:
        log(f"== {title} {servo.name}: analytic start from the description: {infos[servo.name]['label']}, kp {seeds[servo.name].kp:.4g} kd {seeds[servo.name].kd:.4g}")
    started = time.time()
    result = tune_arm(sim, ARM_GOAL, seeds=seeds, feedforward=feedforwards, log=log, oracle=oracle)
    # WHY not 101: tune_arm's coordinated back-off already looked at seed 101's tapes
    # eased per joint with its identified model, as the single-axis examples and every tuner stage play (arm.eased)
    arm_tapes = eased(sim, coordinated_tapes(sim, seed=ARM_EVALUATION_SEED), result.models)
    factory = {servo.name: Controller(servo.gains, feedforwards[servo.name], label="factory") for servo in arm.joints}
    analytic = {servo.name: Controller(seeds[servo.name], feedforwards[servo.name], label="analytic") for servo in arm.joints}
    tuned = {servo.name: Controller(result.gains[servo.name], feedforwards[servo.name], label="tuned") for servo in arm.joints}
    played = {label: sim.run_arm(arm_tapes, controllers) for label, controllers in (("factory", factory), ("analytic", analytic), ("tuned", tuned))}
    # WHY the original workload too: the arm evaluation plays eased tapes; factory and tuned on the uneased tapes keep the results
    # comparable with any scored before tapes were eased
    raw_tapes = coordinated_tapes(sim, seed=ARM_EVALUATION_SEED)
    original = {label: sim.run_arm(raw_tapes, controllers) for label, controllers in (("factory", factory), ("tuned", tuned))}
    joints = {}
    for servo in arm.joints:
        info = infos[servo.name]
        joints[servo.name] = {
            "axis": servo.axis,
            "home": servo.envelope.origin_rad,
            "original_workload": {label: _scores(original[label][servo.name]) for label in original},
            "factory": {"gains": asdict(servo.gains), "score": _scores(played["factory"][servo.name])},
            "feedforward_held": asdict(feedforwards[servo.name]),
            "analytic": {"gains": asdict(seeds[servo.name]), "score": _scores(played["analytic"][servo.name]),
                         "wn": info["wn"], "zeta": info["zeta"], "binding": info["binding"], "gain_margin": info["gain_margin"],
                         "bounds": bounds[servo.name]},
            "tuned": {"gains": asdict(result.gains[servo.name]), "score": _scores(played["tuned"][servo.name]), "verdict": result.verdicts[servo.name],
                      "notes": [note for note in result.notes if note.startswith(f"{servo.name}:")],
                      "ideal": config.ideal_dict((result.ideal or {}).get(servo.name))},
            "model": {"nominal": config.model_dict(nominal[servo.name]), "identified": config.model_dict(result.models[servo.name]),
                      "truth": {"inertia_note": "M(q)jj + armature of the TRUE model (payload in)"}},
        }
    summary = {"robot": name, "title": title, "description": description, "unit": unit, "kind": "multi joint", "seconds": time.time() - started,
               "joints": joints, "notes": result.notes, "fixture": str(path), "tool_site": tool_site, "payload_kg": payload,
               "tool_error_mm": _tool_error(sim, path, tool_site, played) if not name.startswith("hand_") else None}
    traces = {f"{label}:{joint}": trace for label, group in played.items() for joint, trace in group.items()}
    return summary, traces


def _tool_error(sim, path: Path, site: str, played: dict) -> dict:
    """RMS tool-point error (mm) of each controller against the reference, from the fixture's forward kinematics (closed chains:
    the passive joints are not logged, so a closed chain reports joint-space only)."""

    import mujoco

    model = mujoco.MjModel.from_xml_path(str(path))
    if model.neq:
        return {}
    data = mujoco.MjData(model)
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site)
    names = [servo.name for servo in sim.arm.joints]
    addresses = [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint)] for joint in names]

    def points(q: np.ndarray) -> np.ndarray:
        out = np.zeros((len(q), 3))
        for row, values in enumerate(q):
            data.qpos[addresses] = values
            mujoco.mj_kinematics(model, data)
            out[row] = data.site_xpos[site_id]
        return out

    out = {}
    for label, group in played.items():
        rows = min(len(group[joint].t) for joint in names)
        measured = np.column_stack([group[joint].q[:rows] for joint in names])
        target = np.column_stack([group[joint].q_target[:rows] for joint in names])
        out[label] = float(1e3 * np.sqrt(np.mean(np.sum((points(measured) - points(target)) ** 2, axis=1))))
    return out


ROBOTS = ("lever", "conveyor", "ur5e", "gantry", "five_bar", "hand_2", "hand_3", "hand_6", "hand_9")


GALLERY_SCHEMA = "pidtuna/oracle-gallery-1"
# the acceptance test's thresholds (tests/test_acceptance_oracle.py, the ruler): mirrored here to grade, never moved to pass
CLOSED_FORM_TOLERANCE, MAX_REGRET, MIN_WRONGNESS = 0.20, 0.15, 1.25


def _finite(value: float | None) -> float | None:
    return None if value is None or not math.isfinite(value) else float(value)


def _search_margin(plant, servo, gains) -> float | None:
    """The gain margin ``gains`` leave on the plant's TRUE loop model (what the closed form holds at objective.gain_margin)."""

    from pidtuna.analytic import gain_margin
    from pidtuna.oracle import true_loop, true_model

    model, loop = true_model(plant), true_loop(plant, servo)
    if model is None or loop is None:
        return None
    return _finite(gain_margin(model.inertia_kg_m2, model.viscous_nm_s_rad, gains, loop, model.stiffness_nm_rad))


def closed_form_box(morphology, tuning, name: str, ideal) -> dict | None:
    """The best regret any gains within the closed-form tolerance can reach: the closed form and its +-20 % corners in kp and kd, played on
    the oracle's own tapes against the same as-found reference and gates. Above MAX_REGRET, no gains pass both checks - the one-joint
    acceptance is then unreachable for any tuner, not missed by this one. ``check``: the tuned gains' cost recomputed here (must equal
    the oracle's ``tuned_cost``, else the box ran on other tapes)."""

    from pidtuna.tune import cost, evaluate, rejections
    from pidtuna.types import held_feedforward

    closed = ideal.closed_form
    if closed is None or morphology.arm_plant is not None:
        return None
    servo, plant, objective = morphology.servo, morphology.plant, morphology.objective
    feedforward = held_feedforward(morphology.feedforward, servo)
    held = [tapes.within_torque(tape, servo, tuning.models[name]) for tape in tapes.evaluation(servo, seed=1)]
    steps = (1.0 - CLOSED_FORM_TOLERANCE, 1.0, 1.0 + CLOSED_FORM_TOLERANCE)
    box = [Gains(closed.kp * kp, closed.kd * kd) for kp in steps for kd in steps]
    box = [gains for gains in box if gainlib.within(gains, servo)]
    controllers = [Controller(servo.gains, feedforward, label="as found"), Controller(tuning.gains[name], feedforward, label="tuned")]
    controllers += [Controller(gains, feedforward, label="box") for gains in box]
    played = evaluate(plant, controllers, held, objective.repeats)
    reference = played[0][0]
    gates = {"ringing_mrad": ideal.info["ringing_mrad"], "chatter_nm": ideal.info["chatter_nm"]}
    best = None
    for gains, (result, _) in zip(box, played[2:]):
        if not rejections(result, reference, objective, **gates):
            value = cost(result, reference, objective)
            if best is None or value < best[0]:
                best = (value, gains)
    return {"regret": None if best is None else best[0] / ideal.search_cost - 1.0, "kp": None if best is None else best[1].kp,
            "kd": None if best is None else best[1].kd, "points": len(box), "check_tuned_cost": cost(played[1][0], reference, objective)}


def grade(morphology, tuning) -> dict:
    """One gallery row: per joint the tuned, closed-form and search-ideal gains and costs, and the acceptance test's verdicts."""

    from pidtuna.oracle import closed_form_ideal, rules_on_truth

    joints, every = [], True
    seeds = morphology.seed if isinstance(morphology.seed, dict) else {morphology.servo.name: morphology.seed}
    for name, ideal in (tuning.ideal or {}).items():
        servo = morphology.servo if morphology.arm_plant is None else morphology.arm_plant.arm.joint(name)
        plant = morphology.plant if morphology.arm_plant is None else morphology.arm_plant.joint(name, holds={})
        tuned, closed = tuning.gains[name], ideal.closed_form
        binding = closed_form_ideal(plant, servo, morphology.objective)[1]["binding"]
        regret_ok = bool(math.isfinite(ideal.regret) and ideal.regret <= MAX_REGRET)
        error = {term: getattr(tuned, term) / getattr(closed, term) - 1.0 if closed is not None and getattr(closed, term) else None for term in ("kp", "kd")}
        closed_ok = None
        if morphology.exact_closed_form:
            # pytest.approx(want, rel=0.2): |got - want| <= 0.2 |want|
            closed_ok = closed is not None and all(abs(getattr(tuned, term) - getattr(closed, term)) <= CLOSED_FORM_TOLERANCE * abs(getattr(closed, term))
                                                   for term in ("kp", "kd"))  # fmt: skip
        passed = regret_ok and closed_ok is not False
        every &= passed
        closed_cost = _finite(ideal.closed_form_cost)
        joints.append({
            "joint": name, "inertia_ratio": morphology.inertia_ratio[name],
            "as_found": {"kp": servo.gains.kp, "kd": servo.gains.kd, "cost": 2.0},
            "seed": {"kp": seeds[name].kp, "kd": seeds[name].kd},
            "tuned": {"kp": tuned.kp, "kd": tuned.kd, "cost": _finite(ideal.tuned_cost)},
            "closed_form": None if closed is None else {"kp": closed.kp, "kd": closed.kd, "cost": closed_cost, "binding": binding,
                                                        "regret": None if closed_cost is None or not ideal.search_cost else closed_cost / ideal.search_cost - 1.0,
                                                        "box": closed_form_box(morphology, tuning, name, ideal) if morphology.exact_closed_form else None},
            "search": {"kp": ideal.search.kp, "kd": ideal.search.kd, "cost": _finite(ideal.search_cost), "gain_margin": _search_margin(plant, servo, ideal.search)},
            "regret": _finite(ideal.regret), "ungraded": ideal.ungraded, "closed_form_error": error,
            "on_truth": {rule: entry["ratio"] for rule, entry in rules_on_truth(plant, servo, tuned, morphology.objective).items()},
            "identified": _identification_error(tuning.models.get(name), plant), "checks": {"regret": regret_ok, "closed_form": closed_ok}, "pass": passed,
        })  # fmt: skip
    wrong = max(max(ratio, 1.0 / ratio) for ratio in morphology.inertia_ratio.values()) >= MIN_WRONGNESS
    return {"robot": morphology.name, "title": morphology.title, "dof": morphology.dof, "description_seed": morphology.description_seed, "unit": morphology.unit,
            "exact_closed_form": morphology.exact_closed_form, "description_wrong_enough": wrong, "pass": bool(every and wrong and joints), "joints": joints}


def _identification_error(model, plant) -> dict | None:
    """The identified J and b against the truth (model / truth - 1), None when either is missing."""

    from pidtuna.oracle import true_model

    truth = true_model(plant)
    if model is None or truth is None or not truth.inertia_kg_m2 or not truth.viscous_nm_s_rad:
        return None
    return {"inertia_error": model.inertia_kg_m2 / truth.inertia_kg_m2 - 1.0, "viscous_error": model.viscous_nm_s_rad / truth.viscous_nm_s_rad - 1.0}


def gallery_case(name: str, seed: int, out: Path, log=lambda _: None) -> dict:
    """Tune one morphology from one wrong description, as the acceptance test does; write its report; return its graded row."""

    from pidtuna.plants.morphologies import case

    started = time.time()
    morphology = case(name, description_seed=seed)
    if morphology.arm_plant is None:
        tuning = tune(morphology.servo, morphology.plant, morphology.objective, feedforward=morphology.feedforward, seed=morphology.seed, oracle=True, log=log)
    else:
        tuning = tune_arm(morphology.arm_plant, morphology.objective, feedforward=morphology.feedforward, seeds=morphology.seed, oracle=True, log=log)
    report = Path(name) / f"seed{seed}" / "report.html"
    tuning.log.to_html(out / report, title=f"pidtuna: {morphology.title}, description seed {seed}")
    row = grade(morphology, tuning)
    row.update(seconds=time.time() - started, report=str(report), notes=list(tuning.notes))
    return row


def _fmt(value, spec: str = ".3g") -> str:
    return "-" if value is None else format(value, spec)


def table_markdown(rows: list[dict]) -> str:
    """The summary table: one line per (robot, seed, joint)."""

    lines = ["| robot | seed | dof | joint | as-found cost | tuned cost | tuned kp / kd | closed-form ideal kp / kd (bound by) | tuned vs closed form "
             "| search-ideal cost | regret | closed-form regret | best regret within 20 % of the closed form | search GM | pass |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for row in rows:
        for joint in row["joints"]:
            closed, error = joint["closed_form"] or {}, joint["closed_form_error"]
            lines.append(f"| {row['robot']} | {row['description_seed']} | {row['dof']} | {joint['joint']} | {_fmt(joint['as_found']['cost'])} | {_fmt(joint['tuned']['cost'])} "
                         f"| {_fmt(joint['tuned']['kp'], '.4g')} / {_fmt(joint['tuned']['kd'], '.4g')} "
                         f"| {_fmt(closed.get('kp'), '.4g')} / {_fmt(closed.get('kd'), '.4g')} ({closed.get('binding', '-')}) "
                         f"| {_fmt(error['kp'], '+.0%')} / {_fmt(error['kd'], '+.0%')} | {_fmt(joint['search']['cost'])} | {_fmt(joint['regret'], '.3f')} "
                         f"| {_fmt(closed.get('regret'), '.2f')} | {_fmt((closed.get('box') or {}).get('regret'), '.2f')} "
                         f"| {_fmt(joint['search']['gain_margin'], '.2f')} | {'PASS' if joint['pass'] else 'FAIL'} |")  # fmt: skip
    return "\n".join(lines) + "\n"


def write_gallery(rows: list[dict], out: Path) -> None:
    document = {"schema": GALLERY_SCHEMA, "thresholds": {"closed_form_tolerance": CLOSED_FORM_TOLERANCE, "max_regret": MAX_REGRET, "min_wrongness": MIN_WRONGNESS},
                "rows": rows}
    (out / "results.json").write_text(json.dumps(config._clean(document), indent=1) + "\n")
    (out / "results.md").write_text(table_markdown(rows))


def gallery(out: Path, names, seeds, log=lambda _: None) -> list[dict]:
    """Run every (morphology, seed) one at a time; rewrite results.json after each, merging rows already there."""

    from pidtuna.plants.morphologies import MORPHOLOGIES

    path = out / "results.json"
    rows = json.loads(path.read_text())["rows"] if path.is_file() else []
    for name in names:
        for seed in seeds:
            row = gallery_case(name, seed, out, log=log)
            rows = [other for other in rows if (other["robot"], other["description_seed"]) != (name, seed)] + [row]
            order = {robot: index for index, robot in enumerate(MORPHOLOGIES)}
            rows.sort(key=lambda item: (order.get(item["robot"], len(order)), item["description_seed"]))
            write_gallery(rows, out)
            verdicts = "; ".join(f"{joint['joint']} regret {_fmt(joint['regret'], '.3f')}" + (f", kp {_fmt(joint['closed_form_error']['kp'], '+.0%')} kd "
                                 f"{_fmt(joint['closed_form_error']['kd'], '+.0%')} vs closed form" if row["exact_closed_form"] else "") for joint in row["joints"])  # fmt: skip
            print(f"{name} seed {seed} ({row['seconds']:.0f} s): {'PASS' if row['pass'] else 'FAIL'} - {verdicts}", flush=True)
    return rows


def main(argv=None) -> int:
    from pidtuna.plants.morphologies import MORPHOLOGIES

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--only", nargs="*", default=None, help="morphologies (gallery) or robots (--compare); default: all")
    parser.add_argument("--seeds", nargs="*", type=int, default=[0, 1], help="description seeds (gallery)")
    parser.add_argument("--compare", action="store_true", help="the older factory / analytic / tuned comparison instead of the oracle gallery")
    parser.add_argument("--verbose", action="store_true", help="print the tuner's log")
    parser.add_argument("--no-oracle", action="store_true", help="--compare only: skip the oracle's brute-force search per joint (tuning.ideal)")
    arguments = parser.parse_args(argv)
    arguments.out.mkdir(parents=True, exist_ok=True)
    log = (lambda line: print(line, flush=True)) if arguments.verbose else (lambda _: None)
    if not arguments.compare:
        unknown = set(arguments.only or ()) - set(MORPHOLOGIES)
        if unknown:
            parser.error(f"unknown morphologies {sorted(unknown)}; choose from {', '.join(MORPHOLOGIES)}")
        gallery(arguments.out, arguments.only or list(MORPHOLOGIES), arguments.seeds, log=log)
        return 0
    arguments.only = arguments.only or list(ROBOTS)
    index = json.loads((arguments.out / "index.json").read_text()) if (arguments.out / "index.json").is_file() else {}
    for name in arguments.only:
        started = time.time()
        run = single_axis if name in ("lever", "conveyor") else multi_joint
        summary, traces = run(name, log=log, oracle=not arguments.no_oracle)
        folder = arguments.out / name
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "summary.json").write_text(json.dumps(config._clean(summary), indent=1, default=str) + "\n")
        config.save_traces(folder / "traces.npz", traces)
        index[name] = {"title": summary["title"], "seconds": time.time() - started}
        (arguments.out / "index.json").write_text(json.dumps(index, indent=1) + "\n")
        line = []
        for joint, item in summary["joints"].items():
            line.append(f"{joint}: {item['factory']['score']['stop_p90_mrad']:.3g} / {item['analytic']['score']['stop_p90_mrad']:.3g} / "
                        f"{item['tuned']['score']['stop_p90_mrad']:.3g}")
        print(f"{name} ({time.time() - started:.0f} s) stop p90 factory / analytic / tuned [{summary['unit']}]: " + "; ".join(line), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
