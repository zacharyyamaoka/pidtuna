"""Every kind of robot, three sets of gains each: factory, the analytic starting point, and the tuned result (virtual).

    python examples/robots.py --out /tmp/pidtuna-robots [--only lever conveyor ...] [--no-oracle]      # needs pidtuna[arm]

It covers the actuator level and whole robots: a lever, a conveyor belt, a 6-axis arm, a cartesian gantry, a five-bar arm and
robot hands of 2-9 motors - before and after for each, the analytic answer as the initial point, then tuning. All virtual.

For each robot:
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
from pidtuna.analytic import LoopModel, analytic_controller, candidate, limits, loop_of_truth
from pidtuna.arm import coordinated_tapes, eased, tune_arm
from pidtuna.plants.servo_sim import ServoSim
from pidtuna.score import score
from pidtuna.tune import evaluate, tune
from pidtuna.types import Controller, Feedforward, Objective, PlantModel, Tape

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


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--only", nargs="*", default=list(ROBOTS))
    parser.add_argument("--verbose", action="store_true", help="print the tuner's log")
    parser.add_argument("--no-oracle", action="store_true", help="skip the oracle's brute-force search per joint (tuning.ideal)")
    arguments = parser.parse_args(argv)
    arguments.out.mkdir(parents=True, exist_ok=True)
    index = json.loads((arguments.out / "index.json").read_text()) if (arguments.out / "index.json").is_file() else {}
    for name in arguments.only:
        started = time.time()
        run = single_axis if name in ("lever", "conveyor") else multi_joint
        summary, traces = run(name, log=(lambda line: print(line, flush=True)) if arguments.verbose else (lambda _: None), oracle=not arguments.no_oracle)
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
