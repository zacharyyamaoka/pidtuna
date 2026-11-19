"""The oracle: for a simulated plant whose truth is known, the two gains a tune is measured against.

- closed-form ideal: ``analytic_controller`` on the TRUE model and loop under the same objective - the gains a perfect description
  would give (exact for the 1-DOF cases: a mass on a spring, a lever, where gravity at the working point is the spring);
- search ideal: the best admissible PD a brute-force grid finds on the true plant under the same feed-forward, gates and tapes - a
  ceiling no tuner can know. Regret = tuned cost / search-ideal cost - 1.

A plant knows its truth when it is a ``ServoSim`` (``plant.truth``) or one joint of an ``ArmSim`` (``sim.true_joint_model``). The
tuner never calls anything here before it has picked: ``tune`` and ``tune_arm`` fill ``Tuning.ideal`` afterwards, and the oracle lane
calls ``search_ideal`` / ``closed_form_ideal`` directly.

WHY a grid in (wn, zeta) on the TRUE J and b: on the truth that map is exact, so the grid spends its runs where gains differ in
behaviour; coarse over a band around the closed-form bandwidth (clipped to the servo's guard), then fine around the coarse best. The
tuned, as-found and closed-form gains are candidates too, so the search's best is never worse than what the tuner delivered.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Any

import numpy as np

from . import gains as gainlib
from . import tapes as tape_math
from .analytic import LoopModel, analytic_controller, loop_of_truth
from .log import TuningLog
from .score import hold_noise_mrad
from .tune import RINGING_FLOOR_MRAD, cheapest, cost, evaluate, rejections
from .types import AS_DESCRIBED, Controller, Feedforward, Gains, IdealResult, Objective, Plant, PlantModel, Score, Servo, Tape, Tuning, held_feedforward

COARSE_STEP = 1.4  # wn ratio between coarse levels
COARSE_BAND = (1.0 / 6.0, 3.0)  # the coarse band around the closed-form wn (clipped to the guard)
COARSE_ZETAS = (0.5, 0.7, 0.9, 1.1)
FINE_WN = (0.92, 1.0, 1.08)
FINE_ZETA = (-0.07, 0.0, 0.07)


def _quiet(_: str) -> None:
    pass


def true_model(plant: Plant) -> PlantModel | None:
    """The plant's hidden truth as a joint model, or None when it does not expose one. On a ServoSim the spring-like term is the
    truth's own spring plus its gravity linearised at the servo's origin (a lever's restoring stiffness); an arm joint's is left at 0."""

    truth = getattr(plant, "truth", None)
    if truth is not None and hasattr(truth, "inertia_kg_m2") and hasattr(truth, "torque_bandwidth_hz"):
        servo = plant.servo
        model = PlantModel(inertia_kg_m2=truth.inertia_kg_m2, viscous_nm_s_rad=truth.viscous_nm_s_rad, coulomb_nm=truth.coulomb_nm,
                           gravity_sin_nm=truth.gravity_sin_nm, gravity_cos_nm=truth.gravity_cos_nm, linear=truth.linear, source="TRUE model (oracle)")  # fmt: skip
        spring = getattr(truth, "spring_nm_rad", 0.0)
        return replace(model, stiffness_nm_rad=model.gravity_stiffness_at(servo.envelope.origin_rad or 0.0) + spring)
    sim, name = getattr(plant, "sim", None), getattr(plant, "name", None)
    if sim is not None and name is not None and callable(getattr(sim, "true_joint_model", None)):
        return sim.true_joint_model(name)
    return None


def _two_mass_hz(truth: Any) -> float:
    """A ServoSim truth's gearbox resonance (0 for a rigid joint): sqrt(k (1/J_motor + 1/J_link)) / 2 pi."""

    stiffness, fraction = getattr(truth, "gear_stiffness_nm_rad", None), getattr(truth, "link_inertia_fraction", 0.0)
    if not stiffness or not 0.0 < fraction < 1.0:
        return 0.0
    motor, link = truth.inertia_kg_m2 * (1.0 - fraction), truth.inertia_kg_m2 * fraction
    return math.sqrt(stiffness * (1.0 / motor + 1.0 / link)) / (2 * math.pi)


def true_loop(plant: Plant, servo: Servo) -> LoopModel | None:
    """The plant's configured loop with its TRUE sensor noise and structural mode (the oracle may read the truth; a description may not)."""

    cap = min(servo.envelope.max_torque_nm, servo.torque_limit_nm)
    model = true_model(plant)
    if model is None:
        return None
    origin = servo.envelope.origin_rad or 0.0
    gravity_load = model.gravity_cos_nm if model.linear else model.gravity_sin_nm * math.sin(origin) + model.gravity_cos_nm * math.cos(origin)
    truth = getattr(plant, "truth", None)
    if truth is not None and getattr(truth, "spring_nm_rad", 0.0) and getattr(truth, "spring_rest_rad", None) is not None:
        gravity_load += truth.spring_nm_rad * (origin - truth.spring_rest_rad)  # a spring off its rest loads the joint at the origin too
    if truth is not None and hasattr(truth, "torque_bandwidth_hz"):
        loop = loop_of_truth(truth, cap, travel=servo.envelope.travel_rad, structural_hz=_two_mass_hz(truth))
        return replace(loop, gravity_load_nm=gravity_load)
    sim, name = plant.sim, plant.name
    configured, joint = sim.loop(name), sim.truths[name]
    quantum = ((1.0 if servo.linear else 2 * math.pi) / joint.encoder_counts_per_rev) if joint.encoder_counts_per_rev else 0.0
    # ArmSim filters the TRUE velocity and adds white noise after the filter: its velocity noise is the truth's alone
    return LoopModel(delay_s=configured["delay_s"], torque_bandwidth_hz=configured["torque_bandwidth_hz"], velocity_filter_hz=configured["velocity_filter_hz"],
                     loop_hz=configured["loop_hz"], velocity_noise_rad_s=joint.velocity_noise_rad_s, position_quantum_rad=quantum, torque_cap_nm=cap,
                     travel=servo.envelope.travel_rad, gravity_load_nm=gravity_load)  # fmt: skip


def closed_form_ideal(plant: Plant, servo: Servo, objective: Objective | None = None) -> tuple[Gains, dict[str, Any]] | None:
    """``analytic_controller`` on the TRUE model and loop (None when the plant hides its truth). Not clipped to the guard: it is what a
    perfect description gives, whether or not this session may reach it."""

    model, loop = true_model(plant), true_loop(plant, servo)
    if model is None or loop is None:
        return None
    gains, info = analytic_controller(model, loop, objective)
    return gainlib.board_spelling(gains, servo), info


def _grid(model: PlantModel, servo: Servo, wn_levels: Sequence[float], zetas: Sequence[float]) -> list[Gains]:
    out: list[Gains] = []
    for wn in wn_levels:
        for zeta in zetas:
            gains, _ = gainlib.guarded(model, servo, wn=wn, zeta=zeta)
            if gains not in out:
                out.append(gains)
    return out


def search_ideal(
    servo: Servo,
    plant: Plant,
    objective: Objective | None = None,
    *,
    feedforward: Feedforward | None = AS_DESCRIBED,
    tapes: Sequence[Tape] | None = None,
    tuned: Gains | None = None,
    reference: Score | None = None,
    tuned_score: Score | None = None,
    ringing_mrad: float | None = None,
    chatter_nm: float | None = None,
    model: PlantModel | None = None,
    closed_form: Gains | None = None,
    record: TuningLog | None = None,
    log: Callable[[str], None] = _quiet,
) -> IdealResult:
    """The best admissible PD a brute-force (wn, zeta) grid finds on ``plant`` under ``feedforward`` (held fixed, as in ``tune``).

    ``tapes``: what every candidate plays (default: the joint's held-out evaluation tapes, seed 1, eased by ``model``). ``reference``:
    the as-found gains' score on them, and ``tuned_score`` the tuned gains' (both measured here when not given). ``ringing_mrad`` /
    ``chatter_nm``: the gates' thresholds (default: as ``tune`` derives them from the as-found run). ``model``: the J and b that map
    the grid (default: the plant's truth). Admissible = every ``tune.rejections`` gate passes and the gains sit inside the servo's guard.
    """

    objective = objective or Objective()
    ff = held_feedforward(feedforward, servo)
    model = model or true_model(plant)
    if model is None:
        raise ValueError("search_ideal needs a plant that knows its truth (a ServoSim or an ArmSim joint) or a model to map its grid")
    tape_set = list(tapes) if tapes is not None else [tape_math.within_torque(tape, servo, model) for tape in tape_math.evaluation(servo, seed=1)]
    repeats = objective.repeats
    as_found = Controller(servo.gains, ff, label="as found")
    if reference is None:
        (reference, reference_traces), = evaluate(plant, [as_found], tape_set, repeats)
    else:
        reference_traces = []
    cap = min(servo.envelope.max_torque_nm, servo.torque_limit_nm)
    if chatter_nm is None:
        chatter_nm = max(objective.max_chatter_fraction * cap, 1.5 * reference.chatter_nm)
    if ringing_mrad is None:
        ringing_mrad = objective.ringing_mrad if objective.ringing_mrad is not None else min(
            max(3.0 * hold_noise_mrad(reference_traces), 1.5 * reference.ringing_mrad, RINGING_FLOOR_MRAD), objective.ringing_cap_mrad)

    floor, ceiling = gainlib.wn_floor(model, servo), gainlib.wn_ceiling(model, servo)
    center = gainlib.bandwidth_of(closed_form, model)[0] if closed_form is not None else gainlib.bandwidth_of(servo.gains, model)[0]
    center = min(max(center, floor), ceiling)
    low, high = max(floor, center * COARSE_BAND[0]), min(ceiling, center * COARSE_BAND[1])
    count = max(1, int(math.floor(math.log(high / low) / math.log(COARSE_STEP))) + 1) if high > low else 1
    levels = list(np.geomspace(low, high, count)) if count > 1 else [center]

    rows: list[dict[str, Any]] = []
    seen: set[Gains] = set()

    def play(gains_list: Sequence[Gains], label: str) -> None:
        fresh = []
        for gains in gains_list:
            if gains not in seen and gainlib.within(gains, servo):
                seen.add(gains)
                fresh.append(gains)
        controllers = [Controller(gains, ff, label=f"{label} kp {gains.kp:.4g} kd {gains.kd:.4g}") for gains in fresh]
        for controller, (result, _) in zip(controllers, evaluate(plant, controllers, tape_set, repeats)):
            reasons = rejections(result, reference, objective, ringing_mrad=ringing_mrad, chatter_nm=chatter_nm)
            wn, zeta = gainlib.bandwidth_of(controller.gains, model)
            row = {"gains": controller.gains, "score": result, "cost": cost(result, reference, objective), "rejected": reasons, "wn": wn, "zeta": zeta}
            rows.append(row)
            if record is not None:
                record.record("ideal", servo.name, "candidate", controller.label, gains=controller.gains, tapes=tape_set, score=result,
                              gates={"rejected": reasons}, data={"wn": wn, "zeta": zeta, "cost": row["cost"], "grid": label})  # fmt: skip

    # the as-found, tuned and closed-form gains are candidates too (the as-found already played: its row is the reference, admissible
    # only if it finished with stop evidence - a finger sagging past its travel is not an ideal)
    seen.add(servo.gains)
    rows.append({"gains": servo.gains, "score": reference, "cost": cost(reference, reference, objective),
                 "rejected": rejections(reference, reference, objective, ringing_mrad=ringing_mrad, chatter_nm=chatter_nm),
                 "wn": gainlib.bandwidth_of(servo.gains, model)[0], "zeta": gainlib.bandwidth_of(servo.gains, model)[1]})  # fmt: skip
    if tuned is not None and tuned_score is not None and tuned not in seen:
        seen.add(tuned)
        reasons = rejections(tuned_score, reference, objective, ringing_mrad=ringing_mrad, chatter_nm=chatter_nm)
        rows.append({"gains": tuned, "score": tuned_score, "cost": cost(tuned_score, reference, objective), "rejected": reasons,
                     "wn": gainlib.bandwidth_of(tuned, model)[0], "zeta": gainlib.bandwidth_of(tuned, model)[1]})  # fmt: skip
    play([gains for gains in (tuned, closed_form) if gains is not None], "named")
    play(_grid(model, servo, levels, COARSE_ZETAS), "coarse")
    best = cheapest(rows) or rows[0]
    play(_grid(model, servo, [min(max(best["wn"] * step, floor), ceiling) for step in FINE_WN],
               [max(0.05, best["zeta"] + step) for step in FINE_ZETA] if math.isfinite(best["zeta"]) else COARSE_ZETAS), "fine")  # fmt: skip
    admissible = [row for row in rows if not row["rejected"] and math.isfinite(row["cost"])]
    best = cheapest(rows) or rows[0]

    tuned_row = next((row for row in rows if tuned is not None and row["gains"] == tuned), None)
    tuned_cost = tuned_row["cost"] if tuned_row is not None else math.nan
    closed_row = next((row for row in rows if closed_form is not None and row["gains"] == closed_form), None)
    regret = tuned_cost / best["cost"] - 1.0 if best["cost"] > 0 and math.isfinite(tuned_cost) else math.nan
    log(f"  oracle: search ideal kp {best['gains'].kp:.4g} kd {best['gains'].kd:.4g} (cost {best['cost']:.3g}, {len(rows)} candidates); "
        f"tuned cost {tuned_cost:.3g}, regret {regret:.3g}")
    return IdealResult(closed_form=closed_form, search=best["gains"], search_cost=best["cost"], tuned_cost=tuned_cost, regret=regret,
                       closed_form_cost=closed_row["cost"] if closed_row is not None else None, search_score=best["score"], candidates=len(rows),
                       info={"ringing_mrad": ringing_mrad, "chatter_nm": chatter_nm, "wn_band": [low, high], "levels": len(levels), "admissible": len(admissible),
                             "tuned_rejected": tuned_row["rejected"] if tuned_row is not None else None,
                             "closed_form_rejected": closed_row["rejected"] if closed_row is not None else None})  # fmt: skip


def fill_ideal(
    tuning: Tuning,
    servo: Servo,
    plant: Plant,
    objective: Objective,
    *,
    feedforward: Feedforward,
    tapes: Sequence[Tape],
    ringing_mrad: float,
    chatter_nm: float,
    reference: Score | None = None,
    tuned_score: Score | None = None,
    log: Callable[[str], None] = _quiet,
) -> None:
    """Fill ``tuning.ideal[servo.name]`` when ``plant`` knows its truth; leave it as it is otherwise. ``reference`` / ``tuned_score``:
    the as-found and tuned gains' scores on ``tapes`` when already measured (else measured here). Every candidate is recorded to
    ``tuning.log`` (stage "ideal")."""

    if true_model(plant) is None:
        return
    name, record = servo.name, tuning.log
    closed = closed_form_ideal(plant, servo, objective)
    closed_gains = closed[0] if closed is not None else None
    if closed is not None:
        gains, info = closed
        record.record("ideal", name, "closed-form", f"closed form on the true model: {info['label']}", gains=gains,
                      data={key: value for key, value in info.items() if key != "label"} | {"inside_guard": gainlib.within(gains, servo)})  # fmt: skip
    result = search_ideal(servo, plant, objective, feedforward=feedforward, tapes=tapes, tuned=tuning.gains[name], reference=reference, tuned_score=tuned_score,
                          ringing_mrad=ringing_mrad, chatter_nm=chatter_nm, closed_form=closed_gains, record=record, log=log)  # fmt: skip
    record.record("ideal", name, "result", f"search ideal kp {result.search.kp:.4g} kd {result.search.kd:.4g}; regret {result.regret:.3g}", gains=result.search,
                  score=result.search_score, data={"search_cost": result.search_cost, "tuned_cost": result.tuned_cost, "regret": result.regret,
                                                   "closed_form_cost": result.closed_form_cost, "candidates": result.candidates,
                                                   "closed_form": None if closed_gains is None else {"kp": closed_gains.kp, "kd": closed_gains.kd}})  # fmt: skip
    tuning.ideal = {**(tuning.ideal or {}), name: result}
