"""The oracle: for a simulated plant whose truth is known, the two gains a tune is measured against.

- closed-form ideal: ``analytic_controller`` on the TRUE model and loop under the same objective - the gains a perfect description
  would give (exact for the 1-DOF cases: a mass on a spring, a lever, where gravity at the working point is the spring);
- search ideal: the best admissible PD a brute-force grid finds on the true plant under the same feed-forward, gates and tapes - a
  ceiling no tuner can know. Regret = tuned cost / search-ideal cost - 1.

A plant knows its truth when it is a ``ServoSim`` (``plant.truth``) or one joint of an ``ArmSim`` (``sim.true_joint_model``). The
tuner never calls anything here before it has picked: ``tune`` and ``tune_arm`` fill ``Tuning.ideal`` afterwards, and the oracle lane
calls ``search_ideal`` / ``closed_form_ideal`` directly.

WHY a grid in (wn, zeta) on the TRUE J and b: on the truth that map is exact, so the grid spends its runs where gains differ in
behaviour; coarse over a band around the closed-form bandwidth (clipped to the analytic ceiling on the true loop), then fine around the coarse best. The
tuned, as-found and closed-form gains are candidates too, so the search's best is never worse than what the tuner delivered.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import Any

import numpy as np

from . import gains as gainlib
from . import tapes as tape_math
from .analytic import TAPE_REACH, LoopModel, analytic_controller, gain_margin, limits, linear_range_budget, loop_of_truth, max_bandwidth
from .log import TuningLog
from .score import hold_noise_mrad
from .tune import RINGING_FLOOR_MRAD, cheapest, cost, evaluate, rejections
from .types import AS_DESCRIBED, Controller, Feedforward, Gains, IdealResult, Objective, Plant, PlantModel, Score, Servo, Tape, Trace, Tuning, held_feedforward

COARSE_STEP = 1.4  # wn ratio between coarse levels
COARSE_BAND = (1.0 / 6.0, 3.0)  # the coarse band around the closed-form wn (clipped to the analytic ceiling on the true loop)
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
        return replace(loop, gravity_load_nm=gravity_load, origin_rad=origin, backlash_rad=getattr(truth, "backlash_rad", 0.0))
    sim, name = plant.sim, plant.name
    configured, joint = sim.loop(name), sim.truths[name]
    quantum = ((1.0 if servo.linear else 2 * math.pi) / joint.encoder_counts_per_rev) if joint.encoder_counts_per_rev else 0.0
    # ArmSim filters the TRUE velocity and adds white noise after the filter: its velocity noise is the truth's alone
    return LoopModel(delay_s=configured["delay_s"], torque_bandwidth_hz=configured["torque_bandwidth_hz"], velocity_filter_hz=configured["velocity_filter_hz"],
                     loop_hz=configured["loop_hz"], velocity_noise_rad_s=joint.velocity_noise_rad_s, position_quantum_rad=quantum, torque_cap_nm=cap,
                     travel=servo.envelope.travel_rad,
                     gravity_load_nm=_true_gravity_load(sim, name, TAPE_REACH * servo.envelope.travel_rad, gravity_load))  # fmt: skip


def _true_gravity_load(sim: Any, name: str, reach: float, fallback: float) -> float:
    """The true load over the reach: a closed chain's MEASURED on the true robot (``ArmSim.true_held_gravity``), an open chain's the
    constrained projection of the bias force (``ArmSim.true_gravity_over``) - the two agree on an open chain, not under soft closures."""

    if callable(getattr(sim, "true_held_gravity", None)) and getattr(sim._built(), "closed", False):
        return sim.true_held_gravity(name, reach)
    if callable(getattr(sim, "true_gravity_over", None)):
        return sim.true_gravity_over(name, reach)
    return fallback


def rules_on_truth(plant: Plant, servo: Servo, gains: Gains, objective: Objective | None = None) -> dict[str, dict[str, Any]]:
    """Every rule the oracle's search holds its candidates to, measured for ``gains`` on the plant's TRUE model and loop: per rule its
    ``value``, ``limit`` and ``ratio`` (value over limit, oriented so that > 1 breaks the rule) - the damping band (both edges), the gain
    margin (>= ``objective.gain_margin``, with the loop's delay, current loop and velocity filter), one encoder count (kp x count <= 1 % of
    the cap), the structural mode (wn <= a third of it) and the linear range (kp + kd wn <= the budget). The same rules as
    ``search_ideal``'s, so a tune can be graded on what the search was allowed. Empty when the plant hides its truth."""

    objective = objective or Objective()
    model, loop = true_model(plant), true_loop(plant, servo)
    if model is None or loop is None:
        return {}
    wn, zeta = gainlib.bandwidth_of(gains, model)
    band_low, band_high = objective.damping_band
    margin = gain_margin(model.inertia_kg_m2, model.viscous_nm_s_rad, gains, loop, model.stiffness_nm_rad)
    out: dict[str, dict[str, Any]] = {
        "damping floor": {"value": zeta, "limit": band_low, "ratio": band_low / zeta if zeta > 0 else math.inf},
        "damping ceiling": {"value": zeta, "limit": band_high, "ratio": zeta / band_high},
        "gain margin": {"value": margin, "limit": objective.gain_margin, "ratio": objective.gain_margin / margin if margin > 0 else math.inf},
    }
    if loop.position_quantum_rad > 0 and math.isfinite(loop.torque_cap_nm):
        push = gains.kp * loop.position_quantum_rad
        out["encoder count"] = {"value": push, "limit": loop.quantum_fraction * loop.torque_cap_nm, "ratio": push / (loop.quantum_fraction * loop.torque_cap_nm)}
    if loop.structural_hz:
        out["structural mode"] = {"value": wn, "limit": 2 * math.pi * loop.structural_hz / 3.0, "ratio": wn / (2 * math.pi * loop.structural_hz / 3.0)}
    budget = linear_range_budget(model, loop)
    if math.isfinite(budget):
        push = gains.kp + gains.kd * wn
        out["linear range"] = {"value": push, "limit": budget, "ratio": push / budget if budget > 0 else math.inf}
    return out


def closed_form_ideal(plant: Plant, servo: Servo, objective: Objective | None = None) -> tuple[Gains, dict[str, Any]] | None:
    """``analytic_controller`` on the TRUE model and loop (None when the plant hides its truth). Not clipped to a gain range: it is what a
    perfect description gives, whether or not this session may reach it."""

    model, loop = true_model(plant), true_loop(plant, servo)
    if model is None or loop is None:
        return None
    gains, info = analytic_controller(model, loop, objective)
    return gainlib.board_spelling(gains, servo), info


def rules_ceiling(model: PlantModel, loop: LoopModel | None, objective: Objective) -> float:
    """The highest wn any damping in the objective's band allows under every analytic bound on ``loop`` (inf without a loop): the
    closed form's own rule (``analytic.max_bandwidth``, kd held to the noise budget, damping never below the band's floor) at the band's
    floor, its ratio and its top."""

    if loop is None:
        return math.inf
    band_low, band_high = objective.damping_band
    floored = replace(loop, min_damping=max(loop.min_damping, band_low))
    return max(max_bandwidth(model, floored, zeta=zeta, margin=objective.gain_margin)[0] for zeta in (band_low, objective.damping_ratio, band_high))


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
    the grid (default: the plant's truth).

    Admissible (contract amendment 1: the best PD the caller's rules allow, on the truth) = inside the servo's gain range where it sets one, every
    ``tune.rejections`` gate passes, damping inside ``objective.damping_band``, and every analytic bound holds on the TRUE loop
    (``analytic.limits``: gain margin >= ``objective.gain_margin``, the band's damping floor, one encoder count, the structural mode, the
    linear range). A grid point outside the rules is not played (``info["outside_rules"]`` counts them); the tuned and closed-form
    gains always play, so their costs are known whichever side of the rules they fall. ``info["ranked"]``: every admissible
    candidate, cheapest first, as (gains, cost, wn, score) - what an arm's coordinated check steps down through.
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

    loop = true_loop(plant, servo)
    band_low, band_high = objective.damping_band
    # WHY the grid's top is the analytic ceiling on the TRUE loop, not a gain range (the owner's rule: no capability cap without a source):
    # above the highest bandwidth any damping in the band allows there, every candidate breaks a rule and is never played; a servo's own
    # gain range, where it sets one, still bounds the grid
    floor, ceiling = gainlib.wn_floor(model, servo), min(gainlib.wn_ceiling(model, servo), rules_ceiling(model, loop, objective))
    center = gainlib.bandwidth_of(closed_form, model)[0] if closed_form is not None else gainlib.bandwidth_of(servo.gains, model)[0]
    center = min(max(center, floor), ceiling)
    low, high = max(floor, center * COARSE_BAND[0]), min(ceiling, center * COARSE_BAND[1])
    count = max(1, int(math.floor(math.log(high / low) / math.log(COARSE_STEP))) + 1) if high > low else 1
    levels = list(np.geomspace(low, high, count)) if count > 1 else [center]

    rows: list[dict[str, Any]] = []
    seen: set[Gains] = set()
    outside_rules = 0

    def broken_rules(gains: Gains) -> list[str]:
        """The caller's rules ``gains`` break on the truth: damping outside the objective's band, any analytic bound on the true loop."""

        _, zeta = gainlib.bandwidth_of(gains, model)
        reasons = [] if band_low - 1e-6 <= zeta <= band_high + 1e-6 else [f"damping {zeta:.2f} outside the objective's band {band_low:g}-{band_high:g}"]
        if loop is not None:
            failed = [name for name, ok in limits(model, loop, gains, margin=objective.gain_margin, min_damping=band_low).items() if not ok]
            reasons += [f"breaks the {', '.join(failed)} bound on the true loop"] if failed else []
        return reasons

    def play(gains_list: Sequence[Gains], label: str, *, always: bool = False) -> None:
        nonlocal outside_rules
        fresh = []
        for gains in gains_list:
            if gains not in seen and gainlib.within(gains, servo):
                seen.add(gains)
                if not always and broken_rules(gains):
                    outside_rules += 1  # inadmissible whatever it scores: not worth a run
                    continue
                fresh.append(gains)
        controllers = [Controller(gains, ff, label=f"{label} kp {gains.kp:.4g} kd {gains.kd:.4g}") for gains in fresh]
        for controller, (result, _) in zip(controllers, evaluate(plant, controllers, tape_set, repeats)):
            reasons = rejections(result, reference, objective, ringing_mrad=ringing_mrad, chatter_nm=chatter_nm) + broken_rules(controller.gains)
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
                 "rejected": rejections(reference, reference, objective, ringing_mrad=ringing_mrad, chatter_nm=chatter_nm) + broken_rules(servo.gains),
                 "wn": gainlib.bandwidth_of(servo.gains, model)[0], "zeta": gainlib.bandwidth_of(servo.gains, model)[1]})  # fmt: skip
    if tuned is not None and tuned_score is not None and tuned not in seen:
        seen.add(tuned)
        reasons = rejections(tuned_score, reference, objective, ringing_mrad=ringing_mrad, chatter_nm=chatter_nm) + broken_rules(tuned)
        rows.append({"gains": tuned, "score": tuned_score, "cost": cost(tuned_score, reference, objective), "rejected": reasons,
                     "wn": gainlib.bandwidth_of(tuned, model)[0], "zeta": gainlib.bandwidth_of(tuned, model)[1]})  # fmt: skip
    play([gains for gains in (tuned, closed_form) if gains is not None], "named", always=True)
    play(_grid(model, servo, levels, COARSE_ZETAS), "coarse")
    best = cheapest(rows) or rows[0]
    play(_grid(model, servo, [min(max(best["wn"] * step, floor), ceiling) for step in FINE_WN],
               [max(0.05, best["zeta"] + step) for step in FINE_ZETA] if math.isfinite(best["zeta"]) else COARSE_ZETAS), "fine")  # fmt: skip
    admissible = [row for row in rows if not row["rejected"] and math.isfinite(row["cost"])]
    best = cheapest(rows)
    ungraded = None
    if best is None:
        # nothing the rules allow (a gain range whose kd cannot reach the objective's damping band, say): no ideal to grade against - say so in
        # words, with the commonest refusals, rather than let a NaN regret stand for it
        best = {**rows[0], "cost": math.nan}
        counts: dict[str, list] = {}  # a refusal's kind (its numbers blanked) -> [an example, how many]
        for row in rows:
            for reason in row["rejected"]:
                entry = counts.setdefault(re.sub(r"-?\d+(\.\d+)?(e-?\d+)?", "#", reason), [reason, 0])
                entry[1] += 1
        common = "; ".join(f"{example}{f' (x{count})' if count > 1 else ''}" for example, count in sorted(counts.values(), key=lambda item: -item[1])[:3])
        played = f"the {len(rows)} played were refused" if len(rows) != 1 else "the one played was refused"
        ungraded = (f"no admissible candidate among the {len(rows) + outside_rules} the search considered ({outside_rules} broke the objective's damping band"
                    f" or an analytic bound before playing; {played}{': ' + common if common else ''}) - no ideal to grade against")

    tuned_row = next((row for row in rows if tuned is not None and row["gains"] == tuned), None)
    tuned_cost = tuned_row["cost"] if tuned_row is not None else math.nan
    closed_row = next((row for row in rows if closed_form is not None and row["gains"] == closed_form), None)
    regret = tuned_cost / best["cost"] - 1.0 if math.isfinite(best["cost"]) and best["cost"] > 0 and math.isfinite(tuned_cost) else math.nan
    if ungraded is not None:
        log(f"  oracle: {ungraded}")
    else:
        log(f"  oracle: search ideal kp {best['gains'].kp:.4g} kd {best['gains'].kd:.4g} (cost {best['cost']:.3g}, {len(rows)} candidates); "
            f"tuned cost {tuned_cost:.3g}, regret {regret:.3g}")
    return IdealResult(closed_form=closed_form, search=best["gains"], search_cost=best["cost"], tuned_cost=tuned_cost, regret=regret,
                       closed_form_cost=closed_row["cost"] if closed_row is not None else None, search_score=best["score"], candidates=len(rows) + outside_rules,
                       info={"ringing_mrad": ringing_mrad, "chatter_nm": chatter_nm, "wn_band": [low, high], "levels": len(levels), "admissible": len(admissible),
                             "outside_rules": outside_rules,
                             "ranked": [(row["gains"], row["cost"], row["wn"], row["score"]) for row in sorted(admissible, key=lambda row: row["cost"])],
                             "tuned_rejected": tuned_row["rejected"] if tuned_row is not None else None,
                             "closed_form_rejected": closed_row["rejected"] if closed_row is not None else None}, ungraded=ungraded)  # fmt: skip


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
    label = f"ungraded: {result.ungraded}" if result.ungraded else f"search ideal kp {result.search.kp:.4g} kd {result.search.kd:.4g}; regret {result.regret:.3g}"
    record.record("ideal", name, "result", label, gains=result.search,
                  score=result.search_score, data={"search_cost": result.search_cost, "tuned_cost": result.tuned_cost, "regret": result.regret, "ungraded": result.ungraded,
                                                   "closed_form_cost": result.closed_form_cost, "candidates": result.candidates,
                                                   "closed_form": None if closed_gains is None else {"kp": closed_gains.kp, "kd": closed_gains.kd}})  # fmt: skip
    tuning.ideal = {**(tuning.ideal or {}), name: result}


ARM_IDEAL_ROUNDS = 10
ARM_IDEAL_STEP = 0.95  # a joint the coordinated check blames steps to its cheapest admissible candidate at least this much softer in wn


def step_down(ranked: Mapping[str, Sequence[tuple]], assess: Callable[[dict[str, Gains]], tuple[Sequence[str], Sequence[str], Any]], *,
              rounds: int = ARM_IDEAL_ROUNDS) -> tuple[dict[str, int], list[tuple[dict[str, int], list[str], Any]], bool]:  # fmt: skip
    """Each joint starts at its cheapest admissible candidate (``ranked``: (gains, cost, wn, ...) cheapest first); ``assess(choice)`` returns
    (joints to soften, joints that offend, evidence). Each blamed joint steps to its cheapest candidate at least ARM_IDEAL_STEP softer in
    wn, until nothing offends, nothing can step, or ``rounds`` run out. Returns (index per joint, history, resolved)."""

    index = {name: 0 for name in ranked}
    history: list[tuple[dict[str, int], list[str], Any]] = []
    for _ in range(rounds):
        soften, offenders, evidence = assess({name: ranked[name][index[name]][0] for name in ranked})
        history.append((dict(index), list(offenders), evidence))
        if not offenders:
            return index, history, True
        moved = False
        for name in soften:
            current = ranked[name][index[name]][2]
            softer = next((position for position, entry in enumerate(ranked[name]) if entry[2] <= current * ARM_IDEAL_STEP), None)
            if softer is not None:
                index[name], moved = softer, True
        if not moved:
            break
    return index, history, False


def coordinated_ideals(tuning: Tuning, arm_plant: Any, baseline: Mapping[str, Controller], tape_sets: Sequence[Mapping[str, Tape]], objective: Objective,
                       objectives: Mapping[str, Objective], feedforwards: Mapping[str, Feedforward], before_traces: Mapping[str, list[Trace]],
                       log: Callable[[str], None] = _quiet) -> None:  # fmt: skip
    """Contract amendment 1: an arm joint's ideal also passes the coordinated check ``tune_arm`` applies (``arm.CoordinatedCheck``, every
    joint moving together on the same tape sets against the same as-found arm, with the oracle's own ringing and chatter limits and no
    deploy ceiling), so a back-off the arm forces is not counted as regret. Every joint's per-joint ideal plays at once; each joint the
    check blames steps down its own admissible list (``step_down``) until the combination passes. Each ideal then becomes the chosen
    candidate, ``info["arm_check"]`` says how it went. If no combination passes, the least-offending one tried is kept and says so."""

    from .arm import CoordinatedCheck, _scores

    ideals = tuning.ideal or {}
    names = list(ideals)
    thresholds = {name: {"ringing_threshold_mrad": ideal.info["ringing_mrad"], "chatter_limit_nm": ideal.info["chatter_nm"], "wn_max": None}
                  for name, ideal in ideals.items()}  # fmt: skip
    check = CoordinatedCheck(arm_plant, baseline, tape_sets, objective, objectives, thresholds, {}, names, before_traces=before_traces)
    ranked = {name: list(ideal.info.get("ranked") or [(ideal.search, ideal.search_cost, gainlib.bandwidth_of(ideal.search, true_model(arm_plant.joint(name)))[0],
                                                         ideal.search_score)]) for name, ideal in ideals.items()}  # fmt: skip

    def assess(choice: dict[str, Gains]):
        combination = {name: Controller(gains, feedforwards[name], label="ideal") for name, gains in choice.items()}
        runs = check.run_all(combination)
        scores = _scores(runs)
        offenders = [name for name in names if check.offends(name, scores, combination, runs)]
        return check.blamed(offenders, combination), offenders, None

    index, history, resolved = step_down(ranked, assess)
    if not resolved:
        index = min(history, key=lambda item: (len(item[1]), sum(ranked[name][item[0][name]][1] for name in names)))[0]
    offenders_at_end = next(item[1] for item in history if item[0] == index)
    log(f"  oracle: the coordinated check {'passed' if resolved else 'never passed'} after {len(history)} round(s)"
        + ("" if resolved else f"; kept the least-offending combination (offending: {', '.join(offenders_at_end)})"))
    for name, ideal in ideals.items():
        gains, search_cost, wn, search_score = ranked[name][index[name]][:4]
        regret = ideal.tuned_cost / search_cost - 1.0 if search_cost > 0 and math.isfinite(ideal.tuned_cost) else math.nan
        info = dict(ideal.info) | {"arm_check": {"resolved": resolved, "rounds": len(history), "stepped": index[name], "offending": name in offenders_at_end,
                                                 "per_joint_search": {"kp": ideal.search.kp, "kd": ideal.search.kd, "cost": ideal.search_cost}}}  # fmt: skip
        ideals[name] = replace(ideal, search=gains, search_cost=search_cost, search_score=search_score, regret=regret, info=info)
        words = f"ungraded: {ideal.ungraded}" if ideal.ungraded else f"ideal after the coordinated check: kp {gains.kp:.4g} kd {gains.kd:.4g}; regret {regret:.3g}"
        tuning.log.record("ideal", name, "arm check", words, gains=gains,
                          data={"search_cost": search_cost, "regret": regret, "ungraded": ideal.ungraded, "stepped": index[name], "resolved": resolved})  # fmt: skip
    tuning.ideal = ideals
