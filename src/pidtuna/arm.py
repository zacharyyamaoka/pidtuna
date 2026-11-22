"""``tune_arm(arm_plant)``: every joint's kp and kd tuned as a box, tip to base, then the whole arm proven moving together.

The split: the tuner owns only each box's feedback gains (the servo-level ``tune``); every feed-forward is an input held fixed. One level
up, the robot model supplies gravity, link inertia and coupling as a feed-forward torque (the ``ArmPlant`` adds it to every command:
``ArmSim(model_feedforward=...)`` switches it on or off); per joint, the caller may add a box's own ``Feedforward`` (Coulomb and viscous
friction where the model feeds the rest; all four terms on a closed chain, where it cannot). So a joint here tunes in the configuration
it will deploy in.

WHY tip to base (the usual Ziegler-Nichols practice on an open-chain arm): a distal joint barely loads a proximal one, so tuning the wrist
first means the shoulder is tuned while carrying wrists that already behave.

After every joint has its pick, all joints play their own held-out tapes at once (coupling, the one thing one-joint-at-a-time
tuning cannot see). A joint whose coordinated run rings or tracks worse than its as-found controller backs off its bandwidth
(0.8x per round, at most BACK_OFF_ROUNDS rounds) - the arm-level stability guard.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace

import numpy as np

from . import gains as gainlib
from . import tapes
from .log import Observer, TuningLog
from .score import DWELL_MIN_S, score
from .tune import cost, describe, stop_ceiling_mrad, tune
from .types import AS_DESCRIBED, Arm, ArmPlant, Controller, Feedforward, Gains, Objective, PlantModel, Score, Tape, Trace, Tuning, held_feedforward

BACK_OFF = 0.8
BACK_OFF_ROUNDS = 5
REFINE_STEPS = 3  # bisections per backed-off joint once the arm passes


def refine_bandwidth(passing: float, failing: float, passes: Callable[[float], bool], steps: int = REFINE_STEPS) -> float:
    """The highest bandwidth found to pass between ``passing`` (known to) and ``failing`` (known not to), bisecting in log wn ``steps``
    times on ``passes(wn)``.

    WHY (round 3, hand_6 f1_j0): fixed 0.8x back-offs took the joint from wn 802 to 263 rad/s (kp 16.8) while the oracle's ideal passed
    the same coordinated check at kp 35 - each step can land a whole 0.8x below the limit."""

    for _ in range(steps):
        middle = math.sqrt(passing * failing)
        passing, failing = (middle, failing) if passes(middle) else (passing, middle)
    return passing
CHECK_TAPE_SETS = 4


def coordinated_tapes(arm_plant: ArmPlant, *, seed: int) -> dict[str, Tape]:
    """One evaluation tape per joint (each from its own seed), all played at once: pick-and-place-like arm motion."""

    out = {}
    for index, servo in enumerate(arm_plant.arm.joints):
        out[servo.name] = tapes.evaluation(servo, seed=seed + 7 * index, classes=("pickplace",))[0]
    return out


def eased(arm_plant: ArmPlant, tapes_by_joint: Mapping[str, Tape], models: Mapping[str, PlantModel]) -> dict[str, Tape]:
    """Each joint's tape eased to what its identified model can follow on 80 % of its cap - the rule the per-joint tune plays by.

    WHY (the five-bar): uneased, the coordinated pick-and-place asked C1 for more torque than it has, so every controller
    that tracked it rode the cap - five back-offs in, C1 still saturated and the whole arm fell back to as found.
    """

    return {name: tapes.within_torque(tape, arm_plant.arm.joint(name), models[name]) for name, tape in tapes_by_joint.items()}


def _still_spans(trace: Trace) -> list[tuple[float, float]]:
    """(first, last) timestamps of each run of rows where the trace's target holds one position."""

    spans, start = [], None
    for row in range(len(trace.t)):
        stationary = abs(trace.qd_target[row]) < 1e-9
        if start is not None and not (stationary and abs(trace.q_target[row] - trace.q_target[start]) < 1e-9):
            spans.append((float(trace.t[start]), float(trace.t[row - 1])))
            start = None
        if start is None and stationary:
            start = row
    if start is not None:
        spans.append((float(trace.t[start]), float(trace.t[-1])))
    return spans


def _common(spans: list[tuple[float, float]], others: list[tuple[float, float]]) -> list[tuple[float, float]]:
    out, i, j = [], 0, 0
    while i < len(spans) and j < len(others):
        low, high = max(spans[i][0], others[j][0]), min(spans[i][1], others[j][1])
        if high > low:
            out.append((low, high))
        if spans[i][1] < others[j][1]:
            i += 1
        else:
            j += 1
    return out


def still_ringing(runs: Mapping[str, Sequence[Trace]]) -> dict[str, float | None]:
    """Per joint, the worst hold ringing (linearly detrended error RMS over the settled second half, mrad) over stretches where EVERY
    joint's target is stationary for >= DWELL_MIN_S, across all tape sets; None where no such stretch exists.

    WHY: with every target still, no partner is commanded to move, so whatever still rings is the arm's own
    closed loop - two inertia-coupled joints each quiet alone rang 3.1 mrad together exactly there.
    WHY stretches in TIME, each joint on its own samples: matched by row index and skipped whenever the joints' logs differ in
    length, a plant logging each joint only through its own tape reads None everywhere and a 3.2 mrad arm goes through; read on one
    joint's clock instead, a 1 kHz joint's 50 Hz ringing sampled at another's 100 Hz reads zero. Each trace is
    windowed (prelude dropped), its still spans are intersected with every other joint's, and each joint is measured on its own rows.
    """

    names = list(runs)
    out: dict[str, float | None] = {name: None for name in names}
    for index in range(len(runs[names[0]])):
        traces = [runs[name][index].window() for name in names]
        common = _still_spans(traces[0])
        for trace in traces[1:]:
            common = _common(common, _still_spans(trace))
        for low, high in common:
            if high - low < DWELL_MIN_S:
                continue
            middle = low + 0.5 * (high - low)
            for name, trace in zip(names, traces):
                rows = (trace.t >= middle) & (trace.t <= high)
                if int(np.sum(rows)) < 4:
                    continue
                seconds, error = trace.t[rows] - middle, trace.q[rows] - trace.q_target[rows]
                finite = bool(np.all(np.isfinite(error)))
                ringing = float(1e3 * np.std(error - np.polyval(np.polyfit(seconds, error, 1), seconds))) if finite else math.inf  # NaN rows prove nothing
                out[name] = ringing if out[name] is None else max(out[name], ringing)
    return out


def saturates_beyond(runs: Sequence[Trace], before_runs: Sequence[Trace], gate: float) -> bool:
    """True when any tape set saturates past the gate AND past 1.1x the as-found run of that same set.

    WHY set by set against the SAME set: pooled rows hid two sets at 2.2-2.4 %, and a worst case taken across
    sets let the as-found arm's 10 % on one tape excuse a new 9 % on another that had been 0.
    """

    return any(score(run).saturation > max(gate, 1.1 * score(base).saturation) for run, base in zip(runs, before_runs, strict=True))


def _scores(traces: Mapping[str, Sequence[Trace]]) -> dict[str, Score]:
    return {name: score(runs) for name, runs in traces.items()}


def own_trip(runs: Sequence[Trace]) -> bool:
    """A run this joint's own guard stopped (its partners' traces say "stopped (<joint> <guard>)")."""

    return any(not trace.complete and not trace.reason.startswith("stopped (") for trace in runs)


def best_finishing(tried: Sequence[tuple[Mapping[str, Controller], Mapping[str, Score], Mapping[str, Sequence[Trace]]]], names: Sequence[str]):
    """Among the combinations tried, the one whose runs no joint's guard stopped, with the least summed stop p90 + tracking RMS; None if
    every one tripped. A NaN sum (a joint with no stops) never wins."""

    def error_sum(item) -> float:
        total = sum(item[1][name].stop_p90_mrad + item[1][name].tracking_rms_mrad for name in names)
        return total if math.isfinite(total) else math.inf

    finishing = [item for item in tried if not any(own_trip(item[2][name]) for name in names)]
    return min(finishing, key=error_sum) if finishing else None


class CoordinatedCheck:
    """The arm-level gate ``tune_arm`` applies, and the oracle's arm ideals must pass too: every joint plays its own held-out tape at once
    (CHECK_TAPE_SETS sets), and a joint offends when, with the whole arm moving, it rings, trips, saturates or chatters past its limits, or
    stops / tracks worse than the single-axis gate allows against the as-found arm.

    ``limits``: per joint, ``ringing_threshold_mrad``, ``chatter_limit_nm`` (default inf) and ``wn_max`` (None: no deploy ceiling) - the
    tuner's sweep verdicts, or the oracle's own thresholds. ``models``: the J and b a deploy ceiling is read through. ``before_traces``:
    the as-found arm's runs when already played (else played here).
    """

    def __init__(self, arm_plant: ArmPlant, baseline: Mapping[str, Controller], tape_sets: Sequence[Mapping[str, Tape]], objective: Objective,
                 objectives: Mapping[str, Objective], limits: Mapping[str, Mapping[str, float | None]], models: Mapping[str, PlantModel], names: Sequence[str],
                 before_traces: Mapping[str, list[Trace]] | None = None):  # fmt: skip
        self.arm_plant, self.baseline, self.tape_sets = arm_plant, dict(baseline), list(tape_sets)
        self.objective, self.objectives, self.limits, self.models, self.names = objective, dict(objectives), limits, models, list(names)
        self.before_traces = dict(before_traces) if before_traces is not None else self.run_all(self.baseline)
        self.before = _scores(self.before_traces)
        self.before_still = still_ringing(self.before_traces)
        self._company: dict[tuple[str, frozenset], float] = {}
        self._solo: dict[tuple[str, frozenset], float] = {}

    def objective_of(self, name: str) -> Objective:
        return self.objectives.get(name, self.objective)

    def run_all(self, combination: Mapping[str, Controller]) -> dict[str, list[Trace]]:
        out: dict[str, list[Trace]] = {}
        for tape_set in self.tape_sets:
            for name, trace in self.arm_plant.run_arm(tape_set, combination).items():
                out.setdefault(name, []).append(trace)
        return out

    def joint_cost(self, name: str, scores: Mapping[str, Score]) -> float:
        return cost(scores[name], self.before[name], self.objective_of(name))

    def company_ringing(self, name: str, combination: Mapping[str, Controller]) -> float:
        """The joint's coordinated hold ringing with ITS as-found controller and everyone else's as in ``combination``."""

        key = (name, frozenset(combination.items()))
        if key not in self._company:
            self._company[key] = _scores(self.run_all({**combination, name: self.baseline[name]}))[name].ringing_mrad
        return self._company[key]

    def solo_ringing(self, name: str, combination: Mapping[str, Controller]) -> float:
        """The joint's hold ringing on its own tapes with every partner HOLDING STILL (same controllers): whatever rings here is its own."""

        key = (name, frozenset(combination.items()))
        if key not in self._solo:
            runs = []
            for tape_set in self.tape_sets:
                hold = tapes.duration_s(tape_set[name])
                alone = {other: (tape if other == name else Tape("hold still", "hold", duration_s=hold)) for other, tape in tape_set.items()}
                runs.append(self.arm_plant.run_arm(alone, combination)[name])
            self._solo[key] = score(runs).ringing_mrad
        return self._solo[key]

    def saturation_regresses(self, name: str, runs: Mapping[str, Sequence[Trace]]) -> bool:
        return saturates_beyond(runs[name], self.before_traces[name], self.objective_of(name).max_saturation)

    def above_ceiling(self, name: str, controller: Controller) -> bool:
        """WHY: a back-off softens a joint 0.8x but must still re-apply the deploy ceiling its sweep measured - else an as-found
        kp 100 joint (wn 45) backed off to wn 36 over a ceiling of 20 would be delivered."""

        wn_max = self.limits[name].get("wn_max")
        return wn_max is not None and gainlib.bandwidth_of(controller.gains, self.models[name])[0] > wn_max * (1.0 + 1e-6)

    def worse_than_single_axis_allows(self, name: str, scores: Mapping[str, Score]) -> bool:
        """The single-axis gate's stop and tracking rules, against the as-found arm, and stop evidence at all. WHY: scored on
        combined cost alone, a changed joint was delivered with a stop of 1.5 mrad over a 1.0 mrad allocation because tracking
        improved 4x; and a run with no stops scores NaN, which passes every comparison."""

        joint_objective, mine, before = self.objective_of(name), scores[name], self.before[name]
        if not (mine.stops and math.isfinite(mine.stop_p90_mrad) and math.isfinite(mine.tracking_rms_mrad)):
            return True
        return (mine.stop_p90_mrad > stop_ceiling_mrad(before, joint_objective) * (1 + 1e-9)
                or mine.tracking_rms_mrad > joint_objective.tracking_slack * before.tracking_rms_mrad)

    def changed(self, combination: Mapping[str, Controller]) -> set[str]:
        return {name for name in self.names if combination[name] != self.baseline[name]}

    def blamed(self, offenders: Sequence[str], combination: Mapping[str, Controller]) -> list[str]:
        """The joints to soften: each changed offender, and for an offender that kept its as-found controller every changed joint - its
        partners' new gains are what moved it. WHY: a partner's change can push an unchanged joint's stop past its allocation, and
        backing off the unchanged joint (or reverting it) cannot undo that."""

        moved = self.changed(combination)
        out = {name for name in offenders if name in moved}
        return sorted(out | moved if any(name not in moved for name in offenders) else out)

    def tripped(self, name: str, runs: Mapping[str, Sequence[Trace]]) -> bool:
        return own_trip(runs[name])

    def offends(self, name: str, scores: Mapping[str, Score], combination: Mapping[str, Controller], runs: Mapping[str, Sequence[Trace]]) -> bool:
        joint_objective, before = self.objective_of(name), self.before[name]
        if any(not trace.complete for trace in runs[name]) and not self.tripped(name, runs):
            # a partner stopped the run: this joint's truncated scores say nothing; the culprit is blamed (and, if it kept its as-found
            # controller, ``blamed`` softens the changed partners that moved it)
            return False
        cap, own = joint_objective.ringing_cap_mrad, combination[name] != self.baseline[name]
        # with every target still, the joint's explicit ringing limit if the objective sets one, else the cap - never relaxed by how the as-found
        # arm rings (else an explicit 0.05 mrad would be silently raised and 0.5 mrad delivered)
        still_limit = joint_objective.ringing_mrad if joint_objective.ringing_mrad is not None else cap
        if own and self.above_ceiling(name, combination[name]):
            return True
        if self.changed(combination) and self.worse_than_single_axis_allows(name, scores):
            # every joint, changed or not, once anything in the arm changed: a partner's new gains move a joint that kept its own
            return True
        still = still_ringing(runs)[name]
        if own and still is None:
            # WHY: a check that never saw every target still cannot show the joint is quiet there - not proven,
            # not delivered
            return True
        if still is not None and still > still_limit and (own or still > max(still_limit, 1.5 * (self.before_still[name] or 0.0))):
            return True
        # holds while partners move: their motion pushes a holding joint, so this part is held against the as-found arm
        # WHY relative to the as-found run, not the joint's own threshold (measured on the UR5e sim): while one joint
        # holds, the others move, so its hold carries coupling from their motion; that is not the joint ringing
        threshold = max(self.limits[name]["ringing_threshold_mrad"], 1.5 * before.ringing_mrad)
        ringing = scores[name].ringing_mrad
        if ringing > cap and own and self.solo_ringing(name, combination) > cap:
            # WHY measured, not inferred: past the cap, the joint is replayed with its partners holding still; if it
            # still rings it is ITS ringing and is never delivered
            rings = True
        elif ringing > max(cap, 1.5 * before.ringing_mrad):
            # past the cap only because partners push it (the five-bar's factory arm "rang" 2.2-4.7 mrad that way): still never worse than
            # 1.5x what the as-found arm shows on the same sets
            rings = True
        elif ringing > threshold and own:
            # WHY the same company: below the cap a joint whose hold moves because its partners push it rings MORE when
            # softened, one whose own gain rings rings less - so it is the joint's only if > 1.5x its as-found controller in that company.
            # WHY measured alone too (hand_6, finger f1): the factory gains never move a finger, so its as-found controller "rings" 0 in any
            # company and every tuned one offended - f1_j1 at 0.11 mrad, at 2.5 Hz against coupled modes of 41 and 52 Hz, 0.19 / 0.28 /
            # 0.39 mrad at each back-off (partners pushing it, not its loop) until it was reverted to the factory's 346 mrad. Replayed with
            # its partners still, a joint that is quiet is being pushed, and that is not its ringing
            rings = ringing > 1.5 * self.company_ringing(name, combination) and self.solo_ringing(name, combination) > threshold
        else:
            rings = False
        # WHY saturation and chatter too: a pick alternating +-3 N.m - 100 % of rows at the cap, 4.2 N.m of chatter - would pass
        # the arm check on positional cost alone; the joint's own gates apply with the whole arm moving
        chatters = scores[name].chatter_nm > self.limits[name].get("chatter_limit_nm", math.inf)
        return (self.tripped(name, runs) or rings or self.saturation_regresses(name, runs) or chatters
                or self.joint_cost(name, scores) > self.joint_cost(name, self.before))


def held_arm_feedforward(choice: Mapping[str, Feedforward | None] | None | object, arm: Arm) -> dict[str, Feedforward]:
    """Each joint's feed-forward held fixed: ``AS_DESCRIBED`` -> every ``servo.feedforward``; None -> none on every joint; a mapping ->
    its joints' entries (None: none), the joints it leaves out as described."""

    if choice is AS_DESCRIBED or choice is None:
        return {servo.name: held_feedforward(choice, servo) for servo in arm.joints}
    if not isinstance(choice, Mapping):
        raise TypeError(f"an arm's feed-forward is a mapping joint -> Feedforward | None, None or AS_DESCRIBED, got {type(choice).__name__}")
    unknown = set(choice) - {servo.name for servo in arm.joints}
    if unknown:
        raise KeyError(f"no joint {sorted(unknown)} in {arm.name}")
    return {servo.name: held_feedforward(choice.get(servo.name, AS_DESCRIBED), servo) for servo in arm.joints}


def tune_arm(
    arm_plant: ArmPlant,
    objective: Objective | None = None,
    *,
    objectives: Mapping[str, Objective] | None = None,
    feedforward: Mapping[str, Feedforward | None] | None | object = AS_DESCRIBED,
    observer: Observer | None = None,
    log: Callable[[str], None] = lambda _: None,
    held_out_seed: int = 101,
    seeds: Mapping[str, Gains] | None = None,
    oracle: bool = True,
) -> Tuning:
    """Every joint's kp and kd under feed-forwards held fixed, then the whole arm's coordinated check.

    ``feedforward``: per joint (``held_arm_feedforward``) - what each box adds on top of the ArmPlant's own model feed-forward, the
    same in every run. ``seeds``: per joint, PD starting gains (``analytic.analytic_controller`` on the robot model) each box's search
    starts from; the before/after stays against the as-found gains. ``observer`` sees every event of every joint and of the arm check;
    ``oracle``: fill ``Tuning.ideal`` per joint when the plant knows its truth (a sim).
    """

    arm = arm_plant.arm
    objective, objectives = objective or Objective(), dict(objectives or {})
    record = TuningLog(observer)
    ff = held_arm_feedforward(feedforward, arm)
    model_ff = getattr(arm_plant, "model_feedforward_active", None)
    record.record("arm", arm.name, "start", f"{arm.name}: tune {len(arm.joints)} joints tip to base, then the arm together",
                  data={"joints": [servo.name for servo in arm.joints], "axes": {servo.name: servo.axis for servo in arm.joints},
                        "feedforward": {name: describe(value) for name, value in ff.items()}, "model_feedforward": model_ff})  # fmt: skip
    baseline = {servo.name: Controller(servo.gains, ff[servo.name], label="as found") for servo in arm.joints}
    controllers: dict[str, Controller] = dict(baseline)
    results: dict[str, Tuning] = {}
    for servo in reversed(arm.joints):
        log(f"== {arm.name}: joint {servo.name} (others hold home under their current gains)")
        # WHY the held-load probe holds the joint with the rest of the arm as found (five_bar J2): in a closed chain the joints share the load,
        # and J2 holds 6.60 N.m at the reach end with C1 under its tuned gains and feed-forward, 5.27 with C1 as found - the arm as described,
        # what it runs now, and the configuration the oracle grades a closed chain's linear range in (ArmSim.true_held_gravity)
        result = tune(servo, arm_plant.joint(servo.name, holds=controllers), objectives.get(servo.name, objective), feedforward=ff[servo.name], log=log,
                      seed=(seeds or {}).get(servo.name), record=record, oracle=False, held_plant=arm_plant.joint(servo.name, holds={}))  # fmt: skip
        results[servo.name] = result
        # WHY the as-found controller itself when the gains came back unchanged: the check tells a changed joint from a kept one by
        # comparing controllers, label and all
        picked = result.gains[servo.name]
        controllers[servo.name] = baseline[servo.name] if picked == servo.gains else Controller(picked, ff[servo.name], label="tuned")
    models = {name: result.models[name] for name, result in results.items()}
    verdicts = {name: dict(result.verdicts.get(name, {})) for name, result in results.items()}

    notes: list[str] = []
    # WHY four tape sets (the five-bar): a gate passed at its 2 % threshold on one random pick-and-place
    # set saturated 2.2-3 % on fresh motion; measured over ten sets the joint saturated 3.7 % on average and > 2 % on nine of them, so one or two
    # sets pass it by luck. The check plays CHECK_TAPE_SETS sets (seeds held_out_seed, +2, ...) and scores them pooled.
    tape_sets = [eased(arm_plant, coordinated_tapes(arm_plant, seed=held_out_seed + 2 * index), models) for index in range(CHECK_TAPE_SETS)]

    log(f"== {arm.name}: all joints together on held-out pick-and-place tapes")
    check = CoordinatedCheck(arm_plant, baseline, tape_sets, objective, objectives, verdicts, models, list(results))
    before_traces, before, before_still = check.before_traces, check.before, check.before_still
    for name in before:
        record.record("arm", name, "before", "as found, the whole arm moving", gains=baseline[name].gains, tapes=[tape_set[name] for tape_set in tape_sets],
                      score=before[name], traces=before_traces[name])  # fmt: skip
    run_all, joint_cost, offends, blamed, tripped = check.run_all, check.joint_cost, check.offends, check.blamed, check.tripped
    saturation_regresses, above_ceiling, worse_than_single_axis_allows = check.saturation_regresses, check.above_ceiling, check.worse_than_single_axis_allows
    tried: list[tuple[dict[str, Controller], dict[str, Score], Mapping[str, Sequence[Trace]]]] = []

    failed_at: dict[str, list[float]] = {}  # per joint, the bandwidths it was backed off from
    for round_index in range(BACK_OFF_ROUNDS + 1):
        after_traces = run_all(controllers)
        after = _scores(after_traces)
        tried.append((dict(controllers), after, after_traces))
        offenders = [name for name in results if offends(name, after, controllers, after_traces)]
        for name in sorted(after):
            log(f"  {name:<22} before stop p90 {before[name].stop_p90_mrad:7.3g} tracking {before[name].tracking_rms_mrad:7.3g}  ->  after "
                f"{after[name].stop_p90_mrad:7.3g} / {after[name].tracking_rms_mrad:7.3g} mrad{'  BACK OFF' if name in offenders else ''}")
            record.record("arm", name, "check", f"round {round_index}: {controllers[name].label}", gains=controllers[name].gains,
                          tapes=[tape_set[name] for tape_set in tape_sets], score=after[name],
                          gates={"offends": name in offenders}, data={"round": round_index, "cost": joint_cost(name, after)}, traces=after_traces[name])  # fmt: skip
        soften = blamed(offenders, controllers)
        if not offenders or not soften or round_index == BACK_OFF_ROUNDS:
            break
        for name in soften:
            model, servo, previous = models[name], arm.joint(name), controllers[name]
            wn, zeta = gainlib.bandwidth_of(controllers[name].gains, model)
            wn_max = verdicts[name].get("wn_max")
            target_wn = min(BACK_OFF * wn, wn_max) if wn_max is not None else BACK_OFF * wn  # never back off to above the deploy ceiling
            softer, _ = gainlib.guarded(model, servo, wn=target_wn, zeta=zeta)
            controllers[name] = replace(controllers[name], gains=softer, label=f"tuned, backed off x{BACK_OFF ** (round_index + 1):.2f} for the arm")
            still = still_ringing(after_traces)[name]
            limit = objectives.get(name, objective).ringing_mrad if objectives.get(name, objective).ringing_mrad is not None else objectives.get(name, objective).ringing_cap_mrad
            why = (f"moved {', '.join(other for other in offenders if other not in soften)} (as found) past its gates" if name not in offenders
                   else "was above its deploy ceiling" if above_ceiling(name, previous)
                   else "stopped or tracked worse than the single-axis gate allows" if worse_than_single_axis_allows(name, after)
                   else "was never seen with every target still" if still is None
                   else "rang with every target still" if still > limit
                   else "tripped its travel / speed guard" if tripped(name, after_traces)
                   else "saturated" if saturation_regresses(name, after_traces)
                   else "chattered" if after[name].chatter_nm > verdicts[name].get("chatter_limit_nm", math.inf)
                   else "rang" if after[name].ringing_mrad > verdicts[name]["ringing_threshold_mrad"] else "tracked worse")
            notes.append(f"{name}: coordinated motion {why}; backed off to wn {target_wn:.3g} rad/s (round {round_index + 1}).")
            record.record("arm", name, "back off", notes[-1], gains=softer, data={"round": round_index + 1, "wn": target_wn, "why": why})
            failed_at.setdefault(name, []).append(wn)
    if not offenders and failed_at:
        # the arm passes: win back what the 0.8x steps overshot, one backed-off joint at a time, each probe held to the same whole-arm check
        # (and never left past the ringing cap, which the check lets a pushed joint keep)
        for name in sorted(failed_at, key=lambda joint: [servo.name for servo in arm.joints].index(joint), reverse=True):
            model, servo = models[name], arm.joint(name)
            zeta = gainlib.bandwidth_of(results[name].gains[name], model)[1]
            current = gainlib.bandwidth_of(controllers[name].gains, model)[0]
            last_failed = min(failed_at[name])
            if last_failed <= current * 1.02:
                continue
            state = {"controllers": controllers, "after": after, "after_traces": after_traces}

            def passes(wn: float) -> bool:
                gains, _ = gainlib.guarded(model, servo, wn=wn, zeta=zeta)
                trial = {**state["controllers"], name: replace(state["controllers"][name], gains=gains, label=f"tuned, backed off to wn {wn:.3g} for the arm")}
                trial_traces = run_all(trial)
                trial_scores = _scores(trial_traces)
                tried.append((trial, trial_scores, trial_traces))
                ok = (not any(offends(other, trial_scores, trial, trial_traces) for other in results)
                      and trial_scores[name].ringing_mrad <= objectives.get(name, objective).ringing_cap_mrad)  # fmt: skip
                if ok:
                    state.update(controllers=trial, after=trial_scores, after_traces=trial_traces)
                return ok

            found = refine_bandwidth(current, last_failed, passes)
            controllers, after, after_traces = state["controllers"], state["after"], state["after_traces"]
            if found > current * (1 + 1e-9):
                notes.append(f"{name}: bisected back up to wn {found:.3g} rad/s between the passing {current:.3g} and the failing {last_failed:.3g}.")
                record.record("arm", name, "back off", notes[-1], gains=controllers[name].gains, data={"wn": found, "why": "bisect"})
    if offenders:
        # WHY choose among whole combinations (the five-bar): reverting only the offending joint left it beside a tuned
        # partner it was never tuned against - worse than everything as found. Keep the best combination that left no joint worse
        # than as found; reverting the offenders is one more candidate; failing all, the whole arm stays as found.
        reverted = {**controllers, **{name: baseline[name] for name in blamed(offenders, controllers)}}
        reverted_traces = run_all(reverted)
        tried.append((reverted, _scores(reverted_traces), reverted_traces))
        fit = [(combination, scores, traces) for combination, scores, traces in tried if not any(offends(name, scores, combination, traces) for name in results)]
        if fit:
            controllers, after, after_traces = min(fit, key=lambda item: sum(joint_cost(name, item[1]) for name in results))
            kept = [name for name in offenders if controllers[name] == baseline[name]]
            notes.append(f"Still offending after {BACK_OFF_ROUNDS} back-offs: {', '.join(offenders)}; kept the best combination that leaves no joint worse than as found"
                         f"{' (as found: ' + ', '.join(kept) + ')' if kept else ''}.")
        elif any(tripped(name, before_traces) for name in results):
            # WHY (an arm whose as-found wrist could not follow a pick): "no joint worse than as found" has no reference
            # against a run that tripped its guards, and reverting delivers gains that cannot finish the motion. Deliver the best
            # combination that finishes, and say which gates it still misses.
            best = best_finishing(tried, list(results))
            if best is not None:
                controllers, after, after_traces = best
                missing = [name for name in results if offends(name, after, controllers, after_traces)]
                notes.append(f"The as-found arm tripped its guards on the coordinated check, so 'no worse than as found' has no reference; delivered "
                             f"the finishing combination with the least stop + tracking error. Still above a gate with the whole arm moving: "
                             f"{', '.join(missing) or 'none'}.")
            else:
                controllers, after, after_traces = dict(baseline), before, before_traces
                notes.append("Neither the as-found arm nor any combination tried finished the coordinated check: the whole arm stays as found.")
        else:
            controllers, after, after_traces = dict(baseline), before, before_traces
            notes.append(f"No combination tried left every joint at least as good as found with the whole arm moving ({', '.join(offenders)} offended): "
                         "the whole arm stays as found.")
    # a tune outputs PD only: a joint left on as-found gains that integrate comes back with the integrator off, and its proof is that run
    delivered = {name: gainlib.pd_of(controller.gains, arm.joint(name)) if controller.gains.integrates else controller.gains for name, controller in controllers.items()}
    if any(delivered[name] != controllers[name].gains for name in delivered):
        controllers = {name: replace(controller, gains=delivered[name]) for name, controller in controllers.items()}
        after_traces = run_all(controllers)
        after = _scores(after_traces)
        notes.append("As-found gains that integrate come back with the integrator off (ilimit 0); the arm's after is that combination's own run.")
    joint_notes: list[str] = []
    for name, result in results.items():
        # WHY every joint's proof is the arm's, changed or not: a joint verified alone
        # said meets_allocation at 0.16 mrad while the whole arm ran it at 0.27 - an arm tune's evidence is the whole arm moving
        gains, model, joint_objective = delivered[name], models[name], objectives.get(name, objective)
        changed = gains != result.gains[name]
        wn_tuned, zeta_tuned = gainlib.bandwidth_of(gains, model)
        verdicts[name].update(wn_tuned=wn_tuned, zeta_tuned=zeta_tuned, kept_as_found=gains == gainlib.pd_of(arm.joint(name).gains, arm.joint(name)) or gains == arm.joint(name).gains,
                              meets_allocation=(after[name].stop_p90_mrad <= joint_objective.stop_allocation_mrad) if joint_objective.stop_allocation_mrad else None,
                              met_allocation_before=(before[name].stop_p90_mrad <= joint_objective.stop_allocation_mrad) if joint_objective.stop_allocation_mrad else None)  # fmt: skip
        alone_before, alone_after = result.before.get(name), result.after.get(name)
        own = "" if alone_before is None or alone_after is None else f" (verified alone: stop p90 {alone_before.stop_p90_mrad:.3g} -> {alone_after.stop_p90_mrad:.3g} mrad)"
        joint_notes += [f"{name}: {note}" for note in result.notes]
        joint_notes.append(f"{name}: " + ("the arm check changed this joint's gains; " if changed else "") + f"before/after are the whole arm's held-out run{own}.")
        record.record("arm", name, "after", "delivered, the whole arm moving", gains=gains, tapes=[tape_set[name] for tape_set in tape_sets], score=after[name],
                      data={"changed_by_arm": changed, "cost_before": joint_cost(name, before), "cost_after": joint_cost(name, after)}, traces=after_traces[name])  # fmt: skip
    tuning = Tuning(gains=delivered, before=before, after=after, ideal=None, log=record, models=models, verdicts=verdicts, notes=joint_notes + notes)
    if oracle:
        from .oracle import fill_ideal, true_model

        for servo in arm.joints:
            name = servo.name
            joint_plant = arm_plant.joint(name, holds=controllers)
            if true_model(joint_plant) is None:
                continue
            held = [tapes.within_torque(tape, servo, models[name]) for tape in tapes.evaluation(servo, seed=1)]
            fill_ideal(tuning, servo, joint_plant, objectives.get(name, objective), feedforward=ff[name], tapes=held, ringing_mrad=verdicts[name]["ringing_threshold_mrad"],
                       chatter_nm=verdicts[name].get("chatter_limit_nm", math.inf), log=log)  # fmt: skip
        if tuning.ideal and set(tuning.ideal) == {servo.name for servo in arm.joints}:
            from .oracle import coordinated_ideals

            coordinated_ideals(tuning, arm_plant, baseline, tape_sets, objective, objectives, ff, before_traces, log=log)
    record.record("arm", arm.name, "done", f"{arm.name}: " + ", ".join(f"{name} kp {gains.kp:.4g} kd {gains.kd:.4g}" for name, gains in delivered.items()))
    return tuning
