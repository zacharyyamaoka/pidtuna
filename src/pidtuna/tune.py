"""``tune(servo, plant)``: identify the joint, find where it starts to ring, search kp and kd on the gates, and prove the pick on
tapes it was not chosen on - every run under the caller's feed-forward, held fixed.

The pipeline: closed-form starting gains from an identified dynamics model, Ziegler-Nichols' "turn it up until it oscillates, then back
off" done automatically and safely (one rung at a time, stop at the first sign of ringing), then an optimization
whose objective is the acceptance gates rather than a hand-picked metric.

1. identify   ~60 s of excitation at the as-found gains -> J and b (``identify.identify``; the fit's Coulomb and gravity are nuisance
              terms that keep J and b unbiased and ease the tapes - never a feed-forward).
2. sweep      steps at rising bandwidth wn (kp = J wn^2, kd from zeta) until a hold rings, chatters or crosses, or the climb meets
              the analytic ceiling (the cited bounds on the identified model and the stated loop; a caller's gain range, when the
              servo sets one). Deploy at most wn_onset / sqrt(gain_margin) (kp halved: 6 dB).
3. refine     a (wn, zeta) grid on the evaluation tapes, plus the analytic seed.
4. verify     the as-found gains and the pick on HELD-OUT tapes (another seed): the before/after the report shows.
              A pick that does not beat the as-found gains there by ``min_improvement`` is not taken.

WHY the feed-forward is held fixed: build the most accurate feed-forward model you can, then let feedback close the difference. The
caller passes it (none, nominal or tuned) and every controller the plant plays - as found, rung, candidate, final - carries exactly
it, so before and after differ only in kp and kd.

Every candidate must be admissible: complete (no runner abort), no ringing, saturation and chatter within limits,
tracking at most ``tracking_slack`` x the as-found gains', and a stop p90 no worse than both its allocation and the
as-found gains'. Among those the cost is stop p90 and tracking RMS, each relative to the as-found gains.

Every stage reports to a ``TuningLog`` (``log.py``): an ``observer`` watches it live, ``Tuning.log`` keeps it for replay.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import asdict, replace
from typing import Any

import numpy as np

from . import gains as gainlib
from . import tapes
from .analytic import TAPE_REACH, LoopModel, gravity_over_reach, limits, linear_range_budget, linear_range_wn, max_bandwidth
from .identify import MEASURED_GRAVITY_NOISE, calibrate_delay, gravity_from_passes, identify, inertia_interval, kinetic_friction
from .identify import structural_mode as identify_mode
from .log import Observer, TuningLog
from .plant import run_many
from .score import damping_from_overshoot, hold_noise_mrad, score
from .types import AS_DESCRIBED, Controller, Feedforward, Gains, Objective, Plant, PlantModel, Score, Servo, Tape, Trace, Tuning, held_feedforward

FEEDFORWARD_TERMS = frozenset({"coulomb", "viscous", "inertia", "gravity"})
SWEEP_STEP = 1.2
SWEEP_MAX_RUNGS = 14
# WHY 4: a well-damped step crosses its target at most twice (the velocity-command zero's overshoot and back); four crossings
# are two full cycles that outlived the 5 % deadband - a loop on its way to oscillating
SWEEP_MAX_CROSSINGS = 4
RINGING_FLOOR_MRAD = 0.05
MAX_IDENT_WN_DT = 0.5
# WHY margins on the identified model (the simulated hands): the tune can hold a rule only on what it identified, and a finger's inertia
# came back +9 % and -3 % at the softest probe the guard allows, its viscous 2x - the gain margin moves with J one for one, the damping
# with b and sqrt(J). Held exactly on the identified model, the delivered gains broke the gain margin by 9-14 % and the band's floor by
# 7 % on the truth. So the tune holds the gain margin with GAIN_MARGIN_SPARE to spare and keeps the damping inside the objective's band
# shrunk by DAMPING_SPARE at each edge. Each spare is bandwidth given away, but at 5 % / 3 % ten of 26 fingers still broke the gain
# margin by 5-11 % on the truth. Measured over all 40 finger joints of the four hands, both descriptions: |J error| median 8.5 %, 90th
# percentile 16 %, worst 28 %; viscous median 12 %, worst +181 % (b is a few percent of a finger's kd, ~10 % at a fingertip, so it moves the damping less than J does). A loop
# placed by wn.dt (0.15-0.25), a ladder of loops, partners held stiff and a delay calibrated where the finger moves did not bring J under
# 3 %: the 100 Hz command-rate rows against ~45 Hz finger loops, with Coulomb friction several times the inertial torque, are the limit; the
# spares stay. The oracle and the search keep the band and margin exactly as the caller set them
GAIN_MARGIN_SPARE = 0.10
DAMPING_SPARE = 0.05
IDENT_SLOW_SHARE = 0.075  # identification rows only where the joint moves faster than this share of its top speed
MIN_TRUSTED_ROWS = 300  # fewer moving rows than this at the as-found gains: identify again at the analytic seed's, when there is one
IDENT_SOFTENINGS = 2  # at most this many softer re-identifications
DELAY_KD_SCALES = (0.6, 1.6)  # the same chirp at a 2.7x kd ratio: a clean test of the state/torque delay
STOP_FLOOR_MRAD = 0.05
# WHY 2 (a real geared joint): its torque chatter went 49 -> 133 mN.m on a 1.2x kd step (2.25x more than kd explains) with
# quiet holds - a buzz you would hear, possibly a gearbox resonance starting; on hardware that is treated as a limit, not noise
CHATTER_GROWTH = 2.0
TRACKING_FLOOR_MRAD = 0.05
# the refine bisects a gap between an admissible level and the rejected level above it until the two are this close (1.12x in wn: 1.25x in kp)
BRACKET_MIN_RATIO = 1.12
BRACKET_STEPS = 5
# the structural chirp sweeps MODE_BAND x the datasheet mode, no faster than MODE_RATE_SHARE x the command rate (100 Hz rows: 40 Hz), at
# MODE_SPEED_SHARE of the envelope's speed (a resonance multiplies it)
MODE_BAND, MODE_RATE_SHARE, MODE_SPEED_SHARE = (0.5, 1.6), 0.4, 0.3
STATED_ZETA_TOLERANCE = 0.02  # a candidate this close to the objective's damping ratio is "at the stated ratio"
SATURATION_BISECT_STEPS = 4  # verify's halvings (in log wn) between a passing runner-up and a pick refused for saturation alone
RUNNER_UP_STEP = 1.1  # each of verify's runners-up sits at least this much softer in wn than the one before (the pick first)
RUNNERS_UP = 2
KD_CAP_TRIES = 3  # a chatter-only rung may hold kd (then lower it by the excess) this many times before the climb stops there
# The held-load probe (``held_load``): new motion on a real joint goes slow first, so its moves stay at this share of the stated top speed
HELD_PROBE_SPEED_SHARE = 0.1
HELD_PROBE_HOLD_S = 1.5  # each hold; its last HELD_PROBE_SETTLE_S are averaged
HELD_PROBE_SETTLE_S = 0.7

Log = Callable[[str], None]


def _quiet(_: str) -> None:
    pass


def feedforward_terms(plant: Plant) -> frozenset[str]:
    """What the plant can send: a runner may send only a Coulomb tanh; a sim or a host controller sends all four."""

    return frozenset(getattr(plant, "feedforward_terms", FEEDFORWARD_TERMS))


def unsendable(ff: Feedforward, terms: frozenset[str]) -> list[str]:
    """The terms of ``ff`` the plant cannot send (or, on an arm joint, that the robot model already feeds one level up)."""

    present = {"coulomb": ff.coulomb_nm, "viscous": ff.viscous_nm_s_rad, "inertia": ff.inertia_kg_m2, "gravity": ff.gravity_sin_nm or ff.gravity_cos_nm}
    return sorted(name for name, value in present.items() if value and name not in terms)


def describe(ff: Feedforward) -> str:
    """The held feed-forward in words, for the log ("none" when it is zero)."""

    if ff.is_zero:
        return "none"
    unit = "N" if ff.linear else "N.m"
    parts = []
    if ff.coulomb_nm:
        parts.append(f"Coulomb {ff.coulomb_nm:.3g} {unit}")
    parts += [name for name, value in (("viscous", ff.viscous_nm_s_rad), ("inertia", ff.inertia_kg_m2)) if value]
    if ff.gravity_sin_nm or ff.gravity_cos_nm:
        parts.append("gravity")
    if ff.ripple_cos_nm or ff.ripple_sin_nm:
        parts.append("cogging")
    if ff.hold_coulomb_nm:
        parts.append(f"hold {ff.hold_coulomb_nm:.3g} {unit}")
    return ", ".join(parts)


def cost(candidate: Score, reference: Score, objective: Objective) -> float:
    """Stop p90 and tracking RMS, each over the reference's - but never over less than a floor.

    WHY floors (a near-frictionless quasi-direct drive in sim): with stops of a few tenths of a mrad, noise-level differences read
    as 50 % wins and a useless 2.5 mN.m feed-forward got picked. A stop at 10 % of its allocation is as good as any smaller one.
    """

    # WHY finite values only: a reference that never stopped (an as-found run that sagged past its travel) scores stop p90 NaN, and
    # max(NaN, ...) is NaN - every candidate's cost came out NaN and none could beat it
    stop_floor = max(value for value in (reference.stop_p90_mrad, 0.1 * (objective.stop_allocation_mrad or 0.0), STOP_FLOOR_MRAD) if math.isfinite(value))
    tracking_floor = max(value for value in (reference.tracking_rms_mrad, TRACKING_FLOOR_MRAD) if math.isfinite(value))
    return objective.stop_weight * candidate.stop_p90_mrad / stop_floor + objective.tracking_weight * candidate.tracking_rms_mrad / tracking_floor


def refine_zetas(objective: Objective) -> list[float]:
    """The damping ratios the refine grid tries: the objective's own and the two ends of its ``damping_band`` (the oracle admits the same band)."""

    low, high = objective.damping_band
    return sorted({low, objective.damping_ratio, high})


def cheapest(rows: Sequence[dict[str, Any]]) -> dict[str, Any] | None:
    """The admissible row (no ``rejected`` reasons) with the least FINITE cost, or None.

    WHY finite only: an as-found run that never stopped costs NaN, every comparison with NaN is False, and min() kept whichever row came
    first - the oracle's search ideal came back as that as-found run, cost NaN, with 25 admissible candidates beside it."""

    usable = [row for row in rows if not row["rejected"] and math.isfinite(row["cost"])]
    return min(usable, key=lambda row: row["cost"]) if usable else None


def stop_ceiling_mrad(reference: Score, objective: Objective) -> float:
    """The worst stop p90 a pick may end at: the objective's allocation where it states one (or the reference's, if that is already worse),
    else no worse than the reference - never held below STOP_FLOOR_MRAD, the floor the cost already uses.

    WHY the floor only without an allocation: without it a frictionless joint's 3x-better tracking is refused for stopping at
    0.008 instead of 0.0065 mrad; applied over an explicit 0.02 mrad allocation it would let a stop regress 4x and double the
    allocation.
    """

    if objective.stop_allocation_mrad:
        return max(objective.stop_allocation_mrad, reference.stop_p90_mrad)
    return max(reference.stop_p90_mrad, STOP_FLOOR_MRAD)


def rejections(candidate: Score, reference: Score, objective: Objective, *, ringing_mrad: float, chatter_nm: float) -> list[str]:
    reasons = []
    if not candidate.complete:
        reasons.append("aborted")
    if not (candidate.stops and math.isfinite(candidate.stop_p90_mrad) and math.isfinite(candidate.tracking_rms_mrad)):
        # WHY: a run with no stops scores stop p90 NaN, and NaN passes every comparison below - no evidence, no pass
        reasons.append("no stop evidence")
    if candidate.ringing_mrad > ringing_mrad:
        reasons.append(f"rings {candidate.ringing_mrad:.3g} mrad > {ringing_mrad:.3g} mrad")
    if candidate.saturation > max(objective.max_saturation, 1.1 * reference.saturation):
        reasons.append(f"saturates {100 * candidate.saturation:.1f} %")
    if candidate.chatter_nm > chatter_nm:
        reasons.append(f"chatter {1e3 * candidate.chatter_nm:.3g} mN.m")
    if candidate.tracking_rms_mrad > objective.tracking_slack * reference.tracking_rms_mrad:
        reasons.append(f"tracks {candidate.tracking_rms_mrad / reference.tracking_rms_mrad:.2f}x worse")
    stop_ceiling = stop_ceiling_mrad(reference, objective)
    if candidate.stop_p90_mrad > stop_ceiling * (1 + 1e-9):
        reasons.append(f"stop p90 {candidate.stop_p90_mrad:.3g} mrad > {stop_ceiling:.3g} mrad")
    return reasons


def _plants(plant: Plant, repeats: int) -> list[Plant]:
    """One plant per repeat: a sim reseeds its noise, hardware simply plays again."""

    with_seed = getattr(plant, "with_seed", None)
    return [with_seed(1000 + repeat) if callable(with_seed) else plant for repeat in range(repeats)]


def evaluate(plant: Plant, controllers: Sequence[Controller], tape_set: Sequence[Tape], repeats: int) -> list[tuple[Score, list[Trace]]]:
    jobs = [(tape, controller) for controller in controllers for tape in tape_set]
    per_controller: list[list[Trace]] = [[] for _ in controllers]
    for player in _plants(plant, repeats):
        traces = run_many(player, jobs)
        for index, trace in enumerate(traces):
            per_controller[index // len(tape_set)].append(trace)
    return [(score(traces), traces) for traces in per_controller]


def sweep(
    plant: Plant, servo: Servo, model: PlantModel, objective: Objective, *, wn_start: float, ringing_mrad: float, chatter_nm: float, log: Log = _quiet,
    feedforward: Feedforward | None = None, record: TuningLog | None = None, wn_cap: float = math.inf,
) -> tuple[list[dict[str, Any]], float | None, str, dict[str, float | None]]:
    """Raise wn one rung at a time on the step tape until the first sign of ringing, or until the climb meets ``wn_cap`` (the analytic
    ceiling: the cited bounds on the identified model) or the servo's gain range where it sets one; every rung under ``feedforward``
    (None: none). Each rung is recorded to ``record`` as it plays.

    Returns (rows, wn of the first ringing rung or None, why the sweep stopped, limits). If the starting rung already rings the
    sweep walks DOWN instead, so a joint delivered with oscillating factory gains is also handled.

    A rung that stops on chatter alone, grown like kd (``chatter_is_noise``), caps kd at the last quiet rung's (``limits["kd_cap"]``) and
    the climb goes on with kd held there until a rung rings, the ceiling, or damping would fall below the objective's band
    (``limits["wn_damping"]``, the last rung above it). The capped rung replays at once; the chatter row stays, marked ``superseded``.
    """

    zeta = objective.damping_ratio
    # WHY the band's floor (contract amendment 1): with kd held at the noise budget damping falls as kp rises, and the caller set the
    # damping it accepts ahead of time - the climb stops where it would leave the band, as the analytic stage's and the oracle's do
    min_damping = objective.damping_band[0]
    ff = feedforward if feedforward is not None else Feedforward(linear=servo.linear)
    step_tape = tapes.within_torque(tapes.steps(servo), servo, model)
    # WHY the analytic ceiling bounds the climb (the owner's rule: no capability cap without a source): with no relative gain range the
    # climb is held only by the cited analytic bounds and by what the rungs themselves show (ringing, chatter, crossings, an abort)
    guard_ceiling, floor = gainlib.wn_ceiling(model, servo), gainlib.wn_floor(model, servo)
    ceiling = min(guard_ceiling, wn_cap)
    top = "the servo's gain range" if guard_ceiling <= wn_cap else "the analytic ceiling"
    rows: list[dict[str, Any]] = []
    limits: dict[str, float | None] = {"kd_cap": None, "wn_damping": None}

    def rung(wn: float) -> dict[str, Any]:
        gains, zeta_effective = gainlib.guarded(model, servo, wn=wn, zeta=zeta)
        if limits["kd_cap"] is not None and gains.kd > limits["kd_cap"]:
            gains = replace(gains, kd=limits["kd_cap"])
            zeta_effective = gainlib.bandwidth_of(gains, model)[1]
        controller = Controller(gains, ff, label=f"sweep wn {wn:.3g}" + (" (kd held)" if limits["kd_cap"] is not None else ""))
        (result, traces), = evaluate(plant, [controller], [step_tape], 1)
        why = [name for name, hit in (("ringing", result.ringing_mrad > ringing_mrad), ("crossings", result.crossings >= SWEEP_MAX_CROSSINGS),
                                      ("aborted", not result.complete), ("chatter", result.chatter_nm > chatter_nm)) if hit]
        if why == ["chatter"]:
            # WHY confirm a chatter-only stop (a real geared joint): its one-run 133 mN.m at 2x kp matched an intermittent hold
            # hunting seen under soft gains too; a rung stops the ladder only if a second run chatters as well
            (again, more), = evaluate(plant, [controller], [step_tape], 1)
            traces = list(traces) + list(more)
            if again.chatter_nm <= chatter_nm:
                why, result = [], replace(result, chatter_nm=min(result.chatter_nm, again.chatter_nm))
        ringing = bool(why)
        row = {"wn": wn, "zeta": zeta_effective, "kp": controller.gains.kp, "kd": controller.gains.kd, "ringing_mrad": result.ringing_mrad, "crossings": result.crossings,
               "overshoot": result.overshoot, "zeta_seen": damping_from_overshoot(result.overshoot), "chatter_nm": result.chatter_nm,
               "complete": result.complete, "rings": ringing, "why": why, "score": result, "traces": traces, "kd_capped": limits["kd_cap"] is not None}
        rows.append(row)
        log(f"  sweep wn {wn:7.2f} rad/s  kp {controller.gains.kp:8.4g}  kd {controller.gains.kd:8.4g}  ringing {result.ringing_mrad:6.3f} mrad  "
            f"overshoot {100 * result.overshoot:5.1f} %  crossings {result.crossings}  chatter {1e3 * result.chatter_nm:.3g} mN.m  zeta {zeta_effective:.2f}"
            f"{'  STOP: ' + ', '.join(why) if ringing else ''}")
        if record is not None:
            record.record("sweep", servo.name, "rung", controller.label, gains=controller.gains, tapes=(step_tape,), score=result,
                          gates={"rings": ringing, "why": why, "ringing_mrad": ringing_mrad, "chatter_nm": chatter_nm},
                          data={"wn": wn, "zeta": zeta_effective, "rung": len(rows)}, traces=traces)  # fmt: skip
        return row

    def damped_until() -> float:
        """With kd held, the wn at which damping reaches the band's floor (inf before kd is capped)."""

        cap = limits["kd_cap"]
        return math.inf if cap is None else (cap + model.viscous_nm_s_rad) / (2.0 * min_damping * model.inertia_kg_m2)

    wn = min(max(wn_start, floor), ceiling)
    if rung(wn)["rings"]:
        while wn / SWEEP_STEP >= floor * (1 - 1e-9) and len(rows) < SWEEP_MAX_RUNGS:
            wn /= SWEEP_STEP
            if not rung(wn)["rings"]:
                return rows, wn * SWEEP_STEP, "rang at the start; walked down to the first quiet rung", limits
        return rows, wn, "rings even at the lowest rung walked down to", limits
    while len(rows) < SWEEP_MAX_RUNGS:
        if wn >= ceiling * (1 - 1e-9):
            return rows, None, f"reached {top} without ringing", limits
        if wn >= damped_until() * (1 - 1e-9):
            limits["wn_damping"] = wn
            return rows, None, f"kd held at the noise budget: damping would fall below {min_damping}", limits
        wn = min(wn * SWEEP_STEP, ceiling, damped_until())
        row = rung(wn)
        for _ in range(KD_CAP_TRIES):
            if not (row["rings"] and chatter_is_noise(rows)):
                break
            # WHY: chatter that grew like kd is the kd x velocity-noise budget running out - a limit on DAMPING, not on bandwidth (the
            # analytic stage's rule: kd held to the noise budget, damping falls, never below the band). On the simulated conveyor and XY
            # table the best admissible gains sat one rung past this one, at the same kp with less kd; stopping here capped kp there.
            # First the last quiet rung's kd; if kp's own share of the noise still pushes the replay over, kd comes down by the excess
            first = limits["kd_cap"] is None
            # WHY onto the gate itself (the owner's rule: no agent-picked safety factor on a cap): kd x noise chatter scales with kd, so cap x
            # gate / measured meets the gate; the old aim, 0.95 x that, cited nothing. kp's share can leave the replay a hair over, and the
            # next try takes that excess too
            limits["kd_cap"] = rows[-2]["kd"] if first else limits["kd_cap"] * chatter_nm / row["chatter_nm"]
            row["superseded"] = True
            log(f"  chatter grew like kd: hold kd at {limits['kd_cap']:.4g}{' (the last quiet rung' + chr(39) + 's)' if first else ''} and keep raising kp")
            if wn > damped_until() * (1 + 1e-9):
                limits["wn_damping"] = max((other["wn"] for other in rows if not other["rings"]), default=wn)
                return rows, None, f"kd held at the noise budget: damping would fall below {min_damping}", limits
            row = rung(wn)
        if row["rings"]:
            return rows, wn, "first ringing rung" + (" with kd held at the noise budget" if limits["kd_cap"] is not None else ""), limits
    return rows, None, f"no ringing in {SWEEP_MAX_RUNGS} rungs", limits


def ringing_floor_mrad(servo: Servo) -> float:
    """The lowest ringing threshold the gates may use for ``servo``: RINGING_FLOOR_MRAD, or half one count of its encoder when the board's
    loop states one (``Servo.loop``), whichever is larger.

    WHY half a count (hand_9, f1_j2): a pick was refused for "ringing" of 0.11 mrad against 0.05 - the hold flipping between two adjacent
    counts of a 14-bit encoder (0.38 mrad a count), whose RMS reaches half a count - and the runner-up delivered regret 0.47. A finger's
    factory gains never move it, so no as-found hold noise lifted the threshold off its floor."""

    quantum = getattr(servo.loop, "position_quantum_rad", 0.0) if servo.loop is not None else 0.0
    return max(RINGING_FLOOR_MRAD, 0.5 * 1e3 * quantum)


def identification_scale(servo: Servo, model: PlantModel, gains: Gains | None = None) -> float:
    """Gain scale (kp and kd alike) of ``gains`` (default the as-found ones) at which to identify: 1 unless the loop is too fast
    for the command rate to see.

    Lowest it goes: the servo's gain range's floor where it sets one, and never so soft that gravity would sag the joint a quarter of
    its travel.
    """

    gains = gains or servo.gains
    # WHY the smaller of the identified and the described inertia (the simulated hands): a fit at wn.dt ~3 reads J high - a finger 8.9x its
    # truth - and that J makes the same gains look slow, so the check that should soften the probe passed it. The description's figure is
    # independent of that bias; the faster of the two bandwidths decides
    inertia = min(model.inertia_kg_m2, servo.priors.inertia_kg_m2) if servo.priors is not None and servo.priors.inertia_kg_m2 > 0 else model.inertia_kg_m2
    wn, _ = gainlib.bandwidth_of(gains, replace(model, inertia_kg_m2=inertia))
    wn_dt = wn / servo.command_rate_hz
    if wn_dt <= MAX_IDENT_WN_DT or gains.kp <= 0:
        return 1.0
    (kp_low, _), (kd_low, _) = servo.gain_bounds()
    # the range's floor for kp AND kd (0 without one): the probe scales both, and a kd under a range is a run the plant refuses
    floor = max(kp_low / gains.kp, kd_low / gains.kd if gains.kd > 0 else 0.0)
    sag_floor = model.gravity_nm / (0.25 * servo.envelope.travel_rad * gains.kp)
    return min(1.0, max((MAX_IDENT_WN_DT / wn_dt) ** 2, floor, sag_floor))


def item_cost(controller: Controller, passing: Sequence[tuple[float, Controller, Score, Sequence[Trace]]]) -> float:
    return next(item[0] for item in passing if item[1] is controller)


def gainlib_seed(seed: Gains | None, servo: Servo, log: Log) -> Gains | None:
    """The seed held inside the servo's gain range where it sets one, PD only in the board's spelling."""

    if seed is None:
        return None
    if not isinstance(seed, Gains):
        raise TypeError(f"a seed is PD Gains (analytic.analytic_controller's first value), got {type(seed).__name__}")
    clipped = gainlib.clip(gainlib.pd_of(seed, servo), servo)
    if (clipped.kp, clipped.kd) != (seed.kp, seed.kd):
        log(f"  analytic seed kp {seed.kp:.4g} kd {seed.kd:.4g} clipped to the servo's gain range: kp {clipped.kp:.4g} kd {clipped.kd:.4g}")
    return clipped


def chatter_is_noise(rows: Sequence[dict[str, Any]]) -> bool:
    """True when the sweep stopped on chatter alone AND that chatter grew like noise through kd.

    WHY the growth test: a kd buzz scales with kd (~1.2x per rung); an instability above the rows' Nyquist rate shows up as
    chatter too, but jumps - the delayed-joint oracle went from 6e-6 to 1.9 N.m in one rung. Within CHATTER_GROWTH x the kd ratio is noise.
    """

    stops = [index for index, row in enumerate(rows) if row["rings"] and not row.get("superseded")]
    if not stops or rows[stops[0]]["why"] != ["chatter"]:
        return False
    quiet = [row for row in rows[: stops[0]] if not row["rings"]]
    if not quiet:
        return False  # nothing quiet to compare with: assume the worst
    # the last QUIET rung (a kd-capped replay follows the chatter row it superseded, not a quiet one)
    stop, previous = rows[stops[0]], quiet[-1]
    if previous["chatter_nm"] <= 0 or previous["kd"] <= 0:
        return False
    return stop["chatter_nm"] / previous["chatter_nm"] <= CHATTER_GROWTH * stop["kd"] / previous["kd"]


def admissible_gap(rows: Sequence[dict[str, Any]]) -> tuple[float, float] | None:
    """(wn of the best admissible candidate, the lowest wn above it) when every candidate above it was rejected and the two are more than
    BRACKET_MIN_RATIO apart: a gap the grid jumped over, where the best admissible gains may lie. None otherwise."""

    usable = [row for row in rows if not row["rejected"] and math.isfinite(row["wn"])]
    if not usable:
        return None
    low = min(usable, key=lambda row: row["cost"])["wn"]
    above = [row for row in rows if math.isfinite(row["wn"]) and row["wn"] > low * (1 + 1e-6)]
    if not above or any(not row["rejected"] for row in above):
        return None
    high = min(row["wn"] for row in above)
    return (low, high) if high / low > BRACKET_MIN_RATIO else None


def bisect_gap(admissible: Callable[[float], bool], low: float, high: float, steps: int = BRACKET_STEPS) -> tuple[float, float]:
    """Bisect [low, high] in log wn on ``admissible(wn)`` (True: some candidate there passes every gate), keeping low admissible and
    high rejected, until the bracket is tighter than BRACKET_MIN_RATIO or ``steps`` run out."""

    for _ in range(steps):
        if high / low <= BRACKET_MIN_RATIO:
            break
        middle = math.sqrt(low * high)
        low, high = (middle, high) if admissible(middle) else (low, middle)
    return low, high


def held_probe_tapes(servo: Servo) -> list[Tape]:
    """The held-load probe's tapes, one per end of the reach (TAPE_REACH x travel either side of the origin): from the origin to just
    inside the end and onto it, hold; out past it (no further than 0.99 of the stated travel) and back onto it, hold; home. Every move
    at HELD_PROBE_SPEED_SHARE of the stated top speed, so each end is reached once from each side, slowly - the oracle's own method
    (``ArmSim.true_held_gravity``: its offset, 5 % of the reach + 5 mrad, and its travel edge)."""

    envelope = servo.envelope
    reach, edge = TAPE_REACH * envelope.travel_rad, 0.99 * envelope.travel_rad
    step, speed = 0.05 * reach + 0.005, HELD_PROBE_SPEED_SHARE * envelope.max_speed_rad_s
    out = []
    for end in (-reach, reach):
        side = math.copysign(1.0, end)
        legs, previous = [], 0.0
        for target, dwell in ((end - side * step, 0.3), (end, HELD_PROBE_HOLD_S), (side * min(abs(end) + step, edge), 0.3), (end, HELD_PROBE_HOLD_S), (0.0, 0.3)):
            target = round(target, 6)
            legs.append((target, tapes._move_s(target - previous, speed), dwell))
            previous = target
        out.append(Tape(f"held load {'low' if end < 0 else 'high'} end", "waypoints", legs=tuple(legs), motion_class="hold"))
    return out


def held_load(plant: Plant, servo: Servo, model: PlantModel, controller: Controller, *, spring_origin: float | None = None) -> dict[str, Any]:
    """What the joint HOLDS at each end of the reach, approached from below and from above (the mean of the two settled torques: friction
    cancels), under ``controller``'s gains and feed-forward - the load the oracle grades a closed chain's linear range by.

    Returns ``played`` (False: nothing moved, ``why`` says so), ``ends`` (per end: its target, the two holds' torques and positions, the
    load) and ``tapes`` / ``traces``. Not played when the joint could not follow a probe tape on 80 % of its cap (``tapes.within_torque``
    would ease it, pulling a hold off the end: the probe could not measure what it is for). A spring term the model carries on a linear
    axis is taken off each hold (the rule's load is the axis's own constant force)."""

    probe = held_probe_tapes(servo)
    eased = [tape.name for tape in probe if tapes.within_torque(tape, servo, model) != tape]
    if eased:
        return {"played": False, "why": f"eased: the joint could not hold {', '.join(eased)} inside 80 % of its cap on the model", "ends": [], "tapes": probe, "traces": []}
    traces = run_many(plant, [(tape, controller) for tape in probe])
    ends = []
    for tape, trace in zip(probe, traces):
        if not trace.complete:
            return {"played": True, "why": f"{tape.name} did not finish ({trace.reason})", "ends": ends, "tapes": probe, "traces": traces}
        window, start, holds = trace.window(), 0.0, []
        t = window.t - window.t[0]
        for target, move_s, dwell_s in tapes.legs_of(tape):
            start += move_s
            if dwell_s >= HELD_PROBE_HOLD_S - 1e-9:
                settled = (t >= start + dwell_s - HELD_PROBE_SETTLE_S) & (t < start + dwell_s - 0.02)
                torque, position = float(np.mean(window.tau_nm[settled])), float(np.mean(window.q[settled]))
                if spring_origin is not None:
                    torque -= model.stiffness_nm_rad * (position - spring_origin)
                holds.append({"target": target, "torque_nm": torque, "q": position})
            start += dwell_s
        # the two holds differ by the friction each was left carrying; the mean cancels it only as far as they carried the same, so half
        # their difference bounds what friction can have left in the load
        ends.append({"target": holds[0]["target"], "holds": holds, "load_nm": abs(0.5 * (holds[0]["torque_nm"] + holds[1]["torque_nm"])),
                     "friction_bound_nm": 0.5 * abs(holds[0]["torque_nm"] - holds[1]["torque_nm"])})
    return {"played": True, "why": "", "ends": ends, "tapes": probe, "traces": traces}


def tune(
    servo: Servo,
    plant: Plant,
    objective: Objective | None = None,
    *,
    feedforward: Feedforward | None = AS_DESCRIBED,
    seed: Gains | None = None,
    observer: Observer | None = None,
    log: Log = _quiet,
    held_out_seed: int = 1,
    record: TuningLog | None = None,
    oracle: bool = True,
    held_plant: Plant | None = None,
) -> Tuning:
    """Tune one joint's kp and kd under a feed-forward held fixed.

    ``feedforward``: what the plant plays beside every gain tried - ``AS_DESCRIBED`` (the default: ``servo.feedforward``, zero unless
    the description states one), None (none) or a ``Feedforward`` (a nominal or tuned model's). ``seed``: PD starting gains
    (``analytic.analytic_controller``'s closed form from the robot model) - the sweep starts at its bandwidth and the search tries it;
    the before/after stays against the as-found gains. ``observer`` sees every event as it happens; ``record`` appends to an existing
    log instead (``tune_arm``'s). ``oracle``: fill ``Tuning.ideal`` when the plant knows its truth (a sim). ``held_plant``: where the
    held-load probe holds the joint (default ``plant``); ``tune_arm`` passes the joint with the rest of the arm as found.
    """

    objective = objective or Objective()
    record = record if record is not None else TuningLog(observer)
    name = servo.name
    ff = held_feedforward(feedforward, servo)
    terms = feedforward_terms(plant)
    refused_terms = unsendable(ff, terms)
    if refused_terms:
        raise ValueError(f"{name}: the plant cannot add the feed-forward's {', '.join(refused_terms)} term(s) (it sends {', '.join(sorted(terms))}); "
                         "on an arm joint the robot model already feeds them")
    baseline = Controller(servo.gains, ff, label="as found")
    # what "keep the as-found gains" outputs: the same kp and kd with any integrator switched off (PD only, in the board's spelling)
    fallback = Controller(gainlib.pd_of(servo.gains, servo), ff, label="as found, integrator off") if servo.gains.integrates else baseline
    notes: list[str] = []

    def note(text: str) -> None:
        notes.append(text)
        record.record("tune", name, "note", text)

    (kp_low, kp_high), (kd_low, kd_high) = servo.gain_bounds()
    record.record("tune", name, "start", f"{name}: tune kp and kd under a held feed-forward ({describe(ff)})", gains=servo.gains,
                  data={"axis": servo.axis, "feedforward": describe(ff), "objective": asdict(objective), "command_rate_hz": servo.command_rate_hz,
                        "torque_cap_nm": servo.torque_cap_nm,
                        "guard": None if servo.envelope.gain_scale_range is None and servo.envelope.kd_range is None else {"kp": [kp_low, kp_high], "kd": [kd_low, kd_high]},
                        "travel_rad": servo.envelope.travel_rad})  # fmt: skip

    log(f"{name}: identify ({sum(tapes.duration_s(tape) for tape in tapes.identification(servo)):.0f} s of excitation at the as-found gains)")
    sample_phase = float(getattr(plant, "torque_sample_phase", 0.5))
    delay = float(getattr(plant, "torque_delay_s", 0.0))
    ident_tapes = tapes.identification(servo)
    ident_traces = run_many(plant, [(tape, baseline) for tape in ident_tapes])
    record.record("identify", name, "run", "identification at the as-found gains", gains=baseline.gains, tapes=ident_tapes, traces=ident_traces)
    # WHY calibrate a delay per joint (a real geared joint): J read from torque falls as kd rises unless the state/torque
    # delay is modelled; the same chirp at two kd values (kp alike) is the measurement - kd-independence is the criterion
    chirp = next(tape for tape in ident_tapes if tape.kind == "chirp")
    low, high = servo.envelope.kd_range or (0.0, math.inf)
    soft_kd, stiff_kd = max(low, DELAY_KD_SCALES[0]), min(high, DELAY_KD_SCALES[1])
    # WHY an anchor before each chirp: a chirp plays around wherever the joint is, and a geared servo walked ~41 mrad per relative
    # repeat; a no-motion waypoint tape first moves it to the absolute origin
    anchor = Tape("origin anchor", "waypoints", legs=((0.0, 0.3, 0.3),), motion_class="anchor")
    probes = [(chirp, Controller(baseline.gains.scaled(1.0, scale), ff, label=f"delay probe kd x{scale:g}")) for scale in (soft_kd, stiff_kd)]
    jobs = [job for probe in probes for job in ([(anchor, baseline)] if servo.envelope.origin_rad is not None else []) + [probe]]
    played = run_many(plant, jobs)
    soft, stiff = [trace for trace in played if trace.tape == chirp]  # by value: a process pool hands back copies
    delay, delay_how = calibrate_delay([soft], [stiff], sample_phase=sample_phase, prior_s=delay, linear=servo.linear)
    log(f"  state/torque delay {1e3 * delay:.2f} ms ({delay_how})")
    record.record("identify", name, "delay", f"state/torque delay {1e3 * delay:.2f} ms ({delay_how})", tapes=(chirp,),
                  data={"delay_ms": 1e3 * delay, "how": delay_how, "kd_scales": [soft_kd, stiff_kd]}, traces=(soft, stiff))  # fmt: skip
    # WHY rows only away from sticking (the simulated hands against their truth): near a reversal MuJoCo's dry friction sticks
    # and the Coulomb term cannot carry it, and those rows moved a finger's pooled J -33 % to +16 % (median 8.4 %); fitted only where every
    # row's derivative window moves faster than IDENT_SLOW_SHARE of the joint's top speed (0.3 rad/s on a finger), median 2.8 %, worst 8.3 %
    slow = IDENT_SLOW_SHARE * servo.envelope.max_speed_rad_s
    # WHY a spring term where the description states a spring on a linear axis (contract amendment 1): without it the chirp read a 1000 N/m
    # return spring as negative inertia (J 1.30 kg against 2.5) and every wn mapped to the wrong kp. A rotary joint's gravity about its
    # rest pose is already its sin/cos columns
    spring = ({"spring": True, "spring_origin": servo.envelope.origin_rad or 0.0}
              if servo.linear and servo.priors is not None and servo.priors.stiffness_nm_rad > 0 else {})  # fmt: skip
    # the two probes measure delta only: at full kp they carry the fast-loop bias the softer re-identification below avoids
    model = identify(ident_traces, priors=servo.priors, sample_phase=sample_phase, torque_delay_s=delay, linear=servo.linear, min_speed_rad_s=slow, **spring)

    def model_event(label: str) -> None:
        log(f"  J {model.inertia_kg_m2:.4g} kg.m2  b {model.viscous_nm_s_rad:.3g}  tau_c {model.coulomb_nm:.3g} N.m  gravity {model.gravity_nm:.3g} N.m  "
            f"[{model.source}, cond {model.condition:.0f}, {model.rows} rows]")
        record.record("identify", name, "model", label, data={"inertia_kg_m2": model.inertia_kg_m2, "viscous_nm_s_rad": model.viscous_nm_s_rad,
                                                              "coulomb_nm": model.coulomb_nm, "gravity_nm": model.gravity_nm, "source": model.source,
                                                              "condition": model.condition, "rows": model.rows, "stiffness_nm_rad": model.stiffness_nm_rad})  # fmt: skip

    model_event("identified at the as-found gains")
    seed = gainlib_seed(seed, servo, log)
    if seed is not None:
        record.record("analytic", name, "seed", "analytic seed (in the servo's gain range, the board's spelling)", gains=seed)
    ident_gains = baseline.gains
    barely = not model.source.startswith("prior") and model.rows < MIN_TRUSTED_ROWS
    if seed is not None and (model.source.startswith("prior") or barely):
        # WHY (the simulated hands): factory gains inside the friction band never move a finger, so the excitation gives no
        # rows and the fit falls back to priors; the analytic seed's gains do move it - identify there instead. The same when the
        # as-found gains barely moved it: a finger fitted on 93 rows (gravity dropped, not excited) read J 31 % light and came back
        # at 40 % of the closed form's kp
        why = model.source if not barely else f"only {model.rows} moving rows"
        log(f"  identification refused at the as-found gains ({why}); identify again at the analytic seed's gains")
        at_seed = Controller(seed, ff, label="identification at the analytic seed")
        ident_traces = run_many(plant, [(tape, at_seed) for tape in ident_tapes])
        record.record("identify", name, "run", at_seed.label, gains=seed, tapes=ident_tapes, traces=ident_traces)
        model = identify(ident_traces, priors=servo.priors, sample_phase=sample_phase, torque_delay_s=delay, linear=servo.linear, min_speed_rad_s=slow, **spring)
        model = replace(model, source=f"{model.source}, at the analytic seed's gains")
        ident_gains = seed
        model_event("identified at the analytic seed's gains")
    start_gains, start_name = ident_gains, ("the analytic seed's" if ident_gains is not baseline.gains else "the as-found")
    for _ in range(IDENT_SOFTENINGS):
        probe_scale = identification_scale(servo, model, ident_gains)
        if probe_scale >= 1.0:
            break
        # WHY identify again, softer (measured on five real plants): torque rows taken once per command only obey J qdd = tau
        # while the loop is slow next to the command interval; the inertia read +28 % (a QDD, wn.dt 1.1) and x3 (a direct drive,
        # wn.dt 2.2) at the board's gains, and +10 % / +21 % at a quarter of them. The same holds from the analytic seed's gains
        # (the simulated hands: a finger read 2.7x its inertia at wn.dt 3), and the first estimate is biased high, so a second
        # softening may be needed
        log(f"  wn.dt {gainlib.bandwidth_of(ident_gains, model)[0] / servo.command_rate_hz:.2f} > {MAX_IDENT_WN_DT}: identify again at {probe_scale:.2f}x the gains")
        probe_gains = ident_gains.scaled(probe_scale, probe_scale)
        probe = Controller(probe_gains, ff, label=f"identification probe x{probe_scale:.2f}")
        softer_traces = run_many(plant, [(tape, probe) for tape in ident_tapes])
        record.record("identify", name, "run", probe.label, gains=probe_gains, tapes=ident_tapes, traces=softer_traces)
        softer = identify(softer_traces, priors=servo.priors, sample_phase=sample_phase, torque_delay_s=delay, linear=servo.linear, min_speed_rad_s=slow, **spring)
        if softer.source.startswith("prior") and not model.source.startswith("prior"):
            note(f"A softer identification probe (x{probe_scale:.2f}) did not move the joint; J comes from wn.dt above {MAX_IDENT_WN_DT} and may read high.")
            break
        total = probe_gains.kp / start_gains.kp
        model, ident_traces, ident_gains = replace(softer, source=f"{softer.source}, at {total:.2g}x {start_name} gains"), softer_traces, probe_gains
        model_event(f"identified at {total:.2g}x {start_name} gains")
    inertia_low = inertia_high = None
    if model.source.startswith("identified"):
        # each identification tape alone, against the pooled fit (identify.pooled_inertia): a pool lighter than every tape is not trusted
        def alone(trace: Trace) -> float | None:
            try:
                fit = identify([trace], sample_phase=sample_phase, torque_delay_s=delay, linear=servo.linear, intervals=False, min_speed_rad_s=slow, **spring)
            except ValueError:
                return None
            return fit.inertia_kg_m2 if fit.source.startswith("identified") else None

        per_tape = [alone(trace) for trace in ident_traces]
        inertia_low, inertia_high = inertia_interval(model.inertia_kg_m2, per_tape)
        if (inertia_low, inertia_high) != (model.inertia_kg_m2, model.inertia_kg_m2):
            log(f"  J {model.inertia_kg_m2:.4g} pooled lies outside every tape alone ({', '.join(f'{value:.4g}' for value in per_tape if value)}): the rules hold over "
                f"J {inertia_low:.4g}-{inertia_high:.4g}")
            note(f"The pooled inertia ({model.inertia_kg_m2:.4g}) lies outside what each identification tape reads alone; the gain margin is held at "
                 f"J {inertia_low:.4g} and the damping floor at J {inertia_high:.4g}.")
    if not model.source.startswith("prior") and "gravity dropped" not in model.source:
        # WHY (the lever under a wrong description): the joint-wide fit extrapolated gravity's slope, which trades against inertia when the tracked motion's
        # acceleration runs collinear with its position; the linear-range ceiling below needs gravity at the edge of the reach, so read
        # it from the passes over those positions (identify.gravity_from_passes)
        home, reach = servo.envelope.origin_rad or 0.0, TAPE_REACH * servo.envelope.travel_rad
        passes = gravity_from_passes(ident_traces, model, sample_phase=sample_phase, torque_delay_s=delay, spring_origin=spring.get("spring_origin"),
                                     reach=(home - reach, home + reach))  # fmt: skip
        if passes is not model:
            log(f"  gravity from paired passes: sin {passes.gravity_sin_nm:.3g} cos {passes.gravity_cos_nm:.3g} N.m (the fit read {model.gravity_sin_nm:.3g} / {model.gravity_cos_nm:.3g})")
            model = passes
            model_event("gravity read from paired passes")
    if model.source.startswith("identified"):
        # WHY the kinetic friction from the rising side of what the rows carry (the lever against its truth): the regressor's Coulomb is a
        # line's intercept, and through a Stribeck hump it read 0.647 N.m for a kinetic 0.6 - the linear-range budget below, a small
        # difference (cap - gravity - Coulomb), lost 12 of its 90 N.m/rad to it (identify.kinetic_friction). WHY after the passes, which
        # subtract the regression's own viscous line: they pair up and down rows whose speeds differ up to 5x, on and off the hump, and
        # with the kinetic line subtracted instead they read the lever's gravity over the reach +1.2 % / +2.1 % (seeds 0 / 1) where the
        # regression's line read +0.9 % / +0.65 % - each 1 % of it costs 5 N.m/rad of the budget
        kinetic = kinetic_friction(ident_traces, model, sample_phase=sample_phase, torque_delay_s=delay, spring_origin=spring.get("spring_origin"),
                                   min_speed_rad_s=slow)  # fmt: skip
        if kinetic is not model:
            log(f"  kinetic friction above a Stribeck hump: tau_c {kinetic.coulomb_nm:.4g} b {kinetic.viscous_nm_s_rad:.3g} (the fit read "
                f"{model.coulomb_nm:.4g} / {model.viscous_nm_s_rad:.3g})")
            model = kinetic
            model_event("kinetic friction read above a Stribeck hump")
    # WHY a held-load probe (five_bar J2 under its first description): the passes read a closed chain's gravity while it moves - 3.87 N.m at
    # home where the true chain holds 3.16 statically - and the fit carried past the bins read 5.785 N.m at the reach end, where the chain
    # holds 5.29; the linear-range budget read 1257 N.m/rad against the truth's 1437. Held at each end from both sides, as the oracle grades
    # it, J2 reads 5.282. The analytic seed's gains where the caller gives one (as found sags a closed chain off its target: 5.12), else the
    # ones identification ran at; its own stage in the log
    probe_gains = seed if seed is not None else ident_gains
    held = held_load(held_plant if held_plant is not None else plant, servo, model, Controller(probe_gains, ff, label="held load probe"),
                     spring_origin=spring.get("spring_origin"))  # fmt: skip
    if held["played"]:
        record.record("hold", name, "run", "held load at the ends of the reach, from below and from above", gains=probe_gains, tapes=held["tapes"],
                      traces=held["traces"], data={"ends": held["ends"], "why": held["why"], "speed_share": HELD_PROBE_SPEED_SHARE})  # fmt: skip
        if held["ends"]:
            ends_text = ", ".join(f"{end['load_nm']:.4g} at {end['target']:+.4g}" for end in held["ends"])
            log(f"  held load: {ends_text}" + (f" ({held['why']})" if held["why"] else ""))
    structural_hz, structural_source = None, None
    if servo.structural_hz:
        # WHY measure the mode (round 3, the conveyor): the sim's motor-side friction hid the belt's 17.4 Hz mode from every hold the sweep
        # watched, so nothing stopped the climb past a third of it. A chirp through the band around the datasheet figure reads it off the
        # motor side's response (identify.structural_mode); inconclusive - or a band past what the command rate can see - keeps the figure
        low_hz, high_hz = MODE_BAND[0] * servo.structural_hz, min(MODE_BAND[1] * servo.structural_hz, MODE_RATE_SHARE * servo.command_rate_hz)
        measured = None
        if high_hz > 1.5 * low_hz:
            speed = min(MODE_SPEED_SHARE * servo.envelope.max_speed_rad_s, 2 * math.pi * low_hz * 0.5 * servo.envelope.travel_rad)
            mode_tape = Tape("mode-chirp", "chirp", speed_rad_s=round(speed, 5), f0_hz=round(low_hz, 3), f1_hz=round(high_hz, 3), duration_s=12.0, motion_class="ident")
            mode_traces = run_many(plant, [(mode_tape, Controller(ident_gains, ff, label="structural chirp"))])
            measured = identify_mode(mode_traces, low_hz, high_hz) if all(trace.complete for trace in mode_traces) else None
            record.record("identify", name, "run", "structural chirp", gains=ident_gains, tapes=(mode_tape,), traces=mode_traces)
        structural_hz, structural_source = (measured, "measured") if measured else (servo.structural_hz, "datasheet")
        log(f"  structural mode {structural_hz:.3g} Hz ({structural_source}; datasheet {servo.structural_hz:.3g} Hz)")
        record.record("identify", name, "structural mode", f"structural mode {structural_hz:.3g} Hz ({structural_source})",
                      data={"hz": structural_hz, "source": structural_source, "datasheet_hz": servo.structural_hz, "band_hz": [low_hz, high_hz]})  # fmt: skip
    spring_nm_rad = model.gravity_stiffness_at(servo.envelope.origin_rad or 0.0)
    if spring_nm_rad and not model.source.startswith("prior"):
        # WHY gravity's spring about the operating pose (``pidtuna sim lever`` on its stated loop): the fit carries gravity as g_s sin q +
        # g_c cos q but no spring, and about the origin gravity adds k_g = dG/dq to kp in the error dynamics - every damping the tune held
        # (the band, the grid's zetas, the bounds at each damping) read (kd + b) / (2 sqrt(kp J)) where the joint runs (kd + b) / (2 sqrt((kp +
        # k_g) J)): its zeta 0.68 grid point, admissible on the model, sat at zeta 0.61 on the truth, 6 % under the band's 0.65 floor. The
        # description's model and the oracle's truth linearise gravity there too (morphologies.described_single, oracle.true_model); a prior's
        # stiffness already states its spring, so a model that fell back to priors is left as it is
        model = replace(model, stiffness_nm_rad=model.stiffness_nm_rad + spring_nm_rad)
        log(f"  gravity's spring about the origin: {spring_nm_rad:.4g} N.m/rad, counted in every damping, bound and gate")
        model_event(f"gravity's spring about the origin ({spring_nm_rad:.4g} N.m/rad) in every damping, bound and gate")
    wn_found, zeta_found = gainlib.bandwidth_of(baseline.gains, model)
    log(f"  as found: wn {wn_found:.3g} rad/s, zeta {zeta_found:.2f}")

    ringing_mrad = objective.ringing_mrad or max(3.0 * hold_noise_mrad(ident_traces), ringing_floor_mrad(servo))
    torque_cap = servo.torque_cap_nm
    eval_tapes = [tapes.within_torque(tape, servo, model) for tape in tapes.evaluation(servo, seed=0)]
    held_out = [tapes.within_torque(tape, servo, model) for tape in tapes.evaluation(servo, seed=held_out_seed)]
    eased = [tape.name for tape, original in zip(eval_tapes + held_out, tapes.evaluation(servo, seed=0) + tapes.evaluation(servo, seed=held_out_seed)) if tape != original]
    if eased:
        note(f"Eased to what the joint can follow on 80 % of its cap: {', '.join(eased)}.")

    (reference, reference_traces), = evaluate(plant, [baseline], eval_tapes, objective.repeats)
    chatter_nm = max(objective.max_chatter_fraction * torque_cap, 1.5 * reference.chatter_nm)
    ringing_mrad = max(ringing_mrad, 1.5 * reference.ringing_mrad) if objective.ringing_mrad is None else ringing_mrad
    ringing_mrad = min(ringing_mrad, objective.ringing_cap_mrad)
    log(f"  as found on the evaluation tapes: stop p90 {reference.stop_p90_mrad:.3g} mrad, tracking {reference.tracking_rms_mrad:.3g} mrad; "
        f"ringing threshold {ringing_mrad:.3g} mrad")
    record.record("refine", name, "reference", "as found on the evaluation tapes", gains=baseline.gains, tapes=eval_tapes, score=reference,
                  gates={"ringing_mrad": ringing_mrad, "chatter_nm": chatter_nm}, data={"wn": wn_found, "zeta": zeta_found, "cost": cost(reference, reference, objective)},
                  traces=reference_traces[: len(eval_tapes)])  # fmt: skip
    if "gravity from paired passes" in model.source:
        # WHY the evaluation tapes too (the five-bar): the identification tapes stop at 80 % of the travel, and a closed chain's gravity
        # climbs past them - carried out from the identification bins, the five-bar's j2 read 5.8 N.m where the chain holds 6.7 at the
        # reach. The as-found run on the evaluation tapes goes to the reach itself; its passes pair up with the identification's
        home, reach = servo.envelope.origin_rad or 0.0, TAPE_REACH * servo.envelope.travel_rad
        wider = gravity_from_passes(list(ident_traces) + list(reference_traces), model, sample_phase=sample_phase, torque_delay_s=delay,
                                    spring_origin=spring.get("spring_origin"), reach=(home - reach, home + reach))  # fmt: skip
        if wider is not model and wider.gravity_reach_nm is not None:
            log(f"  gravity held over the reach, measured: {wider.gravity_reach_nm:.3g} (more than the fit says)")
            model = replace(model, gravity_reach_nm=wider.gravity_reach_nm)

    # the analytic bounds on the identified model and the board's stated loop, before the sweep: they bound its climb and the deploy alike
    # WHY the linear-range bound (contract amendment 1: the ideal obeys every analytic bound, so must the pick): it needs only the identified
    # load and the servo's cap and travel. The linear actuator's sweep met no ringing up to its guard and delivered kp 2.04e5 N/m, 1.4x past
    # where a 1 %-of-travel error saturates, and 2.8 % of its held-out rows did
    origin = servo.envelope.origin_rad or 0.0
    load = model.gravity_cos_nm if model.linear else model.gravity_sin_nm * math.sin(origin) + model.gravity_cos_nm * math.cos(origin)
    reach_span = TAPE_REACH * servo.envelope.travel_rad
    passes_load = gravity_over_reach(model, origin, reach_span)
    held_reach, held_why = None, held["why"]
    if held["played"] and len(held["ends"]) == 2 and not held["why"]:
        heaviest = max(held["ends"], key=lambda end: end["load_nm"])
        measured, bound = heaviest["load_nm"], heaviest["friction_bound_nm"]
        at_ends = max(abs(gravity_over_reach(replace(model, gravity_reach_nm=None), origin + end["target"], 0.0)) for end in held["ends"])
        interior = gravity_over_reach(replace(model, gravity_reach_nm=None), origin, reach_span) > at_ends * (1.0 + 1e-3)
        if interior:
            held_why = "the model's load peaks inside the reach, where the probe did not hold; the passes' load stands"
        elif abs(measured - passes_load) <= max(MEASURED_GRAVITY_NOISE * passes_load, bound):
            # WHY a band, not a replacement everywhere (mass_spring, the conveyor, crab_claw against their truths): where the holds stick
            # inside a wide friction band, one approach can leave more friction in its hold than the other, and the mean read 0.8 N where
            # the axis carries no constant force at all, and 4 N against the conveyor's 0.8. The held load overrides the passes only past
            # what friction can have left in it (half the two holds' difference) and past the passes' own 2 % (MEASURED_GRAVITY_NOISE)
            held_why = (f"within what friction can leave in a held mean ({bound:.3g} N.m) or {MEASURED_GRAVITY_NOISE:.0%} of the passes' load; "
                        "the passes' load stands")
        else:
            held_reach = measured
            held_why = "the load over the reach is what the joint holds there"
    elif held["played"] and not held_why:
        held_why = "the probe did not hold both ends"
    if held["played"] or held_why:
        held_max = max((end["load_nm"] for end in held["ends"]), default=None)
        words = (f"held load over the reach {held_max:.4g} N.m against the passes' {passes_load:.4g} N.m: {held_why}" if held_max is not None
                 else f"held load not measured ({held_why}); the passes' load over the reach ({passes_load:.4g} N.m) stands")
        log(f"  {words}")
        record.record("hold", name, "load", words, data={"used": held_reach is not None, "held_nm": held_max, "passes_nm": passes_load, "why": held_why})
    # WHY the load by the gravity it is given, not the model's over the reach, once the probe has measured it: the linear-range rule
    # (analytic.linear_range_budget) reads a stated load when the loop gives no working point
    reach_loop = {"gravity_load_nm": held_reach, "origin_rad": None} if held_reach is not None else {"gravity_load_nm": load, "origin_rad": origin}
    # the datasheet's dead band (identification cannot see it), wherever the description states it: its model or its loop
    backlash = max(servo.priors.backlash_rad if servo.priors is not None else 0.0, getattr(servo.loop, "backlash_rad", 0.0) if servo.loop is not None else 0.0)
    kp_linear = linear_range_budget(model, LoopModel(torque_cap_nm=torque_cap, travel=servo.envelope.travel_rad, backlash_rad=backlash, **reach_loop))
    wn_linear = linear_range_wn(model, LoopModel(torque_cap_nm=torque_cap, travel=servo.envelope.travel_rad, backlash_rad=backlash, **reach_loop),
                                objective.damping_ratio) if 0 < kp_linear < math.inf else math.inf  # fmt: skip
    wn_structural = 2 * math.pi * structural_hz / 3.0 if structural_hz else math.inf  # the analytic stage's rule: a third of the first structural mode
    # WHY every analytic bound on the identified model and the board's stated loop (the simulated hands): with only the sweep and the linear
    # range, fingers whose sweep never rang came back at 2-6x under the objective's gain margin and 2-3x past one encoder count's share of
    # the cap on the truth - rules the oracle's search obeys, so their regret read negative. The same ``analytic.limits`` the closed form
    # and the search hold (gain margin with the loop's delay, current loop and filter; one encoder count; the structural mode; the linear
    # range), on what the tune identified; the board's configuration is stated, not identified (``Servo.loop``)
    stated_loop = None if servo.loop is None else replace(
        servo.loop, torque_cap_nm=torque_cap, travel=servo.envelope.travel_rad, backlash_rad=backlash, **reach_loop,
        velocity_noise_rad_s=0.0, structural_hz=structural_hz or 0.0, min_damping=objective.damping_band[0])  # fmt: skip
    # WHY the bounds a description states without its loop are held on every candidate too (``pidtuna sim lever`` before its loop was stated):
    # the linear range was held only as one bandwidth ceiling placed at the stated damping, so the band's top at that bandwidth (zeta 0.95,
    # kp + kd wn 130 against a budget of 116 on the identified model) went unchecked and only the saturation gate refused it. The linear
    # range (the identified load, the cap, the travel, a stated dead band) and the structural mode need no loop; the gain margin and one
    # encoder count need the board's configured delay, current loop, filter, rate and encoder, so without a stated loop they are not applied
    bounds_loop = stated_loop if stated_loop is not None else LoopModel(torque_cap_nm=torque_cap, travel=servo.envelope.travel_rad, backlash_rad=backlash,
                                                                     structural_hz=structural_hz or 0.0, **reach_loop)  # fmt: skip
    unstated_rules = () if stated_loop is not None else ("gain margin", "quantization")
    if stated_loop is None:
        unapplied = ("No loop stated (the servo's loop is None), so the stability bounds were not applied: the gain margin with the loop's delay, "
                     "current loop and velocity filter, and one encoder count against the torque cap. Each needs the board's configuration - its "
                     "delay, current-loop bandwidth, velocity filter, control rate and encoder resolution - which only the description can state. "
                     "Stability rests on the sweep's own ringing onset, backed off by the gain margin; the linear range, the damping band and the "
                     "structural mode were held on the identified model, and the velocity-noise budget by the live chatter gate.")
        if not backlash:
            # WHY say so (``pidtuna sim lever`` with no loop): its gearbox's unstated 1 mrad turned a 3 mrad span into 4, and the linear range the
            # tune held (116 N.m/rad) was 28 % above the truth's (90) - the delivered gains broke it by 17.8 % while passing every bound it computed
            unapplied += (" No gearbox dead band is stated either (the model's or the loop's backlash), so the linear range assumes the gears have "
                          "none; backlash shrinks it.")
        log(f"  {unapplied}")
        note(unapplied)
    rules: dict[float, float] = {}

    def light() -> PlantModel:
        return model if inertia_low is None else replace(model, inertia_kg_m2=inertia_low)

    def heavy() -> PlantModel:
        return model if inertia_high is None else replace(model, inertia_kg_m2=inertia_high)

    def rules_at(zeta: float) -> float:
        """The stated loop's analytic bound at ``zeta`` on the identified model (inf without a stated loop). WHY per damping (hand_6,
        f1_j0): the gain margin allows a higher bandwidth at a lower damping - wn 306 at zeta 0.68 where 0.8 stops at 283 on the same
        model - and the oracle's search sat there (zeta 0.70, kp 35 against the 26 delivered); one ceiling at the stated zeta capped every
        damping."""

        if stated_loop is None:
            return math.inf
        key = round(zeta, 4)
        if key not in rules:
            # held at the light end of the inertia (the gain margin's worse side): gains placed on the model at (wn, zeta) are, on a joint
            # r = sqrt(J / J_light) times lighter in wn terms, at (r wn, r zeta)
            ratio = math.sqrt(model.inertia_kg_m2 / light().inertia_kg_m2)
            rules[key] = max_bandwidth(light(), stated_loop, zeta=zeta * ratio, margin=objective.gain_margin * (1.0 + GAIN_MARGIN_SPARE))[0] / ratio
        return rules[key]

    def ceiling_at(zeta: float) -> float:
        """The deploy ceiling at ``zeta``: the measured one (the sweep's, the linear range's and the structural mode's: the same at every
        damping) and the stated loop's analytic bounds at that damping."""

        return min(wn_measured, rules_at(zeta))

    # WHY the climb stops at the analytic ceiling (the owner's rule: a cap on capability names its source): with no relative gain range, the
    # cited bounds and the rungs' own gates are what hold the sweep; a rung above them is one the deploy could not use. WHY only where the
    # board's loop is stated: there the ceiling holds the gain margin with the loop's delay; without it the linear range and the structural
    # mode say nothing about stability, the sweep's own onset (backed off by the gain margin) is the only evidence of it, and the climb goes
    # on to the first ringing rung - a delayed joint stopped at its linear range (wn 196) rang at 214 and would have deployed at margin ~1.2
    climb_cap = min(wn_linear, wn_structural, rules_at(objective.damping_ratio)) if stated_loop is not None else math.inf
    log(f"{name}: bandwidth sweep at zeta {objective.damping_ratio}" + (f" up to the analytic ceiling wn {climb_cap:.3g} rad/s" if math.isfinite(climb_cap) else ""))
    wn_seed = gainlib.bandwidth_of(seed, model)[0] if seed else None
    sweep_rows, wn_onset, sweep_stop, sweep_limits = sweep(plant, servo, model, objective, wn_start=wn_seed or wn_found, ringing_mrad=ringing_mrad,
                                                           chatter_nm=chatter_nm, log=log, feedforward=ff, record=record, wn_cap=climb_cap)  # fmt: skip
    kd_cap = sweep_limits["kd_cap"]
    ceiling = gainlib.wn_ceiling(model, servo)  # the servo's gain range (inf without one)
    # WHY from the last QUIET rung, not the first ringing one (the delayed-joint oracle): at ~100 Hz rows a
    # 30-60 Hz instability is only seen once it has started, one rung past the true limit; halving kp from the rung before it
    # keeps the deployed gain margin >= gain_margin against the real boundary
    quiet = [row["wn"] for row in sweep_rows if not row["rings"] and (wn_onset is None or row["wn"] < wn_onset)]
    wn_quiet = max(quiet) if quiet else (wn_onset or min(ceiling, climb_cap)) / SWEEP_STEP
    # WHY no margin when only the torque chattered (a real geared joint at 2x kd): chatter is a noise limit (the kd buzz), not
    # an approach to instability; the last quiet rung is itself the limit, and halving kp below it threw away the as-found gains
    noise_only = bool(wn_onset) and chatter_is_noise(sweep_rows)
    wn_max = min(wn_quiet / (1.0 if noise_only else math.sqrt(objective.gain_margin)), ceiling) if wn_onset else min(sweep_limits["wn_damping"] or ceiling, ceiling)
    if wn_linear < wn_max:
        wn_max = wn_linear
        sweep_stop += f"; the linear range binds first (kp + kd wn <= {kp_linear:.4g})"
    if wn_structural < wn_max:
        wn_max = wn_structural
        sweep_stop += f"; a third of the {structural_source} structural mode ({structural_hz:.3g} Hz) binds first"
    if not math.isfinite(wn_max) and stated_loop is None:
        # WHY the highest quiet rung (the owner's rule: no cap without a source): no ringing, no analytic bound the description states and
        # no gain range - nothing above the last rung played is evidence, and that rung is a measurement. Never a made-up multiple
        wn_max = wn_quiet
        sweep_stop += f"; no analytic bound and no gain range: the highest quiet rung (wn {wn_quiet:.3g} rad/s) bounds the deploy"
    wn_measured = wn_max  # the sweep's, the linear range's and the structural mode's ceiling: the same at every damping
    if stated_loop is not None:
        wn_rules = ceiling_at(objective.damping_ratio)
        binding = max_bandwidth(light(), stated_loop, zeta=objective.damping_ratio, margin=objective.gain_margin * (1.0 + GAIN_MARGIN_SPARE))[1]
        if wn_rules < wn_max:
            wn_max = wn_rules
            sweep_stop += f"; the {binding} bound on the identified loop binds first (at zeta {objective.damping_ratio:g}; each damping has its own)"
    log(f"  {sweep_stop}; deploy wn <= {wn_max:.3g} rad/s")
    record.record("sweep", name, "limit", f"{sweep_stop}; deploy wn <= {wn_max:.3g} rad/s",
                  data={"wn_onset": wn_onset, "wn_quiet": wn_quiet, "wn_max": wn_max, "wn_ceiling": ceiling if math.isfinite(ceiling) else None,
                        "wn_climb_cap": climb_cap if math.isfinite(climb_cap) else None, "noise_only": noise_only, "why": sweep_stop, "kd_cap": kd_cap})  # fmt: skip
    if kd_cap is not None:
        note(f"Torque chatter grew like kd: kd held at {kd_cap:.4g} (the noise budget) while kp kept rising; damping falls there, never below {objective.damping_band[0]}.")
    if noise_only:
        note(f"The sweep stopped on torque chatter (the kd buzz), not ringing: gains capped at the last quiet rung, wn {wn_quiet:.3g} rad/s.")
    if wn_onset is None and math.isfinite(ceiling) and ceiling <= climb_cap:
        note(f"No ringing up to the servo's gain range ({servo.envelope.gain_scale_range[1]:g}x the as-found gains): the stability limit lies beyond "
             "it, so a second session after writing these gains could go further.")
    elif wn_onset is None:
        note(f"No ringing up to wn {wn_quiet:.3g} rad/s, the last rung the sweep played: {sweep_stop}.")

    candidates: list[dict[str, Any]] = []

    def above_ceiling(controller: Controller) -> list[str]:
        """WHY: the grid is clamped to the sweep's deploy ceiling, but an analytic seed is not - a seed from a description that said
        2x the true inertia came back at wn 162 over a measured ceiling of 115. Only as found is exempt."""

        wn, zeta = gainlib.bandwidth_of(controller.gains, model)
        same_as_found = (controller.gains.kp, controller.gains.kd) == (baseline.gains.kp, baseline.gains.kd)
        top = ceiling_at(zeta)  # the analytic bounds at this damping (outside_bounds holds them for these exact gains too)
        return [] if same_as_found or wn <= top * (1.0 + 1e-6) else [f"above the sweep's deploy ceiling (wn {wn:.3g} > {top:.3g} rad/s at zeta {zeta:.2f})"]

    def run_pass(pass_name: str, controllers: list[Controller]) -> None:
        seen = {row["controller"].gains for row in candidates}
        fresh = []
        for controller in controllers:
            if controller.gains not in seen:
                seen.add(controller.gains)
                fresh.append(controller)
        for controller, (result, traces) in zip(fresh, evaluate(plant, fresh, eval_tapes, objective.repeats)):
            # WHY the band in the refine too (round 3, the gantry's Y): a grid point whose kp the guard clipped came out at zeta 1.08, was
            # picked, and only verify refused it - falling back a whole level to a runner-up
            reasons = rejections(result, reference, objective, ringing_mrad=ringing_mrad, chatter_nm=chatter_nm) + above_ceiling(controller) + outside_band(controller) + outside_bounds(controller)
            wn, zeta = gainlib.bandwidth_of(controller.gains, model)
            row = {"pass": pass_name, "controller": controller, "score": result, "cost": cost(result, reference, objective), "rejected": reasons, "wn": wn, "zeta": zeta}
            candidates.append(row)
            log(f"  {pass_name:<12} {controller.label:<44} stop p90 {result.stop_p90_mrad:7.3g}  tracking {result.tracking_rms_mrad:7.3g}  cost {row['cost']:5.2f}"
                f"{'  REJECTED: ' + '; '.join(reasons) if reasons else ''}")
            record.record("refine", name, "candidate", controller.label, gains=controller.gains, tapes=eval_tapes, score=result, gates={"rejected": reasons},
                          data={"pass": pass_name, "wn": wn, "zeta": zeta, "cost": row["cost"]}, traces=traces[: len(eval_tapes)])  # fmt: skip

    def best() -> dict[str, Any]:
        return cheapest(candidates) or baseline_row

    # as found is a candidate like the rest: a run that did not finish with stop evidence is not admissible (its cost is NaN)
    candidates.append(baseline_row := {"pass": "as found", "controller": baseline, "score": reference, "cost": cost(reference, reference, objective),
                                       "rejected": rejections(reference, reference, objective, ringing_mrad=ringing_mrad, chatter_nm=chatter_nm),
                                       "wn": wn_found, "zeta": zeta_found})  # fmt: skip
    log(f"{name}: (wn, zeta) grid under the held feed-forward")
    floor = gainlib.wn_floor(model, servo)
    levels = sorted({round(min(max(level, floor), wn_max), 6) for level in (wn_found, 0.6 * wn_max, 0.8 * wn_max, wn_max) + ((wn_seed,) if wn_seed else ())})
    band_low, band_high = objective.damping_band[0] * (1.0 + DAMPING_SPARE), objective.damping_band[1] / (1.0 + DAMPING_SPARE)
    zetas = sorted({min(max(zeta, band_low), band_high) for zeta in refine_zetas(objective)})
    def at(wn: float, zeta: float) -> tuple[Gains, float]:
        """Guarded closed-form gains at (wn, zeta), kd held under the sweep's noise budget when it found one."""

        gains, zeta_effective = gainlib.guarded(model, servo, wn=wn, zeta=zeta)
        if kd_cap is not None and gains.kd > kd_cap:
            gains = replace(gains, kd=kd_cap)
            zeta_effective = gainlib.bandwidth_of(gains, model)[1]
        return gains, zeta_effective

    grid, clipped = [], False
    for zeta in zetas:
        top = ceiling_at(zeta)
        for wn in sorted({round(min(max(level * top / wn_max, floor), top), 6) if level >= 0.6 * wn_max - 1e-9 else level for level in levels}):
            gains, zeta_effective = at(wn, zeta)
            clipped |= zeta_effective < zeta - 1e-3 and kd_cap is None
            if all(gains != controller.gains for controller in grid):
                grid.append(Controller(gains, ff, label=f"wn {wn:.3g} zeta {zeta_effective:.2f}"))
    reachable = max((gainlib.bandwidth_of(controller.gains, model)[1] for controller in grid), default=0.0)

    def outside_band(controller: Controller) -> list[str]:
        """WHY (the linear actuator's second description): its analytic start, from a description saying 1.75x the inertia, carried
        1.32x the kd its bandwidth needs - zeta 1.05 on the joint as identified, outside the band the caller set - and came back as the
        incumbent. A final outside the band is refused like one that rings; only as found is exempt (keeping it changes nothing).
        WHY no exemption for a gain range whose kd cannot reach the band (``pidtuna sim lever`` under a 0.25-2x range): it delivered
        zeta 0.22 against a 0.65 floor - the tuner never delivers outside the band; it keeps the as-found gains and says the range is why."""

        if (controller.gains.kp, controller.gains.kd) == (baseline.gains.kp, baseline.gains.kd):
            return []
        # the floor at the heavy end of the inertia, the ceiling at the light end: each where the truth could fall past it
        zeta_low, zeta_high = gainlib.bandwidth_of(controller.gains, heavy())[1], gainlib.bandwidth_of(controller.gains, light())[1]
        zeta = gainlib.bandwidth_of(controller.gains, model)[1]
        if band_low - 1e-3 <= zeta_low and zeta_high <= band_high + 1e-3:
            return []
        spread = f" (zeta {zeta_low:.2f}-{zeta_high:.2f} over the inertia's interval)" if (zeta_low, zeta_high) != (zeta, zeta) else ""
        return [f"damping {zeta:.2f}{spread} outside the objective's band {objective.damping_band[0]:g}-{objective.damping_band[1]:g} less its {DAMPING_SPARE:.0%} spare ({band_low:.3g}-{band_high:.3g})"]

    def outside_bounds(controller: Controller) -> list[str]:
        """Every analytic bound but the damping (``outside_band`` holds that) on the identified model and the stated loop - without a stated
        loop, the ones that need none (the linear range, the structural mode); as found exempt."""

        if (controller.gains.kp, controller.gains.kd) == (baseline.gains.kp, baseline.gains.kd):
            return []
        # a hair under the gains: a grid point placed exactly on a bound (the deploy ceiling is that bound) must not fail it by rounding
        nudged = replace(controller.gains, kp=controller.gains.kp * (1 - 1e-6), kd=controller.gains.kd * (1 - 1e-6))
        failed = [rule for rule, ok in limits(light(), bounds_loop, nudged, margin=objective.gain_margin * (1.0 + GAIN_MARGIN_SPARE), min_damping=band_low).items()
                  if not ok and rule != "damping" and rule not in unstated_rules]  # fmt: skip
        return [f"breaks the {', '.join(failed)} bound on the identified {'loop' if stated_loop is not None else 'model'}"] if failed else []
    if reachable < band_low - 1e-3:
        kd_needed = max(0.0, 2.0 * band_low * wn_found * model.inertia_kg_m2 - model.viscous_nm_s_rad)
        scale = kd_needed / baseline.gains.kd if baseline.gains.kd > 0 else math.inf
        kd_range = servo.envelope.kd_range
        held = (f"the servo's kd range ({kd_range[1]:g}x the board's kd)" if kd_cap is None and kd_range is not None
                else f"kd {kd_cap:.4g}, the noise budget the sweep measured" if kd_cap is not None else "the candidates' kd")
        note(f"No gains reach the objective's damping band {objective.damping_band[0]:g}-{objective.damping_band[1]:g} (less its {DAMPING_SPARE:.0%} spare): {held} gives at "
             f"most zeta {reachable:.2f} (as found zeta {zeta_found:.2f}), so every candidate is refused and the tune kept the as-found gains."
             + (f" A kd range of at least {scale:.2g}x would reach zeta {band_low:g} at the as-found bandwidth." if kd_cap is None and kd_range is not None else ""))
    elif clipped and reachable < objective.damping_ratio - 1e-3 and servo.envelope.kd_range is not None:
        note(f"The servo's kd range limits damping: at most zeta {reachable:.2f} within "
             f"{servo.envelope.kd_range[1]:g}x the board's kd (as found zeta {zeta_found:.2f}). Writing a higher kd and re-running would let it reach {objective.damping_ratio}.")
    if seed:
        log(f"{name}: the analytic seed")
        run_pass("analytic", [Controller(seed, ff, label="analytic seed")])
    run_pass("gains", grid)

    # as found counts as the low end too: the lever's second description failed every grid candidate (stops at the as-found bandwidth,
    # saturation above it), and a search that could not start from as found came back as found with regret 3.2
    gap = admissible_gap(candidates)
    if gap is not None:
        # WHY bisect (the lever under a wide guard): the grid's levels went from wn 11 (admissible) to 32 rad/s (every candidate saturated)
        # while the best admissible gains sat near wn 27; a fixed grid jumps over exactly the region where a gate starts to bite
        log(f"{name}: every candidate above wn {gap[0]:.3g} was rejected up to {gap[1]:.3g} rad/s: bisect the gap")

        def admissible(wn: float) -> bool:
            before = len(candidates)
            run_pass("bracket", [Controller(gains, ff, label=f"wn {wn:.3g} zeta {zeta_effective:.2f}") for gains, zeta_effective in (at(wn, zeta) for zeta in zetas)])
            return any(not row["rejected"] for row in candidates[before:])

        bisect_gap(admissible, *gap)

    pick = best()
    stated = objective.damping_ratio
    if pick is not baseline_row and abs(pick["zeta"] - stated) > STATED_ZETA_TOLERANCE:
        # WHY (the linear actuator): the band's top cost 1 % less than the stated zeta 0.8 at the same bandwidth and was picked - kd 27 %
        # over the closed form. The caller set the damping ahead of time; leaving it takes the same >= min_improvement evidence as leaving
        # the as-found gains or the analytic start
        at_stated = cheapest([row for row in candidates if row["pass"] != "as found" and abs(row["zeta"] - stated) <= STATED_ZETA_TOLERANCE])
        if at_stated is not None and pick["cost"] > (1.0 - objective.min_improvement) * at_stated["cost"]:
            note(f"The best candidate (zeta {pick['zeta']:.2f}) was not {100 * objective.min_improvement:.0f} % better than the best at the stated zeta "
                 f"{stated:g}: took that one ({at_stated['controller'].label}).")
            pick = at_stated
    kept = pick is baseline_row or pick["controller"].gains == baseline.gains
    if not kept and pick["cost"] > (1.0 - objective.min_improvement) * baseline_row["cost"]:
        note(f"Best candidate ({pick['controller'].label}) improved the cost by < {100 * objective.min_improvement:.0f} %: kept the as-found gains.")
        kept = True
    tuned = fallback if kept else replace(pick["controller"], label="tuned")
    record.record("refine", name, "pick", "kept the as-found gains" if kept else f"picked {pick['controller'].label}", gains=tuned.gains,
                  score=pick["score"], data={"cost": pick["cost"], "kept": kept})  # fmt: skip

    log(f"{name}: verify on held-out tapes (seed {held_out_seed})")
    finals = [] if tuned is baseline else [tuned]
    # WHY the analytic start plays here too: on three simulated finger joints the search's pick ended up to 14 %
    # worse than the analytic point it started from. Tuning must never end below where it began, so the held-out verdict is
    # between the pick AND the start, each held to the same >= min_improvement gate against as found.
    if seed is not None and all(seed != other.gains for other in finals + [baseline]):
        finals.append(Controller(seed, ff, label="analytic start"))
    # WHY the integrator-off as-found gains play too when the board integrates: a tune outputs PD only, so "keep the as-found gains"
    # means them without their integral - and that controller's own held-out run is its proof
    if fallback is not baseline and fallback not in finals:
        finals.append(fallback)
    if not kept:
        # WHY runners-up (the simulated linear actuator): the pick saturated 1.9 % on the evaluation tapes and 2.5 % on held-out, and with
        # only the pick, the start and as found to choose from, verify fell back to a start 2.3x softer than candidates that had passed.
        # The best admissible candidates at least RUNNER_UP_STEP softer in wn than the pick, then than the first runner-up, play too, so a
        # pick at a gate's edge falls back a step at a time (the second description's first runner-up tipped over as well)
        ceiling_wn = pick["wn"]
        for index in range(RUNNERS_UP):
            softer = [row for row in candidates if not row["rejected"] and row["pass"] != "as found" and row["wn"] <= ceiling_wn / RUNNER_UP_STEP
                      and all(row["controller"].gains != other.gains for other in finals + [baseline])]  # fmt: skip
            if not softer:
                break
            runner_up = min(softer, key=lambda row: row["cost"])
            finals.append(replace(runner_up["controller"], label=f"runner-up{'' if index == 0 else f' {index + 1}'} ({runner_up['controller'].label})"))
            ceiling_wn = runner_up["wn"]
    played = evaluate(plant, [baseline] + finals, held_out, objective.repeats)
    before, before_traces = played[0]
    record.record("verify", name, "before", "as found on held-out tapes", gains=baseline.gains, tapes=held_out, score=before, traces=before_traces)
    gate = (1.0 - objective.min_improvement) * cost(before, before, objective)
    if not math.isfinite(gate):
        # WHY (the simulated hands): factory gains inside a finger's gravity load let it sag past its travel on every held-out tape, so as
        # found has no stop to compare with and its cost is NaN; a NaN gate passed nothing and the joint came back as found. A final that
        # finishes the tapes with stop evidence and passes every other gate beats a run that could not finish
        gate = math.inf
        note("As found did not finish the held-out tapes with stop evidence (no reference cost): any final that does, and passes every gate, beats it.")
    # WHY every rejection gate again, on held-out: a seed the search had rejected for ringing would come back at verify on cost
    # alone (14 mrad ringing against a 2 mrad limit) - and an aborted, saturated one too; and the deploy ceiling likewise
    passing, refused, refused_why = [], [], {}

    def final_check(controller: Controller, result: Score, traces: Sequence[Trace]) -> bool:
        reasons = rejections(result, before, objective, ringing_mrad=ringing_mrad, chatter_nm=chatter_nm) + above_ceiling(controller) + outside_band(controller) + outside_bounds(controller)
        final_cost = cost(result, before, objective)
        record.record("verify", name, "final", controller.label, gains=controller.gains, tapes=held_out, score=result,
                      gates={"rejected": reasons, "beats_as_found": final_cost <= gate}, data={"cost": final_cost}, traces=traces)  # fmt: skip
        refused_why[id(controller)] = reasons
        if reasons:
            refused.append(f"{controller.label}: {'; '.join(reasons)}")
        elif final_cost <= gate:
            passing.append((final_cost, controller, result, traces))
            return True
        return False

    for controller, (result, traces) in zip(finals, played[1:]):
        final_check(controller, result, traces)
    pick_why = refused_why.get(id(tuned), []) if not kept else []
    lower = max((item for item in passing if item[1].label.startswith("runner-up")), key=lambda item: gainlib.bandwidth_of(item[1].gains, model)[0], default=None)
    wn_pick = gainlib.bandwidth_of(tuned.gains, model)[0] if not kept else math.nan
    if lower is not None:
        wn_lower, toward = gainlib.bandwidth_of(lower[1].gains, model)[0], "the runner-up"
    else:
        # WHY the next softer level the refine played when no runner-up passed (the lever under its second description, held-out seed 4):
        # with gravity's spring the grid's softer levels sit lower in kp (kp = J wn^2 - k), the 0.8 x ceiling level stopped 37.5 mrad
        # against as found's 35.5, and a pick refused only for saturation 2.1 % (cost 1.17) came back as found (cost 2.00). A refused level
        # is only the bracket's lower end: every probe passes the refine's gates on the evaluation tapes before it plays held-out
        softer = [row["wn"] for row in candidates if row["pass"] != "as found" and math.isfinite(row["wn"]) and row["wn"] < wn_pick * (1.0 - 1e-6)]
        wn_lower, toward = (max(softer), "the next softer level the refine played") if softer else (math.nan, "")
    if pick_why and all(reason.startswith("saturates") for reason in pick_why) and math.isfinite(wn_lower):
        # WHY bisect at verify (the lever under its first description): the pick at the linear-range ceiling, wn 15.7, saturated 2.7 % of
        # its held-out rows against the 2 % gate, and the runner-up a whole RUNNER_UP_STEP level down (wn 11.4) was what came back. The
        # gate stays; wn is bisected between the passing runner-up and the refused pick, at the pick's damping. Each probe goes through the
        # search's gates on the evaluation tapes first, and only an admissible one plays the held-out tapes, as its final check.
        # BIAS (said so in the note): held-out decides which way each step goes, so the delivered probe passed the saturation gate by
        # selection - its held-out saturation is the best of a few tries near the gate, not an independent estimate
        low, high = wn_lower, wn_pick
        zeta_pick = gainlib.bandwidth_of(tuned.gains, model)[1]
        best_probe = None
        for _ in range(SATURATION_BISECT_STEPS):
            wn = math.sqrt(low * high)
            gains, zeta_effective = at(wn, zeta_pick)
            probe = Controller(gains, ff, label=f"saturation bisection wn {wn:.3g} zeta {zeta_effective:.2f}")
            run_pass("saturation", [probe])
            row = next((row for row in reversed(candidates) if row["controller"].gains == gains), None)
            ok = row is not None and not row["rejected"]
            if ok:
                (result, traces), = evaluate(plant, [probe], held_out, objective.repeats)
                ok = final_check(probe, result, traces)
            if ok:
                low, best_probe = wn, passing[-1]
            else:
                high = wn
        if best_probe is not None:
            # only the highest passing probe stays in the running; the lower ones were steps on the way
            passing[:] = [item for item in passing if not item[1].label.startswith("saturation bisection") or item is best_probe]
            note(f"The pick saturated on held-out tapes; bisected wn down from {wn_pick:.3g} toward {toward} "
                 f"({wn_lower:.3g}) and kept {best_probe[1].label}, the highest that passed. Held-out steered "
                 "the bisection, so that probe's held-out saturation passed by selection, not as an independent check.")
    if refused:
        note("Refused on held-out tapes: " + " | ".join(refused) + ".")
    if passing:
        _, chosen, after, after_traces = min(passing, key=lambda item: item[0])
        start = next((item for item in passing if item[1].label == "analytic start"), None)
        if start is not None and chosen is not start[1] and item_cost(chosen, passing) > (1.0 - objective.min_improvement) * start[0]:
            # WHY the start is the incumbent (the simulated hands): a pick 5 % better than the analytic start on one
            # joint's held-out tapes was 5-12 % worse once every finger moved - noise-level evidence must not move the gains
            # off a principled starting point, as it may not move them off the as-found ones (the same >= min_improvement rule)
            _, chosen, after, after_traces = start
        if not kept and chosen is fallback:
            note(f"On held-out tapes the as-found gains with the integrator off (cost {cost(after, before, objective):.3g}) beat the search's pick: took them.")
        elif not kept and chosen is not tuned and chosen.label.startswith(("runner-up", "saturation bisection")):
            note(f"On held-out tapes the search's pick was refused or beaten; delivered the {chosen.label} (cost {cost(after, before, objective):.3g}).")
        elif not kept and chosen is not tuned:
            pick_refused = any(item.startswith("tuned:") for item in refused)
            note(f"On held-out tapes the search's pick ({'refused' if pick_refused else f'cost {cost(played[1][0], before, objective):.3g}'}) was not "
                 f"{100 * objective.min_improvement:.0f} % better than the analytic start (cost {cost(after, before, objective):.3g}): kept the analytic start.")
        elif kept and chosen is not fallback:
            note(f"The search kept the as-found gains, but the analytic start beat them on held-out tapes (cost {cost(after, before, objective):.2f} vs 1): took it.")
        tuned, kept = chosen, chosen is fallback
    else:
        if not kept:
            note(f"The pick did not generalize to held-out tapes (cost {cost(played[1][0], before, objective):.2f} vs {cost(before, before, objective):.2f}, or refused): "
                 "kept the as-found gains.")
        tuned, kept = fallback, True
        if fallback is baseline:
            after, after_traces = before, before_traces
        else:
            after, after_traces = next((result, traces) for controller, (result, traces) in zip(finals, played[1:]) if controller is fallback)
            note("The as-found gains integrate; a tune outputs PD only, so the as-found kp and kd come back with the integrator off "
                 "(ilimit 0) and 'after' is that controller's own held-out run.")
    log(f"  before: stop p90 {before.stop_p90_mrad:.3g} mrad, tracking {before.tracking_rms_mrad:.3g} mrad")
    log(f"  after:  stop p90 {after.stop_p90_mrad:.3g} mrad, tracking {after.tracking_rms_mrad:.3g} mrad")

    wn_tuned, zeta_tuned = gainlib.bandwidth_of(tuned.gains, model)
    wn_deploy = max([wn_max] + [ceiling_at(zeta) for zeta in zetas])  # the highest any damping in the band allows
    verdict = gainlib.friction_verdict(model, baseline.gains, servo, allocation_mrad=objective.stop_allocation_mrad,
                                       kp_ceiling=max(0.0, model.inertia_kg_m2 * wn_deploy**2 - model.stiffness_nm_rad))  # fmt: skip
    verdict.update(
        kept_as_found=kept,
        wn_as_found=wn_found,
        zeta_as_found=zeta_found,
        wn_onset=wn_onset,
        wn_max=wn_deploy,  # the arm check's ceiling: the highest any damping in the band allows
        kd_ceiling=kd_cap,
        linear_range_budget=kp_linear,
        stability_bounds_applied=stated_loop is not None,  # the gain margin and one encoder count need the board's stated loop
        structural_hz=structural_hz,
        structural_source=structural_source,
        sweep_stop=sweep_stop,
        torque_delay_ms=1e3 * delay,
        delay_calibration=delay_how,
        ringing_threshold_mrad=ringing_mrad,
        chatter_limit_nm=chatter_nm,
        wn_tuned=wn_tuned,
        zeta_tuned=zeta_tuned,
        meets_allocation=(after.stop_p90_mrad <= objective.stop_allocation_mrad) if objective.stop_allocation_mrad else None,
        met_allocation_before=(before.stop_p90_mrad <= objective.stop_allocation_mrad) if objective.stop_allocation_mrad else None,
    )
    delivered_label = "kept the as-found gains" if kept else ("delivered the search's pick" if tuned.label == "tuned" else f"delivered the {tuned.label}")
    record.record("verify", name, "result", delivered_label, gains=tuned.gains, tapes=held_out, score=after,
                  data={"before": asdict(before), "cost_before": cost(before, before, objective), "cost_after": cost(after, before, objective), "kept": kept},
                  traces=after_traces if after_traces is not before_traces else ())  # fmt: skip
    tuning = Tuning(gains={name: tuned.gains}, before={name: before}, after={name: after}, ideal=None, log=record, models={name: model},
                    verdicts={name: verdict}, notes=notes)  # fmt: skip
    if oracle:
        from .oracle import fill_ideal

        fill_ideal(tuning, servo, plant, objective, feedforward=ff, tapes=held_out, ringing_mrad=ringing_mrad, chatter_nm=chatter_nm, reference=before,
                   tuned_score=after, log=log)
    record.record("tune", name, "done", f"{name}: kp {tuned.gains.kp:.4g} kd {tuned.gains.kd:.4g}" + (" (as found)" if kept else ""), gains=tuned.gains,
                  data={"kept": kept, "wn": wn_tuned, "zeta": zeta_tuned})  # fmt: skip
    return tuning


def plan_seconds(servo: Servo, objective: Objective | None = None) -> dict[str, float]:
    """Upper-bound motion time per stage (what a dry run reports before anything moves; a sim's oracle search is not counted)."""

    objective = objective or Objective()
    evaluation = sum(tapes.duration_s(tape) for tape in tapes.evaluation(servo, seed=0))
    gains_count = 5 * 3  # wn levels (as found, 0.6 / 0.8 / 1.0 of the ceiling, the seed's) x three dampings
    return {
        "identify": sum(tapes.duration_s(tape) for tape in tapes.identification(servo)),
        "hold": sum(tapes.duration_s(tape) for tape in held_probe_tapes(servo)),
        "sweep (worst case)": SWEEP_MAX_RUNGS * tapes.duration_s(tapes.steps(servo)),
        "refine": objective.repeats * evaluation * (1 + 1 + gains_count),
        "verify": objective.repeats * evaluation * 3,
    }
