"""``tune(servo, plant)``: identify the joint, find where it starts to ring, search gains x feed-forward on the gates, and
prove the pick on tapes it was not chosen on.

The pipeline: closed-form starting gains from an identified dynamics model, Ziegler-Nichols' "turn it up until it oscillates, then back
off" done automatically and safely (one guarded rung at a time, stop at the first sign of ringing), then an optimization
whose objective is the acceptance gates rather than a hand-picked metric.

1. identify   ~60 s of excitation at the as-found gains -> J, b, tau_c, gravity (``identify.identify``).
2. sweep      steps at rising bandwidth wn (kp = J wn^2, kd from zeta) until a hold rings, the response overshoots like
              zeta < 0.35, or the gain guard is reached. Deploy at most wn_onset / sqrt(gain_margin) (kp halved: 6 dB).
3. refine     three coordinate passes on the evaluation tapes: feed-forward at the as-found gains, then a (wn, zeta) grid
              at the best feed-forward, then feed-forward again at the best gains. "FB only vs FF + FB" is one of the
              candidates, so it is a per-actuator result, never a hand decision.
4. verify     the as-found controller and the pick on HELD-OUT tapes (another seed): the before/after the report shows.
              A pick that does not beat the as-found controller there by ``min_improvement`` is not taken.

Every candidate must be admissible: complete (no runner abort), no ringing, saturation and chatter within limits,
tracking at most ``tracking_slack`` x the as-found controller's, and a stop p90 no worse than both its allocation and the
as-found controller's. Among those the cost is stop p90 and tracking RMS, each relative to the as-found controller.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Any

from . import gains as gainlib
from . import tapes
from .identify import calibrate_delay, identify
from .plant import run_many
from .score import damping_from_overshoot, hold_noise_mrad, score
from .types import Controller, Feedforward, Gains, Goal, Plant, PlantModel, Score, Servo, Tape, Trace, TuneResult

FEEDFORWARD_TERMS = frozenset({"coulomb", "viscous", "inertia", "gravity"})
SWEEP_STEP = 1.2
SWEEP_MAX_RUNGS = 14
# WHY 4: a well-damped step crosses its target at most twice (the velocity-command zero's overshoot and back); four crossings
# are two full cycles that outlived the 5 % deadband - a loop on its way to oscillating
SWEEP_MAX_CROSSINGS = 4
RINGING_FLOOR_MRAD = 0.05
MAX_IDENT_WN_DT = 0.5
IDENT_SOFTENINGS = 2  # at most this many softer re-identifications
DELAY_KD_SCALES = (0.6, 1.6)  # the same chirp at a 2.7x kd ratio: a clean test of the state/torque delay
STOP_FLOOR_MRAD = 0.05
# WHY 2 (a real geared joint): its torque chatter went 49 -> 133 mN.m on a 1.2x kd step (2.25x more than kd explains) with
# quiet holds - a buzz you would hear, possibly a gearbox resonance starting; on hardware that is treated as a limit, not noise
CHATTER_GROWTH = 2.0
TRACKING_FLOOR_MRAD = 0.05

Log = Callable[[str], None]


def _quiet(_: str) -> None:
    pass


def feedforward_terms(plant: Plant) -> frozenset[str]:
    """What the plant can send: a runner may send only a Coulomb tanh; a sim or a host controller sends all four."""

    return frozenset(getattr(plant, "feedforward_terms", FEEDFORWARD_TERMS))


def feedforward_candidates(model: PlantModel, goal: Goal, terms: frozenset[str]) -> list[Feedforward]:
    out = [Feedforward()]
    if not goal.feedforward:
        return out
    for fraction in goal.coulomb_fractions:
        ff = model.feedforward(fraction, viscous="viscous" in terms, inertia="inertia" in terms, gravity="gravity" in terms)
        if "coulomb" not in terms:
            ff = replace(ff, coulomb_nm=0.0)
        if not ff.is_zero and ff not in out:
            out.append(ff)
    return out


def describe(ff: Feedforward, model: PlantModel) -> str:
    if ff.is_zero:
        return "FB only"
    parts = []
    if ff.coulomb_nm:
        parts.append(f"Coulomb x{ff.coulomb_nm / model.coulomb_nm:.2g}" if model.coulomb_nm else f"Coulomb {ff.coulomb_nm:.3g} N.m")
    parts += [name for name, value in (("viscous", ff.viscous_nm_s_rad), ("inertia", ff.inertia_kg_m2)) if value]
    if ff.gravity_sin_nm or ff.gravity_cos_nm:
        parts.append("gravity")
    if ff.ripple_cos_nm or ff.ripple_sin_nm:
        parts.append("cogging")
    if ff.hold_coulomb_nm:
        parts.append(f"hold {ff.hold_coulomb_nm:.3g} N.m")
    return "FF (" + ", ".join(parts) + ") + FB"


def cost(candidate: Score, reference: Score, goal: Goal) -> float:
    """Stop p90 and tracking RMS, each over the reference's - but never over less than a floor.

    WHY floors (a near-frictionless quasi-direct drive in sim): with stops of a few tenths of a mrad, noise-level differences read
    as 50 % wins and a useless 2.5 mN.m feed-forward got picked. A stop at 10 % of its allocation is as good as any smaller one.
    """

    stop_floor = max(reference.stop_p90_mrad, 0.1 * (goal.stop_allocation_mrad or 0.0), STOP_FLOOR_MRAD)
    tracking_floor = max(reference.tracking_rms_mrad, TRACKING_FLOOR_MRAD)
    return goal.stop_weight * candidate.stop_p90_mrad / stop_floor + goal.tracking_weight * candidate.tracking_rms_mrad / tracking_floor


def stop_ceiling_mrad(reference: Score, goal: Goal) -> float:
    """The worst stop p90 a pick may end at: the goal's allocation where it states one (or the reference's, if that is already worse),
    else no worse than the reference - never held below STOP_FLOOR_MRAD, the floor the cost already uses.

    WHY the floor only without an allocation: without it a frictionless joint's 3x-better tracking is refused for stopping at
    0.008 instead of 0.0065 mrad; applied over an explicit 0.02 mrad allocation it would let a stop regress 4x and double the
    allocation.
    """

    if goal.stop_allocation_mrad:
        return max(goal.stop_allocation_mrad, reference.stop_p90_mrad)
    return max(reference.stop_p90_mrad, STOP_FLOOR_MRAD)


def rejections(candidate: Score, reference: Score, goal: Goal, *, ringing_mrad: float, chatter_nm: float) -> list[str]:
    reasons = []
    if not candidate.complete:
        reasons.append("aborted")
    if not (candidate.stops and math.isfinite(candidate.stop_p90_mrad) and math.isfinite(candidate.tracking_rms_mrad)):
        # WHY: a run with no stops scores stop p90 NaN, and NaN passes every comparison below - no evidence, no pass
        reasons.append("no stop evidence")
    if candidate.ringing_mrad > ringing_mrad:
        reasons.append(f"rings {candidate.ringing_mrad:.3g} > {ringing_mrad:.3g} mrad")
    if candidate.saturation > max(goal.max_saturation, 1.1 * reference.saturation):
        reasons.append(f"saturates {100 * candidate.saturation:.1f} %")
    if candidate.chatter_nm > chatter_nm:
        reasons.append(f"chatter {1e3 * candidate.chatter_nm:.3g} mN.m")
    if candidate.tracking_rms_mrad > goal.tracking_slack * reference.tracking_rms_mrad:
        reasons.append(f"tracks {candidate.tracking_rms_mrad / reference.tracking_rms_mrad:.2f}x worse")
    stop_ceiling = stop_ceiling_mrad(reference, goal)
    if candidate.stop_p90_mrad > stop_ceiling * (1 + 1e-9):
        reasons.append(f"stop p90 {candidate.stop_p90_mrad:.3g} > {stop_ceiling:.3g} mrad")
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
    plant: Plant, servo: Servo, model: PlantModel, goal: Goal, *, wn_start: float, ringing_mrad: float, chatter_nm: float, log: Log = _quiet
) -> tuple[list[dict[str, Any]], float | None, str]:
    """Raise wn one guarded rung at a time on the step tape until the first sign of ringing (or the guard).

    Returns (rows, wn of the first ringing rung or None, why the sweep stopped). If the starting rung already rings the
    sweep walks DOWN instead, so a joint delivered with oscillating factory gains is also handled.
    """

    zeta = goal.damping_ratio
    step_tape = tapes.within_torque(tapes.steps(servo), servo, model)
    ceiling, floor = gainlib.wn_ceiling(model, servo), gainlib.wn_floor(model, servo)
    rows: list[dict[str, Any]] = []

    def rung(wn: float) -> dict[str, Any]:
        gains, zeta_effective = gainlib.guarded(model, servo, wn=wn, zeta=zeta)
        controller = Controller(gains, label=f"sweep wn {wn:.3g}")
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
               "complete": result.complete, "rings": ringing, "why": why, "score": result, "traces": traces}
        rows.append(row)
        log(f"  sweep wn {wn:7.2f} rad/s  kp {controller.gains.kp:8.4g}  kd {controller.gains.kd:8.4g}  ringing {result.ringing_mrad:6.3f} mrad  "
            f"overshoot {100 * result.overshoot:5.1f} %  crossings {result.crossings}  chatter {1e3 * result.chatter_nm:.3g} mN.m  zeta {zeta_effective:.2f}"
            f"{'  STOP: ' + ', '.join(why) if ringing else ''}")
        return row

    wn = min(max(wn_start, floor), ceiling)
    if rung(wn)["rings"]:
        while wn / SWEEP_STEP >= floor * (1 - 1e-9) and len(rows) < SWEEP_MAX_RUNGS:
            wn /= SWEEP_STEP
            if not rung(wn)["rings"]:
                return rows, wn * SWEEP_STEP, "rang at the start; walked down to the first quiet rung"
        return rows, wn, "rings even at the gain guard's floor"
    while len(rows) < SWEEP_MAX_RUNGS:
        if wn >= ceiling * (1 - 1e-9):
            return rows, None, "reached the gain guard without ringing"
        wn = min(wn * SWEEP_STEP, ceiling)
        if rung(wn)["rings"]:
            return rows, wn, "first ringing rung"
    return rows, None, f"no ringing in {SWEEP_MAX_RUNGS} rungs"


def identification_scale(servo: Servo, model: PlantModel, gains: Gains | None = None) -> float:
    """Gain scale (kp and kd alike) of ``gains`` (default the as-found ones) at which to identify: 1 unless the loop is too fast
    for the command rate to see.

    Lowest it goes: the gain guard's floor (relative to the as-found gains), and never so soft that gravity would sag the joint a
    quarter of its travel.
    """

    gains = gains or servo.gains
    wn, _ = gainlib.bandwidth_of(gains, model)
    wn_dt = wn / servo.command_rate_hz
    if wn_dt <= MAX_IDENT_WN_DT or gains.kp <= 0:
        return 1.0
    floor = servo.envelope.gain_scale_range[0] * servo.gains.kp / gains.kp
    sag_floor = model.gravity_nm / (0.25 * servo.envelope.travel_rad * gains.kp)
    return min(1.0, max((MAX_IDENT_WN_DT / wn_dt) ** 2, floor, sag_floor))


def item_cost(controller: Controller, passing: Sequence[tuple[float, Controller, Score, Sequence[Trace]]]) -> float:
    return next(item[0] for item in passing if item[1] is controller)


def gainlib_seed(seed: Controller | None, servo: Servo, log: Log, terms: frozenset[str] = FEEDFORWARD_TERMS) -> Controller | None:
    """The seed with its gains held inside the servo's guard (an analytic point may ask for more than a session may try) and its
    feed-forward cut to the terms the plant can send (a runner may send Coulomb only; a model's seed carries all four)."""

    if seed is None:
        return None
    clipped = gainlib.clip(seed.gains, servo)
    if clipped != seed.gains:
        log(f"  analytic seed kp {seed.gains.kp:.4g} kd {seed.gains.kd:.4g} clipped to the guard: kp {clipped.kp:.4g} kd {clipped.kd:.4g}")
    ff = seed.feedforward
    sendable = replace(ff, coulomb_nm=ff.coulomb_nm if "coulomb" in terms else 0.0, viscous_nm_s_rad=ff.viscous_nm_s_rad if "viscous" in terms else 0.0,
                       inertia_kg_m2=ff.inertia_kg_m2 if "inertia" in terms else 0.0,
                       gravity_sin_nm=ff.gravity_sin_nm if "gravity" in terms else 0.0, gravity_cos_nm=ff.gravity_cos_nm if "gravity" in terms else 0.0)
    if sendable != ff:
        log(f"  analytic seed feed-forward cut to what the plant sends ({', '.join(sorted(terms))})")
    return replace(seed, gains=clipped, feedforward=sendable)


def chatter_is_noise(rows: Sequence[dict[str, Any]]) -> bool:
    """True when the sweep stopped on chatter alone AND that chatter grew like noise through kd.

    WHY the growth test: a kd buzz scales with kd (~1.2x per rung); an instability above the rows' Nyquist rate shows up as
    chatter too, but jumps - the delayed-joint oracle went from 6e-6 to 1.9 N.m in one rung. Within CHATTER_GROWTH x the kd ratio is noise.
    """

    stops = [index for index, row in enumerate(rows) if row["rings"]]
    if not stops or rows[stops[0]]["why"] != ["chatter"] or stops[0] == 0:
        return False
    stop, previous = rows[stops[0]], rows[stops[0] - 1]
    if previous["chatter_nm"] <= 0 or previous["kd"] <= 0:
        return False
    return stop["chatter_nm"] / previous["chatter_nm"] <= CHATTER_GROWTH * stop["kd"] / previous["kd"]


def tune(servo: Servo, plant: Plant, goal: Goal | None = None, *, log: Log = _quiet, held_out_seed: int = 1, seed: Controller | None = None) -> TuneResult:
    """Tune one joint. ``seed``: a starting controller (``analytic.analytic_controller``'s closed form from the robot model) - the
    sweep starts at its bandwidth and pass 1 tries its gains and feed-forward; the before/after stays against the as-found one."""

    goal = goal or Goal()
    baseline = servo.as_found
    notes: list[str] = []
    terms = feedforward_terms(plant)

    log(f"{servo.name}: identify ({sum(tapes.duration_s(tape) for tape in tapes.identification(servo)):.0f} s of excitation at the as-found gains)")
    sample_phase = float(getattr(plant, "torque_sample_phase", 0.5))
    delay = float(getattr(plant, "torque_delay_s", 0.0))
    ident_traces = run_many(plant, [(tape, baseline) for tape in tapes.identification(servo)])
    # WHY calibrate a delay per joint (a real geared joint): J read from torque falls as kd rises unless the state/torque
    # delay is modelled; the same chirp at two kd values (kp alike) is the measurement - kd-independence is the criterion
    chirp = next(tape for tape in tapes.identification(servo) if tape.kind == "chirp")
    low, high = servo.envelope.gain_scale_range
    soft_kd, stiff_kd = max(low, DELAY_KD_SCALES[0]), min(high, DELAY_KD_SCALES[1])
    # WHY an anchor before each chirp: a chirp plays around wherever the joint is, and a geared servo walked ~41 mrad per relative
    # repeat; a no-motion waypoint tape first moves it to the absolute origin
    anchor = Tape("origin anchor", "waypoints", legs=((0.0, 0.3, 0.3),), motion_class="anchor")
    probes = [(chirp, Controller(baseline.gains.scaled(1.0, scale), label=f"delay probe kd x{scale:g}")) for scale in (soft_kd, stiff_kd)]
    jobs = [job for probe in probes for job in ([(anchor, baseline)] if servo.envelope.origin_rad is not None else []) + [probe]]
    played = run_many(plant, jobs)
    soft, stiff = [trace for trace in played if trace.tape == chirp]  # by value: a process pool hands back copies
    delay, delay_how = calibrate_delay([soft], [stiff], sample_phase=sample_phase, prior_s=delay, linear=servo.linear)
    log(f"  state/torque delay {1e3 * delay:.2f} ms ({delay_how})")
    # the two probes measure delta only: at full kp they carry the fast-loop bias the softer re-identification below avoids
    model = identify(ident_traces, priors=servo.priors, sample_phase=sample_phase, torque_delay_s=delay, linear=servo.linear)
    log(f"  J {model.inertia_kg_m2:.4g} kg.m2  b {model.viscous_nm_s_rad:.3g}  tau_c {model.coulomb_nm:.3g} N.m  gravity {model.gravity_nm:.3g} N.m  "
        f"[{model.source}, cond {model.condition:.0f}, {model.rows} rows]")
    seed = gainlib_seed(seed, servo, log, terms)
    ident_gains = baseline.gains
    if seed is not None and model.source.startswith("prior"):
        # WHY (the simulated hands): factory gains inside the friction band never move a finger, so the excitation gives no
        # rows and the fit falls back to priors; the analytic seed's gains do move it - identify there instead
        log(f"  identification refused at the as-found gains ({model.source}); identify again at the analytic seed's gains")
        ident_traces = run_many(plant, [(tape, Controller(seed.gains, label="identification at the analytic seed")) for tape in tapes.identification(servo)])
        model = identify(ident_traces, priors=servo.priors, sample_phase=sample_phase, torque_delay_s=delay, linear=servo.linear)
        model = replace(model, source=f"{model.source}, at the analytic seed's gains")
        ident_gains = seed.gains
        log(f"  J {model.inertia_kg_m2:.4g}  b {model.viscous_nm_s_rad:.3g}  tau_c {model.coulomb_nm:.3g}  gravity {model.gravity_nm:.3g}  [{model.source}]")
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
        probe = Controller(probe_gains, label=f"identification probe x{probe_scale:.2f}")
        softer_traces = run_many(plant, [(tape, probe) for tape in tapes.identification(servo)])
        softer = identify(softer_traces, priors=servo.priors, sample_phase=sample_phase, torque_delay_s=delay, linear=servo.linear)
        if softer.source.startswith("prior") and not model.source.startswith("prior"):
            notes.append(f"A softer identification probe (x{probe_scale:.2f}) did not move the joint; J comes from wn.dt above {MAX_IDENT_WN_DT} and may read high.")
            break
        total = probe_gains.kp / start_gains.kp
        model, ident_traces, ident_gains = replace(softer, source=f"{softer.source}, at {total:.2g}x {start_name} gains"), softer_traces, probe_gains
        log(f"  J {model.inertia_kg_m2:.4g} kg.m2  b {model.viscous_nm_s_rad:.3g}  tau_c {model.coulomb_nm:.3g} N.m  gravity {model.gravity_nm:.3g} N.m  "
            f"[{model.source}, cond {model.condition:.0f}, {model.rows} rows]")
    wn_found, zeta_found = gainlib.bandwidth_of(baseline.gains, model)
    log(f"  as found: wn {wn_found:.3g} rad/s, zeta {zeta_found:.2f}")

    ringing_mrad = goal.ringing_mrad or max(3.0 * hold_noise_mrad(ident_traces), RINGING_FLOOR_MRAD)
    torque_cap = min(servo.envelope.max_torque_nm, servo.torque_limit_nm)
    eval_tapes = [tapes.within_torque(tape, servo, model) for tape in tapes.evaluation(servo, seed=0)]
    held_out = [tapes.within_torque(tape, servo, model) for tape in tapes.evaluation(servo, seed=held_out_seed)]
    eased = [tape.name for tape, original in zip(eval_tapes + held_out, tapes.evaluation(servo, seed=0) + tapes.evaluation(servo, seed=held_out_seed)) if tape != original]
    if eased:
        notes.append(f"Eased to what the joint can follow on 80 % of its cap: {', '.join(eased)}.")

    (reference, reference_traces), = evaluate(plant, [baseline], eval_tapes, goal.repeats)
    chatter_nm = max(goal.max_chatter_fraction * torque_cap, 1.5 * reference.chatter_nm)
    ringing_mrad = max(ringing_mrad, 1.5 * reference.ringing_mrad) if goal.ringing_mrad is None else ringing_mrad
    ringing_mrad = min(ringing_mrad, goal.ringing_cap_mrad)
    log(f"  as found on the evaluation tapes: stop p90 {reference.stop_p90_mrad:.3g} mrad, tracking {reference.tracking_rms_mrad:.3g} mrad; "
        f"ringing threshold {ringing_mrad:.3g} mrad")

    log(f"{servo.name}: bandwidth sweep at zeta {goal.damping_ratio}")
    wn_seed = gainlib.bandwidth_of(seed.gains, model)[0] if seed else None
    sweep_rows, wn_onset, sweep_stop = sweep(plant, servo, model, goal, wn_start=wn_seed or wn_found, ringing_mrad=ringing_mrad, chatter_nm=chatter_nm, log=log)
    ceiling = gainlib.wn_ceiling(model, servo)
    # WHY from the last QUIET rung, not the first ringing one (the delayed-joint oracle): at ~100 Hz rows a
    # 30-60 Hz instability is only seen once it has started, one rung past the true limit; halving kp from the rung before it
    # keeps the deployed gain margin >= gain_margin against the real boundary
    quiet = [row["wn"] for row in sweep_rows if not row["rings"] and (wn_onset is None or row["wn"] < wn_onset)]
    wn_quiet = max(quiet) if quiet else (wn_onset or ceiling) / SWEEP_STEP
    # WHY no margin when only the torque chattered (a real geared joint at 2x kd): chatter is a noise limit (the kd buzz), not
    # an approach to instability; the last quiet rung is itself the limit, and halving kp below it threw away the as-found gains
    noise_only = bool(wn_onset) and chatter_is_noise(sweep_rows)
    wn_max = min(wn_quiet / (1.0 if noise_only else math.sqrt(goal.gain_margin)), ceiling) if wn_onset else ceiling
    if noise_only:
        notes.append(f"The sweep stopped on torque chatter (the kd buzz), not ringing: gains capped at the last quiet rung, wn {wn_quiet:.3g} rad/s.")
    log(f"  {sweep_stop}; deploy wn <= {wn_max:.3g} rad/s")
    if wn_onset is None:
        notes.append(f"No ringing up to the gain guard ({servo.envelope.gain_scale_range[1]:g}x the as-found gains): the stability limit lies beyond "
                     "it, so a second session after writing these gains could go further.")

    candidates: list[dict[str, Any]] = []

    def above_ceiling(controller: Controller) -> list[str]:
        """WHY: the grid is clamped to the sweep's deploy ceiling, but an analytic seed is not - a seed from a description that said
        2x the true inertia came back at wn 162 over a measured ceiling of 115. Only as found is exempt."""

        wn = controller.gains.natural_frequency(model.inertia_kg_m2)
        same_as_found = (controller.gains, controller.feedforward) == (baseline.gains, baseline.feedforward)
        return [] if same_as_found or wn <= wn_max * (1.0 + 1e-6) else [f"above the sweep's deploy ceiling (wn {wn:.3g} > {wn_max:.3g} rad/s)"]

    def run_pass(name: str, controllers: list[Controller]) -> None:
        seen = {(row["controller"].gains, row["controller"].feedforward) for row in candidates}
        fresh = [controller for controller in controllers if (controller.gains, controller.feedforward) not in seen]
        for controller, (result, traces) in zip(fresh, evaluate(plant, fresh, eval_tapes, goal.repeats)):
            reasons = rejections(result, reference, goal, ringing_mrad=ringing_mrad, chatter_nm=chatter_nm) + above_ceiling(controller)
            row = {"pass": name, "controller": controller, "score": result, "cost": cost(result, reference, goal), "rejected": reasons,
                   "wn": controller.gains.natural_frequency(model.inertia_kg_m2), "zeta": controller.gains.damping_ratio(model.inertia_kg_m2, model.viscous_nm_s_rad)}
            candidates.append(row)
            log(f"  {name:<12} {controller.label:<44} stop p90 {result.stop_p90_mrad:7.3g}  tracking {result.tracking_rms_mrad:7.3g}  cost {row['cost']:5.2f}"
                f"{'  REJECTED: ' + '; '.join(reasons) if reasons else ''}")

    def best() -> dict[str, Any]:
        usable = [row for row in candidates if not row["rejected"]]
        return min(usable, key=lambda row: row["cost"]) if usable else baseline_row

    candidates.append(baseline_row := {"pass": "as found", "controller": baseline, "score": reference, "cost": cost(reference, reference, goal), "rejected": [],
                                       "wn": wn_found, "zeta": zeta_found})
    ff_options = feedforward_candidates(model, goal, terms)

    log(f"{servo.name}: pass 1, feed-forward at the as-found gains")
    run_pass("feedforward", [Controller(baseline.gains, ff, label=f"as-found gains, {describe(ff, model)}") for ff in ff_options])
    if seed:
        run_pass("analytic", [replace(seed, label="analytic seed")] + [Controller(seed.gains, ff, label=f"analytic gains, {describe(ff, model)}") for ff in ff_options])

    log(f"{servo.name}: pass 2, gains at the best feed-forward")
    ff_best = best()["controller"].feedforward
    floor = gainlib.wn_floor(model, servo)
    levels = sorted({round(min(max(level, floor), wn_max), 6) for level in (wn_found, 0.6 * wn_max, 0.8 * wn_max, wn_max) + ((wn_seed,) if wn_seed else ())})
    zetas = sorted({round(goal.damping_ratio - 0.15, 3), goal.damping_ratio, round(goal.damping_ratio + 0.2, 3)})
    grid, clipped = [], False
    for wn in levels:
        for zeta in zetas:
            gains, zeta_effective = gainlib.guarded(model, servo, wn=wn, zeta=zeta)
            clipped |= zeta_effective < zeta - 1e-3
            if all(gains != controller.gains for controller in grid):
                grid.append(Controller(gains, ff_best, label=f"wn {wn:.3g} zeta {zeta_effective:.2f}, {describe(ff_best, model)}"))
    reachable = max((controller.gains.damping_ratio(model.inertia_kg_m2, model.viscous_nm_s_rad) for controller in grid), default=0.0)
    if clipped and reachable < goal.damping_ratio - 1e-3:
        notes.append(f"kd guard limits damping: at most zeta {reachable:.2f} within "
                     f"{servo.envelope.gain_scale_range[1]:g}x the board's kd (as found zeta {zeta_found:.2f}). Writing a higher kd and re-running would let it reach {goal.damping_ratio}.")
    run_pass("gains", grid)

    gains_best = best()["controller"].gains
    if gains_best != baseline.gains:
        log(f"{servo.name}: pass 3, feed-forward at the best gains")
        run_pass("feedforward 2", [Controller(gains_best, ff, label=f"best gains, {describe(ff, model)}") for ff in ff_options])

    pick = best()
    plain = [row for row in candidates if not row["rejected"] and row["controller"].feedforward.is_zero]
    if not pick["controller"].feedforward.is_zero and plain:
        # WHY prefer feedback alone unless feed-forward clearly wins: a feed-forward is one more model that can drift; on a joint
        # whose friction band is already inside its allocation (the ``qdd`` demo) it buys nothing the gates can see
        simplest = min(plain, key=lambda row: row["cost"])
        if simplest["cost"] <= pick["cost"] * (1.0 + goal.min_improvement):
            notes.append(f"Feed-forward ({describe(pick['controller'].feedforward, model)}) beat feedback alone by < {100 * goal.min_improvement:.0f} %: "
                         "took feedback alone.")
            pick = simplest
    kept = pick is baseline_row or (pick["controller"].gains, pick["controller"].feedforward) == (baseline.gains, baseline.feedforward)
    if not kept and pick["cost"] > (1.0 - goal.min_improvement) * baseline_row["cost"]:
        notes.append(f"Best candidate ({pick['controller'].label}) improved the cost by < {100 * goal.min_improvement:.0f} %: kept the as-found controller.")
        kept = True
    tuned = baseline if kept else replace(pick["controller"], label="tuned")

    log(f"{servo.name}: verify on held-out tapes (seed {held_out_seed})")
    finals = [] if kept else [tuned]
    # WHY the analytic start plays here too: on three simulated finger joints the search's pick ended up to 14 %
    # worse than the analytic point it started from. Tuning must never end below where it began, so the held-out verdict is
    # between the pick AND the start, each held to the same >= min_improvement gate against as found.
    if seed is not None and all((seed.gains, seed.feedforward) != (other.gains, other.feedforward) for other in finals + [baseline]):
        finals.append(replace(seed, label="analytic start"))
    played = evaluate(plant, [baseline] + finals, held_out, goal.repeats)
    before, before_traces = played[0]
    gate = (1.0 - goal.min_improvement) * cost(before, before, goal)
    # WHY every rejection gate again, on held-out: a seed the search had rejected for ringing would come back at verify on cost
    # alone (14 mrad ringing against a 2 mrad limit) - and an aborted, saturated one too; and the deploy ceiling likewise
    passing, refused = [], []
    for controller, (result, traces) in zip(finals, played[1:]):
        reasons = rejections(result, before, goal, ringing_mrad=ringing_mrad, chatter_nm=chatter_nm) + above_ceiling(controller)
        if reasons:
            refused.append(f"{controller.label}: {'; '.join(reasons)}")
        elif cost(result, before, goal) <= gate:
            passing.append((cost(result, before, goal), controller, result, traces))
    if refused:
        notes.append("Refused on held-out tapes: " + " | ".join(refused) + ".")
    if passing:
        _, chosen, after, after_traces = min(passing, key=lambda item: item[0])
        start = next((item for item in passing if item[1].label == "analytic start"), None)
        if start is not None and chosen is not start[1] and item_cost(chosen, passing) > (1.0 - goal.min_improvement) * start[0]:
            # WHY the start is the incumbent (the simulated hands): a pick 5 % better than the analytic start on one
            # joint's held-out tapes was 5-12 % worse once every finger moved - noise-level evidence must not move the controller
            # off a principled starting point, as it may not move it off the as-found one (the same >= min_improvement rule)
            _, chosen, after, after_traces = start
        if not kept and chosen is not tuned:
            notes.append(f"On held-out tapes the search's pick (cost {cost(played[1][0], before, goal):.3g}) was not {100 * goal.min_improvement:.0f} % "
                         f"better than the analytic start (cost {cost(after, before, goal):.3g}): kept the analytic start.")
        elif kept:
            notes.append(f"The search kept the as-found controller, but the analytic start beat it on held-out tapes (cost {cost(after, before, goal):.2f} vs 1): took it.")
        tuned, kept = chosen, False
    else:
        if not kept:
            notes.append(f"The pick did not generalize to held-out tapes (cost {cost(played[1][0], before, goal):.2f} vs {cost(before, before, goal):.2f}, or refused): "
                         "kept the as-found controller.")
        tuned, after, after_traces, kept = baseline, before, before_traces, True
    log(f"  before: stop p90 {before.stop_p90_mrad:.3g} mrad, tracking {before.tracking_rms_mrad:.3g} mrad")
    log(f"  after:  stop p90 {after.stop_p90_mrad:.3g} mrad, tracking {after.tracking_rms_mrad:.3g} mrad")

    verdict = gainlib.friction_verdict(model, baseline.gains, servo, allocation_mrad=goal.stop_allocation_mrad)
    verdict.update(
        feedforward=describe(tuned.feedforward, model),
        feedback_only=tuned.feedforward.is_zero,
        wn_as_found=wn_found,
        zeta_as_found=zeta_found,
        wn_onset=wn_onset,
        wn_max=wn_max,
        sweep_stop=sweep_stop,
        torque_delay_ms=1e3 * delay,
        delay_calibration=delay_how,
        ringing_threshold_mrad=ringing_mrad,
        chatter_limit_nm=chatter_nm,
        wn_tuned=tuned.gains.natural_frequency(model.inertia_kg_m2),
        zeta_tuned=tuned.gains.damping_ratio(model.inertia_kg_m2, model.viscous_nm_s_rad),
        meets_allocation=(after.stop_p90_mrad <= goal.stop_allocation_mrad) if goal.stop_allocation_mrad else None,
        met_allocation_before=(before.stop_p90_mrad <= goal.stop_allocation_mrad) if goal.stop_allocation_mrad else None,
    )
    return TuneResult(
        servo=servo,
        model=model,
        baseline=baseline,
        tuned=tuned,
        before=before,
        after=after,
        sweep=[{key: value for key, value in row.items() if key != "traces"} for row in sweep_rows],
        candidates=candidates,
        verdict=verdict,
        notes=notes,
        traces={"identification": ident_traces, "before": before_traces, "after": after_traces, "reference": reference_traces,
                "sweep": [trace for row in sweep_rows for trace in row["traces"]]},
    )


def plan_seconds(servo: Servo, goal: Goal | None = None) -> dict[str, float]:
    """Upper-bound motion time per stage (what a dry run reports before anything moves)."""

    goal = goal or Goal()
    evaluation = sum(tapes.duration_s(tape) for tape in tapes.evaluation(servo, seed=0))
    ff_count = len(goal.coulomb_fractions) + 1 if goal.feedforward else 1
    gains_count = 4 * 3
    return {
        "identify": sum(tapes.duration_s(tape) for tape in tapes.identification(servo)),
        "sweep (worst case)": SWEEP_MAX_RUNGS * tapes.duration_s(tapes.steps(servo)),
        "refine": goal.repeats * evaluation * (1 + 2 * ff_count + gains_count),
        "verify": goal.repeats * evaluation * 2,
    }
