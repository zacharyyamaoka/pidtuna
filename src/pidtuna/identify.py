"""Identify the joint from motion it already made: tau = J qdd + b qd + tau_c tanh(qd / band) + g_s sin q + g_c cos q.

Batch least squares over the moving, unsaturated rows of any traces (the identification tapes at start-up, or a day of
deployment logs), with block-bootstrap 95 % intervals and a refusal when the motion did not excite a term. ``Rls`` is the
same regressor recursively, for live re-identification.

WHY tau is the requested torque: moteus reports what it asked the current loop for, not a dynamometer reading. On a board
whose torque constant is off, J, b and tau_c come out scaled by the same factor - and so do the gains computed from them,
which is exactly what the board needs (the error cancels in kp = J wn^2 at the board's own torque scale).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import replace

import numpy as np

from .types import PlantModel, Trace, gravity_basis

TERMS = ("inertia_kg_m2", "viscous_nm_s_rad", "coulomb_nm", "gravity_sin_nm", "gravity_cos_nm")
# WHY 0.02 rad/s: below it the Coulomb term's sign is a guess (``Rls`` skips the same rows)
MIN_SPEED_RAD_S = 0.02
CONDITION_LIMIT = 100.0
DERIVATIVE_WINDOW_S = 0.11
SATURATED_FRACTION = 0.98
BOOTSTRAP_BLOCKS = 20
BOOTSTRAP_RESAMPLES = 60


def regressor(q: np.ndarray, qd: np.ndarray, qdd: np.ndarray, band_rad_s: float, linear: bool = False) -> np.ndarray:
    sin_q, cos_q = gravity_basis(q, linear)
    return np.column_stack([qdd, qd, np.tanh(qd / band_rad_s), sin_q, cos_q])


def smooth_derivatives(t: np.ndarray, q: np.ndarray, *, window_s: float = 0.11, order: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """(qd, qdd) by a local polynomial fit over ``window_s`` (Savitzky-Golay on an uneven clock).

    WHY from q, not the reported velocity: differentiating moteus' filtered velocity a second time amplifies its noise.
    WHY a quartic over 110 ms (measured on 100 Hz rows): a quadratic over 70 ms keeps only 90 % of a 5.7 Hz
    chirp's acceleration - and every lost percent reads as extra inertia; the quartic keeps 98.6 % at the same noise.
    """

    # WHY widen at slow rates: a quartic needs order + 2 samples, and 110 ms at 50 Hz holds 5-6 - every row was skipped and qd read 0
    # (a real 50 Hz runner's 300 deg run gave the fit two "moving" rows)
    spacing = float(np.median(np.diff(t))) if len(t) > 1 else 0.0
    half = max(window_s / 2.0, 0.5 * (order + 2) * spacing)
    qd, qdd = np.zeros_like(q), np.zeros_like(q)
    lo = hi = 0
    for index, centre in enumerate(t):
        while t[lo] < centre - half:
            lo += 1
        while hi + 1 < len(t) and t[hi + 1] <= centre + half:
            hi += 1
        dt = t[lo : hi + 1] - centre
        if len(dt) < order + 2:
            continue
        coefficients = np.polyfit(dt, q[lo : hi + 1], order)
        qd[index], qdd[index] = coefficients[-2], 2.0 * coefficients[-3]
    return qd, qdd


def _half_rows(t: np.ndarray) -> int:
    spacing = float(np.median(np.diff(t))) if len(t) > 1 else 0.01
    # the same window smooth_derivatives uses (widened to a quartic's 6 samples at slow rates)
    return max(1, int(math.ceil(max(DERIVATIVE_WINDOW_S / 2.0, 3.0 * spacing) / spacing)))


def interval_mean_torque(trace: Trace, qd: np.ndarray, qdd: np.ndarray, *, sample_phase: float, torque_delay_s: float = 0.0) -> np.ndarray:
    """The torque the joint felt over each command interval, from the one the board reported at a single instant.

    Between commands moteus advances its control position at the commanded velocity, so the PD torque drifts across each
    interval Delta. A reply sampled at fraction ``sample_phase`` of it (0 = right after the new command latched) differs
    from the interval's mean by kp (qd - qd_ref)(p - 1/2) Delta + kp qdd (p^2/2 - 1/6) Delta^2 + kd qdd (p - 1/2) Delta.
    WHY it matters (found in sim): regressing on a latch-time sample reads kd Delta / 2 + kp Delta^2 / 6 as
    inertia - +40 % on a geared servo at 100 Hz rows. 0.5 is the agnostic default (no correction); a sim that logs at the latch is 0.

    ``torque_delay_s`` is the other half: an effective delay delta between the state a row logs and the state its torque was
    computed from, so the closed-loop PD terms leak into the regression as J - kd.delta and b - kp.delta. WHY (a real geared
    joint, chirps at kd x0.6 / x1.6): J fell with kd at every phase; a 3.5-10 ms delta made it flat (J ~0.0075 kg.m2).
    ``calibrate_delay`` measures it per joint.
    """

    t = trace.t
    if len(t) < 2:
        return trace.tau_nm
    delta = np.diff(t, append=t[-1] + (t[-1] - t[-2]))
    kp, kd, p = trace.controller.gains.kp, trace.controller.gains.kd, sample_phase
    latch = kp * (qd - trace.qd_target) * (p - 0.5) * delta + kp * qdd * (p * p / 2 - 1.0 / 6.0) * delta**2 + kd * qdd * (p - 0.5) * delta
    return trace.tau_nm + latch + torque_delay_s * (kp * (qd - trace.qd_target) + kd * qdd)


def rows_of(
    traces: Iterable[Trace], *, band_rad_s: float = 0.01, sample_phase: float = 0.5, torque_delay_s: float = 0.0, linear: bool = False,
    spring_origin: float | None = None, min_speed_rad_s: float = MIN_SPEED_RAD_S,
) -> tuple[np.ndarray, np.ndarray]:
    """Stacked (regressor, torque) over every moving, unsaturated, in-tape row; the feed-forward is part of the torque. ``spring_origin``:
    append a position column (q - origin), the spring term (None: none)."""

    matrix, torque, _ = _rows_with_position(traces, band_rad_s=band_rad_s, sample_phase=sample_phase, torque_delay_s=torque_delay_s,
                                            linear=linear, spring_origin=spring_origin, min_speed_rad_s=min_speed_rad_s)  # fmt: skip
    return matrix, torque


def _rows_with_position(
    traces: Iterable[Trace], *, band_rad_s: float, sample_phase: float, torque_delay_s: float, linear: bool, spring_origin: float | None,
    min_speed_rad_s: float = MIN_SPEED_RAD_S,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``rows_of`` plus each row's position (the interval's midpoint, as the regressor uses it)."""

    blocks, torques, positions = [], [], []
    for trace in traces:
        window = trace.window()
        if len(window.t) < 8:
            continue
        qd, qdd = smooth_derivatives(window.t, window.q, window_s=DERIVATIVE_WINDOW_S)
        # WHY a row is kept only if its whole derivative window is moving (measured): a stick at a reversal is a kink
        # in velocity, and a 110 ms polynomial straddling it smears qdd - on a geared servo that read +44 % inertia and +48 % viscous
        slow = np.abs(qd) < max(min_speed_rad_s, band_rad_s)
        # WHY the centred slice of the full convolution, not mode="same": "same" is max(rows, kernel) long, so a run cut short after
        # 8 rows (a finger sagging past its travel) against a 13-row kernel broke the mask's shape; for longer runs the two are equal
        half = _half_rows(window.t)
        near_slow = np.convolve(slow.astype(float), np.ones(2 * half + 1), mode="full")[half : half + len(slow)] > 0
        keep = ~near_slow & (np.abs(window.tau_nm) < SATURATED_FRACTION * trace.torque_cap_nm)
        keep[:4] = keep[-4:] = False  # the fit's edges have one-sided windows
        torque = interval_mean_torque(window, qd, qdd, sample_phase=sample_phase, torque_delay_s=torque_delay_s)
        # WHY the midpoint: a command interval's mean torque moved the joint over the whole interval, so it pairs with the
        # state at the interval's middle - (1/2 - p) Delta after the sample; at the sample itself b qdd Delta / 2 reads as inertia
        delta = np.diff(window.t, append=window.t[-1] + (window.t[-1] - window.t[-2]))
        middle = window.t + (0.5 - sample_phase) * delta
        q_mid, qd_mid, qdd_mid = (np.interp(middle, window.t, series) for series in (window.q, qd, qdd))
        block = regressor(q_mid[keep], qd_mid[keep], qdd_mid[keep], band_rad_s, linear)
        if spring_origin is not None:
            block = np.column_stack([block, q_mid[keep] - spring_origin])
        blocks.append(block)
        torques.append(torque[keep])
        positions.append(q_mid[keep])
    if not blocks:
        return np.zeros((0, len(TERMS) + (spring_origin is not None))), np.zeros(0), np.zeros(0)
    return np.vstack(blocks), np.concatenate(torques), np.concatenate(positions)


INTERVAL_MIN_GAP = 0.05  # a pool within this share of its nearest tape's own fit is inside the tapes' range


def inertia_interval(pooled: float, per_tape: Sequence[float]) -> tuple[float, float]:
    """(light, heavy) ends of what the inertia may be, from a joint-wide fit and each identification tape's own: the pooled value at both
    ends, unless it lies outside the range of the tapes' own fits (two at least) - then the interval runs from the pool to their median.

    WHY (the simulated hands): the joint-wide fit read a fingertip 28 % light while every tape alone read it 12-52 % heavier than the pool
    - the tapes' different friction and gravity operating points, pooled, trade against the inertia - and another 2 % right while its
    tapes alone read it 26 % heavy. Neither side can be told right from the data, so the tune holds each rule at the end that is worse for
    it: the gain margin at the light end, the damping floor at the heavy end (``tune``). A pool inside the tapes' range is no evidence
    of a bias and stands as a point.
    """

    fits = sorted(value for value in per_tape if value is not None and value > 0)
    # WHY a minimum gap (five_bar J2, hand_3 f0_j0): pools 2.5 % and 2.1 % outside their tapes are fit noise, and the interval they got
    # cost regret 0.139 -> 0.161 and 0.051 -> 0.154; the pooling bias it exists for was 12-52 %
    if len(fits) < 2 or fits[0] * (1.0 - INTERVAL_MIN_GAP) <= pooled <= fits[-1] * (1.0 + INTERVAL_MIN_GAP):
        return pooled, pooled
    median = float(np.median(fits))
    return min(pooled, median), max(pooled, median)


FRICTION_BINS = 8  # equal-count speed bins of the friction the rows carry
FRICTION_BIN_ROWS = 12  # rows each bin needs (fewer rows: the regression's friction stands)
FRICTION_MIN_LINE_BINS = 3  # bins the rising side needs, from the curve's lowest up, to draw the kinetic line through
STRIBECK_MIN_EXCESS = 0.02  # the slowest bin must sit this share of the kinetic Coulomb above that line (and 3 of its own standard errors)


def kinetic_friction(
    traces: Iterable[Trace], model: PlantModel, *, band_rad_s: float = 0.01, sample_phase: float = 0.5, torque_delay_s: float = 0.0,
    spring_origin: float | None = None, min_speed_rad_s: float = MIN_SPEED_RAD_S,
) -> PlantModel:
    """``model`` with its Coulomb and viscous terms read from the rising side of the friction its rows carry, where that friction first
    falls with speed (a Stribeck hump: breakaway fading into the kinetic level); ``model`` itself where the friction only rises.

    The friction each row carries is its torque less the model's inertia, gravity and spring terms, signed by the motion; over
    FRICTION_BINS equal-count speed bins its medians trace the friction-by-speed curve. If the lowest median is not the slowest bin's, the
    kinetic Coulomb and viscous are the line through the medians from that lowest bin up, and stand only if the slowest bin sits clearly
    above that line (STRIBECK_MIN_EXCESS of the Coulomb, and three of its median's standard errors): a hump, not the bins' noise.

    WHY (the lever, against its truth - kinetic 0.6 N.m, breakaway 0.8 fading over 0.25 rad/s, viscous 0.06): the regressor's
    tau_c tanh(qd / band) + b qd is a line, and over the rows' speeds (0.2-1.9 rad/s) the friction they carry falls from 0.653 N.m to
    0.634 at 0.55 rad/s and rises from there - each bin within about 0.01 of the truth's own curve. The line through it read Coulomb 0.647
    (+7.8 %) and viscous 0.006 (-90 %), and the linear-range budget, a small difference (cap - gravity - Coulomb), read 73.8 N.m/rad where
    the truth's is 90.2. Not the slow-row cut's doing (raising it to 0.3 rad/s read 0.627), nor the tanh band's (0.003-0.03: identical):
    the same tune on that truth without its breakaway excess read 0.609. Medians, not rows: eight fast rows of one run sat 0.3 N.m low
    and tipped a row-wise line to 0.636."""

    matrix, torque = rows_of(traces, band_rad_s=band_rad_s, sample_phase=sample_phase, torque_delay_s=torque_delay_s, linear=model.linear,
                             spring_origin=spring_origin, min_speed_rad_s=min_speed_rad_s)  # fmt: skip
    if len(torque) < FRICTION_BINS * FRICTION_BIN_ROWS:
        return model
    qd = matrix[:, 1]
    speed = np.abs(qd)
    known = model.inertia_kg_m2 * matrix[:, 0] + model.gravity_sin_nm * matrix[:, 3] + model.gravity_cos_nm * matrix[:, 4]
    if spring_origin is not None:
        known = known + model.stiffness_nm_rad * matrix[:, len(TERMS)]
    carried = (torque - known) * np.sign(qd)
    edges = np.quantile(speed, np.linspace(0.0, 1.0, FRICTION_BINS + 1))
    bins = [(speed >= low) & (speed <= high) for low, high in zip(edges[:-1], edges[1:])]
    level = np.array([np.median(carried[inside]) for inside in bins])
    at = np.array([np.median(speed[inside]) for inside in bins])
    lowest = int(np.argmin(level))
    if lowest == 0 or FRICTION_BINS - lowest < FRICTION_MIN_LINE_BINS:
        return model
    viscous, coulomb = (float(value) for value in np.polyfit(at[lowest:], level[lowest:], 1))
    excess = float(level[0] - (coulomb + viscous * at[0]))
    noise = 1.2533 * float(np.std(carried[bins[0]])) / math.sqrt(int(bins[0].sum()))  # a median's standard error
    if coulomb <= 0.0 or viscous < 0.0 or excess <= max(STRIBECK_MIN_EXCESS * coulomb, 3.0 * noise):
        return model
    ci95 = {name: interval for name, interval in model.ci95.items() if name not in ("coulomb_nm", "viscous_nm_s_rad")}
    return replace(model, coulomb_nm=coulomb, viscous_nm_s_rad=viscous, ci95=ci95,
                   source=f"{model.source}; kinetic friction above a Stribeck hump (lowest at {at[lowest]:.3g}, slowest bin +{excess:.3g})")


PASS_BINS = 10  # position bins over the passes' span
PASS_MIN_ROWS = 3  # rows each way a bin needs to be paired
PASS_MIN_BINS = 4  # paired bins the gravity fit needs
PASS_MIN_SPAN = 0.5  # share of the passes' span the paired bins must cover
MEASURED_GRAVITY_NOISE = 0.02  # a measured gravity over the reach this close to the fit's is not used


def gravity_from_passes(
    traces: Iterable[Trace], model: PlantModel, *, band_rad_s: float = 0.01, sample_phase: float = 0.5, torque_delay_s: float = 0.0,
    spring_origin: float | None = None, reach: tuple[float, float] | None = None,
) -> PlantModel:
    """``model`` with its gravity terms read from the up and down passes over the same positions, its inertia, viscous and spring kept.

    WHY (the lever under a wrong description): with an inertia feed-forward the joint tracks its tapes closely, so on the chirp and the
    moves alike its acceleration runs nearly collinear with its position; the joint-wide fit then traded inertia against gravity's slope
    and read 4.33 N.m for a 4.0 N.m lever (+4.5 % at the edge of the reach), and the linear-range budget, a small difference
    (cap - gravity - Coulomb), lost 40 %. On a pass up and a pass down through the same bin Coulomb flips sign and cancels in the mean;
    what is left after J qdd and b qd is gravity at that position, measured, not extrapolated. Only the gentler half of the rows (|qdd|
    at most its median) counts, so the inertia's own error leaks in least. The chirp, which plays around the origin, is left out.
    Too few paired bins, or bins over too little of the span: ``model`` unchanged.

    ``reach`` (low, high positions): also measure the largest |gravity| held over it into ``gravity_reach_nm`` - the paired bins, and at
    each end of the reach the fit plus the mean residual of the two bins nearest it (the fit carries the shape out, the bins correct its
    level; carrying the end bins' own slope out instead read the lever 6 % high and a parabola the five-bar's other joint 11 % high). WHY (the five-bar): a closed chain's gravity is not a sinusoid in the
    joint's own angle, and the fit's extrapolation fell 13 % short of what the chain holds at the edge of the reach.
    """

    moves = [trace for trace in traces if trace.tape.kind != "chirp"]
    matrix, torque, q = _rows_with_position(moves, band_rad_s=band_rad_s, sample_phase=sample_phase, torque_delay_s=torque_delay_s,
                                            linear=model.linear, spring_origin=spring_origin)  # fmt: skip
    if len(torque) < PASS_BINS * 2 * PASS_MIN_ROWS:
        return model
    qdd, qd = matrix[:, 0], matrix[:, 1]
    net = torque - model.inertia_kg_m2 * qdd - model.viscous_nm_s_rad * qd
    if spring_origin is not None:
        net = net - model.stiffness_nm_rad * (q - spring_origin)
    gentle = np.abs(qdd) <= np.median(np.abs(qdd))
    edges = np.linspace(q.min(), q.max(), PASS_BINS + 1)
    centres, values, weights = [], [], []
    for low, high in zip(edges[:-1], edges[1:]):
        inside = gentle & (q >= low) & (q <= high)
        up, down = inside & (qd > 0), inside & (qd < 0)
        if up.sum() >= PASS_MIN_ROWS and down.sum() >= PASS_MIN_ROWS:
            centres.append(0.5 * (q[up].mean() + q[down].mean()))
            values.append(0.5 * (net[up].mean() + net[down].mean()))
            weights.append(min(up.sum(), down.sum()))
    span = q.max() - q.min()
    if len(centres) < PASS_MIN_BINS or span <= 0 or (max(centres) - min(centres)) < PASS_MIN_SPAN * span:
        return model
    root = np.sqrt(np.asarray(weights, float))
    values = np.asarray(values) * root
    if model.linear:
        g_sin, g_cos = 0.0, float(np.sum(values * root) / np.sum(root * root))
    else:
        basis = np.column_stack([np.sin(centres), np.cos(centres)]) * root[:, None]
        g_sin, g_cos = (float(value) for value in np.linalg.lstsq(basis, values, rcond=None)[0])
    measured = None
    if reach is not None:
        order = np.argsort(centres)
        x, y = np.asarray(centres)[order], np.asarray(values / root)[order]
        def fit(position: float | np.ndarray) -> float | np.ndarray:
            return g_cos + 0.0 * np.asarray(position) if model.linear else g_sin * np.sin(position) + g_cos * np.cos(position)

        residual = y - fit(x)
        ends = [fit(reach[0]) + residual[:2].mean(), fit(reach[1]) + residual[-2:].mean()]
        measured = float(max(np.max(np.abs(y)), *(abs(end) for end in ends)))
        span = np.linspace(reach[0], reach[1], 201)
        fitted = float(np.max(np.abs(fit(span))))
        # within MEASURED_GRAVITY_NOISE of the fit is the bins' own noise (the lever: +0.5 %, and its budget is a small difference):
        # the measurement overrides the fit only where the fit really falls short (the five-bar: 13 %)
        measured = measured if measured > (1.0 + MEASURED_GRAVITY_NOISE) * fitted else None
    return replace(model, gravity_sin_nm=g_sin, gravity_cos_nm=g_cos, gravity_reach_nm=measured,
                   source=f"{model.source}; gravity from paired passes ({len(centres)} bins)")


def _solve(matrix: np.ndarray, torque: np.ndarray, columns: Sequence[int]) -> tuple[np.ndarray, float, float]:
    sub = matrix[:, columns]
    scale = np.linalg.norm(sub, axis=0)
    scale[scale == 0] = 1.0
    normalized = sub / scale
    condition = float(np.linalg.cond(normalized))
    solution, *_ = np.linalg.lstsq(normalized, torque, rcond=None)
    solution = solution / scale
    full = np.zeros(matrix.shape[1])
    full[list(columns)] = solution
    residual = float(np.sqrt(np.mean((matrix @ full - torque) ** 2)))
    return full, condition, residual


def identify(
    traces: Iterable[Trace],
    *,
    band_rad_s: float = 0.01,
    priors: PlantModel | None = None,
    gravity: bool = True,
    seed: int = 0,
    sample_phase: float = 0.5,
    torque_delay_s: float = 0.0,
    intervals: bool = True,
    linear: bool = False,
    spring: bool = False,
    spring_origin: float = 0.0,
    min_speed_rad_s: float = MIN_SPEED_RAD_S,
) -> PlantModel:
    """The joint's model from traces; refuses (falls back to priors, ``source="prior"``) when the motion cannot tell the terms apart.

    WHY gravity is dropped before refusing: a joint on a vertical axis (the ``qdd`` demo) has no gravity to see, and its
    sin/cos columns are then nearly constant over a small travel - collinear with nothing useful. Dropping them is the
    honest model for that joint; a refusal is for when inertia or friction cannot be separated.

    ``min_speed_rad_s``: a row is used only if its whole derivative window moves faster than this (default MIN_SPEED_RAD_S). WHY a
    caller may raise it (the simulated hands, against the truth): near a reversal a joint's dry friction sticks and the Coulomb term
    cannot carry it - fitted per tape with the TRUE gravity and friction removed, a finger's chirp still read J -62 % to +36 %, and on rows
    faster than 0.3 rad/s -1 % to +18 %.

    ``spring``: fit a spring term k (q - ``spring_origin``) too, into ``stiffness_nm_rad``. WHY (contract amendment 1): on a linear axis
    on a 1000 N/m spring, without it the chirp (qdd = -w^2 q) read the spring as negative inertia - J 1.30 kg against 2.5. A rotary
    joint's gravity about its rest pose is already its sin/cos columns.
    """

    origin = spring_origin if spring else None
    matrix, torque = rows_of(traces, band_rad_s=band_rad_s, sample_phase=sample_phase, torque_delay_s=torque_delay_s, linear=linear, spring_origin=origin,
                             min_speed_rad_s=min_speed_rad_s)  # fmt: skip
    if len(torque) < 50:
        return _prior_or_raise(priors, f"{len(torque)} moving rows (< 50)")
    # WHY drop the sin column on a linear axis: its regressor is all zeros (a constant force lives in the cos column)
    extra = [len(TERMS)] if spring else []
    columns = ([0, 1, 2, 4] if linear else list(range(len(TERMS)))) + extra if gravity else [0, 1, 2] + extra
    solution, condition, residual = _solve(matrix, torque, columns)
    notes = []
    if condition > CONDITION_LIMIT and gravity:
        columns = [0, 1, 2] + extra
        solution, condition, residual = _solve(matrix, torque, columns)
        notes.append("gravity dropped (not excited)")
    if condition > CONDITION_LIMIT or solution[0] <= 0:
        return _prior_or_raise(priors, f"ill-conditioned (cond {condition:.0f}) or J <= 0")
    rng = np.random.default_rng(seed)
    blocks = np.array_split(np.arange(len(torque)), BOOTSTRAP_BLOCKS)
    draws = []
    for _ in range(BOOTSTRAP_RESAMPLES if intervals else 0):
        pick = np.concatenate([blocks[index] for index in rng.integers(0, len(blocks), len(blocks))])
        draws.append(_solve(matrix[pick], torque[pick], columns)[0])
    draws = np.array(draws) if draws else np.zeros((0, len(TERMS) + len(extra)))
    names = TERMS + (("stiffness_nm_rad",) if spring else ())
    draws = draws if len(draws) else np.zeros((0, len(names)))
    ci95 = {} if not len(draws) else {name: (float(np.percentile(draws[:, index], 2.5)), float(np.percentile(draws[:, index], 97.5))) for index, name in enumerate(names) if index in columns}
    inertia, viscous, coulomb, g_sin, g_cos = (float(value) for value in solution[: len(TERMS)])
    stiffness = float(solution[len(TERMS)]) if spring else 0.0
    if stiffness < 0:
        notes.append(f"stiffness {stiffness:.3g} < 0 clipped")
    if viscous < 0:
        notes.append(f"viscous {viscous:.3g} < 0 clipped (a Stribeck drop the tanh cannot hold)")
    return PlantModel(
        inertia_kg_m2=inertia,
        viscous_nm_s_rad=max(0.0, viscous),
        coulomb_nm=max(0.0, coulomb),
        gravity_sin_nm=g_sin,
        gravity_cos_nm=g_cos,
        band_rad_s=band_rad_s,
        residual_nm=residual,
        condition=condition,
        rows=len(torque),
        source="identified" + (f" ({'; '.join(notes)})" if notes else ""),
        ci95=ci95,
        linear=linear,
        stiffness_nm_rad=max(0.0, stiffness),
    )


MAX_TORQUE_DELAY_S = 0.02


def calibrate_delay(
    soft: Sequence[Trace], stiff: Sequence[Trace], *, sample_phase: float = 0.5, band_rad_s: float = 0.01, prior_s: float = 0.0, linear: bool = False
) -> tuple[float, str]:
    """The torque-state delay that makes the inertia the same under two kd values (same tape, kp alike): (delta s, how found).

    J_apparent = J - kd.delta, so with kd_soft < kd_stiff the soft fit reads higher until delta is right; bisection on the gap.
    Falls back to ``prior_s`` when the gap never closes inside [0, 20 ms] (the motion did not separate them).
    """

    kd_soft, kd_stiff = soft[0].controller.gains.kd, stiff[0].controller.gains.kd
    if not kd_stiff > kd_soft:
        return prior_s, "prior (the two kd groups are not distinct)"

    def gap(delay: float) -> float:
        return (identify(soft, sample_phase=sample_phase, torque_delay_s=delay, band_rad_s=band_rad_s, gravity=False, intervals=False, linear=linear).inertia_kg_m2
                - identify(stiff, sample_phase=sample_phase, torque_delay_s=delay, band_rad_s=band_rad_s, gravity=False, intervals=False, linear=linear).inertia_kg_m2)

    low, high = 0.0, MAX_TORQUE_DELAY_S
    try:
        gap_low = gap(low)
    except ValueError as error:
        return prior_s, f"prior ({error})"
    if gap_low <= 0.0:
        return 0.0, f"0 ms (J already kd-independent: gap {gap_low:.3g})"
    try:
        if gap(high) > 0.0:
            return prior_s, f"prior (the gap stays open to {1e3 * MAX_TORQUE_DELAY_S:.0f} ms)"
    except ValueError:
        pass  # refused at the far end: the crossing lies inside
    for _ in range(18):
        middle = 0.5 * (low + high)
        try:
            closed = gap(middle) <= 0.0
        except ValueError:
            closed = True  # a fit that refuses past here is past the crossing
        low, high = (low, middle) if closed else (middle, high)
    return 0.5 * (low + high), f"{1e3 * 0.5 * (low + high):.2f} ms from J at kd {kd_soft:.3g} vs {kd_stiff:.3g}"


def _prior_or_raise(priors: PlantModel | None, reason: str) -> PlantModel:
    if priors is None:
        raise ValueError(f"identification refused: {reason}, and the servo has no priors to fall back to")
    return replace(priors, source=f"prior (identification refused: {reason})")


def drift(old: PlantModel, new: PlantModel) -> dict[str, float]:
    """Relative change per term (new / old - 1): inertia, viscous, coulomb and gravity (its magnitude - the sin/cos split of a
    small gravity term is noise), for the deployment loop's 'has the joint changed' report."""

    pairs = {"inertia": (old.inertia_kg_m2, new.inertia_kg_m2), "viscous": (old.viscous_nm_s_rad, new.viscous_nm_s_rad),
             "coulomb": (old.coulomb_nm, new.coulomb_nm), "gravity": (old.gravity_nm, new.gravity_nm)}
    return {name: (after / before - 1.0) if abs(before) > 1e-12 else math.nan for name, (before, after) in pairs.items()}


class Rls:
    """Recursive least squares over the same regressor, with exponential forgetting (live re-identification).

    ``forgetting`` 0.999 at 100 Hz remembers ~10 s; rows below MIN_SPEED_RAD_S are skipped like the batch fit.
    """

    def __init__(self, *, forgetting: float = 0.999, band_rad_s: float = 0.01, initial: PlantModel | None = None, covariance: float = 1e3):
        self.forgetting, self.band_rad_s = forgetting, band_rad_s
        self.theta = np.array([getattr(initial, name) for name in TERMS], float) if initial else np.zeros(len(TERMS))
        self.covariance = np.eye(len(TERMS)) * covariance
        self.updates = 0

    def update(self, q: float, qd: float, qdd: float, tau: float) -> bool:
        if abs(qd) < MIN_SPEED_RAD_S:
            return False
        phi = regressor(np.array([q]), np.array([qd]), np.array([qdd]), self.band_rad_s)[0]
        gain = self.covariance @ phi / (self.forgetting + phi @ self.covariance @ phi)
        self.theta = self.theta + gain * (tau - phi @ self.theta)
        self.covariance = (self.covariance - np.outer(gain, phi @ self.covariance)) / self.forgetting
        trace = np.trace(self.covariance)
        if trace > 1e4:  # WHY: unexcited directions blow up under forgetting (windup); clip the covariance
            self.covariance *= 1e4 / trace
        self.updates += 1
        return True

    def model(self) -> PlantModel:
        inertia, viscous, coulomb, g_sin, g_cos = (float(value) for value in self.theta)
        return PlantModel(inertia, max(0.0, viscous), max(0.0, coulomb), g_sin, g_cos, band_rad_s=self.band_rad_s, rows=self.updates, source="rls")


MODE_PEAK_RATIO = 2.0  # a resonance stands at least this far above the band's median w^2 |X / T|
MODE_EDGE = 0.1  # ... and at least this share of the band inside its edges (a peak at an edge is the band's, not the plant's)


def structural_mode(traces: Sequence[Trace], low_hz: float, high_hz: float) -> float | None:
    """The first structural mode (Hz) the motor side's response shows inside [low_hz, high_hz], or None when it shows none.

    WHY w^2 |X / T|: it is the inverse of the inertia the motor side appears to have - flat on a rigid joint, peaking where a gearbox or
    belt resonates (round 3: the conveyor's belt at 17.4 Hz, which the sim's motor-side friction hid from every hold the sweep watched).
    X / T is the ratio of the windowed spectra of position and requested torque over each trace (averaged), smoothed over 9 bins."""

    spectra = []
    for trace in traces:
        window = trace.window()
        if len(window.t) < 64:
            continue
        dt = float(np.median(np.diff(window.t)))
        taper = np.hanning(len(window.t))
        position = np.fft.rfft((window.q - np.mean(window.q)) * taper)
        torque = np.fft.rfft((window.tau_nm - np.mean(window.tau_nm)) * taper)
        frequency = np.fft.rfftfreq(len(window.t), dt)
        band = (frequency >= low_hz) & (frequency <= high_hz) & (np.abs(torque) > 0)
        if band.sum() < 20:
            continue
        spectra.append((frequency[band], (2 * math.pi * frequency[band]) ** 2 * np.abs(position[band] / torque[band])))
    if not spectra:
        return None
    frequency = spectra[0][0]
    response = np.mean([np.interp(frequency, f, a) for f, a in spectra], axis=0)
    smooth = np.convolve(response, np.ones(9) / 9, mode="same")
    peak = int(np.argmax(smooth[4:-4])) + 4
    span = high_hz - low_hz
    if smooth[peak] < MODE_PEAK_RATIO * float(np.median(smooth)) or not (low_hz + MODE_EDGE * span <= frequency[peak] <= high_hz - MODE_EDGE * span):
        return None
    return float(frequency[peak])
