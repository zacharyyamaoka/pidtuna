"""Score traces in the acceptance gates' own terms: stop error at holds, tracking error, ringing, chatter, saturation.

The stop rule is the same in sim and on hardware, so a sim score and a hardware score mean the same thing: a dwell is
a stretch of zero commanded velocity at one constant target lasting >= 0.25 s and followed by more motion; its stop error
is mean(q - q_target) over the dwell's last 50 ms.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

import numpy as np

from .types import Score, Trace

DWELL_MIN_S = 0.25
SETTLE_WINDOW_S = 0.05
HOLD_MIN_ROWS = 10
# WHY 0.98: a row at >= 98 % of the cap is the controller asking for more than it may have
SATURATED_FRACTION = 0.98


def holds(trace: Trace) -> list[tuple[int, int]]:
    """(first, last) row of every dwell that is followed by more rows (the prelude's settle is already dropped)."""

    t, q_target, still = trace.t, trace.q_target, np.abs(trace.qd_target) < 1e-9
    out, start, count = [], 0, len(t)
    while start < count:
        if not still[start]:
            start += 1
            continue
        end = start
        while end + 1 < count and still[end + 1] and abs(q_target[end + 1] - q_target[start]) < 1e-9:
            end += 1
        if t[end] - t[start] >= DWELL_MIN_S and end + 1 < count and start > 0:
            out.append((start, end))
        start = end + 1
    return out


def stop_errors_mrad(trace: Trace) -> list[float]:
    trace = trace.window()
    errors = []
    for start, end in holds(trace):
        rows = (trace.t >= trace.t[end] - SETTLE_WINDOW_S) & (trace.t <= trace.t[end])
        errors.append(float(1e3 * np.mean(trace.q[rows] - trace.q_target[rows])))
    return errors


def hold_ringing_mrad(trace: Trace) -> list[float]:
    """Per hold: RMS of the linearly detrended error over its settled second half (an oscillating hold, not an offset).

    Detrended so a slow creep through the friction band is not called ringing.
    """

    trace = trace.window()
    out = []
    for start, end in holds(trace):
        rows = slice(start + (end - start) // 2, end + 1)
        if end - start < HOLD_MIN_ROWS:
            continue
        t, error = trace.t[rows], (trace.q - trace.q_target)[rows]
        if len(t) < 3:
            continue
        fit = np.polyfit(t - t[0], error, 1)
        out.append(float(1e3 * np.std(error - np.polyval(fit, t - t[0]))))
    return out


def chatter_nm(trace: Trace) -> float:
    """Torque noise at holds: RMS of the row-to-row torque change over sqrt(2) (white noise -> its own RMS); the kd buzz."""

    trace = trace.window()
    changes = [np.diff(trace.tau_nm[start + (end - start) // 2 : end + 1]) for start, end in holds(trace) if end - start >= HOLD_MIN_ROWS]
    changes = [change for change in changes if len(change)]
    return float(np.sqrt(np.mean(np.concatenate(changes) ** 2)) / math.sqrt(2.0)) if changes else 0.0


def overshoots(trace: Trace) -> list[float]:
    """Per move into a hold: the excursion past the target, as a fraction of the move (0 = none)."""

    trace = trace.window()
    out = []
    moving = np.abs(trace.qd_target) > 1e-9
    for start, end in holds(trace):
        first = start - 1
        while first > 0 and moving[first]:
            first -= 1
        move = trace.q_target[start] - trace.q_target[first]
        if abs(move) < 1e-6:
            continue
        past = (trace.q[start : end + 1] - trace.q_target[start]) * math.copysign(1.0, move)
        out.append(max(0.0, float(np.max(past)) / abs(move)))
    return out


def crossings(trace: Trace, *, deadband_fraction: float = 0.05, floor_mrad: float = 0.02) -> list[int]:
    """Per hold: how many times the error crossed the target, with hysteresis.

    A crossing counts only once the error has been beyond the deadband on one side and then beyond it on the other, so
    noise and a stop inside a friction band never count. The deadband is 5 % of the move into the hold (or 0.02 mrad).
    WHY crossings and not overshoot: moteus commands velocity as well as position, so its PD has a zero that
    overshoots ~20 % at any gain; a loop near instability instead keeps crossing - two full cycles and more.
    """

    trace = trace.window()
    moving = np.abs(trace.qd_target) > 1e-9
    out = []
    for start, end in holds(trace):
        first = start - 1
        while first > 0 and moving[first]:
            first -= 1
        band = max(deadband_fraction * abs(trace.q_target[start] - trace.q_target[first]), floor_mrad / 1e3)
        error = trace.q[start : end + 1] - trace.q_target[start]
        side, count = 0, 0
        for value in error:
            now = 1 if value > band else -1 if value < -band else 0
            if now and side and now != side:
                count += 1
            side = now or side
        out.append(count)
    return out


def damping_from_overshoot(overshoot: float) -> float:
    """The second-order damping ratio that overshoots by this fraction (inf for none)."""

    if overshoot <= 1e-6:
        return math.inf
    log = math.log(overshoot)
    return -log / math.sqrt(math.pi**2 + log**2)


def score(traces: Trace | Iterable[Trace]) -> Score:
    traces = [traces] if isinstance(traces, Trace) else list(traces)
    stops, ringing, overshoot, chatter, tracking, by_class_rows, maxima, saturated, rows, complete = [], [], [], [], [], {}, [], 0, 0, True
    crossed: list[int] = []
    for trace in traces:
        window = trace.window()
        # WHY finite telemetry is part of "complete": NaN positions under reason "complete" score NaN everywhere, every comparison
        # against a gate comes out False, and a check would deliver the proposal unquestioned (likewise a NaN target, which scores
        # tracking NaN; and the clock: one NaN timestamp empties the window, and an empty run must not read complete)
        complete &= (trace.complete and len(window.t) > 0 and bool(np.all(np.isfinite(trace.t)))
                     and all(bool(np.all(np.isfinite(values))) for values in (window.q, window.qd, window.tau_nm, window.q_target, window.qd_target)))
        error = 1e3 * (window.q - window.q_target)
        stops += stop_errors_mrad(trace)
        ringing += hold_ringing_mrad(trace)
        overshoot += overshoots(trace)
        crossed += crossings(trace)
        chatter.append(chatter_nm(trace))
        tracking.append(error**2)
        by_class_rows.setdefault(trace.tape.motion_class or trace.tape.name, []).append(error**2)
        maxima.append(float(np.max(np.abs(error))) if len(error) else math.nan)
        saturated += int(np.sum(np.abs(window.tau_nm) >= SATURATED_FRACTION * trace.torque_cap_nm))
        rows += len(window.t)
    magnitudes = np.abs(np.array(stops)) if stops else np.array([math.nan])
    squares = np.concatenate(tracking) if tracking else np.zeros(0)
    squares = squares if squares.size else np.array([math.nan])  # an empty run has no tracking, not a 0 or a warning
    return Score(
        stop_p50_mrad=float(np.median(magnitudes)),
        stop_p90_mrad=float(np.percentile(magnitudes, 90)),
        stop_max_mrad=float(np.max(magnitudes)),
        stops=len(stops),
        tracking_rms_mrad=float(np.sqrt(np.mean(squares))),
        max_error_mrad=float(np.nanmax(maxima)) if np.any(np.isfinite(maxima)) else math.nan,
        ringing_mrad=float(max(ringing)) if ringing else 0.0,
        # WHY the median run, not the worst: on a real geared joint an intermittent ~140 mN.m hunting at some holds showed up in one
        # run of eight under every controller, soft gains included, and a worst-run rule rejected the two best feed-forwards on it
        chatter_nm=float(np.median(chatter)) if chatter else 0.0,
        saturation=saturated / rows if rows else 0.0,
        overshoot=float(np.median(overshoot)) if overshoot else 0.0,
        complete=complete,
        by_class={name: float(np.sqrt(np.mean(np.concatenate(parts)))) if sum(len(part) for part in parts) else math.nan for name, parts in sorted(by_class_rows.items())},
        crossings=max(crossed) if crossed else 0,
    )


def hold_noise_mrad(traces: Sequence[Trace]) -> float:
    """The joint's own hold noise: the quiet quartile of per-hold ringing under a controller (sets the ringing threshold)."""

    values = [value for trace in traces for value in hold_ringing_mrad(trace)]
    return float(np.percentile(values, 25)) if values else 0.0
