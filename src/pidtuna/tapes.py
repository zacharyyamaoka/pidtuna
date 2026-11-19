"""Reference motions: render a ``Tape`` to samples, and build the tuner's standard tapes inside a servo's envelope.

The rendering is a hardware runner's math (``waypoints``: minimum-jerk legs that return to the start; ``chirp``: a constant
speed amplitude), so a tape scored in sim is the tape the hardware plays.

Three tape families, one job each:
- identification: a chirp plus slow and fast moves both ways, so inertia, viscous, Coulomb and gravity are all excited
  (practical identifiability: only model what the experiment excites).
- steps: short fast moves into long holds; what the bandwidth sweep watches for ringing.
- evaluation: pick-and-place-like legs in four motion classes (pickplace, cycle, jog, sweep). A different seed is the
  held-out set, so a pick is never proven on the tape it was chosen on.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence

import numpy as np

from .types import PlantModel, Servo, Tape

MIN_JERK_PEAK = 1.875  # a minimum-jerk move of dq in T peaks at 1.875 dq / T
RETURN_DWELL_S = 0.3  # a tape that does not end at its start goes back, then dwells 0.3 s
END_PAD_S = 0.3  # a waypoints tape lasts its legs + 0.3 s
CHIRP_HOLD_S = 1.0


def legs_of(tape: Tape) -> list[tuple[float, float, float]]:
    legs = [tuple(map(float, leg)) for leg in tape.legs]
    if legs and abs(legs[-1][0]) > 1e-12:
        legs.append((0.0, legs[-1][1], RETURN_DWELL_S))
    return legs


def duration_s(tape: Tape) -> float:
    if tape.kind == "waypoints":
        return sum(move + dwell for _, move, dwell in legs_of(tape)) + END_PAD_S
    if tape.kind == "chirp":
        return tape.duration_s + CHIRP_HOLD_S
    if tape.kind == "hold":
        return tape.duration_s
    if tape.kind == "samples":
        return float(tape.legs[-1][0]) if tape.legs else 0.0
    raise ValueError(f"unknown tape kind {tape.kind!r}")


def render(tape: Tape, t: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(q, qd, qdd) of the reference at times ``t`` (s from the tape's start), relative to where the joint starts."""

    t = np.asarray(t, float)
    q, qd, qdd = np.zeros_like(t), np.zeros_like(t), np.zeros_like(t)
    if tape.kind == "waypoints":
        start, previous = 0.0, 0.0
        for target, move_s, dwell_s in legs_of(tape):
            moving = (t >= start) & (t < start + move_s)
            after = t >= start + move_s
            tau = np.clip((t - start) / move_s, 0.0, 1.0)
            delta = target - previous
            q = np.where(moving, previous + delta * (10 * tau**3 - 15 * tau**4 + 6 * tau**5), np.where(after, target, q))
            qd = np.where(moving, delta * (30 * tau**2 - 60 * tau**3 + 30 * tau**4) / move_s, np.where(after, 0.0, qd))
            qdd = np.where(moving, delta * (60 * tau - 180 * tau**2 + 120 * tau**3) / move_s**2, np.where(after, 0.0, qdd))
            start += move_s + dwell_s
            previous = target
        return q, qd, qdd
    if tape.kind == "chirp":
        duration, f0, f1, speed = tape.duration_s, tape.f0_hz, tape.f1_hz, tape.speed_rad_s
        active = t < duration
        frequency = f0 + (f1 - f0) * t / duration
        phase = 2 * math.pi * (f0 * t + (f1 - f0) * t * t / (2 * duration))
        taper = np.clip(np.minimum.reduce([np.ones_like(t), t / 0.5, (duration - t) / 0.5]), 0.0, 1.0)
        amplitude = taper * speed / (2 * math.pi * frequency)
        q = np.where(active, amplitude * np.sin(phase), 0.0)
        qd = np.where(active, amplitude * 2 * math.pi * frequency * np.cos(phase), 0.0)
        # WHY numerical: the runner commands only q and qd; qdd here feeds identification and inertia feed-forward
        qdd = np.gradient(qd, t) if len(t) > 1 else np.zeros_like(t)
        return q, qd, np.where(active, qdd, 0.0)
    if tape.kind == "hold":
        return q, qd, qdd
    if tape.kind == "samples":
        # WHY a recorded reference (2026-11-13): sim vs real (gate 2) must replay the reference the real runner played - its ramps and
        # holds, not a minimum-jerk stand-in. legs = (t s, q rad from the start, qd rad/s) rows; linear between rows, held after the last.
        rows = np.asarray(tape.legs, float)
        q = np.interp(t, rows[:, 0], rows[:, 1])
        qd = np.interp(t, rows[:, 0], rows[:, 2])
        qdd = np.gradient(qd, t) if len(t) > 1 else np.zeros_like(t)
        return q, qd, qdd
    raise ValueError(f"unknown tape kind {tape.kind!r}")


def peak_speed(tape: Tape) -> float:
    if tape.kind == "waypoints":
        previous, peak = 0.0, 0.0
        for target, move_s, _ in legs_of(tape):
            peak, previous = max(peak, MIN_JERK_PEAK * abs(target - previous) / move_s), target
        return peak
    if tape.kind == "chirp":
        return tape.speed_rad_s
    if tape.kind == "samples":
        return float(max((abs(row[2]) for row in tape.legs), default=0.0))
    return 0.0


def reach(tape: Tape) -> float:
    if tape.kind == "waypoints":
        return max((abs(target) for target, _, _ in legs_of(tape)), default=0.0)
    if tape.kind == "chirp":
        return tape.speed_rad_s / (2 * math.pi * max(min(tape.f0_hz, tape.f1_hz), 1e-6))
    if tape.kind == "samples":
        return float(max((abs(row[1]) for row in tape.legs), default=0.0))
    return 0.0


def fits(tape: Tape, servo: Servo) -> str | None:
    """None if the tape stays inside the servo's envelope, else why not (the runner refuses the same things)."""

    envelope = servo.envelope
    if peak_speed(tape) > envelope.max_speed_rad_s * (1 + 1e-9):
        return f"{tape.name}: peak speed {peak_speed(tape):.3g} rad/s > {envelope.max_speed_rad_s:g}"
    if reach(tape) > envelope.travel_rad * (1 + 1e-9):
        return f"{tape.name}: reach {reach(tape):.3g} rad > {envelope.travel_rad:g}"
    return None


def _move_s(distance: float, speed: float, floor_s: float = 0.15) -> float:
    # WHY ceil to the millisecond: a rounded-down move time peaks a hair above the speed ceiling and the runner refuses it
    return math.ceil(1000 * max(floor_s, MIN_JERK_PEAK * abs(distance) / speed)) / 1000


def identification(servo: Servo) -> list[Tape]:
    """~70 s that excites every term of the plant model, at most 80 % of the envelope's speed and travel.

    WHY three tapes: fast short moves carry the acceleration that separates inertia from friction, plateaus at 20-100 % of
    top speed both ways separate Coulomb from viscous, and moves across the whole travel expose gravity. The chirp adds
    broadband content but stops at command_rate / 50 (2 Hz at 100 Hz commands): between commands moteus integrates a
    constant velocity, so a faster chirp swings the PD torque inside every interval and the rows stop obeying J qdd = tau
    (measured: a 5.7 Hz chirp read a geared servo's inertia +50 %, 2 Hz read it -3 %).
    """

    envelope = servo.envelope
    travel, speed = 0.8 * envelope.travel_rad, 0.8 * envelope.max_speed_rad_s
    f1 = min(2.0, servo.command_rate_hz / 50.0)
    f0 = f1 / 4.0
    chirp_speed = min(speed, 2 * math.pi * f0 * travel)
    tapes = [Tape("ident-chirp", "chirp", speed_rad_s=round(chirp_speed, 4), f0_hz=round(f0, 3), f1_hz=round(f1, 3), duration_s=20.0, motion_class="ident")]
    legs = []
    for fraction in (0.2, 0.4, 0.7, 1.0):
        for target in (travel, -travel):
            previous = legs[-1][0] if legs else 0.0
            target = round(target, 4)  # WHY round before timing: a move timed on the unrounded target can peak above the speed ceiling
            legs.append((target, _move_s(target - previous, fraction * speed), 0.4))
    legs.append((0.0, _move_s(legs[-1][0], 0.5 * speed), 0.5))
    tapes.append(Tape("ident-sweeps", "waypoints", legs=tuple(legs), motion_class="ident"))
    short = round(0.3 * travel, 4)
    fast = [(short if index % 2 == 0 else -short, _move_s(short if index == 0 else 2 * short, envelope.max_speed_rad_s), 0.3) for index in range(10)]
    tapes.append(Tape("ident-fast", "waypoints", legs=tuple(fast), motion_class="ident"))
    # WHY the chirp last: the runner plays a chirp around wherever the joint is (it has no origin); after the waypoint tapes,
    # which start with a move to the origin and end back on it, that is the origin
    return tapes[1:] + tapes[:1]


def steps(servo: Servo, *, count: int = 6) -> Tape:
    """Sharp steps into 0.8 s holds: the response the bandwidth sweep reads overshoot and ringing from.

    WHY sharp: a 50 ms minimum-jerk move has no energy at a 100+ Hz loop's bandwidth, so the sweep watched a
    loop it never excited; Ziegler-Nichols uses a step. A move over two command intervals is the sharpest step the runner can
    send, and its size is what the speed ceiling allows at that time (1.875 dq / T <= top speed). Two larger, slower steps
    (15 % of travel) cross the friction band so a sticky joint still moves.
    """

    envelope = servo.envelope
    sharp_s = 2.0 / servo.command_rate_hz
    sharp = min(0.15 * envelope.travel_rad, envelope.max_speed_rad_s * sharp_s / MIN_JERK_PEAK)
    large = 0.15 * envelope.travel_rad
    legs, level = [], 0.0
    for index in range(count):
        size = large if index in (0, count - 1) else sharp
        # WHY the move is timed from the ROUNDED target: timed first, a 2.7 mm step rounded up to 10 um peaked 0.04 % above the
        # envelope's speed on a 40 mm axis, and the sim refused the sweep's rung
        target = round(size if index % 2 == 0 else -size, 5)
        legs.append((target, _move_s(target - level, envelope.max_speed_rad_s, floor_s=sharp_s), 0.8))
        level = target
    legs.append((0.0, _move_s(level, envelope.max_speed_rad_s, floor_s=sharp_s), 0.5))
    return Tape("steps", "waypoints", legs=tuple(legs), motion_class="step")


MOTION_CLASSES = ("pickplace", "cycle", "jog", "sweep")


def evaluation(servo: Servo, *, seed: int = 0, classes: Sequence[str] = MOTION_CLASSES) -> list[Tape]:
    """One tape per motion class, drawn from ``seed``; every move ends in a >= 0.5 s hold so stops can be scored.

    pickplace: large moves at up to full speed, long holds (settle under load). cycle: the same out-and-back three times.
    jog: small moves (5-15 % of travel) at modest speed - the friction band dominates here. sweep: one slow move across.
    """

    rng = random.Random(seed)
    envelope = servo.envelope
    travel, speed = envelope.travel_rad, envelope.max_speed_rad_s
    tapes = []
    for motion_class in classes:
        legs: list[tuple[float, float, float]] = []
        previous = 0.0
        if motion_class == "pickplace":
            for _ in range(4):
                target = round(rng.uniform(0.4, 0.95) * travel * rng.choice((-1, 1)), 4)
                legs.append((target, _move_s(target - previous, rng.uniform(0.6, 1.0) * speed), round(rng.uniform(0.6, 1.0), 2)))
                previous = target
        elif motion_class == "cycle":
            out = round(rng.uniform(0.4, 0.8) * travel * rng.choice((-1, 1)), 4)
            for _ in range(3):
                legs.append((out, _move_s(out, 0.8 * speed), 0.5))
                legs.append((0.0, _move_s(out, 0.8 * speed), 0.5))
        elif motion_class == "jog":
            for _ in range(6):
                target = previous + rng.uniform(0.05, 0.15) * travel * rng.choice((-1, 1))
                target = round(max(-0.9 * travel, min(0.9 * travel, target)), 4)
                legs.append((target, _move_s(target - previous, 0.4 * speed), 0.6))
                previous = target
        elif motion_class == "sweep":
            target = round(0.9 * travel * rng.choice((-1, 1)), 4)
            legs.append((target, _move_s(target, 0.25 * speed), 0.8))
        else:
            raise ValueError(f"unknown motion class {motion_class!r}")
        if abs(legs[-1][0]) > 1e-12:
            # WHY an explicit way home: the runner's implicit return reuses the LAST leg's move time over a different distance,
            # which can break the speed ceiling (seed 10's pickplace peaked at 3.9 rad/s on a 3 rad/s joint)
            legs.append((0.0, _move_s(legs[-1][0], 0.8 * speed), 0.5))
        tapes.append(Tape(f"{motion_class}-s{seed}", "waypoints", legs=tuple(legs), motion_class=motion_class))
    return tapes


def demanded_torque(tape: Tape, servo: Servo, model: PlantModel, *, rate_hz: float = 200.0) -> np.ndarray:
    """|torque| the identified joint needs to follow the tape exactly (inverse dynamics on the reference)."""

    t = np.arange(0.0, duration_s(tape), 1.0 / rate_hz)
    q, qd, qdd = render(tape, t)
    q_abs = q + (servo.envelope.origin_rad or 0.0)
    torque = np.asarray(model.feedforward(1.0, band_rad_s=0.01).torque(q_abs, qd, qdd))
    if model.linear and model.stiffness_nm_rad:
        # a linear axis's spring pushes back from its origin (a rotary joint's spring-like term is its gravity, already in the sin/cos)
        torque = torque + model.stiffness_nm_rad * q
    return np.abs(torque)


def within_torque(tape: Tape, servo: Servo, model: PlantModel, *, fraction: float = 0.8) -> Tape:
    """The tape slowed (moves stretched) and, if gravity alone is too much, shrunk until the joint can follow it on
    ``fraction`` of its cap.

    WHY (the ``lever`` demo: 4 N.m of gravity on a 3 N.m cap): a tape the joint cannot follow saturates every
    controller, and a saturation gate then rejects the very feed-forward that fixes the joint. Score controllers on motion
    the joint can make; the report says which tapes were eased.
    """

    if tape.kind != "waypoints":
        return tape
    cap = fraction * min(servo.envelope.max_torque_nm, servo.torque_limit_nm)
    candidate = tape
    for _ in range(12):
        if float(np.max(demanded_torque(candidate, servo, model))) <= cap:
            return candidate
        hold = Tape(candidate.name, "waypoints", legs=tuple((target, 10.0, dwell) for target, _, dwell in candidate.legs))
        if float(np.max(demanded_torque(hold, servo, model))) > cap:
            legs = tuple((round(0.85 * target, 4), move, dwell) for target, move, dwell in candidate.legs)  # gravity: less travel
        else:
            legs = tuple((target, math.ceil(1250 * move) / 1000, dwell) for target, move, dwell in candidate.legs)  # inertia: slower
        candidate = Tape(f"{tape.name}", "waypoints", legs=legs, motion_class=tape.motion_class)
    return candidate
