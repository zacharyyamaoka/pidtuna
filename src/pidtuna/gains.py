"""Closed-form gains from the identified model, and the friction verdict.

The rule: treat the joint as J qdd + b qd + k q = tau and pick PD so the error obeys
qdd + 2 zeta wn qd + wn^2 q = 0, i.e. kp = J wn^2 - k and kd = 2 zeta wn J - b (k: a spring-like term, ``PlantModel.stiffness_nm_rad``,
0 unless the model states one). Only J, b and k enter - never a feed-forward. The tuner works in (wn, zeta), not raw
(kp, kd): bandwidth and damping mean the same thing on a 1e-4 kg.m2 direct drive and a 0.12 kg.m2 geared lever, so one
search and one ringing rule serve every actuator.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

from .types import Gains, PlantModel, Servo


def closed_form(model: PlantModel, *, wn: float, zeta: float, ki: float = 0.0) -> Gains:
    """(kp, kd) at the output; neither negative (a spring may already hold the joint at wn, its viscous friction over-damp it)."""

    kp = max(0.0, model.inertia_kg_m2 * wn**2 - model.stiffness_nm_rad)
    return Gains(kp=kp, kd=max(0.0, 2.0 * zeta * wn * model.inertia_kg_m2 - model.viscous_nm_s_rad), ki=ki)


def bandwidth_of(gains: Gains, model: PlantModel) -> tuple[float, float]:
    """(wn, zeta) that ``gains`` give on this joint: what the board's current gains mean."""

    stiffness = max(gains.kp, 0.0) + model.stiffness_nm_rad
    wn = math.sqrt(max(stiffness, 0.0) / model.inertia_kg_m2)
    return wn, (gains.kd + model.viscous_nm_s_rad) / (2.0 * wn * model.inertia_kg_m2) if wn > 0 else math.inf


def within(gains: Gains, servo: Servo, *, slack: float = 1e-9) -> bool:
    (kp_low, kp_high), (kd_low, kd_high) = servo.gain_bounds()
    return kp_low * (1 - slack) <= gains.kp <= kp_high * (1 + slack) and kd_low * (1 - slack) <= gains.kd <= kd_high * (1 + slack)


def clip(gains: Gains, servo: Servo) -> Gains:
    (kp_low, kp_high), (kd_low, kd_high) = servo.gain_bounds()
    # replace, not a new Gains: ki and ilimit ride through untouched (a fresh Gains would drop ilimit)
    return replace(gains, kp=min(max(gains.kp, kp_low), kp_high), kd=min(max(gains.kd, kd_low), kd_high))


def wn_ceiling(model: PlantModel, servo: Servo) -> float:
    """The highest wn whose kp = J wn^2 - k still sits inside the servo's gain range (kd is clipped separately); inf without one."""

    (_, kp_high), _ = servo.gain_bounds()
    return math.sqrt(max(kp_high + model.stiffness_nm_rad, 0.0) / model.inertia_kg_m2)


def wn_floor(model: PlantModel, servo: Servo) -> float:
    """The lowest wn the servo's gain range allows (kp at its floor); without a range, kp 0: what a spring alone gives."""

    (kp_low, _), _ = servo.gain_bounds()
    return math.sqrt(max(kp_low + model.stiffness_nm_rad, 0.0) / model.inertia_kg_m2)


def board_spelling(gains: Gains, servo: Servo) -> Gains:
    """Integrator-free ``gains`` as the servo's board can be sent them: on a board whose ki is not 0, the board's ki with ilimit 0.

    WHY: a runner may not change ki per command, so a ki-0 controller on an integrating board would be refused at the first sweep rung.
    moteus holds the integral to +-ilimit, so ilimit 0 switches it off whatever ki is - the same controller (no integrator: steady-state
    error belongs in the feed-forward). Gains that already carry a ki, or a board without one, pass through unchanged.
    """

    if gains.ki or not servo.gains.ki:
        return gains
    return replace(gains, ki=servo.gains.ki, ilimit=0.0)


def pd_of(gains: Gains, servo: Servo) -> Gains:
    """Only the P and D terms of ``gains`` (any integrator dropped), in the servo board's spelling: what a tune may output."""

    return board_spelling(Gains(kp=gains.kp, kd=gains.kd), servo)


def guarded(model: PlantModel, servo: Servo, *, wn: float, zeta: float) -> tuple[Gains, float]:
    """Closed-form gains with kp and kd held inside the servo's gain range (none by default), and the damping ratio they actually give.

    WHY clip rather than refuse: a heavy joint on a light kd (the ``lever`` demo identifies at zeta ~0.13) cannot reach
    zeta 0.8 within 2x of its kd; under a caller's range the sweep should still find what the range allows and say kd is the bottleneck.
    """

    gains = clip(board_spelling(closed_form(model, wn=wn, zeta=zeta), servo), servo)
    return gains, bandwidth_of(gains, model)[1]


def friction_verdict(model: PlantModel, gains: Gains, servo: Servo, *, allocation_mrad: float | None, kp_ceiling: float = math.inf) -> dict[str, Any]:
    """Can stiffness alone hold the stop allocation, or must the feed-forward model carry the friction?

    A PD stops anywhere inside tau_c / kp (measured on real joints). If the kp needed to shrink that band to the allocation is above
    the highest kp the tune may deploy - ``kp_ceiling`` (the deploy ceiling's: the analytic bounds and the sweep), and the servo's gain
    range where it sets one - feedback alone cannot meet the gate; the caller's feed-forward must. Only a hint for the report: the tuner
    never adds a feed-forward term.
    """

    band_mrad = 1e3 * model.coulomb_nm / gains.kp if gains.kp > 0 else math.inf
    out: dict[str, Any] = {"friction_band_mrad": band_mrad, "allocation_mrad": allocation_mrad}
    if allocation_mrad:
        kp_needed = model.coulomb_nm / (allocation_mrad / 1e3)
        (_, kp_high), _ = servo.gain_bounds()
        out.update(kp_needed=kp_needed, kp_ratio=kp_needed / gains.kp, needs_compensation=kp_needed > min(kp_high, kp_ceiling))
    return out
