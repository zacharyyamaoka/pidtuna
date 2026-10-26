"""Closed-form gains from the identified model, and the friction verdict.

The rule: treat the joint as J qdd + b qd = tau and pick PD so the error obeys
qdd + 2 zeta wn qd + wn^2 q = 0, i.e. kp = J wn^2 and kd = 2 zeta wn J - b. The tuner works in (wn, zeta), not raw
(kp, kd): bandwidth and damping mean the same thing on a 6.6e-5 kg.m2 direct drive and a 0.12 kg.m2 loaded JMC, so one
search and one ringing rule serve every actuator.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

from .types import Gains, PlantModel, Servo


def closed_form(model: PlantModel, *, wn: float, zeta: float, ki: float = 0.0) -> Gains:
    """(kp, kd) at the output; kd never negative (the joint's own viscous friction may already over-damp it)."""

    return Gains(kp=model.inertia_kg_m2 * wn**2, kd=max(0.0, 2.0 * zeta * wn * model.inertia_kg_m2 - model.viscous_nm_s_rad), ki=ki)


def bandwidth_of(gains: Gains, model: PlantModel) -> tuple[float, float]:
    """(wn, zeta) that ``gains`` give on this joint: what the board's current gains mean."""

    return gains.natural_frequency(model.inertia_kg_m2), gains.damping_ratio(model.inertia_kg_m2, model.viscous_nm_s_rad)


def within(gains: Gains, servo: Servo, *, slack: float = 1e-9) -> bool:
    (kp_low, kp_high), (kd_low, kd_high) = servo.gain_bounds()
    return kp_low * (1 - slack) <= gains.kp <= kp_high * (1 + slack) and kd_low * (1 - slack) <= gains.kd <= kd_high * (1 + slack)


def clip(gains: Gains, servo: Servo) -> Gains:
    (kp_low, kp_high), (kd_low, kd_high) = servo.gain_bounds()
    # replace, not a new Gains: ki and ilimit ride through untouched (a fresh Gains would drop ilimit)
    return replace(gains, kp=min(max(gains.kp, kp_low), kp_high), kd=min(max(gains.kd, kd_low), kd_high))


def wn_ceiling(model: PlantModel, servo: Servo) -> float:
    """The highest wn whose kp = J wn^2 still sits inside the servo's gain guard (kd is clipped separately)."""

    (_, kp_high), _ = servo.gain_bounds()
    return math.sqrt(kp_high / model.inertia_kg_m2)


def wn_floor(model: PlantModel, servo: Servo) -> float:
    (kp_low, _), _ = servo.gain_bounds()
    return math.sqrt(kp_low / model.inertia_kg_m2)


def guarded(model: PlantModel, servo: Servo, *, wn: float, zeta: float) -> tuple[Gains, float]:
    """Closed-form gains with kp and kd held inside the guard, and the damping ratio they actually give.

    WHY clip rather than refuse: a heavy joint on a light kd (the ``lever`` demo identifies at zeta ~0.13) cannot reach
    zeta 0.8 within 2x of its kd; the sweep should still find what the guard allows and say kd is the bottleneck.
    """

    gains = clip(closed_form(model, wn=wn, zeta=zeta), servo)
    return gains, gains.damping_ratio(model.inertia_kg_m2, model.viscous_nm_s_rad)


def friction_verdict(model: PlantModel, gains: Gains, servo: Servo, *, allocation_mrad: float | None) -> dict[str, Any]:
    """Can stiffness alone hold the stop allocation, or must friction be compensated?

    A PD stops anywhere inside tau_c / kp (measured on real joints). If the kp needed to shrink that band to the
    allocation is above what the gain guard allows, feedback alone cannot meet the gate - feed-forward must. Only a hint for
    the report: the search tries feed-forward either way and lets the gates decide.
    """

    band_mrad = 1e3 * model.coulomb_nm / gains.kp if gains.kp > 0 else math.inf
    out: dict[str, Any] = {"friction_band_mrad": band_mrad, "coulomb_nm": model.coulomb_nm, "allocation_mrad": allocation_mrad}
    if allocation_mrad:
        kp_needed = model.coulomb_nm / (allocation_mrad / 1e3)
        (_, kp_high), _ = servo.gain_bounds()
        out.update(kp_needed=kp_needed, kp_ratio=kp_needed / gains.kp, needs_compensation=kp_needed > kp_high)
    return out
