"""The analytic starting point: PD gains from the robot's model alone, before the joint moves.

The analytic answer sets the initial point; tuning on the real joint or a simulator then improves on it. The
model is what the robot description already knows - a joint's inertia (CAD / mass matrix + rotor), its friction and gravity
(datasheet, CAD) - and the loop is what the hardware is configured to be (command/measurement delay, current-loop bandwidth,
velocity filter, control rate). From those:

1. ``gain_margin`` - the loop L(s) = C(s) e^(-s delay) / (1 + s / w_torque) / (J s^2 + b s + k), C = kp + kd s / (1 + s / w_velocity),
   evaluated on a frequency grid: 1 / |L| where its phase first crosses -180 deg. The same loop model whose limit sits 6-27 %
   below a simulated joint's real onset (examples/validate.py check 2: conservative, the safe side).
2. ``max_bandwidth`` - the largest natural frequency wn whose closed-form gains (kp = J wn^2 - k, kd = 2 zeta wn J - b) keep a gain
   margin >= 2 (6 dB: kp may double before the loop rings).
3. ``analytic_controller`` - those PD gains: the point the tuner's identification, sweep and search then start from, on the simulator
   or the real joint. No feed-forward: that is the model's job, handed to ``tune`` and held fixed there.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from .gains import bandwidth_of, closed_form
from .types import Gains, Objective, PlantModel

FREQUENCIES = np.logspace(-0.5, 5.0, 4000)  # rad/s


@dataclass(frozen=True)
class LoopModel:
    """The hardware's configured loop and its sensors (not identified; the sensor noise only where the description states it).

    WHY the noise and quantization bounds: a gain margin alone allowed the ``lever`` demo 760x its board's kp in sim; what stops
    a real joint first is sensor noise times gain - a real geared joint's torque chatter jumped at 2x kp, and its at-rest chatter
    (~47 mN.m at kd 0.32 N.m.s/rad) implies a velocity noise of ~0.15 rad/s.
    """

    delay_s: float = 0.0005
    torque_bandwidth_hz: float = 1000.0
    velocity_filter_hz: float = 400.0
    loop_hz: float = 4000.0
    velocity_noise_rad_s: float = 0.0  # RMS of the velocity estimate at rest (0 = unknown: no chatter bound)
    position_quantum_rad: float = 0.0  # one encoder count at the output (0 = unknown)
    torque_cap_nm: float = math.inf
    chatter_fraction: float = 0.02  # kd x velocity noise must stay under this share of the cap (the tuner's own chatter rule)
    quantum_fraction: float = 0.01  # kp x one count must stay under this share of the cap
    min_damping: float = 0.5  # when the kd budget runs out, damping may fall to this, no lower
    # WHY two more bounds (the simulated conveyor): the loop model has no belt spring and no torque cap, and alone it
    # asked a belt drive for kp 365,000 N/m at 189 rad/s - above the belt's stretch resonance, saturating past 0.7 mm of error
    structural_hz: float = 0.0  # first structural resonance the description knows (belt / gearbox stiffness); bandwidth <= 1/3 of it
    travel: float = 0.0  # the axis's travel; kp x (linear_range x travel) must not exceed the cap left after gravity and friction
    linear_range: float = 0.01
    # the gravity torque the description predicts at the working point (an arm's model gravity at home; a lever's at its origin) - it uses
    # the cap whether the joint's own feed-forward or the arm's carries it. None: the model's gravity amplitude (conservative).
    gravity_load_nm: float | None = None
    # WHY the travel and the backlash (round 3, the lever): its closed form took gravity at the origin (0.99 N.m) where the tapes reach
    # 2.04 N.m, and no backlash where the gearbox has 1 mrad, and the true plant saturated 26-28 % of its rows at it. ``origin_rad``: the
    # working point, so the bound takes the model's gravity over the whole reach the tapes cover (TAPE_REACH x travel) either side of it
    # (None: ``gravity_load_nm``); ``backlash_rad``: the dead band an error must also cross before the gears push
    origin_rad: float | None = None
    backlash_rad: float = 0.0


def gain_margin(inertia: float, viscous: float, gains: Gains, loop: LoopModel, stiffness: float = 0.0) -> float:
    s = 1j * FREQUENCIES
    velocity = s * np.exp(-s * 0.5 / loop.loop_hz) / (1.0 + s / (2 * math.pi * loop.velocity_filter_hz))
    controller = gains.kp + gains.kd * velocity
    plant = 1.0 / ((1.0 + s / (2 * math.pi * loop.torque_bandwidth_hz)) * (inertia * s * s + viscous * s + stiffness))
    open_loop = controller * np.exp(-s * (loop.delay_s + 0.5 / loop.loop_hz)) * plant
    phase = np.unwrap(np.angle(open_loop))
    crossing = np.nonzero(phase < -math.pi)[0]
    return math.inf if not len(crossing) else float(1.0 / abs(open_loop[crossing[0]]))


def candidate(model: PlantModel, loop: LoopModel, wn: float, zeta: float) -> Gains:
    """Closed-form gains at wn, with kd held to the noise budget (damping then falls, never below ``min_damping``)."""

    gains = closed_form(model, wn=wn, zeta=zeta)
    if loop.velocity_noise_rad_s > 0 and math.isfinite(loop.torque_cap_nm):
        kd_cap = loop.chatter_fraction * loop.torque_cap_nm / loop.velocity_noise_rad_s
        gains = Gains(gains.kp, min(gains.kd, kd_cap), gains.ki)
    return gains


def linear_range_wn(model: PlantModel, loop: LoopModel, zeta: float) -> float:
    """The largest wn whose closed-form gains at ``zeta`` keep (kp + kd wn) inside ``linear_range_budget`` (inf when it is unbounded).
    (kp + kd wn) = (1 + 2 zeta) J wn^2 - b wn - k: the positive root."""

    budget = linear_range_budget(model, loop)
    if not math.isfinite(budget):
        return math.inf
    a, b, c = (1.0 + 2.0 * zeta) * model.inertia_kg_m2, -model.viscous_nm_s_rad, -(budget + model.stiffness_nm_rad)
    return (-b + math.sqrt(b * b - 4 * a * c)) / (2 * a) if b * b - 4 * a * c >= 0 else 0.0


def linear_range_budget(model: PlantModel, loop: LoopModel) -> float:
    """The largest PD push (kp + kd wn, N.m/rad) whose response to an error of ``linear_range`` x travel plus the backlash stays inside the
    cap left after the load (gravity over the tapes' reach, Coulomb friction) - inf when the loop states no travel or cap.

    WHY the headroom, not the cap (the simulated lever): a joint holding 4 N.m of gravity under a ~5 N.m cap has ~1 N.m left for
    feedback; against the whole cap the analytic point asked 47x the board's kp and saturated 14 % of the rows."""

    if not (loop.travel and math.isfinite(loop.torque_cap_nm)):
        return math.inf
    if loop.origin_rad is not None:
        load = gravity_over_reach(model, loop.origin_rad, TAPE_REACH * loop.travel)
    else:
        load = model.gravity_nm if loop.gravity_load_nm is None else abs(loop.gravity_load_nm)
    span = loop.linear_range * loop.travel + max(loop.backlash_rad, model.backlash_rad)
    return (loop.torque_cap_nm - load - model.coulomb_nm) / span


TAPE_REACH = 0.95  # the furthest any evaluation tape moves from the origin, as a share of the travel (tapes.evaluation's pickplace)


def gravity_over_reach(model: PlantModel, origin: float, reach: float) -> float:
    """The largest |gravity| the model predicts over origin +- reach (a linear axis: its constant force) - or, when larger, what the joint
    was measured to hold there (``PlantModel.gravity_reach_nm``)."""

    measured = model.gravity_reach_nm or 0.0
    if model.linear:
        return max(abs(model.gravity_cos_nm), measured)
    q = np.linspace(origin - reach, origin + reach, 401)
    return max(float(np.max(np.abs(model.gravity_sin_nm * np.sin(q) + model.gravity_cos_nm * np.cos(q)))), measured)


def limits(model: PlantModel, loop: LoopModel, gains: Gains, *, margin: float, min_damping: float | None = None) -> dict[str, bool]:
    """Every analytic bound, pass or fail, for ``gains`` on this joint and loop. ``min_damping``: the damping floor (default the loop's;
    under an objective, the floor of its ``damping_band``)."""

    wn, zeta = bandwidth_of(gains, model)
    floor = loop.min_damping if min_damping is None else min_damping
    return {
        "gain margin": gain_margin(model.inertia_kg_m2, model.viscous_nm_s_rad, gains, loop, model.stiffness_nm_rad) >= margin,
        "damping": zeta >= floor - 1e-9,
        "quantization": not (loop.position_quantum_rad > 0 and math.isfinite(loop.torque_cap_nm))
        or gains.kp * loop.position_quantum_rad <= loop.quantum_fraction * loop.torque_cap_nm,
        "structural mode": not loop.structural_hz or wn <= 2 * math.pi * loop.structural_hz / 3.0,
        # WHY kd x wn too (round 3, the lever): an error relaxing at the loop's bandwidth moves at wn x its size, and in motion the D
        # term's push saturated the true lever as surely as the P term's (kd 5.3 vs 3.0 at kp 90: 6.6 % vs 2.2 % of rows at the cap)
        "linear range": gains.kp + gains.kd * wn <= linear_range_budget(model, loop),
    }


def max_bandwidth(model: PlantModel, loop: LoopModel, *, zeta: float, margin: float = 2.0, wn_low: float = 0.5, wn_high: float | None = None) -> tuple[float, str]:
    """Largest wn whose gains pass every limit, and the limit that binds (bisection on log wn).

    ``wn_high``: the search's top, by default the loop's Nyquist rate (pi x ``loop.loop_hz`` rad/s) - no sampled loop places a bandwidth
    above it. WHY derived (the owner's rule: no capability cap without a source): the top was a fixed 5000 rad/s, which capped the closed
    form wherever no bound bit below it."""

    wn_high = math.pi * loop.loop_hz if wn_high is None else wn_high

    def failing(wn: float) -> list[str]:
        return [name for name, ok in limits(model, loop, candidate(model, loop, wn, zeta), margin=margin).items() if not ok]

    if model.stiffness_nm_rad > 0:
        # WHY: below sqrt(k / J) a restoring spring alone holds the joint faster than wn (kp would be negative), so no gains reach it
        wn_low = max(wn_low, math.sqrt(model.stiffness_nm_rad / model.inertia_kg_m2) * (1.0 + 1e-6))
    if failing(wn_low):
        return wn_low, f"even wn {wn_low} fails: {', '.join(failing(wn_low))}"
    if not failing(wn_high):
        return wn_high, f"none below wn {wn_high:.4g} (the loop's Nyquist rate)" if wn_high == math.pi * loop.loop_hz else f"none below wn {wn_high:.4g}"
    low, high = math.log(wn_low), math.log(wn_high)
    for _ in range(40):
        middle = 0.5 * (low + high)
        low, high = (middle, high) if not failing(math.exp(middle)) else (low, middle)
    return math.exp(low), ", ".join(failing(math.exp(high)))


def analytic_controller(model: PlantModel, loop: LoopModel, objective: Objective | None = None, *, wn_cap: float | None = None) -> tuple[Gains, dict[str, Any]]:
    """The closed-form PD gains at the highest bandwidth the loop allows: gain margin >= ``objective.gain_margin``, kd inside the
    noise budget (damping >= 0.5), kp x one count inside 1 % of the cap. ``wn_cap`` bounds it further (a guard, a structural mode).

    Returns (gains, info); ``info["label"]`` says where it stopped and why. Moves nothing and outputs no feed-forward.
    """

    objective = objective or Objective()
    # WHY the objective's band floor (contract amendment 1): when the kd budget runs out damping falls - but never below what the caller
    # set ahead of time, the same floor the tuner's sweep and the oracle hold
    loop = replace(loop, min_damping=max(loop.min_damping, objective.damping_band[0]))
    wn, binding = max_bandwidth(model, loop, zeta=objective.damping_ratio, margin=objective.gain_margin)
    if wn_cap is not None and wn_cap < wn:
        wn, binding = wn_cap, "the cap"
    gains = candidate(model, loop, wn, objective.damping_ratio)
    zeta = (gains.kd + model.viscous_nm_s_rad) / (2 * wn * model.inertia_kg_m2)
    info = {"wn": wn, "zeta": zeta, "binding": binding, "gain_margin": gain_margin(model.inertia_kg_m2, model.viscous_nm_s_rad, gains, loop, model.stiffness_nm_rad),
            "kp": gains.kp, "kd": gains.kd, "model_inertia": model.inertia_kg_m2, "label": f"analytic (wn {wn:.3g}, zeta {zeta:.2f}, bound by {binding})"}
    return gains, info


def loop_of_truth(truth: Any, torque_cap_nm: float, *, travel: float = 0.0, structural_hz: float = 0.0) -> LoopModel:
    """A ServoSim truth's loop: delay, current loop, filter, rate, the encoder's count and the velocity noise the sim adds. That noise
    reads the hidden TRUTH, so an analytic start replaces it with what the description states (morphologies ``configured_loop``); the
    rest is the board's configuration.

    WHY the sim's own noise, not a quantization worst case (contract amendment 1): the filtered backward difference of a count that
    flips every tick is 0.042 rad/s on the lever, but a held joint sits still between counts and the sim adds 0.003 rad/s - the chatter
    gate saw the second, and the closed form capped kd at a fourteenth of what the gate allowed. The count itself stays a bound of its
    own (``position_quantum_rad``: kp x one count inside 1 % of the cap)."""

    quantum = ((1.0 if getattr(truth, "linear", False) else 2 * math.pi) / truth.encoder_counts_per_output_rev) if truth.encoder_counts_per_output_rev else 0.0
    return LoopModel(delay_s=truth.measurement_delay_s, torque_bandwidth_hz=truth.torque_bandwidth_hz, velocity_filter_hz=truth.velocity_filter_hz,
                     loop_hz=truth.loop_hz, velocity_noise_rad_s=truth.velocity_noise_rad_s, position_quantum_rad=quantum, torque_cap_nm=torque_cap_nm,
                     travel=travel, structural_hz=structural_hz)

