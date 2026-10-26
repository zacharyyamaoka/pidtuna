"""``fine_tune(servo, deployed, logs)``: improve a deployed joint from the motion it already made - no extra moves.

Much of the tuning can happen once the robot is deployed, on real in-distribution data: the deployed robot's own repeated
paths. The loop:

1. score     the logs as they ran: the deployed controller's real error on real work, per motion class.
2. drift     re-identify the joint from the same rows (friction rises with wear and heat, a gripper adds inertia) and
             report each term's change against the commissioning model.
3. learn     feedback-error learning (Kawato): the feedback torque is the feed-forward's
             error, so regressing it on the reference's own regressor says what the feed-forward is missing.
4. twin      rebuild the joint from the re-identified model, check the twin reproduces the logs' tracking error, then
             search a trust region around the deployed controller on the LOGGED tapes (in distribution, never new motion).
5. propose   only a predicted improvement of at least ``min_improvement`` from a twin that matched the logs; with a canary
             rule for the live check: keep it if the next logs' cost is at most halfway to the prediction, else roll back.

WHY a twin and a trust region, not online adaptation: a deployed robot cannot be allowed to wander the gain space while it
works. Every candidate is tried on a model first; the robot only ever sees one small, checked step at a time.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from . import gains as gainlib
from .identify import TERMS, drift, identify, regressor, smooth_derivatives
from .plant import run_many
from .score import score
from .tune import cost, describe, rejections
from .types import Controller, Feedforward, Goal, Plant, PlantModel, Score, Servo, Tape, Trace

TWIN_FIDELITY = 0.30  # the twin's tracking RMS within 30 % of the logs' under the deployed controller
WN_STEPS = (0.85, 1.0, 1.15)
ZETA_STEPS = (-0.1, 0.0, 0.1)
COULOMB_STEPS = (-0.25, 0.0, 0.25)


@dataclass
class Proposal:
    servo: Servo
    deployed: Controller
    proposed: Controller
    logged: Score
    twin_deployed: Score
    twin_proposed: Score
    model: PlantModel
    drift: dict[str, float]
    learned_feedforward: Feedforward
    fidelity: float
    candidates: list[dict[str, Any]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def changes(self) -> bool:
        return self.proposed != self.deployed

    @property
    def predicted_gain(self) -> float:
        """Predicted cost ratio, proposed over deployed, on the twin (lower is better)."""

        return cost(self.twin_proposed, self.twin_deployed, Goal()) / cost(self.twin_deployed, self.twin_deployed, Goal())

    def canary(self, after_logs: Sequence[Trace], goal: Goal | None = None) -> dict[str, Any]:
        """Keep the proposal if the live logs since it went in cost at most halfway between before and the prediction."""

        goal = goal or Goal()
        live = score(after_logs)
        ratio = cost(live, self.logged, goal) / cost(self.logged, self.logged, goal)
        threshold = 1.0 - 0.5 * (1.0 - self.predicted_gain)
        return {"live": live, "ratio": ratio, "threshold": threshold, "keep": ratio <= threshold}


def learned_feedforward(logs: Sequence[Trace], deployed: Feedforward, *, band_rad_s: float, terms: frozenset[str]) -> Feedforward:
    """The deployed feed-forward plus what the feedback torque says it is missing (regressed on the REFERENCE)."""

    blocks, targets = [], []
    for trace in logs:
        window = trace.window()
        _, qdd_ref = smooth_derivatives(window.t, window.q_target)
        moving = np.abs(window.qd_target) > 1e-6
        blocks.append(regressor(window.q_target[moving], window.qd_target[moving], qdd_ref[moving], band_rad_s, deployed.linear))
        targets.append((window.tau_nm - window.tau_ff_nm)[moving])
    matrix, feedback = np.vstack(blocks), np.concatenate(targets)
    columns = [index for index, name in enumerate(TERMS) if _term(name) in terms]
    correction = np.zeros(len(TERMS))
    if columns and len(feedback) > 50:
        correction[columns] = np.linalg.lstsq(matrix[:, columns], feedback, rcond=None)[0]
    inertia, viscous, coulomb, g_sin, g_cos = correction
    # WHY the deployed band: the learned Coulomb term rides on the same tanh as the command that produced the logs
    return Feedforward(
        coulomb_nm=max(0.0, deployed.coulomb_nm + coulomb * (np.tanh(1.0) if band_rad_s != deployed.band_rad_s else 1.0)),
        band_rad_s=deployed.band_rad_s,
        viscous_nm_s_rad=max(0.0, deployed.viscous_nm_s_rad + viscous),
        inertia_kg_m2=max(0.0, deployed.inertia_kg_m2 + inertia),
        gravity_sin_nm=deployed.gravity_sin_nm + g_sin,
        gravity_cos_nm=deployed.gravity_cos_nm + g_cos,
        linear=deployed.linear,
    )


def _term(name: str) -> str:
    return {"inertia_kg_m2": "inertia", "viscous_nm_s_rad": "viscous", "coulomb_nm": "coulomb"}.get(name, "gravity")


def _evaluate(twin: Plant, controllers: Sequence[Controller], tapes_logged: Sequence[Tape]) -> list[Score]:
    jobs = [(tape, controller) for controller in controllers for tape in tapes_logged]
    traces = run_many(twin, jobs)
    count = len(tapes_logged)
    return [score(traces[index * count : (index + 1) * count]) for index in range(len(controllers))]


def fine_tune(
    servo: Servo,
    deployed: Controller,
    logs: Sequence[Trace],
    twin: Callable[[PlantModel], Plant],
    goal: Goal | None = None,
    *,
    commissioning: PlantModel | None = None,
    sample_phase: float = 0.5,
    terms: frozenset[str] = frozenset({"coulomb", "viscous", "inertia", "gravity"}),
    log: Callable[[str], None] = lambda _: None,
) -> Proposal:
    """A checked, small proposal for a deployed joint from its logs; ``twin(model)`` builds a plant from a joint model."""

    goal = goal or Goal()
    notes: list[str] = []
    logged = score(logs)
    log(f"{servo.name}: {len(logs)} logged motions; as deployed: stop p90 {logged.stop_p90_mrad:.3g} mrad, tracking {logged.tracking_rms_mrad:.3g} mrad")

    model = identify(logs, priors=commissioning, sample_phase=sample_phase, linear=servo.linear)
    changed = drift(commissioning, model) if commissioning else {}
    if changed:
        log("  drift since commissioning: " + ", ".join(f"{name} {100 * value:+.0f} %" for name, value in changed.items() if not math.isnan(value)))

    learned = learned_feedforward(logs, deployed.feedforward, band_rad_s=deployed.feedforward.band_rad_s, terms=terms)
    log(f"  feedback-error learning: {describe(deployed.feedforward, model)} -> Coulomb {learned.coulomb_nm:.3g} N.m, viscous {learned.viscous_nm_s_rad:.3g}, "
        f"inertia {learned.inertia_kg_m2:.3g}, gravity {math.hypot(learned.gravity_sin_nm, learned.gravity_cos_nm):.3g} N.m")

    plant = twin(model)
    logged_tapes = list({trace.tape: None for trace in logs})
    twin_deployed, = _evaluate(plant, [deployed], logged_tapes)
    fidelity = abs(twin_deployed.tracking_rms_mrad / logged.tracking_rms_mrad - 1.0) if logged.tracking_rms_mrad else math.inf
    log(f"  twin under the deployed controller: tracking {twin_deployed.tracking_rms_mrad:.3g} mrad vs logged {logged.tracking_rms_mrad:.3g} "
        f"({100 * fidelity:.0f} % apart)")

    wn, zeta = gainlib.bandwidth_of(deployed.gains, model)
    candidates: list[Controller] = []
    for wn_step in WN_STEPS:
        for zeta_step in ZETA_STEPS:
            gains, _ = gainlib.guarded(model, servo, wn=wn * wn_step, zeta=max(0.3, zeta + zeta_step))
            for feedforward in (deployed.feedforward, learned):
                for coulomb_step in COULOMB_STEPS:
                    if not feedforward.coulomb_nm and coulomb_step:
                        continue
                    ff = replace(feedforward, coulomb_nm=max(0.0, feedforward.coulomb_nm * (1.0 + coulomb_step)))
                    candidate = Controller(gains, ff, label=f"wn x{wn_step:g} zeta {max(0.3, zeta + zeta_step):.2f}, {'learned' if feedforward is learned else 'deployed'} ff, "
                                           f"Coulomb x{1 + coulomb_step:g}")
                    if all((candidate.gains, candidate.feedforward) != (other.gains, other.feedforward) for other in candidates):
                        candidates.append(candidate)
    results = _evaluate(plant, candidates, logged_tapes)
    rows = []
    for candidate, result in zip(candidates, results):
        reasons = rejections(result, twin_deployed, goal, ringing_mrad=max(3 * twin_deployed.ringing_mrad, 0.05), chatter_nm=max(1.5 * twin_deployed.chatter_nm, 0.02))
        rows.append({"controller": candidate, "score": result, "cost": cost(result, twin_deployed, goal), "rejected": reasons})
    usable = [row for row in rows if not row["rejected"]]
    best = min(usable, key=lambda row: row["cost"]) if usable else None
    proposed, twin_proposed = deployed, twin_deployed
    if fidelity > TWIN_FIDELITY:
        notes.append(f"The twin rebuilt from the logs is {100 * fidelity:.0f} % off their tracking error (> {100 * TWIN_FIDELITY:.0f} %): no proposal "
                     "until it matches - collect more varied motion or a start-up identification.")
    elif best is None or best["cost"] > (1.0 - goal.min_improvement) * cost(twin_deployed, twin_deployed, goal):
        notes.append(f"No candidate in the trust region beats the deployed controller by {100 * goal.min_improvement:.0f} % on the logged motion: keep it.")
    else:
        proposed, twin_proposed = replace(best["controller"], label="fine-tuned"), best["score"]
        log(f"  proposal ({best['controller'].label}): twin stop p90 {twin_deployed.stop_p90_mrad:.3g} -> {twin_proposed.stop_p90_mrad:.3g} mrad, "
            f"tracking {twin_deployed.tracking_rms_mrad:.3g} -> {twin_proposed.tracking_rms_mrad:.3g} mrad")
    return Proposal(servo=servo, deployed=deployed, proposed=proposed, logged=logged, twin_deployed=twin_deployed, twin_proposed=twin_proposed, model=model,
                    drift=changed, learned_feedforward=learned, fidelity=fidelity, candidates=rows, notes=notes)
