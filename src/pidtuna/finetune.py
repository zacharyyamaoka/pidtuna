"""``fine_tune(servo, deployed, logs)``: improve a deployed joint's kp and kd from the motion it already made - no extra moves.

Much of the tuning can happen once the robot is deployed, on real in-distribution data: the deployed robot's own repeated
paths. The loop:

1. score     the logs as they ran: the deployed gains' real error on real work, per motion class.
2. drift     re-identify the joint from the same rows (friction rises with wear and heat, a gripper adds inertia) and
             report each term's change against the commissioning model - a signal for the model side, whose feed-forward it is.
3. twin      rebuild the joint from the re-identified model, check the twin reproduces the logs' tracking error, then
             search a trust region of (wn, zeta) around the deployed gains on the LOGGED tapes (in distribution, never new motion),
             under the deployed feed-forward held fixed.
4. propose   only a predicted improvement of at least ``min_improvement`` from a twin that matched the logs; with a canary
             rule for the live check: keep it if the next logs' cost is at most halfway to the prediction, else roll back.

WHY no feed-forward learning here: the feed-forward is the model's job (two-degree-of-freedom control); the tuner owns only the
feedback terms, so a worn joint's friction shows up as drift for the model to absorb, and the gains are re-fitted around it.

WHY a twin and a trust region, not online adaptation: a deployed robot cannot be allowed to wander the gain space while it
works. Every candidate is tried on a model first; the robot only ever sees one small, checked step at a time.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from . import gains as gainlib
from .identify import drift, identify
from .plant import run_many
from .score import score
from .tune import cost, rejections
from .types import AS_DESCRIBED, Controller, Feedforward, Gains, Objective, Plant, PlantModel, Score, Servo, Tape, Trace, held_feedforward

TWIN_FIDELITY = 0.30  # the twin's tracking RMS within 30 % of the logs' under the deployed gains
WN_STEPS = (0.85, 1.0, 1.15)
ZETA_STEPS = (-0.1, 0.0, 0.1)


@dataclass
class Proposal:
    servo: Servo
    deployed: Gains
    proposed: Gains
    logged: Score
    twin_deployed: Score
    twin_proposed: Score
    model: PlantModel
    drift: dict[str, float]
    fidelity: float
    candidates: list[dict[str, Any]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def changes(self) -> bool:
        return self.proposed != self.deployed

    @property
    def predicted_gain(self) -> float:
        """Predicted cost ratio, proposed over deployed, on the twin (lower is better)."""

        return cost(self.twin_proposed, self.twin_deployed, Objective()) / cost(self.twin_deployed, self.twin_deployed, Objective())

    def canary(self, after_logs: Sequence[Trace], objective: Objective | None = None) -> dict[str, Any]:
        """Keep the proposal if the live logs since it went in cost at most halfway between before and the prediction."""

        objective = objective or Objective()
        live = score(after_logs)
        ratio = cost(live, self.logged, objective) / cost(self.logged, self.logged, objective)
        threshold = 1.0 - 0.5 * (1.0 - self.predicted_gain)
        return {"live": live, "ratio": ratio, "threshold": threshold, "keep": ratio <= threshold}


def _evaluate(twin: Plant, controllers: Sequence[Controller], tapes_logged: Sequence[Tape]) -> list[Score]:
    jobs = [(tape, controller) for controller in controllers for tape in tapes_logged]
    traces = run_many(twin, jobs)
    count = len(tapes_logged)
    return [score(traces[index * count : (index + 1) * count]) for index in range(len(controllers))]


def fine_tune(
    servo: Servo,
    deployed: Gains,
    logs: Sequence[Trace],
    twin: Callable[[PlantModel], Plant],
    objective: Objective | None = None,
    *,
    feedforward: Feedforward | None = AS_DESCRIBED,
    commissioning: PlantModel | None = None,
    sample_phase: float = 0.5,
    log: Callable[[str], None] = lambda _: None,
) -> Proposal:
    """A checked, small kp/kd proposal for a deployed joint from its logs; ``twin(model)`` builds a plant from a joint model.
    ``feedforward``: what the deployed command path adds (default: ``servo.feedforward``), held fixed on the twin as it was in the logs."""

    objective = objective or Objective()
    ff = held_feedforward(feedforward, servo)
    notes: list[str] = []
    logged = score(logs)
    log(f"{servo.name}: {len(logs)} logged motions; as deployed: stop p90 {logged.stop_p90_mrad:.3g} mrad, tracking {logged.tracking_rms_mrad:.3g} mrad")

    model = identify(logs, priors=commissioning, sample_phase=sample_phase, linear=servo.linear)
    changed = drift(commissioning, model) if commissioning else {}
    if changed:
        log("  drift since commissioning: " + ", ".join(f"{name} {100 * value:+.0f} %" for name, value in changed.items() if not math.isnan(value)))

    plant = twin(model)
    logged_tapes = list({trace.tape: None for trace in logs})
    deployed_controller = Controller(deployed, ff, label="deployed")
    twin_deployed, = _evaluate(plant, [deployed_controller], logged_tapes)
    fidelity = abs(twin_deployed.tracking_rms_mrad / logged.tracking_rms_mrad - 1.0) if logged.tracking_rms_mrad else math.inf
    log(f"  twin under the deployed gains: tracking {twin_deployed.tracking_rms_mrad:.3g} mrad vs logged {logged.tracking_rms_mrad:.3g} "
        f"({100 * fidelity:.0f} % apart)")

    wn, zeta = gainlib.bandwidth_of(deployed, model)
    candidates: list[Controller] = []
    for wn_step in WN_STEPS:
        for zeta_step in ZETA_STEPS:
            gains, _ = gainlib.guarded(model, servo, wn=wn * wn_step, zeta=max(0.3, zeta + zeta_step))
            if all(gains != other.gains for other in candidates):
                candidates.append(Controller(gains, ff, label=f"wn x{wn_step:g} zeta {max(0.3, zeta + zeta_step):.2f}"))
    results = _evaluate(plant, candidates, logged_tapes)
    rows = []
    for candidate, result in zip(candidates, results):
        reasons = rejections(result, twin_deployed, objective, ringing_mrad=max(3 * twin_deployed.ringing_mrad, 0.05), chatter_nm=max(1.5 * twin_deployed.chatter_nm, 0.02))
        rows.append({"gains": candidate.gains, "label": candidate.label, "score": result, "cost": cost(result, twin_deployed, objective), "rejected": reasons})
    usable = [row for row in rows if not row["rejected"]]
    best = min(usable, key=lambda row: row["cost"]) if usable else None
    proposed, twin_proposed = deployed, twin_deployed
    if fidelity > TWIN_FIDELITY:
        notes.append(f"The twin rebuilt from the logs is {100 * fidelity:.0f} % off their tracking error (> {100 * TWIN_FIDELITY:.0f} %): no proposal "
                     "until it matches - collect more varied motion or a start-up identification.")
    elif best is None or best["cost"] > (1.0 - objective.min_improvement) * cost(twin_deployed, twin_deployed, objective):
        notes.append(f"No candidate in the trust region beats the deployed gains by {100 * objective.min_improvement:.0f} % on the logged motion: keep them.")
    else:
        proposed, twin_proposed = best["gains"], best["score"]
        log(f"  proposal ({best['label']}): twin stop p90 {twin_deployed.stop_p90_mrad:.3g} -> {twin_proposed.stop_p90_mrad:.3g} mrad, "
            f"tracking {twin_deployed.tracking_rms_mrad:.3g} -> {twin_proposed.tracking_rms_mrad:.3g} mrad")
    return Proposal(servo=servo, deployed=deployed, proposed=proposed, logged=logged, twin_deployed=twin_deployed, twin_proposed=twin_proposed, model=model,
                    drift=changed, fidelity=fidelity, candidates=rows, notes=notes)
