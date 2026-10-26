"""In from a deployment record, out to a config: the "RobotConfig with improved values" end of the tuner.

In: a deployment record's component (``{"id", "can_id", "moteus_config": {"kp", "kd", "ki", "ilimit", "rotor_to_output_ratio"}}``)
plus the envelope the joint may move in, becomes a ``Servo``.

Out: a proposal (schema ``pidtuna/proposal-1``): the board keys in moteus' native units (what a person's config write sets),
the host-side feed-forward the command path adds (moteus has no friction feed-forward of its own), the identified model and
before/after on held-out tapes. Nothing here writes a board: writing it - with a config backup, a read-back and a restore on
mismatch - is the deployment's own tool's job.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .types import ArmResult, Controller, Envelope, Gains, PlantModel, Score, Servo, Trace, TuneResult

SCHEMA = "pidtuna/proposal-1"
BOARD_KEYS = {"kp": "servo.pid_position.kp", "kd": "servo.pid_position.kd", "ki": "servo.pid_position.ki", "ilimit": "servo.pid_position.ilimit"}


def servo_from_component(
    component: Mapping[str, Any],
    *,
    envelope: Envelope,
    torque_limit_nm: float,
    template: Servo | None = None,
    command_rate_hz: float = 100.0,
) -> Servo:
    """A ``Servo`` from a deployment record component; the record's gains are the board's (output frame: the record's
    ``rotor_to_output_ratio`` is set, so moteus' revolutions are output revolutions)."""

    config = component["moteus_config"]
    # ilimit read too (else a record carrying ilimit 0.8 would load as None)
    gains = Gains.from_moteus(float(config["kp"]), float(config["kd"]), float(config.get("ki") or 0.0),
                              None if config.get("ilimit") is None else float(config["ilimit"]))
    ratio = float(config.get("rotor_to_output_ratio") or 1.0)
    base = template or Servo(name=str(component.get("id") or f"can{component['can_id']}"), gains=gains, envelope=envelope, torque_limit_nm=torque_limit_nm)
    return replace(
        base,
        name=str(component.get("id") or base.name),
        gains=gains,
        envelope=envelope,
        torque_limit_nm=torque_limit_nm,
        command_rate_hz=command_rate_hz,
        can_id=int(component["can_id"]),
        gear_ratio=1.0 / ratio if ratio else base.gear_ratio,
        notes=tuple(base.notes) + (f"record: {component.get('gearbox', '')} / {component.get('motor', '')}".strip(),),
    )


def load_component(record: Path, can_id: int) -> dict[str, Any]:
    document = json.loads(Path(record).read_text())
    return next(component for component in document["components"] if int(component.get("can_id", -1)) == int(can_id))


def _clean(value: Any) -> Any:
    if isinstance(value, float):
        return None if math.isnan(value) or math.isinf(value) else round(value, 6)
    if isinstance(value, dict):
        return {key: _clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(item) for item in value]
    if isinstance(value, np.generic):
        return _clean(value.item())
    return value


def controller_dict(controller: Controller) -> dict[str, Any]:
    return {"label": controller.label, "gains_si": asdict(controller.gains), "board": controller.gains.to_moteus(),
            "feedforward": None if controller.feedforward.is_zero else asdict(controller.feedforward)}


def score_dict(score: Score) -> dict[str, Any]:
    return _clean(score.as_dict())


def model_dict(model: PlantModel) -> dict[str, Any]:
    return _clean({**{key: value for key, value in asdict(model).items() if key != "ci95"}, "ci95": {key: list(value) for key, value in model.ci95.items()}})


def proposal(result: TuneResult) -> dict[str, Any]:
    """The tune as a reviewable config proposal: what to write, what it buys, and how it was found."""

    board_now, board_new = result.baseline.gains.to_moteus(), result.tuned.gains.to_moteus()
    # WHY .get: a bounded integrator adds ilimit, which an as-found Gains may not carry
    changed = {BOARD_KEYS[key]: round(value, 4) for key, value in board_new.items()
               if board_now.get(key) is None or not math.isclose(value, board_now[key], rel_tol=1e-6, abs_tol=1e-9)}
    return _clean({
        "schema": SCHEMA,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "servo": result.servo.name,
        "can_id": result.servo.can_id,
        "changes": bool(changed) or result.tuned.feedforward != result.baseline.feedforward,
        "board_set": changed,
        "board_before": {BOARD_KEYS[key]: round(value, 4) for key, value in board_now.items()},
        "host_feedforward": None if result.tuned.feedforward.is_zero else asdict(result.tuned.feedforward),
        "baseline": controller_dict(result.baseline),
        "tuned": controller_dict(result.tuned),
        "model": model_dict(result.model),
        "before": score_dict(result.before),
        "after": score_dict(result.after),
        "verdict": result.verdict,
        "notes": result.notes,
        "sweep": [{key: value for key, value in row.items() if key not in ("score",)} for row in result.sweep],
        "candidates": [{"pass": row["pass"], "label": row["controller"].label, "wn": row["wn"], "zeta": row["zeta"], "cost": row["cost"],
                        "rejected": row["rejected"], "stop_p90_mrad": row["score"].stop_p90_mrad, "tracking_rms_mrad": row["score"].tracking_rms_mrad,
                        "board": row["controller"].gains.to_moteus(), "feedforward": None if row["controller"].feedforward.is_zero else asdict(row["controller"].feedforward)}
                       for row in result.candidates],
    })


def arm_proposal(result: ArmResult) -> dict[str, Any]:
    return _clean({
        "schema": SCHEMA,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "arm": result.arm.name,
        "joints": {name: proposal(joint) for name, joint in result.joints.items()},
        "arm_before": {name: score_dict(score) for name, score in result.before.items()},
        "arm_after": {name: score_dict(score) for name, score in result.after.items()},
        "notes": result.notes,
    })


def save_traces(path: Path, traces: Mapping[str, list[Trace] | Trace]) -> Path:
    """Every trace as arrays in one .npz (``<group>/<index>/<field>``), for the report and later scoring."""

    arrays: dict[str, np.ndarray] = {}
    for group, items in traces.items():
        for index, trace in enumerate([items] if isinstance(items, Trace) else items):
            for name in ("t", "q", "qd", "tau_nm", "q_target", "qd_target", "tau_ff_nm"):
                arrays[f"{group}/{index:03d}/{name}"] = getattr(trace, name)
            arrays[f"{group}/{index:03d}/meta"] = np.array(json.dumps({"tape": trace.tape.name, "class": trace.tape.motion_class,
                                                                        "controller": trace.controller.label, "reason": trace.reason,
                                                                        "prelude_s": trace.prelude_s, "cap": trace.torque_cap_nm}))
    np.savez_compressed(path, **arrays)
    return path
