"""In from a deployment record, out to a config: the "RobotConfig with improved values" end of the tuner.

In: a deployment record's component (``{"id", "can_id", "moteus_config": {"kp", "kd", "ki", "ilimit", "rotor_to_output_ratio"}}``)
plus the envelope the joint may move in, becomes a ``Servo``.

Out: ``gains.json`` (schema ``pidtuna/gains-1``): per joint, the tuned PD terms in SI and in moteus' native units, the board keys a
person's config write sets, the J and b the gains were mapped from, before/after on held-out tapes and the oracle where a sim knew its
truth. No feed-forward: it was an input, held fixed. Nothing here writes a board: writing it - with a config backup, a read-back and a
restore on mismatch - is the deployment's own tool's job.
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

from .types import Arm, Envelope, Gains, IdealResult, PlantModel, Score, Servo, Trace, Tuning

SCHEMA = "pidtuna/gains-1"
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


def gains_dict(gains: Gains) -> dict[str, Any]:
    return {"gains_si": asdict(gains), "board": gains.to_moteus()}


def score_dict(score: Score) -> dict[str, Any]:
    return _clean(score.as_dict())


def model_dict(model: PlantModel) -> dict[str, Any]:
    return _clean({**{key: value for key, value in asdict(model).items() if key != "ci95"}, "ci95": {key: list(value) for key, value in model.ci95.items()}})


MAPPING_TERMS = ("inertia_kg_m2", "viscous_nm_s_rad", "stiffness_nm_rad")


def mapping_model_dict(model: PlantModel) -> dict[str, Any]:
    """The identified terms that mapped (wn, zeta) to (kp, kd) - J, b, k - and how well they were identified. WHY not the whole fit: its
    Coulomb and gravity are nuisance terms that kept J and b unbiased; written out they would read as a feed-forward the tuner never owns."""

    return _clean({**{key: getattr(model, key) for key in MAPPING_TERMS}, "source": model.source, "rows": model.rows, "condition": model.condition,
                   "residual_nm": model.residual_nm, "linear": model.linear, "ci95": {key: list(value) for key, value in model.ci95.items() if key in MAPPING_TERMS}})  # fmt: skip


def ideal_dict(ideal: IdealResult | None) -> dict[str, Any] | None:
    if ideal is None:
        return None
    return _clean({"closed_form": None if ideal.closed_form is None else gains_dict(ideal.closed_form), "closed_form_cost": ideal.closed_form_cost,
                   "search": gains_dict(ideal.search), "search_cost": ideal.search_cost, "tuned_cost": ideal.tuned_cost, "regret": ideal.regret,
                   "candidates": ideal.candidates, "ungraded": ideal.ungraded})  # fmt: skip


def joint_document(tuning: Tuning, servo: Servo) -> dict[str, Any]:
    """One joint of a tune as a reviewable gains change: what to write, what it buys, and against what ceiling."""

    name = servo.name
    tuned = tuning.gains[name]
    board_now, board_new = servo.gains.to_moteus(), tuned.to_moteus()
    # WHY .get: a board-spelled pick adds ilimit 0, which an as-found Gains may not carry
    changed = {BOARD_KEYS[key]: round(value, 4) for key, value in board_new.items()
               if board_now.get(key) is None or not math.isclose(value, board_now[key], rel_tol=1e-6, abs_tol=1e-9)}
    return _clean({
        "joint": name,
        "can_id": servo.can_id,
        "axis": servo.axis,
        "changes": bool(changed),
        "board_set": changed,
        "board_before": {BOARD_KEYS[key]: round(value, 4) for key, value in board_now.items()},
        "as_found": gains_dict(servo.gains),
        "tuned": gains_dict(tuned),
        "model": mapping_model_dict(tuning.models[name]) if name in tuning.models else None,
        "before": score_dict(tuning.before[name]) if name in tuning.before else None,
        "after": score_dict(tuning.after[name]) if name in tuning.after else None,
        "ideal": ideal_dict((tuning.ideal or {}).get(name)),
        "verdict": tuning.verdicts.get(name, {}),
    })


def gains_document(tuning: Tuning, robot: Servo | Arm) -> dict[str, Any]:
    """``gains.json``: every joint's ``joint_document`` under one schema, the same shape for one servo and for an arm."""

    servos = robot.joints if isinstance(robot, Arm) else (robot,)
    return _clean({
        "schema": SCHEMA,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "robot": robot.name,
        "joints": {servo.name: joint_document(tuning, servo) for servo in servos},
        "notes": tuning.notes,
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
