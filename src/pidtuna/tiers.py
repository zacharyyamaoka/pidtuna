"""Tiers: the same tuning, run three times against ever more real plants, each result seeding the next and real data flowing back.

    SIM       the twin built from the robot description and the identified joint models; every joint, any gain, no risk
    BENCH     one joint on the real robot, its partners held; the guard is centred on the SIM pick, not on the board's old gains
    DEPLOYED  the assembled robot in its working poses (``finetune``: logs, feedback-error-learned feed-forward, canary)

Every tier writes the SAME proposal format (``config.proposal``: board keys, host feed-forward, identified model, before/after)
wrapped in a ``TierRecord`` that says where it came from: the tier, the model version the plant ran, the data source and a UTC
stamp, plus the digest of the record that seeded it. The loop closes through ``reidentify``: a bench or deployed tier's traces
re-fit each joint's model, the update is blended into the prior by evidence (rows), and the next SIM run uses the new model -
so the sim's tuning improves as the model does, and ``prediction_gap`` measures whether it did.

``Ledger`` keeps all of it in one append-only JSON-lines file: records, model updates, and the lineage of any record.

Nothing here moves a joint or writes a board: it is bookkeeping and arithmetic over what the tuner and the plants return.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .identify import CONDITION_LIMIT, _solve, drift, identify, rows_of
from .types import Controller, Feedforward, Gains, PlantModel, Servo, Trace

SCHEMA = "pidtuna/tier-1"
MODEL_SCHEMA = "pidtuna/model-update-1"
TIERS = ("sim", "bench", "deployed")
# WHY 0.5-2x around the previous tier's pick: the pick passed its own gates with a gain margin; the next tier re-searches its
# neighbourhood on a plant the previous tier could only model, and an octave either way is what one tier's model error moves it.
NEXT_TIER_WIDEN = (0.5, 2.0)
# WHY a prior worth this many rows: a fresh identification on a short bench session (a few hundred moving rows) should move the
# model most of the way, a second session should not undo the first - rows on both sides make that a weighted mean.
DEFAULT_PRIOR_ROWS = 500
BLENDED_TERMS = ("inertia_kg_m2", "viscous_nm_s_rad", "coulomb_nm", "gravity_sin_nm", "gravity_cos_nm")


def utc_stamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=_plain)


def _plain(value: Any) -> Any:
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, (set, frozenset, tuple)):
        return list(value)
    raise TypeError(f"not JSON: {type(value).__name__}")


def _finite(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


@dataclass(frozen=True)
class Provenance:
    """Where a tier's result came from. ``model_version`` names the plant model the tier ran (a SIM tier) or the model the tier's
    seed was tuned on (BENCH, DEPLOYED); ``data_source`` names the motion the scores come from; ``parent`` is the digest of the
    record whose picks seeded this tier (None for a first SIM run)."""

    tier: str
    model_version: str
    data_source: str
    stamp: str = field(default_factory=utc_stamp)
    parent: str | None = None
    notes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.tier not in TIERS:
            raise ValueError(f"tier {self.tier!r} is not one of {TIERS}")
        if not self.model_version or not self.data_source:
            raise ValueError("a tier's provenance names its model version and its data source")


@dataclass(frozen=True)
class TierRecord:
    """One tier's result: per joint, the proposal (``config.proposal``'s schema), under one provenance."""

    provenance: Provenance
    joints: Mapping[str, Mapping[str, Any]]
    extra: Mapping[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        body = {"schema": SCHEMA, "provenance": asdict(self.provenance), "joints": _finite(dict(self.joints)), "extra": _finite(dict(self.extra))}
        return {**body, "digest": _digest(body)}

    @property
    def digest(self) -> str:
        return self.to_json()["digest"]

    @classmethod
    def from_json(cls, document: Mapping[str, Any]) -> TierRecord:
        if document.get("schema") != SCHEMA:
            raise ValueError(f"not a {SCHEMA} record: {document.get('schema')!r}")
        provenance = dict(document["provenance"])
        provenance["notes"] = tuple(provenance.get("notes", ()))
        record = cls(provenance=Provenance(**provenance), joints=document["joints"], extra=document.get("extra", {}))
        if document.get("digest") and document["digest"] != record.digest:
            raise ValueError(f"digest mismatch: stored {document['digest']}, content {record.digest} (the record was edited)")
        return record

    @property
    def tier(self) -> str:
        return self.provenance.tier

    def controller(self, joint: str, which: str = "tuned") -> Controller:
        """A joint's controller from its proposal (``which``: "tuned" or "baseline")."""

        return controller_from_dict(self.joints[joint][which])


def _digest(body: Mapping[str, Any]) -> str:
    return hashlib.sha256(_canonical(body).encode()).hexdigest()[:16]


def controller_from_dict(document: Mapping[str, Any]) -> Controller:
    """The inverse of ``config.controller_dict``."""

    gains = Gains(**{key: value for key, value in document["gains_si"].items() if key in ("kp", "kd", "ki", "ilimit")})
    feedforward = document.get("feedforward") or {}
    known = Feedforward.__dataclass_fields__
    return Controller(gains=gains, feedforward=Feedforward(**{key: value for key, value in feedforward.items() if key in known}),
                      label=document.get("label", ""))  # fmt: skip


def model_from_dict(document: Mapping[str, Any]) -> PlantModel:
    known = PlantModel.__dataclass_fields__
    values = {key: (math.nan if value is None and key in ("residual_nm", "condition") else value) for key, value in document.items() if key in known}
    values["ci95"] = {key: tuple(value) for key, value in (document.get("ci95") or {}).items()}
    return PlantModel(**values)


def record(
    tier: str,
    proposals: Mapping[str, Mapping[str, Any]],
    *,
    model_version: str,
    data_source: str,
    parent: TierRecord | str | None = None,
    stamp: str | None = None,
    notes: Sequence[str] = (),
    extra: Mapping[str, Any] | None = None,
) -> TierRecord:
    """Wrap one tier's per-joint proposals (``config.proposal`` documents, keyed by joint) with their provenance."""

    parent_digest = parent.digest if isinstance(parent, TierRecord) else parent
    provenance = Provenance(tier=tier, model_version=model_version, data_source=data_source, stamp=stamp or utc_stamp(),
                            parent=parent_digest, notes=tuple(notes))  # fmt: skip
    return TierRecord(provenance=provenance, joints=dict(proposals), extra=dict(extra or {}))


def next_tier(tier: str) -> str | None:
    index = TIERS.index(tier)
    return TIERS[index + 1] if index + 1 < len(TIERS) else None


def seed_servo(servo: Servo, previous: TierRecord, *, widen: tuple[float, float] = NEXT_TIER_WIDEN, ceiling: float | None = None,
               kd_ceiling: float | None = None) -> tuple[Servo, Controller]:
    """The next tier's servo and its seed from the previous tier's pick for this joint.

    The servo keeps its as-found gains (the next tier's before/after stays against what the joint runs now); its kp and kd guards
    are widened, each on its own, so the search covers ``widen`` around the previous pick AND the as-found gains. ``ceiling`` caps
    the kp guard's top (a multiple of the as-found gains) for a plant whose owner sets a hard limit, ``kd_ceiling`` kd's (default:
    ``ceiling``); the seed is clipped into the guard.
    """

    if servo.name not in previous.joints:
        raise KeyError(f"{servo.name!r} has no proposal in the {previous.tier} record {previous.digest}")
    pick = previous.controller(servo.name)
    ratios = [pick.gains.kp / servo.gains.kp if servo.gains.kp > 0 else 1.0, pick.gains.kd / servo.gains.kd if servo.gains.kd > 0 else 1.0]
    old_kp, old_kd = servo.envelope.gain_scale_range, servo.envelope.kd_range

    def around(ratio: float, old: tuple[float, float], top: float | None) -> tuple[float, float]:
        low, high = min(1.0, widen[0] * ratio, old[0]), max(1.0, widen[1] * ratio, old[1])
        return low, (min(high, top) if top is not None else high)

    kp_range = around(ratios[0], old_kp, ceiling)
    kd_range = around(ratios[1], old_kd, kd_ceiling if kd_ceiling is not None else ceiling)
    seeded = replace(servo, envelope=replace(servo.envelope, gain_scale_range=kp_range, kd_scale_range=kd_range))

    def clip(value: float, as_found: float, bounds: tuple[float, float]) -> float:
        return value if as_found <= 0 else min(max(value, bounds[0] * as_found), bounds[1] * as_found)

    seed = replace(pick, gains=replace(pick.gains, kp=clip(pick.gains.kp, servo.gains.kp, kp_range), kd=clip(pick.gains.kd, servo.gains.kd, kd_range)),
                   label=f"seed from {previous.tier} {previous.digest}")  # fmt: skip
    return seeded, seed


@dataclass(frozen=True)
class ModelUpdate:
    """A joint's model before and after one batch of real (or newer simulated) data, and the evidence behind it."""

    joint: str
    prior: PlantModel
    measured: PlantModel
    posterior: PlantModel
    prior_rows: float
    measured_rows: int
    provenance: Provenance
    version: str

    @property
    def drift(self) -> dict[str, float]:
        return drift(self.prior, self.posterior)

    def to_json(self) -> dict[str, Any]:
        from .config import model_dict

        return _finite({"schema": MODEL_SCHEMA, "joint": self.joint, "version": self.version, "provenance": asdict(self.provenance),
                        "prior": model_dict(self.prior), "measured": model_dict(self.measured), "posterior": model_dict(self.posterior),
                        "prior_rows": self.prior_rows, "measured_rows": self.measured_rows, "drift": self.drift})  # fmt: skip

    @classmethod
    def from_json(cls, document: Mapping[str, Any]) -> ModelUpdate:
        provenance = dict(document["provenance"])
        provenance["notes"] = tuple(provenance.get("notes", ()))
        return cls(joint=document["joint"], prior=model_from_dict(document["prior"]), measured=model_from_dict(document["measured"]),
                   posterior=model_from_dict(document["posterior"]), prior_rows=document["prior_rows"], measured_rows=document["measured_rows"],
                   provenance=Provenance(**provenance), version=document["version"])  # fmt: skip


def blend(prior: PlantModel, measured: PlantModel, *, prior_rows: float) -> PlantModel:
    """The evidence-weighted mean of the prior and a fresh fit, term by term (weights: rows behind each).

    A refused fit (``measured.source`` starts with "prior", or no rows) leaves the prior unchanged. A term the fit could not see
    (gravity dropped: both gravity terms exactly 0 while the prior has some) keeps the prior's value.
    """

    if measured.rows <= 0 or measured.source.startswith("prior"):
        return replace(prior, source=f"{prior.source} (fit refused: kept)")
    weight = measured.rows / (measured.rows + max(prior_rows, 0.0))
    gravity_seen = not ("gravity dropped" in measured.source)
    values = {}
    for term in BLENDED_TERMS:
        old, new = getattr(prior, term), getattr(measured, term)
        if term.startswith("gravity") and not gravity_seen:
            values[term] = old
        else:
            values[term] = (1.0 - weight) * old + weight * new
    return replace(prior, **values, rows=int(prior.rows + measured.rows), residual_nm=measured.residual_nm, condition=measured.condition,
                   source=f"blended ({weight:.0%} new data)", ci95=measured.ci95)  # fmt: skip


def reidentify(
    joint: str,
    prior: PlantModel,
    traces: Iterable[Trace],
    *,
    provenance: Provenance,
    version: str,
    prior_rows: float | None = None,
    friction_fallback: bool = True,
    **identify_options: Any,
) -> ModelUpdate:
    """Re-fit one joint's model on new traces and blend it into the prior: the step that carries real data back into the SIM tier.

    ``prior_rows`` is the evidence the prior stands on (default: its own ``rows``, or ``DEFAULT_PRIOR_ROWS`` for a model that came
    from a description, with no rows). ``identify_options`` go to ``identify`` (band, torque delay, linear ...). When the full fit
    refuses (constant-speed jogs never excite inertia), ``friction_fallback`` fits friction alone with the prior's J and gravity.
    """

    traces = list(traces)
    measured = identify(traces, priors=prior, **identify_options)
    if measured.source.startswith("prior") and friction_fallback:
        measured = identify_friction(traces, prior, **{key: value for key, value in identify_options.items() if key in FRICTION_OPTIONS})
    weight_rows = prior_rows if prior_rows is not None else (prior.rows or DEFAULT_PRIOR_ROWS)
    posterior = blend(prior, measured, prior_rows=weight_rows)
    return ModelUpdate(joint=joint, prior=prior, measured=measured, posterior=posterior, prior_rows=float(weight_rows),
                       measured_rows=int(measured.rows), provenance=provenance, version=version)  # fmt: skip


FRICTION_OPTIONS = ("band_rad_s", "sample_phase", "torque_delay_s", "linear")


def identify_friction(traces: Iterable[Trace], prior: PlantModel, **options: Any) -> PlantModel:
    """Viscous + Coulomb only, with the prior's inertia and gravity subtracted from the torque: what slow constant-speed motion
    (a jog, a homing seek) can tell. Returns a model whose ``source`` says so; refuses (``source="prior ..."``, rows 0) when there
    are too few moving rows or both directions are not seen (Coulomb and an offset are then the same column)."""

    matrix, torque = rows_of(list(traces), **options)
    if len(torque) < 50:
        return replace(prior, rows=0, source=f"prior ({len(torque)} moving rows for a friction fit)")
    signs = np.sign(matrix[:, 2])
    if not (np.any(signs > 0) and np.any(signs < 0)):
        return replace(prior, rows=0, source="prior (one direction only: Coulomb not separable)")
    residual_torque = torque - matrix[:, 0] * prior.inertia_kg_m2 - matrix[:, 3] * prior.gravity_sin_nm - matrix[:, 4] * prior.gravity_cos_nm
    solution, condition, residual = _solve(matrix, residual_torque, [1, 2])
    if condition > CONDITION_LIMIT:
        return replace(prior, rows=0, source=f"prior (friction fit ill-conditioned, cond {condition:.0f})")
    return replace(prior, viscous_nm_s_rad=max(0.0, float(solution[1])), coulomb_nm=max(0.0, float(solution[2])), rows=int(len(torque)),
                   residual_nm=residual, condition=condition, source="identified friction (J, gravity from the prior; gravity dropped (not excited))", ci95={})  # fmt: skip


def prediction_gap(predicted: TierRecord, observed: TierRecord, joint: str, *, metric: str = "stop_p90_mrad", which: str = "after") -> float | None:
    """How far a tier's prediction was from what the next tier measured for the same joint: observed / predicted for ``metric``
    of the ``which`` score ("after": the tuned controller; "before": the as-found one). 1.0 is a perfect model; None when either
    side has no finite value. The loop's own KPI: it should approach 1 as re-identification improves the SIM tier's model."""

    try:
        expected = predicted.joints[joint][which][metric]
        seen = observed.joints[joint][which][metric]
    except (KeyError, TypeError):
        return None
    if expected is None or seen is None or not math.isfinite(expected) or not math.isfinite(seen) or expected <= 0:
        return None
    return float(seen / expected)


class Ledger:
    """One append-only JSON-lines file of tier records and model updates. Lines are never rewritten; a correction is a new line."""

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def _append(self, document: Mapping[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as handle:
            handle.write(_canonical(document) + "\n")

    def add(self, item: TierRecord | ModelUpdate) -> str:
        document = item.to_json()
        self._append(document)
        return document.get("digest") or document["version"]

    def lines(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        return [json.loads(line) for line in self.path.read_text().splitlines() if line.strip()]

    def records(self, tier: str | None = None) -> list[TierRecord]:
        out = [TierRecord.from_json(line) for line in self.lines() if line.get("schema") == SCHEMA]
        return [item for item in out if tier is None or item.tier == tier]

    def models(self, joint: str | None = None) -> list[ModelUpdate]:
        out = [ModelUpdate.from_json(line) for line in self.lines() if line.get("schema") == MODEL_SCHEMA]
        return [item for item in out if joint is None or item.joint == joint]

    def latest(self, tier: str | None = None) -> TierRecord | None:
        found = self.records(tier)
        return found[-1] if found else None

    def model(self, joint: str, default: PlantModel | None = None) -> PlantModel | None:
        """The newest posterior for a joint (``default`` when no update was ever recorded)."""

        found = self.models(joint)
        return found[-1].posterior if found else default

    def lineage(self, digest: str) -> list[TierRecord]:
        """The record and every ancestor it was seeded from, newest first."""

        by_digest = {item.digest: item for item in self.records()}
        chain, seen = [], set()
        while digest and digest in by_digest and digest not in seen:
            seen.add(digest)
            chain.append(by_digest[digest])
            digest = by_digest[digest].provenance.parent
        return chain
