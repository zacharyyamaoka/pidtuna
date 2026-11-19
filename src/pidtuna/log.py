"""The tuning log: every event a tune emits, in order, plus the traces behind them - watched live, saved, replayed, rendered.

``TuningEvent`` is one thing that happened: a stage (analytic, identify, sweep, refine, verify, ideal, arm; "tune" marks a joint's
start, its notes and its finish), the joint, the kind of event (a rung, a candidate, a pick ...), a label a person reads, the gains
tried, the tapes they played, the score, the gate verdicts and why, and the wall time since the log began. ``data`` carries the
numbers a stage adds (wn, zeta, cost, the identified model); ``traces`` indexes the runs kept in ``TuningLog.traces``.

``TuningLog.record`` stores an event and hands it to the observer at once, so whoever watches live and whoever replays later see
the same events in the same order. ``save(dir)`` writes ``events.jsonl`` and ``traces.npz``; ``load(dir)`` reads them back;
``replay(observer)`` re-emits every event; ``to_html(path)`` renders one self-contained page (``report.py``).

WHY a candidate keeps one trace, not all of them: a candidate plays every evaluation tape ``repeats`` times; its score already
pools them, and one run per candidate is what a person looks at. Sweep rungs, identification and the verify runs keep every trace.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import numpy as np

from .types import Controller, Feedforward, Gains, Score, Tape, Trace

EVENTS_FILE = "events.jsonl"
TRACES_FILE = "traces.npz"
TRACE_ARRAYS = ("t", "q", "qd", "tau_nm", "q_target", "qd_target", "tau_ff_nm")

Observer = Callable[["TuningEvent"], None]


def _plain(value: Any) -> Any:
    """JSON-ready: numpy scalars to Python, tuples to lists, mapping keys to strings - so an event in memory and the same event read
    back from disk are built from the same types."""

    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return [_plain(item) for item in value.tolist()]
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_plain(item) for item in value]
    return value


def _score_dict(score: Score) -> dict[str, Any]:
    return _plain(asdict(score))


def _score_from(document: Mapping[str, Any]) -> Score:
    known = {item.name for item in fields(Score)}
    values = {key: value for key, value in document.items() if key in known}
    values["by_class"] = dict(values.get("by_class") or {})
    return Score(**values)


def _gains_from(document: Mapping[str, Any]) -> Gains:
    return Gains(**{key: value for key, value in document.items() if key in ("kp", "kd", "ki", "ilimit")})


@dataclass(frozen=True)
class TuningEvent:
    """One step of a tune. ``gates``: the verdicts and the reasons (``{"rejected": [...]}`` for a candidate, ``{"rings": ..., "why":
    [...]}`` for a rung); ``data``: plain numbers and strings; ``traces``: indices into the log's traces."""

    stage: str
    joint: str
    kind: str
    label: str
    gains: Gains | None = None
    tapes: tuple[str, ...] = ()
    score: Score | None = None
    gates: Mapping[str, Any] = field(default_factory=dict)
    wall_s: float = 0.0
    data: Mapping[str, Any] = field(default_factory=dict)
    traces: tuple[int, ...] = ()

    def to_json(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "joint": self.joint,
            "kind": self.kind,
            "label": self.label,
            "gains": None if self.gains is None else _plain(asdict(self.gains)),
            "tapes": list(self.tapes),
            "score": None if self.score is None else _score_dict(self.score),
            "gates": _plain(self.gates),
            "wall_s": self.wall_s,
            "data": _plain(self.data),
            "traces": list(self.traces),
        }

    @classmethod
    def from_json(cls, document: Mapping[str, Any]) -> TuningEvent:
        return cls(
            stage=document["stage"],
            joint=document["joint"],
            kind=document["kind"],
            label=document["label"],
            gains=None if document.get("gains") is None else _gains_from(document["gains"]),
            tapes=tuple(document.get("tapes") or ()),
            score=None if document.get("score") is None else _score_from(document["score"]),
            gates=dict(document.get("gates") or {}),
            wall_s=float(document.get("wall_s", 0.0)),
            data=dict(document.get("data") or {}),
            traces=tuple(int(index) for index in document.get("traces") or ()),
        )


class TuningLog:
    """Every event of a tune in order, and the traces they point at. ``observer`` (or None: headless) sees each event as it is recorded."""

    def __init__(self, observer: Observer | None = None):
        self.events: list[TuningEvent] = []
        self.traces: list[Trace] = []
        self.observer = observer
        self._started = time.monotonic()
        self._index: dict[int, int] = {}  # id(trace) -> its index; the log holds every trace it indexes, so ids stay unique

    def __len__(self) -> int:
        return len(self.events)

    def __iter__(self):
        return iter(self.events)

    def add_traces(self, traces: Iterable[Trace]) -> tuple[int, ...]:
        """Keep these traces (once each) and return their indices."""

        out = []
        for trace in traces:
            index = self._index.get(id(trace))
            if index is None:
                index = self._index[id(trace)] = len(self.traces)
                self.traces.append(trace)
            out.append(index)
        return tuple(out)

    def emit(self, event: TuningEvent) -> TuningEvent:
        """Store a ready-made event and hand it to the observer."""

        self.events.append(event)
        if self.observer is not None:
            self.observer(event)
        return event

    def record(
        self,
        stage: str,
        joint: str,
        kind: str,
        label: str,
        *,
        gains: Gains | None = None,
        tapes: Sequence[Tape | str] = (),
        score: Score | None = None,
        gates: Mapping[str, Any] | None = None,
        data: Mapping[str, Any] | None = None,
        traces: Iterable[Trace] = (),
    ) -> TuningEvent:
        """Build an event (wall time now, traces kept), store it and hand it to the observer."""

        names = tuple(tape if isinstance(tape, str) else tape.name for tape in tapes)
        event = TuningEvent(stage=stage, joint=joint, kind=kind, label=label, gains=gains, tapes=names, score=score, gates=_plain(gates or {}),
                            wall_s=round(time.monotonic() - self._started, 6), data=_plain(data or {}), traces=self.add_traces(traces))  # fmt: skip
        return self.emit(event)

    def find(self, stage: str | None = None, kind: str | None = None, joint: str | None = None) -> list[TuningEvent]:
        return [event for event in self.events if (stage is None or event.stage == stage) and (kind is None or event.kind == kind)
                and (joint is None or event.joint == joint)]  # fmt: skip

    def traces_of(self, event: TuningEvent) -> list[Trace]:
        return [self.traces[index] for index in event.traces]

    def replay(self, observer: Observer) -> None:
        """Hand every event, in order, to ``observer`` - the same calls a live observer received."""

        for event in self.events:
            observer(event)

    def save(self, directory: str | Path) -> Path:
        """``events.jsonl`` (one event per line) and ``traces.npz`` (``<index>/<array>`` plus ``<index>/meta``) in ``directory``."""

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / EVENTS_FILE).open("w") as handle:
            for event in self.events:
                handle.write(json.dumps(event.to_json()) + "\n")
        arrays: dict[str, np.ndarray] = {}
        for index, trace in enumerate(self.traces):
            for name in TRACE_ARRAYS:
                arrays[f"{index:05d}/{name}"] = np.asarray(getattr(trace, name), float)
            meta = {"tape": _plain(asdict(trace.tape)), "label": trace.controller.label, "gains": _plain(asdict(trace.controller.gains)),
                    "feedforward": _plain(asdict(trace.controller.feedforward)), "cap": trace.torque_cap_nm, "prelude_s": trace.prelude_s,
                    "reason": trace.reason, "source": trace.source}  # fmt: skip
            arrays[f"{index:05d}/meta"] = np.array(json.dumps(meta))
        np.savez_compressed(directory / TRACES_FILE, **arrays)
        return directory

    @classmethod
    def load(cls, directory: str | Path) -> TuningLog:
        directory = Path(directory)
        log = cls()
        for line in (directory / EVENTS_FILE).read_text().splitlines():
            if line.strip():
                log.events.append(TuningEvent.from_json(json.loads(line)))
        path = directory / TRACES_FILE
        if path.is_file():
            with np.load(path) as stored:
                count = len({key.split("/")[0] for key in stored.files})
                for index in range(count):
                    meta = json.loads(str(stored[f"{index:05d}/meta"]))
                    tape = dict(meta["tape"])
                    tape["legs"] = tuple(tuple(leg) for leg in tape.get("legs") or ())
                    controller = Controller(_gains_from(meta["gains"]), Feedforward(**meta["feedforward"]), label=meta["label"])
                    trace = Trace(tape=Tape(**tape), controller=controller, **{name: stored[f"{index:05d}/{name}"] for name in TRACE_ARRAYS},
                                  torque_cap_nm=float(meta["cap"]), prelude_s=float(meta["prelude_s"]), reason=meta["reason"], source=meta["source"])
                    log.traces.append(trace)
                    log._index[id(trace)] = index
        return log

    def to_html(self, path: str | Path, *, title: str = "pidtuna tuning log") -> Path:
        """One self-contained page (inline SVG, no external files): every stage, rung and candidate. Angles in degrees, linear axes in mm."""

        from .report import render

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(render(self, title=title), encoding="utf-8")
        return path


