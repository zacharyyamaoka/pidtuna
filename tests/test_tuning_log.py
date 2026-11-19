"""The tuning log: an event survives JSON; one self-contained HTML page shows every stage in degrees (rotary) or mm (linear)."""

from __future__ import annotations

import json

from pidtuna.log import TuningEvent, TuningLog
from pidtuna.report import render
from pidtuna.types import Gains, Score


def test_a_linear_axis_reads_millimetres():
    log = TuningLog()
    log.record("tune", "belt", "start", "belt: tune", gains=Gains(1000.0, 50.0), data={"axis": "linear", "feedforward": "none"})
    blank = Score(stop_p50_mrad=1.5, stop_p90_mrad=2.0, stop_max_mrad=3.0, stops=4, tracking_rms_mrad=1.0, max_error_mrad=3.0, ringing_mrad=0.1,
                  chatter_nm=0.0, saturation=0.0, overshoot=0.0, complete=True)  # fmt: skip
    log.record("sweep", "belt", "rung", "sweep wn 20", gains=Gains(2000.0, 60.0), score=blank, gates={"rings": True, "why": ["ringing"]}, data={"wn": 20.0})
    page = render(log)
    assert "2 mm" in page and "0.1 mm" in page  # stop p90 and ringing: the log's mrad fields are mm on a linear axis
    assert "°" not in page and "N/mm" in page


def test_an_event_survives_json():
    event = TuningEvent(stage="refine", joint="j", kind="candidate", label="wn 3", gains=Gains(1.0, 0.1), tapes=("a", "b"), gates={"rejected": ["x"]},
                        wall_s=1.25, data={"cost": float("nan")}, traces=(0, 2))  # fmt: skip
    again = TuningEvent.from_json(json.loads(json.dumps(event.to_json())))
    assert again.to_json().keys() == event.to_json().keys() and again.gains == event.gains and again.tapes == event.tapes and again.traces == event.traces
