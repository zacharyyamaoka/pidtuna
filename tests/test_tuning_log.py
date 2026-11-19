"""The tuning log: what an observer saw live is what ``tuning.log`` holds; a saved log loads and replays the same events; one
self-contained HTML page shows every stage in degrees (rotary) or mm (linear)."""

from __future__ import annotations

import json
import re

import numpy as np

from pidtuna import Gains, TuningEvent, TuningLog
from pidtuna.report import render
from pidtuna.types import Score


def test_the_observer_receives_the_events_the_log_holds_in_order(lever_nominal):
    _, _, tuning, events, _ = lever_nominal
    assert events and events == tuning.log.events  # the very same objects, in the same order
    stages = [event.stage for event in events]
    for stage in ("identify", "sweep", "refine", "verify"):
        assert stage in stages, stage
    assert stages.index("identify") < stages.index("sweep") < stages.index("verify")
    assert events[0].kind == "start" and events[-1].kind == "done"
    assert [event.wall_s for event in events] == sorted(event.wall_s for event in events)


def test_a_saved_log_loads_and_replays_the_same_events(lever_nominal, tmp_path):
    _, _, tuning, events, feedforward = lever_nominal
    tuning.log.save(tmp_path / "log")
    assert (tmp_path / "log" / "events.jsonl").is_file() and (tmp_path / "log" / "traces.npz").is_file()
    loaded = TuningLog.load(tmp_path / "log")
    replayed = []
    loaded.replay(replayed.append)
    assert [event.to_json() for event in replayed] == [event.to_json() for event in events]
    assert len(loaded.traces) == len(tuning.log.traces)
    for original, again in zip(tuning.log.traces, loaded.traces):
        assert again.tape == original.tape and again.controller.gains == original.controller.gains and again.reason == original.reason
        assert np.array_equal(again.q, original.q) and np.array_equal(again.tau_ff_nm, original.tau_ff_nm)
        assert again.controller.feedforward == feedforward  # what was held fixed travels with every run
    rung = loaded.find(stage="sweep", kind="rung")[0]
    assert rung.score is not None and isinstance(rung.gains, Gains) and loaded.traces_of(rung)


def test_the_html_page_is_self_contained_and_reads_degrees(lever_nominal, tmp_path):
    servo, _, tuning, _, _ = lever_nominal
    page = tuning.log.to_html(tmp_path / "report.html").read_text()
    assert page.startswith("<!doctype html>") and page.count("<svg") >= 4
    assert not re.search(r"https?://", page) and "<script" not in page and "<link" not in page and "<img" not in page
    assert "°" in page and "N·m/deg" in page and "mrad" not in page and "rad/s" not in page
    for stage in ("Identify", "Sweep", "Refine", "Verify"):
        assert stage in page, stage
    assert servo.name in page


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
