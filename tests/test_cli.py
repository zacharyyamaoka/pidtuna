"""The CLI: a simulated joint's run writes gains.json (no feed-forward in it), the replayable log directory and report.html."""

from __future__ import annotations

import json

from pidtuna import TuningLog
from pidtuna.cli import main


def test_the_cli_writes_gains_json_the_log_and_the_report(tmp_path):
    assert main(["sim", "lever", "--out", str(tmp_path)]) == 0
    document = json.loads((tmp_path / "gains.json").read_text())
    assert document["schema"] == "pidtuna/gains-1" and set(document["joints"]) == {"lever"}
    assert "feedforward" not in (tmp_path / "gains.json").read_text()
    assert document["joints"]["lever"]["ideal"]["search"]["gains_si"]["kp"] > 0  # the sim knows its truth: the oracle is filled
    log = TuningLog.load(tmp_path / "log")
    assert log.find(stage="verify", kind="result") and log.traces
    assert (tmp_path / "report.html").read_text().startswith("<!doctype html>")
