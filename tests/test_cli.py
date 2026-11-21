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
    # no relative range by default: the lever's tune reaches the objective's damping band and is graded (the old 0.25-2x default kept it)
    assert document["joints"]["lever"]["changes"] and document["joints"]["lever"]["ideal"]["ungraded"] is None
    log = TuningLog.load(tmp_path / "log")
    assert log.find(stage="verify", kind="result") and log.traces
    assert (tmp_path / "report.html").read_text().startswith("<!doctype html>")


def test_sim_lever_under_a_narrow_range_never_delivers_outside_the_band_and_says_why_it_cannot_be_graded(tmp_path):
    """``pidtuna sim lever --guard 0.25,2``, a caller's 0.25-2x gain range (the old default): no kd inside it reaches the objective's
    damping band (at most zeta ~0.2 on a 0.12 kg.m2 lever), so the search has no admissible candidate. The tune used to deliver zeta 0.22
    anyway and the oracle printed regret nan. It must keep the as-found gains, say the range is why, and report the empty search set in
    words."""

    import json
    import math

    from pidtuna.cli import main
    from pidtuna.types import Objective

    assert main(["sim", "lever", "--guard", "0.25,2", "--out", str(tmp_path)]) == 0
    text = (tmp_path / "log.txt").read_text()
    document = json.loads((tmp_path / "gains.json").read_text())
    joint = document["joints"]["lever"]
    low, high = Objective().damping_band
    tuned = joint["tuned"] if "tuned" in joint else None
    assert not joint["changes"], f"delivered new gains outside the band: {tuned}"
    assert "regret nan" not in text.lower()
    assert "no admissible candidate" in text
    ideal = joint["ideal"]
    assert ideal["ungraded"] and "no admissible candidate" in ideal["ungraded"]
    assert ideal["regret"] is None or not math.isfinite(ideal["regret"])
    assert "damping band" in text and "kept the as-found gains" in text
