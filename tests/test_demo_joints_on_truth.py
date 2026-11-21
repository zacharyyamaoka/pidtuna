"""Every demo joint ``pidtuna sim`` runs (the quickstart and the CLI page run ``pidtuna sim lever``) delivers gains that pass every rule
the TRUE plant measures, within the slack ``test_admissible_on_truth.py`` holds the oracle cases to.

WHY (pidtuna 5db5ceb): with no stated loop and no stated backlash, ``pidtuna sim lever`` delivered kp 45.7 / kd 2.98 - on the truth 17.8 %
past the linear range and 4.4 % under the damping band's floor - and printed regret -0.285, a broken rule read as a better tune. The demo
is the first thing anyone runs; it must obey the rules the oracle grades by.

And without a stated loop the tune must still hold every bound it CAN compute - the linear range on the identified model, the Envelope's
travel and the cap, at each candidate's own damping - and say in plain words which bounds it could not apply, and why.
"""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from pidtuna import gains as gainlib
from pidtuna import tune
from pidtuna.cli import main
from pidtuna.oracle import rules_on_truth
from pidtuna.plants.demo_joints import NAMES, STOP_ALLOCATION_MRAD, demo_joint
from pidtuna.plants.servo_sim import ServoSim
from pidtuna.types import Gains, Objective
from test_admissible_on_truth import TRUTH_SLACK  # the truth test's slack, read from it so the two never drift


@pytest.mark.parametrize("name", NAMES)
def test_every_demo_joint_delivers_gains_that_pass_every_rule_on_the_truth(name, tmp_path):
    assert main(["sim", name, "--no-oracle", "--out", str(tmp_path)]) == 0
    joint = json.loads((tmp_path / "gains.json").read_text())["joints"][name]
    servo, truth = demo_joint(name)
    gains = Gains(**{key: value for key, value in joint["tuned"]["gains_si"].items() if key != "ilimit"})
    if (gains.kp, gains.kd) == (servo.gains.kp, servo.gains.kd):
        pytest.skip("kept the as-found gains: the tune changed nothing, so it broke nothing")
    rules = rules_on_truth(ServoSim(servo, truth), servo, gains, Objective(stop_allocation_mrad=STOP_ALLOCATION_MRAD.get(name)))
    assert rules, f"{name}: the sim knows its truth, so its rules can be measured"
    broken = [f"{rule} {entry['value']:.4g} vs limit {entry['limit']:.4g} ({entry['ratio'] - 1:+.1%})" for rule, entry in rules.items()
              if entry["ratio"] > 1.0 + TRUTH_SLACK]  # fmt: skip
    assert not broken, f"pidtuna sim {name} delivered kp {gains.kp:.4g} kd {gains.kd:.4g}, breaking on the truth: " + "; ".join(broken)


def test_without_a_stated_loop_every_candidate_is_held_to_the_linear_range_at_its_own_damping_and_the_result_says_what_was_not_applied():
    """The lever with no loop stated (the description 5db5ceb's demo was): the linear range was held only as one bandwidth ceiling placed
    at the stated damping 0.8, so the band's top at that bandwidth (zeta 0.95: push 129 against a budget of 116 on the identified model)
    was refused for saturation alone - nothing held the bound itself. Every candidate past the budget at its own (wn, zeta) must be refused
    for it, and the result and the log must name the stability bounds the tune could not apply."""

    servo, truth = demo_joint("lever")
    servo = replace(servo, loop=None)
    lines: list[str] = []
    tuning = tune(servo, ServoSim(servo, truth), Objective(stop_allocation_mrad=STOP_ALLOCATION_MRAD["lever"]), oracle=False, log=lines.append)
    model, verdict = tuning.models["lever"], tuning.verdicts["lever"]
    budget = verdict["linear_range_budget"]
    unheld = []
    for event in tuning.log.find(stage="refine", kind="candidate") + tuning.log.find(stage="verify", kind="final"):
        wn, zeta = gainlib.bandwidth_of(event.gains, model)
        push = event.gains.kp + event.gains.kd * wn
        if push > budget * (1 + 1e-6) and not any("linear range" in reason for reason in event.gates["rejected"]):
            unheld.append(f"{event.label} (zeta {zeta:.2f}): push {push:.4g} > {budget:.4g}, refused only for {event.gates['rejected'] or 'nothing'}")
    assert not unheld, "candidates past the linear range the tune computed, not refused for it: " + " | ".join(unheld)
    delivered = tuning.gains["lever"]
    assert delivered.kp + delivered.kd * gainlib.bandwidth_of(delivered, model)[0] <= budget * (1 + 1e-6)

    said = [note for note in tuning.notes if "no loop" in note.lower()]
    assert said and all(words in said[0] for words in ("gain margin", "encoder count", "not applied", "backlash")), tuning.notes
    assert any("no loop" in line.lower() and "not applied" in line for line in lines), "the printed log must say it too"
    assert verdict["stability_bounds_applied"] is False
