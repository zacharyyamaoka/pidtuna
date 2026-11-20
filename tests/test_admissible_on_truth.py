"""The delivered gains obey the caller's own rules on the TRUE plant, not only on the model the tuner identified.

Regret alone flattered the tuner: on the hands it beat the search by delivering gains the search was not allowed (a gain margin under the
objective's 2, past one encoder count's share of the cap), so a negative regret was a broken rule, not a better tune. Here every delivered
gain set is replayed on each case's truth (``oracle.rules_on_truth``: the damping band, the gain margin with the loop's delay, one encoder
count, the structural mode, the linear range - the rules ``search_ideal`` holds its candidates to) and must pass each within TRUTH_SLACK.

WHY a slack, and why 5 %: the tuner can hold a rule only on what it identified, and identification is never exact. Measured on these
plants, the terms the rules are made of come back a few percent off - inertia within about 5 % once the loop is slow enough to read it,
Coulomb up to 6 % high, gravity over the reach within 1.5 % - and each moves a rule's limit about one for one (the gain margin and the
damping go with the inertia's square root, the linear-range budget with its friction and gravity terms). A rule broken by more than 5 %
is not identification noise; it is a rule the tuner did not hold.

The one-joint cases always run; the multi-joint ones (MuJoCo, minutes each) run with PIDTUNA_ACCEPTANCE=all, like the acceptance ruler.
"""

from __future__ import annotations

import os

import pytest

from pidtuna import tune, tune_arm
from pidtuna.oracle import rules_on_truth
from pidtuna.plants.morphologies import MORPHOLOGIES, case

TRUTH_SLACK = 0.05
DESCRIPTION_SEEDS = (0, 1)


def _selected() -> list[str]:
    everything = os.environ.get("PIDTUNA_ACCEPTANCE", "") == "all"
    return [name for name in MORPHOLOGIES if everything or case(name, description_seed=0).dof == 1]


@pytest.mark.parametrize("description_seed", DESCRIPTION_SEEDS)
@pytest.mark.parametrize("name", _selected())
def test_the_delivered_gains_are_admissible_on_the_truth(name, description_seed):
    morphology = case(name, description_seed=description_seed)
    if morphology.arm_plant is None:
        tuning = tune(morphology.servo, morphology.plant, morphology.objective, feedforward=morphology.feedforward, seed=morphology.seed, oracle=False)
        joints = {morphology.servo.name: (morphology.servo, morphology.plant)}
    else:
        tuning = tune_arm(morphology.arm_plant, morphology.objective, feedforward=morphology.feedforward, seeds=morphology.seed, oracle=False)
        joints = {servo.name: (servo, morphology.arm_plant.joint(servo.name, holds={})) for servo in morphology.arm_plant.arm.joints}

    broken = []
    for joint, (servo, plant) in joints.items():
        gains = tuning.gains[joint]
        if (gains.kp, gains.kd) == (servo.gains.kp, servo.gains.kd):
            continue  # kept as found: the tune changed nothing, so it broke nothing
        rules = rules_on_truth(plant, servo, gains, morphology.objective)
        assert rules, f"{name}/{joint}: the sim knows its truth, so its rules can be measured"
        broken += [f"{joint}: {rule} {entry['value']:.4g} vs limit {entry['limit']:.4g} ({entry['ratio'] - 1:+.1%})"
                   for rule, entry in rules.items() if entry["ratio"] > 1.0 + TRUTH_SLACK]
    assert not broken, f"{name} seed {description_seed}: delivered gains break the caller's rules on the truth: " + "; ".join(broken)
