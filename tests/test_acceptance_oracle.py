"""Acceptance: on every morphology, a tune that starts from a WRONG description recovers the ideal gains.

The oracle (docs/CONTRACT.md section 5): a sim knows its truth, so ``tuning.ideal`` holds the closed form on the true model and the
best admissible PD a brute-force search finds on the true plant. From a description whose model is wrong (inertia x0.5-2, friction
x0-2, seeded), the tuned kp and kd must land within 20 % of the closed-form ideal where it is exact (the one-joint plants), and the
tuned cost within 15 % of the search ideal's (regret <= 0.15) on every joint of every morphology - or, on a multi-joint
morphology, within 15 % of the closed form's own cost on the true plant (amendment 2).

This file is the ruler: the cases come from ``pidtuna.plants.morphologies``; the thresholds here do not move to make a case pass.
The one-joint cases always run; the multi-joint ones (MuJoCo, minutes each) run with PIDTUNA_ACCEPTANCE=all.
"""

from __future__ import annotations

import math
import os

import pytest

from pidtuna import tune, tune_arm
from pidtuna.plants.morphologies import MORPHOLOGIES, case

CLOSED_FORM_TOLERANCE = 0.20
MAX_REGRET = 0.15
DESCRIPTION_SEEDS = (0, 1)
# the description must really be wrong: some joint's described inertia is off by more than this factor
MIN_WRONGNESS = 1.25
# CONTRACT amendment 2: a multi-joint joint also passes when its tuned cost is within MAX_REGRET of the closed form on the TRUE plant -
# the gains perfect knowledge would give. WHY: on gain-margin-bound fingers even that closed form scores 0.16-0.30 against the search
# (round 6, gallery a6), so regret <= 0.15 there asked the tuner to beat perfect knowledge of a J it can only identify to ~15 %.

REQUIRED = (
    "lever",          # actuator on a lever: a pendulum
    "mass_spring",    # linear actuator, mass on a spring: the classic case
    "conveyor",
    "crab_claw",      # robot hand, 1 DOF
    "rr_arm",         # 2 DOF
    "xy_cartesian",   # 2 DOF
    "five_bar",       # 2 DOF, closed chain
    "gantry",         # Cartesian, 3 DOF
    "six_axis",       # 6 DOF
    "hand_2", "hand_3", "hand_6", "hand_9",
)


def test_every_required_morphology_has_a_case():
    assert set(REQUIRED) <= set(MORPHOLOGIES), sorted(set(REQUIRED) - set(MORPHOLOGIES))


def _selected() -> list[str]:
    everything = os.environ.get("PIDTUNA_ACCEPTANCE", "") == "all"
    return [name for name in REQUIRED if everything or case(name, description_seed=0).dof == 1]


@pytest.mark.parametrize("description_seed", DESCRIPTION_SEEDS)
@pytest.mark.parametrize("name", _selected())
def test_a_tune_from_a_wrong_description_recovers_the_ideal(name, description_seed):
    morphology = case(name, description_seed=description_seed)
    ratios = list(morphology.inertia_ratio.values())
    assert max(max(ratio, 1 / ratio) for ratio in ratios) >= MIN_WRONGNESS, f"{name}: the description is not wrong enough: {ratios}"

    if morphology.arm_plant is None:
        tuning = tune(morphology.servo, morphology.plant, morphology.objective, feedforward=morphology.feedforward,
                      seed=morphology.seed, oracle=True)
    else:
        tuning = tune_arm(morphology.arm_plant, morphology.objective, feedforward=morphology.feedforward, seeds=morphology.seed,
                          oracle=True)

    assert tuning.ideal, f"{name}: the sim knows its truth, so the oracle must be filled"
    assert set(tuning.ideal) == set(tuning.gains), f"{name}: every tuned joint needs its ideal"
    for joint, ideal in tuning.ideal.items():
        assert math.isfinite(ideal.regret), f"{name}/{joint}: ungraded: {ideal.ungraded}"
        vs_perfect = (ideal.tuned_cost / ideal.closed_form_cost - 1
                      if morphology.dof > 1 and ideal.closed_form_cost and math.isfinite(ideal.closed_form_cost) else math.inf)
        assert ideal.regret <= MAX_REGRET or vs_perfect <= MAX_REGRET, (
            f"{name}/{joint}: regret {ideal.regret:.3f} > {MAX_REGRET} and {vs_perfect:.3f} against the true closed form "
            f"(tuned cost {ideal.tuned_cost:.4g}, search {ideal.search_cost:.4g}, closed form {ideal.closed_form_cost})")
        if morphology.exact_closed_form:
            tuned, ideal_gains = tuning.gains[joint], ideal.closed_form
            assert ideal_gains is not None, f"{name}/{joint}: an exact case needs its closed form"
            for term in ("kp", "kd"):
                got, want = getattr(tuned, term), getattr(ideal_gains, term)
                assert got == pytest.approx(want, rel=CLOSED_FORM_TOLERANCE), (
                    f"{name}/{joint}: tuned {term} {got:.4g} vs closed-form ideal {want:.4g} (> {CLOSED_FORM_TOLERANCE:.0%} off)")
