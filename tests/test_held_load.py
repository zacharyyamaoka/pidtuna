"""The load over the reach is what the joint HOLDS there, approached from below and from above, wherever that disagrees with the passes.

WHY (five_bar J2 under description seed 0, pidtuna 4788267): the paired passes read the closed chain's gravity while it moves - 3.87 N.m at
home, where the true chain holds 3.16 statically - and the fit carried out past the bins (q <= 1.81) read 5.785 N.m at the reach end, where
the chain holds 5.29. The linear-range budget, (cap - load - Coulomb) / span, read 1257 N.m/rad against the truth's 1437, and J2 came back
+0.160 against the true closed form (the bar is 0.15). The oracle grades a closed chain's load by holding it at the reach from both sides
and averaging (``ArmSim.true_held_gravity``); held that way at the analytic seed's gains, J2 reads 5.282.

New motion on a real joint goes slow first: the probe's moves stay at HELD_PROBE_SPEED_SHARE of the stated top speed, inside the stated
travel, and inside what the joint can follow on 80 % of its cap (``tapes.within_torque``) - where that easing would pull a hold off the reach
end (the lever: 4 N.m of gravity on a 3 N.m cap), that end is not held at all and the passes' load stands.
"""

from __future__ import annotations

import math

from pidtuna import tapes, tune
from pidtuna.analytic import TAPE_REACH, gravity_over_reach, linear_range_budget
from pidtuna.log import TuningLog
from pidtuna.oracle import true_loop, true_model
from pidtuna.plants.morphologies import case


def _played(tuning, joint):
    """The names of the tapes the probe played (the log keeps names)."""

    return [name for event in tuning.log.find(stage="hold", kind="run", joint=joint) for name in event.tapes]


def test_a_closed_chains_load_over_the_reach_is_what_it_holds_there(tmp_path):
    five_bar = case("five_bar", description_seed=0)
    servo = five_bar.arm_plant.arm.joint("joint_j2")
    plant = five_bar.arm_plant.joint("joint_j2", holds={})
    tuning = tune(servo, plant, five_bar.objective, feedforward=five_bar.feedforward["joint_j2"], seed=five_bar.seed["joint_j2"], oracle=False)
    held_truth = true_loop(plant, servo).gravity_load_nm
    budget, truth_budget = tuning.verdicts["joint_j2"]["linear_range_budget"], linear_range_budget(true_model(plant), true_loop(plant, servo))
    result = tuning.log.find(stage="hold", kind="load", joint="joint_j2")
    assert result, "the held-load probe is its own stage in the log"
    print(f"held {result[-1].data['held_nm']:.4f} (truth holds {held_truth:.4f}); budget {budget:.1f} against the truth's {truth_budget:.1f}")
    assert result[-1].data["used"] and math.isclose(result[-1].data["held_nm"], held_truth, rel_tol=0.01), result[-1].data
    assert abs(budget / truth_budget - 1.0) <= 0.03, (budget, truth_budget)

    # slow, small, inside the stated envelope
    from pidtuna.tune import HELD_PROBE_SPEED_SHARE, held_probe_tapes

    probe = held_probe_tapes(servo)
    assert _played(tuning, "joint_j2") == [tape.name for tape in probe]
    assert all(tapes.fits(tape, servo) is None for tape in probe)
    assert all(tapes.peak_speed(tape) <= HELD_PROBE_SPEED_SHARE * servo.envelope.max_speed_rad_s * (1 + 1e-9) for tape in probe)
    reach = TAPE_REACH * servo.envelope.travel_rad
    holds = {round(target, 6) for tape in probe for target, _, dwell in tape.legs if dwell >= 1.0}
    assert holds == {round(-reach, 6), round(reach, 6)}, holds

    # and a replay shows it: the stage survives a save and a load, with its runs
    tuning.log.save(tmp_path)
    replayed = []
    TuningLog.load(tmp_path).replay(replayed.append)
    held = [event for event in replayed if event.stage == "hold"]
    assert [event.kind for event in held] == [event.kind for event in tuning.log.events if event.stage == "hold"]
    assert any(event.traces for event in held if event.kind == "run")
    page = tuning.log.to_html(tmp_path / "report.html").read_text()
    assert "Held load at the reach" in page


def test_a_reach_end_the_joint_cannot_hold_inside_its_eased_limits_is_not_held_and_the_passes_stand():
    """The lever: 4 N.m of gravity on a 3 N.m cap - moving to the far end of the reach needs gravity and Coulomb past 80 % of the cap, so the
    probe would be pulled in off the end. Nothing is played (no new motion that could not measure what the budget needs), the log says
    why, and the budget keeps the passes' load over the reach."""

    lever = case("lever", description_seed=0)
    tuning = tune(lever.servo, lever.plant, lever.objective, feedforward=lever.feedforward, seed=lever.seed, oracle=False)
    model, verdict = tuning.models["lever"], tuning.verdicts["lever"]
    result = tuning.log.find(stage="hold", kind="load", joint="lever")
    assert result and not result[-1].data["used"], result and result[-1].data
    reach, origin = TAPE_REACH * lever.servo.envelope.travel_rad, lever.servo.envelope.origin_rad
    passes = gravity_over_reach(model, origin, reach)
    span = 0.01 * lever.servo.envelope.travel_rad + lever.servo.loop.backlash_rad
    assert math.isclose(verdict["linear_range_budget"], (lever.servo.torque_cap_nm - passes - model.coulomb_nm) / span, rel_tol=1e-9)
    assert not _played(tuning, "lever")
    assert "eased" in result[-1].label


def test_an_arm_joint_is_held_with_the_rest_of_the_arm_as_found():
    """In a closed chain the motors share the load: J2 holds 6.60 N.m at the reach end with C1 under its tuned gains and feed-forward (the
    configuration ``tune_arm`` tunes J2 in), 5.27 with C1 as found - the arm as described, and the configuration the oracle grades it in.
    ``tune_arm`` holds each joint's probe with the rest of the arm as found."""

    from pidtuna import tune_arm

    five_bar = case("five_bar", description_seed=0)
    tuning = tune_arm(five_bar.arm_plant, five_bar.objective, feedforward=five_bar.feedforward, seeds=five_bar.seed, oracle=False)
    servo = five_bar.arm_plant.arm.joint("joint_j2")
    held_truth = true_loop(five_bar.arm_plant.joint("joint_j2", holds={}), servo).gravity_load_nm
    result = tuning.log.find(stage="hold", kind="load", joint="joint_j2")[-1]
    assert result.data["used"] and math.isclose(result.data["held_nm"], held_truth, rel_tol=0.01), (result.data, held_truth)
