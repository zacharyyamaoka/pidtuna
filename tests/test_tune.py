"""The tuner against rulers it does not own: hidden truths and an analytic stability limit."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from pidtuna import gains as gainlib
from pidtuna import tapes
from pidtuna.finetune import fine_tune
from pidtuna.identify import identify
from pidtuna.plants.demo_joints import STOP_ALLOCATION_MRAD, demo_joint, demo_joints
from pidtuna.plants.servo_sim import ServoSim, Truth, from_model
from pidtuna.score import score
from pidtuna.tune import cost, identification_scale, tune
from pidtuna.types import Controller, Envelope, Gains, Objective, Servo


def _joint(name: str) -> tuple[Servo, Truth]:
    """The lever, or an illustrative joint (round numbers) from another regime: ``light`` is a light geared joint on the lever's servo,
    ``low_friction`` a quasi-direct drive (little friction, a fast current loop, no gravity to see), ``direct`` a direct drive."""

    servo, truth = demo_joint("lever")
    if name == "lever":
        return servo, truth
    if name == "light":
        return replace(servo, name="light", envelope=replace(servo.envelope, travel_rad=0.5, max_speed_rad_s=3.0, origin_rad=0.0)), replace(
            truth, inertia_kg_m2=0.005, viscous_nm_s_rad=0.12, gravity_sin_nm=0.05, link_inertia_fraction=1 - 0.002 / 0.005, backlash_rad=0.0005)
    if name == "low_friction":
        servo = Servo("low_friction", Gains.from_moteus(80.0, 1.0), Envelope(travel_rad=1.0, max_speed_rad_s=10.0, max_torque_nm=1.5, origin_rad=0.0), 2.0,
                      gear_ratio=10.0)  # fmt: skip
        return servo, Truth(inertia_kg_m2=0.001, viscous_nm_s_rad=0.004, coulomb_nm=0.04, static_nm=0.05, torque_bandwidth_hz=800.0,
                            velocity_noise_rad_s=0.003, gear_stiffness_nm_rad=1200.0, gear_damping_nm_s_rad=0.06, link_inertia_fraction=0.4,
                            backlash_rad=0.003)  # fmt: skip
    servo = Servo("direct", Gains.from_moteus(20.0, 0.2), Envelope(travel_rad=1.0, max_speed_rad_s=10.0, max_torque_nm=1.5, origin_rad=2.0), 20.0, gear_ratio=1.0)
    return servo, Truth(inertia_kg_m2=1e-4, viscous_nm_s_rad=0.002, coulomb_nm=0.04, static_nm=0.05, gravity_sin_nm=0.01, torque_bandwidth_hz=800.0,
                        encoder_counts_per_output_rev=16384.0, velocity_noise_rad_s=0.01)  # fmt: skip


def _identified(name: str, *, sample_phase: float = 0.0):
    servo, truth = _joint(name)
    plant = ServoSim(servo, truth)
    first = identify([plant.run(tape, servo.as_found) for tape in tapes.identification(servo)], sample_phase=sample_phase)
    scale = identification_scale(servo, first)
    probe = Controller(servo.gains.scaled(scale, scale))
    return identify([plant.run(tape, probe) for tape in tapes.identification(servo)], sample_phase=sample_phase), truth


@pytest.mark.parametrize("name, inertia_tolerance", [("light", 0.15), ("lever", 0.15), ("low_friction", 0.25), ("direct", 0.30)])
def test_identification_recovers_the_hidden_joint(name, inertia_tolerance):
    model, truth = _identified(name)
    assert model.source.startswith("identified")
    assert abs(model.inertia_kg_m2 / truth.inertia_kg_m2 - 1) < inertia_tolerance
    assert abs(model.coulomb_nm / truth.coulomb_nm - 1) < 0.15
    # WHY relative to friction: a gravity term far below the Coulomb level is weakly identifiable (light: 0.10 vs 0.05 N.m)
    assert abs(model.gravity_nm - math.hypot(truth.gravity_sin_nm, truth.gravity_cos_nm)) < max(0.05, 0.15 * abs(truth.gravity_sin_nm), 0.1 * truth.coulomb_nm)


def test_the_latch_correction_is_what_makes_inertia_right():
    # mutation of the ruler's input: read the sim's latch-time torque as if it were an interval mean (phase 0.5) - J goes wrong
    right, truth = _identified("light", sample_phase=0.0)
    wrong, _ = _identified("light", sample_phase=0.5)
    assert abs(right.inertia_kg_m2 / truth.inertia_kg_m2 - 1) < 0.15
    assert wrong.inertia_kg_m2 / truth.inertia_kg_m2 - 1 > 0.20


# The delayed-joint oracle: a frictionless inertia behind a 2 ms measurement delay, a 150 Hz current loop and a 300 Hz velocity
# filter. Its instability boundary comes from the loop's frequency response, computed here without any tuner code.
J, DELAY, TORQUE_HZ, VELOCITY_HZ, LOOP_HZ, ZETA = 0.01, 0.002, 150.0, 300.0, 4000.0, 0.8


def _gain_margin(wn: float) -> float:
    kp, kd = J * wn * wn, 2 * ZETA * wn * J
    s = 1j * np.logspace(0, 4.5, 100000)
    velocity = s * np.exp(-s * 0.5 / LOOP_HZ) / (1 + s / (2 * math.pi * VELOCITY_HZ))  # backward difference, then the filter
    loop = (kp + kd * velocity) * np.exp(-s * (DELAY + 0.5 / LOOP_HZ)) / (1 + s / (2 * math.pi * TORQUE_HZ)) / (J * s * s)
    crossing = np.argmax(np.unwrap(np.angle(loop)) < -math.pi)
    return 1.0 / abs(loop[crossing])


def _analytic_limit() -> float:
    grid = np.linspace(20, 400, 400)
    return float(grid[np.argmax(np.array([_gain_margin(wn) for wn in grid]) < 1.0)])


def _delayed_joint() -> tuple[Servo, ServoSim]:
    truth = Truth(inertia_kg_m2=J, viscous_nm_s_rad=0.0, coulomb_nm=0.0, torque_bandwidth_hz=TORQUE_HZ, velocity_filter_hz=VELOCITY_HZ,
                  encoder_counts_per_output_rev=1e9, measurement_delay_s=DELAY, loop_hz=LOOP_HZ)
    servo = Servo("delayed", Gains(J * 20**2, 2 * ZETA * 20 * J), Envelope(travel_rad=0.5, max_speed_rad_s=10.0, max_torque_nm=5.0, origin_rad=0.0,
                                                                         gain_scale_range=(0.05, 400.0)), 5.0)
    return servo, ServoSim(servo, truth)


def test_the_oracle_and_the_sim_agree_on_where_the_joint_goes_unstable():
    limit = _analytic_limit()
    servo, plant = _delayed_joint()
    calm = score(plant.run(tapes.steps(servo), Controller(Gains(J * (0.5 * limit) ** 2, 2 * ZETA * 0.5 * limit * J))))
    wild = score(plant.run(tapes.steps(servo), Controller(Gains(J * (1.25 * limit) ** 2, 2 * ZETA * 1.25 * limit * J))))
    assert calm.ringing_mrad < 0.05 and calm.crossings <= 2
    assert wild.ringing_mrad > 1.0


def test_the_sweep_stops_at_the_first_ringing_and_deploys_with_margin():
    limit = _analytic_limit()
    servo, plant = _delayed_joint()
    result = tune(servo, plant, Objective())
    onset, deployed = result.verdicts["delayed"]["wn_onset"], result.verdicts["delayed"]["wn_tuned"]
    assert onset is not None
    assert 0.5 * limit <= onset <= 1.25 * limit  # the ladder steps 1.2x: at most one rung past the boundary
    assert deployed <= limit / math.sqrt(2.0) * (1 + 1e-6)  # kp at most half the critical kp
    assert result.after["delayed"].ringing_mrad < 0.05


def test_tapes_stay_inside_every_envelope():
    for name, (servo, _) in {**demo_joints(), "conveyor": demo_joint("conveyor")}.items():
        for seed in range(60):
            for tape in tapes.evaluation(servo, seed=seed) + [tapes.steps(servo)] + tapes.identification(servo):
                assert tapes.fits(tape, servo) is None, (name, seed, tape.name)


def test_step_tapes_fit_a_short_axis_after_rounding():
    """A 40 mm axis's sharp steps are 2.7 mm: rounding a target to 10 um AFTER timing its move made it 0.04 % too fast for the
    envelope, and the sim refused the sweep's first rung. Every tape of every single-axis plant fits, and short envelopes too."""

    from pidtuna.plants.basic_truths import crab_claw, mass_spring

    servos = [mass_spring()[0], crab_claw()[0]]
    servos += [replace(servos[0], envelope=replace(servos[0].envelope, travel_rad=travel, max_speed_rad_s=speed))
               for travel in (0.004, 0.017, 0.04, 0.13) for speed in (0.05, 0.25, 0.7)]  # fmt: skip
    for servo in servos:
        for tape in [tapes.steps(servo)] + tapes.identification(servo) + tapes.evaluation(servo, seed=3):
            assert tapes.fits(tape, servo) is None, (servo.envelope, tape.name)


def test_a_worn_joint_is_fine_tuned_from_its_own_logs():
    """Commissioned, written, then worn (friction +40 %, inertia +25 %): the logs show the drift, and a twin trust region over kp and kd
    alone (the feed-forward stays the model's job) proposes gains that beat the deployed ones on fresh motion, as the twin predicted."""

    servo, truth = _joint("light")
    goal = Objective(stop_allocation_mrad=4.0)
    commissioned = tune(servo, ServoSim(servo, truth), goal, oracle=False)
    gains, model = commissioned.gains[servo.name], commissioned.models[servo.name]
    deployed = servo.with_gains(gains)  # written to the board: the next session's guard is centred on the commissioned gains
    worn = replace(truth, coulomb_nm=1.4 * truth.coulomb_nm, static_nm=1.4 * truth.static_nm, viscous_nm_s_rad=1.3 * truth.viscous_nm_s_rad,
                   inertia_kg_m2=1.25 * truth.inertia_kg_m2)
    worn_plant = ServoSim(deployed, worn)
    logged = [tapes.within_torque(tape, deployed, model) for seed in (10, 11, 12) for tape in tapes.evaluation(deployed, seed=seed)]
    logs = [worn_plant.run(tape, Controller(gains)) for tape in logged]
    proposal = fine_tune(deployed, gains, logs, twin=lambda fitted: from_model(deployed, fitted, template=truth), objective=goal, commissioning=model,
                         sample_phase=0.0)  # fmt: skip
    assert proposal.changes and isinstance(proposal.proposed, Gains) and proposal.proposed.ki == 0.0
    assert proposal.drift["coulomb"] > 0.25  # it saw the wear (truth +40 %)
    fresh = [tapes.within_torque(tape, deployed, model) for seed in (20, 21) for tape in tapes.evaluation(deployed, seed=seed)]
    before = score([worn_plant.run(tape, Controller(gains)) for tape in fresh])
    after_traces = [worn_plant.run(tape, Controller(proposal.proposed)) for tape in fresh]
    # measured: 0.76 on fresh motion against a twin prediction of 0.75 (with a learned friction feed-forward it was < 0.7 - that is the
    # model side's gain now, not the tuner's)
    assert cost(score(after_traces), before, goal) < 0.85 * cost(before, before, goal)
    assert proposal.canary(after_traces, goal)["keep"]


def test_a_chatter_stop_is_noise_only_when_it_grew_like_kd():
    from pidtuna.tune import chatter_is_noise

    quiet = {"rings": False, "why": [], "chatter_nm": 0.020, "kd": 0.46}
    buzz = {"rings": True, "why": ["chatter"], "chatter_nm": 0.030, "kd": 0.55}  # 1.5x chatter on 1.2x kd: noise
    blow_up = {"rings": True, "why": ["chatter"], "chatter_nm": 1.9, "kd": 0.55}  # the oracle's one-rung jump: an instability
    rang = {"rings": True, "why": ["chatter", "ringing"], "chatter_nm": 0.030, "kd": 0.55}
    assert chatter_is_noise([quiet, buzz])
    assert not chatter_is_noise([quiet, blow_up])
    assert not chatter_is_noise([quiet, rang])
    assert not chatter_is_noise([buzz])  # nothing quiet to compare with: assume the worst
    # the simulated conveyor: kd held at the last quiet rung's, the replay still chattered a hair over (4.86 vs 4.8 N) from kp's share -
    # compared with the superseded chatter row instead of the last quiet rung, that read as an instability and halved kp
    superseded = {"rings": True, "why": ["chatter"], "chatter_nm": 5.84, "kd": 2675.0, "superseded": True}
    replay = {"rings": True, "why": ["chatter"], "chatter_nm": 4.86, "kd": 2225.0}
    assert chatter_is_noise([{"rings": False, "why": [], "chatter_nm": 4.71, "kd": 2225.0}, superseded, replay])


def _noisy_joint() -> tuple[Servo, ServoSim]:
    """A stiff, frictionless, delay-free joint whose only limit is velocity noise: its torque chatter is kd x the noise, so the kd budget
    runs out long before the loop gets near instability."""

    truth = Truth(inertia_kg_m2=0.01, viscous_nm_s_rad=0.0, coulomb_nm=0.0, torque_bandwidth_hz=2000.0, velocity_filter_hz=2000.0,
                  encoder_counts_per_output_rev=1e9, measurement_delay_s=0.0, velocity_noise_rad_s=0.05)  # fmt: skip
    servo = Servo("noisy", Gains(0.01 * 60.0**2, 2 * 0.8 * 60.0 * 0.01), Envelope(travel_rad=0.5, max_speed_rad_s=5.0, max_torque_nm=5.0, origin_rad=0.0,
                                                                              gain_scale_range=(0.05, 400.0)), 5.0)  # fmt: skip
    return servo, ServoSim(servo, truth)


def test_a_chatter_stop_caps_kd_not_the_bandwidth():
    """Chatter that grew like kd is the noise budget for DAMPING running out, not the loop nearing instability (the analytic stage's rule:
    kd held to the budget, damping falls, never below 0.5). On the simulated conveyor and XY table the best gains sat one rung past the
    chatter stop at the same kp with less kd; the sweep must go on raising kp with kd held, and the grid must stay under that kd."""

    from pidtuna.tune import sweep
    from pidtuna.types import PlantModel

    servo, plant = _noisy_joint()
    model = PlantModel(inertia_kg_m2=0.01, viscous_nm_s_rad=0.0, coulomb_nm=0.0)
    rows, onset, why, limits = sweep(plant, servo, model, Objective(), wn_start=60.0, ringing_mrad=1.0, chatter_nm=0.1)
    first_chatter = next(index for index, row in enumerate(rows) if row["why"] == ["chatter"])
    kd_cap = limits["kd_cap"]
    assert kd_cap == pytest.approx(rows[first_chatter - 1]["kd"])  # the last quiet rung's kd
    after = rows[first_chatter + 1 :]
    assert after and all(row["kd"] <= kd_cap * (1 + 1e-9) for row in after)
    quiet = max(row["wn"] for row in rows if not row["rings"])
    # held at the rung below (1/1.2 of the chatter rung's kd), kd still damps the band's floor (0.65) at 0.8 / 0.65 / 1.2 = 1.03x the
    # chatter rung's bandwidth - the climb goes on past it with kd held, and stops where damping would leave the objective's band
    floor = Objective().damping_band[0]
    assert quiet >= rows[first_chatter]["wn"], (why, [(round(row["wn"], 1), round(row["kd"], 3), row["why"]) for row in rows])
    assert min(row["zeta"] for row in after) >= floor - 1e-9
    assert onset is None and limits["wn_damping"] == pytest.approx(quiet)

    result = tune(servo, plant, Objective(repeats=1), oracle=False)
    verdict, tuned = result.verdicts["noisy"], result.gains["noisy"]
    assert verdict["kd_ceiling"] is not None and tuned.kd <= verdict["kd_ceiling"] * (1 + 1e-9)
    inertia = result.models["noisy"].inertia_kg_m2
    # the deploy ceiling is past where the held kd still damps 0.8 - no longer the chatter rung
    assert verdict["wn_max"] >= 1.15 * verdict["kd_ceiling"] / (2 * 0.8 * inertia), (verdict, result.notes)


def test_a_replay_that_still_chatters_lowers_kd_onto_the_gate_itself():
    """Held at the last quiet rung's kd, a replay whose chatter still tops the gate (kp's share of the noise) lowers kd by the excess: to
    cap x gate / measured, where a kd x noise chatter meets the gate. WHY no spare under it (the owner's rule: no agent-picked safety
    factor on a cap): the old aim, 0.95 x that, cited nothing and gave away 5 % of the damping the noise budget allows."""

    from pidtuna.tune import sweep
    from pidtuna.types import PlantModel

    servo, plant = _noisy_joint()
    model = PlantModel(inertia_kg_m2=0.01, viscous_nm_s_rad=0.0, coulomb_nm=0.0)
    rows, *_ = sweep(plant, servo, model, Objective(), wn_start=60.0, ringing_mrad=1.0, chatter_nm=0.1)
    replay = next(row for row in rows if row["kd_capped"])
    quiet = max((row for row in rows if not row["rings"] and not row["kd_capped"]), key=lambda row: row["wn"])
    assert replay["chatter_nm"] > quiet["chatter_nm"]  # kp's share: the same kd, a stiffer kp, a little more chatter
    # a gate between the two: the last quiet rung passes it, the replay at the same kd does not - so kd must come down once more
    gate = 0.5 * (quiet["chatter_nm"] + replay["chatter_nm"])
    rows, _, why, limits = sweep(plant, servo, model, Objective(), wn_start=60.0, ringing_mrad=1.0, chatter_nm=gate)
    held = [row for row in rows if row["kd_capped"]]
    assert held and held[0]["chatter_nm"] > gate and held[0].get("superseded"), [(row["wn"], row["kd"], row["chatter_nm"]) for row in rows]
    lowered = held[1]["kd"] if len(held) > 1 else limits["kd_cap"]  # the next replay's kd, or the cap the sweep stopped with
    assert lowered == pytest.approx(held[0]["kd"] * gate / held[0]["chatter_nm"], rel=1e-9), (why, limits)


def test_a_gap_between_an_admissible_and_a_rejected_level_is_bisected():
    """The lever: the grid's levels jump from wn 11 (admissible) to 32 rad/s (every candidate saturates) while the best admissible gains
    sit near wn 27. The refine bisects that gap in log wn until the bracket is tight, keeping the admissible side."""

    from pidtuna.tune import BRACKET_MIN_RATIO, admissible_gap, bisect_gap

    rows = [{"wn": 11.4, "cost": 1.0, "rejected": []}, {"wn": 11.4, "cost": 0.9, "rejected": []}, {"wn": 31.9, "cost": 0.3, "rejected": ["saturates"]},
            {"wn": 42.6, "cost": 0.2, "rejected": ["saturates"]}, {"wn": 53.2, "cost": 0.1, "rejected": ["saturates"]}]  # fmt: skip
    assert admissible_gap(rows) == (11.4, 31.9)
    assert admissible_gap(rows[:2] + [{"wn": 31.9, "cost": 0.95, "rejected": []}]) is None  # the level above passes: no gap to search
    assert admissible_gap(rows[:2] + [{"wn": 12.0, "cost": 0.3, "rejected": ["saturates"]}]) is None  # already tight
    tried = []
    low, high = bisect_gap(lambda wn: tried.append(wn) or wn <= 27.0, 11.4, 31.9)
    assert low <= 27.0 < high and high / low < BRACKET_MIN_RATIO and len(tried) <= 6


def test_a_joint_its_as_found_gains_cannot_hold_still_gets_a_pick():
    """Factory gains far inside a joint's gravity load let it sag past its travel on every held-out tape (the simulated hand's fingers):
    that run has no stop to compare with, so its cost is NaN and every pick 'failed' a NaN gate - the joint came back as found. A pick
    that finishes the tapes with stop evidence beats a run that could not finish."""

    from pidtuna.analytic import LoopModel, analytic_controller
    from pidtuna.types import PlantModel

    priors = PlantModel(inertia_kg_m2=0.005, viscous_nm_s_rad=0.1, coulomb_nm=0.1, gravity_cos_nm=0.3, source="datasheet")
    servo = Servo("sag", Gains(0.02, 0.002), Envelope(travel_rad=0.3, max_speed_rad_s=3.0, max_torque_nm=1.5, origin_rad=0.0, gain_scale_range=(0.5, 5000.0)),
                  1.5, priors=priors)  # fmt: skip
    truth = Truth(inertia_kg_m2=0.005, viscous_nm_s_rad=0.12, coulomb_nm=0.1, static_nm=0.12, gravity_cos_nm=0.3, torque_bandwidth_hz=800.0,
                  velocity_noise_rad_s=0.003)  # fmt: skip
    seed, _ = analytic_controller(priors, LoopModel(torque_cap_nm=1.5, travel=0.3), Objective())
    result = tune(servo, ServoSim(servo, truth), Objective(repeats=1), seed=seed, oracle=False)
    before, after = result.before["sag"], result.after["sag"]
    assert not before.complete and before.stops == 0  # the premise: as found cannot finish the held-out tapes
    assert result.gains["sag"] != servo.gains, result.notes
    assert after.complete and after.stops > 0 and math.isfinite(after.stop_p90_mrad)
    assert math.isfinite(cost(after, before, Objective()))  # a NaN reference stop no longer poisons every cost


class _SaturatesTheHeldOutPick:
    """A ServoSim on which the refine's pick (the controller ``tune`` labels "tuned") saturates every held-out tape: a pick at a gate's
    edge on the evaluation tapes that tips over on fresh motion."""

    torque_sample_phase = 0.0

    def __init__(self, sim, labels=("tuned",)):
        self.sim, self.servo, self.labels = sim, sim.servo, tuple(labels)

    def with_seed(self, seed):
        return _SaturatesTheHeldOutPick(self.sim.with_seed(seed), self.labels)

    def run(self, tape, controller):
        trace = self.sim.run(tape, controller)
        if controller.label.startswith(self.labels) and tape.name.endswith("-s1"):
            trace = replace(trace, tau_nm=np.where(np.arange(len(trace.t)) % 10 == 0, trace.torque_cap_nm, trace.tau_nm))
        return trace

    def run_many(self, jobs):
        return [self.run(tape, controller) for tape, controller in jobs]


def test_a_pick_refused_on_held_out_falls_back_to_the_next_softer_candidate():
    """The simulated linear actuator: the pick saturated 1.9 % on the evaluation tapes and 2.5 % on held-out, and verify, holding only the
    pick, the analytic start and as found, fell back to the start 2.3x softer than candidates that had passed. A softer runner-up plays
    too, so a pick at a gate's edge falls back one step, not all the way.

    WHY the description's nominal feed-forward, not none (pidtuna 74adaaf, gravity's spring counted in every bound): with none the PD
    carries the lever's gravity, every stop sags by it, and kp = J wn^2 - k left the grid's softer levels 3.9 N.m/rad lower - the 0.8 x
    ceiling level (kp 19.1, was 22.0) stopped at 78.2 mrad against as found's 75.9, so no candidate softer than the pick passed the
    refine and verify fell back to as found: the premise below (a softer runner-up to fall back to) did not hold. With gravity fed
    forward, as any caller holding a lever's description would, stops are the friction band's and the softer levels pass."""

    from conftest import NOMINAL_LEVER

    servo, truth = demo_joint("lever", gain_scale_range=(0.5, 6.0))
    # kd may go further than kp, so every candidate can reach the objective's damping band (a runner-up outside it is refused)
    servo = replace(servo, envelope=replace(servo.envelope, kd_scale_range=(0.5, 40.0)))
    plant = _SaturatesTheHeldOutPick(ServoSim(servo, truth))
    feedforward = NOMINAL_LEVER.feedforward()
    result = tune(servo, plant, Objective(repeats=1), feedforward=feedforward, oracle=False)
    gains = result.gains[servo.name]
    picks = result.log.find(stage="refine", kind="pick")
    assert picks and picks[-1].gains != servo.gains  # the premise: the refine picked something
    assert gains not in (servo.gains, picks[-1].gains), result.notes
    finals = {event.label: event for event in result.log.find(stage="verify", kind="final")}
    assert any(label.startswith("runner-up") for label in finals) and finals["tuned"].gates["rejected"]
    assert result.after[servo.name].saturation <= Objective().max_saturation

    # the second linear-actuator description: the runner-up (zeta 1.0, more kd) saturated on held-out too, and the start 2.3x softer came
    # back. Verify holds RUNNERS_UP of them, each softer than the last; whatever comes back is never a final that was refused
    from pidtuna.tune import RUNNERS_UP

    assert RUNNERS_UP >= 2
    twice = _SaturatesTheHeldOutPick(ServoSim(servo, truth), labels=("tuned", "runner-up ("))
    result = tune(servo, twice, Objective(repeats=1), feedforward=feedforward, oracle=False)
    finals = {event.label: event for event in result.log.find(stage="verify", kind="final")}
    refused = {event.gains for event in finals.values() if event.gates["rejected"]}
    assert result.gains[servo.name] not in refused, (list(finals), result.notes)
    second = [label for label in finals if label.startswith("runner-up 2")]
    if second and not finals[second[0]].gates["rejected"]:
        assert result.gains[servo.name] == finals[second[0]].gains, (list(finals), result.notes)


class _PassesOnlyBetweenTheGridLevels:
    """A ServoSim on which only kp in (1.2, 2.2] x the as-found kp passes the gates: below it the stops land a hair past as found's (a
    different controller that stops no better), above it every tape saturates. So only as found itself is admissible on the grid."""

    torque_sample_phase = 0.0

    def __init__(self, sim):
        self.sim, self.servo = sim, sim.servo

    def with_seed(self, seed):
        return _PassesOnlyBetweenTheGridLevels(self.sim.with_seed(seed))

    def run(self, tape, controller):
        trace = self.sim.run(tape, controller)
        ratio = controller.gains.kp / self.servo.gains.kp
        if not tape.name.endswith(("-s0", "-s1")):  # the evaluation and held-out tapes only: the sweep's steps play as they are
            return trace
        if controller.gains != self.servo.gains and ratio <= 1.2:
            holding = np.abs(trace.qd_target) < 1e-9
            trace = replace(trace, q=trace.q + holding * 0.5)  # every stop 0.5 rad off: worse than as found
        elif ratio > 2.2:
            trace = replace(trace, tau_nm=np.where(np.arange(len(trace.t)) % 10 == 0, trace.torque_cap_nm, trace.tau_nm))
        return trace

    def run_many(self, jobs):
        return [self.run(tape, controller) for tape, controller in jobs]


def test_the_gap_above_an_admissible_as_found_is_bisected_too():
    """The lever's second description: every grid candidate failed a gate - at the as-found bandwidth on stops, above it on saturation - so
    only as found was admissible, the gap search saw no admissible candidate to start from, and the tune came back as found (regret 3.2)."""

    servo, truth = demo_joint("lever", gain_scale_range=(0.5, 30.0))
    # the description the stub's window was set against: no stated loop or backlash, so the deploy ceiling (wn 19.9) puts the grid's top level
    # past the window's 2.2x - with the demo's loop and 1 mrad of backlash it sits at wn 17.3, inside the window, and there is no gap to bisect
    servo = replace(servo, loop=None)
    result = tune(servo, _PassesOnlyBetweenTheGridLevels(ServoSim(servo, truth)), Objective(repeats=1), feedforward=None, oracle=False)
    brackets = [event for event in result.log.find(stage="refine", kind="candidate") if event.data.get("pass") == "bracket"]
    assert brackets, result.notes
    ratio = result.gains[servo.name].kp / servo.gains.kp
    assert 1.2 < ratio <= 2.2, (ratio, result.notes)


class _RingsUnderTheSeed:
    """A ServoSim on which the seed's gains track 2.5x closer than anything else but oscillate 5 mrad at 8 Hz during holds: the seed
    wins on cost, so only a ringing gate can refuse it."""

    torque_sample_phase = 0.0

    def __init__(self, sim, seed_gains):
        self.sim, self.servo, self.seed_gains = sim, sim.servo, seed_gains

    def with_seed(self, seed):
        return _RingsUnderTheSeed(self.sim.with_seed(seed), self.seed_gains)

    def run(self, tape, controller):
        trace = self.sim.run(tape, controller)
        if (controller.gains.kp, controller.gains.kd) == (self.seed_gains.kp, self.seed_gains.kd):
            holding = np.abs(trace.qd_target) < 1e-9
            trace = replace(trace, q=trace.q_target + 0.4 * (trace.q - trace.q_target) + holding * 0.005 * np.sin(2 * np.pi * 8.0 * trace.t))
        return trace

    def run_many(self, jobs):
        return [self.run(tape, controller) for tape, controller in jobs]


def test_verify_never_delivers_a_seed_the_gates_refuse():
    """A held-out verify choosing between pick and analytic start on cost alone would bring back a seed the search had rejected for
    ringing (14 mrad against a 2 mrad limit), so every rejection gate applies at verify too. Here the guard is narrow, so nothing
    beats as found by much - except the seed, which wins on cost and rings."""

    servo, truth = demo_joint("lever", gain_scale_range=(0.9, 1.1))
    seed = servo.gains.scaled(1.05, 1.05)
    plant = _RingsUnderTheSeed(ServoSim(servo, truth), seed)
    goal = Objective(repeats=1)
    result = tune(servo, plant, goal, seed=seed)
    assert (result.gains[servo.name].kp, result.gains[servo.name].kd) != (seed.kp, seed.kd), result.notes
    assert result.after[servo.name].ringing_mrad <= goal.ringing_cap_mrad
    assert any(event.gates.get("rejected") and "rings" in "; ".join(event.gates["rejected"]) for event in result.log.find(stage="refine", kind="candidate"))


def test_no_controller_above_the_sweeps_deploy_ceiling_is_delivered():
    """A description saying twice the true inertia gives an analytic start of kp 274 (wn 162 on the identified joint); the sweep
    measures a deploy ceiling of wn 115. The grid is clamped to the ceiling, and so must the seed be: every candidate and final but
    as found is held to it."""

    from pidtuna.analytic import LoopModel, analytic_controller
    from pidtuna.types import PlantModel

    servo = Servo(name="j", gains=Gains(kp=20.0, kd=0.4), envelope=Envelope(travel_rad=0.3, max_speed_rad_s=2.0, max_torque_nm=10.0, origin_rad=0.0,
                  gain_scale_range=(0.01, 100.0)), torque_limit_nm=10.0)  # fmt: skip
    described = PlantModel(inertia_kg_m2=0.020, viscous_nm_s_rad=0.0, coulomb_nm=0.0)
    loop = LoopModel(delay_s=0.002, torque_bandwidth_hz=150.0, velocity_filter_hz=300.0, loop_hz=4000.0, torque_cap_nm=10.0, travel=0.3)
    seed, _ = analytic_controller(described, loop, Objective())
    truth = Truth(inertia_kg_m2=0.010, viscous_nm_s_rad=0.0, coulomb_nm=0.0, measurement_delay_s=0.002, torque_bandwidth_hz=150.0,
                  velocity_filter_hz=300.0, velocity_noise_rad_s=0.0)  # fmt: skip
    result = tune(servo, ServoSim(servo, truth), Objective(repeats=1), seed=seed)
    ceiling, inertia = result.verdicts["j"]["wn_max"], result.models["j"].inertia_kg_m2
    assert seed.natural_frequency(inertia) > ceiling  # the fixture's premise: the start sits above it
    assert result.gains["j"].natural_frequency(inertia) <= ceiling * (1 + 1e-6), result.notes
    assert result.gains["j"] != servo.gains, result.notes  # and the tune still finds something under the ceiling (3x better tracking)


def test_the_stop_floor_never_loosens_an_explicit_allocation():
    """The stop rule's 0.05 mrad floor must not override an explicit 0.02 mrad allocation (a stop regressing 0.01 -> 0.04 mrad).
    The floor applies only where the goal states no allocation."""

    from pidtuna.tune import rejections
    from pidtuna.types import Score

    def scored(stop: float, tracking: float) -> Score:
        return Score(stop_p50_mrad=stop, stop_p90_mrad=stop, stop_max_mrad=stop, stops=8, tracking_rms_mrad=tracking, max_error_mrad=tracking,
                     ringing_mrad=0.0, chatter_nm=0.0, saturation=0.0, overshoot=0.0, complete=True)  # fmt: skip

    gates = dict(ringing_mrad=2.0, chatter_nm=1.0)
    assert any("stop p90" in reason for reason in rejections(scored(0.04, 1.0), scored(0.01, 10.0), Objective(stop_allocation_mrad=0.02), **gates))
    assert not rejections(scored(0.008, 1.0), scored(0.0065, 3.0), Objective(), **gates)  # no allocation, under the floor


def test_a_run_with_a_broken_clock_is_not_complete():
    """One NaN timestamp empties the windowed trace; an empty run must not score complete (NaN stop and tracking)."""

    from pidtuna.types import Tape, Trace

    rows = 201
    t = np.arange(rows) / 100.0
    zeros = np.zeros(rows)
    trace = Trace(tape=Tape("t", "hold"), controller=Controller(Gains(1.0, 0.1)), t=t, q=zeros, qd=zeros, tau_nm=zeros, q_target=zeros,
                  qd_target=zeros, tau_ff_nm=zeros, torque_cap_nm=10.0)  # fmt: skip
    assert score(trace).complete
    broken = replace(trace, t=np.concatenate(([np.nan], t[1:])))
    assert not score(broken).complete


def test_a_described_spring_is_identified_with_the_joint():
    """The tune identifies with a position term when the description states a spring on a linear axis, so the inertia that maps wn to kp
    is the carriage's (2.5 kg), not what the spring leaves of it on the chirp (1.30 kg read before)."""

    from pidtuna.plants.morphologies import case

    spring = case("mass_spring", description_seed=0)
    result = tune(spring.servo, spring.plant, Objective(repeats=1), feedforward=spring.feedforward, seed=spring.seed, oracle=False)
    model = result.models["mass_spring"]
    assert model.inertia_kg_m2 == pytest.approx(spring.plant.truth.inertia_kg_m2, rel=0.2), model
    assert model.stiffness_nm_rad == pytest.approx(spring.plant.truth.spring_nm_rad, rel=0.2), model


def test_the_tune_holds_the_linear_range_bound_it_can_read_off_its_own_model():
    """Contract amendment 1 admits only gains inside every analytic bound; the linear-range bound (kp x 1 % of travel inside the cap
    left after the load) needs nothing but the identified load and the servo's cap and travel, so the tuner holds it too. The linear
    actuator's second description delivered kp 2.04e5 N/m, 1.4x past it, saturating 2.8 % of its held-out rows."""

    from pidtuna.analytic import LoopModel, linear_range_budget
    from pidtuna.plants.morphologies import case

    spring = case("mass_spring", description_seed=1)
    result = tune(spring.servo, spring.plant, spring.objective, feedforward=spring.feedforward, seed=spring.seed, oracle=False)
    model, servo = result.models["mass_spring"], spring.servo
    cap = min(servo.envelope.max_torque_nm, servo.torque_limit_nm)
    ceiling = linear_range_budget(model, LoopModel(torque_cap_nm=cap, travel=servo.envelope.travel_rad, gravity_load_nm=model.gravity_cos_nm))
    from pidtuna import gains as gainlib

    tuned = result.gains["mass_spring"]
    push = tuned.kp + tuned.kd * gainlib.bandwidth_of(tuned, model)[0]  # the bound counts the D term's push too (round 3)
    assert push <= ceiling * 1.02, (result.gains, ceiling, result.notes)
    assert result.verdicts["mass_spring"]["linear_range_budget"] == pytest.approx(ceiling)


def _zeta_on(gains, model):
    from pidtuna import gains as gainlib

    return gainlib.bandwidth_of(gains, model)[1]


def test_the_pick_keeps_the_stated_damping_unless_another_is_clearly_better():
    """The caller sets the damping ratio ahead of time; the refine's band is room to move, not a menu picked by noise. On the linear
    actuator the band's top (zeta 1.0) cost 1 % less than the stated 0.8 at the same bandwidth and was picked - kd 27 % over the closed
    form. Leaving the stated ratio takes the same >= min_improvement evidence as leaving the as-found gains or the analytic start."""

    from pidtuna.plants.morphologies import case

    spring = case("mass_spring", description_seed=0)
    result = tune(spring.servo, spring.plant, spring.objective, feedforward=spring.feedforward, seed=spring.seed, oracle=False)
    zeta = _zeta_on(result.gains["mass_spring"], result.models["mass_spring"])
    assert zeta == pytest.approx(spring.objective.damping_ratio, abs=0.05), (zeta, result.gains, result.notes)


def test_no_final_outside_the_objectives_damping_band_is_delivered():
    """The analytic start of a description that says 1.75x the inertia carries 1.32x the kd its bandwidth needs: zeta 1.05 on the joint
    as identified, outside the band the caller set (0.65-1.0). It came back as the incumbent all the same; a final outside the band
    is refused like one that rings."""

    from pidtuna.plants.morphologies import case

    spring = case("mass_spring", description_seed=1)
    result = tune(spring.servo, spring.plant, spring.objective, feedforward=spring.feedforward, seed=spring.seed, oracle=False)
    low, high = spring.objective.damping_band
    zeta = _zeta_on(result.gains["mass_spring"], result.models["mass_spring"])
    assert low - 1e-6 <= zeta <= high + 1e-6, (zeta, result.gains, result.notes)


def test_the_tune_caps_wn_at_a_third_of_the_structural_mode_measured_or_from_the_datasheet():
    """Round 3: a structural mode bounds the bandwidth at a third of it (the analytic stage's rule), and the tuner now holds it too - the mode
    it measures with a chirp through the band around the description's datasheet figure, or that figure when the measurement is inconclusive."""

    from pidtuna.plants.morphologies import case

    belt = case("conveyor", description_seed=0)
    assert belt.servo.structural_hz
    result = tune(belt.servo, belt.plant, Objective(repeats=1), feedforward=belt.feedforward, seed=belt.seed, oracle=False)
    verdict = result.verdicts["conveyor"]
    assert verdict["structural_source"] in ("measured", "datasheet") and verdict["structural_hz"] > 0
    assert verdict["wn_max"] <= 2 * math.pi * verdict["structural_hz"] / 3 * (1 + 1e-6)
    assert result.log.find(stage="identify", kind="structural mode")


def test_no_refine_candidate_outside_the_band_is_admissible():
    """Round 3, the gantry's Y: a grid point whose kp the guard clipped came out at zeta 1.08 and was picked; only verify refused it,
    and the tune fell a whole level back to a runner-up. The band applies in the refine as it does at verify."""

    from pidtuna.plants.morphologies import case

    gantry = case("gantry", description_seed=0)
    servo = gantry.arm_plant.arm.joint("axis_y")
    goal = gantry.objective
    result = tune(servo, gantry.arm_plant.joint("axis_y", holds={}), goal, feedforward=gantry.feedforward["axis_y"], seed=gantry.seed["axis_y"], oracle=False)
    low, high = goal.damping_band
    rows = [event for event in result.log.find(stage="refine", kind="candidate")]
    outside = [event for event in rows if not low - 1e-3 <= event.data["zeta"] <= high + 1e-3]
    assert outside, "the premise: the clipped grid offers points outside the band"
    assert all(any("outside the objective's band" in reason for reason in event.gates["rejected"]) for event in outside)


class _SaturatesThePicksHeldOutMoves:
    """A ServoSim on which the refine's pick (the controller ``tune`` labels "tuned") asks for the cap on 3 % of every held-out tape's rows,
    all while the reference moves: its held-out saturation tips just past the gate and nothing else changes - not the motion, not the
    stops, not the chatter (which reads the holds)."""

    torque_sample_phase = 0.0
    SHARE = 0.03

    def __init__(self, sim, held_out_seed):
        self.sim, self.servo, self.held_out_seed = sim, sim.servo, held_out_seed

    def with_seed(self, seed):
        return _SaturatesThePicksHeldOutMoves(self.sim.with_seed(seed), self.held_out_seed)

    def run(self, tape, controller):
        trace = self.sim.run(tape, controller)
        if controller.label == "tuned" and tape.name.endswith(f"-s{self.held_out_seed}"):
            moving = np.nonzero(np.abs(trace.qd_target) > 1e-9)[0][: int(math.ceil(self.SHARE * len(trace.t)))]
            tau = trace.tau_nm.copy()
            tau[moving] = np.where(tau[moving] < 0.0, -trace.torque_cap_nm, trace.torque_cap_nm)
            trace = replace(trace, tau_nm=tau)
        return trace

    def run_many(self, jobs):
        return [self.run(tape, controller) for tape, controller in jobs]


def test_a_pick_refused_on_held_out_for_saturation_alone_is_bisected_down_toward_the_runner_up():
    """The lever under description seed 0, held-out seed 2 (pidtuna 99ef82c): the pick at the linear-range ceiling (wn 15.7) saturated 2.1 %
    of its held-out rows against the 2 % gate, and verify used to fall a whole level to the runner-up at wn 11.4. It bisects wn between the two instead -
    each probe through the search's gates on the evaluation tapes first, held-out only as its final check - and delivers the highest wn
    that passes.

    WHY the plant adds the saturation, and held-out seed 5 (pidtuna 0400d98): with the lever's kinetic Coulomb read above its Stribeck
    hump its linear-range ceiling rose (73.8 -> 83.5 N.m/rad), and the pick there (wn 16.7) passes held-out seed 2, as it does seeds 3-20;
    where it tipped over by itself (description seed 1, held-out 4 and 15) no runner-up had passed to bisect toward. So only the pick's
    own held-out run asks for the cap, on 3 % of its moving rows - its saturation past the gate, every other score its own - and the
    bisection's probes play the real lever. On held-out seed 5 the first runner-up (wn 12.7) saturates 2.3 % by itself, so verify
    would fall two levels, to the second at wn 9.5; on seeds 1, 3 and 6 that runner-up passes and, at zeta 0.95, costs less than any
    probe at the pick's zeta 0.68 below it - it is rightly delivered there, and no bisection result is. WHY the model's own wn: since
    74adaaf the identified model carries gravity's spring, wn = sqrt((kp + k) / J)."""

    from pidtuna.plants.morphologies import case

    lever = case("lever", description_seed=0)
    plant = _SaturatesThePicksHeldOutMoves(lever.plant, held_out_seed=5)
    tuning = tune(lever.servo, plant, lever.objective, feedforward=lever.feedforward, seed=lever.seed, oracle=False, held_out_seed=5)
    finals = tuning.log.find(stage="verify", kind="final")
    pick = next(event for event in finals if event.label == "tuned")
    assert pick.gates["rejected"] and all(reason.startswith("saturates") for reason in pick.gates["rejected"])
    model = tuning.models["lever"]
    wn_of = lambda gains: gainlib.bandwidth_of(gains, model)[0]  # noqa: E731
    runner_up = max((event for event in finals if event.label.startswith("runner-up") and not event.gates["rejected"]), key=lambda event: wn_of(event.gains))
    probes = [event for event in finals if event.label.startswith("saturation bisection")]
    assert probes and all(wn_of(runner_up.gains) < wn_of(event.gains) < wn_of(pick.gains) for event in probes)
    passed = [event for event in probes if not event.gates["rejected"] and event.gates["beats_as_found"]]
    assert passed
    delivered = tuning.gains["lever"]
    assert delivered == max(passed, key=lambda event: wn_of(event.gains)).gains
    assert wn_of(delivered) > 1.1 * wn_of(runner_up.gains)


def test_a_pick_refused_for_saturation_alone_with_no_passing_runner_up_is_still_bisected_down():
    """The lever under description seed 1, held-out seed 4 (pidtuna 0400d98): the pick at the linear-range ceiling (wn 16.8, cost 1.17)
    saturated 2.1 % of its held-out rows against the 2 % gate, and verify kept as found (cost 2.00) - no runner-up had passed the refine to
    bisect toward: with gravity's spring the grid's softer levels sit lower in kp (kp = J wn^2 - k) and the 0.8 x ceiling level stopped at
    37.5 mrad against as found's 35.5. The bisection's lower end is then the next softer level the refine played, passed or refused there:
    every probe goes through the refine's gates on the evaluation tapes before it plays held-out, so a refused end is only a bracket."""

    from pidtuna.plants.morphologies import case

    lever = case("lever", description_seed=1)
    tuning = tune(lever.servo, lever.plant, lever.objective, feedforward=lever.feedforward, seed=lever.seed, oracle=False, held_out_seed=4)
    finals = tuning.log.find(stage="verify", kind="final")
    pick = next(event for event in finals if event.label == "tuned")
    assert pick.gates["rejected"] and all(reason.startswith("saturates") for reason in pick.gates["rejected"]), pick.gates
    assert not any(event.label.startswith("runner-up") and not event.gates["rejected"] for event in finals)  # the premise: none passed
    model = tuning.models["lever"]
    wn_of = lambda gains: gainlib.bandwidth_of(gains, model)[0]  # noqa: E731
    delivered = tuning.gains["lever"]
    assert (delivered.kp, delivered.kd) != (lever.servo.gains.kp, lever.servo.gains.kd), tuning.notes
    passed = [event for event in finals if event.label.startswith("saturation bisection") and not event.gates["rejected"] and event.gates["beats_as_found"]]
    assert passed and delivered == max(passed, key=lambda event: wn_of(event.gains)).gains, tuning.notes
    assert wn_of(delivered) < wn_of(pick.gains)
    assert tuning.after["lever"].saturation <= lever.objective.max_saturation


def test_the_ringing_gate_does_not_read_one_encoder_counts_flicker_as_ringing():
    """hand_9 under its first description, f1_j2 (regret 0.47): the pick (wn 312) was refused on held-out tapes for "ringing" of 0.11 mrad
    against a 0.05 mrad threshold - the hold flipping between two adjacent counts of a 14-bit encoder (0.38 mrad a count; such a flicker's
    RMS reaches half a count). The factory gains never move a finger, so no as-found hold noise raised the threshold off its floor. The
    floor is at least half a count of the joint's encoder."""

    import math

    from pidtuna.plants.morphologies import case
    from pidtuna.tune import RINGING_FLOOR_MRAD, ringing_floor_mrad

    hand = case("hand_9", description_seed=0)
    servo = hand.arm_plant.arm.joint("f1_j2")
    count_mrad = 1e3 * 2 * math.pi / 2**14
    assert ringing_floor_mrad(servo) == pytest.approx(0.5 * count_mrad)
    assert ringing_floor_mrad(servo) > 0.11  # the flicker that refused the pick
    lever = case("lever", description_seed=0)
    assert ringing_floor_mrad(lever.servo) >= RINGING_FLOOR_MRAD
