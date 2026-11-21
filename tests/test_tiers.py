"""Tiers: provenance survives a round trip, a tier's pick seeds the next, real traces move the model toward a truth the tuner
never sees, and the ledger keeps the lineage. Each check can fail: the truth is hidden in a ServoSim."""

from __future__ import annotations

import json
import math
from dataclasses import replace

import pytest

from pidtuna import tapes, tiers
from pidtuna.config import joint_document
from pidtuna.plants.demo_joints import demo_joint
from pidtuna.plants.servo_sim import ServoSim
from pidtuna.tune import tune
from pidtuna.types import Gains, Objective, PlantModel


def _proposal(kp: float = 30.0, kd: float = 0.6, stop: float = 2.0) -> dict:
    """A joint's gains-1 document, cut to what the tiers read."""

    tuned = {"gains_si": {"kp": kp, "kd": kd, "ki": 0.0, "ilimit": None}, "board": {}}
    as_found = {"gains_si": {"kp": 10.0, "kd": 0.3, "ki": 0.0, "ilimit": None}, "board": {}}
    return {"joint": "j", "tuned": tuned, "as_found": as_found, "after": {"stop_p90_mrad": stop}, "before": {"stop_p90_mrad": 5.0}}


def test_provenance_names_its_tier_model_and_data():
    with pytest.raises(ValueError):
        tiers.Provenance(tier="lab", model_version="m1", data_source="sim")
    with pytest.raises(ValueError):
        tiers.Provenance(tier="sim", model_version="", data_source="sim")


def test_record_round_trips_and_detects_an_edit():
    sim = tiers.record("sim", {"elbow": _proposal()}, model_version="m1", data_source="simulated", stamp="2026-01-01T00:00:00+00:00")
    document = json.loads(json.dumps(sim.to_json()))
    again = tiers.TierRecord.from_json(document)
    assert again.digest == sim.digest and again.provenance == sim.provenance
    document["joints"]["elbow"]["tuned"]["gains_si"]["kp"] = 99.0
    with pytest.raises(ValueError, match="digest mismatch"):
        tiers.TierRecord.from_json(document)


def test_seed_servo_seeds_the_previous_pick_and_keeps_the_as_found_gains():
    """No relative range by default: the next tier's servo carries none (the analytic bounds and the live gates hold its search) and the
    seed is the previous pick as it is, however far from the as-found gains. An owner's ``ceiling`` cuts kp (and kd, unless
    ``kd_ceiling`` says otherwise) and the seed is clipped into it; a range the servo already carries stays, cut at the ceiling."""

    servo, _ = demo_joint("lever")
    as_found = servo.gains
    pick_kp, pick_kd = as_found.kp * 20.0, as_found.kd * 0.1  # far from the as-found gains, both ways
    sim = tiers.record("sim", {servo.name: _proposal(kp=pick_kp, kd=pick_kd)}, model_version="m1", data_source="simulated")
    seeded, seed = tiers.seed_servo(servo, sim)
    assert seeded.gains == as_found  # before/after stays against what the joint runs now
    assert seeded.envelope.gain_scale_range is None and seeded.envelope.kd_range is None  # no uncited range is added
    assert isinstance(seed, Gains) and math.isclose(seed.kp, pick_kp) and math.isclose(seed.kd, pick_kd)  # PD gains only: no feed-forward rides along
    capped, capped_seed = tiers.seed_servo(servo, sim, ceiling=5.0)
    assert capped.envelope.gain_scale_range == (0.0, 5.0) and capped.envelope.kd_range == (0.0, 5.0)
    assert capped_seed.kp == pytest.approx(5.0 * as_found.kp)  # the seed is clipped into the owner's ceiling
    split, split_seed = tiers.seed_servo(servo, sim, ceiling=5.0, kd_ceiling=0.05)
    assert split.envelope.gain_scale_range[1] == 5.0 and split.envelope.kd_range[1] == 0.05
    assert split_seed.kd <= 0.05 * as_found.kd + 1e-12
    cited = replace(servo, envelope=replace(servo.envelope, gain_scale_range=(0.5, 40.0)))
    kept, kept_seed = tiers.seed_servo(cited, sim, ceiling=30.0)
    assert kept.envelope.gain_scale_range == (0.5, 30.0) and kept.envelope.kd_range == (0.5, 30.0)
    assert kept_seed.kp == pytest.approx(20.0 * as_found.kp) and kept_seed.kd == pytest.approx(0.5 * as_found.kd)  # clipped into the range


def test_blend_weights_by_rows_and_keeps_unseen_gravity():
    prior = PlantModel(inertia_kg_m2=1.0, viscous_nm_s_rad=0.0, coulomb_nm=0.0, gravity_sin_nm=2.0, rows=100)
    fit = PlantModel(inertia_kg_m2=3.0, viscous_nm_s_rad=1.0, coulomb_nm=1.0, gravity_sin_nm=0.0, rows=300, source="identified (gravity dropped (not excited))")
    out = tiers.blend(prior, fit, prior_rows=100)
    assert out.inertia_kg_m2 == pytest.approx(2.5) and out.coulomb_nm == pytest.approx(0.75)
    assert out.gravity_sin_nm == 2.0  # the fit could not see gravity: the prior's stays
    refused = tiers.blend(prior, replace(fit, source="prior (ill-conditioned)"), prior_rows=100)
    assert refused.inertia_kg_m2 == 1.0


def test_reidentify_moves_a_wrong_model_toward_the_hidden_truth():
    servo, truth = demo_joint("lever")
    plant = ServoSim(servo, truth)
    wrong = PlantModel(inertia_kg_m2=truth.inertia_kg_m2 * 3.0, viscous_nm_s_rad=truth.viscous_nm_s_rad * 0.2, coulomb_nm=0.0,
                       source="description")  # fmt: skip
    traces = [plant.run(tape, servo.as_found) for tape in tapes.identification(servo)]
    provenance = tiers.Provenance(tier="bench", model_version="m1", data_source="bench session 1")
    update = tiers.reidentify(servo.name, wrong, traces, provenance=provenance, version="m2", prior_rows=50)
    before = abs(wrong.inertia_kg_m2 - truth.inertia_kg_m2)
    after = abs(update.posterior.inertia_kg_m2 - truth.inertia_kg_m2)
    assert update.measured_rows > 50
    assert after < 0.5 * before, (wrong.inertia_kg_m2, update.posterior.inertia_kg_m2, truth.inertia_kg_m2)
    assert update.posterior.coulomb_nm > 0.0
    round_trip = tiers.ModelUpdate.from_json(json.loads(json.dumps(update.to_json())))
    assert round_trip.posterior.inertia_kg_m2 == pytest.approx(update.posterior.inertia_kg_m2, rel=1e-5)  # model_dict keeps 6 figures


def test_prediction_gap_is_observed_over_predicted():
    sim = tiers.record("sim", {"j": _proposal(stop=2.0)}, model_version="m1", data_source="simulated")
    bench = tiers.record("bench", {"j": _proposal(stop=3.0)}, model_version="m1", data_source="bench", parent=sim)
    assert tiers.prediction_gap(sim, bench, "j") == pytest.approx(1.5)
    assert tiers.prediction_gap(sim, bench, "missing") is None
    nan = tiers.record("bench", {"j": _proposal(stop=float("nan"))}, model_version="m1", data_source="bench")
    assert tiers.prediction_gap(sim, nan, "j") is None


def test_ledger_keeps_lineage_and_the_newest_model(tmp_path):
    ledger = tiers.Ledger(tmp_path / "ledger.jsonl")
    sim = tiers.record("sim", {"j": _proposal()}, model_version="m1", data_source="simulated")
    bench = tiers.record("bench", {"j": _proposal(stop=3.0)}, model_version="m1", data_source="bench", parent=sim)
    deployed = tiers.record("deployed", {"j": _proposal(stop=2.5)}, model_version="m2", data_source="logs", parent=bench)
    for item in (sim, bench, deployed):
        ledger.add(item)
    provenance = tiers.Provenance(tier="bench", model_version="m1", data_source="bench")
    prior = PlantModel(1.0, 0.0, 0.0, rows=10)
    ledger.add(tiers.ModelUpdate("j", prior, replace(prior, inertia_kg_m2=2.0), replace(prior, inertia_kg_m2=1.5), 10, 10, provenance, "m2"))
    assert [item.tier for item in ledger.lineage(deployed.digest)] == ["deployed", "bench", "sim"]
    assert ledger.latest("bench").digest == bench.digest
    assert ledger.model("j").inertia_kg_m2 == 1.5 and ledger.model("other") is None
    assert len(ledger.lines()) == 4  # append-only


def test_the_loop_a_sim_tier_on_a_wrong_model_then_bench_then_resim_predicts_the_bench_better():
    """The whole loop on one joint: SIM on a deliberately wrong model, BENCH on the hidden truth seeded from it, re-identify from
    the bench traces, SIM again on the posterior. The second SIM tier's prediction of the bench must be closer than the first's."""

    from pidtuna.plants.servo_sim import Truth

    servo, truth = demo_joint("lever")
    goal = Objective(stop_allocation_mrad=4.0, repeats=1)
    wrong_truth = replace(truth, inertia_kg_m2=truth.inertia_kg_m2 * 2.5, coulomb_nm=truth.coulomb_nm * 0.3, static_nm=truth.static_nm * 0.3)
    assert isinstance(wrong_truth, Truth)

    def sim_record(model_truth, version, parent=None):
        result = tune(servo, ServoSim(servo, model_truth, seed=3), goal, oracle=False)
        return tiers.record("sim", {servo.name: joint_document(result, servo)}, model_version=version, data_source="simulated", parent=parent), result

    sim1, result1 = sim_record(wrong_truth, "m1")
    bench_servo, seed = tiers.seed_servo(servo, sim1)
    real = ServoSim(bench_servo, truth, seed=11)  # the plant enforces the same gain bounds the tuner searches (none by default)
    bench_result = tune(bench_servo, real, goal, seed=seed, oracle=False)
    bench = tiers.record("bench", {servo.name: joint_document(bench_result, bench_servo)}, model_version="m1", data_source="bench (hidden truth)", parent=sim1)
    traces = [real.run(tape, servo.as_found) for tape in tapes.identification(servo)]
    update = tiers.reidentify(servo.name, result1.models[servo.name], traces, provenance=bench.provenance, version="m2", prior_rows=50)
    m = update.posterior
    refit_truth = replace(wrong_truth, inertia_kg_m2=m.inertia_kg_m2, viscous_nm_s_rad=m.viscous_nm_s_rad, coulomb_nm=m.coulomb_nm,
                          static_nm=m.coulomb_nm * truth.static_nm / truth.coulomb_nm if truth.coulomb_nm else m.coulomb_nm)  # fmt: skip
    sim2, _ = sim_record(refit_truth, "m2", parent=bench)
    # the as-found controller is the same on every tier: compare each sim's prediction of the as-found stop with the bench's
    gap1 = tiers.prediction_gap(sim1, bench, servo.name, which="before")
    gap2 = tiers.prediction_gap(sim2, bench, servo.name, which="before")
    assert gap1 is not None and gap2 is not None
    # measured: 0.69 -> 1.10; with the blend switched off (re-identification a no-op) 0.69 -> 0.69, so the log gap must at least halve
    assert abs(math.log(gap2)) < 0.5 * abs(math.log(gap1)), (gap1, gap2)


def test_friction_fit_recovers_coulomb_with_a_known_inertia_and_refuses_one_direction():
    from pidtuna.types import Tape

    servo, truth = demo_joint("lever")
    plant = ServoSim(servo, truth)
    # slow constant-speed sweeps, as a homing seek or a jog: both directions, long legs
    jog = Tape(name="jog", kind="waypoints", legs=((0.2, 2.0, 0.3), (-0.2, 4.0, 0.3), (0.0, 2.0, 0.3)), motion_class="jog")
    traces = [plant.run(jog, servo.as_found)]
    prior = PlantModel(inertia_kg_m2=truth.inertia_kg_m2, viscous_nm_s_rad=0.0, coulomb_nm=0.0, gravity_sin_nm=truth.gravity_sin_nm, rows=100)
    fit = tiers.identify_friction(traces, prior)
    assert fit.rows > 50 and fit.source.startswith("identified friction")
    assert fit.coulomb_nm == pytest.approx(truth.coulomb_nm, rel=0.35), (fit.coulomb_nm, truth.coulomb_nm)
    assert fit.inertia_kg_m2 == prior.inertia_kg_m2  # never fitted here
    one_way = Tape(name="up", kind="waypoints", legs=((0.2, 3.0, 0.3),), motion_class="jog")
    trace = plant.run(one_way, servo.as_found)
    keep = trace.t - trace.t[0] < 3.2  # the outbound leg only (the tape returns to its start afterwards)
    outbound = replace(trace, t=trace.t[keep], q=trace.q[keep], qd=trace.qd[keep], tau_nm=trace.tau_nm[keep], q_target=trace.q_target[keep],
                       qd_target=trace.qd_target[keep], tau_ff_nm=trace.tau_ff_nm[keep])  # fmt: skip
    refused = tiers.identify_friction([outbound], prior)
    assert refused.rows == 0 and refused.source.startswith("prior")


def test_kd_scale_range_bounds_kd_on_its_own():
    from pidtuna.types import Envelope

    servo, _ = demo_joint("lever")
    split = replace(servo, envelope=replace(servo.envelope, gain_scale_range=(0.5, 2.0), kd_scale_range=(0.5, 50.0)))
    (kp_low, kp_high), (kd_low, kd_high) = split.gain_bounds()
    assert kp_high == pytest.approx(2.0 * servo.gains.kp) and kd_high == pytest.approx(50.0 * servo.gains.kd)
    unset = Envelope(travel_rad=0.3, max_speed_rad_s=2.0)  # travel and speed are stated (a bare Envelope() is refused)
    assert unset.kd_range is None and unset.gain_scale_range is None  # unset: no relative range at all
    shared = replace(servo, envelope=replace(servo.envelope, gain_scale_range=(0.5, 2.0)))
    assert shared.envelope.kd_range == (0.5, 2.0)  # kd follows a kp range when it sets none of its own
