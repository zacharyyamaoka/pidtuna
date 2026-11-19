"""ServoSim's digital-twin terms: friction at capture, the encoder PLL, the command delay and a rotor-keyed cogging map - each off
by default - and a geared joint with every one of them on (illustrative numbers, not a measured twin)."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from pidtuna import score, tapes
from pidtuna.plants.demo_joints import demo_joint
from pidtuna.plants.servo_sim import Truth, pll_gains, pll_step, simulate
from pidtuna.types import Controller, Envelope, Feedforward, Gains, PlantModel, Servo, Tape

SERVO = Servo(name="joint", gains=Gains(kp=16.0, kd=0.32), envelope=Envelope(travel_rad=0.5, max_speed_rad_s=3.0, max_torque_nm=2.8, origin_rad=0.0),
              torque_limit_nm=2.8)  # fmt: skip
STEPS = Tape("steps", "waypoints", legs=((0.1, 0.4, 0.6), (0.0, 0.4, 0.6), (-0.1, 0.4, 0.6), (0.0, 0.4, 0.6)))


def _geared(**changes) -> Truth:
    base = dict(inertia_kg_m2=0.003, viscous_nm_s_rad=0.12, coulomb_nm=0.5, static_nm=0.7, stribeck_speed_rad_s=0.3, torque_bandwidth_hz=250.0,
                encoder_counts_per_output_rev=163840.0, measurement_delay_s=0.0, velocity_noise_rad_s=0.0)  # fmt: skip
    return Truth(**{**base, **changes})


# A geared joint with every twin term on, illustrative round numbers: the lever's friction (laid flat, no gravity), a capture level,
# the command transport delay, the current limit and a 5/rev rotor cogging map in the board's rotor frame. No velocity noise.
TWIN = {"inertia_kg_m2": 0.12, "static_nm": 0.8, "coulomb_nm": 0.6, "stribeck_speed_rad_s": 0.3, "viscous_nm_s_rad": 0.06, "capture_nm": 0.5,
        "capture_speed_rad_s": 0.05, "capture_dwell_s": 0.01, "command_delay_s": 0.002, "torque_limit_nm": 2.5, "cogging_nm": (-0.12, 0.03)}  # fmt: skip


def _twin(rotor_per_output: float, *, cogging_phase_rad: float = 0.0) -> tuple[Servo, Truth]:
    """The lever's servo on a board turning ``rotor_per_output`` (SIGNED) rotor turns per output turn, with every twin term on:
    ``cogging_phase_rad`` is the session's rotor offset as a detent phase (the map itself stays in the board's rotor frame, as a
    runner is sent it)."""

    terms = TWIN
    servo, _ = demo_joint("lever")
    a, b = terms["cogging_nm"]
    truth = Truth(
        inertia_kg_m2=terms["inertia_kg_m2"], viscous_nm_s_rad=terms["viscous_nm_s_rad"], coulomb_nm=terms["coulomb_nm"], static_nm=terms["static_nm"],
        stribeck_speed_rad_s=terms["stribeck_speed_rad_s"], torque_bandwidth_hz=250.0, encoder_counts_per_output_rev=163840.0, measurement_delay_s=0.0,
        velocity_noise_rad_s=0.0, capture_nm=terms["capture_nm"], capture_speed_rad_s=terms["capture_speed_rad_s"], capture_dwell_s=terms["capture_dwell_s"],
        encoder_pll_hz=200.0, command_delay_s=terms["command_delay_s"], ripple_harmonic=5,
        ripple_rotor_per_output=rotor_per_output, ripple_cos_nm=a, ripple_sin_nm=b, ripple_rotor_offset_rev=cogging_phase_rad / (2 * math.pi * 5),
    )  # fmt: skip
    return replace(servo, rotor_per_output=rotor_per_output, torque_limit_nm=min(servo.torque_limit_nm, terms["torque_limit_nm"])), truth


def _stops(truth: Truth, controller: Controller | None = None) -> list[float]:
    return score.stop_errors_mrad(simulate(SERVO, truth, STEPS, controller or SERVO.as_found))


def test_a_capture_level_at_the_static_level_is_the_plain_joint_bit_for_bit():
    plain = simulate(SERVO, _geared(), STEPS, SERVO.as_found)
    same = simulate(SERVO, _geared(capture_nm=0.7, capture_speed_rad_s=0.05, capture_dwell_s=0.01), STEPS, SERVO.as_found)
    assert np.array_equal(plain.q, same.q) and np.array_equal(plain.tau_nm, same.tau_nm)


def test_capture_leaves_friction_alone_above_the_capture_speed():
    """The capture level acts only below the capture speed (a first version capped sliding friction at every speed)."""

    sweep = Tape("sweep", "waypoints", legs=((0.3, 0.25, 0.3),))  # fast: well above 0.05 rad/s for most of the move
    plain = simulate(SERVO, _geared(), sweep, SERVO.as_found)
    captured = simulate(SERVO, _geared(capture_nm=0.4, capture_speed_rad_s=0.05, capture_dwell_s=10.0), sweep, SERVO.as_found)
    outbound = plain.t < plain.t[np.argmax(plain.q_target)]  # before the first hold (a long dwell changes how the hold rests)
    fast = outbound & (np.abs(plain.qd_target) > 0.5)
    assert fast.sum() > 10 and np.max(np.abs(plain.q - captured.q)[fast]) < 1e-4


def test_capture_lets_a_decelerating_joint_slide_on_until_the_push_falls_to_the_capture_level():
    plain = np.abs(_stops(_geared()))
    captured = np.abs(_stops(_geared(capture_nm=0.4, capture_speed_rad_s=0.05, capture_dwell_s=0.01)))
    kp_mrad = 1e3 / SERVO.gains.kp
    assert np.median(captured) < np.median(plain)
    assert max(captured) <= 0.4 * kp_mrad * 1.05 + 0.1  # rests where kp e <= the capture level
    assert max(plain) <= 0.7 * kp_mrad * 1.05 + 0.1


def test_the_pll_velocity_lags_a_steady_motion_by_two_zeta_over_wn():
    kp, ki = pll_gains(200.0)
    dt, omega = 1.0 / 4000.0, 2.0 * math.pi * 1.0
    estimate, velocity, rows = 0.0, 0.0, []
    for tick in range(8000):
        t = tick * dt
        estimate, velocity = pll_step(math.sin(omega * t), estimate, velocity, kp, ki, dt)
        rows.append((t, velocity))
    t, v = np.array(rows[4000:]).T
    lags = np.linspace(0.0, 0.01, 401)
    best = lags[np.argmin([np.mean((v - omega * np.cos(omega * (t - lag))) ** 2) for lag in lags])]
    assert best == pytest.approx(2.0 / (2.0 * math.pi * 200.0 / 2.48), abs=0.0003)  # 3.95 ms


def test_a_command_delay_shifts_the_response_not_the_logged_target():
    ramp = Tape("ramp", "waypoints", legs=((0.2, 1.0, 0.5),))
    prompt, late = (simulate(SERVO, _geared(coulomb_nm=0.0, static_nm=0.0, command_delay_s=delay), ramp, SERVO.as_found) for delay in (0.0, 0.006))
    assert np.array_equal(prompt.q_target, late.q_target)
    moving = np.abs(prompt.qd_target) > 0.1
    # the tape returns, so the lag is signed by the direction of travel
    lag_error = np.mean(((late.q_target - late.q) - (prompt.q_target - prompt.q))[moving] * np.sign(prompt.qd_target[moving]))
    assert lag_error == pytest.approx(0.006 * np.mean(np.abs(prompt.qd_target[moving])), rel=0.25)


def test_a_cogging_map_holds_a_free_joint_in_a_detent():
    truth = _geared(coulomb_nm=0.0, static_nm=0.0, viscous_nm_s_rad=0.05, ripple_harmonic=5, ripple_rotor_per_output=10.0, ripple_cos_nm=0.0, ripple_sin_nm=0.2)
    soft = Controller(Gains(kp=SERVO.gains.kp * 0.001, kd=0.0), label="nearly limp")
    start = Servo(name="joint", gains=soft.gains, envelope=replace(SERVO.envelope, origin_rad=0.03), torque_limit_nm=2.8)
    trace = simulate(start, truth, Tape("hold", "hold", duration_s=3.0), soft)
    q_end = trace.q[-1]
    # rests where the joint's ripple torque -0.2 sin(50 q) is zero and restoring: 50 q = 0 mod 2 pi
    assert math.sin(50 * q_end) == pytest.approx(0.0, abs=0.05) and math.cos(50 * q_end) > 0


def test_an_ilimit_bounds_what_the_integral_can_push():
    stuck = _geared(coulomb_nm=0.9, static_nm=1.2)  # the integral alone cannot break 1.2 N.m away past an ilimit of 0.3
    free = Controller(Gains(kp=SERVO.gains.kp, kd=SERVO.gains.kd, ki=400.0), label="pi, cap-limited")
    held = Controller(Gains(kp=SERVO.gains.kp, kd=SERVO.gains.kd, ki=400.0, ilimit=0.3), label="pi, ilimit 0.3")
    assert max(np.abs(_stops(stuck, free))) < 0.5 * max(np.abs(_stops(stuck, held)))


@pytest.mark.parametrize("rotor_per_output", [10.0, -10.0])
def test_the_twin_seeded_joints_stop_inside_their_capture_band_at_ki_0(rotor_per_output):
    servo, truth = _twin(rotor_per_output, cogging_phase_rad=0.7)
    errors = []
    for tape in tapes.evaluation(servo, seed=1, classes=("pickplace",)):
        trace = simulate(servo, truth, tape, servo.as_found)
        assert trace.complete
        errors += score.stop_errors_mrad(trace)
    band_mrad = 1e3 * (truth.static_nm + abs(truth.ripple_cos_nm) + abs(truth.ripple_sin_nm)) / servo.gains.kp
    assert errors and max(np.abs(errors)) <= band_mrad


@pytest.mark.parametrize("ratio, offset_rev", [(10.0, 0.0), (-10.0, 0.0), (-10.0, 2.2825), (10.0, 0.37)])
def test_a_cogging_feedforward_from_the_plants_own_map_brings_stops_closer(ratio, offset_rev):
    """The map (a, b) is in the board's rotor frame; the plant feels it at the rotor's reading r q / 2 pi + offset and the feed-forward is
    keyed to the reply's reading - whatever the sign of r and the session's offset."""

    # little friction, so the detent is what holds a stop off its target (behind a geared joint's friction the FF pays off with an integrator)
    truth = _geared(coulomb_nm=0.01, static_nm=0.02, ripple_harmonic=5, ripple_rotor_per_output=ratio, ripple_cos_nm=-0.12, ripple_sin_nm=0.03,
                    ripple_rotor_offset_rev=offset_rev)  # fmt: skip
    compensated = Controller(SERVO.gains, Feedforward(ripple_harmonic=5, ripple_rotor_per_output=ratio, ripple_cos_nm=-0.12, ripple_sin_nm=0.03), label="cogging FF")
    plain, with_ff = np.abs(_stops(truth)), np.abs(_stops(truth, compensated))
    assert np.median(with_ff) < 0.5 * np.median(plain)  # detent band 0.124 / kp ~ 8 mrad; friction alone ~ 1


def test_the_cogging_feedforward_is_keyed_to_the_previous_replys_angle_as_the_runner_sends_it():
    """A runner adds a cos(n theta) + b sin(n theta) to each command, with theta from the PREVIOUS reply's rotor angle."""

    a, b = -0.12, 0.03
    cogging = Controller(SERVO.gains, Feedforward(ripple_harmonic=5, ripple_rotor_per_output=10.0, ripple_cos_nm=a, ripple_sin_nm=b), label="cogging FF")
    trace = simulate(SERVO, _geared(coulomb_nm=0.0, static_nm=0.0), STEPS, cogging)
    expected = a * np.cos(50.0 * trace.q[:-1]) + b * np.sin(50.0 * trace.q[:-1])  # row r's term from row r-1's reply
    assert np.max(np.abs(trace.tau_ff_nm[1:] - expected)) < 1e-12
    assert np.max(np.abs(trace.tau_ff_nm[1:] - (a * np.cos(50.0 * trace.q_target[1:]) + b * np.sin(50.0 * trace.q_target[1:])))) > 1e-3  # not the reference


def test_ilimit_survives_the_guard_and_a_gains_document_writes_it():
    from pidtuna import config
    from pidtuna.gains import clip, pd_of
    from pidtuna.log import TuningLog
    from pidtuna.types import Score, Tuning

    servo, _ = demo_joint("lever")
    # ilimit survives the guard's clip
    assert clip(Gains(servo.gains.kp, servo.gains.kd, ki=2.0, ilimit=0.25), servo).ilimit == 0.25
    # a board that integrates (ki 2, ilimit 0.25): the PD output is its ki with ilimit 0, and the document writes servo.pid_position.ilimit 0
    board = servo.with_gains(Gains(servo.gains.kp, servo.gains.kd, ki=2.0, ilimit=0.25))
    blank = Score(stop_p50_mrad=1.0, stop_p90_mrad=1.0, stop_max_mrad=1.0, stops=1, tracking_rms_mrad=1.0, max_error_mrad=1.0, ringing_mrad=0.0,
                  chatter_nm=0.0, saturation=0.0, overshoot=0.0, complete=True)
    tuning = Tuning(gains={board.name: pd_of(board.gains, board)}, before={board.name: blank}, after={board.name: blank}, ideal=None, log=TuningLog(),
                    models={board.name: PlantModel(0.004, 0.1, 0.5)})  # fmt: skip
    document = config.gains_document(tuning, board)
    assert document["joints"][board.name]["board_set"] == {"servo.pid_position.ilimit": 0.0} and document["schema"] == "pidtuna/gains-1"


def test_a_reference_keyed_cogging_feedforward_plays_at_the_target():
    """"reference" keying is a runner's target-keyed cogging: the sim plays it at q_target."""

    a, b = -0.12, 0.03
    keyed = Controller(SERVO.gains, Feedforward(ripple_harmonic=5, ripple_rotor_per_output=10.0, ripple_cos_nm=a, ripple_sin_nm=b, ripple_keyed_to="reference"))
    trace = simulate(SERVO, _geared(coulomb_nm=0.0, static_nm=0.0), STEPS, keyed)
    assert np.max(np.abs(trace.tau_ff_nm - (a * np.cos(50.0 * trace.q_target) + b * np.sin(50.0 * trace.q_target)))) < 1e-9


def _runner_cogging_nm(step: dict, last_rotor_rev: float, last_q: float, q_target: float) -> float:
    """A runner's cogging command for one plan step, written out independently: tau = a cos(2 pi n key) + b sin(2 pi n key); key = the
    previous reply's rotor_rev, plus r (q_target - q) / 2 pi when cog_key is "target"."""

    a, b = (float(value) for value in step["cog_ff_nm"].split(","))
    key = last_rotor_rev + (step["cog_rotor_per_output"] * (q_target - last_q) / (2 * math.pi) if step.get("cog_key") == "target" else 0.0)
    return a * math.cos(2 * math.pi * step["cog_harmonic"] * key) + b * math.sin(2 * math.pi * step["cog_harmonic"] * key)


def _plan_step(feedforward: Feedforward, servo: Servo) -> dict:
    """The cogging fields a runner is sent: the map rounded to 4 decimals, the harmonic, the board's SIGNED rotor ratio, the keying."""

    return {"cog_ff_nm": f"{feedforward.ripple_cos_nm:.4f},{feedforward.ripple_sin_nm:.4f}", "cog_harmonic": feedforward.ripple_harmonic,
            "cog_rotor_per_output": servo.rotor_per_output, "cog_key": "target" if feedforward.ripple_keyed_to == "reference" else "reply"}


# a state as a board reports it (illustrative): q, the board's rotor_rev, and the plan's next target
RECORDED_Q, RECORDED_ROTOR_REV, RECORDED_TARGET = 0.25, 0.95, 0.1


@pytest.mark.parametrize("rotor_per_output", [10.0, -10.0])
@pytest.mark.parametrize("keying", ["reply", "reference"])
def test_the_twins_cogging_command_is_the_one_a_runner_sends(rotor_per_output, keying):
    """A map keyed at +10 rotor turns per output turn on a board turning -10, or with the session's rotor offset baked into the
    coefficients a runner is sent, commands the opposite torque. Sim and runner must command the same torque from the same reply, at
    any rotor offset."""

    from pidtuna.plants.servo_sim import cogging_command_nm

    for phase in (0.0, 0.7, 2.9):
        servo, truth = _twin(rotor_per_output, cogging_phase_rad=phase)
        feedforward = Feedforward(ripple_harmonic=truth.ripple_harmonic, ripple_rotor_per_output=truth.ripple_rotor_per_output, ripple_cos_nm=truth.ripple_cos_nm,
                                  ripple_sin_nm=truth.ripple_sin_nm, ripple_keyed_to=keying)  # fmt: skip
        step = _plan_step(feedforward, servo)
        for last_q, q_target in ((0.2, 0.24), (-0.3, -0.25), (0.05, 0.05)):
            rotor_rev = servo.rotor_per_output * last_q / (2 * math.pi) + truth.ripple_rotor_offset_rev  # what the board reads there
            runner = _runner_cogging_nm(step, rotor_rev, last_q, q_target)
            assert cogging_command_nm(feedforward, truth, last_q, q_target) == pytest.approx(runner, abs=2e-4)  # the plan rounds (a, b)
    # the reported state, its own rotor offset
    offset = RECORDED_ROTOR_REV - servo.rotor_per_output * RECORDED_Q / (2 * math.pi)
    recorded = replace(truth, ripple_rotor_offset_rev=offset)
    assert cogging_command_nm(feedforward, recorded, RECORDED_Q, RECORDED_TARGET) == pytest.approx(
        _runner_cogging_nm(step, RECORDED_ROTOR_REV, RECORDED_Q, RECORDED_TARGET), abs=2e-4)


def test_ilimit_survives_the_deployment_record_and_plays_in_armsim():
    """A record carrying ilimit 0.8 must not load as None, and ArmSim must not play every ilimit alike."""

    from pidtuna import config
    from pidtuna.plants.hand_truths import hand_sim

    component = {"id": "j", "can_id": 1, "moteus_config": {"kp": 100.0, "kd": 2.0, "ki": 50.0, "ilimit": 0.8}}
    servo = config.servo_from_component(component, envelope=SERVO.envelope, torque_limit_nm=2.8)
    assert servo.gains.ilimit == 0.8
    sim = hand_sim(2, gain_scale_range=(0.001, 1000.0))
    joint = sim.arm.joints[0]
    tape = tapes.evaluation(joint, seed=0, classes=("pickplace",))[0]
    played = [sim.run_arm({joint.name: tape}, {joint.name: Controller(replace(joint.gains, ki=joint.gains.kp / 0.01, ilimit=limit))})[joint.name].tau_nm
              for limit in (0.001, 1.0)]
    assert not np.array_equal(played[0], played[1])


def test_a_cogging_feedforward_without_a_harmonic_cannot_be_made():
    """Harmonic 0 is 0 N.m in the sim but a constant torque in a runner that evaluates cos(0)."""

    with pytest.raises(ValueError, match="harmonic"):
        Feedforward(ripple_cos_nm=0.1)
    with pytest.raises(ValueError, match="whole harmonic"):  # a runner takes an integer: 1.5 would play as 1 there
        Feedforward(ripple_harmonic=1.5, ripple_cos_nm=0.1)
    with pytest.raises(ValueError, match="ripple_keyed_to"):
        Feedforward(ripple_harmonic=5, ripple_cos_nm=0.1, ripple_keyed_to="target")


def test_armsim_refuses_a_cogging_feedforward():
    """ArmSim would play a cogging map at the reference with no rotor offset - a rule neither the twin nor a runner uses. It models no
    cogging; the map plays on ServoSim or hardware."""

    from pidtuna.plants.hand_truths import hand_sim

    sim = hand_sim(2)
    servo = sim.arm.joints[0]
    cogging = Controller(servo.gains, Feedforward(ripple_harmonic=5, ripple_cos_nm=0.01))
    assert "cogging" in (sim.refusal({servo.name: Tape("hold", "hold", duration_s=0.5)}, {servo.name: cogging}) or "")


def test_the_reply_carries_the_encoders_filtered_value():
    """A runner keys reply cogging to ENCODER_0_POSITION, the encoder's FILTERED value (fw moteus_controller.cc); keyed to the raw counts
    before the PLL, the sim and a runner commanded different torques from the same reply."""

    from pidtuna.plants.servo_sim import cogging_command_nm

    truth = _geared(coulomb_nm=0.0, static_nm=0.0, encoder_pll_hz=200.0, ripple_harmonic=5, ripple_rotor_per_output=-10.0, ripple_cos_nm=-0.12,
                    ripple_sin_nm=0.03, ripple_rotor_offset_rev=0.4)  # fmt: skip
    feedforward = Feedforward(ripple_harmonic=5, ripple_rotor_per_output=-10.0, ripple_cos_nm=-0.12, ripple_sin_nm=0.03)
    trace = simulate(SERVO, truth, STEPS, Controller(SERVO.gains, feedforward))
    expected = [cogging_command_nm(feedforward, truth, float(q), 0.0) for q in trace.q[:-1]]  # the logged q is the board's filtered q
    assert np.max(np.abs(trace.tau_ff_nm[1:] - np.array(expected))) < 1e-12


def test_a_nan_target_is_not_a_complete_run():
    """One NaN q_target scores tracking NaN; under "complete" it would pass every gate."""

    trace = simulate(SERVO, _geared(), STEPS, SERVO.as_found)
    target = trace.q_target.copy()
    target[len(target) // 3] = np.nan
    broken = replace(trace, q_target=target)
    assert not score.score(broken).complete


def test_the_hold_friction_feedforward_pushes_toward_the_target_only_while_the_reference_holds():
    """No integrator by design - steady-state error belongs in the feed-forward. The Coulomb term is keyed to the
    reference velocity and is zero at every hold; the hold term pushes along the remaining error and fades inside its band."""

    from pidtuna.plants.servo_sim import hold_command_nm

    hold = Feedforward(hold_coulomb_nm=0.5, hold_band_rad=0.001)
    assert hold_command_nm(hold, reply_q=0.0, q_target=0.01, qd_target=0.0) == pytest.approx(0.5 * math.tanh(10.0))  # far: about the full level
    assert hold_command_nm(hold, reply_q=0.01, q_target=0.0, qd_target=0.0) < 0  # along the error
    assert abs(hold_command_nm(hold, reply_q=0.0, q_target=0.0001, qd_target=0.0)) < 0.06  # inside the band it fades
    assert hold_command_nm(hold, reply_q=0.0, q_target=0.01, qd_target=0.2) == 0.0  # moving: the velocity-keyed Coulomb term's job
    with pytest.raises(ValueError, match="band"):
        Feedforward(hold_coulomb_nm=0.5, hold_band_rad=0.0)


def test_a_hold_friction_feedforward_brings_stiction_parked_stops_closer_without_an_integrator():
    """A stiction-dominated joint (static 0.7 N.m against kp 16) parks anywhere in its friction band at ki 0; the hold term, at the
    joint's Coulomb level, walks it back toward the target - no integrator."""

    truth = _geared()
    plain = np.abs(_stops(truth))
    held = np.abs(_stops(truth, Controller(SERVO.gains, Feedforward(hold_coulomb_nm=0.5, hold_band_rad=0.0005), label="hold FF")))
    assert np.percentile(held, 90) < 0.5 * np.percentile(plain, 90), (np.percentile(plain, 90), np.percentile(held, 90))


def test_a_firmware_cogging_table_plays_without_the_reply_lag():
    """moteus's own cogging table (motor.cogging_dq_comp) is applied every control tick at the filtered angle; a runner's per-command
    cogging waits a command period for the reply. While the joint MOVES the reply keying lags the detent and the table does not: tracking error
    falls (at a hold both sit at the current angle, so stops alone cannot show it)."""

    truth = _geared(coulomb_nm=0.0, static_nm=0.0, viscous_nm_s_rad=0.05, ripple_harmonic=5, ripple_rotor_per_output=10.0, ripple_cos_nm=-0.12,
                    ripple_sin_nm=0.03, ripple_rotor_offset_rev=0.3)  # fmt: skip
    common = dict(ripple_harmonic=5, ripple_rotor_per_output=10.0, ripple_cos_nm=-0.12, ripple_sin_nm=0.03)
    reply = score.score(simulate(SERVO, truth, STEPS, Controller(SERVO.gains, Feedforward(**common), label="reply")))
    firmware = score.score(simulate(SERVO, truth, STEPS, Controller(SERVO.gains, Feedforward(**common, ripple_keyed_to="firmware"), label="firmware")))
    assert firmware.tracking_rms_mrad < 0.8 * reply.tracking_rms_mrad, (reply.tracking_rms_mrad, firmware.tracking_rms_mrad)


def test_armsim_refuses_a_hold_feedforward_it_does_not_play():
    from pidtuna.plants.hand_truths import hand_sim

    sim = hand_sim(2)
    servo = sim.arm.joints[0]
    held = Controller(servo.gains, Feedforward(hold_coulomb_nm=0.01))
    assert "hold" in (sim.refusal({servo.name: Tape("hold", "hold", duration_s=0.5)}, {servo.name: held}) or "")
