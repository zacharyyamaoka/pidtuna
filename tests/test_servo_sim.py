"""ServoSim: the control law is moteus' position loop, the joint behaves like physics, the friction band is real."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from pidtuna import score, tapes
from pidtuna.plants.demo_joints import demo_joint, demo_joints
from pidtuna.plants.servo_sim import ServoSim, Truth, controller_tick, simulate
from pidtuna.types import TAU, Controller, Envelope, Feedforward, Gains, Servo, Tape


def _frictionless_truth(**changes) -> Truth:
    base = dict(
        inertia_kg_m2=0.02, viscous_nm_s_rad=0.0, coulomb_nm=0.0, torque_bandwidth_hz=1e9, velocity_filter_hz=1e9,
        encoder_counts_per_output_rev=1e12, measurement_delay_s=0.0, velocity_noise_rad_s=0.0, loop_hz=4000.0,
    )  # fmt: skip
    return Truth(**{**base, **changes})


class _ReferenceLoop:
    """The moteus position loop, plainly: a command latches the control position, velocity and feed-forward; each tick runs
    ``controller_tick`` once. No pre-roll, no delays, no sensor model - what ``simulate`` must reduce to on an ideal joint."""

    def __init__(self, kp: float, kd: float, cap: float):
        self.kp, self.kd, self.cap = kp, kd, cap
        self.control_q, self.control_qd, self.ff, self.integral = 0.0, 0.0, 0.0, 0.0

    def set_command(self, q: float, qd: float, ff: float) -> None:
        self.control_q, self.control_qd, self.ff = q, qd, ff

    def torque(self, q: float, qd: float, dt: float) -> float:
        torque, self.control_q, self.integral = controller_tick(q, qd, self.control_q, self.control_qd, self.integral, self.kp, self.kd, 0.0, self.ff, self.cap, dt)
        return torque


def test_run_equals_a_reference_loop_on_the_moteus_law():
    # a joint with gravity but no friction, no sensor effects: run() must equal the plain loop driving the same Euler physics
    truth = _frictionless_truth(gravity_sin_nm=0.3, gravity_cos_nm=0.1)
    servo = Servo("ref", Gains(12.0, 0.4), Envelope(travel_rad=0.5, max_speed_rad_s=3.0, max_torque_nm=2.0, origin_rad=0.1), 2.0, command_rate_hz=100.0)
    tape = Tape("ref-tape", "waypoints", legs=((0.2, 0.4, 0.3), (-0.1, 0.4, 0.3)))
    controller = Controller(servo.gains, Feedforward(coulomb_nm=0.1, gravity_sin_nm=0.3, gravity_cos_nm=0.1))
    trace = simulate(servo, truth, tape, controller)

    dt, q0 = 1.0 / truth.loop_hz, servo.envelope.origin_rad
    t = np.arange(len(trace.t)) / servo.command_rate_hz
    q_rel, qd_ref, qdd_ref = tapes.render(tape, t)
    ff = controller.feedforward.torque(q_rel + q0, qd_ref, qdd_ref)
    twin = _ReferenceLoop(kp=12.0, kd=0.4, cap=2.0)
    q, qd = q0, 0.0
    ticks_per_command = int(truth.loop_hz / servo.command_rate_hz)
    ff_hold = float(controller.feedforward.torque(q0, 0.0, 0.0))

    def tick(command):
        nonlocal q, qd
        if command is not None:
            twin.set_command(*command)
        torque = twin.torque(q, qd, dt)
        drive = torque - (truth.gravity_sin_nm * math.sin(q) + truth.gravity_cos_nm * math.cos(q))
        qd += dt * drive / truth.inertia_kg_m2
        q += qd * dt
        return torque

    for _ in range(int(round(0.3 * servo.command_rate_hz))):  # pre-roll
        for index in range(ticks_per_command):
            tick((q0, 0.0, ff_hold) if index == 0 else None)
    reference_q, reference_tau = [], []
    for row in range(len(trace.t)):
        for index in range(ticks_per_command):
            command = None
            if index == 0:
                command = (q_rel[row] + q0, qd_ref[row], ff[row])
                reference_q.append(q)
            torque = tick(command)
            if index == 0:
                reference_tau.append(torque)
    assert trace.reason == "complete"
    np.testing.assert_allclose(trace.q, reference_q, atol=1e-9)
    # WHY 1e-7: the sim's velocity is now the difference of positions over dt (moteus differentiates its encoder), equal to the
    # reference's true velocity up to rounding of order 1e-8 rad/s, times kd
    np.testing.assert_allclose(trace.tau_nm, reference_tau, atol=1e-7)
    np.testing.assert_allclose(trace.tau_ff_nm, ff, atol=1e-12)
    np.testing.assert_allclose(trace.q_target, q_rel + q0, atol=1e-12)


def test_oracle_catches_a_flipped_kd_sign():
    # the mutation check: the hand-computed law must fail on a copy of it with the kd sign flipped
    def mutant(q_meas, qd_meas, control_q, control_qd, integral, kp, kd, ki, ff, cap, dt):
        return controller_tick(q_meas, qd_meas, control_q, control_qd, integral, kp, -kd, ki, ff, cap, dt)

    # moteus: the control position advances first (0.2 + 1.0 x 1 ms), then torque = -(kp (q - control) + kd (qd - control_qd))
    expected = -(10.0 * (0.1 - 0.201) + 0.3 * (-0.5 - 1.0))
    good = controller_tick(0.1, -0.5, 0.2, 1.0, 0.0, 10.0, 0.3, 0.0, 0.0, 100.0, 1e-3)[0]
    bad = mutant(0.1, -0.5, 0.2, 1.0, 0.0, 10.0, 0.3, 0.0, 0.0, 100.0, 1e-3)[0]
    assert abs(good - expected) < 1e-9
    assert abs(bad - expected) > 1e-3


def test_second_order_overshoot_matches_the_damping_ratio():
    zeta, wn, inertia = 0.3, 20.0, 0.01
    gains = Gains(kp=inertia * wn**2, kd=2 * zeta * wn * inertia)
    servo = Servo("so", gains, Envelope(travel_rad=1.0, max_speed_rad_s=1e6, max_torque_nm=1e3, origin_rad=0.0), 1e3, command_rate_hz=1000.0)
    truth = _frictionless_truth(inertia_kg_m2=inertia, loop_hz=8000.0)
    step = 0.1
    tape = Tape("step", "waypoints", legs=((step, 0.001, 1.5),))  # a move so short it is a true position step
    trace = ServoSim(servo, truth).run(tape, servo.as_found)
    assert trace.reason == "complete"
    overshoot = (np.max(trace.q) - step) / step
    expected = math.exp(-math.pi * zeta / math.sqrt(1 - zeta**2))
    assert overshoot == pytest.approx(expected, rel=0.20)
    assert abs(trace.q[-1] - 0.0) < 1e-3  # and it returns to the start with the return leg


def test_stop_error_stays_in_the_friction_band_and_is_not_zero():
    servo, truth = demo_joint("lever")
    truth = replace(truth, gravity_sin_nm=0.0)  # the band is friction's: gravity's sag under a PD is a different offset
    sim = ServoSim(servo, truth)
    kp = servo.gains.kp
    quantum_mrad = 1e3 * TAU / truth.encoder_counts_per_output_rev
    limit_mrad = 1.05 * 1e3 * truth.static_nm / kp + 2 * quantum_mrad
    errors = []
    for tape in tapes.evaluation(servo, seed=0, classes=("jog", "pickplace")):
        trace = sim.run(tape, servo.as_found)
        assert trace.complete
        errors += score.stop_errors_mrad(trace)
    assert len(errors) >= 8
    assert max(abs(error) for error in errors) <= limit_mrad
    assert float(np.median(np.abs(errors))) > 0.10 * 1e3 * truth.coulomb_nm / kp  # sticking is real, not zero


def test_coulomb_feedforward_lowers_stop_error_on_a_geared_joint():
    servo, truth = demo_joint("lever")
    truth = replace(truth, gravity_sin_nm=0.0)  # friction's term: unfed gravity's sag would swamp what a Coulomb term moves
    sim = ServoSim(servo, truth)
    plain, boosted = [], []
    boosted_controller = Controller(servo.gains, Feedforward(coulomb_nm=0.5 * truth.coulomb_nm), label="coulomb 0.5")
    for tape in tapes.evaluation(servo, seed=0):
        plain.append(sim.run(tape, servo.as_found))
        boosted.append(sim.run(tape, boosted_controller))
    assert score.score(boosted).stop_p90_mrad < score.score(plain).stop_p90_mrad


def test_refuses_what_the_envelope_or_gain_bounds_forbid():
    servo, truth = demo_joint("lever")
    sim = ServoSim(servo, truth)
    too_fast = Tape("too-fast", "waypoints", legs=((0.4, 0.2, 0.5),))  # 1.875 * 0.4 / 0.2 = 3.75 rad/s > 2.0
    with pytest.raises(ValueError, match="^refused: .*peak speed"):
        sim.run(too_fast, servo.as_found)
    too_far = Tape("too-far", "waypoints", legs=((0.9, 2.0, 0.5),))
    with pytest.raises(ValueError, match="^refused: .*reach"):
        sim.run(too_far, servo.as_found)
    tape = tapes.evaluation(servo)[0]
    sim.run(tape, Controller(servo.gains.scaled(kp_scale=2.5, kd_scale=0.1)))  # no gain range by default: nothing relative is refused
    ranged = replace(servo, envelope=replace(servo.envelope, gain_scale_range=(0.25, 2.0)))  # a caller's range (one with a source)
    sim = ServoSim(ranged, truth)
    with pytest.raises(ValueError, match="^refused: kp"):
        sim.run(tape, Controller(servo.gains.scaled(kp_scale=2.5)))
    with pytest.raises(ValueError, match="^refused: kd"):
        sim.run(tape, Controller(servo.gains.scaled(kd_scale=0.1)))
    sim.run(tape, Controller(servo.gains.scaled(kp_scale=2.0, kd_scale=0.25)))  # the bounds themselves are allowed


def test_runner_guards_end_a_run_early():
    servo, truth = demo_joint("lever")
    # a gravity load far above the torque cap: the travel guard ends the run and truncates the trace
    weak = Truth(**{**truth.__dict__, "gravity_cos_nm": 40.0})
    tape = tapes.evaluation(servo)[1]
    trace = ServoSim(servo, weak).run(tape, servo.as_found)
    assert trace.reason in ("travel", "overspeed")
    assert len(trace.t) < tapes.duration_s(tape) * servo.command_rate_hz


def test_same_seed_repeats_and_other_seed_differs():
    servo, truth = demo_joint("lever")
    tape = tapes.evaluation(servo)[2]
    sim = ServoSim(servo, truth, seed=3)
    first, again, other = sim.run(tape, servo.as_found), sim.run(tape, servo.as_found), sim.with_seed(4).run(tape, servo.as_found)
    np.testing.assert_array_equal(first.q, again.q)
    assert not np.array_equal(first.qd, other.qd)
    assert first.source == "sim:lever"


def test_run_many_equals_run_in_order():
    servo, truth = demo_joint("lever")
    sim = ServoSim(servo, truth, seed=2, workers=2)
    jobs = [(tape, servo.as_found) for tape in tapes.evaluation(servo, seed=1)] + [(tapes.evaluation(servo, seed=2)[0], Controller(servo.gains.scaled(1.5, 1.5)))]
    many = sim.run_many(jobs)
    assert len(many) == len(jobs) == 5
    for (tape, controller), trace in zip(jobs, many):
        single = sim.run(tape, controller)
        assert trace.tape == tape and trace.controller == controller
        np.testing.assert_array_equal(trace.q, single.q)
        np.testing.assert_array_equal(trace.tau_nm, single.tau_nm)


def test_every_demo_joint_runs_its_evaluation_tapes():
    for name, (servo, truth) in {**demo_joints(), "conveyor": demo_joint("conveyor")}.items():
        sim = ServoSim(servo, truth)
        for tape in tapes.evaluation(servo, seed=0):
            trace = sim.run(tape, servo.as_found)
            assert trace.complete, (name, tape.name, trace.reason)
            assert np.all(np.isfinite(trace.q))


def test_an_ilimit_above_the_cap_holds_the_integral_there_as_moteus_does():
    """Cap 1 N.m, ilimit 3 N.m, ki 1, no PD: +1 rad error for 2 s, then -1 rad for 1 s. Moteus still requests -1 N.m (its integral
    sat at 3, the error walks it down to 2); a sim clamping the integral at the cap would ask ~0."""

    cap, ilimit, ki, dt = 1.0, 3.0, 1.0, 1.0 / 4000.0
    control_q, control_qd, integral = 0.0, 0.0, 0.0
    for tick in range(int(3.0 / dt)):
        q = 1.0 if tick * dt < 2.0 else -1.0
        torque, control_q, integral = controller_tick(q, 0.0, control_q, control_qd, integral, 0.0, 0.0, ki, 0.0, cap, dt, ilimit)
    assert torque == pytest.approx(-1.0, abs=1e-6)


def test_a_mass_on_a_spring_holds_where_the_spring_and_kp_share_the_load():
    """A linear axis on a spring (rest at the origin): a constant pushing force F holds it at F / (k + kp), and the free response rings
    at sqrt((k + kp) / m) - the classic mass on a spring the closed form kp = m wn^2 - k is exact for."""

    mass, spring, kp, force = 2.0, 800.0, 200.0, 5.0
    truth = _frictionless_truth(inertia_kg_m2=mass, spring_nm_rad=spring, linear=True)
    envelope = Envelope(travel_rad=0.05, max_speed_rad_s=0.5, max_torque_nm=50.0, origin_rad=0.0)
    servo = Servo("spring", Gains(kp, 40.0), envelope, 50.0, axis="linear")
    trace = simulate(servo, truth, Tape("hold", "hold", duration_s=3.0), Controller(servo.gains, Feedforward(gravity_cos_nm=force, linear=True)))
    assert trace.complete
    assert trace.q[-1] == pytest.approx(force / (spring + kp), rel=0.01)
    # undamped (kd 0): the push from rest swings to twice the equilibrium and back at the spring + kp natural frequency
    undamped = Servo("spring", Gains(kp, 0.0), envelope, 50.0, axis="linear")
    free = simulate(undamped, truth, Tape("hold", "hold", duration_s=1.0), Controller(undamped.gains, Feedforward(gravity_cos_nm=force, linear=True)))
    crossings = np.nonzero(np.diff(np.sign(free.q - force / (spring + kp))))[0]
    period = 2.0 * float(np.median(np.diff(free.t[crossings])))
    assert period == pytest.approx(2 * math.pi / math.sqrt((spring + kp) / mass), rel=0.05)
