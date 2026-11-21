"""No relative gain guard by default: a gain is bounded by the cited analytic bounds and the live gates, never by a multiple of the
gains the joint runs now.

WHY: a default 0.25-2x guard on every gain tried, relative to the as-found gains, cited nothing. On a friction-dominated pendulum whose
as-found kd gives zeta 0.24 it held damping far under the objective's band floor (0.65 needs 2.8-4.3x the as-found kd), so ``tune``
kept the as-found gains and delivered nothing. A range a caller passes must name its source; the default passes none.
"""

from __future__ import annotations

import math

from pidtuna import Envelope, Gains, Objective, Servo, tune
from pidtuna import gains as gainlib
from pidtuna.analytic import LoopModel
from pidtuna.oracle import true_model
from pidtuna.plants.servo_sim import ServoSim, Truth

# a geared pendulum hanging at q = 0, friction-dominated: Coulomb 1.12 N.m against a 12.42 N.m datasheet peak torque, and as-found
# gains of 400 N.m/rev and 8 N.m.s/rev - zeta 0.24 on this truth (illustrative numbers in a real joint's regime)
CAP_NM = 12.42
PENDULUM = Truth(inertia_kg_m2=0.120, viscous_nm_s_rad=0.087, coulomb_nm=1.12, static_nm=1.12, stribeck_speed_rad_s=0.25, gravity_sin_nm=4.42,
                 torque_bandwidth_hz=200.0, velocity_noise_rad_s=0.003)  # fmt: skip


def pendulum_servo() -> Servo:
    """The pendulum as a user describes it: its board's gains, its datasheet torque, its travel - and the default Envelope's guard."""

    return Servo(name="pendulum", gains=Gains.from_moteus(400.0, 8.0), torque_limit_nm=CAP_NM,
                 envelope=Envelope(travel_rad=0.3, max_speed_rad_s=2.0, max_torque_nm=CAP_NM, origin_rad=0.0),
                 loop=LoopModel(delay_s=PENDULUM.measurement_delay_s, torque_bandwidth_hz=PENDULUM.torque_bandwidth_hz,
                                velocity_filter_hz=PENDULUM.velocity_filter_hz, loop_hz=PENDULUM.loop_hz,
                                position_quantum_rad=2 * math.pi / PENDULUM.encoder_counts_per_output_rev))  # fmt: skip


def test_the_default_envelope_carries_no_relative_gain_cap():
    envelope = Envelope(travel_rad=0.3, max_speed_rad_s=2.0)  # travel and speed stated (a bare Envelope() is refused)
    assert envelope.gain_scale_range is None and envelope.kd_scale_range is None
    (kp_low, kp_high), (kd_low, kd_high) = pendulum_servo().gain_bounds()
    assert (kp_low, kd_low) == (0.0, 0.0) and math.isinf(kp_high) and math.isinf(kd_high)
    # a caller's range (one that names its source) still bounds the gains, kd on its own when it says so
    cited = Servo(name="cited", gains=Gains(10.0, 1.0), torque_limit_nm=1.0, envelope=Envelope(travel_rad=0.3, max_speed_rad_s=2.0, gain_scale_range=(0.5, 3.0), kd_scale_range=(0.5, 6.0)))
    assert cited.gain_bounds() == ((5.0, 30.0), (0.5, 6.0))


def test_a_friction_dominated_pendulum_gets_its_damping_band():
    servo = pendulum_servo()
    plant = ServoSim(servo, PENDULUM)
    truth = true_model(plant)
    objective = Objective()
    band_low, band_high = objective.damping_band
    assert gainlib.bandwidth_of(servo.gains, truth)[1] < 0.3  # as found: far under the band
    tuning = tune(servo, plant, oracle=False)
    delivered = tuning.gains[servo.name]
    wn, zeta = gainlib.bandwidth_of(delivered, truth)
    kd_ratio = delivered.kd / servo.gains.kd
    print(f"delivered kp {delivered.kp:.4g} kd {delivered.kd:.4g} (kd x{kd_ratio:.2f} the as-found), wn {wn:.3g} rad/s, zeta {zeta:.3f} on the truth")
    assert (delivered.kp, delivered.kd) != (servo.gains.kp, servo.gains.kd), f"kept the as-found gains: {tuning.notes}"
    assert band_low <= zeta <= band_high, f"delivered zeta {zeta:.3f} outside the band {band_low}-{band_high}: {tuning.notes}"
    assert kd_ratio > 2.0  # past where the old default guard stopped kd
