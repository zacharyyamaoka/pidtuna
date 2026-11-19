"""Two more single-axis plants for ``ServoSim``: a linear actuator moving a mass on a spring, and a one-motor crab claw.

The parameters are illustrative round numbers, not measurements of any product. Output frame, SI (the spring axis in m, N).

- ``mass_spring``: a linear motor moving a 2.5 kg carriage held by a 1000 N/m return spring (rest at the origin), no gravity along
  the axis. The classic case: the error dynamics are exactly m e'' + (b + kd) e' + (k + kp) e, so kp = m wn^2 - k is exact.
- ``crab_claw``: a small geared servo (30:1) opening and closing one jaw of a claw, the jaw's weight a small pendulum load.
"""

from __future__ import annotations

from ..types import Envelope, Gains, Servo
from .servo_sim import Truth


def mass_spring() -> tuple[Servo, Truth]:
    servo = Servo(
        name="mass_spring",
        gains=Gains(kp=500.0, kd=40.0),  # factory: soft, safe - the spring alone already holds the carriage at 20 rad/s
        envelope=Envelope(travel_rad=0.04, max_speed_rad_s=0.25, max_torque_nm=60.0, origin_rad=0.0),
        torque_limit_nm=60.0,
        part="linear motor on a spring-returned carriage",
        axis="linear",
    )
    truth = Truth(
        inertia_kg_m2=2.5,  # kg: carriage + moving coil
        viscous_nm_s_rad=8.0,  # N.s/m
        coulomb_nm=2.0,  # N
        static_nm=2.5,
        stribeck_speed_rad_s=0.01,
        spring_nm_rad=1000.0,  # N/m
        torque_bandwidth_hz=800.0,
        velocity_filter_hz=400.0,
        encoder_counts_per_output_rev=1e6,  # counts per metre (1 um)
        measurement_delay_s=0.0005,
        velocity_noise_rad_s=0.0005,  # m/s
        linear=True,
    )
    return servo, truth


def crab_claw() -> tuple[Servo, Truth]:
    servo = Servo(
        name="crab_claw",
        gains=Gains(kp=0.3, kd=0.012),  # factory: wn ~12 rad/s, zeta ~0.5 on the jaw
        envelope=Envelope(travel_rad=0.5, max_speed_rad_s=3.0, max_torque_nm=1.2, origin_rad=0.4),
        torque_limit_nm=1.2,
        part="small geared servo, 30:1, one claw jaw",
        gear_ratio=30.0,
    )
    truth = Truth(
        inertia_kg_m2=0.002,  # rotor reflected through 30:1 plus the jaw
        viscous_nm_s_rad=0.004,
        coulomb_nm=0.04,
        static_nm=0.06,
        stribeck_speed_rad_s=0.2,
        gravity_sin_nm=0.08,  # the jaw's weight about its hinge
        torque_bandwidth_hz=500.0,
        velocity_filter_hz=300.0,
        encoder_counts_per_output_rev=2**18,
        measurement_delay_s=0.0005,
        velocity_noise_rad_s=0.002,
    )
    return servo, truth
