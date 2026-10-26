"""A belt conveyor as a linear axis: the motor + 10:1 gearbox + drive drum moves a belt that carries parcels.

What the description knows (the nominal model): belt, drum and reflected rotor mass, a datasheet friction. What it does not:
the parcels on the belt (load), the belt's stretch (a spring between drum and load), the real slider-bed friction. Units are the
belt's: m, m/s, N; the encoder counts per metre of belt (2^14 counts per motor rev x 10 / (2 pi x 0.05 m drum)).
"""

from __future__ import annotations

import math

from ..types import Envelope, Gains, PlantModel, Servo
from .servo_sim import Truth

DRUM_RADIUS_M = 0.05
GEAR = 10.0
ROTOR_KG_M2 = 1.83e-5
BELT_KG, DRUM_REFLECTED_KG = 8.0, 1.5
ROTOR_REFLECTED_KG = ROTOR_KG_M2 * (GEAR / DRUM_RADIUS_M) ** 2  # 0.73 kg
NOMINAL_KG = BELT_KG + DRUM_REFLECTED_KG + ROTOR_REFLECTED_KG
COUNTS_PER_M = 2**14 * GEAR / (2 * math.pi * DRUM_RADIUS_M)
FORCE_LIMIT_N = 1.3 * GEAR / DRUM_RADIUS_M  # a 1.3 N.m motor through 10:1 on a 50 mm drum


def conveyor(load_kg: float = 15.0, *, gain_scale_range: tuple[float, float] = (0.05, 20.0)) -> tuple[Servo, Truth, PlantModel]:
    """(servo, hidden truth, the description's nominal model) for a conveyor carrying ``load_kg`` of parcels."""

    total = NOMINAL_KG + load_kg
    nominal = PlantModel(inertia_kg_m2=NOMINAL_KG, viscous_nm_s_rad=20.0, coulomb_nm=25.0, source="description + datasheet", linear=True)
    wn, zeta = 6.0, 0.5  # factory: a soft, safe default on the nominal mass
    servo = Servo(
        name="conveyor",
        gains=Gains(kp=round(nominal.inertia_kg_m2 * wn**2, 1), kd=round(2 * zeta * wn * nominal.inertia_kg_m2, 1)),
        envelope=Envelope(travel_rad=0.5, max_speed_rad_s=0.5, max_torque_nm=240.0, origin_rad=0.0, gain_scale_range=gain_scale_range),
        torque_limit_nm=FORCE_LIMIT_N,
        part="belt conveyor, 10:1 + 50 mm drum",
        gear_ratio=GEAR,
        priors=nominal,
        axis="linear",
    )
    truth = Truth(
        inertia_kg_m2=total,
        viscous_nm_s_rad=25.0,
        coulomb_nm=35.0,
        static_nm=45.0,
        stribeck_speed_rad_s=0.05,
        torque_bandwidth_hz=300.0,
        velocity_filter_hz=200.0,
        encoder_counts_per_output_rev=COUNTS_PER_M,
        measurement_delay_s=0.0005,
        velocity_noise_rad_s=0.002,
        gear_stiffness_nm_rad=2.5e4,  # belt stretch between drum and load, N/m
        gear_damping_nm_s_rad=60.0,
        link_inertia_fraction=(BELT_KG + load_kg) / total,
        linear=True,
    )
    return servo, truth, nominal
