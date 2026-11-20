"""Identification on slow rows: a 50 Hz runner's log must still give velocities (the derivative window widens to its fit's samples)."""

import numpy as np
import pytest

from pidtuna.identify import smooth_derivatives


@pytest.mark.parametrize("rate_hz", [50.0, 100.0, 1000.0])
def test_smooth_derivatives_recover_a_sine_at_slow_rates(rate_hz):
    t = np.arange(0.0, 2.0, 1.0 / rate_hz)
    q = 0.5 * np.sin(2 * np.pi * 1.0 * t)
    qd, _ = smooth_derivatives(t, q)
    middle = slice(len(t) // 4, 3 * len(t) // 4)
    assert np.max(np.abs(qd[middle] - np.pi * np.cos(2 * np.pi * t[middle]))) < 0.05 * np.pi


@pytest.mark.parametrize("rows", [8, 10, 12, 13, 14, 40])
def test_a_run_cut_short_after_a_few_rows_is_refused_not_a_crash(rows):
    """A finger whose factory gains let it sag past its travel tripped the runner's guard after 8 rows of an identification tape; the
    moving-row mask, a 'same' convolution with a 13-row kernel, came back 13 long against 8 rows and identification raised a numpy
    broadcast error, killing the tune. A short run gives few rows: the fit falls back to the priors like any other refusal."""

    from pidtuna.identify import identify
    from pidtuna.types import Controller, Gains, PlantModel, Tape, Trace

    t = np.arange(rows) / 100.0
    q = 0.3 * t**2  # accelerating away (sagging), every row moving
    trace = Trace(tape=Tape("ident-fast", "waypoints", legs=((0.1, 0.2, 0.3),)), controller=Controller(Gains(0.02, 0.002)), t=t, q=q, qd=0.6 * t,
                  tau_nm=np.full(rows, 0.01), q_target=np.zeros(rows), qd_target=np.zeros(rows), tau_ff_nm=np.zeros(rows), torque_cap_nm=1.0,
                  reason="travel")  # fmt: skip
    priors = PlantModel(inertia_kg_m2=0.001, viscous_nm_s_rad=0.01, coulomb_nm=0.02, source="datasheet")
    model = identify([trace], priors=priors)
    assert model.source.startswith("prior")


def test_a_spring_on_a_linear_axis_is_fitted_not_read_as_less_inertia():
    """Contract amendment 1: the linear actuator on a 1000 N/m spring identified J 1.30 kg against 2.5 - the regressor had no position
    term, so on the chirp (qdd = -w^2 q) the spring read as negative inertia. With the term, J and k both come back."""

    from pidtuna import tapes
    from pidtuna.identify import identify
    from pidtuna.plants.basic_truths import mass_spring
    from pidtuna.plants.servo_sim import ServoSim
    from pidtuna.types import Controller, Gains

    servo, truth = mass_spring()
    plant = ServoSim(servo, truth)
    traces = [plant.run(tape, Controller(Gains(1000.0, 60.0))) for tape in tapes.identification(servo)]
    try:
        plain = identify(traces, sample_phase=0.0, linear=True).inertia_kg_m2
    except ValueError:
        plain = 0.0  # refused: J <= 0 - the spring read as more than all the inertia
    sprung = identify(traces, sample_phase=0.0, linear=True, spring=True)
    assert plain < 0.8 * truth.inertia_kg_m2  # the finding: without the term J reads low (or not at all)
    assert sprung.inertia_kg_m2 == pytest.approx(truth.inertia_kg_m2, rel=0.15)
    assert sprung.stiffness_nm_rad == pytest.approx(truth.spring_nm_rad, rel=0.15)


def _two_mass_trace(motor_kg, link_kg, stiffness, rate_hz=100.0, seconds=12.0, seed=0):
    """Motor-side position of a two-mass system driven by broadband torque, computed in the frequency domain (no controller)."""

    from pidtuna.types import Controller, Gains, Tape, Trace

    rng = np.random.default_rng(seed)
    count = int(seconds * rate_hz)
    t = np.arange(count) / rate_hz
    torque = rng.standard_normal(count)
    f = np.fft.rfftfreq(count, 1.0 / rate_hz)
    s = 2j * np.pi * f
    s[0] = 1e-9
    damping = 0.02 * 2 * np.sqrt(stiffness * link_kg)
    spring = stiffness + damping * s
    plant = 1.0 / (motor_kg * s * s + spring * link_kg * s * s / (link_kg * s * s + spring)) if link_kg else 1.0 / ((motor_kg) * s * s)
    plant[0] = 0.0  # no DC drift
    q = np.fft.irfft(np.fft.rfft(torque) * plant, count)
    zeros = np.zeros(count)
    return Trace(tape=Tape("mode-chirp", "chirp", speed_rad_s=0.1, f0_hz=5.0, f1_hz=30.0, duration_s=seconds), controller=Controller(Gains(1.0, 0.1)), t=t,
                 q=q, qd=zeros, tau_nm=torque, q_target=zeros, qd_target=zeros, tau_ff_nm=zeros, torque_cap_nm=1e9)  # fmt: skip


def test_a_structural_mode_is_read_off_the_motor_sides_response_or_reported_inconclusive():
    """Round 3, the conveyor: the tuner never saw the belt mode - the sim's friction hides it from the hold tests. A chirp through the
    expected band and the peak of w^2 |X / T| (the motor side's inverse apparent inertia) find it; a rigid joint has none, and says so."""

    from pidtuna.identify import structural_mode

    motor, link, stiffness = 2.3, 23.0, 2.5e4
    true_hz = np.sqrt(stiffness * (1 / motor + 1 / link)) / (2 * np.pi)  # 17.4 Hz
    hz = structural_mode([_two_mass_trace(motor, link, stiffness)], 8.0, 30.0)
    assert hz is not None and hz == pytest.approx(true_hz, rel=0.08)
    assert structural_mode([_two_mass_trace(25.3, 0.0, stiffness)], 8.0, 30.0) is None


def test_a_pooled_inertia_outside_every_tape_alone_becomes_an_interval():
    """hand_9's fingertips: the joint-wide fit read J 28 % and 17 % light while every identification tape fitted alone read it 12-52 %
    heavier than the pooled fit; hand_6's f2_j1 read 2 % right while its tapes alone read it 26 % heavy. Which side is right cannot be told
    from the data, so such a fit becomes an interval from the pool to the tapes' median; a pool inside their range stays a point."""

    from pidtuna.identify import inertia_interval

    assert inertia_interval(0.724, [1.10, 1.04, 0.905]) == pytest.approx((0.724, 1.04))  # lighter than every tape alone
    assert inertia_interval(0.826, [1.008, 0.95]) == pytest.approx((0.826, 0.979))  # two tapes: their median is their mean
    assert inertia_interval(1.2, [0.9, 1.0]) == pytest.approx((0.95, 1.2))  # heavier than every tape alone
    assert inertia_interval(1.152, [0.99, 1.01, 1.63]) == (1.152, 1.152)  # inside their range: a point
    assert inertia_interval(0.9, [1.0]) == (0.9, 0.9)  # one tape is no evidence against the pool


def test_a_pooled_inertia_a_hair_outside_its_tapes_stays_a_point():
    """five_bar seed 0 J2 and hand_3 seed 1 f0_j0 (round 7's near misses): their pools sat 2.5 % and 2.1 % outside the tapes' own fits - fit
    noise, not the 12-52 % pooling bias the interval is for - and the interval they got refused every candidate at the band's top
    damping and held the gain margin a step lighter: regret 0.139 -> 0.161 and 0.051 -> 0.154. Within INTERVAL_MIN_GAP of the nearest
    tape the pool stays a point."""

    from pidtuna.identify import inertia_interval

    assert inertia_interval(0.1228, [0.1052, 0.1198, 0.1136]) == (0.1228, 0.1228)
    assert inertia_interval(0.0003002, [0.0002906, 0.000294]) == (0.0003002, 0.0003002)
    assert inertia_interval(0.724, [1.10, 1.04, 0.905]) == pytest.approx((0.724, 1.04))  # a real gap still opens the interval
