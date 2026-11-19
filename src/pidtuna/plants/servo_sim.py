"""ServoSim: a fast simulated servo that plays a tape under a controller against a hidden joint, and hands back a trace.

The controller is the moteus position loop (``controller_tick``: the firmware's PD + bounded integral + feed-forward, in SI
after the 2 pi conversion); the joint is J qdd = tau - friction - gravity with stick-slip friction, behind a
first-order current loop, a delayed and quantized encoder and a filtered, noisy velocity estimate. The tuner never sees the
``Truth``; the tests and the fidelity script compare against it.

WHY pure-Python scalar ticks, no numpy per tick: a 20 s tape at 4 kHz is 80k ticks, and a tune plays hundreds of tapes. Scalar
locals in one loop are ~10x faster than per-tick array calls, and ``run_many`` spreads whole tapes over processes.
"""

from __future__ import annotations

import atexit
import math
import os
import zlib
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, replace

import numpy as np

from .. import tapes as tape_math
from ..types import TAU, Controller, Feedforward, PlantModel, Servo, Tape, Trace

PREROLL_S = 0.3  # WHY: gravity and friction reach equilibrium under the controller before t = 0, as the runner's move to the tape's origin does
OVERSPEED_FACTOR, OVERSPEED_MARGIN_RAD_S = 1.5, 0.5  # abort thresholds a hardware runner would use
TRAVEL_MARGIN_RAD = 0.15
GAIN_SLACK = 1e-9
# The encoder PLL (moteus fw motor_position.h, v1.0.0 and v1.1.2 alike): w_n = (pll_filter_hz / 2.48) 2 pi, zeta 1.
PLL_BANDWIDTH_PER_NATURAL = 2.48
PLL_ZETA = 1.0


@dataclass(frozen=True)
class Truth:
    """The hidden joint a ServoSim integrates (output frame, SI). The tuner never sees it; tests compare against it."""

    inertia_kg_m2: float
    viscous_nm_s_rad: float
    coulomb_nm: float  # kinetic (plateau) Coulomb friction
    static_nm: float | None = None  # breakaway; None = coulomb. Stribeck: f(v) = sign(v) (tau_c + (tau_s - tau_c) exp(-(v/v_s)^2)) + b v
    stribeck_speed_rad_s: float = 0.2
    gravity_sin_nm: float = 0.0  # gravity torque = gravity_sin sin(q_abs) + gravity_cos cos(q_abs), q_abs absolute
    gravity_cos_nm: float = 0.0
    torque_bandwidth_hz: float = 1000.0  # first-order lag from requested to applied torque (the current loop)
    velocity_filter_hz: float = 400.0  # first-order filter on the velocity the controller sees (moteus' estimate)
    encoder_counts_per_output_rev: float = 163840.0  # quantization of the measured position
    measurement_delay_s: float = 0.00025
    velocity_noise_rad_s: float = 0.0  # white noise added to the measured velocity, per controller tick
    loop_hz: float = 4000.0  # controller + physics tick (moteus runs 15-30 kHz; 4 kHz is the sim's compromise)
    # A compliant gearbox (two masses): None = rigid. The encoder is on the MOTOR side (moteus reads the rotor), friction acts
    # there, gravity on the link. WHY: a rigid plant never rang even at 30x kp; real joints buzz because a gearbox
    # resonance meets the loop's delay - the limit the bandwidth sweep exists to find.
    gear_stiffness_nm_rad: float | None = None
    gear_damping_nm_s_rad: float = 0.0
    link_inertia_fraction: float = 0.0  # share of inertia_kg_m2 on the link side of the spring
    backlash_rad: float = 0.0
    # a LINEAR axis (m, N): gravity is the constant force gravity_cos_nm, and encoder_counts_per_output_rev counts per metre
    linear: bool = False
    # Board and friction details a measured digital twin can carry; each is off by default, so a Truth without them integrates
    # exactly as before.
    # Friction at capture: while the joint has been slower than capture_speed for less than capture_dwell, its stick level is
    # capture_nm (and its sliding friction is capped there) instead of the static level - a decelerating geared joint keeps sliding
    # until the PD push falls to about half its static level, then holds pushes up to the static level. A run starts at rest, dwelled.
    capture_nm: float | None = None
    capture_speed_rad_s: float = 0.05
    capture_dwell_s: float = 0.0
    # The encoder PLL (fw motor_position.h): w_n = 2 pi f / 2.48, zeta 1; the PID reads its estimate and velocity integral,
    # not the raw counts. None = the first-order velocity filter above.
    encoder_pll_hz: float | None = None
    # Command transport delay: a command latches this long after the host sends it.
    command_delay_s: float = 0.0
    # A rotor-keyed torque ripple (cogging), one harmonic, in the board's rotor frame: the motor must add cos_nm cos(2 pi k rotor_rev)
    # + sin_nm sin(2 pi k rotor_rev) to slide past q, so the joint feels minus that. The board reads
    # rotor_rev = r q / 2 pi + ripple_rotor_offset_rev (r = SIGNED rotor turns per output turn; the offset differs per session - the
    # stops land on different parts of a detent).
    ripple_harmonic: int = 0
    ripple_rotor_per_output: float = 10.0
    ripple_cos_nm: float = 0.0
    ripple_sin_nm: float = 0.0
    ripple_rotor_offset_rev: float = 0.0
    # A spring between the joint (the link side of a gearbox) and its frame: torque -spring_nm_rad (q - rest), rest the servo's origin
    # unless spring_rest_rad says otherwise (N.m/rad; a linear axis N/m). 0 = none. WHY: a mass on a spring is the classic case where
    # the closed form kp = J wn^2 - k is exact, so the oracle's closed-form ideal can be checked against a real spring
    spring_nm_rad: float = 0.0
    spring_rest_rad: float | None = None



def cogging_command_nm(feedforward: Feedforward, truth: Truth, reply_q: float, q_target: float) -> float:
    """The cogging torque a host runner adds to one command: a cos(2 pi n key) + b sin(2 pi n key), key = the previous reply's
    rotor_rev - what the board reads, r q / 2 pi + the session's rotor offset (the truth's r and offset: the board reports the rotor,
    the runner never assumes it) - plus r_ff (q_target - q) / 2 pi when keyed to the target.

    WHY the board's reading, signed and offset: keyed at +10 on a board turning -10, or with the session's rotor offset baked into
    the coefficients, the sim's cogging command and the hardware's come out with opposite signs.
    """

    key = truth.ripple_rotor_per_output * reply_q / (2 * math.pi) + truth.ripple_rotor_offset_rev
    if feedforward.ripple_keyed_to == "reference":
        key += feedforward.ripple_rotor_per_output * (q_target - reply_q) / (2 * math.pi)
    angle = 2 * math.pi * feedforward.ripple_harmonic * key
    return feedforward.ripple_cos_nm * math.cos(angle) + feedforward.ripple_sin_nm * math.sin(angle)


def hold_command_nm(feedforward: Feedforward, reply_q: float, q_target: float, qd_target: float) -> float:
    """The hold friction feed-forward one command carries: hold_coulomb_nm tanh((q_target - q_reply) / hold_band_rad) while the reference
    holds still (qd_target 0), else nothing - the Coulomb term keyed to the reference velocity covers motion."""

    if not feedforward.hold_coulomb_nm or abs(qd_target) > 1e-9:
        return 0.0
    return feedforward.hold_coulomb_nm * math.tanh((q_target - reply_q) / feedforward.hold_band_rad)


def controller_tick(
    q_meas: float,
    qd_meas: float,
    control_q: float,
    control_qd: float,
    integral_nm: float,
    kp: float,
    kd: float,
    ki: float,
    ff_nm: float,
    cap_nm: float,
    dt_s: float,
    ilimit_nm: float | None = None,
) -> tuple[float, float, float]:
    """One moteus outer-loop tick in SI: (requested torque, next control position, next integral).

    ``control_q`` / ``control_qd`` are the latched command (position, velocity); the control position integrates the
    commanded velocity every tick (fw/bldc_servo_position.h), error = measured - control, torque = -(PD + I) + feed-forward,
    clamped to the cap. The integral (fw pid.h: integral += ki error dt) is held to +-``ilimit_nm`` (None: the cap). With
    ki == 0 the integral stays 0.
    """

    control_q += control_qd * dt_s
    error = q_meas - control_q
    error_rate = qd_meas - control_qd
    if ki:
        # moteus holds the integral to +-ilimit even above the torque cap (the output is capped after); None = the cap
        limit = cap_nm if ilimit_nm is None else ilimit_nm
        integral_nm += error * ki * dt_s
        integral_nm = -limit if integral_nm < -limit else limit if integral_nm > limit else integral_nm
    torque = -(kp * error + kd * error_rate) - integral_nm + ff_nm
    torque = -cap_nm if torque < -cap_nm else cap_nm if torque > cap_nm else torque
    return torque, control_q, integral_nm


def pll_gains(pll_hz: float) -> tuple[float, float]:
    """(kp, ki) of the board's encoder PLL at ``pll_hz`` (motor_position.sources.0.pll_filter_hz): zeta 1, w_n = 2 pi f / 2.48."""

    natural = TAU * pll_hz / PLL_BANDWIDTH_PER_NATURAL
    return 2.0 * PLL_ZETA * natural, natural * natural


def pll_step(q_meas: float, estimate: float, velocity: float, kp: float, ki: float, dt_s: float) -> tuple[float, float]:
    """One PLL update (fw motor_position.h): (estimate, velocity). The velocity is the integral; it lags a steady motion by
    2 zeta / w_n (3.95 ms at 200 Hz)."""

    error = q_meas - estimate
    velocity += dt_s * ki * error
    estimate += dt_s * (velocity + kp * error)
    return estimate, velocity


def _refusal(servo: Servo, tape: Tape, controller: Controller) -> str | None:
    why = tape_math.fits(tape, servo)
    if why:
        return why
    (kp_low, kp_high), (kd_low, kd_high) = servo.gain_bounds()
    gains = controller.gains
    for name, value, low, high in (("kp", gains.kp, kp_low, kp_high), ("kd", gains.kd, kd_low, kd_high)):
        slack = GAIN_SLACK * max(abs(low), abs(high))
        if not (low - slack <= value <= high + slack):
            return f"{name} {value:.6g} outside [{low:.6g}, {high:.6g}] (the servo's gain bounds)"
    return None


def simulate(servo: Servo, truth: Truth, tape: Tape, controller: Controller, seed: int = 0) -> Trace:
    reason_refused = _refusal(servo, tape, controller)
    if reason_refused:
        raise ValueError(f"refused: {reason_refused}")

    envelope = servo.envelope
    cap = min(envelope.max_torque_nm, servo.torque_limit_nm)
    q0 = envelope.origin_rad or 0.0
    loop_hz, command_hz = truth.loop_hz, servo.command_rate_hz
    dt = 1.0 / loop_hz
    ticks_per_command = loop_hz / command_hz
    preroll_commands = int(round(PREROLL_S * command_hz))
    duration = tape_math.duration_s(tape)
    rows = int(duration * command_hz + 1e-9) + 1
    total_ticks = int(math.ceil((preroll_commands + rows) * ticks_per_command)) + 2

    # reference, per command: absolute position, velocity and the feed-forward torque computed from the REFERENCE
    t_command = np.arange(rows) / command_hz
    q_rel, qd_ref, qdd_ref = tape_math.render(tape, t_command)
    q_ref = q_rel + q0
    # WHY the cogging term apart: a host runner keys it to the rotor angle of the PREVIOUS reply (a command goes out before its reply
    # arrives; the first command carries none), not to the reference - so it is added per command below, from the measurement, by the
    # runner's rule (``cogging_command_nm``: target keying too, and the board's rotor offset)
    model_ff = controller.feedforward
    cogging = bool(model_ff.ripple_harmonic and (model_ff.ripple_cos_nm or model_ff.ripple_sin_nm))
    firmware_cogging = cogging and model_ff.ripple_keyed_to == "firmware"  # every control tick at the filtered angle, no reply lag
    per_command_cogging = cogging and not firmware_cogging
    holding_ff = bool(model_ff.hold_coulomb_nm)
    ff = np.asarray(model_ff.torque(q_ref, qd_ref, qdd_ref), float)
    ff_list, q_ref_list, qd_ref_list = ff.tolist(), q_ref.tolist(), qd_ref.tolist()
    ff_hold = float(model_ff.torque(q0, 0.0, 0.0))
    reply_q: float | None = None  # the rotor angle the last reply carried (the encoder's filtered value, as the board reports it)

    gains = controller.gains
    kp, kd, ki, ilimit = gains.kp, gains.kd, gains.ki, gains.ilimit
    inertia = truth.inertia_kg_m2
    viscous = truth.viscous_nm_s_rad
    coulomb = truth.coulomb_nm
    static = coulomb if truth.static_nm is None else truth.static_nm
    stribeck_excess = static - coulomb
    inv_stribeck_speed_sq = 1.0 / truth.stribeck_speed_rad_s**2
    capture = truth.capture_nm
    capture_speed, capture_dwell = truth.capture_speed_rad_s, truth.capture_dwell_s
    slow_s = capture_dwell  # WHY: a run starts at rest, which counts as dwelled (the twin's rule)
    ripple_k = truth.ripple_harmonic * truth.ripple_rotor_per_output
    ripple_phase = 2 * math.pi * truth.ripple_harmonic * truth.ripple_rotor_offset_rev
    ripple_cos, ripple_sin = truth.ripple_cos_nm, truth.ripple_sin_nm
    pll = truth.encoder_pll_hz is not None
    if pll:
        pll_kp, pll_ki = pll_gains(truth.encoder_pll_hz)
    command_delay_ticks = int(round(truth.command_delay_s * loop_hz))
    g_sin, g_cos = truth.gravity_sin_nm, truth.gravity_cos_nm
    spring_k = truth.spring_nm_rad
    spring_rest = q0 if truth.spring_rest_rad is None else truth.spring_rest_rad
    # a linear axis's gravity is constant: sin -> 0, cos -> 1 whatever q is (same basis as types.gravity_basis)
    sin, cos = ((lambda _q: 0.0), (lambda _q: 1.0)) if truth.linear else (math.sin, math.cos)
    lag_alpha = 1.0 - math.exp(-TAU * truth.torque_bandwidth_hz * dt)
    filter_alpha = 1.0 - math.exp(-TAU * truth.velocity_filter_hz * dt)
    delay_ticks = int(round(truth.measurement_delay_s * loop_hz))
    counts = truth.encoder_counts_per_output_rev
    quantum = ((1.0 if truth.linear else TAU) / counts) if counts > 0 else 0.0
    noise_scale = truth.velocity_noise_rad_s
    noise = (
        np.random.default_rng([seed & 0xFFFFFFFF, zlib.crc32(tape.name.encode())]).standard_normal(total_ticks) * noise_scale
    ).tolist() if noise_scale else None
    travel_limit = envelope.travel_rad + TRAVEL_MARGIN_RAD
    speed_limit = OVERSPEED_FACTOR * envelope.max_speed_rad_s + OVERSPEED_MARGIN_RAD_S

    q, qd, tau_applied, qd_filtered = q0, 0.0, 0.0, 0.0
    q_seen_previous = q0
    two_mass = truth.gear_stiffness_nm_rad is not None and truth.link_inertia_fraction > 0.0
    stiffness, gear_damping, half_lash = (truth.gear_stiffness_nm_rad or 0.0), truth.gear_damping_nm_s_rad, truth.backlash_rad / 2.0
    link_inertia = inertia * truth.link_inertia_fraction if two_mass else 0.0
    if two_mass:
        inertia = inertia - link_inertia  # the motor side keeps the rest
        # start in equilibrium: the spring already carries the link's gravity
        sag = (g_sin * sin(q0) + g_cos * cos(q0) + spring_k * (q0 - spring_rest)) / stiffness
        q_link, qd_link = q0 - sag - math.copysign(half_lash, sag) if sag else q0, 0.0
    else:
        q_link, qd_link = q0, 0.0
    q_history = [q0] * (total_ticks + 1)
    control_q, control_qd, integral = q0, 0.0, 0.0
    latched_ff = ff_hold
    pending: list[tuple[int, float, float, float]] = []  # commands sent but not yet latched (command_delay_s)
    pll_q, pll_qd = q0, 0.0
    log_t, log_q, log_qd, log_tau, log_qt, log_qdt, log_ff = [], [], [], [], [], [], []
    reason = "complete"
    exp = math.exp
    command_index = -preroll_commands  # negative = pre-roll (not logged)
    next_command_tick = 0.0
    row = -1

    for tick in range(total_ticks):
        if tick >= next_command_tick - 1e-9:
            if command_index >= rows:
                break
            if command_index >= 0:
                cmd_q, cmd_qd, cmd_ff = q_ref_list[command_index], qd_ref_list[command_index], ff_list[command_index]
            else:
                cmd_q, cmd_qd, cmd_ff = q0, 0.0, ff_hold
            if per_command_cogging and reply_q is not None:
                cmd_ff += cogging_command_nm(controller.feedforward, truth, reply_q, cmd_q)
            if holding_ff and reply_q is not None:
                cmd_ff += hold_command_nm(controller.feedforward, reply_q, cmd_q, cmd_qd)
            pending.append((tick + command_delay_ticks, cmd_q, cmd_qd, cmd_ff))
            sent = True
            logged = command_index >= 0
            if q != q or abs(qd) > speed_limit or (logged and abs(q - q0) > travel_limit):
                reason = "diverged" if q != q else "overspeed" if abs(qd) > speed_limit else "travel"
                break
            row = command_index
            command_index += 1
            next_command_tick = (command_index + preroll_commands) * ticks_per_command
        else:
            logged = sent = False
        while pending and pending[0][0] <= tick:
            _, control_q, control_qd, latched_ff = pending.pop(0)  # a new command latches the control position

        # sensors: delayed, quantized position; filtered, noisy velocity
        q_seen = q_history[tick - delay_ticks] if tick >= delay_ticks else q0
        if quantum:
            q_seen = math.floor(q_seen / quantum + 0.5) * quantum
        # WHY the derivative of the QUANTIZED position: moteus estimates velocity from its encoder counts, so kd
        # multiplies quantization noise - the "kd buzz" that bounds a real joint's damping; a filtered true velocity hid it
        qd_filtered += filter_alpha * ((q_seen - q_seen_previous) / dt - qd_filtered) if tick else 0.0
        q_seen_previous = q_seen
        if pll:
            # fw motor_position.h: a second-order tracker on the counts; the PID reads its estimate and velocity integral
            pll_q, pll_qd = pll_step(q_seen, pll_q, pll_qd, pll_kp, pll_ki, dt)
            q_seen, qd_seen = pll_q, pll_qd
        else:
            qd_seen = qd_filtered
        if sent:
            # this command's reply: what the NEXT command's cogging term is keyed to. WHY after the PLL: a runner reads
            # ENCODER_0_POSITION, the encoder's FILTERED value (fw moteus_controller.cc), and the board's q is filtered alike
            reply_q = q_seen
        if noise is not None:
            qd_seen += noise[tick]

        tick_ff = latched_ff + (cogging_command_nm(model_ff, truth, q_seen, q_seen) if firmware_cogging else 0.0)
        tau_request, control_q, integral = controller_tick(q_seen, qd_seen, control_q, control_qd, integral, kp, kd, ki, tick_ff, cap, dt, ilimit)
        if logged:
            log_t.append(row / command_hz)
            log_q.append(q_seen)
            log_qd.append(qd_seen)
            log_tau.append(tau_request)
            log_qt.append(cmd_q)
            log_qdt.append(cmd_qd)
            log_ff.append(cmd_ff + (tick_ff - latched_ff))

        # the joint: stick-slip (Karnopp) friction, Stribeck breakaway, semi-implicit Euler
        tau_applied += lag_alpha * (tau_request - tau_applied)
        if two_mass:
            deflection = q - q_link
            if half_lash:
                deflection = deflection - half_lash if deflection > half_lash else deflection + half_lash if deflection < -half_lash else 0.0
            spring = stiffness * deflection + (gear_damping * (qd - qd_link) if deflection else 0.0)
            qd_link += dt * (spring - (g_sin * sin(q_link) + g_cos * cos(q_link)) - spring_k * (q_link - spring_rest)) / link_inertia
            q_link += qd_link * dt
            drive = tau_applied - spring
        else:
            drive = tau_applied - (g_sin * sin(q) + g_cos * cos(q)) - spring_k * (q - spring_rest)
        if ripple_k:
            drive -= ripple_cos * math.cos(ripple_k * q + ripple_phase) + ripple_sin * math.sin(ripple_k * q + ripple_phase)
        stick = static
        if capture is not None:
            slow = abs(qd) < capture_speed
            slow_s = slow_s + dt if slow else 0.0
            capturing = slow and slow_s < capture_dwell  # only below the capture speed: faster, friction is the station's own curve
            stick = capture if capturing else static
        else:
            capturing = False
        if qd == 0.0:
            if -stick <= drive <= stick:
                qd_next = 0.0
            else:
                qd_next = dt * (drive - math.copysign(stick, drive)) / inertia
        else:
            speed = abs(qd)
            if capturing:
                # the twin's give-back under the capture level: the Stribeck fall, capped so it never becomes a push
                friction = capture - min(stribeck_excess * (1.0 - exp(-speed * speed * inv_stribeck_speed_sq)), capture)
            else:
                friction = coulomb + stribeck_excess * exp(-speed * speed * inv_stribeck_speed_sq) if stribeck_excess else coulomb
            qd_next = qd + dt * (drive - math.copysign(friction, qd) - viscous * qd) / inertia
            if qd_next * qd <= 0.0:
                # crossed zero: it sticks if the drive cannot break away again; else the reversal goes on without Coulomb
                # for this one tick (a frictionless joint then loses no energy at the turning point)
                qd_next = 0.0 if -stick <= drive <= stick else qd + dt * (drive - viscous * qd) / inertia
        qd = qd_next
        q += qd * dt
        q_history[tick + 1] = q

    arrays = [np.asarray(values, float) for values in (log_t, log_q, log_qd, log_tau, log_qt, log_qdt, log_ff)]
    return Trace(
        tape=tape,
        controller=controller,
        t=arrays[0],
        q=arrays[1],
        qd=arrays[2],
        tau_nm=arrays[3],
        q_target=arrays[4],
        qd_target=arrays[5],
        tau_ff_nm=arrays[6],
        torque_cap_nm=cap,
        prelude_s=0.0,
        reason=reason,
        source="",
    )


def _run_job(job: tuple["ServoSim", Tape, Controller]) -> Trace:
    sim, tape, controller = job
    return sim.run(tape, controller)


_POOLS: dict[int, ProcessPoolExecutor] = {}
WORKERS_ENV = "PIDTUNA_WORKERS"


def pool_workers(jobs: int) -> int:
    """How many processes a batch of ``jobs`` tapes spreads over: the CPUs this process may run on, less two, at most 10 - and at most
    ``$PIDTUNA_WORKERS`` when it is set.

    WHY the affinity, not ``os.cpu_count()``: a process confined to six CPUs (``taskset``) on a 24-thread machine started ten workers
    that could only fight over six. WHY the variable: a machine shared with a real-time job caps the pool without editing anything.
    """

    try:
        cpus = len(os.sched_getaffinity(0))
    except AttributeError:  # not on every platform
        cpus = os.cpu_count() or 1
    workers = min(jobs, max(1, cpus - 2), 10)
    cap = os.environ.get(WORKERS_ENV, "").strip()
    return max(1, min(workers, int(cap))) if cap else workers


def _pool(workers: int) -> ProcessPoolExecutor:
    # WHY one pool per worker count, kept: a tune calls run_many hundreds of times, and starting processes (numpy import) costs ~0.3 s each
    pool = _POOLS.get(workers)
    if pool is None:
        pool = _POOLS[workers] = ProcessPoolExecutor(max_workers=workers)
    return pool


@atexit.register
def _close_pools() -> None:
    for pool in _POOLS.values():
        pool.shutdown(wait=False, cancel_futures=True)
    _POOLS.clear()


class ServoSim:
    """A simulated servo (a ``Plant``): the tape plays under the controller against a hidden ``Truth``."""

    # WHY 0: each row logs the torque requested on the tick the new command latched (see identify.interval_mean_torque)
    torque_sample_phase = 0.0

    def __init__(self, servo: Servo, truth: Truth, *, seed: int = 0, workers: int | None = None):
        self.servo = servo
        self.truth = truth
        self.seed = seed
        self.workers = workers

    def with_seed(self, seed: int) -> ServoSim:
        return ServoSim(self.servo, self.truth, seed=seed, workers=self.workers)

    def run(self, tape: Tape, controller: Controller) -> Trace:
        trace = simulate(self.servo, self.truth, tape, controller, self.seed)
        return replace(trace, source=f"sim:{self.servo.name}")

    def run_many(self, jobs: list[tuple[Tape, Controller]]) -> list[Trace]:
        jobs = list(jobs)
        workers = self.workers or pool_workers(len(jobs))
        if len(jobs) <= 2 or workers <= 1:
            return [self.run(tape, controller) for tape, controller in jobs]
        payload = [(self, tape, controller) for tape, controller in jobs]
        try:
            return list(_pool(workers).map(_run_job, payload))
        except BrokenProcessPool:
            _POOLS.pop(workers, None)
            return list(_pool(workers).map(_run_job, payload))


def from_model(servo: Servo, model: PlantModel, *, template: Truth | None = None, seed: int = 0) -> ServoSim:
    """A twin of a joint from an identified model: its inertia, friction and gravity, the sensor/loop details of ``template``
    (what the hardware's configuration says - current loop, encoder, filters - not what was measured).

    The model's tanh Coulomb becomes a hard Coulomb with no Stribeck excess: the twin knows only what the fit could see.
    """

    template = template or Truth(inertia_kg_m2=model.inertia_kg_m2, viscous_nm_s_rad=0.0, coulomb_nm=0.0)
    truth = replace(
        template,
        inertia_kg_m2=model.inertia_kg_m2,
        viscous_nm_s_rad=model.viscous_nm_s_rad,
        coulomb_nm=model.coulomb_nm,
        static_nm=None,
        gravity_sin_nm=model.gravity_sin_nm,
        gravity_cos_nm=model.gravity_cos_nm,
        linear=model.linear,
    )
    return ServoSim(servo, truth, seed=seed)
