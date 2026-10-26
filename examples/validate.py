"""Check every equation the tuner relies on against a simulated joint whose ground truth is known exactly.

    python examples/validate.py --out /tmp/pidtuna-validation.json      # needs pidtuna[arm]

Does the analytic equation meet the ground truth of a robot? In simulation, the truth is known exactly.

1. closed form   kp = J wn^2, kd = 2 zeta wn J - b promises a closed loop with natural frequency wn and damping zeta. Measured: the
                 real closed-loop roots, fitted to the free response after a sharp step (e[k+1] = a1 e[k] + a2 e[k-1] -> z -> s), on
                 (a) an ideal joint (no delay, no quantization, rigid) - the equation itself; (b) each demo joint as built (gearbox,
                 current loop, filtered quantized velocity) - where reality bends it; with gains from the TRUE model and from the
                 IDENTIFIED one. Friction is off here only: a sticking joint is not a second-order system (check 4 covers friction).
2. stability     the analytic instability limit (loop frequency response: delay, current loop, velocity filter) against the sim's own
                 onset, found by bisection on wn (growing vs decaying free response), for four measurement delays.
3. identification  J, b, tau_c, gravity vs each hidden truth; each UR5e joint's J vs MuJoCo's M(q)_jj + armature at home (payload in).
4. friction band  a PD stops anywhere inside tau_static / kp: the share of real stops inside it, and the largest against the bound.
5. delay         J recovered after the two-kd delay calibration, for injected measurement delays.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from pidtuna import gains as gainlib
from pidtuna import tapes
from pidtuna.identify import calibrate_delay, identify
from pidtuna.plants.demo_joints import demo_joints
from pidtuna.plants.servo_sim import ServoSim, Truth
from pidtuna.score import stop_errors_mrad
from pidtuna.tune import identification_scale
from pidtuna.types import Controller, Envelope, Gains, Servo, Tape

ROW_HZ = 2000.0
STEP_RAD = 0.01


def free_response_roots(t: np.ndarray, error: np.ndarray, *, wn_guess: float | None = None) -> tuple[float, float]:
    """(wn, zeta) of the second-order free response that best fits the error, with a free resting offset.

    e(t) = c + the two-mode solution of e'' + 2 zeta wn e' + wn^2 e = 0, amplitudes by least squares, (wn, zeta) by a grid search
    then a finer one. WHY not an AR(2) fit (measured): a joint that settles a fraction of a count off target (backlash,
    quantization: the lever rests at +0.19 mrad) turns an AR(2) fit's flat tail into a fake fast mode (wn 91 instead of 11).
    """

    t = t - t[0]
    end = np.nonzero(np.abs(error) > 0.02 * np.max(np.abs(error)))[0]
    stop = min(len(t), int(end[-1] * 1.5) + 2) if len(end) else len(t)
    t, error = t[:stop], error[:stop]
    guess = wn_guess or 2 * math.pi / max(t[-1], 1e-3)

    def residual(wn: float, zeta: float) -> float:
        if zeta < 1.0:
            sigma, wd = -zeta * wn, wn * math.sqrt(1 - zeta * zeta)
            basis = np.column_stack([np.ones_like(t), np.exp(sigma * t) * np.cos(wd * t), np.exp(sigma * t) * np.sin(wd * t)])
        else:
            root = wn * math.sqrt(max(zeta * zeta - 1, 1e-12))
            basis = np.column_stack([np.ones_like(t), np.exp((-zeta * wn + root) * t), np.exp((-zeta * wn - root) * t) if zeta > 1.0001 else t * np.exp(-wn * t)])
        coefficients = np.linalg.lstsq(basis, error, rcond=None)[0]
        return float(np.sum((basis @ coefficients - error) ** 2))

    best = (math.inf, guess, 0.8)
    for wn in guess * np.logspace(-0.7, 0.7, 71):
        for zeta in np.linspace(0.1, 3.0, 59):
            value = residual(wn, zeta)
            if value < best[0]:
                best = (value, wn, zeta)
    _, wn0, zeta0 = best
    for wn in wn0 * np.linspace(0.93, 1.07, 29):
        for zeta in np.linspace(max(0.05, zeta0 - 0.06), zeta0 + 0.06, 25):
            value = residual(wn, zeta)
            if value < best[0]:
                best = (value, wn, zeta)
    return float(best[1]), float(best[2])


def curve_mismatch(t: np.ndarray, error: np.ndarray, *, inertia: float, viscous: float, gains: Gains) -> float:
    """How far the measured error curve departs from the one the equation predicts, as a fraction of the curve's own RMS.

    The equation J e'' + (kd + b) e' + kp e = 0 fixes the two modes; only their starting amplitudes and a resting offset are fitted
    (least squares), so the residual is pure shape: 0 means the plant moves exactly as the equation says.
    """

    t = t - t[0]
    end = np.nonzero(np.abs(error) > 0.02 * np.max(np.abs(error)))[0]
    stop = min(len(t), int(end[-1] * 1.5) + 2) if len(end) else len(t)
    t, error = t[:stop], error[:stop]
    roots = np.roots([inertia, gains.kd + viscous, gains.kp]).astype(complex)
    if abs(roots[0].imag) > 1e-9:
        sigma, wd = roots[0].real, abs(roots[0].imag)
        basis = np.column_stack([np.ones_like(t), np.exp(sigma * t) * np.cos(wd * t), np.exp(sigma * t) * np.sin(wd * t)])
    elif abs(roots[0] - roots[1]) > 1e-9:
        basis = np.column_stack([np.ones_like(t), np.exp(roots[0].real * t), np.exp(roots[1].real * t)])
    else:
        basis = np.column_stack([np.ones_like(t), np.exp(roots[0].real * t), t * np.exp(roots[0].real * t)])
    coefficients = np.linalg.lstsq(basis, error, rcond=None)[0]
    return float(np.sqrt(np.mean((basis @ coefficients - error) ** 2)) / np.sqrt(np.mean(error**2)))


def step_response(servo: Servo, truth: Truth, gains: Gains, *, seconds: float = 0.6) -> tuple[np.ndarray, np.ndarray]:
    """Error after a sharp step held for ``seconds`` (rows at 2 kHz); the reference is constant once the 1 ms move ends.

    WHY ~300 encoder counts: a direct drive's 0.38 mrad count left a 10 mrad step 26 levels to fit, and its overdamped cases fitted
    at 2-4x the true wn; the step is the larger of STEP_RAD and 300 counts.
    """

    step = max(STEP_RAD, 300 * 2 * math.pi / truth.encoder_counts_per_output_rev)
    # the joint's own torque cap stays: the step's velocity kick saturates for a tick, as it would on hardware, instead of ringing the gearbox
    fast = replace(servo, command_rate_hz=ROW_HZ, envelope=replace(servo.envelope, max_speed_rad_s=1e4, travel_rad=1.0, gain_scale_range=(1e-4, 1e4)))
    tape = Tape("step", "waypoints", legs=((step, 0.001, seconds),))
    trace = ServoSim(fast, truth).run(tape, Controller(gains))
    t, error = trace.t, trace.q - trace.q_target
    keep = (t > 0.004) & (t < 0.004 + seconds - 0.05)
    return t[keep], error[keep]


def frictionless(truth: Truth) -> Truth:
    return replace(truth, coulomb_nm=0.0, static_nm=0.0, gravity_sin_nm=0.0, gravity_cos_nm=0.0, velocity_noise_rad_s=0.0)


def ideal(truth: Truth) -> Truth:
    return replace(frictionless(truth), torque_bandwidth_hz=1e6, velocity_filter_hz=1e6, encoder_counts_per_output_rev=1e12, measurement_delay_s=0.0,
                   gear_stiffness_nm_rad=None, link_inertia_fraction=0.0, backlash_rad=0.0, loop_hz=20000.0)


def check_closed_form() -> list[dict]:
    rows = []
    for name, (servo, truth) in demo_joints().items():
        plant = ServoSim(servo, truth)
        first = identify([plant.run(tape, servo.as_found) for tape in tapes.identification(servo)], sample_phase=0.0)
        scale = identification_scale(servo, first)
        probe = Controller(servo.gains.scaled(scale, scale))
        identified = identify([plant.run(tape, probe) for tape in tapes.identification(servo)], sample_phase=0.0)
        true_model = replace(identified, inertia_kg_m2=truth.inertia_kg_m2, viscous_nm_s_rad=truth.viscous_nm_s_rad)
        wn_target = gainlib.bandwidth_of(servo.gains, true_model)[0]
        for zeta_target in (0.5, 0.8, 1.0):
            for source, model in (("true model", true_model), ("identified model", identified)):
                gains = gainlib.closed_form(model, wn=wn_target, zeta=zeta_target)
                for build, joint in (("ideal joint", ideal(truth)), ("stand-in as built", frictionless(truth))):
                    t, error = step_response(servo, joint, gains)
                    wn, zeta = free_response_roots(t, error, wn_guess=wn_target)
                    mismatch = curve_mismatch(t, error, inertia=truth.inertia_kg_m2, viscous=truth.viscous_nm_s_rad, gains=gains)
                    rows.append({"joint": name, "gains_from": source, "plant": build, "wn_target": wn_target, "zeta_target": zeta_target,
                                 "wn_measured": wn, "zeta_measured": zeta, "wn_error": wn / wn_target - 1.0, "zeta_error": zeta - zeta_target,
                                 "curve_mismatch": mismatch})
    return rows


# the stability check uses the same loop model as tests/test_tune.py (a frictionless 0.01 kg.m2 joint)
J, TORQUE_HZ, VELOCITY_HZ, LOOP_HZ, ZETA = 0.01, 150.0, 300.0, 4000.0, 0.8


def analytic_limit(delay_s: float) -> float:
    def margin(wn: float) -> float:
        kp, kd = J * wn * wn, 2 * ZETA * wn * J
        s = 1j * np.logspace(0, 4.5, 60000)
        velocity = s * np.exp(-s * 0.5 / LOOP_HZ) / (1 + s / (2 * math.pi * VELOCITY_HZ))
        loop = (kp + kd * velocity) * np.exp(-s * (delay_s + 0.5 / LOOP_HZ)) / (1 + s / (2 * math.pi * TORQUE_HZ)) / (J * s * s)
        return 1.0 / abs(loop[np.argmax(np.unwrap(np.angle(loop)) < -math.pi)])

    grid = np.linspace(10, 1500, 1500)
    return float(grid[np.argmax(np.array([margin(wn) for wn in grid]) < 1.0)])


def sim_limit(delay_s: float, guess: float) -> float:
    truth = Truth(inertia_kg_m2=J, viscous_nm_s_rad=0.0, coulomb_nm=0.0, torque_bandwidth_hz=TORQUE_HZ, velocity_filter_hz=VELOCITY_HZ,
                  encoder_counts_per_output_rev=1e12, measurement_delay_s=delay_s, loop_hz=LOOP_HZ)
    servo = Servo("delayed", Gains(1.0, 0.1), Envelope(travel_rad=1.0, max_speed_rad_s=100.0, max_torque_nm=1e3, origin_rad=0.0), 1e3)

    def grows(wn: float) -> bool:
        t, error = step_response(servo, truth, Gains(J * wn * wn, 2 * ZETA * wn * J), seconds=1.0)
        if t[-1] < 0.9:
            return True  # the run aborted (overspeed / travel / diverged): it grew
        early, late = np.abs(error[(t > 0.1) & (t < 0.3)]).max(), np.abs(error[(t > 0.7) & (t < 0.9)]).max()
        # WHY the size test: past the limit the oscillation saturates at the travel/torque bound, so late == early; it still grew
        return late > early or float(np.abs(error).max()) > 3.0 * STEP_RAD

    low, high = 0.4 * guess, 1.6 * guess
    for _ in range(14):
        middle = 0.5 * (low + high)
        low, high = (low, middle) if grows(middle) else (middle, high)
    return 0.5 * (low + high)


def check_stability() -> list[dict]:
    rows = []
    for delay in (0.0005, 0.001, 0.002, 0.004):
        analytic = analytic_limit(delay)
        simulated = sim_limit(delay, analytic)
        rows.append({"delay_ms": 1e3 * delay, "analytic_wn": analytic, "sim_wn": simulated, "error": simulated / analytic - 1.0})
    return rows


def check_identification_and_friction() -> tuple[list[dict], list[dict]]:
    ident, band = [], []
    for name, (servo, truth) in demo_joints().items():
        plant = ServoSim(servo, truth)
        first = identify([plant.run(tape, servo.as_found) for tape in tapes.identification(servo)], sample_phase=0.0)
        scale = identification_scale(servo, first)
        model = identify([plant.run(tape, Controller(servo.gains.scaled(scale, scale))) for tape in tapes.identification(servo)], sample_phase=0.0)
        ident.append({"joint": name, "J_true": truth.inertia_kg_m2, "J_identified": model.inertia_kg_m2, "b_true": truth.viscous_nm_s_rad,
                      "b_identified": model.viscous_nm_s_rad, "tau_c_true": truth.coulomb_nm, "tau_c_identified": model.coulomb_nm,
                      "gravity_true": math.hypot(truth.gravity_sin_nm, truth.gravity_cos_nm), "gravity_identified": model.gravity_nm})
        bound_mrad = 1e3 * ((truth.static_nm or truth.coulomb_nm) + math.hypot(truth.gravity_sin_nm, truth.gravity_cos_nm) * 0) / servo.gains.kp
        stops = [abs(error) for seed in range(3) for tape in tapes.evaluation(servo, seed=seed) for error in stop_errors_mrad(ServoSim(servo, replace(truth, gravity_sin_nm=0.0, gravity_cos_nm=0.0)).run(tape, servo.as_found))]
        band.append({"joint": name, "bound_mrad": bound_mrad, "stops": len(stops), "inside": float(np.mean(np.array(stops) <= 1.02 * bound_mrad + 0.05)),
                     "largest_mrad": float(max(stops)), "median_mrad": float(np.median(stops))})
    return ident, band


def check_arm() -> list[dict]:
    import mujoco

    from pidtuna.plants.arm_truths import ur5e_arm
    from pidtuna.plants.mujoco_arm import ArmSim

    arm, truths, path = ur5e_arm(payload_kg=2.0)
    sim = ArmSim(arm, truths, mjcf_path=path, payload_kg=2.0)
    rows = []
    holds = {servo.name: servo.as_found for servo in arm.joints}
    for servo in arm.joints:
        plant = sim.joint(servo.name, holds=holds)
        first = identify([plant.run(tape, servo.as_found) for tape in tapes.identification(servo)], sample_phase=0.0, gravity=True)
        rows.append({"joint": servo.name, "J_identified": first.inertia_kg_m2})
    # ground truth: the TRUE model's joint-space inertia at home (payload in) plus each joint's armature
    model = sim._built().true  # the hidden arm itself: payload in, armature on every dof
    data = mujoco.MjData(model)
    for servo in arm.joints:
        data.qpos[model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, servo.name)]] = servo.envelope.origin_rad or 0.0
    mujoco.mj_forward(model, data)
    full = np.zeros((model.nv, model.nv))
    mujoco.mj_fullM(model, data, full)  # MuJoCo 3.11: (model, data, out)
    for row in rows:
        dof = model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, row["joint"])]
        row["J_true"] = float(full[dof, dof])  # mj_fullM includes dof_armature
        row["ratio"] = row["J_identified"] / row["J_true"]
    return rows


def check_delay() -> list[dict]:
    # a light geared joint (illustrative: the lever's servo and gearbox on 0.005 kg.m2): on the lever's 0.12 kg.m2 and 4 N.m of gravity a
    # millisecond of delay barely moves J, so there would be nothing to calibrate
    servo, truth = demo_joints()["lever"]
    servo = replace(servo, envelope=replace(servo.envelope, travel_rad=0.5, max_speed_rad_s=3.0, origin_rad=0.0))
    truth = replace(truth, inertia_kg_m2=0.005, viscous_nm_s_rad=0.12, gravity_sin_nm=0.05, link_inertia_fraction=1 - 0.002 / 0.005, backlash_rad=0.0005)
    chirp = next(tape for tape in tapes.identification(servo) if tape.kind == "chirp")
    rows = []
    for delay in (0.00025, 0.001, 0.003):
        joint = replace(truth, measurement_delay_s=delay)
        plant = ServoSim(servo, joint)
        soft, stiff = plant.run(chirp, Controller(servo.gains.scaled(1.0, 0.6))), plant.run(chirp, Controller(servo.gains.scaled(1.0, 1.6)))
        calibrated, how = calibrate_delay([soft], [stiff], sample_phase=0.0)
        naive = identify([soft, stiff], sample_phase=0.0, gravity=False).inertia_kg_m2
        fixed = identify([soft, stiff], sample_phase=0.0, gravity=False, torque_delay_s=calibrated).inertia_kg_m2
        rows.append({"injected_ms": 1e3 * delay, "calibrated_ms": 1e3 * calibrated, "J_ratio_uncorrected": naive / joint.inertia_kg_m2,
                     "J_ratio_calibrated": fixed / joint.inertia_kg_m2, "how": how})
    return rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    arguments = parser.parse_args(argv)
    result = {}
    result["closed_form"] = check_closed_form()
    ideal_rows = [row for row in result["closed_form"] if row["plant"] == "ideal joint" and row["gains_from"] == "true model"]
    print(f"1 closed form, ideal joint, true model: worst wn error {100 * max(abs(r['wn_error']) for r in ideal_rows):.2f} %, "
          f"worst zeta error {max(abs(r['zeta_error']) for r in ideal_rows):.3f}")
    for row in result["closed_form"]:
        if row["zeta_target"] == 0.8:
            print(f"  {row['joint']:<12} {row['gains_from']:<17} {row['plant']:<18} wn {row['wn_target']:7.1f} -> {row['wn_measured']:7.1f} "
                  f"({100 * row['wn_error']:+5.1f} %)  zeta 0.80 -> {row['zeta_measured']:.3f}")
    result["stability"] = check_stability()
    for row in result["stability"]:
        print(f"2 stability, delay {row['delay_ms']:.1f} ms: analytic wn {row['analytic_wn']:.1f}, sim {row['sim_wn']:.1f} ({100 * row['error']:+.1f} %)")
    result["identification"], result["friction_band"] = check_identification_and_friction()
    for row in result["identification"]:
        print(f"3 {row['joint']:<12} J {row['J_identified'] / row['J_true']:.3f}x  tau_c {row['tau_c_identified'] / row['tau_c_true']:.3f}x  "
              f"gravity {row['gravity_identified']:.3f} vs {row['gravity_true']:.3f}")
    for row in result["friction_band"]:
        print(f"4 {row['joint']:<12} {row['stops']} stops, {100 * row['inside']:.0f} % inside tau_s/kp = {row['bound_mrad']:.1f} mrad; largest {row['largest_mrad']:.1f}")
    result["arm"] = check_arm()
    for row in result["arm"]:
        print(f"3 arm {row['joint']:<20} J identified {row['J_identified']:.4g} vs M_jj+armature {row['J_true']:.4g} ({row['ratio']:.3f}x)")
    result["delay"] = check_delay()
    for row in result["delay"]:
        print(f"5 injected {row['injected_ms']:.2f} ms: calibrated {row['calibrated_ms']:.2f} ms; J {row['J_ratio_uncorrected']:.3f}x -> {row['J_ratio_calibrated']:.3f}x")
    arguments.out.parent.mkdir(parents=True, exist_ok=True)
    arguments.out.write_text(json.dumps(result, indent=1, default=float) + "\n")
    print(f"-> {arguments.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
