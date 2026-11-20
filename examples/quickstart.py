"""Quickstart: describe a servo, simulate the joint it drives, tune its kp and kd under a feed-forward you choose, print the result.

    python examples/quickstart.py [--out DIR]

The servo is what you would know about a real one: the gains it runs now (moteus units), how far it may move, its torque cap.
The ``Truth`` is the simulated joint the tuner never sees - on hardware it is the joint itself, behind your own ``Plant``.
The feed-forward is yours: here, the nominal model's (inertia, friction, gravity from the description), held fixed in every run.
With ``--out`` it also writes gains.json, the tuning log and report.html there.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pidtuna import Envelope, Gains, Objective, PlantModel, Servo, tune
from pidtuna.analytic import LoopModel, analytic_controller
from pidtuna.config import gains_document
from pidtuna.plants.servo_sim import ServoSim, Truth


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=None, help="write gains.json, log/ and report.html here")
    arguments = parser.parse_args()

    # A geared servo (a 10:1 planetary) as found: moteus kp 100 N.m/rev, kd 2 N.m.s/rev at the output.
    servo = Servo(
        name="elbow",
        gains=Gains.from_moteus(100.0, 2.0),
        envelope=Envelope(travel_rad=0.5, max_speed_rad_s=3.0, max_torque_nm=3.0, origin_rad=0.0),
        torque_limit_nm=3.0,
        gear_ratio=10.0,
    )
    # The hidden joint (illustrative numbers): inertia, viscous, Coulomb and breakaway friction, a little gravity, a 250 Hz current
    # loop, velocity noise.
    truth = Truth(inertia_kg_m2=0.006, viscous_nm_s_rad=0.12, coulomb_nm=0.6, static_nm=0.8, gravity_sin_nm=0.3,
                  torque_bandwidth_hz=250.0, velocity_noise_rad_s=0.003)  # fmt: skip

    # 0. The analytic start, from what the description says (CAD inertia, datasheet friction, the configured loop) - nothing moves.
    described = PlantModel(inertia_kg_m2=0.005, viscous_nm_s_rad=0.1, coulomb_nm=0.5, gravity_sin_nm=0.3, source="CAD + datasheet")
    loop = LoopModel(delay_s=0.00025, torque_bandwidth_hz=250.0, torque_cap_nm=3.0, travel=0.5)
    seed, info = analytic_controller(described, loop, Objective())
    print(f"analytic start: kp {seed.kp:.3g} N.m/rad, kd {seed.kd:.3g} N.m.s/rad ({info['binding']})")

    # The feed-forward is the model's job: the description's nominal one, held fixed for the as-found run and every candidate.
    feedforward = described.feedforward()

    # 1-4. Identify, sweep, refine, verify on held-out tapes - on the simulated joint; watch it live with an observer.
    def watch(event) -> None:
        if event.kind in ("rung", "pick", "result"):
            print(f"  [{event.stage}] {event.label}")

    tuning = tune(servo, ServoSim(servo, truth), Objective(stop_allocation_mrad=4.0), feedforward=feedforward, seed=seed, observer=watch)
    gains, before, after = tuning.gains["elbow"], tuning.before["elbow"], tuning.after["elbow"]
    print(f"tuned: kp {gains.kp:.3g} N.m/rad, kd {gains.kd:.3g} N.m.s/rad (as found kp {servo.gains.kp:.3g}, kd {servo.gains.kd:.3g})")
    print(f"before: stop p90 {before.stop_p90_mrad:.3g} mrad, tracking {before.tracking_rms_mrad:.3g} mrad")
    print(f"after:  stop p90 {after.stop_p90_mrad:.3g} mrad, tracking {after.tracking_rms_mrad:.3g} mrad")
    print(f"identified J {tuning.models['elbow'].inertia_kg_m2:.4g} kg.m2 (truth {truth.inertia_kg_m2:.4g})")
    ideal = (tuning.ideal or {}).get("elbow")
    if ideal is not None:
        graded = f"ungraded, {ideal.ungraded}" if ideal.ungraded else f"search ideal kp {ideal.search.kp:.3g} kd {ideal.search.kd:.3g}; regret {ideal.regret:.3f}"
        print(f"oracle: closed form on the true model kp {ideal.closed_form.kp:.3g} kd {ideal.closed_form.kd:.3g}; {graded}")

    document = gains_document(tuning, servo)
    joint = document["joints"]["elbow"]
    print(json.dumps({"schema": document["schema"], "changes": joint["changes"], "board_set": joint["board_set"]}, indent=1))
    for note in tuning.notes:
        print(f"note: {note}")
    applied = servo.with_gains(gains)  # a new Servo; ``servo`` keeps the gains it was found with
    print(f"applied: {applied.gains.to_moteus()} (moteus units)")
    if arguments.out is not None:
        arguments.out.mkdir(parents=True, exist_ok=True)
        (arguments.out / "gains.json").write_text(json.dumps(document, indent=1) + "\n")
        tuning.log.save(arguments.out / "log")
        print(f"-> {arguments.out / 'gains.json'}, {arguments.out / 'log'}, {tuning.log.to_html(arguments.out / 'report.html')}")


# WHY the guard: ServoSim plays tapes in a process pool, and where processes are spawned (macOS, Python 3.14+) each worker
# imports this file again - unguarded, the tune would start over in every worker
if __name__ == "__main__":
    main()
