"""Quickstart: describe a servo, simulate the joint it drives, tune it, print the before/after and the proposal.

    python examples/quickstart.py

The servo is what you would know about a real one: the gains it runs now (moteus units), how far it may move, its torque cap.
The ``Truth`` is the simulated joint the tuner never sees - on hardware it is the joint itself, behind your own ``Plant``.
"""

from __future__ import annotations

import json

from pidtuna import Envelope, Gains, Goal, PlantModel, Servo
from pidtuna.analytic import LoopModel, analytic_controller
from pidtuna.config import proposal
from pidtuna.plants.servo_sim import ServoSim, Truth
from pidtuna.tune import tune


def main() -> None:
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
    seed, info = analytic_controller(described, loop, Goal())
    print(f"analytic start: kp {seed.gains.kp:.3g} N.m/rad, kd {seed.gains.kd:.3g} N.m.s/rad ({info['binding']})")

    # 1-4. Identify, sweep, refine, verify on held-out tapes - on the simulated joint.
    result = tune(servo, ServoSim(servo, truth), Goal(stop_allocation_mrad=4.0), seed=seed)
    print(f"before: stop p90 {result.before.stop_p90_mrad:.3g} mrad, tracking {result.before.tracking_rms_mrad:.3g} mrad")
    print(f"after:  stop p90 {result.after.stop_p90_mrad:.3g} mrad, tracking {result.after.tracking_rms_mrad:.3g} mrad")
    print(f"identified J {result.model.inertia_kg_m2:.4g} kg.m2 (truth {truth.inertia_kg_m2:.4g}); controller: {result.verdict['feedforward']}")

    document = proposal(result)
    print(json.dumps({key: document[key] for key in ("schema", "changes", "board_set", "host_feedforward")}, indent=1))
    for note in result.notes:
        print(f"note: {note}")


# WHY the guard: ServoSim plays tapes in a process pool, and where processes are spawned (macOS, Python 3.14+) each worker
# imports this file again - unguarded, the tune would start over in every worker
if __name__ == "__main__":
    main()
