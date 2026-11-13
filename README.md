# pidtuna

Turns a robot description into tuned joint gains: an analytic start from the model (inertia, friction, the configured loop),
then measured tuning on the robot - identify the joint, raise the bandwidth until it starts to ring, search gains x
feed-forward on the acceptance gates, and prove the pick on motion it was not chosen on. It never writes a board itself: the
output is a proposal (the board keys to set, the host feed-forward, the identified model, before/after) for a person to apply.

Docs: [pidtuna.com](https://pidtuna.com)

## Install

```bash
pip install "pidtuna @ git+https://github.com/zacharyyamaoka/pidtuna"
pip install "pidtuna[arm] @ git+https://github.com/zacharyyamaoka/pidtuna"   # + MuJoCo, for arms, gantries, hands
```

Python 3.11+; the core needs only numpy.

## Example

```python
from pidtuna import Envelope, Gains, Goal, PlantModel, Servo
from pidtuna.analytic import LoopModel, analytic_controller
from pidtuna.config import proposal
from pidtuna.plants.servo_sim import ServoSim, Truth
from pidtuna.tune import tune

if __name__ == "__main__":  # the simulator plays tapes in a process pool
    servo = Servo(name="elbow", gains=Gains.from_moteus(100.0, 2.0), torque_limit_nm=3.0,
                  envelope=Envelope(travel_rad=0.5, max_speed_rad_s=3.0, max_torque_nm=3.0, origin_rad=0.0))
    described = PlantModel(inertia_kg_m2=0.005, viscous_nm_s_rad=0.1, coulomb_nm=0.5, gravity_sin_nm=0.3)
    seed, _ = analytic_controller(described, LoopModel(torque_bandwidth_hz=250.0, torque_cap_nm=3.0, travel=0.5))
    joint = ServoSim(servo, Truth(inertia_kg_m2=0.006, viscous_nm_s_rad=0.12, coulomb_nm=0.6, static_nm=0.8,
                                  gravity_sin_nm=0.3, torque_bandwidth_hz=250.0, velocity_noise_rad_s=0.003))
    result = tune(servo, joint, Goal(stop_allocation_mrad=4.0), seed=seed)
    print(result.before.stop_p90_mrad, "->", result.after.stop_p90_mrad, "mrad stop p90")
    print(proposal(result)["board_set"])
```

`ServoSim` is a simulated joint whose `Truth` the tuner never sees. On hardware, implement the `Plant` protocol
(`run(tape, controller) -> Trace`) over your own command path; every motion goes through that one seam.
`examples/quickstart.py` is the same example with more output.

## CLI

```bash
pidtuna sim lever --out /tmp/pidtuna-lever           # a simulated demo joint: lever, conveyor
pidtuna sim conveyor --out /tmp/pidtuna-conveyor --guard 0.25,4
pidtuna arm-sim --out /tmp/pidtuna-ur5e --payload 2   # every joint of a simulated UR5e, then the arm moving together (needs [arm])
```

Each run writes `proposal.json` (schema `pidtuna/proposal-1`), `traces.npz` and `log.txt` into `--out`.

## Pipeline

```text
Servo / Arm ──► 0 analytic ──► 1 identify ──► 2 sweep ──► 3 refine ──► 4 verify ──► proposal
 (gains now,     the model's     J, b, τc,      wn ×1.2/rung    FF × (wn, ζ)    held-out      board kp/kd + host FF + model
  envelope,      J, b + loop:    gravity        from the seed   on the gates    tapes          + before/after
  description)   largest wn                     until a hold
                 passing 5 bounds               rings; ½ kp
                        every motion through one Plant seam: ServoSim · an ArmSim joint · your hardware
deployed:  fine_tune(servo, deployed, logs, twin) → drift, feedback-error-learned FF, twin trust region, canary
```

- **Analytic start** (`analytic.py`): from the description alone, the closed form kp = J wn², kd = 2ζwnJ - b at the largest wn
  that keeps a gain margin ≥ 2, kd inside the velocity-noise budget, kp × one count inside 1 % of the cap, wn ≤ ⅓ of a known
  structural mode, and small errors linear. It measures and moves nothing.
- **Two levels:** inside each joint, gains and friction compensation; one level up, the robot model's gravity, link inertia and
  coupling come in as feed-forward torque. FF + FB vs FB only is a per-joint result.
- **Safety:** every gain inside the servo's guard (0.25-2x the gains it runs now by default), the sweep stops at the first ringing
  hold and deploys from the last quiet rung, and a pick that does not beat the as-found controller on held-out tapes is not taken.
- **Arms** (`arm.py`): joints tuned tip to base, then every joint moving together; a joint that rings, saturates or tracks worse
  with the whole arm moving backs off, and the arm never ends with a joint worse than as found.

| Module | Job |
|---|---|
| `types.py` | the contracts: Servo, Gains, Feedforward, Controller, PlantModel, Tape, Trace, Score, Goal, Plant, Arm, ArmPlant |
| `analytic.py` | stage 0: the loop's gain margin, the five bounds, `analytic_controller` (the seed) |
| `identify.py` | least squares on interval-mean torque, RLS for live use, drift |
| `gains.py` | closed form kp = J wn², kd = 2ζwnJ - b; the guard; the friction verdict |
| `tapes.py` | reference motions (min-jerk waypoints, chirps) inside a servo's envelope |
| `score.py` | stop error, tracking RMS, ringing, crossings, chatter, saturation |
| `tune.py` | identify → sweep → refine → verify |
| `arm.py` | tip-to-base per joint, then the arm together |
| `finetune.py` | deployment: drift, feedback-error learning, twin trust region, canary |
| `tiers.py` | sim → bench → deployed: provenance, seeding the next tier, re-identification from real traces, the ledger |
| `config.py` | deployment record → Servo; result → proposal |
| `plants/` | `servo_sim` (the moteus position loop, a two-mass gearbox), `mujoco_arm` (hinges, slides, passive joints, closed chains), demo joints and hidden truths for a UR5e, conveyor, gantry, five-bar and 2-9-motor hands |

## Tiers: sim → bench → deployed, and back

The same tuning runs three times against ever more real plants; every tier writes the same proposal, wrapped with where it came from.

```text
 SIM (twin from the description + identified models) ──seed──► BENCH (one joint, partners held) ──seed──► DEPLOYED (working poses)
        ▲                                                            │                                        │
        └────────────── reidentify: real traces re-fit each joint's model, blended into the prior by rows ◄───┘
```

```python
from pidtuna import tiers
sim = tiers.record("sim", {"elbow": proposal(result)}, model_version="arm-v2+m1", data_source="simulated")
bench_servo, seed = tiers.seed_servo(servo, sim)            # guard centred on the sim pick, before/after vs the as-found gains
update = tiers.reidentify("elbow", result.model, bench_traces, provenance=bench.provenance, version="m2")
tiers.prediction_gap(sim, bench, "elbow", which="before")    # observed / predicted: 1.0 is a perfect model
tiers.Ledger("ledger.jsonl").add(sim)                         # append-only; lineage(), latest(), model()
```

`tests/test_tiers.py::test_the_loop_...` runs the whole loop on one joint with a hidden truth: a SIM tier on a wrong model
predicts the bench's as-found stop at 0.69x, the SIM tier after one re-identification at 1.10x.

## Tests

```bash
uv venv && uv pip install -e ".[test]" && uv run pytest -q
```

`examples/validate.py` checks every equation against simulated joints whose truth is known; `examples/robots.py` runs the
factory / analytic / tuned comparison on every robot kind.

## Licence

Licence: to be confirmed. The UR5e model's kinematics and inertials come from MuJoCo Menagerie (BSD-3-Clause); see
`THIRD_PARTY_NOTICES.md`.
