# pidtuna

Turns a robot description into tuned PD gains: an analytic start from the model (inertia, damping, the configured loop), then
measured tuning on the robot - identify the joint, raise the bandwidth until it starts to ring, search (wn, ζ) on the acceptance
gates, and prove the pick on motion it was not chosen on.

pidtuna owns only the feedback terms. Build the most accurate feed-forward model you can, then let feedback close the difference:
the feed-forward (none, nominal or tuned) is an **input**, held fixed for the as-found run and every candidate, so before and after
differ only in kp and kd. Out come the tuned `Gains` (ki 0) as their own data structure, before/after scores, an oracle where a
simulator knows its truth, and a full tuning log you can watch live or replay. It never writes a board: the caller applies the gains.

Docs: [pidtuna.com](https://pidtuna.com)

## Install

```bash
pip install "pidtuna @ git+https://github.com/zacharyyamaoka/pidtuna"
pip install "pidtuna[arm] @ git+https://github.com/zacharyyamaoka/pidtuna"   # + MuJoCo, for arms, gantries, hands
```

Python 3.11+; the core needs only numpy.

## Example

```python
from pidtuna import Envelope, Gains, Objective, PlantModel, Servo, tune
from pidtuna.analytic import LoopModel, analytic_controller
from pidtuna.plants.servo_sim import ServoSim, Truth

if __name__ == "__main__":  # the simulator plays tapes in a process pool
    servo = Servo(name="elbow", gains=Gains.from_moteus(100.0, 2.0), torque_limit_nm=3.0,
                  envelope=Envelope(travel_rad=0.5, max_speed_rad_s=3.0, max_torque_nm=3.0, origin_rad=0.0))
    described = PlantModel(inertia_kg_m2=0.005, viscous_nm_s_rad=0.1, coulomb_nm=0.5, gravity_sin_nm=0.3)
    seed, _ = analytic_controller(described, LoopModel(torque_bandwidth_hz=250.0, torque_cap_nm=3.0, travel=0.5))
    joint = ServoSim(servo, Truth(inertia_kg_m2=0.006, viscous_nm_s_rad=0.12, coulomb_nm=0.6, static_nm=0.8,
                                  gravity_sin_nm=0.3, torque_bandwidth_hz=250.0, velocity_noise_rad_s=0.003))
    tuning = tune(servo, joint, Objective(damping_ratio=0.8, stop_allocation_mrad=4.0),
                  feedforward=described.feedforward(),   # yours: None, a nominal model's, a tuned one - held fixed
                  seed=seed, observer=lambda event: print(event.stage, event.label))  # live (None = headless)
    print(tuning.before["elbow"].stop_p90_mrad, "->", tuning.after["elbow"].stop_p90_mrad, "mrad stop p90")
    elbow = servo.with_gains(tuning.gains["elbow"])      # a new Servo; you apply the gains
    tuning.log.save("elbow-log")                         # events.jsonl + traces.npz; TuningLog.load(...).replay(observer)
    tuning.log.to_html("elbow-report.html")              # one self-contained page: every stage, rung and candidate
```

`ServoSim` is a simulated joint whose `Truth` the tuner never sees. On hardware, implement the `Plant` protocol
(`run(tape, controller) -> Trace`) over your own command path; every motion goes through that one seam, and every `Controller`
it receives carries the feed-forward you passed. `examples/quickstart.py` is the same example with more output.

### What comes back

| | |
|---|---|
| `tuning.gains[name]` | `Gains(kp, kd)` - ki 0, or on a board whose ki is set, that ki with ilimit 0 (the same integrator-free controller). The only thing tuned. |
| `tuning.before` / `.after` | `Score` of the as-found and the tuned gains on held-out tapes, under the same feed-forward |
| `tuning.ideal` | per joint, an `IdealResult` when the plant knows its truth (a sim): the closed form on the true model, the best PD a brute-force search finds on the true plant, regret = tuned cost / search cost - 1. Else None. `oracle.search_ideal` runs the search on its own. |
| `tuning.log` | `TuningLog`: every `TuningEvent` (stage, joint, kind, label, gains, tapes, score, gate verdicts, wall time) in order, plus the runs |
| `tuning.models` / `.verdicts` / `.notes` | the identified J and b the (wn, ζ) grid mapped through, the sweep's limits and thresholds, and why |

### Feed-forward: single joint and arm

- `tune(..., feedforward=AS_DESCRIBED)` (the default) holds `servo.feedforward` - zero unless the description states one; `None`
  holds none; a `Feedforward` holds that one. A term the plant cannot send (a runner that sends Coulomb only) is refused, not dropped.
- `tune_arm(arm_plant, ..., feedforward=...)` takes a mapping joint -> `Feedforward | None` (joints left out keep their
  `servo.feedforward`), `None` for none anywhere, or the default. That is what each box adds; the robot model's own level-above
  torque (gravity, link inertia, coupling) is the ArmPlant's: `ArmSim(model_feedforward=True)` switches it on (the default) or off,
  and a closed chain runs without it. Where it is on, a box's feed-forward may carry only Coulomb and viscous terms.

## CLI

```bash
pidtuna sim lever --out /tmp/pidtuna-lever           # a simulated demo joint: lever, conveyor
pidtuna sim conveyor --out /tmp/pidtuna-conveyor --guard 0.25,4   # a gain range, only for a limit with a source
pidtuna arm-sim --out /tmp/pidtuna-ur5e --payload 2   # every joint of a simulated UR5e, then the arm moving together (needs [arm])
```

Each run writes into `--out`: `gains.json` (schema `pidtuna/gains-1`: per joint the PD terms in SI and moteus units, the board keys
to set, the J and b they were mapped from, before/after, the oracle), `log/` (`events.jsonl` + `traces.npz`), `report.html` and
`log.txt`. `--no-oracle` skips the brute-force search.

## Pipeline

```text
Servo / Arm ──► 0 analytic ──► 1 identify ──► 2 sweep ──► 3 refine ──► 4 verify ──► Gains (kp, kd) + before/after
 (gains now,     the model's     J, b           wn ×1.2/rung    (wn, ζ) grid    held-out      + oracle (sims) + log
  envelope,      J, b, k + loop: (only to map   from the seed   on the gates    tapes
  description)   largest wn      wn, ζ → kp, kd) until a hold
                 passing 5 bounds                rings; ½ kp
          the caller's feed-forward rides in every run, unchanged ─────────────────────────────►
                        every motion through one Plant seam: ServoSim · an ArmSim joint · your hardware
              every stage ──► TuningLog ──► observer (live) · save / load / replay · to_html
deployed:  fine_tune(servo, deployed, logs, twin) → drift, a twin trust region over kp and kd, canary
```

- **Analytic start** (`analytic.py`): from the description alone, the closed form kp = J wn² - k, kd = 2ζwnJ - b (k: a spring-like
  term the model states) at the largest wn that keeps a gain margin ≥ 2, kd inside the velocity-noise budget, kp × one count inside
  1 % of the cap, wn ≤ ⅓ of a known structural mode, and small errors linear. It measures and moves nothing; PD only.
- **Two levels, one owner each:** the tuner owns each joint's kp and kd; every feed-forward - a box's friction compensation, the
  robot model's gravity, link inertia and coupling - is the model's job and comes in as an input held fixed.
- **Safety without artificial caps:** no relative gain range by default - the climb and the deploy are held by the analytic bounds
  (gain margin with the loop's delay, the velocity-noise budget, one encoder count against the cap, ⅓ of the structural mode, the linear
  range) and the live gates (ringing, chatter, saturation, crossings). The sweep stops at the first ringing hold and deploys from the
  last quiet rung, and a pick that does not beat the as-found gains on held-out tapes is not taken. `Envelope.gain_scale_range` /
  `kd_scale_range` still take a range for a limit that has a source (a datasheet value, a measured limit) - name it beside the range.
  The envelope states its travel and top speed (`travel_rad`, `max_speed_rad_s`: keyword only, no defaults); its torque cap is the
  servo's datasheet `torque_limit_nm` (`Servo.torque_cap_nm`) unless `Envelope.max_torque_nm` states a lower one, with its source.
  The gain margin and one encoder count need the board's configured loop (`Servo.loop`: delay, current loop, velocity filter, rate,
  encoder); without one they are not applied and the result says so in its notes. The linear range, the damping band and the structural
  mode are held on every candidate either way. The demo joints state their loop and their gearbox's backlash, as a real description would.
- **Arms** (`arm.py`): joints tuned tip to base, then every joint moving together; a joint that rings, saturates or tracks worse
  with the whole arm moving backs off, and the arm never ends with a joint worse than as found.

| Module | Job |
|---|---|
| `types.py` | the contracts: Servo, Gains, Feedforward (an input), Controller, PlantModel, Tape, Trace, Score, Objective, Tuning, IdealResult, Plant, Arm, ArmPlant |
| `analytic.py` | stage 0: the loop's gain margin, the five bounds, `analytic_controller` (PD seed gains) |
| `identify.py` | least squares on interval-mean torque, RLS for live use, drift |
| `gains.py` | closed form kp = J wn² - k, kd = 2ζwnJ - b; an optional gain range; the board's spelling of "no integrator"; the friction verdict |
| `tapes.py` | reference motions (min-jerk waypoints, chirps) inside a servo's envelope |
| `score.py` | stop error, tracking RMS, ringing, crossings, chatter, saturation |
| `tune.py` | identify → sweep → refine → verify, under the held feed-forward |
| `arm.py` | tip-to-base per joint, then the arm together |
| `log.py` | `TuningEvent`, `TuningLog`: record live, save / load, replay, `to_html` |
| `report.py` | the self-contained HTML page (inline SVG; degrees and mm) |
| `oracle.py` | for a sim: the closed form on the true model, `search_ideal` (brute force on the true plant), regret |
| `finetune.py` | deployment: drift, twin trust region over kp and kd, canary |
| `tiers.py` | sim → bench → deployed: provenance, seeding the next tier, re-identification from real traces, the ledger |
| `config.py` | deployment record → Servo; Tuning → `gains.json` (`pidtuna/gains-1`) |
| `plants/` | `servo_sim` (the moteus position loop, a two-mass gearbox), `mujoco_arm` (hinges, slides, passive joints, closed chains), demo joints and hidden truths for a UR5e, conveyor, gantry, five-bar and 2-9-motor hands |

## Tiers: sim → bench → deployed, and back

The same tuning runs three times against ever more real plants; every tier writes the same gains document, wrapped with where it came from.

```text
 SIM (twin from the description + identified models) ──seed──► BENCH (one joint, partners held) ──seed──► DEPLOYED (working poses)
        ▲                                                            │                                        │
        └────────────── reidentify: real traces re-fit each joint's model, blended into the prior by rows ◄───┘
```

```python
from pidtuna import tiers
from pidtuna.config import joint_document
sim = tiers.record("sim", {"elbow": joint_document(tuning, servo)}, model_version="arm-v2+m1", data_source="simulated")
bench_servo, seed = tiers.seed_servo(servo, sim)            # seed: the sim pick, as Gains for tune(..., seed=seed)
update = tiers.reidentify("elbow", tuning.models["elbow"], bench_traces, provenance=bench.provenance, version="m2")
tiers.prediction_gap(sim, bench, "elbow", which="before")    # observed / predicted: 1.0 is a perfect model
tiers.Ledger("ledger.jsonl").add(sim)                         # append-only; lineage(), latest(), model()
```

`tests/test_tiers.py::test_the_loop_...` runs the whole loop on one joint with a hidden truth: a SIM tier on a wrong model
predicts the bench's as-found stop at 0.69x, the SIM tier after one re-identification at 1.10x.

## Tests

```bash
uv venv && uv pip install -e ".[test]" && uv run pytest -q
PIDTUNA_WORKERS=2 uv run pytest -q    # cap the simulator's process pool on a shared machine
```

`examples/validate.py` checks every equation against simulated joints whose truth is known; `examples/robots.py` tunes every robot
morphology (`pidtuna.plants.morphologies`: lever, mass on a spring, conveyor, crab claw, RR arm, XY table, five-bar, gantry, six-axis arm,
hands of 2-9 motors) from a deliberately wrong description and grades it against the oracle - `results.json` (schema in its docstring)
plus one `report.html` per robot - and, with `--compare`, runs the factory / analytic / tuned comparison.
`PIDTUNA_ACCEPTANCE=all uv run pytest tests/test_acceptance_oracle.py -k <morphology>` is the same grading as a test (the one-joint
cases run in the default suite).

## Licence

Licence: to be confirmed. The UR5e model's kinematics and inertials come from MuJoCo Menagerie (BSD-3-Clause); see
`THIRD_PARTY_NOTICES.md`.
