# pidtuna — the API contract (v2, frozen 2026-11-19)

The design in one line: build the most accurate feed-forward model you can, then let feedback close the difference. pidtuna owns
only the feedback terms. It works with whatever feed-forward it is handed (none, nominal or tuned), returns tuned PD terms as their
own data structure for the caller to apply, and returns a full tuning log that can be watched live or replayed after a headless run.

This file is the seam the build lanes share. Change it only as a barrier (alone, before dependent lanes run).

## 1. What pidtuna does, and does not do

- **Does:** finds each joint's **kp and kd** for the robot as described, under the feed-forward the caller passes in, against an
  objective set ahead of time (above all the damping ratio — there is no "ideal" motion, so the caller states one).
- **Does not:** fit, search or output any feed-forward term (Coulomb, viscous, gravity, inertia, cogging); tune ki (always 0 in
  the output; on a board whose ki cannot change per command, "no integrator" is that ki with ilimit 0); write a board; mutate the
  description. Feed-forward is the model's job (two-degree-of-freedom control: the best feed-forward is the plant's inverse
  whatever the gains are; the gains close what it leaves).

## 2. The two stages

1. **Analytic** (`analytic.analytic_controller`, moves nothing): from the description's model and loop, kp = J wn² (− k for a
   spring-like term), kd = 2 ζ wn J − b, at the highest wn that passes every bound (gain margin ≥ 2 with the loop's delay, kd
   inside the velocity-noise budget, kp × one encoder count inside 1 % of the torque cap, wn ≤ ⅓ of a known structural mode,
   small errors stay linear). PD only.
2. **On trajectories** (moves the joint, always under the caller's feed-forward): identify J and b (only to map wn, ζ to kp, kd
   — never to build a feed-forward), sweep wn up ×1.2 per rung from the start until a hold rings, chatters or crosses, back off by
   the gain margin, refine over (wn, ζ) only under the gates, verify the pick against the as-found gains on held-out tapes.

## 3. The calls

```python
from pidtuna import Objective, tune, tune_arm, TuningLog

tuning = tune(servo, plant, objective=Objective(damping_ratio=0.8), feedforward=None, seed=None, observer=None)
arm_tuning = tune_arm(arm_plant, objective=..., feedforward=..., observer=None)
```

- `servo: Servo` / `arm_plant.arm: Arm` — the robot description pidtuna reads (joints, loop, guard, gains it runs now).
- `plant: Plant` / `ArmPlant` — unchanged seam: `run(tape, controller) -> Trace` (sim, MuJoCo or hardware).
- `feedforward` — whatever the caller passes; held FIXED for the as-found run and every candidate, so before/after differ only
  in kp/kd. Single joint: a `Feedforward` (or None = none). Arm: per-joint `Feedforward`s and/or the arm's nominal-model
  feed-forward on or off (the ArmPlant's level-above torque); the exact arm spelling is the API lane's call, documented in the
  README. Default = what the description says the robot runs now (`servo.feedforward`, zero unless stated).
- `objective: Objective` — replaces `Goal`, minus every feed-forward and integrator field (`feedforward`, `coulomb_fractions`,
  `integrator` are gone). Keeps damping ratio, gain margin, stop allocation, tracking slack, ringing / saturation / chatter gates,
  repeats, weights, min improvement.
- `seed: Gains | None` — a PD starting point (the analytic one by default).
- `observer: Callable[[TuningEvent], None] | None` — called live with every event as it happens. None = headless. The same
  events land in `tuning.log` either way.

## 4. What comes back

```python
tuning.gains           # dict[joint name, Gains]: kp, kd (ki 0) — the ONLY thing pidtuna tuned
tuning.before          # dict[joint name, Score]: as-found gains, held-out tapes, under the passed feed-forward
tuning.after           # dict[joint name, Score]: tuned gains, same tapes, same feed-forward
tuning.ideal           # dict[joint name, IdealResult] | None: filled only when the plant knows its truth (a sim) — see §5
tuning.log             # TuningLog
servo.with_gains(tuning.gains[servo.name])   # the caller applies it; returns a new Servo (Arm.with_gains for an arm)
```

- `Gains` is the separate PID-terms data structure (SI at the joint output: N·m/rad, N·m·s/rad; a linear axis N/m, N·s/m;
  `to_moteus()` / `from_moteus()` for board units).
- `TuningLog`: every event in order (`TuningEvent`: stage, joint, kind, label, the gains tried, the tape, the score, the gate
  verdicts and why, wall time) plus the traces. `log.save(dir)` → `events.jsonl` + `traces.npz`; `TuningLog.load(dir)`;
  `log.replay(observer)` re-emits every event in order (the same observer that watched it live); `log.to_html(path)` → one
  self-contained page (inline SVG, numpy only, angles in degrees, linear axes in mm) showing every stage, rung and candidate.
- The CLI writes `gains.json` (schema `pidtuna/gains-1`), the log directory and `report.html` into `--out`.

## 5. The oracle

For a simulated plant whose truth is known, `ideal` holds two numbers per joint:
- **closed-form ideal**: `analytic_controller` on the TRUE model and loop under the same objective — the gains a perfect
  description would give (exact for the 1-DOF cases: mass on a spring, a lever);
- **search ideal**: the best admissible PD a brute-force search finds on the true plant under the same feed-forward and gates — a
  ceiling no tuner can know. Regret = tuned cost / search-ideal cost − 1.

**Amendment 1 (v2.1): "ideal" means ideal under the objective and rules the caller set, evaluated on the truth.** The first
oracle run (pidtuna `531e216`, 4 of 26 cases passing) graded the tuner against gains the objective forbids, so this amendment
redefines the ideal. The thresholds below are unchanged.
- **The closed form uses the truth's own loop.** The true loop carries the plant's real sensor characteristics: its simulated
  velocity noise, encoder count, delay and structural modes. No worst-case proxy is allowed: the lever's closed form used a 0.042 rad/s
  quantization worst case where the sim's noise is 0.003 rad/s.
- **The search ideal keeps only candidates that obey the same rules.** Candidates must pass the tuner's gates, have a damping ratio
  inside the objective's band around `Objective.damping_ratio`, keep a gain margin of at least `Objective.gain_margin` on the true
  loop, and pass every analytic bound (noise, encoder count, structural mode, linear range) on the true loop. It is the best PD the
  rules allow. The closed form is that ideal's analytic prediction; on a one-joint plant whose cost falls as wn rises, the two
  coincide.
- **An arm joint's ideal also passes the coordinated arm check** the tuner applies (every joint moving together), so a back-off the
  arm forces is not counted as regret.
- **The identification regressor carries a position term** wherever the plant has a spring-like force (a linear axis on a spring,
  gravity about a rest pose), so J is not read through the spring.

Acceptance, per morphology, from a description whose model is wrong (inertia ×0.5–2, friction ×0–2, seeded noise): the tuned
kp and kd land within 20 % of the closed-form ideal where one exists, and regret ≤ 0.15. Morphologies: actuator on a lever
(pendulum), linear actuator (mass on a spring), RR arm (2 DOF), XY Cartesian (2 DOF), five-bar (2 DOF), Cartesian gantry
(3 DOF), six-axis arm, robot hands (crab claw 1 DOF, then 2, 3, 6, 9 DOF), conveyor.

## 6. Rules for the lanes

- Core stays numpy-only; MuJoCo stays the `[arm]` extra. `tools/check_public.py` passes (no product names, dates or rig
  provenance in public code comments).
- Failing test first for every behaviour change; changing an old feed-forward assertion is expected — list every test file
  touched in the handoff.
- Lanes never add dependencies or touch `pyproject.toml` / `uv.lock` without the dispatcher.

**Amendment 2 (v2.2): on a multi-joint robot, a joint is not asked to beat perfect knowledge.** It passes the regret bar when its
tuned cost is within 15 % of the search ideal's (as before) *or* within 15 % of the closed form's cost on the true plant. WHY: on
gain-margin-bound fingers the closed form computed from the truth already scores 0.16-0.30 against the search (gallery a6), because
the search sits at the band edge at exactly the gain margin while a tuner must leave room for a J it identifies to about 15 %.
Search regret stays reported beside it. Single-joint cases keep the search bar alone. Thresholds unchanged.

**Amendment 3 (v2.3): the description's guard defaults to no relative gain range.** `Envelope.gain_scale_range` and
`kd_scale_range` default to None: no gain tried is bounded by a multiple of the gains the joint runs now. A tune's climb and its deploy
are held by the analytic bounds of §2 (gain margin with the loop's delay, the velocity-noise budget, one encoder count against the
torque cap, ⅓ of the structural mode, the linear range) on the identified model and the stated loop, and by the live gates (ringing,
chatter, saturation, crossings). A caller may still pass a range, and a range must cite its source beside it: a datasheet value, a
measured limit, or the owner's dated words. WHY: the old default, 0.25-2x the as-found gains, cited nothing; on a real friction-dominated
pendulum whose as-found kd gives ζ 0.24 it held kd under half of what the damping band's floor needs, so a tune delivered nothing (pidtuna
`6882390`). The oracle cases carry no range either; the oracle's search needs none (a candidate that breaks an analytic bound on the
true loop is never played). The thresholds and the oracle definition are unchanged.

**Amendment 4 (v2.4): the envelope's travel and speed are stated, and the torque cap is the servo's datasheet limit.** `Envelope.travel_rad`
and `Envelope.max_speed_rad_s` are required keyword-only fields, finite and above zero: no tape can be planned without them, so a bare
`Envelope()` is refused rather than filled with an invented reach or speed. `Envelope.max_torque_nm` defaults to None, "not stated": every
clamp, gate and bound that reads a torque cap (the sims' clamp and with it the saturation gate, the tapes' easing, the chatter gate's share
of the cap, one encoder count against the cap, the linear range, the oracle's rules and search) reads `Servo.torque_cap_nm`, which is the
servo's datasheet `torque_limit_nm`, or a lower envelope cap where a caller states one with its source beside it. WHY: the old defaults
(0.3 rad, 1 rad/s, 1 N·m) cited nothing, and min(1 N·m, `torque_limit_nm`) silently held any servo rated above 1 N·m that left the field
out to 1 N·m. Every builder in pidtuna states all three, so the 26 oracle cases' tune inputs are byte-identical to pidtuna `e9ec001`'s. The
thresholds and the oracle definition are unchanged.
