"""``pidtuna``: point it at a servo or an arm, walk away, come back to tuned PD gains, the log of how they were found, and a report.

    pidtuna sim lever --out /tmp/pidtuna-lever        # a simulated demo joint (lever, conveyor)
    pidtuna arm-sim --out /tmp/pidtuna-ur5e           # every joint of a simulated UR5e, then the arm together (needs [arm])

Every run writes into ``--out``: ``gains.json`` (schema pidtuna/gains-1: the PD terms and board keys per joint, before/after on
held-out tapes, the oracle), ``log/`` (``events.jsonl`` + ``traces.npz``: ``TuningLog.load`` replays it), ``report.html`` (one
self-contained page) and ``log.txt``. The feed-forward is the description's own (``Servo.feedforward``), held fixed. Nothing here
writes a board.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from . import config
from .types import Objective


class Tee:
    def __init__(self, path: Path):
        self.handle = path.open("a")

    def __call__(self, line: str) -> None:
        print(line, flush=True)
        self.handle.write(line + "\n")
        self.handle.flush()


def _finish(tuning, robot, out: Path, log: Tee, *, title: str) -> dict:
    """Write gains.json, the log directory and report.html; print the verdict per joint."""

    document = config.gains_document(tuning, robot)
    (out / "gains.json").write_text(json.dumps(document, indent=1) + "\n")
    tuning.log.save(out / "log")
    tuning.log.to_html(out / "report.html", title=title)
    for name, joint in document["joints"].items():
        before, after = tuning.before[name], tuning.after[name]
        log(f"\n{name}: {'CHANGE PROPOSED' if joint['changes'] else 'keep the as-found gains'}; board {joint['board_set'] or 'unchanged'}")
        log(f"  held-out before: stop p90 {before.stop_p90_mrad:.3g} mrad, tracking {before.tracking_rms_mrad:.3g} mrad")
        log(f"  held-out after:  stop p90 {after.stop_p90_mrad:.3g} mrad, tracking {after.tracking_rms_mrad:.3g} mrad")
        ideal = (tuning.ideal or {}).get(name)
        if ideal is not None:
            graded = f"ungraded, {ideal.ungraded}" if ideal.ungraded else f"search ideal kp {ideal.search.kp:.4g} kd {ideal.search.kd:.4g}, regret {ideal.regret:.3g}"
            log(f"  oracle: {graded}" + (f"; closed form kp {ideal.closed_form.kp:.4g} kd {ideal.closed_form.kd:.4g}" if ideal.closed_form is not None else ""))
    for note in tuning.notes:
        log(f"  note: {note}")
    log(f"  -> {out / 'gains.json'}, {out / 'log'}, {out / 'report.html'}")
    return document


def main(argv: Sequence[str] | None = None) -> int:
    from .plants.demo_joints import NAMES

    parser = argparse.ArgumentParser(prog="pidtuna", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    sim = commands.add_parser("sim", help="tune a simulated demo joint")
    sim.add_argument("servo", choices=NAMES)
    sim.add_argument("--guard", default=None, help="a gain range 'low,high' x the as-found gains, for a cited limit (default: none - the analytic "
                     "bounds and the live gates hold the tune)")
    sim.add_argument("--no-oracle", action="store_true", help="skip the oracle's brute-force search (tuning.ideal)")
    sim.add_argument("--out", type=Path, required=True)
    arm = commands.add_parser("arm-sim", help="tune every joint of a simulated UR5e, then prove the arm moving together")
    arm.add_argument("--payload", type=float, default=2.0)
    arm.add_argument("--no-oracle", action="store_true", help="skip the oracle's brute-force search (tuning.ideal)")
    arm.add_argument("--out", type=Path, required=True)
    arguments = parser.parse_args(argv)
    arguments.out.mkdir(parents=True, exist_ok=True)
    log = Tee(arguments.out / "log.txt")

    if arguments.command == "sim":
        from .plants.demo_joints import STOP_ALLOCATION_MRAD, demo_joint
        from .plants.servo_sim import ServoSim
        from .tune import tune

        guard = tuple(float(value) for value in arguments.guard.split(",")) if arguments.guard else None
        servo, truth = demo_joint(arguments.servo, gain_scale_range=guard)
        objective = Objective(stop_allocation_mrad=STOP_ALLOCATION_MRAD.get(arguments.servo))
        tuning = tune(servo, ServoSim(servo, truth), objective, log=log, oracle=not arguments.no_oracle)
        _finish(tuning, servo, arguments.out, log, title=f"pidtuna: {servo.name}")
        return 0

    if arguments.command == "arm-sim":
        from .arm import tune_arm
        from .plants.arm_truths import ur5e_arm
        from .plants.mujoco_arm import ArmSim

        robot, truths, path = ur5e_arm(payload_kg=arguments.payload)
        tuning = tune_arm(ArmSim(robot, truths, mjcf_path=path, payload_kg=arguments.payload), Objective(), log=log, oracle=not arguments.no_oracle)
        _finish(tuning, robot, arguments.out, log, title=f"pidtuna: {robot.name}")
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
