"""``pidtuna``: point it at a servo or an arm, walk away, come back to a proposal.

    pidtuna sim lever --out /tmp/pidtuna-lever        # a simulated demo joint (lever, conveyor, geared, geared_load, qdd, ...)
    pidtuna arm-sim --out /tmp/pidtuna-ur5e           # every joint of a simulated UR5e, then the arm together (needs [arm])

Every run writes ``proposal.json`` (schema pidtuna/proposal-1: board keys to set, host feed-forward, model, before/after on
held-out tapes), ``traces.npz`` and ``log.txt`` into ``--out``. Nothing here writes a board.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from . import config
from .types import Goal


class Tee:
    def __init__(self, path: Path):
        self.handle = path.open("a")

    def __call__(self, line: str) -> None:
        print(line, flush=True)
        self.handle.write(line + "\n")
        self.handle.flush()


def _finish(result, out: Path, log: Tee) -> dict:
    document = config.proposal(result)
    (out / "proposal.json").write_text(json.dumps(document, indent=1) + "\n")
    config.save_traces(out / "traces.npz", {key: list(value) for key, value in result.traces.items()})
    log(f"\n{result.servo.name}: {'CHANGE PROPOSED' if document['changes'] else 'keep the as-found controller'}")
    log(f"  held-out before: stop p90 {result.before.stop_p90_mrad:.3g} mrad, tracking {result.before.tracking_rms_mrad:.3g} mrad")
    log(f"  held-out after:  stop p90 {result.after.stop_p90_mrad:.3g} mrad, tracking {result.after.tracking_rms_mrad:.3g} mrad")
    log(f"  controller: {result.verdict['feedforward']}; board {document['board_set'] or 'unchanged'}")
    for note in result.notes:
        log(f"  note: {note}")
    log(f"  -> {out / 'proposal.json'}")
    return document


def main(argv: Sequence[str] | None = None) -> int:
    from .plants.demo_joints import NAMES

    parser = argparse.ArgumentParser(prog="pidtuna", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    sim = commands.add_parser("sim", help="tune a simulated demo joint")
    sim.add_argument("servo", choices=NAMES)
    sim.add_argument("--guard", default=None, help="gain guard 'low,high' x the as-found gains (default 0.25,2; the conveyor's 0.05,20)")
    sim.add_argument("--out", type=Path, required=True)
    arm = commands.add_parser("arm-sim", help="tune every joint of a simulated UR5e, then prove the arm moving together")
    arm.add_argument("--payload", type=float, default=2.0)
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
        goal = Goal(stop_allocation_mrad=STOP_ALLOCATION_MRAD.get(arguments.servo))
        result = tune(servo, ServoSim(servo, truth), goal, log=log)
        _finish(result, arguments.out, log)
        return 0

    if arguments.command == "arm-sim":
        from .arm import tune_arm
        from .plants.arm_truths import ur5e_arm
        from .plants.mujoco_arm import ArmSim

        arm, truths, path = ur5e_arm(payload_kg=arguments.payload)
        result = tune_arm(ArmSim(arm, truths, mjcf_path=path, payload_kg=arguments.payload), Goal(), log=log)
        document = config.arm_proposal(result)
        (arguments.out / "proposal.json").write_text(json.dumps(document, indent=1) + "\n")
        config.save_traces(arguments.out / "traces.npz", {f"arm-{key}-{name}": trace for key, group in result.traces.items() for name, trace in group.items()})
        for note in result.notes:
            log(f"  note: {note}")
        log(f"  -> {arguments.out / 'proposal.json'}")
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
