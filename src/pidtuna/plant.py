"""Helpers over the ``Plant`` seam."""

from __future__ import annotations

from collections.abc import Sequence

from .types import Controller, Plant, Tape, Trace


def run_many(plant: Plant, jobs: Sequence[tuple[Tape, Controller]]) -> list[Trace]:
    """Play every (tape, controller); a plant that can batch (one hardware session, a process pool) does so."""

    batch = getattr(plant, "run_many", None)
    if callable(batch):
        return list(batch(list(jobs)))
    return [plant.run(tape, controller) for tape, controller in jobs]
