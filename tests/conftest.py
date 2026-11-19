"""Shared fixtures: the lever tuned once under no feed-forward and once under a nominal one, behind a plant that records every
controller it was asked to play. Several test files read the same two tunes (each takes a few seconds)."""

from __future__ import annotations

import pytest

from pidtuna import Objective, PlantModel, tune
from pidtuna.plants.demo_joints import STOP_ALLOCATION_MRAD, demo_joint
from pidtuna.plants.servo_sim import ServoSim

# what a description would say (round numbers, deliberately off the hidden truth: J 0.12, b 0.06, Coulomb 0.6, gravity 4.0)
NOMINAL_LEVER = PlantModel(inertia_kg_m2=0.104, viscous_nm_s_rad=0.05, coulomb_nm=0.5, gravity_sin_nm=3.8, source="CAD + datasheet")


class Recording:
    """A plant that records every controller it is asked to play, then plays it on a ServoSim. It hides the sim's truth (no
    ``truth`` attribute), so a tune behind it gets no oracle."""

    torque_sample_phase = 0.0

    def __init__(self, sim: ServoSim, played: list | None = None):
        self.sim, self.servo = sim, sim.servo
        self.played = played if played is not None else []

    def with_seed(self, seed: int) -> "Recording":
        return Recording(self.sim.with_seed(seed), self.played)

    def run(self, tape, controller):
        self.played.append(controller)
        return self.sim.run(tape, controller)

    def run_many(self, jobs):
        jobs = list(jobs)
        self.played.extend(controller for _, controller in jobs)
        return self.sim.run_many(jobs)


@pytest.fixture(scope="session")
def lever_nominal():
    """(servo, plant, tuning, events seen live, the nominal feed-forward) - behind a ``Recording`` plant."""

    servo, truth = demo_joint("lever")
    plant = Recording(ServoSim(servo, truth))
    feedforward = NOMINAL_LEVER.feedforward()
    events = []
    tuning = tune(servo, plant, Objective(stop_allocation_mrad=STOP_ALLOCATION_MRAD["lever"]), feedforward=feedforward, observer=events.append)
    return servo, plant, tuning, events, feedforward


@pytest.fixture(scope="session")
def lever_none():
    """(servo, plant, tuning) with no feed-forward, on the plain ServoSim (its truth visible: the oracle fills ``ideal``)."""

    servo, truth = demo_joint("lever")
    plant = ServoSim(servo, truth)
    tuning = tune(servo, plant, Objective(stop_allocation_mrad=STOP_ALLOCATION_MRAD["lever"]), feedforward=None)
    return servo, plant, tuning
