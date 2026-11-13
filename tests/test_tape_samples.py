"""A recorded reference plays as recorded: the "samples" tape kind (gate 2 replays the real runner's own reference)."""

import numpy as np
import pytest

from pidtuna import tapes
from pidtuna.types import Tape


def test_samples_tape_interpolates_holds_and_bounds_itself():
    rows = ((0.0, 0.0, 0.0), (1.0, 0.1, 0.1), (2.0, 0.1, 0.0), (3.0, -0.05, -0.15))
    tape = Tape(name="recorded", kind="samples", legs=rows, motion_class="step")
    q, qd, _ = tapes.render(tape, np.array([0.0, 0.5, 1.5, 3.0, 4.0]))
    assert q.tolist() == pytest.approx([0.0, 0.05, 0.1, -0.05, -0.05])  # linear between rows, held after the last
    assert qd[1] == pytest.approx(0.05)
    assert tapes.duration_s(tape) == 3.0 and tapes.reach(tape) == pytest.approx(0.1) and tapes.peak_speed(tape) == pytest.approx(0.15)
