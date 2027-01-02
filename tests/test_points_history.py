"""Tests for the fiducial undo/redo history."""

from __future__ import annotations

import numpy as np

from image2image.utils.points_history import PointsHistory


def _state(*n: int) -> tuple[np.ndarray, np.ndarray]:
    return np.arange(n[0] * 2, dtype=float).reshape(-1, 2), np.arange(n[1] * 2, dtype=float).reshape(-1, 2)


def test_undo_redo_walks_through_states() -> None:
    history = PointsHistory()
    history.reset(_state(0, 0))
    history.record(_state(1, 0))
    history.record(_state(1, 1))
    assert history.undo()[0].shape == (1, 2)
    assert history.undo()[0].shape == (0, 2)
    assert history.undo() is None
    assert history.redo()[0].shape == (1, 2)
    history.record(_state(2, 0))  # a new edit drops the redo branch
    assert not history.can_redo


def test_identical_state_is_not_recorded_and_merge_replaces_latest() -> None:
    history = PointsHistory()
    history.reset(_state(0, 0))
    assert not history.record(_state(0, 0))
    history.record(_state(1, 0))
    history.record(_state(1, 1), merge=True)  # e.g. the predicted point
    state = history.undo()
    assert state[0].shape == (0, 2) and state[1].shape == (0, 2)


def test_history_is_bounded() -> None:
    history = PointsHistory(max_size=3)
    history.reset(_state(0, 0))
    for n in range(1, 10):
        history.record(_state(n, 0))
    steps = 0
    while history.undo() is not None:
        steps += 1
    assert steps == 3
