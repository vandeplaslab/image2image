"""Undo/redo history for pairs of fiducial point arrays."""

from __future__ import annotations

import numpy as np

PointsState = tuple[np.ndarray, np.ndarray]


def _same(a: PointsState, b: PointsState) -> bool:
    return all(x.shape == y.shape and np.array_equal(x, y, equal_nan=True) for x, y in zip(a, b, strict=False))


class PointsHistory:
    """Keep snapshots of (fixed, moving) points so edits can be undone and redone."""

    def __init__(self, max_size: int = 200) -> None:
        self.max_size = max_size
        self._undo: list[PointsState] = []
        self._redo: list[PointsState] = []
        self._current: PointsState | None = None

    @property
    def can_undo(self) -> bool:
        """Whether there is an earlier state to go back to."""
        return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        """Whether there is an undone state to go forward to."""
        return bool(self._redo)

    def reset(self, state: PointsState | None = None) -> None:
        """Forget every state and start again from `state`."""
        self._undo.clear()
        self._redo.clear()
        self._current = None if state is None else (state[0].copy(), state[1].copy())

    def record(self, state: PointsState, merge: bool = False) -> bool:
        """Store a new state; with `merge`, replace the latest one instead (for follow-up changes such as predictions).

        Returns True when the state differed from the current one.
        """
        state = (state[0].copy(), state[1].copy())
        if self._current is not None and _same(state, self._current):
            return False
        if self._current is not None and not merge:
            self._undo.append(self._current)
            del self._undo[: -self.max_size]
        self._current = state
        self._redo.clear()
        return True

    def undo(self) -> PointsState | None:
        """Go back one state and return it, or None when there is nothing to undo."""
        if not self._undo or self._current is None:
            return None
        self._redo.append(self._current)
        self._current = self._undo.pop()
        return self._current

    def redo(self) -> PointsState | None:
        """Go forward one state and return it, or None when there is nothing to redo."""
        if not self._redo or self._current is None:
            return None
        self._undo.append(self._current)
        self._current = self._redo.pop()
        return self._current
