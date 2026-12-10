"""Event histories for point-process models."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class EventHistory:
    """Marked event times on ``n_streams`` streams.

    Events with ``time <= t0`` are *history* (conditioned on, not modelled);
    events with ``time > t0`` are the observed or simulated part. Times are
    sorted; ties are allowed.
    """

    times: np.ndarray
    streams: np.ndarray
    n_streams: int
    t0: float = 0.0
    _check: bool = field(default=True, repr=False, compare=False)

    def __post_init__(self):
        t = np.asarray(self.times, dtype=float).ravel()
        s = np.asarray(self.streams, dtype=np.int64).ravel()
        object.__setattr__(self, "times", t)
        object.__setattr__(self, "streams", s)
        if not self._check:
            return
        if t.shape != s.shape:
            raise ValueError("times and streams must have the same length")
        if self.n_streams < 1:
            raise ValueError("n_streams must be >= 1")
        if t.size:
            if not np.all(np.isfinite(t)):
                raise ValueError("event times must be finite")
            if np.any(np.diff(t) < 0):
                raise ValueError("event times must be sorted")
            if s.min() < 0 or s.max() >= self.n_streams:
                raise ValueError(f"streams must lie in 0..{self.n_streams - 1}")
        if not np.isfinite(self.t0):
            raise ValueError("t0 must be finite")

    @classmethod
    def empty(cls, n_streams: int, t0: float = 0.0) -> "EventHistory":
        return cls(np.empty(0), np.empty(0, dtype=np.int64), n_streams, t0)

    @property
    def n_history(self) -> int:
        """Number of events at or before ``t0``."""
        return int(np.searchsorted(self.times, self.t0, side="right"))

    def history(self) -> "EventHistory":
        k = self.n_history
        return EventHistory(self.times[:k], self.streams[:k], self.n_streams, self.t0, _check=False)

    def observed(self) -> tuple[np.ndarray, np.ndarray]:
        """``(times, streams)`` of the events after ``t0``."""
        k = self.n_history
        return self.times[k:], self.streams[k:]

    def counts(self, observed_only: bool = True) -> np.ndarray:
        s = self.observed()[1] if observed_only else self.streams
        return np.bincount(s, minlength=self.n_streams)

    def __len__(self) -> int:
        return self.times.size
