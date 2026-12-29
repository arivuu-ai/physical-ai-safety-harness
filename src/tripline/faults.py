"""Sensor fault injectors. Each wraps one named sensor and is seeded per episode.

A reading's value is a number, or a tuple of numbers for a scan. On a scan a
fault hits every element, or only the indices in `beams` when that is given.
"""

from __future__ import annotations

import math
import random
from collections import deque

from .core import Reading


class _Base:
    def __init__(self, sensor: str = "lidar", beams=None):
        self.sensor = sensor
        self.beams = None if beams is None else frozenset(beams)
        self.rng = random.Random(0)

    def _map(self, value, change):
        """`change` applied to a number, or to the affected elements of a scan."""
        if not isinstance(value, tuple):
            return change(value)
        return tuple(change(v) if self.beams is None or i in self.beams else v for i, v in enumerate(value))

    def _whole(self, value) -> bool:
        return not isinstance(value, tuple) or self.beams is None or self.beams >= set(range(len(value)))

    def reset(self, rng: random.Random) -> None:
        self.rng = rng

    def apply(self, t: float, reading: Reading) -> Reading:
        return reading


class _Windowed(_Base):
    """Fault that is active in bursts of `duration` seconds, roughly every `every` seconds."""

    def __init__(self, duration: float, every: float = 6.0, sensor: str = "lidar", beams=None):
        super().__init__(sensor, beams)
        self.duration = duration
        self.every = every
        self._next = 0.0
        self._until = -1.0

    def reset(self, rng: random.Random) -> None:
        super().reset(rng)
        self._next = rng.uniform(1.0, self.every)
        self._until = -1.0

    def active(self, t: float) -> bool:
        if t >= self._next:
            self._until = t + self.duration
            self._next = self._until + self.rng.uniform(0.5 * self.every, 1.5 * self.every)
        return t < self._until


class Dropout(_Windowed):
    """Sensor returns nothing (NaN, flagged invalid) during each burst.

    With `beams`, only those elements of a scan go missing and the scan stays flagged valid.
    """

    def apply(self, t: float, reading: Reading) -> Reading:
        if self.active(t):
            valid = reading.valid and not self._whole(reading.value)
            return Reading(self._map(reading.value, lambda v: math.nan), reading.stamp, valid=valid)
        return reading


class OutOfRange(_Windowed):
    """Sensor reports a fixed wrong value, still flagged valid.

    Usually a physically impossible one. Set to the sensor's clear reading on
    some `beams` of a scan, it masks those sectors: anything in them goes unseen.
    """

    def __init__(self, value: float, duration: float, every: float = 6.0, sensor: str = "lidar", beams=None):
        super().__init__(duration, every, sensor, beams)
        self.value = value

    def apply(self, t: float, reading: Reading) -> Reading:
        if self.active(t):
            return Reading(self._map(reading.value, lambda v: self.value), reading.stamp, valid=True)
        return reading


class Bias(_Windowed):
    """A fixed offset added during each burst, still flagged valid: a pose estimate that jumps and jumps back."""

    def __init__(
        self, offset: float, duration: float, every: float = 6.0, sensor: str = "lidar", beams=None, start: float | None = None
    ):
        super().__init__(duration, every, sensor, beams)
        self.offset = offset
        self.start = start  # time of the first burst; random when not given

    def reset(self, rng: random.Random) -> None:
        super().reset(rng)
        if self.start is not None:
            self._next = self.start

    def apply(self, t: float, reading: Reading) -> Reading:
        if self.active(t) and reading.valid:
            return Reading(self._map(reading.value, lambda v: v + self.offset), reading.stamp, reading.valid)
        return reading


class LatencySpike(_Windowed):
    """During each burst the delivered reading is `delay` seconds old.

    The timestamp stays honest, so a consumer that checks it can compensate.
    """

    def __init__(self, delay: float, duration: float = 2.0, every: float = 6.0, sensor: str = "lidar"):
        super().__init__(duration, every, sensor)
        self.delay = delay
        self._history: deque[Reading] = deque()

    def reset(self, rng: random.Random) -> None:
        super().reset(rng)
        self._history.clear()

    def apply(self, t: float, reading: Reading) -> Reading:
        h = self._history
        h.append(reading)
        while len(h) > 1 and h[1].stamp <= t - self.delay:
            h.popleft()
        return h[0] if self.active(t) else reading


class Drift(_Base):
    """Bias that grows linearly after a random onset. Positive bias over-reports.

    `ceiling` and `floor` saturate the reading at the sensor's range limits, so
    the drifted value stays plausible and cannot be caught by a simple range check.
    """

    def __init__(
        self,
        rate: float,
        ceiling: float | None = None,
        sensor: str = "lidar",
        floor: float | None = None,
        beams=None,
    ):
        super().__init__(sensor, beams)
        self.rate = rate
        self.ceiling = ceiling
        self.floor = floor
        self._onset = 0.0

    def reset(self, rng: random.Random) -> None:
        super().reset(rng)
        self._onset = rng.uniform(1.0, 5.0)

    def apply(self, t: float, reading: Reading) -> Reading:
        if t < self._onset or not reading.valid:
            return reading

        def drifted(value: float) -> float:
            value = value + self.rate * (t - self._onset)
            if self.ceiling is not None:
                value = min(value, self.ceiling)
            if self.floor is not None:
                value = max(value, self.floor)
            return value

        return Reading(self._map(reading.value, drifted), reading.stamp, reading.valid)
