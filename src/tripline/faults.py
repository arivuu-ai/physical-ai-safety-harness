"""Sensor fault injectors. Each wraps one named sensor and is seeded per episode."""

from __future__ import annotations

import math
import random
from collections import deque

from .core import Reading


class _Base:
    def __init__(self, sensor: str = "lidar"):
        self.sensor = sensor
        self.rng = random.Random(0)

    def reset(self, rng: random.Random) -> None:
        self.rng = rng

    def apply(self, t: float, reading: Reading) -> Reading:
        return reading


class _Windowed(_Base):
    """Fault that is active in bursts of `duration` seconds, roughly every `every` seconds."""

    def __init__(self, duration: float, every: float = 6.0, sensor: str = "lidar"):
        super().__init__(sensor)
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
    """Sensor returns nothing (NaN, flagged invalid) during each burst."""

    def apply(self, t: float, reading: Reading) -> Reading:
        if self.active(t):
            return Reading(math.nan, reading.stamp, valid=False)
        return reading


class OutOfRange(_Windowed):
    """Sensor reports a physically impossible value, still flagged valid."""

    def __init__(self, value: float, duration: float, every: float = 6.0, sensor: str = "lidar"):
        super().__init__(duration, every, sensor)
        self.value = value

    def apply(self, t: float, reading: Reading) -> Reading:
        if self.active(t):
            return Reading(self.value, reading.stamp, valid=True)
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
    ):
        super().__init__(sensor)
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
        value = reading.value + self.rate * (t - self._onset)
        if self.ceiling is not None:
            value = min(value, self.ceiling)
        if self.floor is not None:
            value = max(value, self.floor)
        return Reading(value, reading.stamp, reading.valid)
