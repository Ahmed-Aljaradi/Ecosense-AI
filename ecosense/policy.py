"""Acquisition policy that receives a sensor read callback."""

from dataclasses import dataclass
import random
from typing import Literal

from .data import COSTS, SENSORS, TOTAL_COST
from .model import EMPTY

Policy = Literal["Full", "Random", "Fixed", "Adaptive"]
POLICIES = ("Full", "Random", "Fixed", "Adaptive")


@dataclass(frozen=True)
class Step:
    sensor: int | None
    values: tuple
    probabilities: tuple
    cost: float

    @property
    def prediction(self):
        return max(range(len(self.probabilities)), key=self.probabilities.__getitem__)

    @property
    def confidence(self):
        return max(self.probabilities)


@dataclass(frozen=True)
class Decision:
    steps: tuple[Step, ...]
    accepted: bool
    reason: str | None

    @property
    def final(self):
        return self.steps[-1]


class Engine:
    def __init__(self, model):
        self.model = model
        self.table = model.table()
        self.fixed_order = sorted(range(len(SENSORS)), key=lambda i: -self.table[EMPTY][1][i])

    def run(self, read, **options):
        steps = []
        for step, reason, accepted in self.events(read, **options):
            steps.append(step)
        return Decision(tuple(steps), accepted, reason)

    def events(self, read, *, policy: Policy = "Adaptive", confidence=.85,
               budget=TOTAL_COST, failed=(), seed=17):
        """Yield the current state before requesting the next sensor read."""
        if policy not in POLICIES:
            raise ValueError(f"Unknown policy: {policy}")
        state = EMPTY
        probabilities, gains = self.table[state]
        step = Step(None, (), probabilities, 0.0)
        remaining = set(range(len(SENSORS))) - set(failed)
        order = self.fixed_order
        if policy == "Random":
            order = random.Random(seed).sample(range(len(SENSORS)), len(SENSORS))

        while True:
            confident = step.sensor is not None and step.confidence >= confidence
            candidates = [i for i in order if i in remaining and step.cost + COSTS[i] <= budget]
            if confident and (policy != "Full" or not candidates):
                yield step, "Confidence threshold reached", True
                return
            if not candidates:
                reason = "Budget exhausted" if remaining else "No more sensors available"
                yield step, reason, False
                return
            yield step, None, False

            sensor = candidates[0]
            if policy == "Adaptive":
                sensor = max(candidates, key=lambda i: gains[i] / COSTS[i])
            values = tuple(read(sensor))
            code = self.model.encode(sensor, values)
            state = state[:sensor] + (code,) + state[sensor + 1:]
            remaining.remove(sensor)
            probabilities, gains = self.table[state]
            step = Step(sensor, values, probabilities, step.cost + COSTS[sensor])
