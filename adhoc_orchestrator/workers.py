"""Workers the orchestrator can delegate to. It sees only `name` and `card`."""
from dataclasses import dataclass, field

import numpy as np

from .tasks import SKILLS

# Skill = probability of a correct answer, in the order of tasks.SKILLS.
TRAIN_TYPES = np.array([
    [.95, .45, .45, .45], [.45, .95, .45, .45],   # one-skill specialists
    [.45, .45, .95, .45], [.45, .45, .45, .95],
    [.75, .75, .75, .75], [.40, .40, .40, .40],   # generalist, weak
])
HELDOUT_TYPES = np.array([
    [.92, .92, .30, .30], [.30, .30, .92, .92],   # two-skill workers
    [.25, .85, .85, .85], [.85, .85, .85, .25],   # good except for one hole
    [.92, .30, .92, .30], [.15, .15, .15, .15],   # another pair, broken
])


@dataclass
class SimWorker:
    name: str
    skill: np.ndarray
    card: np.ndarray
    rng: np.random.Generator
    repeat: float = 0.0    # chance of repeating a wrong answer when asked again
    mistakes: dict = field(default_factory=dict)

    async def run(self, step, inputs):
        answer = step.solve(inputs)
        key = (id(step), tuple(inputs))
        if key in self.mistakes and self.rng.random() < self.repeat:
            return self.mistakes[key]
        if self.rng.random() < self.skill[SKILLS.index(step.skill)]:
            return answer
        wrong = answer + int(self.rng.integers(1, 50))
        if self.repeat:
            self.mistakes[key] = wrong
        return wrong


def make_team(rng, types, size=4, jitter=.04):
    """Sample a team. Cards overclaim: each closes a random share of the gap to 1."""
    team = []
    for i in range(size):
        skill = np.clip(types[rng.integers(len(types))] + rng.normal(0, jitter, 4), .02, .98)
        card = skill + (1 - skill) * rng.random(4)
        team.append(SimWorker(f"w{i}", skill, card, np.random.default_rng(rng.integers(2**32))))
    return team
