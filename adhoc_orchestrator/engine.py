"""Async DAG executor: delegate, decide whether to check, retry, learn."""
import asyncio
from dataclasses import dataclass

import numpy as np

from .tasks import SKILLS, ground_truth, step_inputs


@dataclass(frozen=True)
class Costs:
    reward: float = 30.0   # value of a correct final answer
    call: float = 1.0
    check: float = 0.5
    tpr: float = .95       # P(check passes | answer correct)
    fpr: float = .05       # P(check passes | answer wrong)
    max_attempts: int = 3


class Orchestrator:
    def __init__(self, workers, belief, rng, costs=Costs(), switch=False):
        self.switch = switch   # send a retry to a worker that has not failed this step
        self.workers, self.belief, self.rng, self.costs = workers, belief, rng, costs
        self.trace = []

    def choose(self, s, exclude=()):
        """Worker with the highest believed success on skill s, ties at random."""
        p = np.array([self.belief.p(w, s) for w in range(len(self.workers))])
        if len(exclude) < len(p):
            p[list(exclude)] = -1
        w = int(self.rng.choice(np.flatnonzero(p >= p.max() - 1e-9)))
        return w, float(p[w])

    def worth_checking(self, p):
        """Check if the value of catching and redoing an error beats its price."""
        c = self.costs
        return (1 - p) * (1 - c.fpr) * (c.reward * p - c.call) > c.check

    def check(self, step, inputs, answer):
        correct = answer == step.solve(inputs)
        return bool(self.rng.random() < (self.costs.tpr if correct else self.costs.fpr))

    async def run_step(self, step, pending, spend):
        await asyncio.gather(*(pending[p] for p in step.parents))
        inputs = step_inputs(step, {p: pending[p].result() for p in step.parents})
        if any(v is None for v in inputs):   # an upstream worker gave no usable answer
            return None
        s, failed = SKILLS.index(step.skill), set()
        for attempt in range(1, self.costs.max_attempts + 1):
            w, p = self.choose(s, failed if self.switch else ())
            answer = await self.workers[w].run(step, inputs)
            spend.append(self.costs.call)
            passed = None
            if self.worth_checking(p):
                spend.append(self.costs.check)
                passed = self.check(step, inputs, answer)
                self.belief.update(w, s, passed)
            self.trace.append(dict(step=step.id, skill=step.skill, attempt=attempt,
                                   worker=self.workers[w].name, believed=round(p, 3),
                                   check=passed, answer=answer,
                                   correct=answer == step.solve(inputs)))
            if passed is not False:
                break
            failed.add(w)
        return answer

    async def run(self, steps):
        """Run one workflow. Steps whose parents are done run concurrently."""
        spend, pending = [], {}
        for step in steps:
            pending[step.id] = asyncio.create_task(self.run_step(step, pending, spend))
        await asyncio.gather(*pending.values())
        success = pending[steps[-1].id].result() == ground_truth(steps)
        return success, sum(spend)
