"""Workflows: small DAGs of steps with checkable integer answers.

Every step is both executable (`solve`) and expressible as text (`prompt`), so
simulated and LLM workers face the same workflow.
"""
from dataclasses import dataclass, field

import numpy as np

SKILLS = ("lookup", "math", "code", "logic")


@dataclass(frozen=True)
class Step:
    id: int
    skill: str
    parents: tuple[int, ...]
    params: dict = field(hash=False)

    def solve(self, inputs):
        x, p = sum(inputs), self.params
        if self.skill == "lookup":
            return p["table"][x % len(p["table"])]
        if self.skill == "math":
            return (p["a"] * x + p["b"]) % 997
        if self.skill == "code":
            total = 0
            for i in range(p["n"]):
                total += (x + i) % p["m"]
            return total
        return sum(1 for v in p["values"] if v > x % 100 and v % 2 == 0)

    def prompt(self, inputs):
        x, p = sum(inputs), self.params
        if self.skill == "lookup":
            rows = "\n".join(f"{i}: {v}" for i, v in enumerate(p["table"]))
            body = f"Table:\n{rows}\nReturn the value in row ({x} mod {len(p['table'])})."
        elif self.skill == "math":
            body = f"Compute ({p['a']} * {x} + {p['b']}) mod 997."
        elif self.skill == "code":
            body = (f"What does this print?\nx = {x}\ntotal = 0\nfor i in range({p['n']}):\n"
                    f"    total += (x + i) % {p['m']}\nprint(total)")
        else:
            body = f"How many numbers in {p['values']} are even and strictly greater than {x % 100}?"
        return body + "\nEnd your reply with the integer answer on its own line."


def make_workflow(rng, n_steps=6, difficulty=1):
    """Random DAG in which every step feeds, directly or not, the last one.

    Difficulty 2 and 3 use longer tables, lists and loops, and larger multipliers.
    """
    size, scale = difficulty ** 2, 10 ** (difficulty - 1)
    parents = [()]
    for i in range(1, n_steps):
        k = min(i, int(rng.integers(1, 3)))
        parents.append(tuple(sorted(int(j) for j in rng.choice(i, k, replace=False))))
    used = {j for ps in parents for j in ps}
    loose = {i for i in range(n_steps - 1) if i not in used}
    parents[-1] = tuple(sorted(set(parents[-1]) | loose))
    steps = []
    for i, ps in enumerate(parents):
        params = {
            "table": [int(v) for v in rng.integers(0, 1000, 12 * size)],
            "a": int(rng.integers(12 * scale, 99 * scale)), "b": int(rng.integers(100, 999)),
            "n": int(rng.integers(4 * size, 9 * size)), "m": int(rng.integers(5, 14)),
            "values": [int(v) for v in rng.integers(0, 100, 12 * size)],
            "seed_input": int(rng.integers(10, 500)),
        }
        steps.append(Step(i, SKILLS[rng.integers(len(SKILLS))], ps, params))
    return steps


def ground_truth(steps):
    out = {}
    for s in steps:
        out[s.id] = s.solve(step_inputs(s, out))
    return out[steps[-1].id]


def step_inputs(step, outputs):
    return [outputs[p] for p in step.parents] or [step.params["seed_input"]]
