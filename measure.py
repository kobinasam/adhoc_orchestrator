"""Step 1. Give every worker the same questions and record who gets what right.

A wrong answer is asked once more, to see whether the worker repeats its mistake.
Results are saved as they arrive, so rerunning the same command resumes.

python measure.py --per-skill 2       # try it: 32 calls plus repeats
python measure.py --per-skill 50      # full run: 800 calls plus repeats
"""
import argparse
import asyncio
import json
import os
from collections import Counter

import numpy as np

from adhoc_orchestrator.llm import BudgetReached, add_args, load_team, read_jsonl
from adhoc_orchestrator.tasks import SKILLS, make_workflow


def questions(per_skill, difficulty, seed):
    """The same list for every worker. A larger per_skill extends a smaller one."""
    rng, found = np.random.default_rng([seed, 2]), {s: [] for s in SKILLS}
    while min(map(len, found.values())) < per_skill:
        for step in make_workflow(rng, difficulty=difficulty):
            found[step.skill].append((step, [int(rng.integers(10, 1000))]))
    return [(f"{s}-{i}", *found[s][i]) for s in SKILLS for i in range(per_skill)]


def wilson(k, n, z=1.96):
    """95% interval for a success rate. Behaves near 0 and 1, unlike p +/- 2 se."""
    p, d = k / n, 1 + z * z / n
    mid, half = p + z * z / (2 * n), z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (mid - half) / d, (mid + half) / d


def report(rows):
    names = sorted({r["worker"] for r in rows})
    first = [r for r in rows if r["attempt"] == 1]
    print("\nSuccess on the first attempt, with 95% interval")
    print(f"{'worker':10}" + "".join(f"{s:>22}" for s in SKILLS))
    for w in names:
        line = f"{w:10}"
        for s in SKILLS:
            hits = [r["correct"] for r in first if r["worker"] == w and r["skill"] == s]
            if hits:
                lo, hi = wilson(sum(hits), len(hits))
                line += f"{np.mean(hits):>9.0%} [{lo:.0%}, {hi:.0%}]".rjust(22)
            else:
                line += f"{'-':>22}"
        print(line)
    second = [r for r in rows if r["attempt"] == 2]
    if second:
        n = len(second)
        same = sum(r["repeated"] for r in second)
        fixed = sum(r["correct"] for r in second)
        lo, hi = wilson(same, n)
        print(f"\nAsked again after a mistake ({n} times): same wrong answer {same / n:.0%} "
              f"[{lo:.0%}, {hi:.0%}], corrected {fixed / n:.0%}")
        print("Mistakes by worker:", dict(Counter(r["worker"] for r in second)))
    else:
        print("\nNo wrong answers have been asked again yet.")
    if first and np.mean([r["correct"] for r in first]) > .97:
        print("\nNearly everything is right, so there is little to learn about the workers.\n"
              "Try --difficulty 2 or 3, or a smaller model.")


async def main():
    ap = argparse.ArgumentParser()
    add_args(ap)
    ap.add_argument("--per-skill", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", help="default: results/measure_<model>_d<difficulty>_s<seed>.jsonl")
    a = ap.parse_args()
    team, meter = load_team(a)
    label = team[0].model.replace("/", "-")
    path = a.out or f"results/measure_{label}_d{a.difficulty}_s{a.seed}.jsonl"
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    # The prompt and model are part of the key, so an edited worker is measured afresh.
    current = {(w.name, w.model, w.system) for w in team}
    saved = {(r["worker"], r["model"], r["system"], r["item"], r["attempt"]): r
             for r in read_jsonl(path)}

    with open(path, "a") as f:
        async def ask(w, item, step, inputs, attempt, earlier=None):
            key = (w.name, w.model, w.system, item, attempt)
            if key not in saved:
                answer = await w.run(step, inputs)
                truth = step.solve(inputs)
                saved[key] = dict(worker=w.name, model=w.model, system=w.system, item=item,
                                  skill=step.skill, attempt=attempt, answer=answer, truth=truth,
                                  correct=answer == truth,
                                  repeated=attempt == 2 and answer == earlier)
                f.write(json.dumps(saved[key]) + "\n")
                f.flush()
            return saved[key]

        async def one(w, item, step, inputs):
            row = await ask(w, item, step, inputs, 1)
            if not row["correct"]:
                await ask(w, item, step, inputs, 2, row["answer"])

        jobs = [one(w, *q) for q in questions(a.per_skill, a.difficulty, a.seed) for w in team]
        outcomes = await asyncio.gather(*jobs, return_exceptions=True)
    errors = [o for o in outcomes if isinstance(o, Exception)]
    report([r for r in saved.values() if (r["worker"], r["model"], r["system"]) in current])
    print(f"\nThis run: {meter}\nSaved to {path}")
    if any(isinstance(e, BudgetReached) for e in errors):
        print("Spending cap reached. Rerun with a higher --max-usd to continue.")
    other = [e for e in errors if not isinstance(e, BudgetReached)]
    if other:
        print(f"{len(other)} questions failed, first error: {other[0]!r}\nRerun to retry them.")


if __name__ == "__main__":
    asyncio.run(main())
