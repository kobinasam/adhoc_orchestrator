"""Watch the orchestrator work with LLM workers on a few workflows. Makes API calls.

python run_llm.py --workflows 1
"""
import argparse
import asyncio
import json

import numpy as np

from adhoc_orchestrator.beliefs import make_belief
from adhoc_orchestrator.engine import Costs, Orchestrator
from adhoc_orchestrator.llm import BudgetReached, add_args, load_team
from adhoc_orchestrator.tasks import make_workflow
from adhoc_orchestrator.workers import TRAIN_TYPES


async def main():
    ap = argparse.ArgumentParser()
    add_args(ap)
    ap.add_argument("--belief", choices=["cards", "flat", "library", "hybrid"], default="hybrid")
    ap.add_argument("--switch", action="store_true", help="retry with a different worker")
    ap.add_argument("--workflows", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    team, meter = load_team(a)
    c = Costs()
    belief = make_belief(a.belief, [w.card for w in team], TRAIN_TYPES, c)
    orch = Orchestrator(team, belief, np.random.default_rng([a.seed, 1]), c, a.switch)
    rng, wins, done = np.random.default_rng([a.seed, 0]), 0, 0
    with open("trace.jsonl", "w") as f:
        for i in range(a.workflows):
            orch.trace.clear()
            try:
                ok, cost = await orch.run(make_workflow(rng, difficulty=a.difficulty))
            except BudgetReached:
                print("Spending cap reached. Raise --max-usd to go further.")
                break
            wins, done = wins + ok, done + 1
            print(f"workflow {i}: {'correct' if ok else 'wrong'}, cost {cost}")
            for row in orch.trace:
                f.write(json.dumps(dict(workflow=i, **row)) + "\n")
    print(f"{wins}/{done} correct. Trace in trace.jsonl. {meter}")


if __name__ == "__main__":
    asyncio.run(main())
