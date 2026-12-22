"""Compare beliefs on simulated teams. `python experiments.py --sessions 1000`"""
import argparse
import asyncio
import json

import numpy as np

from adhoc_orchestrator.beliefs import Fixed, make_belief
from adhoc_orchestrator.engine import Costs, Orchestrator
from adhoc_orchestrator.tasks import make_workflow
from adhoc_orchestrator.workers import HELDOUT_TYPES, TRAIN_TYPES, make_team

METHODS = ("cards", "flat", "library", "hybrid", "oracle")


def belief_for(method, team, c):
    if method == "oracle":
        return Fixed([w.skill for w in team])
    return make_belief(method, [w.card for w in team], TRAIN_TYPES, c)


async def session(method, condition, seed, n_workflows):
    """One team, many workflows. Teams and workflows are identical across methods."""
    c = Costs()
    rng = np.random.default_rng([seed, 0])
    team = make_team(rng, HELDOUT_TYPES if condition == "heldout" else TRAIN_TYPES)
    flows = [make_workflow(rng) for _ in range(n_workflows)]
    newcomer = make_team(rng, HELDOUT_TYPES, size=1)[0]
    orch = Orchestrator(team, belief_for(method, team, c), np.random.default_rng([seed, 1]), c)
    rows = []
    for i, steps in enumerate(flows):
        if condition == "swap" and i == n_workflows // 2:
            # The best worker is silently replaced. Same name, new behaviour.
            best = int(np.argmax([w.skill.mean() for w in team]))
            team[best] = newcomer
            if method == "oracle":
                orch.belief = belief_for(method, team, c)
        ok, spent = await orch.run(steps)
        rows.append((ok, spent, c.reward * ok - spent))
    return rows


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", type=int, default=1000)
    ap.add_argument("--workflows", type=int, default=10)
    ap.add_argument("--seed", type=int, default=10_000)
    ap.add_argument("--out", default="results.json")
    a = ap.parse_args()
    results = {}
    for cond in ("known", "heldout", "swap"):
        data = {m: np.array([await session(m, cond, a.seed + k, a.workflows)
                             for k in range(a.sessions)], float) for m in METHODS}
        print(f"\n{cond}\n{'method':9}{'success':>9}{'cost':>8}{'net':>8}{'±95%':>7}"
              f"{'net - flat':>12}{'±95%':>7}")
        for m, d in data.items():
            net = d[:, :, 2].mean(1)
            diff = net - data["flat"][:, :, 2].mean(1)
            ci = lambda x: 1.96 * x.std(ddof=1) / np.sqrt(len(x))
            r = dict(success=d[:, :, 0].mean(), cost=d[:, :, 1].mean(), net=net.mean(),
                     net_ci=ci(net), vs_flat=diff.mean(), vs_flat_ci=ci(diff),
                     success_by_workflow=d[:, :, 0].mean(0).round(4).tolist())
            results[f"{cond}/{m}"] = r
            print(f"{m:9}{r['success']:9.3f}{r['cost']:8.2f}{r['net']:8.2f}{r['net_ci']:7.2f}"
                  f"{r['vs_flat']:12.2f}{r['vs_flat_ci']:7.2f}")
    with open(a.out, "w") as f:
        json.dump(dict(args=vars(a), results=results), f, indent=1)


if __name__ == "__main__":
    asyncio.run(main())
