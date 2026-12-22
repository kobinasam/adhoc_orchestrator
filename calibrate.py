"""Step 2. Rerun the simulation with measured skills in place of invented ones. No API calls.

Each session draws the workers' skills and repeat rate from what the measurements
support, so few measurements give wide results.

python calibrate.py results/measure_muse-spark-1.3_d1_s0.jsonl
"""
import argparse
import asyncio
import json

import numpy as np

from adhoc_orchestrator.beliefs import Fixed, make_belief
from adhoc_orchestrator.engine import Costs, Orchestrator
from adhoc_orchestrator.llm import read_jsonl
from adhoc_orchestrator.tasks import SKILLS, make_workflow
from adhoc_orchestrator.workers import TRAIN_TYPES, SimWorker


def ci(x):
    return 1.96 * np.std(x, ddof=1) / np.sqrt(len(x))


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("measurements")
    ap.add_argument("--roster", default="rosters/example.json")
    ap.add_argument("--sessions", type=int, default=1000)
    ap.add_argument("--workflows", type=int, default=10)
    a = ap.parse_args()
    with open(a.roster) as f:
        roster = json.load(f)
    systems = {w["name"]: w["system"] for w in roster}
    rows = [r for r in read_jsonl(a.measurements) if systems.get(r["worker"]) == r["system"]]
    if len({r["model"] for r in rows if r["worker"] == roster[0]["name"]}) != 1:
        raise SystemExit("Expected measurements of this roster on one model. Run measure.py first.")
    first = [r for r in rows if r["attempt"] == 1]
    second = [r for r in rows if r["attempt"] == 2]
    hits, misses = np.zeros((len(roster), 4)), np.zeros((len(roster), 4))
    for i, w in enumerate(roster):
        for j, s in enumerate(SKILLS):
            got = [r["correct"] for r in first if r["worker"] == w["name"] and r["skill"] == s]
            hits[i, j], misses[i, j] = sum(got), len(got) - sum(got)
    if (hits + misses).min() == 0:
        raise SystemExit("Some workers have no measurements on some skills. Finish measure.py.")
    same = sum(r["repeated"] for r in second)
    print(f"{len(first)} first attempts, {same}/{len(second)} mistakes repeated")

    c, cards = Costs(), np.array([w["card"] for w in roster])
    methods = [(b, s) for b in ("cards", "flat", "library", "hybrid", "oracle") for s in (False, True)]
    net, win = {}, {}
    for belief, switch in methods:
        scores = []
        for seed in range(a.sessions):
            rng = np.random.default_rng([seed, 5])
            skill = rng.beta(hits + 1, misses + 1)
            repeat = rng.beta(same + 1, len(second) - same + 1)
            flows = [make_workflow(rng) for _ in range(a.workflows)]
            team = [SimWorker(w["name"], skill[i], cards[i],
                              np.random.default_rng([seed, 6, i]), repeat)
                    for i, w in enumerate(roster)]
            b = Fixed(skill) if belief == "oracle" else make_belief(belief, cards, TRAIN_TYPES, c)
            orch = Orchestrator(team, b, np.random.default_rng([seed, 7]), c, switch)
            out = [await orch.run(steps) for steps in flows]
            scores.append((np.mean([ok for ok, _ in out]),
                           np.mean([c.reward * ok - cost for ok, cost in out])))
        win[belief, switch], net[belief, switch] = np.array(scores).T
    print(f"\n{'belief':9}{'retry':>8}{'success':>9}{'net':>8}{'switch - same':>15}{'±95%':>7}")
    for m in methods:
        line = f"{m[0]:9}{'switch' if m[1] else 'same':>8}{win[m].mean():9.3f}{net[m].mean():8.2f}"
        if m[1]:
            d = net[m] - net[m[0], False]
            line += f"{d.mean():15.2f}{ci(d):7.2f}"
        print(line)


if __name__ == "__main__":
    asyncio.run(main())
