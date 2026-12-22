"""Step 3. Compare methods with real LLM workers on identical workflows. Makes API calls.

Methods are beliefs, with '+switch' to retry with a different worker. Finished
sessions are saved, so rerunning the same command resumes.

python compare_live.py --sessions 1 --workflows 3       # try it
python compare_live.py --sessions 10 --workflows 10 --max-usd 40
"""
import argparse
import asyncio
import json
import os

import numpy as np

from adhoc_orchestrator.beliefs import make_belief
from adhoc_orchestrator.engine import Costs, Orchestrator
from adhoc_orchestrator.llm import BudgetReached, add_args, load_team, read_jsonl
from adhoc_orchestrator.tasks import make_workflow
from adhoc_orchestrator.workers import TRAIN_TYPES


def report(rows, methods):
    by = {m: {r["session"]: r for r in rows if r["method"] == m} for m in methods}
    shared = sorted(set.intersection(*(set(v) for v in by.values())))
    if not shared:
        print("No session is finished for every method yet.")
        return
    print(f"\n{len(shared)} sessions finished by every method")
    print(f"{'method':16}{'success':>9}{'net':>8}{'net - ' + methods[0]:>16}{'95% interval':>18}")
    rng = np.random.default_rng(0)
    base = np.array([np.mean(by[methods[0]][s]["net"]) for s in shared])
    for m in methods:
        net = np.array([np.mean(by[m][s]["net"]) for s in shared])
        ok = np.mean([np.mean(by[m][s]["success"]) for s in shared])
        line = f"{m:16}{ok:9.3f}{net.mean():8.2f}"
        if m != methods[0]:
            d = net - base
            line += f"{d.mean():16.2f}"
            if len(d) >= 5:   # resample whole sessions, since workflows in one share a belief
                boot = rng.choice(d, (10_000, len(d))).mean(1)
                lo, hi = np.percentile(boot, [2.5, 97.5])
                line += f"[{lo:.2f}, {hi:.2f}]".rjust(18)
            else:
                line += f"{'needs 5 sessions':>18}"
        print(line)


async def main():
    ap = argparse.ArgumentParser()
    add_args(ap)
    ap.add_argument("--methods", nargs="+", default=["cards", "flat", "hybrid", "hybrid+switch"])
    ap.add_argument("--sessions", type=int, default=5)
    ap.add_argument("--workflows", type=int, default=10)
    ap.add_argument("--seed", type=int, default=500)
    ap.add_argument("--out", help="default: results/live_<model>_d<difficulty>_w<workflows>.jsonl")
    a = ap.parse_args()
    known = {b + s for b in ("cards", "flat", "library", "hybrid") for s in ("", "+switch")}
    if set(a.methods) - known:
        ap.error(f"unknown methods {sorted(set(a.methods) - known)}, choose from {sorted(known)}")
    team, meter = load_team(a)
    label = team[0].model.replace("/", "-")
    path = a.out or f"results/live_{label}_d{a.difficulty}_w{a.workflows}.jsonl"
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    roster = [[w.name, w.model, w.system, w.card.tolist()] for w in team]
    rows = [r for r in read_jsonl(path) if r["roster"] == roster]
    done, c = {(r["method"], r["session"]) for r in rows}, Costs()

    with open(path, "a") as f:
        async def session(method, seed):
            belief, _, switch = method.partition("+")
            rng = np.random.default_rng([seed, 0])
            orch = Orchestrator(team, make_belief(belief, [w.card for w in team], TRAIN_TYPES, c),
                                np.random.default_rng([seed, 1]), c, bool(switch))
            out = [await orch.run(make_workflow(rng, difficulty=a.difficulty))
                   for _ in range(a.workflows)]
            row = dict(method=method, session=seed, success=[bool(ok) for ok, _ in out],
                       net=[c.reward * ok - cost for ok, cost in out], trace=orch.trace,
                       roster=roster)
            rows.append(row)
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(f"session {seed} {method}: {sum(row['success'])}/{a.workflows} correct, "
                  f"about ${meter.usd:.2f} so far")

        # One seed at a time across all methods, so a capped run stays balanced.
        for seed in range(a.seed, a.seed + a.sessions):
            todo = [session(m, seed) for m in a.methods if (m, seed) not in done]
            errors = [e for e in await asyncio.gather(*todo, return_exceptions=True)
                      if isinstance(e, Exception)]
            if errors:
                print("Spending cap reached. Rerun with a higher --max-usd to continue."
                      if isinstance(errors[0], BudgetReached)
                      else f"Stopped on an error: {errors[0]!r}\nRerun to continue.")
                break
    wanted = range(a.seed, a.seed + a.sessions)
    report([r for r in rows if r["session"] in wanted], a.methods)
    print(f"\nThis run: {meter}\nSaved to {path}")


if __name__ == "__main__":
    asyncio.run(main())
