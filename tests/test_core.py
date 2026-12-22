import asyncio
from types import SimpleNamespace

import numpy as np
import pytest

from adhoc_orchestrator.beliefs import Fixed, Flat, Hybrid, Library
from adhoc_orchestrator.engine import Costs, Orchestrator
from adhoc_orchestrator.llm import BudgetReached, LLMWorker, Meter
from adhoc_orchestrator.tasks import make_workflow
from adhoc_orchestrator.workers import TRAIN_TYPES, SimWorker


def worker(name, p):
    return SimWorker(name, np.full(4, p), np.full(4, p), np.random.default_rng(0))


def test_every_step_reaches_the_final_step():
    for seed in range(200):
        steps = make_workflow(np.random.default_rng(seed))
        reached, stack = set(), [len(steps) - 1]
        while stack:
            i = stack.pop()
            reached.add(i)
            stack.extend(steps[i].parents)
        assert reached == set(range(len(steps)))


def test_code_prompt_matches_solver(capsys):
    for seed in range(50):
        for step in make_workflow(np.random.default_rng(seed)):
            if step.skill == "code":
                src = step.prompt([123]).split("print?\n")[1].split("\nEnd your")[0]
                exec(src, {})
                assert int(capsys.readouterr().out) == step.solve([123])


def test_perfect_worker_always_succeeds_without_checks():
    orch = Orchestrator([worker("a", 1.0)], Fixed(np.ones((1, 4))), np.random.default_rng(0))
    for seed in range(20):
        ok, cost = asyncio.run(orch.run(make_workflow(np.random.default_rng(seed))))
        assert ok and cost == 6 * Costs().call


def test_ready_steps_run_in_parallel():
    active = peak = 0

    class Slow:
        name = "slow"

        async def run(self, step, inputs):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(.001)
            active -= 1
            return step.solve(inputs)

    orch = Orchestrator([Slow()], Fixed(np.ones((1, 4))), np.random.default_rng(0))
    for seed in range(20):
        asyncio.run(orch.run(make_workflow(np.random.default_rng(seed))))
    assert peak > 1


def test_beliefs_converge_and_hybrid_flags_unknown_types():
    rng = np.random.default_rng(0)
    for skill, is_novel in [(TRAIN_TYPES[0], False), (np.array([.92, .92, .1, .1]), True)]:
        flat, lib = Flat(1, .95, .05), Library(1, TRAIN_TYPES, .95, .05)
        hyb = Hybrid(1, TRAIN_TYPES, .95, .05)
        for _ in range(400):
            s = int(rng.integers(4))
            correct = rng.random() < skill[s]
            passed = bool(rng.random() < (.95 if correct else .05))
            for b in (flat, lib, hyb):
                b.update(0, s, passed)
        assert [flat.p(0, s) for s in range(4)] == pytest.approx(skill, abs=.12)
        assert (hyb.novel[0] > .9) == is_novel
        if not is_novel:
            assert lib.p(0, 0) == pytest.approx(skill[0], abs=.02)


def fake_client(text):
    async def create(model, messages):
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
                               usage=SimpleNamespace(prompt_tokens=100, completion_tokens=1000))

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


def test_llm_worker_parses_answers_and_stops_at_the_cap():
    async def go():
        meter = Meter(cap=.01, price_in=0, price_out=5, concurrency=1)
        w = LLMWorker("g", "any-model", "sys", [.9] * 4, fake_client("Row 3.\n1,234"), meter)
        step = make_workflow(np.random.default_rng(0))[0]
        assert await w.run(step, [5]) == 1234      # each call costs $0.005
        await w.run(step, [5])
        with pytest.raises(BudgetReached):
            await w.run(step, [5])

    asyncio.run(go())


def test_switch_sends_retries_to_workers_that_have_not_failed():
    bad = [worker(f"w{i}", 0.0) for i in range(3)]
    costs = Costs(fpr=0.0)
    belief = Fixed(np.array([[.6] * 4, [.5] * 4, [.4] * 4]))
    for switch, expected in [(False, ["w0"] * 3), (True, ["w0", "w1", "w2"])]:
        orch = Orchestrator(bad, belief, np.random.default_rng(0), costs, switch)
        asyncio.run(orch.run(make_workflow(np.random.default_rng(0), n_steps=1)))
        assert [t["worker"] for t in orch.trace] == expected


def test_repeat_one_gives_the_same_mistake():
    w = worker("a", 0.0)
    w.repeat = 1.0
    step = make_workflow(np.random.default_rng(0))[0]
    first = asyncio.run(w.run(step, [5]))
    assert first != step.solve([5]) and asyncio.run(w.run(step, [5])) == first
