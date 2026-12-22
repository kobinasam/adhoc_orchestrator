# adhoc_orchestrator

An orchestrator that delegates to sub-agents it has never worked with, and has to find out what they are good at while the work is running.

Agent systems usually route work from self-reported capability descriptions. Those can be wrong, and the agent behind a name can change without notice. This repo treats routing as an ad hoc teamwork problem: infer what each teammate can do from noisy checks of its output, and pay for a check only when it is likely to be worth the price.

## How it works

A workflow is a random six-step DAG. Each step needs one of four skills (table lookup, arithmetic, code tracing, list logic), has a computable answer, and passes its output downstream, so one uncaught error usually ruins the final answer. Steps whose parents are finished run concurrently.

For each step the orchestrator:

1. picks the worker with the highest believed success rate on that skill
2. runs a noisy pass/fail check if the expected gain from catching an error exceeds the price of the check
3. updates its belief about the worker, and retries if the check failed (three attempts at most)

The beliefs differ only in their prior:

| Belief | Assumption |
|---|---|
| `cards` | self-reported skill is true, never updated |
| `flat` | nothing known, each worker and skill learned separately |
| `library` | each worker is one of six known types |
| `hybrid` | one of the known types, or something new, weighed by Bayes' rule |
| `oracle` | true skills, as an upper bound |

## Simulation results

Simulated workers, 2,000 sessions per cell, 10 workflows per session, four workers per team. Teams and workflows are the same for every method. Net return is 30 for a correct final answer, minus 1 per call and 0.5 per check. The last column is the paired difference from `flat` with a 95% interval.

| Teammates | Belief | Success | Net return | Net vs `flat` |
|---|---|---|---|---|
| Known types | cards | 54.1% | 5.44 | -0.85 ± 0.34 |
| | flat | 64.9% | 6.29 | |
| | library | 68.6% | 7.69 | +1.40 ± 0.27 |
| | hybrid | 68.2% | 7.53 | +1.24 ± 0.27 |
| | oracle | 79.9% | 12.20 | +5.91 ± 0.27 |
| Held-out types | cards | 57.1% | 7.20 | -3.09 ± 0.37 |
| | flat | 74.4% | 10.29 | |
| | library | 72.3% | 9.49 | -0.79 ± 0.25 |
| | hybrid | 73.6% | 10.01 | -0.28 ± 0.23 |
| | oracle | 84.2% | 14.14 | +3.85 ± 0.22 |
| Best worker silently replaced halfway | cards | 48.1% | 3.37 | -0.72 ± 0.33 |
| | flat | 58.8% | 4.08 | |
| | library | 63.2% | 5.77 | +1.69 ± 0.28 |
| | hybrid | 62.3% | 5.43 | +1.35 ± 0.28 |
| | oracle | 79.4% | 12.07 | +7.99 ± 0.27 |

- A type library helps when teammates resemble it and hurts when they don't.
- `hybrid` keeps most of the gain on known types (1.24 of 1.40) and cuts the loss on held-out types from 0.79 to 0.28. It does not remove that loss: `flat` is still slightly better there.
- After the silent replacement, `hybrid` success falls from 69.7% to 55.1% in one workflow and is at 64.8% five workflows later. No belief here detects the change explicitly.
- The gap to `oracle` is large everywhere. Ten workflows is a short time to learn a team, and the orchestrator is greedy, so it never explores on purpose.

## Results with LLM workers

Four workers run on Muse Spark 1.3 with different system prompts. One of them, `reader`, is set up to fail: its prompt tells it to estimate arithmetic and code instead of calculating, and its card still claims 95% on lookup and logic.

Measured skill, 50 questions per cell (`measure.py`):

| Worker | Lookup | Math | Code | Logic |
|---|---|---|---|---|
| careful, coder, terse (each) | 100% | 100% | 100% | 100% |
| reader, claimed | 95% | 80% | 80% | 95% |
| reader, measured | 58% | 2% | 16% | 92% |

Lookup steps ask for row `x mod n`, so they contain a small calculation. That probably explains why `reader` misses them.

Live comparison (`compare_live.py`), 10 sessions of 10 workflows, same workflows for every method. The last column is the paired difference from `cards`, with a 95% bootstrap interval over sessions.

| Method | Workflows correct | Net return | Net vs `cards` |
|---|---|---|---|
| cards | 87/100 | 15.21 | |
| flat | 99/100 | 19.82 | +4.60 [2.93, 6.23] |
| hybrid | 100/100 | 20.38 | +5.18 [3.50, 6.71] |
| hybrid, retry with another worker | 99/100 | 19.96 | +4.76 [2.70, 6.51] |

- Learning from checks beats trusting the cards. `reader` gave every wrong step answer in all four methods. `cards` sent it 420 of 726 attempts, `hybrid` 19 of 641.
- These runs do not settle which learning method is best. `hybrid` finished one more workflow than `flat` out of 100, and the other three workers made no mistakes at all, so avoiding `reader` is nearly the whole task.
- Switching workers on a retry did not help here. In its one failed workflow, the check wrongly rejected two correct answers, the third attempt went to `reader`, and the orchestrator kept that last answer although it had also failed its check. Keeping the answer from the most trusted worker would be a better rule.
- A simulation using the measured skills (`calibrate.py`) predicted 73% success for `cards`, against 87% live, so it is too pessimistic here.
- The same simulation predicts that switching would lift `cards` to 96%. That has not been tested live.

## Run it

```
pip install -r requirements.txt
python -m pytest
python experiments.py --sessions 2000      # about 2 minutes, writes results.json
```

With LLM workers (paid API calls). Set `MODEL_API_KEY` for Meta, or `GEMINI_API_KEY` and add `--provider gemini`:

```
python run_llm.py --workflows 1                                     # watch it work, writes trace.jsonl
python measure.py --per-skill 50 --max-usd 15                       # each worker's real skills
python calibrate.py results/measure_muse-spark-1.3_d1_s0.jsonl      # simulation with those skills, no API calls
python compare_live.py --sessions 10 --workflows 10 --max-usd 40    # methods against each other, live
```

All three scripts that call an API stop near `--max-usd` (default 5). `measure.py` and `compare_live.py` resume when rerun. The dollar figure uses `--price-in` and `--price-out`, which default to muse-spark-1.3 rates. `--difficulty 2` or `3` makes the steps harder. Only the Meta provider has been run against a real service.

## Limitations

- In the simulation results, worker skills are invented. The held-out types were chosen by hand to differ from the library.
- `experiments.py` treats errors as independent across attempts. When `reader` was asked again after a mistake, it repeated the same wrong answer 43 times out of 116. `calibrate.py` includes this.
- The LLM workers differ because of their prompts, and the misleading card was written on purpose. Models with naturally different skills would be a fairer test.
- The check compares against a known answer and adds noise. Real tasks need a verifier model or tests, with error rates that must be estimated.
- The payoff was changed from 10 to 30 during development, because at 10 even the oracle lost money. The table uses seeds not used in development.

## Code

| File | Contents |
|---|---|
| `adhoc_orchestrator/tasks.py` | workflow generator, solvers, prompts |
| `adhoc_orchestrator/workers.py` | simulated workers and their types |
| `adhoc_orchestrator/beliefs.py` | the belief models |
| `adhoc_orchestrator/engine.py` | async executor, delegation, checking |
| `adhoc_orchestrator/llm.py` | LLM workers, providers, spending cap |
| `experiments.py` | the simulation results |
| `measure.py`, `calibrate.py`, `compare_live.py` | the LLM results |

## Related work

The framing follows ad hoc teamwork, in particular Rahman, Cui and Stone, "Minimum Coverage Sets for Training Robust Ad Hoc Teamwork Agents" (AAAI 2024). This repo does not implement their method.

