"""LLM-backed workers, provider settings and a spending cap."""
import asyncio
import json
import os
import re
import sys

import numpy as np

# provider: (base URL, environment variable holding the key, default model)
PROVIDERS = {
    "meta": ("https://api.meta.ai/v1", "MODEL_API_KEY", "muse-spark-1.3"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/", "GEMINI_API_KEY",
               "gemini-3.8-flash"),
}


class BudgetReached(Exception):
    pass


class Meter:
    """Counts tokens across workers and stops new calls once the cap is reached."""

    def __init__(self, cap, price_in, price_out, concurrency):
        self.cap, self.price_in, self.price_out = cap, price_in, price_out
        self.slots = asyncio.Semaphore(concurrency)
        self.calls = self.tokens_in = self.tokens_out = 0

    @property
    def usd(self):
        return (self.tokens_in * self.price_in + self.tokens_out * self.price_out) / 1e6

    def __str__(self):
        return (f"{self.calls} calls, {self.tokens_in} input and {self.tokens_out} output tokens, "
                f"about ${self.usd:.2f}")


class LLMWorker:
    """One LLM-backed worker. `client` is an openai.AsyncOpenAI for any compatible API."""

    def __init__(self, name, model, system, card, client, meter=None):
        self.name, self.model, self.system = name, model, system
        self.card, self.client = np.array(card, float), client
        self.meter = meter or Meter(float("inf"), 0, 0, 8)

    async def run(self, step, inputs):
        m = self.meter
        async with m.slots:
            if m.usd >= m.cap:
                raise BudgetReached
            reply = await self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "system", "content": self.system},
                          {"role": "user", "content": step.prompt(inputs)}])
            m.calls += 1
            if reply.usage:
                m.tokens_in += reply.usage.prompt_tokens
                m.tokens_out += reply.usage.completion_tokens
        numbers = re.findall(r"-?\d+", (reply.choices[0].message.content or "").replace(",", ""))
        return int(numbers[-1]) if numbers else None


def add_args(ap):
    ap.add_argument("--provider", choices=PROVIDERS, default="meta")
    ap.add_argument("--model", help="overrides the provider's default model")
    ap.add_argument("--base-url", help="overrides the provider's URL")
    ap.add_argument("--roster", default="rosters/example.json")
    ap.add_argument("--difficulty", type=int, choices=[1, 2, 3], default=1)
    ap.add_argument("--max-usd", type=float, default=5.0, help="stop making calls at this spend")
    # Defaults are the muse-spark-1.3 Standard rates (dev.meta.ai pricing page, Dec 2026).
    ap.add_argument("--price-in", type=float, default=1.25, help="USD per 1M input tokens")
    ap.add_argument("--price-out", type=float, default=4.25, help="USD per 1M output tokens")
    ap.add_argument("--concurrency", type=int, default=8)


def load_team(a):
    """Workers from the roster file, sharing one client and one spending cap."""
    from openai import AsyncOpenAI
    url, key_name, default_model = PROVIDERS[a.provider]
    if not os.environ.get(key_name):
        sys.exit(f"{key_name} is not set. See 'Run it' in README.md.")
    client = AsyncOpenAI(base_url=a.base_url or url, api_key=os.environ[key_name], max_retries=5)
    meter = Meter(a.max_usd, a.price_in, a.price_out, a.concurrency)
    with open(a.roster) as f:
        team = [LLMWorker(w["name"], w.get("model", a.model or default_model), w["system"],
                          w["card"], client, meter) for w in json.load(f)]
    return team, meter


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]
