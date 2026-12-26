# /// script
# requires-python = ">=3.11"
# dependencies = ["httpx"]
# ///

from __future__ import annotations

import argparse
import asyncio
import random
import statistics
import sys
import time

import httpx

QUERIES = [
    "Why was my card declined when I had enough balance?",
    "How are duplicate charge disputes resolved?",
    "What evidence do merchants provide when a cardholder says goods were not received?",
    "Signals of account takeover and actions taken",
    "Why are international transfers held for review?",
    "What is the KYC refresh frequency for high-risk customers?",
    "Crypto withdrawal on hold mixer",
    "Rolling reserve for high risk merchants",
    "Pay-in-4 late fee after failed installment",
    "Sanctions screening hold on cross-border payment",
    "Interest on savings lower than advertised APY",
    "Card testing fraud pattern low value authorizations",
    "Chargeback ratio above monitoring threshold",
    "Foreign transaction fee on a domestic online purchase",
    "Loan declined debt-to-income",
]
REGIONS = [None, None, None, "US", "UK", "EU", "IN"]

# Default mode builds questions from parts, so few repeat and most requests take the full path
# (embed -> vector search -> LLM). --fixed reuses the 15 QUERIES above, which end up cached.
TEMPLATES = [
    "Why was my {p} {e}?",
    "How do you handle a {p} that was {e}?",
    "What happens when a {p} is {e} for a {s} customer?",
    "What is the policy when a {s} customer's {p} is {e}?",
]
PRODUCTS = ["debit card payment", "credit card purchase", "wire transfer", "crypto withdrawal",
            "ACH deposit", "pay-in-4 installment", "savings withdrawal", "merchant payout",
            "international transfer", "loan application", "refund", "subscription charge"]
EVENTS = ["declined", "held for review", "reversed", "flagged as fraud", "delayed",
          "charged an unexpected fee", "disputed", "blocked by sanctions screening", "rejected"]
SEGMENTS = ["new", "high-risk", "small business", "premium", "student"]


def make_query(fixed: bool) -> str:
    if fixed:
        return random.choice(QUERIES)
    return random.choice(TEMPLATES).format(p=random.choice(PRODUCTS), e=random.choice(EVENTS),
                                           s=random.choice(SEGMENTS))


class Stats:
    def __init__(self):
        self.sent = 0
        self.lat: list[float] = []
        self.errors: dict = {}
        self.cached = 0

    def ok(self):
        return len(self.lat) - sum(v for k, v in self.errors.items() if isinstance(k, int))

    def pct(self, p):
        lat = sorted(self.lat)
        return lat[min(len(lat) - 1, int(len(lat) * p))] if lat else float("nan")


async def one(client, url, summarize, fixed, s: Stats):
    body = {"query": make_query(fixed), "topK": 5, "region": random.choice(REGIONS), "summarize": summarize}
    t = time.perf_counter()
    try:
        r = await client.post(url, json=body)
        s.lat.append((time.perf_counter() - t) * 1000)
        if r.status_code != 200:
            s.errors[r.status_code] = s.errors.get(r.status_code, 0) + 1
        elif r.json().get("cached"):
            s.cached += 1
    except Exception as exc:
        s.errors[type(exc).__name__] = s.errors.get(type(exc).__name__, 0) + 1


async def progress(s: Stats, start: float):
    while True:
        await asyncio.sleep(10)
        done = len(s.lat) + sum(v for k, v in s.errors.items() if not isinstance(k, int))
        print(f"[{time.perf_counter() - start:5.0f}s] sent={s.sent} done={done} ok={s.ok()} "
              f"errors={s.errors} p50={s.pct(.5):.0f}ms", flush=True)


def summary(s: Stats, rps: float):
    print("\n--- summary ---")
    print(f"sent={s.sent} ok={s.ok()} errors={s.errors}")
    print(f"cache hits={s.cached} ({100 * s.cached / max(1, s.sent):.0f}%)")
    mean = statistics.mean(s.lat) if s.lat else 0
    print(f"latency ms: p50={s.pct(.5):.0f} p95={s.pct(.95):.0f} p99={s.pct(.99):.0f} mean={mean:.0f}")
    print(f"equivalent daily volume at this rate: {rps * 86400:,.0f} requests/day")


async def run(a, s: Stats):
    if not a.base_url.startswith("http"):
        sys.exit(f"base_url must start with https:// (got {a.base_url!r}). Is APP_URL set?")
    url = a.base_url.rstrip("/") + "/api/search"
    print(f"Target {url}: {a.rps} req/s for {a.duration}s (~{int(a.rps * a.duration)} requests), "
          f"summarize={not a.no_summary} questions={'fixed' if a.fixed else 'generated'}", flush=True)
    limits = httpx.Limits(max_connections=500, max_keepalive_connections=100)
    async with httpx.AsyncClient(timeout=60, limits=limits) as client:
        start = time.perf_counter()
        ticker = asyncio.create_task(progress(s, start))
        tasks = []
        while time.perf_counter() - start < a.duration:
            tasks.append(asyncio.create_task(one(client, url, not a.no_summary, a.fixed, s)))
            s.sent += 1
            await asyncio.sleep(max(0, start + s.sent / a.rps - time.perf_counter()))
        print("Sending done, waiting for the last responses (up to 60s)...", flush=True)
        await asyncio.gather(*tasks)
        ticker.cancel()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base_url")
    ap.add_argument("--rps", type=float, default=6)
    ap.add_argument("--duration", type=int, default=120, help="seconds")
    ap.add_argument("--no-summary", action="store_true")
    ap.add_argument("--fixed", action="store_true", help="reuse 15 fixed questions (tests the cached path)")
    a = ap.parse_args()
    s = Stats()
    try:
        asyncio.run(run(a, s))
    except KeyboardInterrupt:
        print("\nStopped early.")
    summary(s, a.rps)


if __name__ == "__main__":
    main()