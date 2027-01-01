"""Measure the running API: throughput, latency and refused requests."""
import argparse
import asyncio
import json
import time
from collections import Counter

import httpx
import numpy as np

from smishing.data import RESULTS, load_moz


async def run(ports, texts, clients, seconds):
    latencies, outcomes = [], Counter()
    limits = httpx.Limits(max_connections=clients)
    async with httpx.AsyncClient(limits=limits, timeout=10) as http:
        stop = time.perf_counter() + seconds

        async def client(i):
            n = i
            while time.perf_counter() < stop:
                url = f"http://127.0.0.1:{ports[n % len(ports)]}/v1/messages"
                started = time.perf_counter()
                response = await http.post(url, json={"text": texts[n % len(texts)]})
                latencies.append(1000 * (time.perf_counter() - started))
                outcomes[response.json()["reason"] if response.status_code == 200 else str(response.status_code)] += 1
                if response.status_code == 200 and not response.json()["stored"]:
                    outcomes["not stored"] += 1
                n += clients

        started = time.perf_counter()
        await asyncio.gather(*(client(i) for i in range(clients)))
        elapsed = time.perf_counter() - started
    p50, p95, p99 = np.percentile(latencies, [50, 95, 99])
    return {"copies": len(ports), "clients": clients, "messages_per_second": round(len(latencies) / elapsed, 1),
            "p50_ms": round(p50, 1), "p95_ms": round(p95, 1), "p99_ms": round(p99, 1), "outcomes": dict(outcomes)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ports", type=int, nargs="+", required=True)
    parser.add_argument("--clients", type=int, nargs="+", default=[1, 8, 32])
    parser.add_argument("--seconds", type=float, default=6)
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    texts = load_moz().text.sample(1000, random_state=0).tolist()
    path = RESULTS / "load.json"
    saved = json.loads(path.read_text()) if path.exists() else {}
    asyncio.run(run(args.ports, texts, 8, 2))
    for clients in args.clients:
        rounds = [asyncio.run(run(args.ports, texts, clients, args.seconds)) for _ in range(args.rounds)]
        rounds.sort(key=lambda r: r["messages_per_second"])
        result = rounds[len(rounds) // 2] | {"all_rounds": [r["messages_per_second"] for r in rounds]}
        saved[f"{len(args.ports)} copies, {clients} clients"] = result
        print(json.dumps(result), flush=True)
    path.write_text(json.dumps(saved, indent=2))


if __name__ == "__main__":
    main()
