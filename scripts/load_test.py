"""Simple load test script for the drowsiness inference API."""

from __future__ import annotations

import argparse
import time

import httpx
import numpy as np


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for load testing."""
    parser = argparse.ArgumentParser(description="Send N inference requests to the API")
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="Base API URL")
    parser.add_argument("--requests", type=int, default=20, help="Number of requests")
    return parser.parse_args()


def main() -> int:
    """Execute N sequence prediction requests and print latency summary."""
    args = parse_args()
    payload = {"sequence": [[0.28, 0.30, 3.0, 25.0] for _ in range(30)]}

    latencies_ms: list[float] = []
    successes = 0

    with httpx.Client(base_url=args.url, timeout=30.0) as client:
        for _ in range(args.requests):
            start = time.perf_counter()
            resp = client.post("/predict/sequence", json=payload)
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            latencies_ms.append(elapsed_ms)
            if resp.status_code == 200:
                successes += 1

    arr = np.array(latencies_ms, dtype=np.float64)
    success_rate = (successes / max(1, args.requests)) * 100.0
    print(f"Target URL   : {args.url}")
    print(f"Requests     : {args.requests}")
    print(f"Success Rate : {success_rate:.1f}% ({successes}/{args.requests})")
    print(f"Min Latency  : {arr.min():.2f} ms")
    print(f"Avg Latency  : {arr.mean():.2f} ms")
    print(f"P95 Latency  : {np.percentile(arr, 95):.2f} ms")
    print(f"Max Latency  : {arr.max():.2f} ms")
    return 0 if successes == args.requests else 1


if __name__ == "__main__":
    raise SystemExit(main())
