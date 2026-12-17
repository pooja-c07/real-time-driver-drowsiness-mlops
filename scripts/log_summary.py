"""Parse logs/api.log and print request, error rate, and latency summary."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for log summary."""
    default_log = Path(os.getenv("LOG_DIR", "logs")) / "api.log"
    parser = argparse.ArgumentParser(description="Summarize structured API logs")
    parser.add_argument("--log-file", type=Path, default=default_log, help="Path to api.log")
    return parser.parse_args()


def main() -> int:
    """Read JSON-lines from api.log and print summary statistics."""
    args = parse_args()
    if not args.log_file.exists():
        print(f"Log file not found: {args.log_file}")
        return 1

    latencies: list[float] = []
    errors = 0
    total = 0

    with args.log_file.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            total += 1
            latencies.append(float(entry.get("latency_ms", 0.0)))
            if int(entry.get("status", 200)) >= 400:
                errors += 1

    if total == 0:
        print(f"No structured log entries found in {args.log_file}")
        return 0

    arr = np.array(latencies, dtype=np.float64)
    error_rate = (errors / total) * 100.0
    print(f"Log File       : {args.log_file}")
    print(f"Total Requests : {total}")
    print(f"Errors (>=400) : {errors} ({error_rate:.2f}%)")
    print(f"Avg Latency    : {arr.mean():.3f} ms")
    print(f"P95 Latency    : {np.percentile(arr, 95):.3f} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
