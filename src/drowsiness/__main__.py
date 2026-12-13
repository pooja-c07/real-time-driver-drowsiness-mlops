"""CLI entry point for `python -m drowsiness`."""

from __future__ import annotations

import argparse
import logging
import sys


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="drowsiness",
        description="Cognitive-Aware Real-Time Driver Drowsiness Detection System",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Load models, run one dummy CNN and LSTM inference, and exit.",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    if args.check:
        from drowsiness.models import run_health_check

        run_health_check()
        return 0

    from drowsiness.app import App

    App()
    return 0


if __name__ == "__main__":
    sys.exit(main())
