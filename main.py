"""
Usage:
    python main.py backfill   - fetch historical news, run FinBERT, write features
    python main.py live       - start scheduler at the configured ET snapshots
"""

import sys


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("backfill", "live"):
        print(__doc__)
        sys.exit(1)

    mode = sys.argv[1]

    if mode == "backfill":
        import asyncio

        from historical_backfill import run

        asyncio.run(run())

    elif mode == "live":
        from scheduler import start_scheduler

        start_scheduler()


if __name__ == "__main__":
    main()
