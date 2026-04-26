"""CLI entry point: evaluate a trained ANPR model on a data split."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from anpr.config import load_config
from anpr.training.evaluate import evaluate_model


def main() -> None:
    cli = argparse.ArgumentParser(description="Evaluate the ANPR model")
    cli.add_argument("--split", type=str, default="test")
    cli.add_argument("--csv", type=str, default=None)
    args = cli.parse_args()

    cfg = load_config()
    override = Path(args.csv) if args.csv else None
    results = evaluate_model(cfg, split=args.split, csv_override=override)
    print(results)


if __name__ == "__main__":
    main()
