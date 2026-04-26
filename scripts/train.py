"""CLI entry point: launch ANPR model training."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from anpr.config import load_config
from anpr.training.train import train_model
from anpr.utils.logging import configure_logging


def main() -> None:
    cli = argparse.ArgumentParser(description="Train the ANPR recognition model")
    cli.add_argument("--epochs", type=int, default=10)
    cli.add_argument("--lr", type=float, default=1e-3)
    cli.add_argument("--resume", action="store_true", help="Continue from the best saved checkpoint")
    args = cli.parse_args()

    cfg = load_config()
    configure_logging(cfg.log_dir / "train.log")
    train_model(settings=cfg, epochs=args.epochs, lr=args.lr, resume=args.resume)


if __name__ == "__main__":
    main()
