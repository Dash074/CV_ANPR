"""CLI entry point: run ANPR inference on a single image file."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from anpr.config import load_config
from anpr.inference.pipeline import ANPRInferenceEngine


def main() -> None:
    cli = argparse.ArgumentParser(description="Recognise a plate from one image")
    cli.add_argument("--image", type=str, required=True)
    args = cli.parse_args()

    cfg = load_config()
    engine = ANPRInferenceEngine(
        model_path=cfg.weights_path,
        charset=cfg.character_set,
        image_size=cfg.input_resolution,
        max_label_length=cfg.sequence_max_len,
        device=cfg.compute_device,
    )

    photo = cv2.imread(args.image)
    if photo is None:
        raise FileNotFoundError(args.image)

    output = engine.process_frame(photo)
    print(output)


if __name__ == "__main__":
    main()
