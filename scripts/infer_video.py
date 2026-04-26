"""CLI entry point: run ANPR inference on a video stream or webcam."""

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
    cli = argparse.ArgumentParser(description="Recognise plates from a video feed")
    cli.add_argument("--source", type=str, default="0")
    args = cli.parse_args()

    cfg = load_config()
    engine = ANPRInferenceEngine(
        model_path=cfg.weights_path,
        charset=cfg.character_set,
        image_size=cfg.input_resolution,
        max_label_length=cfg.sequence_max_len,
        device=cfg.compute_device,
    )

    video_src = int(args.source) if args.source.isdigit() else args.source
    capture = cv2.VideoCapture(video_src)

    if not capture.isOpened():
        raise RuntimeError(f"Unable to open source: {video_src}")

    while True:
        grabbed, frame = capture.read()
        if not grabbed:
            break

        recognition = engine.process_frame(frame)
        overlay = f"{recognition['plate_text']} | ID:{recognition['track_id']} | {recognition['zone']}"
        x1, y1, x2, y2 = recognition["bbox"]
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, overlay, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow("ANPR", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    capture.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
