"""End-to-end ANPR inference pipeline: localise → recognise → track → zone."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch

from anpr.analytics.occupancy import update_occupancy
from anpr.cv.plate_localization import localize_plate_region_with_bbox
from anpr.data.transforms import build_eval_transforms
from anpr.inference.tracker import CentroidTracker
from anpr.models.anpr_model import ANPRModel
from anpr.tokenizer import PlateTokenizer


class ANPRInferenceEngine:
    """Wraps the trained model and supporting modules into a single callable."""

    def __init__(
        self,
        model_path: Path,
        charset: str,
        image_size: int,
        max_label_length: int,
        device: str = "cpu",
    ) -> None:
        self.hw_device = torch.device(device)
        self.tokenizer = PlateTokenizer(charset)
        self.model = ANPRModel(
            vocab_size=self.tokenizer.vocab_size,
            max_label_length=max_label_length,
            sos_id=self.tokenizer.sos_id,
            eos_id=self.tokenizer.eos_id,
        ).to(self.hw_device)

        saved = torch.load(model_path, map_location=self.hw_device)
        self.model.load_state_dict(saved["model_state"])
        self.model.eval()

        self.preprocessing = build_eval_transforms(image_size)
        self.tracker = CentroidTracker()
        self.zone_counts: dict[str, int] = {}

    def predict_plate_from_image(self, image_bgr: np.ndarray) -> dict[str, object]:
        """Run recognition on a single BGR image and return raw results."""
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        plate_roi, bounding_box = localize_plate_region_with_bbox(image_rgb)

        processed = self.preprocessing(image=plate_roi)
        input_tensor = (
            torch.tensor(processed["image"], dtype=torch.float32)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .to(self.hw_device)
        )

        with torch.no_grad():
            decoded_tokens, conf_scores = self.model.greedy_decode_with_confidence(input_tensor)

        recognised_text = self.tokenizer.decode(decoded_tokens[0])
        return {
            "plate_text": recognised_text,
            "confidence": float(conf_scores[0].item()),
            "bbox": bounding_box,
            "timestamp": datetime.utcnow().isoformat(),
        }

    def process_frame(self, frame_bgr: np.ndarray) -> dict[str, object]:
        """Full pipeline: recognise plate, track it, assign a zone."""
        recognition = self.predict_plate_from_image(frame_bgr)
        bounding_box = recognition["bbox"]
        tracked_objects = self.tracker.update([bounding_box])

        assigned_id = next(iter(tracked_objects)) if tracked_objects else -1

        zone_label = self._determine_zone(frame_bgr.shape[1], bounding_box)
        update_occupancy(self.zone_counts, zone_label, delta=1)

        recognition["track_id"] = assigned_id
        recognition["zone"] = zone_label
        recognition["occupancy"] = dict(self.zone_counts)
        return recognition

    def _determine_zone(self, frame_width: int, bbox: tuple[int, int, int, int]) -> str:
        """Map a bounding box's horizontal centre to one of three zones."""
        horizontal_centre = (bbox[0] + bbox[2]) / 2
        if horizontal_centre < frame_width / 3:
            return "Zone-A"
        if horizontal_centre < (2 * frame_width) / 3:
            return "Zone-B"
        return "Zone-C"
