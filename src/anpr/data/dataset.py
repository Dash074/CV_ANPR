"""PyTorch Dataset and DataLoader factory for plate recognition training."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from anpr.cv.plate_localization import localize_plate_region
from anpr.data.transforms import build_eval_transforms, build_train_transforms
from anpr.tokenizer import PlateTokenizer


class PlateDataset(Dataset):
    """Image–label dataset that reads from a CSV manifest."""

    def __init__(
        self,
        df: pd.DataFrame,
        tokenizer: PlateTokenizer,
        image_size: int,
        max_label_length: int,
        training: bool,
        use_cv_localizer: bool = True,
    ) -> None:
        self.records = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_label_length = max_label_length
        self.augmentation_pipeline = (
            build_train_transforms(image_size) if training else build_eval_transforms(image_size)
        )
        self.apply_localization = use_cv_localizer

    def __len__(self) -> int:
        return len(self.records)

    def _crop_to_bbox(self, img: np.ndarray, entry: pd.Series) -> np.ndarray:
        """Safely crop an image to the annotation bounding box."""
        h, w = img.shape[:2]
        x_lo = int(max(0, min(w - 1, entry["xmin"])))
        y_lo = int(max(0, min(h - 1, entry["ymin"])))
        x_hi = int(max(0, min(w, entry["xmax"])))
        y_hi = int(max(0, min(h, entry["ymax"])))

        if x_hi <= x_lo or y_hi <= y_lo:
            return img

        return img[y_lo:y_hi, x_lo:x_hi]

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        entry = self.records.iloc[idx]
        filepath = Path(entry["image_path"])

        raw_img = cv2.imread(str(filepath))
        if raw_img is None:
            raise FileNotFoundError(f"Unable to read image: {filepath}")
        raw_img = cv2.cvtColor(raw_img, cv2.COLOR_BGR2RGB)

        raw_img = self._crop_to_bbox(raw_img, entry)

        if self.apply_localization:
            raw_img = localize_plate_region(raw_img)

        augmented = self.augmentation_pipeline(image=raw_img)
        pixel_tensor = torch.tensor(augmented["image"], dtype=torch.float32).permute(2, 0, 1)

        plate_label = str(entry["plate_text"])
        encoded_label = self.tokenizer.encode(plate_label, self.max_label_length)

        return {
            "image": pixel_tensor,
            "label": encoded_label,
            "label_text": plate_label,
        }


def _merge_batch(samples: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor | list[str]]:
    """Custom collate function that stacks images/labels and gathers texts."""
    images = torch.stack([s["image"] for s in samples], dim=0)
    labels = torch.stack([s["label"] for s in samples], dim=0)
    texts = [str(s["label_text"]) for s in samples]
    return {"image": images, "label": labels, "label_text": texts}


def build_dataloader(
    csv_path: Path,
    tokenizer: PlateTokenizer,
    image_size: int,
    max_label_length: int,
    training: bool,
    batch_size: int,
    num_workers: int,
) -> DataLoader:
    """Construct a DataLoader from a CSV split file."""
    manifest = pd.read_csv(csv_path)
    ds = PlateDataset(
        df=manifest,
        tokenizer=tokenizer,
        image_size=image_size,
        max_label_length=max_label_length,
        training=training,
        use_cv_localizer=False,
    )
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=training,
        num_workers=num_workers,
        collate_fn=_merge_batch,
    )
