"""Application-wide configuration resolved from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path


@dataclass(frozen=True)
class AppConfig:
    """Immutable container holding every tuneable project parameter."""

    dataset_root: Path
    images_folder: Path
    annotations_folder: Path

    ratio_train: float
    ratio_val: float
    ratio_test: float

    random_seed: int
    compute_device: str

    samples_per_batch: int
    loader_workers: int

    input_resolution: int
    sequence_max_len: int

    weights_path: Path
    output_dir: Path
    log_dir: Path

    character_set: str
    objective_fn: str


@lru_cache(maxsize=1)
def load_config() -> AppConfig:
    """Build and cache the global configuration from env vars with sensible defaults."""

    dataset_root = Path(os.getenv("ANPR_DATA_ROOT", "Dataset"))

    images_folder = Path(
        os.getenv(
            "ANPR_IMAGE_DIR",
            str(dataset_root / "in" / "in"),
        )
    )
    annotations_folder = Path(
        os.getenv(
            "ANPR_ANNOTATION_DIR",
            str(dataset_root / "Annotations" / "Annotations"),
        )
    )

    ratio_train = float(os.getenv("ANPR_TRAIN_SPLIT", "0.70"))
    ratio_val = float(os.getenv("ANPR_VAL_SPLIT", "0.15"))
    ratio_test = float(os.getenv("ANPR_TEST_SPLIT", "0.15"))

    total_ratio = ratio_train + ratio_val + ratio_test
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError("The three split ratios must add up to 1.0")

    output_dir = Path("artifacts")
    log_dir = output_dir / "logs"

    return AppConfig(
        dataset_root=dataset_root,
        images_folder=images_folder,
        annotations_folder=annotations_folder,
        ratio_train=ratio_train,
        ratio_val=ratio_val,
        ratio_test=ratio_test,
        random_seed=int(os.getenv("ANPR_SEED", "42")),
        compute_device=os.getenv(
            "ANPR_DEVICE",
            "cuda" if __import__("torch").cuda.is_available() else "cpu",
        ),
        samples_per_batch=int(os.getenv("ANPR_BATCH_SIZE", "16")),
        loader_workers=int(os.getenv("ANPR_NUM_WORKERS", "0")),
        input_resolution=int(os.getenv("ANPR_IMAGE_SIZE", "224")),
        sequence_max_len=int(os.getenv("ANPR_MAX_LABEL_LEN", "16")),
        weights_path=Path(
            os.getenv(
                "ANPR_MODEL_PATH",
                str(output_dir / "checkpoints" / "best_model.pt"),
            )
        ),
        output_dir=output_dir,
        log_dir=log_dir,
        character_set=os.getenv(
            "ANPR_CHARSET", "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
        ),
        objective_fn=os.getenv("ANPR_LOSS_TYPE", "ce"),
    )
