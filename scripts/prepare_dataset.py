"""CLI entry point: verify annotations and create train/val/test CSV splits."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from anpr.config import load_config
from anpr.data.split import split_dataframe
from anpr.data.verify import verify_annotations
from anpr.utils.io import ensure_dir


def main() -> None:
    cfg = load_config()

    full_df = verify_annotations(cfg.annotations_folder, cfg.images_folder, cfg.dataset_root)

    artefact_dir = ensure_dir(cfg.output_dir)
    split_dir = ensure_dir(cfg.output_dir / "splits")

    full_df.to_csv(artefact_dir / "metadata.csv", index=False)

    usable = full_df[full_df["status"] == "ok"].copy().reset_index(drop=True)
    part_train, part_val, part_test = split_dataframe(
        usable,
        train_split=cfg.ratio_train,
        val_split=cfg.ratio_val,
        test_split=cfg.ratio_test,
        seed=cfg.random_seed,
    )

    part_train.to_csv(split_dir / "train.csv", index=False)
    part_val.to_csv(split_dir / "val.csv", index=False)
    part_test.to_csv(split_dir / "test.csv", index=False)

    print(f"Verified annotations: {len(full_df)}")
    print(f"Valid samples: {len(usable)}")
    print(f"Train/Val/Test: {len(part_train)}/{len(part_val)}/{len(part_test)}")


if __name__ == "__main__":
    main()
