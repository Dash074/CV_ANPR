"""Dataset verification: validate annotations, images, and plate text quality."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd

from .parser import (
    IMAGE_EXTENSIONS,
    extract_plate_text_from_image,
    get_image_bbox,
    parse_annotation_xml,
)


def _validate_xml_annotations(anno_dir: Path, img_dir: Path) -> pd.DataFrame:
    """Walk every XML file in *anno_dir* and produce a validation report."""
    entries: list[dict[str, object]] = []

    for xml_file in sorted(anno_dir.glob("*.xml")):
        try:
            parsed_records = parse_annotation_xml(xml_file, img_dir)
        except Exception as err:  # noqa: BLE001
            entries.append(
                {
                    "xml_path": str(xml_file),
                    "object_index": -1,
                    "image_name": "",
                    "image_path": "",
                    "xmin": 0,
                    "ymin": 0,
                    "xmax": 0,
                    "ymax": 0,
                    "plate_text": "",
                    "status": "invalid",
                    "reason": f"parse_error:{err}",
                }
            )
            continue

        if not parsed_records:
            entries.append(
                {
                    "xml_path": str(xml_file),
                    "object_index": -1,
                    "image_name": "",
                    "image_path": "",
                    "xmin": 0,
                    "ymin": 0,
                    "xmax": 0,
                    "ymax": 0,
                    "plate_text": "",
                    "status": "invalid",
                    "reason": "no_objects",
                }
            )
            continue

        for rec in parsed_records:
            box = rec.bbox
            label = rec.plate_text
            validity = "ok"
            issue = ""

            if not rec.image_path.exists():
                validity = "invalid"
                issue = "missing_image"
            elif box[2] <= box[0] or box[3] <= box[1]:
                validity = "invalid"
                issue = "invalid_bbox"
            elif not label:
                validity = "invalid"
                issue = "missing_plate_text"

            entries.append(
                {
                    "xml_path": str(xml_file),
                    "object_index": rec.object_index,
                    "image_name": rec.image_name,
                    "image_path": str(rec.image_path),
                    "xmin": box[0],
                    "ymin": box[1],
                    "xmax": box[2],
                    "ymax": box[3],
                    "plate_text": label,
                    "status": validity,
                    "reason": issue,
                }
            )

    return pd.DataFrame(entries)


def _discover_image_directories(data_root: Path, primary_dir: Path) -> list[Path]:
    """Build a list of directories that may contain plate images."""
    search_paths = [
        primary_dir,
        data_root / "in" / "in",
        data_root / "Indian Plates" / "positive",
        data_root / "Indian Number Plate" / "Indian Number Plate",
    ]

    deduplicated: list[Path] = []
    visited: set[str] = set()
    for folder in search_paths:
        try:
            normalised = folder.resolve()
        except Exception:
            normalised = folder

        key = str(normalised)
        if key in visited:
            continue
        visited.add(key)

        if normalised.exists() and normalised.is_dir():
            deduplicated.append(normalised)

    return deduplicated


def _validate_folder_images(data_root: Path, img_dir: Path) -> pd.DataFrame:
    """Generate validation rows by scanning image folders directly (no XML)."""
    entries: list[dict[str, object]] = []
    directories = _discover_image_directories(data_root, img_dir)
    already_seen: set[str] = set()

    for folder_path in directories:
        for img_file in sorted(folder_path.iterdir()):
            if not img_file.is_file() or img_file.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            if img_file.name in already_seen:
                continue

            already_seen.add(img_file.name)

            box = get_image_bbox(img_file)
            label = extract_plate_text_from_image(img_file)
            validity = "ok"
            issue = ""

            if box[2] <= box[0] or box[3] <= box[1]:
                validity = "invalid"
                issue = "unreadable_image"
            elif not label:
                validity = "invalid"
                issue = "missing_plate_text"

            entries.append(
                {
                    "xml_path": "",
                    "object_index": 0,
                    "image_name": img_file.name,
                    "image_path": str(img_file),
                    "xmin": box[0],
                    "ymin": box[1],
                    "xmax": box[2],
                    "ymax": box[3],
                    "plate_text": label,
                    "status": validity,
                    "reason": issue,
                }
            )

    return pd.DataFrame(entries)


def verify_annotations(
    annotation_dir: Path, image_dir: Path, data_root: Optional[Path] = None,
) -> pd.DataFrame:
    """Primary entry point: choose XML-based or folder-based verification."""
    xml_files = sorted(annotation_dir.glob("*.xml")) if annotation_dir.exists() else []
    if xml_files:
        return _validate_xml_annotations(annotation_dir, image_dir)

    fallback = data_root if data_root is not None else image_dir.parent
    return _validate_folder_images(fallback, image_dir)
