"""Annotation XML parser and plate text extraction utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import xml.etree.ElementTree as ET


VALID_PLATE_PATTERN = re.compile(r"^[A-Z0-9]{4,12}$")
FILENAME_PLATE_PATTERN = re.compile(r"\b([A-Z]{2}\s*\d{1,2}\s*[A-Z]{1,3}\s*\d{3,4})\b")
SUPPORTED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
NON_PLATE_LABELS = {
    "NUMBER",
    "NUMBERPLATE",
    "PLATE",
    "LICENSE",
    "LICENSEPLATE",
    "REGISTRATION",
    "VEHICLE",
}


@dataclass
class AnnotationRecord:
    xml_path: Path
    image_name: str
    image_path: Path
    bbox: tuple[int, int, int, int]
    plate_text: str
    object_index: int


def _clean_plate_candidate(raw: str) -> str:
    """Strip non-alphanumeric characters and upper-case."""
    return re.sub(r"[^A-Z0-9]", "", raw.upper())


def _looks_like_plate(text: str) -> bool:
    """Check whether *text* matches our plate heuristics."""
    if not VALID_PLATE_PATTERN.match(text):
        return False
    if text in NON_PLATE_LABELS:
        return False
    has_letter = any(ch.isalpha() for ch in text)
    has_digit = any(ch.isdigit() for ch in text)
    return has_letter and has_digit


def extract_plate_text_from_filename(stem: str) -> str:
    """Attempt to recover a plate number from an image filename."""
    cleaned = _clean_plate_candidate(stem)
    if _looks_like_plate(cleaned):
        return cleaned

    with_spaces = re.sub(r"[_\-]+", " ", stem.upper())
    for match in FILENAME_PLATE_PATTERN.findall(with_spaces):
        cleaned = _clean_plate_candidate(match)
        if _looks_like_plate(cleaned):
            return cleaned

    return ""


def _read_bbox(obj_node: ET.Element) -> tuple[int, int, int, int]:
    """Parse the <bndbox> sub-element of an annotation object."""
    bnd = obj_node.find("bndbox")
    if bnd is None:
        return (0, 0, 0, 0)

    def _safe_int(tag: str) -> int:
        el = bnd.find(tag)
        if el is None or el.text is None:
            return 0
        return int(float(el.text))

    return (_safe_int("xmin"), _safe_int("ymin"), _safe_int("xmax"), _safe_int("ymax"))


def _gather_plate_candidates(obj_node: ET.Element) -> list[str]:
    """Collect every plausible plate text from attributes and child tags."""
    found: list[str] = []

    for attr_el in obj_node.findall(".//attributes/attribute"):
        val_text = attr_el.findtext("value")
        if val_text:
            found.append(val_text)

    for tag_name in ["plate", "plate_text", "number", "registration", "license", "text", "name"]:
        tag_text = obj_node.findtext(tag_name)
        if tag_text:
            found.append(tag_text)

    return found


OCR_ENGINE = None


def get_image_bbox(image_path: Path) -> tuple[int, int, int, int]:
    """Return a full-image bounding box (0, 0, w, h)."""
    import cv2

    img = cv2.imread(str(image_path))
    if img is None:
        return (0, 0, 0, 0)

    h, w = img.shape[:2]
    return (0, 0, w, h)


def _ocr_fallback(image_path: Path, bbox: tuple[int, int, int, int]) -> str:
    """Run EasyOCR on the plate region as a last-resort text extractor."""
    global OCR_ENGINE
    if OCR_ENGINE is None:
        try:
            import easyocr
            import logging

            logging.getLogger("easyocr").setLevel(logging.ERROR)
            OCR_ENGINE = easyocr.Reader(["en"], gpu=False, verbose=False)
        except Exception:
            return ""

    try:
        import cv2
        raw = cv2.imread(str(image_path))
        if raw is None:
            return ""
        x_lo, y_lo, x_hi, y_hi = bbox

        rows, cols = raw.shape[:2]
        margin = 5
        if x_hi <= x_lo or y_hi <= y_lo:
            x_lo, y_lo, x_hi, y_hi = (0, 0, cols, rows)
        x_lo = max(0, x_lo - margin)
        y_lo = max(0, y_lo - margin)
        x_hi = min(cols, x_hi + margin)
        y_hi = min(rows, y_hi + margin)

        region = raw[y_lo:y_hi, x_lo:x_hi]
        if region.size == 0:
            return ""

        grey = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
        ocr_results = OCR_ENGINE.readtext(grey, detail=0)

        if ocr_results:
            combined = "".join(ocr_results)
            cleaned = _clean_plate_candidate(combined)
            if _looks_like_plate(cleaned):
                return cleaned
    except Exception:
        return ""

    return ""


def extract_plate_text_from_image(image_path: Path) -> str:
    """Try filename first, then fall back to OCR."""
    from_name = extract_plate_text_from_filename(image_path.stem)
    if from_name:
        return from_name

    full_bbox = get_image_bbox(image_path)
    return _ocr_fallback(image_path, full_bbox)


def _resolve_plate_text(
    obj_node: ET.Element, img_path: Path, bbox: tuple[int, int, int, int],
) -> str:
    """Try structured XML fields first, then OCR if nothing valid is found."""
    for candidate in _gather_plate_candidates(obj_node):
        cleaned = _clean_plate_candidate(candidate)
        if _looks_like_plate(cleaned):
            return cleaned

    return _ocr_fallback(img_path, bbox)


def parse_annotation_xml(xml_path: Path, image_dir: Path) -> list[AnnotationRecord]:
    """Parse a Pascal-VOC-style XML file and return one record per object."""
    tree = ET.parse(xml_path)
    root_el = tree.getroot()

    fname_el = root_el.find("filename")
    if fname_el is not None and fname_el.text:
        img_name = fname_el.text.strip()
    else:
        img_name = xml_path.stem + ".jpg"

    img_path = image_dir / img_name
    obj_elements = root_el.findall(".//object")
    if not obj_elements:
        obj_elements = [root_el]

    output: list[AnnotationRecord] = []
    for obj_idx, obj_el in enumerate(obj_elements):
        box = _read_bbox(obj_el)
        text = _resolve_plate_text(obj_el, img_path, box)
        output.append(
            AnnotationRecord(
                xml_path=xml_path,
                image_name=img_name,
                image_path=img_path,
                bbox=box,
                plate_text=text,
                object_index=obj_idx,
            )
        )

    return output


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

def get_image_bbox(image_path: Path) -> tuple[int, int, int, int]:
    try:
        import cv2
        img = cv2.imread(str(image_path))
        if img is not None:
            h, w = img.shape[:2]
            return (0, 0, w, h)
    except Exception:
        pass
    return (0, 0, 0, 0)

def extract_plate_text_from_image(image_path: Path) -> str:
    stem = image_path.stem
    normalized = _clean_plate_candidate(stem)
    if _looks_like_plate(normalized):
        return normalized
    
    bbox = get_image_bbox(image_path)
    if bbox[2] > 0 and bbox[3] > 0:
        return _ocr_fallback(image_path, bbox)
    return ""
