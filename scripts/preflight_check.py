from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Dict, List, Set

import yaml


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def load_yaml(path: Path) -> Dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def collect_images(folder: Path) -> List[Path]:
    if not folder.exists():
        return []
    return [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS]


def collect_labels(folder: Path) -> List[Path]:
    if not folder.exists():
        return []
    return [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".txt"]


def check_split(split: str, image_dir: Path, label_dir: Path) -> int:
    images = collect_images(image_dir)
    labels = collect_labels(label_dir)

    image_stems: Set[str] = {p.stem for p in images}
    label_stems: Set[str] = {p.stem for p in labels}

    missing_label = sorted(image_stems - label_stems)
    missing_image = sorted(label_stems - image_stems)

    print(f"[{split}] images={len(images)} labels={len(labels)}")
    if missing_label:
        print(f"  - missing label files: {len(missing_label)}")
    if missing_image:
        print(f"  - missing image files: {len(missing_image)}")

    if not images or not labels or missing_label or missing_image:
        return 1
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Dataset preflight checker for YOLO-format data.")
    parser.add_argument("--data", default="data/cbc.yaml", help="Path to dataset yaml file")
    args = parser.parse_args()

    data_path = Path(args.data).resolve()
    if not data_path.exists():
        print(f"ERROR: data yaml not found: {data_path}")
        return 1

    cfg = load_yaml(data_path)
    names = cfg.get("names", [])
    nc = cfg.get("nc", None)
    print(f"data yaml: {data_path}")
    print(f"nc={nc}, names={names}")

    root = data_path.parent
    train_path = Path(cfg["train"])
    val_path = Path(cfg["val"])
    test_path = Path(cfg.get("test", "")) if cfg.get("test") else None

    # Resolve potentially relative paths.
    if not train_path.is_absolute():
        train_path = (root / train_path).resolve()
    if not val_path.is_absolute():
        val_path = (root / val_path).resolve()
    if test_path and not test_path.is_absolute():
        test_path = (root / test_path).resolve()

    # Assumes standard YOLO layout .../images/{split} <-> .../labels/{split}
    err = 0
    err |= check_split("train", train_path, Path(str(train_path).replace("\\images\\", "\\labels\\")))
    err |= check_split("val", val_path, Path(str(val_path).replace("\\images\\", "\\labels\\")))
    if test_path:
        err |= check_split("test", test_path, Path(str(test_path).replace("\\images\\", "\\labels\\")))

    if err:
        print("Preflight FAILED.")
        return 1

    print("Preflight OK.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
