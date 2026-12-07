#!/usr/bin/env python3
"""Segment every cell in an image or image directory with YSR (YOLO-SAM-Refine)."""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys


from celltrack.settings import IMAGE_SUFFIXES, settings


def natural_sort_key(path: Path) -> list[object]:
    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"([0-9]+)", str(path))
    ]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Segment every image in a target folder with YSR (YOLO-SAM-Refine)."
    )
    parser.add_argument(
        "source",
        type=Path,
        help="Input image or directory. Directories are searched recursively.",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=settings.models_dir,
        help=f"Folder with the YSR model files (default: {settings.models_dir}).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Output directory.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Inference device, for example cpu, 0, or mps (default: auto).",
    )
    parser.add_argument(
        "--no-annotated",
        action="store_true",
        help="Save labels only and skip annotated image copies.",
    )
    return parser.parse_args(argv)


def find_images(source: Path) -> tuple[list[Path], Path]:
    source = source.expanduser().resolve()
    if not source.exists():
        raise FileNotFoundError(f"Input path does not exist: {source}")

    if source.is_file():
        if source.suffix.lower() not in IMAGE_SUFFIXES:
            raise ValueError(f"Unsupported image format: {source.suffix}")
        return [source], source.parent

    images = sorted(
        (
            path
            for path in source.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        ),
        key=natural_sort_key,
    )
    if not images:
        raise FileNotFoundError(f"No supported images found under: {source}")
    return images, source


def _annotate(path: Path, lines: list[str], destination: Path) -> None:
    import cv2
    import numpy as np

    from celltrack.ysr import load_grey

    grey = load_grey(path)
    height, width = grey.shape
    image = cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR)
    outlines = []
    for line in lines:
        xy = np.asarray(line.split()[1:], dtype=np.float64).reshape(-1, 2) * (width, height)
        outlines.append(np.round(xy).astype(np.int32))
    cv2.polylines(image, outlines, True, (0, 220, 0), 2)
    destination.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(destination.suffix or ".png", image)
    if ok:
        destination.write_bytes(encoded.tobytes())


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    models_dir = args.models_dir.expanduser().resolve()
    images, source_root = find_images(args.source)
    output_dir = args.output_dir.expanduser().resolve()
    annotated_dir = output_dir / "images"
    labels_dir = output_dir / "labels"

    try:
        from celltrack.ysr import YSRSegmenter, polygon_lines
    except ImportError as exc:
        print(f"Missing dependency: {exc}. Start the application again to install it.", file=sys.stderr)
        return 2

    segmenter = YSRSegmenter(models_dir, device=args.device)
    print(f"Model:   YSR ({models_dir})")
    print(f"Device:  {segmenter.device}")
    print(f"Images:  {len(images)}")
    print(f"Output:  {output_dir}")

    total_instances = 0
    processed = 0
    # One frame at a time, so each label is written immediately and the web UI
    # can report real per-image progress.
    for image_path in images:
        cells = segmenter.segment(image_path)
        lines = polygon_lines(cells)
        relative_path = image_path.relative_to(source_root)
        label_path = (labels_dir / relative_path).with_suffix(".txt")
        label_path.parent.mkdir(parents=True, exist_ok=True)
        label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        if not args.no_annotated:
            _annotate(image_path, lines, annotated_dir / relative_path)

        total_instances += len(lines)
        processed += 1
        print(f"[{processed}/{len(images)}] {relative_path}: {len(lines)} instances", flush=True)

    print(f"Done: {processed} images, {total_instances} instances")
    if not args.no_annotated:
        print(f"Annotated images: {annotated_dir}")
    print(f"Labels:           {labels_dir}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
