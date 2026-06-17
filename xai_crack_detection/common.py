from __future__ import annotations

import argparse
from pathlib import Path

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def add_common_arguments(parser: argparse.ArgumentParser, default_output: str) -> None:
    parser.add_argument("--model", required=True, type=Path, help="Path to a YOLO checkpoint.")
    parser.add_argument("--input", required=True, type=Path, help="Input image or directory.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(default_output),
        help=f"Output directory (default: {default_output}).",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.5,
        help="Minimum detection confidence between 0 and 1 (default: 0.5).",
    )


def validate_common_arguments(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if not args.model.is_file():
        parser.error(f"model checkpoint does not exist: {args.model}")
    if not args.input.exists():
        parser.error(f"input path does not exist: {args.input}")
    if not 0.0 <= args.confidence <= 1.0:
        parser.error("--confidence must be between 0 and 1")


def iter_images(input_path: Path) -> list[Path]:
    if input_path.is_file():
        return [input_path] if input_path.suffix.lower() in IMAGE_SUFFIXES else []
    return sorted(
        path for path in input_path.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )

