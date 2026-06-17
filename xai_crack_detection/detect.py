from __future__ import annotations

import argparse

from .common import add_common_arguments, iter_images, validate_common_arguments


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run YOLO crack detection/segmentation and save annotated images."
    )
    add_common_arguments(parser, "outputs/detection")
    return parser


def run(args: argparse.Namespace) -> int:
    import cv2
    import numpy as np
    from ultralytics import YOLO

    images = iter_images(args.input)
    if not images:
        raise FileNotFoundError(f"no JPG, JPEG, or PNG images found in {args.input}")

    args.output.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(args.model))

    for image_path in images:
        image = cv2.imread(str(image_path))
        if image is None:
            print(f"[skip] Could not read {image_path}")
            continue

        result = model.predict(source=image, conf=args.confidence, verbose=False)[0]
        if result.masks is not None:
            for index, (mask_tensor, box) in enumerate(
                zip(result.masks.data, result.boxes.xyxy), start=1
            ):
                mask = mask_tensor.cpu().numpy()
                mask = cv2.resize(
                    mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST
                )
                mask = (mask > 0.5).astype(np.uint8)
                overlay = image.copy()
                overlay[mask > 0] = (
                    overlay[mask > 0] * 0.5 + np.array((0, 0, 255)) * 0.5
                ).astype(np.uint8)
                image = overlay
                contours, _ = cv2.findContours(
                    mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                cv2.drawContours(image, contours, -1, (0, 255, 0), 2)
                x1, y1, x2, y2 = map(int, box.tolist())
                cv2.rectangle(image, (x1, y1), (x2, y2), (255, 255, 0), 2)
                cv2.putText(
                    image,
                    f"Object {index}",
                    (x1, max(20, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2,
                )

        output_path = args.output / image_path.name
        cv2.imwrite(str(output_path), image)
        print(f"[saved] {output_path}")
    return 0


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    validate_common_arguments(parser, args)
    try:
        return run(args)
    except FileNotFoundError as exc:
        parser.error(str(exc))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

