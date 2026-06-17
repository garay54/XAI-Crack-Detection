from __future__ import annotations

import argparse

from .common import add_common_arguments, iter_images, validate_common_arguments


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate LIME explanations for YOLO crack detections."
    )
    add_common_arguments(parser, "outputs/lime")
    parser.add_argument(
        "--samples",
        type=int,
        default=500,
        help="Perturbation samples per explanation (default: 500).",
    )
    return parser


def run(args: argparse.Namespace) -> int:
    import cv2
    import matplotlib.pyplot as plt
    import numpy as np
    from lime import lime_image
    from skimage.segmentation import mark_boundaries
    from ultralytics import YOLO

    if args.samples < 10:
        raise ValueError("--samples must be at least 10")

    images = iter_images(args.input)
    if not images:
        raise FileNotFoundError(f"no JPG, JPEG, or PNG images found in {args.input}")

    args.output.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(args.model))

    def predict(batch):
        probabilities = []
        for image in batch:
            formatted = (
                (image * 255).astype(np.uint8)
                if image.max() <= 1.0
                else image.astype(np.uint8)
            )
            result = model(formatted, conf=args.confidence, verbose=False)[0]
            scores = np.zeros(len(model.names))
            if result.boxes is not None:
                for box in result.boxes:
                    class_id = int(box.cls)
                    scores[class_id] = max(scores[class_id], float(box.conf))
            probabilities.append(scores)
        return np.asarray(probabilities)

    explainer = lime_image.LimeImageExplainer()
    for image_path in images:
        image = cv2.imread(str(image_path))
        if image is None:
            print(f"[skip] Could not read {image_path}")
            continue
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (640, 640))
        explanation = explainer.explain_instance(
            rgb,
            predict,
            top_labels=min(5, len(model.names)),
            hide_color=0,
            num_samples=args.samples,
        )
        if not explanation.top_labels:
            print(f"[skip] No class explanation: {image_path.name}")
            continue
        class_id = explanation.top_labels[0]
        explained, mask = explanation.get_image_and_mask(
            class_id, positive_only=True, num_features=5, hide_rest=False
        )
        output_path = args.output / f"LIME_{image_path.name}"
        plt.imsave(output_path, mark_boundaries(explained, mask))
        print(f"[saved] {output_path} ({model.names[class_id]})")
    return 0


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    validate_common_arguments(parser, args)
    try:
        return run(args)
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

