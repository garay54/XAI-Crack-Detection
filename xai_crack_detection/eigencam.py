from __future__ import annotations

import argparse

from .common import add_common_arguments, iter_images, validate_common_arguments


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate EigenCAM visualizations for detected cracks."
    )
    add_common_arguments(parser, "outputs/eigencam")
    parser.add_argument(
        "--target-layer",
        type=int,
        default=-2,
        help="YOLO internal layer index used by EigenCAM (default: -2).",
    )
    return parser


def run(args: argparse.Namespace) -> int:
    import cv2
    import numpy as np
    import torch.nn as nn
    from pytorch_grad_cam import EigenCAM
    from pytorch_grad_cam.utils.image import preprocess_image, show_cam_on_image
    from ultralytics import YOLO

    class YOLOWrapper(nn.Module):
        def __init__(self, wrapped_model):
            super().__init__()
            self.wrapped_model = wrapped_model

        def forward(self, tensor):
            output = self.wrapped_model(tensor)
            return output[0] if isinstance(output, (tuple, list)) else output

    images = iter_images(args.input)
    if not images:
        raise FileNotFoundError(f"no JPG, JPEG, or PNG images found in {args.input}")

    args.output.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(args.model))
    wrapped_model = YOLOWrapper(model.model)
    target_layers = [model.model.model[args.target_layer]]
    cam = EigenCAM(model=wrapped_model, target_layers=target_layers)

    for image_path in images:
        image = cv2.imread(str(image_path))
        if image is None:
            print(f"[skip] Could not read {image_path}")
            continue
        detections = model.predict(
            source=image, conf=args.confidence, verbose=False
        )[0].boxes
        if detections is None or len(detections) == 0:
            print(f"[skip] No detection above threshold: {image_path.name}")
            continue

        resized = cv2.resize(image, (640, 640))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        rgb_float = np.float32(rgb) / 255.0
        tensor = preprocess_image(
            rgb_float, mean=[0.0, 0.0, 0.0], std=[1.0, 1.0, 1.0]
        )
        grayscale_cam = cam(input_tensor=tensor)[0]
        visualization = show_cam_on_image(rgb_float, grayscale_cam, use_rgb=True)
        output_path = args.output / f"EigenCAM_{image_path.name}"
        cv2.imwrite(str(output_path), cv2.cvtColor(visualization, cv2.COLOR_RGB2BGR))
        print(f"[saved] {output_path}")
    return 0


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    validate_common_arguments(parser, args)
    try:
        return run(args)
    except (FileNotFoundError, IndexError) as exc:
        parser.error(str(exc))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

