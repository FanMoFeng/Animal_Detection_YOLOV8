from __future__ import annotations

import argparse
from pathlib import Path

import torch
from ultralytics import YOLO


def configure_torch_load_compatibility() -> None:
    original_torch_load = torch.load

    def patched_torch_load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return original_torch_load(*args, **kwargs)

    torch.load = patched_torch_load


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a custom YOLOv8 model.")
    parser.add_argument(
        "--data",
        required=True,
        help="Path to the dataset yaml file used by Ultralytics.",
    )
    parser.add_argument(
        "--model",
        default="yolov8s.pt",
        help="Base model or checkpoint to fine-tune.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=20,
        help="Training epochs.",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Training image size.",
    )
    parser.add_argument(
        "--project",
        default="runs/detect",
        help="Project directory where Ultralytics stores outputs.",
    )
    parser.add_argument(
        "--name",
        default="train",
        help="Experiment name under the project directory.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_torch_load_compatibility()
    data_path = Path(args.data)
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset yaml not found: {data_path}")

    model = YOLO(args.model)
    model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        project=args.project,
        name=args.name,
    )


if __name__ == "__main__":
    main()
