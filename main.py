from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
from ultralytics import YOLO


COLOR_PERSON = (255, 255, 255)
COLOR_ANIMAL = (0, 255, 255)
COLOR_OTHER = (160, 160, 160)
COLOR_ALERT = (0, 0, 255)
COLOR_TEXT = (0, 255, 0)

DEFAULT_WEIGHTS = "yolov8s.pt"
FALLBACK_WEIGHTS = "runs/detect/train/weights/best.pt"
IMAGE_OUTPUT = "test_result.jpg"
VIDEO_OUTPUT = "track_result.mp4"
HEATMAP_OUTPUT = "final_track_heatmap.jpg"
DEFAULT_IMAGE_SOURCE = "test.jpg"
DEFAULT_VIDEO_SOURCE = "test.mp4"

ANIMAL_CLASSES = {
    "bird",
    "cat",
    "cow",
    "dog",
    "elephant",
    "giraffe",
    "horse",
    "sheep",
    "bear",
    "zebra",
}


def configure_torch_load_compatibility() -> None:
    original_torch_load = torch.load

    def patched_torch_load(*args, **kwargs):
        # Ultralytics 8.1.x expects the older torch.load default behavior.
        kwargs.setdefault("weights_only", False)
        return original_torch_load(*args, **kwargs)

    torch.load = patched_torch_load


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Animal detection and tracking demo powered by YOLOv8."
    )
    parser.add_argument(
        "--gui",
        action="store_true",
        help="Launch the browser-based graphical interface instead of running a CLI task.",
    )
    parser.add_argument(
        "--mode",
        choices=("image", "video", "camera"),
        default="image",
        help="Choose a single-image inference run or a tracking run.",
    )
    parser.add_argument(
        "--source",
        help="Input image/video path. Defaults to test.jpg or test.mp4 based on mode.",
    )
    parser.add_argument(
        "--weights",
        help=(
            "Path to the YOLO weights file. Defaults to yolov8s.pt if it exists, "
            "otherwise falls back to the custom trained model."
        ),
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.3,
        help="Confidence threshold for detections.",
    )
    parser.add_argument(
        "--warning-distance",
        type=float,
        default=250.0,
        help="Distance threshold in pixels used to raise the warning overlay.",
    )
    parser.add_argument(
        "--alert-duration",
        type=float,
        default=2.0,
        help="Seconds that a close contact must persist before abnormal behavior is shown.",
    )
    parser.add_argument(
        "--track-length",
        type=int,
        default=50,
        help="Maximum number of trajectory points stored for each tracked object.",
    )
    parser.add_argument(
        "--image-output",
        default=IMAGE_OUTPUT,
        help="Output path for image mode.",
    )
    parser.add_argument(
        "--video-output",
        default=VIDEO_OUTPUT,
        help="Output path for video/camera mode.",
    )
    parser.add_argument(
        "--heatmap-output",
        default=HEATMAP_OUTPUT,
        help="Output path for the final tracking heatmap image.",
    )
    parser.add_argument(
        "--camera-index",
        type=int,
        default=0,
        help="Camera index used when --mode camera.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Preview inference windows while running.",
    )
    return parser.parse_args()


def resolve_weights(user_value: str | None) -> Path:
    if user_value:
        weights_path = Path(user_value)
    else:
        preferred = Path(DEFAULT_WEIGHTS)
        weights_path = preferred if preferred.exists() else Path(FALLBACK_WEIGHTS)

    if not weights_path.exists():
        raise FileNotFoundError(f"Weights file not found: {weights_path}")
    return weights_path


def get_default_source(mode: str) -> str | int:
    if mode == "image":
        return DEFAULT_IMAGE_SOURCE
    if mode == "video":
        return DEFAULT_VIDEO_SOURCE
    return 0


def ensure_parent_dir(path_str: str) -> None:
    path = Path(path_str)
    if path.parent != Path("."):
        path.parent.mkdir(parents=True, exist_ok=True)


def classify_detection(class_name: str) -> str:
    if class_name == "person":
        return "person"
    if class_name in ANIMAL_CLASSES:
        return "animal"
    return "other"


def annotate_box(frame: np.ndarray, xyxy: np.ndarray, label: str, color: tuple[int, int, int]) -> None:
    x1, y1, x2, y2 = map(int, xyxy)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    cv2.putText(
        frame,
        label,
        (x1, max(25, y1 - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        color,
        2,
    )


def load_model_bundle(user_weights: str | None) -> tuple[YOLO, dict[int, str], Path]:
    configure_torch_load_compatibility()
    weights_path = resolve_weights(user_weights)
    model = YOLO(str(weights_path))
    return model, model.names, weights_path


def detect_frame(
    model: YOLO,
    class_names: dict[int, str],
    frame: np.ndarray,
    conf: float,
    warning_distance: float,
    imgsz: int | None = None,
    show_warning_overlay: bool = True,
) -> dict[str, object]:
    annotated = frame.copy()
    category_counts = {"person": 0, "animal": 0, "other": 0}
    persons: list[tuple[int, int]] = []
    animals: list[tuple[int, int]] = []

    predict_kwargs: dict[str, object] = {"conf": conf, "verbose": False}
    if imgsz is not None:
        predict_kwargs["imgsz"] = imgsz

    results = model(annotated, **predict_kwargs)
    for result in results:
        for box in result.boxes:
            cls_id = int(box.cls[0])
            class_name = class_names[cls_id]
            category = classify_detection(class_name)
            category_counts[category] += 1

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            center_x, center_y = (x1 + x2) // 2, (y1 + y2) // 2

            if category == "person":
                persons.append((center_x, center_y))
            elif category == "animal":
                animals.append((center_x, center_y))

            color = {
                "person": COLOR_PERSON,
                "animal": COLOR_ANIMAL,
                "other": COLOR_OTHER,
            }[category]
            annotate_box(annotated, box.xyxy[0], class_name, color)

    min_distance: float | None = None
    alert_active = False
    for person_point in persons:
        for animal_point in animals:
            distance = float(np.hypot(person_point[0] - animal_point[0], person_point[1] - animal_point[1]))
            if min_distance is None or distance < min_distance:
                min_distance = distance
            if distance < warning_distance:
                alert_active = True

    if show_warning_overlay:
        cv2.putText(annotated, "Person", (20, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.75, COLOR_PERSON, 2)
        cv2.putText(annotated, "Animal", (20, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.75, COLOR_ANIMAL, 2)
        cv2.putText(annotated, "Other Object", (20, 96), cv2.FONT_HERSHEY_SIMPLEX, 0.75, COLOR_OTHER, 2)
        cv2.putText(
            annotated,
            f"Person: {category_counts['person']}  Animal: {category_counts['animal']}  Other: {category_counts['other']}",
            (20, 132),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            COLOR_TEXT,
            2,
        )
        if min_distance is not None:
            cv2.putText(
                annotated,
                f"Nearest Distance: {int(min_distance)}px",
                (20, 166),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                COLOR_TEXT,
                2,
            )
        if alert_active:
            cv2.putText(
                annotated,
                "WARNING: Illegal Hunting Risk",
                (20, 206),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                COLOR_ALERT,
                3,
            )

    return {
        "frame": annotated,
        "stats": {
            "detections_total": sum(category_counts.values()),
            "person_count": category_counts["person"],
            "animal_count": category_counts["animal"],
            "other_count": category_counts["other"],
            "min_distance": int(min_distance) if min_distance is not None else None,
            "alert_active": alert_active,
        },
    }


def run_image(
    model: YOLO,
    class_names: dict[int, str],
    args: argparse.Namespace,
) -> dict[str, object]:
    source = Path(args.source or str(get_default_source("image")))
    if not source.exists():
        raise FileNotFoundError(f"Image not found: {source}")

    image = cv2.imread(str(source))
    if image is None:
        raise RuntimeError(f"Failed to load image: {source}")

    detection = detect_frame(
        model=model,
        class_names=class_names,
        frame=image,
        conf=args.conf,
        warning_distance=args.warning_distance,
        show_warning_overlay=True,
    )
    image = detection["frame"]
    stats = detection["stats"]

    ensure_parent_dir(args.image_output)
    cv2.imwrite(args.image_output, image)
    print(f"Saved annotated image to {args.image_output}")

    if args.show:
        cv2.imshow("Animal Detection", image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return {
        "image_output": args.image_output,
        "stats": stats,
    }


def open_capture(mode: str, source: str | None, camera_index: int) -> cv2.VideoCapture:
    if mode == "camera":
        return cv2.VideoCapture(camera_index)

    video_source = source or str(get_default_source("video"))
    return cv2.VideoCapture(video_source)


def draw_tracks(frame: np.ndarray, points: list[tuple[int, int]], color: tuple[int, int, int]) -> None:
    for i in range(1, len(points)):
        cv2.line(frame, points[i - 1], points[i], color, 2)


def render_heatmap(
    heatmap: np.ndarray,
    track_history: dict[int, dict[str, object]],
    frame_size: tuple[int, int],
    output_path: str,
) -> None:
    if np.max(heatmap) <= 0:
        return

    width, height = frame_size
    final_heat = cv2.applyColorMap(
        cv2.normalize(heatmap, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U),
        cv2.COLORMAP_JET,
    )
    blank = np.zeros((height, width, 3), dtype=np.uint8)

    for item in track_history.values():
        points = item["points"]
        kind = item["kind"]
        color = COLOR_PERSON if kind == "person" else COLOR_ANIMAL
        draw_tracks(blank, points, color)

    final = cv2.addWeighted(blank, 0.8, final_heat, 0.4, 0)
    cv2.putText(final, "Person", (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, COLOR_PERSON, 2)
    cv2.putText(final, "Animal", (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, COLOR_ANIMAL, 2)
    ensure_parent_dir(output_path)
    cv2.imwrite(output_path, final)


def run_tracking(
    model: YOLO,
    class_names: dict[int, str],
    args: argparse.Namespace,
) -> dict[str, object]:
    cap = open_capture(args.mode, args.source, args.camera_index)
    if not cap.isOpened():
        source_name = args.camera_index if args.mode == "camera" else args.source or DEFAULT_VIDEO_SOURCE
        raise RuntimeError(f"Failed to open source: {source_name}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or np.isnan(fps) or fps <= 1:
        fps = 30.0

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width <= 0 or height <= 0:
        raise RuntimeError("Failed to determine frame size from the video source.")

    heatmap = np.zeros((height, width), dtype=np.float32)
    track_history = defaultdict(lambda: {"points": [], "kind": None})
    unique_track_ids = {"person": set(), "animal": set(), "other": set()}
    processed_frames = 0
    alert_frames = 0
    max_alert_timer = 0.0

    ensure_parent_dir(args.video_output)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(args.video_output, fourcc, fps, (width, height))

    alert_timer = 0.0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            processed_frames += 1

            if args.mode == "camera":
                frame = cv2.flip(frame, 1)

            results = model.track(frame, persist=True, conf=args.conf, verbose=False)
            result = results[0]
            persons: list[tuple[int, int]] = []
            animals: list[tuple[int, int]] = []
            current_alert = False
            last_distance: int | None = None

            if result.boxes.id is not None:
                boxes = result.boxes.xyxy.cpu().numpy()
                ids = result.boxes.id.cpu().numpy().astype(int)
                clss = result.boxes.cls.cpu().numpy().astype(int)

                for box, track_id, cls_id in zip(boxes, ids, clss):
                    class_name = class_names[cls_id]
                    category = classify_detection(class_name)
                    unique_track_ids[category].add(track_id)
                    x1, y1, x2, y2 = map(int, box)
                    center_x, center_y = (x1 + x2) // 2, (y1 + y2) // 2

                    if category == "person":
                        persons.append((center_x, center_y))
                    elif category == "animal":
                        animals.append((center_x, center_y))

                    if category in {"person", "animal"}:
                        track_history[track_id]["kind"] = category
                        track_history[track_id]["points"].append((center_x, center_y))
                        if len(track_history[track_id]["points"]) > args.track_length:
                            track_history[track_id]["points"].pop(0)
                        heatmap = cv2.circle(heatmap, (center_x, center_y), 12, 0.2, -1)

                    color = {
                        "person": COLOR_PERSON,
                        "animal": COLOR_ANIMAL,
                        "other": COLOR_OTHER,
                    }[category]
                    draw_tracks(frame, track_history[track_id]["points"], color)
                    annotate_box(frame, box, f"{class_name} {track_id}", color)

            for person_point in persons:
                for animal_point in animals:
                    distance = np.hypot(person_point[0] - animal_point[0], person_point[1] - animal_point[1])
                    last_distance = int(distance)
                    if distance < args.warning_distance:
                        current_alert = True
                        break
                if current_alert:
                    break

            if current_alert:
                alert_timer += 1.0 / fps
                alert_frames += 1
            else:
                alert_timer = 0.0

            max_alert_timer = max(max_alert_timer, alert_timer)

            cv2.putText(frame, "Person", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, COLOR_PERSON, 2)
            cv2.putText(frame, "Animal", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, COLOR_ANIMAL, 2)
            cv2.putText(frame, "Other Object", (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.8, COLOR_OTHER, 2)

            if last_distance is not None:
                cv2.putText(
                    frame,
                    f"Dist: {last_distance}px",
                    (20, 140),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    COLOR_TEXT,
                    2,
                )

            if current_alert:
                cv2.putText(
                    frame,
                    "WARNING: Illegal Hunting Risk",
                    (20, 180),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    COLOR_ALERT,
                    3,
                )
                cv2.putText(
                    frame,
                    f"Duration: {alert_timer:.1f}s",
                    (20, 215),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    COLOR_ALERT,
                    2,
                )
                if alert_timer >= args.alert_duration:
                    cv2.putText(
                        frame,
                        "ABNORMAL BEHAVIOR DETECTED",
                        (20, 250),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1.0,
                        COLOR_ALERT,
                        3,
                    )

            if np.max(heatmap) > 0:
                heat_norm = cv2.normalize(heatmap, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
                heat_color = cv2.applyColorMap(heat_norm, cv2.COLORMAP_JET)
                frame = cv2.addWeighted(frame, 0.7, heat_color, 0.3, 0)

            out.write(frame)
            if args.show:
                cv2.imshow("Animal Tracking", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        out.release()
        cv2.destroyAllWindows()

    render_heatmap(heatmap, track_history, (width, height), args.heatmap_output)
    print(f"Saved tracking video to {args.video_output}")
    result = {
        "video_output": args.video_output,
        "heatmap_output": None,
        "stats": {
            "processed_frames": processed_frames,
            "alert_frames": alert_frames,
            "max_alert_duration": round(max_alert_timer, 2),
            "unique_person_tracks": len(unique_track_ids["person"]),
            "unique_animal_tracks": len(unique_track_ids["animal"]),
            "unique_other_tracks": len(unique_track_ids["other"]),
        },
    }
    if np.max(heatmap) > 0:
        print(f"Saved heatmap image to {args.heatmap_output}")
        result["heatmap_output"] = args.heatmap_output

    return result


def run_inference(args: argparse.Namespace) -> dict[str, str | None]:
    model, class_names, weights_path = load_model_bundle(args.weights)

    print(f"Using weights: {weights_path}")
    print(f"Mode: {args.mode}")

    if args.mode == "image":
        outputs = run_image(model, class_names, args)
    else:
        outputs = run_tracking(model, class_names, args)

    outputs["weights"] = str(weights_path)
    outputs["mode"] = args.mode
    return outputs


def create_args(**overrides: object) -> argparse.Namespace:
    defaults: dict[str, object] = {
        "gui": False,
        "mode": "image",
        "source": None,
        "weights": None,
        "conf": 0.3,
        "warning_distance": 250.0,
        "alert_duration": 2.0,
        "track_length": 50,
        "image_output": IMAGE_OUTPUT,
        "video_output": VIDEO_OUTPUT,
        "heatmap_output": HEATMAP_OUTPUT,
        "camera_index": 0,
        "show": False,
    }
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def main() -> None:
    args = parse_args()
    if args.gui:
        from web_gui import launch_web_gui

        launch_web_gui()
        return

    run_inference(args)


if __name__ == "__main__":
    main()
