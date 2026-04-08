from __future__ import annotations

import io
import os
import sys
import time
import traceback
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import gradio as gr

from main import (
    DEFAULT_IMAGE_SOURCE,
    DEFAULT_VIDEO_SOURCE,
    FALLBACK_WEIGHTS,
    HEATMAP_OUTPUT,
    IMAGE_OUTPUT,
    VIDEO_OUTPUT,
    create_args,
    detect_frame,
    load_model_bundle,
    run_inference,
)


APP_TITLE = "野生动物识别与跟踪平台"
OFFLINE_MODE_LABEL_TO_KEY = {
    "图片检测": "image",
    "视频追踪": "video",
}
PRESET_CONFIGS = {
    "快速处理": {
        "conf": 0.35,
        "warning_distance": 220,
        "alert_duration": 1.5,
        "track_length": 35,
        "note": "适合快速预览结果，优先降低等待时间。",
    },
    "平衡模式": {
        "conf": 0.30,
        "warning_distance": 250,
        "alert_duration": 2.0,
        "track_length": 50,
        "note": "推荐默认选择，速度与稳定性比较均衡。",
    },
    "高精细分析": {
        "conf": 0.20,
        "warning_distance": 300,
        "alert_duration": 2.5,
        "track_length": 80,
        "note": "尽量保留更多目标与轨迹信息，适合细看视频。",
    },
}
CUSTOM_CSS = """
.app-shell {
  max-width: 1380px;
  margin: 0 auto;
}
.hero-card {
  background: linear-gradient(135deg, #0b3327 0%, #155442 42%, #e3f4ec 100%);
  border-radius: 26px;
  padding: 30px 32px;
  color: #f6fff9;
  box-shadow: 0 24px 48px rgba(9, 48, 36, 0.18);
  margin-bottom: 14px;
}
.hero-card h1 {
  margin: 0 0 10px 0;
  font-size: 36px;
  line-height: 1.1;
}
.hero-card p {
  margin: 0;
  font-size: 15px;
  line-height: 1.75;
  max-width: 920px;
}
.tip-strip {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 12px;
  margin: 8px 0 18px 0;
}
.tip-card {
  background: #f4faf7;
  border: 1px solid #d8ebe2;
  border-radius: 18px;
  padding: 14px 16px;
}
.tip-card strong {
  display: block;
  margin-bottom: 6px;
  color: #114837;
}
.status-band {
  display: grid;
  grid-template-columns: 1.4fr 1fr 1fr 1fr;
  gap: 12px;
  margin: 8px 0 18px 0;
}
.status-tile {
  background: #f6fbf8;
  border: 1px solid #dceee6;
  border-radius: 18px;
  padding: 16px 18px;
}
.status-tile strong {
  display: block;
  font-size: 12px;
  color: #4b6c60;
  margin-bottom: 8px;
  letter-spacing: 0.02em;
}
.status-tile span {
  display: block;
  color: #103d2f;
  font-size: 21px;
  font-weight: 700;
  word-break: break-word;
}
.status-tile em {
  display: block;
  margin-top: 6px;
  color: #56786b;
  font-size: 13px;
  font-style: normal;
}
.monitor-shell {
  background: linear-gradient(180deg, #f6fbf8 0%, #ffffff 100%);
  border: 1px solid #dceee6;
  border-radius: 24px;
  padding: 18px;
  margin-top: 6px;
}
.alert-bar {
  border-radius: 18px;
  padding: 16px 18px;
  color: #fff;
  margin-bottom: 14px;
}
.alert-safe {
  background: linear-gradient(135deg, #1f6f57 0%, #2f8f71 100%);
}
.alert-danger {
  background: linear-gradient(135deg, #8b1e1e 0%, #d54242 100%);
}
.alert-bar strong {
  display: block;
  font-size: 24px;
  margin-bottom: 6px;
}
.alert-bar span {
  display: block;
  font-size: 14px;
  line-height: 1.65;
}
.section-head {
  display: flex;
  align-items: end;
  justify-content: space-between;
  gap: 16px;
}
.section-head h3 {
  margin: 0;
}
.section-head p {
  margin: 4px 0 0 0;
  color: #58776c;
  font-size: 13px;
}
"""


_MODEL_CACHE: dict[str, tuple[Any, dict[int, str], str]] = {}


def _default_weights() -> str:
    default_path = Path("yolov8s.pt")
    if default_path.exists():
        return str(default_path)
    return FALLBACK_WEIGHTS


def _prepare_localhost_env() -> int:
    localhost_bypass = "127.0.0.1,localhost,::1"
    existing_no_proxy = os.environ.get("NO_PROXY", "").strip()
    existing_no_proxy_lower = os.environ.get("no_proxy", "").strip()

    if localhost_bypass not in existing_no_proxy:
        os.environ["NO_PROXY"] = ",".join(filter(None, [existing_no_proxy, localhost_bypass]))

    if localhost_bypass not in existing_no_proxy_lower:
        os.environ["no_proxy"] = ",".join(filter(None, [existing_no_proxy_lower, localhost_bypass]))

    return int(os.environ.get("GRADIO_SERVER_PORT", "7860"))


def _offline_mode_key(mode_label: str) -> str:
    return OFFLINE_MODE_LABEL_TO_KEY.get(mode_label, "image")


def _component_to_path(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, str):
        return value
    if isinstance(value, list) and value:
        return _component_to_path(value[0])
    if isinstance(value, dict):
        for key in ("path", "name", "video", "image", "value"):
            resolved = _component_to_path(value.get(key))
            if resolved:
                return resolved
    return None


def _read_image(path: Path) -> Any:
    image = cv2.imread(str(path))
    if image is None:
        return None
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _status_html(status: str, primary: str, secondary: str, tertiary: str, quaternary: str) -> str:
    return f"""
    <section class="status-band">
      <div class="status-tile">
        <strong>当前状态</strong>
        <span>{status}</span>
        <em>{primary}</em>
      </div>
      <div class="status-tile">
        <strong>结果摘要</strong>
        <span>{secondary}</span>
        <em>主要输出会在右侧直接展示</em>
      </div>
      <div class="status-tile">
        <strong>告警信息</strong>
        <span>{tertiary}</span>
        <em>视频与实时监控会单独统计风险状态</em>
      </div>
      <div class="status-tile">
        <strong>保存位置</strong>
        <span>{quaternary}</span>
        <em>默认自动归档到 web_outputs 目录</em>
      </div>
    </section>
    """


def _monitor_alert_html(
    alert_active: bool,
    source_label: str,
    fps_text: str,
    person_count: int,
    animal_count: int,
    min_distance: int | None,
) -> str:
    css_class = "alert-danger" if alert_active else "alert-safe"
    title = "实时预警中" if alert_active else "监控正常"
    distance_text = f"{min_distance}px" if min_distance is not None else "暂无"
    desc = (
        f"当前输入源：{source_label} | 实时刷新：{fps_text} | 人员目标：{person_count} | 动物目标：{animal_count} | 最近距离：{distance_text}"
    )
    return f"""
    <div class="alert-bar {css_class}">
      <strong>{title}</strong>
      <span>{desc}</span>
    </div>
    """


def _load_manual_text() -> str:
    manual_path = Path("中文操作手册.md")
    if manual_path.exists():
        return manual_path.read_text(encoding="utf-8")
    return "# 使用说明\n\n未找到 `中文操作手册.md`，请确认项目文件完整。"


def _make_output_paths(image_output: str, video_output: str, heatmap_output: str) -> tuple[str, str, str]:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_dir = Path("web_outputs") / timestamp
    base_dir.mkdir(parents=True, exist_ok=True)

    resolved_image = image_output.strip() or str(base_dir / "图片检测结果.jpg")
    resolved_video = video_output.strip() or str(base_dir / "视频追踪结果.mp4")
    resolved_heatmap = heatmap_output.strip() or str(base_dir / "轨迹热力图.jpg")
    return resolved_image, resolved_video, resolved_heatmap


def _resolve_offline_source(mode_key: str, image_upload: Any, image_path: str, video_upload: Any, video_path: str) -> str:
    uploaded_image = _component_to_path(image_upload)
    uploaded_video = _component_to_path(video_upload)
    manual_image = image_path.strip()
    manual_video = video_path.strip()

    if mode_key == "image":
        return uploaded_image or manual_image or DEFAULT_IMAGE_SOURCE
    return uploaded_video or manual_video or DEFAULT_VIDEO_SOURCE


def _format_size(path: Path) -> str:
    if not path.exists():
        return "-"
    size = path.stat().st_size
    units = ["B", "KB", "MB", "GB"]
    for unit in units:
        if size < 1024 or unit == units[-1]:
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} {unit}"
        size /= 1024
    return "-"


def _image_metrics(path: Path) -> dict[str, str]:
    image = cv2.imread(str(path))
    if image is None:
        return {"分辨率": "读取失败", "文件大小": _format_size(path)}
    height, width = image.shape[:2]
    return {"分辨率": f"{width} x {height}", "文件大小": _format_size(path)}


def _video_metrics(path: Path) -> dict[str, str]:
    if not path.exists():
        return {"分辨率": "-", "时长": "-", "FPS": "-", "文件大小": "-"}

    cap = cv2.VideoCapture(str(path))
    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frames = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
    finally:
        cap.release()

    duration = frames / fps if fps > 0 else 0.0
    return {
        "分辨率": f"{width} x {height}" if width and height else "-",
        "时长": f"{duration:.1f} 秒" if duration > 0 else "-",
        "FPS": f"{fps:.1f}" if fps > 0 else "-",
        "文件大小": _format_size(path),
    }


def _build_summary_markdown(mode_label: str, source: str, weights: str, outputs: dict[str, object], duration_seconds: float) -> str:
    stats = outputs.get("stats", {})
    lines = [
        "## 运行结果概览",
        f"- 当前模式：{mode_label}",
        f"- 输入来源：`{source}`",
        f"- 使用权重：`{weights}`",
        f"- 处理耗时：`{duration_seconds:.2f} 秒`",
    ]

    if outputs["mode"] == "image":
        image_path = Path(str(outputs["image_output"]))
        metrics = _image_metrics(image_path)
        lines.extend(
            [
                f"- 标注图片：`{image_path}`",
                f"- 图片分辨率：{metrics['分辨率']}",
                f"- 图片大小：{metrics['文件大小']}",
                f"- 检测总数：{stats.get('detections_total', 0)}",
                f"- 人员目标：{stats.get('person_count', 0)}",
                f"- 动物目标：{stats.get('animal_count', 0)}",
                f"- 其他目标：{stats.get('other_count', 0)}",
            ]
        )
    else:
        video_path = Path(str(outputs["video_output"]))
        video_info = _video_metrics(video_path)
        lines.extend(
            [
                f"- 追踪视频：`{video_path}`",
                f"- 视频分辨率：{video_info['分辨率']}",
                f"- 视频时长：{video_info['时长']}",
                f"- 视频帧率：{video_info['FPS']}",
                f"- 视频大小：{video_info['文件大小']}",
                f"- 处理帧数：{stats.get('processed_frames', 0)}",
                f"- 人员轨迹数：{stats.get('unique_person_tracks', 0)}",
                f"- 动物轨迹数：{stats.get('unique_animal_tracks', 0)}",
                f"- 告警帧数：{stats.get('alert_frames', 0)}",
                f"- 最长连续告警：{stats.get('max_alert_duration', 0)} 秒",
            ]
        )
        if outputs.get("heatmap_output"):
            heatmap_path = Path(str(outputs["heatmap_output"]))
            heatmap_info = _image_metrics(heatmap_path)
            lines.extend(
                [
                    f"- 热力图：`{heatmap_path}`",
                    f"- 热力图分辨率：{heatmap_info['分辨率']}",
                    f"- 热力图大小：{heatmap_info['文件大小']}",
                ]
            )

    return "\n".join(lines)


def _build_metrics_table(mode_label: str, source: str, outputs: dict[str, object], duration_seconds: float) -> list[list[str]]:
    stats = outputs.get("stats", {})
    rows = [["模式", mode_label], ["输入来源", source], ["处理耗时", f"{duration_seconds:.2f} 秒"]]

    if outputs["mode"] == "image":
        image_path = Path(str(outputs["image_output"]))
        metrics = _image_metrics(image_path)
        rows.extend(
            [
                ["输出图片", str(image_path)],
                ["输出分辨率", metrics["分辨率"]],
                ["输出大小", metrics["文件大小"]],
                ["检测总数", str(stats.get("detections_total", 0))],
                ["人员目标", str(stats.get("person_count", 0))],
                ["动物目标", str(stats.get("animal_count", 0))],
                ["其他目标", str(stats.get("other_count", 0))],
            ]
        )
    else:
        video_path = Path(str(outputs["video_output"]))
        video_info = _video_metrics(video_path)
        rows.extend(
            [
                ["输出视频", str(video_path)],
                ["视频分辨率", video_info["分辨率"]],
                ["视频时长", video_info["时长"]],
                ["视频帧率", video_info["FPS"]],
                ["视频大小", video_info["文件大小"]],
                ["处理帧数", str(stats.get("processed_frames", 0))],
                ["人员轨迹数", str(stats.get("unique_person_tracks", 0))],
                ["动物轨迹数", str(stats.get("unique_animal_tracks", 0))],
                ["告警帧数", str(stats.get("alert_frames", 0))],
                ["最长连续告警", f"{stats.get('max_alert_duration', 0)} 秒"],
            ]
        )
        if outputs.get("heatmap_output"):
            rows.append(["热力图", str(outputs["heatmap_output"])])

    return rows


def _apply_preset(preset_name: str):
    preset = PRESET_CONFIGS[preset_name]
    return (
        gr.update(value=preset["conf"]),
        gr.update(value=preset["warning_distance"]),
        gr.update(value=preset["alert_duration"]),
        gr.update(value=preset["track_length"]),
        gr.update(value=f"当前预设：**{preset_name}**。{preset['note']}"),
    )


def _toggle_offline_mode(mode_label: str):
    is_image = _offline_mode_key(mode_label) == "image"
    return (
        gr.update(visible=is_image),
        gr.update(visible=not is_image),
        gr.update(visible=is_image),
        gr.update(visible=not is_image),
        gr.update(visible=not is_image),
        gr.update(
            value=(
                "上传优先于手动路径；如果两者都为空，会自动使用项目自带示例图片。"
                if is_image
                else "上传优先于手动路径；如果两者都为空，会自动使用项目自带示例视频。"
            )
        ),
    )


def _apply_examples(example_type: str):
    if example_type == "image":
        return (
            "图片检测",
            gr.update(value=None),
            gr.update(value=DEFAULT_IMAGE_SOURCE),
            gr.update(value=None),
            gr.update(value=""),
            gr.update(visible=True),
            gr.update(visible=False),
            gr.update(visible=True),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(value="上传优先于手动路径；如果两者都为空，会自动使用项目自带示例图片。"),
        )
    return (
        "视频追踪",
        gr.update(value=None),
        gr.update(value=""),
        gr.update(value=None),
        gr.update(value=DEFAULT_VIDEO_SOURCE),
        gr.update(visible=False),
        gr.update(visible=True),
        gr.update(visible=False),
        gr.update(visible=True),
        gr.update(visible=True),
        gr.update(value="上传优先于手动路径；如果两者都为空，会自动使用项目自带示例视频。"),
    )


def _clear_offline_outputs():
    return (
        _status_html("待运行", "等待新的识别任务", "尚无结果", "尚无统计", "web_outputs"),
        None,
        None,
        None,
        [],
        "## 运行结果概览\n- 暂无结果，请先执行一次检测任务。",
        [["状态", "未运行"]],
        "日志区域已清空。",
    )


def _run_offline_inference(
    mode_label: str,
    image_upload: Any,
    image_path: str,
    video_upload: Any,
    video_path: str,
    weights_upload: Any,
    weights_path: str,
    conf: float,
    warning_distance: float,
    alert_duration: float,
    track_length: int,
    image_output: str,
    video_output: str,
    heatmap_output: str,
) -> tuple[str, Any, str | None, Any, list[str], str, list[list[str]], str]:
    mode_key = _offline_mode_key(mode_label)
    source = _resolve_offline_source(mode_key, image_upload, image_path, video_upload, video_path)
    weight_file = _component_to_path(weights_upload)
    weights = weight_file or weights_path.strip() or _default_weights()
    resolved_image_output, resolved_video_output, resolved_heatmap_output = _make_output_paths(
        image_output,
        video_output,
        heatmap_output,
    )

    args = create_args(
        mode=mode_key,
        source=source,
        weights=weights,
        conf=conf,
        warning_distance=warning_distance,
        alert_duration=alert_duration,
        track_length=int(track_length),
        image_output=resolved_image_output,
        video_output=resolved_video_output,
        heatmap_output=resolved_heatmap_output,
        show=False,
    )

    stream = io.StringIO()
    start_time = time.perf_counter()
    try:
        with redirect_stdout(stream), redirect_stderr(stream):
            outputs = run_inference(args)
    except Exception as exc:  # noqa: BLE001
        logs = "\n\n".join(filter(None, [stream.getvalue().strip(), traceback.format_exc()]))
        summary = "\n".join(
            [
                "## 运行失败",
                f"- 当前模式：{mode_label}",
                f"- 错误信息：`{exc}`",
                "- 请检查输入文件、模型权重路径以及依赖环境后重试。",
            ]
        )
        return (
            _status_html("运行失败", "请检查输入或权限设置", "未生成结果", "错误已记录", "web_outputs"),
            None,
            None,
            None,
            [],
            summary,
            [["状态", "失败"], ["错误", str(exc)]],
            logs,
        )

    duration_seconds = time.perf_counter() - start_time
    logs = stream.getvalue().strip() or "任务执行完成，未输出额外日志。"
    summary = _build_summary_markdown(mode_label, source, weights, outputs, duration_seconds)
    metrics = _build_metrics_table(mode_label, source, outputs, duration_seconds)
    status_stats = outputs.get("stats", {})

    preview_image = None
    preview_video = None
    heatmap_preview = None
    downloads: list[str] = []
    output_dir = "web_outputs"

    if outputs["mode"] == "image":
        image_path_obj = Path(str(outputs["image_output"]))
        preview_image = _read_image(image_path_obj)
        downloads.append(str(image_path_obj))
        output_dir = str(image_path_obj.parent)
        result_summary = f"{status_stats.get('detections_total', 0)} 个目标"
        alert_summary = f"{status_stats.get('animal_count', 0)} 个动物"
    else:
        video_path_obj = Path(str(outputs["video_output"]))
        preview_video = str(video_path_obj)
        downloads.append(str(video_path_obj))
        output_dir = str(video_path_obj.parent)
        if outputs.get("heatmap_output"):
            heatmap_path_obj = Path(str(outputs["heatmap_output"]))
            heatmap_preview = _read_image(heatmap_path_obj)
            downloads.append(str(heatmap_path_obj))
        result_summary = f"{status_stats.get('processed_frames', 0)} 帧已处理"
        alert_summary = f"{status_stats.get('alert_frames', 0)} 帧告警"

    status = _status_html(
        "处理完成",
        f"{mode_label}执行完毕，用时 {duration_seconds:.2f} 秒",
        result_summary,
        alert_summary,
        output_dir,
    )
    return status, preview_image, preview_video, heatmap_preview, downloads, summary, metrics, logs


def _get_cached_model(weights_input: str | None):
    cache_key = weights_input or _default_weights()
    if cache_key not in _MODEL_CACHE:
        model, class_names, weights_path = load_model_bundle(weights_input)
        _MODEL_CACHE[cache_key] = (model, class_names, str(weights_path))
    return _MODEL_CACHE[cache_key]


def _open_camera(index: int) -> cv2.VideoCapture:
    if sys.platform == "darwin":
        cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
    else:
        cap = cv2.VideoCapture(index)

    if hasattr(cv2, "CAP_PROP_BUFFERSIZE"):
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def _scan_camera_sources(max_index: int = 8):
    choices: list[tuple[str, str]] = []
    for idx in range(max_index + 1):
        cap = _open_camera(idx)
        try:
            if not cap.isOpened():
                continue
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            height, width = frame.shape[:2]
            choices.append((f"视频源 {idx}  ({width} x {height})", str(idx)))
        finally:
            cap.release()

    if not choices:
        choices = [("视频源 0（请确认系统摄像头权限）", "0")]
        note = "未扫描到可用视频源。请确认系统已授予终端或 Python 摄像头权限，或者先启动 OBS 虚拟摄像头后再点一次扫描。"
    else:
        note = "已扫描可用视频源。OBS 虚拟摄像头启动后，通常会作为新的视频源索引出现在列表里。"

    return gr.update(choices=choices, value=choices[0][1]), note


def _camera_metrics_rows(
    source_label: str,
    fps_value: float,
    stats: dict[str, Any],
    frames_seen: int,
    inference_size: int,
    frame_stride: int,
) -> list[list[str]]:
    return [
        ["输入源", source_label],
        ["实时刷新", f"{fps_value:.1f} FPS"],
        ["已处理帧数", str(frames_seen)],
        ["推理尺寸", str(inference_size)],
        ["跳帧间隔", str(frame_stride)],
        ["人员目标", str(stats.get("person_count", 0))],
        ["动物目标", str(stats.get("animal_count", 0))],
        ["其他目标", str(stats.get("other_count", 0))],
        ["最近距离", f"{stats.get('min_distance')} px" if stats.get("min_distance") is not None else "暂无"],
        ["当前告警", "是" if stats.get("alert_active") else "否"],
    ]


def _stop_camera_stream():
    return (
        _monitor_alert_html(False, "未运行", "0.0 FPS", 0, 0, None),
        None,
        None,
        [["状态", "已停止"], ["说明", "点击“开始实时监控”重新启动"]],
        "实时监控已停止。你可以重新扫描视频源，或者调整参数后再次启动。",
    )


def _run_camera_stream(
    source_value: str,
    weights_upload: Any,
    weights_path: str,
    conf: float,
    warning_distance: float,
    inference_size: int,
    frame_stride: int,
    mirror_input: bool,
) -> Any:
    weight_file = _component_to_path(weights_upload)
    weights = weight_file or weights_path.strip() or _default_weights()
    model, class_names, resolved_weights = _get_cached_model(weights)

    try:
        camera_index = int(source_value)
    except (TypeError, ValueError):
        camera_index = 0

    cap = _open_camera(camera_index)
    if not cap.isOpened():
        yield (
            _monitor_alert_html(False, f"视频源 {camera_index}", "0.0 FPS", 0, 0, None),
            None,
            None,
            [["状态", "打开失败"], ["视频源", str(camera_index)]],
            "无法打开选中的视频源。请检查摄像头权限，或重新点击“扫描可用视频源”。",
        )
        return

    if hasattr(cv2, "CAP_PROP_FRAME_WIDTH"):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    if hasattr(cv2, "CAP_PROP_FRAME_HEIGHT"):
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    frames_seen = 0
    last_stats = {
        "person_count": 0,
        "animal_count": 0,
        "other_count": 0,
        "min_distance": None,
        "alert_active": False,
    }
    last_annotated = None
    last_frame_time = time.perf_counter()
    display_fps = 0.0
    source_label = f"视频源 {camera_index}"
    runtime_note = f"实时监控已启动，使用权重：{resolved_weights}"

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                yield (
                    _monitor_alert_html(False, source_label, "0.0 FPS", 0, 0, None),
                    None,
                    None,
                    [["状态", "读取失败"], ["视频源", source_label]],
                    "视频源中断或读取失败。请重新启动实时监控。",
                )
                return

            frames_seen += 1
            if mirror_input:
                frame = cv2.flip(frame, 1)

            raw_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            if frames_seen == 1 or frames_seen % max(frame_stride, 1) == 0 or last_annotated is None:
                detection = detect_frame(
                    model=model,
                    class_names=class_names,
                    frame=frame,
                    conf=float(conf),
                    warning_distance=float(warning_distance),
                    imgsz=int(inference_size),
                    show_warning_overlay=True,
                )
                last_stats = dict(detection["stats"])
                annotated_bgr = detection["frame"]

                current_time = time.perf_counter()
                delta = current_time - last_frame_time
                if delta > 0:
                    display_fps = 1.0 / delta
                last_frame_time = current_time

                cv2.putText(
                    annotated_bgr,
                    f"Realtime FPS: {display_fps:.1f}",
                    (20, 244),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (0, 255, 0),
                    2,
                )
                cv2.putText(
                    annotated_bgr,
                    source_label,
                    (20, 276),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (0, 255, 0),
                    2,
                )
                last_annotated = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

            alert_html = _monitor_alert_html(
                bool(last_stats.get("alert_active")),
                source_label,
                f"{display_fps:.1f} FPS",
                int(last_stats.get("person_count", 0)),
                int(last_stats.get("animal_count", 0)),
                last_stats.get("min_distance"),
            )
            metrics = _camera_metrics_rows(
                source_label=source_label,
                fps_value=display_fps,
                stats=last_stats,
                frames_seen=frames_seen,
                inference_size=int(inference_size),
                frame_stride=int(frame_stride),
            )

            yield alert_html, raw_rgb, last_annotated, metrics, runtime_note
            time.sleep(0.01)
    finally:
        cap.release()


def build_demo() -> gr.Blocks:
    theme = gr.themes.Soft(primary_hue="emerald", secondary_hue="green", neutral_hue="slate")

    with gr.Blocks(title=APP_TITLE, theme=theme, css=CUSTOM_CSS) as demo:
        with gr.Column(elem_classes=["app-shell"]):
            gr.HTML(
                """
                <section class="hero-card">
                  <h1>野生动物识别与跟踪平台</h1>
                  <p>
                    这是一套面向图片检测、视频追踪与实时监控的中文工作台。
                    图片和视频适合离线分析，摄像头页则更偏向低延迟监控：
                    左边看原始画面，右边看实时检测与告警，更适合接本机摄像头或 OBS 虚拟摄像头。
                  </p>
                </section>
                """
            )
            gr.HTML(
                """
                <section class="tip-strip">
                  <div class="tip-card">
                    <strong>双工作流</strong>
                    离线识别和实时监控拆开处理，操作更清楚，也更适合演示。
                  </div>
                  <div class="tip-card">
                    <strong>直接上传</strong>
                    图片、视频、权重文件都支持拖拽上传，减少手动填路径。
                  </div>
                  <div class="tip-card">
                    <strong>实时警告</strong>
                    监控页支持视频源切换、原画与检测对照、风险状态即时提示。
                  </div>
                </section>
                """
            )

            with gr.Tabs():
                with gr.Tab("识别工作台"):
                    offline_status = gr.HTML(
                        _status_html("待运行", "等待新的识别任务", "尚无结果", "尚无统计", "web_outputs")
                    )

                    with gr.Row():
                        with gr.Column(scale=11):
                            gr.HTML(
                                """
                                <div class="section-head">
                                  <div>
                                    <h3>输入与参数</h3>
                                    <p>图片和视频适合一次性处理，默认会自动把结果单独保存，避免覆盖上一次运行。</p>
                                  </div>
                                </div>
                                """
                            )
                        with gr.Column(scale=3, min_width=180):
                            example_image_btn = gr.Button("载入示例图片", variant="secondary")
                        with gr.Column(scale=3, min_width=180):
                            example_video_btn = gr.Button("载入示例视频", variant="secondary")

                    with gr.Row():
                        with gr.Column(scale=1, min_width=390):
                            offline_mode = gr.Radio(
                                choices=list(OFFLINE_MODE_LABEL_TO_KEY.keys()),
                                value="图片检测",
                                label="运行模式",
                            )
                            preset_name = gr.Radio(
                                choices=list(PRESET_CONFIGS.keys()),
                                value="平衡模式",
                                label="参数预设",
                            )
                            preset_tip = gr.Markdown(
                                "当前预设：**平衡模式**。推荐默认选择，速度与稳定性比较均衡。"
                            )
                            offline_tip = gr.Markdown(
                                "上传优先于手动路径；如果两者都为空，会自动使用项目自带示例图片。"
                            )

                            with gr.Group(visible=True) as image_group:
                                image_upload = gr.Image(
                                    label="上传图片",
                                    type="filepath",
                                    sources=["upload"],
                                )
                                image_path = gr.Textbox(
                                    label="图片路径",
                                    value="",
                                    placeholder="例如：test.jpg 或你的绝对路径",
                                )

                            with gr.Group(visible=False) as video_group:
                                video_upload = gr.Video(label="上传视频", sources=["upload"])
                                video_path = gr.Textbox(
                                    label="视频路径",
                                    value="",
                                    placeholder="例如：test.mp4 或你的绝对路径",
                                )

                            with gr.Accordion("模型与高级参数", open=True):
                                weights_upload = gr.File(
                                    label="上传自定义权重",
                                    file_types=[".pt"],
                                    type="filepath",
                                )
                                weights_path = gr.Textbox(
                                    label="权重文件路径",
                                    value=_default_weights(),
                                )
                                conf = gr.Slider(0.1, 0.95, value=0.30, step=0.05, label="置信度阈值")
                                warning_distance = gr.Slider(50, 800, value=250, step=10, label="预警距离（像素）")
                                alert_duration = gr.Slider(0.5, 10.0, value=2.0, step=0.5, label="异常行为触发时长（秒）")
                                track_length = gr.Slider(10, 200, value=50, step=5, label="轨迹保留长度")

                            with gr.Accordion("输出设置", open=False):
                                gr.Markdown("不填写时会自动保存到 `web_outputs/时间戳/` 目录下。")
                                image_output = gr.Textbox(label="图片输出路径", value="", placeholder=IMAGE_OUTPUT)
                                video_output = gr.Textbox(label="视频输出路径", value="", placeholder=VIDEO_OUTPUT)
                                heatmap_output = gr.Textbox(label="热力图输出路径", value="", placeholder=HEATMAP_OUTPUT)

                            with gr.Row():
                                run_button = gr.Button("开始检测", variant="primary", size="lg")
                                clear_button = gr.Button("清空结果", variant="secondary")

                        with gr.Column(scale=1, min_width=430):
                            gr.HTML(
                                """
                                <div class="section-head">
                                  <div>
                                    <h3>检测结果</h3>
                                    <p>图片模式展示标注图；视频模式展示结果视频和热力图，并支持直接下载。</p>
                                  </div>
                                </div>
                                """
                            )
                            result_image = gr.Image(label="输出图片预览", type="numpy", visible=True)
                            result_video = gr.Video(label="输出视频预览", visible=False)
                            result_heatmap = gr.Image(label="热力图预览", type="numpy", visible=False)
                            download_files = gr.File(label="结果文件下载", file_count="multiple")

                    with gr.Row():
                        with gr.Column(scale=1):
                            summary = gr.Markdown("## 运行结果概览\n- 暂无结果，请先执行一次检测任务。")
                        with gr.Column(scale=1):
                            metrics = gr.Dataframe(
                                headers=["项目", "内容"],
                                datatype=["str", "str"],
                                value=[["状态", "未运行"]],
                                interactive=False,
                                wrap=True,
                                label="结果信息",
                            )

                    logs = gr.Textbox(
                        label="运行日志",
                        lines=14,
                        max_lines=18,
                        show_copy_button=True,
                        value="日志会显示在这里。",
                    )

                    preset_name.change(
                        fn=_apply_preset,
                        inputs=[preset_name],
                        outputs=[conf, warning_distance, alert_duration, track_length, preset_tip],
                    )
                    offline_mode.change(
                        fn=_toggle_offline_mode,
                        inputs=[offline_mode],
                        outputs=[image_group, video_group, result_image, result_video, result_heatmap, offline_tip],
                    )
                    example_image_btn.click(
                        fn=lambda: _apply_examples("image"),
                        outputs=[
                            offline_mode,
                            image_upload,
                            image_path,
                            video_upload,
                            video_path,
                            image_group,
                            video_group,
                            result_image,
                            result_video,
                            result_heatmap,
                            offline_tip,
                        ],
                    )
                    example_video_btn.click(
                        fn=lambda: _apply_examples("video"),
                        outputs=[
                            offline_mode,
                            image_upload,
                            image_path,
                            video_upload,
                            video_path,
                            image_group,
                            video_group,
                            result_image,
                            result_video,
                            result_heatmap,
                            offline_tip,
                        ],
                    )
                    run_button.click(
                        fn=_run_offline_inference,
                        inputs=[
                            offline_mode,
                            image_upload,
                            image_path,
                            video_upload,
                            video_path,
                            weights_upload,
                            weights_path,
                            conf,
                            warning_distance,
                            alert_duration,
                            track_length,
                            image_output,
                            video_output,
                            heatmap_output,
                        ],
                        outputs=[
                            offline_status,
                            result_image,
                            result_video,
                            result_heatmap,
                            download_files,
                            summary,
                            metrics,
                            logs,
                        ],
                    )
                    clear_button.click(
                        fn=_clear_offline_outputs,
                        outputs=[
                            offline_status,
                            result_image,
                            result_video,
                            result_heatmap,
                            download_files,
                            summary,
                            metrics,
                            logs,
                        ],
                    )

                with gr.Tab("实时监控"):
                    gr.HTML(
                        """
                        <div class="monitor-shell">
                          <div class="section-head">
                            <div>
                              <h3>实时监控面板</h3>
                              <p>适合接本机摄像头、采集卡或 OBS 虚拟摄像头。左边看原始画面，右边看实时检测与警告。</p>
                            </div>
                          </div>
                        </div>
                        """
                    )

                    with gr.Row():
                        with gr.Column(scale=1, min_width=360):
                            camera_source = gr.Dropdown(
                                label="选择视频源",
                                choices=[("视频源 0", "0")],
                                value="0",
                            )
                            scan_camera_btn = gr.Button("扫描可用视频源", variant="secondary")
                            camera_scan_note = gr.Markdown(
                                "点击扫描后会尝试探测本机可用摄像头。若你已启动 OBS 虚拟摄像头，它通常会在这里出现。"
                            )
                            monitor_weights_upload = gr.File(
                                label="上传实时监控权重",
                                file_types=[".pt"],
                                type="filepath",
                            )
                            monitor_weights_path = gr.Textbox(
                                label="实时监控权重路径",
                                value=_default_weights(),
                            )
                            monitor_conf = gr.Slider(0.1, 0.95, value=0.30, step=0.05, label="实时置信度阈值")
                            monitor_warning_distance = gr.Slider(
                                50, 800, value=250, step=10, label="实时预警距离（像素）"
                            )
                            inference_size = gr.Slider(320, 960, value=640, step=32, label="实时推理尺寸")
                            frame_stride = gr.Slider(1, 4, value=2, step=1, label="跳帧间隔")
                            mirror_input = gr.Checkbox(value=True, label="镜像显示输入画面")

                            with gr.Row():
                                start_monitor_btn = gr.Button("开始实时监控", variant="primary", size="lg")
                                stop_monitor_btn = gr.Button("停止监控", variant="secondary")

                        with gr.Column(scale=2, min_width=520):
                            monitor_alert = gr.HTML(
                                _monitor_alert_html(False, "未运行", "0.0 FPS", 0, 0, None)
                            )
                            with gr.Row():
                                camera_raw = gr.Image(label="原始画面", type="numpy")
                                camera_detected = gr.Image(label="实时检测画面", type="numpy")
                            camera_metrics = gr.Dataframe(
                                headers=["项目", "内容"],
                                datatype=["str", "str"],
                                value=[["状态", "未运行"]],
                                interactive=False,
                                wrap=True,
                                label="实时状态",
                            )
                            camera_runtime_note = gr.Textbox(
                                label="监控日志",
                                lines=4,
                                max_lines=6,
                                show_copy_button=True,
                                value="实时监控尚未启动。",
                            )

                    scan_camera_btn.click(
                        fn=_scan_camera_sources,
                        outputs=[camera_source, camera_scan_note],
                    )

                    camera_stream_event = start_monitor_btn.click(
                        fn=_run_camera_stream,
                        inputs=[
                            camera_source,
                            monitor_weights_upload,
                            monitor_weights_path,
                            monitor_conf,
                            monitor_warning_distance,
                            inference_size,
                            frame_stride,
                            mirror_input,
                        ],
                        outputs=[
                            monitor_alert,
                            camera_raw,
                            camera_detected,
                            camera_metrics,
                            camera_runtime_note,
                        ],
                        show_progress="minimal",
                        concurrency_limit=1,
                    )

                    stop_monitor_btn.click(
                        fn=_stop_camera_stream,
                        outputs=[
                            monitor_alert,
                            camera_raw,
                            camera_detected,
                            camera_metrics,
                            camera_runtime_note,
                        ],
                        cancels=[camera_stream_event],
                        queue=False,
                    )

                with gr.Tab("使用说明"):
                    gr.Markdown(_load_manual_text())

    demo.queue(default_concurrency_limit=2)
    return demo


def launch_web_gui() -> None:
    port = _prepare_localhost_env()
    demo = build_demo()
    demo.launch(
        inbrowser=True,
        server_name="127.0.0.1",
        server_port=port,
        share=False,
    )


if __name__ == "__main__":
    launch_web_gui()
