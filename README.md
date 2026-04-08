# Animal Detection with YOLOv8

一个基于 YOLOv8 的动物识别与风险预警项目，支持：

- 图片检测
- 视频追踪
- 实时摄像头监控
- 人与动物距离预警
- 浏览器中文图形界面

## Quick Start

推荐 Python 版本：

- 3.10
- 3.11
- 3.12

安装依赖：

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

启动 Web 图形界面：

```bash
source .venv/bin/activate
GRADIO_SERVER_PORT=18080 python web_gui.py
```

浏览器打开：

```text
http://127.0.0.1:18080
```

也可以使用主入口：

```bash
source .venv/bin/activate
GRADIO_SERVER_PORT=18080 python main.py --gui
```

## Project Files

- [main.py](main.py)：命令行推理主程序
- [web_gui.py](web_gui.py)：浏览器图形界面
- [model.py](model.py)：训练脚本
- [中文操作手册.md](中文操作手册.md)：完整中文说明

## Command Line

图片检测：

```bash
python main.py --mode image --source test.jpg
```

视频追踪：

```bash
python main.py --mode video --source test.mp4
```

摄像头监控：

```bash
python main.py --mode camera --camera-index 0 --show
```

## Notes

- 默认优先使用 `yolov8s.pt`
- 如果默认权重不存在，会回退到 `runs/detect/train/weights/best.pt`
- 上传仓库前，建议不要提交 `.venv`、`web_outputs`、`__pycache__` 和运行生成结果
