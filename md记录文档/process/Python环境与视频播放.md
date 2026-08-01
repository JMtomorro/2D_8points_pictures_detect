# 项目 Python 环境（hccepose）

本机系统没有裸 `python` 命令；项目统一用 conda 环境 **`hccepose`**（已装 torch/cuda、cv2、ultralytics 等）。

## 一键激活（终端）

```bash
cd /home/shennanfeng/Desktop/3D-vision_project
source scripts/activate_hccepose.sh
# 之后可直接: python scripts/...
```

或：

```bash
conda activate hccepose
```

## Cursor / VS Code

工作区已写 `.vscode/settings.json`，默认解释器：

`/home/shennanfeng/miniconda3/envs/hccepose/bin/python`

若终端里仍提示 `python: not found`：新开一个终端，或选解释器后重开终端（Command Palette → `Python: Select Interpreter` → hccepose）。

## 无激活时的完整路径写法

```bash
/home/shennanfeng/miniconda3/envs/hccepose/bin/python scripts/05_test/...
```

## 视频预览说明

OpenCV 默认 `mp4v` Cursor 常播不了。`run_video_cube_overlay.py` 会自动转成 **H.264 (avc1)**。  
可播文件：`data/05_test/b4b_dualhand_cube_overlay.mp4`（已替换为 H.264）。
