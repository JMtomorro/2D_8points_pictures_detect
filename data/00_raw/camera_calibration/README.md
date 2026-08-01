# 目标视频相机标定数据

需要拍摄 `head_left_rgb_raw.mp4` 的相机内参（不是 Action 4 自身镜头）。

## 当前临时文件（STAGE-B7）

| 文件 | 说明 |
|------|------|
| `head_left_3248x2464_selfcalib_provisional.yaml` | AprilTag 后验自标定临时 K（fx=fy=1323.53，D=0） |
| `head_left_3248x2464_selfcalib_report.json` | 试算摘要 |

**状态：provisional。** 非官方工厂标定；正式优先用与 3248×2464 / 同处理流程匹配的官方 K/D。

历史占位 K 约为 fx=3045/fy=3080（视场偏窄）。详见 `md记录文档/process/STAGE-B7_相机内参问题与现有视频自标定.md`。
