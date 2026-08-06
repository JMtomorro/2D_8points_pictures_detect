# 复现刚体标准长方体视频

在仓库根目录执行（需已 `source scripts/activate_hccepose.sh`）。

本包内路径均相对本目录；也可用仓库绝对路径。

```bash
cd /home/shennanfeng/Desktop/3D-vision_project
source scripts/activate_hccepose.sh

REF=data/05_test/yolo_smoke_synth/00_ref_rigid_cuboid_NONCOMPLIANT
OUT=/tmp/rigid_cuboid_smoke.mp4

# 推荐：与历史 B5 一致 — B1c + B3b + softargmax + pad1.20 + rigid_gate
python scripts/05_test/run_video_rigid_box.py \
  --video "$REF/assets/head_left_rgb_raw.mp4" \
  --detector "$REF/assets/detector_b1c_mix_best.pt" \
  --corner-ckpt "$REF/assets/corner_b3b_best.pt" \
  --corner-decoder local_softargmax \
  --corners-3d "$REF/assets/bbox_corners_mm.json" \
  --camera-yaml "$REF/assets/head_left_camera_selfcalib_provisional.yaml" \
  --mode rigid_gate \
  --crop-padding 1.20 \
  --output "$OUT"
```

其它 mode：`raw` | `raw_ema` | `rigid` | `rigid_gate` | `rigid_track`。

说明见 `code/run_video_rigid_box.py` 顶部 docstring，以及 `docs/01_规划_0730稳定立体八角框攻坚.md`。
