# V51 + V50 复现顺序

在 `/home/sjm/桌面/3D_rebuild/3D-VISION_project/data/01_mesh/stages/0812` 执行。

1. 用 `run_v19_video_corners.py` 和 `02_corner_pose/Best/04_model/v51_corner_observation.pt` 导出 2853 帧逐角点观察；
2. 用 `merge_v48_observations_into_v31.py` 只替换 V31 的 peak / visibility / concentration；
3. 用 `postprocess_v32_robust_alignment.py --tag-scale-mode stateful_relative`；
4. 用 `postprocess_v35_adaptive_smoothing.py --tag-transition-max-log-scale-step 0.08`；
5. 用 `refine_v48_bounded_scale.py --tag-mode absolute --tag-min-run 5 --tag-ramp-frames 5`；
6. 最终渲染时使用 `postprocess_v35_adaptive_smoothing.py --center-blend 0 --scale-blend 0 --shape-blend 0`，再转 H.264 / yuv420p。

冻结输入路径和逐步产物保存在实验目录：
`/home/sjm/桌面/3D_rebuild/3D-VISION_project/data/01_mesh/stages/0812/03_real_video_eval/25_result_v51_causal_temporal`
