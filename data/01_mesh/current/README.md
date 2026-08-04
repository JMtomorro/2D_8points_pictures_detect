# 当前使用的 Action 4 模型（0804 晋升）

稳定入口：`models/obj_000001.ply`

## 来源

- 候选：`data/01_mesh/stages/candidates/action4_valid_repaired/`
- 原始 GLB：`data/01_mesh/stages/glb_files/action4_valid_mesh.glb`
- 对应 PLY：`data/01_mesh/ply_files/action4_valid_mesh.ply`

## 为何晋升（相对其它 GLB/PLY）

1. **物体身份正确**：外形是 Action 4 机身+镜头凸起，不是 489d 纹理里的 Mini 4 无人机。
2. **几何可用**：官方尺寸 70.5×32.8×44.2 mm；48 帧 HCCEPose RGB/深度/掩码探针通过（掩码连通 48/48）。
3. **相对旧 structured current**：外形更接近真实机身，保留部件级 CAD 细节与顶点着色。
4. **明确拒绝**：`489d….glb` 虽有贴图但纹理含 **MINI 4**，身份错误；`osmo_action_4.glb` 损坏（0 mesh）；`download` 高模无贴图且非封闭、易 OOM。

旧 structured current 备份见 `stages/candidates/action4_structured_current_backup_*`。

> 注意：本资产仍无照片级 PBR；0804 严格主线仍需产品图→生成式带纹理 mesh。本晋升是 **Action4 几何最优可用** 的工程入口。
