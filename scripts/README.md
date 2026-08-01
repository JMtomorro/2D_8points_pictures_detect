# 项目脚本说明（按流程阶段划分）

脚本目录名保留英文，以避免路径编码和环境兼容问题；文档说明统一使用中文。

| 目录 | 阶段 | 内容 |
|------|------|------|
| `00_system` | 系统与显卡环境 | NVIDIA 驱动安装脚本 |
| `01_mesh_generation` | 第一步：图片生成三维模型 | 结构化 Action 4 模型、TripoSR 对照实验、图片与模型检查、BOP 转换和预览工具 |
| `02_synthetic_data` | 第二步：合成位姿数据 | HCCEPose 环境配置和 BlenderProc 小规模渲染脚本 |
| `03_network` | 第三步：实例级位姿网络 | BOP 位姿转固定顺序八角点、裁剪数据、热力图数据集和轻量残差基线 |
| `04_train` | 第四步：训练 | 训练产物写入 `data/04_train/` |
| `05_test` | 第五步：测试 | 考虑裁剪内参变化的八角点 PnP 验证 |

## 常用命令

```bash
# 安装系统显卡驱动
bash scripts/00_system/install_nvidia_driver.sh

# 根据多视角参考图和实物尺寸重建当前结构化模型
python scripts/01_mesh_generation/build_action4_structured_reference.py --force
python scripts/01_mesh_generation/prepare_bop_model.py \
  data/01_mesh/candidates/action4_structured_reference/action4_structured_reference_mm.ply \
  data/01_mesh/current \
  --alignment axis-map \
  --axis-map x,y,z \
  --force
python scripts/01_mesh_generation/audit_step1.py \
  --product-photos data/00_raw/photos_reconstruction/DJI_Action_4_real \
  --mesh data/01_mesh/current/models/obj_000001.ply \
  --output-json data/01_mesh/current/audit.json \
  --strict

# 配置 HCCEPose 并运行小规模合成渲染
bash scripts/02_synthetic_data/setup_hccepose_env.sh
bash scripts/02_synthetic_data/smoke_s2_render.sh \
  0 data/02_synthetic/你的新数据集目录
python scripts/02_synthetic_data/audit_bop_render.py \
  data/02_synthetic/你的新数据集目录 \
  --output-json data/02_synthetic/你的新数据集目录/audit_render.json \
  --preview data/02_synthetic/你的新数据集目录/preview_grid.jpg

# 生成八角点数据、训练网络并验证 PnP
python scripts/03_network/prepare_corner_dataset.py --force
python scripts/03_network/train_corner_heatmap.py --force
python scripts/05_test/evaluate_pnp.py
```

TripoSR 仍可用于单图快速对照，但当前稳定模型不是它的输出。单图结果曾出现
楔形、折叠和视角背面猜测错误，不能直接作为正式训练模型。
