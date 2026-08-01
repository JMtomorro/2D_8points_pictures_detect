# Mesh 最新用法

当前模型：`data/01_mesh/current/`

```bash
source scripts/activate_hccepose.sh
python scripts/01_mesh_generation/audit_step1.py \
  --product-photos data/00_raw/photos_reconstruction/DJI_Action_4_real \
  --mesh data/01_mesh/current/models/obj_000001.ply \
  --output-json data/01_mesh/stages/qa/current_step1_audit.json
```

下游合成 / 角点 3D 框以 `current` 与  
`data/02_synthetic/train_structured_action4_v5_dual/models/bbox_corners_mm.json` 为准。
