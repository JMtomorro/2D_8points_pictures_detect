# B9.1 过夜试验目录说明

规划：`md记录文档/规划/0801_B9.1局部错点与遮挡时序过夜攻坚.md`  
日记：`md记录文档/日记/0801.md`（§十三 B9.1 过夜）  
Runner：`scripts/05_test/run_b9_1_overnight.sh`  
日志：`data/05_test/_runtime/B9_1/`

## 重要约束

- **不覆盖** `../STAGE-B9_softface_v1_frozen/`
- **不自动替换**外层交付视频；晋升必须人工看接触表 + 过闸
- 新算法显式：`--temporal-structure t2|t3|t3.1|t3.2|causal_v2|offline_v2`；抗桌布可加 `--det-evidence-gate`
- 当前试验最佳：`FINAL_TRIAL_BEST.mp4`（= T3.3 + det-gate）
- D1 暂缓：见 `D1_amodal_mine/INVENTORY.json`（清晰满八点 ≈38 < 50）
- 默认 `--soft-face` 路径保持独立（T1 用 `--soft-face-version v1`）

## 次日验收最短路径

1. 读 `OVERNIGHT_SUMMARY.md`
2. 打开 `COMPARE_B9_1_ALL.json` 看 gates
3. 看 `T2_raw_guard/CONTACT.jpg` … `T4_causal/CONTACT.jpg`
4. 如有：`FINAL_CAUSAL.mp4`
5. 确认 `INPUT_HASHES.json` 与冻结文件 SHA 一致
