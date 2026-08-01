#!/usr/bin/env bash
# S9.0 candidate-family hysteresis: H0(=T3.4 off) / H1 / H2 full + five buckets
set -euo pipefail
cd /home/shennanfeng/Desktop/3D-vision_project
source scripts/activate_hccepose.sh

ROOT=data/05_test/stages/STAGE-B9_1_temporal_trial/S9_0_family_hyst
RT=data/05_test/_runtime/S9_0
VIDEO=data/00_raw/test_video/head_left_rgb_raw.mp4
DET=data/04_train/yolo_action4_b1c_mix/weights/best.pt
CKPT=data/04_train/corner_heatmap_v3_b8_12a_from11a/best.pt
REF=data/05_test/stages/STAGE-B9_1_temporal_trial/ref_bank_v1.json
CAL=data/05_test/stages/STAGE-B9_1_temporal_trial/reliability_calibration.json
mkdir -p "$ROOT" "$RT"

COMMON=(
  --video "$VIDEO"
  --detector "$DET"
  --corner-ckpt "$CKPT"
  --corner-decoder local_softargmax
  --crop-padding 1.20
  --draw-mode corners
  --vis-draw-mode all
  --ema 0
  --stride 2
  --temporal-structure t3.4
  --ref-bank "$REF"
  --reliability-calib "$CAL"
  --det-evidence-gate
  --det-evidence-topk 5
  --det-evidence-min-peak 0.40
  --det-evidence-min-score 0.18
)

run_full() {
  local tag="$1" hyst="$2"
  local outdir="$ROOT/$tag"
  mkdir -p "$outdir"
  echo "[$(date -Iseconds)] FULL $tag family_hysteresis=$hyst"
  python scripts/05_test/run_video_cube_overlay.py \
    "${COMMON[@]}" \
    --family-hysteresis "$hyst" \
    --start-frame 0 --max-frames 1425 \
    --output "$outdir/FINAL_${tag}.mp4" \
    --telemetry-jsonl "$outdir/FINAL_${tag}.jsonl" \
    >"$RT/${tag}_full.log" 2>&1
  echo "[$(date -Iseconds)] DONE FULL $tag"
}

run_bucket() {
  local tag="$1" hyst="$2" name="$3" start="$4" nframes="$5"
  local outdir="$ROOT/$tag"
  mkdir -p "$outdir"
  echo "[$(date -Iseconds)] BUCKET $tag $name"
  python scripts/05_test/run_video_cube_overlay.py \
    "${COMMON[@]}" \
    --family-hysteresis "$hyst" \
    --start-frame "$start" --max-frames "$nframes" \
    --output "$outdir/VIEW_${name}.mp4" \
    --telemetry-jsonl "$outdir/${name}.jsonl" \
    >"$RT/${tag}_${name}.log" 2>&1
}

run_five() {
  local tag="$1" hyst="$2"
  run_bucket "$tag" "$hyst" open 0 90
  run_bucket "$tag" "$hyst" button_A 1139 120
  run_bucket "$tag" "$hyst" button_B 1498 75
  run_bucket "$tag" "$hyst" end 2550 150
  run_bucket "$tag" "$hyst" clear_control 300 120
}

echo "===== S9.0 start $(date -Iseconds) =====" | tee -a "$RT/run.log"

# H0 = frozen T3.4 (family_hysteresis=off) as numeric baseline; no re-run needed
H0_SRC=data/05_test/stages/STAGE-B9_1_temporal_trial/T3_4_ref_shape
mkdir -p "$ROOT/H0_off"
cp -a "$H0_SRC/FINAL_T34.json" "$ROOT/H0_off/FINAL_H0_off.json"
python3 - <<'PY'
import json
from pathlib import Path
p = Path("data/05_test/stages/STAGE-B9_1_temporal_trial/S9_0_family_hyst/H0_off/FINAL_H0_off.json")
j = json.loads(p.read_text())
j["family_hysteresis"] = "off"
j["note_s9_0"] = "H0 baseline copied from frozen T3.4 FINAL_T34 (hysteresis off)"
p.write_text(json.dumps(j, indent=2) + "\n")
PY
for b in open button_A button_B end clear_control; do
  if [[ -f "$H0_SRC/VIEW_${b}.json" ]]; then
    cp -a "$H0_SRC/VIEW_${b}.json" "$ROOT/H0_off/VIEW_${b}.json"
  fi
done
echo "[$(date -Iseconds)] H0_off linked from frozen T3.4"

run_full H1_hyst h1
run_five H1_hyst h1

run_full H2_hyst h2
run_five H2_hyst h2

python3 - <<'PY'
import json
from pathlib import Path
root = Path("data/05_test/stages/STAGE-B9_1_temporal_trial/S9_0_family_hyst")
keys = [
    "cross_per_inst", "collapse_per_inst", "step_norm_p95",
    "source_switch_per_100f", "face_switch_per_100f",
    "single_outlier_rate", "held_rate", "meshes_drawn",
    "family_hysteresis",
]
board = {}
for tag in ["H0_off", "H1_hyst", "H2_hyst"]:
    p = root / tag / f"FINAL_{tag}.json"
    if not p.exists():
        board[tag] = None
        continue
    j = json.loads(p.read_text())
    board[tag] = {k: j.get(k) for k in keys}
    # buckets
    buckets = {}
    for b in ["open", "button_A", "button_B", "end", "clear_control"]:
        bp = root / tag / f"VIEW_{b}.json"
        if bp.exists():
            bj = json.loads(bp.read_text())
            buckets[b] = {k: bj.get(k) for k in keys if k != "family_hysteresis"}
    board[tag]["buckets"] = buckets

h0 = board.get("H0_off") or {}
gates = {}
for tag in ["H1_hyst", "H2_hyst"]:
    c = board.get(tag) or {}
    g = {
        "source_switch_le_60": (c.get("source_switch_per_100f") or 999) <= 60,
        "step_le_0221": (c.get("step_norm_p95") or 999) <= 0.221 + 1e-6,
        "cross_le_223": (c.get("cross_per_inst") or 999) <= 2.23,
        "collapse_le_080": (c.get("collapse_per_inst") or 999) <= 0.080,
        "vs_h0_step_not_worse_5pct": True,
        "vs_h0_cross_not_worse_3pct": True,
    }
    if h0.get("step_norm_p95") is not None and c.get("step_norm_p95") is not None:
        g["vs_h0_step_not_worse_5pct"] = c["step_norm_p95"] <= h0["step_norm_p95"] * 1.05
    if h0.get("cross_per_inst") is not None and c.get("cross_per_inst") is not None:
        g["vs_h0_cross_not_worse_3pct"] = c["cross_per_inst"] <= h0["cross_per_inst"] * 1.03
    g["pass_numeric"] = all(
        [
            g["source_switch_le_60"],
            g["step_le_0221"],
            g["cross_le_223"],
            g["collapse_le_080"],
            g["vs_h0_step_not_worse_5pct"],
            g["vs_h0_cross_not_worse_3pct"],
        ]
    )
    gates[tag] = g

out = {
    "purpose": "S9.0 family hysteresis vs T3.4 H0",
    "baseline_T34_frozen_source_switch": 101.754,
    "board": board,
    "gates": gates,
}
(root / "COMPARE_S9_0.json").write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=2))
PY

echo "===== S9.0 done $(date -Iseconds) =====" | tee -a "$RT/run.log"
