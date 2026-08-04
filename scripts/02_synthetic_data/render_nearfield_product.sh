#!/usr/bin/env bash
# Near-field product-view render for Action4 (tight framing + procedural look).
# Usage: render_nearfield_product.sh <out_dir> [num_scenes] [scenes_per_job]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate hccepose

OUT="${1:?}"
TOTAL="${2:-12}"
PER_JOB="${3:-6}"
if [[ "$OUT" != /* ]]; then OUT="$ROOT/$OUT"; fi
mkdir -p "$OUT"
LOG="$OUT/render_nearfield.log"

MESH_SRC="${HCCE_MESH_SRC:-$ROOT/data/01_mesh/current/models/obj_000001.ply}"
if [[ ! -f "$OUT/models/obj_000001.ply" ]]; then
  python "$ROOT/scripts/01_mesh_generation/prepare_bop_model.py" \
    "$MESH_SRC" \
    "$OUT" --alignment axis-map --axis-map x,y,z --force
fi

# Tight framing: ~120–220mm so the camera fills most of a 640x480 frame.
export HCCE_FRAMES_PER_SCENE="${HCCE_FRAMES_PER_SCENE:-6}"
export HCCE_FRAMES_PER_CHUNK="${HCCE_FRAMES_PER_CHUNK:-120}"
export HCCE_RENDER_SAMPLES="${HCCE_RENDER_SAMPLES:-48}"
export HCCE_OBJECTS_PER_SCENE="${HCCE_OBJECTS_PER_SCENE:-1}"
export HCCE_POSE_MODE="${HCCE_POSE_MODE:-floating}"
export HCCE_FLOATING_CENTERED="${HCCE_FLOATING_CENTERED:-1}"
export HCCE_CAMERA_RADIUS_MIN="${HCCE_CAMERA_RADIUS_MIN:-0.12}"
export HCCE_CAMERA_RADIUS_MAX="${HCCE_CAMERA_RADIUS_MAX:-0.22}"
export HCCE_OBSTACLE_MIN="${HCCE_OBSTACLE_MIN:-0.06}"
export HCCE_CAMERA_ELEVATION_MIN="${HCCE_CAMERA_ELEVATION_MIN:-8}"
export HCCE_CAMERA_ELEVATION_MAX="${HCCE_CAMERA_ELEVATION_MAX:-80}"
export HCCE_LIGHT_STRENGTH_MIN="${HCCE_LIGHT_STRENGTH_MIN:-5}"
export HCCE_LIGHT_STRENGTH_MAX="${HCCE_LIGHT_STRENGTH_MAX:-10}"
export HCCE_LIGHT_POINT_ENERGY="${HCCE_LIGHT_POINT_ENERGY:-280}"
export HCCE_WORLD_BACKGROUND_GRAY="${HCCE_WORLD_BACKGROUND_GRAY:-0.12}"
export HCCE_WORLD_BACKGROUND_STRENGTH="${HCCE_WORLD_BACKGROUND_STRENGTH:-1}"
export HCCE_OBJECT_MATERIAL_MODE="${HCCE_OBJECT_MATERIAL_MODE:-action4_product}"
# 0804-friendly: no CC0 photo textures by default for this recipe.
export HCCE_SOLID_BG="${HCCE_SOLID_BG:-1}"
export HCCE_MAT_LIMIT="${HCCE_MAT_LIMIT:-0}"
# Placeholder path (unused when SOLID_BG=1); smoke script still checks the dir exists.
export HCCE_CC0="${HCCE_CC0:-$ROOT/data/02_synthetic/assets/cc0textures-512_smoke}"

echo "NEARFIELD START $(date -Is) out=$OUT scenes=$TOTAL radius=$HCCE_CAMERA_RADIUS_MIN..$HCCE_CAMERA_RADIUS_MAX solid_bg=$HCCE_SOLID_BG" | tee "$LOG"
done_scenes=0
job=0
while (( done_scenes < TOTAL )); do
  remain=$((TOTAL - done_scenes))
  n=$PER_JOB
  if (( n > remain )); then n=$remain; fi
  seed=$((20260804 + job * 19))
  echo "==> job=$job scenes=$n seed=$seed $(date -Is)" | tee -a "$LOG"
  export HCCE_NUM_SCENES="$n"
  export HCCE_SEED="$seed"
  if ! bash "$ROOT/scripts/02_synthetic_data/smoke_s2_render.sh" 0 "$OUT" >>"$LOG" 2>&1; then
    echo "FAIL job=$job $(date -Is)" | tee -a "$LOG"
    exit 1
  fi
  done_scenes=$((done_scenes + n))
  job=$((job + 1))
done

echo "==> fill masks $(date -Is)" | tee -a "$LOG"
python "$ROOT/scripts/02_synthetic_data/fill_bop_masks_pyrender.py" "$OUT" --force | tee -a "$LOG"
python "$ROOT/scripts/02_synthetic_data/audit_bop_render.py" \
  "$OUT" \
  --output-json "$OUT/audit_render.json" \
  --preview "$OUT/preview_grid.jpg" \
  --min-frames $((TOTAL * 4)) | tee -a "$LOG"
echo "NEARFIELD END $(date -Is) OK" | tee -a "$LOG"
