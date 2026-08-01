#!/usr/bin/env bash
# Render ~N scenes in short-lived processes (avoids Blender/BOP OOM ~800 frames).
# Usage: render_structured_batched.sh <out_dir> <total_scenes> [scenes_per_job]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate hccepose

OUT="${1:?}"
TOTAL="${2:-500}"
PER_JOB="${3:-100}"
if [[ "$OUT" != /* ]]; then OUT="$ROOT/$OUT"; fi
mkdir -p "$OUT"
LOG="$OUT/render_batched.log"

if [[ ! -f "$OUT/models/obj_000001.ply" ]]; then
  python "$ROOT/scripts/01_mesh_generation/prepare_bop_model.py" \
    "$ROOT/data/01_mesh/current/models/obj_000001.ply" \
    "$OUT" --alignment axis-map --axis-map x,y,z --force
fi

# Env overrides kept so video-domain pilots can set dual objects / closer cams.
export HCCE_FRAMES_PER_SCENE="${HCCE_FRAMES_PER_SCENE:-6}"
export HCCE_FRAMES_PER_CHUNK="${HCCE_FRAMES_PER_CHUNK:-120}"
export HCCE_RENDER_SAMPLES="${HCCE_RENDER_SAMPLES:-16}"
export HCCE_MAT_LIMIT="${HCCE_MAT_LIMIT:-64}"
export HCCE_OBJECTS_PER_SCENE="${HCCE_OBJECTS_PER_SCENE:-1}"
export HCCE_POSE_MODE="${HCCE_POSE_MODE:-mixed}"
export HCCE_CAMERA_RADIUS_MIN="${HCCE_CAMERA_RADIUS_MIN:-0.22}"
export HCCE_CAMERA_RADIUS_MAX="${HCCE_CAMERA_RADIUS_MAX:-0.55}"
export HCCE_CAMERA_ELEVATION_MIN="${HCCE_CAMERA_ELEVATION_MIN:-5}"
export HCCE_CAMERA_ELEVATION_MAX="${HCCE_CAMERA_ELEVATION_MAX:-89}"
export HCCE_LIGHT_STRENGTH_MIN="${HCCE_LIGHT_STRENGTH_MIN:-4}"
export HCCE_LIGHT_STRENGTH_MAX="${HCCE_LIGHT_STRENGTH_MAX:-8}"
export HCCE_WORLD_BACKGROUND_GRAY="${HCCE_WORLD_BACKGROUND_GRAY:-0.08}"
export HCCE_WORLD_BACKGROUND_STRENGTH="${HCCE_WORLD_BACKGROUND_STRENGTH:-1}"
export HCCE_CC0="${HCCE_CC0:-$ROOT/data/02_synthetic/assets/cc0textures-512}"

echo "START $(date -Is) total_scenes=$TOTAL per_job=$PER_JOB objects=$HCCE_OBJECTS_PER_SCENE radius=$HCCE_CAMERA_RADIUS_MIN..$HCCE_CAMERA_RADIUS_MAX" | tee "$LOG"
done_scenes=0
job=0
while (( done_scenes < TOTAL )); do
  remain=$((TOTAL - done_scenes))
  n=$PER_JOB
  if (( n > remain )); then n=$remain; fi
  seed=$((20260729 + job * 17))
  echo "==> job=$job scenes=$n seed=$seed $(date -Is)" | tee -a "$LOG"
  export HCCE_NUM_SCENES="$n"
  export HCCE_SEED="$seed"
  # Allow append into existing train_pbr (fresh python process resets Blender RAM).
  if ! bash "$ROOT/scripts/02_synthetic_data/smoke_s2_render.sh" 0 "$OUT" >>"$LOG" 2>&1; then
    echo "FAIL job=$job $(date -Is)" | tee -a "$LOG"
    exit 1
  fi
  done_scenes=$((done_scenes + n))
  job=$((job + 1))
  echo "==> completed_scenes=$done_scenes $(date -Is)" | tee -a "$LOG"
done

echo "END $(date -Is) OK" | tee -a "$LOG"
echo "==> fill BOP masks via clean pyrender $(date -Is)" | tee -a "$LOG"
python "$ROOT/scripts/02_synthetic_data/fill_bop_masks_pyrender.py" "$OUT" --force | tee -a "$LOG"
python "$ROOT/scripts/02_synthetic_data/audit_bop_render.py" \
  "$OUT" \
  --output-json "$OUT/audit_render.json" \
  --preview "$OUT/preview_grid.jpg" \
  --min-frames $((TOTAL * 5)) | tee -a "$LOG"
