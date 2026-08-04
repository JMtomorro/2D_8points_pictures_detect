#!/usr/bin/env bash
# Resume a previously interrupted structured BOP render without overwriting it.
# Usage: resume_structured_batched.sh <out_dir> <completed_scenes> <total_scenes> [scenes_per_job]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate hccepose

OUT="${1:?output directory required}"
DONE="${2:?completed scene count required}"
TOTAL="${3:?target total scene count required}"
PER_JOB="${4:-40}"
if [[ "$OUT" != /* ]]; then OUT="$ROOT/$OUT"; fi
if (( DONE < 0 || DONE > TOTAL || PER_JOB < 1 )); then
  echo "invalid counts: done=$DONE total=$TOTAL per_job=$PER_JOB" >&2
  exit 2
fi
test -f "$OUT/models/obj_000001.ply"

LOG="$OUT/render_batched.log"
export HCCE_FRAMES_PER_SCENE="${HCCE_FRAMES_PER_SCENE:-6}"
export HCCE_FRAMES_PER_CHUNK="${HCCE_FRAMES_PER_CHUNK:-120}"
export HCCE_RENDER_SAMPLES="${HCCE_RENDER_SAMPLES:-16}"
export HCCE_MAT_LIMIT="${HCCE_MAT_LIMIT:-64}"
export HCCE_OBJECTS_PER_SCENE="${HCCE_OBJECTS_PER_SCENE:-2}"
export HCCE_POSE_MODE="${HCCE_POSE_MODE:-mixed}"
export HCCE_CAMERA_RADIUS_MIN="${HCCE_CAMERA_RADIUS_MIN:-0.16}"
export HCCE_CAMERA_RADIUS_MAX="${HCCE_CAMERA_RADIUS_MAX:-0.42}"
export HCCE_CAMERA_ELEVATION_MIN="${HCCE_CAMERA_ELEVATION_MIN:-5}"
export HCCE_CAMERA_ELEVATION_MAX="${HCCE_CAMERA_ELEVATION_MAX:-89}"
export HCCE_LIGHT_STRENGTH_MIN="${HCCE_LIGHT_STRENGTH_MIN:-4}"
export HCCE_LIGHT_STRENGTH_MAX="${HCCE_LIGHT_STRENGTH_MAX:-8}"
export HCCE_WORLD_BACKGROUND_GRAY="${HCCE_WORLD_BACKGROUND_GRAY:-0.08}"
export HCCE_WORLD_BACKGROUND_STRENGTH="${HCCE_WORLD_BACKGROUND_STRENGTH:-1}"
export HCCE_CC0="${HCCE_CC0:-$ROOT/data/02_synthetic/assets/cc0textures-512}"

job=$((DONE / PER_JOB))
if (( DONE % PER_JOB != 0 )); then
  echo "completed scenes must end at a batch boundary; got $DONE for batch size $PER_JOB" >&2
  exit 2
fi
echo "RESUME $(date -Is) completed_scenes=$DONE total_scenes=$TOTAL first_job=$job" | tee -a "$LOG"
while (( DONE < TOTAL )); do
  remain=$((TOTAL - DONE))
  n=$PER_JOB
  if (( n > remain )); then n=$remain; fi
  seed=$((20260729 + job * 17))
  echo "==> resume_job=$job scenes=$n seed=$seed $(date -Is)" | tee -a "$LOG"
  export HCCE_NUM_SCENES="$n"
  export HCCE_SEED="$seed"
  bash "$ROOT/scripts/02_synthetic_data/smoke_s2_render.sh" 0 "$OUT" >>"$LOG" 2>&1
  DONE=$((DONE + n))
  job=$((job + 1))
  echo "==> resumed_completed_scenes=$DONE $(date -Is)" | tee -a "$LOG"
done

echo "==> fill BOP masks via clean pyrender $(date -Is)" | tee -a "$LOG"
python "$ROOT/scripts/02_synthetic_data/fill_bop_masks_pyrender.py" "$OUT" --force | tee -a "$LOG"
python "$ROOT/scripts/02_synthetic_data/audit_bop_render.py" "$OUT" \
  --output-json "$OUT/audit_render.json" \
  --preview "$OUT/preview_grid.jpg" \
  --min-frames $((TOTAL * 5)) | tee -a "$LOG"
echo "RESUME END $(date -Is) OK" | tee -a "$LOG"
