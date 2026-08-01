#!/usr/bin/env bash
# Render a large Action4 BOP set in one process with small BOP chunks
# to limit memory growth (GT/coco recomputed per chunk).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate hccepose

OUT="${1:?usage: $0 <dataset_dir_relative_or_abs> [num_scenes]}"
NUM_SCENES="${2:-400}"
if [[ "$OUT" != /* ]]; then OUT="$ROOT/$OUT"; fi

if [[ ! -f "$OUT/models/obj_000001.ply" ]]; then
  python "$ROOT/scripts/01_mesh_generation/prepare_bop_model.py" \
    "$ROOT/data/01_mesh/current/models/obj_000001.ply" \
    "$OUT" \
    --alignment axis-map \
    --axis-map x,y,z \
    --force
fi

if [[ -d "$OUT/train_pbr" ]]; then
  echo "ERROR: $OUT/train_pbr already exists; use a fresh directory." >&2
  exit 1
fi

export HCCE_NUM_SCENES="$NUM_SCENES"
export HCCE_FRAMES_PER_SCENE="${HCCE_FRAMES_PER_SCENE:-6}"
export HCCE_FRAMES_PER_CHUNK="${HCCE_FRAMES_PER_CHUNK:-120}"
export HCCE_RENDER_SAMPLES="${HCCE_RENDER_SAMPLES:-16}"
export HCCE_MAT_LIMIT="${HCCE_MAT_LIMIT:-128}"
export HCCE_OBJECTS_PER_SCENE=1
export HCCE_SEED="${HCCE_SEED:-20260729}"
export HCCE_POSE_MODE=mixed
export HCCE_CAMERA_RADIUS_MIN=0.22
export HCCE_CAMERA_RADIUS_MAX=0.55
export HCCE_CAMERA_ELEVATION_MIN=5
export HCCE_CAMERA_ELEVATION_MAX=89
export HCCE_LIGHT_STRENGTH_MIN=4
export HCCE_LIGHT_STRENGTH_MAX=8
export HCCE_WORLD_BACKGROUND_GRAY=0.08
export HCCE_WORLD_BACKGROUND_STRENGTH=1
export HCCE_CC0="$ROOT/data/02_synthetic/assets/cc0textures-512"

echo "Rendering into $OUT  scenes=$NUM_SCENES frames/scene=$HCCE_FRAMES_PER_SCENE chunk=$HCCE_FRAMES_PER_CHUNK"
bash "$ROOT/scripts/02_synthetic_data/smoke_s2_render.sh" 0 "$OUT"
