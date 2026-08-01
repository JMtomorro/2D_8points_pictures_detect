#!/usr/bin/env bash
# Smoke-test HCCEPose s2: put a BOP-format mesh into the render pipeline.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate hccepose

DATASET="${2:-${HCCE_DATASET:-$ROOT/data/02_synthetic/bop_action4}}"
if [[ "$DATASET" != /* ]]; then
  DATASET="$ROOT/$DATASET"
fi
# Parent folder name must contain cc0textures-512 so load_512_ccmaterials is used.
CC0="${HCCE_CC0:-$ROOT/data/02_synthetic/assets/cc0textures-512_smoke}"
if [[ "$CC0" != /* ]]; then
  CC0="$ROOT/$CC0"
fi
SCRIPT="$ROOT/开源代码/HCCEPose/s2_p1_gen_pbr_data.py"
GPU_ID="${1:-0}"

export HCCE_NUM_SCENES="${HCCE_NUM_SCENES:-1}"
export HCCE_FRAMES_PER_SCENE="${HCCE_FRAMES_PER_SCENE:-2}"
export HCCE_RENDER_SAMPLES="${HCCE_RENDER_SAMPLES:-16}"
export HCCE_MAT_LIMIT="${HCCE_MAT_LIMIT:-8}"
export HCCE_OBJECTS_PER_SCENE="${HCCE_OBJECTS_PER_SCENE:-1}"
export HCCE_SEED="${HCCE_SEED:-0}"
export HCCE_POSE_MODE="${HCCE_POSE_MODE:-physics}"
export HCCE_CAMERA_RADIUS_MIN="${HCCE_CAMERA_RADIUS_MIN:-0.3}"
export HCCE_CAMERA_RADIUS_MAX="${HCCE_CAMERA_RADIUS_MAX:-1.2}"
export HCCE_CAMERA_ELEVATION_MIN="${HCCE_CAMERA_ELEVATION_MIN:-5}"
export HCCE_CAMERA_ELEVATION_MAX="${HCCE_CAMERA_ELEVATION_MAX:-89}"
export HCCE_LIGHT_STRENGTH_MIN="${HCCE_LIGHT_STRENGTH_MIN:-3}"
export HCCE_LIGHT_STRENGTH_MAX="${HCCE_LIGHT_STRENGTH_MAX:-6}"
export HCCE_WORLD_BACKGROUND_GRAY="${HCCE_WORLD_BACKGROUND_GRAY:-0.05}"
export HCCE_WORLD_BACKGROUND_STRENGTH="${HCCE_WORLD_BACKGROUND_STRENGTH:-1}"
export EGL_DEVICE_ID="$GPU_ID"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/hccepose-matplotlib-cache}"
mkdir -p "$MPLCONFIGDIR"

echo "==> smoke s2 render"
echo "    dataset=$DATASET"
echo "    cc0=$CC0"
echo "    scenes=$HCCE_NUM_SCENES frames=$HCCE_FRAMES_PER_SCENE samples=$HCCE_RENDER_SAMPLES"
echo "    objects_per_scene=$HCCE_OBJECTS_PER_SCENE seed=$HCCE_SEED"
echo "    pose_mode=$HCCE_POSE_MODE camera_radius=$HCCE_CAMERA_RADIUS_MIN..$HCCE_CAMERA_RADIUS_MAX"
echo "    camera_elevation=$HCCE_CAMERA_ELEVATION_MIN..$HCCE_CAMERA_ELEVATION_MAX light=$HCCE_LIGHT_STRENGTH_MIN..$HCCE_LIGHT_STRENGTH_MAX"
echo "    world_background=$HCCE_WORLD_BACKGROUND_GRAY strength=$HCCE_WORLD_BACKGROUND_STRENGTH"

test -f "$DATASET/models/obj_000001.ply"
test -d "$CC0"

cd "$DATASET"
python "$SCRIPT" "$GPU_ID" "$CC0"

echo ""
echo "==> outputs under $DATASET/train_pbr (if any):"
if [[ -d "$DATASET/train_pbr" ]]; then
  find "$DATASET/train_pbr" -type f 2>/dev/null | sed -n '1,40p'
else
  echo "(no train_pbr yet)"
fi
echo "SMOKE_S2_DONE"
