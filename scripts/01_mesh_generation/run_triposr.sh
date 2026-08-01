#!/usr/bin/env bash
# Step 1: image -> 3D mesh with TripoSR (RTX 4060 8GB friendly)
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
TRIPOSR_DIR="$ROOT/开源代码/TripoSR"
OUT_DIR="${2:-$ROOT/Mycode/step1_triposr_output}"
IMG="${1:-}"
MC_RESOLUTION="${3:-${TRIPOSR_MC_RESOLUTION:-128}}"
FOREGROUND_RATIO="${TRIPOSR_FOREGROUND_RATIO:-0.85}"
DEVICE="${TRIPOSR_DEVICE:-auto}"

if [[ -z "${IMG}" ]]; then
  echo "Usage: $0 <image_path> [output_dir] [mc_resolution]"
  echo "Example:"
  echo "  $0 $TRIPOSR_DIR/examples/chair.png"
  echo "  $0 /path/to/action4.png $ROOT/Mycode/action4_mesh"
  exit 1
fi

# Resolve to absolute paths before cd into TripoSR
if [[ "${IMG}" != /* ]]; then
  IMG="$(cd "$(dirname "$IMG")" && pwd)/$(basename "$IMG")"
fi
if [[ "${OUT_DIR}" != /* ]]; then
  OUT_DIR="$(mkdir -p "$OUT_DIR" && cd "$OUT_DIR" && pwd)"
fi

# shellcheck disable=SC1091
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate triposr

export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export NUMBA_CACHE_DIR="${NUMBA_CACHE_DIR:-/tmp/triposr-numba-cache}"
export TORCH_HOME="${TORCH_HOME:-/tmp/triposr-torch-cache}"
mkdir -p "$NUMBA_CACHE_DIR" "$TORCH_HOME"

if [[ "$DEVICE" == "auto" ]]; then
  if python -c 'import torch; raise SystemExit(0 if torch.cuda.is_available() else 1)'; then
    DEVICE="cuda:0"
  else
    DEVICE="cpu"
  fi
fi
echo "TripoSR device: $DEVICE"

MODEL_DIR="$TRIPOSR_DIR/pretrained"
if [[ ! -f "$MODEL_DIR/model.ckpt" || ! -f "$MODEL_DIR/config.yaml" ]]; then
  echo "ERROR: local weights missing under $MODEL_DIR"
  echo "Need: config.yaml + model.ckpt (~1.6GB)"
  echo "Download:"
  echo "  bash $ROOT/scripts/01_mesh_generation/download_triposr_weights.sh"
  exit 1
fi

mkdir -p "$OUT_DIR"
cd "$TRIPOSR_DIR"

# mc-resolution 128 keeps VRAM safer on 8GB; 256 improves surface sampling but
# cannot recover unseen geometry from an incomplete source view.
# Skip --bake-texture by default (can hit cuda/cpu device bugs); mesh.obj is enough for Step 2.
python run.py "$IMG" \
  --pretrained-model-name-or-path "$MODEL_DIR" \
  --output-dir "$OUT_DIR" \
  --device "$DEVICE" \
  --mc-resolution "$MC_RESOLUTION" \
  --foreground-ratio "$FOREGROUND_RATIO"
echo ""
echo "Done. Outputs under: $OUT_DIR"
find "$OUT_DIR" -type f | sed 's/^/  /'
