#!/usr/bin/env bash
# Activate the project conda env (hccepose) in the current shell.
# Usage:  source scripts/activate_hccepose.sh
#
# After this, `python` points to the env with torch/cv2/ultralytics.

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  echo "请用: source scripts/activate_hccepose.sh"
  exit 1
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck disable=SC1091
source /home/shennanfeng/miniconda3/etc/profile.d/conda.sh
conda activate hccepose

export YOLO_CONFIG_DIR="${ROOT}/data/05_test/_runtime/ultralytics"
export MPLCONFIGDIR="${ROOT}/data/05_test/_runtime/matplotlib-cache"
mkdir -p "$YOLO_CONFIG_DIR" "$MPLCONFIGDIR"

echo "python -> $(which python)"
python -V
python - <<'PY'
import cv2, torch, ultralytics
print(f"cv2 {cv2.__version__} | torch {torch.__version__} | cuda={torch.cuda.is_available()} | ultralytics {ultralytics.__version__}")
PY
