#!/usr/bin/env bash
# Clean HCCEPose env setup (CPython only; do NOT conda-install eigen/graalpy).
set -euo pipefail
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate hccepose
python -c "import sys; assert 'Graal' not in sys.version, sys.version"
cd /tmp
PIP_MIRROR="https://pypi.tuna.tsinghua.edu.cn/simple"
export PIP_DEFAULT_TIMEOUT=180
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

echo "==> [1/4] PyTorch cu124"
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 \
  --index-url https://download.pytorch.org/whl/cu124

echo "==> [2/4] Pin numpy 1.26.4 (binary)"
pip install -i "$PIP_MIRROR" --only-binary=:all: "numpy==1.26.4"

echo "==> [3/4] Core scientific / HCCE deps"
pip install -i "$PIP_MIRROR" \
  "ultralytics==8.3.233" \
  "fvcore==0.1.5.post20221221" \
  "pybind11==2.12.0" \
  "trimesh==4.2.2" \
  "ninja==1.11.1.1" \
  "kornia==0.6.9" \
  "open3d==0.19.0" \
  "transformations==2024.6.1" \
  "opencv-python==4.9.0.80" \
  "opencv-contrib-python==4.9.0.80" \
  "scipy==1.15.3" \
  "kiwisolver==1.4.9" \
  "matplotlib==3.10.7" \
  "imageio==2.37.2" \
  "imageio-ffmpeg" \
  "pypng" \
  "Cython==3.2.1" \
  "PyOpenGL" \
  "triangle" \
  "Pillow==11.3.0" \
  "vispy" \
  "imgaug" \
  "pyrender" \
  "pytz" \
  "tqdm" \
  "tensorboard" \
  "kasal-6d==0.1.3" \
  "rich==14.2.0" \
  "h5py==3.15.1" \
  "huggingface_hub[hf_transfer]==0.36.0" \
  "pymeshlab==2023.12.post1" \
  "cmake"

echo "==> [4/4] bpy 3.6"
pip install bpy==3.6.0 --extra-index-url https://download.blender.org/pypi/
# Re-assert numpy pin (bpy may pull newer)
pip install -i "$PIP_MIRROR" --only-binary=:all: "numpy==1.26.4"

python -c "import imageio; imageio.plugins.freeimage.download()" || true

HCCE="/home/shennanfeng/Desktop/3D-vision_project/开源代码/HCCEPose"
SITE=$(python -c "import site; print(site.getsitepackages()[0])")
echo "$HCCE" > "$SITE/hccepose_blenderproc.pth"
echo "PYTHONPATH helper: $SITE/hccepose_blenderproc.pth"

python - <<'PY'
import sys
print('python', sys.version.split()[0], sys.executable)
import torch
print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
import numpy
print('numpy', numpy.__version__)
import bpy
print('bpy', bpy.app.version_string)
import blenderproc as bproc
print('blenderproc OK')
import kasal, trimesh, cv2, imageio, pymeshlab
print('kasal/trimesh/cv2/imageio/pymeshlab OK')
print('VERIFY_OK')
PY
echo DONE_CLEAN_SETUP
