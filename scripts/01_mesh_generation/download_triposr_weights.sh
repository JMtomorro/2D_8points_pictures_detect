#!/usr/bin/env bash
# Resume-friendly download of TripoSR weights (~1.6GB)
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
DEST="$ROOT/开源代码/TripoSR/pretrained"
mkdir -p "$DEST"

URL_MIRROR="https://hf-mirror.com/stabilityai/TripoSR/resolve/main/model.ckpt"
URL_HF="https://huggingface.co/stabilityai/TripoSR/resolve/main/model.ckpt"

if [[ ! -f "$DEST/config.yaml" ]]; then
  wget -O "$DEST/config.yaml" "https://hf-mirror.com/stabilityai/TripoSR/resolve/main/config.yaml" \
    || wget -O "$DEST/config.yaml" "https://huggingface.co/stabilityai/TripoSR/resolve/main/config.yaml"
fi

echo "==> Downloading model.ckpt to $DEST (supports resume with -c)"
wget -c -O "$DEST/model.ckpt" "$URL_MIRROR" || wget -c -O "$DEST/model.ckpt" "$URL_HF"

python - <<PY
import os
p = "$DEST/model.ckpt"
sz = os.path.getsize(p)
print("size_GB", round(sz/1024/1024/1024, 3))
assert sz > 1.5 * 1024**3, f"download incomplete: {sz}"
print("OK")
PY
