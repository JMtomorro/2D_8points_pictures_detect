#!/usr/bin/env bash
# Install NVIDIA proprietary driver for local CUDA (RTX 4060 laptop).
# Run in a normal terminal (needs your sudo password):
#   bash scripts/00_system/install_nvidia_driver.sh
set -euo pipefail

echo "==> OS / GPU check"
lsb_release -ds || true
lspci | grep -i nvidia || true

echo ""
echo "==> Recommended driver from ubuntu-drivers"
ubuntu-drivers devices || true

DRIVER_PKG="${NVIDIA_DRIVER_PKG:-nvidia-driver-595}"
echo ""
echo "==> Will install: ${DRIVER_PKG}"
echo "    (override with: NVIDIA_DRIVER_PKG=nvidia-driver-580 bash scripts/00_system/install_nvidia_driver.sh)"
read -r -p "Continue? [y/N] " ans
[[ "${ans}" == "y" || "${ans}" == "Y" ]] || exit 1

echo ""
echo "==> apt update + install driver + utils"
sudo apt-get update
sudo apt-get install -y "${DRIVER_PKG}" nvidia-utils-595 || sudo apt-get install -y "${DRIVER_PKG}"

# Prime: prefer NVIDIA on hybrid laptops (Acer etc.)
if command -v prime-select >/dev/null 2>&1; then
  echo ""
  echo "==> Set PRIME to on-demand (hybrid laptop friendly)"
  sudo prime-select on-demand || true
fi

echo ""
echo "============================================================"
echo "Driver packages installed."
echo ""
echo "IMPORTANT — Secure Boot is ENABLED on this machine."
echo "On reboot you will likely see a blue MOK (Machine Owner Key) screen:"
echo "  1) Choose 'Enroll MOK' / 注册 MOK"
echo "  2) Continue → enter the password you set during install (if asked)"
echo "  3) Reboot again"
echo ""
echo "Then verify:"
echo "  nvidia-smi"
echo "============================================================"
echo ""
read -r -p "Reboot now? [y/N] " rb
if [[ "${rb}" == "y" || "${rb}" == "Y" ]]; then
  sudo reboot
fi
