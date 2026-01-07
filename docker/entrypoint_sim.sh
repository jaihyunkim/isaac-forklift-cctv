#!/usr/bin/env bash
set -euo pipefail

PYSH=$([ -x /isaac-sim/python.sh ] && echo /isaac-sim/python.sh || echo /isaac-sim/kit/python.sh)

# Force NVIDIA EGL + Vulkan ICD inside container (avoid Mesa picking)
export __EGL_VENDOR_LIBRARY_FILENAMES="/usr/share/glvnd/egl_vendor.d/10_nvidia.json"
export VK_ICD_FILENAMES="/etc/vulkan/icd.d/nvidia_icd.x86_64.json"

# Ensure PhysX can dlopen("libcuda.so") (unversioned name)
CUDA1="/host/driver/lib/libcuda.so.1"
if [ -e "$CUDA1" ]; then
  ln -sf "$CUDA1" /tmp/libcuda.so
  export LD_LIBRARY_PATH="/tmp:/host/driver/lib:${LD_LIBRARY_PATH:-}"
fi

echo "[entry] PYSH=$PYSH"
echo "[entry] CUDA1=$CUDA1"
echo "[entry] LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}"
echo "[entry] NVIDIA_VISIBLE_DEVICES=${NVIDIA_VISIBLE_DEVICES:-unset}"
echo "[entry] __EGL_VENDOR_LIBRARY_FILENAMES=${__EGL_VENDOR_LIBRARY_FILENAMES:-unset}"
echo "[entry] VK_ICD_FILENAMES=${VK_ICD_FILENAMES:-unset}"
ls -l /dev/nvidia* || true

# Hard-fail early if libcuda isn't loadable as "libcuda.so"
"$PYSH" -c "import ctypes; ctypes.CDLL('libcuda.so'); print('OK: libcuda.so loadable')"

# Critical: prevent Kit from creating an OS window (avoids GLFW/imgui crash path)
# This matches NVIDIA guidance: --no-window or --/app/window/enabled=false :contentReference[oaicite:1]{index=1}
exec "$PYSH" -u /workspace/sim_server/server.py \
  --no-window \
  --/app/window/enabled=false
