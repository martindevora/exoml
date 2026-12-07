#!/usr/bin/env bash
# Runs a command of this exoml checkout on the GPU inside the NVIDIA NGC TensorFlow image (TensorFlow 2.17 built
# with CUDA 12.8 and sm_120 kernels: the official TensorFlow wheels up to 2.21 have no Blackwell kernels and fail
# with CUDA_ERROR_INVALID_PTX / INVALID_HANDLE on the RTX 5060 Ti).
#
# The checkout is mounted at the same path and put first on PYTHONPATH, so the container runs this code and not the
# copy installed in the image. Keras 3 is forced (the image defaults to tf_keras). /mnt/e and /tmp are mounted at
# the same paths, so file arguments need no translation.
#
# Usage: ./santo_gpu.sh python santo_launch.py ...
#        SANTO_GPU_IMAGE=exoml:santo-ngc ./santo_gpu.sh python -m pytest exoml/tests
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
image="${SANTO_GPU_IMAGE:-exoml:santo-ngc}"
exec docker run --rm --gpus all --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
  --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -e TF_USE_LEGACY_KERAS=0 -e TF_FORCE_GPU_ALLOW_GROWTH=true -e PYTHONPATH="$here" \
  -v "$here:$here" -v /mnt/e:/mnt/e -v /tmp:/tmp -w "$here" \
  "$image" "$@"
