#!/usr/bin/env bash
# Run a command in a throwaway ninfer-ref container (GPU). Usage: run.sh <cmd...>
# Refuses to start if any process is using the GPU.
set -euo pipefail
if nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q .; then echo "GPU BUSY" >&2; nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv >&2; exit 3; fi
exec docker run --rm --gpus all --memory 44g --shm-size 2g --cap-add SYS_ADMIN -v /opt/models/ninfer:/ninfer -w /ninfer/src/ninfer ninfer-ref:local bash -lc "$*"
