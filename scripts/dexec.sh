#!/usr/bin/env bash
# Run a command inside the bench container on the server (via the persistent SSH session).
#   scripts/dexec.sh python -c 'import torch; print(torch.cuda.get_device_name())'
# EXL3OPT_ROLE=<role> targets another container by its exl3opt.role label (default: bench).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROLE="${EXL3OPT_ROLE:-bench}"
CMD="$*"  # args are joined and run by bash -lc (pass one quoted string for pipes etc.)
exec "$HERE/remote.sh" "C=\$(docker ps -q --filter label=exl3opt.role=$ROLE | head -1); \
  [ -n \"\$C\" ] || { echo '$ROLE container not running' >&2; exit 1; }; \
  docker exec -i -w /workspace \"\$C\" bash -lc $(printf '%q' "$CMD")"
