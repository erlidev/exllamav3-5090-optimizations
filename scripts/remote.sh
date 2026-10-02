#!/usr/bin/env bash
# Run a command on the 5090 server over ONE persistent, multiplexed SSH session.
# The first call opens a ControlMaster (kept alive 8h); every later ssh/rsync reuses it.
#   scripts/remote.sh 'nvidia-smi'
set -euo pipefail
HOST="${EXL3OPT_HOST:-ubuntu-5090}"
mkdir -p "$HOME/.ssh/cm"
SSH_OPTS=(-o ControlMaster=auto -o ControlPersist=8h -o "ControlPath=$HOME/.ssh/cm/ubuntu-5090.sock" -o ServerAliveInterval=30)
exec ssh "${SSH_OPTS[@]}" "$HOST" "$@"
