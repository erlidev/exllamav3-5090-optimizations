#!/usr/bin/env bash
# Mirror the local working tree (tracked + untracked-but-not-ignored files, uncommitted edits
# included) into the server workspace that the bench container mounts at /workspace.
# results/ is NOT overwritten from local (the server is the source of truth for results).
set -euo pipefail
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
HOST="${EXL3OPT_HOST:-ubuntu-5090}"
DEST="${EXL3OPT_WORKSPACE:-/opt/stacks/exl3opt-dev}"
mkdir -p "$HOME/.ssh/cm"
SSH="ssh -o ControlMaster=auto -o ControlPersist=8h -o ControlPath=$HOME/.ssh/cm/ubuntu-5090.sock"
$SSH "$HOST" "mkdir -p '$DEST'"
git ls-files -co --exclude-standard -z | grep -zv '^results/' \
  | rsync -a --delete-missing-args --from0 --files-from=- -e "$SSH" ./ "$HOST:$DEST/"
# Remove files on the server that were deleted locally (exllamav3/ and bench/ only).
for d in exllamav3 bench scripts docker; do
  rsync -a --delete --existing --ignore-existing --exclude '__pycache__' -e "$SSH" "./$d/" "$HOST:$DEST/$d/" >/dev/null 2>&1 || true
done
echo "synced -> $HOST:$DEST"
