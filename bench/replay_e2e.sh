#!/usr/bin/env bash
# e2e validation batch for recurrent-state replay (docs/research/15-recurrent-replay.md), one build, the path
# toggled per process with EXL3_RECURRENT_REPLAY. Run detached in the bench container from /workspace:
#   EXL3OPT_ROLE=drafts scripts/dexec.sh 'nohup bash bench/replay_e2e.sh > results/scratch/replay_e2e.log 2>&1 &'
# STAGES (default "fwd prof spec ctx vram") selects parts.
set -uo pipefail
cd /workspace
STAGES=${STAGES:-fwd prof spec ctx vram}
REF=${REF:-results/spec/20261004T125514Z_plain.json}
OFF="EXL3_RECURRENT_REPLAY=0"
ON="EXL3_RECURRENT_REPLAY=1"
nvidia-smi --query-gpu=memory.used,utilization.gpu,temperature.gpu --format=csv,noheader
for st in $STAGES; do
  echo "=== stage $st $(date -u +%H:%M:%S)"
  case $st in
    fwd)
      bash bench/fwd_ab.sh results/scratch/replay_fwd.jsonl "--seqlens 1,5,6,7 --depths 0 --ndt 6" 3 "$ON" "$OFF"
      python -m bench.fwd_ab --summary results/scratch/replay_fwd.jsonl ;;
    prof)
      for e in "$ON" "$OFF"; do
        env $e python -m bench.mtp_profile --contexts 0,32768 --tag "replay-prof-$([ "$e" = "$OFF" ] && echo off || echo on)" \
          2>&1 | grep -v Warn | tail -40
      done ;;
    spec)
      for e in "$ON" "$OFF"; do
        env $e python -m bench spec --draft mtp --ndt 4,5,6 --tokens 512 --reps 3 --ref "$REF" --contexts "" \
          --tag "replay-$([ "$e" = "$OFF" ] && echo off || echo on)" 2>&1 | grep -v Warn | tail -30
      done ;;
    ctx)
      for r in 1 2; do for e in "$ON" "$OFF"; do
        env $e python -m bench spec --draft mtp --ndt 4 --contexts 32768 --ctx-tokens 384 --ctx-prompts 4 --no-e2e \
          --tag "replay-ctx32k-$([ "$e" = "$OFF" ] && echo off || echo on)" 2>&1 | grep -v Warn | tail -12
      done; done ;;
    vram)
      for n in 4 5 6; do for e in "$ON" "$OFF"; do
        env $e python -m bench spec --draft mtp --ndt $n --no-e2e --contexts "" \
          --tag "replay-vram$n-$([ "$e" = "$OFF" ] && echo off || echo on)" 2>&1 | grep -v Warn | grep -- "-- loaded"
      done; done ;;
  esac
done
echo "=== DONE $(date -u +%H:%M:%S)"
