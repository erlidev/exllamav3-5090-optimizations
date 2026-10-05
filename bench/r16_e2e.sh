#!/usr/bin/env bash
# e2e validation batch for the MTP round-overhead changes (docs/research/16-mtp-round-overhead.md): one build, the
# feature toggled per process by its env switch. Run detached in the bench container from /workspace:
#   EXL3OPT_ROLE=drafts scripts/dexec.sh 'NAME=dev6 OFF="EXL3_SPEC_DEVICE_DRAFT=0" nohup bash bench/r16_e2e.sh \
#       > results/scratch/r16_dev6.log 2>&1 &'
# NAME tags the results, ON / OFF are the env assignments of the two arms (ON defaults to the code defaults),
# STAGES (default "prof spec ctx fwd") selects parts.
set -uo pipefail
cd /workspace
NAME=${NAME:?NAME required}
ON=${ON:-EXL3OPT_ARM=on}
OFF=${OFF:?OFF required}
STAGES=${STAGES:-prof spec ctx fwd}
REF=${REF:-results/spec/20261004T125514Z_plain.json}
arm() { [ "$1" = "$OFF" ] && echo off || echo on; }
nvidia-smi --query-gpu=memory.used,utilization.gpu,temperature.gpu --format=csv,noheader
for st in $STAGES; do
  echo "=== stage $st $(date -u +%H:%M:%S)"
  case $st in
    prof)
      for e in "$ON" "$OFF"; do
        env $e python -m bench.mtp_profile --contexts 0,32768 --tag "$NAME-prof-$(arm "$e")" 2>&1 | grep -v Warn \
          | grep -E "^\[ctx|^   [a-z]" | grep -v modules
      done ;;
    spec)
      for e in "$ON" "$OFF"; do
        env $e python -m bench spec --draft mtp --ndt 4,5 --tokens 512 --reps 3 --ref "$REF" --contexts "" \
          --tag "$NAME-$(arm "$e")" 2>&1 | grep -v Warn | tail -24
      done ;;
    ctx)
      for n in 4 5; do for e in "$ON" "$OFF"; do
        env $e python -m bench spec --draft mtp --ndt $n --ctx-ndt $n --contexts 32768 --ctx-tokens 384 --ctx-prompts 4 \
          --no-e2e --tag "$NAME-ctx32k-mtp$n-$(arm "$e")" 2>&1 | grep -v Warn | tail -8
      done; done ;;
    fwd)
      bash bench/fwd_ab.sh "results/scratch/${NAME}_fwd.jsonl" "--seqlens 1,5 --depths 0,32768 --ndt 4" 3 "$ON" "$OFF"
      python -m bench.fwd_ab --summary "results/scratch/${NAME}_fwd.jsonl" ;;
    plainprof)
      for e in "$ON" "$OFF"; do
        env $e python -m bench.mtp_profile --draft none --contexts 0,32768 --attrib-rounds 4 --tag "$NAME-plainprof-$(arm "$e")" \
          2>&1 | grep -v Warn | grep -E "^\[ctx"
      done ;;
    plain)
      for e in "$ON" "$OFF"; do
        env $e python -m bench spec --draft none --tokens 512 --reps 3 --contexts "" --tag "$NAME-plain-$(arm "$e")" \
          2>&1 | grep -v Warn | tail -8
      done ;;
  esac
done
echo "=== DONE $(date -u +%H:%M:%S)"
