#!/usr/bin/env bash
# e2e validation batch for the small-M verify GEMV (docs/research/14-verify-smallm-gemv.md), one build, the path
# toggled per process with EXL3_GEMV_SMALLM. Run detached in the bench container from /workspace:
#   EXL3OPT_ROLE=drafts scripts/dexec.sh 'nohup bash bench/smallm_e2e.sh > results/scratch/smallm_e2e.log 2>&1 &'
# STAGES (default "fwd spec ctx prof prefill") selects parts.
set -uo pipefail
cd /workspace
STAGES=${STAGES:-fwd spec ctx prof prefill}
REF=${REF:-results/spec/20261004T125514Z_plain.json}
OFF="EXL3_GEMV_SMALLM=0"
ON="EXL3_GEMV_SMALLM_DEFAULT=1"   # no-op variable: the default (on, m <= 6 on sm_12x)
nvidia-smi --query-gpu=memory.used,utilization.gpu,temperature.gpu --format=csv,noheader
for st in $STAGES; do
  echo "=== stage $st $(date -u +%H:%M:%S)"
  case $st in
    fwd)
      bash bench/fwd_ab.sh results/scratch/smallm_fwd.jsonl "--seqlens 1,5,6,7 --depths 0,32768 --ndt 6" 3 "$ON" "$OFF"
      python -m bench.fwd_ab --summary results/scratch/smallm_fwd.jsonl ;;
    spec)
      for e in "$ON" "$OFF"; do
        env $e python -m bench spec --draft mtp --ndt 4,5,6 --tokens 512 --reps 3 --ref "$REF" --contexts "" \
          --tag "smallm-$([ "$e" = "$OFF" ] && echo off || echo on)" 2>&1 | grep -v Warn | tail -30
      done
      EXL3_GEMV_SMALLM=8 python -m bench spec --draft mtp --ndt 6 --tokens 512 --reps 3 --ref "$REF" --contexts "" \
        --tag smallm-m8 2>&1 | grep -v Warn | tail -20 ;;
    ctx)
      for r in 1 2; do for e in "$ON" "$OFF"; do
        env $e python -m bench spec --draft mtp --ndt 4 --contexts 32768 --ctx-tokens 384 --ctx-prompts 4 --no-e2e \
          --tag "smallm-ctx32k-$([ "$e" = "$OFF" ] && echo off || echo on)" 2>&1 | grep -v Warn | tail -12
      done; done ;;
    prof)
      for e in "$ON" "$OFF"; do
        env $e python -m bench.mtp_profile --contexts 0,32768 --tag "smallm-prof-$([ "$e" = "$OFF" ] && echo off || echo on)" \
          2>&1 | grep -v Warn | tail -40
      done ;;
    prefill)
      bash bench/prefill_ab.sh results/scratch/smallm_prefill.jsonl 2048,8192 2 2 "$ON" "$OFF"
      python bench/ab_summary.py results/scratch/smallm_prefill.jsonl ;;
  esac
done
echo "=== DONE $(date -u +%H:%M:%S)"
